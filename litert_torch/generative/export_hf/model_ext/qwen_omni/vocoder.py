# Copyright 2026 The LiteRT Torch Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Token2Wav (DiT flow-matching ODE + BigVGAN) wrapper for Qwen2.5-Omni."""

from __future__ import annotations

import math
from typing import Any, TYPE_CHECKING

import torch
from torch import nn
import torch.nn.functional as F

if TYPE_CHECKING:
  # pylint: disable=g-import-not-at-top
  from transformers.models.qwen2_5_omni import modeling_qwen2_5_omni as hf_qwen25
  # pylint: enable=g-import-not-at-top


def _replicate_pad_1d(
    x: torch.Tensor, pad_left: int, pad_right: int
) -> torch.Tensor:
  """Replicate-pads a 3D `[B, C, L]` tensor via concat (avoids `GATHER_ND`)."""
  parts: list[torch.Tensor] = []
  if pad_left > 0:
    parts.extend([x[:, :, :1]] * pad_left)
  parts.append(x)
  if pad_right > 0:
    parts.extend([x[:, :, -1:]] * pad_right)
  return torch.cat(parts, dim=-1) if len(parts) > 1 else x


def _deinterleave_head_dim(x: torch.Tensor) -> torch.Tensor:
  """Converts interleaved RoPE layout `(x0, x1, ...)` to half-split layout."""
  return torch.cat((x[..., 0::2], x[..., 1::2]), dim=-1)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
  half = x.shape[-1] // 2
  return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class _GpuPolyphaseUpSample1d(nn.Module):
  """GPU-friendly polyphase depthwise replacement for `Qwen2_5OmniUpSample1d`.

  Replaces replicate `F.pad` (`GATHER_ND`) and grouped `F.conv_transpose1d`
  (unrolled into thousands of 1-channel runtime-weight `TRANSPOSE_CONV` ops
  plus `BROADCAST_TO` / `REVERSE_V2`) with slice+concat padding and `ratio`
  constant-weight depthwise `F.conv1d` phases.
  """

  def __init__(self, orig: Any, channels: int):
    super().__init__()
    self.channels = channels
    self.ratio = int(orig.ratio)
    k_size = int(orig.kernel_size)
    pad = int(orig.pad)
    pad_left = int(orig.pad_left)
    filt = orig.filter.detach().reshape(-1).to(torch.float32) * float(
        self.ratio
    )

    phase_specs: list[tuple[int, int, list[int]]] = []
    for p in range(self.ratio):
      m_start = (pad_left + p - k_size + self.ratio) // self.ratio
      m_end = (pad_left + p) // self.ratio
      f_indices = [
          pad_left + p - m * self.ratio for m in range(m_start, m_end + 1)
      ]
      phase_specs.append((m_start, m_end, f_indices))

    min_m_start = min(spec[0] for spec in phase_specs)
    max_m_end = max(spec[1] for spec in phase_specs)
    self._left_pad = max(0, pad - min_m_start)
    self._right_pad = max(0, max_m_end - pad)
    self._base_offset = pad - self._left_pad
    self._phase_meta: list[tuple[str, int, int]] = []
    for p, (m_start, m_end, f_indices) in enumerate(phase_specs):
      taps = filt[f_indices].reshape(1, 1, -1)
      weight = taps.expand(channels, 1, -1).contiguous().clone()
      buf_name = f"_weight_p{p}"
      self.register_buffer(buf_name, weight, persistent=False)
      rel_start = m_start - self._base_offset
      k_len = m_end - m_start + 1
      self._phase_meta.append((buf_name, rel_start, k_len))

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    bsz, channels, length = x.shape
    u = _replicate_pad_1d(x, self._left_pad, self._right_pad)
    phases: list[torch.Tensor] = []
    for buf_name, rel_start, k_len in self._phase_meta:
      weight = getattr(self, buf_name).to(dtype=x.dtype, device=x.device)
      u_slice = u[:, :, rel_start : rel_start + length + k_len - 1]
      phases.append(F.conv1d(u_slice, weight, stride=1, groups=channels))
    return torch.stack(phases, dim=-1).reshape(
        bsz, channels, length * self.ratio
    )


class _GpuDownSample1d(nn.Module):
  """GPU-friendly replacement for `Qwen2_5OmniDownSample1d`."""

  weight: torch.Tensor

  def __init__(self, orig: Any, channels: int):
    super().__init__()
    self.channels = channels
    self.stride = int(orig.stride)
    self.pad_left = int(orig.pad_left)
    self.pad_right = int(orig.pad_right)
    weight = (
        orig.filter.detach()
        .to(torch.float32)
        .expand(channels, 1, -1)
        .contiguous()
        .clone()
    )
    self.register_buffer("weight", weight, persistent=False)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    u = _replicate_pad_1d(x, self.pad_left, self.pad_right)
    weight = self.weight.to(dtype=x.dtype, device=x.device)
    return F.conv1d(u, weight, stride=self.stride, groups=self.channels)


class _GpuAntiAliasedActivation1d(nn.Module):
  """Wraps `Qwen2_5OmniAntiAliasedActivation1d` for WebGPU delegation."""

  def __init__(self, orig: Any):
    super().__init__()
    channels = int(orig.act.in_features)
    self.upsample = _GpuPolyphaseUpSample1d(orig.upsample, channels)
    self.act = orig.act
    self.downsample = _GpuDownSample1d(orig.downsample, channels)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.downsample(self.act(self.upsample(x)))


def _run_valid_conv_transpose1d(
    conv: nn.ConvTranspose1d, x: torch.Tensor
) -> torch.Tensor:
  """Runs `nn.ConvTranspose1d` with VALID padding + explicit crop for GPU."""
  pad = int(conv.padding[0])
  y = F.conv_transpose1d(
      x,
      conv.weight,
      conv.bias,
      stride=conv.stride,
      padding=0,
      output_padding=0,
      groups=conv.groups,
      dilation=conv.dilation,
  )
  return y[:, :, pad:-pad] if pad > 0 else y


class QwenOmniVocoderWrapper(nn.Module):
  """End-to-end Token2Wav (DiT flow-matching ODE + BigVGAN) wrapper.

  Upstream HF `Qwen2_5OmniToken2WavModel.forward()` cannot be exported directly:
    - `dit.sample()` draws dynamic `torch.randn` noise (unsupported in TFLite)
      and runs `RungeKutta4ODESolver.integrate()` with a data-dependent `while`
      loop over tensor time points and in-place scatter into `torch.empty`.
    - `dit.forward()` passes `int64` `block_diff` into `DiTDecoderLayer` and
      uses in-place `query[:, :1] = ...` plus constant `.repeat()` broadcasts
      that emit WebGPU-unsupported `BROADCAST_TO`, `SIGN`, `FLOOR_MOD`, and
      `SELECT_V2` ops.
    - `code2wav_bigvgan_model` uses replicate `F.pad` (`GATHER_ND`), grouped
      `F.conv_transpose1d` (`UpSample1d`, unrolled into ~24k ops), and
      `SAME`-padded `nn.ConvTranspose1d` upsamplers.

  This wrapper reuses upstream HF `dit` and `bigvgan` parameters without
  mutating the source HF model while lowering every op to rank-<=4,
  WebGPU-compatible TFLite ops.
  """

  initial_state: torch.Tensor
  conditioning: torch.Tensor
  spk_emb_cond: torch.Tensor
  spk_emb_uncond: torch.Tensor
  _dit_rope_cos: torch.Tensor
  _dit_rope_sin: torch.Tensor
  _dit_t_embs: torch.Tensor

  def __init__(
      self,
      token2wav: hf_qwen25.Qwen2_5OmniToken2WavModel,
      chunk_frames: int = 48,
      output_frames: int | None = None,
      ode_steps: int = 10,
      cfg_strength: float = 0.5,
      sway_coef: float = -1.0,
      ref_mel_frames: int | None = None,
      speaker_entry: dict[str, Any] | None = None,
  ):
    super().__init__()
    self.dit = token2wav.code2wav_dit_model
    self.bigvgan = token2wav.code2wav_bigvgan_model

    self.chunk_frames = chunk_frames
    self.output_frames = output_frames
    self.ode_steps = ode_steps
    self.cfg_strength = cfg_strength
    self.sway_coef = sway_coef
    self.repeats = int(self.dit.repeats)
    self.mel_dim = int(self.dit.mel_dim)
    self._max_code = int(self.dit.text_embed.codec_embed.num_embeddings) - 1
    self.upsample_factor = self.repeats * math.prod(
        int(r) for r in self.bigvgan.config.upsample_rates
    )

    mel_len = chunk_frames * self.repeats
    # Seeded initial Gaussian noise matching HF `torch.manual_seed(0)` sampling.
    gen = torch.Generator().manual_seed(0)
    init_state = torch.randn(
        (1, mel_len, self.mel_dim),
        generator=gen,
        dtype=torch.float32,
    )
    self.register_buffer("initial_state", init_state, persistent=False)

    enc_emb_dim = int(self.dit.config.enc_emb_dim)
    cond = torch.zeros((1, enc_emb_dim), dtype=torch.float32)
    ref_len = ref_mel_frames or 400
    ref_mel = torch.zeros((1, ref_len, self.mel_dim), dtype=torch.float32)
    self.speaker_text_bos_token_id: int | None = None
    if speaker_entry is not None:
      if speaker_entry.get("cond") is not None:
        cond = speaker_entry["cond"].detach().to(torch.float32).clone()
      if speaker_entry.get("ref_mel") is not None:
        ref_mel = speaker_entry["ref_mel"].detach().to(torch.float32).clone()
      if speaker_entry.get("bos_token") is not None:
        self.speaker_text_bos_token_id = int(speaker_entry["bos_token"])
    self.register_buffer("conditioning", cond, persistent=False)

    # Fold `ECAPA_TimeDelayNet` (`spk_encoder`) once at export time: `ref_mel`
    # is a fixed speaker constant independent of `audio_codes`, and
    # `spk_encoder` is the only Token2Wav submodule using reflect-padded
    # `Conv1d`. Precomputing conditional + CFG-null speaker embeddings avoids
    # tracing reflect convs and drops ECAPA-TDNN weights/compute from `.tflite`.
    spk_encoder = self.dit.input_embed.spk_encoder
    spk_param = next(spk_encoder.parameters())
    ref_in = ref_mel.to(device=spk_param.device, dtype=spk_param.dtype)
    with torch.no_grad():
      spk_cond = spk_encoder(ref_in).detach().to(torch.float32)
      spk_uncond = (
          spk_encoder(torch.zeros_like(ref_in)).detach().to(torch.float32)
      )
    self.register_buffer("spk_emb_cond", spk_cond, persistent=False)
    self.register_buffer("spk_emb_uncond", spk_uncond, persistent=False)

    # Precompute step-invariant DiT RoPE tables (`[1, 1, mel_len, head_dim]`),
    # additive float32 block-attention masks (`[1, 1, mel_len, mel_len]`), and
    # fixed RK4 substep time embeddings (`[num_substeps, hidden_size]`) so no
    # runtime `BROADCAST_TO`, `SIGN`, `FLOOR_MOD`, or `SELECT_V2` ops appear.
    dit_param = next(self.dit.parameters())
    dit_dev = dit_param.device
    dit_dtype = dit_param.dtype
    with torch.no_grad():
      dummy_x = torch.zeros(
          (1, mel_len, int(self.dit.config.hidden_size)),
          device=dit_dev,
          dtype=dit_dtype,
      )
      pos_ids = torch.arange(mel_len, device=dit_dev).unsqueeze(0)
      rotary_emb = (
          getattr(self.dit, "rotary_emb", None) or self.dit.rotary_embed
      )
      cos, sin = rotary_emb(dummy_x, pos_ids)
      self.register_buffer(
          "_dit_rope_cos",
          cos.detach().to(torch.float32).unsqueeze(1).contiguous(),
          persistent=False,
      )
      self.register_buffer(
          "_dit_rope_sin",
          sin.detach().to(torch.float32).unsqueeze(1).contiguous(),
          persistent=False,
      )

      block_indices = torch.arange(mel_len, dtype=torch.int64) // int(
          self.dit.block_size
      )
      block_diff = block_indices.unsqueeze(0) - block_indices.unsqueeze(1)
      self._dit_mask_names: dict[tuple[int, int], str] = {}
      for blk in self.dit.transformer_blocks:
        key = (int(blk.look_backward_block), int(blk.look_ahead_block))
        if key not in self._dit_mask_names:
          allowed = (block_diff >= -key[0]) & (block_diff <= key[1])
          mask = torch.where(
              allowed,
              torch.zeros((), dtype=torch.float32),
              torch.full((), -1e4, dtype=torch.float32),
          ).reshape(1, 1, mel_len, mel_len)
          buf_name = f"_dit_attn_mask_{len(self._dit_mask_names)}"
          self.register_buffer(buf_name, mask.contiguous(), persistent=False)
          self._dit_mask_names[key] = buf_name

      denom = float(max(self.ode_steps - 1, 1))
      ts = [
          u + self.sway_coef * (math.cos(math.pi / 2.0 * u) - 1.0 + u)
          for u in (i / denom for i in range(self.ode_steps))
      ]
      self._rk4_dts: list[float] = []
      t_vals: list[float] = []
      for t0, t1 in zip(ts[:-1], ts[1:]):
        dt = t1 - t0
        self._rk4_dts.append(dt)
        t_vals.extend((t0, t0 + dt / 3.0, t0 + dt * (2.0 / 3.0), t1))
      if t_vals:
        t_tensor = torch.tensor(t_vals, device=dit_dev, dtype=dit_dtype)
        t_embs = self.dit.time_embed(t_tensor).detach().to(torch.float32)
      else:
        t_embs = torch.zeros(
            (0, int(self.dit.config.hidden_size)), dtype=torch.float32
        )
      self.register_buffer("_dit_t_embs", t_embs.contiguous(), persistent=False)

    # Build non-mutating GPU-safe BigVGAN activation wrappers referencing the
    # original SnakeBeta parameters and pre-materialized polyphase filters.
    self._bigvgan_resblock_acts = nn.ModuleList([
        nn.ModuleList([
            _GpuAntiAliasedActivation1d(act) for act in resblock.activations
        ])
        for resblock in self.bigvgan.resblocks
    ])
    self._bigvgan_activation_post = _GpuAntiAliasedActivation1d(
        self.bigvgan.activation_post
    )

  def _run_dit_attention(
      self,
      attn: Any,
      hidden_states: torch.Tensor,
      cos: torch.Tensor,
      sin: torch.Tensor,
      attn_mask: torch.Tensor,
  ) -> torch.Tensor:
    """Eager rank-<=4 DiT attention without in-place slice assignment."""
    batch_size = hidden_states.shape[0]
    heads = int(attn.heads)
    query = attn.to_q(hidden_states)
    key = attn.to_k(hidden_states)
    value = attn.to_v(hidden_states)

    head_dim = key.shape[-1] // heads
    query = query.reshape(batch_size, -1, heads, head_dim).transpose(1, 2)
    key = key.reshape(batch_size, -1, heads, head_dim).transpose(1, 2)
    value = value.reshape(batch_size, -1, heads, head_dim).transpose(1, 2)

    q0 = _deinterleave_head_dim(query[:, :1])
    k0 = _deinterleave_head_dim(key[:, :1])
    q0_rot = q0 * cos + _rotate_half(q0) * sin
    k0_rot = k0 * cos + _rotate_half(k0) * sin
    if heads > 1:
      query = torch.cat([q0_rot, query[:, 1:]], dim=1)
      key = torch.cat([k0_rot, key[:, 1:]], dim=1)
    else:
      query = q0_rot
      key = k0_rot

    scale = float(head_dim) ** -0.5
    scores = torch.matmul(query, key.transpose(2, 3)) * scale + attn_mask
    probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_out = (
        torch.matmul(probs, value)
        .transpose(1, 2)
        .reshape(batch_size, -1, heads * head_dim)
    )
    attn_out = attn.to_out[0](attn_out)
    return attn.to_out[1](attn_out)

  def _run_dit_block(
      self,
      blk: Any,
      hidden_states: torch.Tensor,
      t_emb: torch.Tensor,
      cos: torch.Tensor,
      sin: torch.Tensor,
      attn_mask: torch.Tensor,
  ) -> torch.Tensor:
    """Runs one `DiTDecoderLayer` using precomputed additive masks & RoPE."""
    norm, gate_msa, shift_mlp, scale_mlp, gate_mlp = blk.attn_norm(
        hidden_states, emb=t_emb
    )
    attn_output = self._run_dit_attention(blk.attn, norm, cos, sin, attn_mask)
    hidden_states = hidden_states + gate_msa.unsqueeze(1) * attn_output
    norm = blk.ff_norm(hidden_states) * (
        1.0 + scale_mlp.unsqueeze(1)
    ) + shift_mlp.unsqueeze(1)
    return hidden_states + gate_mlp.unsqueeze(1) * blk.ff(norm)

  def _dit_sample(self, codes: torch.Tensor) -> torch.Tensor:
    """Runs static unrolled RK4 flow-matching ODE matching HF `dit.sample()`."""
    bsz, _ = codes.shape
    y = (
        self.initial_state
        if bsz == 1
        else self.initial_state.expand(bsz, -1, -1)
    )
    apply_cfg = self.cfg_strength >= 1e-5

    # Split `input_embed.proj` across `[x, spk, code_emb, cond]` so constant
    # `spk` and `cond` add as a `[cfg_bsz, 1, H]` bias via native `ADD`
    # broadcast instead of emitting `BROADCAST_TO`. Clamp codes to the valid
    # codec embedding range so standalone `.tflite` callers passing negative or
    # out-of-range IDs cannot trigger OOB lookups or a non-zero `zero_t`.
    safe_codes = torch.clamp(codes, min=0, max=self._max_code)
    code_emb = self.dit.text_embed(safe_codes, drop_code=False)
    spk = self.spk_emb_cond if bsz == 1 else self.spk_emb_cond.expand(bsz, -1)
    cond = (
        self.conditioning if bsz == 1 else self.conditioning.expand(bsz, -1)
    )
    if apply_cfg:
      code_emb = torch.cat(
          [code_emb, self.dit.text_embed(safe_codes, drop_code=True)], dim=0
      )
      spk_u = (
          self.spk_emb_uncond
          if bsz == 1
          else self.spk_emb_uncond.expand(bsz, -1)
      )
      spk = torch.cat([spk, spk_u], dim=0)
      cond = torch.cat([cond, torch.zeros_like(cond)], dim=0)

    proj = self.dit.input_embed.proj
    spk_dim = spk.shape[-1]
    code_dim = code_emb.shape[-1]
    x_end = self.mel_dim
    spk_end = x_end + spk_dim
    code_end = spk_end + code_dim
    x_proj_weight = proj.weight[:, :x_end]
    spk_proj_weight = proj.weight[:, x_end:spk_end]
    code_proj_weight = proj.weight[:, spk_end:code_end]
    cond_proj_weight = proj.weight[:, code_end:]

    spk_cond_bias = (
        F.linear(spk.to(dtype=proj.weight.dtype), spk_proj_weight)
        + F.linear(
            cond.to(dtype=proj.weight.dtype), cond_proj_weight, proj.bias
        )
    ).unsqueeze(1)
    static_proj = F.linear(code_emb, code_proj_weight) + spk_cond_bias

    cos = self._dit_rope_cos.to(dtype=y.dtype, device=y.device)
    sin = self._dit_rope_sin.to(dtype=y.dtype, device=y.device)
    masks = {
        key: getattr(self, name).to(dtype=y.dtype, device=y.device)
        for key, name in self._dit_mask_names.items()
    }
    # Add a non-foldable runtime zero (`safe_codes >= 0`, so `safe_codes < 0`
    # is always 0.0) so MLIR cannot constant-fold per-substep AdaLN modulation
    # scales into each DiT Linear weight matrix across all 36 RK4 substeps
    # (which would otherwise duplicate DiT weights 36x in the exported
    # `.tflite`).
    zero_t = (safe_codes[:1, :1] < 0).to(dtype=y.dtype)
    t_embs = self._dit_t_embs.to(dtype=y.dtype, device=y.device) + zero_t

    def velocity(substep_idx: int, x: torch.Tensor) -> torch.Tensor:
      t_emb = t_embs[substep_idx : substep_idx + 1]
      x_in = torch.cat([x, x], dim=0) if apply_cfg else x
      h = F.linear(x_in, x_proj_weight) + static_proj
      for blk in self.dit.transformer_blocks:
        mask = masks[(int(blk.look_backward_block), int(blk.look_ahead_block))]
        h = self._run_dit_block(blk, h, t_emb, cos, sin, mask)
      out = self.dit.proj_out(self.dit.norm_out(h, t_emb))
      if not apply_cfg:
        return out
      guided, null = torch.chunk(out, 2, dim=0)
      return guided + (guided - null) * self.cfg_strength

    substep = 0
    for dt in self._rk4_dts:
      k1 = velocity(substep, y)
      k2 = velocity(substep + 1, y + k1 * (dt / 3.0))
      k3 = velocity(substep + 2, y + (k2 - k1 / 3.0) * dt)
      k4 = velocity(substep + 3, y + (k1 - k2 + k3) * dt)
      y = y + (k1 + 3.0 * (k2 + k3) + k4) * (dt / 8.0)
      substep += 4

    return y.permute(0, 2, 1)  # [B, mel_dim, mel_len]

  def _run_bigvgan(self, mel: torch.Tensor) -> torch.Tensor:
    """Runs BigVGAN with GPU-safe polyphase anti-aliased activations & VALID."""
    bv: Any = self.bigvgan
    x = bv.process_mel_spectrogram(mel)
    x = bv.conv_pre(x)
    num_resblocks = int(bv.num_residual_blocks)
    for layer_idx in range(int(bv.num_upsample_layers)):
      x = _run_valid_conv_transpose1d(bv.ups[layer_idx][0], x)
      res_outputs: list[torch.Tensor] = []
      for block_idx in range(num_resblocks):
        rb_idx = layer_idx * num_resblocks + block_idx
        rb = bv.resblocks[rb_idx]
        acts: Any = self._bigvgan_resblock_acts[rb_idx]
        h = x
        for c_idx, (conv1, conv2) in enumerate(zip(rb.convs1, rb.convs2)):
          residual = h
          h = acts[2 * c_idx](h)
          h = conv1(h)
          h = acts[2 * c_idx + 1](h)
          h = conv2(h)
          h = residual + h
        res_outputs.append(h)
      res_sum = res_outputs[0]
      for out in res_outputs[1:]:
        res_sum = res_sum + out
      x = res_sum * (1.0 / float(num_resblocks))

    x = self._bigvgan_activation_post(x)
    x = bv.conv_post(x)
    return torch.clamp(x, min=-1.0, max=1.0)

  def forward(self, audio_codes: torch.Tensor) -> torch.Tensor:
    """Runs static DiT sampling followed by GPU-safe BigVGAN synthesis.

    Args:
      audio_codes: Non-negative codec tokens, `int32[1, chunk_frames]` (or
        `[1, 1, F]`). Values outside `[0, num_embeddings - 1]` are clamped.

    Returns:
      PCM waveform, `float32[1, output_samples]`.
    """
    codes = audio_codes[:, 0, :] if audio_codes.dim() == 3 else audio_codes
    long_codes = codes.to(torch.long)
    mel = self._dit_sample(long_codes)
    wav = self._run_bigvgan(mel).reshape(long_codes.shape[0], -1)
    if (
        self.output_frames is not None
        and self.output_frames < long_codes.shape[1]
    ):
      wav = wav[:, : self.output_frames * self.upsample_factor]
    return wav
