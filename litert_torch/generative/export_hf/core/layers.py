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
"""Reusable LiteRT-friendly PyTorch layers and math helpers for export_hf."""

from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F


def rotate_half(x: torch.Tensor) -> torch.Tensor:
  """Rotates half of the last dimension of `x` (`[-x2, x1]`) for RoPE."""
  half = x.shape[-1] // 2
  return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    unsqueeze_dim: int | None = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Applies half-split rotary positional embeddings to `(q, k)`.

  Expects half-split `(cos, sin)` (`[c0, ..., c_{D/2-1}, c0, ..., c_{D/2-1}]`)
  paired with `rotate_half`. Incompatible with the pairwise-repeated interleaved
  `(cos, sin)` (`[c0, c0, c1, c1, ...]`) returned by `build_axial_rope_3d`; use
  `apply_interleaved_rotary_pos_emb` for interleaved tables.

  Args:
    q: Query tensor (typically `[B, H, S, D]` or `[B, S, H, D]`).
    k: Key tensor with matching layout.
    cos: Cosine table broadcastable to `q` after optional `unsqueeze`.
    sin: Sine table broadcastable to `q` after optional `unsqueeze`.
    unsqueeze_dim: Dimension to unsqueeze on `cos`/`sin` when `cos.ndim <
      q.ndim`. Pass `None` if `cos`/`sin` are already broadcastable.

  Returns:
    Tuple `(q_embed, k_embed)` with the same dtypes as `(q, k)`.
  """
  if unsqueeze_dim is not None and cos.ndim < q.ndim:
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
  cos = cos.to(device=q.device, dtype=q.dtype)
  sin = sin.to(device=q.device, dtype=q.dtype)
  q_embed = (q * cos) + (rotate_half(q) * sin)
  k_embed = (k * cos) + (rotate_half(k) * sin)
  return q_embed, k_embed


def rotate_interleaved(x: torch.Tensor) -> torch.Tensor:
  """Rotates adjacent pairs `[x0, x1, x2, x3, ...] -> [-x1, x0, -x3, x2, ...]`.

  Keeps all intermediate tensors rank <= 4 for LiteRT GPU delegation.

  Args:
    x: Input tensor whose last dimension is even.

  Returns:
    Rotated tensor with the same shape and dtype as `x`.

  Raises:
    ValueError: If `x.shape[-1]` is not even.
  """
  head_dim = x.shape[-1]
  if head_dim % 2 != 0:
    raise ValueError(
        f'Expected even last dimension for interleaved RoPE, got {head_dim}.'
    )
  orig_shape = x.shape
  pairs = x.reshape(-1, head_dim // 2, 2)
  rotated = torch.cat((-pairs[..., 1:2], pairs[..., 0:1]), dim=-1)
  return rotated.reshape(orig_shape)


def apply_interleaved_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    unsqueeze_dim: int | None = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Applies interleaved complex-pair rotary positional embeddings to `(q, k)`.

  Matches pairwise-repeated `(cos, sin)` (`[c0, c0, c1, c1, ...]`) produced by
  `build_axial_rope_3d`. For each adjacent pair `(x_{2i}, x_{2i+1})`, computes
  `(x_{2i} * c_i - x_{2i+1} * s_i, x_{2i+1} * c_i + x_{2i} * s_i)` while keeping
  all intermediates rank <= 4 without complex-number ops. Do not mix with
  half-split `apply_rotary_pos_emb`.

  Args:
    q: Query tensor (typically `[B, H, S, D]` or `[B, S, H, D]`).
    k: Key tensor with matching layout.
    cos: Pairwise-repeated cosine table broadcastable to `q` after optional
      `unsqueeze`.
    sin: Pairwise-repeated sine table broadcastable to `q` after optional
      `unsqueeze`.
    unsqueeze_dim: Dimension to unsqueeze on `cos`/`sin` when `cos.ndim <
      q.ndim`. Pass `None` if `cos`/`sin` are already broadcastable.

  Returns:
    Tuple `(q_embed, k_embed)` with the same dtypes as `(q, k)`.
  """
  if unsqueeze_dim is not None and cos.ndim < q.ndim:
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
  cos = cos.to(device=q.device, dtype=q.dtype)
  sin = sin.to(device=q.device, dtype=q.dtype)
  q_embed = (q * cos) + (rotate_interleaved(q) * sin)
  k_embed = (k * cos) + (rotate_interleaved(k) * sin)
  return q_embed, k_embed


def repeat_kv_rank4(
    hidden_states: torch.Tensor,
    num_kv_groups: int,
) -> torch.Tensor:
  """Repeats KV heads along `dim=1` while keeping all intermediates rank <= 4.

  Avoids 5D `unsqueeze`/`expand` tensors that fail LiteRT GPU delegation.

  Args:
    hidden_states: Tensor of shape `[B, num_kv_heads, S, D]`.
    num_kv_groups: Number of query heads per KV head (`>= 1`).

  Returns:
    Tensor of shape `[B, num_kv_heads * num_kv_groups, S, D]`.

  Raises:
    ValueError: If `hidden_states.ndim != 4` or `num_kv_groups < 1`.
  """
  if hidden_states.ndim != 4:
    raise ValueError(
        'Expected rank-4 tensor [B, H_kv, S, D], got shape '
        f'{tuple(hidden_states.shape)}.'
    )
  if num_kv_groups < 1:
    raise ValueError(f'num_kv_groups must be >= 1, got {num_kv_groups}.')
  if num_kv_groups == 1:
    return hidden_states
  batch, num_kv_heads, seq_len, head_dim = hidden_states.shape
  return (
      hidden_states.reshape(batch * num_kv_heads, 1, seq_len, head_dim)
      .expand(batch * num_kv_heads, num_kv_groups, seq_len, head_dim)
      .reshape(batch, num_kv_heads * num_kv_groups, seq_len, head_dim)
  )


def sdpa_rank4(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    attention_mask: torch.Tensor | None = None,
    num_kv_groups: int = 1,
    scale: float | None = None,
    mask_value: float = -1e4,
) -> torch.Tensor:
  """Rank-<=4 scaled dot-product attention with Converter V2-safe float masks.

  When `attention_mask` has dtype `torch.bool` (`True` = attend, `False` = mask
  out), it is converted to a `torch.float32` additive mask via arithmetic
  `(1.0 - mask.to(torch.float32)) * mask_value` rather than `i1` `torch.where`,
  keeping the graph compatible with Converter V2 and LiteRT GPU delegates.
  Floating-point masks are treated as additive biases and cast to
  `torch.float32`.

  Args:
    q: Query tensor `[B, H, Q, D]`.
    k: Key tensor `[B, H_kv, K, D]`.
    v: Value tensor `[B, H_kv, K, D]`.
    attention_mask: Optional additive float mask or boolean keep-mask
      broadcastable to `[B, H, Q, K]`.
    num_kv_groups: GQA repetition factor (`H // H_kv`).
    scale: Optional attention scale factor (defaults to `1 / sqrt(D)`).
    mask_value: Negative bias applied to masked-out positions when
      `attention_mask` is boolean.

  Returns:
    Attention output tensor of shape `[B, H, Q, D]` with `v.dtype`.
  """
  resolved_scale = (
      float(scale) if scale is not None else 1.0 / math.sqrt(q.shape[-1])
  )
  v_rep = repeat_kv_rank4(v, num_kv_groups)
  if resolved_scale > 0.0:
    # Symmetric pre-scaling keeps both Q and K balanced inside FP16 normal
    # range while preventing unscaled Q @ K^T overflow, and scales K before
    # GQA repetition.
    half_scale = math.sqrt(resolved_scale)
    q_scaled = q.float() * half_scale
    k_rep = repeat_kv_rank4(k.float() * half_scale, num_kv_groups)
    scores = torch.matmul(q_scaled, k_rep.transpose(-2, -1))
  else:
    k_rep = repeat_kv_rank4(k.float(), num_kv_groups)
    scores = torch.matmul(q.float(), k_rep.transpose(-2, -1)) * resolved_scale
  if attention_mask is not None:
    if attention_mask.dtype == torch.bool:
      additive_mask = (
          1.0 - attention_mask.to(dtype=torch.float32)
      ) * mask_value
    else:
      additive_mask = attention_mask.to(dtype=torch.float32)
    scores = scores + additive_mask
  weights = F.softmax(scores, dim=-1).to(v.dtype)
  return torch.matmul(weights, v_rep)


class SwiGLUFeedForward(nn.Module):
  """SwiGLU feed-forward network supporting HF and `w1`/`w2`/`w3` naming."""

  def __init__(
      self,
      hidden_size: int,
      intermediate_size: int,
      *,
      bias: bool = False,
      naming: str = 'hf',
  ):
    """Initializes a SwiGLU feed-forward block.

    Args:
      hidden_size: Input and output feature dimension.
      intermediate_size: Inner gated hidden dimension.
      bias: Whether linear projections include bias terms.
      naming: `'hf'` for `gate_proj`/`up_proj`/`down_proj` attribute names, or
        `'w123'` for `w1`/`w2`/`w3` (Lumina / Z-Image convention).
    """
    super().__init__()
    if naming not in ('hf', 'w123'):
      raise ValueError(f"Unsupported naming {naming!r}; expected 'hf'|'w123'.")
    self.naming = naming
    gate = nn.Linear(hidden_size, intermediate_size, bias=bias)
    up = nn.Linear(hidden_size, intermediate_size, bias=bias)
    down = nn.Linear(intermediate_size, hidden_size, bias=bias)
    if naming == 'hf':
      self.gate_proj = gate
      self.up_proj = up
      self.down_proj = down
    else:
      self.w1 = gate
      self.w2 = down
      self.w3 = up

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    if self.naming == 'hf':
      return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
    return self.w2(F.silu(self.w1(x)) * self.w3(x))


class TokenEmbedderWrapper(nn.Module):
  """Exportable external token embedding lookup module (`int32` safe)."""

  def __init__(
      self,
      vocab_size: int,
      hidden_size: int,
      *,
      scale: float = 1.0,
      output_key: str | None = 'embeddings',
  ):
    """Initializes the external token embedder wrapper.

    Args:
      vocab_size: Number of vocabulary entries.
      hidden_size: Embedding vector width.
      scale: Optional constant multiplier applied to embeddings (e.g. muP
        scale).
      output_key: When non-`None`, `forward` returns `{output_key: embeddings}`;
        when `None`, `forward` returns the `embeddings` tensor directly.
    """
    super().__init__()
    self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
    self.scale = float(scale)
    self.output_key = output_key

  def forward(
      self, token_ids: torch.Tensor
  ) -> dict[str, torch.Tensor] | torch.Tensor:
    embeddings = self.embed_tokens(token_ids.to(torch.long))
    if self.scale != 1.0:
      embeddings = embeddings * self.scale
    if self.output_key is not None:
      return {self.output_key: embeddings}
    return embeddings


def pack_patch_latents_2x2(
    latents: torch.Tensor,
    patch_size: int = 2,
) -> torch.Tensor:
  """Patchifies NCHW latents `[B, C, H, W]` into `[B, (H/p)*(W/p), p*p*C]`.

  Args:
    latents: 4D NCHW latent tensor of shape `[B, C, H, W]`.
    patch_size: Spatial patch size `p` (defaults to `2`).

  Returns:
    Packed token sequence tensor of shape `[B, (H // p) * (W // p), p * p * C]`.

  Raises:
    ValueError: If `latents` is not rank-4 or `H`/`W` are not divisible by
      `patch_size`.
  """
  if latents.ndim != 4:
    raise ValueError(
        f'Expected rank-4 NCHW tensor, got shape {tuple(latents.shape)}.'
    )
  batch, channels, height, width = latents.shape
  if patch_size <= 0 or height % patch_size != 0 or width % patch_size != 0:
    raise ValueError(
        f'Latent spatial dims ({height}, {width}) must be divisible by '
        f'patch_size={patch_size}.'
    )
  grid_h = height // patch_size
  grid_w = width // patch_size
  # Decompose into rank-<=4 reshape/permute steps so TFLite GPU delegation is
  # preserved and non-contiguous inputs work without `.view()` failures.
  packed = latents.reshape(
      batch * channels * grid_h, patch_size, grid_w, patch_size
  ).permute(0, 2, 1, 3)
  packed = packed.reshape(
      batch, channels, grid_h * grid_w, patch_size * patch_size
  ).permute(0, 2, 3, 1)
  return packed.reshape(
      batch, grid_h * grid_w, patch_size * patch_size * channels
  )


def unpack_patch_latents_2x2(
    packed: torch.Tensor,
    latent_h: int,
    latent_w: int,
    *,
    patch_size: int = 2,
    channels: int | None = None,
) -> torch.Tensor:
  """Unpatchifies `[B, (H/p)*(W/p), p*p*C]` tokens back to NCHW `[B, C, H, W]`.

  Args:
    packed: 3D packed latent tensor `[B, N, p * p * C]`.
    latent_h: Target latent height `H`.
    latent_w: Target latent width `W`.
    patch_size: Spatial patch size `p` (defaults to `2`).
    channels: Optional latent channel count `C` (inferred from
      `packed.shape[-1]` when `None`).

  Returns:
    Unpacked NCHW tensor of shape `[B, C, latent_h, latent_w]`.

  Raises:
    ValueError: If dimensions are incompatible with `latent_h`, `latent_w`, and
      `patch_size`.
  """
  if packed.ndim != 3:
    raise ValueError(
        f'Expected rank-3 packed tensor, got shape {tuple(packed.shape)}.'
    )
  if (
      patch_size <= 0
      or latent_h % patch_size != 0
      or latent_w % patch_size != 0
  ):
    raise ValueError(
        f'Target dims ({latent_h}, {latent_w}) must be divisible by '
        f'patch_size={patch_size}.'
    )
  patch_area = patch_size * patch_size
  resolved_channels = (
      channels if channels is not None else packed.shape[-1] // patch_area
  )
  if resolved_channels * patch_area != packed.shape[-1]:
    raise ValueError(
        f'Packed feature dim {packed.shape[-1]} does not match '
        f'patch_size^2 * channels ({patch_area * resolved_channels}).'
    )
  grid_h = latent_h // patch_size
  grid_w = latent_w // patch_size
  if grid_h * grid_w != packed.shape[1]:
    raise ValueError(
        f'Packed sequence length {packed.shape[1]} does not match '
        f'(latent_h // p) * (latent_w // p) = {grid_h * grid_w}.'
    )
  batch = packed.shape[0]
  # Mirror the rank-<=4 decomposition in `pack_patch_latents_2x2` to avoid 6D
  # ops and support non-contiguous inputs.
  unpacked = packed.reshape(
      batch, grid_h * grid_w, patch_area, resolved_channels
  ).permute(0, 3, 1, 2)
  unpacked = unpacked.reshape(
      batch * resolved_channels * grid_h, grid_w, patch_size, patch_size
  ).permute(0, 2, 1, 3)
  return unpacked.reshape(batch, resolved_channels, latent_h, latent_w)


def _rotary_pos_embed_1d(
    dim: int,
    pos: torch.Tensor,
    theta: float,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Computes real-valued pairwise-repeated 1D RoPE `(cos, sin)` in float32."""
  if dim <= 0 or dim % 2 != 0:
    raise ValueError(f'Axis rotary dim must be a positive even int, got {dim}.')
  freqs = 1.0 / (
      theta
      ** (torch.arange(0, dim, 2, dtype=torch.float32, device=pos.device) / dim)
  )
  angles = torch.outer(pos.float(), freqs)
  cos = angles.cos()
  sin = angles.sin()
  freqs_cos = torch.stack([cos, cos], dim=-1).reshape(cos.shape[0], -1)
  freqs_sin = torch.stack([sin, sin], dim=-1).reshape(sin.shape[0], -1)
  return freqs_cos, freqs_sin


def build_axial_rope_3d(
    ids: torch.Tensor,
    axes_dims: tuple[int, int, int],
    *,
    theta: float = 10000.0,
    active_len: int | None = None,
    expand_for_attention: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Computes real-valued float32 3D axial RoPE `(cos, sin)` tables.

  Matches Lumina2 / OmniGen2 / Z-Image-Turbo complex-pair 3D RoPE where each
  axis `a` has rotary width `axes_dims[a]` and positions `ids[:, a]`.

  Note: The returned `(cos, sin)` tensors use pairwise-repeated interleaved
  layout (`[c0, c0, c1, c1, ...]`) for complex-pair rotation. Apply them with
  `apply_interleaved_rotary_pos_emb`, NOT half-split `apply_rotary_pos_emb`
  (which has the same shape but silently computes wrong rotations).

  Args:
    ids: 2D position ID tensor of shape `[seq_len, 3]` with `(t, h, w)` coords.
    axes_dims: Per-axis rotary dimensions `(d_0, d_1, d_2)` (all positive even).
    theta: RoPE base frequency (e.g. `10000.0` or `256.0`).
    active_len: Optional active prefix length; positions `>= active_len` are
      zeroed out for padded caption sequences.
    expand_for_attention: When True, returns shape `[1, seq_len, 1, head_dim]`;
      otherwise returns `[seq_len, head_dim]`.

  Returns:
    Tuple `(cos, sin)` of `torch.float32` tensors.

  Raises:
    ValueError: If `ids` does not have shape `[seq_len, 3]` or `axes_dims` does
      not have length 3.
  """
  if ids.ndim != 2 or ids.shape[1] != 3:
    raise ValueError(
        f'Expected ids of shape [seq_len, 3], got {tuple(ids.shape)}.'
    )
  if len(axes_dims) != 3:
    raise ValueError(f'Expected 3 axis dims, got {axes_dims!r}.')

  cos_parts: list[torch.Tensor] = []
  sin_parts: list[torch.Tensor] = []
  for axis_idx, axis_dim in enumerate(axes_dims):
    c, s = _rotary_pos_embed_1d(axis_dim, ids[:, axis_idx], theta=theta)
    cos_parts.append(c)
    sin_parts.append(s)
  cos = torch.cat(cos_parts, dim=-1)
  sin = torch.cat(sin_parts, dim=-1)

  if active_len is not None and active_len < ids.shape[0]:
    cos = cos.clone()
    sin = sin.clone()
    cos[active_len:] = 0.0
    sin[active_len:] = 0.0

  if expand_for_attention:
    return cos.unsqueeze(0).unsqueeze(2), sin.unsqueeze(0).unsqueeze(2)
  return cos, sin
