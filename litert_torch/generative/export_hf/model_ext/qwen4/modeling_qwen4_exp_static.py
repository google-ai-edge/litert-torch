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
"""Static-shape Qwen4-Exp PyTorch model aligned to LiteRT-LM inference schema.

Self-contained static reauthoring requiring zero patches to `litert_torch`:
- Strictly rank <= 4 tensors across all operations for ML Drift GPU (OpenCL,
  Metal, WebGPU, Vulkan) and XNNPACK CPU.
- GatedDeltaNet linear attention supporting both `silu` and `sigmoid` output
  gates via `Qwen4ExpRMSNormGated` without modifying `modeling_qwen3_5_static`.
- Hyper-connection `GatedResidual` in 3D `[B*S, hc_count, hidden_size]` layout
  with trace-time folded `input_mix_weight_down || block_inject_weight`.
- Qwen Sparse Attention (QSA) Indexer: zero-overhead Regime A when
  `cache_length <= indexer_budget`, and vectorized rank <= 4 block selection
  (Regime B) when `cache_length > indexer_budget`.
- Dense MLP (`num_experts == 0`), static Sparse MoE (`num_experts > 0`), and
  optional Per-Layer Embeddings (PLE).
"""

import copy
import math
from typing import Any, cast

# Registers torch.ops.tfl.* custom ops.
from litert_torch.backend.torch_tfl import _ops as _
from litert_torch.generative.export_hf.core import utils
from litert_torch.generative.export_hf.core import weights_loader as weights_loader_lib
from litert_torch.generative.export_hf.model_ext.qwen3_5 import modeling_qwen3_5_static
from litert_torch.generative.export_hf.model_ext.qwen4 import hc_composites
from litert_torch.generative.export_hf.model_ext.qwen4 import qsa_composites
from litert_torch.generative.layers import moe
from litert_torch.generative.layers import normalization
import torch
from torch import nn
import torch.nn.functional as F
import transformers
from transformers import activations
from transformers import configuration_utils
from transformers import modeling_outputs
from transformers.models.qwen4_moe import configuration_qwen4_moe as hf_config
from transformers.models.qwen4_moe import modeling_qwen4_moe as hf_modeling

SUPPORTED_MODEL_TYPES = (
    "qwen4_exp",
    "qwen4_exp_text",
    "qwen4",
    "qwen4_text",
    "qwen4_moe",
    "qwen4_moe_text",
)


def build_ple_layer_multipliers(
    unigram_vocab_size: int,
    ngram_size: int,
    ple_layer_index: int,
    seed: int,
) -> torch.Tensor:
  """Derives deterministic per-layer odd 63-bit hash multipliers for PLE."""
  # pylint: disable=protected-access
  return hf_modeling._build_layer_multipliers(
      unigram_vocab_size, ngram_size, ple_layer_index, seed
  )
  # pylint: enable=protected-access


def find_nth_prime_after(start: int, count: int) -> int:
  """Returns the `count`-th prime strictly greater than `start`."""
  # pylint: disable=protected-access
  return hf_modeling._find_nth_prime_after(start, count)
  # pylint: enable=protected-access


def eager_attention_fallback(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Rank <= 4 GQA eager attention (`lrt_eager_rank4`) for ML Drift GPU."""
  del kwargs
  num_kv_groups = int(getattr(module, "num_key_value_groups", 1))
  bsz, num_kv_heads, kv_len, head_dim = key.shape
  q_len = query.shape[2]
  if q_len == 1 and kv_len == 1 and attention_mask is None:
    # Size-1 softmax always equals 1.0; skipping it avoids `EXP` + `DIV(t, t)`
    # (which ML Drift GPU rejects as identical binary inputs) and drops dead
    # Q/K projections in stateless 1-token MTP self-attention.
    if num_kv_groups > 1:
      attn_output = (
          torch.cat([value] * num_kv_groups, dim=2)
          .reshape(bsz, num_kv_heads * num_kv_groups, 1, head_dim)
          .transpose(1, 2)
          .contiguous()
      )
    else:
      attn_output = value.transpose(1, 2).contiguous()
    attn_weights = torch.ones(
        (bsz, num_kv_heads * num_kv_groups, 1, 1),
        dtype=query.dtype,
        device=query.device,
    )
    return attn_output, attn_weights
  if q_len == 1 and kv_len == 1:
    # Avoid `tfl.batch_matmul` rank-mismatch bug on 1-token broadcast dims.
    query_g = query.reshape(bsz, num_kv_heads, num_kv_groups, head_dim)
    attn_weights = (
        (query_g * key).sum(dim=-1, keepdim=True) * scaling
    ).reshape(bsz, num_kv_heads * num_kv_groups, 1, 1)
  elif num_kv_groups > 1:
    # Fold GQA groups into axis 2 to stay strictly rank <= 4 (no 5D repeat_kv).
    query_g = query.reshape(bsz, num_kv_heads, num_kv_groups * q_len, head_dim)
    attn_weights = (
        torch.matmul(query_g, key.transpose(2, 3)).reshape(
            bsz, num_kv_heads * num_kv_groups, q_len, kv_len
        )
        * scaling
    )
  else:
    attn_weights = torch.matmul(query, key.transpose(2, 3)) * scaling
  if attention_mask is not None:
    causal_mask = attention_mask[:, :, :, : key.shape[-2]]
    if causal_mask.dtype == torch.bool:
      attn_weights = attn_weights.masked_fill(~causal_mask, -1e4)
    else:
      attn_weights = attn_weights + causal_mask
  attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(
      query.dtype
  )
  attn_weights = F.dropout(attn_weights, p=dropout, training=module.training)
  if q_len == 1 and kv_len == 1:
    attn_weights_g = attn_weights.reshape(bsz, num_kv_heads, num_kv_groups, 1)
    attn_output = (
        (attn_weights_g * value)
        .reshape(bsz, num_kv_heads * num_kv_groups, 1, head_dim)
        .transpose(1, 2)
        .contiguous()
    )
  elif num_kv_groups > 1:
    attn_weights_g = attn_weights.reshape(
        bsz, num_kv_heads, num_kv_groups * q_len, kv_len
    )
    attn_output = (
        torch.matmul(attn_weights_g, value)
        .reshape(bsz, num_kv_heads * num_kv_groups, q_len, head_dim)
        .transpose(1, 2)
        .contiguous()
    )
  else:
    attn_output = torch.matmul(attn_weights, value).transpose(1, 2).contiguous()
  return attn_output, attn_weights


def get_attention_interface(attn_impl: str) -> Any:
  """Resolves the attention implementation (HF eager by default)."""
  if attn_impl == "lrt_eager_rank4":
    return eager_attention_fallback
  return hf_modeling.ALL_ATTENTION_FUNCTIONS.get_interface(
      attn_impl, hf_modeling.eager_attention_forward
  )


Qwen4ExpConfig = hf_config.Qwen4MoeConfig
Qwen4ExpTextConfig = hf_config.Qwen4MoeTextConfig
Qwen4ExpVisionConfig = hf_config.Qwen4MoeVisionConfig
Qwen4ExpTextMLP = hf_modeling.Qwen4MoeTextMLP
Qwen4ExpTextRMSNorm = hf_modeling.Qwen4MoeTextRMSNorm

# Newer `transformers` name QSA layers `indexed_attention` and reject the
# legacy `qwen_sparse_attention` in config validation.
QSA_LAYER_TYPE = (
    "qwen_sparse_attention"
    if "qwen_sparse_attention" in configuration_utils.ALLOWED_LAYER_TYPES
    else "indexed_attention"
)

# QSA block selection uses an O(L * N^2) rank comparison instead of TOPK_V2
# when small (decode); rank counts stay exact in fp16 up to 2048 blocks.
RANK_SELECT_MAX_ELEMENTS = 1 << 22
RANK_SELECT_MAX_BLOCKS = 2048


def rolling_step_states(state: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
  """Returns shift-register states after each of the first `S - 1` rows.

  For a rolling (short-conv) state `[B, L, C]` that is updated as
  `next = cat(state, x)[:, -L:]`, the state after consuming rows `0..t` of
  `x [B, S, C]` is `cat(state, x)[:, t + 1 : t + 1 + L]`. Returns the states
  for `t = 0..S-2` stacked along dim 1 (`[B, (S - 1) * L, C]`); the state after
  the last row is the regular cache output.

  Args:
    state: Rolling state before the block, `[B, L, C]`.
    x: Block inputs written into the shift register, `[B, S, C]`.

  Returns:
    Stacked intermediate states, `[B, (S - 1) * L, C]`.
  """
  state_len = int(state.shape[1])
  seq_len = int(x.shape[1])
  full = torch.cat([state, x.to(state.dtype)], dim=1)
  return torch.cat(
      [full[:, t + 1 : t + 1 + state_len] for t in range(seq_len - 1)], dim=1
  )


def qsa_ring_step_states(
    ring_k: torch.Tensor,
    k_idx_new: torch.Tensor,
    start_pos: torch.Tensor,
    compress_ratio: int,
) -> list[torch.Tensor]:
  """Returns QSA indexer `ring_k` states after each of the first `S - 1` rows.

  Matches single-token `decode` slot updates (`slot = (pos0 + t) % R`) so the
  runtime can roll `kv_cache_idx_ring_k_*` back on partial verify acceptance
  without corrupting an incomplete micro-block when `verify` crosses a block
  boundary. `kv_cache_idx_block_k_*` does not need rollback: blocks completed
  by kept tokens are already exact, and any speculatively written later block
  stays masked as incomplete until a future step overwrites it using the
  restored `ring_k`.

  Args:
    ring_k: Pre-pass incomplete-block ring buffer, `[B, R, D_idx]`.
    k_idx_new: Raw indexer keys for the `S` verify rows, `[B, S, D_idx]`.
    start_pos: `[1]` or scalar int32 starting cache position for this pass.
    compress_ratio: Micro-block size `R` (typically 4).

  Returns:
    List of `S - 1` tensors `[B, R, D_idx]` matching `ring_k.dtype`.
  """
  pos0 = start_pos.reshape(())
  r_range = torch.arange(
      compress_ratio, device=ring_k.device, dtype=torch.int32
  )
  cur = ring_k
  k_new_cast = k_idx_new.to(ring_k.dtype)
  steps: list[torch.Tensor] = []
  for t in range(int(k_idx_new.shape[1]) - 1):
    slot = torch.remainder(pos0 + t, compress_ratio)
    slot_mask = torch.eq(r_range, slot).view(1, compress_ratio, 1)
    cur = torch.where(slot_mask, k_new_cast[:, t : t + 1, :], cur)
    steps.append(cur)
  return steps


def unwrap_config(config: Any) -> Any:
  """Returns `config.text_config` when present and resolved, else `config`."""
  if (
      hasattr(config, "text_config")
      and config.text_config is not None
      and not isinstance(config.text_config, dict)
  ):
    return config.text_config
  return config


def _resolve_eos_token_id(config: Any) -> int:
  """Returns the first EOS token ID required for PLE n-gram boundary resets."""
  eos_id = getattr(config, "eos_token_id", None)
  if isinstance(eos_id, (list, tuple)):
    eos_id = eos_id[0] if eos_id else None
  if eos_id is None:
    raise ValueError("eos_token_id must be set when Qwen4-Exp PLE is enabled.")
  return int(eos_id)


def _normalize_gate_activation(name: str) -> str:
  """Maps HF `output_gate_type` / `hidden_act` names to `silu` or `sigmoid`."""
  aliases = {"silu": "silu", "swish": "silu", "sigmoid": "sigmoid"}
  if name not in aliases:
    raise ValueError(f"Unsupported GDN output gate activation: {name}")
  return aliases[name]


class Qwen4ExpRMSNormGated(nn.Module):
  """Gated RMSNorm supporting both `silu` and `sigmoid` output gates."""

  def __init__(
      self,
      hidden_size: int,
      eps: float = 1e-6,
      gate_activation: str = "silu",
  ):
    """Initializes the gated RMSNorm module."""
    super().__init__()
    self.weight = nn.Parameter(torch.ones(hidden_size))
    self.variance_epsilon = float(eps)
    self.hidden_size = int(hidden_size)
    self.gate_activation = _normalize_gate_activation(gate_activation)

  def forward(
      self, hidden_states: torch.Tensor, gate: torch.Tensor
  ) -> torch.Tensor:
    """Applies RMSNorm in fp32 followed by `silu` or `sigmoid` gating."""
    input_dtype = hidden_states.dtype
    scale = (
        self.weight.to(torch.float32)
        if self.weight.dtype != torch.float32
        else self.weight
    )
    normed = normalization.rms_norm_with_hlfb(
        hidden_states.to(torch.float32),
        scale,
        self.variance_epsilon,
        torch.ones(
            (self.hidden_size,),
            dtype=torch.float32,
            device=hidden_states.device,
        ),
    )
    gate_f32 = gate.to(torch.float32)
    if self.gate_activation == "sigmoid":
      gated = normed * torch.sigmoid(gate_f32)
    else:
      gated = normed * F.silu(gate_f32)
    return gated.to(input_dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
  """Rotates half the hidden dims of `x`."""
  half = x.shape[-1] // 2
  return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rotary_pos_emb_single(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int | None = 1,
) -> torch.Tensor:
  """Applies partial or full Rotary Position Embedding to a 3D or 4D tensor."""
  if unsqueeze_dim is not None:
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
  rotary_dim = cos.shape[-1]
  x_rot, x_pass = x[..., :rotary_dim], x[..., rotary_dim:]
  x_rot = ((x_rot * cos) + (rotate_half(x_rot) * sin)).to(x.dtype)
  return torch.cat([x_rot, x_pass], dim=-1)


def apply_rotary_pos_emb(
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Applies Rotary Position Embedding to query and key tensors."""
  return (
      apply_rotary_pos_emb_single(query, cos, sin, unsqueeze_dim=unsqueeze_dim),
      apply_rotary_pos_emb_single(key, cos, sin, unsqueeze_dim=unsqueeze_dim),
  )


class Qwen4ExpStaticRotaryEmbedding(nn.Module):
  """Static 1D Rotary Embedding for Qwen4-Exp text models.

  Computes `(cos, sin)` via a 3-stage radix-256 angle-addition lookup table
  using `int32` index decomposition and two complex multiplications. All
  floating-point intermediates stay bounded in `[-2, 2]`, avoiding FP16
  precision loss (>2,048) and overflow to `+inf`/`NaN` (>=65,505) when
  non-composite ops run in FP16 on GPU.
  """

  _RADIX: int = 256
  _RADIX_SQ: int = 256 * 256
  _MIN_RADIX2_SIZE: int = 64
  _MAX_RADIX2_SIZE: int = 4096

  inv_freq: torch.Tensor
  cos_0: torch.Tensor
  sin_0: torch.Tensor
  cos_1: torch.Tensor
  sin_1: torch.Tensor
  cos_2: torch.Tensor
  sin_2: torch.Tensor

  def __init__(self, config: Any, device: torch.device | None = None):
    """Initializes rotary inverse-frequency and radix-256 cos/sin buffers."""
    super().__init__()
    config = unwrap_config(config)
    self.config = config
    rope_params = getattr(config, "rope_parameters", None) or {}
    base = float(rope_params.get("rope_theta", 1000000.0))
    partial_factor = float(rope_params.get("partial_rotary_factor", 1.0))
    head_dim = getattr(config, "head_dim", None) or (
        config.hidden_size // config.num_attention_heads
    )
    dim = int(head_dim * partial_factor)
    self.attention_scaling = 1.0

    inv_freq_f64 = 1.0 / (
        base
        ** (torch.arange(0, dim, 2, dtype=torch.float64, device=device) / dim)
    )
    self.register_buffer(
        "inv_freq", inv_freq_f64.to(torch.float32), persistent=False
    )

    # Size the third table to cover at least 4M tokens (64 * 65536 = 4,194,304)
    # and round up to a multiple of 64 so table dimensions are never prime and
    # cannot collide with `--qsa_dynamic_blocks` context magic numbers.
    max_pos = int(getattr(config, "max_position_embeddings", 0) or 0)
    needed_n2 = math.ceil(max_pos / self._RADIX_SQ) if max_pos > 0 else 0
    rounded_n2 = (
        (max(self._MIN_RADIX2_SIZE, needed_n2) + self._MIN_RADIX2_SIZE - 1)
        // self._MIN_RADIX2_SIZE
    ) * self._MIN_RADIX2_SIZE
    self._radix2_size = min(self._MAX_RADIX2_SIZE, rounded_n2)

    d0_angles = torch.arange(
        self._RADIX, dtype=torch.float64, device=device
    ).unsqueeze(-1) * inv_freq_f64.unsqueeze(0)
    d1_angles = (
        torch.arange(self._RADIX, dtype=torch.float64, device=device)
        * float(self._RADIX)
    ).unsqueeze(-1) * inv_freq_f64.unsqueeze(0)
    d2_angles = (
        torch.arange(self._radix2_size, dtype=torch.float64, device=device)
        * float(self._RADIX_SQ)
    ).unsqueeze(-1) * inv_freq_f64.unsqueeze(0)

    self.register_buffer(
        "cos_0", torch.cos(d0_angles).to(torch.float32), persistent=False
    )
    self.register_buffer(
        "sin_0", torch.sin(d0_angles).to(torch.float32), persistent=False
    )
    self.register_buffer(
        "cos_1", torch.cos(d1_angles).to(torch.float32), persistent=False
    )
    self.register_buffer(
        "sin_1", torch.sin(d1_angles).to(torch.float32), persistent=False
    )
    self.register_buffer(
        "cos_2", torch.cos(d2_angles).to(torch.float32), persistent=False
    )
    self.register_buffer(
        "sin_2", torch.sin(d2_angles).to(torch.float32), persistent=False
    )

  @staticmethod
  def _gather_lut(table: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Looks up rows from `table` via `tfl.gather` (never `embedding_lookup`).

    Using `torch.ops.tfl.gather` directly avoids `F.embedding` ->
    `tfl.embedding_lookup` decomposition, which Qwen4 quantization recipes match
    with `"operation": "EMBEDDING_LOOKUP"` (INT4 blockwise-32) and would both
    destroy LUT precision and split GPU partitions.
    """
    return torch.ops.tfl.gather(table, indices.reshape(-1), 0).reshape(
        *indices.shape, -1
    )

  def forward(
      self, x: torch.Tensor, position_ids: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Computes `(cos, sin)` rotary embeddings for `position_ids`."""
    if position_ids.ndim == 4:
      position_ids = position_ids[0, 0]
    elif position_ids.ndim == 3:
      position_ids = position_ids[0]
    elif position_ids.ndim == 1:
      position_ids = position_ids.unsqueeze(0)

    pos = torch.clamp(position_ids.to(torch.int32), min=0)
    d0 = pos % self._RADIX
    p1 = torch.div(pos, self._RADIX, rounding_mode="floor")
    d1 = p1 % self._RADIX
    d2 = torch.div(p1, self._RADIX, rounding_mode="floor") % self._radix2_size

    c0 = self._gather_lut(self.cos_0, d0)
    s0 = self._gather_lut(self.sin_0, d0)
    c1 = self._gather_lut(self.cos_1, d1)
    s1 = self._gather_lut(self.sin_1, d1)
    c2 = self._gather_lut(self.cos_2, d2)
    s2 = self._gather_lut(self.sin_2, d2)

    c01 = c0 * c1 - s0 * s1
    s01 = s0 * c1 + c0 * s1
    c = c01 * c2 - s01 * s2
    s = s01 * c2 + c01 * s2

    cos = torch.cat((c, c), dim=-1)
    sin = torch.cat((s, s), dim=-1)
    if self.attention_scaling != 1.0:
      cos = cos * self.attention_scaling
      sin = sin * self.attention_scaling
    return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


def _inject_streams_grouped(
    hidden_states: torch.Tensor, injection_weights: torch.Tensor
) -> torch.Tensor:
  """Broadcasts a sub-layer output into `[B*S, hc_count, hidden_size]`."""
  batch_size, seq_len, hidden = hidden_states.shape
  hc_count = injection_weights.shape[-1]
  h_3d = hidden_states.reshape(batch_size * seq_len, 1, hidden)
  w_3d = injection_weights.reshape(batch_size * seq_len, hc_count, 1)
  return h_3d * w_3d


class Qwen4ExpStaticGatedResidual(nn.Module):
  """Static rank <= 4 Hyper-Connection `GatedResidual` block."""

  def __init__(self, config: Qwen4ExpTextConfig, use_combine: bool = True):
    """Initializes the Hyper-Connection residual mixer."""
    super().__init__()
    self.hc_count = config.hc_count
    self.hidden_size = config.hidden_size
    hc_hidden_size = self.hc_count * self.hidden_size
    self.hc_norm = Qwen4ExpTextRMSNorm(
        hc_hidden_size, group_size=self.hidden_size, eps=config.rms_norm_eps
    )
    self.input_mix_weight_down = nn.Linear(
        hc_hidden_size, config.hc_lowrank, bias=False
    )
    self.input_mix_weight_up = nn.Linear(
        config.hc_lowrank, hc_hidden_size, bias=False
    )
    self.block_inject_weight = (
        nn.Linear(hc_hidden_size, self.hc_count, bias=False)
        if use_combine
        else None
    )
    self.hc_lowrank = config.hc_lowrank
    self.rms_norm_eps = config.rms_norm_eps
    # Optional fused `[input_mix_weight_down | block_inject_weight]`
    # projection, see `fuse_down_inject`.
    self.input_mix_down_inject: nn.Linear | None = None
    # Emits `odml.hc_*` composites on flat `[B, S, hc * D]` streams (see
    # `hc_composites.py`); set by `patch.apply_qwen4_exp_model_patches`.
    self.use_hc_composites = False
    # Set by `prequant_export` when `1.0 / hc_count` is folded directly into
    # the pre-quantized down-projection scales (matching float-export folding).
    self.hc_down_scale_folded = False

  def fuse_down_inject(self) -> None:
    """Fuses the down and inject projections into `input_mix_down_inject`.

    Both read the same normalized streams, so one `[lowrank + hc, hc * D]`
    matmul replaces a large and a 4-row matmul. Per-output-channel int8 scales
    keep the quantized result identical to quantizing them separately. Call
    after the weights are loaded (or on meta weights for Converter V2, which
    streams the fused tensor through `FusedWeightSpec`).
    """
    if (
        self.block_inject_weight is None
        or getattr(self, "input_mix_down_inject", None) is not None
    ):
      return
    weight = torch.cat(
        [self.input_mix_weight_down.weight, self.block_inject_weight.weight],
        dim=0,
    )
    fused = nn.Linear(
        weight.shape[1],
        weight.shape[0],
        bias=False,
        device=weight.device,
        dtype=weight.dtype,
    )
    fused.weight = nn.Parameter(weight, requires_grad=False)
    self.input_mix_down_inject = fused

  def _norm_scale(self) -> torch.Tensor:
    """Returns the effective `[hc * D]` HC norm scale in fp32."""
    norm = self.hc_norm
    weight = norm.weight.to(torch.float32)
    if type(norm).__name__ == "Qwen4ExpRMSNorm":
      return weight + 1.0 if getattr(norm, "add_unit_offset", False) else weight
    return 1.0 + weight

  def forward_hc_composite(
      self, hyper_input: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor | None, int]:
    """Composite form of `forward` on flat `[B, S, hc * D]` streams.

    Args:
      hyper_input: `[B, S, hc_count * hidden_size]` residual streams.

    Returns:
      `(mixed_input, inject_src, inject_offset)`: the `[B, S, D]` sub-layer
      input, and the tensor / channel offset holding the inject logits (or
      `None` without `block_inject_weight`).
    """
    normed = hc_composites.apply_hc_norm(
        hyper_input, self._norm_scale(), self.hc_count, self.rms_norm_eps
    )
    scale = 1.0 / self.hc_count
    fused = getattr(self, "input_mix_down_inject", None)
    if fused is not None:
      down_inject = fused(normed)
      inject_src, inject_offset = down_inject, self.hc_lowrank
    else:
      down_inject = self.input_mix_weight_down(normed)
      inject_src = (
          self.block_inject_weight(normed)
          if self.block_inject_weight is not None
          else None
      )
      inject_offset = 0
    swish = hc_composites.apply_hc_scaled_swish_slice(
        down_inject, self.hc_lowrank, scale
    )
    up_logits = self.input_mix_weight_up(swish)
    mixed = hc_composites.apply_hc_mix_mean(up_logits, normed, self.hc_count)
    return mixed, inject_src, inject_offset

  def inject_hc_composite(
      self,
      hyper_input: torch.Tensor,
      sub_out: torch.Tensor,
      inject_src: torch.Tensor,
      inject_offset: int,
  ) -> torch.Tensor:
    """Adds `sub_out` gated per stream to flat `[B, S, hc * D]` streams."""
    return hc_composites.apply_hc_inject_add(
        hyper_input,
        sub_out,
        inject_src,
        self.hc_count,
        inject_offset,
        1.0 / self.hc_count,
    )

  def forward(
      self,
      hyper_input: torch.Tensor,
      batch_size: int | None = None,
      seq_len: int | None = None,
  ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mixes `hc_count` streams into `hidden_size` and computes inject gates."""
    already_grouped = hyper_input.shape[-1] == self.hidden_size
    if already_grouped:
      if batch_size is None or seq_len is None:
        raise ValueError(
            "batch_size and seq_len are required for grouped hyper_input."
        )
      hyper_input_grouped = hyper_input
    else:
      batch_size, seq_len, _ = hyper_input.shape
      hyper_input_grouped = hyper_input.reshape(
          batch_size * seq_len, self.hc_count, self.hidden_size
      )
    flat_shape = (batch_size, seq_len, self.hc_count * self.hidden_size)
    if type(self.hc_norm).__name__ == "Qwen4ExpRMSNorm":
      hyper_input_normed = self.hc_norm(hyper_input_grouped).reshape(flat_shape)
    else:
      hyper_input_normed = self.hc_norm(hyper_input_grouped.reshape(flat_shape))
    scale = 1.0 / self.hc_count
    # `down(n / hc) == down(n) / hc` (bias-free). Scaling after the FCs keeps
    # each scale in a single-consumer elementwise chain the GPU delegate can
    # fuse into the FC, instead of a separate pass over the shared `normed`.
    fused = getattr(self, "input_mix_down_inject", None)
    if fused is not None:
      down_inject = fused(hyper_input_normed)
      if not self.hc_down_scale_folded:
        down_inject = down_inject * scale
      down_out = down_inject[..., : self.hc_lowrank]
      inject_logits = down_inject[..., self.hc_lowrank :]
    else:
      down_out = self.input_mix_weight_down(hyper_input_normed)
      if not self.hc_down_scale_folded:
        down_out = down_out * scale
      inject_logits = (
          self.block_inject_weight(hyper_input_normed) * scale
          if self.block_inject_weight is not None
          else None
      )
    input_mix_weight = F.silu(down_out)
    input_mix_weight = torch.sigmoid(self.input_mix_weight_up(input_mix_weight))
    mixed = input_mix_weight * hyper_input_normed
    mixed_input = mixed.reshape(
        batch_size, seq_len, self.hc_count, self.hidden_size
    ).mean(dim=2)
    if self.block_inject_weight is None:
      return mixed_input
    assert inject_logits is not None
    injection_weights = 2.0 * torch.sigmoid(inject_logits)
    residual_out = hyper_input_grouped if already_grouped else hyper_input
    return mixed_input, residual_out, injection_weights


def _is_context_magic_number(value: int) -> bool:
  """Returns whether `value` is a prime >= 11 (a LiteRT magic number)."""
  if value < 11 or value % 2 == 0:
    return False
  divisor = 3
  while divisor * divisor <= value:
    if value % divisor == 0:
      return False
    divisor += 2
  return True


class Qwen4ExpStaticQSAIndexer(nn.Module):
  """Static-shape Qwen Sparse Attention (QSA) Indexer (strictly rank <= 4)."""

  def __init__(self, config: Any, layer_idx: int):
    """Initializes the QSA block-pooling indexer."""
    super().__init__()
    self.config = config
    self.layer_idx = layer_idx
    qsa_fields = (
        "indexer_n_heads",
        "indexer_kv_heads",
        "indexer_head_dim",
        "indexer_budget",
        "indexer_compress_ratio",
    )
    missing = [f for f in qsa_fields if getattr(config, f, None) is None]
    if missing:
      raise ValueError(f"QSA indexer config is missing fields: {missing}")
    self.index_n_heads = int(config.indexer_n_heads)
    self.index_kv_heads = int(config.indexer_kv_heads)
    self.index_head_dim = int(config.indexer_head_dim)
    self.token_budget = int(config.indexer_budget)
    self.compress_ratio = int(config.indexer_compress_ratio)
    self.block_topk = self.token_budget // self.compress_ratio
    self.index_qk_proj = nn.Linear(
        config.hidden_size,
        (self.index_n_heads + self.index_kv_heads) * self.index_head_dim,
        bias=False,
    )
    self.q_layernorm = Qwen4ExpTextRMSNorm(
        self.index_head_dim, eps=config.rms_norm_eps
    )
    self.k_layernorm = Qwen4ExpTextRMSNorm(
        self.index_head_dim, eps=config.rms_norm_eps
    )
    self.rotary_emb = Qwen4ExpStaticRotaryEmbedding(config=config)

  def forward(
      self,
      hidden_states: torch.Tensor,
      position_embeddings: tuple[torch.Tensor, torch.Tensor],
      attention_mask: torch.Tensor | None,
      past_key_values: Any = None,
      block_position_embeddings: (
          tuple[torch.Tensor, torch.Tensor] | None
      ) = None,
  ) -> torch.Tensor | None:
    """Returns an additive/boolean sparse token mask, or `None` in Regime A."""
    if getattr(self, "disable_indexer", False) or attention_mask is None:
      return None

    kv_length = attention_mask.shape[-1]
    has_indexer_cache = False
    if past_key_values is not None and hasattr(past_key_values, "layers"):
      if self.layer_idx < len(past_key_values.layers):
        layer_cache = past_key_values.layers[self.layer_idx]
        if getattr(layer_cache, "indexer_keys", None) is not None:
          has_indexer_cache = True
        elif type(past_key_values).__name__ == "DynamicCache":
          has_indexer_cache = True

    if (
        past_key_values is not None
        and hasattr(past_key_values, "update_indexer")
        and not has_indexer_cache
    ):
      return None
    if kv_length <= self.token_budget and not has_indexer_cache:
      return None

    batch_size, seq_length, _ = hidden_states.shape
    full_cos, full_sin = position_embeddings
    current_cos = full_cos[:, -seq_length:, :]
    current_sin = full_sin[:, -seq_length:, :]

    qk = self.index_qk_proj(hidden_states)
    query, token_k = torch.split(
        qk,
        [
            self.index_n_heads * self.index_head_dim,
            self.index_kv_heads * self.index_head_dim,
        ],
        dim=-1,
    )
    query = query.reshape(
        batch_size, seq_length, self.index_n_heads, self.index_head_dim
    )
    raw_keys = token_k.reshape(batch_size, seq_length, self.index_head_dim)
    query = self.q_layernorm(query)
    query = apply_rotary_pos_emb_single(
        query, cos=current_cos, sin=current_sin, unsqueeze_dim=2
    )

    if past_key_values is not None and hasattr(
        past_key_values, "update_indexer"
    ):
      raw_keys = past_key_values.update_indexer(raw_keys, self.layer_idx)
      if raw_keys is None:
        return None

    total_kv_len = int(raw_keys.shape[1])
    if total_kv_len <= self.token_budget:
      return None

    max_blocks = total_kv_len // self.compress_ratio
    if max_blocks <= self.block_topk:
      return None

    block_tokens = int(max_blocks * self.compress_ratio)
    key_groups = raw_keys[:, :block_tokens, :].reshape(
        batch_size, max_blocks, self.compress_ratio, self.index_head_dim
    )
    pooled_keys = key_groups.float().mean(dim=2).to(hidden_states.dtype)
    pooled_keys = self.k_layernorm(pooled_keys)

    if (
        block_position_embeddings is not None
        and block_position_embeddings[0].shape[0] == batch_size
        and block_position_embeddings[0].shape[1] == max_blocks
    ):
      block_cos, block_sin = block_position_embeddings
      if block_cos.dtype != pooled_keys.dtype:
        block_cos = block_cos.to(dtype=pooled_keys.dtype)
        block_sin = block_sin.to(dtype=pooled_keys.dtype)
    else:
      block_starts = torch.arange(
          0,
          block_tokens,
          int(self.compress_ratio),
          device=hidden_states.device,
          dtype=torch.int32,
      ).unsqueeze(0)
      if batch_size > 1:
        block_starts = torch.cat([block_starts] * batch_size, dim=0)
      block_cos, block_sin = self.rotary_emb(pooled_keys, block_starts)
    block_key_states = apply_rotary_pos_emb_single(
        pooled_keys,
        cos=block_cos,
        sin=block_sin,
        unsqueeze_dim=None,
    )

    q_flat = query.float().reshape(
        batch_size, seq_length * self.index_n_heads, self.index_head_dim
    )
    raw_scores = torch.bmm(q_flat, block_key_states.float().transpose(1, 2))
    raw_scores = raw_scores.reshape(
        batch_size, seq_length, self.index_n_heads, max_blocks
    )
    scores = torch.relu(raw_scores).sum(dim=2) * (
        1.0 / math.sqrt(float(self.index_head_dim))
    )

    vis_full = (
        attention_mask
        if attention_mask.dtype == torch.bool
        else torch.eq(attention_mask, 0)
    )
    if vis_full.shape[0] != batch_size:
      vis_full = vis_full.expand(batch_size, -1, -1, -1)
    vis_blocks = vis_full[:, 0, :, :block_tokens].reshape(
        batch_size, seq_length, max_blocks, self.compress_ratio
    )
    block_complete = vis_blocks.all(dim=-1)

    masked_scores = torch.where(
        block_complete,
        scores,
        torch.full_like(scores, -1e4),
    )
    k_blocks = min(self.block_topk, max_blocks)
    if (
        seq_length * max_blocks * max_blocks <= RANK_SELECT_MAX_ELEMENTS
        and max_blocks <= RANK_SELECT_MAX_BLOCKS
    ):
      higher = masked_scores.unsqueeze(-2) > masked_scores.unsqueeze(-1)
      rank = higher.to(torch.float32).sum(dim=-1)
      block_selected = rank < float(k_blocks)
    else:
      topk_values, topk_indices = masked_scores.topk(k_blocks, dim=-1)
      kth_score = topk_values.amin(dim=-1, keepdim=True)
      idx_nonneg = (
          topk_indices.to(torch.int32)
          .to(masked_scores.dtype)
          .amin(dim=-1, keepdim=True)
      )
      kth_score = kth_score + F.relu(-idx_nonneg)
      block_selected = masked_scores >= kth_score

    block_keep = block_selected | (~block_complete)
    token_keep = torch.cat(
        [block_keep.unsqueeze(-1)] * self.compress_ratio, dim=-1
    ).reshape(batch_size, seq_length, block_tokens)
    if total_kv_len > block_tokens:
      rem = total_kv_len - block_tokens
      token_keep = F.pad(token_keep, (0, rem), value=True)

    selected_token_mask_bool = vis_full & token_keep.unsqueeze(1)
    if attention_mask.is_floating_point():
      unselected_visible = vis_full & (~selected_token_mask_bool)
      return torch.where(
          unselected_visible,
          torch.full_like(attention_mask, -1e4),
          torch.zeros_like(attention_mask),
      )
    return selected_token_mask_bool

  def forward_composites(
      self,
      hidden_states: torch.Tensor,
      position_embeddings: tuple[torch.Tensor, torch.Tensor],
      attention_mask: torch.Tensor | None,
      past_key_values: Any,
      block_position_embeddings: (
          tuple[torch.Tensor, torch.Tensor] | None
      ) = None,
  ) -> torch.Tensor:
    """Updates QSA ring/block caches via `odml.qsa_indexer_update`."""
    assert attention_mask is not None
    layer_cache = past_key_values.layers[self.layer_idx]
    ring_k = layer_cache.indexer_ring_k
    block_k_pool = layer_cache.indexer_block_k

    batch_size, seq_length, _ = hidden_states.shape
    full_cos, full_sin = position_embeddings
    current_cos = full_cos[:, -seq_length:, :]
    current_sin = full_sin[:, -seq_length:, :]

    qk = self.index_qk_proj(hidden_states)
    query, token_k = torch.split(
        qk,
        [
            self.index_n_heads * self.index_head_dim,
            self.index_kv_heads * self.index_head_dim,
        ],
        dim=-1,
    )
    query = query.reshape(
        batch_size, seq_length, self.index_n_heads, self.index_head_dim
    )
    k_idx_new = token_k.reshape(batch_size, seq_length, self.index_head_dim)
    query = self.q_layernorm(query)
    query = apply_rotary_pos_emb_single(
        query, cos=current_cos, sin=current_sin, unsqueeze_dim=2
    )

    max_blocks = block_k_pool.shape[1]
    cache_kwargs = layer_cache.get_cache_runtime_args()
    cache_pos = cache_kwargs.get("cache_position")
    if cache_pos is None:
      start_pos = torch.zeros(
          (1,), dtype=torch.int32, device=hidden_states.device
      )
    else:
      start_pos = cache_pos.reshape(-1)[:1].to(torch.int32)

    if (
        block_position_embeddings is not None
        and block_position_embeddings[0].shape[0] == 1
        and block_position_embeddings[0].shape[1] == max_blocks
    ):
      block_cos, block_sin = block_position_embeddings
      if block_cos.dtype != k_idx_new.dtype:
        block_cos = block_cos.to(dtype=k_idx_new.dtype)
        block_sin = block_sin.to(dtype=k_idx_new.dtype)
    else:
      block_starts = torch.arange(
          0,
          max_blocks * self.compress_ratio,
          int(self.compress_ratio),
          device=hidden_states.device,
          dtype=torch.int32,
      ).unsqueeze(0)
      if _is_context_magic_number(max_blocks):
        # A prime block count is a context magic number that LiteRT resizes at
        # load time (`--qsa_dynamic_blocks`). Keep the block RoPE tables out of
        # constant folding (`start_pos` is never negative, so this adds 0): GPU
        # delegates require a constant buffer to match its shape, and the resize
        # only shrinks the shape.
        block_starts = block_starts + torch.clamp(start_pos, max=0).view(1, 1)
      block_cos, block_sin = self.rotary_emb(k_idx_new, block_starts)

    norm = self.k_layernorm
    raw_norm_w = norm.weight.to(torch.float32)
    if type(norm).__name__ == "Qwen4ExpRMSNorm":
      eff_norm_w = (
          raw_norm_w + 1.0
          if getattr(norm, "add_unit_offset", False)
          else raw_norm_w
      )
    else:
      eff_norm_w = 1.0 + raw_norm_w
    if ring_k.is_floating_point() and query.dtype != ring_k.dtype:
      query = query.to(ring_k.dtype)
    if ring_k.is_floating_point() and k_idx_new.dtype != ring_k.dtype:
      k_idx_new = k_idx_new.to(ring_k.dtype)
    k_norm_weight = eff_norm_w.to(torch.float32)

    step_sink = getattr(self, "_step_state_sink", None)
    if step_sink is not None and seq_length > 1:
      step_sink[f"idx_ring_k_{self.layer_idx}"] = qsa_ring_step_states(
          ring_k, k_idx_new, start_pos, self.compress_ratio
      )

    topk_block_indices, new_ring_k, new_block_k = (
        qsa_composites.apply_qsa_indexer_update(
            q_idx=query,
            k_idx_new=k_idx_new,
            ring_k=ring_k,
            block_k_pool=block_k_pool,
            k_norm_weight=k_norm_weight,
            block_cos=block_cos,
            block_sin=block_sin,
            start_pos=start_pos,
            attention_mask=attention_mask,
            compress_ratio=self.compress_ratio,
            block_topk=self.block_topk,
            rms_norm_eps=float(self.k_layernorm.eps),
        )
    )
    layer_cache.indexer_ring_k = new_ring_k
    layer_cache.indexer_block_k = new_block_k
    return topk_block_indices


class Qwen4ExpStaticAttention(nn.Module):
  """Static Qwen4-Exp attention with gated query projection, QK-Norm, & QSA."""

  def __init__(self, config: Qwen4ExpTextConfig, layer_idx: int):
    """Initializes the static Qwen4-Exp attention layer."""
    super().__init__()
    self.config = config
    self.layer_idx = layer_idx
    self.head_dim = getattr(
        config, "head_dim", config.hidden_size // config.num_attention_heads
    )
    self.num_heads = config.num_attention_heads
    self.num_key_value_heads = config.num_key_value_heads
    self.num_key_value_groups = (
        config.num_attention_heads // config.num_key_value_heads
    )
    self.scaling = self.head_dim**-0.5
    self.attention_dropout = config.attention_dropout
    self.is_causal = True
    self.q_proj = nn.Linear(
        config.hidden_size,
        config.num_attention_heads * self.head_dim * 2,
        bias=config.attention_bias,
    )
    self.k_proj = nn.Linear(
        config.hidden_size,
        config.num_key_value_heads * self.head_dim,
        bias=config.attention_bias,
    )
    self.v_proj = nn.Linear(
        config.hidden_size,
        config.num_key_value_heads * self.head_dim,
        bias=config.attention_bias,
    )
    self.o_proj = nn.Linear(
        config.num_attention_heads * self.head_dim,
        config.hidden_size,
        bias=config.attention_bias,
    )
    self.q_norm = Qwen4ExpTextRMSNorm(self.head_dim, eps=config.rms_norm_eps)
    self.k_norm = Qwen4ExpTextRMSNorm(self.head_dim, eps=config.rms_norm_eps)
    self.indexer = Qwen4ExpStaticQSAIndexer(config, layer_idx)

  def forward(
      self,
      hidden_states: torch.Tensor,
      position_embeddings: tuple[torch.Tensor, torch.Tensor],
      attention_mask: torch.Tensor | None = None,
      past_key_values: Any = None,
      block_position_embeddings: (
          tuple[torch.Tensor, torch.Tensor] | None
      ) = None,
      **kwargs: Any,
  ) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Computes gated multi-head attention with optional QSA token selection."""
    use_qsa_composites = False
    layer_cache = None
    if past_key_values is not None and hasattr(past_key_values, "layers"):
      if self.layer_idx < len(past_key_values.layers):
        layer_cache = past_key_values.layers[self.layer_idx]
        if (
            getattr(layer_cache, "indexer_ring_k", None) is not None
            and getattr(layer_cache, "indexer_block_k", None) is not None
            and not getattr(self.indexer, "disable_indexer", False)
            and attention_mask is not None
        ):
          use_qsa_composites = True

    topk_block_indices = None
    if use_qsa_composites:
      topk_block_indices = self.indexer.forward_composites(
          hidden_states,
          position_embeddings,
          attention_mask,
          past_key_values,
          block_position_embeddings=block_position_embeddings,
      )
    else:
      selected_token_mask = self.indexer(
          hidden_states,
          position_embeddings,
          attention_mask,
          past_key_values,
          block_position_embeddings=block_position_embeddings,
      )
      if selected_token_mask is not None and attention_mask is not None:
        kwargs["sdpa_is_causal"] = False
        if attention_mask.is_floating_point():
          attention_mask = attention_mask + selected_token_mask
        else:
          attention_mask = attention_mask & selected_token_mask

    seq_len = hidden_states.shape[1]
    cos, sin = position_embeddings
    cos = cos[:, -seq_len:, :]
    sin = sin[:, -seq_len:, :]

    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    query_states, gate = torch.chunk(
        self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2),
        2,
        dim=-1,
    )
    gate = gate.reshape(*input_shape, -1)

    query_states = self.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
    key_states = self.k_norm(
        self.k_proj(hidden_states).view(hidden_shape)
    ).transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    query_states, key_states = apply_rotary_pos_emb(
        query_states, key_states, cos, sin
    )

    if past_key_values is not None:
      key_states, value_states = past_key_values.update(
          key_states, value_states, self.layer_idx
      )
      uses_gpu_sdpa = bool(
          kwargs.get("apply_gpu_composites", False)
          or kwargs.get("use_sdpa_composite", False)
          or kwargs.get("sdpa_use_composite", False)
      )
      if (
          not uses_gpu_sdpa
          and isinstance(key_states, torch.Tensor)
          and key_states.dtype != query_states.dtype
      ):
        key_states = key_states.to(query_states.dtype)
        value_states = value_states.to(query_states.dtype)
      elif (
          uses_gpu_sdpa
          and kwargs.get("sdpa_query_in_cache_dtype", True)
          and isinstance(key_states, torch.Tensor)
          and key_states.is_floating_point()
          and key_states.dtype != query_states.dtype
      ):
        # Keep Q, K and V in one dtype at the `odml.sdpa_transposed` boundary
        # (e.g. an fp16 KV cache with fp32 activations). A mixed boundary makes
        # the ML Drift decomposed SDPA convert the cache to fp32 runtime
        # weights, which fails Metal shader compilation for head_dim > 128.
        query_states = query_states.to(key_states.dtype)

    if use_qsa_composites and topk_block_indices is not None:
      assert layer_cache is not None and attention_mask is not None
      attn_output = qsa_composites.apply_sparse_sdpa_transposed(
          query=query_states,
          key_cache=key_states,
          value_cache=value_states,
          topk_block_indices=topk_block_indices,
          attention_mask=attention_mask,
          compress_ratio=self.indexer.compress_ratio,
          block_topk=self.indexer.block_topk,
          scale=self.scaling,
          k_ts_idx=int(getattr(layer_cache, "k_ts_idx", 2)),
          v_ts_idx=int(getattr(layer_cache, "v_ts_idx", 3)),
          scale_k=getattr(layer_cache, "kv_scale_k", None),
          scale_v=getattr(layer_cache, "kv_scale_v", None),
          k_bits=int(getattr(layer_cache, "kv_k_bits", 8)),
          v_bits=int(getattr(layer_cache, "kv_v_bits", 8)),
      )
      attn_weights = None
    else:
      attn_impl = getattr(self.config, "_attn_implementation", "eager")
      attention_interface = get_attention_interface(attn_impl)
      attn_output, attn_weights = attention_interface(
          self,
          query_states,
          key_states,
          value_states,
          attention_mask,
          dropout=0.0 if not self.training else self.attention_dropout,
          scaling=self.scaling,
          **kwargs,
      )

    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = attn_output * torch.sigmoid(gate)
    attn_output = self.o_proj(attn_output)
    return attn_output, attn_weights


class Qwen4ExpStaticExperts(nn.Module):
  """Static-shape MoE experts without dynamic `.nonzero()` or `index_add_`."""

  def __init__(self, config: Qwen4ExpTextConfig):
    """Initializes the stacked expert parameters."""
    super().__init__()
    self.config = config
    self.num_experts = config.num_experts
    self.hidden_dim = config.hidden_size
    self.intermediate_dim = config.moe_intermediate_size
    self.act_fn = activations.ACT2FN[config.hidden_act]
    if getattr(config, "pre_flatten_moe_experts", False) and getattr(
        config, "use_custom_moe_op", True
    ):
      # Expert weights stored directly in the `moe` custom-op layout
      # (`[out, experts, 1, in]`, see `moe.flatten_expert_weight`) and filled
      # pre-permuted by the weights loader. Without this, every exported
      # signature materializes its own permuted copy of all expert weights in
      # the converter (about 0.6x of the float params per signature).
      self.flattened_gate_weight = nn.Parameter(
          torch.empty(
              self.intermediate_dim, self.num_experts, 1, self.hidden_dim
          )
      )
      self.flattened_ff1_weight = nn.Parameter(
          torch.empty(
              self.intermediate_dim, self.num_experts, 1, self.hidden_dim
          )
      )
      self.flattened_linear_weight = nn.Parameter(
          torch.empty(
              self.hidden_dim, self.num_experts, 1, self.intermediate_dim
          )
      )
      if not self.flattened_gate_weight.is_meta:
        init_std = float(getattr(config, "initializer_range", 0.02))
        for p in (
            self.flattened_gate_weight,
            self.flattened_ff1_weight,
            self.flattened_linear_weight,
        ):
          nn.init.normal_(p, mean=0.0, std=init_std)
      return
    self.gate_up_proj = nn.Parameter(
        torch.empty(
            self.num_experts, 2 * self.intermediate_dim, self.hidden_dim
        )
    )
    self.down_proj = nn.Parameter(
        torch.empty(self.num_experts, self.hidden_dim, self.intermediate_dim)
    )
    if not self.gate_up_proj.is_meta:
      init_std = float(getattr(config, "initializer_range", 0.02))
      nn.init.normal_(self.gate_up_proj, mean=0.0, std=init_std)
      nn.init.normal_(self.down_proj, mean=0.0, std=init_std)

  def forward(
      self,
      hidden_states: torch.Tensor,
      top_k_index: torch.Tensor,
      top_k_weights: torch.Tensor,
  ) -> torch.Tensor:
    """Computes static masked sum over all `num_experts` SwiGLU experts."""
    final_hidden_states = torch.zeros_like(hidden_states)
    top_k_index_i32 = top_k_index.to(torch.int32)
    use_pre_split = hasattr(self, "split_gate_up_proj") and hasattr(
        self, "split_down_proj"
    )
    if getattr(self.config, "use_custom_moe_op", True) and not use_pre_split:
      return moe.litert_moe_experts_forward(
          self, hidden_states, top_k_index, top_k_weights
      )

    for expert_idx in range(self.num_experts):
      expert_mask = top_k_index_i32 == expert_idx
      expert_weight = (expert_mask.to(hidden_states.dtype) * top_k_weights).sum(
          dim=-1, keepdim=True
      )
      if use_pre_split:
        gate_up_w = self.split_gate_up_proj[expert_idx]
        down_w = self.split_down_proj[expert_idx]
      else:
        gate_up_w = self.gate_up_proj[expert_idx]
        down_w = self.down_proj[expert_idx]
      gate_up_out = F.linear(hidden_states, gate_up_w)
      gate, up = gate_up_out.chunk(2, dim=-1)
      expert_out = F.linear(self.act_fn(gate) * up, down_w)
      final_hidden_states = final_hidden_states + expert_out * expert_weight

    return final_hidden_states


class Qwen4ExpStaticTopKRouter(nn.Module):
  """Static Top-K MoE router returning int32 expert indices."""

  def __init__(self, config: Qwen4ExpTextConfig):
    """Initializes the router projection."""
    super().__init__()
    self.top_k = config.num_experts_per_tok
    self.num_experts = config.num_experts
    self.norm_topk_prob = config.norm_topk_prob
    self.hidden_dim = config.hidden_size
    self.weight = nn.Parameter(torch.zeros(self.num_experts, self.hidden_dim))

  def forward(
      self, hidden_states: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Computes router logits, normalized top-k weights, and int32 indices."""
    router_logits = F.linear(hidden_states, self.weight)
    router_probs = F.softmax(router_logits, dtype=torch.float32, dim=-1)
    router_top_value, router_indices = torch.topk(
        router_probs, self.top_k, dim=-1
    )
    if self.norm_topk_prob:
      router_top_value = router_top_value / router_top_value.sum(
          dim=-1, keepdim=True
      )
    router_scores = router_top_value.to(router_logits.dtype)
    return router_logits, router_scores, router_indices.to(torch.int32)


class Qwen4ExpStaticSparseMoeBlock(nn.Module):
  """Static Sparse MoE block with routed experts and gated shared expert."""

  def __init__(self, config: Qwen4ExpTextConfig):
    """Initializes the MoE router, routed experts, and shared expert."""
    super().__init__()
    self.gate = Qwen4ExpStaticTopKRouter(config)
    self.experts = Qwen4ExpStaticExperts(config)
    self.shared_expert = Qwen4ExpTextMLP(
        config, intermediate_size=config.shared_expert_intermediate_size
    )
    self.shared_expert_gate = nn.Linear(config.hidden_size, 1, bias=False)

  def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """Computes routed expert sum plus gated shared expert output."""
    shared_expert_output = self.shared_expert(hidden_states)
    _, routing_weights, selected_experts = self.gate(hidden_states)
    expert_output = self.experts(
        hidden_states, selected_experts, routing_weights
    )
    # Express 1-output dot product as MUL + SUM to avoid ML Drift WGSL scalar
    # quantization shader codegen issues on out_features == 1.
    gate_logits = (hidden_states * self.shared_expert_gate.weight).sum(
        dim=-1, keepdim=True
    )
    shared_expert_output = torch.sigmoid(gate_logits) * shared_expert_output
    return expert_output + shared_expert_output


_INT32_MAX = 2**31 - 1
PLE_TOKEN_LIMB_DIM = 4


def encode_ple_token_limbs(
    token_ids: torch.Tensor, eos_token_id: int
) -> torch.Tensor:
  """Encodes `token_ids` as 3 signed base-2048 limb deltas from `eos_token_id`.

  Each limb delta lies in `[-2047, 2047]`, which is bit-exact in both `float32`
  and `float16` (`ulp = 1` up to `2048`), and maps `0.0` (zero-initialized
  state buffers in LiteRT-LM) directly to `eos_token_id`. The 4th lane is a
  zero pad so each token occupies one aligned `float4` GPU slice.

  Args:
    token_ids: Integer token IDs `[batch_size, seq_len]`.
    eos_token_id: EOS token ID used for initial context and negative IDs.

  Returns:
    Float32 tensor of shape `[batch_size, seq_len, 4]`.
  """
  tokens_i32 = token_ids.to(torch.int32)
  eos_int = int(eos_token_id)
  is_neg = torch.clamp(-tokens_i32, 0, 1)
  clean_tokens = tokens_i32 * (1 - is_neg) + eos_int * is_neg

  tok_lo = torch.remainder(clean_tokens, 2048)
  tok_mid_hi = torch.div(clean_tokens, 2048, rounding_mode="floor")
  tok_mid = torch.remainder(tok_mid_hi, 2048)
  tok_hi = torch.div(tok_mid_hi, 2048, rounding_mode="floor")

  eos_lo = eos_int % 2048
  eos_mid = (eos_int // 2048) % 2048
  eos_hi = eos_int // (2048 * 2048)

  delta_lo = (tok_lo - eos_lo).to(torch.float32)
  delta_mid = (tok_mid - eos_mid).to(torch.float32)
  delta_hi = (tok_hi - eos_hi).to(torch.float32)
  zero_pad = torch.zeros_like(delta_lo)
  return torch.stack([delta_lo, delta_mid, delta_hi, zero_pad], dim=-1)


def build_ple_hash_bit_tables(
    head_vocab_sizes: list[int],
    head_offsets: list[int],
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:
  """Builds vectorized `int32` bit-weight tables for GPU-compatible PLE hashing.

  ML Drift GPU (`LITERT_CL` / `LITERT_WEBGPU`) rejects `BITWISE_XOR` in
  `ElementwiseOperationParser::IsSupported`, and `rounding_mode="trunc"` lowers
  through `float32` division (`jnp.divide` + `jnp.trunc`) which overflows
  `float16` (`65504`) under `GpuOptions::Precision::kFp16`. Instead, we extract
  the 66 bits of the 6 base-2048 limbs via pure `int32` `DIV` (`rounding_mode=
  "floor"`) + `FLOOR_MOD 2`, compute n-gram bitwise XOR as `(sum of bits) % 2`,
  and reduce the 64-bit signed two's-complement bit vector modulo each head
  prime `P_h` in two 33-bit halves:
  `sum_{k=0..32} bit_k * (2^k mod P_h)` and
  `sum_{k=33..62} bit_k * (2^k mod P_h) + bit_63 * ((-2^63) mod P_h)`.
  Since `P_h < 2^25`, each 33-term sum is `< 33 * 2^25 < 2^31 - 1` (no `int32`
  overflow).

  Args:
    head_vocab_sizes: Prime vocab sizes `P_h` for each of the `ngram_heads`
      heads.
    head_offsets: Cumulative table offsets for each of the `ngram_heads` heads.

  Returns:
    Tuple `(bit_shifts_11, head_moduli, head_offsets_i32, bit_weights_lo,
    bit_weights_hi)` of `int32` tensors with shapes `(1, 1, 1, 11)`,
    `(1, 1, H)`, `(1, 1, H)`, `(1, 1, 33, H)`, and `(1, 1, 33, H)`.
  """
  for modulus in head_vocab_sizes:
    if not 1 < modulus < (1 << 25):
      raise ValueError(f"Unsupported PLE head vocab size {modulus}.")
  num_heads = len(head_vocab_sizes)
  bit_shifts_11 = torch.tensor(
      [1 << b for b in range(11)], dtype=torch.int32
  ).view(1, 1, 1, 11)
  head_moduli = torch.tensor(head_vocab_sizes, dtype=torch.int32).view(
      1, 1, num_heads
  )
  head_offsets_i32 = torch.tensor(head_offsets, dtype=torch.int32).view(
      1, 1, num_heads
  )
  weights_lo_rows = [
      [int((1 << k) % head_vocab_sizes[h]) for h in range(num_heads)]
      for k in range(33)
  ]
  weights_hi_rows = []
  for k in range(33, 66):
    row = []
    for h in range(num_heads):
      p_h = int(head_vocab_sizes[h])
      if k < 63:
        w = (1 << k) % p_h
      elif k == 63:
        # Two's complement sign bit (bit 63) has value `-2^63`.
        w = (-(1 << 63)) % p_h
      else:
        w = 0
      row.append(w)
    weights_hi_rows.append(row)
  bit_weights_lo = torch.tensor(weights_lo_rows, dtype=torch.int32).view(
      1, 1, 33, num_heads
  )
  bit_weights_hi = torch.tensor(weights_hi_rows, dtype=torch.int32).view(
      1, 1, 33, num_heads
  )
  return (
      bit_shifts_11,
      head_moduli,
      head_offsets_i32,
      bit_weights_lo,
      bit_weights_hi,
  )


class Qwen4ExpStaticNGramEmbedding(nn.Module):
  """Static N-Gram embedding for Qwen4-Exp PLE without `torch.cummax`."""

  def __init__(
      self,
      config: Qwen4ExpTextConfig,
      embedding_dim: int,
      layer_idx: int,
      ple_layer_index: int = 0,
  ):
    """Initializes multi-head prime-modulo n-gram embedding tables."""
    super().__init__()
    self.layer_idx = layer_idx
    self.ngram_size = config.ngram_size
    self.context_len = self.ngram_size - 1
    self.heads_per_ngram = config.heads_per_ngram
    self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
    self.ple_layer_index = ple_layer_index
    self.unigram_vocab_size = config.vocab_size
    self.ngram_vocab_size_base = config.ngram_vocab_size_base
    head_dim_per_ngram = embedding_dim // self.ngram_heads
    self.seed = config.seed
    self.eos_token_id = _resolve_eos_token_id(config)

    self.head_vocab_sizes = []
    self.head_offsets = []
    self.total_vocab_size = 0
    for head_idx in range(self.ngram_heads):
      global_head_idx = self.ple_layer_index * self.ngram_heads + head_idx
      size = find_nth_prime_after(
          self.ngram_vocab_size_base - 1, global_head_idx + 1
      )
      self.head_vocab_sizes.append(size)
      self.head_offsets.append(self.total_vocab_size)
      self.total_vocab_size += size

    mult_tensor = build_ple_layer_multipliers(
        self.unigram_vocab_size,
        self.ngram_size,
        self.ple_layer_index,
        self.seed,
    )
    self._layer_multiplier_ints = [int(x) for x in mult_tensor.tolist()]
    self.layer_multipliers = nn.Buffer(mult_tensor)
    self.ngram_heads_vocab_sizes = nn.Buffer(
        torch.tensor(self.head_vocab_sizes, dtype=torch.long)
    )
    self.ngram_heads_offsets = nn.Buffer(
        torch.tensor(self.head_offsets, dtype=torch.long)
    )
    ngram_vocab_divisor = config.make_ngram_vocab_size_divisible_by
    padded_vocab_size = (
        math.ceil(self.total_vocab_size / ngram_vocab_divisor)
        * ngram_vocab_divisor
    )
    # `ple_export_rows` (export option) keeps only the first rows of the table
    # for a low-memory export; `splice_ple` splices the full quantized table
    # into the exported bundle afterwards.
    ple_export_rows = int(getattr(config, "ple_export_rows", 0) or 0)
    if ple_export_rows > 0:
      padded_vocab_size = min(padded_vocab_size, ple_export_rows)
    self.ngram_embedding = nn.Embedding(padded_vocab_size, head_dim_per_ngram)
    self.use_short_conv_composite = bool(
        getattr(config, "use_short_conv_composite", True)
    )
    shift_w_rows = [
        [
            1.0
            if (c // PLE_TOKEN_LIMB_DIM) == (self.ngram_size - 1 - tap)
            else 0.0
            for c in range(PLE_TOKEN_LIMB_DIM * self.ngram_size)
        ]
        for tap in range(self.ngram_size)
    ]
    self.register_buffer(
        "ngram_shift_weight",
        torch.tensor([shift_w_rows], dtype=torch.float32),
        persistent=False,
    )
    (
        bit_shifts_11,
        head_moduli,
        head_offsets_i32,
        bit_weights_lo,
        bit_weights_hi,
    ) = build_ple_hash_bit_tables(self.head_vocab_sizes, self.head_offsets)
    self.register_buffer("bit_shifts_11", bit_shifts_11, persistent=False)
    self.register_buffer("head_moduli", head_moduli, persistent=False)
    self.register_buffer("head_offsets_i32", head_offsets_i32, persistent=False)
    self.register_buffer("bit_weights_lo", bit_weights_lo, persistent=False)
    self.register_buffer("bit_weights_hi", bit_weights_hi, persistent=False)

  def _lookup_from_shifted_tokens(
      self, shifted_tokens: list[torch.Tensor]
  ) -> torch.Tensor:
    """Computes n-gram embeddings from shifted token sequences without BITWISE_XOR."""
    batch_size, seq_len = shifted_tokens[0].shape[:2]
    dev = shifted_tokens[0].device
    pow2 = self.bit_shifts_11.to(device=dev)
    pos_bits: list[torch.Tensor] = []
    for position in range(self.ngram_size):
      tok_i32 = (
          shifted_tokens[position]
          .reshape(batch_size, seq_len, 1)
          .to(torch.int32)
      )
      mult_int = self._layer_multiplier_ints[position]
      limbs_p: list[torch.Tensor] = []
      carry: torch.Tensor | int = 0
      for j in range(5):
        m_j = (mult_int >> (11 * j)) & 0x7FF
        acc = tok_i32 * m_j + carry
        limbs_p.append(torch.remainder(acc, 2048))
        carry = torch.div(acc, 2048, rounding_mode="floor")
      m_5 = (mult_int >> 55) & 0x1FF
      acc_5 = tok_i32 * m_5 + carry
      limbs_p.append(torch.remainder(acc_5, 512))
      limbs_tensor = torch.stack(limbs_p, dim=2)
      bits_66 = torch.remainder(
          torch.div(limbs_tensor, pow2, rounding_mode="floor"), 2
      ).reshape(batch_size, seq_len, 66)
      pos_bits.append(bits_66)

    blocks = []
    for ngram in range(2, self.ngram_size + 1):
      start_idx = (ngram - 2) * self.heads_per_ngram
      end_idx = start_idx + self.heads_per_ngram
      xor_bits = pos_bits[0]
      for position in range(1, ngram):
        xor_bits = xor_bits + pos_bits[position]
      xor_bits = torch.remainder(xor_bits, 2)

      xor_lo = xor_bits[:, :, :33].unsqueeze(-1)
      xor_hi = xor_bits[:, :, 33:66].unsqueeze(-1)
      w_lo = self.bit_weights_lo[:, :, :, start_idx:end_idx].to(device=dev)
      w_hi = self.bit_weights_hi[:, :, :, start_idx:end_idx].to(device=dev)
      p_mod = self.head_moduli[:, :, start_idx:end_idx].to(device=dev)
      offsets = self.head_offsets_i32[:, :, start_idx:end_idx].to(device=dev)
      sum_lo = torch.remainder((xor_lo * w_lo).sum(dim=2), p_mod)
      sum_hi = torch.remainder((xor_hi * w_hi).sum(dim=2), p_mod)
      block_ids = torch.remainder(sum_lo + sum_hi, p_mod) + offsets
      blocks.append(block_ids)

    ngram_ids = torch.cat(blocks, dim=-1).to(torch.int32)
    emb = self.ngram_embedding(
        ngram_ids.to(self.ngram_embedding.weight.device)
    ).to(shifted_tokens[0].device)
    return emb.reshape(batch_size, seq_len, -1)

  def encode_tokens(self, token_ids: torch.Tensor) -> torch.Tensor:
    """Encodes `token_ids` (`[B, S]`) into `[B, S, 4]` float32 limb deltas."""
    return encode_ple_token_limbs(token_ids, self.eos_token_id)

  def lookup_with_prefix(
      self,
      token_ids: torch.Tensor,
      ngrammer_prefix: torch.Tensor,
  ) -> torch.Tensor:
    """Computes n-gram embeddings from `token_ids` and explicit `ngrammer_prefix`."""
    seq_len = token_ids.shape[1]
    tokens_i32 = token_ids.to(torch.int32)
    prefix_i32 = ngrammer_prefix.to(torch.int32)
    clean_tokens = torch.where(
        tokens_i32 < 0,
        torch.full_like(tokens_i32, self.eos_token_id),
        tokens_i32,
    )
    clean_prefix = torch.where(
        prefix_i32 < 0,
        torch.full_like(prefix_i32, self.eos_token_id),
        prefix_i32,
    )
    token_history = torch.cat([clean_prefix, clean_tokens], dim=-1)
    shifted_tokens = [clean_tokens]
    has_eos = torch.zeros_like(clean_tokens, dtype=torch.bool)
    eos_val = torch.full_like(clean_tokens, self.eos_token_id)
    for shift in range(1, self.ngram_size):
      raw_s = token_history[
          :, self.context_len - shift : self.context_len + seq_len - shift
      ]
      s_tok = torch.where(has_eos, eos_val, raw_s)
      shifted_tokens.append(s_tok)
      has_eos = has_eos | (s_tok == self.eos_token_id)
    return self._lookup_from_shifted_tokens(shifted_tokens)

  def forward(
      self,
      input_ids: torch.Tensor | None = None,
      past_key_values: Any = None,
      valid_mask: torch.Tensor | None = None,
      token_limbs: torch.Tensor | None = None,
  ) -> torch.Tensor:
    """Computes n-gram embeddings and updates `ple_ngram_states` when cached."""
    layer_cache = None
    if (
        past_key_values is not None
        and hasattr(past_key_values, "layers")
        and self.layer_idx < len(past_key_values.layers)
    ):
      layer_cache = past_key_values.layers[self.layer_idx]

    if (
        layer_cache is not None
        and getattr(layer_cache, "ple_ngram_states", None) is not None
        and layer_cache.ple_ngram_states.is_floating_point()
    ):
      if token_limbs is None:
        assert input_ids is not None
        token_limbs = encode_ple_token_limbs(input_ids, self.eos_token_id)
      batch_size, seq_len = token_limbs.shape[:2]
      conv_state = layer_cache.ple_ngram_states
      conv_dtype = conv_state.dtype
      limbs_conv = (
          token_limbs.to(conv_dtype)
          if token_limbs.dtype != conv_dtype
          else token_limbs
      )
      x_in = torch.cat([limbs_conv] * self.ngram_size, dim=-1)
      num_valid_tokens: torch.Tensor | None = None
      if seq_len > 1 and valid_mask is not None and valid_mask.numel() > 0:
        num_valid_tokens = (
            valid_mask[0].to(torch.float32).sum().to(torch.int32).reshape(1)
        )
      shift_w = self.ngram_shift_weight.to(
          device=conv_state.device, dtype=conv_dtype
      )
      short_conv_lib = modeling_qwen3_5_static.short_conv_composite
      step_sink = getattr(self, "_step_state_sink", None)
      if step_sink is not None and seq_len > 1:
        step_sink[f"ple_ng_{self.layer_idx}"] = rolling_step_states(
            conv_state, x_in
        )
      if (
          batch_size == 1
          and getattr(self, "use_short_conv_composite", True)
          and 2 <= self.ngram_size <= 4
      ):
        shifted_flat, new_ngram_state = short_conv_lib.apply_short_conv_step(
            in_proj_out=x_in,
            conv_state=conv_state,
            conv_weight=shift_w,
            conv_bias=None,
            num_valid_tokens=num_valid_tokens,
            conv_L_cache=self.ngram_size,
            is_gated=False,
            use_silu=False,
        )
      else:
        shifted_flat, new_ngram_state = short_conv_lib.short_conv(
            in_proj_out=x_in,
            conv_state=conv_state,
            conv_weight=shift_w,
            conv_bias=None,
            num_valid_tokens=num_valid_tokens,
            is_gated=False,
            use_silu=False,
        )
      layer_cache.ple_ngram_states = new_ngram_state

      shifted_i32 = shifted_flat.to(torch.int32)
      delta_tokens: list[torch.Tensor] = []
      for s in range(self.ngram_size):
        base = PLE_TOKEN_LIMB_DIM * s
        d_lo = shifted_i32[:, :, base : base + 1]
        d_mid = shifted_i32[:, :, base + 1 : base + 2]
        d_hi = shifted_i32[:, :, base + 2 : base + 3]
        delta_tokens.append(d_lo + d_mid * 2048 + d_hi * (2048 * 2048))

      shifted_tokens: list[torch.Tensor] = [delta_tokens[0] + self.eos_token_id]
      has_no_eos: torch.Tensor | None = None
      for s in range(1, self.ngram_size):
        d_s = (
            delta_tokens[s]
            if has_no_eos is None
            else delta_tokens[s] * has_no_eos
        )
        shifted_tokens.append(d_s + self.eos_token_id)
        not_eos = torch.clamp(torch.abs(d_s), 0, 1)
        has_no_eos = not_eos if has_no_eos is None else has_no_eos * not_eos

      return self._lookup_from_shifted_tokens(shifted_tokens)

    if input_ids is None:
      assert token_limbs is not None
      limbs_i32 = token_limbs.to(torch.int32)
      d_lo = limbs_i32[..., 0]
      d_mid = limbs_i32[..., 1]
      d_hi = limbs_i32[..., 2]
      input_ids = d_lo + d_mid * 2048 + d_hi * (2048 * 2048) + self.eos_token_id

    batch_size, seq_len = input_ids.shape
    input_ids_long = input_ids.long()

    if (
        layer_cache is not None
        and getattr(layer_cache, "ple_ngram_states", None) is not None
    ):
      previous_context = layer_cache.ple_ngram_states.long()
    elif (
        past_key_values is not None
        and hasattr(past_key_values, "has_previous_state")
        and past_key_values.has_previous_state(self.layer_idx, state_idx=2)
    ):
      previous_context = (
          past_key_values.layers[self.layer_idx].conv_states[2].clone().long()
      )
    else:
      previous_context = torch.full(
          (batch_size, self.context_len),
          self.eos_token_id,
          dtype=torch.long,
          device=input_ids.device,
      )

    token_history = torch.cat([previous_context, input_ids_long], dim=-1)

    if (
        layer_cache is not None
        and getattr(layer_cache, "ple_ngram_states", None) is not None
    ):
      if valid_mask is not None:
        num_valid = valid_mask.to(torch.int32).sum(dim=-1)
        idx = num_valid.unsqueeze(1) + torch.arange(
            self.context_len, device=input_ids.device, dtype=torch.int32
        ).unsqueeze(0)
        all_idx = torch.arange(
            self.context_len + seq_len,
            device=input_ids.device,
            dtype=torch.int32,
        ).view(1, 1, -1)
        one_hot = (idx.unsqueeze(-1) == all_idx).to(torch.int32)
        new_ngram_state = (
            one_hot * token_history.to(torch.int32).unsqueeze(1)
        ).sum(dim=-1)
      else:
        new_ngram_state = token_history[:, -self.context_len :].to(torch.int32)
      layer_cache.ple_ngram_states = new_ngram_state
    elif past_key_values is not None and hasattr(
        past_key_values, "has_previous_state"
    ):
      input_ids_to_cache = input_ids_long
      if (
          not past_key_values.has_previous_state(self.layer_idx, state_idx=2)
          and seq_len < self.context_len
      ):
        input_ids_to_cache = F.pad(
            input_ids_to_cache,
            (self.context_len - seq_len, 0),
            value=self.eos_token_id,
        )
      past_key_values.update_conv_state(
          input_ids_to_cache,
          self.layer_idx,
          state_idx=2,
          conv_kernel_size=self.context_len,
      )

    shifted_tokens = [input_ids_long]
    has_eos = torch.zeros_like(input_ids_long, dtype=torch.bool)
    eos_val = torch.full_like(input_ids_long, self.eos_token_id)
    for shift in range(1, self.ngram_size):
      raw_s = token_history[
          :, self.context_len - shift : self.context_len + seq_len - shift
      ]
      s_tok = torch.where(has_eos, eos_val, raw_s)
      shifted_tokens.append(s_tok)
      has_eos = has_eos | (s_tok == self.eos_token_id)

    return self._lookup_from_shifted_tokens(shifted_tokens)


class Qwen4ExpStaticPLELayer(nn.Module):
  """Static Per-Layer Embedding (PLE) layer with slice-based dilated conv."""

  def __init__(self, config: Any, layer_idx: int, ple_layer_index: int):
    """Initializes PLE projections, grouped norms, and dilated short conv."""
    super().__init__()
    self.layer_idx = layer_idx
    self.hidden_size = int(config.hidden_size)
    self.hc_count = int(config.hc_count)
    ple_embed_dim = int(config.ple_embed_dim or self.hidden_size)
    self.ple_embed_dim = ple_embed_dim
    hc_hidden_size = self.hidden_size * self.hc_count
    self.hc_hidden_size = hc_hidden_size
    self.ple_embedding = Qwen4ExpStaticNGramEmbedding(
        config, ple_embed_dim, layer_idx, ple_layer_index
    )
    self.conv_kernel_size = int(config.ple_conv_kernel_size)
    self.conv_dilation = int(config.ngram_size)
    self.short_conv_state_len = (self.conv_kernel_size - 1) * self.conv_dilation
    self.use_short_conv_composite = bool(
        getattr(config, "use_short_conv_composite", True)
    )
    self.key_proj = nn.Linear(ple_embed_dim, hc_hidden_size, bias=False)
    self.value_proj = nn.Linear(ple_embed_dim, self.hidden_size, bias=False)
    self.norm_key = Qwen4ExpTextRMSNorm(
        hc_hidden_size, group_size=self.hidden_size, eps=config.rms_norm_eps
    )
    self.norm_query = Qwen4ExpTextRMSNorm(
        hc_hidden_size, group_size=self.hidden_size, eps=config.rms_norm_eps
    )
    self.norm_conv = Qwen4ExpTextRMSNorm(
        hc_hidden_size, group_size=self.hidden_size, eps=config.rms_norm_eps
    )
    self.conv1d = nn.Conv1d(
        hc_hidden_size,
        hc_hidden_size,
        kernel_size=self.conv_kernel_size,
        groups=hc_hidden_size,
        dilation=self.conv_dilation,
        bias=False,
    )
    num_taps = self.short_conv_state_len + 1
    basis_rows = [
        [1.0 if j == k * self.conv_dilation else 0.0 for j in range(num_taps)]
        for k in range(self.conv_kernel_size)
    ]
    self.register_buffer(
        "conv_expansion_basis",
        torch.tensor(basis_rows, dtype=torch.float32),
        persistent=False,
    )
    delay_w = torch.zeros(
        (hc_hidden_size, 1, self.conv_dilation + 1), dtype=torch.float32
    )
    delay_w[:, :, 0] = 1.0
    self.register_buffer("conv_delay_weight", delay_w, persistent=False)

  def _short_conv(
      self,
      hidden_states: torch.Tensor,
      past_key_values: Any = None,
      valid_mask: torch.Tensor | None = None,
  ) -> torch.Tensor:
    batch_size, seq_len, _ = hidden_states.shape

    layer_cache = None
    if (
        past_key_values is not None
        and hasattr(past_key_values, "layers")
        and self.layer_idx < len(past_key_values.layers)
    ):
      layer_cache = past_key_values.layers[self.layer_idx]

    if (
        layer_cache is not None
        and getattr(layer_cache, "ple_conv_states", None) is not None
        and isinstance(layer_cache.ple_conv_states, (list, tuple))
        and len(layer_cache.ple_conv_states) == self.conv_kernel_size - 1
    ):
      stage_states = list(layer_cache.ple_conv_states)
      conv_dtype = stage_states[0].dtype
      num_valid_tokens: torch.Tensor | None = None
      if seq_len > 1 and valid_mask is not None and valid_mask.numel() > 0:
        num_valid_tokens = (
            valid_mask[0].to(torch.float32).sum().to(torch.int32).reshape(1)
        )
      x_conv = (
          hidden_states.to(conv_dtype)
          if hidden_states.dtype != conv_dtype
          else hidden_states
      )
      delay_w = self.conv_delay_weight.to(
          device=stage_states[0].device, dtype=conv_dtype
      )
      short_conv_lib = modeling_qwen3_5_static.short_conv_composite
      use_comp = (
          batch_size == 1
          and getattr(self, "use_short_conv_composite", True)
          and 1 <= self.conv_dilation <= 3
      )
      delayed_terms = [x_conv]
      new_states = []
      cur = x_conv
      step_sink = getattr(self, "_step_state_sink", None)
      for stage_idx, st in enumerate(stage_states):
        if step_sink is not None and seq_len > 1:
          step_sink[f"ple_c_{self.layer_idx}_{stage_idx}"] = (
              rolling_step_states(st, cur)
          )
        if use_comp:
          cur, new_st = short_conv_lib.apply_short_conv_step(
              in_proj_out=cur,
              conv_state=st,
              conv_weight=delay_w,
              conv_bias=None,
              num_valid_tokens=num_valid_tokens,
              conv_L_cache=self.conv_dilation + 1,
              is_gated=False,
              use_silu=False,
          )
        else:
          cur, new_st = short_conv_lib.short_conv(
              in_proj_out=cur,
              conv_state=st,
              conv_weight=delay_w,
              conv_bias=None,
              num_valid_tokens=num_valid_tokens,
              is_gated=False,
              use_silu=False,
          )
        delayed_terms.append(cur)
        new_states.append(new_st)
      layer_cache.ple_conv_states = new_states
      w = self.conv1d.weight.to(device=x_conv.device, dtype=conv_dtype)
      k_len = self.conv_kernel_size
      acc = delayed_terms[0] * w[:, 0, k_len - 1].view(1, 1, -1)
      for s in range(1, k_len):
        acc = acc + delayed_terms[s] * w[:, 0, k_len - 1 - s].view(1, 1, -1)
      conv_out = F.silu(acc)
      return (
          conv_out.to(hidden_states.dtype)
          if conv_out.dtype != hidden_states.dtype
          else conv_out
      )

    if (
        layer_cache is not None
        and getattr(layer_cache, "ple_conv_states", None) is not None
        and isinstance(layer_cache.ple_conv_states, torch.Tensor)
        and layer_cache.ple_conv_states.shape[1] == self.short_conv_state_len
        and layer_cache.ple_conv_states.shape[2] == self.hc_hidden_size
    ):
      conv_state = layer_cache.ple_conv_states
      num_taps = self.short_conv_state_len + 1
      num_valid_tokens: torch.Tensor | None = None
      if seq_len > 1 and valid_mask is not None and valid_mask.numel() > 0:
        num_valid_tokens = (
            valid_mask[0].to(torch.float32).sum().to(torch.int32).reshape(1)
        )
      conv_dtype = conv_state.dtype
      x_conv = (
          hidden_states.to(conv_dtype)
          if hidden_states.dtype != conv_dtype
          else hidden_states
      )
      basis = self.conv_expansion_basis.to(
          device=self.conv1d.weight.device, dtype=conv_dtype
      )
      conv_w = torch.matmul(self.conv1d.weight.to(conv_dtype), basis).to(
          device=conv_state.device
      )
      short_conv_lib = modeling_qwen3_5_static.short_conv_composite
      step_sink = getattr(self, "_step_state_sink", None)
      if step_sink is not None and seq_len > 1:
        step_sink[f"ple_c_{self.layer_idx}"] = rolling_step_states(
            conv_state, x_conv
        )
      if (
          batch_size == 1
          and getattr(self, "use_short_conv_composite", True)
          and 2 <= num_taps <= 4
      ):
        conv_out, new_conv_state = short_conv_lib.apply_short_conv_step(
            in_proj_out=x_conv,
            conv_state=conv_state,
            conv_weight=conv_w,
            conv_bias=None,
            num_valid_tokens=num_valid_tokens,
            conv_L_cache=num_taps,
            is_gated=False,
            use_silu=True,
        )
      else:
        conv_out, new_conv_state = short_conv_lib.short_conv(
            in_proj_out=x_conv,
            conv_state=conv_state,
            conv_weight=conv_w,
            conv_bias=None,
            num_valid_tokens=num_valid_tokens,
            is_gated=False,
            use_silu=True,
        )
      layer_cache.ple_conv_states = new_conv_state
      return (
          conv_out.to(hidden_states.dtype)
          if conv_out.dtype != hidden_states.dtype
          else conv_out
      )

    hidden_t = hidden_states.transpose(1, 2)
    if (
        layer_cache is not None
        and getattr(layer_cache, "ple_conv_states", None) is not None
    ):
      orig_ple_dtype = layer_cache.ple_conv_states.dtype
      prev_conv = layer_cache.ple_conv_states.to(hidden_t.dtype)
      full_states = torch.cat([prev_conv, hidden_t], dim=-1)
      if valid_mask is not None and seq_len > 1:
        num_valid = valid_mask.to(torch.int32).sum(dim=-1)
        idx = num_valid.unsqueeze(1) + torch.arange(
            self.short_conv_state_len,
            device=hidden_states.device,
            dtype=torch.int32,
        ).unsqueeze(0)
        all_idx = torch.arange(
            self.short_conv_state_len + seq_len,
            device=hidden_states.device,
            dtype=torch.int32,
        ).view(1, 1, -1)
        one_hot = (idx.unsqueeze(-1) == all_idx).to(full_states.dtype)
        new_conv_state = torch.bmm(full_states, one_hot.transpose(1, 2))
      else:
        new_conv_state = full_states[:, :, -self.short_conv_state_len :]
      layer_cache.ple_conv_states = new_conv_state.to(orig_ple_dtype)
    else:
      if past_key_values is not None and hasattr(
          past_key_values, "update_conv_state"
      ):
        try:
          hidden_t = past_key_values.update_conv_state(
              hidden_t,
              self.layer_idx,
              state_idx=1,
              conv_kernel_size=self.short_conv_state_len,
          )
        except TypeError:
          # LiteRTLMConvCacheLayer does not accept `conv_kernel_size` kwarg.
          pass
      full_states = F.pad(hidden_t, (self.short_conv_state_len, 0))
      full_states = full_states[..., -(self.short_conv_state_len + seq_len) :]

    conv_out = torch.zeros_like(hidden_t)
    for k in range(self.conv_kernel_size):
      start = k * self.conv_dilation
      w_k = self.conv1d.weight[:, 0, k].view(1, -1, 1)
      conv_out = conv_out + full_states[:, :, start : start + seq_len] * w_k
    return F.silu(conv_out).transpose(1, 2)

  def forward(
      self,
      hidden_states: torch.Tensor,
      input_ids: torch.Tensor | None = None,
      past_key_values: Any = None,
      valid_mask: torch.Tensor | None = None,
      ple_embeddings: torch.Tensor | None = None,
  ) -> torch.Tensor:
    """Computes gated PLE residual contribution across `hc_count` streams."""
    batch_size, seq_len, _ = hidden_states.shape
    if ple_embeddings is not None:
      if (
          ple_embeddings.shape[-1] == PLE_TOKEN_LIMB_DIM
          and self.ple_embed_dim != PLE_TOKEN_LIMB_DIM
      ):
        embeddings = self.ple_embedding(
            None,
            past_key_values,
            valid_mask=valid_mask,
            token_limbs=ple_embeddings,
        ).to(hidden_states.dtype)
      else:
        embeddings = ple_embeddings.to(hidden_states.dtype)
    else:
      assert input_ids is not None
      embeddings = self.ple_embedding(
          input_ids, past_key_values, valid_mask=valid_mask
      ).to(hidden_states.dtype)
    key_normed = self.norm_key(self.key_proj(embeddings)).reshape(
        batch_size, seq_len, self.hc_count, self.hidden_size
    )
    value = self.value_proj(embeddings)
    query_normed = self.norm_query(hidden_states).reshape(
        batch_size, seq_len, self.hc_count, self.hidden_size
    )
    gate = (key_normed * query_normed).sum(dim=-1) * (
        1.0 / math.sqrt(self.hidden_size)
    )
    gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
    gate_sig = torch.sigmoid(gate)
    gated_value = torch.cat(
        [value * gate_sig[..., i : i + 1] for i in range(self.hc_count)],
        dim=-1,
    )
    gated_value_normed = self.norm_conv(gated_value)
    if valid_mask is not None:
      vm = valid_mask.view(batch_size, seq_len, 1).to(gated_value.dtype)
      gated_value = gated_value * vm
      gated_value_normed = gated_value_normed * vm
    return gated_value + self._short_conv(
        gated_value_normed, past_key_values, valid_mask=valid_mask
    )


class Qwen4ExpStaticGatedDeltaNet(
    modeling_qwen3_5_static.Qwen3_5StaticGatedDeltaNet
):
  """GatedDeltaNet preserving `conv_state` dtype for in-place GPU composites."""

  def _forward_from_projections(
      self,
      mixed_qkv: torch.Tensor,
      z: torch.Tensor,
      b: torch.Tensor,
      a: torch.Tensor,
      conv_state: torch.Tensor,
      recurrent_state: torch.Tensor,
      valid_mask: torch.Tensor | None = None,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Runs short conv in `conv_state.dtype` so `kv_cache_c_*` stays un-cast."""
    batch_size, seq_len, _ = mixed_qkv.shape
    if getattr(self, "_step_state_sink", None) is not None and seq_len > 1:
      raise NotImplementedError(
          "Per-row verify step states require the fused GDN block path."
      )
    has_valid_mask = valid_mask is not None and valid_mask.numel() > 0

    valid_len: torch.Tensor | None = None
    num_valid_tokens: torch.Tensor | None = None
    if seq_len > 1 and has_valid_mask:
      assert valid_mask is not None
      num_real = valid_mask[0].to(torch.float32).sum().to(torch.int32)
      num_valid_tokens = num_real.reshape(1)
      valid_len = (
          num_valid_tokens
          if batch_size == 1
          else valid_mask.to(torch.float32).sum(dim=-1).to(torch.int32)
      )

    zero_padded_inputs = has_valid_mask and (
        valid_len is None
        or (not getattr(self, "use_fused_gdn", True) and self.gdn_mode == 1)
    )
    if zero_padded_inputs:
      assert valid_mask is not None
      mixed_qkv = mixed_qkv * valid_mask.view(batch_size, seq_len, 1).to(
          mixed_qkv.dtype
      )

    conv_dtype = conv_state.dtype
    qkv_conv = (
        mixed_qkv.to(conv_dtype) if mixed_qkv.dtype != conv_dtype else mixed_qkv
    )
    conv_w = (
        self.conv1d.weight.to(conv_dtype)
        if self.conv1d.weight.dtype != conv_dtype
        else self.conv1d.weight
    )
    conv_b = (
        self.conv1d.bias.to(conv_dtype)
        if self.conv1d.bias is not None and self.conv1d.bias.dtype != conv_dtype
        else self.conv1d.bias
    )
    short_conv_lib = modeling_qwen3_5_static.short_conv_composite
    if batch_size == 1 and getattr(self, "use_short_conv_composite", True):
      conv_out, new_conv_state = short_conv_lib.apply_short_conv_step(
          in_proj_out=qkv_conv,
          conv_state=conv_state,
          conv_weight=conv_w,
          conv_bias=conv_b,
          num_valid_tokens=num_valid_tokens,
          conv_L_cache=self.conv_kernel_size,
          is_gated=False,
          use_silu=True,
      )
    else:
      conv_out, new_conv_state = short_conv_lib.short_conv(
          in_proj_out=qkv_conv,
          conv_state=conv_state,
          conv_weight=conv_w,
          conv_bias=conv_b,
          num_valid_tokens=num_valid_tokens,
          is_gated=False,
          use_silu=True,
      )
    if conv_out.dtype != mixed_qkv.dtype:
      conv_out = conv_out.to(mixed_qkv.dtype)

    query, key, value = torch.split(
        conv_out, [self.key_dim, self.key_dim, self.value_dim], dim=-1
    )
    query = query.reshape(batch_size, seq_len, -1, self.head_k_dim)
    key = key.reshape(batch_size, seq_len, -1, self.head_k_dim)
    value = value.reshape(batch_size, seq_len, -1, self.head_v_dim)

    beta = b.sigmoid()
    act_dtype = torch.float32 if self.use_fp32 else mixed_qkv.dtype
    a_val = a.to(act_dtype) + self.dt_bias.to(act_dtype)
    g = -self.A_log.to(
        act_dtype
    ).exp() * modeling_qwen3_5_static.stable_softplus(a_val)

    if zero_padded_inputs:
      assert valid_mask is not None
      vm_4d = valid_mask.view(batch_size, seq_len, 1, 1).to(query.dtype)
      vm_3d = valid_mask.view(batch_size, seq_len, 1).to(query.dtype)
      query = query * vm_4d
      key = key * vm_4d
      value = value * vm_4d
      beta = beta * vm_3d
      g = g * vm_3d

    query = modeling_qwen3_5_static.l2norm(
        query,
        dim=-1,
        eps=self.rms_norm_eps,
        scale=1.0 / (self.head_k_dim**0.5),
    )
    key = modeling_qwen3_5_static.l2norm(key, dim=-1, eps=self.rms_norm_eps)

    core_attn_out, new_recurrent_state = (
        modeling_qwen3_5_static.gated_delta_rule.apply_gated_delta_rule(
            query,
            key,
            value,
            beta,
            g,
            recurrent_state,
            valid_mask=valid_mask,
            valid_len=valid_len,
            use_fused_gdn=getattr(self, "use_fused_gdn", True),
            gdn_mode=self.gdn_mode,
            use_fp32=self.use_fp32,
        )
    )
    core_attn_out = (
        core_attn_out.transpose(1, 2).contiguous().to(mixed_qkv.dtype)
    )
    new_recurrent_state = new_recurrent_state.to(torch.float32)

    z_reshaped = z.reshape(
        batch_size, seq_len, self.num_v_heads, self.head_v_dim
    )
    core_attn_out = self.norm(core_attn_out, z_reshaped).reshape(
        batch_size, seq_len, -1
    )
    return core_attn_out, new_conv_state, new_recurrent_state

  def _forward_fused_block(
      self,
      mixed_qkv: torch.Tensor,
      zba: torch.Tensor,
      conv_state: torch.Tensor,
      recurrent_state: torch.Tensor,
      valid_mask: torch.Tensor | None = None,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused `odml.short_conv_step` + `odml.gated_delta_block` preserving fp16."""
    batch_size, seq_len, _ = mixed_qkv.shape
    token_mask: torch.Tensor | None = None
    num_valid_tokens: torch.Tensor | None = None
    if valid_mask is not None and valid_mask.numel() > 0:
      mask = valid_mask.view(batch_size, seq_len).to(mixed_qkv.dtype)
      token_mask = mask
      if seq_len > 1:
        num_valid_tokens = (
            valid_mask[0].to(torch.float32).sum().to(torch.int32).reshape(1)
        )
      else:
        mixed_qkv = mixed_qkv * mask.unsqueeze(-1)

    conv_dtype = conv_state.dtype
    qkv_conv = (
        mixed_qkv.to(conv_dtype) if mixed_qkv.dtype != conv_dtype else mixed_qkv
    )
    conv_w = (
        self.conv1d.weight.to(conv_dtype)
        if self.conv1d.weight.dtype != conv_dtype
        else self.conv1d.weight
    )
    conv_b = (
        self.conv1d.bias.to(conv_dtype)
        if self.conv1d.bias is not None and self.conv1d.bias.dtype != conv_dtype
        else self.conv1d.bias
    )
    conv_out, new_conv_state = (
        modeling_qwen3_5_static.short_conv_composite.apply_short_conv_step(
            in_proj_out=qkv_conv,
            conv_state=conv_state,
            conv_weight=conv_w,
            conv_bias=conv_b,
            num_valid_tokens=num_valid_tokens,
            conv_L_cache=self.conv_kernel_size,
            is_gated=False,
            use_silu=True,
        )
    )
    if conv_out.dtype != mixed_qkv.dtype:
      conv_out = conv_out.to(mixed_qkv.dtype)

    step_outs: list[torch.Tensor] = []
    step_sink = getattr(self, "_step_state_sink", None)
    if step_sink is not None and seq_len > 1:
      # Speculative `verify(W)`: besides the regular W-row block, run the GDN
      # block once per row t < W - 1 with only rows 0..t valid, which yields
      # the recurrent state after row t, so the runtime can restore
      # `state[num_accepted]` instead of replaying decode steps. GPU delegates
      # update the recurrent state in place on the block's state output, so
      # each extra block writes its own graph output (`kv_cache_vstep<t>_r_*`),
      # which the runtime pre-fills with the state before the pass.
      steps = []
      for t in range(seq_len - 1):
        prefix = torch.zeros(
            (batch_size, seq_len), dtype=conv_out.dtype, device=conv_out.device
        )
        prefix[:, : t + 1] = 1.0
        step_mask = prefix if token_mask is None else prefix * token_mask
        step_out, step_state = (
            modeling_qwen3_5_static.gated_delta_rule.apply_gated_delta_block(
                conv_out,
                zba,
                recurrent_state,
                self.A_log,
                self.dt_bias,
                self.norm.weight,
                step_mask,
                eps=self.rms_norm_eps,
                norm_eps=self.norm.variance_epsilon,
                use_fp32=self.use_fp32,
                gdn_mode=self.gdn_mode,
                output_gate_type=getattr(self.norm, "gate_activation", "silu"),
            )
        )
        steps.append(step_state)
        step_outs.append(step_out)
      step_sink[f"r_{self.layer_idx}"] = steps
      step_sink[f"c_{self.layer_idx}"] = rolling_step_states(
          conv_state, qkv_conv
      )

    core_attn_out, new_recurrent_state = (
        modeling_qwen3_5_static.gated_delta_rule.apply_gated_delta_block(
            conv_out,
            zba,
            recurrent_state,
            self.A_log,
            self.dt_bias,
            self.norm.weight,
            token_mask,
            eps=self.rms_norm_eps,
            norm_eps=self.norm.variance_epsilon,
            use_fp32=self.use_fp32,
            gdn_mode=self.gdn_mode,
            output_gate_type=getattr(self.norm, "gate_activation", "silu"),
        )
    )
    # The composite pass can't build a block whose outputs are unused, so the
    # per-row blocks' outputs feed a zero-weighted term.
    for step_out in step_outs:
      core_attn_out = core_attn_out + 0.0 * step_out[:, :1, :1].sum().to(
          core_attn_out.dtype
      )
    return core_attn_out, new_conv_state, new_recurrent_state


class Qwen4ExpStaticDecoderLayer(nn.Module):
  """Static Qwen4-Exp decoder layer (GDN / QSA + HC + Dense/MoE + PLE)."""

  def __init__(self, config: Qwen4ExpTextConfig, layer_idx: int):
    """Initializes the static Qwen4-Exp decoder layer."""
    super().__init__()
    config = unwrap_config(config)
    self.config = config
    self.layer_idx = layer_idx
    self.hidden_size = config.hidden_size
    self.hc_count = config.hc_count
    layer_types = config.layer_types
    if layer_types is None:
      raise ValueError("Qwen4-Exp config must set layer_types.")
    self.layer_type = layer_types[layer_idx]

    if self.layer_type == "linear_attention":
      gate_type = _normalize_gate_activation(
          getattr(config, "output_gate_type", None) or config.hidden_act
      )
      # `odml.gated_delta_block` fuses the `silu` or `sigmoid` output gate (the
      # `output_gate_type` composite attribute) and requires `head_k_dim ==
      # 128`, `head_v_dim` a multiple of 16 in `[16, 128]`, and `num_v_heads`
      # divisible by `num_k_heads` (ML Drift `CheckGatedDeltaNetAttributes`).
      supports_gdn_block_dims = (
          config.linear_key_head_dim == 128
          and 16 <= config.linear_value_head_dim <= 128
          and config.linear_value_head_dim % 16 == 0
          and config.linear_num_key_heads > 0
          and config.linear_num_value_heads >= config.linear_num_key_heads
          and config.linear_num_value_heads % config.linear_num_key_heads == 0
      )
      use_fused_block = bool(
          getattr(config, "use_fused_gdn_block", True)
          and supports_gdn_block_dims
      )
      self.linear_attn = Qwen4ExpStaticGatedDeltaNet(
          hidden_size=config.hidden_size,
          num_v_heads=config.linear_num_value_heads,
          num_k_heads=config.linear_num_key_heads,
          head_k_dim=config.linear_key_head_dim,
          head_v_dim=config.linear_value_head_dim,
          conv_kernel_size=config.linear_conv_kernel_dim,
          rms_norm_eps=config.rms_norm_eps,
          layer_idx=layer_idx,
          use_fused_gdn=getattr(config, "use_fused_gdn", True),
          gdn_mode=getattr(config, "gdn_mode", 0),
          use_fp32=getattr(config, "gdn_use_fp32", True),
          use_short_conv_composite=getattr(
              config, "use_short_conv_composite", True
          ),
          use_fused_gdn_block=use_fused_block,
      )
      cast(Any, self.linear_attn).norm = Qwen4ExpRMSNormGated(
          config.linear_value_head_dim,
          eps=config.rms_norm_eps,
          gate_activation=gate_type,
      )
    else:
      self.self_attn = Qwen4ExpStaticAttention(config, layer_idx)

    if getattr(config, "num_experts", 0) and config.num_experts > 0:
      self.mlp = Qwen4ExpStaticSparseMoeBlock(config)
    else:
      inter_size = (
          getattr(config, "intermediate_size", None)
          or getattr(config, "shared_expert_intermediate_size", None)
          or config.hidden_size * 4
      )
      self.mlp = Qwen4ExpTextMLP(config, intermediate_size=inter_size)

    ple_layer_ids = getattr(config, "ple_layer_ids", None) or []
    ple_layer_index = (
        ple_layer_ids.index(layer_idx + 1)
        if (layer_idx + 1) in ple_layer_ids
        else None
    )
    self.ple_layer_index = ple_layer_index
    self.ple = (
        Qwen4ExpStaticPLELayer(config, layer_idx, ple_layer_index)
        if ple_layer_index is not None
        else None
    )
    self.attn_hyper_connection = Qwen4ExpStaticGatedResidual(config)
    self.mlp_hyper_connection = Qwen4ExpStaticGatedResidual(config)

  def forward(
      self,
      hidden_states: torch.Tensor,
      position_embeddings: tuple[torch.Tensor, torch.Tensor],
      positions: torch.Tensor | None = None,
      past_key_values: Any = None,
      valid_mask: torch.Tensor | None = None,
      ple_input_ids: torch.Tensor | None = None,
      per_layer_embeddings: torch.Tensor | None = None,
      block_position_embeddings: (
          tuple[torch.Tensor, torch.Tensor] | None
      ) = None,
      **kwargs: Any,
  ) -> torch.Tensor:
    """Runs one decoder layer on `[B*S, hc_count, hidden_size]` streams."""
    if self.attn_hyper_connection.use_hc_composites:
      return self._forward_hc_composite(
          hidden_states,
          position_embeddings,
          positions,
          past_key_values=past_key_values,
          valid_mask=valid_mask,
          ple_input_ids=ple_input_ids,
          per_layer_embeddings=per_layer_embeddings,
          block_position_embeddings=block_position_embeddings,
          **kwargs,
      )
    already_grouped = hidden_states.shape[-1] == self.hidden_size
    if already_grouped:
      batch_size = kwargs.get("batch_size")
      seq_len = kwargs.get("seq_len")
      if batch_size is None or seq_len is None:
        batch_size, seq_len = position_embeddings[0].shape[:2]
    else:
      batch_size, seq_len, _ = hidden_states.shape
      hidden_states = hidden_states.reshape(
          batch_size * seq_len, self.hc_count, self.hidden_size
      )

    layer_ple_emb = None
    if per_layer_embeddings is not None and self.ple_layer_index is not None:
      ple_b, ple_s, num_ple, ple_d = per_layer_embeddings.shape
      if num_ple == 1:
        layer_ple_emb = per_layer_embeddings.reshape(ple_b, ple_s, ple_d)
      else:
        layer_ple_emb = per_layer_embeddings[
            :, :, self.ple_layer_index : self.ple_layer_index + 1, :
        ].reshape(ple_b, ple_s, ple_d)
    if self.ple is not None and (
        ple_input_ids is not None or layer_ple_emb is not None
    ):
      flat_states = hidden_states.reshape(
          batch_size, seq_len, self.hc_count * self.hidden_size
      )
      flat_states = flat_states + self.ple(
          flat_states,
          ple_input_ids,
          past_key_values=past_key_values,
          valid_mask=valid_mask,
          ple_embeddings=layer_ple_emb,
      )
      hidden_states = flat_states.reshape(
          batch_size * seq_len, self.hc_count, self.hidden_size
      )

    attn_hc_out = self.attn_hyper_connection(
        hidden_states, batch_size=batch_size, seq_len=seq_len
    )
    assert isinstance(attn_hc_out, tuple)
    hidden_states, hyper_input, injection_weights = attn_hc_out

    if self.layer_type == "linear_attention":
      hidden_states = self.linear_attn(
          hidden_states,
          positions,
          past_key_values=past_key_values,
          valid_mask=valid_mask,
          **kwargs,
      )
    else:
      attn_kwargs = dict(kwargs)
      attn_mask = attn_kwargs.pop("attention_mask", None)
      if isinstance(attn_mask, dict):
        attn_mask = attn_mask.get(self.layer_type) or attn_mask.get(
            "full_attention"
        )
      if valid_mask is not None and "valid_mask" not in attn_kwargs:
        attn_kwargs["valid_mask"] = valid_mask
      if positions is not None and "cache_position" not in attn_kwargs:
        attn_kwargs["cache_position"] = positions
      if positions is not None and "position_ids" not in attn_kwargs:
        attn_kwargs["position_ids"] = (
            positions.unsqueeze(0) if positions.ndim == 1 else positions
        )
      hidden_states, _ = self.self_attn(
          hidden_states,
          position_embeddings,
          attention_mask=attn_mask,
          past_key_values=past_key_values,
          block_position_embeddings=block_position_embeddings,
          **attn_kwargs,
      )

    hidden_states = hyper_input + _inject_streams_grouped(
        hidden_states, injection_weights
    )

    mlp_hc_out = self.mlp_hyper_connection(
        hidden_states, batch_size=batch_size, seq_len=seq_len
    )
    assert isinstance(mlp_hc_out, tuple)
    hidden_states, hyper_input, injection_weights = mlp_hc_out
    hidden_states = self.mlp(hidden_states)

    hidden_states = hyper_input + _inject_streams_grouped(
        hidden_states, injection_weights
    )
    if not already_grouped:
      hidden_states = hidden_states.reshape(
          batch_size, seq_len, self.hc_count * self.hidden_size
      )
    return hidden_states

  def _run_token_mixer(
      self,
      hidden_states: torch.Tensor,
      position_embeddings: tuple[torch.Tensor, torch.Tensor],
      positions: torch.Tensor | None,
      past_key_values: Any,
      valid_mask: torch.Tensor | None,
      block_position_embeddings: (
          tuple[torch.Tensor, torch.Tensor] | None
      ) = None,
      **kwargs: Any,
  ) -> torch.Tensor:
    """Runs the GDN or attention sub-layer on `[B, S, D]` inputs."""
    if self.layer_type == "linear_attention":
      return self.linear_attn(
          hidden_states,
          positions,
          past_key_values=past_key_values,
          valid_mask=valid_mask,
          **kwargs,
      )
    attn_kwargs = dict(kwargs)
    attn_mask = attn_kwargs.pop("attention_mask", None)
    if isinstance(attn_mask, dict):
      attn_mask = attn_mask.get(self.layer_type) or attn_mask.get(
          "full_attention"
      )
    if valid_mask is not None and "valid_mask" not in attn_kwargs:
      attn_kwargs["valid_mask"] = valid_mask
    if positions is not None and "cache_position" not in attn_kwargs:
      attn_kwargs["cache_position"] = positions
    if positions is not None and "position_ids" not in attn_kwargs:
      attn_kwargs["position_ids"] = (
          positions.unsqueeze(0) if positions.ndim == 1 else positions
      )
    out, _ = self.self_attn(
        hidden_states,
        position_embeddings,
        attention_mask=attn_mask,
        past_key_values=past_key_values,
        block_position_embeddings=block_position_embeddings,
        **attn_kwargs,
    )
    return out

  def _forward_hc_composite(
      self,
      hidden_states: torch.Tensor,
      position_embeddings: tuple[torch.Tensor, torch.Tensor],
      positions: torch.Tensor | None = None,
      past_key_values: Any = None,
      valid_mask: torch.Tensor | None = None,
      ple_input_ids: torch.Tensor | None = None,
      per_layer_embeddings: torch.Tensor | None = None,
      block_position_embeddings: (
          tuple[torch.Tensor, torch.Tensor] | None
      ) = None,
      **kwargs: Any,
  ) -> torch.Tensor:
    """Runs one decoder layer on flat `[B, S, hc * D]` streams (HC composites)."""
    layer_ple_emb = None
    if per_layer_embeddings is not None and self.ple_layer_index is not None:
      ple_b, ple_s, num_ple, ple_d = per_layer_embeddings.shape
      if num_ple == 1:
        layer_ple_emb = per_layer_embeddings.reshape(ple_b, ple_s, ple_d)
      else:
        layer_ple_emb = per_layer_embeddings[
            :, :, self.ple_layer_index : self.ple_layer_index + 1, :
        ].reshape(ple_b, ple_s, ple_d)
    if self.ple is not None and (
        ple_input_ids is not None or layer_ple_emb is not None
    ):
      hidden_states = hidden_states + self.ple(
          hidden_states,
          ple_input_ids,
          past_key_values=past_key_values,
          valid_mask=valid_mask,
          ple_embeddings=layer_ple_emb,
      )
    attn_hc = self.attn_hyper_connection
    mixed, inject_src, inject_offset = attn_hc.forward_hc_composite(
        hidden_states
    )
    assert inject_src is not None
    sub_out = self._run_token_mixer(
        mixed,
        position_embeddings,
        positions,
        past_key_values,
        valid_mask,
        block_position_embeddings=block_position_embeddings,
        **kwargs,
    )
    hidden_states = attn_hc.inject_hc_composite(
        hidden_states, sub_out, inject_src, inject_offset
    )

    mlp_hc = self.mlp_hyper_connection
    mixed, inject_src, inject_offset = mlp_hc.forward_hc_composite(
        hidden_states
    )
    assert inject_src is not None
    sub_out = self.mlp(mixed)
    return mlp_hc.inject_hc_composite(
        hidden_states, sub_out, inject_src, inject_offset
    )


class Qwen4ExpStaticModel(nn.Module):
  """Static Qwen4-Exp text backbone."""

  def __init__(self, config: Qwen4ExpTextConfig):
    """Initializes token embeddings, decoder stack, RoPE, and final HC mixer."""
    super().__init__()
    config = unwrap_config(config)
    self.config = config
    self.embed_tokens = nn.Embedding(
        config.vocab_size,
        config.hidden_size,
        getattr(config, "pad_token_id", None),
    )
    self.layers = nn.ModuleList([
        Qwen4ExpStaticDecoderLayer(config, layer_idx)
        for layer_idx in range(config.num_hidden_layers)
    ])
    self.rotary_emb = Qwen4ExpStaticRotaryEmbedding(config=config)
    self.original_rotary_emb = self.rotary_emb
    self.hyper_connection_mixer = Qwen4ExpStaticGatedResidual(
        config, use_combine=False
    )

  def _compute_qsa_block_position_embeddings(
      self,
      hidden_states: torch.Tensor,
      past_key_values: Any,
      attention_mask: Any,
  ) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Computes shared `(block_cos, block_sin)` once across all QSA layers."""
    if attention_mask is None:
      return None

    first_indexer = None
    first_layer_type = None
    first_layer_idx = -1
    for layer in self.layers:
      self_attn = getattr(layer, "self_attn", None)
      indexer = getattr(self_attn, "indexer", None)
      if indexer is not None and not getattr(indexer, "disable_indexer", False):
        first_indexer = indexer
        first_layer_type = getattr(layer, "layer_type", None)
        first_layer_idx = int(getattr(layer, "layer_idx", -1))
        break
    if first_indexer is None:
      return None

    attn_mask = attention_mask
    if isinstance(attn_mask, dict):
      resolved = attn_mask.get(first_layer_type)
      attn_mask = (
          resolved if resolved is not None else attn_mask.get("full_attention")
      )
    if attn_mask is None:
      return None

    layer_cache = None
    if (
        past_key_values is not None
        and hasattr(past_key_values, "layers")
        and 0 <= first_layer_idx < len(past_key_values.layers)
    ):
      layer_cache = past_key_values.layers[first_layer_idx]

    rope_module = (
        self.original_rotary_emb
        if hasattr(self.rotary_emb, "data")
        else self.rotary_emb
    )

    if (
        layer_cache is not None
        and getattr(layer_cache, "indexer_ring_k", None) is not None
        and getattr(layer_cache, "indexer_block_k", None) is not None
    ):
      max_blocks = int(layer_cache.indexer_block_k.shape[1])
      block_starts = torch.arange(
          0,
          max_blocks * first_indexer.compress_ratio,
          int(first_indexer.compress_ratio),
          device=hidden_states.device,
          dtype=torch.int32,
      ).unsqueeze(0)
      if _is_context_magic_number(max_blocks):
        # Keep dynamic-block RoPE tables out of constant folding (same guard as
        # `Qwen4ExpStaticQSAIndexer.forward_composites`).
        cache_kwargs = layer_cache.get_cache_runtime_args()
        cache_pos = cache_kwargs.get("cache_position")
        if cache_pos is None:
          start_pos = torch.zeros(
              (1,), dtype=torch.int32, device=hidden_states.device
          )
        else:
          start_pos = cache_pos.reshape(-1)[:1].to(torch.int32)
        block_starts = block_starts + torch.clamp(start_pos, max=0).view(1, 1)
      return rope_module(hidden_states, block_starts)

    # Non-composite QSA Regime B: hoist when static `total_kv_len` is known.
    total_kv_len: int | None = None
    if (
        layer_cache is not None
        and getattr(layer_cache, "indexer_keys", None) is not None
    ):
      total_kv_len = int(layer_cache.indexer_keys.shape[1])
    elif past_key_values is None:
      kv_length = int(attn_mask.shape[-1])
      if kv_length > first_indexer.token_budget:
        total_kv_len = int(hidden_states.shape[1])

    if total_kv_len is None or total_kv_len <= first_indexer.token_budget:
      return None
    max_blocks = total_kv_len // first_indexer.compress_ratio
    if max_blocks <= first_indexer.block_topk:
      return None
    block_tokens = int(max_blocks * first_indexer.compress_ratio)
    block_starts = torch.arange(
        0,
        block_tokens,
        int(first_indexer.compress_ratio),
        device=hidden_states.device,
        dtype=torch.int32,
    ).unsqueeze(0)
    batch_size = int(hidden_states.shape[0])
    if batch_size > 1:
      block_starts = torch.cat([block_starts] * batch_size, dim=0)
    return rope_module(hidden_states, block_starts)

  def forward(
      self,
      input_ids: torch.Tensor | None = None,
      positions: torch.Tensor | None = None,
      past_key_values: Any = None,
      valid_mask: torch.Tensor | None = None,
      inputs_embeds: torch.Tensor | None = None,
      ple_input_ids: torch.Tensor | None = None,
      per_layer_embeddings: torch.Tensor | None = None,
      **kwargs: Any,
  ) -> tuple[torch.Tensor, Any]:
    """Runs the full decoder stack and returns `(hidden_states, cache)`."""
    if inputs_embeds is not None:
      embed_weight = self.embed_tokens.weight
      hidden_states = (
          inputs_embeds.to(embed_weight.dtype)
          if embed_weight.is_floating_point()
          else inputs_embeds
      )
    else:
      hidden_states = self.embed_tokens(input_ids)

    batch_size, seq_len, _ = hidden_states.shape
    if positions is None:
      positions = torch.arange(
          seq_len, device=hidden_states.device, dtype=torch.int32
      ).unsqueeze(0)

    ple_layer_ids = getattr(self.config, "ple_layer_ids", None) or []
    if ple_layer_ids and ple_input_ids is None and per_layer_embeddings is None:
      if input_ids is not None:
        ple_input_ids = input_ids
      else:
        ple_input_ids = torch.zeros(
            (batch_size, seq_len),
            dtype=torch.int32,
            device=hidden_states.device,
        )
      if valid_mask is not None:
        eos_id = _resolve_eos_token_id(self.config)
        ple_input_ids = torch.where(
            valid_mask > 0,
            ple_input_ids,
            torch.full_like(ple_input_ids, eos_id),
        )

    if hasattr(self.rotary_emb, "data") and self.rotary_emb.data is not None:
      rope_data = self.rotary_emb.data
      if isinstance(rope_data, dict):
        rope_data = rope_data["full_attention"]
      cos, sin = rope_data
      if cos.ndim == 2:
        cos = cos.unsqueeze(0)
        sin = sin.unsqueeze(0)
      position_embeddings = (cos, sin)
    else:
      position_embeddings = self.rotary_emb(hidden_states, positions)

    block_position_embeddings = self._compute_qsa_block_position_embeddings(
        hidden_states, past_key_values, kwargs.get("attention_mask")
    )

    use_hc_composites = self.hyper_connection_mixer.use_hc_composites
    if use_hc_composites:
      # Flat `[B, S, hc * D]` streams consumed by the `odml.hc_*` composites.
      hidden_states = torch.cat([hidden_states] * self.config.hc_count, dim=-1)
    else:
      stream = hidden_states.reshape(
          batch_size * seq_len, 1, self.config.hidden_size
      )
      hidden_states = torch.cat([stream] * self.config.hc_count, dim=1)

    mtp_hidden_out = kwargs.pop("mtp_hidden_out", None)

    for layer in self.layers:
      hidden_states = layer(
          hidden_states,
          position_embeddings,
          positions,
          past_key_values=past_key_values,
          valid_mask=valid_mask,
          ple_input_ids=ple_input_ids,
          per_layer_embeddings=per_layer_embeddings,
          block_position_embeddings=block_position_embeddings,
          batch_size=batch_size,
          seq_len=seq_len,
          **kwargs,
      )

    if mtp_hidden_out is not None:
      # Official Qwen4 MTP consumes the materialized pre-final-mixer HC
      # multi-stream residual (`[B, S, hc_count * D]`), i.e. the same tensor
      # the final mixer reads.
      mtp_hidden_out.append(
          hidden_states.reshape(
              batch_size,
              seq_len,
              self.config.hc_count * self.config.hidden_size,
          )
      )

    if use_hc_composites:
      mixed_final, _, _ = self.hyper_connection_mixer.forward_hc_composite(
          hidden_states
      )
    else:
      mixed_final = self.hyper_connection_mixer(
          hidden_states, batch_size=batch_size, seq_len=seq_len
      )
    assert isinstance(mixed_final, torch.Tensor)
    return mixed_final, past_key_values


class Qwen4ExpStaticForCausalLM(nn.Module):
  """Static Qwen4-Exp CausalLM model for LiteRT-LM export."""

  _can_compile_fullgraph = True
  _supports_attention_backend = True

  def __init__(self, config: Qwen4ExpConfig | Qwen4ExpTextConfig):
    """Initializes the static CausalLM model."""
    super().__init__()
    text_config: Any = copy.deepcopy(unwrap_config(config))
    self.config = text_config
    self.generation_config = transformers.GenerationConfig.from_model_config(
        text_config
    )
    self.model = Qwen4ExpStaticModel(text_config)
    self.lm_head = nn.Linear(
        text_config.hidden_size, text_config.vocab_size, bias=False
    )
    if getattr(text_config, "tie_word_embeddings", False):
      self.lm_head.weight = self.model.embed_tokens.weight

  @classmethod
  def from_hf_model(cls, hf_model: Any) -> "Qwen4ExpStaticForCausalLM":
    """Constructs `Qwen4ExpStaticForCausalLM` from an HF or meta model."""
    config = copy.deepcopy(unwrap_config(hf_model.config))
    if any(p.is_meta for p in hf_model.parameters()):
      with weights_loader_lib.init_params_on_meta():
        static_model = cls(config)
      param_dtype = next(
          (
              p.dtype
              for p in hf_model.parameters()
              if p is not None and p.is_floating_point()
          ),
          torch.float32,
      )
      weights_loader_lib.cast_params_(static_model, param_dtype)
      if getattr(config, "tie_word_embeddings", False):
        static_model.lm_head.weight = static_model.model.embed_tokens.weight
      state_dict = hf_model.state_dict()
      cleaned_buffers = {}
      for key, val in state_dict.items():
        if val is not None and not val.is_meta:
          if key.startswith("model.language_model."):
            cleaned_buffers["model." + key[len("model.language_model.") :]] = (
                val
            )
          else:
            cleaned_buffers[key] = val
      if cleaned_buffers:
        static_model.load_state_dict(cleaned_buffers, strict=False)
      return static_model

    static_model = cls(config)
    state_dict = hf_model.state_dict()
    cleaned_state_dict = {}
    for key, val in state_dict.items():
      if key.startswith("model.language_model."):
        cleaned_state_dict["model." + key[len("model.language_model.") :]] = val
      else:
        cleaned_state_dict[key] = val
    result = static_model.load_state_dict(cleaned_state_dict, strict=False)
    buffer_names = {name for name, _ in static_model.named_buffers()}
    missing = [key for key in result.missing_keys if key not in buffer_names]
    unexpected = [
        key
        for key in result.unexpected_keys
        if not key.startswith((
            "model.visual.",
            "visual.",
            "vision_tower.",
            "mtp.",
            "model.mtp.",
        ))
    ]
    if missing or unexpected:
      raise ValueError(
          "Qwen4-Exp weight mapping mismatch; refusing to export with random"
          f" weights. missing={missing[:20]} (total {len(missing)}),"
          f" unexpected={unexpected[:20]} (total {len(unexpected)})"
      )
    return static_model

  def get_input_embeddings(self) -> nn.Module:
    """Returns input token embedding layer."""
    return self.model.embed_tokens

  def set_input_embeddings(self, value: nn.Module) -> None:
    """Replaces input token embedding layer."""
    cast(Any, self.model).embed_tokens = value

  def get_output_embeddings(self) -> nn.Module:
    """Returns output LM head projection."""
    return self.lm_head

  def set_output_embeddings(self, new_embeddings: nn.Module) -> None:
    """Replaces output LM head projection."""
    cast(Any, self).lm_head = new_embeddings

  def set_attn_implementation(self, implementation: str) -> None:
    """Sets attention backend across model and attention submodules."""
    # pylint: disable=protected-access
    self.config._attn_implementation = implementation
    if hasattr(self.model, "config"):
      self.model.config._attn_implementation = implementation
    for layer in getattr(self.model, "layers", []):
      if hasattr(layer, "self_attn"):
        layer.self_attn.config._attn_implementation = implementation
    # pylint: enable=protected-access

  def forward(
      self,
      input_ids: torch.Tensor | None = None,
      positions: torch.Tensor | None = None,
      past_key_values: Any = None,
      valid_mask: torch.Tensor | None = None,
      inputs_embeds: torch.Tensor | None = None,
      position_ids: torch.Tensor | None = None,
      return_dict: bool = False,
      **kwargs: Any,
  ) -> (
      tuple[torch.Tensor, Any]
      | tuple[torch.Tensor, Any, torch.Tensor]
      | modeling_outputs.CausalLMOutputWithPast
  ):
    """Computes CausalLM logits and updated state cache."""
    # `export_hf` passes `logits_to_keep=1` for prefill signatures whose logits
    # are emitted only to keep a live consumer (the runtime samples from the
    # decode signature). Honoring it avoids an `[1, S, vocab]` fp32 output and a
    # full-sequence `lm_head` matmul per prefill chunk.
    logits_to_keep = kwargs.pop("logits_to_keep", None)
    output_hidden_states = bool(kwargs.pop("output_hidden_states", False))
    if positions is None:
      positions = position_ids
    tokens = input_ids if input_ids is not None else inputs_embeds
    if tokens is None:
      raise ValueError("Either input_ids or inputs_embeds must be provided.")
    if positions is None:
      positions = torch.arange(
          tokens.shape[1], device=tokens.device, dtype=torch.int32
      ).unsqueeze(0)

    if "attention_mask" not in kwargs or kwargs["attention_mask"] is None:
      seq_len = tokens.shape[1]
      pos_1d = positions[0] if positions.ndim == 2 else positions.view(-1)
      cache_len = seq_len
      if past_key_values is not None and hasattr(past_key_values, "layers"):
        for layer in past_key_values.layers:
          layer_keys = getattr(layer, "keys", None)
          if isinstance(layer_keys, torch.Tensor) and layer_keys.ndim == 4:
            if layer_keys.shape[2] >= seq_len or layer_keys.shape[3] >= seq_len:
              cache_len = (
                  layer_keys.shape[2]
                  if layer_keys.shape[2] >= seq_len
                  else layer_keys.shape[3]
              )
              break
      cache_pos = torch.arange(cache_len, device=tokens.device).view(
          1, 1, 1, cache_len
      )
      q_pos = pos_1d.view(1, 1, seq_len, 1).to(tokens.device)
      causal_bool = cache_pos <= q_pos
      if valid_mask is not None:
        vm = (valid_mask > 0).view(tokens.shape[0], 1, seq_len, 1)
        causal_bool = causal_bool & vm
      kwargs["attention_mask"] = torch.where(
          causal_bool,
          torch.zeros((1,), dtype=torch.float32, device=tokens.device),
          torch.full((1,), -1e4, dtype=torch.float32, device=tokens.device),
      )

    hidden_states, past_key_values = self.model(
        input_ids,
        positions,
        past_key_values=past_key_values,
        valid_mask=valid_mask,
        inputs_embeds=inputs_embeds,
        **kwargs,
    )
    if (
        isinstance(logits_to_keep, int)
        and not isinstance(logits_to_keep, bool)
        and 0 < logits_to_keep < hidden_states.shape[1]
    ):
      hidden_states = hidden_states[:, -logits_to_keep:, :]
    logits = self.lm_head(hidden_states)
    if return_dict:
      return modeling_outputs.CausalLMOutputWithPast(
          logits=logits,
          hidden_states=(hidden_states,) if output_hidden_states else None,
          **utils.model_output_cache_kwargs(
              modeling_outputs.CausalLMOutputWithPast, past_key_values
          ),
      )
    if output_hidden_states:
      return logits, past_key_values, hidden_states
    return logits, past_key_values


def _apply_vision_rotary_pos_emb(
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Applies 2D rotary embeddings in fp32 (`rank <= 4`, `dim 0 == 1` when 4D)."""
  orig_q_dtype = query.dtype
  orig_k_dtype = key.dtype
  qf = query.float()
  kf = key.float()
  if query.ndim == 4:
    cos_f = cos.reshape(1, -1, 1, cos.shape[-1]).float()
    sin_f = sin.reshape(1, -1, 1, sin.shape[-1]).float()
  else:
    cos_f = cos.unsqueeze(-2).float()
    sin_f = sin.unsqueeze(-2).float()
  q_embed = (qf * cos_f) + (rotate_half(qf) * sin_f)
  k_embed = (kf * cos_f) + (rotate_half(kf) * sin_f)
  return q_embed.to(orig_q_dtype), k_embed.to(orig_k_dtype)


def compute_vision_grid_constants(
    grid_h: int,
    grid_w: int,
    num_grid_per_side: int,
    spatial_merge_size: int,
    rotary_dim: int,
    theta: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
  """Precomputes `(interp_indices, interp_weights, cos, sin)` on CPU."""
  total_patches = grid_h * grid_w
  within = torch.arange(total_patches, dtype=torch.long)
  blocks_w = grid_w // spatial_merge_size
  in_col = within % spatial_merge_size
  in_row = (within // spatial_merge_size) % spatial_merge_size
  block_col = (within // (spatial_merge_size * spatial_merge_size)) % blocks_w
  block_row = within // (spatial_merge_size * spatial_merge_size * blocks_w)
  row = block_row * spatial_merge_size + in_row
  col = block_col * spatial_merge_size + in_col

  def _bilinear_axis(
      pos: torch.Tensor, size: int
  ) -> tuple[torch.Tensor, torch.Tensor]:
    denom = max(1, size - 1)
    src = pos.to(torch.float32) * float(num_grid_per_side - 1) / float(denom)
    flr = torch.floor(src)
    offsets = torch.arange(0, 2, dtype=torch.float32)
    taps = (flr.long()[:, None] + offsets.long()).clamp(
        0, num_grid_per_side - 1
    )
    dist = (src[:, None] - flr[:, None] - offsets).abs()
    weights = (1.0 - dist).clamp(min=0.0)
    return taps, weights

  h_taps, h_weights = _bilinear_axis(row, grid_h)
  w_taps, w_weights = _bilinear_axis(col, grid_w)
  interp_indices = (
      h_taps[:, :, None] * num_grid_per_side + w_taps[:, None, :]
  ).reshape(-1, 4)
  interp_weights = (h_weights[:, :, None] * w_weights[:, None, :]).reshape(
      -1, 4
  )

  pos_ids = torch.stack([row, col], dim=-1).to(torch.float32)
  inv_freq = 1.0 / (
      theta
      ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim)
  )
  freqs = (pos_ids.unsqueeze(-1) * inv_freq).reshape(total_patches, -1)
  emb = torch.cat((freqs, freqs), dim=-1)
  return interp_indices, interp_weights, emb.cos(), emb.sin()


class Qwen4ExpStaticVisionPatchEmbed(nn.Module):
  """`rank <= 4` patch embedder reshaping 5D `Conv3d` weights to 2D `Linear`."""

  def __init__(self, config: Any):
    """Initializes 2D `proj` (`[embed_dim, C * T_p * P * P]`) with hook."""
    super().__init__()
    patch_sz = config.patch_size
    self.patch_size = (
        int(patch_sz[0])
        if isinstance(patch_sz, (list, tuple))
        else int(patch_sz)
    )
    temp_sz = config.temporal_patch_size
    self.temporal_patch_size = (
        int(temp_sz[0]) if isinstance(temp_sz, (list, tuple)) else int(temp_sz)
    )
    self.in_channels = int(config.in_channels)
    self.embed_dim = int(config.hidden_size)
    in_features = (
        self.in_channels
        * self.temporal_patch_size
        * self.patch_size
        * self.patch_size
    )
    self.proj_linear = nn.Linear(in_features, self.embed_dim, bias=True)

    def _remap_hf_conv3d_state_dict(
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: Any,
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
      del local_metadata, strict, missing_keys, unexpected_keys, error_msgs
      w_key = f"{prefix}proj.weight"
      if w_key in state_dict:
        w = state_dict.pop(w_key)
        state_dict[f"{prefix}proj_linear.weight"] = w.reshape(w.shape[0], -1)
      b_key = f"{prefix}proj.bias"
      if b_key in state_dict:
        state_dict[f"{prefix}proj_linear.bias"] = state_dict.pop(b_key)

    self._register_load_state_dict_pre_hook(_remap_hf_conv3d_state_dict)

  def forward(self, flat_patches: torch.Tensor) -> torch.Tensor:
    """Projects `[num_patches, C * T_p * P * P]` patches in `rank == 2`."""
    target_dtype = self.proj_linear.weight.dtype
    return self.proj_linear(flat_patches.to(target_dtype))


class Qwen4ExpStaticVisionMLP(nn.Module):
  """Static vision MLP matching `Qwen4ExpVisionMLP`."""

  def __init__(self, config: Any):
    """Initializes `linear_fc1` and `linear_fc2`."""
    super().__init__()
    self.hidden_size = int(config.hidden_size)
    self.intermediate_size = int(config.intermediate_size)
    self.linear_fc1 = nn.Linear(
        self.hidden_size, self.intermediate_size, bias=True
    )
    self.linear_fc2 = nn.Linear(
        self.intermediate_size, self.hidden_size, bias=True
    )
    self.act_fn = activations.ACT2FN[config.hidden_act]

  def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
    """Applies vision feed-forward block."""
    return self.linear_fc2(self.act_fn(self.linear_fc1(hidden_state)))


class Qwen4ExpStaticVisionAttention(nn.Module):
  """Single-frame `rank <= 4` bidirectional vision attention without `split`."""

  def __init__(self, config: Any):
    """Initializes fused `qkv` and `proj` matching `Qwen4ExpVisionAttention`."""
    super().__init__()
    self.dim = int(config.hidden_size)
    self.num_heads = int(config.num_heads)
    self.head_dim = self.dim // self.num_heads
    self.num_key_value_groups = 1
    self.qkv = nn.Linear(self.dim, self.dim * 3, bias=True)
    self.proj = nn.Linear(self.dim, self.dim, bias=True)
    self.scaling = self.head_dim**-0.5
    self.config = config
    self.attention_dropout = 0.0
    self.is_causal = False

  def forward(
      self,
      hidden_states: torch.Tensor,
      position_embeddings: tuple[torch.Tensor, torch.Tensor],
      attention_mask: torch.Tensor | None = None,
  ) -> torch.Tensor:
    """Computes full-frame bidirectional SDPA in `rank <= 4` (`dim 0 == 1`).

    Args:
      hidden_states: `[N, D]` (or `[1, N, D]`) patch hidden states.
      position_embeddings: `(cos, sin)` 2D RoPE tables, `[N, head_dim]`.
      attention_mask: Optional additive `[1, 1, N]` key mask (0 for valid
        patches, a large negative value for padding).

    Returns:
      The attention output with the same shape as `hidden_states`.
    """
    is_2d = hidden_states.ndim == 2
    seq_length = hidden_states.shape[0] if is_2d else hidden_states.shape[1]
    qkv_states = self.qkv(hidden_states)
    query_states = qkv_states[..., : self.dim].reshape(
        1, seq_length, self.num_heads, self.head_dim
    )
    key_states = qkv_states[..., self.dim : 2 * self.dim].reshape(
        1, seq_length, self.num_heads, self.head_dim
    )
    value_states = qkv_states[..., 2 * self.dim :].reshape(
        1, seq_length, self.num_heads, self.head_dim
    )
    cos, sin = position_embeddings
    query_states, key_states = _apply_vision_rotary_pos_emb(
        query_states, key_states, cos, sin
    )
    q_4d = query_states.transpose(1, 2)
    k_4d = key_states.transpose(1, 2)
    v_4d = value_states.transpose(1, 2)
    attn_weights = torch.matmul(q_4d, k_4d.transpose(2, 3)) * self.scaling
    if attention_mask is not None:
      # Add in 3D (`[H, N, N] + [1, 1, N]`): the scores leave the 3D
      # `BATCH_MATMUL` in TFLite, so a 4D add would be a mixed-rank ADD.
      attn_weights = (
          attn_weights.reshape(self.num_heads, seq_length, seq_length)
          + attention_mask.reshape(1, 1, seq_length).to(attn_weights.dtype)
      ).reshape(1, self.num_heads, seq_length, seq_length)
    attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(
        q_4d.dtype
    )
    attn_out = torch.matmul(attn_weights, v_4d).transpose(1, 2)
    if is_2d:
      return self.proj(attn_out.reshape(seq_length, self.dim))
    return self.proj(attn_out.reshape(1, seq_length, self.dim))


class Qwen4ExpStaticVisionLayerNorm(nn.Module):
  """Rank-preserving LayerNorm avoiding 3D `[1, N, D]` lowering before FC."""

  def __init__(self, normalized_shape: int, eps: float = 1e-6):
    """Initializes `weight` and `bias` matching `nn.LayerNorm` state dict."""
    super().__init__()
    self.normalized_shape = (int(normalized_shape),)
    self.eps = float(eps)
    self.weight = nn.Parameter(torch.ones(int(normalized_shape)))
    self.bias = nn.Parameter(torch.zeros(int(normalized_shape)))

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    """Computes LayerNorm in fp32, preserving `x.ndim` (e.g. 2D `[N, D]`)."""
    xf = x.float()
    m = xf.mean(dim=-1, keepdim=True)
    c = xf - m
    v = (c * c).mean(dim=-1, keepdim=True)
    out = (
        c * torch.rsqrt(v + self.eps) * self.weight.float() + self.bias.float()
    )
    return out.type_as(x)


class Qwen4ExpStaticVisionBlock(nn.Module):
  """Static vision encoder block matching `Qwen4ExpVisionBlock`."""

  def __init__(self, config: Any):
    """Initializes LayerNorms, bidirectional attention, and MLP."""
    super().__init__()
    self.norm1 = Qwen4ExpStaticVisionLayerNorm(
        int(config.hidden_size), eps=1e-6
    )
    self.norm2 = Qwen4ExpStaticVisionLayerNorm(
        int(config.hidden_size), eps=1e-6
    )
    self.attn = Qwen4ExpStaticVisionAttention(config)
    self.mlp = Qwen4ExpStaticVisionMLP(config)

  def forward(
      self,
      hidden_states: torch.Tensor,
      position_embeddings: tuple[torch.Tensor, torch.Tensor],
      attention_mask: torch.Tensor | None = None,
  ) -> torch.Tensor:
    """Runs residual vision block (optional additive key `attention_mask`)."""
    hidden_states = hidden_states + self.attn(
        self.norm1(hidden_states), position_embeddings, attention_mask
    )
    return hidden_states + self.mlp(self.norm2(hidden_states))


class Qwen4ExpStaticVisionPatchMerger(nn.Module):
  """Spatial `m x m` patch merger matching `Qwen4ExpVisionPatchMerger`."""

  def __init__(self, config: Any):
    """Initializes merger LayerNorm and 2-layer GELU projection."""
    super().__init__()
    self.in_hidden_size = int(config.hidden_size)
    self.spatial_merge_unit = int(config.spatial_merge_size) ** 2
    self.hidden_size = self.in_hidden_size * self.spatial_merge_unit
    self.norm = Qwen4ExpStaticVisionLayerNorm(self.in_hidden_size, eps=1e-6)
    self.linear_fc1 = nn.Linear(self.hidden_size, self.hidden_size, bias=True)
    self.act_fn = nn.GELU()
    self.linear_fc2 = nn.Linear(
        self.hidden_size, int(config.out_hidden_size), bias=True
    )

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    """Merges groups of `spatial_merge_size^2` tokens to `out_hidden_size`."""
    is_2d = x.ndim == 2
    normed = self.norm(x.reshape(-1, self.in_hidden_size))
    merged = normed.reshape(-1, self.hidden_size)
    out = self.linear_fc2(self.act_fn(self.linear_fc1(merged)))
    return out if is_2d else out.unsqueeze(0)


class Qwen4ExpStaticVisionModel(nn.Module):
  """Static `rank <= 4` vision tower matching `model.visual.*` checkpoints."""

  def __init__(self, config: Any):
    """Initializes patch embed, pos embed, rotary, blocks, and merger."""
    super().__init__()
    self.config = config
    self.spatial_merge_size = int(config.spatial_merge_size)
    patch_sz = config.patch_size
    self.patch_size = (
        int(patch_sz[0])
        if isinstance(patch_sz, (list, tuple))
        else int(patch_sz)
    )
    temp_sz = config.temporal_patch_size
    self.temporal_patch_size = (
        int(temp_sz[0]) if isinstance(temp_sz, (list, tuple)) else int(temp_sz)
    )
    self.in_channels = int(config.in_channels)
    self.hidden_size = int(config.hidden_size)
    self.out_hidden_size = int(config.out_hidden_size)
    self.num_grid_per_side = int(int(config.num_position_embeddings) ** 0.5)
    self.head_dim = self.hidden_size // int(config.num_heads)
    self.rotary_dim = self.head_dim // 2

    self.patch_embed = Qwen4ExpStaticVisionPatchEmbed(config)
    self.pos_embed = nn.Embedding(
        int(config.num_position_embeddings), self.hidden_size
    )
    self.blocks = nn.ModuleList(
        [Qwen4ExpStaticVisionBlock(config) for _ in range(int(config.depth))]
    )
    self.merger = Qwen4ExpStaticVisionPatchMerger(config)
    self._static_grid_hw: tuple[int, int] | None = None
    self.register_buffer("_grid_interp_idx", None, persistent=False)
    self.register_buffer("_grid_interp_w", None, persistent=False)
    self.register_buffer("_grid_cos", None, persistent=False)
    self.register_buffer("_grid_sin", None, persistent=False)
    self.register_buffer("_grid_pos_embeds", None, persistent=False)
    self.register_buffer("_grid_patch_proj_w", None, persistent=False)
    self.register_buffer("_grid_patch_proj_b", None, persistent=False)
    # Per-temporal-frame `[D_vis, P * P * C]` HWC slices of the `Conv3d` patch
    # embedding (`W_t = W[:, :, t]`), used when two distinct frames (a video
    # frame pair) are encoded: `W_0 @ x_0 + W_1 @ x_1 + b`.
    self.register_buffer("_grid_patch_proj_w_t0", None, persistent=False)
    self.register_buffer("_grid_patch_proj_w_t1", None, persistent=False)
    # `[D_vis, S * S]` position-embedding table (`S = num_grid_per_side`) used
    # as a `FULLY_CONNECTED` weight by `encode_super_patches_dynamic`, plus its
    # small constants (set by `prepare_static_grid` so Converter V2 keeps them).
    self.register_buffer("_dyn_pos_table", None, persistent=False)
    self.register_buffer("_dyn_sub_offsets", None, persistent=False)
    self.register_buffer("_dyn_grid_index", None, persistent=False)
    self.register_buffer("_dyn_inv_freq", None, persistent=False)

  def prepare_static_grid(
      self, grid_h: int, grid_w: int, weights_loader: Any = None
  ) -> None:
    """Precomputes CPU grid buffers so Converter V2 meta tracing preserves values."""
    interp_idx, interp_w, cos, sin = compute_vision_grid_constants(
        grid_h=grid_h,
        grid_w=grid_w,
        num_grid_per_side=self.num_grid_per_side,
        spatial_merge_size=self.spatial_merge_size,
        rotary_dim=self.rotary_dim,
    )
    self._static_grid_hw = (grid_h, grid_w)
    self._grid_interp_idx = interp_idx
    self._grid_interp_w = interp_w
    self._grid_cos = cos
    self._grid_sin = sin
    self._dyn_sub_offsets, self._dyn_grid_index, self._dyn_inv_freq = (
        self._dynamic_grid_constants()
    )
    pos_w: torch.Tensor | None = None
    if not self.pos_embed.weight.is_meta:
      pos_w = self.pos_embed.weight.detach().cpu()
    elif callable(weights_loader):
      for key in (
          "model.visual.pos_embed.weight",
          "visual.pos_embed.weight",
          "model.vision_tower.pos_embed.weight",
          "vision_tower.pos_embed.weight",
      ):
        try:
          pos_w = weights_loader(key)
          break
        except KeyError:
          continue
    if pos_w is not None:
      with torch.no_grad():
        self._grid_pos_embeds = (
            F.embedding(interp_idx, pos_w.float()) * interp_w.unsqueeze(-1)
        ).sum(dim=1)
        self._dyn_pos_table = pos_w.float().t().contiguous()
    proj_w: torch.Tensor | None = None
    proj_b: torch.Tensor | None = None
    if not self.patch_embed.proj_linear.weight.is_meta:
      proj_w = self.patch_embed.proj_linear.weight.detach().cpu()
      proj_b = self.patch_embed.proj_linear.bias.detach().cpu()
    elif callable(weights_loader):
      for w_key in (
          "model.visual.patch_embed.proj_linear.weight",
          "visual.patch_embed.proj_linear.weight",
          "model.visual.patch_embed.proj.weight",
          "visual.patch_embed.proj.weight",
      ):
        try:
          proj_w = weights_loader(w_key)
          break
        except KeyError:
          continue
      for b_key in (
          "model.visual.patch_embed.proj_linear.bias",
          "visual.patch_embed.proj_linear.bias",
          "model.visual.patch_embed.proj.bias",
          "visual.patch_embed.proj.bias",
      ):
        try:
          proj_b = weights_loader(b_key)
          break
        except KeyError:
          continue
    if proj_w is not None and proj_b is not None:
      with torch.no_grad():
        w_5d = proj_w.float().reshape(
            self.hidden_size,
            self.in_channels,
            self.temporal_patch_size,
            self.patch_size,
            self.patch_size,
        )
        # A still image repeats one frame `temporal_patch_size` times, so the
        # temporal slices fold into one weight: `sum_t W_t @ x = (sum_t W_t) x`.
        self._grid_patch_proj_w = self._conv3d_slice_to_hwc(w_5d.sum(dim=2))
        self._grid_patch_proj_b = proj_b.float().contiguous()
        if self.temporal_patch_size == 2:
          self._grid_patch_proj_w_t0 = self._conv3d_slice_to_hwc(w_5d[:, :, 0])
          self._grid_patch_proj_w_t1 = self._conv3d_slice_to_hwc(w_5d[:, :, 1])

  def _conv3d_slice_to_hwc(self, w_4d: torch.Tensor) -> torch.Tensor:
    """Reshapes a `[D, C, P, P]` patch-embed slice to `[D, P * P * C]` (HWC)."""
    return (
        w_4d.permute(0, 2, 3, 1)
        .reshape(
            self.hidden_size,
            self.patch_size * self.patch_size * self.in_channels,
        )
        .contiguous()
    )

  def patchify_nhwc_image(self, images_nhwc: torch.Tensor) -> torch.Tensor:
    """Converts `[1, H, W, C]` RGB image into merge-ordered flat patches."""
    _, height, width, channels = images_nhwc.shape
    p = self.patch_size
    m = self.spatial_merge_size
    grid_h = height // p
    grid_w = width // p
    # Reorder `[1, H, W, C]` -> `[grid_h//m, grid_w//m, m, m, C, P, P]` using
    # <=4D reshapes/transposes so every intermediate op stays rank <= 4.
    total_patches = grid_h * grid_w
    patches_hw = (
        images_nhwc.reshape(grid_h, p, grid_w, p * channels)
        .permute(0, 2, 1, 3)
        .reshape(grid_h, grid_w, p * p * channels)
    )
    merge_ordered = (
        patches_hw.reshape(grid_h // m, m, grid_w // m, m * p * p * channels)
        .permute(0, 2, 1, 3)
        .reshape(total_patches, p, p, channels)
        .permute(0, 3, 1, 2)
        .reshape(total_patches, channels, p * p)
    )
    # Duplicate single image frame across `temporal_patch_size` (`rank == 4`).
    temporal = (
        merge_ordered.unsqueeze(2)
        .expand(total_patches, channels, self.temporal_patch_size, p * p)
        .reshape(total_patches, channels * self.temporal_patch_size * p * p)
    )
    return temporal

  def patchify_super_patches(
      self,
      super_patches: torch.Tensor,
      super_patches_t1: torch.Tensor | None = None,
  ) -> torch.Tensor:
    """Converts LiteRT-LM merged super-patches into merge-ordered flat patches.

    `Qwen4DataProcessor` patchifies with `merge_patches=true`: `images` is
    `[1, N, (m * P) * (m * P) * C]`, one row-major `(m * P) x (m * P)` RGB tile
    per merge group, tiles in row-major order over the image. That is already
    Qwen's merge order (`[grid_h // m, grid_w // m, m, m]`), so only the pixels
    inside each tile are regrouped into `m * m` patches of `[C, P, P]`.

    Args:
      super_patches: `[1, N, (m * P)^2 * C]` normalized RGB super-patches of
        temporal frame 0.
      super_patches_t1: Optional super-patches of temporal frame 1 (a video
        frame pair, `temporal_patch_size == 2`), same layout and grid. If
        `None`, frame 0 is repeated across `temporal_patch_size` (a still
        image).

    Returns:
      `[N * m * m, C * T_p * P * P]` patches, like `patchify_nhwc_image`.
    """
    num_groups = super_patches.shape[1]
    p = self.patch_size
    m = self.spatial_merge_size
    c = self.in_channels
    total_patches = num_groups * m * m
    frame_0 = self._super_patches_to_chw_patches(super_patches)
    if super_patches_t1 is None:
      return (
          frame_0.unsqueeze(2)
          .expand(total_patches, c, self.temporal_patch_size, p * p)
          .reshape(total_patches, c * self.temporal_patch_size * p * p)
      )
    if self.temporal_patch_size != 2:
      raise ValueError(
          "Two-frame super-patches need temporal_patch_size == 2, got"
          f" {self.temporal_patch_size}."
      )
    frame_1 = self._super_patches_to_chw_patches(super_patches_t1)
    # `[N', C, P * P]` x 2 -> `[N', C, 2, P * P]`: the `Conv3d` `(C, T, P, P)`
    # row layout of HF `pixel_values_videos`.
    return torch.stack([frame_0, frame_1], dim=2).reshape(
        total_patches, c * 2 * p * p
    )

  def _super_patches_to_chw_patches(
      self, super_patches: torch.Tensor
  ) -> torch.Tensor:
    """Regroups `[1, N, (m * P)^2 * C]` tiles into `[N * m * m, C, P * P]`."""
    num_groups = super_patches.shape[1]
    p = self.patch_size
    m = self.spatial_merge_size
    c = self.in_channels
    total_patches = num_groups * m * m
    return (
        super_patches.reshape(num_groups * m, p, m, p * c)
        .permute(0, 2, 1, 3)
        .reshape(total_patches, p, p, c)
        .permute(0, 3, 1, 2)
        .reshape(total_patches, c, p * p)
    )

  def _super_patches_to_hwc_patches(
      self, super_patches: torch.Tensor
  ) -> torch.Tensor:
    """Regroups `[1, N, (m * P)^2 * C]` tiles into `[N * m * m, P * P * C]`.

    Stays `rank <= 4` and keeps HWC pixel order inside each patch (matching
    the `_grid_patch_proj_w*` weights).

    Args:
      super_patches: `[1, N, (m * P)^2 * C]` normalized RGB super-patches.

    Returns:
      `[N * m * m, P * P * C]` patches in HWC pixel order.
    """
    num_groups = super_patches.shape[1]
    p = self.patch_size
    m = self.spatial_merge_size
    c = self.in_channels
    patch_dim = p * p * c
    row_pair = super_patches.reshape(1, num_groups * m, p, m * p * c)
    slices = [
        row_pair[..., i * p * c : (i + 1) * p * c].reshape(
            1, num_groups * m, 1, patch_dim
        )
        for i in range(m)
    ]
    return torch.cat(slices, dim=2).reshape(num_groups * m * m, patch_dim)

  def encode_super_patches(
      self, super_patches: torch.Tensor, grid_h: int, grid_w: int
  ) -> torch.Tensor:
    """Encodes the super-patches of a `grid_h x grid_w`-patch image.

    Args:
      super_patches: LiteRT-LM `images` tensor (see `patchify_super_patches`).
      grid_h: Image height in patches.
      grid_w: Image width in patches.

    Returns:
      `[1, N, m * m * D_vis]` features: the `m * m` vision hidden states of each
      merge group, concatenated (the input of the patch merger).
    """
    num_groups = super_patches.shape[1]
    if (
        self._static_grid_hw == (grid_h, grid_w)
        and self._grid_patch_proj_w is not None
        and self._grid_patch_proj_b is not None
        and self._grid_pos_embeds is not None
        and self._grid_cos is not None
        and self._grid_sin is not None
    ):
      m = self.spatial_merge_size
      total_patches = num_groups * m * m
      patches_hwc = self._super_patches_to_hwc_patches(super_patches)
      proj_w = self._grid_patch_proj_w.to(patches_hwc.dtype)
      proj_b = self._grid_patch_proj_b.to(patches_hwc.dtype)
      hidden_states = F.linear(
          patches_hwc, proj_w, proj_b
      ) + self._grid_pos_embeds.reshape(total_patches, -1).to(patches_hwc.dtype)
      cos = self._grid_cos
      sin = self._grid_sin
      for blk in self.blocks:
        hidden_states = blk(hidden_states, (cos, sin))
      return hidden_states.reshape(1, num_groups, -1)
    flat_patches = self.patchify_super_patches(super_patches)
    hidden = self._encode_flat_patches(flat_patches, grid_h, grid_w)
    return hidden.reshape(1, num_groups, -1)

  def _dynamic_grid_constants(
      self,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns `(sub_offsets, grid_index, inv_freq)` for the dynamic encoder.

    `sub_offsets` is `[1, m * m, 2]` `(col, row)` offsets of the sub-patches of
    a merge group in Qwen's 2x2 merge order, `grid_index` is `[1, S]` and
    `inv_freq` is the `[1, rotary_dim / 2]` vision RoPE frequencies.
    """
    m = self.spatial_merge_size
    group_size = m * m
    sub_offsets = torch.tensor(
        [[float(k % m), float(k // m)] for k in range(group_size)],
        dtype=torch.float32,
    ).reshape(1, group_size, 2)
    grid_index = torch.arange(
        self.num_grid_per_side, dtype=torch.float32
    ).reshape(1, -1)
    inv_freq = (
        1.0
        / (
            10000.0
            ** (
                torch.arange(0, self.rotary_dim, 2, dtype=torch.float32)
                / self.rotary_dim
            )
        )
    ).reshape(1, -1)
    return sub_offsets, grid_index, inv_freq

  def _embed_super_patches(
      self,
      super_patches: torch.Tensor,
      super_patches_t1: torch.Tensor | None,
  ) -> torch.Tensor:
    """Applies the patch embedding to one frame or one video frame pair.

    Args:
      super_patches: `[1, N, (m * P)^2 * C]` super-patches of frame 0.
      super_patches_t1: Optional super-patches of frame 1 (same layout).

    Returns:
      `[N * m * m, D_vis]` patch embeddings.
    """
    dtype = super_patches.dtype
    bias = self._grid_patch_proj_b
    if super_patches_t1 is None:
      if self._grid_patch_proj_w is not None and bias is not None:
        return F.linear(
            self._super_patches_to_hwc_patches(super_patches),
            self._grid_patch_proj_w.to(dtype),
            bias.to(dtype),
        )
      return self.patch_embed(self.patchify_super_patches(super_patches))
    if (
        self._grid_patch_proj_w_t0 is not None
        and self._grid_patch_proj_w_t1 is not None
        and bias is not None
    ):
      # Two `FULLY_CONNECTED`s on per-frame HWC patches (`rank == 2`), i.e. the
      # `Conv3d` split over its temporal axis.
      return F.linear(
          self._super_patches_to_hwc_patches(super_patches),
          self._grid_patch_proj_w_t0.to(dtype),
          bias.to(dtype),
      ) + F.linear(
          self._super_patches_to_hwc_patches(super_patches_t1),
          self._grid_patch_proj_w_t1.to(dtype),
      )
    return self.patch_embed(
        self.patchify_super_patches(super_patches, super_patches_t1)
    )

  def encode_super_patches_dynamic(
      self,
      super_patches: torch.Tensor,
      positions_xy: torch.Tensor,
      super_patches_t1: torch.Tensor | None = None,
  ) -> torch.Tensor:
    """Encodes padded super-patches of any aspect ratio from `positions_xy`.

    `Qwen4DataProcessor` keeps the aspect ratio, so an image has `n <= N`
    merge groups on a `grid_w x grid_h` group grid. The runtime pads `images`
    with zeros and `positions_xy` with -1 up to the signature's `N` rows and
    keeps only the first `n` output rows. Everything that depends on the grid
    is computed in-graph from `positions_xy`, matching HF
    `Qwen3_5VisionModel.forward`:

    *   bilinear (align-corners) position-embedding interpolation, as hat
        weights times the `[S * S, D]` table (one `FULLY_CONNECTED`, no gather);
    *   2D RoPE on (row, col) patch coordinates;
    *   an additive key mask so padded patches do not enter attention.

    All per-patch tensors stay 2D `[N * m * m, k]` (GPU-friendly: no
    constant-only or mixed-rank ops).

    Args:
      super_patches: `[1, N, (m * P)^2 * C]` normalized RGB super-patches
        (temporal frame 0).
      positions_xy: `[1, N, 2]` int32 `(x, y)` group coordinates, -1 for padding
        rows.
      super_patches_t1: Optional `[1, N, (m * P)^2 * C]` super-patches of
        temporal frame 1, for one video frame pair (`temporal_patch_size == 2`).
        The patch embedding is then `W_0 @ x_0 + W_1 @ x_1 + b`, exactly HF's
        `Conv3d` on `pixel_values_videos`. If `None`, frame 0 is treated as a
        still image (`(W_0 + W_1) @ x_0 + b`). Passing the same tensor for both
        frames gives the still-image result.

    Returns:
      `[1, N, m * m * D_vis]` features (rows of padded groups are unused).
    """
    num_groups = super_patches.shape[1]
    m = self.spatial_merge_size
    group_size = m * m
    total_patches = num_groups * group_size
    s = self.num_grid_per_side
    dtype = super_patches.dtype

    # Patch embedding on HWC sub-patches.
    hidden_states = self._embed_super_patches(super_patches, super_patches_t1)

    # Group coordinates -> sub-patch (col, row) in Qwen's 2x2 merge order.
    if self._dyn_sub_offsets is not None:
      offsets = self._dyn_sub_offsets
      grid_index = self._dyn_grid_index
      inv_freq = self._dyn_inv_freq
    else:  # Eager use without `prepare_static_grid`.
      offsets, grid_index, inv_freq = (
          t.to(positions_xy.device) for t in self._dynamic_grid_constants()
      )
    pos = positions_xy.reshape(num_groups, 2).to(torch.float32)
    sub = (pos.reshape(num_groups, 1, 2) * float(m) + offsets).reshape(
        total_patches, 2
    )
    col = sub[:, 0:1]
    row = sub[:, 1:2]

    # Grid size in patches from the largest valid coordinate (-1 never wins).
    grid_w = (pos[:, 0:1].amax(dim=0, keepdim=True) + 1.0) * float(m)
    grid_h = (pos[:, 1:2].amax(dim=0, keepdim=True) + 1.0) * float(m)
    src_w = col * float(s - 1) / torch.clamp(grid_w - 1.0, min=1.0)
    src_h = row * float(s - 1) / torch.clamp(grid_h - 1.0, min=1.0)
    weight_h = torch.relu(1.0 - (src_h - grid_index).abs())
    weight_w = torch.relu(1.0 - (src_w - grid_index).abs())
    interp = (
        weight_h.reshape(total_patches, s, 1)
        * weight_w.reshape(total_patches, 1, s)
    ).reshape(total_patches, s * s)
    pos_table = (
        self._dyn_pos_table
        if self._dyn_pos_table is not None
        else self.pos_embed.weight.float().t()
    )
    hidden_states = hidden_states + F.linear(interp, pos_table).to(dtype)

    # 2D RoPE, same layout as `compute_vision_grid_constants`.
    freqs = torch.cat([row * inv_freq, col * inv_freq], dim=-1)
    emb = torch.cat([freqs, freqs], dim=-1)
    cos = emb.cos()
    sin = emb.sin()

    # Additive key mask: 0 for valid patches (col >= 0), <= -1e4 for padding
    # (col in {-2, -1}). Uses `relu(-col)` instead of `clamp(0, 1)` so MLIR
    # does not fuse to `tfl.relu_0_to_1` (unsupported by Metal/OpenCL/XNNPACK).
    attention_mask = (-torch.relu(-col) * 1.0e4).reshape(1, 1, total_patches)

    for blk in self.blocks:
      hidden_states = blk(hidden_states, (cos, sin), attention_mask)
    return hidden_states.reshape(1, num_groups, -1)

  def encode_image_nhwc(self, images_nhwc: torch.Tensor) -> torch.Tensor:
    """Runs patch embed + pos embed + vision blocks on `[1, H, W, 3]`."""
    _, height, width, _ = images_nhwc.shape
    flat_patches = self.patchify_nhwc_image(images_nhwc)
    return self._encode_flat_patches(
        flat_patches, height // self.patch_size, width // self.patch_size
    )

  def _encode_flat_patches(
      self, flat_patches: torch.Tensor, grid_h: int, grid_w: int
  ) -> torch.Tensor:
    """Runs patch embed + pos embed + vision blocks on merge-ordered patches."""
    if (
        self._static_grid_hw == (grid_h, grid_w)
        and self._grid_interp_idx is not None
        and self._grid_interp_w is not None
        and self._grid_cos is not None
        and self._grid_sin is not None
    ):
      interp_idx = self._grid_interp_idx
      interp_w = self._grid_interp_w.to(dtype=flat_patches.dtype)
      cos = self._grid_cos
      sin = self._grid_sin
    else:
      interp_idx, interp_w, cos, sin = compute_vision_grid_constants(
          grid_h=grid_h,
          grid_w=grid_w,
          num_grid_per_side=self.num_grid_per_side,
          spatial_merge_size=self.spatial_merge_size,
          rotary_dim=self.rotary_dim,
      )
      dev = flat_patches.device
      interp_idx = interp_idx.to(device=dev)
      interp_w = interp_w.to(device=dev, dtype=flat_patches.dtype)
      cos = cos.to(device=dev)
      sin = sin.to(device=dev)

    hidden_states = self.patch_embed(flat_patches)
    if (
        self._static_grid_hw == (grid_h, grid_w)
        and self._grid_pos_embeds is not None
    ):
      pos_embeds = self._grid_pos_embeds.reshape(hidden_states.shape[0], -1).to(
          hidden_states.dtype
      )
    else:
      pos_embeds = (
          self.pos_embed(interp_idx).to(hidden_states.dtype)
          * interp_w.unsqueeze(-1)
      ).sum(dim=1)
    hidden_states = hidden_states + pos_embeds
    for blk in self.blocks:
      hidden_states = blk(hidden_states, (cos, sin))
    return hidden_states.unsqueeze(0)


class _Qwen4StaticMultimodalBody(nn.Module):
  """Container holding `language_model` and `visual` under `model.*`."""

  def __init__(self, language_model: Qwen4ExpStaticModel, visual: nn.Module):
    """Initializes `model.language_model` and `model.visual`."""
    super().__init__()
    self.language_model = language_model
    self.visual = visual


class Qwen4ExpStaticForConditionalGeneration(nn.Module):
  """Static multimodal Qwen4 / Qwen4-Exp wrapper for text + vision export."""

  _can_compile_fullgraph = True
  _supports_attention_backend = True
  text_causal_lm: Qwen4ExpStaticForCausalLM
  lm_head: nn.Module

  def __init__(self, config: Any):
    """Initializes static language CausalLM and static `rank <= 4` vision."""
    super().__init__()
    self.config = copy.deepcopy(config)
    text_causal_lm = Qwen4ExpStaticForCausalLM(config)
    # Store `text_causal_lm` outside PyTorch's `_modules` registry so
    # `named_parameters()` emits canonical `model.language_model.*`,
    # `model.visual.*`, and `lm_head.*` checkpoint names without duplicates.
    self.__dict__["text_causal_lm"] = text_causal_lm
    vision_cfg = getattr(config, "vision_config", None)
    if vision_cfg is None:
      vision_cfg = Qwen4ExpVisionConfig(
          out_hidden_size=text_causal_lm.config.hidden_size
      )
    elif isinstance(vision_cfg, dict):
      vision_cfg = Qwen4ExpVisionConfig(**vision_cfg)
    self.model = _Qwen4StaticMultimodalBody(
        language_model=text_causal_lm.model,
        visual=Qwen4ExpStaticVisionModel(vision_cfg),
    )
    self.lm_head = text_causal_lm.lm_head
    self.generation_config = text_causal_lm.generation_config

  def get_text_model(self) -> Qwen4ExpStaticForCausalLM:
    """Returns the static text `Qwen4ExpStaticForCausalLM` wrapper."""
    return self.text_causal_lm

  @property
  def static_model(self) -> Qwen4ExpStaticForCausalLM:
    """Exposes `static_model` for `patch_qwen4_exp_model`."""
    return self.text_causal_lm

  def get_input_embeddings(self) -> nn.Module:
    """Returns input token embedding layer."""
    return self.text_causal_lm.get_input_embeddings()

  def set_input_embeddings(self, value: nn.Module) -> None:
    """Replaces input token embedding layer."""
    self.text_causal_lm.set_input_embeddings(value)

  def get_output_embeddings(self) -> nn.Module:
    """Returns output LM head projection."""
    return self.text_causal_lm.get_output_embeddings()

  def set_output_embeddings(self, new_embeddings: nn.Module) -> None:
    """Replaces output LM head projection."""
    self.text_causal_lm.set_output_embeddings(new_embeddings)
    self.lm_head = self.text_causal_lm.lm_head

  def set_attn_implementation(self, implementation: str) -> None:
    """Sets attention backend across text CausalLM submodules."""
    # pylint: disable=protected-access
    self.config._attn_implementation = implementation
    # pylint: enable=protected-access
    self.text_causal_lm.set_attn_implementation(implementation)

  def forward(self, *args: Any, **kwargs: Any) -> Any:
    """Delegates forward pass to the static text CausalLM."""
    return self.text_causal_lm(*args, **kwargs)
