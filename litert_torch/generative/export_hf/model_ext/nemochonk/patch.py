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
"""Export-specific pieces of the NemoChonk extension.

* StableHLO composites around the reference math of `modeling_nemochonk.py`.
  Each wrapper marks its operands, calls the reference function and marks the
  results, so the composite's decomposition is the reference math itself.
* `ExportOps`, the lowering points used while the model is traced.
* Weight codecs for the routed experts.
"""

from collections.abc import Iterator
import contextlib
from typing import Any

from litert_torch.backend import composite

# Registers torch.ops.tfl.*
from litert_torch.backend.torch_tfl import _ops as _
from litert_torch.generative.export_hf.experimental.composites import short_conv
from litert_torch.generative.export_hf.model_ext.nemochonk import modeling_nemochonk as modeling
from litert_torch.generative.layers import normalization
import torch

MOE_IMPLEMENTATION_CUSTOM_OP = "custom_op"
MOE_IMPLEMENTATION_DECOMPOSED = "decomposed"

WIDE_RESIDUAL_READ = "odml.wide_residual_read"
WIDE_RESIDUAL_WRITE = "odml.wide_residual_write"
CLAMPED_RELU_SQUARE = "odml.clamped_relu_square"
GDP3_BLOCK = "odml.gdp3_block"
DSA_INDEXER = "odml.dsa_indexer"
DSA_SPARSE_ATTENTION = "odml.dsa_sparse_attention"

# MXFP4: 4-bit E2M1 codes (sign, 2 exponent bits, 1 mantissa bit) with one
# shared power-of-two scale per block of consecutive input elements.
E2M1_VALUES = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)  # pyformat: disable
MXFP4_BLOCK = 32
_UE8M0_BIAS = 127
_UE8M0_NAN = 255


def mxfp4_decode(
    codes_u8: torch.Tensor, scales_u8: torch.Tensor
) -> torch.Tensor:
  """Decodes packed MXFP4 weights to float32.

  Byte `i` of a row holds element `2 * i` in its low nibble and element
  `2 * i + 1` in its high nibble. Each block of `MXFP4_BLOCK` consecutive
  elements shares one scale byte `e`, an exponent: the scale is
  `2 ** (e - 127)`, and `e == 255` decodes to a zero scale.

  Args:
    codes_u8: uint8 `[..., K / 2]` packed codes.
    scales_u8: uint8 `[..., K / MXFP4_BLOCK]` block exponents.

  Returns:
    float32 `[..., K]`.

  Raises:
    NotImplementedError: If an input is a meta tensor (no data to decode).
    ValueError: If the dtypes or shapes are not those of packed MXFP4.
  """
  if codes_u8.is_meta or scales_u8.is_meta:
    raise NotImplementedError("MXFP4 decoding needs tensor data.")
  if codes_u8.dtype != torch.uint8 or scales_u8.dtype != torch.uint8:
    raise ValueError("MXFP4 codes and scales must have dtype uint8.")
  leading = tuple(codes_u8.shape[:-1])
  k = codes_u8.shape[-1] * 2
  if k % MXFP4_BLOCK != 0:
    raise ValueError(
        f"MXFP4 row length must be a multiple of {MXFP4_BLOCK}, got {k}."
    )
  if tuple(scales_u8.shape) != (*leading, k // MXFP4_BLOCK):
    raise ValueError(
        f"MXFP4 scales shape {tuple(scales_u8.shape)} does not match codes"
        f" shape {tuple(codes_u8.shape)}."
    )
  nibbles = torch.stack((codes_u8 & 0x0F, codes_u8 >> 4), dim=-1)
  values = torch.tensor(E2M1_VALUES, dtype=torch.float32)[
      nibbles.to(torch.long)
  ]
  exponents = scales_u8.to(torch.int32) - _UE8M0_BIAS
  scales = torch.ldexp(
      torch.ones(scales_u8.shape, dtype=torch.float32), exponents
  )
  scales = torch.where(
      scales_u8 == _UE8M0_NAN, torch.zeros_like(scales), scales
  )
  values = values.reshape(*leading, k // MXFP4_BLOCK, MXFP4_BLOCK)
  return (values * scales.unsqueeze(-1)).reshape(*leading, k)


# ------------------------------------------------------------------------------
# Composites. Operand order and attribute names are the runtime contract.
# ------------------------------------------------------------------------------


def _f32(tensor: torch.Tensor) -> torch.Tensor:
  return tensor.to(torch.float32)


def apply_wide_residual_read(
    streams: torch.Tensor,
    read_w: torch.Tensor,
    norm_w: torch.Tensor,
    *,
    epsilon: float,
    num_streams: int,
) -> torch.Tensor:
  """Emits `odml.wide_residual_read(streams, read_w, norm_w)`."""
  attrs = {"epsilon": float(epsilon), "num_streams": int(num_streams)}
  builder = composite.StableHLOCompositeBuilder(
      name=WIDE_RESIDUAL_READ, attr=attrs
  )
  streams, read_w, norm_w = builder.mark_inputs(
      _f32(streams), _f32(read_w), _f32(norm_w)
  )
  out = modeling.wide_residual_read(streams, read_w, norm_w, **attrs)
  return builder.mark_outputs(out)


def apply_wide_residual_write(
    streams: torch.Tensor,
    update: torch.Tensor,
    ret_w: torch.Tensor,
    write_w: torch.Tensor,
    *,
    num_streams: int,
) -> torch.Tensor:
  """Emits `odml.wide_residual_write(streams, update, ret_w, write_w)`."""
  attrs = {"num_streams": int(num_streams)}
  builder = composite.StableHLOCompositeBuilder(
      name=WIDE_RESIDUAL_WRITE, attr=attrs
  )
  streams, update, ret_w, write_w = builder.mark_inputs(
      _f32(streams), _f32(update), _f32(ret_w), _f32(write_w)
  )
  out = modeling.wide_residual_write(streams, update, ret_w, write_w, **attrs)
  return builder.mark_outputs(out)


def apply_clamped_relu_square(
    x: torch.Tensor, *, clamp_scale: float
) -> torch.Tensor:
  """Emits `odml.clamped_relu_square(x)`."""
  attrs = {"clamp_scale": float(clamp_scale)}
  builder = composite.StableHLOCompositeBuilder(
      name=CLAMPED_RELU_SQUARE, attr=attrs
  )
  x = builder.mark_inputs(_f32(x))
  out = modeling.clamped_relu_square(x, **attrs)
  return builder.mark_outputs(out)


def apply_gdp3_block(
    conv_out: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    z_gate: torch.Tensor,
    a_neg_exp: torch.Tensor,
    dt_bias: torch.Tensor,
    o_norm: torch.Tensor,
    state_in: torch.Tensor,
    *,
    num_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    num_householder: int,
    l2_eps: float,
    rms_eps: float,
    decay_min: float,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Emits `odml.gdp3_block`; returns `(out, state_out)`."""
  attrs = {
      "num_heads": int(num_heads),
      "head_k_dim": int(head_k_dim),
      "head_v_dim": int(head_v_dim),
      "num_householder": int(num_householder),
      "l2_eps": float(l2_eps),
      "rms_eps": float(rms_eps),
      "decay_min": float(decay_min),
  }
  builder = composite.StableHLOCompositeBuilder(name=GDP3_BLOCK, attr=attrs)
  operands = builder.mark_inputs(
      _f32(conv_out),
      _f32(alpha),
      _f32(beta),
      _f32(z_gate),
      _f32(a_neg_exp),
      _f32(dt_bias),
      _f32(o_norm),
      _f32(state_in),
  )
  out, state_out = modeling.gdp3_block(*operands, **attrs)
  return builder.mark_outputs(out, state_out)


def apply_dsa_indexer(
    x: torch.Tensor,
    q_idx: torch.Tensor,
    k_idx_new: torch.Tensor,
    weights_proj_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    k_norm_b: torch.Tensor,
    k_cache_in: torch.Tensor,
    start_pos: torch.Tensor,
    *,
    index_n_heads: int,
    index_head_dim: int,
    topk: int,
    norm_eps: float,
    weight_scale: float,
    topk_fn: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Emits `odml.dsa_indexer`; returns `(topk_indices, k_cache_out)`."""
  attrs = {
      "index_n_heads": int(index_n_heads),
      "index_head_dim": int(index_head_dim),
      "topk": int(topk),
      "norm_eps": float(norm_eps),
      "weight_scale": float(weight_scale),
  }
  builder = composite.StableHLOCompositeBuilder(name=DSA_INDEXER, attr=attrs)
  operands = builder.mark_inputs(
      _f32(x),
      _f32(q_idx),
      _f32(k_idx_new),
      _f32(weights_proj_w),
      _f32(k_norm_w),
      _f32(k_norm_b),
      _f32(k_cache_in),
      start_pos.to(torch.int32),
  )
  topk_indices, k_cache_out = modeling.dsa_indexer(
      *operands, topk_fn=topk_fn, **attrs
  )
  return builder.mark_outputs(topk_indices, k_cache_out)


def apply_dsa_sparse_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    topk_indices: torch.Tensor,
    start_pos: torch.Tensor,
    *,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    scale: float,
    topk: int,
) -> torch.Tensor:
  """Emits `odml.dsa_sparse_attention`."""
  attrs = {
      "n_heads": int(n_heads),
      "n_kv_heads": int(n_kv_heads),
      "head_dim": int(head_dim),
      "scale": float(scale),
      "topk": int(topk),
  }
  builder = composite.StableHLOCompositeBuilder(
      name=DSA_SPARSE_ATTENTION, attr=attrs
  )
  operands = builder.mark_inputs(
      _f32(q),
      _f32(k_cache),
      _f32(v_cache),
      topk_indices.to(torch.int32),
      start_pos.to(torch.int32),
  )
  out = modeling.dsa_sparse_attention(*operands, **attrs)
  return builder.mark_outputs(out)


# ------------------------------------------------------------------------------
# Lowering points.
# ------------------------------------------------------------------------------


class ExportOps(modeling.NemoChonkOps):
  """Lowering points used while tracing the model for export.

  Attributes:
    composites: Whether to emit the NemoChonk composites, `odml.rms_norm` for
      the routed latent norm, and (through the cache layer) `odml.cache_update`.
      When off, the reference math is traced inline.
    short_conv_composite: Whether the GDP3 conv is `odml.short_conv_step`.
    moe_implementation: `custom_op` emits the `moe` custom op for the routed
      experts; `decomposed` traces an exact dense decomposition with standard
      ops, which the CPU can run.
  """

  def __init__(
      self,
      *,
      composites: bool,
      moe_implementation: str = MOE_IMPLEMENTATION_CUSTOM_OP,
      short_conv_composite: bool | None = None,
  ):
    if moe_implementation not in (
        MOE_IMPLEMENTATION_CUSTOM_OP,
        MOE_IMPLEMENTATION_DECOMPOSED,
    ):
      raise ValueError(f"Unknown moe_implementation: {moe_implementation!r}")
    self.composites = bool(composites)
    self.moe_implementation = moe_implementation
    self.short_conv_composite = (
        self.composites
        if short_conv_composite is None
        else bool(short_conv_composite)
    )

  def wide_residual_read(
      self, streams, read_w, norm_w, *, epsilon, num_streams
  ):
    fn = (
        apply_wide_residual_read
        if self.composites
        else modeling.wide_residual_read
    )
    return fn(streams, read_w, norm_w, epsilon=epsilon, num_streams=num_streams)

  def wide_residual_write(
      self, streams, update, ret_w, write_w, *, num_streams
  ):
    fn = (
        apply_wide_residual_write
        if self.composites
        else modeling.wide_residual_write
    )
    return fn(streams, update, ret_w, write_w, num_streams=num_streams)

  def clamped_relu_square(self, x, *, clamp_scale):
    fn = (
        apply_clamped_relu_square
        if self.composites
        else modeling.clamped_relu_square
    )
    return fn(x, clamp_scale=clamp_scale)

  def conv_silu(
      self, qkv, conv_state, conv_weight, num_valid_tokens, *, kernel
  ):
    if not self.short_conv_composite:
      return super().conv_silu(
          qkv, conv_state, conv_weight, num_valid_tokens, kernel=kernel
      )
    return short_conv.apply_short_conv_step(
        qkv,
        conv_state,
        conv_weight,
        None,
        num_valid_tokens,
        conv_L_cache=kernel,
        is_gated=False,
        use_silu=True,
    )

  def gdp3_block(self, *operands, **attrs):
    fn = apply_gdp3_block if self.composites else modeling.gdp3_block
    return fn(*operands, **attrs)

  def dsa_indexer(self, *operands, **attrs):
    fn = apply_dsa_indexer if self.composites else modeling.dsa_indexer
    return fn(*operands, topk_fn=self.topk, **attrs)

  def dsa_sparse_attention(self, *operands, **attrs):
    fn = (
        apply_dsa_sparse_attention
        if self.composites
        else modeling.dsa_sparse_attention
    )
    return fn(*operands, **attrs)

  def rms_norm(self, x, weight, *, eps):
    if not self.composites:
      return super().rms_norm(x, weight, eps=eps)
    ones = torch.ones((x.shape[-1],), dtype=torch.float32, device=x.device)
    return normalization.rms_norm_with_hlfb(x, weight, eps, ones)

  def topk(self, scores, k):
    # Lowers to TOPK_V2: descending, ties to the lower index, int32 indices.
    return torch.ops.tfl.topk_v2(scores, k)[1]

  def routed_experts(self, experts, latent, top_weights, top_indices):
    if self.moe_implementation == MOE_IMPLEMENTATION_DECOMPOSED:
      if experts.storage != "fp32":
        raise ValueError(
            "moe_implementation='decomposed' needs expert_storage='fp32', got"
            f" '{experts.storage}'."
        )
      return modeling.routed_experts_dense(
          latent,
          top_weights,
          top_indices,
          experts.up,
          experts.down,
          clamp_scale=experts.clamp_scale,
      )
    raise NotImplementedError(
        "The routed-expert custom op is not implemented; use"
        " moe_implementation='decomposed'."
    )


@contextlib.contextmanager
def patch_nemochonk_model(model: Any, export_config: Any) -> Iterator[Any]:
  """Swaps the model's lowering points for the export ones while tracing.

  Args:
    model: A `NemoChonkForCausalLM`.
    export_config: The active `ExportableModuleConfig`.

  Yields:
    The patched model. The original lowering points are restored on exit.
  """
  extra_kwargs = getattr(export_config, "extra_kwargs", None) or {}
  composites = bool(getattr(export_config, "apply_gpu_composites", False))
  short_conv_flag = getattr(export_config, "use_short_conv_composite", None)
  # The flag disables the short-conv composite only when it is False.
  short_conv_off = isinstance(short_conv_flag, bool) and not short_conv_flag
  original = model.ops
  model.ops = ExportOps(
      composites=composites,
      short_conv_composite=composites and not short_conv_off,
      moe_implementation=(
          extra_kwargs.get("moe_implementation") or MOE_IMPLEMENTATION_CUSTOM_OP
      ),
  )
  try:
    yield model
  finally:
    model.ops = original
