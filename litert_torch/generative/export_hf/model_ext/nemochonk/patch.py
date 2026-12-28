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
* The `moe` custom op for the routed experts and the layout of the external
  record bank that holds their packed MXFP4 weights.
* Weight codecs for the routed experts.
"""

from collections.abc import Iterator, Mapping, Sequence
import contextlib
import dataclasses
from typing import Any

from flatbuffers import flexbuffers
from litert_torch.backend import composite
from litert_torch.backend import lowerings
from litert_torch.backend.lowerings import utils as lowering_utils

# Registers torch.ops.tfl.*
from litert_torch.backend.torch_tfl import _ops as _
from litert_torch.generative.export_hf.experimental.composites import short_conv
from litert_torch.generative.export_hf.model_ext.nemochonk import modeling_nemochonk as modeling
from litert_torch.generative.layers import normalization
from litert_converter.mlir import ir
import torch

MOE_IMPLEMENTATION_CUSTOM_OP = "custom_op"
MOE_IMPLEMENTATION_DECOMPOSED = "decomposed"

WIDE_RESIDUAL_READ = "odml.wide_residual_read"
WIDE_RESIDUAL_WRITE = "odml.wide_residual_write"
CLAMPED_RELU_SQUARE = "odml.clamped_relu_square"
GDP3_BLOCK = "odml.gdp3_block"
DSA_INDEXER = "odml.dsa_indexer"
DSA_SPARSE_ATTENTION = "odml.dsa_sparse_attention"

# The routed experts are the TFLite custom op "moe" in its two-matrix form
# (no gate branch). Operands: src, top_weights, top_indices, then the weights.
MOE_CUSTOM_CODE = "moe"
MOE_ACTIVATION = "relu_square"
MOE_RECORDS_OPERAND = 3
WEIGHT_TYPE_LUT_RECORDS = "lut_records"
WEIGHT_TYPE_FP32 = "fp32"

# External bank of packed MXFP4 expert records.
RECORDS_FORMAT = "odml.lut_moe_records.v1"
RECORD_ALIGNMENT = 4096
WEIGHT_GROUP = "tflite_weights"
MXFP4_CODE_BITS = 4
MXFP4_CODE_LUT = "e2m1"
MXFP4_SCALE_LUT = "ue8m0"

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
# Routed experts: the `moe` custom op and the external record bank.
# ------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class RecordLayout:
  """Byte layout of one expert record of the `odml.lut_moe_records.v1` bank.

  A record is the checkpoint's packed MXFP4 tensors of one expert, row-major
  and unpadded, in this order: up codes `[Hd, L / 2]`, up scales
  `[Hd, L / 32]`, down codes `[L, Hd / 2]`, down scales `[L, Hd / 32]`. The
  record is then zero-padded to `stride`, a multiple of `RECORD_ALIGNMENT`.

  Attributes:
    hidden_dim: `Hd`, the expert hidden dimension.
    latent_dim: `L`, the expert input and output dimension.
  """

  hidden_dim: int
  latent_dim: int

  @property
  def up_codes_bytes(self) -> int:
    """Size in bytes of the up codes."""
    return self.hidden_dim * self.latent_dim // 2

  @property
  def up_scales_bytes(self) -> int:
    """Size in bytes of the up scales."""
    return self.hidden_dim * self.latent_dim // MXFP4_BLOCK

  @property
  def down_codes_bytes(self) -> int:
    """Size in bytes of the down codes."""
    return self.latent_dim * self.hidden_dim // 2

  @property
  def down_scales_bytes(self) -> int:
    """Size in bytes of the down scales."""
    return self.latent_dim * self.hidden_dim // MXFP4_BLOCK

  @property
  def up_codes_offset(self) -> int:
    """Byte offset of the up codes in the record."""
    return 0

  @property
  def up_scales_offset(self) -> int:
    """Byte offset of the up scales in the record."""
    return self.up_codes_bytes

  @property
  def down_codes_offset(self) -> int:
    """Byte offset of the down codes in the record."""
    return self.up_scales_offset + self.up_scales_bytes

  @property
  def down_scales_offset(self) -> int:
    """Byte offset of the down scales in the record."""
    return self.down_codes_offset + self.down_codes_bytes

  @property
  def payload(self) -> int:
    """Size in bytes of the record without its padding."""
    return self.down_scales_offset + self.down_scales_bytes

  @property
  def stride(self) -> int:
    """Size in bytes of the padded record, a multiple of `RECORD_ALIGNMENT`."""
    return -(-self.payload // RECORD_ALIGNMENT) * RECORD_ALIGNMENT


def record_layout(hidden_dim: int, latent_dim: int) -> RecordLayout:
  """Returns the record layout of experts with the given dimensions."""
  if (
      hidden_dim <= 0
      or latent_dim <= 0
      or hidden_dim % MXFP4_BLOCK
      or latent_dim % MXFP4_BLOCK
  ):
    raise ValueError(
        f"Expert dimensions must be positive multiples of {MXFP4_BLOCK}, got"
        f" hidden_dim={hidden_dim}, latent_dim={latent_dim}."
    )
  return RecordLayout(hidden_dim=hidden_dim, latent_dim=latent_dim)


def decode_records(
    records: torch.Tensor, layout: RecordLayout
) -> tuple[torch.Tensor, torch.Tensor]:
  """Decodes a layer's records to `(up [E, Hd, L], down [E, L, Hd])` floats."""
  num_experts = records.shape[0]
  hidden, latent = layout.hidden_dim, layout.latent_dim

  def piece(offset: int, size: int, rows: int) -> torch.Tensor:
    return records[:, offset : offset + size].reshape(num_experts, rows, -1)

  up = mxfp4_decode(
      piece(layout.up_codes_offset, layout.up_codes_bytes, hidden),
      piece(layout.up_scales_offset, layout.up_scales_bytes, hidden),
  )
  down = mxfp4_decode(
      piece(layout.down_codes_offset, layout.down_codes_bytes, latent),
      piece(layout.down_scales_offset, layout.down_scales_bytes, latent),
  )
  return up, down


def moe_custom_options(**fields: Any) -> bytes:
  """Serializes the FlexBuffers option map of a `moe` custom op."""
  return bytes(flexbuffers.Dumps(dict(fields)))


def _common_moe_options(
    weight_type: str,
    num_experts: int,
    num_active_experts: int,
    model_dim: int,
    hidden_dim: int,
    clamp_scale: float,
) -> dict[str, Any]:
  return {
      "num_experts": int(num_experts),
      "num_active_experts": int(num_active_experts),
      "model_dim": int(model_dim),
      "hidden_dim": int(hidden_dim),
      "weight_type": weight_type,
      # Two matrices per expert and no gate branch:
      # y = W_down @ relu(clamp(W_up @ x)) ** 2.
      "activation": MOE_ACTIVATION,
      "is_gated": False,
      "clamp_scale": float(clamp_scale),
      "renormalized_top_weights": True,
  }


def lut_records_moe_options(
    *,
    num_experts: int,
    num_active_experts: int,
    model_dim: int,
    hidden_dim: int,
    clamp_scale: float,
    bank_index: int,
    block_index: int,
) -> dict[str, Any]:
  """The option map of a `moe` op whose experts are an external record bank."""
  layout = record_layout(hidden_dim, model_dim)
  options = _common_moe_options(
      WEIGHT_TYPE_LUT_RECORDS,
      num_experts,
      num_active_experts,
      model_dim,
      hidden_dim,
      clamp_scale,
  )
  options.update(
      records_format=RECORDS_FORMAT,
      code_bits=MXFP4_CODE_BITS,
      block_size=MXFP4_BLOCK,
      code_lut=MXFP4_CODE_LUT,
      scale_lut=MXFP4_SCALE_LUT,
      expert_stride=layout.stride,
      record_payload_bytes=layout.payload,
      up_codes_offset=layout.up_codes_offset,
      up_scales_offset=layout.up_scales_offset,
      down_codes_offset=layout.down_codes_offset,
      down_scales_offset=layout.down_scales_offset,
      # Ordinal of the MoE layer in this graph, and the fused-block id of the
      # layer in the full model.
      bank_index=int(bank_index),
      block_index=int(block_index),
  )
  return options


def fp32_moe_options(
    *,
    num_experts: int,
    num_active_experts: int,
    model_dim: int,
    hidden_dim: int,
    clamp_scale: float,
) -> dict[str, Any]:
  """The option map of a `moe` op with float expert weights."""
  return _common_moe_options(
      WEIGHT_TYPE_FP32,
      num_experts,
      num_active_experts,
      model_dim,
      hidden_dim,
      clamp_scale,
  )


def _tfl_custom_moe(
    lctx: Any, operands: list[ir.Value], options: dict[str, Any]
) -> ir.Value:
  """Creates the `tfl.custom` op of a `moe` and returns its first result."""
  data = moe_custom_options(**options)
  op = ir.Operation.create(
      "tfl.custom",
      results=lowering_utils.node_meta_to_ir_types(lctx.node),
      operands=operands,
      attributes={
          "custom_code": ir.StringAttr.get(MOE_CUSTOM_CODE),
          "custom_option": ir.Attribute.parse(
              f'#tfl<const_bytes: "0x{data.hex()}">'
          ),
      },
  )
  return op.results[0]


@torch.library.custom_op(
    "litert_torch::nemochonk_moe_lut_records", mutates_args=()
)
def _moe_lut_records(
    src: torch.Tensor,
    top_weights: torch.Tensor,
    top_indices: torch.Tensor,
    records: torch.Tensor,
    tensor_scales: torch.Tensor,
    num_experts: int,
    num_active_experts: int,
    model_dim: int,
    hidden_dim: int,
    clamp_scale: float,
    bank_index: int,
    block_index: int,
) -> torch.Tensor:
  """Reference of the `lut_records` `moe` op, given real records."""
  del num_active_experts, bank_index, block_index
  layout = record_layout(hidden_dim, model_dim)
  if tuple(records.shape) != (num_experts, layout.stride):
    raise RuntimeError(
        "The records operand is a placeholder: expert records are attached"
        f" after conversion. Expected shape ({num_experts}, {layout.stride}),"
        f" got {tuple(records.shape)}."
    )
  up, down = decode_records(records, layout)
  up = up * tensor_scales[0].view(-1, 1, 1)
  down = down * tensor_scales[1].view(-1, 1, 1)
  return modeling.routed_experts_gather(
      src, top_weights, top_indices, up, down, clamp_scale=clamp_scale
  )


@_moe_lut_records.register_fake
def _(
    src,
    top_weights,
    top_indices,
    records,
    tensor_scales,
    num_experts,
    num_active_experts,
    model_dim,
    hidden_dim,
    clamp_scale,
    bank_index,
    block_index,
):
  """Returns an uninitialized tensor with the shape and dtype of `src`."""
  del (
      top_weights,
      top_indices,
      records,
      tensor_scales,
      num_experts,
      num_active_experts,
      model_dim,
      hidden_dim,
      clamp_scale,
      bank_index,
      block_index,
  )
  return torch.empty_like(src)


@lowerings.lower(torch.ops.litert_torch.nemochonk_moe_lut_records)
def _moe_lut_records_lower(
    lctx,
    src: ir.Value,
    top_weights: ir.Value,
    top_indices: ir.Value,
    records: ir.Value,
    tensor_scales: ir.Value,
    num_experts: int,
    num_active_experts: int,
    model_dim: int,
    hidden_dim: int,
    clamp_scale: float,
    bank_index: int,
    block_index: int,
):
  """Lowers the `lut_records` `moe` op to the `moe` custom op."""
  return _tfl_custom_moe(
      lctx,
      [src, top_weights, top_indices, records, tensor_scales],
      lut_records_moe_options(
          num_experts=num_experts,
          num_active_experts=num_active_experts,
          model_dim=model_dim,
          hidden_dim=hidden_dim,
          clamp_scale=clamp_scale,
          bank_index=bank_index,
          block_index=block_index,
      ),
  )


def _unflatten_expert_weight(
    weight: torch.Tensor, num_experts: int
) -> torch.Tensor:
  """`[out, E, 1, in]` -> `[E, out, in]`."""
  return weight.reshape(weight.shape[0], num_experts, weight.shape[-1]).permute(
      1, 0, 2
  )


def flatten_expert_weight(weight: torch.Tensor) -> torch.Tensor:
  """`[E, out, in]` -> the `moe` operand layout `[out, E, 1, in]`."""
  num_experts, out_dim, in_dim = weight.shape
  return weight.permute(1, 0, 2).reshape(out_dim, num_experts, 1, in_dim)


@torch.library.custom_op("litert_torch::nemochonk_moe_fp32", mutates_args=())
def _moe_fp32(
    src: torch.Tensor,
    top_weights: torch.Tensor,
    top_indices: torch.Tensor,
    up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    per_expert_scale: torch.Tensor,
    num_experts: int,
    num_active_experts: int,
    model_dim: int,
    hidden_dim: int,
    clamp_scale: float,
) -> torch.Tensor:
  """Reference of the `fp32` `moe` op."""
  del num_active_experts, model_dim, hidden_dim
  up = _unflatten_expert_weight(up_weight, num_experts)
  down = _unflatten_expert_weight(down_weight, num_experts)
  down = down * per_expert_scale.view(-1, 1, 1)
  return modeling.routed_experts_gather(
      src, top_weights, top_indices, up, down, clamp_scale=clamp_scale
  )


@_moe_fp32.register_fake
def _(
    src,
    top_weights,
    top_indices,
    up_weight,
    down_weight,
    per_expert_scale,
    num_experts,
    num_active_experts,
    model_dim,
    hidden_dim,
    clamp_scale,
):
  """Returns an uninitialized tensor with the shape and dtype of `src`."""
  del (
      top_weights,
      top_indices,
      up_weight,
      down_weight,
      per_expert_scale,
      num_experts,
      num_active_experts,
      model_dim,
      hidden_dim,
      clamp_scale,
  )
  return torch.empty_like(src)


@lowerings.lower(torch.ops.litert_torch.nemochonk_moe_fp32)
def _moe_fp32_lower(
    lctx,
    src: ir.Value,
    top_weights: ir.Value,
    top_indices: ir.Value,
    up_weight: ir.Value,
    down_weight: ir.Value,
    per_expert_scale: ir.Value,
    num_experts: int,
    num_active_experts: int,
    model_dim: int,
    hidden_dim: int,
    clamp_scale: float,
):
  """Lowers the `fp32` `moe` op to the `moe` custom op."""
  return _tfl_custom_moe(
      lctx,
      [src, top_weights, top_indices, up_weight, down_weight, per_expert_scale],
      fp32_moe_options(
          num_experts=num_experts,
          num_active_experts=num_active_experts,
          model_dim=model_dim,
          hidden_dim=hidden_dim,
          clamp_scale=clamp_scale,
      ),
  )


def moe_lut_records(
    src: torch.Tensor,
    top_weights: torch.Tensor,
    top_indices: torch.Tensor,
    records: torch.Tensor,
    tensor_scales: torch.Tensor,
    *,
    num_experts: int,
    num_active_experts: int,
    model_dim: int,
    hidden_dim: int,
    clamp_scale: float,
    bank_index: int,
    block_index: int,
) -> torch.Tensor:
  """Emits the `moe` custom op over an external record bank.

  Args:
    src: `[1, T, L]` latent input.
    top_weights: `[1, T, k]` mixing weights.
    top_indices: int32 `[1, T, k]` expert ids.
    records: uint8 `[E, stride]` expert records. While tracing it is a `[E, 1]`
      placeholder that the bank attach step replaces.
    tensor_scales: `[2, E]` per-expert scales of the up (row 0) and down (row 1)
      matrices; ones for MXFP4.
    num_experts: `E`.
    num_active_experts: `k`.
    model_dim: `L`.
    hidden_dim: `Hd`.
    clamp_scale: Clamp scale of the activation.
    bank_index: Ordinal of the MoE layer in the exported graph.
    block_index: Fused-block id of the MoE layer in the full model.

  Returns:
    `[1, T, L]`.
  """
  return _moe_lut_records(
      src.to(torch.float32),
      top_weights.to(torch.float32),
      top_indices.to(torch.int32),
      records,
      tensor_scales,
      num_experts,
      num_active_experts,
      model_dim,
      hidden_dim,
      clamp_scale,
      bank_index,
      block_index,
  )


def moe_fp32(
    src: torch.Tensor,
    top_weights: torch.Tensor,
    top_indices: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
    *,
    num_active_experts: int,
    clamp_scale: float,
) -> torch.Tensor:
  """Emits the `moe` custom op with float weights `up [E, Hd, L]`, `down`."""
  num_experts, hidden_dim, model_dim = up.shape
  return _moe_fp32(
      src.to(torch.float32),
      top_weights.to(torch.float32),
      top_indices.to(torch.int32),
      flatten_expert_weight(up),
      flatten_expert_weight(down),
      torch.ones((num_experts,), dtype=torch.float32, device=src.device),
      num_experts,
      num_active_experts,
      model_dim,
      hidden_dim,
      clamp_scale,
  )


def bank_metadata(
    *,
    num_experts: int,
    latent_dim: int,
    hidden_dim: int,
    layers: Sequence[Mapping[str, int]],
) -> dict[str, Any]:
  """The model metadata entry that describes a record bank.

  Args:
    num_experts: Experts per MoE layer.
    latent_dim: Expert input and output dimension.
    hidden_dim: Expert hidden dimension.
    layers: Per MoE layer: `bank_index`, `block_index`, and the `offset` and
      `length` of its records in the weights file.

  Returns:
    A JSON-serializable dictionary.
  """
  layout = record_layout(hidden_dim, latent_dim)
  return {
      "version": 1,
      "group": WEIGHT_GROUP,
      "packing": RECORDS_FORMAT,
      "code_bits": MXFP4_CODE_BITS,
      "block_size": MXFP4_BLOCK,
      "code_lut": MXFP4_CODE_LUT,
      "scale_lut": MXFP4_SCALE_LUT,
      "num_experts": int(num_experts),
      "model_dim": int(latent_dim),
      "hidden_dim": int(hidden_dim),
      "expert_stride": layout.stride,
      "record_payload_bytes": layout.payload,
      "up_codes_offset": layout.up_codes_offset,
      "up_scales_offset": layout.up_scales_offset,
      "down_codes_offset": layout.down_codes_offset,
      "down_scales_offset": layout.down_scales_offset,
      "alignment": RECORD_ALIGNMENT,
      "layers": [
          {
              key: int(layer[key])
              for key in ("bank_index", "block_index", "offset", "length")
          }
          for layer in layers
      ],
  }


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
    if experts.storage == "lut_records":
      return moe_lut_records(
          latent,
          top_weights,
          top_indices,
          experts.records,
          experts.tensor_scales,
          num_experts=experts.num_experts,
          num_active_experts=experts.top_k,
          model_dim=experts.latent_dim,
          hidden_dim=experts.hidden_dim,
          clamp_scale=experts.clamp_scale,
          bank_index=experts.bank_index,
          block_index=experts.block_index,
      )
    if experts.storage == "fp32":
      return moe_fp32(
          latent,
          top_weights,
          top_indices,
          experts.up,
          experts.down,
          num_active_experts=experts.top_k,
          clamp_scale=experts.clamp_scale,
      )
    raise NotImplementedError(
        f"Expert storage '{experts.storage}' has no custom-op lowering."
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
