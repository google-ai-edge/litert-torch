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
* Weight codecs for the routed experts, the OCTAV INT4 block quantizer, and
  layers that quantize dense weights while they are streamed from the
  checkpoint.
"""

from collections.abc import Iterable, Iterator, Mapping, Sequence
import contextlib
import dataclasses
import struct
from typing import Any

from flatbuffers import flexbuffers
from litert_torch.backend import composite
from litert_torch.backend import lowerings
from litert_torch.backend.lowerings import utils as lowering_utils

# Registers torch.ops.tfl.*
from litert_torch.backend.torch_tfl import _ops as _
from litert_torch.generative.export_hf.core.quantization_layer import prequant_layers
from litert_torch.generative.export_hf.experimental.composites import short_conv
from litert_torch.generative.export_hf.model_ext.nemochonk import modeling_nemochonk as modeling
from litert_torch.generative.layers import moe as moe_lib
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
WEIGHT_TYPE_INT4 = "int4"

# INT4 fallback: symmetric codes in [-7, 7], one float16 scale per block of
# consecutive input elements, with OCTAV-refined clipping thresholds.
INT4_BLOCK = 32
_OCTAV_INT4_STEP = 1.0 / (12.0 * 7.0 * 7.0)
DEFAULT_OCTAV_ITERS = 8

# How dense weights are stored: as float, quantized after conversion by a
# recipe, or quantized while they are streamed from the checkpoint.
DENSE_QUANT_NONE = "none"
DENSE_QUANT_RECIPE = "recipe"
DENSE_QUANT_OCTAV = "octav"
DENSE_QUANT_MODES = (DENSE_QUANT_NONE, DENSE_QUANT_RECIPE, DENSE_QUANT_OCTAV)

# External bank of packed MXFP4 expert records.
RECORDS_FORMAT = "odml.lut_moe_records.v1"
LUT_MOE_CUSTOM_CODE = "odml.lut_moe"
LUT_MOE_BANK_MAGIC = b"ODMLLUTM"
LUT_MOE_BANK_VERSION = 1
LUT_MOE_BANK_HEADER_STRUCT_BYTES = 128
LUT_MOE_CODE_FORMAT_E2M1 = 1
LUT_MOE_SCALE_FORMAT_UE8M0 = 2
LUT_MOE_ACTIVATION_RELU = 1
LUT_MOE_ACTIVATION_RELU_SQUARE = 2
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


def load_expert_matrix(try_load: Any, prefix: str) -> torch.Tensor:
  """Loads one routed expert matrix as float32.

  Args:
    try_load: Returns a checkpoint tensor by key, or `None` if absent.
    prefix: Key prefix of the matrix, e.g. `layers.5.experts.3.w1`.

  Returns:
    The decoded `[out, in]` matrix. Packed MXFP4 (`uint8` codes with a
    `weight_scale` tensor) is decoded; a float tensor is returned as is.

  Raises:
    ValueError: If a tensor is missing.
  """
  weight = try_load(f"{prefix}.weight")
  if weight is None:
    raise ValueError(f"Checkpoint tensor '{prefix}.weight' is missing.")
  if weight.is_floating_point():
    return weight.to(torch.float32)
  scale = try_load(f"{prefix}.weight_scale")
  if scale is None:
    raise ValueError(f"Checkpoint tensor '{prefix}.weight_scale' is missing.")
  return mxfp4_decode(weight, scale)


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


def crc32c(data: Iterable[int]) -> int:
  """CRC-32C (Castagnoli, reflected) matching `LutMoeCrc32c` in C++."""
  crc = 0xFFFFFFFF
  for byte in data:
    crc ^= byte
    for _ in range(8):
      crc = (crc >> 1) ^ (0x82F63B78 if (crc & 1) else 0)
  return crc ^ 0xFFFFFFFF


def lut_moe_bank_header_bytes(
    num_experts: int, record_alignment: int = RECORD_ALIGNMENT
) -> int:
  """Canonical region-0 size of an `odml.lut_moe_records.v1` bank."""
  raw = LUT_MOE_BANK_HEADER_STRUCT_BYTES + 8 * int(num_experts)
  return -(-raw // record_alignment) * record_alignment


def serialize_lut_moe_bank_header(
    *,
    num_experts: int,
    model_dim: int,
    hidden_dim: int,
    activation_limit: float,
    record_alignment: int = RECORD_ALIGNMENT,
) -> bytes:
  """Serializes region 0 (128-byte `ODMLLUTM` header + zero pad) for MXFP4."""
  layout = record_layout(hidden_dim, model_dim)
  for name, offset in (
      ("up_codes_offset", layout.up_codes_offset),
      ("up_scales_offset", layout.up_scales_offset),
      ("down_codes_offset", layout.down_codes_offset),
      ("down_scales_offset", layout.down_scales_offset),
  ):
    if offset % 16:
      raise ValueError(
          f"{name}={offset} must be a multiple of 16 for odml.lut_moe."
      )
  header_bytes = lut_moe_bank_header_bytes(num_experts, record_alignment)
  header = bytearray(header_bytes)
  header[0:8] = LUT_MOE_BANK_MAGIC
  limit = float(activation_limit) if activation_limit > 0.0 else 0.0
  struct.pack_into(
      "<17IfI",
      header,
      8,
      LUT_MOE_BANK_VERSION,
      header_bytes,
      int(num_experts),
      int(model_dim),
      int(hidden_dim),
      LUT_MOE_CODE_FORMAT_E2M1,
      LUT_MOE_SCALE_FORMAT_UE8M0,
      MXFP4_BLOCK,
      layout.stride,
      int(record_alignment),
      layout.payload,
      layout.up_codes_offset,
      layout.up_scales_offset,
      layout.down_codes_offset,
      layout.down_scales_offset,
      0,  # tensor_scales_offset = 0 for UE8M0
      LUT_MOE_ACTIVATION_RELU_SQUARE,
      limit,
      0,  # flags = 0
  )
  struct.pack_into("<I", header, 124, crc32c(memoryview(header)[:124]))
  return bytes(header)


def odml_lut_moe_options(
    *,
    num_experts: int,
    top_k: int,
    model_dim: int,
    hidden_dim: int,
    activation_limit: float,
    record_alignment: int = RECORD_ALIGNMENT,
) -> dict[str, Any]:
  """FlexBuffer attribute map matching `ParseLutMoe` (`odml.lut_moe`)."""
  layout = record_layout(hidden_dim, model_dim)
  header_bytes = lut_moe_bank_header_bytes(num_experts, record_alignment)
  limit = float(activation_limit) if activation_limit > 0.0 else 0.0
  return {
      "code_format": LUT_MOE_CODE_FORMAT_E2M1,
      "scale_format": LUT_MOE_SCALE_FORMAT_UE8M0,
      "block": MXFP4_BLOCK,
      "activation": "relu2",
      "activation_limit": limit,
      "num_experts": int(num_experts),
      "top_k": int(top_k),
      "model_dim": int(model_dim),
      "hidden_dim": int(hidden_dim),
      "header_bytes": int(header_bytes),
      "record_stride": int(layout.stride),
      "record_alignment": int(record_alignment),
      "up_codes_offset": int(layout.up_codes_offset),
      "up_scales_offset": int(layout.up_scales_offset),
      "down_codes_offset": int(layout.down_codes_offset),
      "down_scales_offset": int(layout.down_scales_offset),
      "tensor_scales_offset": 0,
  }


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
# INT4 fallback for the routed experts and streaming dense quantization.
# ------------------------------------------------------------------------------


def octav_int4_block32(
    weight: torch.Tensor, *, iters: int = 8, chunk_rows: int = 4096
) -> tuple[torch.Tensor, torch.Tensor]:
  """Quantizes to symmetric INT4 with one scale per 32 input elements.

  Each block's clipping threshold is refined by `iters` OCTAV steps
  (`clip = sum(|w| > clip) / (count(|w| > clip) + count(|w| <= clip) / 588)`),
  starting from `2.5 * mean|w|` and never exceeding `max|w|`. With `iters == 0`
  the threshold is `max|w|`. Codes are `round(w / scale)` clamped to `[-7, 7]`
  with `scale = float16(clip / 7)`.

  Args:
    weight: Float `[..., K]`, `K` a multiple of 32.
    iters: Number of OCTAV refinement steps.
    chunk_rows: Leading rows processed at a time, to bound temporary memory.

  Returns:
    `(codes int8 [..., K], scales float16 [..., K / 32])`.
  """
  if weight.shape[-1] % INT4_BLOCK != 0:
    raise ValueError(
        "INT4 block quantization needs a row length that is a multiple of"
        f" {INT4_BLOCK}, got {tuple(weight.shape)}."
    )
  shape = tuple(weight.shape)
  k = shape[-1]
  rows = weight.reshape(-1, k)
  codes = torch.empty(rows.shape, dtype=torch.int8)
  scales = torch.empty((rows.shape[0], k // INT4_BLOCK), dtype=torch.float16)
  step = max(1, int(chunk_rows))
  for start in range(0, rows.shape[0], step):
    chunk = rows[start : start + step].to(torch.float32)
    blocks = chunk.reshape(-1, INT4_BLOCK)
    abs_w = blocks.abs()
    max_abs = abs_w.amax(dim=1)
    if iters > 0:
      clip = torch.clamp(abs_w.mean(dim=1) * 2.5, min=1e-12)
      clip = torch.minimum(clip, max_abs)
      for _ in range(iters):
        outside = abs_w > clip[:, None]
        count_out = outside.sum(dim=1).to(torch.float32)
        sum_out = (abs_w * outside).sum(dim=1)
        denom = count_out + (INT4_BLOCK - count_out) * _OCTAV_INT4_STEP
        updated = torch.where(
            sum_out > 0.0, sum_out / torch.clamp(denom, min=1e-12), clip
        )
        clip = torch.minimum(updated, max_abs)
    else:
      clip = max_abs
    scale16 = (clip / 7.0).to(torch.float16)
    scale = scale16.to(torch.float32)
    safe = torch.where(scale > 0.0, scale, torch.ones_like(scale))
    q = torch.clamp(torch.round(blocks / safe[:, None]), -7, 7)
    q = torch.where(scale[:, None] > 0.0, q, torch.zeros_like(q))
    codes[start : start + step] = q.to(torch.int8).reshape(chunk.shape)
    scales[start : start + step] = scale16.reshape(chunk.shape[0], -1)
  return codes.reshape(shape), scales.reshape(*shape[:-1], k // INT4_BLOCK)


def int8_row_scales(weight: torch.Tensor) -> torch.Tensor:
  """Per-output-row scales of symmetric INT8: `max|row| / 127` (1 if zero)."""
  scale = weight.to(torch.float32).abs().amax(dim=1) / 127.0
  return torch.where(scale > 0.0, scale, torch.ones_like(scale))


def int8_per_channel(
    weight: torch.Tensor, scales: torch.Tensor
) -> torch.Tensor:
  """Quantizes `[N, K]` rows to int8 codes in `[-127, 127]` with `scales`."""
  q = torch.round(weight.to(torch.float32) / scales.to(torch.float32)[:, None])
  return torch.clamp(q, -127, 127).to(torch.int8)


def _pack_int4(codes: torch.Tensor) -> torch.Tensor:
  """Packs int8 codes for an INT4 constant, as the converter expects them."""
  if codes.numel() < prequant_layers._MIN_PACKED_PARAM_ELEMENTS:  # pylint: disable=protected-access
    return codes  # Tiny constants are not retyped to sub-byte storage.
  return prequant_layers.pack_tflite_int4(codes)


def int4_moe_options(
    *,
    num_experts: int,
    num_active_experts: int,
    model_dim: int,
    hidden_dim: int,
    clamp_scale: float,
    block_size: int = INT4_BLOCK,
) -> dict[str, Any]:
  """The option map of a `moe` op with INT4 block-quantized expert weights."""
  options = _common_moe_options(
      WEIGHT_TYPE_INT4,
      num_experts,
      num_active_experts,
      model_dim,
      hidden_dim,
      clamp_scale,
  )
  options["block_size"] = int(block_size)
  return options


def _dequantize_expert_weight(
    weight: torch.Tensor, scale: torch.Tensor, num_experts: int, block_size: int
) -> torch.Tensor:
  """`[out, E, 1, in]` codes and `[out, E, 1, in / block]` scales -> float."""
  scale = scale.to(torch.float32).repeat_interleave(block_size, dim=-1)
  return _unflatten_expert_weight(weight.to(torch.float32) * scale, num_experts)


@torch.library.custom_op("litert_torch::nemochonk_moe_int4", mutates_args=())
def _moe_int4(
    src: torch.Tensor,
    top_weights: torch.Tensor,
    top_indices: torch.Tensor,
    up_weight: torch.Tensor,
    up_scale: torch.Tensor,
    down_weight: torch.Tensor,
    down_scale: torch.Tensor,
    per_expert_scale: torch.Tensor,
    num_experts: int,
    num_active_experts: int,
    model_dim: int,
    hidden_dim: int,
    clamp_scale: float,
    block_size: int,
) -> torch.Tensor:
  """Reference of the `int4` `moe` op, given unpacked int8 codes."""
  del num_active_experts, model_dim, hidden_dim
  up = _dequantize_expert_weight(up_weight, up_scale, num_experts, block_size)
  down = _dequantize_expert_weight(
      down_weight, down_scale, num_experts, block_size
  )
  down = down * per_expert_scale.view(-1, 1, 1)
  return modeling.routed_experts_gather(
      src, top_weights, top_indices, up, down, clamp_scale=clamp_scale
  )


@_moe_int4.register_fake
def _(
    src,
    top_weights,
    top_indices,
    up_weight,
    up_scale,
    down_weight,
    down_scale,
    per_expert_scale,
    num_experts,
    num_active_experts,
    model_dim,
    hidden_dim,
    clamp_scale,
    block_size,
):
  """Returns an uninitialized tensor with the shape and dtype of `src`."""
  del (
      top_weights,
      top_indices,
      up_weight,
      up_scale,
      down_weight,
      down_scale,
      per_expert_scale,
      num_experts,
      num_active_experts,
      model_dim,
      hidden_dim,
      clamp_scale,
      block_size,
  )
  return torch.empty_like(src)


@lowerings.lower(torch.ops.litert_torch.nemochonk_moe_int4)
def _moe_int4_lower(
    lctx,
    src: ir.Value,
    top_weights: ir.Value,
    top_indices: ir.Value,
    up_weight: ir.Value,
    up_scale: ir.Value,
    down_weight: ir.Value,
    down_scale: ir.Value,
    per_expert_scale: ir.Value,
    num_experts: int,
    num_active_experts: int,
    model_dim: int,
    hidden_dim: int,
    clamp_scale: float,
    block_size: int,
):
  """Lowers the `int4` `moe` op to the `moe` custom op."""
  # The identity quantize(dequantize) pair makes the converter store the codes
  # as an INT4 constant with unit scale; the real block scales are operands.
  up_weight = moe_lib._wrap_quant_identity(lctx, up_weight, "i4")  # pylint: disable=protected-access
  down_weight = moe_lib._wrap_quant_identity(lctx, down_weight, "i4")  # pylint: disable=protected-access
  return _tfl_custom_moe(
      lctx,
      [
          src,
          top_weights,
          top_indices,
          up_weight,
          up_scale,
          down_weight,
          down_scale,
          per_expert_scale,
      ],
      int4_moe_options(
          num_experts=num_experts,
          num_active_experts=num_active_experts,
          model_dim=model_dim,
          hidden_dim=hidden_dim,
          clamp_scale=clamp_scale,
          block_size=block_size,
      ),
  )


def moe_int4(
    src: torch.Tensor,
    top_weights: torch.Tensor,
    top_indices: torch.Tensor,
    up_weight: torch.Tensor,
    up_scale: torch.Tensor,
    down_weight: torch.Tensor,
    down_scale: torch.Tensor,
    per_expert_scale: torch.Tensor,
    *,
    num_experts: int,
    num_active_experts: int,
    model_dim: int,
    hidden_dim: int,
    clamp_scale: float,
) -> torch.Tensor:
  """Emits the `moe` custom op with INT4 block-32 expert weights.

  Args:
    src: `[1, T, L]` latent input.
    top_weights: `[1, T, k]` mixing weights.
    top_indices: int32 `[1, T, k]` expert ids.
    up_weight: int8 codes `[Hd, E, 1, L]`.
    up_scale: float16 `[Hd, E, 1, L / 32]`.
    down_weight: int8 codes `[L, E, 1, Hd]`.
    down_scale: float16 `[L, E, 1, Hd / 32]`.
    per_expert_scale: `[E]`.
    num_experts: `E`.
    num_active_experts: `k`.
    model_dim: `L`.
    hidden_dim: `Hd`.
    clamp_scale: Clamp scale of the activation.

  Returns:
    `[1, T, L]`.
  """
  return _moe_int4(
      src.to(torch.float32),
      top_weights.to(torch.float32),
      top_indices.to(torch.int32),
      up_weight,
      up_scale,
      down_weight,
      down_scale,
      per_expert_scale,
      num_experts,
      num_active_experts,
      model_dim,
      hidden_dim,
      clamp_scale,
      INT4_BLOCK,
  )


def _raw_reader(weights_loader: Any) -> Any:
  """Returns `key -> checkpoint tensor or None` over a weights loader."""

  def try_load(key: str) -> torch.Tensor | None:
    try:
      return weights_loader(key)
    except KeyError:
      return None

  return try_load


class _Int4ExpertStreamer:
  """Serves the INT4 expert constants of one MoE layer during conversion.

  The checkpoint experts are decoded and quantized one expert at a time into
  the `[out, E, 1, in]` constant, so the peak is one packed matrix plus one
  expert of floats. Codes and scales of a matrix are computed together and
  kept until both were served.
  """

  def __init__(self, experts: Any, octav_iters: int):
    self._experts = experts
    self._iters = int(octav_iters)
    self._pending: dict[str, dict[str, torch.Tensor]] = {}

  def __call__(self, weights_loader: Any, prefix: str, attr: str) -> Any:
    del prefix
    kind, _, part = attr.partition("_")
    if kind not in ("up", "down") or part not in ("weight", "scale"):
      return None
    if part not in self._pending.get(kind, {}):
      self._pending[kind] = self._quantize(_raw_reader(weights_loader), kind)
    value = self._pending[kind].pop(part)
    if not self._pending[kind]:
      del self._pending[kind]
    return value

  def _quantize(self, try_load: Any, kind: str) -> dict[str, torch.Tensor]:
    """Quantizes the up or down matrices of all experts to INT4."""
    experts = self._experts
    num_experts = experts.num_experts
    if kind == "up":
      out_dim, in_dim, key = experts.hidden_dim, experts.latent_dim, "w1"
    else:
      out_dim, in_dim, key = experts.latent_dim, experts.hidden_dim, "w2"
    codes = torch.empty((out_dim, num_experts, 1, in_dim), dtype=torch.int8)
    scales = torch.empty(
        (out_dim, num_experts, 1, in_dim // INT4_BLOCK), dtype=torch.float16
    )
    for expert in range(num_experts):
      matrix = load_expert_matrix(
          try_load, f"layers.{experts.layer_index}.experts.{expert}.{key}"
      )
      if tuple(matrix.shape) != (out_dim, in_dim):
        raise ValueError(
            f"Expert {expert} matrix {key} of layer {experts.layer_index} has"
            f" shape {tuple(matrix.shape)}, expected {(out_dim, in_dim)}."
        )
      codes[:, expert, 0, :], scales[:, expert, 0, :] = octav_int4_block32(
          matrix, iters=self._iters
      )
    return {"weight": _pack_int4(codes), "scale": scales}


class _StreamedQuantization:
  """Mixin: quantizes a float weight when the converter asks for it.

  `self._float_weight(weights_loader, prefix)` returns the float weight of the
  layer the module replaced. The quantized parts are computed together and kept
  until each was served once.
  """

  _float_weight: Any
  _parts: tuple[str, ...]

  def _serve(self, weights_loader: Any, prefix: str, part: str) -> torch.Tensor:
    pending = getattr(self, "_pending_parts", None) or {}
    if part not in pending:
      pending = self._quantize(self._float_weight(weights_loader, prefix))
    value = pending.pop(part)
    self._pending_parts = pending
    return value

  def _quantize(self, weight: torch.Tensor) -> dict[str, torch.Tensor]:
    raise NotImplementedError


class StreamedInt4Linear(
    _StreamedQuantization, prequant_layers.PreQuantBlockwiseLinear
):
  """A bias-free linear whose weight is OCTAV INT4 block-32, quantized on the fly."""

  def __init__(
      self, out_features: int, in_features: int, float_weight: Any, iters: int
  ):
    super().__init__(out_features, in_features, INT4_BLOCK)
    self._float_weight = float_weight
    self._iters = int(iters)

  def _quantize(self, weight: torch.Tensor) -> dict[str, torch.Tensor]:
    codes, scales = octav_int4_block32(weight, iters=self._iters)
    return {"weight": _pack_int4(codes), "weight_scale": scales}

  def load_export_weight(
      self, weights_loader: Any, prefix: str, attr: str
  ) -> Any:
    if attr not in ("weight", "weight_scale"):
      return None
    return self._serve(weights_loader, prefix, attr)


class StreamedInt4Embedding(
    _StreamedQuantization, prequant_layers.PreQuantBlockwiseEmbedding
):
  """An embedding table stored as OCTAV INT4 block-32, quantized on the fly."""

  def __init__(
      self,
      num_embeddings: int,
      embedding_dim: int,
      float_weight: Any,
      iters: int,
  ):
    super().__init__(
        num_embeddings, embedding_dim, INT4_BLOCK, weight_keys=(), scale_keys=()
    )
    self._float_weight = float_weight
    self._iters = int(iters)

  def _quantize(self, weight: torch.Tensor) -> dict[str, torch.Tensor]:
    codes, scales = octav_int4_block32(weight, iters=self._iters)
    return {"qweight": _pack_int4(codes), "weight_scale": scales}

  def load_export_weight(
      self, weights_loader: Any, prefix: str, attr: str
  ) -> Any:
    if attr == "weight":
      attr = "qweight"
    if attr not in ("qweight", "weight_scale"):
      return None
    return self._serve(weights_loader, prefix, attr)


class StreamedInt8Linear(prequant_layers.PreQuantPerChannelLinear):
  """A bias-free linear whose weight is per-output-row INT8, quantized on the fly.

  The row scales are graph attributes, so they are computed before tracing.
  """

  def __init__(
      self,
      out_features: int,
      in_features: int,
      float_weight: Any,
      scales: torch.Tensor,
  ):
    super().__init__(out_features, in_features, scales, weight_keys=())
    self._float_weight = float_weight
    self._row_scales = scales.detach().clone()

  def load_export_weight(
      self, weights_loader: Any, prefix: str, attr: str
  ) -> Any:
    if attr != "weight":
      return None
    return int8_per_channel(
        self._float_weight(weights_loader, prefix), self._row_scales
    )


# Linears quantized to INT4 block-32 (when their input width allows it), by
# name inside a block. The other linears are per-row INT8, except the router,
# which stays float like the norms, the conv taps and the folded scalars.
_INT4_GDP_LINEARS = ("mixer.qkv_proj", "mixer.z_proj", "mixer.o_proj")
_INT4_BLOCK_LINEARS = (
    "ffn.up",
    "ffn.down",
    "moe.shared_up",
    "moe.shared_down",
)
_FLOAT_LINEARS = ("moe.router",)


def dense_quant_plan(model: Any) -> dict[str, str]:
  """Maps each linear and embedding of the model to `int4`, `int8` or `fp32`."""
  plan = {}
  for name, module in model.named_modules():
    if isinstance(module, torch.nn.Embedding):
      plan[name] = "int4" if module.embedding_dim % INT4_BLOCK == 0 else "fp32"
    elif isinstance(module, torch.nn.Linear):
      parts = name.split(".")
      in_block = len(parts) > 3 and parts[:2] == ["model", "blocks"]
      field = ".".join(parts[3:]) if in_block else name
      block = model.model.blocks[int(parts[2])] if in_block else None
      if field in _FLOAT_LINEARS:
        plan[name] = "fp32"
        continue
      wants_int4 = field in _INT4_BLOCK_LINEARS or (
          block is not None and block.is_gdp and field in _INT4_GDP_LINEARS
      )
      if wants_int4 and module.in_features % INT4_BLOCK == 0:
        plan[name] = "int4"
      else:
        plan[name] = "int8"
  return plan


def _set_submodule(root: Any, name: str, module: Any) -> None:
  parent_name, _, child = name.rpartition(".")
  parent = root.get_submodule(parent_name) if parent_name else root
  setattr(parent, child, module)


@contextlib.contextmanager
def _streamed_dense_quantization(
    model: Any, float_resolver: Any, octav_iters: int
) -> Iterator[None]:
  """Swaps linears and the embedding for on-the-fly quantized layers."""
  weights_loader = getattr(model, "_weights_loader", None)
  if weights_loader is None or float_resolver is None:
    raise ValueError(
        "dense_quant='octav' quantizes weights while they are streamed from"
        " the checkpoint, which needs use_v2=True with checkpoint weights."
    )
  cfg = model.config

  def float_weight(loader: Any, prefix: str) -> torch.Tensor:
    name = f"{prefix}.weight"
    value = float_resolver(name, _raw_reader(loader), cfg)
    if value is None:
      raise ValueError(f"No checkpoint mapping for '{name}'.")
    return value

  originals = {}
  try:
    for name, kind in dense_quant_plan(model).items():
      module = model.get_submodule(name)
      if kind == "fp32":
        continue
      if isinstance(module, torch.nn.Embedding):
        replacement = StreamedInt4Embedding(
            module.num_embeddings,
            module.embedding_dim,
            float_weight,
            octav_iters,
        )
      elif kind == "int4":
        replacement = StreamedInt4Linear(
            module.out_features, module.in_features, float_weight, octav_iters
        )
      else:
        scales = int8_row_scales(float_weight(weights_loader, name))
        replacement = StreamedInt8Linear(
            module.out_features, module.in_features, float_weight, scales
        )
      originals[name] = module
      _set_submodule(model, name, replacement)
    yield
  finally:
    for name, module in originals.items():
      _set_submodule(model, name, module)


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
    if experts.storage == "int4":
      return moe_int4(
          latent,
          top_weights,
          top_indices,
          experts.up_weight,
          experts.up_scale,
          experts.down_weight,
          experts.down_scale,
          experts.per_expert_scale,
          num_experts=experts.num_experts,
          num_active_experts=experts.top_k,
          model_dim=experts.latent_dim,
          hidden_dim=experts.hidden_dim,
          clamp_scale=experts.clamp_scale,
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
def patch_nemochonk_model(
    model: Any, export_config: Any, *, float_resolver: Any = None
) -> Iterator[Any]:
  """Prepares the model for tracing; everything is restored on exit.

  * Swaps the lowering points for the export ones.
  * For INT4 expert storage, attaches the streamers that quantize the
    checkpoint experts when the converter asks for the expert constants.
  * With `dense_quant='octav'`, swaps linears and the embedding for layers
    that quantize their checkpoint weight on the fly.

  Args:
    model: A `NemoChonkForCausalLM`.
    export_config: The active `ExportableModuleConfig`.
    float_resolver: `(parameter name, try_load, config) -> float tensor`, the
      checkpoint resolver. Needed for `dense_quant='octav'`.

  Yields:
    The patched model.
  """
  if isinstance(model.ops, ExportOps):
    # Already patched by an enclosing context (the extension can be both
    # registered and passed explicitly): patching is not re-entrant.
    yield model
    return
  extra_kwargs = getattr(export_config, "extra_kwargs", None) or {}
  composites = bool(getattr(export_config, "apply_gpu_composites", False))
  short_conv_flag = getattr(export_config, "use_short_conv_composite", None)
  # The flag disables the short-conv composite only when it is False.
  short_conv_off = isinstance(short_conv_flag, bool) and not short_conv_flag
  dense_quant = extra_kwargs.get("dense_quant") or DENSE_QUANT_NONE
  if dense_quant not in DENSE_QUANT_MODES:
    raise ValueError(f"Unknown dense_quant: {dense_quant!r}")
  octav_iters = extra_kwargs.get("octav_iters")
  octav_iters = DEFAULT_OCTAV_ITERS if octav_iters is None else int(octav_iters)
  if octav_iters < 0:
    raise ValueError(f"octav_iters must not be negative, got {octav_iters}.")
  original = model.ops
  streamed_experts = []
  with contextlib.ExitStack() as stack:
    try:
      model.ops = ExportOps(
          composites=composites,
          short_conv_composite=composites and not short_conv_off,
          moe_implementation=(
              extra_kwargs.get("moe_implementation")
              or MOE_IMPLEMENTATION_CUSTOM_OP
          ),
      )
      for block in model.model.blocks:
        if block.moe is not None and block.moe.experts.storage == "int4":
          experts = block.moe.experts
          experts.load_export_weight = _Int4ExpertStreamer(experts, octav_iters)
          streamed_experts.append(experts)
      if dense_quant == DENSE_QUANT_OCTAV:
        stack.enter_context(
            _streamed_dense_quantization(model, float_resolver, octav_iters)
        )
      yield model
    finally:
      for experts in streamed_experts:
        del experts.load_export_weight
      model.ops = original
