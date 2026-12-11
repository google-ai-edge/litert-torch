# Copyright 2024 The LiteRT Torch Authors.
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
"""TFLite custom op wrapper for LiteRT MoE expert dispatch."""

from __future__ import annotations

from flatbuffers import flexbuffers
from litert_torch.backend import lowerings
from litert_torch.backend.lowerings import utils as lowering_utils
from litert_converter.mlir import ir
import torch
from torch.nn import functional as F
from transformers.activations import ACT2FN

_MOE_CUSTOM_OP_NAME = "moe"


def flatten_expert_weight(weight: torch.Tensor) -> torch.Tensor:
  """Converts [experts, out_channels, in_channels] to OHWI delegate layout."""
  if weight.dim() != 3:
    raise ValueError(
        "MoE expert weights must have shape "
        "[num_experts, out_channels, in_channels]."
    )
  num_experts, out_channels, in_channels = weight.shape
  return (
      weight.permute(1, 0, 2)
      .contiguous()
      .reshape(out_channels, num_experts, 1, in_channels)
  )


def flatten_expert_scale(scale: torch.Tensor) -> torch.Tensor:
  """Converts [experts, out_channels] scales to OHWI delegate layout."""
  if scale.dim() != 2:
    raise ValueError(
        "MoE expert quantization scales must have shape "
        "[num_experts, out_channels]."
    )
  return (
      scale.transpose(0, 1)
      .contiguous()
      .reshape(scale.shape[1], scale.shape[0], 1, 1)
  )


# Attribute that holds the router's `per_expert_scale` parameter on the sibling
# experts module. The parameter is wrapped in a list so that
# `torch.nn.Module.__setattr__` does not re-register it on the experts module,
# which would duplicate it in the state dict and emit a second constant at
# export time.
_PER_EXPERT_SCALE_ATTR = "_litert_per_expert_scale"


def bind_per_expert_scale(model: torch.nn.Module) -> torch.nn.Module:
  """Routes `router.per_expert_scale` into the `moe` custom op input.

  The router folds the per-expert scale into `top_k_weights` with a one-hot
  matmul against the routing indices, which materializes an
  `[tokens, top_k, num_experts]` tensor for every MoE layer. The `moe` custom op
  already takes the full per-expert scale vector as a dedicated input and
  applies it inside the GPU and CPU delegate kernels, so the host-side matmul is
  pure overhead. Bind each experts module to its sibling router's scale and turn
  off the router-side folding so the scale is applied exactly once.

  Args:
    model: Model to bind. Modules owning both a `router` and an `experts` child
      are treated as MoE blocks.

  Returns:
    The same model, mutated in place.
  """
  for module in model.modules():
    router = getattr(module, "router", None)
    experts = getattr(module, "experts", None)
    if router is None or experts is None:
      continue
    per_expert_scale = getattr(router, "per_expert_scale", None)
    if per_expert_scale is None:
      continue
    setattr(experts, _PER_EXPERT_SCALE_ATTR, [per_expert_scale])
    router.fold_per_expert_scale = False
    # The `moe` custom op consumes int32 indices; ask the router to produce
    # them directly so no int64 tensors are emitted into the graph.
    if hasattr(router, "use_int32_indices"):
      router.use_int32_indices = True
  return model


def _per_expert_scale_input(experts: torch.nn.Module) -> torch.Tensor:
  """Returns the `[1, 1, 1, num_experts]` scale for the `moe` custom op."""
  bound = getattr(experts, _PER_EXPERT_SCALE_ATTR, None)
  if bound is not None:
    return bound[0].reshape(1, 1, 1, experts.num_experts).to(torch.float32)
  pre_flattened_scale = getattr(experts, "per_expert_scale", None)
  if pre_flattened_scale is not None:
    return pre_flattened_scale
  # The router still folds the scale into `top_k_weights`, so the custom op
  # input must be a no-op to avoid applying the scale twice.
  return torch.ones((1, 1, 1, experts.num_experts), dtype=torch.float32)


def _restore_src_rank(src: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
  if src.dim() == 4:
    return output.reshape(src.shape)
  return output.reshape(src.shape)


def _expand_weight(
    weight: torch.Tensor,
    num_experts: int,
    out_channels: int,
    in_channels: int,
    scale: torch.Tensor | None = None,
    weight_zero_point: float = 0.0,
) -> torch.Tensor:
  weight = (
      weight.reshape(out_channels, num_experts, 1, in_channels)[:, :, 0, :]
      .permute(1, 0, 2)
      .to(torch.float32)
  )
  if weight_zero_point != 0.0:
    weight = weight - weight_zero_point
  if scale is not None:
    expert_out = out_channels * num_experts
    blocks = scale.numel() // expert_out
    if (
        scale.numel() % expert_out != 0
        or blocks < 1
        or in_channels % blocks != 0
    ):
      raise ValueError(
          f"Incompatible MoE scale shape {tuple(scale.shape)} for weight"
          f" ({out_channels}, {num_experts}, 1, {in_channels})"
      )
    scale = (
        scale.reshape(out_channels, num_experts, 1, blocks)[:, :, 0, :]
        .permute(1, 0, 2)
        .to(torch.float32)
    )
    if blocks > 1:
      scale = scale.repeat_interleave(in_channels // blocks, dim=-1)
    weight = weight * scale
  return weight


def _moe_experts_reference(
    src: torch.Tensor,
    top_weights: torch.Tensor,
    top_indices: torch.Tensor,
    ff_gate_weight: torch.Tensor,
    ff1_weight: torch.Tensor,
    linear_weight: torch.Tensor,
    per_expert_scale: torch.Tensor,
    num_experts: int,
    num_active_experts: int,
    model_dim: int,
    hidden_dim: int,
    ff_gate_scale: torch.Tensor | None = None,
    ff1_scale: torch.Tensor | None = None,
    linear_scale: torch.Tensor | None = None,
    activation: str = "gelu_tanh",
    gate_softcap: float = 0.0,
    up_softcap: float = 0.0,
    weight_zero_point: float = 0.0,
    linear_rot_q2: torch.Tensor | None = None,
    linear_rot_q1: torch.Tensor | None = None,
) -> torch.Tensor:
  src_flat = src.reshape(1, -1, model_dim).to(torch.float32)
  weights_flat = top_weights.reshape(1, -1, num_active_experts).to(
      torch.float32
  )
  indices = top_indices.reshape(1, -1, num_active_experts).to(torch.long)

  gate_w = _expand_weight(
      ff_gate_weight,
      num_experts,
      hidden_dim,
      model_dim,
      ff_gate_scale,
      weight_zero_point=weight_zero_point,
  )
  ff1_w = _expand_weight(
      ff1_weight,
      num_experts,
      hidden_dim,
      model_dim,
      ff1_scale,
      weight_zero_point=weight_zero_point,
  )
  linear_w = _expand_weight(
      linear_weight,
      num_experts,
      model_dim,
      hidden_dim,
      linear_scale,
      weight_zero_point=weight_zero_point,
  )

  selected_gate = gate_w[indices]
  selected_ff1 = ff1_w[indices]
  selected_linear = linear_w[indices]
  gate = torch.einsum("bskhd,bsd->bskh", selected_gate, src_flat)
  ff1 = torch.einsum("bskhd,bsd->bskh", selected_ff1, src_flat)
  if up_softcap > 0.0:
    ff1 = torch.tanh(ff1 / up_softcap) * up_softcap
  if activation == "silu":
    if gate_softcap > 0.0:
      capped_gate = torch.tanh(gate / gate_softcap) * gate_softcap
      gate_act = capped_gate * torch.sigmoid(gate)
    else:
      gate_act = F.silu(gate)
    hidden = gate_act * ff1
  elif activation == "gelu_tanh":
    hidden = F.gelu(gate, approximate="tanh") * ff1
  else:
    raise ValueError(f"Unsupported MoE activation: {activation}")
  if linear_rot_q2 is not None:
    # `linear_rot_q2` (`hidden_rot_q2`) stores `Q2^T` (`[d, d]` row-major) so
    # `F.linear(h_rot, linear_rot_q2)` computes `h_rot @ Q2`, matching the
    # `CUSTOM moe` runtime ABI in XNNPACK and ML Drift.
    d = int(linear_rot_q2.shape[-1])
    m = hidden_dim // d
    h_rot = hidden.reshape(*hidden.shape[:-1], m, d)
    h_rot = F.linear(h_rot, linear_rot_q2.to(torch.float32))
    if linear_rot_q1 is not None:
      h_rot = torch.matmul(linear_rot_q1.to(torch.float32), h_rot)
    hidden = h_rot.reshape(*hidden.shape[:-1], hidden_dim)
  expert_output = torch.einsum("bskdh,bskh->bskd", selected_linear, hidden)
  scale = per_expert_scale.reshape(num_experts)[indices].to(torch.float32)
  expert_output = expert_output * scale.unsqueeze(-1)
  output = (expert_output * weights_flat.unsqueeze(-1)).sum(dim=2)
  return _restore_src_rank(src, output.to(src.dtype))


def _moe_custom_options(
    *,
    num_experts: int,
    num_active_experts: int,
    model_dim: int,
    hidden_dim: int,
    weight_type: str,
    activation: str = "gelu_tanh",
    gate_softcap: float = 0.0,
    up_softcap: float = 0.0,
    hidden_rot_q2_input_index: int = -1,
    hidden_rot_q1_input_index: int = -1,
) -> bytes:
  """Serializes FlexBuffers custom options for the `moe` TFLite custom op."""
  options: dict[str, object] = {
      "num_experts": num_experts,
      "num_active_experts": num_active_experts,
      "model_dim": model_dim,
      "hidden_dim": hidden_dim,
      # The reference math is `F.gelu(gate, approximate="tanh")`, so the
      # label must be "gelu_tanh". The older "gelu" spelling made the
      # XNNPACK CPU kernel select exact GELU while the GPU kernel used the
      # tanh approximation.
      "activation": activation,
      "weight_type": weight_type,
      "renormalized_top_weights": True,
  }
  if gate_softcap > 0.0:
    options["gate_softcap"] = float(gate_softcap)
  if up_softcap > 0.0:
    options["up_softcap"] = float(up_softcap)
  if hidden_rot_q2_input_index >= 0:
    options["hidden_rot_q2_input_index"] = int(hidden_rot_q2_input_index)
  if hidden_rot_q1_input_index >= 0:
    options["hidden_rot_q1_input_index"] = int(hidden_rot_q1_input_index)
  return bytes(flexbuffers.Dumps(options))


def _const_bytes_attr(data: bytes) -> ir.Attribute:
  return ir.Attribute.parse(f'#tfl<const_bytes: "0x{data.hex()}">')


def _tfl_custom_moe(
    lctx,
    operands: list[ir.Value],
    *,
    num_experts: int,
    num_active_experts: int,
    model_dim: int,
    hidden_dim: int,
    weight_type: str,
    activation: str = "gelu_tanh",
    gate_softcap: float = 0.0,
    up_softcap: float = 0.0,
    hidden_rot_q2_input_index: int = -1,
    hidden_rot_q1_input_index: int = -1,
) -> ir.Value:
  op = ir.Operation.create(
      "tfl.custom",
      results=lowering_utils.node_meta_to_ir_types(lctx.node),
      operands=operands,
      attributes={
          "custom_code": ir.StringAttr.get(_MOE_CUSTOM_OP_NAME),
          "custom_option": _const_bytes_attr(
              _moe_custom_options(
                  num_experts=num_experts,
                  num_active_experts=num_active_experts,
                  model_dim=model_dim,
                  hidden_dim=hidden_dim,
                  weight_type=weight_type,
                  activation=activation,
                  gate_softcap=gate_softcap,
                  up_softcap=up_softcap,
                  hidden_rot_q2_input_index=hidden_rot_q2_input_index,
                  hidden_rot_q1_input_index=hidden_rot_q1_input_index,
              )
          ),
      },
  )
  return op.results[0]


def _wrap_i2_blockwise_quant(
    lctx, weight: ir.Value, weight_zero_point: float = 0.0
) -> ir.Value:
  """Wraps an INT2 MoE weight in `quant.blockwise_dequantize` (`i2`).

  Converter V2 retypes operand 0 (`i8 -> i2`) and
  `FoldBlockwiseWeightsIntoCustomMoe` folds it into a `tfl.pseudo_qconst`
  carrying `!tfl.blockwise_quant<i2 -> f32, ...>` (`BlockwiseQuantizationV2`
  with an optional constant `FLOAT32` zero-point tensor, e.g. `-0.5f`),
  aligned with linear `cint2`.
  """
  ctx = lctx.ir_context
  w_shaped = ir.ShapedType(weight.type)
  f32_type = ir.RankedTensorType.get(w_shaped.shape, ir.F32Type.get(ctx))
  scalar_shape = [1] * len(w_shaped.shape)
  scalar_f32_type = ir.RankedTensorType.get(scalar_shape, ir.F32Type.get(ctx))
  scale_const = ir.Operation.create(
      "stablehlo.constant",
      results=[scalar_f32_type],
      attributes={
          "value": ir.DenseElementsAttr.get_splat(
              scalar_f32_type, ir.FloatAttr.get(ir.F32Type.get(ctx), 1.0)
          )
      },
  )
  operands = [weight, scale_const.results[0]]
  symmetric = weight_zero_point == 0.0
  if not symmetric:
    zp_const = ir.Operation.create(
        "stablehlo.constant",
        results=[scalar_f32_type],
        attributes={
            "value": ir.DenseElementsAttr.get_splat(
                scalar_f32_type,
                ir.FloatAttr.get(ir.F32Type.get(ctx), float(weight_zero_point)),
            )
        },
    )
    operands.append(zp_const.results[0])
  dq = ir.Operation.create(
      "stablehlo.custom_call",
      results=[f32_type],
      operands=operands,
      attributes={
          "call_target_name": ir.StringAttr.get(
              "quant.blockwise_dequantize", ctx
          ),
          "block_shape": ir.ArrayAttr.get(
              [
                  ir.IntegerAttr.get(ir.IntegerType.get_signless(64), int(d))
                  for d in w_shaped.shape
              ],
              ctx,
          ),
          "symmetric": ir.BoolAttr.get(symmetric, ctx),
          "dtype": ir.StringAttr.get("i2", ctx),
      },
  )
  return dq.results[0]


def _wrap_quant_identity(lctx, weight: ir.Value, dtype: str) -> ir.Value:
  """Wraps an INT4/INT8 MoE weight in `quant.quantize(quant.dequantize)` (`zp=0`).

  This serves two purposes without requiring any MoE-specific logic in
  `converter_v2.py`:
  1. For `dtype="i4"`, the 1-operand `quant.dequantize` triggers Converter V2's
     standard sub-byte parameter retyping (`i8 -> i4`) for zero-copy streaming.
  2. For both `dtype="i4"` and `dtype="i8"`, `LowerQuantAnnotations` + constant
     folding fold the identity Q(DQ) pair into a `tfl.pseudo_qconst` carrying
     `!quant.uniform<i{4,8}:f32, 1.0>` (`zero_point = 0`, 0 extra runtime ops),
     which ML Drift's `ValidateInt8ZeroPoint` requires for all quantized MoE
     weights.
  """
  ctx = lctx.ir_context
  w_shaped = ir.ShapedType(weight.type)
  f32_type = ir.RankedTensorType.get(w_shaped.shape, ir.F32Type.get(ctx))
  i8_type = ir.RankedTensorType.get(
      w_shaped.shape, ir.IntegerType.get_signless(8, ctx)
  )
  scale_attr = ir.DenseElementsAttr.get_splat(
      ir.RankedTensorType.get([1], ir.F32Type.get(ctx)),
      ir.FloatAttr.get(ir.F32Type.get(ctx), 1.0),
  )
  zp_attr = ir.DenseElementsAttr.get_splat(
      ir.RankedTensorType.get([1], ir.IntegerType.get_signless(64, ctx)),
      ir.IntegerAttr.get(ir.IntegerType.get_signless(64, ctx), 0),
  )
  common_attrs = {
      "dtype": ir.StringAttr.get(dtype, ctx),
      "scale": scale_attr,
      "zero_point": zp_attr,
      "narrow_range": ir.BoolAttr.get(False, ctx),
  }
  dq = ir.Operation.create(
      "stablehlo.custom_call",
      results=[f32_type],
      operands=[weight],
      attributes={
          "call_target_name": ir.StringAttr.get("quant.dequantize", ctx),
          **common_attrs,
      },
  )
  q = ir.Operation.create(
      "stablehlo.custom_call",
      results=[i8_type],
      operands=[dq.results[0]],
      attributes={
          "call_target_name": ir.StringAttr.get("quant.quantize", ctx),
          **common_attrs,
      },
  )
  return q.results[0]


@torch.library.custom_op("litert_torch::moe_fp32", mutates_args=())
def _moe_fp32(
    src: torch.Tensor,
    top_weights: torch.Tensor,
    top_indices: torch.Tensor,
    ff_gate_weight: torch.Tensor,
    ff1_weight: torch.Tensor,
    linear_weight: torch.Tensor,
    per_expert_scale: torch.Tensor,
    num_experts: int,
    num_active_experts: int,
    model_dim: int,
    hidden_dim: int,
    activation: str = "gelu_tanh",
    gate_softcap: float = 0.0,
    up_softcap: float = 0.0,
) -> torch.Tensor:
  return _moe_experts_reference(
      src,
      top_weights,
      top_indices,
      ff_gate_weight,
      ff1_weight,
      linear_weight,
      per_expert_scale,
      num_experts,
      num_active_experts,
      model_dim,
      hidden_dim,
      activation=activation,
      gate_softcap=gate_softcap,
      up_softcap=up_softcap,
  )


@_moe_fp32.register_fake
def _(
    src,
    top_weights,
    top_indices,
    ff_gate_weight,
    ff1_weight,
    linear_weight,
    per_expert_scale,
    num_experts,
    num_active_experts,
    model_dim,
    hidden_dim,
    activation="gelu_tanh",
    gate_softcap=0.0,
    up_softcap=0.0,
):
  del (
      top_weights,
      top_indices,
      ff_gate_weight,
      ff1_weight,
      linear_weight,
      per_expert_scale,
      num_experts,
      num_active_experts,
      model_dim,
      hidden_dim,
      activation,
      gate_softcap,
      up_softcap,
  )
  return torch.empty_like(src)


@lowerings.lower(torch.ops.litert_torch.moe_fp32)
def _moe_fp32_lower(
    lctx,
    src: ir.Value,
    top_weights: ir.Value,
    top_indices: ir.Value,
    ff_gate_weight: ir.Value,
    ff1_weight: ir.Value,
    linear_weight: ir.Value,
    per_expert_scale: ir.Value,
    num_experts: int,
    num_active_experts: int,
    model_dim: int,
    hidden_dim: int,
    activation: str = "gelu_tanh",
    gate_softcap: float = 0.0,
    up_softcap: float = 0.0,
):
  return _tfl_custom_moe(
      lctx,
      [
          src,
          top_weights,
          top_indices,
          ff_gate_weight,
          ff1_weight,
          linear_weight,
          per_expert_scale,
      ],
      num_experts=num_experts,
      num_active_experts=num_active_experts,
      model_dim=model_dim,
      hidden_dim=hidden_dim,
      weight_type="fp32",
      activation=activation,
      gate_softcap=gate_softcap,
      up_softcap=up_softcap,
  )


def _lower_quantized_moe(
    lctx,
    *,
    src: ir.Value,
    top_weights: ir.Value,
    top_indices: ir.Value,
    ff_gate_weight: ir.Value,
    ff_gate_scale: ir.Value,
    ff1_weight: ir.Value,
    ff1_scale: ir.Value,
    linear_weight: ir.Value,
    linear_scale: ir.Value,
    per_expert_scale: ir.Value,
    num_experts: int,
    num_active_experts: int,
    model_dim: int,
    hidden_dim: int,
    weight_type: str,
    activation: str = "gelu_tanh",
    gate_softcap: float = 0.0,
    up_softcap: float = 0.0,
    weight_zero_point: float = 0.0,
    linear_rot_q2: ir.Value | None = None,
    linear_rot_q1: ir.Value | None = None,
) -> ir.Value:
  """Lowers `moe_int8` / `moe_int4` / `moe_int2` to `tfl.custom "moe"`."""
  if weight_type in ("int4", "int8"):
    quant_dtype = "i4" if weight_type == "int4" else "i8"
    ff_gate_weight = _wrap_quant_identity(lctx, ff_gate_weight, quant_dtype)
    ff1_weight = _wrap_quant_identity(lctx, ff1_weight, quant_dtype)
    linear_weight = _wrap_quant_identity(lctx, linear_weight, quant_dtype)
  elif weight_type == "int2":
    ff_gate_weight = _wrap_i2_blockwise_quant(
        lctx, ff_gate_weight, weight_zero_point
    )
    ff1_weight = _wrap_i2_blockwise_quant(lctx, ff1_weight, weight_zero_point)
    linear_weight = _wrap_i2_blockwise_quant(
        lctx, linear_weight, weight_zero_point
    )
  operands = [
      src,
      top_weights,
      top_indices,
      ff_gate_weight,
      ff_gate_scale,
      ff1_weight,
      ff1_scale,
      linear_weight,
      linear_scale,
      per_expert_scale,
  ]
  hidden_rot_q2_input_index = -1
  hidden_rot_q1_input_index = -1
  if linear_rot_q2 is not None:
    q2_shape = ir.ShapedType(linear_rot_q2.type).shape
    if len(q2_shape) != 2 or q2_shape[0] != q2_shape[1] or q2_shape[0] <= 0:
      raise ValueError(f"Expected square 2-D linear_rot_q2, got {q2_shape}.")
    linear_rot_d = int(q2_shape[0])
    if hidden_dim % linear_rot_d != 0:
      raise ValueError(
          f"hidden_dim ({hidden_dim}) must be divisible by linear_rot_d"
          f" ({linear_rot_d})."
      )
    hidden_rot_q2_input_index = len(operands)
    operands.append(linear_rot_q2)
    if linear_rot_q1 is not None:
      q1_shape = ir.ShapedType(linear_rot_q1.type).shape
      m = hidden_dim // linear_rot_d
      if len(q1_shape) != 2 or q1_shape[0] != m or q1_shape[1] != m:
        raise ValueError(
            f"Expected linear_rot_q1 shape ({m}, {m}), got {q1_shape}."
        )
      hidden_rot_q1_input_index = len(operands)
      operands.append(linear_rot_q1)
  elif linear_rot_q1 is not None:
    raise ValueError("linear_rot_q1 requires linear_rot_q2.")
  return _tfl_custom_moe(
      lctx,
      operands,
      num_experts=num_experts,
      num_active_experts=num_active_experts,
      model_dim=model_dim,
      hidden_dim=hidden_dim,
      weight_type=weight_type,
      activation=activation,
      gate_softcap=gate_softcap,
      up_softcap=up_softcap,
      hidden_rot_q2_input_index=hidden_rot_q2_input_index,
      hidden_rot_q1_input_index=hidden_rot_q1_input_index,
  )


@torch.library.custom_op("litert_torch::moe_int8", mutates_args=())
def _moe_int8(
    src: torch.Tensor,
    top_weights: torch.Tensor,
    top_indices: torch.Tensor,
    ff_gate_weight: torch.Tensor,
    ff_gate_scale: torch.Tensor,
    ff1_weight: torch.Tensor,
    ff1_scale: torch.Tensor,
    linear_weight: torch.Tensor,
    linear_scale: torch.Tensor,
    per_expert_scale: torch.Tensor,
    num_experts: int,
    num_active_experts: int,
    model_dim: int,
    hidden_dim: int,
    activation: str = "gelu_tanh",
    gate_softcap: float = 0.0,
    up_softcap: float = 0.0,
    linear_rot_q2: torch.Tensor | None = None,
    linear_rot_q1: torch.Tensor | None = None,
) -> torch.Tensor:
  return _moe_experts_reference(
      src,
      top_weights,
      top_indices,
      ff_gate_weight,
      ff1_weight,
      linear_weight,
      per_expert_scale,
      num_experts,
      num_active_experts,
      model_dim,
      hidden_dim,
      ff_gate_scale=ff_gate_scale,
      ff1_scale=ff1_scale,
      linear_scale=linear_scale,
      activation=activation,
      gate_softcap=gate_softcap,
      up_softcap=up_softcap,
      linear_rot_q2=linear_rot_q2,
      linear_rot_q1=linear_rot_q1,
  )


@_moe_int8.register_fake
def _(
    src,
    top_weights,
    top_indices,
    ff_gate_weight,
    ff_gate_scale,
    ff1_weight,
    ff1_scale,
    linear_weight,
    linear_scale,
    per_expert_scale,
    num_experts,
    num_active_experts,
    model_dim,
    hidden_dim,
    activation="gelu_tanh",
    gate_softcap=0.0,
    up_softcap=0.0,
    linear_rot_q2=None,
    linear_rot_q1=None,
):
  del (
      top_weights,
      top_indices,
      ff_gate_weight,
      ff_gate_scale,
      ff1_weight,
      ff1_scale,
      linear_weight,
      linear_scale,
      per_expert_scale,
      num_experts,
      num_active_experts,
      model_dim,
      hidden_dim,
      activation,
      gate_softcap,
      up_softcap,
      linear_rot_q2,
      linear_rot_q1,
  )
  return torch.empty_like(src)


@lowerings.lower(torch.ops.litert_torch.moe_int8)
def _moe_int8_lower(
    lctx,
    src: ir.Value,
    top_weights: ir.Value,
    top_indices: ir.Value,
    ff_gate_weight: ir.Value,
    ff_gate_scale: ir.Value,
    ff1_weight: ir.Value,
    ff1_scale: ir.Value,
    linear_weight: ir.Value,
    linear_scale: ir.Value,
    per_expert_scale: ir.Value,
    num_experts: int,
    num_active_experts: int,
    model_dim: int,
    hidden_dim: int,
    activation: str = "gelu_tanh",
    gate_softcap: float = 0.0,
    up_softcap: float = 0.0,
    linear_rot_q2: ir.Value | None = None,
    linear_rot_q1: ir.Value | None = None,
):
  return _lower_quantized_moe(
      lctx,
      src=src,
      top_weights=top_weights,
      top_indices=top_indices,
      ff_gate_weight=ff_gate_weight,
      ff_gate_scale=ff_gate_scale,
      ff1_weight=ff1_weight,
      ff1_scale=ff1_scale,
      linear_weight=linear_weight,
      linear_scale=linear_scale,
      per_expert_scale=per_expert_scale,
      num_experts=num_experts,
      num_active_experts=num_active_experts,
      model_dim=model_dim,
      hidden_dim=hidden_dim,
      weight_type="int8",
      activation=activation,
      gate_softcap=gate_softcap,
      up_softcap=up_softcap,
      linear_rot_q2=linear_rot_q2,
      linear_rot_q1=linear_rot_q1,
  )


@torch.library.custom_op("litert_torch::moe_int4", mutates_args=())
def _moe_int4(
    src: torch.Tensor,
    top_weights: torch.Tensor,
    top_indices: torch.Tensor,
    ff_gate_weight: torch.Tensor,
    ff_gate_scale: torch.Tensor,
    ff1_weight: torch.Tensor,
    ff1_scale: torch.Tensor,
    linear_weight: torch.Tensor,
    linear_scale: torch.Tensor,
    per_expert_scale: torch.Tensor,
    num_experts: int,
    num_active_experts: int,
    model_dim: int,
    hidden_dim: int,
    activation: str = "gelu_tanh",
    gate_softcap: float = 0.0,
    up_softcap: float = 0.0,
    linear_rot_q2: torch.Tensor | None = None,
    linear_rot_q1: torch.Tensor | None = None,
) -> torch.Tensor:
  return _moe_experts_reference(
      src,
      top_weights,
      top_indices,
      ff_gate_weight,
      ff1_weight,
      linear_weight,
      per_expert_scale,
      num_experts,
      num_active_experts,
      model_dim,
      hidden_dim,
      ff_gate_scale=ff_gate_scale,
      ff1_scale=ff1_scale,
      linear_scale=linear_scale,
      activation=activation,
      gate_softcap=gate_softcap,
      up_softcap=up_softcap,
      linear_rot_q2=linear_rot_q2,
      linear_rot_q1=linear_rot_q1,
  )


@_moe_int4.register_fake
def _(
    src,
    top_weights,
    top_indices,
    ff_gate_weight,
    ff_gate_scale,
    ff1_weight,
    ff1_scale,
    linear_weight,
    linear_scale,
    per_expert_scale,
    num_experts,
    num_active_experts,
    model_dim,
    hidden_dim,
    activation="gelu_tanh",
    gate_softcap=0.0,
    up_softcap=0.0,
    linear_rot_q2=None,
    linear_rot_q1=None,
):
  del (
      top_weights,
      top_indices,
      ff_gate_weight,
      ff_gate_scale,
      ff1_weight,
      ff1_scale,
      linear_weight,
      linear_scale,
      per_expert_scale,
      num_experts,
      num_active_experts,
      model_dim,
      hidden_dim,
      activation,
      gate_softcap,
      up_softcap,
      linear_rot_q2,
      linear_rot_q1,
  )
  return torch.empty_like(src)


@lowerings.lower(torch.ops.litert_torch.moe_int4)
def _moe_int4_lower(
    lctx,
    src: ir.Value,
    top_weights: ir.Value,
    top_indices: ir.Value,
    ff_gate_weight: ir.Value,
    ff_gate_scale: ir.Value,
    ff1_weight: ir.Value,
    ff1_scale: ir.Value,
    linear_weight: ir.Value,
    linear_scale: ir.Value,
    per_expert_scale: ir.Value,
    num_experts: int,
    num_active_experts: int,
    model_dim: int,
    hidden_dim: int,
    activation: str = "gelu_tanh",
    gate_softcap: float = 0.0,
    up_softcap: float = 0.0,
    linear_rot_q2: ir.Value | None = None,
    linear_rot_q1: ir.Value | None = None,
):
  return _lower_quantized_moe(
      lctx,
      src=src,
      top_weights=top_weights,
      top_indices=top_indices,
      ff_gate_weight=ff_gate_weight,
      ff_gate_scale=ff_gate_scale,
      ff1_weight=ff1_weight,
      ff1_scale=ff1_scale,
      linear_weight=linear_weight,
      linear_scale=linear_scale,
      per_expert_scale=per_expert_scale,
      num_experts=num_experts,
      num_active_experts=num_active_experts,
      model_dim=model_dim,
      hidden_dim=hidden_dim,
      weight_type="int4",
      activation=activation,
      gate_softcap=gate_softcap,
      up_softcap=up_softcap,
      linear_rot_q2=linear_rot_q2,
      linear_rot_q1=linear_rot_q1,
  )


@torch.library.custom_op("litert_torch::moe_int2", mutates_args=())
def _moe_int2(
    src: torch.Tensor,
    top_weights: torch.Tensor,
    top_indices: torch.Tensor,
    ff_gate_weight: torch.Tensor,
    ff_gate_scale: torch.Tensor,
    ff1_weight: torch.Tensor,
    ff1_scale: torch.Tensor,
    linear_weight: torch.Tensor,
    linear_scale: torch.Tensor,
    per_expert_scale: torch.Tensor,
    num_experts: int,
    num_active_experts: int,
    model_dim: int,
    hidden_dim: int,
    activation: str = "gelu_tanh",
    gate_softcap: float = 0.0,
    up_softcap: float = 0.0,
    weight_zero_point: float = 0.0,
    linear_rot_q2: torch.Tensor | None = None,
    linear_rot_q1: torch.Tensor | None = None,
) -> torch.Tensor:
  return _moe_experts_reference(
      src,
      top_weights,
      top_indices,
      ff_gate_weight,
      ff1_weight,
      linear_weight,
      per_expert_scale,
      num_experts=num_experts,
      num_active_experts=num_active_experts,
      model_dim=model_dim,
      hidden_dim=hidden_dim,
      ff_gate_scale=ff_gate_scale,
      ff1_scale=ff1_scale,
      linear_scale=linear_scale,
      activation=activation,
      gate_softcap=gate_softcap,
      up_softcap=up_softcap,
      weight_zero_point=weight_zero_point,
      linear_rot_q2=linear_rot_q2,
      linear_rot_q1=linear_rot_q1,
  )


@_moe_int2.register_fake
def _(
    src,
    top_weights,
    top_indices,
    ff_gate_weight,
    ff_gate_scale,
    ff1_weight,
    ff1_scale,
    linear_weight,
    linear_scale,
    per_expert_scale,
    num_experts,
    num_active_experts,
    model_dim,
    hidden_dim,
    activation="gelu_tanh",
    gate_softcap=0.0,
    up_softcap=0.0,
    weight_zero_point=0.0,
    linear_rot_q2=None,
    linear_rot_q1=None,
):
  del (
      top_weights,
      top_indices,
      ff_gate_weight,
      ff_gate_scale,
      ff1_weight,
      ff1_scale,
      linear_weight,
      linear_scale,
      per_expert_scale,
      num_experts,
      num_active_experts,
      model_dim,
      hidden_dim,
      activation,
      gate_softcap,
      up_softcap,
      weight_zero_point,
      linear_rot_q2,
      linear_rot_q1,
  )
  return torch.empty_like(src)


@lowerings.lower(torch.ops.litert_torch.moe_int2)
def _moe_int2_lower(
    lctx,
    src: ir.Value,
    top_weights: ir.Value,
    top_indices: ir.Value,
    ff_gate_weight: ir.Value,
    ff_gate_scale: ir.Value,
    ff1_weight: ir.Value,
    ff1_scale: ir.Value,
    linear_weight: ir.Value,
    linear_scale: ir.Value,
    per_expert_scale: ir.Value,
    num_experts: int,
    num_active_experts: int,
    model_dim: int,
    hidden_dim: int,
    activation: str = "gelu_tanh",
    gate_softcap: float = 0.0,
    up_softcap: float = 0.0,
    weight_zero_point: float = 0.0,
    linear_rot_q2: ir.Value | None = None,
    linear_rot_q1: ir.Value | None = None,
):
  return _lower_quantized_moe(
      lctx,
      src=src,
      top_weights=top_weights,
      top_indices=top_indices,
      ff_gate_weight=ff_gate_weight,
      ff_gate_scale=ff_gate_scale,
      ff1_weight=ff1_weight,
      ff1_scale=ff1_scale,
      linear_weight=linear_weight,
      linear_scale=linear_scale,
      per_expert_scale=per_expert_scale,
      num_experts=num_experts,
      num_active_experts=num_active_experts,
      model_dim=model_dim,
      hidden_dim=hidden_dim,
      weight_type="int2",
      activation=activation,
      gate_softcap=gate_softcap,
      up_softcap=up_softcap,
      weight_zero_point=weight_zero_point,
      linear_rot_q2=linear_rot_q2,
      linear_rot_q1=linear_rot_q1,
  )


def moe_experts(
    src: torch.Tensor,
    top_weights: torch.Tensor,
    top_indices: torch.Tensor,
    ff_gate_weight: torch.Tensor,
    ff1_weight: torch.Tensor,
    linear_weight: torch.Tensor,
    per_expert_scale: torch.Tensor,
    *,
    num_experts: int,
    num_active_experts: int,
    model_dim: int,
    hidden_dim: int,
    weight_type: str = "fp32",
    ff_gate_scale: torch.Tensor | None = None,
    ff1_scale: torch.Tensor | None = None,
    linear_scale: torch.Tensor | None = None,
    activation: str = "gelu_tanh",
    gate_softcap: float = 0.0,
    up_softcap: float = 0.0,
    weight_zero_point: float = 0.0,
    linear_rot_q2: torch.Tensor | None = None,
    linear_rot_q1: torch.Tensor | None = None,
) -> torch.Tensor:
  """Builds the `moe` TFLite custom op."""
  if weight_zero_point != 0.0 and weight_type != "int2":
    raise ValueError(
        f"{weight_type} MoE experts does not support non-zero"
        f" weight_zero_point ({weight_zero_point})."
    )
  if weight_type == "fp32":
    if linear_rot_q2 is not None or linear_rot_q1 is not None:
      raise ValueError(
          "fp32 MoE experts does not support linear_rot_q2/linear_rot_q1."
      )
    return _moe_fp32(
        src,
        top_weights,
        top_indices,
        ff_gate_weight,
        ff1_weight,
        linear_weight,
        per_expert_scale,
        num_experts,
        num_active_experts,
        model_dim,
        hidden_dim,
        activation=activation,
        gate_softcap=gate_softcap,
        up_softcap=up_softcap,
    )
  if weight_type == "int2":
    if ff_gate_scale is None or ff1_scale is None or linear_scale is None:
      raise ValueError("int2 MoE experts requires all weight scale tensors.")
    return _moe_int2(
        src,
        top_weights,
        top_indices,
        ff_gate_weight,
        ff_gate_scale,
        ff1_weight,
        ff1_scale,
        linear_weight,
        linear_scale,
        per_expert_scale,
        num_experts,
        num_active_experts,
        model_dim,
        hidden_dim,
        activation=activation,
        gate_softcap=gate_softcap,
        up_softcap=up_softcap,
        weight_zero_point=weight_zero_point,
        linear_rot_q2=linear_rot_q2,
        linear_rot_q1=linear_rot_q1,
    )
  if weight_type in ("int8", "int4"):
    if ff_gate_scale is None or ff1_scale is None or linear_scale is None:
      raise ValueError(
          f"{weight_type} MoE experts requires all weight scale tensors."
      )
    op_fn = _moe_int8 if weight_type == "int8" else _moe_int4
    return op_fn(
        src,
        top_weights,
        top_indices,
        ff_gate_weight,
        ff_gate_scale,
        ff1_weight,
        ff1_scale,
        linear_weight,
        linear_scale,
        per_expert_scale,
        num_experts,
        num_active_experts,
        model_dim,
        hidden_dim,
        activation=activation,
        gate_softcap=gate_softcap,
        up_softcap=up_softcap,
        linear_rot_q2=linear_rot_q2,
        linear_rot_q1=linear_rot_q1,
    )
  raise ValueError(f"Unsupported MoE expert weight_type: {weight_type}")


def litert_moe_experts_forward(self, hidden_states, top_k_index, top_k_weights):
  use_pre_flattened = (
      hasattr(self, "flattened_gate_weight")
      and hasattr(self, "flattened_ff1_weight")
      and hasattr(self, "flattened_linear_weight")
  )
  if use_pre_flattened:
    gate_weight = self.flattened_gate_weight
    ff1_weight = self.flattened_ff1_weight
    linear_weight = self.flattened_linear_weight
  else:
    if hasattr(self, "gate_up_proj"):
      gate_w, ff1_w = self.gate_up_proj.chunk(2, dim=1)
    else:
      gate_w, ff1_w = self.gate_proj, self.up_proj
    gate_weight = flatten_expert_weight(gate_w)
    ff1_weight = flatten_expert_weight(ff1_w)
    linear_weight = flatten_expert_weight(self.down_proj)
  per_expert_scale = _per_expert_scale_input(self)
  num_active_experts = getattr(self.config, "top_k_experts", None)
  if num_active_experts is None:
    num_active_experts = self.config.num_experts_per_tok
  raw_act = (
      getattr(self.config, "hidden_act", None)
      or getattr(self.config, "hidden_activation", None)
      or "gelu_tanh"
  )
  if raw_act in ("gelu", "gelu_tanh", "gelu_pytorch_tanh"):
    activation = "gelu_tanh"
  elif raw_act in ("silu", "swish"):
    activation = "silu"
  else:
    activation = raw_act
  gate_softcap = float(getattr(self.config, "mlp_gate_softcap", 0.0) or 0.0)
  up_softcap = float(getattr(self.config, "mlp_up_softcap", 0.0) or 0.0)
  output = moe_experts(
      hidden_states.reshape(1, -1, self.hidden_dim),
      top_k_weights.reshape(1, -1, num_active_experts),
      top_k_index.to(torch.int32).reshape(1, -1, num_active_experts),
      gate_weight,
      ff1_weight,
      linear_weight,
      per_expert_scale,
      num_experts=self.num_experts,
      num_active_experts=num_active_experts,
      model_dim=self.hidden_dim,
      hidden_dim=self.intermediate_dim,
      activation=activation,
      gate_softcap=gate_softcap,
      up_softcap=up_softcap,
  )
  return output.reshape(hidden_states.shape)


def litert_sequential_experts_forward(
    self: torch.nn.Module,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
  """LiteRT-compatible forward that leverages pre-split leaf parameters."""
  final_hidden_states = torch.zeros_like(hidden_states)

  # Check if weights were pre-split in PyTorch to bypass dynamic slicing ops
  use_pre_split = hasattr(self, "split_gate_up_proj") and hasattr(
      self, "split_down_proj"
  )

  for expert_idx in range(self.num_experts):
    # 1. Compute masking weights
    expert_idx_tensor = torch.tensor(
        expert_idx, dtype=torch.int32, device=hidden_states.device
    )
    expert_mask = top_k_index == expert_idx_tensor
    expert_weight = (expert_mask.to(hidden_states.dtype) * top_k_weights).sum(
        dim=-1, keepdim=True
    )

    # 2. Extract weights (Pre-split leaves vs. Runtime slicing fallback)
    if use_pre_split:
      gate_up_w = self.split_gate_up_proj[expert_idx]
      down_w = self.split_down_proj[expert_idx]
      gate_up_bias_slice = (
          self.split_gate_up_bias[expert_idx]
          if getattr(self, "split_gate_up_bias", None) is not None
          else None
      )
      down_bias_slice = (
          self.split_down_bias[expert_idx]
          if getattr(self, "split_down_bias", None) is not None
          else None
      )
    else:
      gate_up_w = self.gate_up_proj[expert_idx]
      down_w = self.down_proj[expert_idx]
      gate_up_bias_slice = (
          self.gate_up_bias[expert_idx]
          if getattr(self, "gate_up_bias", None) is not None
          else None
      )
      down_bias_slice = (
          self.down_bias[expert_idx]
          if getattr(self, "down_bias", None) is not None
          else None
      )

    # 3. Dense computation
    gate_up_out = F.linear(hidden_states, gate_up_w, bias=gate_up_bias_slice)
    gate, up = gate_up_out.chunk(2, dim=-1)

    act_fn = (
        getattr(self, "act_fn", None) or ACT2FN[self.config.hidden_activation]
    )
    expert_out = F.linear(act_fn(gate) * up, down_w, bias=down_bias_slice)

    # 4. Mask and accumulate
    final_hidden_states += expert_out * expert_weight

  return final_hidden_states
