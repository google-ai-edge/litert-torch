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
"""Direct MLIR `odml.cache_update` composite op (float, static INT8/INT4, dynamic KV).

Emits `stablehlo.composite "odml.cache_update"` and its
`@odml.cache_update.impl`
decomposition function directly inside `@lowerings.lower(...)`, bypassing
`mark_tensor` and `BuildStableHLOCompositePass`. Because the composite already
exists before `stablehlo_tfl_pipeline.cc` runs `LowerQuantAnnotationsPass`,
static per-tensor INT8 and INT4 KV caches lower cleanly to
`!quant.uniform<i{4,8}:f32, s>` on both the decomposition signature and the
outer graph signature with zero MLIR C++ changes.

Supports:
  - Float KV caches (`fp32`, `fp16`), linear and ring-buffer (both multi-token
    sliding write and single-token in-place decode write).
  - Static per-tensor symmetric `INT8` and `INT4` KV caches (`scale_k`,
    `scale_v`, `k_bits`, `v_bits`), linear and ring-buffer.
  - Dynamic per-head / per-group `INT8` and `INT4` KV caches with optional
    Hadamard rotation metadata (`cache_k_scale`, `cache_v_scale`,
    `extra_attrs`), aligned with the v1 rotated dynamic KV schema.
"""

from __future__ import annotations

import json
import math
from typing import Any

from litert_torch.backend import lowerings
from litert_converter.mlir import ir
from litert_converter.mlir.dialects import func
from litert_converter.mlir.dialects import stablehlo
import numpy as np
import torch


def _default_v_update_ts_idx(v_cache_ts_idx: int) -> int:
  return 5 - v_cache_ts_idx


def _to_cache_layout_torch(
    update: torch.Tensor, update_ts_idx: int, cache_ts_idx: int
) -> torch.Tensor:
  if update_ts_idx == cache_ts_idx:
    return update
  return update.transpose(-2, -1)


def _dus_torch(
    cache: torch.Tensor,
    update: torch.Tensor,
    indices: torch.Tensor,
    ts_idx: int,
) -> torch.Tensor:
  start = int(indices[ts_idx].item())
  t = update.shape[ts_idx]
  idx = torch.arange(start, start + t, dtype=torch.long, device=cache.device)
  return cache.index_copy(ts_idx, idx, update)


def _ring_write_torch(
    cache: torch.Tensor,
    update: torch.Tensor,
    start: int,
    count: int,
    ts_idx: int,
) -> torch.Tensor:
  """Eager ring-buffer write: slot `s` takes token `(s - start) % S` if `< count`."""
  s = cache.shape[ts_idx]
  t = update.shape[ts_idx]
  slots = torch.arange(s, dtype=torch.long, device=cache.device)
  j = (slots - start) % s
  write = j < count
  gathered = torch.index_select(update, ts_idx, torch.clamp(j, 0, t - 1))
  mask_shape = [1] * cache.ndim
  mask_shape[ts_idx] = s
  return torch.where(write.view(mask_shape), gathered, cache)


def _quantize_symmetric_torch(
    x: torch.Tensor, scale: float, bits: int = 8
) -> torch.Tensor:
  if bits not in (4, 8):
    raise ValueError(f"Unsupported static KV bits={bits}; expected 4 or 8.")
  qmin = -(1 << (bits - 1))
  qmax = (1 << (bits - 1)) - 1
  return torch.clamp(
      torch.round(x.float() / scale), float(qmin), float(qmax)
  ).to(torch.int8)


def _dynamic_quantize_per_group_torch(
    x: torch.Tensor,
    bits: int,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Dynamic symmetric per-head or per-group quantization along the last dim."""
  if bits not in (4, 8):
    raise ValueError(f"Unsupported dynamic KV bits={bits}; expected 4 or 8.")
  b, h, t, d = x.shape
  gs = d if group_size <= 0 else group_size
  if d % gs != 0:
    raise ValueError(f"head_dim={d} must be divisible by group_size={gs}.")
  num_groups = d // gs
  qmax = float((1 << (bits - 1)) - 1)
  qmin = -qmax
  x_f32 = x.float().reshape(b, h, t, num_groups, gs)
  absmax = x_f32.abs().amax(dim=-1, keepdim=True)
  scale = torch.clamp(absmax / qmax, min=1e-8)
  q = torch.clamp(torch.round(x_f32 / scale), qmin, qmax).to(torch.int8)
  return q.reshape(b, h, t, d), scale.squeeze(-1).to(x.dtype)


# ------------------------------------------------------------------------------
# MLIR StableHLO helpers
# ------------------------------------------------------------------------------


def _validate_static_scale(name: str, scale: float) -> float:
  val = float(scale)
  if not (math.isfinite(val) and val > 0.0):
    raise ValueError(f"{name} must be finite and > 0, got {scale!r}.")
  return val


def _dtype_str_for_bits(bits: int) -> str:
  if bits == 8:
    return "i8"
  if bits == 4:
    return "i4"
  raise ValueError(f"Unsupported KV bits={bits}; expected 4 or 8.")


def _torch_float_dtype_to_str(dtype: torch.dtype) -> str:
  if dtype == torch.float32:
    return "f32"
  if dtype == torch.float16:
    return "f16"
  raise ValueError(
      f"Unsupported float dtype={dtype}; expected torch.float32 or"
      " torch.float16."
  )


def _str_to_mlir_float_type(ctx: ir.Context, dtype_str: str) -> ir.Type:
  if dtype_str == "f32":
    return ir.F32Type.get(ctx)
  if dtype_str == "f16":
    return ir.F16Type.get(ctx)
  raise ValueError(f"Unsupported float dtype_str={dtype_str!r}.")


def _str_to_torch_float_dtype(dtype_str: str) -> torch.dtype:
  if dtype_str == "f32":
    return torch.float32
  if dtype_str == "f16":
    return torch.float16
  raise ValueError(f"Unsupported float dtype_str={dtype_str!r}.")


def _next_decomp_name(
    ir_module: ir.Module, base: str = "odml.cache_update.impl"
) -> str:
  """Returns a deterministic, module-unique decomposition symbol name."""
  existing: set[str] = set()
  for op in ir_module.body.operations:
    if "sym_name" in op.attributes:
      existing.add(ir.StringAttr(op.attributes["sym_name"]).value)
  idx = 0
  while f"{base}_{idx}" in existing:
    idx += 1
  return f"{base}_{idx}"


def _mlir_quant_custom_call(
    ctx: ir.Context,
    x: ir.Value,
    target_name: str,
    scale: float,
    out_elem_type: ir.Type,
    dtype_str: str = "i8",
) -> ir.Value:
  """Emits `stablehlo.custom_call @quant.{quantize,dequantize}`."""
  x_shaped = ir.ShapedType(x.type)
  out_type = ir.RankedTensorType.get(x_shaped.shape, out_elem_type)
  op = stablehlo.CustomCallOp(
      result=[out_type],
      inputs=[x],
      call_target_name=ir.StringAttr.get(target_name, ctx),
  )
  op.attributes["scale"] = ir.DenseElementsAttr.get(
      np.array([scale], dtype=np.float32),
      type=ir.F32Type.get(ctx),
      shape=[1],
  )
  op.attributes["zero_point"] = ir.DenseElementsAttr.get(
      np.array([0], dtype=np.int64),
      type=ir.IntegerType.get_signless(64, ctx),
      shape=[1],
  )
  op.attributes["dtype"] = ir.StringAttr.get(dtype_str, ctx)
  op.attributes["narrow_range"] = ir.BoolAttr.get(False, ctx)
  return op.results[0]


def mlir_quantize_kv(
    ctx: ir.Context, x: ir.Value, scale: float, bits: int = 8
) -> ir.Value:
  """Quantizes float MLIR tensor `x` to static symmetric INT8/INT4 (`quant.quantize`)."""
  # Container storage type in StableHLO is i8 before LowerQuantAnnotationsPass;
  # `dtype="i4"` or `"i8"` tells LowerQuantAnnotationsPass to produce
  # `!quant.uniform<i4:<expressed>, scale>` or `!quant.uniform<i8:<expressed>, scale>`.
  return _mlir_quant_custom_call(
      ctx,
      x,
      "quant.quantize",
      scale,
      ir.IntegerType.get_signless(8, ctx),
      dtype_str=_dtype_str_for_bits(bits),
  )


def mlir_dequantize_kv(
    ctx: ir.Context,
    x: ir.Value,
    scale: float,
    bits: int = 8,
    out_elem_type: ir.Type | None = None,
) -> ir.Value:
  """Dequantizes static symmetric INT8/INT4 MLIR tensor `x` (`quant.dequantize`)."""
  if out_elem_type is None:
    out_elem_type = ir.F32Type.get(ctx)
  return _mlir_quant_custom_call(
      ctx,
      x,
      "quant.dequantize",
      scale,
      out_elem_type,
      dtype_str=_dtype_str_for_bits(bits),
  )


def mlir_annotate_kv(
    ctx: ir.Context,
    x: ir.Value,
    scale: float,
    bits: int = 8,
    expressed_type: ir.Type | None = None,
) -> ir.Value:
  """`quant.dequantize -> quant.quantize` identity to attach `!quant.uniform`."""
  return mlir_quantize_kv(
      ctx,
      mlir_dequantize_kv(ctx, x, scale, bits, out_elem_type=expressed_type),
      scale,
      bits,
  )


def _mlir_as_cache_quant_type(
    ctx: ir.Context,
    x: ir.Value,
    scale: float,
    bits: int,
    expressed_type: ir.Type,
) -> ir.Value:
  """Retypes an integer slice quantized from `expressed_type` to f32-expressed."""
  f32 = ir.F32Type.get(ctx)
  if expressed_type == f32:
    return mlir_annotate_kv(ctx, x, scale, bits)
  deq = mlir_dequantize_kv(ctx, x, scale, bits, out_elem_type=expressed_type)
  return mlir_quantize_kv(ctx, _mlir_cast_if_needed(ctx, deq, f32), scale, bits)


def _mlir_transpose_kv(
    ctx: ir.Context, x: ir.Value, scale: float, bits: int
) -> ir.Value:
  """Transposes last two dims of an annotated integer K/V tensor.

  INT8 is transposed directly; INT4 goes through f32 and back since TFLite
  `TRANSPOSE` does not support INT4.
  """
  if bits == 8:
    return mlir_annotate_kv(
        ctx,
        _mlir_transpose_last2(ctx, mlir_annotate_kv(ctx, x, scale, 8)),
        scale,
        8,
    )
  return mlir_quantize_kv(
      ctx,
      _mlir_transpose_last2(ctx, mlir_dequantize_kv(ctx, x, scale, bits)),
      scale,
      bits,
  )


def _mlir_transpose_last2(ctx: ir.Context, x: ir.Value) -> ir.Value:
  x_type = ir.RankedTensorType(x.type)
  rank = len(x_type.shape)
  perm = list(range(rank))
  perm[-2], perm[-1] = perm[-1], perm[-2]
  return stablehlo.transpose(x, ir.DenseI64ArrayAttr.get(perm, ctx))


def _mlir_slice_1d_scalars(
    ctx: ir.Context, indices_1d: ir.Value, rank: int
) -> list[ir.Value]:
  """Slices a 1D `[rank]` int32 tensor into `rank` scalar `tensor<i32>`s."""
  elem_type = ir.RankedTensorType(indices_1d.type).element_type
  scalar_type = ir.RankedTensorType.get([], elem_type)
  scalars: list[ir.Value] = []
  for i in range(rank):
    sliced = stablehlo.slice(
        indices_1d,
        ir.DenseI64ArrayAttr.get([i], ctx),
        ir.DenseI64ArrayAttr.get([i + 1], ctx),
        ir.DenseI64ArrayAttr.get([1], ctx),
    )
    scalars.append(stablehlo.reshape(scalar_type, sliced))
  return scalars


def _mlir_param_scalar(
    ctx: ir.Context, runtime_param_tensor: ir.Value, idx: int
) -> ir.Value:
  """Extracts scalar `tensor<i32>` at flat index `idx` from `[1, 1, 1, 7]`."""
  p_type = ir.RankedTensorType(runtime_param_tensor.type)
  total = int(np.prod(p_type.shape))
  flat = stablehlo.reshape(
      ir.RankedTensorType.get([total], p_type.element_type),
      runtime_param_tensor,
  )
  sliced = stablehlo.slice(
      flat,
      ir.DenseI64ArrayAttr.get([idx], ctx),
      ir.DenseI64ArrayAttr.get([idx + 1], ctx),
      ir.DenseI64ArrayAttr.get([1], ctx),
  )
  return stablehlo.reshape(
      ir.RankedTensorType.get([], p_type.element_type), sliced
  )


def _mlir_ring_write_one_token(
    ctx: ir.Context,
    cache: ir.Value,
    update: ir.Value,
    offset_scalar: ir.Value,
    ts_idx: int,
) -> ir.Value:
  """Single-token in-place ring write via `dynamic_update_slice` at `offset % S`."""
  i32 = ir.IntegerType.get_signless(32, ctx)
  cache_shape = ir.RankedTensorType(cache.type).shape
  s = cache_shape[ts_idx]
  s_const = stablehlo.constant(
      ir.DenseElementsAttr.get(np.array(s, dtype=np.int32), type=i32)
  )
  # Non-negative modulo: ((offset % S) + S) % S.
  rem1 = stablehlo.remainder(offset_scalar, s_const)
  slot = stablehlo.remainder(stablehlo.add(rem1, s_const), s_const)
  zero = stablehlo.constant(
      ir.DenseElementsAttr.get(np.array(0, dtype=np.int32), type=i32)
  )
  indices = [zero] * len(cache_shape)
  indices[ts_idx] = slot
  return stablehlo.dynamic_update_slice(cache, update, indices)


def _mlir_ring_write_multi_token(
    ctx: ir.Context,
    cache: ir.Value,
    update: ir.Value,
    start_scalar: ir.Value,
    count_scalar: ir.Value,
    ts_idx: int,
) -> ir.Value:
  """Multi-token ring-buffer write via `stablehlo.gather` + `stablehlo.select`.

  Slot `s` takes token `j = (s - start) % S` when `j < count`, else keeps
  `cache`. All intermediate tensors stay <= 4D.
  """
  i32 = ir.IntegerType.get_signless(32, ctx)
  i1 = ir.IntegerType.get_signless(1, ctx)
  cache_type = ir.RankedTensorType(cache.type)
  cache_shape = list(cache_type.shape)
  update_shape = list(ir.RankedTensorType(update.type).shape)
  s = cache_shape[ts_idx]
  t = update_shape[ts_idx]

  slots = stablehlo.constant(
      ir.DenseElementsAttr.get(np.arange(s, dtype=np.int32), type=i32)
  )
  start_1d = stablehlo.broadcast_in_dim(
      ir.RankedTensorType.get([s], i32),
      start_scalar,
      ir.DenseI64ArrayAttr.get([], ctx),
  )
  s_1d = stablehlo.constant(
      ir.DenseElementsAttr.get(np.full((s,), s, dtype=np.int32), type=i32)
  )
  diff = stablehlo.subtract(slots, start_1d)
  j = stablehlo.remainder(
      stablehlo.add(stablehlo.remainder(diff, s_1d), s_1d), s_1d
  )

  count_1d = stablehlo.broadcast_in_dim(
      ir.RankedTensorType.get([s], i32),
      count_scalar,
      ir.DenseI64ArrayAttr.get([], ctx),
  )
  write_1d = stablehlo.compare(
      j, count_1d, stablehlo.ComparisonDirectionAttr.get("LT", ctx)
  )
  write_4d = stablehlo.broadcast_in_dim(
      ir.RankedTensorType.get(cache_shape, i1),
      write_1d,
      ir.DenseI64ArrayAttr.get([ts_idx], ctx),
  )

  zero_1d = stablehlo.constant(
      ir.DenseElementsAttr.get(np.zeros((s,), dtype=np.int32), type=i32)
  )
  t_max_1d = stablehlo.constant(
      ir.DenseElementsAttr.get(
          np.full((s,), max(t - 1, 0), dtype=np.int32), type=i32
      )
  )
  clamped_j = stablehlo.clamp(zero_1d, j, t_max_1d)
  # Gather along `ts_idx` from `update` (4D -> 4D).
  idx_2d = stablehlo.reshape(ir.RankedTensorType.get([s, 1], i32), clamped_j)
  offset_dims = [d for d in range(4) if d != ts_idx]
  slice_sizes = list(update_shape)
  slice_sizes[ts_idx] = 1
  dnums = stablehlo.GatherDimensionNumbers.get(
      offset_dims=offset_dims,
      collapsed_slice_dims=[ts_idx],
      operand_batching_dims=[],
      start_indices_batching_dims=[],
      start_index_map=[ts_idx],
      index_vector_dim=1,
      context=ctx,
  )
  gathered = stablehlo.gather(
      update,
      idx_2d,
      dnums,
      ir.DenseI64ArrayAttr.get(slice_sizes, ctx),
  )
  return stablehlo.select(write_4d, gathered, cache)


def _mlir_ring_write_quantized_multi_token(
    ctx: ir.Context,
    cache: ir.Value,
    update: ir.Value,
    start_scalar: ir.Value,
    count_scalar: ir.Value,
    ts_idx: int,
    scale: float,
    bits: int,
) -> ir.Value:
  """Quantized multi-token ring-buffer write matching `ring_write_quantized`.

  INT8 rings are written directly (`GATHER` + `SELECT_V2` on INT8 with every
  integer operand/result annotated). Narrower integers (INT4) go through f32
  and back, which is exact since every value is on the grid.
  """
  if bits != 8:
    # Block PropagateQParamsPass / FuseQDQPass from folding f32 GATHER_ND and
    # SELECT_V2 back onto INT4, which TFLite CPU kernels do not support.
    c_f32, u_f32 = stablehlo.optimization_barrier([
        mlir_dequantize_kv(ctx, cache, scale, bits),
        mlir_dequantize_kv(ctx, update, scale, bits),
    ])
    written = _mlir_ring_write_multi_token(
        ctx,
        c_f32,
        u_f32,
        start_scalar,
        count_scalar,
        ts_idx,
    )
    written = stablehlo.optimization_barrier([written])
    return mlir_quantize_kv(ctx, written, scale, bits)

  i32 = ir.IntegerType.get_signless(32, ctx)
  i1 = ir.IntegerType.get_signless(1, ctx)
  cache_type = ir.RankedTensorType(cache.type)
  cache_shape = list(cache_type.shape)
  update_shape = list(ir.RankedTensorType(update.type).shape)
  s = cache_shape[ts_idx]
  t = update_shape[ts_idx]

  slots = stablehlo.constant(
      ir.DenseElementsAttr.get(np.arange(s, dtype=np.int32), type=i32)
  )
  start_1d = stablehlo.broadcast_in_dim(
      ir.RankedTensorType.get([s], i32),
      start_scalar,
      ir.DenseI64ArrayAttr.get([], ctx),
  )
  s_1d = stablehlo.constant(
      ir.DenseElementsAttr.get(np.full((s,), s, dtype=np.int32), type=i32)
  )
  diff = stablehlo.subtract(slots, start_1d)
  j = stablehlo.remainder(
      stablehlo.add(stablehlo.remainder(diff, s_1d), s_1d), s_1d
  )

  count_1d = stablehlo.broadcast_in_dim(
      ir.RankedTensorType.get([s], i32),
      count_scalar,
      ir.DenseI64ArrayAttr.get([], ctx),
  )
  write_1d = stablehlo.compare(
      j, count_1d, stablehlo.ComparisonDirectionAttr.get("LT", ctx)
  )
  write_4d = stablehlo.broadcast_in_dim(
      ir.RankedTensorType.get(cache_shape, i1),
      write_1d,
      ir.DenseI64ArrayAttr.get([ts_idx], ctx),
  )

  zero_1d = stablehlo.constant(
      ir.DenseElementsAttr.get(np.zeros((s,), dtype=np.int32), type=i32)
  )
  t_max_1d = stablehlo.constant(
      ir.DenseElementsAttr.get(
          np.full((s,), max(t - 1, 0), dtype=np.int32), type=i32
      )
  )
  clamped_j = stablehlo.clamp(zero_1d, j, t_max_1d)
  idx_2d = stablehlo.reshape(ir.RankedTensorType.get([s, 1], i32), clamped_j)
  offset_dims = [d for d in range(4) if d != ts_idx]
  slice_sizes = list(update_shape)
  slice_sizes[ts_idx] = 1
  dnums = stablehlo.GatherDimensionNumbers.get(
      offset_dims=offset_dims,
      collapsed_slice_dims=[ts_idx],
      operand_batching_dims=[],
      start_indices_batching_dims=[],
      start_index_map=[ts_idx],
      index_vector_dim=1,
      context=ctx,
  )
  gathered = mlir_annotate_kv(
      ctx,
      stablehlo.gather(
          mlir_annotate_kv(ctx, update, scale, 8),
          idx_2d,
          dnums,
          ir.DenseI64ArrayAttr.get(slice_sizes, ctx),
      ),
      scale,
      8,
  )
  return mlir_annotate_kv(
      ctx,
      stablehlo.select(
          write_4d, gathered, mlir_annotate_kv(ctx, cache, scale, 8)
      ),
      scale,
      8,
  )


def _mlir_dict_attr(ctx: ir.Context, attrs: dict[str, Any]) -> ir.DictAttr:
  ir_attrs: dict[str, ir.Attribute] = {}
  for k, v in attrs.items():
    if isinstance(v, bool):
      ir_attrs[k] = ir.BoolAttr.get(v, ctx)
    elif isinstance(v, int):
      ir_attrs[k] = ir.IntegerAttr.get(ir.IntegerType.get_signless(64, ctx), v)
    elif isinstance(v, float):
      ir_attrs[k] = ir.FloatAttr.get(ir.F32Type.get(ctx), v)
    elif isinstance(v, str):
      ir_attrs[k] = ir.StringAttr.get(v, ctx)
    else:
      raise TypeError(f"Unsupported composite attribute {k}={v!r}")
  return ir.DictAttr.get(ir_attrs, ctx)


def _mlir_cast_if_needed(
    ctx: ir.Context, x: ir.Value, target_elem_type: ir.Type
) -> ir.Value:
  del ctx
  x_type = ir.RankedTensorType(x.type)
  if x_type.element_type == target_elem_type:
    return x
  return stablehlo.convert(
      ir.RankedTensorType.get(x_type.shape, target_elem_type),
      x,
  )


def _mlir_dynamic_quant_per_group(
    ctx: ir.Context,
    x: ir.Value,
    bits: int,
    group_size: int,
    scale_elem_type: ir.Type,
) -> tuple[ir.Value, ir.Value]:
  """StableHLO dynamic symmetric per-head/group quantization along last dim."""
  x_type = ir.RankedTensorType(x.type)
  b, h, t, d = x_type.shape
  gs = d if group_size <= 0 else group_size
  num_groups = d // gs
  f32 = ir.F32Type.get(ctx)
  i8 = ir.IntegerType.get_signless(8, ctx)
  qmax = float((1 << (bits - 1)) - 1)
  qmin = -qmax

  x_f32 = _mlir_cast_if_needed(ctx, x, f32)
  # Keep all intermediate tensors <= 4D for GPU/TFLite compatibility.
  x_3d_type = ir.RankedTensorType.get([b * h * t, num_groups, gs], f32)
  x_3d = stablehlo.reshape(x_3d_type, x_f32)
  abs_3d = stablehlo.abs(x_3d)

  # Reduce max over last dim (dim 2); init_value=-inf is required for
  # StableHLO->TFLite `tfl.reduce_max` legalization.
  init_neg_inf = stablehlo.constant(
      ir.DenseElementsAttr.get(np.array(-np.inf, dtype=np.float32), type=f32)
  )
  reduced_2d_type = ir.RankedTensorType.get([b * h * t, num_groups], f32)
  reduce_op = stablehlo.ReduceOp(
      [reduced_2d_type],
      [abs_3d],
      [init_neg_inf],
      ir.DenseI64ArrayAttr.get([2], ctx),
  )
  scalar_f32 = ir.RankedTensorType.get([], f32)
  block = reduce_op.body.blocks.append(scalar_f32, scalar_f32)
  with ir.InsertionPoint(block):
    max_val = stablehlo.maximum(block.arguments[0], block.arguments[1])
    stablehlo.ReturnOp([max_val])
  absmax_2d = reduce_op.results[0]

  qmax_c = stablehlo.constant(
      ir.DenseElementsAttr.get(
          np.full((b * h * t, num_groups), qmax, dtype=np.float32), type=f32
      )
  )
  eps_c = stablehlo.constant(
      ir.DenseElementsAttr.get(
          np.full((b * h * t, num_groups), 1e-8, dtype=np.float32), type=f32
      )
  )
  scale_2d = stablehlo.maximum(stablehlo.divide(absmax_2d, qmax_c), eps_c)

  scale_3d = stablehlo.broadcast_in_dim(
      x_3d_type,
      scale_2d,
      ir.DenseI64ArrayAttr.get([0, 1], ctx),
  )
  q_f32 = stablehlo.round_nearest_even(stablehlo.divide(x_3d, scale_3d))
  qmin_c = stablehlo.constant(
      ir.DenseElementsAttr.get(np.array(qmin, dtype=np.float32), type=f32)
  )
  qmax_s = stablehlo.constant(
      ir.DenseElementsAttr.get(np.array(qmax, dtype=np.float32), type=f32)
  )
  q_clamped = stablehlo.clamp(qmin_c, q_f32, qmax_s)
  q_i8_3d = stablehlo.convert(
      ir.RankedTensorType.get([b * h * t, num_groups, gs], i8),
      q_clamped,
  )
  q_i8 = stablehlo.reshape(ir.RankedTensorType.get([b, h, t, d], i8), q_i8_3d)
  scale_4d = stablehlo.reshape(
      ir.RankedTensorType.get([b, h, t, num_groups], f32), scale_2d
  )
  scale_out = _mlir_cast_if_needed(ctx, scale_4d, scale_elem_type)
  return q_i8, scale_out


# ------------------------------------------------------------------------------
# Custom ops 0: Public KV quantize / dequantize / annotate helpers
# ------------------------------------------------------------------------------


@torch.library.custom_op("litert_torch::dequantize_kv", mutates_args=())
def _dequantize_kv_op(
    x: torch.Tensor, scale: float, bits: int = 8, dtype_str: str = "f32"
) -> torch.Tensor:
  del bits
  out_dtype = _str_to_torch_float_dtype(dtype_str)
  return (x.float() * scale).to(out_dtype)


@_dequantize_kv_op.register_fake
def _dequantize_kv_fake(x, scale, bits=8, dtype_str="f32"):
  del scale, bits
  out_dtype = _str_to_torch_float_dtype(dtype_str)
  return torch.empty(x.shape, dtype=out_dtype, device=x.device)


@lowerings.lower(torch.ops.litert_torch.dequantize_kv)
def _dequantize_kv_lower(
    lctx, x: ir.Value, scale: float, bits: int = 8, dtype_str: str = "f32"
):
  ctx = lctx.ir_context
  return mlir_dequantize_kv(
      ctx, x, scale, bits, out_elem_type=_str_to_mlir_float_type(ctx, dtype_str)
  )


def dequantize_kv(
    x: torch.Tensor,
    scale: float,
    bits: int = 8,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
  """Dequantizes a static INT8/INT4 KV tensor via `quant.dequantize`."""
  return _dequantize_kv_op(
      x,
      _validate_static_scale("scale", scale),
      int(bits),
      _torch_float_dtype_to_str(dtype),
  )


@torch.library.custom_op("litert_torch::quantize_kv", mutates_args=())
def _quantize_kv_op(
    x: torch.Tensor, scale: float, bits: int = 8
) -> torch.Tensor:
  return _quantize_symmetric_torch(x, scale, bits)


@_quantize_kv_op.register_fake
def _quantize_kv_fake(x, scale, bits=8):
  del scale, bits
  return torch.empty(x.shape, dtype=torch.int8, device=x.device)


@lowerings.lower(torch.ops.litert_torch.quantize_kv)
def _quantize_kv_lower(lctx, x: ir.Value, scale: float, bits: int = 8):
  return mlir_quantize_kv(lctx.ir_context, x, scale, bits)


def quantize_kv(x: torch.Tensor, scale: float, bits: int = 8) -> torch.Tensor:
  """Quantizes a float KV tensor to static INT8/INT4 via `quant.quantize`."""
  return _quantize_kv_op(x, _validate_static_scale("scale", scale), int(bits))


@torch.library.custom_op("litert_torch::annotate_kv", mutates_args=())
def _annotate_kv_op(
    x: torch.Tensor,
    scale: float,
    bits: int = 8,
    expressed_dtype_str: str = "f32",
) -> torch.Tensor:
  del scale, bits, expressed_dtype_str
  return x.clone()


@_annotate_kv_op.register_fake
def _annotate_kv_fake(x, scale, bits=8, expressed_dtype_str="f32"):
  del scale, bits, expressed_dtype_str
  return torch.empty_like(x)


@lowerings.lower(torch.ops.litert_torch.annotate_kv)
def _annotate_kv_lower(
    lctx,
    x: ir.Value,
    scale: float,
    bits: int = 8,
    expressed_dtype_str: str = "f32",
):
  ctx = lctx.ir_context
  return mlir_annotate_kv(
      ctx,
      x,
      scale,
      bits,
      expressed_type=_str_to_mlir_float_type(ctx, expressed_dtype_str),
  )


def annotate_kv(
    x: torch.Tensor,
    scale: float,
    bits: int = 8,
    expressed_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
  """Attaches `!quant.uniform<i{4,8}:{f32,f16}, scale>` to an integer KV tensor."""
  return _annotate_kv_op(
      x,
      _validate_static_scale("scale", scale),
      int(bits),
      _torch_float_dtype_to_str(expressed_dtype),
  )


# ------------------------------------------------------------------------------
# Custom op 1: Float & Static INT8/INT4 `odml.cache_update` (7 inputs -> 2 outputs)
# ------------------------------------------------------------------------------


@torch.library.custom_op("litert_torch::direct_cache_update", mutates_args=())
def _direct_cache_update_op(
    key_proj: torch.Tensor,
    value_proj: torch.Tensor,
    runtime_param_tensor: torch.Tensor,
    cache_k: torch.Tensor,
    cache_v: torch.Tensor,
    indices_k: torch.Tensor,
    indices_v: torch.Tensor,
    kv_heads: int,
    kv_batch_size: int,
    cache_len: int,
    head_size: int,
    is_ring_buffer: bool,
    write_single_token_in_place: bool,
    k_ts_idx: int,
    v_ts_idx: int,
    k_update_ts_idx: int,
    v_update_ts_idx: int,
    scale_k: float,
    scale_v: float,
    k_bits: int,
    v_bits: int,
    extra_attrs_json: str,
    kv_slice_expressed_dtype_str: str = "f32",
) -> tuple[torch.Tensor, torch.Tensor]:
  del (
      kv_heads,
      kv_batch_size,
      cache_len,
      head_size,
      extra_attrs_json,
      kv_slice_expressed_dtype_str,
  )
  k_upd = _to_cache_layout_torch(key_proj, k_update_ts_idx, k_ts_idx)
  v_upd = _to_cache_layout_torch(value_proj, v_update_ts_idx, v_ts_idx)
  int_slices = not key_proj.is_floating_point()
  if int_slices:
    k_upd = k_upd.to(cache_k.dtype)
    v_upd = v_upd.to(cache_v.dtype)
  elif scale_k > 0.0 and scale_v > 0.0:
    k_upd = _quantize_symmetric_torch(k_upd, scale_k, k_bits)
    v_upd = _quantize_symmetric_torch(v_upd, scale_v, v_bits)
  else:
    k_upd = k_upd.to(cache_k.dtype)
    v_upd = v_upd.to(cache_v.dtype)

  if is_ring_buffer:
    flat_param = runtime_param_tensor.reshape(-1)
    start = int(flat_param[0].item())
    if (
        write_single_token_in_place
        and k_upd.shape[k_ts_idx] == 1
        and v_upd.shape[v_ts_idx] == 1
    ):
      k_idx = torch.zeros((4,), dtype=torch.int32, device=cache_k.device)
      k_idx[k_ts_idx] = start % cache_k.shape[k_ts_idx]
      v_idx = torch.zeros((4,), dtype=torch.int32, device=cache_v.device)
      v_idx[v_ts_idx] = start % cache_v.shape[v_ts_idx]
      return (
          _dus_torch(cache_k, k_upd, k_idx, k_ts_idx),
          _dus_torch(cache_v, v_upd, v_idx, v_ts_idx),
      )
    count = int(flat_param[3].item())
    return (
        _ring_write_torch(cache_k, k_upd, start, count, k_ts_idx),
        _ring_write_torch(cache_v, v_upd, start, count, v_ts_idx),
    )

  return (
      _dus_torch(cache_k, k_upd, indices_k, k_ts_idx),
      _dus_torch(cache_v, v_upd, indices_v, v_ts_idx),
  )


@_direct_cache_update_op.register_fake
def _direct_cache_update_fake(
    key_proj,
    value_proj,
    runtime_param_tensor,
    cache_k,
    cache_v,
    indices_k,
    indices_v,
    kv_heads,
    kv_batch_size,
    cache_len,
    head_size,
    is_ring_buffer,
    write_single_token_in_place,
    k_ts_idx,
    v_ts_idx,
    k_update_ts_idx,
    v_update_ts_idx,
    scale_k,
    scale_v,
    k_bits,
    v_bits,
    extra_attrs_json,
    kv_slice_expressed_dtype_str="f32",
):
  del (
      key_proj,
      value_proj,
      runtime_param_tensor,
      indices_k,
      indices_v,
      kv_heads,
      kv_batch_size,
      cache_len,
      head_size,
      is_ring_buffer,
      write_single_token_in_place,
      k_ts_idx,
      v_ts_idx,
      k_update_ts_idx,
      v_update_ts_idx,
      scale_k,
      scale_v,
      k_bits,
      v_bits,
      extra_attrs_json,
      kv_slice_expressed_dtype_str,
  )
  return torch.empty_like(cache_k), torch.empty_like(cache_v)


@lowerings.lower(torch.ops.litert_torch.direct_cache_update)
def _direct_cache_update_lower(
    lctx,
    key_proj: ir.Value,
    value_proj: ir.Value,
    runtime_param_tensor: ir.Value,
    cache_k: ir.Value,
    cache_v: ir.Value,
    indices_k: ir.Value,
    indices_v: ir.Value,
    kv_heads: int,
    kv_batch_size: int,
    cache_len: int,
    head_size: int,
    is_ring_buffer: bool,
    write_single_token_in_place: bool,
    k_ts_idx: int,
    v_ts_idx: int,
    k_update_ts_idx: int,
    v_update_ts_idx: int,
    scale_k: float,
    scale_v: float,
    k_bits: int,
    v_bits: int,
    extra_attrs_json: str,
    kv_slice_expressed_dtype_str: str = "f32",
):
  ctx = lctx.ir_context
  is_static_quant = scale_k > 0.0 and scale_v > 0.0
  kp_elem = ir.RankedTensorType(key_proj.type).element_type
  int_slices = isinstance(kp_elem, ir.IntegerType)
  slice_expressed_type = _str_to_mlir_float_type(
      ctx, kv_slice_expressed_dtype_str
  )
  decomp_name = _next_decomp_name(lctx.ir_module)

  attrs: dict[str, Any] = {
      "kv_cache_batch_size": kv_heads * kv_batch_size,
      "cache_size": cache_len,
      "head_size": head_size,
  }
  if is_ring_buffer:
    attrs["is_ring_buffer"] = True
  if (k_update_ts_idx, v_update_ts_idx) != (
      k_ts_idx,
      _default_v_update_ts_idx(v_ts_idx),
  ):
    attrs.update(
        k_cache_ts_idx=k_ts_idx,
        v_cache_ts_idx=v_ts_idx,
        k_update_ts_idx=k_update_ts_idx,
        v_update_ts_idx=v_update_ts_idx,
    )
  if is_static_quant:
    attrs["scale_k"] = float(scale_k)
    attrs["scale_v"] = float(scale_v)
  if extra_attrs_json:
    attrs.update(json.loads(extra_attrs_json))

  # Annotate outer int8/int4 cache inputs (and integer slice inputs when
  # pre-quantized) so LowerQuantAnnotationsPass upgrades the enclosing
  # signature tensors to `!quant.uniform<i{4,8}:{f32,f16}, s>`.
  in_key_proj = (
      mlir_annotate_kv(
          ctx, key_proj, scale_k, k_bits, expressed_type=slice_expressed_type
      )
      if (is_static_quant and int_slices)
      else key_proj
  )
  in_value_proj = (
      mlir_annotate_kv(
          ctx, value_proj, scale_v, v_bits, expressed_type=slice_expressed_type
      )
      if (is_static_quant and int_slices)
      else value_proj
  )
  in_cache_k = (
      mlir_annotate_kv(ctx, cache_k, scale_k, k_bits)
      if is_static_quant
      else cache_k
  )
  in_cache_v = (
      mlir_annotate_kv(ctx, cache_v, scale_v, v_bits)
      if is_static_quant
      else cache_v
  )

  arg_types = [
      in_key_proj.type,
      in_value_proj.type,
      runtime_param_tensor.type,
      in_cache_k.type,
      in_cache_v.type,
      indices_k.type,
      indices_v.type,
  ]

  with ir.InsertionPoint(lctx.ir_module.body):

    @func.FuncOp.from_py_func(*arg_types, name=decomp_name)
    def _impl(kp, vp, param, ck, cv, idx_k, idx_v):
      f32 = ir.F32Type.get(ctx)

      if is_static_quant and int_slices:
        # Matches `write_int_slices` in ai_edge_jax cache_update.py:
        # retype integer slices to the cache's f32-expressed quant type,
        # transpose K/V if needed (INT8 directly, INT4 via f32), and write.
        kp_q = _mlir_as_cache_quant_type(
            ctx, kp, scale_k, k_bits, slice_expressed_type
        )
        vp_q = _mlir_as_cache_quant_type(
            ctx, vp, scale_v, v_bits, slice_expressed_type
        )
        ck_a = mlir_annotate_kv(ctx, ck, scale_k, k_bits)
        cv_a = mlir_annotate_kv(ctx, cv, scale_v, v_bits)
        k_upd = (
            _mlir_transpose_kv(ctx, kp_q, scale_k, k_bits)
            if k_update_ts_idx != k_ts_idx
            else kp_q
        )
        v_upd = (
            _mlir_transpose_kv(ctx, vp_q, scale_v, v_bits)
            if v_update_ts_idx != v_ts_idx
            else vp_q
        )
        k_seq_len = ir.RankedTensorType(k_upd.type).shape[k_ts_idx]
        v_seq_len = ir.RankedTensorType(v_upd.type).shape[v_ts_idx]
        single_ring = (
            is_ring_buffer
            and write_single_token_in_place
            and k_seq_len == 1
            and v_seq_len == 1
        )
        if is_ring_buffer:
          start_s = _mlir_param_scalar(ctx, param, 0)
          if single_ring:
            out_k = mlir_annotate_kv(
                ctx,
                _mlir_ring_write_one_token(ctx, ck_a, k_upd, start_s, k_ts_idx),
                scale_k,
                k_bits,
            )
            out_v = mlir_annotate_kv(
                ctx,
                _mlir_ring_write_one_token(ctx, cv_a, v_upd, start_s, v_ts_idx),
                scale_v,
                v_bits,
            )
            return [out_k, out_v]
          count_s = _mlir_param_scalar(ctx, param, 3)
          return [
              _mlir_ring_write_quantized_multi_token(
                  ctx, ck_a, k_upd, start_s, count_s, k_ts_idx, scale_k, k_bits
              ),
              _mlir_ring_write_quantized_multi_token(
                  ctx, cv_a, v_upd, start_s, count_s, v_ts_idx, scale_v, v_bits
              ),
          ]
        k_scalars = _mlir_slice_1d_scalars(ctx, idx_k, 4)
        v_scalars = _mlir_slice_1d_scalars(ctx, idx_v, 4)
        out_k = mlir_annotate_kv(
            ctx,
            stablehlo.dynamic_update_slice(ck_a, k_upd, k_scalars),
            scale_k,
            k_bits,
        )
        out_v = mlir_annotate_kv(
            ctx,
            stablehlo.dynamic_update_slice(cv_a, v_upd, v_scalars),
            scale_v,
            v_bits,
        )
        return [out_k, out_v]

      k_upd = (
          _mlir_transpose_last2(ctx, kp) if k_update_ts_idx != k_ts_idx else kp
      )
      v_upd = (
          _mlir_transpose_last2(ctx, vp) if v_update_ts_idx != v_ts_idx else vp
      )
      k_seq_len = ir.RankedTensorType(k_upd.type).shape[k_ts_idx]
      v_seq_len = ir.RankedTensorType(v_upd.type).shape[v_ts_idx]
      single_ring = (
          is_ring_buffer
          and write_single_token_in_place
          and k_seq_len == 1
          and v_seq_len == 1
      )

      def _write_pair(c_k, u_k, c_v, u_v):
        if is_ring_buffer:
          start_s = _mlir_param_scalar(ctx, param, 0)
          if single_ring:
            return (
                _mlir_ring_write_one_token(ctx, c_k, u_k, start_s, k_ts_idx),
                _mlir_ring_write_one_token(ctx, c_v, u_v, start_s, v_ts_idx),
            )
          count_s = _mlir_param_scalar(ctx, param, 3)
          return (
              _mlir_ring_write_multi_token(
                  ctx, c_k, u_k, start_s, count_s, k_ts_idx
              ),
              _mlir_ring_write_multi_token(
                  ctx, c_v, u_v, start_s, count_s, v_ts_idx
              ),
          )
        k_scalars = _mlir_slice_1d_scalars(ctx, idx_k, 4)
        v_scalars = _mlir_slice_1d_scalars(ctx, idx_v, 4)
        return (
            stablehlo.dynamic_update_slice(c_k, u_k, k_scalars),
            stablehlo.dynamic_update_slice(c_v, u_v, v_scalars),
        )

      if is_static_quant:
        ck_f32 = mlir_dequantize_kv(ctx, ck, scale_k, k_bits)
        cv_f32 = mlir_dequantize_kv(ctx, cv, scale_v, v_bits)
        k_upd_f32 = _mlir_cast_if_needed(ctx, k_upd, f32)
        v_upd_f32 = _mlir_cast_if_needed(ctx, v_upd, f32)
        k_upd_fq = mlir_dequantize_kv(
            ctx,
            mlir_quantize_kv(ctx, k_upd_f32, scale_k, k_bits),
            scale_k,
            k_bits,
        )
        v_upd_fq = mlir_dequantize_kv(
            ctx,
            mlir_quantize_kv(ctx, v_upd_f32, scale_v, v_bits),
            scale_v,
            v_bits,
        )
        if is_ring_buffer and not single_ring:
          if k_bits != 8:
            ck_f32, k_upd_fq = stablehlo.optimization_barrier(
                [ck_f32, k_upd_fq]
            )
          if v_bits != 8:
            cv_f32, v_upd_fq = stablehlo.optimization_barrier(
                [cv_f32, v_upd_fq]
            )
        out_k_f32, out_v_f32 = _write_pair(ck_f32, k_upd_fq, cv_f32, v_upd_fq)
        if is_ring_buffer and not single_ring:
          if k_bits != 8:
            out_k_f32 = stablehlo.optimization_barrier([out_k_f32])
          if v_bits != 8:
            out_v_f32 = stablehlo.optimization_barrier([out_v_f32])
        out_k = mlir_quantize_kv(ctx, out_k_f32, scale_k, k_bits)
        out_v = mlir_quantize_kv(ctx, out_v_f32, scale_v, v_bits)
        return [out_k, out_v]

      ck_elem = ir.RankedTensorType(ck.type).element_type
      cv_elem = ir.RankedTensorType(cv.type).element_type
      k_upd = _mlir_cast_if_needed(ctx, k_upd, ck_elem)
      v_upd = _mlir_cast_if_needed(ctx, v_upd, cv_elem)
      out_k, out_v = _write_pair(ck, k_upd, cv, v_upd)
      return [out_k, out_v]

    _impl.func_op.attributes["sym_visibility"] = ir.StringAttr.get(
        "private", ctx
    )

  comp = stablehlo.CompositeOp(
      result=[in_cache_k.type, in_cache_v.type],
      inputs=[
          in_key_proj,
          in_value_proj,
          runtime_param_tensor,
          in_cache_k,
          in_cache_v,
          indices_k,
          indices_v,
      ],
      name="odml.cache_update",
      composite_attributes=_mlir_dict_attr(ctx, attrs),
      decomposition=decomp_name,
  )
  out_k, out_v = comp.results[0], comp.results[1]
  if is_static_quant:
    # Ensure the outer signature output also carries `!quant.uniform<i{4,8}:f32>`.
    out_k = mlir_annotate_kv(ctx, out_k, scale_k, k_bits)
    out_v = mlir_annotate_kv(ctx, out_v, scale_v, v_bits)
  return (out_k, out_v)


# ------------------------------------------------------------------------------
# Custom op 2: Dynamic per-group `odml.cache_update` (9 inputs -> 4 outputs)
# ------------------------------------------------------------------------------


@torch.library.custom_op(
    "litert_torch::direct_dynamic_cache_update", mutates_args=()
)
def _direct_dynamic_cache_update_op(
    key_proj: torch.Tensor,
    value_proj: torch.Tensor,
    runtime_param_tensor: torch.Tensor,
    cache_k: torch.Tensor,
    cache_v: torch.Tensor,
    indices_k: torch.Tensor,
    indices_v: torch.Tensor,
    cache_k_scale: torch.Tensor,
    cache_v_scale: torch.Tensor,
    kv_heads: int,
    kv_batch_size: int,
    cache_len: int,
    head_size: int,
    is_ring_buffer: bool,
    write_single_token_in_place: bool,
    k_bits: int,
    v_bits: int,
    group_size: int,
    extra_attrs_json: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
  del kv_heads, kv_batch_size, cache_len, head_size, extra_attrs_json
  k_q, k_s = _dynamic_quantize_per_group_torch(key_proj, k_bits, group_size)
  v_q, v_s = _dynamic_quantize_per_group_torch(value_proj, v_bits, group_size)
  v_q_t = v_q.transpose(-2, -1)
  k_s_c = k_s.to(cache_k_scale.dtype)
  v_s_t = v_s.transpose(-2, -1).to(cache_v_scale.dtype)

  if is_ring_buffer:
    flat_param = runtime_param_tensor.reshape(-1)
    start = int(flat_param[0].item())
    if (
        write_single_token_in_place
        and k_q.shape[2] == 1
        and v_q_t.shape[3] == 1
    ):
      k_idx = torch.zeros((4,), dtype=torch.int32, device=cache_k.device)
      k_idx[2] = start % cache_k.shape[2]
      v_idx = torch.zeros((4,), dtype=torch.int32, device=cache_v.device)
      v_idx[3] = start % cache_v.shape[3]
      return (
          _dus_torch(cache_k, k_q, k_idx, ts_idx=2),
          _dus_torch(cache_v, v_q_t, v_idx, ts_idx=3),
          _dus_torch(cache_k_scale, k_s_c, k_idx, ts_idx=2),
          _dus_torch(cache_v_scale, v_s_t, v_idx, ts_idx=3),
      )
    count = int(flat_param[3].item())
    return (
        _ring_write_torch(cache_k, k_q, start, count, ts_idx=2),
        _ring_write_torch(cache_v, v_q_t, start, count, ts_idx=3),
        _ring_write_torch(cache_k_scale, k_s_c, start, count, ts_idx=2),
        _ring_write_torch(cache_v_scale, v_s_t, start, count, ts_idx=3),
    )

  return (
      _dus_torch(cache_k, k_q, indices_k, ts_idx=2),
      _dus_torch(cache_v, v_q_t, indices_v, ts_idx=3),
      _dus_torch(cache_k_scale, k_s_c, indices_k, ts_idx=2),
      _dus_torch(cache_v_scale, v_s_t, indices_v, ts_idx=3),
  )


@_direct_dynamic_cache_update_op.register_fake
def _direct_dynamic_cache_update_fake(
    key_proj,
    value_proj,
    runtime_param_tensor,
    cache_k,
    cache_v,
    indices_k,
    indices_v,
    cache_k_scale,
    cache_v_scale,
    kv_heads,
    kv_batch_size,
    cache_len,
    head_size,
    is_ring_buffer,
    write_single_token_in_place,
    k_bits,
    v_bits,
    group_size,
    extra_attrs_json,
):
  del (
      key_proj,
      value_proj,
      runtime_param_tensor,
      indices_k,
      indices_v,
      kv_heads,
      kv_batch_size,
      cache_len,
      head_size,
      is_ring_buffer,
      write_single_token_in_place,
      k_bits,
      v_bits,
      group_size,
      extra_attrs_json,
  )
  return (
      torch.empty_like(cache_k),
      torch.empty_like(cache_v),
      torch.empty_like(cache_k_scale),
      torch.empty_like(cache_v_scale),
  )


@lowerings.lower(torch.ops.litert_torch.direct_dynamic_cache_update)
def _direct_dynamic_cache_update_lower(
    lctx,
    key_proj: ir.Value,
    value_proj: ir.Value,
    runtime_param_tensor: ir.Value,
    cache_k: ir.Value,
    cache_v: ir.Value,
    indices_k: ir.Value,
    indices_v: ir.Value,
    cache_k_scale: ir.Value,
    cache_v_scale: ir.Value,
    kv_heads: int,
    kv_batch_size: int,
    cache_len: int,
    head_size: int,
    is_ring_buffer: bool,
    write_single_token_in_place: bool,
    k_bits: int,
    v_bits: int,
    group_size: int,
    extra_attrs_json: str,
):
  ctx = lctx.ir_context
  decomp_name = _next_decomp_name(lctx.ir_module)
  attrs: dict[str, Any] = {
      "kv_cache_batch_size": kv_heads * kv_batch_size,
      "cache_size": cache_len,
      "head_size": head_size,
      "kv_quant_mode": "dynamic",
      "k_bits": k_bits,
      "v_bits": v_bits,
      "group_size": group_size,
  }
  if is_ring_buffer:
    attrs["is_ring_buffer"] = True
  if extra_attrs_json:
    attrs.update(json.loads(extra_attrs_json))

  arg_types = [
      key_proj.type,
      value_proj.type,
      runtime_param_tensor.type,
      cache_k.type,
      cache_v.type,
      indices_k.type,
      indices_v.type,
      cache_k_scale.type,
      cache_v_scale.type,
  ]

  with ir.InsertionPoint(lctx.ir_module.body):

    @func.FuncOp.from_py_func(*arg_types, name=decomp_name)
    def _impl(kp, vp, param, ck, cv, idx_k, idx_v, cks, cvs):
      cks_elem = ir.RankedTensorType(cks.type).element_type
      cvs_elem = ir.RankedTensorType(cvs.type).element_type
      k_q, k_s = _mlir_dynamic_quant_per_group(
          ctx, kp, k_bits, group_size, cks_elem
      )
      v_q, v_s = _mlir_dynamic_quant_per_group(
          ctx, vp, v_bits, group_size, cvs_elem
      )
      v_q_t = _mlir_transpose_last2(ctx, v_q)
      v_s_t = _mlir_transpose_last2(ctx, v_s)

      if is_ring_buffer:
        start_s = _mlir_param_scalar(ctx, param, 0)
        seq_len = ir.RankedTensorType(k_q.type).shape[2]
        if write_single_token_in_place and seq_len == 1:
          return [
              _mlir_ring_write_one_token(ctx, ck, k_q, start_s, 2),
              _mlir_ring_write_one_token(ctx, cv, v_q_t, start_s, 3),
              _mlir_ring_write_one_token(ctx, cks, k_s, start_s, 2),
              _mlir_ring_write_one_token(ctx, cvs, v_s_t, start_s, 3),
          ]
        count_s = _mlir_param_scalar(ctx, param, 3)
        return [
            _mlir_ring_write_multi_token(ctx, ck, k_q, start_s, count_s, 2),
            _mlir_ring_write_multi_token(ctx, cv, v_q_t, start_s, count_s, 3),
            _mlir_ring_write_multi_token(ctx, cks, k_s, start_s, count_s, 2),
            _mlir_ring_write_multi_token(ctx, cvs, v_s_t, start_s, count_s, 3),
        ]

      k_scalars = _mlir_slice_1d_scalars(ctx, idx_k, 4)
      v_scalars = _mlir_slice_1d_scalars(ctx, idx_v, 4)
      out_k = stablehlo.dynamic_update_slice(ck, k_q, k_scalars)
      out_v = stablehlo.dynamic_update_slice(cv, v_q_t, v_scalars)
      out_ks = stablehlo.dynamic_update_slice(cks, k_s, k_scalars)
      out_vs = stablehlo.dynamic_update_slice(cvs, v_s_t, v_scalars)
      return [out_k, out_v, out_ks, out_vs]

    _impl.func_op.attributes["sym_visibility"] = ir.StringAttr.get(
        "private", ctx
    )

  comp = stablehlo.CompositeOp(
      result=[
          cache_k.type,
          cache_v.type,
          cache_k_scale.type,
          cache_v_scale.type,
      ],
      inputs=[
          key_proj,
          value_proj,
          runtime_param_tensor,
          cache_k,
          cache_v,
          indices_k,
          indices_v,
          cache_k_scale,
          cache_v_scale,
      ],
      name="odml.cache_update",
      composite_attributes=_mlir_dict_attr(ctx, attrs),
      decomposition=decomp_name,
  )
  return (comp.results[0], comp.results[1], comp.results[2], comp.results[3])


# ------------------------------------------------------------------------------
# Public unified entry point
# ------------------------------------------------------------------------------


def direct_cache_update(
    key_proj: torch.Tensor,
    value_proj: torch.Tensor,
    runtime_param_tensor: torch.Tensor,
    cache_k: torch.Tensor,
    cache_v: torch.Tensor,
    indices_k: torch.Tensor,
    indices_v: torch.Tensor,
    kv_heads: int,
    kv_batch_size: int,
    cache_len: int,
    head_size: int,
    *,
    is_ring_buffer: bool = False,
    write_single_token_in_place: bool = False,
    k_ts_idx: int = 2,
    v_ts_idx: int = 3,
    k_update_ts_idx: int | None = None,
    v_update_ts_idx: int | None = None,
    scale_k: float | None = None,
    scale_v: float | None = None,
    cache_k_scale: torch.Tensor | None = None,
    cache_v_scale: torch.Tensor | None = None,
    k_bits: int = 8,
    v_bits: int = 8,
    group_size: int = 0,
    extra_attrs: dict[str, Any] | None = None,
    kv_slice_expressed_dtype: torch.dtype = torch.float32,
):
  """Unified direct-emission `odml.cache_update` for float, static INT8/INT4, or dynamic KV."""
  if k_update_ts_idx is None:
    k_update_ts_idx = k_ts_idx
  if v_update_ts_idx is None:
    v_update_ts_idx = _default_v_update_ts_idx(v_ts_idx)
  attrs_json = json.dumps(extra_attrs, sort_keys=True) if extra_attrs else ""

  if cache_k_scale is not None or cache_v_scale is not None:
    if cache_k_scale is None or cache_v_scale is None:
      raise ValueError(
          "Both cache_k_scale and cache_v_scale must be provided together."
      )
    if (k_ts_idx, v_ts_idx, k_update_ts_idx, v_update_ts_idx) != (2, 3, 2, 2):
      raise ValueError(
          "Dynamic odml.cache_update currently only supports default layouts"
          " (k_ts_idx=2, v_ts_idx=3, k_update_ts_idx=2, v_update_ts_idx=2),"
          f" got {(k_ts_idx, v_ts_idx, k_update_ts_idx, v_update_ts_idx)}."
      )
    if k_bits not in (4, 8) or v_bits not in (4, 8):
      raise ValueError(
          f"Unsupported dynamic KV bits k_bits={k_bits}, v_bits={v_bits};"
          " expected 4 or 8."
      )
    if group_size < 0:
      raise ValueError(f"group_size must be >= 0, got {group_size}.")
    for name, proj in (("key_proj", key_proj), ("value_proj", value_proj)):
      d = int(proj.shape[-1])
      gs = d if group_size == 0 else group_size
      if d % gs != 0:
        raise ValueError(
            f"{name} head_dim={d} must be divisible by group_size={gs}."
        )
    if extra_attrs:
      scale_scheme = extra_attrs.get("scale_scheme")
      if scale_scheme is not None and scale_scheme not in (
          "symmetric",
          "symmetric_narrow",
      ):
        raise ValueError(
            f"Unsupported dynamic KV scale_scheme={scale_scheme!r};"
            " decomposition only implements narrow symmetric quantization"
            " ('symmetric' or 'symmetric_narrow')."
        )
      for rot_key in ("k_rotation", "v_rotation"):
        rot = extra_attrs.get(rot_key)
        if rot is not None and rot != "none":
          raise ValueError(
              f"Unsupported dynamic KV {rot_key}={rot!r}; rotation is not"
              " implemented in the decomposition yet."
          )
    return _direct_dynamic_cache_update_op(
        key_proj,
        value_proj,
        runtime_param_tensor,
        cache_k,
        cache_v,
        indices_k,
        indices_v,
        cache_k_scale,
        cache_v_scale,
        kv_heads,
        kv_batch_size,
        cache_len,
        head_size,
        is_ring_buffer,
        write_single_token_in_place,
        k_bits,
        v_bits,
        group_size,
        attrs_json,
    )

  if (scale_k is None) != (scale_v is None):
    raise ValueError("Both scale_k and scale_v must be provided together.")
  if scale_k is not None and scale_v is not None:
    scale_k = _validate_static_scale("scale_k", scale_k)
    scale_v = _validate_static_scale("scale_v", scale_v)
  key_is_int = not key_proj.is_floating_point()
  val_is_int = not value_proj.is_floating_point()
  if key_is_int or val_is_int:
    if not (key_is_int and val_is_int):
      raise ValueError(
          "odml.cache_update: key_proj and value_proj must both be integer or"
          f" both be float, got {key_proj.dtype} and {value_proj.dtype}."
      )
    if scale_k is None or scale_v is None:
      raise ValueError(
          "odml.cache_update: integer K/V slices need scale_k and scale_v."
      )
    for name, s, c in (
        ("key", key_proj, cache_k),
        ("value", value_proj, cache_v),
    ):
      if c.is_floating_point():
        raise ValueError(
            f"odml.cache_update: an integer {name} slice needs an integer"
            f" cache, got {c.dtype}."
        )
      if s.dtype != c.dtype:
        raise ValueError(
            f"odml.cache_update: the {name} slice ({s.dtype}) must be quantized"
            f" to the cache's dtype ({c.dtype})."
        )
  return _direct_cache_update_op(
      key_proj,
      value_proj,
      runtime_param_tensor,
      cache_k,
      cache_v,
      indices_k,
      indices_v,
      kv_heads,
      kv_batch_size,
      cache_len,
      head_size,
      is_ring_buffer,
      write_single_token_in_place,
      k_ts_idx,
      v_ts_idx,
      k_update_ts_idx,
      v_update_ts_idx,
      float(scale_k) if scale_k is not None else -1.0,
      float(scale_v) if scale_v is not None else -1.0,
      int(k_bits),
      int(v_bits),
      attrs_json,
      _torch_float_dtype_to_str(kv_slice_expressed_dtype),
  )
