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
"""Drops conversion-only logits from TFLite prefill signatures."""

from collections import defaultdict
import dataclasses
import hashlib
import io
import logging
import mmap
import os
import re
import shutil
import struct
import tempfile

from ai_edge_litert import schema_py_generated as schema
from ai_edge_litert.tools import flatbuffer_utils
from flatbuffers import flexbuffers
import numpy as np

# A complete tensor and a window beginning at zero are distinct. A second
# reader can still need the missing suffix of the latter.
_FULL = -1
_OP = schema.BuiltinOperator


# Only kernels with value semantics may disappear. A custom registration has
# no schema-level purity contract. Control-flow bodies need the same proof.
_PURE = {
    _OP.ADD,
    _OP.BATCH_MATMUL,
    _OP.CAST,
    _OP.CONCATENATION,
    _OP.CONV_2D,
    _OP.COS,
    _OP.DEPTHWISE_CONV_2D,
    _OP.DEQUANTIZE,
    _OP.DIV,
    _OP.FULLY_CONNECTED,
    _OP.GATHER,
    _OP.GELU,
    _OP.LOGISTIC,
    _OP.MEAN,
    _OP.MUL,
    _OP.NEG,
    _OP.NOT_EQUAL,
    _OP.QUANTIZE,
    _OP.RELU,
    _OP.RELU6,
    _OP.RESHAPE,
    _OP.RSQRT,
    _OP.SELECT_V2,
    _OP.SIN,
    _OP.SLICE,
    _OP.SOFTMAX,
    _OP.SQUARE,
    _OP.STRIDED_SLICE,
    _OP.SUB,
    _OP.SUM,
    _OP.TANH,
    _OP.TOPK_V2,
    _OP.TRANSPOSE,
}
# Acyclic branches and composites can inherit purity from all their bodies.
# Even an effect-free WHILE body can loop forever.
_CALLS = {_OP.STABLEHLO_COMPOSITE, _OP.IF, _OP.STABLEHLO_CASE}
_NAMES = {v: k for k, v in vars(_OP).items() if isinstance(v, int)}
_ELEMENTWISE = {
    _OP.ADD,
    _OP.SUB,
    _OP.MUL,
    _OP.DIV,
    _OP.RELU,
    _OP.RELU6,
    _OP.CAST,
    _OP.SQUARE,
    _OP.RSQRT,
    _OP.NEG,
    _OP.DEQUANTIZE,
    _OP.QUANTIZE,
    _OP.TANH,
}
# These names have native delegate lowerings as well as decompositions.
_NATIVE_DOTS = {
    b"odml.runtime_bmm",
    b"odml.scaled_dot_product_attention",
    b"odml.sdpa_transposed",
    b"odml.moe_experts",
}


class _KeepLogits(Exception):
  """A graph or window could not be certified."""


def _code(model, op):
  return flatbuffer_utils.get_builtin_code_from_operator_code(
      model.operatorCodes[op.opcodeIndex]
  )


def _pure_op(model, graph, op, ancestors, pure_custom_codes):
  code = _code(model, op)
  name = _NAMES.get(code, code)
  if code == _OP.CUSTOM:
    custom_code = model.operatorCodes[op.opcodeIndex].customCode
    name = f"CUSTOM {custom_code!r}"
    if custom_code not in pure_custom_codes:
      raise _KeepLogits(f"unproved effects in {name}")
    if (
        op.inputs is None
        or len(op.inputs) != 10
        or any(i < 0 for i in op.inputs)
        or op.outputs is None
        or len(op.outputs) != 1
        or op.outputs[0] < 0
        or (
            op.mutatingVariableInputs is not None
            and any(op.mutatingVariableInputs)
        )
    ):
      raise _KeepLogits(f"unsupported interface for {name}")
  elif code in _CALLS:
    targets = [i for _, _, ids, _ in _subgraph_refs([op]) for i in ids]
    if not targets:
      raise _KeepLogits(f"{name} has no inspectable body")
    for i in targets:
      if not 0 <= i < len(model.subgraphs) or i in ancestors:
        raise _KeepLogits(f"{name} has an unresolved call")
      body = model.subgraphs[i]
      for child in body.operators or ():
        _pure_op(model, body, child, ancestors | {i}, pure_custom_codes)
  elif code not in _PURE:
    raise _KeepLogits(f"unproved effects in {name}")
  for indices in (op.inputs, op.outputs, op.intermediates):
    for i in indices if indices is not None else ():
      if i >= 0:
        tensor = graph.tensors[i]
        if tensor.isVariable or tensor.type in (
            schema.TensorType.RESOURCE,
            schema.TensorType.VARIANT,
        ):
          raise _KeepLogits(f"{name} accesses variable or resource storage")


def _safe_window(weight, start, shape=None):
  if start == 0:
    return True
  if shape is None:
    shape = weight.shape
  if start is None or shape is None or len(shape) != 2:
    return False
  if weight.shapeSignature is not None and any(
      d <= 0 for d in weight.shapeSignature
  ):
    return False
  n, k = map(int, shape)
  if not 0 < start < n or k <= 0:
    return False

  # XNNPACK edecd8af, ynnpack/subgraph/dot.cc (define_pack_b). Integral
  # weights use the maximum eligible kernel width directly. On x86-64
  # and arm64 these widths divide 256, including 2048-bit streaming SME.
  # With start >= 256 the clamp to align_up(n, tile_n) cannot reduce it.
  if weight.type in (
      schema.TensorType.INT2,
      schema.TensorType.INT4,
      schema.TensorType.INT8,
  ):
    return start % 256 == 0

  # Floating dots may group several kernel blocks to fit the cache. Even
  # on consistent-arithmetic builds, account for every eligible width,
  # cache budget up to 128 KiB, and a possible rounding of N to a tile.
  size = {schema.TensorType.FLOAT32: 4, schema.TensorType.FLOAT16: 2}.get(
      weight.type
  )
  if size is None or start % 256:
    return False
  for width in (16, 32, 64, 128, 256):
    groups = max(1, (128 * 1024) // (k * size * width))
    for count in range(1, groups + 1):
      block = width * count
      if block > start or start % block:
        return False
  return True


@dataclasses.dataclass(frozen=True)
class _RowWindow:
  """Channel start in a subset of the outer rows."""

  start: int


def _start(read):
  return read.start if isinstance(read, _RowWindow) else read


def _shape(tensor):
  """Static dimensions usable for a window proof."""
  if tensor.shape is None or any(d <= 0 for d in tensor.shape):
    return None
  dims = tuple(map(int, tensor.shape))
  if tensor.shapeSignature is not None and tuple(tensor.shapeSignature) != dims:
    return None
  return dims


def _row_axis(graph, op, code):
  """Whether indexing or concatenating rows keeps the channel coordinate."""
  options = op.builtinOptions
  if (
      options is None
      or len(op.outputs) != 1
      or not len(op.inputs)
      or min(op.inputs) < 0
  ):
    return False
  dims = [_shape(graph.tensors[i]) for i in op.inputs]
  result = _shape(graph.tensors[op.outputs[0]])
  if None in dims or result is None:
    return False
  data = dims[0]
  axis = getattr(options, "axis", len(data))  # pyrefly: ignore[bad-argument-type]
  if axis < 0:
    axis += len(data)  # pyrefly: ignore[bad-argument-type]
  if not 0 <= axis < len(data) - 1:  # pyrefly: ignore[bad-argument-type]
    return False
  if code == _OP.GATHER:
    return (
        isinstance(options, schema.GatherOptionsT)
        and len(dims) == 2
        and graph.tensors[op.inputs[1]].type
        in (schema.TensorType.INT32, schema.TensorType.INT64)
        and options.batchDims == 0
        and result == data[:axis] + dims[1] + data[axis + 1 :]  # pyrefly: ignore[unsupported-operation]
    )
  return (
      isinstance(options, schema.ConcatenationOptionsT)
      and options.fusedActivationFunction == schema.ActivationFunctionType.NONE
      and all(
          len(d) == len(data)  # pyrefly: ignore[bad-argument-type]
          and d[:axis] + d[axis + 1 :] == data[:axis] + data[axis + 1 :]  # pyrefly: ignore[unsupported-operation]
          for d in dims
      )
      and result
      == data[:axis] + (sum(d[axis] for d in dims),) + data[axis + 1 :]  # pyrefly: ignore[unsupported-operation]
  )


def _attributes(options):
  if (
      options.version != 0
      or options.compositeAttributesFormat
      != schema.CustomOptionsFormat.FLEXBUFFERS
  ):
    return {}
  try:
    attrs = flexbuffers.Loads(bytes(options.compositeAttributes))
    return attrs if isinstance(attrs, dict) else {}
  except (IndexError, TypeError, ValueError, RuntimeError, struct.error):
    return {}


def _full_position_in_body(model, op, reads):
  target = op.builtinOptions2.decompositionSubgraphIndex
  if not 0 <= target < len(model.subgraphs):
    return False
  body = model.subgraphs[target]
  if (
      body.inputs is None
      or len(body.inputs) != 4
      or body.outputs is None
      or len(body.outputs) != 3
  ):
    return False
  full = {
      inner
      for outer, inner in zip(op.outputs[:2], body.outputs[:2])
      if _FULL in reads[outer]
  }
  for child in reversed(body.operators or ()):
    if (
        child.outputs is None
        or len(child.outputs) != 1
        or child.outputs[0] not in full
    ):
      continue
    code = _code(model, child)
    # A whole result uses every data element, including broadcast operands.
    if code in _ELEMENTWISE or code in (_OP.COS, _OP.SIN, _OP.CONCATENATION):
      full.update(child.inputs)
    elif code in (_OP.RESHAPE, _OP.TRANSPOSE):
      full.add(child.inputs[0])
  return body.inputs[1] in full


def _reads_all_positions(model, graph, op, reads):
  """Full rotated Q or K spans the position vector in both lowerings."""
  if (
      len(op.inputs) != 4
      or min(op.inputs) < 0
      or not any(_FULL in reads[i] for i in op.outputs[:2])
  ):
    return False
  packed, position, qw, kw = (_shape(graph.tensors[i]) for i in op.inputs)
  q, k, v = (_shape(graph.tensors[i]) for i in op.outputs)
  if (
      not packed
      or len(packed) != 3
      or not q
      or len(q) != 4
      or not k
      or len(k) != 4
  ):
    return False
  b, t, width = packed
  h, d = q[1], q[3]
  kv = k[1]
  if not (
      position in ((t,), (1, t))
      and q == (b, h, t, d)
      and k == v == (b, kv, t, d)
      and width == (h + 2 * kv) * d
      and qw == kw == (d,)
      and d % 2 == 0
  ):
    return False
  attrs = _attributes(op.builtinOptions2)
  return (
      attrs.get("num_heads") == h
      and attrs.get("num_kv_heads") == kv
      and attrs.get("head_dim") == d
      and attrs.get("proportion") == 1.0
      and _full_position_in_body(model, op, reads)
  )


def _short_conv_window(graph, op, reads):
  if (
      op.inputs is None
      or len(op.inputs) not in (3, 4, 5)
      or min(op.inputs[:3]) < 0
  ):
    return None
  packed, history, kernel = (_shape(graph.tensors[i]) for i in op.inputs[:3])
  y, state = (_shape(graph.tensors[i]) for i in op.outputs)
  if op.builtinOptions2.version != 0:
    return None
  if not y or len(y) != 3 or not state or len(state) != 3:
    return None
  b, t, h = y
  if (
      packed != (b, t, 3 * h)
      or state != history
      or state[0] != b
      or state[-1] != h
      or kernel != (1, state[1] + 1, h)
  ):
    return None
  options = op.builtinOptions2
  if options.compositeAttributes is not None:
    attrs = _attributes(options)
    if (
        attrs.get("conv_L_cache") != kernel[1]
        or attrs.get("is_gated", True) is not True
    ):
      return None
  if not any(reads[i] for i in op.outputs):
    return None
  # y = c * depthwise_conv(b * x). The rolling state takes rows of b*x.
  # Without a runtime token count the state ends at the last input row.
  # A sufficiently long history therefore includes every projected token.
  state_covers_tokens = len(op.inputs) == 3 and state[1] >= t
  starts = set()
  for output, gates in zip(op.outputs, ((0, h, 2 * h), (0, 2 * h))):
    for read in reads[output]:
      if read == _FULL:
        read = 0
      if read is None or not 0 <= _start(read) < h:
        return None
      for gate in gates:
        start = gate + _start(read)
        if isinstance(read, _RowWindow) or (
            output == op.outputs[1] and not state_covers_tokens
        ):
          starts.add(_RowWindow(start))
        else:
          starts.add(start)  # pyrefly: ignore[bad-argument-type]
  return starts


def _index_vector(model, graph, index, rank, contents):
  tensor = graph.tensors[index]
  if (
      tensor.type != schema.TensorType.INT32
      or _shape(tensor) != (rank,)
      or tensor.isVariable
      or (graph.inputs is not None and index in graph.inputs)
  ):
    return None
  buf = model.buffers[tensor.buffer]
  data = buf.data
  if (
      data is None
      and contents is not None
      and buf.offset > 1
      and buf.size >= 4 * rank
      and buf.offset + buf.size <= len(contents)
  ):
    data = contents[buf.offset : buf.offset + 4 * rank]
  if data is None or len(data) < 4 * rank:
    return None
  if any(p.outputs is not None and index in p.outputs for p in graph.operators):
    return None
  return tuple(map(int, np.frombuffer(data, dtype="<i4", count=rank)))


def _slice_window(model, graph, op, channels, contents):
  if len(op.inputs) != 3 or min(op.inputs) < 0 or not channels:
    return None
  source = _shape(graph.tensors[op.inputs[0]])
  result = _shape(graph.tensors[op.outputs[0]])
  if not source or not result or source[:-1] != result[:-1]:
    return None
  begin, size = (
      _index_vector(model, graph, i, len(source), contents)
      for i in op.inputs[1:]
  )
  if begin is None or size is None or any(begin[:-1]):
    return None
  offset = begin[-1]
  if not 0 <= offset <= source[-1] - result[-1] or result != tuple(
      d - b if n == -1 else n for d, b, n in zip(source, begin, size)
  ):
    return None
  if _FULL in channels:
    return {offset}
  if any(s is None or not 0 <= _start(s) < result[-1] for s in channels):
    return None
  return {
      _RowWindow(offset + s.start) if isinstance(s, _RowWindow) else offset + s
      for s in channels
  }


def _input_windows(model, graph, op, code, reads, contents):
  """Possible channel starts for each operand when evaluating live results."""
  complete = (
      op.outputs is not None
      and len(op.outputs) > 0
      and all(_FULL in reads[i] for i in op.outputs)
  )
  windows = [None] * len(op.inputs)
  if code == _OP.SLICE:
    windows[0] = _slice_window(model, graph, op, reads[op.outputs[0]], contents)  # pyrefly: ignore[unsupported-operation]
  elif code == _OP.GATHER and complete and _row_axis(graph, op, code):
    # Runtime indices can select any rows. Each selected row begins at
    # channel zero, but this is not a complete read of the data tensor.
    windows = [{_RowWindow(0)}, {_FULL}]
  elif (
      code == _OP.CONCATENATION
      and not complete
      and reads[op.outputs[0]]
      and _row_axis(graph, op, code)
  ):
    windows = [reads[op.outputs[0]]] * len(op.inputs)
  elif code == _OP.STABLEHLO_COMPOSITE:
    name = op.builtinOptions2.name
    if name == b"odml.qkv_norm_rope" and len(op.outputs) == 3:
      start = 0
      starts = set()
      for i in op.outputs:
        shape = graph.tensors[i].shape
        if shape is None or len(shape) != 4 or min(shape) <= 0:
          break
        if reads[i]:
          starts.add(start if _FULL in reads[i] else None)
        start += int(shape[1]) * int(shape[3])
      else:
        packed = graph.tensors[op.inputs[0]].shape
        if packed is not None and len(packed) and packed[-1] == start:
          windows[0] = {_FULL} if complete else starts  # pyrefly: ignore[unsupported-operation]
      if _reads_all_positions(model, graph, op, reads):
        windows[1] = {_FULL}  # pyrefly: ignore[unsupported-operation]
    elif complete and name in (
        b"odml.cache_update",
        b"odml.rms_norm",
        b"odml.rope",
    ):
      windows = [{_FULL}] * len(op.inputs)
  elif (
      code == _OP.FULLY_CONNECTED
      and all(read is not None for read in reads[op.outputs[0]])
      and reads[op.outputs[0]]
  ):
    # Channel-only crops preserve every input row and reduction index.
    if complete or any(
        not isinstance(s, _RowWindow) for s in reads[op.outputs[0]]
    ):
      windows[0] = {_FULL}  # pyrefly: ignore[unsupported-operation]
    else:
      activation, weight = (_shape(graph.tensors[i]) for i in op.inputs[:2])
      if (
          activation
          and weight
          and len(weight) == 2
          and activation[-1] == weight[1]
      ):
        # A subset of rows can reach the dot. Each reads the entire K axis.
        windows[0] = {_RowWindow(0)}  # pyrefly: ignore[unsupported-operation]
  elif code in _ELEMENTWISE:
    output = graph.tensors[op.outputs[0]]
    for pos, index in enumerate(op.inputs):
      operand = graph.tensors[index]
      if complete:
        windows[pos] = {_FULL}  # pyrefly: ignore[unsupported-operation]
      elif (
          operand.shape is not None
          and len(operand.shape)
          and np.array_equal(operand.shape, output.shape)
          and all(d > 0 for d in operand.shape)
          and all(
              t.shapeSignature is None or all(d > 0 for d in t.shapeSignature)
              for t in (operand, output)
          )
      ):
        windows[pos] = reads[op.outputs[0]]
      elif (
          (dims := _shape(operand))
          and (result := _shape(output))
          and dims == result[:-1] + (1,)
          and reads[op.outputs[0]]
          and all(isinstance(s, _RowWindow) for s in reads[op.outputs[0]])
      ):
        # Broadcast across channels preserves the selected outer rows.
        windows[pos] = {_RowWindow(0)}  # pyrefly: ignore[unsupported-operation]
  elif complete and code in (
      _OP.RESHAPE,
      _OP.TRANSPOSE,
      _OP.MEAN,
      _OP.SUM,
      _OP.CONCATENATION,
  ):
    windows = [{_FULL}] * len(op.inputs)
  return windows


def _check_dot(graph, op, code, reads, index):
  weight = graph.tensors[op.inputs[1]]
  shape = weight.shape
  if code == _OP.BATCH_MATMUL and shape is not None:
    shape = shape[-2:]
    if not op.builtinOptions.adjY:
      shape = shape[::-1]
  if code in (_OP.CONV_2D, _OP.DEPTHWISE_CONV_2D):
    # DefineConv packs [KH, KW, CI, CO] for a single group. With several
    # groups the packed N coordinate is local to each group.
    activation = graph.tensors[op.inputs[0]]
    if (
        shape is None
        or len(shape) != 4
        or min(shape) <= 0
        or activation.shape is None
        or len(activation.shape) != 4
        or activation.shapeSignature is not None
        and any(d <= 0 for d in activation.shapeSignature)
    ):
      raise _KeepLogits(
          f"{_NAMES[code]} {index} has an unknown convolution shape"
      )
    n, kh, kw, ci = map(int, shape)
    if code == _OP.DEPTHWISE_CONV_2D:
      n, ci = ci, 1
    if ci != activation.shape[-1]:
      raise _KeepLogits(f"{_NAMES[code]} {index} has group-local dot windows")
    shape = (n, kh * kw * ci)
  for start in sorted(
      {_start(s) for s in reads[op.outputs[0]]} or {None},
      key=lambda x: -1 if x is None else x,
  ):
    if not _safe_window(weight, start, shape):
      dtype = next(
          (k for k, v in vars(schema.TensorType).items() if v == weight.type),
          weight.type,
      )
      raise _KeepLogits(
          f"{_NAMES[code]} {index} ({weight.name}), {dtype}, "
          f"window start {start if start is not None else 'unknown'}"
      )


def _walk_decomposition(
    model, op, reads, lost, contents, ancestors, codes, certify_inputs
):
  """Checks the body and returns the reads of each formal input."""
  opts = op.builtinOptions2
  target = opts.decompositionSubgraphIndex
  if not 0 <= target < len(model.subgraphs) or target in ancestors:
    raise _KeepLogits(f"{opts.name} has an unresolved call")
  body = model.subgraphs[target]
  inputs = body.inputs if body.inputs is not None else ()
  if (
      len(inputs) != (len(op.inputs) if op.inputs is not None else 0)
      or body.outputs is None
      or len(body.outputs) != len(op.outputs)
  ):
    raise _KeepLogits(f"{opts.name} has an unresolved interface")
  inner_reads = defaultdict(set)
  inner_lost = set()
  for outer, inner in zip(op.outputs, body.outputs):
    if reads[outer]:
      inner_reads[inner].update(reads[outer])
    if outer in lost or not reads[outer]:
      inner_lost.add(inner)
  _walk(
      model,
      target,
      inner_reads,
      inner_lost,
      contents,
      ancestors | {target},
      codes,
      certify_inputs=certify_inputs,
  )
  return [inner_reads[i] for i in inputs]


def _walk(
    model,
    graph_index,
    reads,
    lost,
    contents,
    ancestors,
    pure_custom_codes,
    *,
    certify_inputs=False,
):
  """Trace the new reads backward, including calls the delegate can inline."""
  graph = model.subgraphs[graph_index]
  live = set(reads) | set(graph.inputs if graph.inputs is not None else ())
  tail = set(lost)
  keep = []
  for index in reversed(range(len(graph.operators or []))):
    op = graph.operators[index]
    results = set(op.outputs) if op.outputs is not None else set()
    operands = set(op.inputs) if op.inputs is not None else set()
    scratch = set(op.intermediates) if op.intermediates is not None else set()
    # -1 denotes an omitted operand, never a dependency between two ops.
    operands.discard(-1)
    results.discard(-1)
    code = _code(model, op)
    if results & tail and not results & live:
      _pure_op(model, graph, op, ancestors, pure_custom_codes)
      tail.update(operands, results, scratch)
      lost.update(operands)
      continue

    keep.append(op)
    live.update(operands, results, scratch)
    affected = any(i in lost and _FULL not in reads[i] for i in results)
    if affected:
      if any(None in reads[i] and _FULL not in reads[i] for i in results):
        raise _KeepLogits(
            f"{_NAMES.get(code, code)} {index} has an unknown window"
        )
      if code in (
          _OP.FULLY_CONNECTED,
          _OP.BATCH_MATMUL,
          _OP.CONV_2D,
          _OP.DEPTHWISE_CONV_2D,
      ):
        _check_dot(graph, op, code, reads, index)
      elif code not in _ELEMENTWISE and code not in (
          _OP.STABLEHLO_COMPOSITE,
          _OP.SLICE,
          _OP.CONCATENATION,
      ):
        raise _KeepLogits(
            f"{_NAMES.get(code, code)} {index} has an uncertified window"
        )

    windows = (
        _input_windows(model, graph, op, code, reads, contents)
        if op.inputs is not None
        else []
    )
    if code == _OP.STABLEHLO_COMPOSITE:
      name = op.builtinOptions2.name
      if affected and name in _NATIVE_DOTS:
        raise _KeepLogits(f"{name} has an uncertified native dot window")
      packed_window = None
      if name == b"odml.short_conv_step" and len(op.outputs) == 2:  # pyrefly: ignore[bad-argument-type]
        packed_window = _short_conv_window(graph, op, reads)
      if affected or certify_inputs or packed_window is not None:
        body_windows = _walk_decomposition(
            model,
            op,
            reads,
            lost,
            contents,
            ancestors,
            pure_custom_codes,
            certify_inputs=certify_inputs or packed_window is not None,
        )
        if packed_window is not None and packed_window == body_windows[0]:
          windows[0] = packed_window
        # Either lowering may execute. In a nested call even a whole native
        # read needs confirmation from the fallback, for every operand.
        if certify_inputs:
          windows = [
              native if native == fallback else None
              for native, fallback in zip(windows, body_windows)
          ]

    if certify_inputs and any(
        None in reads[i] or (_FULL in reads[i] and len(reads[i]) > 1)
        for i in results
    ):
      # A separate whole reader must not hide an unknown or partial read
      # on the path back to the input whose window we are certifying.
      windows = [None] * len(windows)
    if op.inputs is None:
      continue
    if (
        affected
        and code in (_OP.SLICE, _OP.CONCATENATION)
        and windows[0] is None
    ):
      # Concat maps the same channel coordinate in each input. For SLICE
      # only the data operand needs this mapping.
      raise _KeepLogits(f"{_NAMES[code]} {index} has an uncertified window")
    for tensor, window in zip(op.inputs, windows):
      if tensor < 0:
        continue
      reads[tensor].update(window if window is not None else {None})
      if affected:
        lost.add(tensor)

  return keep[::-1], tail, live


def _subgraph_refs(operators):
  for op in operators or ():
    for options in (op.builtinOptions, op.builtinOptions2):
      if options is None:
        continue
      for field, value in vars(options).items():
        if field.endswith("SubgraphIndex") or field == "subgraph":
          yield options, field, [value], False
        elif (
            field in ("branchSubgraphIndices", "calledComputations")
            and value is not None
        ):
          yield options, field, value, True


def _reachable(model, roots, planned_ops):
  reached = set(roots)
  pending = list(reached)
  referenced = set()
  while pending:
    i = pending.pop()
    ops = planned_ops.get(i, model.subgraphs[i].operators)
    for _, _, ids, _ in _subgraph_refs(ops):
      for target in ids:
        if target >= 0:
          referenced.add(target)
          if target not in reached:
            reached.add(target)
            pending.append(target)
  return reached, referenced


def _remove_orphans(model, roots):
  if len(roots) == len(model.subgraphs):
    return
  indices = {old: new for new, old in enumerate(sorted(roots))}
  indices[-1] = -1
  model.subgraphs = [model.subgraphs[i] for i in sorted(roots)]
  for signature in model.signatureDefs:
    signature.subgraphIndex = indices[signature.subgraphIndex]
  for graph in model.subgraphs:
    for options, field, ids, vector in _subgraph_refs(graph.operators):
      setattr(
          options,
          field,
          [indices[i] for i in ids] if vector else indices[ids[0]],
      )


def _remove_logits(
    model, contents=None, *, pure_custom_codes: frozenset[str] = frozenset()
):
  if isinstance(pure_custom_codes, str):
    raise TypeError("pure_custom_codes must be a collection of names")
  encoded_codes = frozenset(name.encode("utf-8") for name in pure_custom_codes)
  plans = []
  planned_ops = {}
  signature_graphs = [sig.subgraphIndex for sig in model.signatureDefs or ()]
  for signature in model.signatureDefs or ():
    if not re.fullmatch(
        rb"prefill(?:_[1-9][0-9]*)?(?:_cache_[1-9][0-9]*)?",
        signature.signatureKey or b"",
    ):
      continue
    logits = {
        t.tensorIndex for t in signature.outputs or () if t.name == b"logits"
    }
    if not logits:
      continue
    index = signature.subgraphIndex
    if signature_graphs.count(index) != 1:
      logging.info(
          "Keeping prefill logits: shared signature subgraph %d", index
      )
      return False
    graph = model.subgraphs[index]
    outputs = [t for t in signature.outputs if t.name != b"logits"]
    retained = {t.tensorIndex for t in outputs}
    lost = logits - retained
    graph_outputs = [i for i in graph.outputs if i not in lost]
    reads = defaultdict(set)
    for i in graph_outputs:
      reads[i].add(_FULL)
    try:
      ops, tail, live = _walk(
          model, index, reads, lost, contents, {index}, encoded_codes
      )
    except _KeepLogits as reason:
      logging.info(
          "Keeping prefill logits: %s %s",
          signature.signatureKey.decode(),
          str(reason),
      )
      return False
    planned_ops[index] = ops
    plans.append((graph, signature, outputs, graph_outputs, ops, tail, live))
  if not plans:
    return False
  # Only calls removed by these plans may orphan a subgraph. Preserve the
  # default entry point and every graph outside the original signature closure.
  original, _ = _reachable(model, signature_graphs, {})
  roots = {0, *signature_graphs} | (set(range(len(model.subgraphs))) - original)
  reachable, called = _reachable(model, roots, planned_ops)
  if called.intersection(planned_ops):
    logging.info(
        "Keeping prefill logits: retained caller of a prefill signature"
    )
    return False
  # A custom kernel can use tensor or subgraph numbers even with empty options.
  # Preserve both the numbers and the computations they identify.
  for i in reachable:
    for op in planned_ops.get(i, model.subgraphs[i].operators) or ():
      if (
          _code(model, op) == _OP.CUSTOM
          and model.operatorCodes[op.opcodeIndex].customCode
          not in encoded_codes
      ):
        logging.info("Keeping prefill logits: retained uncertified custom op")
        return False
  for graph, signature, outputs, graph_outputs, operators, tail, live in plans:
    signature.outputs, graph.outputs, graph.operators = (
        outputs,
        graph_outputs,
        operators,
    )
    _compact_tensors(graph, signature, tail, live)
  _remove_orphans(model, reachable)
  return True


def _compact_tensors(graph, signature, tail, live):
  """Remaps references after removing the tensors used only by the tail."""
  # Block quantization stores scale and zero-point tensor indices out of band.
  quant_details = []
  for i, tensor in enumerate(graph.tensors):
    details = tensor.quantization.details if tensor.quantization else None
    if isinstance(
        details, (schema.BlockwiseQuantizationT, schema.MultiAxisQuantizationT)
    ):
      if i in tail and i not in live:
        tail.update((details.scales, details.zeroPoints))
      else:
        quant_details.append(details)
        live.update((details.scales, details.zeroPoints))

  keep = [i for i in range(len(graph.tensors)) if i in live or i not in tail]
  indices = {old: new for new, old in enumerate(keep)}
  indices[-1] = -1  # Omitted optional operand.

  def remap(vector):
    return [indices[i] for i in vector] if vector is not None else None

  graph.tensors = [graph.tensors[i] for i in keep]
  graph.inputs = remap(graph.inputs)
  graph.outputs = remap(graph.outputs)
  for tensor_map in (signature.inputs or []) + signature.outputs:
    tensor_map.tensorIndex = indices[tensor_map.tensorIndex]
  for op in graph.operators or ():
    op.inputs = remap(op.inputs)
    op.outputs = remap(op.outputs)
    op.intermediates = remap(op.intermediates)
  for details in quant_details:
    details.scales = indices[details.scales]
    details.zeroPoints = indices[details.zeroPoints]


def _graph_header(contents, pure_custom_codes):
  """Return new header and the old/new start of the opaque tail."""
  model = flatbuffer_utils.convert_bytearray_to_object(contents)

  def offsets():
    for buf in model.buffers:  # pyrefly: ignore[not-iterable]
      if buf.offset > 1:
        yield buf, "offset"
    for graph in model.subgraphs:  # pyrefly: ignore[not-iterable]
      for op in graph.operators or ():
        if op.largeCustomOptionsOffset > 1:
          yield op, "largeCustomOptionsOffset"

  start = min((getattr(obj, attr) for obj, attr in offsets()), default=None)
  if not _remove_logits(model, contents, pure_custom_codes=pure_custom_codes):
    return None

  appended = start is not None
  if not appended:
    # A non-size-prefixed FlatBuffer has no end marker. These table and
    # vector addresses give a lower bound on its extent for any build order.
    # Keep everything beyond it, including arbitrary non-ZIP attachments.
    root = schema.Model.GetRootAs(contents)
    start = root._tab.Pos + 4
    for i in range(root.OperatorCodesLength()):
      start = max(start, root.OperatorCodes(i)._tab.Pos + 4)  # pyrefly: ignore[missing-attribute]
    for i in range(root.BuffersLength()):
      buf = root.Buffers(i)
      start = max(start, buf._tab.Pos + 4)  # pyrefly: ignore[missing-attribute]
      field = buf._tab.Offset(4)  # pyrefly: ignore[missing-attribute]  # Buffer.data
      if field:
        start = max(start, buf._tab.Vector(field) + buf.DataLength())  # pyrefly: ignore[missing-attribute]
  if start > len(contents):
    raise ValueError("payload lies outside the model")

  header = flatbuffer_utils.convert_object_to_bytearray(model)  # pyrefly: ignore[bad-argument-type]
  dest = start
  if len(header) > start:
    # Keep every appended buffer and large custom option equally aligned.
    alignment = 64 * 1024 if appended else 1
    shift = ((len(header) - start + alignment - 1) // alignment) * alignment
    for obj, field in offsets():
      setattr(obj, field, getattr(obj, field) + shift)
    dest += shift
    header = flatbuffer_utils.convert_object_to_bytearray(model)  # pyrefly: ignore[bad-argument-type]
    if len(header) > dest:
      raise ValueError("relocated header overlaps payload")
  return header, start, dest


def _bundle_section(path):
  from litert_lm_builder import litertlm_header_schema_py_generated as bundle
  from litert_lm_builder import litertlm_peek  # pylint: disable=g-import-not-at-top

  meta = litertlm_peek.read_litertlm_header(path, io.StringIO())
  sections = meta.SectionMetadata()
  matches = [
      section
      for i in range(sections.ObjectsLength())  # pyrefly: ignore[missing-attribute]
      if (section := sections.Objects(i)).DataType()  # pyrefly: ignore[missing-attribute]
      == bundle.AnySectionDataType.TFLiteModel
      and litertlm_peek.get_model_type(section) == "tf_lite_prefill_decode"
  ]
  if len(matches) != 1:
    raise _KeepLogits("no unique prefill/decode section")
  section = matches[0]
  metadata = meta._tab.Bytes
  for i in range(section.ItemsLength()):
    item = section.Items(i)
    if item.Key() == b"sha256":
      digest = litertlm_peek.kvp_to_dict(item)["value"].encode("ascii")
      if len(digest) == 64 and metadata.count(digest) == 1:
        from litert_lm_builder import litertlm_core

        return (
            section.BeginOffset(),
            section.EndOffset(),
            digest,
            litertlm_core.HEADER_BEGIN_BYTE_OFFSET + metadata.index(digest),
        )
  raise _KeepLogits("no unique section digest")


def _prepare_output(path, source, contents, pure_custom_codes):
  size = len(contents)
  begin, end = 0, size
  digest = None
  if contents[:8] == b"LITERTLM":
    begin, end, digest, digest_offset = _bundle_section(path)
    if not 0 <= begin < end <= size:
      raise ValueError("invalid model section bounds")
  with memoryview(contents)[begin:end] as section:
    result = _graph_header(section, pure_custom_codes)
    if result is None:
      return None
    header, start, dest = result
    if digest is not None:
      if dest != start:
        raise _KeepLogits("rewritten header would grow the bundle section")
      if hashlib.sha256(section).hexdigest().encode("ascii") != digest:
        raise ValueError("incorrect prefill/decode section digest")
  directory = os.path.dirname(os.path.abspath(path))
  if shutil.disk_usage(directory).free < size + dest - start:
    raise OSError("insufficient free space for prefill logits rewrite")

  output = tempfile.NamedTemporaryFile(dir=directory, delete=False)
  tmp = output.name
  try:
    with output:
      if begin:
        with memoryview(contents)[:begin] as prefix:
          output.write(prefix)
      output.write(header)
      output.seek(begin + dest)
      source.seek(begin + start)
      shutil.copyfileobj(source, output, length=1024 * 1024)
      output.truncate(size + dest - start)
      if digest is not None:
        # Keep section and tensor offsets fixed. Include zero padding in the
        # digest of the exact bytes the bundle reader will see.
        updated = hashlib.sha256(header)
        padding = start - len(header)
        zeros = bytes(65536)
        while padding:
          count = min(padding, len(zeros))
          updated.update(zeros[:count])
          padding -= count
        with memoryview(contents)[begin + start : end] as tail:
          updated.update(tail)
        output.seek(digest_offset)  # pyrefly: ignore[unbound-name]
        output.write(updated.hexdigest().encode("ascii"))
      output.flush()
      os.fsync(output.fileno())
    shutil.copymode(path, tmp)
    return tmp
  except BaseException:
    os.unlink(tmp)
    raise


def remove_from_model(
    path: str, *, pure_custom_codes: frozenset[str] = frozenset()
) -> None:
  """Atomically drops conversion-only prefill logits from a model or bundle.

  Args:
    path: Path to the finished TFLite model or LiteRT-LM bundle.
    pure_custom_codes: Exact names of custom ops certified by the caller to
      have no side effects, always terminate, read no tensor other than their
      declared inputs, and be independent of tensor and subgraph numbering,
      including in their options.
      Defaults to empty. Only ten-input, one-output ops qualify for removal.
      On TensorRT-RTX, removing `moe` moves the first load of the last layer's
      weights from prefill attach to decode attach during engine creation.
      Automatic placement can then choose differently between host and device.
  """
  tmp = None
  error = None
  try:
    try:
      with open(path, "rb") as source:
        with mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ) as contents:
          # An exception frame may still own NumPy views into the mapping.
          # Release it before closing the mapping and reporting the error.
          try:
            tmp = _prepare_output(path, source, contents, pure_custom_codes)
          except _KeepLogits as reason:
            logging.info("Keeping prefill logits: %s", str(reason))
          except Exception as exc:  # pylint: disable=broad-exception-caught
            error = str(exc)
      if error is not None:
        raise ValueError(error)
      if tmp is not None:
        os.replace(tmp, path)
        tmp = None
    finally:
      if tmp is not None:
        os.unlink(tmp)
  except Exception as exc:  # pylint: disable=broad-exception-caught
    logging.warning("Skipping prefill logits rewrite: %s", str(exc))
