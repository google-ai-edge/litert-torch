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
"""Layout of the quantized Gemma 4 token-input embedding tables.

With `gemma4_token_input`, every prefill and decode signature looks up the
token embedding and the per-layer embedding itself. After quantization this
pass rewrites the model file so that:

  * every signature's lookup of the same table reads one buffer and one set of
    quantization parameters, and
  * the per-layer embedding table is stored as two column halves that share
    the table's per-row scales, joined by a CONCATENATION, so that no single
    table needs a GPU allocation of more than half its size (the full table of
    Gemma 4 E4B is 1.41 GB in INT4).

Only stored INT4 tables with symmetric per-row quantization are touched; the
values each lookup returns are unchanged.
"""

import copy
import hashlib
import os

import numpy as np

from ai_edge_litert.tools import flatbuffer_utils
from ai_edge_litert import schema_py_generated as schema_fb

# Alignment of each buffer stored behind the flatbuffer.
_BUFFER_ALIGNMENT = 64


class _SharedQuantization:
  """Packs one `QuantizationParametersT` once per flatbuffer builder.

  Tensors that hold this object point at the same quantization table in the
  written model instead of carrying one copy each.
  """

  def __init__(self, params: schema_fb.QuantizationParametersT):
    self.params = params
    self._builder = None
    self._offset = None

  def Pack(self, builder):  # pylint: disable=invalid-name
    if builder is not self._builder:
      self._builder = builder
      self._offset = self.params.Pack(builder)
    return self._offset


def _builtin_code(model, op) -> int:
  code = model.operatorCodes[op.opcodeIndex]
  return max(code.builtinCode, code.deprecatedBuiltinCode)


def _as_bytes(data) -> memoryview:
  """Returns the bytes of a buffer read from a model file, without a copy."""
  if isinstance(data, np.ndarray):
    data = np.ascontiguousarray(data).view(np.uint8)
  return memoryview(data).cast('B')


def _name(name) -> bytes:
  return name.encode() if isinstance(name, str) else bytes(name)


def _quantization(tensor):
  q = tensor.quantization
  return q.params if isinstance(q, _SharedQuantization) else q


def _is_row_quantized_int4_table(model, subgraph, op, weight_index) -> bool:
  """True for a stored INT4 [rows, width] table with per-row scales."""
  tensor = subgraph.tensors[weight_index]
  if tensor.type != schema_fb.TensorType.INT4 or tensor.isVariable:
    return False
  if tensor.buffer == 0 or len(tensor.shape) != 2:
    return False
  rows, width = tensor.shape
  data = model.buffers[tensor.buffer].data
  if data is None or len(data) != rows * width // 2:
    return False
  q = _quantization(tensor)
  if (
      q is None
      or q.details is not None
      or q.quantizedDimension != 0
      or q.scale is None
      or len(q.scale) != rows
      or q.zeroPoint is None
      or len(q.zeroPoint) != rows
      or np.any(np.asarray(q.zeroPoint))
  ):
    return False
  if weight_index in subgraph.inputs or weight_index in subgraph.outputs:
    return False
  uses = sum(list(other.inputs).count(weight_index) for other in subgraph.operators)
  return uses == 1 and list(op.inputs).count(weight_index) == 1


def _table_lookups(model):
  """Returns (subgraph, op) for each EMBEDDING_LOOKUP of a stored INT4 table."""
  found = []
  for subgraph in model.subgraphs:
    for op in subgraph.operators:
      if (
          _builtin_code(model, op)
          != schema_fb.BuiltinOperator.EMBEDDING_LOOKUP
      ):
        continue
      if len(op.inputs) != 2 or len(op.outputs) != 1:
        continue
      if _is_row_quantized_int4_table(model, subgraph, op, op.inputs[1]):
        found.append((subgraph, op))
  return found


def _table_key(model, tensor, digests):
  """Content key of a table: shape, packed weights and affine parameters."""
  if tensor.buffer not in digests:
    digests[tensor.buffer] = hashlib.sha256(
        _as_bytes(model.buffers[tensor.buffer].data)
    ).hexdigest()
  q = _quantization(tensor)
  return (
      tuple(tensor.shape),
      digests[tensor.buffer],
      np.asarray(q.scale, dtype=np.float32).tobytes(),
      np.asarray(q.zeroPoint, dtype=np.int64).tobytes(),
  )


def _share_tables(model, lookups):
  """Points lookups of equal tables at one buffer and one quantization."""
  digests = {}
  groups = {}
  for subgraph, op in lookups:
    tensor = subgraph.tensors[op.inputs[1]]
    groups.setdefault(_table_key(model, tensor, digests), []).append(tensor)
  released = set()
  for tensors in groups.values():
    first = tensors[0]
    shared = (
        first.quantization
        if isinstance(first.quantization, _SharedQuantization)
        else _SharedQuantization(first.quantization)
    )
    for tensor in tensors:
      if tensor.buffer != first.buffer:
        released.add(tensor.buffer)
      tensor.buffer = first.buffer
      tensor.quantization = shared
  still_used = {
      t.buffer for subgraph in model.subgraphs for t in subgraph.tensors
  }
  still_used.update(m.buffer for m in model.metadata or [])
  for index in released - still_used:
    model.buffers[index] = schema_fb.BufferT()


def _concatenation_code(model) -> int:
  code = schema_fb.BuiltinOperator.CONCATENATION
  for i, entry in enumerate(model.operatorCodes):
    if (
        max(entry.builtinCode, entry.deprecatedBuiltinCode) == code
        and entry.version == 1
    ):
      return i
  model.operatorCodes.append(
      schema_fb.OperatorCodeT(
          builtinCode=code, deprecatedBuiltinCode=code, version=1
      )
  )
  return len(model.operatorCodes) - 1


def _half(tensor, suffix: bytes, width: int):
  part = copy.copy(tensor)
  part.name = _name(tensor.name) + suffix
  part.shape = [*tensor.shape[:-1], width]
  if tensor.shapeSignature is not None and len(tensor.shapeSignature):
    part.shapeSignature = [*tensor.shapeSignature[:-1], width]
  return part


def _split_table(model, lookups, width: int):
  """Stores the [rows, width] table as two column halves, one lookup each."""
  targets = [
      (subgraph, op)
      for subgraph, op in lookups
      if subgraph.tensors[op.inputs[1]].shape[1] == width
  ]
  if not targets:
    return
  if width % 4:
    raise ValueError(f'Per-layer table width {width} is not a multiple of 4.')
  half = width // 2
  if model.buffers[0].data is not None and len(model.buffers[0].data):
    raise ValueError('Buffer 0 of the model is not the empty buffer.')
  # After `_share_tables`, the halves of each distinct table are made once.
  halves = {}
  concat_code = _concatenation_code(model)
  for subgraph, op in targets:
    index, weight_index = op.inputs
    output_index = op.outputs[0]
    weight = subgraph.tensors[weight_index]
    output = subgraph.tensors[output_index]
    if (
        output.type != schema_fb.TensorType.FLOAT32
        or not output.shape
        or output.shape[-1] != width
    ):
      raise ValueError('Unexpected per-layer embedding lookup output.')
    if weight.buffer not in halves:
      rows = weight.shape[0]
      packed = np.frombuffer(
          _as_bytes(model.buffers[weight.buffer].data), dtype=np.uint8
      ).reshape(rows, width // 2)
      lower, upper = np.hsplit(packed, 2)
      model.buffers[weight.buffer] = schema_fb.BufferT(
          data=np.ascontiguousarray(lower).reshape(-1)
      )
      model.buffers.append(
          schema_fb.BufferT(data=np.ascontiguousarray(upper).reshape(-1))
      )
      halves[weight.buffer] = (weight.buffer, len(model.buffers) - 1)
    lower_buffer, upper_buffer = halves[weight.buffer]

    lower_table = _half(weight, b'/lo', half)
    lower_table.buffer = lower_buffer
    upper_table = _half(weight, b'/hi', half)
    upper_table.buffer = upper_buffer
    subgraph.tensors[weight_index] = lower_table
    subgraph.tensors.append(upper_table)
    upper_index = len(subgraph.tensors) - 1

    new_ops = []
    pieces = []
    for table_index, suffix in ((weight_index, b'/lo'), (upper_index, b'/hi')):
      piece = _half(output, suffix, half)
      piece.buffer = 0
      subgraph.tensors.append(piece)
      pieces.append(len(subgraph.tensors) - 1)
      lookup = copy.copy(op)
      lookup.inputs = [index, table_index]
      lookup.outputs = [pieces[-1]]
      new_ops.append(lookup)
    new_ops.append(
        schema_fb.OperatorT(
            opcodeIndex=concat_code,
            inputs=pieces,
            outputs=[output_index],
            builtinOptionsType=schema_fb.BuiltinOptions.ConcatenationOptions,
            builtinOptions=schema_fb.ConcatenationOptionsT(
                axis=len(output.shape) - 1
            ),
        )
    )
    position = subgraph.operators.index(op)
    subgraph.operators[position : position + 1] = new_ops


def _write_model(model, path: str):
  """Writes `model` with every buffer stored aligned behind the flatbuffer."""

  def round_up(n: int) -> int:
    return -(-n // _BUFFER_ALIGNMENT) * _BUFFER_ALIGNMENT

  blobs = []
  for buffer in model.buffers:
    if buffer.data is not None and len(buffer.data):
      blobs.append((buffer, _as_bytes(buffer.data)))
      buffer.data = None
      # Non-zero placeholders reserve the uint64 fields so the flatbuffer
      # size does not change once the real offsets are filled in.
      buffer.offset = 1 << 40
      buffer.size = len(blobs[-1][1])
  header_size = len(flatbuffer_utils.convert_object_to_bytearray(model))
  position = round_up(header_size)
  for buffer, blob in blobs:
    buffer.offset = position
    position = round_up(position + len(blob))
  header = flatbuffer_utils.convert_object_to_bytearray(model)
  if len(header) != header_size:
    raise RuntimeError('Flatbuffer size changed while placing buffers.')
  temporary = path + '.embedding_tables'
  with open(temporary, 'wb') as f:
    f.write(header)
    for buffer, blob in blobs:
      f.seek(buffer.offset)
      f.write(blob)
    f.truncate(position)
  os.replace(temporary, path)


def share_and_split_embedding_tables(
    model_path: str, per_layer_width: int
) -> None:
  """Rewrites the quantized prefill/decode model at `model_path` in place.

  Args:
    model_path: Path of the quantized .tflite file.
    per_layer_width: Width of the per-layer embedding table
      (`num_hidden_layers * hidden_size_per_layer_input`).
  """
  with open(model_path, 'rb') as f:
    raw = bytearray(f.read())
  model = flatbuffer_utils.read_model_from_bytearray(raw)
  del raw
  lookups = _table_lookups(model)
  if not lookups:
    return
  _share_tables(model, lookups)
  _split_table(model, lookups, per_layer_width)
  _write_model(model, model_path)
