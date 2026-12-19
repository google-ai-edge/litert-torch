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
"""Regression cases at the FlatBuffer and file boundaries."""

from collections import defaultdict
import copy
import hashlib
import io
import os
from pathlib import Path
from unittest import mock
import zipfile

from absl.testing import parameterized
from ai_edge_litert import schema_py_generated as schema
from ai_edge_litert.tools import flatbuffer_utils
from flatbuffers import flexbuffers
import litert_lm_builder as litertlm_builder
from litert_lm_builder import litertlm_peek
from litert_torch.generative.export_hf import export
from litert_torch.generative.export_hf.core import export_lib
from litert_torch.generative.export_hf.core import prefill_logits
import numpy as np

Op = schema.BuiltinOperator
Type = schema.TensorType


def _operator(code, inputs, outputs, **options):
  return schema.OperatorT(
      opcodeIndex=code, inputs=inputs, outputs=outputs, **options
  )


def _map(name, index):
  return schema.TensorMapT(name=name, tensorIndex=index)


def _model(code=Op.FULLY_CONNECTED, start=1, dtype=Type.FLOAT32, cast=False):
  # Synthetic planner fixture. Constant weights need only shape and dtype.
  n, k = 6144, 2560
  tensors = [
      schema.TensorT(shape=shape, type=ty, buffer=buf)
      for shape, ty, buf in (
          ([4, k], Type.FLOAT32, 0),
          ([n, k], dtype, 1),
          ([4, n], Type.FLOAT32, 0),
          ([2], Type.INT32, 2),
          ([2], Type.INT32, 3),
          ([4, n - start], Type.FLOAT32, 0),
          ([4, n], Type.FLOAT32, 0),
      )
  ]
  dot = _operator(code, [0, 1], [2])
  if code == Op.BATCH_MATMUL:
    dot.builtinOptionsType = schema.BuiltinOptions.BatchMatMulOptions
    dot.builtinOptions = schema.BatchMatMulOptionsT(adjY=True)
  ops = [dot]
  if cast:
    ops.append(_operator(Op.CAST, [2], [6]))
  ops.append(_operator(Op.SLICE, [6 if cast else 2, 3, 4], [5]))
  return schema.ModelT(
      version=3,
      operatorCodes=[
          schema.OperatorCodeT(builtinCode=i, deprecatedBuiltinCode=min(i, 127))
          for i in range(Op.STABLEHLO_CASE + 1)
      ],
      buffers=[schema.BufferT(), schema.BufferT()]
      + [
          schema.BufferT(data=np.array(v, dtype="<i4").view(np.uint8))
          for v in ([0, start], [4, n - start])
      ],
      subgraphs=[
          schema.SubGraphT(
              tensors=tensors, inputs=[0], outputs=[2, 5], operators=ops
          )
      ],
      signatureDefs=[
          schema.SignatureDefT(
              signatureKey=b"prefill",
              inputs=[_map(b"x", 0)],
              outputs=[_map(b"logits", 2), _map(b"cache", 5)],
          )
      ],
  )


def _composite(inputs, outputs, target):
  return _operator(
      Op.STABLEHLO_COMPOSITE,
      inputs,
      outputs,
      builtinOptions2Type=schema.BuiltinOptions2.StableHLOCompositeOptions,
      builtinOptions2=schema.StableHLOCompositeOptionsT(
          name=b"test.composite", decompositionSubgraphIndex=target
      ),
  )


def _custom_model(name=b"moe", num_inputs=10, num_outputs=1, variable=False):
  model = _model()
  graph = model.subgraphs[0]
  model.operatorCodes[Op.CUSTOM].customCode = name
  graph.tensors[1].isVariable = variable
  # Only the custom op produces logits. Cache comes from an independent op.
  custom = _operator(
      Op.CUSTOM, [0] * (num_inputs - 1) + [1], [2, 6][:num_outputs]
  )
  graph.operators = [custom, _operator(Op.RELU, [0], [5])]
  return model


def _short_conv_model(h=256, state_start=0, y_start=None, nested_split=None):
  model = _model(dtype=Type.INT8)
  graph = model.subgraphs[0]
  # Two token rows fit entirely in the history. The native state reads
  # gates b and x. The native y also reads c.
  for i, shape in (
      (0, [1, 2, 2560]),
      (1, [3 * h, 2560]),
      (2, [1, 2, 3 * h]),
      (6, [1, 2, 3 * h]),
  ):
    graph.tensors[i].shape = shape
  graph.tensors.extend(
      schema.TensorT(shape=[1, rows, h]) for rows in (2, 2, 2, 3)
  )
  call = _composite([2, 9, 10], [7, 8], 1)
  call.builtinOptions2.name = b"odml.short_conv_step"
  graph.inputs.extend([9, 10])
  model.signatureDefs[0].inputs.extend(
      [_map(b"history", 9), _map(b"kernel", 10)]
  )
  graph.operators = [graph.operators[0], _operator(Op.RELU, [2], [6]), call]
  graph.outputs = [6, 8]
  model.signatureDefs[0].outputs = [_map(b"logits", 6), _map(b"state", 8)]
  body = schema.SubGraphT(
      inputs=[0, 1, 2],
      tensors=[copy.deepcopy(graph.tensors[i]) for i in call.inputs],
      operators=[],
  )
  model.subgraphs.append(body)

  def tensor(shape, dtype=Type.FLOAT32, buffer=0, graph=body):
    graph.tensors.append(schema.TensorT(shape=shape, type=dtype, buffer=buffer))
    return len(graph.tensors) - 1

  def vector(values, graph=body):
    model.buffers.append(
        schema.BufferT(data=np.array(values, dtype="<i4").view(np.uint8))
    )
    return tensor([len(values)], Type.INT32, len(model.buffers) - 1, graph)

  shape = [1, 2, h]
  size = vector(shape)

  def gate(start):
    begin = vector([0, 0, start or 0])
    if start is None:
      dynamic = tensor([3], Type.INT32)
      body.operators.append(_operator(Op.ADD, [begin, begin], [dynamic]))
      begin = dynamic
    result = tensor(shape)
    body.operators.append(_operator(Op.SLICE, [0, begin, size], [result]))
    return result

  state, y, product = tensor(shape), tensor(shape), tensor(shape)
  # Independent slices keep a partial y read observable alongside a full state.
  first = gate(state_start)
  if nested_split is not None:
    # At zero positions RoPE is the identity. Its fallback either returns the
    # gate directly or rejoins its first channel and the remaining channels.
    rope_shape = [1, 2, 1, h]
    data = tensor(rope_shape)
    body.operators.append(
        _operator(Op.RESHAPE, [first, vector(rope_shape)], [data])
    )
    position = vector([0, 0])
    rotated = tensor(rope_shape)
    rope = _composite([data, position], [rotated], 2)
    rope.builtinOptions2.name = b"odml.rope"
    body.operators.append(rope)
    nested = schema.SubGraphT(
        tensors=[body.tensors[data], body.tensors[position]],
        inputs=[0, 1],
        outputs=[0],
        operators=[],
    )
    model.subgraphs.append(nested)
    if nested_split:
      pieces = []
      for start, width in ((0, 1), (1, h - 1)):
        piece_shape = [1, 2, 1, width]
        piece = tensor(piece_shape, graph=nested)
        pieces.append(piece)
        begin = vector([0, 0, 0, start], nested)
        size_index = vector(piece_shape, nested)
        nested.operators.append(
            _operator(Op.SLICE, [0, begin, size_index], [piece])
        )
      nested.outputs = [tensor(rope_shape, graph=nested)]
      nested.operators.append(
          _operator(
              Op.CONCATENATION,
              pieces,
              nested.outputs,
              builtinOptionsType=schema.BuiltinOptions.ConcatenationOptions,
              builtinOptions=schema.ConcatenationOptionsT(axis=3),
          )
      )
    first = tensor(shape)
    body.operators.append(
        _operator(Op.RESHAPE, [rotated, vector(shape)], [first])
    )
  body.operators.append(_operator(Op.MUL, [first, gate(2 * h)], [state]))
  body.operators.append(_operator(Op.MUL, [gate(0), gate(2 * h)], [product]))
  body.operators.append(
      _operator(Op.MUL, [product, gate(h if y_start is None else y_start)], [y])
  )
  body.outputs = [y, state]
  return model


class PrefillLogitsSafetyTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("rnn", Op.RNN, "RNN"),
      ("custom", Op.CUSTOM, "custom.test"),
      ("composite", Op.STABLEHLO_COMPOSITE, "ASSIGN_VARIABLE"),
      ("case", Op.STABLEHLO_CASE, "ASSIGN_VARIABLE"),
      ("loop", Op.WHILE, "WHILE"),
  )
  def test_unproved_effect_keeps_file(self, code, expected):
    model = _model()
    graph = model.subgraphs[0]
    op = _operator(code, [0], [2])
    if code == Op.CUSTOM:
      model.operatorCodes[code].customCode = b"custom.test"
    if code == Op.STABLEHLO_COMPOSITE:
      op = _composite([0], [2], 1)
    if code == Op.STABLEHLO_CASE:
      op.builtinOptions2Type = schema.BuiltinOptions2.StablehloCaseOptions
      op.builtinOptions2 = schema.StablehloCaseOptionsT(
          branchSubgraphIndices=[1]
      )
    graph.operators = [op, _operator(Op.RELU, [0], [5])]
    model.subgraphs.append(
        schema.SubGraphT(operators=[_operator(Op.ASSIGN_VARIABLE, [0, 1], [])])
    )
    if code == Op.WHILE:
      # For nonzero x the pure arithmetic in the body leaves the condition true.
      model.buffers.append(schema.BufferT(data=np.zeros(4, dtype=np.uint8)))
      zero = schema.TensorT(
          shape=[1], type=Type.INT32, buffer=len(model.buffers) - 1
      )
      x = schema.TensorT(shape=[1], type=Type.INT32)
      for i in (0, 2, 5):
        graph.tensors[i] = x
      op.builtinOptionsType = schema.BuiltinOptions.WhileOptions
      op.builtinOptions = schema.WhileOptionsT(
          condSubgraphIndex=1, bodySubgraphIndex=2
      )
      model.subgraphs[1:] = [
          schema.SubGraphT(
              inputs=[0],
              outputs=[2],
              tensors=[x, zero, result],
              operators=[_operator(kernel, [0, 1], [2])],
          )
          for result, kernel in (
              (schema.TensorT(shape=[1], type=Type.BOOL), Op.NOT_EQUAL),
              (x, Op.ADD),
          )
      ]
    path = self._file(model)
    original = path.read_bytes()
    with self.assertLogs(level="INFO") as log:
      prefill_logits.remove_from_model(str(path))
    self.assertEqual(path.read_bytes(), original)
    self.assertLen(log.output, 1)
    self.assertIn("Keeping prefill logits", log.output[0])
    self.assertIn(expected, log.output[0])

  @parameterized.parameters("inline", "external", "empty")
  def test_opaque_tensor_index(self, storage):
    model = _model()
    graph = model.subgraphs[0]
    model.operatorCodes[Op.CUSTOM].customCode = b"indexed_cache"
    custom = _operator(Op.CUSTOM, [3], [5])
    data = np.array([3], dtype="<i4").view(np.uint8)
    if storage == "external":
      custom.largeCustomOptionsOffset, custom.largeCustomOptionsSize = 65536, 4
    elif storage == "inline":
      custom.customOptions = data
    graph.tensors[2].shape = graph.tensors[5].shape = graph.tensors[0].shape
    graph.tensors[3] = schema.TensorT(shape=graph.tensors[0].shape)
    graph.operators = [
        _operator(Op.RELU, [0], [2]),
        _operator(Op.NEG, [0], [3]),
        custom,
    ]
    path = self._file(model)
    if storage == "external":
      with path.open("r+b") as stream:
        stream.seek(custom.largeCustomOptionsOffset)
        stream.write(data)
    before = path.read_bytes()
    prefill_logits.remove_from_model(str(path))
    raw = path.read_bytes()
    self.assertEqual(raw, before)
    graph = flatbuffer_utils.convert_bytearray_to_object(raw).subgraphs[0]
    self.assertEqual(
        [op.opcodeIndex for op in graph.operators], [Op.RELU, Op.NEG, Op.CUSTOM]
    )
    custom = graph.operators[-1]
    self.assertEqual(custom.inputs[0], 3)
    if storage == "external":
      data = raw[
          custom.largeCustomOptionsOffset : custom.largeCustomOptionsOffset + 4
      ]
    elif storage == "inline":
      data = custom.customOptions
    else:
      self.assertIsNone(custom.customOptions)
    if storage != "empty":
      self.assertEqual(int.from_bytes(data, "little"), custom.inputs[0])
    self.assertLen(graph.tensors, 7)

  @parameterized.named_parameters(
      ("prefill_options", True, False, True),
      ("empty_fixed_subgraph", True, False, False),
      ("empty_decode", False, False, False),
      ("decode_options", False, False, True),
      ("certified_options", True, True, True),
  )
  def test_custom_options_subgraph_index(
      self, in_prefill, certified, options_present
  ):
    model = _model()
    code = b"scaled_cache" if certified else b"indexed_cache"
    model.operatorCodes[Op.CUSTOM].customCode = code
    # Index 1 would be orphaned and decode would move from 2 to 1.
    # Only the certified variant uses the option as a scalar gain.
    options = flexbuffers.Dumps({"gain" if certified else "subgraph": 2})
    custom = _operator(
        Op.CUSTOM, [0], [5], customOptions=options if options_present else None
    )
    graph = model.subgraphs[0]
    graph.tensors[2].shape = graph.tensors[5].shape = graph.tensors[0].shape
    graph.operators = [
        _composite([0], [2], 1),
        custom if in_prefill else _operator(Op.NEG, [0], [5]),
    ]
    for op in (
        _operator(Op.RELU, [0], [5]),
        _operator(Op.NEG, [0], [5]) if in_prefill else custom,
    ):
      model.subgraphs.append(
          schema.SubGraphT(
              tensors=graph.tensors, inputs=[0], outputs=[5], operators=[op]
          )
      )
    model.signatureDefs.append(
        schema.SignatureDefT(
            signatureKey=b"decode",
            subgraphIndex=2,
            inputs=[_map(b"x", 0)],
            outputs=[_map(b"cache", 5)],
        )
    )
    path = self._file(model)
    before = path.read_bytes()
    codes = frozenset({"scaled_cache"})
    prefill_logits.remove_from_model(str(path), pure_custom_codes=codes)
    raw = path.read_bytes()
    result = flatbuffer_utils.convert_bytearray_to_object(raw)
    decode = result.signatureDefs[1].subgraphIndex
    if certified:
      self.assertEqual(decode, 1)
      self.assertLen(result.subgraphs, 2)
      self.assertLess(len(result.subgraphs[0].tensors), len(graph.tensors))
      op = result.subgraphs[0].operators[-1]
      self.assertEqual(flexbuffers.Loads(bytes(op.customOptions)), {"gain": 2})
    else:
      op = result.subgraphs[0 if in_prefill else decode].operators[-1]
      self.assertEqual(decode, 2)
      if options_present:
        self.assertEqual(
            flexbuffers.Loads(bytes(op.customOptions))["subgraph"], decode
        )
      else:
        self.assertIsNone(op.customOptions)
      self.assertEqual(raw, before)

  def test_public_custom_certificate(self):
    # Only the caller knows the registered kernel.
    doc = prefill_logits.remove_from_model.__doc__
    option_doc = " ".join(doc.split()).split("pure_custom_codes:")[1]
    self.assertIn("no side effects", option_doc)
    self.assertIn("always terminate", option_doc)
    self.assertIn(
        "read no tensor other than their declared inputs", option_doc
    )
    self.assertIn("independent of tensor and subgraph numbering", option_doc)
    self.assertIn("including in their options", option_doc)

  @parameterized.parameters(
      b"prefill",
      b"prefill_1031",
      b"prefill_cache_2048",
      b"prefill_1_cache_2048",
  )
  def test_only_exported_prefill_names(self, key):
    model = _model()
    graph = model.subgraphs[0]
    graph.operators = [
        _operator(Op.RELU, [0], [2]),
        _operator(Op.NEG, [0], [5]),
    ]
    signature = model.signatureDefs[0]
    signature.signatureKey = key
    for name in (
        b"prefillness",
        b"prefill_",
        b"prefill_01",
        b"prefill_1_cache",
        b"prefill_cache_x",
        b"prefill_1_cache_2_extra",
        b"prefill_1\n",
    ):
      other = copy.deepcopy(signature)
      other.signatureKey = name
      other.subgraphIndex = len(model.subgraphs)
      model.signatureDefs.append(other)
      model.subgraphs.append(copy.deepcopy(graph))
    self.assertTrue(prefill_logits._remove_logits(model))
    self.assertEqual([t.name for t in signature.outputs], [b"cache"])
    self.assertEqual([op.opcodeIndex for op in graph.operators], [Op.NEG])
    for other in model.signatureDefs[1:]:
      self.assertEqual([t.name for t in other.outputs], [b"logits", b"cache"])
      self.assertEqual(
          [
              op.opcodeIndex
              for op in model.subgraphs[other.subgraphIndex].operators
          ],
          [Op.RELU, Op.NEG],
      )

  @parameterized.named_parameters(
      ("matching_state", 0, None, True),
      ("matching_nested_identity", 0, None, True, False),
      ("nested_channel_one", 0, None, False, True),
      ("offset_one", 1, None, False),
      ("different_aligned_gate", 256, None, False),
      ("unknown_start", None, None, False),
      ("matching_y_and_state", 0, 256, True),
      ("different_y_only", 0, 1, False),
  )
  def test_short_conv_decomposition(
      self, state_start, y_start, prunes, nested_split=None
  ):
    model = _short_conv_model(
        state_start=state_start, y_start=y_start, nested_split=nested_split
    )
    if y_start is not None:
      model.subgraphs[0].outputs.append(7)
      model.signatureDefs[0].outputs.append(_map(b"y", 7))
    path = self._file(model)
    before = path.read_bytes()
    prefill_logits.remove_from_model(str(path))
    raw = path.read_bytes()
    result = flatbuffer_utils.convert_bytearray_to_object(raw)
    if not prunes:
      self.assertEqual(raw, before)
      return

    # Build the expected graph from the original. Only the RELU producing
    # tensor 6 disappears. The dot, the short conv and all called bodies
    # retain their operands, options and results modulo that one vacancy.
    graph = model.subgraphs[0]
    sig = model.signatureDefs[0]
    del graph.operators[1], graph.tensors[6], graph.outputs[0], sig.outputs[0]
    for indices in (
        graph.inputs,
        graph.outputs,
        graph.operators[1].inputs,
        graph.operators[1].outputs,
    ):
      for pos, index in enumerate(indices):
        if index > 6:
          indices[pos] -= 1
    for mapping in sig.inputs + sig.outputs:
      if mapping.tensorIndex > 6:
        mapping.tensorIndex -= 1
    pack = flatbuffer_utils.convert_object_to_bytearray
    self.assertEqual(pack(result), pack(model))

  @parameterized.named_parameters(
      ("gate_boundary", 0), ("gate_interior", 1), ("unknown_gate", None)
  )
  def test_short_conv_surviving_gate(self, start):
    h = 128
    model = _short_conv_model(h)
    graph = model.subgraphs[0]
    graph.tensors[5].shape = [1, 2, h - (start or 0)]
    graph.operators.append(_operator(Op.SLICE, [7, 3, 4], [5]))
    for i, values in ((3, [0, 0, start or 0]), (4, graph.tensors[5].shape)):
      graph.tensors[i].shape = [3]
      model.buffers[graph.tensors[i].buffer].data = np.array(
          values, dtype="<i4"
      ).view(np.uint8)
    if start is None:
      graph.inputs.append(3)
    graph.outputs = [6, 5, 8]
    model.signatureDefs[0].outputs = [
        _map(b"logits", 6),
        _map(b"cache", 5),
        _map(b"state", 8),
    ]
    with self.assertLogs(level="INFO") as log:
      self.assertFalse(prefill_logits._remove_logits(model))
    self.assertIn(
        "unknown window" if start is None else "window start", log.output[0]
    )

  @parameterized.parameters(1, 4)
  def test_short_conv_gate_union(self, tokens):
    model = _model()
    graph = model.subgraphs[0]
    graph.tensors = [
        schema.TensorT(shape=d)
        for d in (
            [1, tokens, 1536],
            [1, 2, 512],
            [1, 3, 512],
            [1, tokens, 512],
            [1, 2, 512],
        )
    ]
    op = _composite([0, 1, 2], [3, 4], 1)
    op.builtinOptions2.name = b"odml.short_conv_step"
    reads = {3: {256}, 4: {1, prefill_logits._FULL}}
    window = prefill_logits._short_conv_window(graph, op, reads)
    y_starts = {256, 768, 1280}
    state_starts = {0, 1, 1024, 1025}
    self.assertEqual(
        {s for s in window if isinstance(s, int)},
        y_starts | state_starts if tokens == 1 else y_starts,
    )
    self.assertEqual(
        {s.start for s in window if not isinstance(s, int)},
        set() if tokens == 1 else state_starts,
    )

  @parameterized.named_parameters(
      ("full_key", "key", True),
      ("full_query", "query", True),
      ("body_slices_positions", "slice", False),
      ("value_only", "value", False),
      ("partial_key", "partial", False),
      ("batched_positions", "batch", False),
      ("dynamic", "dynamic", False),
      ("rotary_disabled", "disabled", False),
      ("wrong_heads", "heads", False),
  )
  def test_rotary_positions(self, case, complete):
    model = _model()
    graph = model.subgraphs[0]
    dims = (
        [1, 8, 512],
        [1, 8],
        [128],
        [128],
        [1, 2, 8, 128],
        [1, 1, 8, 128],
        [1, 1, 8, 128],
    )
    graph.tensors = [schema.TensorT(shape=d) for d in dims]
    if case == "batch":
      graph.tensors[1].shape = [2, 8]
    if case == "dynamic":
      graph.tensors[1].shapeSignature = [1, -1]
    op = _composite([0, 1, 2, 3], [4, 5, 6], 1)
    op.builtinOptions2.name = b"odml.qkv_norm_rope"
    op.builtinOptions2.compositeAttributes = flexbuffers.Dumps(
        dict(
            num_heads=3 if case == "heads" else 2,
            num_kv_heads=1,
            head_dim=128,
            proportion=0.0 if case == "disabled" else 1.0,
        )
    )
    # A fallback can broadcast the entire position vector over both sets
    # of heads. A gather/slice of positions cannot establish this proof.
    graph.tensors.append(schema.TensorT(shape=[1, 1, 8, 1]))
    graph.tensors.extend(schema.TensorT(shape=d) for d in dims[4:6])
    model.subgraphs.append(
        schema.SubGraphT(
            inputs=[0, 1, 2, 3],
            outputs=[4, 5, 6],
            tensors=graph.tensors,
            operators=[
                _operator(
                    Op.SLICE if case == "slice" else Op.RESHAPE, [1, 3], [7]
                ),
                _operator(Op.MUL, [8, 7], [4]),
                _operator(Op.MUL, [9, 7], [5]),
            ],
        )
    )
    reads = defaultdict(set)
    result = {"query": 4, "value": 6}.get(case, 5)
    reads[result].add(0 if case == "partial" else prefill_logits._FULL)
    windows = prefill_logits._input_windows(
        model, graph, op, Op.STABLEHLO_COMPOSITE, reads, None
    )
    self.assertEqual(windows[1], {prefill_logits._FULL} if complete else None)

  @parameterized.named_parameters(
      ("rows", "rows", True),
      ("negative_axis", "negative", True),
      ("gather_channels", "gather_axis", False),
      ("batch_dims", "batch", False),
      ("concat_channels", "concat_axis", False),
      ("dynamic_data", "dynamic", False),
      ("wrong_result", "result", False),
      ("unsafe_projection", "misaligned", False),
  )
  def test_gather_concatenated_rows(self, case, prunes):
    model = _model(start=1 if case == "misaligned" else 256, dtype=Type.INT8)
    graph = model.subgraphs[0]
    width = graph.tensors[5].shape[-1]
    graph.tensors.extend([
        schema.TensorT(shape=[2, width]),
        schema.TensorT(shape=[6, width]),
        schema.TensorT(shape=[2], type=Type.INT32),
        schema.TensorT(shape=[2, width]),
    ])
    graph.inputs.extend([7, 9])
    # The projection and the concat lose their logits reader. The surviving
    # gather can read rows from either concat input at runtime.
    graph.operators.extend([
        _operator(
            Op.CONCATENATION,
            [5, 7],
            [8],
            builtinOptions=schema.ConcatenationOptionsT(
                axis=1 if case == "concat_axis" else 0
            ),
        ),
        _operator(Op.RELU, [8], [6]),
        _operator(
            Op.GATHER,
            [8, 9],
            [10],
            builtinOptions=schema.GatherOptionsT(
                axis={"gather_axis": 1, "negative": -2}.get(case, 0),
                batchDims=int(case == "batch"),
            ),
        ),
    ])
    if case == "concat_axis":
      graph.tensors[7].shape = [4, width]
      graph.tensors[8].shape = [4, 2 * width]
      graph.tensors[10].shape = [2, 2 * width]
    if case == "gather_axis":
      graph.tensors[10].shape = [6, 2]
    graph.tensors[6].shape = graph.tensors[8].shape
    if case == "dynamic":
      graph.tensors[8].shapeSignature = [-1, width]
    if case == "result":
      graph.tensors[10].shape = [2, width + 1]
    graph.outputs = [6, 10]
    model.signatureDefs[0].outputs = [_map(b"logits", 6), _map(b"cache", 10)]
    self.assertEqual(prefill_logits._remove_logits(model), prunes)

  def test_gathered_rows_do_not_certify_full_dot_input(self):
    model = _model()
    graph = model.subgraphs[0]
    # A dynamic gather reads complete output rows. A preceding projection
    # still needs only those activation rows. Unflattening the activation
    # would turn a runtime row index into a channel offset on its producer.
    for tensor, shape in zip(
        graph.tensors, ([1, 16], [4, 4], [4, 4], [2], [1, 4], [4, 4], [4, 4])
    ):
      tensor.shape = shape
    graph.tensors[3].type = Type.INT32
    graph.tensors[3].buffer = 0
    graph.tensors[3].shape = [1]
    graph.tensors.append(schema.TensorT(shape=[2], type=Type.INT32, buffer=2))
    model.buffers[2].data = np.array([4, 4], dtype="<i4").view(np.uint8)
    graph.inputs = [0, 3]
    graph.outputs = [6, 4]
    graph.operators = [
        _operator(Op.RESHAPE, [0, 7], [5]),
        _operator(Op.FULLY_CONNECTED, [5, 1], [2]),
        _operator(Op.RELU, [2], [6]),
        _operator(
            Op.GATHER, [2, 3], [4], builtinOptions=schema.GatherOptionsT(axis=0)
        ),
    ]
    model.signatureDefs[0].outputs = [_map(b"logits", 6), _map(b"cache", 4)]
    with self.assertLogs(level="INFO") as log:
      self.assertFalse(prefill_logits._remove_logits(model))
    self.assertIn("RESHAPE 0 has an uncertified window", log.output[0])

  @parameterized.named_parameters(
      ("quantized_moe", b"moe", 10, 1, False),
      ("unknown", b"moe.other", 10, 1, False),
      ("different_inputs", b"moe", 9, 1, False),
      ("different_outputs", b"moe", 10, 2, False),
      ("variable_input", b"moe", 10, 1, True),
  )
  def test_exclusive_custom_keeps_logits(
      self, name, num_inputs, num_outputs, variable
  ):
    model = _custom_model(name, num_inputs, num_outputs, variable)
    before = flatbuffer_utils.convert_object_to_bytearray(model)
    self.assertFalse(prefill_logits._remove_logits(model))
    self.assertEqual(
        before, flatbuffer_utils.convert_object_to_bytearray(model)
    )

  def test_prunes_exact_custom_moe_with_opt_in(self):
    model = _custom_model()
    self.assertTrue(
        prefill_logits._remove_logits(
            model, pure_custom_codes=frozenset({"moe"})
        )
    )
    graph = model.subgraphs[0]
    self.assertEqual([op.opcodeIndex for op in graph.operators], [Op.RELU])
    self.assertEqual(
        [t.name for t in model.signatureDefs[0].outputs], [b"cache"]
    )
    self.assertEqual(list(graph.outputs), list(graph.operators[0].outputs))

  @parameterized.named_parameters(
      ("near_name", b"moe.other", 10, 1, False),
      ("different_inputs", b"moe", 9, 1, False),
      ("different_outputs", b"moe", 10, 2, False),
      ("variable_input", b"moe", 10, 1, True),
  )
  def test_custom_opt_in_checks_interface(
      self, name, inputs, outputs, variable
  ):
    model = _custom_model(name, inputs, outputs, variable)
    before = flatbuffer_utils.convert_object_to_bytearray(model)
    self.assertFalse(
        prefill_logits._remove_logits(
            model, pure_custom_codes=frozenset({"moe"})
        )
    )
    self.assertEqual(
        before, flatbuffer_utils.convert_object_to_bytearray(model)
    )

  def test_custom_opt_in_rejects_mutating_input(self):
    model = _custom_model()
    custom = model.subgraphs[0].operators[0]
    custom.mutatingVariableInputs = [True] + [False] * 9
    before = flatbuffer_utils.convert_object_to_bytearray(model)
    self.assertFalse(
        prefill_logits._remove_logits(
            model, pure_custom_codes=frozenset({"moe"})
        )
    )
    self.assertEqual(
        before, flatbuffer_utils.convert_object_to_bytearray(model)
    )

  def test_public_export_explicit_prefill_logits(self):
    model = _model()
    graph = model.subgraphs[0]
    graph.tensors[2].shape = graph.tensors[5].shape = graph.tensors[0].shape
    graph.operators = [
        _operator(Op.RELU, [0], [2]),
        _operator(Op.NEG, [0], [5]),
    ]
    path = self._file(model)
    (path.parent / "config.json").write_text('{"model_type":"gemma3"}')
    convert = self.enter_context(
        mock.patch.object(
            export,
            "run_export_tasks",
            return_value=export_lib.ExportedModelArtifacts(
                prefill_decode_model_path=str(path)
            ),
        )
    )
    rewrite = self.enter_context(
        mock.patch.object(
            prefill_logits,
            "remove_from_model",
            wraps=prefill_logits.remove_from_model,
        )
    )
    plan = export.export(
        model=str(path.parent),
        output_dir=str(path.parent),
        task=export.ExportTask.TEXT_GENERATION,
        use_short_conv_composite=True,
        bundle_litert_lm=False,
        prefill_logits=True,
    )
    self.assertIs(convert.call_args.args[1].prefill_logits, True)
    rewrite.assert_not_called()
    result = flatbuffer_utils.convert_bytearray_to_object(
        Path(plan.artifacts.prefill_decode_model_path).read_bytes()
    )
    self.assertEqual(result.signatureDefs[0].signatureKey, b"prefill")
    self.assertEqual(
        [t.name for t in result.signatureDefs[0].outputs], [b"logits", b"cache"]
    )

  @parameterized.named_parameters(
      ("moe", b"moe"),
      ("other", b"other"),
  )
  def test_default_export_keeps_custom_op_model(self, name):
    path = self._file(_custom_model(name))
    before = path.read_bytes()
    self.enter_context(
        mock.patch.object(
            export,
            "run_export_tasks",
            return_value=export_lib.ExportedModelArtifacts(
                prefill_decode_model_path=str(path)
            ),
        )
    )
    # A local config keeps the export independent of the Hub.
    (path.parent / "config.json").write_text('{"model_type":"gemma3"}')
    export.export(
        model=str(path.parent),
        output_dir=str(path.parent),
        task=export.ExportTask.TEXT_GENERATION,
        use_short_conv_composite=True,
        bundle_litert_lm=False,
    )
    self.assertEqual(path.read_bytes(), before)

  @parameterized.named_parameters(
      ("transpose_conv", Op.TRANSPOSE_CONV),
      ("fully_connected", Op.FULLY_CONNECTED),
      ("relu", Op.RELU),
  )
  def test_unknown_surviving_window(self, code):
    model = _model()
    graph = model.subgraphs[0]
    # The projection loses its RELU reader. Only the strided channel slice
    # remains, and its read window is unknown to the planner.
    if code == Op.TRANSPOSE_CONV:
      graph.tensors[0].shape = [1, 1, 4, 2560]
      graph.tensors[1].shape = [6144, 1, 1, 2560]
      graph.tensors[2].shape = graph.tensors[6].shape = [1, 1, 4, 6144]
      graph.tensors[5].shape = [1, 1, 4, 6143]
    rank = len(graph.tensors[2].shape)

    def constant(values):
      index = len(graph.tensors)
      graph.tensors.append(
          schema.TensorT(
              shape=[rank], type=Type.INT32, buffer=len(model.buffers)
          )
      )
      model.buffers.append(
          schema.BufferT(data=np.array(values, dtype="<i4").view(np.uint8))
      )
      return index

    inputs = [0, 1]
    if code == Op.TRANSPOSE_CONV:
      inputs = [constant(graph.tensors[2].shape), 1, 0]
    elif code == Op.RELU:
      inputs = [0]
      graph.tensors[0].shape = graph.tensors[2].shape
    graph.operators = [
        _operator(code, inputs, [2]),
        _operator(Op.RELU, [2], [6]),
        _operator(
            Op.STRIDED_SLICE,
            [
                2,
                constant([0] * (rank - 1) + [1]),
                constant(graph.tensors[2].shape),
                constant([1] * rank),
            ],
            [5],
        ),
    ]
    graph.outputs[0] = model.signatureDefs[0].outputs[0].tensorIndex = 6
    before = flatbuffer_utils.convert_object_to_bytearray(model)
    self.assertFalse(prefill_logits._remove_logits(model))
    self.assertEqual(
        before, flatbuffer_utils.convert_object_to_bytearray(model)
    )

  @parameterized.named_parameters(
      ("bmm", Op.BATCH_MATMUL),
      ("conv", Op.CONV_2D),
      ("depthwise", Op.DEPTHWISE_CONV_2D),
  )
  def test_uncertified_dot(self, code):
    model = _model(code)
    if code in (Op.CONV_2D, Op.DEPTHWISE_CONV_2D):
      ts = model.subgraphs[0].tensors
      ts[0].shape = [1, 1, 4, 1]
      ts[1].shape = [6144, 1, 1, 1] if code == Op.CONV_2D else [1, 1, 1, 6144]
      ts[2].shape, ts[5].shape = [1, 1, 4, 6144], [1, 1, 4, 6143]
      ts[3].shape = ts[4].shape = [4]
      model.buffers[2].data = np.array([0, 0, 0, 1], dtype="<i4").view(np.uint8)
      model.buffers[3].data = np.array(ts[5].shape, dtype="<i4").view(np.uint8)
    self.assertFalse(prefill_logits._remove_logits(model))

  @parameterized.parameters(False, True)
  def test_bmm_certifies_logical_columns(self, adj_y):
    model = _model(Op.BATCH_MATMUL, start=4096)
    graph = model.subgraphs[0]
    graph.operators[0].builtinOptions.adjY = adj_y
    if not adj_y:
      graph.tensors[1].shape = [2560, 6144]
    self.assertTrue(prefill_logits._remove_logits(model))

  @parameterized.parameters(
      b"odml.runtime_bmm",
      b"odml.scaled_dot_product_attention",
      b"odml.sdpa_transposed",
      b"odml.moe_experts",
  )
  def test_native_dot_composite_needs_its_own_window_proof(self, name):
    model = _model()
    op = _composite([0, 1], [2], 1)
    op.builtinOptions2.name = name
    model.subgraphs[0].operators[0] = op
    model.subgraphs.append(schema.SubGraphT(inputs=[0, 1], outputs=[2]))
    with self.assertLogs(level="INFO") as log:
      self.assertFalse(prefill_logits._remove_logits(model))
    self.assertIn(name.decode(), log.output[0])

  def test_dot_in_surviving_nested_decomposition(self):
    model = _model()
    inner = model.subgraphs[0]
    for target in (2, 1):
      model.subgraphs.insert(
          0,
          schema.SubGraphT(
              inputs=[0],
              outputs=[2, 5],
              tensors=inner.tensors,
              operators=[_composite([0], [2, 5], target)],
          ),
      )
    self.assertFalse(prefill_logits._remove_logits(model))

  @parameterized.named_parameters(
      ("cast", True, Type.FLOAT32), ("int2", False, Type.INT2)
  )
  def test_aligned_window(self, cast, dtype):
    self.assertTrue(
        prefill_logits._remove_logits(
            _model(start=4096, dtype=dtype, cast=cast)
        )
    )

  def test_omitted_input_maps(self):
    model = _model(start=0)
    model.signatureDefs[0].inputs = None
    model.subgraphs[0].inputs = []
    self.assertTrue(prefill_logits._remove_logits(model))

  def test_padded_begin(self):
    model = _model(start=4096)
    model.buffers[2].data = np.append(model.buffers[2].data, np.uint8(7))
    self.assertTrue(prefill_logits._remove_logits(model))

  def _file(self, model):
    path = Path(self.create_tempdir().full_path) / "model.tflite"
    path.write_bytes(flatbuffer_utils.convert_object_to_bytearray(model))
    return path

  def test_appended_begin(self):
    model = _model(start=4096)
    buf = model.buffers[2]
    data = buf.data.tobytes()
    buf.offset, buf.size, buf.data = 65536, len(data), None
    path = self._file(model)
    with path.open("r+b") as stream:
      stream.seek(buf.offset)
      stream.write(data)
    prefill_logits.remove_from_model(str(path))
    model = flatbuffer_utils.convert_bytearray_to_object(path.read_bytes())
    self.assertLen(model.signatureDefs[0].outputs, 1)

  def test_associated_file(self):
    path = self._file(_model(start=0))
    with zipfile.ZipFile(path, "a") as archive:
      archive.writestr("vocab.txt", b"words")
    prefill_logits.remove_from_model(str(path))
    with zipfile.ZipFile(path) as archive:
      self.assertEqual(archive.read("vocab.txt"), b"words")
    self.assertLen(
        flatbuffer_utils.convert_bytearray_to_object(path.read_bytes())
        .signatureDefs[0]
        .outputs,
        1,
    )

  @parameterized.named_parameters(("space", True), ("exception", False))
  def test_failure_preserves_file(self, no_space):
    path = self._file(_model(start=0))
    original = path.read_bytes()
    if no_space:
      self.enter_context(
          mock.patch("shutil.disk_usage", return_value=mock.Mock(free=0))
      )
      create = self.enter_context(mock.patch("tempfile.NamedTemporaryFile"))
    else:
      self.enter_context(
          mock.patch.object(
              prefill_logits.os, "replace", side_effect=OSError("write failed")
          )
      )
    with self.assertLogs(level="WARNING") as log:
      prefill_logits.remove_from_model(str(path))
    self.assertLen(log.output, 1)
    self.assertEqual(path.read_bytes(), original)
    self.assertEqual(list(path.parent.iterdir()), [path])
    if no_space:
      create.assert_not_called()

  def test_header_growth_preserves_custom_options_and_trailer(self):
    model = _model(start=4096)
    op = _operator(Op.CUSTOM, [5], [6])
    model.operatorCodes[Op.CUSTOM].customCode = b"keep"
    op.largeCustomOptionsOffset, op.largeCustomOptionsSize = 65536, 4
    graph = model.subgraphs[0]
    graph.operators.append(op)
    # Keep the complete slice live as well as the custom result.
    graph.outputs.append(6)
    model.signatureDefs[0].outputs.append(_map(b"extra", 6))
    path = self._file(model)
    with path.open("r+b") as output:
      output.seek(op.largeCustomOptionsOffset)
      output.write(b"optsopaque trailer")
    pack = flatbuffer_utils.convert_object_to_bytearray
    with mock.patch.object(
        flatbuffer_utils,
        "convert_object_to_bytearray",
        new=lambda m: pack(m) + bytes(65536),
    ):
      prefill_logits.remove_from_model(
          str(path), pure_custom_codes=frozenset({"keep"})
      )
    raw = path.read_bytes()
    graph = flatbuffer_utils.convert_bytearray_to_object(raw).subgraphs[0]
    new_offset = graph.operators[-1].largeCustomOptionsOffset
    self.assertGreater(new_offset, op.largeCustomOptionsOffset)
    self.assertEqual(new_offset % 65536, 0)
    self.assertEqual(raw[new_offset:], b"optsopaque trailer")

  def test_final_bundle_rewrites_graph_and_digest(self):
    path = self._file(_model(start=0))
    builder = litertlm_builder.LitertLmFileBuilder()
    builder.add_tflite_model(str(path), "prefill_decode")
    bundle = path.with_suffix(".litertlm")
    with bundle.open("wb") as output:
      builder.build(output, weights_in_model_graph=True)
    before = bundle.stat().st_size
    prefill_logits.remove_from_model(str(bundle))
    raw = bundle.read_bytes()
    self.assertLen(raw, before)
    meta = litertlm_peek.read_litertlm_header(str(bundle), io.StringIO())
    section = meta.SectionMetadata().Objects(0)
    data = raw[section.BeginOffset() : section.EndOffset()]
    model = flatbuffer_utils.convert_bytearray_to_object(data)
    self.assertEqual(
        [t.name for t in model.signatureDefs[0].outputs], [b"cache"]
    )
    items = [
        litertlm_peek.kvp_to_dict(section.Items(i))
        for i in range(section.ItemsLength())
    ]
    self.assertEqual(
        next(v["value"] for v in items if v["key"] == "sha256"),
        hashlib.sha256(data).hexdigest(),
    )

  def test_file_descriptors(self):
    if not Path("/proc/self/fd").exists():
      self.skipTest("requires procfs")
    path = self._file(_model())
    before = len(os.listdir("/proc/self/fd"))
    for _ in range(3):
      prefill_logits.remove_from_model(str(path))
    self.assertEqual(len(os.listdir("/proc/self/fd")), before)

  def test_dead_control_flow_closure(self):
    model = _model(start=0)
    # Only the deleted logits result calls graph 1. Its IF reaches two
    # ordinary subgraphs, one of which calls a second decomposition.
    graph = model.subgraphs[0]
    graph.operators.append(_composite([2], [6], 1))
    graph.outputs[0] = model.signatureDefs[0].outputs[0].tensorIndex = 6
    model.subgraphs.extend([
        schema.SubGraphT(
            operators=[
                _operator(
                    Op.IF,
                    [],
                    [],
                    builtinOptions=schema.IfOptionsT(
                        thenSubgraphIndex=2, elseSubgraphIndex=3
                    ),
                )
            ]
        ),
        schema.SubGraphT(operators=[_composite([], [], 4)]),
        schema.SubGraphT(),
        schema.SubGraphT(),
    ])
    self.assertTrue(prefill_logits._remove_logits(model))
    self.assertLen(model.subgraphs, 1)

  @parameterized.product(
      code=(Op.ADD, Op.CUSTOM), codes=(frozenset(), frozenset({"moe"}))
  )
  def test_unsigned_entry_point(self, code, codes):
    model = _model()
    model.operatorCodes[Op.CUSTOM].customCode = b"other"
    prefill = model.subgraphs[0]
    prefill.tensors[2].shape = prefill.tensors[5].shape = prefill.tensors[
        0
    ].shape
    prefill.operators = [
        _operator(Op.RELU, [0], [2]),
        _operator(Op.NEG, [0], [5]),
    ]
    sig = model.signatureDefs[0]
    sig.subgraphIndex, sig.signatureKey = 1, b"prefill_1"
    one = np.array([1], dtype="<f4").view(np.uint8)
    model.buffers.append(schema.BufferT(data=one))
    entry = schema.SubGraphT(
        tensors=[
            schema.TensorT(shape=[1], type=Type.FLOAT32, buffer=buffer)
            for buffer in (0, len(model.buffers) - 1, 0)
        ],
        inputs=[0],
        outputs=[2],
        operators=[_operator(code, [0, 1], [2])],
    )
    model.subgraphs.insert(0, entry)
    before = flatbuffer_utils.convert_object_to_bytearray(model)
    pruned = prefill_logits._remove_logits(model, pure_custom_codes=codes)
    self.assertEqual(pruned, code != Op.CUSTOM)
    if not pruned:
      self.assertEqual(
          flatbuffer_utils.convert_object_to_bytearray(model), before
      )
      return
    self.assertIs(model.subgraphs[0], entry)
    self.assertEqual(entry.operators[0].opcodeIndex, code)
    self.assertEqual(sig.subgraphIndex, 1)
    self.assertEqual([op.opcodeIndex for op in prefill.operators], [Op.NEG])

  def test_unsigned_root_keeps_shared_callee(self):
    model = _model(start=0)
    graph = model.subgraphs[0]
    # Removing this call orphans graph 1. Its callee 2 is also called by
    # unsigned graph 3, so both 2 and 3 survive at new indices.
    graph.operators.append(_composite([2], [6], 1))
    graph.outputs[0] = model.signatureDefs[0].outputs[0].tensorIndex = 6
    callee = schema.SubGraphT()
    unsigned = schema.SubGraphT(operators=[_composite([], [], 2)])
    model.subgraphs.extend([
        schema.SubGraphT(operators=[_composite([], [], 2)]),
        callee,
        unsigned,
    ])
    self.assertTrue(prefill_logits._remove_logits(model))
    self.assertEqual(model.subgraphs, [graph, callee, unsigned])
    self.assertEqual(
        unsigned.operators[0].builtinOptions2.decompositionSubgraphIndex, 1
    )

  def test_unsigned_caller_vetoes_signature_change(self):
    model = _model(start=0)
    model.subgraphs.append(schema.SubGraphT(operators=[_composite([], [], 0)]))
    before = flatbuffer_utils.convert_object_to_bytearray(model)
    self.assertFalse(prefill_logits._remove_logits(model))
    self.assertEqual(
        before, flatbuffer_utils.convert_object_to_bytearray(model)
    )

  def test_shared_cache_only_signature(self):
    model = _model(start=0)
    model.subgraphs.append(schema.SubGraphT())
    for key in (b"prefill_cache", b"alias"):
      model.signatureDefs.append(
          schema.SignatureDefT(
              signatureKey=key, subgraphIndex=1, outputs=[_map(b"cache", 0)]
          )
      )
    self.assertTrue(prefill_logits._remove_logits(model))
