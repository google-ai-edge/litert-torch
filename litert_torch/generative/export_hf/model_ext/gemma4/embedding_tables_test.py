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
"""Tests for the Gemma 4 token-input embedding table layout."""

import os

from absl.testing import absltest
from litert_torch.generative.export_hf.model_ext.gemma4 import embedding_tables
import numpy as np

from ai_edge_litert.tools import flatbuffer_utils
from ai_edge_litert import interpreter as interpreter_lib  # pylint: disable=g-direct-tensorflow-import
from ai_edge_litert import schema_py_generated as schema_fb

_VOCAB = 32
_HIDDEN = 8
_PER_LAYER = 16
# Signature name -> number of tokens it looks up.
_SIGNATURES = (('prefill_4', 4), ('decode', 1))


def _pack_int4(values: np.ndarray) -> np.ndarray:
  """Packs signed 4-bit values two per byte, low nibble first."""
  nibbles = (values.reshape(-1).astype(np.int8) & 0x0F).astype(np.uint8)
  return (nibbles[0::2] | (nibbles[1::2] << 4)).astype(np.uint8)


def _table(rng, width):
  values = rng.integers(-8, 8, size=(_VOCAB, width), dtype=np.int8)
  scales = rng.uniform(0.01, 0.1, size=_VOCAB).astype(np.float32)
  return _pack_int4(values), scales


def _build_model(path: str):
  """Two signatures, each with its own copy of both INT4 tables."""
  rng = np.random.default_rng(0)
  tables = {_HIDDEN: _table(rng, _HIDDEN), _PER_LAYER: _table(rng, _PER_LAYER)}
  model = schema_fb.ModelT()
  model.version = 3
  model.buffers = [schema_fb.BufferT()]
  model.operatorCodes = [
      schema_fb.OperatorCodeT(
          builtinCode=schema_fb.BuiltinOperator.EMBEDDING_LOOKUP,
          deprecatedBuiltinCode=schema_fb.BuiltinOperator.EMBEDDING_LOOKUP,
          version=1,
      )
  ]
  model.subgraphs = []
  model.signatureDefs = []
  for graph_index, (name, length) in enumerate(_SIGNATURES):
    graph = schema_fb.SubGraphT()
    graph.name = name.encode()
    tokens = schema_fb.TensorT()
    tokens.name = b'tokens'
    tokens.shape = [length]
    tokens.type = schema_fb.TensorType.INT32
    tokens.buffer = 0
    graph.tensors = [tokens]
    graph.operators = []
    graph.inputs = [0]
    graph.outputs = []
    outputs = []
    for width, label in ((_HIDDEN, 'embeddings'), (_PER_LAYER, 'per_layer')):
      packed, scales = tables[width]
      model.buffers.append(schema_fb.BufferT(data=packed.copy()))
      weight = schema_fb.TensorT()
      weight.name = f'{label}_table'.encode()
      weight.shape = [_VOCAB, width]
      weight.type = schema_fb.TensorType.INT4
      weight.buffer = len(model.buffers) - 1
      weight.quantization = schema_fb.QuantizationParametersT()
      weight.quantization.scale = list(scales)
      weight.quantization.zeroPoint = [0] * _VOCAB
      weight.quantization.quantizedDimension = 0
      out = schema_fb.TensorT()
      out.name = label.encode()
      out.shape = [length, width]
      out.type = schema_fb.TensorType.FLOAT32
      out.buffer = 0
      graph.tensors += [weight, out]
      op = schema_fb.OperatorT()
      op.opcodeIndex = 0
      op.inputs = [0, len(graph.tensors) - 2]
      op.outputs = [len(graph.tensors) - 1]
      graph.operators.append(op)
      graph.outputs.append(len(graph.tensors) - 1)
      outputs.append((label, len(graph.tensors) - 1))
    model.subgraphs.append(graph)
    signature = schema_fb.SignatureDefT()
    signature.signatureKey = name.encode()
    signature.subgraphIndex = graph_index
    signature.inputs = [schema_fb.TensorMapT(name=b'tokens', tensorIndex=0)]
    signature.outputs = [
        schema_fb.TensorMapT(name=label.encode(), tensorIndex=i)
        for label, i in outputs
    ]
    model.signatureDefs.append(signature)
  with open(path, 'wb') as f:
    f.write(flatbuffer_utils.convert_object_to_bytearray(model))


def _run_all(path: str) -> dict[str, dict[str, np.ndarray]]:
  interpreter = interpreter_lib.Interpreter(model_path=path)
  results = {}
  for name, length in _SIGNATURES:
    runner = interpreter.get_signature_runner(name)
    tokens = np.arange(length, dtype=np.int32) * 7 % _VOCAB
    results[name] = runner(tokens=tokens)
  return results


class EmbeddingTablesTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.path = os.path.join(self.create_tempdir().full_path, 'model.tflite')
    _build_model(self.path)

  def test_lookups_return_the_same_values(self):
    before = _run_all(self.path)
    embedding_tables.share_and_split_embedding_tables(self.path, _PER_LAYER)
    after = _run_all(self.path)
    for name, _ in _SIGNATURES:
      self.assertEqual(set(after[name]), {'embeddings', 'per_layer'})
      for label in ('embeddings', 'per_layer'):
        np.testing.assert_array_equal(after[name][label], before[name][label])
        self.assertGreater(np.abs(after[name][label]).max(), 0)

  def test_tables_are_shared_and_the_per_layer_table_is_split(self):
    embedding_tables.share_and_split_embedding_tables(self.path, _PER_LAYER)
    with open(self.path, 'rb') as f:
      data = bytearray(f.read())
    model = schema_fb.Model.GetRootAs(data, 0)
    tables = {}
    for g in range(model.SubgraphsLength()):
      graph = model.Subgraphs(g)
      seen = {}
      for k in range(graph.OperatorsLength()):
        op = graph.Operators(k)
        code = model.OperatorCodes(op.OpcodeIndex())
        builtin = max(code.BuiltinCode(), code.DeprecatedBuiltinCode())
        if builtin != schema_fb.BuiltinOperator.EMBEDDING_LOOKUP:
          continue
        table = graph.Tensors(op.Inputs(1))
        name = table.Name().decode()
        self.assertEqual(table.Type(), schema_fb.TensorType.INT4)
        # The offset of the quantization table tells whether two tensors
        # share one set of parameters.
        seen[name] = (table.Buffer(), table.Quantization()._tab.Pos)
      self.assertEqual(
          set(seen),
          {'embeddings_table', 'per_layer_table/lo', 'per_layer_table/hi'},
      )
      tables[g] = seen
    for name in tables[0]:
      self.assertEqual(tables[0][name], tables[1][name])
    lower, upper = tables[0]['per_layer_table/lo'], tables[0]['per_layer_table/hi']
    self.assertNotEqual(lower[0], upper[0])
    self.assertEqual(lower[1], upper[1])
    self.assertNotEqual(lower[1], tables[0]['embeddings_table'][1])
    # Two stored tables for the token embedding before: one buffer now.
    sizes = sorted(
        model.Buffers(b).Size()
        for b in range(model.BuffersLength())
        if model.Buffers(b).Size()
    )
    self.assertEqual(
        sizes,
        sorted([_VOCAB * _HIDDEN // 2] + [_VOCAB * _PER_LAYER // 4] * 2),
    )

  def test_model_without_int4_tables_is_unchanged(self):
    path = os.path.join(self.create_tempdir().full_path, 'plain.tflite')
    with open(self.path, 'rb') as f:
      model = flatbuffer_utils.read_model_from_bytearray(bytearray(f.read()))
    for graph in model.subgraphs:
      for tensor in graph.tensors:
        tensor.quantization = None
    with open(path, 'wb') as f:
      f.write(flatbuffer_utils.convert_object_to_bytearray(model))
    with open(path, 'rb') as f:
      before = f.read()
    embedding_tables.share_and_split_embedding_tables(path, _PER_LAYER)
    with open(path, 'rb') as f:
      self.assertEqual(f.read(), before)


if __name__ == '__main__':
  absltest.main()
