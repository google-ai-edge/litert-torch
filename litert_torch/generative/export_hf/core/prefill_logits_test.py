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
"""Tests for pruning conversion-only prefill logits."""

from collections import Counter
from pathlib import Path

from absl.testing import absltest as googletest
from absl.testing import parameterized
from ai_edge_litert.tools import flatbuffer_utils
from ai_edge_litert import interpreter  # pylint: disable=g-direct-tensorflow-import
from ai_edge_litert import schema_py_generated as schema
import flatbuffers
import litert_torch
from litert_torch.generative.export_hf.core import prefill_logits
from litert_torch.generative.export_hf.experimental.composites import qkv_norm_rope
import torch


class _Decoder(torch.nn.Module):

  def __init__(self):
    super().__init__()
    self.projection = torch.nn.Linear(1024, 768, bias=False)

  def forward(self, qkv, position):
    qkv = self.projection(qkv)
    weight = torch.ones(256)
    q, k, v = qkv_norm_rope.apply_qkv_norm_rope(
        qkv, position, weight, weight, num_heads=1, num_kv_heads=1, head_dim=256
    )
    return {"kv_cache_k": k, "kv_cache_v": v, "logits": q.relu() + 2}


class _SlicedDecoder(torch.nn.Module):

  def __init__(self):
    super().__init__()
    self.projection = torch.nn.Linear(12, 12, bias=False)

  def forward(self, qkv):
    packed = self.projection(qkv)
    return {
        "logits": packed[..., :4].relu(),
        "kv_cache_k": packed[..., 4:8],
        "kv_cache_v": packed[..., 8:],
    }


def _pack(table):
  builder = flatbuffers.Builder(1024)
  builder.Finish(table.Pack(builder))
  return bytes(builder.Output())


class PrefillLogitsTest(parameterized.TestCase):

  def test_guard_plain_slices_of_packed_projection(self):
    sample = torch.arange(48, dtype=torch.float32).reshape(1, 4, 12)
    model = litert_torch.signature(
        "prefill_4", _SlicedDecoder().eval(), sample_kwargs={"qkv": sample}
    ).convert()
    path = Path(self.create_tempdir().full_path) / "model.tflite"
    model.export(str(path))
    original = path.read_bytes()
    with self.assertLogs(level="INFO") as messages:
      prefill_logits.remove_from_model(str(path))
    self.assertIn("FLOAT32, window start 4", messages.output[-1])
    self.assertEqual(path.read_bytes(), original)

  @parameterized.parameters(
      (schema.TensorType.INT4, 9216, 2816, 8192, True),
      (schema.TensorType.INT8, 1152, 896, 896, False),
      (schema.TensorType.FLOAT32, 128, 64, 64, False),
      (schema.TensorType.FLOAT32, 6144, 2560, 4096, True),
      (schema.TensorType.FLOAT16, 1536, 640, 1024, False),
  )
  def test_cross_architecture_window(self, dtype, n, k, start, expected):
    weight = schema.TensorT(type=dtype, shape=[n, k])
    self.assertEqual(prefill_logits._safe_window(weight, start), expected)

  def test_unsafe_later_signature_keeps_the_entire_file(self):
    qkv = torch.ones(1, 4, 1024)
    edge_model = (
        litert_torch.signature(
            "prefill_4_cache_128",
            _Decoder().eval(),
            sample_kwargs={
                "qkv": qkv,
                "position": torch.arange(4, dtype=torch.int32),
            },
        )
        .signature(
            "prefill_4_cache_256",
            _SlicedDecoder().eval(),
            sample_kwargs={
                "qkv": qkv[..., :12].contiguous(),
            },
        )
        .convert()
    )
    path = Path(self.create_tempdir().full_path) / "model.tflite"
    edge_model.export(str(path))
    original = path.read_bytes()
    with self.assertLogs(level="INFO") as messages:
      prefill_logits.remove_from_model(str(path))
    skips = [m for m in messages.output if "Keeping prefill logits" in m]
    self.assertLen(skips, 1)
    self.assertIn("prefill_4_cache_256", skips[0])
    self.assertEqual(original, path.read_bytes())

  def test_nested_and_shared_decompositions(self):
    def composite(target):
      return schema.OperatorT(
          builtinOptions2=schema.StableHLOCompositeOptionsT(
              decompositionSubgraphIndex=target
          )
      )

    def graph(*ops):
      return schema.SubGraphT(operators=list(ops))

    # 2 and its private child 3 lost their only caller. The control-flow
    # edge keeps 4 live, and the custom call references 4 as well.
    branches = schema.IfOptionsT(thenSubgraphIndex=1, elseSubgraphIndex=4)
    custom = schema.StablehloCustomCallOptionsT(calledComputations=[1, 4])
    model = schema.ModelT(
        subgraphs=[
            graph(composite(1), schema.OperatorT(builtinOptions=branches)),
            graph(schema.OperatorT(builtinOptions2=custom)),
            graph(composite(3)),
            graph(),
            graph(composite(1)),
        ],
        signatureDefs=[schema.SignatureDefT(subgraphIndex=0)],
    )
    roots, _ = prefill_logits._reachable(model, [0], {})
    prefill_logits._remove_orphans(model, roots)
    self.assertLen(model.subgraphs, 3)
    self.assertEqual(branches.elseSubgraphIndex, 2)
    self.assertEqual(custom.calledComputations, [1, 2])
    self.assertEqual(
        model.subgraphs[2]
        .operators[0]
        .builtinOptions2.decompositionSubgraphIndex,
        1,
    )

  @parameterized.parameters(False, True)
  def test_removes_only_logits_tail(self, appended_weights):
    module = _Decoder().eval()
    samples = {
        "qkv": torch.arange(4096, dtype=torch.float32).reshape(1, 4, 1024),
        "position": torch.arange(4, dtype=torch.int32),
    }
    decode_samples = {
        "qkv": samples["qkv"][:, :1],
        "position": samples["position"][:1],
    }
    edge_model = (
        litert_torch.signature("prefill_4", module, sample_kwargs=samples)
        .signature("decode", module, sample_kwargs=decode_samples)
        .convert()
    )
    path = Path(self.create_tempdir().full_path) / "model.tflite"
    edge_model.export(str(path))
    raw = path.read_bytes()
    original = flatbuffer_utils.convert_bytearray_to_object(raw)
    if appended_weights:
      buf = next(
          b for b in original.buffers if b.data is not None and len(b.data)
      )
      payload = buf.data.tobytes()
      buf.data, buf.size, buf.offset = None, len(payload), 1
      header = flatbuffer_utils.convert_object_to_bytearray(original)
      buf.offset = (len(header) + 63) // 64 * 64
      header = flatbuffer_utils.convert_object_to_bytearray(original)
      raw = header.ljust(buf.offset, b"\0") + payload
      path.write_bytes(raw)

    prefill_logits.remove_from_model(str(path))
    pruned_raw = path.read_bytes()
    pruned = flatbuffer_utils.convert_bytearray_to_object(pruned_raw)
    for old, new in zip(
        original.signatureDefs, pruned.signatureDefs, strict=True
    ):
      before = original.subgraphs[old.subgraphIndex]
      after = pruned.subgraphs[new.subgraphIndex]
      if old.signatureKey == b"decode":
        self.assertEqual(_pack(old), _pack(new))
        self.assertEqual(_pack(before), _pack(after))
      else:
        self.assertEqual(
            [t.name for t in old.inputs], [t.name for t in new.inputs]
        )
        self.assertEqual(
            [t.name for t in new.outputs], [b"kv_cache_k", b"kv_cache_v"]
        )
        # The cache tensors come straight from the composite. Only the logits
        # branch introduces arithmetic after it.
        self.assertGreater(len(before.operators), len(after.operators))
        composite = after.operators[-1]

        def opcodes(model, graph):
          return Counter(
              flatbuffer_utils.get_builtin_code_from_operator_code(
                  model.operatorCodes[op.opcodeIndex]
              )
              for op in graph.operators
          )

        self.assertEqual(
            opcodes(original, before),
            opcodes(pruned, after)
            + Counter(
                [schema.BuiltinOperator.RELU, schema.BuiltinOperator.ADD]
            ),
        )
        self.assertEqual(composite.builtinOptions2.name, b"odml.qkv_norm_rope")
        self.assertLen(composite.outputs, 3)
        self.assertLess(len(after.tensors), len(before.tensors))
        used = set(after.inputs) | set(after.outputs)
        for op in after.operators:
          used.update(op.inputs, op.outputs)
        self.assertSetEqual(used - {-1}, set(range(len(after.tensors))))
    for old, new in zip(original.buffers, pruned.buffers, strict=True):
      if old.offset:
        self.assertEqual(
            raw[old.offset : old.offset + old.size],
            pruned_raw[new.offset : new.offset + new.size],
        )
      else:
        self.assertEqual(_pack(old), _pack(new))

    def run(content):
      cpu = interpreter.Interpreter(
          model_content=bytes(content),
          num_threads=1,
          experimental_op_resolver_type=interpreter.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
      )
      prefill = cpu.get_signature_runner("prefill_4")(
          **{k: v.numpy() for k, v in samples.items()}
      )
      decode = cpu.get_signature_runner("decode")(
          **{k: v.numpy() for k, v in decode_samples.items()}
      )
      return prefill, decode

    reference, reference_decode = run(raw)
    actual, actual_decode = run(pruned_raw)
    self.assertCountEqual(actual_decode, reference_decode)
    for name, value in actual_decode.items():
      self.assertEqual(value.shape, reference_decode[name].shape)
      self.assertEqual(value.dtype, reference_decode[name].dtype)
      self.assertEqual(value.tobytes(), reference_decode[name].tobytes())
    self.assertCountEqual(actual, set(reference) - {"logits"})
    for name, value in actual.items():
      self.assertEqual(value.shape, reference[name].shape)
      self.assertEqual(value.dtype, reference[name].dtype)
      self.assertEqual(value.tobytes(), reference[name].tobytes())


if __name__ == "__main__":
  googletest.main()
