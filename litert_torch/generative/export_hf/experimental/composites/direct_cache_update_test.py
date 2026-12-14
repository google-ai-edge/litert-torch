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
"""End-to-end converter_v2 tests for direct `odml.cache_update` emission."""

from absl.testing import parameterized
import flatbuffers.flexbuffers as flexbuffers
import litert_torch
from litert_torch.generative.export_hf.experimental.composites import direct_cache_update
import numpy as np
import torch

from absl.testing import absltest as googletest
from tensorflow.lite.python import schema_py_generated as schema_fb  # pylint: disable=g-direct-tensorflow-import


def _extract_cache_update_ops(fb_bytes: bytes):
  """Returns (fb_model, main_subgraph, list[(op, attrs, decomp_sg)])."""
  fb_model = schema_fb.Model.GetRootAs(fb_bytes, 0)
  sg = fb_model.Subgraphs(0)
  found = []
  for i in range(sg.OperatorsLength()):
    op = sg.Operators(i)
    oc = fb_model.OperatorCodes(op.OpcodeIndex())
    if (
        oc.BuiltinCode() == schema_fb.BuiltinOperator.STABLEHLO_COMPOSITE
        and op.BuiltinOptions2Type()
        == schema_fb.BuiltinOptions2.StableHLOCompositeOptions
    ):
      opts = schema_fb.StableHLOCompositeOptions()
      opts.Init(op.BuiltinOptions2().Bytes, op.BuiltinOptions2().Pos)
      if opts.Name() == b"odml.cache_update":
        raw_attrs = opts.CompositeAttributesAsNumpy()
        attrs = (
            flexbuffers.Loads(bytes(raw_attrs)) if len(raw_attrs) > 0 else {}
        )
        decomp_sg = fb_model.Subgraphs(opts.DecompositionSubgraphIndex())
        found.append((op, attrs, decomp_sg))
  return fb_model, sg, found


def _subgraph_opcodes(fb_model, sg) -> list[int]:
  return [
      fb_model.OperatorCodes(sg.Operators(i).OpcodeIndex()).BuiltinCode()
      for i in range(sg.OperatorsLength())
  ]


class DirectCacheUpdateTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("fp32", torch.float32),
      ("fp16", torch.float16),
  )
  def test_float_kv_cache_update(self, dtype):
    kv_heads, cache_len, seq_len, head_dim = 2, 8, 2, 16

    class Mod(torch.nn.Module):

      def forward(self, kp, vp, param, ck, cv, idx_k, idx_v):
        return direct_cache_update.direct_cache_update(
            kp,
            vp,
            param,
            ck,
            cv,
            idx_k,
            idx_v,
            kv_heads=kv_heads,
            kv_batch_size=1,
            cache_len=cache_len,
            head_size=head_dim,
        )

    torch.manual_seed(0)
    kp = torch.randn(1, kv_heads, seq_len, head_dim, dtype=dtype)
    vp = torch.randn(1, kv_heads, seq_len, head_dim, dtype=dtype)
    param = torch.tensor([[[[3, 5, 5, 2, 0, 0, 0]]]], dtype=torch.int32)
    ck = torch.zeros(1, kv_heads, cache_len, head_dim, dtype=dtype)
    cv = torch.zeros(1, kv_heads, head_dim, cache_len, dtype=dtype)
    idx_k = torch.tensor([0, 0, 3, 0], dtype=torch.int32)
    idx_v = torch.tensor([0, 0, 0, 3], dtype=torch.int32)

    mod = Mod().eval()
    inputs = (kp, vp, param, ck, cv, idx_k, idx_v)
    edge_model = litert_torch.converter_v2.convert(mod, inputs)

    _, sg, ops = _extract_cache_update_ops(edge_model.model_content())
    self.assertLen(ops, 1)
    _, attrs, decomp_sg = ops[0]
    self.assertEqual(
        decomp_sg.Name(), b"serving_default_odml.cache_update.impl_0"
    )
    self.assertEqual(attrs["kv_cache_batch_size"], kv_heads)
    self.assertEqual(attrs["cache_size"], cache_len)
    self.assertEqual(attrs["head_size"], head_dim)
    self.assertNotIn("is_ring_buffer", attrs)
    self.assertNotIn("scale_k", attrs)

    expected_type = (
        schema_fb.TensorType.FLOAT32
        if dtype == torch.float32
        else schema_fb.TensorType.FLOAT16
    )
    self.assertEqual(sg.Tensors(sg.Outputs(0)).Type(), expected_type)
    self.assertEqual(sg.Tensors(sg.Outputs(1)).Type(), expected_type)

    with torch.no_grad():
      exp_k, exp_v = mod(*inputs)
    got_k, got_v = edge_model(*inputs)
    np.testing.assert_allclose(got_k, exp_k.numpy(), rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(got_v, exp_v.numpy(), rtol=1e-3, atol=1e-3)

  @parameterized.named_parameters(
      ("fp32_slices", torch.float32),
      ("fp16_slices", torch.float16),
  )
  def test_static_int8_kv_cache_update(self, slice_dtype):
    kv_heads, cache_len, seq_len, head_dim = 2, 8, 2, 16
    scale_k, scale_v = 0.05, 0.08

    class Mod(torch.nn.Module):

      def forward(self, kp, vp, param, ck, cv, idx_k, idx_v):
        return direct_cache_update.direct_cache_update(
            kp,
            vp,
            param,
            ck,
            cv,
            idx_k,
            idx_v,
            kv_heads=kv_heads,
            kv_batch_size=1,
            cache_len=cache_len,
            head_size=head_dim,
            scale_k=scale_k,
            scale_v=scale_v,
        )

    torch.manual_seed(1)
    kp = torch.randn(1, kv_heads, seq_len, head_dim, dtype=slice_dtype)
    vp = torch.randn(1, kv_heads, seq_len, head_dim, dtype=slice_dtype)
    param = torch.tensor([[[[2, 4, 4, 2, 0, 0, 0]]]], dtype=torch.int32)
    ck = torch.randint(
        -50, 50, (1, kv_heads, cache_len, head_dim), dtype=torch.int8
    )
    cv = torch.randint(
        -50, 50, (1, kv_heads, head_dim, cache_len), dtype=torch.int8
    )
    idx_k = torch.tensor([0, 0, 2, 0], dtype=torch.int32)
    idx_v = torch.tensor([0, 0, 0, 2], dtype=torch.int32)

    mod = Mod().eval()
    inputs = (kp, vp, param, ck, cv, idx_k, idx_v)
    edge_model = litert_torch.converter_v2.convert(mod, inputs)

    fb_model, sg, ops = _extract_cache_update_ops(edge_model.model_content())
    self.assertLen(ops, 1)
    _, attrs, decomp_sg = ops[0]
    self.assertEqual(
        decomp_sg.Name(), b"serving_default_odml.cache_update.impl_0"
    )
    self.assertNotIn("is_ring_buffer", attrs)
    self.assertAlmostEqual(attrs["scale_k"], scale_k, places=6)
    self.assertAlmostEqual(attrs["scale_v"], scale_v, places=6)

    # Verify outer signature KV cache inputs (indices 3, 4) and outputs (0, 1)
    # are INT8 with exact symmetric per-tensor quantization parameters.
    for tensor_idx, expected_scale in (
        (sg.Inputs(3), scale_k),
        (sg.Inputs(4), scale_v),
        (sg.Outputs(0), scale_k),
        (sg.Outputs(1), scale_v),
    ):
      t = sg.Tensors(tensor_idx)
      self.assertEqual(t.Type(), schema_fb.TensorType.INT8)
      q = t.Quantization()
      self.assertIsNotNone(q)
      self.assertLen(q.ScaleAsNumpy(), 1)
      self.assertAlmostEqual(
          float(q.ScaleAsNumpy()[0]), expected_scale, places=6
      )
      self.assertEqual(int(q.ZeroPointAsNumpy()[0]), 0)

    # Zero stray QUANTIZE/DEQUANTIZE ops in the main subgraph.
    main_opcodes = [
        fb_model.OperatorCodes(sg.Operators(i).OpcodeIndex()).BuiltinCode()
        for i in range(sg.OperatorsLength())
    ]
    self.assertNotIn(schema_fb.BuiltinOperator.QUANTIZE, main_opcodes)
    self.assertNotIn(schema_fb.BuiltinOperator.DEQUANTIZE, main_opcodes)

    with torch.no_grad():
      exp_k, exp_v = mod(*inputs)
    got_k, got_v = edge_model(*inputs)
    # Allow +-1 LSB for round-half-to-even vs round-half-away-from-zero ties.
    np.testing.assert_allclose(got_k, exp_k.numpy(), atol=1)
    np.testing.assert_allclose(got_v, exp_v.numpy(), atol=1)

  def test_dynamic_kv_cache_update(self):
    kv_heads, cache_len, seq_len, head_dim = 2, 8, 2, 16
    group_size = 8
    num_groups = head_dim // group_size
    dynamic_attrs = {
        "scale_scheme": "symmetric_narrow",
        "k_rotation": "none",
        "v_rotation": "none",
    }

    class Mod(torch.nn.Module):

      def forward(self, kp, vp, param, ck, cv, idx_k, idx_v, cks, cvs):
        return direct_cache_update.direct_cache_update(
            kp,
            vp,
            param,
            ck,
            cv,
            idx_k,
            idx_v,
            kv_heads=kv_heads,
            kv_batch_size=1,
            cache_len=cache_len,
            head_size=head_dim,
            cache_k_scale=cks,
            cache_v_scale=cvs,
            k_bits=4,
            v_bits=4,
            group_size=group_size,
            extra_attrs=dynamic_attrs,
        )

    torch.manual_seed(2)
    kp = torch.randn(1, kv_heads, seq_len, head_dim, dtype=torch.float32)
    vp = torch.randn(1, kv_heads, seq_len, head_dim, dtype=torch.float32)
    param = torch.tensor([[[[1, 3, 3, 2, 0, 0, 0]]]], dtype=torch.int32)
    ck = torch.zeros(1, kv_heads, cache_len, head_dim, dtype=torch.int8)
    cv = torch.zeros(1, kv_heads, head_dim, cache_len, dtype=torch.int8)
    idx_k = torch.tensor([0, 0, 1, 0], dtype=torch.int32)
    idx_v = torch.tensor([0, 0, 0, 1], dtype=torch.int32)
    cks = torch.zeros(1, kv_heads, cache_len, num_groups, dtype=torch.float32)
    cvs = torch.zeros(1, kv_heads, num_groups, cache_len, dtype=torch.float32)

    mod = Mod().eval()
    inputs = (kp, vp, param, ck, cv, idx_k, idx_v, cks, cvs)
    edge_model = litert_torch.converter_v2.convert(mod, inputs)

    _, sg, ops = _extract_cache_update_ops(edge_model.model_content())
    self.assertLen(ops, 1)
    _, attrs, decomp_sg = ops[0]
    self.assertEqual(
        decomp_sg.Name(), b"serving_default_odml.cache_update.impl_0"
    )
    self.assertNotIn("is_ring_buffer", attrs)
    self.assertEqual(attrs["kv_quant_mode"], "dynamic")
    self.assertEqual(attrs["k_bits"], 4)
    self.assertEqual(attrs["v_bits"], 4)
    self.assertEqual(attrs["group_size"], group_size)
    self.assertEqual(attrs["k_rotation"], "none")
    self.assertEqual(attrs["v_rotation"], "none")
    self.assertEqual(attrs["scale_scheme"], "symmetric_narrow")

    self.assertEqual(sg.OutputsLength(), 4)
    self.assertEqual(
        sg.Tensors(sg.Outputs(0)).Type(), schema_fb.TensorType.INT8
    )
    self.assertEqual(
        sg.Tensors(sg.Outputs(1)).Type(), schema_fb.TensorType.INT8
    )
    self.assertEqual(
        sg.Tensors(sg.Outputs(2)).Type(), schema_fb.TensorType.FLOAT32
    )
    self.assertEqual(
        sg.Tensors(sg.Outputs(3)).Type(), schema_fb.TensorType.FLOAT32
    )

    with torch.no_grad():
      exp_k, exp_v, exp_ks, exp_vs = mod(*inputs)
    got_k, got_v, got_ks, got_vs = edge_model(*inputs)
    np.testing.assert_allclose(got_k, exp_k.numpy(), atol=1)
    np.testing.assert_allclose(got_v, exp_v.numpy(), atol=1)
    np.testing.assert_allclose(got_ks, exp_ks.numpy(), rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(got_vs, exp_vs.numpy(), rtol=1e-4, atol=1e-5)

  @parameterized.named_parameters(
      ("float_multi_wrap", torch.float32, None, None, 3, 6, 2, False),
      ("float_single_inplace", torch.float32, None, None, 1, 11, 1, True),
      ("int8_multi_wrap", torch.int8, 0.05, 0.08, 3, 6, 2, False),
      ("int8_single_inplace", torch.int8, 0.05, 0.08, 1, 11, 1, True),
  )
  def test_ring_buffer_cache_update(
      self,
      cache_dtype,
      scale_k,
      scale_v,
      seq_len,
      start_pos,
      valid_count,
      write_single_token_in_place,
  ):
    kv_heads, cache_len, head_dim = 2, 8, 16

    class Mod(torch.nn.Module):

      def forward(self, kp, vp, param, ck, cv, idx_k, idx_v):
        return direct_cache_update.direct_cache_update(
            kp,
            vp,
            param,
            ck,
            cv,
            idx_k,
            idx_v,
            kv_heads=kv_heads,
            kv_batch_size=1,
            cache_len=cache_len,
            head_size=head_dim,
            is_ring_buffer=True,
            write_single_token_in_place=write_single_token_in_place,
            scale_k=scale_k,
            scale_v=scale_v,
        )

    torch.manual_seed(3)
    kp = torch.randn(1, kv_heads, seq_len, head_dim, dtype=torch.float32)
    vp = torch.randn(1, kv_heads, seq_len, head_dim, dtype=torch.float32)
    param = torch.tensor(
        [[[[
            start_pos,
            start_pos + valid_count,
            start_pos + valid_count,
            valid_count,
            0,
            0,
            0,
        ]]]],
        dtype=torch.int32,
    )
    if cache_dtype == torch.int8:
      ck = torch.randint(
          -40, 40, (1, kv_heads, cache_len, head_dim), dtype=torch.int8
      )
      cv = torch.randint(
          -40, 40, (1, kv_heads, head_dim, cache_len), dtype=torch.int8
      )
    else:
      ck = torch.randn(1, kv_heads, cache_len, head_dim, dtype=cache_dtype)
      cv = torch.randn(1, kv_heads, head_dim, cache_len, dtype=cache_dtype)
    idx_k = torch.tensor([0, 0, 0, 0], dtype=torch.int32)
    idx_v = torch.tensor([0, 0, 0, 0], dtype=torch.int32)

    mod = Mod().eval()
    inputs = (kp, vp, param, ck, cv, idx_k, idx_v)
    edge_model = litert_torch.converter_v2.convert(mod, inputs)

    _, sg, ops = _extract_cache_update_ops(edge_model.model_content())
    self.assertLen(ops, 1)
    _, attrs, _ = ops[0]
    self.assertTrue(attrs["is_ring_buffer"])

    if cache_dtype == torch.int8:
      self.assertEqual(
          sg.Tensors(sg.Inputs(3)).Type(), schema_fb.TensorType.INT8
      )
      self.assertEqual(
          sg.Tensors(sg.Outputs(0)).Type(), schema_fb.TensorType.INT8
      )

    with torch.no_grad():
      exp_k, exp_v = mod(*inputs)
    got_k, got_v = edge_model(*inputs)
    atol = 1 if cache_dtype == torch.int8 else 1e-3
    rtol = 0 if cache_dtype == torch.int8 else 1e-3
    np.testing.assert_allclose(got_k, exp_k.numpy(), rtol=rtol, atol=atol)
    np.testing.assert_allclose(got_v, exp_v.numpy(), rtol=rtol, atol=atol)

  def test_static_int4_kv_cache_update(self):
    """Static per-tensor INT4 KV lowers to TensorType.INT4 with zero_point=0."""
    kv_heads, cache_len, seq_len, head_dim = 2, 8, 2, 16
    scale_k, scale_v = 0.25, 0.3

    class Mod(torch.nn.Module):

      def forward(self, kp, vp, param, ck, cv, idx_k, idx_v):
        return direct_cache_update.direct_cache_update(
            kp,
            vp,
            param,
            ck,
            cv,
            idx_k,
            idx_v,
            kv_heads=kv_heads,
            kv_batch_size=1,
            cache_len=cache_len,
            head_size=head_dim,
            scale_k=scale_k,
            scale_v=scale_v,
            k_bits=4,
            v_bits=4,
        )

    torch.manual_seed(4)
    kp = torch.randn(1, kv_heads, seq_len, head_dim, dtype=torch.float32)
    vp = torch.randn(1, kv_heads, seq_len, head_dim, dtype=torch.float32)
    param = torch.tensor([[[[2, 4, 4, 2, 0, 0, 0]]]], dtype=torch.int32)
    ck = torch.randint(
        -7, 7, (1, kv_heads, cache_len, head_dim), dtype=torch.int8
    )
    cv = torch.randint(
        -7, 7, (1, kv_heads, head_dim, cache_len), dtype=torch.int8
    )
    idx_k = torch.tensor([0, 0, 2, 0], dtype=torch.int32)
    idx_v = torch.tensor([0, 0, 0, 2], dtype=torch.int32)

    mod = Mod().eval()
    inputs = (kp, vp, param, ck, cv, idx_k, idx_v)
    edge_model = litert_torch.converter_v2.convert(mod, inputs)

    fb_model, sg, ops = _extract_cache_update_ops(edge_model.model_content())
    self.assertLen(ops, 1)
    for tensor_idx, expected_scale in (
        (sg.Inputs(3), scale_k),
        (sg.Inputs(4), scale_v),
        (sg.Outputs(0), scale_k),
        (sg.Outputs(1), scale_v),
    ):
      t = sg.Tensors(tensor_idx)
      self.assertEqual(t.Type(), schema_fb.TensorType.INT4)
      q = t.Quantization()
      self.assertIsNotNone(q)
      self.assertAlmostEqual(
          float(q.ScaleAsNumpy()[0]), expected_scale, places=6
      )
      self.assertEqual(int(q.ZeroPointAsNumpy()[0]), 0)

    main_opcodes = [
        fb_model.OperatorCodes(sg.Operators(i).OpcodeIndex()).BuiltinCode()
        for i in range(sg.OperatorsLength())
    ]
    self.assertNotIn(schema_fb.BuiltinOperator.QUANTIZE, main_opcodes)
    self.assertNotIn(schema_fb.BuiltinOperator.DEQUANTIZE, main_opcodes)

  def test_deterministic_decomposition_names(self):
    """Repeated exports produce identical, deterministic decomposition names."""
    kv_heads, cache_len, seq_len, head_dim = 2, 8, 2, 16

    class TwoLayerMod(torch.nn.Module):

      def forward(self, kp, vp, param, ck0, cv0, ck1, cv1, idx_k, idx_v):
        k0, v0 = direct_cache_update.direct_cache_update(
            kp,
            vp,
            param,
            ck0,
            cv0,
            idx_k,
            idx_v,
            kv_heads=kv_heads,
            kv_batch_size=1,
            cache_len=cache_len,
            head_size=head_dim,
            scale_k=0.05,
            scale_v=0.08,
        )
        k1, v1 = direct_cache_update.direct_cache_update(
            kp,
            vp,
            param,
            ck1,
            cv1,
            idx_k,
            idx_v,
            kv_heads=kv_heads,
            kv_batch_size=1,
            cache_len=cache_len,
            head_size=head_dim,
            scale_k=0.06,
            scale_v=0.09,
        )
        return k0, v0, k1, v1

    kp = torch.randn(1, kv_heads, seq_len, head_dim, dtype=torch.float32)
    vp = torch.randn(1, kv_heads, seq_len, head_dim, dtype=torch.float32)
    param = torch.tensor([[[[2, 4, 4, 2, 0, 0, 0]]]], dtype=torch.int32)
    ck0 = torch.zeros(1, kv_heads, cache_len, head_dim, dtype=torch.int8)
    cv0 = torch.zeros(1, kv_heads, head_dim, cache_len, dtype=torch.int8)
    ck1 = torch.zeros(1, kv_heads, cache_len, head_dim, dtype=torch.int8)
    cv1 = torch.zeros(1, kv_heads, head_dim, cache_len, dtype=torch.int8)
    idx_k = torch.tensor([0, 0, 2, 0], dtype=torch.int32)
    idx_v = torch.tensor([0, 0, 0, 2], dtype=torch.int32)
    inputs = (kp, vp, param, ck0, cv0, ck1, cv1, idx_k, idx_v)

    model_a = litert_torch.converter_v2.convert(TwoLayerMod().eval(), inputs)
    model_b = litert_torch.converter_v2.convert(TwoLayerMod().eval(), inputs)

    _, _, ops_a = _extract_cache_update_ops(model_a.model_content())
    _, _, ops_b = _extract_cache_update_ops(model_b.model_content())
    names_a = [sg.Name() for _, _, sg in ops_a]
    names_b = [sg.Name() for _, _, sg in ops_b]
    self.assertEqual(
        names_a,
        [
            b"serving_default_odml.cache_update.impl_0",
            b"serving_default_odml.cache_update.impl_1",
        ],
    )
    self.assertEqual(names_a, names_b)

  def test_static_int8_float_slice_decomposition_ops(self):
    """Verifies exact decomposition op sequence for float-slice static INT8."""
    kv_heads, cache_len, seq_len, head_dim = 2, 8, 2, 16
    scale_k, scale_v = 0.05, 0.08

    class Mod(torch.nn.Module):

      def forward(self, kp, vp, param, ck, cv, idx_k, idx_v):
        return direct_cache_update.direct_cache_update(
            kp,
            vp,
            param,
            ck,
            cv,
            idx_k,
            idx_v,
            kv_heads=kv_heads,
            kv_batch_size=1,
            cache_len=cache_len,
            head_size=head_dim,
            scale_k=scale_k,
            scale_v=scale_v,
        )

    kp = torch.randn(1, kv_heads, seq_len, head_dim, dtype=torch.float32)
    vp = torch.randn(1, kv_heads, seq_len, head_dim, dtype=torch.float32)
    param = torch.tensor([[[[2, 4, 4, 2, 0, 0, 0]]]], dtype=torch.int32)
    ck = torch.zeros(1, kv_heads, cache_len, head_dim, dtype=torch.int8)
    cv = torch.zeros(1, kv_heads, head_dim, cache_len, dtype=torch.int8)
    idx_k = torch.tensor([0, 0, 2, 0], dtype=torch.int32)
    idx_v = torch.tensor([0, 0, 0, 2], dtype=torch.int32)
    edge_model = litert_torch.converter_v2.convert(
        Mod().eval(), (kp, vp, param, ck, cv, idx_k, idx_v)
    )

    fb_model, _, ops = _extract_cache_update_ops(edge_model.model_content())
    self.assertLen(ops, 1)
    _, _, decomp_sg = ops[0]
    opcodes = _subgraph_opcodes(fb_model, decomp_sg)
    b = schema_fb.BuiltinOperator
    # TFLite's QuantizePass folds the full-cache DEQUANTIZE/QUANTIZE pair and
    # lowers directly to quantized slice ops: QUANTIZE (K/V slices), TRANSPOSE
    # (V slice), and DYNAMIC_UPDATE_SLICE (K/V caches).
    self.assertEqual(opcodes.count(b.DEQUANTIZE), 0)
    self.assertEqual(opcodes.count(b.QUANTIZE), 2)
    self.assertEqual(opcodes.count(b.TRANSPOSE), 1)
    self.assertEqual(opcodes.count(b.DYNAMIC_UPDATE_SLICE), 2)
    # Ordering: slice QUANTIZE precedes DYNAMIC_UPDATE_SLICE.
    self.assertLess(
        opcodes.index(b.QUANTIZE), opcodes.index(b.DYNAMIC_UPDATE_SLICE)
    )
    # Decomposition cache inputs (3, 4) and outputs (0, 1) are INT8 with scales.
    for tensor_idx, expected_scale in (
        (decomp_sg.Inputs(3), scale_k),
        (decomp_sg.Inputs(4), scale_v),
        (decomp_sg.Outputs(0), scale_k),
        (decomp_sg.Outputs(1), scale_v),
    ):
      t = decomp_sg.Tensors(tensor_idx)
      self.assertEqual(t.Type(), schema_fb.TensorType.INT8)
      self.assertAlmostEqual(
          float(t.Quantization().ScaleAsNumpy()[0]), expected_scale, places=6
      )

  @parameterized.named_parameters(
      ("int8_f32", 8, torch.float32),
      ("int8_f16", 8, torch.float16),
      ("int4_f32", 4, torch.float32),
  )
  def test_quantized_int_slices_linear(self, bits, expressed_dtype):
    """Pre-quantized integer K/V slices match `write_int_slices` decomposition."""
    kv_heads, cache_len, seq_len, head_dim = 2, 8, 2, 16
    scale_k, scale_v = (0.05, 0.08) if bits == 8 else (0.25, 0.3)

    class Mod(torch.nn.Module):

      def forward(self, kp_f, vp_f, param, ck, cv, idx_k, idx_v):
        kp_q = direct_cache_update.quantize_kv(kp_f, scale_k, bits)
        vp_q = direct_cache_update.quantize_kv(vp_f, scale_v, bits)
        return direct_cache_update.direct_cache_update(
            kp_q,
            vp_q,
            param,
            ck,
            cv,
            idx_k,
            idx_v,
            kv_heads=kv_heads,
            kv_batch_size=1,
            cache_len=cache_len,
            head_size=head_dim,
            scale_k=scale_k,
            scale_v=scale_v,
            k_bits=bits,
            v_bits=bits,
            kv_slice_expressed_dtype=expressed_dtype,
        )

    torch.manual_seed(11)
    kp_f = torch.randn(1, kv_heads, seq_len, head_dim, dtype=expressed_dtype)
    vp_f = torch.randn(1, kv_heads, seq_len, head_dim, dtype=expressed_dtype)
    param = torch.tensor([[[[2, 4, 4, 2, 0, 0, 0]]]], dtype=torch.int32)
    hi = 50 if bits == 8 else 7
    ck = torch.randint(
        -hi, hi, (1, kv_heads, cache_len, head_dim), dtype=torch.int8
    )
    cv = torch.randint(
        -hi, hi, (1, kv_heads, head_dim, cache_len), dtype=torch.int8
    )
    idx_k = torch.tensor([0, 0, 2, 0], dtype=torch.int32)
    idx_v = torch.tensor([0, 0, 0, 2], dtype=torch.int32)

    mod = Mod().eval()
    inputs = (kp_f, vp_f, param, ck, cv, idx_k, idx_v)
    edge_model = litert_torch.converter_v2.convert(mod, inputs)

    fb_model, sg, ops = _extract_cache_update_ops(edge_model.model_content())
    self.assertLen(ops, 1)
    _, attrs, decomp_sg = ops[0]
    self.assertNotIn("is_ring_buffer", attrs)

    expected_type = (
        schema_fb.TensorType.INT8 if bits == 8 else schema_fb.TensorType.INT4
    )
    for tensor_idx, expected_scale in (
        (sg.Inputs(3), scale_k),
        (sg.Inputs(4), scale_v),
        (sg.Outputs(0), scale_k),
        (sg.Outputs(1), scale_v),
    ):
      t = sg.Tensors(tensor_idx)
      self.assertEqual(t.Type(), expected_type)
      self.assertAlmostEqual(
          float(t.Quantization().ScaleAsNumpy()[0]), expected_scale, places=6
      )

    decomp_opcodes = _subgraph_opcodes(fb_model, decomp_sg)
    main_opcodes = _subgraph_opcodes(fb_model, sg)
    b = schema_fb.BuiltinOperator
    # Slices are quantized in the main graph before the composite boundary.
    self.assertEqual(main_opcodes.count(b.QUANTIZE), 2)
    self.assertEqual(decomp_opcodes.count(b.TRANSPOSE), 1)
    self.assertEqual(decomp_opcodes.count(b.DYNAMIC_UPDATE_SLICE), 2)
    if expressed_dtype == torch.float32:
      # Direct quantized transpose + DUS with zero QDQ ops in the decomposition.
      self.assertEqual(
          decomp_opcodes,
          [b.TRANSPOSE, b.DYNAMIC_UPDATE_SLICE, b.DYNAMIC_UPDATE_SLICE],
      )

    if bits == 8:
      with torch.no_grad():
        exp_k, exp_v = mod(*inputs)
      got_k, got_v = edge_model(*inputs)
      np.testing.assert_allclose(got_k, exp_k.numpy(), atol=1)
      np.testing.assert_allclose(got_v, exp_v.numpy(), atol=1)

  @parameterized.named_parameters(
      ("int8_ring", 8),
      ("int4_ring", 4),
  )
  def test_quantized_int_slices_ring_buffer(self, bits):
    """Multi-token ring write with integer slices matches `ring_write_quantized`."""
    kv_heads, cache_len, seq_len, head_dim = 2, 8, 3, 16
    scale_k, scale_v = (0.05, 0.08) if bits == 8 else (0.25, 0.3)

    class Mod(torch.nn.Module):

      def forward(self, kp_f, vp_f, param, ck, cv, idx_k, idx_v):
        kp_q = direct_cache_update.quantize_kv(kp_f, scale_k, bits)
        vp_q = direct_cache_update.quantize_kv(vp_f, scale_v, bits)
        return direct_cache_update.direct_cache_update(
            kp_q,
            vp_q,
            param,
            ck,
            cv,
            idx_k,
            idx_v,
            kv_heads=kv_heads,
            kv_batch_size=1,
            cache_len=cache_len,
            head_size=head_dim,
            is_ring_buffer=True,
            scale_k=scale_k,
            scale_v=scale_v,
            k_bits=bits,
            v_bits=bits,
        )

    torch.manual_seed(12)
    kp_f = torch.randn(1, kv_heads, seq_len, head_dim, dtype=torch.float32)
    vp_f = torch.randn(1, kv_heads, seq_len, head_dim, dtype=torch.float32)
    param = torch.tensor([[[[6, 8, 8, 2, 0, 0, 0]]]], dtype=torch.int32)
    hi = 40 if bits == 8 else 7
    ck = torch.randint(
        -hi, hi, (1, kv_heads, cache_len, head_dim), dtype=torch.int8
    )
    cv = torch.randint(
        -hi, hi, (1, kv_heads, head_dim, cache_len), dtype=torch.int8
    )
    idx_k = torch.tensor([0, 0, 0, 0], dtype=torch.int32)
    idx_v = torch.tensor([0, 0, 0, 0], dtype=torch.int32)

    mod = Mod().eval()
    inputs = (kp_f, vp_f, param, ck, cv, idx_k, idx_v)
    edge_model = litert_torch.converter_v2.convert(mod, inputs)

    fb_model, _, ops = _extract_cache_update_ops(edge_model.model_content())
    self.assertLen(ops, 1)
    _, attrs, decomp_sg = ops[0]
    self.assertTrue(attrs["is_ring_buffer"])

    decomp_opcodes = _subgraph_opcodes(fb_model, decomp_sg)
    b = schema_fb.BuiltinOperator
    self.assertIn(b.GATHER_ND, decomp_opcodes)
    self.assertIn(b.SELECT_V2, decomp_opcodes)
    if bits == 8:
      self.assertNotIn(b.DEQUANTIZE, decomp_opcodes)
      self.assertNotIn(b.QUANTIZE, decomp_opcodes)
      with torch.no_grad():
        exp_k, exp_v = mod(*inputs)
      got_k, got_v = edge_model(*inputs)
      np.testing.assert_allclose(got_k, exp_k.numpy(), atol=1)
      np.testing.assert_allclose(got_v, exp_v.numpy(), atol=1)
    else:
      # INT4 ring write must preserve DEQUANTIZE/QUANTIZE around f32
      # GATHER_ND/SELECT_V2 so CPU fallback never hits unsupported INT4 kernels.
      self.assertIn(b.DEQUANTIZE, decomp_opcodes)
      self.assertIn(b.QUANTIZE, decomp_opcodes)
      for i in range(decomp_sg.OperatorsLength()):
        op = decomp_sg.Operators(i)
        code = fb_model.OperatorCodes(op.OpcodeIndex()).BuiltinCode()
        if code in (b.GATHER_ND, b.SELECT_V2):
          out_t = decomp_sg.Tensors(op.Outputs(0))
          self.assertEqual(out_t.Type(), schema_fb.TensorType.FLOAT32)

  def test_public_kv_quant_helpers(self):
    """Public `quantize_kv`, `annotate_kv`, and `dequantize_kv` lower cleanly."""
    scale = 0.05

    class Mod(torch.nn.Module):

      def forward(self, x):
        q = direct_cache_update.quantize_kv(x, scale, bits=8)
        q_ann = direct_cache_update.annotate_kv(q, scale, bits=8)
        return direct_cache_update.dequantize_kv(q_ann, scale, bits=8)

    torch.manual_seed(13)
    x = torch.randn(1, 2, 4, 8, dtype=torch.float32)
    mod = Mod().eval()
    edge_model = litert_torch.converter_v2.convert(mod, (x,))
    with torch.no_grad():
      exp = mod(x)
    got = edge_model(x)
    np.testing.assert_allclose(got, exp.numpy(), rtol=1e-4, atol=scale + 1e-4)

  def test_validation_errors(self):
    """Rejects invalid scales, dynamic layouts, group_size, and extra_attrs."""
    kp = torch.randn(1, 2, 2, 16)
    vp = torch.randn(1, 2, 2, 16)
    param = torch.zeros(1, 1, 1, 7, dtype=torch.int32)
    ck = torch.zeros(1, 2, 8, 16, dtype=torch.int8)
    cv = torch.zeros(1, 2, 16, 8, dtype=torch.int8)
    idx_k = torch.zeros(4, dtype=torch.int32)
    idx_v = torch.zeros(4, dtype=torch.int32)
    cks = torch.zeros(1, 2, 8, 2)
    cvs = torch.zeros(1, 2, 2, 8)
    base = dict(kv_heads=2, kv_batch_size=1, cache_len=8, head_size=16)

    for bad_scale in (0.0, -0.5, float("nan"), float("inf")):
      with self.assertRaisesRegex(ValueError, "finite and > 0"):
        direct_cache_update.direct_cache_update(
            kp,
            vp,
            param,
            ck,
            cv,
            idx_k,
            idx_v,
            scale_k=bad_scale,
            scale_v=0.1,
            **base,
        )

    with self.assertRaisesRegex(ValueError, "default layouts"):
      direct_cache_update.direct_cache_update(
          kp,
          vp,
          param,
          ck,
          cv,
          idx_k,
          idx_v,
          cache_k_scale=cks,
          cache_v_scale=cvs,
          k_ts_idx=3,
          **base,
      )

    with self.assertRaisesRegex(ValueError, "divisible"):
      direct_cache_update.direct_cache_update(
          kp,
          vp,
          param,
          ck,
          cv,
          idx_k,
          idx_v,
          cache_k_scale=cks,
          cache_v_scale=cvs,
          group_size=5,
          **base,
      )

    with self.assertRaisesRegex(ValueError, "scale_scheme"):
      direct_cache_update.direct_cache_update(
          kp,
          vp,
          param,
          ck,
          cv,
          idx_k,
          idx_v,
          cache_k_scale=cks,
          cache_v_scale=cvs,
          group_size=8,
          extra_attrs={"scale_scheme": "symmetric_full_range"},
          **base,
      )

    with self.assertRaisesRegex(ValueError, "k_rotation"):
      direct_cache_update.direct_cache_update(
          kp,
          vp,
          param,
          ck,
          cv,
          idx_k,
          idx_v,
          cache_k_scale=cks,
          cache_v_scale=cvs,
          group_size=8,
          extra_attrs={"k_rotation": "hadamard"},
          **base,
      )


if __name__ == "__main__":
  googletest.main()
