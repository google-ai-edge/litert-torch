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
"""Hermetic Converter V2 + TFLite/XNNPACK tests for prequant_layers."""

import os

from absl.testing import absltest
from absl.testing import parameterized
import litert_torch
from litert_torch._convert import converter_v2
from litert_torch.generative.export_hf.core.quantization_layer import prequant_layers
from litert_torch.generative.export_hf.model_ext.qwen4 import prequant_export
import numpy as np
import torch

_OSS_BLOCKWISE_DEQUANT_SKIP_REASON = (
    "Requires Converter V2 quant.blockwise_dequantize lowering "
    "(standalone litert-converter or tf-nightly >= 2026-12-04)."
)


def _build_weights_loader(
    module: torch.nn.Module, tensors: dict[str, torch.Tensor]
):
  """Returns a Converter V2 weights_loader delegating to `load_export_weight`."""
  base = lambda key: tensors[key]

  def loader(name: str) -> torch.Tensor:
    parts = name.split(".")
    cur = module
    for p in parts[:-1]:
      cur = getattr(cur, p)
    attr = parts[-1]
    fn = getattr(cur, "load_export_weight", None)
    if callable(fn):
      res = fn(base, ".".join(parts[:-1]), attr)
      if res is not None:
        return res
    return tensors[name]

  return loader


class PrequantLayersTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(testcase_name="block32", block_size=32),
      dict(testcase_name="block128", block_size=128),
  )
  @absltest.skipIf(
      litert_torch.config.in_oss,
      _OSS_BLOCKWISE_DEQUANT_SKIP_REASON,
  )
  def test_blockwise_embedding_int4_fp16_scales_meta_export_and_parity(
      self, block_size: int
  ):
    torch.manual_seed(0)
    rows, dim = 64, 128
    # Split into 2 shards to exercise Qwen4 sharded PLE streaming!
    codes = torch.randint(-8, 8, (rows, dim), dtype=torch.int8)
    scales = (torch.rand(rows, dim // block_size) * 0.25 + 0.05).to(
        torch.float16
    )
    packed = prequant_layers.pack_tflite_int4(codes)
    tensors = {
        "ple.shard_0.weight": packed[:32],
        "ple.shard_1.weight": packed[32:],
        "ple.shard_0.scale": scales[:32],
        "ple.shard_1.scale": scales[32:],
    }

    class _Model(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.emb = prequant_layers.PreQuantBlockwiseEmbedding(
            rows,
            dim,
            block_size,
            weight_keys=("ple.shard_0.weight", "ple.shard_1.weight"),
            scale_keys=("ple.shard_0.scale", "ple.shard_1.scale"),
        )

      def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.emb(ids)

    model = _Model().eval()
    sample_ids = torch.tensor([[0, 5, 31, 32, 63]], dtype=torch.int32)
    edge_model = converter_v2.convert(
        model,
        (sample_ids.to("meta"),),
        weights_loader=_build_weights_loader(model, tensors),
    )

    out_path = os.path.join(self.create_tempdir().full_path, "ple.tflite")
    edge_model.export(out_path)
    # Verify flatbuffer size is compact (packed INT4 ~4KB, not 32KB float32).
    self.assertLess(os.path.getsize(out_path), 12000)

    # Execute and verify numerical parity against dequantized reference.
    ref = (codes.float() * scales.float().repeat_interleave(block_size, dim=1))[
        sample_ids.long()
    ].numpy()
    actual = np.asarray(edge_model(sample_ids))
    np.testing.assert_allclose(actual, ref, atol=1e-3, rtol=1e-3)

  @absltest.skipIf(
      litert_torch.config.in_oss,
      _OSS_BLOCKWISE_DEQUANT_SKIP_REASON,
  )
  def test_blockwise_linear_int4_fp16_scales_meta_export_and_parity(self):
    torch.manual_seed(1)
    out_f, in_f, block_size = 32, 64, 32
    codes = torch.randint(-8, 8, (out_f, in_f), dtype=torch.int8)
    scales = (torch.rand(out_f, in_f // block_size) * 0.25 + 0.05).to(
        torch.float16
    )
    packed = prequant_layers.pack_tflite_int4(codes)
    tensors = {
        "fc.weight": packed,
        "fc.scale": scales,
    }

    class _Model(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.fc = prequant_layers.PreQuantBlockwiseLinear(
            out_f,
            in_f,
            block_size,
            weight_key="fc.weight",
            scale_key="fc.scale",
        )

      def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)

    model = _Model().eval()
    x = torch.randn(1, 4, in_f, dtype=torch.float32)
    edge_model = converter_v2.convert(
        model,
        (x.to("meta"),),
        weights_loader=_build_weights_loader(model, tensors),
    )

    w_ref = codes.float() * scales.float().repeat_interleave(block_size, dim=1)
    ref = torch.nn.functional.linear(x, w_ref).numpy()
    actual = np.asarray(edge_model(x))
    # DRQ int8 activation quantization introduces small ~1-2% rounding error.
    np.testing.assert_allclose(actual, ref, atol=0.15, rtol=0.05)

  def test_per_channel_linear_int8_meta_export_and_parity(self):
    torch.manual_seed(3)
    out_f, in_f = 32, 64
    codes = torch.randint(-127, 128, (out_f, in_f), dtype=torch.int8)
    scales = (torch.rand(out_f) * 0.1 + 0.01).to(torch.float32)
    tensors = {"fc.weight": codes}

    class _Model(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.fc = prequant_layers.PreQuantPerChannelLinear(
            out_f, in_f, scales, weight_keys=("fc.weight",)
        )

      def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)

    model = _Model().eval()
    x = torch.randn(1, 4, in_f, dtype=torch.float32)
    edge_model = converter_v2.convert(
        model,
        (x.to("meta"),),
        weights_loader=_build_weights_loader(model, tensors),
    )
    w_ref = codes.float() * scales[:, None]
    ref = torch.nn.functional.linear(x, w_ref).numpy()
    actual = np.asarray(edge_model(x))
    np.testing.assert_allclose(actual, ref, atol=1.0, rtol=0.05)

  def test_hadamard_int4_per_channel_linear_meta_export_and_parity(self):
    torch.manual_seed(5)
    out_f, in_f, hs = 32, 128, 64
    codes = torch.randint(-8, 8, (out_f, in_f), dtype=torch.int8)
    scales = (torch.rand(out_f) * 0.2 + 0.05).to(torch.float32)
    packed = prequant_layers.pack_tflite_int4(codes)
    tensors = {"fc.weight": packed}

    class _Model(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.fc = prequant_layers.PreQuantPerChannelLinear(
            out_f,
            in_f,
            scales,
            weight_keys=("fc.weight",),
            num_bits=4,
            hadamard_size=hs,
        )

      def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)

    model = _Model().eval()
    x = torch.randn(1, 4, in_f, dtype=torch.float32)
    edge_model = converter_v2.convert(
        model,
        (x.to("meta"),),
        weights_loader=_build_weights_loader(model, tensors),
    )
    h_codes, h_scale = prequant_layers.make_sylvester_hadamard_int8(hs)
    h_mat = h_codes.float() * h_scale
    x_rot = torch.nn.functional.linear(x.reshape(-1, hs), h_mat).reshape_as(x)
    w_rot_ref = codes.float() * scales[:, None]
    ref = torch.nn.functional.linear(x_rot, w_rot_ref).numpy()
    actual = np.asarray(edge_model(x))
    np.testing.assert_allclose(actual, ref, atol=0.3, rtol=0.05)

  def test_topk_router_int8_meta_export_and_parity(self):
    torch.manual_seed(4)
    num_experts, hidden_dim, top_k = 16, 64, 4
    codes = torch.randint(
        -127, 128, (num_experts, hidden_dim), dtype=torch.int8
    )
    scales = (torch.rand(num_experts) * 0.05 + 0.01).to(torch.float32)
    tensors = {"gate.weight": codes}

    class _Model(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.router = prequant_layers.PreQuantTopKRouter(
            num_experts=num_experts,
            hidden_dim=hidden_dim,
            top_k=top_k,
            norm_topk_prob=True,
            weight_scale=scales,
            weight_key="gate.weight",
        )

      def forward(self, x: torch.Tensor):
        return self.router(x)

    model = _Model().eval()
    x = torch.randn(1, 2, hidden_dim, dtype=torch.float32)
    edge_model = converter_v2.convert(
        model,
        (x.to("meta"),),
        weights_loader=_build_weights_loader(model, tensors),
    )
    w_ref = codes.float() * scales[:, None]
    logits_ref = torch.nn.functional.linear(x, w_ref).numpy()
    out = edge_model(x)
    assert isinstance(out, tuple)
    logits_act, scores_act, idx_act = out
    np.testing.assert_allclose(
        np.asarray(logits_act), logits_ref, atol=0.15, rtol=0.05
    )
    self.assertEqual(np.asarray(idx_act).shape, (1, 2, top_k))
    np.testing.assert_allclose(
        np.asarray(scores_act).sum(axis=-1), 1.0, atol=1e-4
    )

  @parameterized.named_parameters(
      dict(testcase_name="channelwise", gate_blocks=1, down_blocks=1),
      dict(testcase_name="blockwise", gate_blocks=2, down_blocks=2),
  )
  def test_moe_int4_fp16_scales_meta_export_and_parity(
      self, gate_blocks: int, down_blocks: int
  ):
    torch.manual_seed(2)
    num_experts, top_k, hidden_dim, inter_dim = 4, 2, 64, 32
    gate_codes = torch.randint(
        -8, 8, (inter_dim, num_experts, 1, hidden_dim), dtype=torch.int8
    )
    up_codes = torch.randint(
        -8, 8, (inter_dim, num_experts, 1, hidden_dim), dtype=torch.int8
    )
    down_codes = torch.randint(
        -8, 8, (hidden_dim, num_experts, 1, inter_dim), dtype=torch.int8
    )
    gate_scales = (
        torch.rand(inter_dim, num_experts, 1, gate_blocks) * 0.2 + 0.05
    ).to(torch.float16)
    up_scales = (
        torch.rand(inter_dim, num_experts, 1, gate_blocks) * 0.2 + 0.05
    ).to(torch.float16)
    down_scales = (
        torch.rand(hidden_dim, num_experts, 1, down_blocks) * 0.2 + 0.05
    ).to(torch.float16)

    tensors = {
        "moe.gate_w": prequant_layers.pack_tflite_int4(gate_codes),
        "moe.gate_s": gate_scales,
        "moe.up_w": prequant_layers.pack_tflite_int4(up_codes),
        "moe.up_s": up_scales,
        "moe.down_w": prequant_layers.pack_tflite_int4(down_codes),
        "moe.down_s": down_scales,
    }

    class _Model(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.experts = prequant_layers.PreQuantInt4MoEExperts(
            num_experts=num_experts,
            num_active_experts=top_k,
            hidden_dim=hidden_dim,
            intermediate_dim=inter_dim,
            gate_weight_key="moe.gate_w",
            gate_scale_key="moe.gate_s",
            up_weight_key="moe.up_w",
            up_scale_key="moe.up_s",
            down_weight_key="moe.down_w",
            down_scale_key="moe.down_s",
            gate_blocks_per_row=gate_blocks,
            down_blocks_per_row=down_blocks,
            activation="silu",
        )

      def forward(self, x, idx, weights):
        return self.experts(x, idx, weights)

    model = _Model().eval()
    x = torch.randn(1, 3, hidden_dim, dtype=torch.float32)
    idx = torch.tensor([[[0, 2], [1, 3], [2, 0]]], dtype=torch.int32)
    weights = torch.tensor([[[0.6, 0.4], [0.7, 0.3], [0.5, 0.5]]])

    # Export through Converter V2 to flatbuffer (verifies i4 retyping +
    # prepacked uint8 streaming + fp16 scale tensor serialization).
    out_dir = self.create_tempdir().full_path
    edge_model = converter_v2.convert(
        model,
        (x.to("meta"), idx.to("meta"), weights.to("meta")),
        weights_loader=_build_weights_loader(model, tensors),
    )
    out_path = os.path.join(out_dir, "moe_int4.tflite")
    edge_model.export(out_path)
    self.assertTrue(os.path.isfile(out_path))
    with open(out_path, "rb") as f:
      raw = f.read()
    self.assertIn(b"moe", raw)
    self.assertIn(b"int4", raw)
    # Verify the 3 INT4 MoE weight tensors carry symmetric affine quantization
    # metadata (zero_point == 0) required by ML Drift GPU's moe_experts_parser,
    # and that quantize(dequantize(w)) folded away with 0 extra Q/DQ ops.
    from tensorflow.lite.python import schema_py_generated as schema_fb  # pylint: disable=g-import-not-at-top,g-direct-tensorflow-import

    fb_model = schema_fb.Model.GetRootAs(raw, 0)
    sg = fb_model.Subgraphs(0)
    op_codes = [
        fb_model.OperatorCodes(sg.Operators(i).OpcodeIndex()).BuiltinCode()
        for i in range(sg.OperatorsLength())
    ]
    self.assertNotIn(schema_fb.BuiltinOperator.QUANTIZE, op_codes)
    self.assertNotIn(schema_fb.BuiltinOperator.DEQUANTIZE, op_codes)
    moe_ops = [
        sg.Operators(i)
        for i in range(sg.OperatorsLength())
        if fb_model.OperatorCodes(sg.Operators(i).OpcodeIndex()).BuiltinCode()
        == schema_fb.BuiltinOperator.CUSTOM
    ]
    self.assertLen(moe_ops, 1)
    for idx in (3, 5, 7):
      t = sg.Tensors(moe_ops[0].Inputs(idx))
      self.assertEqual(t.Type(), schema_fb.TensorType.INT4)
      q = t.Quantization()
      self.assertIsNotNone(q)
      self.assertGreater(q.ZeroPointLength(), 0)
      self.assertTrue(np.all(q.ZeroPointAsNumpy() == 0))

  def test_hc_down_scale_folding_per_channel_and_blockwise(self):
    class _FakeHC(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.hc_count = 4
        self.use_hc_composites = False
        self.hc_down_scale_folded = False
        self.input_mix_weight_down = torch.nn.Linear(64, 16, bias=False)
        self.block_inject_weight = torch.nn.Linear(64, 4, bias=False)
        self.input_mix_down_inject = torch.nn.Linear(64, 20, bias=False)

    # 1. Per-channel INT8 (rc_b32): scales folded by 1/4 = 0.25.
    down_s = torch.full((16,), 0.4, dtype=torch.float32)
    inj_s = torch.full((4,), 0.8, dtype=torch.float32)
    fake_tensors = {
        "hc.input_mix_weight_down.weight": torch.ones(
            (16, 64), dtype=torch.int8
        ),
        "hc.input_mix_weight_down.weight_scale": down_s,
        "hc.block_inject_weight.weight": torch.ones((4, 64), dtype=torch.int8),
        "hc.block_inject_weight.weight_scale": inj_s,
    }
    quant_config = {
        "modules": {
            "hc.input_mix_weight_down": {
                "kind": "per_channel_linear",
                "num_bits": 8,
            },
            "hc.block_inject_weight": {
                "kind": "per_channel_linear",
                "num_bits": 8,
            },
        }
    }
    root = torch.nn.Module()
    root.hc = _FakeHC()
    loader = prequant_export.Qwen4PreQuantWeightsLoader(
        fake_tensors.__getitem__, quant_config
    )
    self.assertFalse(root.hc.hc_down_scale_folded)
    with loader.prepare_export_modules(root):
      self.assertTrue(root.hc.hc_down_scale_folded)
      rep = root.hc.input_mix_down_inject
      self.assertIsInstance(rep, prequant_layers.PreQuantPerChannelLinear)
      expected = torch.cat([down_s, inj_s], dim=0) * 0.25
      np.testing.assert_allclose(
          rep._weight_scale.numpy(), expected.numpy(), rtol=1e-6, atol=1e-6
      )
    self.assertFalse(root.hc.hc_down_scale_folded)

    # 2. Blockwise INT4 (cw_b32): scale_multiplier=0.25 applied on load.
    bw_down_s = torch.full((16, 2), 0.5, dtype=torch.float16)
    bw_inj_s = torch.full((4, 2), 1.0, dtype=torch.float16)
    bw_tensors = {
        "hc.input_mix_weight_down.weight": torch.zeros(
            (16, 32), dtype=torch.uint8
        ),
        "hc.input_mix_weight_down.weight_scale": bw_down_s,
        "hc.block_inject_weight.weight": torch.zeros(
            (4, 32), dtype=torch.uint8
        ),
        "hc.block_inject_weight.weight_scale": bw_inj_s,
    }
    bw_config = {
        "modules": {
            "hc.input_mix_weight_down": {
                "kind": "blockwise_linear",
                "block_size": 32,
            },
            "hc.block_inject_weight": {
                "kind": "blockwise_linear",
                "block_size": 32,
            },
        }
    }
    bw_loader = prequant_export.Qwen4PreQuantWeightsLoader(
        bw_tensors.__getitem__, bw_config
    )
    with bw_loader.prepare_export_modules(root):
      self.assertTrue(root.hc.hc_down_scale_folded)
      rep = root.hc.input_mix_down_inject
      self.assertIsInstance(rep, prequant_layers.PreQuantBlockwiseLinear)
      loaded_s = rep.load_export_weight(
          bw_tensors.__getitem__, "hc.input_mix_down_inject", "weight_scale"
      )
      self.assertIsNotNone(loaded_s)
      assert loaded_s is not None
      expected_bw = torch.cat([bw_down_s, bw_inj_s], dim=0) * 0.25
      np.testing.assert_allclose(
          loaded_s.float().numpy(),
          expected_bw.float().numpy(),
          rtol=1e-4,
          atol=1e-4,
      )
    self.assertFalse(root.hc.hc_down_scale_folded)

  def test_multi_root_prepare_export_modules_does_not_double_replace_moe(self):
    """Shared static_model across prefill/decode roots preserves MoE config."""

    class _FakeCfg:
      num_experts_per_tok = 4
      hidden_act = "gelu_tanh"
      gate_softcap = 30.0
      up_softcap = 20.0

    class _FakeExperts(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.config = _FakeCfg()

    class _FakeRouter(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.top_k = 4
        self.num_experts = 8
        self.hidden_dim = 64
        self.norm_topk_prob = False

    class _FakeMlp(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.experts = _FakeExperts()
        self.gate = _FakeRouter()

    class _SharedModel(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.mlp = _FakeMlp()

    class _SigRoot(torch.nn.Module):

      def __init__(self, shared):
        super().__init__()
        self.static_model = shared

    shared = _SharedModel()
    prefill = _SigRoot(shared)
    decode = _SigRoot(shared)
    tensors = {
        "mlp.gate.weight_scale": torch.ones((8,), dtype=torch.float32),
        "mlp.gate.weight": torch.zeros((8, 64), dtype=torch.int8),
    }
    quant_cfg = {
        "modules": {
            "mlp.experts": {
                "kind": "moe_int4",
                "num_experts": 8,
                "hidden_dim": 64,
                "intermediate_dim": 32,
                "gate_blocks_per_row": 2,
                "down_blocks_per_row": 1,
            },
            "mlp.gate": {"kind": "per_channel_linear"},
        }
    }
    loader = prequant_export.Qwen4PreQuantWeightsLoader(
        tensors.__getitem__, quant_cfg
    )
    with loader.prepare_export_modules(prefill, decode):
      self.assertIsInstance(
          shared.mlp.experts, prequant_layers.PreQuantInt4MoEExperts
      )
      self.assertEqual(shared.mlp.experts.num_active_experts, 4)
      self.assertEqual(shared.mlp.experts.activation, "gelu_tanh")
      self.assertEqual(shared.mlp.experts.gate_softcap, 30.0)
      self.assertEqual(shared.mlp.experts.up_softcap, 20.0)
      self.assertIsInstance(shared.mlp.gate, prequant_layers.PreQuantTopKRouter)
      self.assertEqual(shared.mlp.gate.top_k, 4)
      self.assertFalse(shared.mlp.gate.norm_topk_prob)

  def test_small_int4_linear_unpacks_below_min_packed_elements(self):
    """Tiny INT4 linear (<=64 elems) unpacks to int8 instead of crashing."""
    codes = torch.randint(-7, 8, (2, 16), dtype=torch.int8)
    packed = prequant_layers.pack_tflite_int4(codes)
    scales = torch.ones((2, 1), dtype=torch.float16)
    tensors = {"w": packed, "s": scales}
    layer = prequant_layers.PreQuantBlockwiseLinear(
        2, 16, block_size=16, weight_key="w", scale_key="s"
    )
    loaded = layer.load_export_weight(tensors.__getitem__, "", "weight")
    self.assertIsNotNone(loaded)
    assert loaded is not None
    self.assertEqual(loaded.dtype, torch.int8)
    self.assertEqual(tuple(loaded.shape), (2, 16))
    self.assertTrue(torch.equal(loaded, codes))

  def test_blockwise_dequantize_asymmetric_three_operand(self):
    """3-operand asymmetric quant.blockwise_dequantize retypes & converts."""
    out_f, in_f, bs = 16, 64, 32

    class _AsymLinear(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.register_buffer(
            "w",
            torch.empty((out_f, in_f), dtype=torch.int8, device="meta"),
            persistent=False,
        )
        self.register_buffer(
            "s",
            torch.empty(
                (out_f, in_f // bs), dtype=torch.float16, device="meta"
            ),
            persistent=False,
        )
        self.register_buffer(
            "zp",
            torch.empty(
                (out_f, in_f // bs), dtype=torch.float16, device="meta"
            ),
            persistent=False,
        )

      def forward(self, x):
        w_f = prequant_layers.blockwise_dequantize(
            self.w, self.s, [1, bs], 4, self.zp
        )
        return torch.nn.functional.linear(x, w_f)

    codes = torch.randint(-7, 8, (out_f, in_f), dtype=torch.int8)
    packed = prequant_layers.pack_tflite_int4(codes)
    scales = torch.full((out_f, in_f // bs), 0.125, dtype=torch.float16)
    zps = torch.full((out_f, in_f // bs), -0.5, dtype=torch.float16)
    tensors = {"w": packed, "s": scales, "zp": zps}
    mod = _AsymLinear().eval()
    x = torch.randn(1, 2, in_f, dtype=torch.float32)
    edge_model = converter_v2.convert(
        mod, (x.to("meta"),), weights_loader=tensors.__getitem__
    )
    out_path = os.path.join(self.create_tempdir().full_path, "asym_bw.tflite")
    edge_model.export(out_path)
    self.assertGreater(os.path.getsize(out_path), 0)

  def test_fused_per_channel_linear_applies_row_combiner(self):
    # Verify that fused `per_channel_linear` applies `row_combiner` to both
    # `weight_scale` and `weight` (e.g. `[Q, K, V, Gate]` reordering for
    # `use_qkv_norm_rope_composite=True`).
    class _FusedAttn(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.num_heads = 2
        self.num_key_value_heads = 1
        self.head_dim = 4
        self.use_qkv_norm_rope_composite = True
        self.qkv_proj = torch.nn.Linear(8, 24, bias=False)

    model = _FusedAttn()
    modules_meta = {
        "q_proj": {"kind": "per_channel_linear"},
        "k_proj": {"kind": "per_channel_linear"},
        "v_proj": {"kind": "per_channel_linear"},
    }
    # q_proj has [Q0 (4), G0 (4), Q1 (4), G1 (4)] -> 16 rows.
    q_s = torch.tensor([1.0] * 4 + [10.0] * 4 + [2.0] * 4 + [20.0] * 4)
    k_s = torch.full((4,), 3.0)
    v_s = torch.full((4,), 4.0)
    q_w = q_s.to(torch.int8).unsqueeze(1).expand(16, 8).contiguous()
    k_w = k_s.to(torch.int8).unsqueeze(1).expand(4, 8).contiguous()
    v_w = v_s.to(torch.int8).unsqueeze(1).expand(4, 8).contiguous()
    tensors = {
        "q_proj.weight": q_w,
        "q_proj.weight_scale": q_s,
        "k_proj.weight": k_w,
        "k_proj.weight_scale": k_s,
        "v_proj.weight": v_w,
        "v_proj.weight_scale": v_s,
    }
    loader = prequant_export.Qwen4PreQuantWeightsLoader(
        tensors.__getitem__, {"modules": modules_meta}
    )
    with loader.prepare_export_modules(model):
      self.assertIsInstance(
          model.qkv_proj, prequant_layers.PreQuantPerChannelLinear
      )
      # Reordered to [Q0, Q1, K, V, G0, G1] = [1, 2, 3, 4, 10, 20].
      expected_scales = torch.tensor(
          [1.0] * 4 + [2.0] * 4 + [3.0] * 4 + [4.0] * 4 + [10.0] * 4 + [20.0] * 4
      )
      torch.testing.assert_close(model.qkv_proj._weight_scale, expected_scales)  # pylint: disable=protected-access
      loaded_w = model.qkv_proj.load_export_weight(
          tensors.__getitem__, "qkv_proj", "weight"
      )
      expected_w = (
          expected_scales.to(torch.int8).unsqueeze(1).expand(24, 8).contiguous()
      )
      self.assertTrue(torch.equal(loaded_w, expected_w))


if __name__ == "__main__":
  absltest.main()
