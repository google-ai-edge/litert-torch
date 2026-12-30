# Copyright 2026 The LiteRT Torch Authors.
#
# Licensed under the Apache License, Version 2.0 (the License);
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an AS IS BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Tests for Qwen3 model export patches."""

import litert_torch.generative.export_hf  # pylint: disable=unused-import
from absl.testing import parameterized
import litert_torch
from litert_torch.generative.export_hf.core import exportable_module_config
from litert_torch.generative.export_hf.model_ext import extension as extension_lib
from litert_torch.generative.export_hf.model_ext import patches as patches_lib
from litert_torch.generative.export_hf.model_ext.qwen3 import extension as qwen3_extension
from litert_torch.generative.export_hf.model_ext.qwen3 import patch
from litert_torch.generative.layers import rotary_position_embedding as rotary_pos_emb
import torch
from transformers.models.qwen3 import modeling_qwen3
from transformers.models.qwen3_moe import configuration_qwen3_moe
from transformers.models.qwen3_moe import modeling_qwen3_moe

from absl.testing import absltest as googletest


def _get_dummy_qwen3_config():
  config = modeling_qwen3.Qwen3Config(
      head_dim=16,
      num_attention_heads=4,
      num_key_value_heads=2,
      hidden_size=64,
      intermediate_size=128,
      sliding_window=None,
      attention_dropout=0.0,
      hidden_act="silu",
      num_hidden_layers=2,
      rope_parameters={"rope_type": "default", "rope_theta": 1000000.0},
  )
  config._attn_implementation = "eager"
  return config


def _get_dummy_qwen3_moe_config():
  config = configuration_qwen3_moe.Qwen3MoeConfig(
      vocab_size=256,
      num_attention_heads=4,
      num_key_value_heads=2,
      hidden_size=64,
      intermediate_size=128,
      moe_intermediate_size=32,
      num_experts=4,
      num_experts_per_tok=2,
      norm_topk_prob=True,
      decoder_sparse_step=1,
      mlp_only_layers=[0],
      attention_dropout=0.0,
      hidden_act="silu",
      num_hidden_layers=2,
      rope_parameters={"rope_type": "default", "rope_theta": 1000000.0},
  )
  config._attn_implementation = "eager"
  return config


def _get_dummy_position_embeddings(batch_size, seq_len, head_dim):
  c = torch.randn(batch_size, seq_len, head_dim // 2)
  s = torch.randn(batch_size, seq_len, head_dim // 2)
  cos = torch.cat([c, c], dim=-1)
  sin = torch.cat([s, s], dim=-1)
  return (cos, sin)


class PatchTest(parameterized.TestCase):

  def test_rms_norm_on_meta_device(self):
    norm = patch.Qwen3RMSNorm(hidden_size=64).to("meta")
    x = torch.empty(1, 4, 64, device="meta")

    out = norm(x)

    self.assertEqual(out.device, torch.device("meta"))
    self.assertEqual(out.shape, x.shape)

  def test_fused_qwen3_attention_qkv(self):
    config = _get_dummy_qwen3_config()
    original_attn = modeling_qwen3.Qwen3Attention(config, layer_idx=0)
    fused_attn = patch.FusedQwen3Attention(original_attn, fuse_qkv=True)

    batch_size = 2
    seq_len = 4
    hidden_states = torch.randn(batch_size, seq_len, config.hidden_size)
    position_embeddings = _get_dummy_position_embeddings(
        batch_size, seq_len, config.head_dim
    )

    with torch.no_grad():
      expected_output, _ = original_attn(
          hidden_states=hidden_states,
          position_embeddings=position_embeddings,
          attention_mask=None,
      )
      actual_output, _ = fused_attn(
          hidden_states=hidden_states,
          position_embeddings=position_embeddings,
          attention_mask=None,
      )

    self.assertTrue(
        torch.allclose(expected_output, actual_output, rtol=1e-5, atol=1e-5),
        "Group QKV Attention Output Mismatch.\n"
        f"Expected: {expected_output}\nActual: {actual_output}",
    )

  def test_fused_qwen3_mlp_gate_up(self):
    config = _get_dummy_qwen3_config()
    original_mlp = modeling_qwen3.Qwen3MLP(config)
    fused_mlp = patch.FusedQwen3MLP(original_mlp)

    batch_size = 2
    seq_len = 4
    x = torch.randn(batch_size, seq_len, config.hidden_size)

    with torch.no_grad():
      expected_output = original_mlp(x)
      actual_output = fused_mlp(x)

    self.assertTrue(
        torch.allclose(expected_output, actual_output, rtol=1e-5, atol=1e-5),
        "Fused Gate+Up MLP Output Mismatch.\n"
        f"Expected: {expected_output}\nActual: {actual_output}",
    )

  def test_fused_qwen3_mlp_swiglu_composite(self):
    config = _get_dummy_qwen3_config()
    original_mlp = modeling_qwen3.Qwen3MLP(config)
    fused_mlp = patch.FusedQwen3MLP(original_mlp, use_swiglu_composite=True)

    batch_size = 2
    seq_len = 4
    x = torch.randn(batch_size, seq_len, config.hidden_size)

    with torch.no_grad():
      expected_output = original_mlp(x)
      actual_output = fused_mlp(x)

    self.assertTrue(
        torch.allclose(expected_output, actual_output, rtol=1e-5, atol=1e-5),
        "Fused SwiGLU Composite MLP Output Mismatch.\n"
        f"Expected: {expected_output}\nActual: {actual_output}",
    )

  def test_convert_full_model_layers(self):
    config = _get_dummy_qwen3_config()
    model = modeling_qwen3.Qwen3ForCausalLM(config).eval()

    export_config = exportable_module_config.ExportableModuleConfig(
        model="dummy",
        output_dir=None,
        fuse_gate_up=True,
        use_swiglu_composite=True,
        fuse_qkv=True,
        use_qkv_norm_rope_composite=True,
    )

    with patch.patch_qwen3_model(model, export_config):
      # 1. Test MLP conversion
      mlp = model.model.layers[0].mlp
      x = torch.randn(1, 4, config.hidden_size)
      edge_mlp = litert_torch.convert(mlp, (x,))
      self.assertIsNotNone(edge_mlp)

      # 2. Test attention wrapper
      class AttnWrapper(torch.nn.Module):

        def __init__(self, attn):
          super().__init__()
          self.attn = attn

        def forward(self, h, pos):
          return self.attn(h, position_ids=pos)[0]

      attn_wrap = AttnWrapper(model.model.layers[0].self_attn).eval()
      pos = torch.arange(4, dtype=torch.int32).unsqueeze(0)
      edge_attn = litert_torch.convert(attn_wrap, (x, pos))
      self.assertIsNotNone(edge_attn)

  def test_patch_qwen3_model_with_single_gpu_composites_flag(self):
    torch.manual_seed(0)
    config = _get_dummy_qwen3_config()
    config.vocab_size = 256
    model = modeling_qwen3.Qwen3ForCausalLM(config).eval()

    input_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    with torch.no_grad():
      expected_logits = model(input_ids=input_ids).logits

    export_config = exportable_module_config.ExportableModuleConfig(
        model="dummy",
        apply_gpu_composites=True,
    )

    with patch.patch_qwen3_model(model, export_config):
      for layer in model.model.layers:
        self.assertIsInstance(layer.mlp, patch.FusedQwen3MLP)
        self.assertTrue(layer.mlp.use_swiglu_composite)
        self.assertIsInstance(layer.self_attn, patch.FusedQwen3Attention)
        self.assertTrue(layer.self_attn.fuse_qkv)
        self.assertTrue(layer.self_attn.use_qkv_norm_rope_composite)

      with torch.no_grad():
        actual_logits = model(input_ids=input_ids).logits
      torch.testing.assert_close(
          actual_logits, expected_logits, rtol=1e-4, atol=1e-4
      )

  def test_fused_qwen3_attention_accepts_cache_kwarg(self):
    torch.manual_seed(0)
    config = _get_dummy_qwen3_config()
    original_attn = modeling_qwen3.Qwen3Attention(config, layer_idx=0)
    fused_attn = patch.FusedQwen3Attention(original_attn, fuse_qkv=True)

    hidden_states = torch.randn(1, 4, config.hidden_size)
    position_ids = torch.arange(4).unsqueeze(0)
    rotary_emb = modeling_qwen3.Qwen3RotaryEmbedding(config)
    position_embeddings = rotary_emb(hidden_states, position_ids)

    class _DummyCache:

      def __init__(self):
        self.calls = 0

      def update(self, k, v, layer_idx, *args, **kwargs):
        del layer_idx, args, kwargs
        self.calls += 1
        return k + 0.5, v + 0.5

    cache = _DummyCache()
    legacy_cache = _DummyCache()
    with torch.no_grad():
      out_cache, _ = fused_attn(
          hidden_states=hidden_states,
          position_embeddings=position_embeddings,
          cache=cache,
      )
      out_legacy, _ = fused_attn(
          hidden_states=hidden_states,
          position_embeddings=position_embeddings,
          past_key_values=legacy_cache,
      )
      out_uncached, _ = fused_attn(
          hidden_states=hidden_states,
          position_embeddings=position_embeddings,
      )
    self.assertEqual(cache.calls, 1)
    self.assertEqual(legacy_cache.calls, 1)
    torch.testing.assert_close(out_cache, out_legacy)
    self.assertFalse(torch.allclose(out_cache, out_uncached))

  def test_qwen3_moe_extension_and_rms_norm_patch(self):
    ext = extension_lib.get_model_extension("qwen3_moe")
    self.assertIsInstance(ext, qwen3_extension.Qwen3Extension)
    self.assertTrue(ext.is_causal_text_model)
    model_type_proto = ext.get_llm_model_type_proto(
        _get_dummy_qwen3_moe_config()
    )
    self.assertEqual(model_type_proto.WhichOneof("model_type"), "qwen3")

    moe_defaults = ext.get_export_defaults(
        {"model_type": "qwen3_moe", "hidden_size": 2048}, target="cpu_gpu"
    )
    self.assertEqual(
        moe_defaults.export_kwargs["quantization_recipe"],
        "dynamic_wi4b32_afp32",
    )
    moe_npu_defaults = ext.get_export_defaults(
        {"model_type": "qwen3_moe", "hidden_size": 2048}, target="npu"
    )
    self.assertEqual(
        moe_npu_defaults.export_kwargs["quantization_recipe"],
        "dynamic_wi8_afp32",
    )
    dense_1p7b_defaults = ext.get_export_defaults(
        {"model_type": "qwen3", "hidden_size": 2048}, target="cpu_gpu"
    )
    self.assertEqual(
        dense_1p7b_defaults.export_kwargs["quantization_recipe"],
        "dynamic_wi8_afp32",
    )

    torch.manual_seed(0)
    orig_cls = modeling_qwen3_moe.Qwen3MoeRMSNorm
    orig_norm = orig_cls(64, eps=1e-6)
    orig_norm.weight.data.uniform_(0.5, 1.5)
    x = torch.randn(2, 4, 64)

    with patch.qwen3_litert_patch():
      self.assertIs(modeling_qwen3_moe.Qwen3MoeRMSNorm, patch.Qwen3RMSNorm)
      patched_norm = modeling_qwen3_moe.Qwen3MoeRMSNorm(64, eps=1e-6)
      patched_norm.weight.data.copy_(orig_norm.weight)
      with torch.no_grad():
        torch.testing.assert_close(
            patched_norm(x), orig_norm(x), rtol=1e-5, atol=1e-5
        )
    self.assertIs(modeling_qwen3_moe.Qwen3MoeRMSNorm, orig_cls)

  def test_patch_qwen3_moe_model_parity_and_restoration(self):
    torch.manual_seed(0)
    config = _get_dummy_qwen3_moe_config()
    model = modeling_qwen3_moe.Qwen3MoeForCausalLM(config).eval()
    with torch.no_grad():
      for module in model.modules():
        if isinstance(module, modeling_qwen3_moe.Qwen3MoeExperts):
          module.gate_up_proj.normal_(std=0.02)
          module.down_proj.normal_(std=0.02)
        elif isinstance(module, modeling_qwen3_moe.Qwen3MoeTopKRouter):
          module.weight.normal_(std=0.02)

    input_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    with torch.no_grad():
      expected_logits = model(input_ids=input_ids).logits

    export_config = exportable_module_config.ExportableModuleConfig(
        model="dummy",
        apply_gpu_composites=True,
    )
    with patches_lib.patch_model(model, "qwen3_moe", export_config):
      self.assertIsInstance(model.model.layers[0].mlp, patch.FusedQwen3MLP)
      self.assertTrue(model.model.layers[0].mlp.use_swiglu_composite)
      moe_gate = model.model.layers[1].mlp.gate
      self.assertIsInstance(moe_gate, patch.LiteRTSoftmaxTopKRouter)
      self.assertFalse(moe_gate.use_int32_indices)
      for layer in model.model.layers:
        self.assertIsInstance(layer.self_attn, patch.FusedQwen3Attention)
        self.assertTrue(layer.self_attn.fuse_qkv)
        self.assertTrue(layer.self_attn.use_qkv_norm_rope_composite)
      with torch.no_grad():
        actual_logits = model(input_ids=input_ids).logits
      torch.testing.assert_close(
          actual_logits, expected_logits, rtol=1e-4, atol=1e-4
      )

    self.assertIsInstance(
        model.model.layers[0].mlp, modeling_qwen3_moe.Qwen3MoeMLP
    )
    self.assertIsInstance(
        model.model.layers[1].mlp.gate, modeling_qwen3_moe.Qwen3MoeTopKRouter
    )
    for layer in model.model.layers:
      self.assertIsInstance(
          layer.self_attn, modeling_qwen3_moe.Qwen3MoeAttention
      )

  @parameterized.named_parameters(
      ("normalized", True),
      ("unnormalized", False),
  )
  def test_topk_router_int32_toggle_and_export(self, norm_topk_prob: bool):
    torch.manual_seed(42)
    config = _get_dummy_qwen3_moe_config()
    config.norm_topk_prob = norm_topk_prob
    orig_router = modeling_qwen3_moe.Qwen3MoeTopKRouter(config).eval()
    with torch.no_grad():
      orig_router.weight.normal_(std=0.05)
    router = patch.LiteRTSoftmaxTopKRouter(orig_router).eval()
    self.assertFalse(router.use_int32_indices)

    hidden_states = torch.randn(2, 4, config.hidden_size)
    with torch.no_grad():
      hf_logits, hf_weights, hf_indices = orig_router(hidden_states)
      ref_logits, ref_weights, ref_indices = router(hidden_states)
      router.use_int32_indices = True
      logits, weights, indices = router(hidden_states)

    self.assertEqual(ref_indices.dtype, torch.int64)
    self.assertEqual(indices.dtype, torch.int32)
    self.assertTrue(torch.equal(hf_indices, ref_indices))
    self.assertTrue(torch.equal(ref_indices, indices.long()))
    torch.testing.assert_close(ref_logits, hf_logits)
    torch.testing.assert_close(ref_weights, hf_weights)
    torch.testing.assert_close(logits, ref_logits)
    torch.testing.assert_close(weights, ref_weights)

    exported = torch.export.export(router, (hidden_states,))
    targets = [
        str(node.target)
        for node in exported.graph.nodes
        if node.op == "call_function"
    ]
    self.assertTrue(any("tfl.topk_v2" in t for t in targets), targets)
    self.assertFalse(any("aten.topk" in t for t in targets), targets)


if __name__ == "__main__":
  googletest.main()
