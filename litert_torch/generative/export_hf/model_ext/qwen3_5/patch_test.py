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
"""Tests for Qwen3.5 model patch."""

import importlib.metadata
import types
from typing import Any

orig_version = importlib.metadata.version


def patched_version(distribution_name: str) -> str:
  if distribution_name == "torchao":
    return "0.4.0"
  return orig_version(distribution_name)


importlib.metadata.version = patched_version

from absl.testing import absltest
from absl.testing import parameterized
import litert_torch
from litert_torch.generative.export_hf.core import export_lib
from litert_torch.generative.export_hf.core import exportable_module_config
from litert_torch.generative.export_hf.core import weights_loader as weights_loader_lib
from litert_torch.generative.export_hf.model_ext import patches as patches_lib
from litert_torch.generative.export_hf.model_ext.qwen3 import patch as qwen3_patch
from litert_torch.generative.export_hf.model_ext.qwen3_5 import extension as qwen3_5_extension
from litert_torch.generative.export_hf.model_ext.qwen3_5 import modeling_qwen3_5_static
from litert_torch.generative.export_hf.model_ext.qwen3_5 import patch
from litert_torch.generative.layers import moe as moe_lib
import torch
from transformers.models.qwen3_5 import configuration_qwen3_5
from transformers.models.qwen3_5 import modeling_qwen3_5
from transformers.models.qwen3_5 import modular_qwen3_5
from transformers.models.qwen3_5_moe import configuration_qwen3_5_moe
from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe


class Qwen3_5PatchTest(parameterized.TestCase):

  def _make_config(self, partial_rotary_factor: float = 0.25) -> Any:
    cfg = configuration_qwen3_5.Qwen3_5TextConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        layer_types=["linear_attention", "full_attention"],
        rope_parameters={
            "rope_theta": 10000.0,
            "partial_rotary_factor": partial_rotary_factor,
        },
        rms_norm_eps=1e-6,
    )
    cfg._attn_implementation = "eager"
    return cfg

  def _make_moe_config(self) -> Any:
    cfg = configuration_qwen3_5_moe.Qwen3_5MoeTextConfig(
        vocab_size=256,
        hidden_size=64,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        num_experts=4,
        num_experts_per_tok=2,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        layer_types=["linear_attention", "full_attention"],
        rope_parameters={
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.25,
        },
        rms_norm_eps=1e-6,
    )
    cfg._attn_implementation = "eager"
    return cfg

  def test_qwen3_5_rms_norm_equivalence(self):
    torch.manual_seed(0)
    orig_norm = modeling_qwen3_5.Qwen3_5RMSNorm(64, eps=1e-6)
    orig_norm.weight.data.uniform_(-0.2, 0.2)

    fused_norm = patch.Qwen3_5RMSNorm(64, eps=1e-6)
    fused_norm.weight = torch.nn.Parameter(
        orig_norm.weight.to(torch.float32) + 1.0
    )

    self.assertIn("eps=1e-06", fused_norm.extra_repr())
    x = torch.randn(2, 5, 64)
    expected = orig_norm(x)
    actual = fused_norm(x)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

  def test_qwen3_5_rms_norm_gated_equivalence(self):
    torch.manual_seed(0)
    orig_norm = modeling_qwen3_5.Qwen3_5RMSNormGated(64, eps=1e-6)
    orig_norm.weight.data.uniform_(0.5, 1.5)

    fused_norm = modeling_qwen3_5_static.Qwen3_5RMSNormGated(64, eps=1e-6)
    fused_norm.weight = torch.nn.Parameter(orig_norm.weight.clone())

    self.assertIn("eps=1e-06", fused_norm.extra_repr())
    x = torch.randn(2, 5, 4, 64)
    gate = torch.randn(2, 5, 4, 64)
    expected = orig_norm(x, gate)
    actual = fused_norm(x, gate)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

  def test_l2norm_with_folded_scale_equivalence(self):
    torch.manual_seed(0)
    x = torch.randn(2, 5, 4, 128)
    eps = 1e-6
    scale = 1.0 / (128**0.5)
    expected = (
        x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)
    ) * scale
    actual = modeling_qwen3_5_static.l2norm(x, dim=-1, eps=eps, scale=scale)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

  @parameterized.named_parameters(
      dict(testcase_name="fused_gate_up_only", use_swiglu_composite=False),
      dict(testcase_name="swiglu_composite", use_swiglu_composite=True),
  )
  def test_fused_qwen3_5_mlp_equivalence(self, use_swiglu_composite: bool):
    torch.manual_seed(0)
    cfg = self._make_config()
    orig_mlp = modeling_qwen3_5.Qwen3_5MLP(cfg, cfg.intermediate_size).eval()
    fused_mlp = patch.FusedQwen3_5MLP(
        orig_mlp, use_swiglu_composite=use_swiglu_composite
    ).eval()

    x = torch.randn(1, 4, cfg.hidden_size)
    with torch.no_grad():
      expected = orig_mlp(x)
      actual = fused_mlp(x)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

  def test_fused_qwen3_5_mlp_rejects_non_silu_activation(self):
    cfg = self._make_config()
    orig_mlp = modeling_qwen3_5.Qwen3_5MLP(cfg, cfg.intermediate_size).eval()
    orig_mlp.act_fn = torch.nn.GELU()
    with self.assertRaisesRegex(ValueError, "Expected SiLU activation"):
      patch.FusedQwen3_5MLP(orig_mlp, use_swiglu_composite=True)

  @parameterized.named_parameters(
      dict(testcase_name="prefill", seq_len=8),
      dict(testcase_name="decode", seq_len=1),
  )
  def test_fuse_zba_projections_equivalence(self, seq_len: int):
    torch.manual_seed(0)
    gdn = modeling_qwen3_5_static.Qwen3_5StaticGatedDeltaNet(
        hidden_size=64,
        num_v_heads=4,
        num_k_heads=2,
        head_k_dim=16,
        head_v_dim=16,
    ).eval()
    x = torch.randn(1, seq_len, 64)
    with torch.no_grad():
      expected = gdn(x)
      gdn.fuse_zba_projections()
      actual = gdn(x)

    fused = gdn.in_proj_zba
    assert fused is not None
    self.assertEqual(fused.out_features, 4 * 16 + 4 + 4)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

  @parameterized.named_parameters(
      dict(
          testcase_name="fuse_qkv_only",
          fuse_qkv=True,
          use_rope_composite=False,
          use_qkv_norm_rope_composite=False,
          partial_rotary_factor=0.25,
          with_bias=False,
      ),
      dict(
          testcase_name="fuse_qkv_with_bias",
          fuse_qkv=True,
          use_rope_composite=False,
          use_qkv_norm_rope_composite=False,
          partial_rotary_factor=0.25,
          with_bias=True,
      ),
      dict(
          testcase_name="rope_composite_partial",
          fuse_qkv=False,
          use_rope_composite=True,
          use_qkv_norm_rope_composite=False,
          partial_rotary_factor=0.25,
          with_bias=False,
      ),
      dict(
          testcase_name="rope_composite_full",
          fuse_qkv=False,
          use_rope_composite=True,
          use_qkv_norm_rope_composite=False,
          partial_rotary_factor=1.0,
          with_bias=False,
      ),
      dict(
          testcase_name="fuse_qkv_and_rope_composite",
          fuse_qkv=True,
          use_rope_composite=True,
          use_qkv_norm_rope_composite=False,
          partial_rotary_factor=0.25,
          with_bias=False,
      ),
      dict(
          testcase_name="qkv_norm_rope_composite_partial",
          fuse_qkv=False,
          use_rope_composite=False,
          use_qkv_norm_rope_composite=True,
          partial_rotary_factor=0.25,
          with_bias=False,
      ),
      dict(
          testcase_name="qkv_norm_rope_composite_partial_with_bias",
          fuse_qkv=True,
          use_rope_composite=False,
          use_qkv_norm_rope_composite=True,
          partial_rotary_factor=0.25,
          with_bias=True,
      ),
      dict(
          testcase_name="qkv_norm_rope_composite_full",
          fuse_qkv=True,
          use_rope_composite=False,
          use_qkv_norm_rope_composite=True,
          partial_rotary_factor=1.0,
          with_bias=False,
      ),
  )
  def test_fused_qwen3_5_attention_equivalence(
      self,
      fuse_qkv: bool,
      use_rope_composite: bool,
      use_qkv_norm_rope_composite: bool,
      partial_rotary_factor: float,
      with_bias: bool,
  ):
    torch.manual_seed(0)
    cfg = self._make_config(partial_rotary_factor=partial_rotary_factor)
    orig_attn = modeling_qwen3_5.Qwen3_5Attention(cfg, layer_idx=1).eval()
    orig_attn.q_norm.weight.data.uniform_(-0.2, 0.2)
    orig_attn.k_norm.weight.data.uniform_(-0.2, 0.2)
    if with_bias:
      orig_attn.q_proj.bias = torch.nn.Parameter(
          torch.randn(orig_attn.q_proj.out_features)
      )
      orig_attn.k_proj.bias = torch.nn.Parameter(
          torch.randn(orig_attn.k_proj.out_features)
      )
      orig_attn.v_proj.bias = torch.nn.Parameter(
          torch.randn(orig_attn.v_proj.out_features)
      )

    fused_attn = patch.FusedQwen3_5Attention(
        orig_attn,
        fuse_qkv=fuse_qkv,
        use_rope_composite=use_rope_composite,
        use_qkv_norm_rope_composite=use_qkv_norm_rope_composite,
    ).eval()

    x = torch.randn(1, 4, cfg.hidden_size)
    rotary_emb = modeling_qwen3_5_static.Qwen3_5StaticRotaryEmbedding(cfg)
    pos_ids = torch.arange(4, dtype=torch.int32).unsqueeze(0)
    pos_emb = rotary_emb(x, pos_ids)

    with torch.no_grad():
      expected, _ = orig_attn(x, pos_emb, attention_mask=None)
      actual, _ = fused_attn(
          x, pos_emb, attention_mask=None, position_ids=pos_ids
      )
      torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

      if use_rope_composite or use_qkv_norm_rope_composite:
        actual_default_pos, _ = fused_attn(x, pos_emb, attention_mask=None)
        torch.testing.assert_close(
            actual_default_pos, expected, rtol=1e-5, atol=1e-5
        )
        actual_1d_pos, _ = fused_attn(
            x, pos_emb, attention_mask=None, position_ids=pos_ids.squeeze(0)
        )
        torch.testing.assert_close(
            actual_1d_pos, expected, rtol=1e-5, atol=1e-5
        )

  @parameterized.named_parameters(
      dict(
          testcase_name="rmsnorm_only",
          fuse_gate_up=False,
          fuse_qkv=False,
          use_swiglu_composite=False,
          use_rope_composite=False,
          use_qkv_norm_rope_composite=False,
      ),
      dict(
          testcase_name="fuse_gate_up_only",
          fuse_gate_up=True,
          fuse_qkv=False,
          use_swiglu_composite=False,
          use_rope_composite=False,
          use_qkv_norm_rope_composite=False,
      ),
      dict(
          testcase_name="swiglu_composite_only",
          fuse_gate_up=False,
          fuse_qkv=False,
          use_swiglu_composite=True,
          use_rope_composite=False,
          use_qkv_norm_rope_composite=False,
      ),
      dict(
          testcase_name="fuse_qkv_only",
          fuse_gate_up=False,
          fuse_qkv=True,
          use_swiglu_composite=False,
          use_rope_composite=False,
          use_qkv_norm_rope_composite=False,
      ),
      dict(
          testcase_name="rope_composite_only",
          fuse_gate_up=False,
          fuse_qkv=False,
          use_swiglu_composite=False,
          use_rope_composite=True,
          use_qkv_norm_rope_composite=False,
      ),
      dict(
          testcase_name="qkv_norm_rope_composite_only",
          fuse_gate_up=False,
          fuse_qkv=False,
          use_swiglu_composite=False,
          use_rope_composite=False,
          use_qkv_norm_rope_composite=True,
      ),
      dict(
          testcase_name="all_combined",
          fuse_gate_up=True,
          fuse_qkv=True,
          use_swiglu_composite=True,
          use_rope_composite=True,
          use_qkv_norm_rope_composite=True,
      ),
  )
  def test_patch_qwen3_5_model_combinations(
      self,
      fuse_gate_up: bool,
      fuse_qkv: bool,
      use_swiglu_composite: bool,
      use_rope_composite: bool,
      use_qkv_norm_rope_composite: bool,
  ):
    torch.manual_seed(0)
    cfg = self._make_config()
    model = modeling_qwen3_5_static.Qwen3_5StaticForCausalLM(cfg).eval()
    for module in model.modules():
      if isinstance(
          module,
          (modeling_qwen3_5.Qwen3_5RMSNorm, modular_qwen3_5.Qwen3_5RMSNorm),
      ):
        module.weight.data.uniform_(-0.1, 0.1)

    input_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    positions = torch.arange(4, dtype=torch.int32).unsqueeze(0)

    with torch.no_grad():
      expected_logits, _ = model(input_ids=input_ids, positions=positions)

    export_config = exportable_module_config.ExportableModuleConfig(
        model="dummy",
        fuse_gate_up=fuse_gate_up,
        fuse_qkv=fuse_qkv,
        use_swiglu_composite=use_swiglu_composite,
        use_rope_composite=use_rope_composite,
        use_qkv_norm_rope_composite=use_qkv_norm_rope_composite,
    )

    with patches_lib.patch_model(model, "qwen3_5", export_config):
      for layer in model.model.layers:
        self.assertIsInstance(layer.input_layernorm, patch.Qwen3_5RMSNorm)
        self.assertIsInstance(
            layer.post_attention_layernorm, patch.Qwen3_5RMSNorm
        )
        if fuse_gate_up or use_swiglu_composite:
          self.assertIsInstance(layer.mlp, patch.FusedQwen3_5MLP)
          self.assertEqual(
              layer.mlp.use_swiglu_composite, use_swiglu_composite
          )
        else:
          self.assertIsInstance(
              layer.mlp,
              (modeling_qwen3_5.Qwen3_5MLP, modular_qwen3_5.Qwen3_5MLP),
          )

        if hasattr(layer, "self_attn"):
          if fuse_qkv or use_rope_composite or use_qkv_norm_rope_composite:
            self.assertIsInstance(
                layer.self_attn, patch.FusedQwen3_5Attention
            )
            self.assertEqual(
                layer.self_attn.fuse_qkv,
                fuse_qkv or use_qkv_norm_rope_composite,
            )
            self.assertEqual(
                layer.self_attn.use_rope_composite, use_rope_composite
            )
            self.assertEqual(
                layer.self_attn.use_qkv_norm_rope_composite,
                use_qkv_norm_rope_composite,
            )
          else:
            self.assertIsInstance(
                layer.self_attn, modeling_qwen3_5.Qwen3_5Attention
            )
        if hasattr(layer, "linear_attn"):
          self.assertEqual(layer.linear_attn.in_proj_zba is not None, fuse_qkv)

      with torch.no_grad():
        actual_logits, _ = model(input_ids=input_ids, positions=positions)
      torch.testing.assert_close(
          actual_logits, expected_logits, rtol=1e-4, atol=1e-4
      )

    # Verify modules are restored on exit
    for layer in model.model.layers:
      self.assertIsInstance(
          layer.input_layernorm,
          (modeling_qwen3_5.Qwen3_5RMSNorm, modular_qwen3_5.Qwen3_5RMSNorm),
      )
      self.assertIsInstance(
          layer.mlp,
          (modeling_qwen3_5.Qwen3_5MLP, modular_qwen3_5.Qwen3_5MLP),
      )
      if hasattr(layer, "self_attn"):
        self.assertIsInstance(
            layer.self_attn, modeling_qwen3_5.Qwen3_5Attention
        )
      if hasattr(layer, "linear_attn"):
        self.assertIsNone(layer.linear_attn.in_proj_zba)

  def test_patch_qwen3_5_model_with_single_gpu_composites_flag(self):
    torch.manual_seed(0)
    cfg = self._make_config()
    model = modeling_qwen3_5_static.Qwen3_5StaticForCausalLM(cfg).eval()
    for module in model.modules():
      if isinstance(
          module,
          (modeling_qwen3_5.Qwen3_5RMSNorm, modular_qwen3_5.Qwen3_5RMSNorm),
      ):
        module.weight.data.uniform_(-0.1, 0.1)

    input_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    positions = torch.arange(4, dtype=torch.int32).unsqueeze(0)

    with torch.no_grad():
      expected_logits, _ = model(input_ids=input_ids, positions=positions)

    export_config = exportable_module_config.ExportableModuleConfig(
        model="dummy",
        apply_gpu_composites=True,
    )

    with patches_lib.patch_model(model, "qwen3_5", export_config):
      for layer in model.model.layers:
        self.assertIsInstance(layer.mlp, patch.FusedQwen3_5MLP)
        self.assertTrue(layer.mlp.use_swiglu_composite)
        if hasattr(layer, "self_attn"):
          self.assertIsInstance(layer.self_attn, patch.FusedQwen3_5Attention)
          self.assertTrue(layer.self_attn.fuse_qkv)
          self.assertTrue(layer.self_attn.use_rope_composite)
          self.assertTrue(layer.self_attn.use_qkv_norm_rope_composite)
        if hasattr(layer, "linear_attn"):
          self.assertIsNotNone(layer.linear_attn.in_proj_zba)

      with torch.no_grad():
        actual_logits, _ = model(input_ids=input_ids, positions=positions)
      torch.testing.assert_close(
          actual_logits, expected_logits, rtol=1e-4, atol=1e-4
      )

  def test_qkv_norm_rope_composite_lowering(self):
    torch.manual_seed(0)
    cfg = self._make_config(partial_rotary_factor=0.25)
    orig_attn = modeling_qwen3_5.Qwen3_5Attention(cfg, layer_idx=1).eval()
    orig_attn.q_norm.weight.data.uniform_(-0.2, 0.2)
    orig_attn.k_norm.weight.data.uniform_(-0.2, 0.2)
    fused_attn = patch.FusedQwen3_5Attention(
        orig_attn,
        fuse_qkv=True,
        use_qkv_norm_rope_composite=True,
    ).eval()

    class AttentionWrapper(torch.nn.Module):

      def __init__(self, attn: torch.nn.Module):
        super().__init__()
        self.attn = attn

      def forward(self, x: torch.Tensor, pos_ids: torch.Tensor) -> torch.Tensor:
        dummy_emb = (
            torch.zeros(1, 4, 4, dtype=x.dtype),
            torch.zeros(1, 4, 4, dtype=x.dtype),
        )
        out, _ = self.attn(
            x, dummy_emb, attention_mask=None, position_ids=pos_ids
        )
        return out

    wrapper = AttentionWrapper(fused_attn).eval()
    x = torch.randn(1, 4, cfg.hidden_size)
    pos_ids = torch.arange(4, dtype=torch.int32).unsqueeze(0)

    edge_model = litert_torch.convert(wrapper, (x, pos_ids))
    self.assertIn(b"odml.qkv_norm_rope", edge_model.model_content())

  def test_fused_qwen3_5_attention_accepts_cache_kwarg(self):
    torch.manual_seed(0)
    cfg = self._make_config(partial_rotary_factor=0.25)
    orig_attn = modeling_qwen3_5.Qwen3_5Attention(cfg, layer_idx=1).eval()
    fused_attn = patch.FusedQwen3_5Attention(orig_attn, fuse_qkv=True).eval()

    x = torch.randn(1, 4, cfg.hidden_size)
    rotary_emb = modeling_qwen3_5_static.Qwen3_5StaticRotaryEmbedding(cfg)
    pos_ids = torch.arange(4, dtype=torch.int32).unsqueeze(0)
    pos_emb = rotary_emb(x, pos_ids)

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
      out_cache, _ = fused_attn(x, pos_emb, attention_mask=None, cache=cache)
      out_legacy, _ = fused_attn(
          x, pos_emb, attention_mask=None, past_key_values=legacy_cache
      )
      out_uncached, _ = fused_attn(x, pos_emb, attention_mask=None)
    self.assertEqual(cache.calls, 1)
    self.assertEqual(legacy_cache.calls, 1)
    torch.testing.assert_close(out_cache, out_legacy)
    self.assertFalse(torch.allclose(out_cache, out_uncached))

  @parameterized.named_parameters(
      dict(
          testcase_name="native_types",
          extra_kwargs={
              "use_fused_gdn": False,
              "gdn_mode": 1,
              "gdn_use_fp32": False,
              "use_fused_gdn_block": False,
          },
      ),
      dict(
          testcase_name="cli_strings",
          extra_kwargs={
              "use_fused_gdn": "false",
              "gdn_mode": "1",
              "gdn_use_fp32": "0",
              "use_fused_gdn_block": "false",
          },
      ),
  )
  def test_patch_qwen3_5_model_wires_gdn_extra_kwargs(
      self, extra_kwargs: dict[str, Any]
  ):
    cfg = self._make_config()
    model = modeling_qwen3_5_static.Qwen3_5StaticForCausalLM(cfg).eval()
    export_config = exportable_module_config.ExportableModuleConfig(
        model="dummy",
        extra_kwargs=extra_kwargs,
    )

    with patches_lib.patch_model(model, "qwen3_5", export_config):
      linear_attn = model.model.layers[0].linear_attn
      self.assertFalse(linear_attn.use_fused_gdn)
      self.assertEqual(linear_attn.gdn_mode, 1)
      self.assertFalse(linear_attn.use_fp32)
      self.assertFalse(linear_attn.use_fused_gdn_block)

  def test_patch_qwen3_5_model_rejects_invalid_gdn_extra_kwargs(self):
    cfg = self._make_config()
    model = modeling_qwen3_5_static.Qwen3_5StaticForCausalLM(cfg).eval()
    bad_bool_config = exportable_module_config.ExportableModuleConfig(
        model="dummy",
        extra_kwargs={"use_fused_gdn_block": "invalid"},
    )
    with self.assertRaisesRegex(ValueError, "use_fused_gdn_block"):
      with patches_lib.patch_model(model, "qwen3_5", bad_bool_config):
        pass

    bad_int_config = exportable_module_config.ExportableModuleConfig(
        model="dummy",
        extra_kwargs={"gdn_mode": True},
    )
    with self.assertRaisesRegex(ValueError, "gdn_mode"):
      with patches_lib.patch_model(model, "qwen3_5", bad_int_config):
        pass

  def test_fused_qwen3_5_mlp_handles_2d_moe_shared_expert_input(self):
    torch.manual_seed(0)
    cfg = self._make_config()
    orig_mlp = modeling_qwen3_5.Qwen3_5MLP(cfg, intermediate_size=64).eval()
    fused_mlp = patch.FusedQwen3_5MLP(
        orig_mlp, use_swiglu_composite=True
    ).eval()
    x_2d = torch.randn(16, cfg.hidden_size)
    with torch.no_grad():
      expected = orig_mlp(x_2d)
      actual = fused_mlp(x_2d)
    self.assertEqual(actual.shape, expected.shape)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

    seen_ranks: list[int] = []
    orig_apply = patch.swiglu_composite.apply_swiglu

    def _record_swiglu(
        gate_up: torch.Tensor,
        gate_size: int | None = None,
        activation: str = "silu",
    ) -> torch.Tensor:
      seen_ranks.append(gate_up.ndim)
      return orig_apply(gate_up, gate_size=gate_size, activation=activation)

    patch.swiglu_composite.apply_swiglu = _record_swiglu
    try:
      with torch.no_grad():
        fused_mlp(x_2d)
    finally:
      patch.swiglu_composite.apply_swiglu = orig_apply
    self.assertEqual(seen_ranks, [3])

  def test_patch_qwen3_5_moe_modules_parity_and_restoration(self):
    torch.manual_seed(0)
    cfg = self._make_moe_config()

    # 1. Qwen3_5MoeRMSNorm in replace_modules and _build_composite_rms_norm.
    moe_norm = modeling_qwen3_5_moe.Qwen3_5MoeRMSNorm(cfg.hidden_size, eps=1e-6)
    moe_norm.weight.data.uniform_(-0.2, 0.2)
    x_3d = torch.randn(1, 4, cfg.hidden_size)
    with torch.no_grad():
      expected_norm = moe_norm(x_3d)

    holder = torch.nn.Sequential(moe_norm).eval()
    export_config = exportable_module_config.ExportableModuleConfig(
        model="dummy",
        apply_gpu_composites=True,
    )
    replaced = patch.apply_qwen3_5_model_patches(holder, export_config)
    try:
      self.assertIsInstance(holder[0], patch.Qwen3_5RMSNorm)
      with torch.no_grad():
        torch.testing.assert_close(
            holder(x_3d), expected_norm, rtol=1e-5, atol=1e-5
        )
    finally:
      for module, name, original in reversed(replaced):
        setattr(module, name, original)
    self.assertIsInstance(holder[0], modeling_qwen3_5_moe.Qwen3_5MoeRMSNorm)

    attn_cfg = self._make_config()
    orig_attn = modeling_qwen3_5.Qwen3_5Attention(attn_cfg, layer_idx=1).eval()
    fused_attn = patch.FusedQwen3_5Attention(orig_attn, fuse_qkv=True).eval()
    composite_norm = fused_attn._build_composite_rms_norm(moe_norm, perm=None)
    torch.testing.assert_close(
        composite_norm.weight.detach(),
        moe_norm.weight.detach().to(torch.float32) + 1.0,
    )

    # 2. Qwen3_5MoeMLP 2D input parity.
    moe_mlp = modeling_qwen3_5_moe.Qwen3_5MoeMLP(
        cfg, intermediate_size=cfg.shared_expert_intermediate_size
    ).eval()
    fused_mlp = patch.FusedQwen3_5MLP(moe_mlp, use_swiglu_composite=True).eval()
    x_2d = torch.randn(8, cfg.hidden_size)
    with torch.no_grad():
      torch.testing.assert_close(
          fused_mlp(x_2d), moe_mlp(x_2d), rtol=1e-5, atol=1e-5
      )

    # 3. Qwen3_5MoeSparseMoeBlock inside Qwen3_5StaticForCausalLM.
    model = modeling_qwen3_5_static.Qwen3_5StaticForCausalLM(cfg).eval()
    with torch.no_grad():
      for module in model.modules():
        if isinstance(module, modeling_qwen3_5_moe.Qwen3_5MoeExperts):
          module.gate_up_proj.normal_(std=0.02)
          module.down_proj.normal_(std=0.02)
        elif isinstance(module, modeling_qwen3_5_moe.Qwen3_5MoeTopKRouter):
          module.weight.normal_(std=0.02)

    block = model.model.layers[0].mlp
    self.assertIsInstance(block, modeling_qwen3_5_moe.Qwen3_5MoeSparseMoeBlock)
    with torch.no_grad():
      expected_block = block(x_3d)

    with patches_lib.patch_model(model, "qwen3_5_moe", export_config):
      self.assertIsInstance(block.shared_expert, patch.FusedQwen3_5MLP)
      self.assertIsInstance(block.gate, qwen3_patch.LiteRTSoftmaxTopKRouter)
      self.assertFalse(block.gate.use_int32_indices)
      with torch.no_grad():
        actual_block = block(x_3d)
      torch.testing.assert_close(
          actual_block, expected_block, rtol=1e-4, atol=1e-4
      )
    self.assertIsInstance(
        block.shared_expert, modeling_qwen3_5_moe.Qwen3_5MoeMLP
    )
    self.assertIsInstance(block.gate, modeling_qwen3_5_moe.Qwen3_5MoeTopKRouter)

  def test_from_hf_model_strips_language_model_prefix_for_moe(self):
    torch.manual_seed(0)
    text_cfg = self._make_moe_config()
    vlm_cfg = types.SimpleNamespace(
        model_type="qwen3_5_moe",
        text_config=text_cfg,
        tie_word_embeddings=False,
    )
    ref = modeling_qwen3_5_static.Qwen3_5StaticForCausalLM(text_cfg).eval()
    with torch.no_grad():
      for module in ref.modules():
        if isinstance(module, modeling_qwen3_5_moe.Qwen3_5MoeExperts):
          module.gate_up_proj.normal_(std=0.02)
          module.down_proj.normal_(std=0.02)
        elif isinstance(module, modeling_qwen3_5_moe.Qwen3_5MoeTopKRouter):
          module.weight.normal_(std=0.02)

    prefixed_sd = {
        (
            "model.language_model." + k[len("model.") :]
            if k.startswith("model.")
            else k
        ): v.clone()
        for k, v in ref.state_dict().items()
    }

    class _DummyVlm(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.config = vlm_cfg
        self.p = torch.nn.Parameter(torch.zeros(1))

      def state_dict(self, *args, **kwargs):
        del args, kwargs
        return prefixed_sd

    static_model = (
        modeling_qwen3_5_static.Qwen3_5StaticForCausalLM.from_hf_model(
            _DummyVlm()
        )
    )
    self.assertIsInstance(
        static_model.model.layers[0].mlp,
        modeling_qwen3_5_moe.Qwen3_5MoeSparseMoeBlock,
    )
    torch.testing.assert_close(
        static_model.model.embed_tokens.weight,
        ref.model.embed_tokens.weight,
    )
    torch.testing.assert_close(
        static_model.model.layers[0].mlp.gate.weight,
        ref.model.layers[0].mlp.gate.weight,
    )

  @parameterized.named_parameters(
      ("qwen3_5_moe", "qwen3_5_moe"),
      ("qwen3_5_moe_text", "qwen3_5_moe_text"),
  )
  def test_extension_get_prefill_decode_exportables_for_moe(
      self, model_type: str
  ):
    ext = qwen3_5_extension.Qwen3_5Extension()
    model_cfg = types.SimpleNamespace(model_type=model_type)
    export_cfg = types.SimpleNamespace(
        split_cache=False, externalize_embedder=False
    )
    exportables = ext.get_prefill_decode_exportables(model_cfg, export_cfg)
    self.assertIsNotNone(exportables)
    self.assertLen(exportables, 2)

  def test_patch_qwen3_5_moe_attention_parity_and_no_double_shift(self):
    torch.manual_seed(0)
    cfg = self._make_moe_config()
    attn = modeling_qwen3_5_moe.Qwen3_5MoeAttention(cfg, layer_idx=1).eval()
    with torch.no_grad():
      attn.q_norm.weight.uniform_(-0.2, 0.2)
      attn.k_norm.weight.uniform_(-0.2, 0.2)
    orig_q_w = attn.q_norm.weight.detach().clone()
    orig_k_w = attn.k_norm.weight.detach().clone()

    seq_len = 4
    hidden_states = torch.randn(1, seq_len, cfg.hidden_size)
    pos_ids = torch.arange(seq_len).unsqueeze(0)
    rotary = modeling_qwen3_5_static.Qwen3_5StaticRotaryEmbedding(cfg)
    pos_emb = rotary(hidden_states, pos_ids)
    with torch.no_grad():
      expected_out, _ = attn(
          hidden_states, position_embeddings=pos_emb, attention_mask=None
      )

    holder = torch.nn.Module()
    holder.self_attn = attn
    export_config = exportable_module_config.ExportableModuleConfig(
        model="dummy",
        fuse_qkv=True,
        use_rope_composite=False,
        use_qkv_norm_rope_composite=False,
    )
    replaced = patch.apply_qwen3_5_model_patches(holder, export_config)
    try:
      self.assertIsInstance(holder.self_attn, patch.FusedQwen3_5Attention)
      torch.testing.assert_close(
          holder.self_attn.q_norm.weight.detach(),
          orig_q_w.to(torch.float32) + 1.0,
      )
      torch.testing.assert_close(
          holder.self_attn.k_norm.weight.detach(),
          orig_k_w.to(torch.float32) + 1.0,
      )
      with torch.no_grad():
        actual_out, _ = holder.self_attn(
            hidden_states, position_embeddings=pos_emb, attention_mask=None
        )
      torch.testing.assert_close(actual_out, expected_out, rtol=1e-4, atol=1e-4)
    finally:
      for module, name, original in reversed(replaced):
        setattr(module, name, original)
    self.assertIsInstance(
        holder.self_attn, modeling_qwen3_5_moe.Qwen3_5MoeAttention
    )

    composite_config = exportable_module_config.ExportableModuleConfig(
        model="dummy",
        fuse_qkv=True,
        use_rope_composite=True,
        use_qkv_norm_rope_composite=True,
    )
    replaced_composite = patch.apply_qwen3_5_model_patches(
        holder, composite_config
    )
    try:
      self.assertIsInstance(holder.self_attn, patch.FusedQwen3_5Attention)
      _, partial_factor = holder.self_attn._get_rope_params()
      rotary_dim = int(holder.self_attn.head_dim * partial_factor)
      expected_q_w = orig_q_w.to(torch.float32) + 1.0
      expected_k_w = orig_k_w.to(torch.float32) + 1.0
      if 0 < rotary_dim < holder.self_attn.head_dim:
        perm = holder.self_attn._get_partial_rope_perm(
            rotary_dim, orig_q_w.device
        )
        expected_q_w = expected_q_w[perm]
        expected_k_w = expected_k_w[perm]
      torch.testing.assert_close(
          holder.self_attn.q_norm.weight.detach(), expected_q_w
      )
      torch.testing.assert_close(
          holder.self_attn.k_norm.weight.detach(), expected_k_w
      )
    finally:
      for module, name, original in reversed(replaced_composite):
        setattr(module, name, original)
    self.assertIsInstance(
        holder.self_attn, modeling_qwen3_5_moe.Qwen3_5MoeAttention
    )

  def test_from_hf_model_real_qwen3_5_moe_forward_parity_and_meta(self):
    torch.manual_seed(0)
    cfg = self._make_moe_config()
    hf_model = modeling_qwen3_5_moe.Qwen3_5MoeForCausalLM(cfg).eval()
    with torch.no_grad():
      for module in hf_model.modules():
        if isinstance(module, modeling_qwen3_5_moe.Qwen3_5MoeExperts):
          module.gate_up_proj.normal_(std=0.02)
          module.down_proj.normal_(std=0.02)
        elif isinstance(module, modeling_qwen3_5_moe.Qwen3_5MoeTopKRouter):
          module.weight.normal_(std=0.02)

    static_model = (
        modeling_qwen3_5_static.Qwen3_5StaticForCausalLM.from_hf_model(
            hf_model
        ).eval()
    )
    input_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    positions = torch.arange(4, dtype=torch.long)
    causal_mask = torch.triu(
        torch.full((1, 1, 4, 4), float("-inf"), dtype=torch.float32),
        diagonal=1,
    )
    with torch.no_grad():
      hf_logits = hf_model(input_ids=input_ids, use_cache=False).logits
      static_logits, _ = static_model(
          input_ids=input_ids,
          positions=positions,
          attention_mask=causal_mask,
      )
    torch.testing.assert_close(static_logits, hf_logits, rtol=1e-4, atol=1e-4)

    with weights_loader_lib.init_params_on_meta():
      meta_hf = modeling_qwen3_5_moe.Qwen3_5MoeForCausalLM(cfg).eval()
    meta_static = (
        modeling_qwen3_5_static.Qwen3_5StaticForCausalLM.from_hf_model(meta_hf)
    )
    self.assertTrue(meta_static.model.embed_tokens.weight.is_meta)
    self.assertIs(
        meta_static.model.layers[0].mlp.experts,
        meta_hf.model.layers[0].mlp.experts,
    )

  def test_from_hf_model_preserves_bfloat16_dtype_and_forward_parity(self):
    torch.manual_seed(0)
    cfg = self._make_moe_config()
    hf_model = (
        modeling_qwen3_5_moe.Qwen3_5MoeForCausalLM(cfg)
        .to(torch.bfloat16)
        .eval()
    )
    with torch.no_grad():
      for module in hf_model.modules():
        if isinstance(module, modeling_qwen3_5_moe.Qwen3_5MoeExperts):
          module.gate_up_proj.normal_(std=0.02)
          module.down_proj.normal_(std=0.02)
        elif isinstance(module, modeling_qwen3_5_moe.Qwen3_5MoeTopKRouter):
          module.weight.normal_(std=0.02)

    static_model = (
        modeling_qwen3_5_static.Qwen3_5StaticForCausalLM.from_hf_model(
            hf_model
        ).eval()
    )
    for name, param in static_model.named_parameters():
      self.assertFalse(param.is_meta, f"Unexpected meta parameter: {name}")
      self.assertEqual(
          param.dtype,
          torch.bfloat16,
          f"Parameter {name} changed dtype to {param.dtype}",
      )
    self.assertIs(
        static_model.model.layers[0].mlp.experts,
        hf_model.model.layers[0].mlp.experts,
    )

    input_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    positions = torch.arange(4, dtype=torch.long)
    causal_mask = torch.triu(
        torch.full((1, 1, 4, 4), float("-inf"), dtype=torch.bfloat16),
        diagonal=1,
    )
    with torch.no_grad():
      hf_logits = hf_model(input_ids=input_ids, use_cache=False).logits
      static_logits, _ = static_model(
          input_ids=input_ids,
          positions=positions,
          attention_mask=causal_mask,
      )
    self.assertEqual(static_logits.dtype, torch.bfloat16)
    torch.testing.assert_close(static_logits, hf_logits, rtol=1e-2, atol=1e-2)

  def test_from_hf_model_bare_text_model_loads_weights_and_reuses_experts(self):
    torch.manual_seed(0)
    cfg = self._make_moe_config()
    hf_text = modeling_qwen3_5_moe.Qwen3_5MoeTextModel(cfg).eval()
    with torch.no_grad():
      for module in hf_text.modules():
        if isinstance(module, modeling_qwen3_5_moe.Qwen3_5MoeExperts):
          module.gate_up_proj.normal_(std=0.02)
          module.down_proj.normal_(std=0.02)
        elif isinstance(module, modeling_qwen3_5_moe.Qwen3_5MoeTopKRouter):
          module.weight.normal_(std=0.02)

    static_model = (
        modeling_qwen3_5_static.Qwen3_5StaticForCausalLM.from_hf_model(
            hf_text
        ).eval()
    )
    for name, param in static_model.model.named_parameters():
      self.assertFalse(param.is_meta, f"Unexpected meta parameter: {name}")
    for idx in range(cfg.num_hidden_layers):
      self.assertIs(
          static_model.model.layers[idx].mlp.experts,
          hf_text.layers[idx].mlp.experts,
      )

    input_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    positions = torch.arange(4, dtype=torch.long)
    causal_mask = torch.triu(
        torch.full((1, 1, 4, 4), float("-inf"), dtype=torch.float32),
        diagonal=1,
    )
    with torch.no_grad():
      hf_hidden = hf_text(
          input_ids=input_ids, use_cache=False
      ).last_hidden_state
      static_hidden, _ = static_model.model(
          input_ids=input_ids,
          positions=positions,
          attention_mask=causal_mask,
      )
    torch.testing.assert_close(static_hidden, hf_hidden, rtol=1e-4, atol=1e-4)

  @parameterized.named_parameters(
      ("pre_split_causal_lm", "split", False),
      ("pre_flatten_causal_lm", "flatten", False),
      ("pre_flatten_vlm_language_model", "flatten", True),
  )
  def test_from_hf_model_preserves_rewritten_experts(
      self, rewrite_mode: str, wrap_vlm: bool
  ):
    torch.manual_seed(0)
    cfg = self._make_moe_config()
    hf_causal = modeling_qwen3_5_moe.Qwen3_5MoeForCausalLM(cfg).eval()
    with torch.no_grad():
      for module in hf_causal.modules():
        if isinstance(module, modeling_qwen3_5_moe.Qwen3_5MoeExperts):
          module.gate_up_proj.normal_(std=0.02)
          module.down_proj.normal_(std=0.02)
        elif isinstance(module, modeling_qwen3_5_moe.Qwen3_5MoeTopKRouter):
          module.weight.normal_(std=0.02)

    if rewrite_mode == "split":
      export_lib.pre_split_model_experts(hf_causal)
    else:
      export_lib.pre_flatten_model_experts(hf_causal)
      setattr(
          hf_causal.model.layers[0].mlp.experts,
          moe_lib._PER_EXPERT_SCALE_ATTR,
          [torch.ones(cfg.num_experts)],
      )

    if wrap_vlm:
      class _VlmContainer(torch.nn.Module):

        def __init__(self, inner: torch.nn.Module):
          super().__init__()
          self.language_model = inner

      class _VlmWrapper(torch.nn.Module):

        def __init__(self, causal: Any):
          super().__init__()
          self.config = types.SimpleNamespace(
              model_type="qwen3_5_moe",
              text_config=causal.config,
              tie_word_embeddings=False,
          )
          self.model = _VlmContainer(causal.model)
          self.lm_head = causal.lm_head

      src_model: Any = _VlmWrapper(hf_causal)
    else:
      src_model = hf_causal

    static_model = (
        modeling_qwen3_5_static.Qwen3_5StaticForCausalLM.from_hf_model(
            src_model
        )
    )
    for idx in range(cfg.num_hidden_layers):
      dst_experts = static_model.model.layers[idx].mlp.experts
      src_experts = hf_causal.model.layers[idx].mlp.experts
      self.assertIs(dst_experts, src_experts)
      if rewrite_mode == "split":
        self.assertTrue(hasattr(dst_experts, "split_gate_up_proj"))
        self.assertFalse(hasattr(dst_experts, "gate_up_proj"))
      else:
        self.assertTrue(hasattr(dst_experts, "flattened_gate_weight"))
        self.assertFalse(hasattr(dst_experts, "gate_up_proj"))
    if rewrite_mode == "flatten":
      self.assertTrue(
          hasattr(
              static_model.model.layers[0].mlp.experts,
              moe_lib._PER_EXPERT_SCALE_ATTR,
          )
      )

  def test_topk_router_int32_toggle_and_export(self):
    torch.manual_seed(42)
    cfg = self._make_moe_config()
    orig_router = modeling_qwen3_5_moe.Qwen3_5MoeTopKRouter(cfg).eval()
    with torch.no_grad():
      orig_router.weight.normal_(std=0.05)
    router = qwen3_patch.LiteRTSoftmaxTopKRouter(orig_router).eval()
    self.assertFalse(router.use_int32_indices)

    hidden_states = torch.randn(2, 4, cfg.hidden_size)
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
  absltest.main()
