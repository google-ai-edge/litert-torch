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
"""Tests for the Gemma 4 model extension."""

import types

from litert_torch.generative.export_hf.core import exportable_module_config
from litert_torch.generative.export_hf.model_ext import testing
from litert_torch.generative.export_hf.model_ext.gemma4 import extension
import torch
from transformers.models.gemma4 import modeling_gemma4

from absl.testing import absltest as googletest


def _k_eq_v_text_config():
  # Like 26B-A4B and 31B, the full-attention layer has a larger head_dim and
  # fewer key-value heads than the sliding layer.
  config = modeling_gemma4.Gemma4TextConfig(
      head_dim=16,
      global_head_dim=32,  # pyrefly: ignore[unexpected-keyword]
      num_attention_heads=8,
      num_key_value_heads=2,
      num_global_key_value_heads=1,  # pyrefly: ignore[unexpected-keyword]
      attention_k_eq_v=True,
      num_kv_shared_layers=0,
      layer_types=["sliding_attention", "full_attention"],
      num_hidden_layers=2,
      hidden_size=64,
      intermediate_size=128,
      vocab_size=256,
      attention_dropout=0.0,
      hidden_activation="gelu_pytorch_tanh",
  )
  config._attn_implementation = "eager"
  return config


class Gemma4ExtensionTest(googletest.TestCase):

  def test_v2_weights_resolvable_with_k_eq_v_layers(self):
    torch.manual_seed(0)
    model = modeling_gemma4.Gemma4ForCausalLM(_k_eq_v_text_config()).eval()
    full_attn = model.model.layers[1].self_attn
    self.assertIsNone(full_attn.v_proj)
    self.assertEqual(full_attn.q_proj.out_features, 256)
    self.assertEqual(full_attn.k_proj.out_features, 32)
    names = testing.assert_v2_weights_resolvable(
        extension.Gemma4Extension(), model
    )
    self.assertTrue(
        any(n.endswith("layers.1.self_attn.qkv_proj.weight") for n in names),
        names,
    )

  def test_resolve_k_eq_v_qkv_proj(self):
    config = _k_eq_v_text_config()
    prefix = "model.layers"
    tensors = {
        f"{prefix}.0.self_attn.q_proj.weight": torch.randn(128, 64),
        f"{prefix}.0.self_attn.k_proj.weight": torch.randn(32, 64),
        f"{prefix}.0.self_attn.v_proj.weight": torch.randn(32, 64),
        f"{prefix}.1.self_attn.q_proj.weight": torch.randn(256, 64),
        f"{prefix}.1.self_attn.k_proj.weight": torch.randn(32, 64),
    }
    ext = extension.Gemma4Extension()
    composite = exportable_module_config.ExportableModuleConfig(
        model="dummy", use_qkv_norm_rope_composite=True
    )
    no_composite = exportable_module_config.ExportableModuleConfig(
        model="dummy", use_qkv_norm_rope_composite=False
    )

    def resolve(name, export_config):
      return ext.resolve_checkpoint_tensor(
          name, tensors.get, model_config=config, export_config=export_config
      )

    def q_k_k(i):
      k = tensors[f"{prefix}.{i}.self_attn.k_proj.weight"]
      return torch.cat([tensors[f"{prefix}.{i}.self_attn.q_proj.weight"], k, k])

    torch.testing.assert_close(
        resolve(f"{prefix}.1.self_attn.qkv_proj.weight", composite), q_k_k(1)
    )
    # The sliding layer, other parameters, exports without the composite and
    # models without `attention_k_eq_v` use the standard lookups.
    self.assertIsNone(
        resolve(f"{prefix}.0.self_attn.qkv_proj.weight", composite)
    )
    self.assertIsNone(resolve(f"{prefix}.1.self_attn.q_proj.weight", composite))
    self.assertIsNone(
        resolve(f"{prefix}.1.self_attn.qkv_proj.weight", no_composite)
    )
    config.attention_k_eq_v = False
    self.assertIsNone(
        resolve(f"{prefix}.1.self_attn.qkv_proj.weight", composite)
    )
    # A full-attention layer ignores a `v_proj` left in the checkpoint, as the
    # Hugging Face model does.
    config.attention_k_eq_v = True
    config.layer_types = ["full_attention", "full_attention"]
    torch.testing.assert_close(
        resolve(f"{prefix}.0.self_attn.qkv_proj.weight", composite), q_k_k(0)
    )
    # The bias is fused like the weight; other tensors of the projections use
    # the standard lookups.
    q_bias, k_bias = torch.randn(256), torch.randn(32)
    tensors[f"{prefix}.1.self_attn.q_proj.bias"] = q_bias
    tensors[f"{prefix}.1.self_attn.k_proj.bias"] = k_bias
    torch.testing.assert_close(
        resolve(f"{prefix}.1.self_attn.qkv_proj.bias", composite),
        torch.cat([q_bias, k_bias, k_bias]),
    )
    tensors[f"{prefix}.1.self_attn.q_proj.weight_scale"] = torch.rand(256)
    tensors[f"{prefix}.1.self_attn.k_proj.weight_scale"] = torch.rand(32)
    self.assertIsNone(
        resolve(f"{prefix}.1.self_attn.qkv_proj.weight_scale", composite)
    )
    # Names without a layer index and configs without layer types use the
    # standard lookups.
    self.assertIsNone(
        resolve(f"{prefix}.self_attn.qkv_proj.weight", composite)
    )
    self.assertIsNone(
        ext.resolve_checkpoint_tensor(
            f"{prefix}.1.self_attn.qkv_proj.weight",
            tensors.get,
            model_config=types.SimpleNamespace(
                attention_k_eq_v=True, layer_types=None
            ),
            export_config=composite,
        )
    )
    # A layer whose `q_proj` or `k_proj` is missing from the checkpoint falls
    # back to the standard lookup.
    del tensors[f"{prefix}.0.self_attn.q_proj.weight"]
    self.assertIsNone(
        resolve(f"{prefix}.0.self_attn.qkv_proj.weight", composite)
    )
    del tensors[f"{prefix}.1.self_attn.k_proj.weight"]
    self.assertIsNone(
        resolve(f"{prefix}.1.self_attn.qkv_proj.weight", composite)
    )

  def test_resolve_equalized_qk_norm_weights(self):
    config = _k_eq_v_text_config()
    prefix = "model.layers"
    q_norm_bf16 = torch.linspace(0.5, 1.5, 32).to(torch.bfloat16)
    k_norm_bf16 = torch.linspace(0.75, 2.0, 32).to(torch.bfloat16)
    local_q_norm = torch.ones(16)
    tensors = {
        f"{prefix}.0.self_attn.q_norm.weight": local_q_norm,
        f"{prefix}.1.self_attn.q_norm.weight": q_norm_bf16,
        f"{prefix}.1.self_attn.k_norm.weight": k_norm_bf16,
    }
    m_k = tuple(float(1.0 + 0.1 * (i % 16)) for i in range(32))
    m_v = tuple(float(2.0 + 0.05 * i) for i in range(32))
    export_cfg = exportable_module_config.ExportableModuleConfig(
        model="dummy",
        use_v2=True,
        apply_gpu_composites=True,
        use_sdpa_composite=True,
        kv_cache_scales={1: (1.0 / 127.0, 1.0 / 127.0)},
        kv_cache_channel_scales={1: (m_k, m_v)},
    )
    ext = extension.Gemma4Extension()
    m_k_t = torch.tensor(m_k, dtype=torch.float32)

    q_res = ext.resolve_checkpoint_tensor(
        f"{prefix}.1.self_attn.q_norm.weight",
        tensors.get,
        model_config=config,
        export_config=export_cfg,
    )
    k_res = ext.resolve_checkpoint_tensor(
        f"{prefix}.1.self_attn.k_norm.weight",
        tensors.get,
        model_config=config,
        export_config=export_cfg,
    )
    assert q_res is not None
    assert k_res is not None
    self.assertEqual(q_res.dtype, torch.float32)
    self.assertEqual(k_res.dtype, torch.float32)
    torch.testing.assert_close(q_res, q_norm_bf16.float() * m_k_t)
    torch.testing.assert_close(k_res, k_norm_bf16.float() / m_k_t)

    # Non-equalized layers fall through to standard resolution.
    self.assertIsNone(
        ext.resolve_checkpoint_tensor(
            f"{prefix}.0.self_attn.q_norm.weight",
            tensors.get,
            model_config=config,
            export_config=export_cfg,
        )
    )

    # Multimodal text decoder prefix (`language_model.layers`) rescales, while
    # `vision_tower` and `audio_tower` encoder layers are never intercepted
    # (whether head_dim differs or matches global_head_dim).
    multimodal_tensors = {
        "model.language_model.layers.1.self_attn.q_norm.weight": q_norm_bf16,
        "model.vision_tower.encoder.layers.1.self_attn.q_norm.weight": (
            torch.ones(72)
        ),
        "model.vision_tower.encoder.layers.1.self_attn.k_norm.weight": (
            torch.ones(32)
        ),
        "model.audio_tower.layers.1.self_attn.q_norm.weight": torch.ones(32),
    }
    lm_q = ext.resolve_checkpoint_tensor(
        "model.language_model.layers.1.self_attn.q_norm.weight",
        multimodal_tensors.get,
        model_config=config,
        export_config=export_cfg,
    )
    assert lm_q is not None
    torch.testing.assert_close(lm_q, q_norm_bf16.float() * m_k_t)
    for non_text_name in (
        "model.vision_tower.encoder.layers.1.self_attn.q_norm.weight",
        "model.vision_tower.encoder.layers.1.self_attn.k_norm.weight",
        "model.audio_tower.layers.1.self_attn.q_norm.weight",
    ):
      self.assertIsNone(
          ext.resolve_checkpoint_tensor(
              non_text_name,
              multimodal_tensors.get,
              model_config=config,
              export_config=export_cfg,
          )
      )

    # Meta stand-ins (used by `HFCheckpointWeightsLoader.resolve_source`).
    meta_tensors = {
        f"{prefix}.1.self_attn.q_norm.weight": torch.empty(
            (32,), dtype=torch.bfloat16, device="meta"
        )
    }
    meta_res = ext.resolve_checkpoint_tensor(
        f"{prefix}.1.self_attn.q_norm.weight",
        meta_tensors.get,
        model_config=config,
        export_config=export_cfg,
    )
    assert meta_res is not None
    self.assertTrue(meta_res.is_meta)
    self.assertEqual(meta_res.dtype, torch.float32)
    self.assertEqual(tuple(meta_res.shape), (32,))


if __name__ == "__main__":
  googletest.main()
