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


if __name__ == "__main__":
  googletest.main()
