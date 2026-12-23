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
"""Shape and exactness tests for the Qwen4 MTP drafter exportable."""

import dataclasses
from typing import Any
from unittest import mock

from absl.testing import absltest
from litert_torch.generative.export_hf.core import exportable_module_config
from litert_torch.generative.export_hf.model_ext.qwen4 import cache as qwen4_cache
from litert_torch.generative.export_hf.model_ext.qwen4 import exportable_module as qwen4_exportable
from litert_torch.generative.export_hf.model_ext.qwen4 import modeling_qwen4_exp_static
from litert_torch.generative.export_hf.model_ext.qwen4 import mtp_exportable
from litert_torch.generative.export_hf.model_ext.qwen4 import patch as qwen4_patch
import torch
from transformers import modeling_outputs


def _tiny_config() -> Any:
  qwen4_patch.ensure_hf_qwen4_exp_compat()
  # `intermediate_size` (dense MLP) is accepted via the HF compat patch.
  dense_kwargs: dict[str, Any] = {"intermediate_size": 64}
  return modeling_qwen4_exp_static.Qwen4ExpTextConfig(
      **dense_kwargs,
      vocab_size=128,
      hidden_size=32,
      num_hidden_layers=2,
      num_attention_heads=2,
      num_key_value_heads=1,
      head_dim=16,
      hc_count=4,
      hc_lowrank=8,
      indexer_n_heads=2,
      indexer_kv_heads=1,
      indexer_head_dim=16,
      indexer_budget=16,
      indexer_compress_ratio=4,
      linear_conv_kernel_dim=4,
      linear_key_head_dim=16,
      linear_value_head_dim=16,
      linear_num_key_heads=2,
      linear_num_value_heads=2,
      layer_types=["linear_attention", "qwen_sparse_attention"],
      ple_layer_ids=[],
      tie_word_embeddings=True,
      rope_parameters={
          "rope_type": "default",
          "rope_theta": 10000.0,
          "partial_rotary_factor": 0.25,
      },
  )


class MtpExportableTest(absltest.TestCase):

  def test_unfold_pre_fc_norm_hidden_exactness(self):
    torch.manual_seed(0)
    d = 32
    hc = 4
    final_norm = torch.randn(d) * 0.2
    w_base = torch.randn(d) * 0.2
    rms_const = 2.75
    w_v3 = ((1.0 + final_norm) * (1.0 + w_base) / rms_const - 1.0).repeat(hc)
    hc_norm = final_norm.repeat(hc)

    unfolded = mtp_exportable.unfold_pre_fc_norm_hidden_weight(
        w_v3, hc_norm, rms_const, d
    )
    self.assertEqual(tuple(unfolded.shape), (hc * d,))
    torch.testing.assert_close(unfolded[:d], w_base, rtol=1e-5, atol=1e-5)

  def test_mtp_drafter_module_shapes_and_forward(self):
    cfg = _tiny_config()
    model = modeling_qwen4_exp_static.Qwen4ExpStaticForCausalLM(cfg).eval()
    drafter = mtp_exportable.LiteRTExportableModuleForQwen4ExpMtpDrafter(
        model
    ).eval()

    keys = set(drafter.state_dict().keys())
    self.assertIn("mtp.pre_fc_norm_embedding.weight", keys)
    self.assertIn("mtp.pre_fc_norm_hidden.weight", keys)
    self.assertIn("mtp.fc_embedding.weight", keys)
    self.assertIn("mtp.fc_hidden.weight", keys)
    self.assertIn("mtp.layers.0.self_attn.q_proj.weight", keys)
    self.assertIn("mtp.hyper_connection_mixer.hc_norm.weight", keys)
    self.assertIn("mtp_lm_head.weight", keys)

    sample_inputs = drafter.get_sample_inputs(cfg, None)
    self.assertIn("mtp_drafter", sample_inputs)
    kwargs, dyn = sample_inputs["mtp_drafter"]
    self.assertEqual(dyn, {})
    self.assertEqual(tuple(kwargs["activations"].shape), (1, 1, 64))
    self.assertEqual(tuple(kwargs["input_pos"].shape), (1,))

    with torch.no_grad():
      out = drafter(**kwargs)
    self.assertEqual(set(out.keys()), {"logits", "projected_activations"})
    self.assertEqual(tuple(out["logits"].shape), (1, 1, 128))
    self.assertEqual(tuple(out["projected_activations"].shape), (1, 1, 32))
    self.assertEqual(out["logits"].dtype, torch.float32)
    self.assertEqual(out["projected_activations"].dtype, torch.float32)

  def test_make_mtp_text_config_clears_pre_flatten_moe_experts(self):
    cfg = _tiny_config()
    cfg.num_experts = 4
    cfg.num_experts_per_tok = 2
    cfg.moe_intermediate_size = 16
    cfg.shared_expert_intermediate_size = 16
    cfg.pre_flatten_moe_experts = True

    mtp_cfg = mtp_exportable.make_mtp_text_config(cfg)
    self.assertFalse(getattr(mtp_cfg, "pre_flatten_moe_experts", False))
    self.assertTrue(cfg.pre_flatten_moe_experts)

    block = mtp_exportable.Qwen4ExpStaticMtpBlock(cfg)
    keys = set(block.state_dict().keys())
    self.assertIn("layers.0.mlp.experts.gate_up_proj", keys)
    self.assertIn("layers.0.mlp.experts.down_proj", keys)
    self.assertNotIn("layers.0.mlp.experts.flattened_gate_weight", keys)

  def test_model_output_cache_kwargs_dual_transformers_compat(self):
    @dataclasses.dataclass
    class _NewCausalLMOutput:
      logits: Any = None
      cache: Any = None
      hidden_states: Any = None

    @dataclasses.dataclass
    class _LegacyCausalLMOutput:
      logits: Any = None
      past_key_values: Any = None
      hidden_states: Any = None

    cfg = _tiny_config()
    model = modeling_qwen4_exp_static.Qwen4ExpStaticForCausalLM(cfg).eval()
    wrapper = qwen4_exportable.Qwen4ExpStaticModelHFWrapper(model).eval()
    export_config = exportable_module_config.ExportableModuleConfig(
        model="qwen4_dummy",
        task=exportable_module_config.ExportTask.TEXT_GENERATION,
        batch_size=1,
        cache_length=16,
        prefill_lengths=[2],
    )
    tokens = torch.tensor([[1, 2]], dtype=torch.int32)
    positions = torch.tensor([[0, 1]], dtype=torch.int32)

    for output_cls, cache_attr in (
        (_LegacyCausalLMOutput, "past_key_values"),
        (_NewCausalLMOutput, "cache"),
    ):
      with (
          torch.no_grad(),
          mock.patch.object(
              modeling_outputs, "CausalLMOutputWithPast", output_cls
          ),
      ):
        cache_static = qwen4_cache.Qwen4ExpLiteRTLMCache.create_from_config(
            cfg, export_config, batch_size=1, cache_length=16
        )
        cache_static.set_cache_runtime_args({"cache_position": positions[0]})
        static_out = model(
            tokens,
            positions,
            past_key_values=cache_static,
            return_dict=True,
            output_hidden_states=True,
        )
        self.assertIsInstance(static_out, output_cls)
        self.assertEqual(tuple(static_out.logits.shape), (1, 2, cfg.vocab_size))
        self.assertIsNotNone(getattr(static_out, cache_attr))
        self.assertIsNotNone(static_out.hidden_states)

        cache_wrap = qwen4_cache.Qwen4ExpLiteRTLMCache.create_from_config(
            cfg, export_config, batch_size=1, cache_length=16
        )
        wrap_out = wrapper(
            input_ids=tokens,
            position_ids=positions,
            past_key_values=cache_wrap,
        )
        self.assertIsInstance(wrap_out, output_cls)
        self.assertEqual(tuple(wrap_out.logits.shape), (1, 2, cfg.vocab_size))
        self.assertIsNotNone(getattr(wrap_out, cache_attr))
        self.assertIsNone(wrap_out.hidden_states)

        cache_wrap_hs = qwen4_cache.Qwen4ExpLiteRTLMCache.create_from_config(
            cfg, export_config, batch_size=1, cache_length=16
        )
        wrap_hs_out = wrapper(
            input_ids=tokens,
            position_ids=positions,
            past_key_values=cache_wrap_hs,
            output_hidden_states=True,
        )
        self.assertIsInstance(wrap_hs_out, output_cls)
        self.assertEqual(
            tuple(wrap_hs_out.logits.shape), (1, 2, cfg.vocab_size)
        )
        self.assertIsNotNone(getattr(wrap_hs_out, cache_attr))
        self.assertIsNotNone(wrap_hs_out.hidden_states)


if __name__ == "__main__":
  absltest.main()
