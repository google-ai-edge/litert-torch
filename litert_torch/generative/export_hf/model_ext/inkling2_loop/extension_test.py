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
"""Unit tests for the Inkling-2-Mini looped transformer ModelExtension."""

import json
import math
import os
import sys
import tempfile
import unittest
from unittest import mock

from absl.testing import absltest
from litert_torch._convert import converter_v2
from litert_torch.generative.export_hf import export as export_lib
from litert_torch.generative.export_hf.core import exportable_module_config
from litert_torch.generative.export_hf.model_ext import extension as extension_lib
from litert_torch.generative.export_hf.model_ext.inkling2_loop import cache as inkling2_cache
from litert_torch.generative.export_hf.model_ext.inkling2_loop import exportable_module as inkling2_exportable
from litert_torch.generative.export_hf.model_ext.inkling2_loop import extension as inkling2_ext
from litert_torch.generative.export_hf.model_ext.inkling2_loop import metadata_builder as inkling2_metadata
from litert_torch.generative.export_hf.model_ext.inkling2_loop import modeling_inkling2_loop_static as inkling2_static
from litert_torch.generative.layers import moe as moe_lib
import safetensors.torch
import torch
import torch.nn.functional as F

from litert_quantizer import qtyping
from litert_quantizer.utils import tfl_flatbuffer_utils

try:
  from transformers import core_model_loading  # pylint: disable=g-import-not-at-top
  from transformers.models.inkling2_loop import configuration_inkling2_loop as hf_inkling2_cfg  # pylint: disable=g-import-not-at-top
  from transformers.models.inkling2_loop import modeling_inkling2_loop as hf_inkling2_mod  # pylint: disable=g-import-not-at-top
except ImportError:
  core_model_loading = None
  hf_inkling2_cfg = None
  hf_inkling2_mod = None


def _tiny_config() -> inkling2_static.Inkling2LoopTextConfig:
  # 4 physical layers:
  #   layer 0 (sliding, prelude), layer 1 (full, prelude),
  #   layer 2 (sliding, core loop), layer 3 (full, core loop) -> 2 passes
  #   plus layers 4..5 coda (sliding, full) -> 6 physical layers, 2-layer block,
  #   core [2, 4), 3 passes => total_num_hidden_layers = 6 + 2*2 = 10.
  return inkling2_static.Inkling2LoopTextConfig(
      vocab_size=64,
      unpadded_vocab_size=60,
      hidden_size=32,
      num_hidden_layers=6,
      num_attention_heads=4,
      num_key_value_heads=2,
      head_dim=8,
      swa_num_attention_heads=4,
      swa_num_key_value_heads=2,
      swa_head_dim=8,
      sliding_window_size=8,
      d_rel=4,
      rel_extent=8,
      log_scaling_n_floor=4,
      log_scaling_alpha=0.1,
      n_layers_per_attn_res_block=2,
      conv_kernel_size=4,
      moe_intermediate_size=16,
      n_routed_experts=4,
      num_experts_per_tok=2,
      route_scale=2.0,
      mlp_gate_softcap=4.0,
      mlp_up_softcap=25.0,
      final_logit_softcapping=30.0,
      loop_layer_index_start=2,
      loop_layer_index_end=4,
      loop_num_passes=3,
      loop_gate_rank=8,
  )


def _init_random_weights(model: torch.nn.Module, seed: int = 42) -> None:
  gen = torch.Generator().manual_seed(seed)
  with torch.no_grad():
    for name, p in model.named_parameters():
      if p.is_floating_point():
        if (
            "norm.weight" in name
            or "layernorm.weight" in name
            or ".scale" in name
        ):
          noise = 0.05 * torch.randn(p.shape, generator=gen, dtype=p.dtype)
          p.copy_(torch.ones_like(p) + noise)
        else:
          p.copy_(0.1 * torch.randn(p.shape, generator=gen, dtype=p.dtype))
    for name, b in model.named_buffers():
      if "e_score_correction_bias" in name:
        b.copy_(0.05 * torch.randn(b.shape, generator=gen, dtype=b.dtype))


@unittest.skipIf(
    sys.version_info < (3, 11),
    "Inkling-2-Mini requires Python >= 3.11 (Converter V2 and transformers >="
    " 5.24).",
)
class Inkling2LoopExtensionTest(absltest.TestCase):

  def test_extension_registered(self):
    self.assertIsInstance(
        extension_lib.get_model_extension("inkling2_loop"),
        inkling2_ext.Inkling2LoopExtension,
    )
    self.assertIsInstance(
        extension_lib.get_model_extension("inkling2_loop_text"),
        inkling2_ext.Inkling2LoopExtension,
    )

  def test_export_defaults_enable_v2(self):
    defaults = inkling2_ext.Inkling2LoopExtension().get_export_defaults({})
    self.assertTrue(defaults.export_kwargs["use_v2"])
    self.assertNotIn("litert_lm_llm_metadata_override", defaults.export_kwargs)
    # Sampler defaults should defer to the checkpoint's generation_config.json.
    self.assertNotIn("sampler_top_k", defaults.export_kwargs)
    self.assertNotIn("sampler_top_p", defaults.export_kwargs)
    self.assertNotIn("sampler_temperature", defaults.export_kwargs)

  def test_update_export_config_rejects_unsupported_flags(self):
    ext = inkling2_ext.Inkling2LoopExtension()
    cfg = _tiny_config()

    default_cfg = exportable_module_config.ExportableModuleConfig(
        model="inkling2_loop",
        cache_length=16,
        batch_size=1,
        apply_gpu_composites=True,
        use_sdpa_composite=False,
        use_qkv_norm_rope_composite=False,
        use_swiglu_composite=False,
        use_bool_mask=False,
        enable_gpu_dynamic_cache=False,
    )
    updated = ext.update_export_config(default_cfg, cfg)
    self.assertEqual(updated.cache_implementation, "Inkling2LoopLiteRTLMCache")
    self.assertTrue(updated.apply_gpu_composites)

    for flag_name in (
        "split_cache",
        "use_sdpa_composite",
        "use_qkv_norm_rope_composite",
        "use_swiglu_composite",
        "use_bool_mask",
        "enable_gpu_dynamic_cache",
        "use_fused_sdpa_cache_update",
    ):
      with self.subTest(flag=flag_name):
        bad_cfg = exportable_module_config.ExportableModuleConfig(
            model="inkling2_loop",
            cache_length=16,
            batch_size=1,
        )
        setattr(bad_cfg, flag_name, True)
        with self.assertRaisesRegex(ValueError, flag_name):
          ext.update_export_config(bad_cfg, cfg)

  def test_dequantize_experts_validates_weight_dtype_and_metadata(self):
    nvfp4_w = torch.full((2, 4, 16), 0x22, dtype=torch.uint8)
    nvfp4_scale = torch.ones((2, 4, 2), dtype=torch.float8_e4m3fn)
    with self.assertRaisesRegex(ValueError, "NVFP4"):
      inkling2_ext.dequantize_inkling2_loop_experts(
          nvfp4_w, nvfp4_scale, amax=None, denominator=None
      )

    mxfp8_w = torch.full((2, 4, 32), 1.0, dtype=torch.float8_e4m3fn)
    mxfp8_scale = torch.full((2, 4, 1), 127, dtype=torch.uint8)
    with self.assertRaisesRegex(ValueError, "MXFP8"):
      inkling2_ext.dequantize_inkling2_loop_experts(
          mxfp8_w, mxfp8_scale, amax=torch.ones(2), denominator=torch.ones(1)
      )

    bad_w = torch.zeros((2, 4, 32), dtype=torch.int8)
    with self.assertRaisesRegex(ValueError, "Unsupported quantized expert"):
      inkling2_ext.dequantize_inkling2_loop_experts(
          bad_w, mxfp8_scale, amax=None, denominator=None
      )

  def test_config_total_layers_and_physical_mapping(self):
    cfg = _tiny_config()
    self.assertEqual(cfg.total_num_hidden_layers, 10)
    self.assertEqual(
        cfg.layer_types,
        [
            "hybrid_sliding",
            "hybrid",
            "hybrid_sliding",
            "hybrid",
            "hybrid_sliding",
            "hybrid",
        ],
    )
    # Pass 1: 0..5 -> 0..5, Pass 2: 6,7 -> 2,3, Pass 3: 8,9 -> 2,3
    self.assertEqual(
        [cfg.physical_layer_index_for_cache(i) for i in range(10)],
        [0, 1, 2, 3, 4, 5, 2, 3, 2, 3],
    )

  def test_lm_head_alignment_pads_non_multiple_of_4_vocab(self):
    ext = inkling2_ext.Inkling2LoopExtension()
    for vocab_size in (64, 58):
      cfg = _tiny_config()
      cfg.vocab_size = vocab_size
      cfg.unpadded_vocab_size = 58
      self.assertEqual(
          inkling2_static.aligned_lm_head_vocab_size(cfg), 60
      )

      expected_pad = torch.zeros((2, cfg.hidden_size))
      expected_pad[:, 0] = 1e-4

      # Raw checkpoint (`unembed.weight` with `vocab_size` rows).
      raw_unembed = torch.arange(
          vocab_size * cfg.hidden_size, dtype=torch.float32
      ).reshape(vocab_size, cfg.hidden_size)
      resolved_raw = ext.resolve_checkpoint_tensor(
          "lm_head.weight",
          lambda name, t=raw_unembed: (
              t if name == "model.llm.unembed.weight" else None
          ),
          model_config=cfg,
      )
      self.assertIsNotNone(resolved_raw)
      self.assertEqual(tuple(resolved_raw.shape), (60, cfg.hidden_size))
      torch.testing.assert_close(resolved_raw[:58], raw_unembed[:58])
      torch.testing.assert_close(resolved_raw[58:], expected_pad)

      # Pre-converted HF checkpoint (`lm_head.weight` with only 58 rows).
      hf_lm_head = torch.arange(
          58 * cfg.hidden_size, dtype=torch.float32
      ).reshape(58, cfg.hidden_size)
      resolved_hf = ext.resolve_checkpoint_tensor(
          "lm_head.weight",
          lambda name, t=hf_lm_head: t if name == "lm_head.weight" else None,
          model_config=cfg,
      )
      self.assertIsNotNone(resolved_hf)
      self.assertEqual(tuple(resolved_hf.shape), (60, cfg.hidden_size))
      torch.testing.assert_close(resolved_hf[:58], hf_lm_head)
      torch.testing.assert_close(resolved_hf[58:], expected_pad)

      # Synthesized bias masks padded rows to -1e4.
      resolved_bias = ext.resolve_checkpoint_tensor(
          "lm_head.bias",
          lambda name: None,
          model_config=cfg,
      )
      self.assertIsNotNone(resolved_bias)
      self.assertEqual(tuple(resolved_bias.shape), (60,))
      torch.testing.assert_close(resolved_bias[:58], torch.zeros(58))
      torch.testing.assert_close(
          resolved_bias[58:], torch.full((2,), -1e4)
      )

      model = inkling2_static.Inkling2LoopStaticForCausalLM(cfg)
      self.assertEqual(tuple(model.lm_head.weight.shape), (60, cfg.hidden_size))
      self.assertIsNotNone(model.lm_head.bias)
      torch.testing.assert_close(model.lm_head.bias[:58], torch.zeros(58))
      torch.testing.assert_close(
          model.lm_head.bias[58:], torch.full((2,), -1e4)
      )

  def test_relative_position_bias_matches_upstream_gather(self):
    torch.manual_seed(0)
    cfg = _tiny_config()
    rel = inkling2_static.Inkling2LoopRelativePositionBias(
        cfg, num_heads=4, rel_extent=8, log_scaling=True
    )
    with torch.no_grad():
      rel.proj_t.normal_(0.0, 0.2)
    rel_raw = torch.randn(1, 5, 4 * cfg.d_rel)
    pos = torch.tensor([[3, 4, 5, 6, 7]], dtype=torch.int32)
    kv_pos = torch.arange(16, dtype=torch.int32)
    rel_dist = pos[0].unsqueeze(1) - kv_pos.unsqueeze(0)  # [5, 16]

    actual = rel(rel_raw, rel_dist, pos)

    # Upstream reference: (relative_states @ proj).transpose(1, 2).gather(-1,i)
    rel_states = rel.norm(rel_raw.view(1, 5, 4, cfg.d_rel), pos)
    rel_logits = (rel_states @ rel.proj_t.T).transpose(1, 2)
    gather_idx = rel_dist.clamp(0, 7).long().expand(1, 4, 5, 16)
    expected = rel_logits.gather(-1, gather_idx)
    expected = expected.masked_fill(
        ((rel_dist < 0) | (rel_dist >= 8)).view(1, 1, 5, 16), 0.0
    )
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

  def test_relative_position_bias_skew_matches_upstream_across_offsets(self):
    torch.manual_seed(42)
    cfg = _tiny_config()
    rel = inkling2_static.Inkling2LoopRelativePositionBias(
        cfg, num_heads=4, rel_extent=8, log_scaling=False
    )
    with torch.no_grad():
      rel.proj_t.normal_(0.0, 0.2)
    kv_pos = torch.arange(32, dtype=torch.int32)
    for seq_len in (1, 4, 10, 16):
      for start in (0, 3, 12, 32 - seq_len):
        rel_raw = torch.randn(1, seq_len, 4 * cfg.d_rel)
        pos = torch.arange(start, start + seq_len, dtype=torch.int32).unsqueeze(
            0
        )
        rel_dist = pos[0].unsqueeze(1) - kv_pos.unsqueeze(0)
        actual = rel(rel_raw, rel_dist, pos)

        rel_states = rel.norm(rel_raw.view(1, seq_len, 4, cfg.d_rel), pos)
        rel_logits = (rel_states @ rel.proj_t.T).transpose(1, 2)
        gather_idx = rel_dist.clamp(0, 7).long().expand(1, 4, seq_len, 32)
        expected = rel_logits.gather(-1, gather_idx).masked_fill(
            ((rel_dist < 0) | (rel_dist >= 8)).view(1, 1, seq_len, 32), 0.0
        )
        if seq_len == 1:
          expected = expected.transpose(1, 2)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    # Right-padded prefill (`[4, 5, 6, 0, 0]`): valid prefix tokens match exact
    # upstream values and padded slots remain finite.
    rel_raw = torch.randn(1, 5, 4 * cfg.d_rel)
    pos = torch.tensor([[4, 5, 6, 0, 0]], dtype=torch.int32)
    rel_dist = pos[0].unsqueeze(1) - kv_pos.unsqueeze(0)
    actual = rel(rel_raw, rel_dist, pos)
    rel_states = rel.norm(rel_raw.view(1, 5, 4, cfg.d_rel), pos)
    rel_logits = (rel_states @ rel.proj_t.T).transpose(1, 2)
    gather_idx = rel_dist.clamp(0, 7).long().expand(1, 4, 5, 32)
    expected = rel_logits.gather(-1, gather_idx).masked_fill(
        ((rel_dist < 0) | (rel_dist >= 8)).view(1, 1, 5, 32), 0.0
    )
    torch.testing.assert_close(
        actual[:, :, :3, :], expected[:, :, :3, :], atol=1e-5, rtol=1e-5
    )
    self.assertTrue(torch.isfinite(actual).all().item())

  def test_dynamic_short_conv_rank4_matches_upstream_5d(self):
    torch.manual_seed(1)
    dconv = inkling2_static.Inkling2LoopDynamicShortConvolution(
        hidden_size=16,
        num_heads=2,
        conv_kernel_size=4,
        layer_idx=1,
        conv_idx=0,
    )
    with torch.no_grad():
      dconv.conv_weight.normal_(0.0, 0.2)
    x = torch.randn(1, 6, 16)
    dyn_w_raw = torch.randn(1, 6, 2 * 4)
    actual = dconv(x, dyn_w_raw)

    # Upstream 5D reference (conv_weight is oldest -> newest; flip to lag).
    dyn_w = dyn_w_raw.float().view(1, 6, 2, 1, 4)
    static_w = dconv.conv_weight[0].float().flip(0)
    w = static_w.T.view(2, 8, 4) + dyn_w
    ctx = F.pad(x.float().transpose(1, 2), (3, 0))
    windows = (
        ctx.unfold(-1, 4, 1).flip(-1).transpose(1, 2).reshape(1, 6, 2, 8, 4)
    )
    expected = (
        (windows * w).sum(-1).reshape(1, 6, 16) + x.float()
    ) / math.sqrt(9)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

  def test_prefill_plus_decode_matches_full_sequence(self):
    cfg = _tiny_config()
    model = inkling2_static.Inkling2LoopStaticForCausalLM(cfg).eval()
    _init_random_weights(model, seed=7)

    export_cfg = exportable_module_config.ExportableModuleConfig(
        model="inkling2_loop", cache_length=16, batch_size=1
    )
    tokens = torch.tensor([[3, 11, 27, 4, 19, 8]], dtype=torch.int32)

    # Full 6-token forward in one shot.
    cache_full = inkling2_cache.Inkling2LoopLiteRTLMCache.create_from_config(
        cfg, export_cfg
    )
    pos_full = torch.arange(6, dtype=torch.int32)
    cache_full.set_cache_runtime_args({"cache_position": pos_full})
    mask_full = inkling2_exportable.create_causal_mask(6, 16, pos_full)
    with torch.no_grad():
      logits_full, _ = model(
          tokens,
          pos_full.unsqueeze(0),
          past_key_values=cache_full,
          attention_mask=mask_full,
      )

    # Prefill first 4 tokens (padded to 6 with 2 pad tokens!), then decode 2.
    cache_step = inkling2_cache.Inkling2LoopLiteRTLMCache.create_from_config(
        cfg, export_cfg
    )
    prefill_toks = torch.tensor([[3, 11, 27, 4, 0, 0]], dtype=torch.int32)
    prefill_pos = torch.tensor([0, 1, 2, 3, 0, 0], dtype=torch.int32)
    prefill_valid = torch.tensor([[1, 1, 1, 1, 0, 0]], dtype=torch.float32)
    cache_step.set_cache_runtime_args({"cache_position": prefill_pos})
    prefill_mask = inkling2_exportable.create_causal_mask(6, 16, prefill_pos)
    with torch.no_grad():
      logits_p, cache_step = model(
          prefill_toks,
          prefill_pos.unsqueeze(0),
          past_key_values=cache_step,
          attention_mask=prefill_mask,
          valid_mask=prefill_valid,
      )
      torch.testing.assert_close(
          logits_p[:, :4, :], logits_full[:, :4, :], atol=1e-4, rtol=1e-4
      )

      # Decode token 4 and token 5 one by one.
      for step_idx in (4, 5):
        step_tok = tokens[:, step_idx : step_idx + 1]
        step_pos = torch.tensor([step_idx], dtype=torch.int32)
        cache_step.set_cache_runtime_args({"cache_position": step_pos})
        step_mask = inkling2_exportable.create_causal_mask(1, 16, step_pos)
        logits_d, cache_step = model(
            step_tok,
            step_pos.unsqueeze(0),
            past_key_values=cache_step,
            attention_mask=step_mask,
        )
        torch.testing.assert_close(
            logits_d[:, 0, :], logits_full[:, step_idx, :], atol=1e-4, rtol=1e-4
        )

  def test_checkpoint_resolution_nvfp4_mxfp8_and_renames(self):
    ext = inkling2_ext.Inkling2LoopExtension()
    cfg = _tiny_config()

    # Synthetic raw checkpoint tensors.
    raw: dict[str, torch.Tensor] = {
        "model.llm.embed.weight": torch.randn(64, 32),
        "model.llm.embed_norm.weight": torch.randn(32),
        "model.llm.unembed.weight": torch.randn(64, 32),
        "model.llm.norm.weight": torch.randn(32),
        "model.llm.attn_res.output_query": torch.randn(32),
        "model.llm.middle_cycle_cross_pass_queries": (
            torch.arange(4 * 32, dtype=torch.float32).reshape(4, 32)
        ),
        "model.llm.middle_cycle_cross_pass_kv_queries": (
            torch.arange(4 * 32, dtype=torch.float32).reshape(4, 32) + 1000.0
        ),
        "model.llm.attn_res.attn_queries.0": torch.randn(32),
        "model.llm.attn_res.mlp_queries.0": torch.randn(32),
        "model.llm.layers.0.attn.wq_du.weight": torch.randn(32, 32),
        "model.llm.layers.0.attn.gate_attn.weight": torch.randn(32, 32),
        "model.llm.layers.0.attn.wr_du.weight": torch.randn(16, 32),
        "model.llm.layers.0.attn.attn_sink_proj.weight": torch.randn(4, 32),
        "model.llm.layers.1.attn.wk_dv.weight": torch.randn(16, 32),
        "model.llm.layers.1.attn.k_sconv.weight_proj": torch.randn(8, 32),
        "model.llm.layers.2.controllers.attn.forget_weight": torch.randn(32, 8),
        "model.llm.layers.2.controllers.attn.gain_weight": torch.randn(32, 8),
        "model.llm.layers.0.attn.rel_logits_proj.proj": (
            torch.arange(4 * 8, dtype=torch.float32).reshape(4, 8)
        ),
        "model.llm.layers.0.attn_sconv.weight": (
            torch.arange(32 * 4, dtype=torch.float32).reshape(32, 1, 4)
        ),
        "model.llm.layers.1.attn.k_sconv.static_w": (
            torch.arange(4 * 16, dtype=torch.float32).reshape(4, 16)
        ),
    }

    # Randomized NVFP4 expert at layer 0 (4 experts, 32 rows, 32 cols -> 16
    # packed bytes) and randomized MXFP8 expert at layer 5, checked against
    # upstream `transformers.core_model_loading.Inkling2LoopDequantizeExperts`
    # so any nibble, gate/up row-split, scale, or per-expert amax swap fails.
    gen = torch.Generator().manual_seed(123)
    raw["model.llm.layers.0.mlp.experts.w13_weight"] = torch.randint(
        0, 256, (4, 32, 16), dtype=torch.uint8, generator=gen
    )
    raw["model.llm.layers.0.mlp.experts.w13_weight_scale"] = (
        torch.rand((4, 32, 2), generator=gen)
        .mul(1.5)
        .add(0.25)
        .to(torch.float8_e4m3fn)
    )
    raw["model.llm.layers.0.mlp.experts.w13_weight_amax"] = torch.tensor(
        [1.25, 2.5, 0.75, 3.0], dtype=torch.float32
    )
    raw["model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator"] = (
        torch.tensor([4.0], dtype=torch.float32)
    )

    raw["model.llm.layers.5.mlp.experts.w2_weight"] = torch.randn(
        (4, 32, 32), generator=gen
    ).to(torch.float8_e4m3fn)
    raw["model.llm.layers.5.mlp.experts.w2_weight_scale"] = torch.randint(
        120, 134, (4, 32, 1), dtype=torch.uint8, generator=gen
    )

    def try_load(k: str) -> torch.Tensor | None:
      return raw.get(k)

    lm_head = ext.resolve_checkpoint_tensor("lm_head.weight", try_load, cfg)
    self.assertIsNotNone(lm_head)
    self.assertEqual(tuple(lm_head.shape), (60, 32))

    all_msg_q = ext.resolve_checkpoint_tensor(
        "model.message_input.all_queries", try_load, cfg
    )
    self.assertIsNotNone(all_msg_q)
    self.assertEqual(tuple(all_msg_q.shape), (8, 32))
    # Verify [Q, K, V, MLP] ordering for loop layer 0.
    torch.testing.assert_close(
        all_msg_q[0], raw["model.llm.middle_cycle_cross_pass_queries"][0]
    )
    torch.testing.assert_close(
        all_msg_q[1], raw["model.llm.middle_cycle_cross_pass_kv_queries"][0]
    )
    torch.testing.assert_close(
        all_msg_q[2], raw["model.llm.middle_cycle_cross_pass_kv_queries"][1]
    )
    torch.testing.assert_close(
        all_msg_q[3], raw["model.llm.middle_cycle_cross_pass_queries"][1]
    )

    fused_q = ext.resolve_checkpoint_tensor(
        "model.layers.0.self_attn.q_o_rel_sink_proj.weight", try_load, cfg
    )
    self.assertIsNotNone(fused_q)
    self.assertEqual(tuple(fused_q.shape), (32 + 32 + 16 + 4, 32))

    fused_k = ext.resolve_checkpoint_tensor(
        "model.layers.1.self_attn.k_proj.fused_linear.weight", try_load, cfg
    )
    self.assertIsNotNone(fused_k)
    self.assertEqual(tuple(fused_k.shape), (16 + 8, 32))

    fused_gate = ext.resolve_checkpoint_tensor(
        "model.layers.2.q_message_gate.gate_proj.weight", try_load, cfg
    )
    self.assertIsNotNone(fused_gate)
    self.assertEqual(tuple(fused_gate.shape), (64, 8))

    proj_t = ext.resolve_checkpoint_tensor(
        "model.layers.0.self_attn.relative_position_bias.proj_t", try_load, cfg
    )
    self.assertIsNotNone(proj_t)
    self.assertEqual(tuple(proj_t.shape), (8, 4))
    torch.testing.assert_close(
        proj_t, raw["model.llm.layers.0.attn.rel_logits_proj.proj"].T
    )

    conv_w = ext.resolve_checkpoint_tensor(
        "model.layers.0.post_attention_convolution.conv_weight", try_load, cfg
    )
    self.assertIsNotNone(conv_w)
    self.assertEqual(tuple(conv_w.shape), (1, 4, 32))
    torch.testing.assert_close(
        conv_w[0, 2],
        raw["model.llm.layers.0.attn_sconv.weight"][:, 0, 2],
    )

    static_w = ext.resolve_checkpoint_tensor(
        "model.layers.1.self_attn.k_proj.sconv.conv_weight", try_load, cfg
    )
    self.assertIsNotNone(static_w)
    self.assertEqual(tuple(static_w.shape), (1, 4, 16))
    # Oldest tap (index 0) corresponds to lag 3 in checkpoint static_w.
    torch.testing.assert_close(
        static_w[0, 0], raw["model.llm.layers.1.attn.k_sconv.static_w"][3]
    )

    # attn_queries.0 maps to layers.1.attention_input.query (+1 offset).
    self.assertIsNotNone(
        ext.resolve_checkpoint_tensor(
            "model.layers.1.attention_input.query", try_load, cfg
        )
    )
    self.assertIsNone(
        ext.resolve_checkpoint_tensor(
            "model.layers.0.attention_input.query", try_load, cfg
        )
    )

    # Compare randomized NVFP4 dequant + de-interleave against transformers ref.
    nvfp4_gate = ext.resolve_checkpoint_tensor(
        "model.layers.0.mlp.experts.flattened_gate_weight", try_load, cfg
    )
    nvfp4_up = ext.resolve_checkpoint_tensor(
        "model.layers.0.mlp.experts.flattened_ff1_weight", try_load, cfg
    )
    self.assertIsNotNone(nvfp4_gate)
    self.assertIsNotNone(nvfp4_up)
    self.assertEqual(tuple(nvfp4_gate.shape), (16, 4, 1, 32))
    self.assertEqual(tuple(nvfp4_up.shape), (16, 4, 1, 32))

    mxfp8_w = ext.resolve_checkpoint_tensor(
        "model.layers.5.mlp.experts.flattened_linear_weight", try_load, cfg
    )
    self.assertIsNotNone(mxfp8_w)
    self.assertEqual(tuple(mxfp8_w.shape), (32, 4, 1, 32))

    if core_model_loading is not None and hasattr(
        core_model_loading, "Inkling2LoopDequantizeExperts"
    ):
      deq_op = core_model_loading.Inkling2LoopDequantizeExperts()
      deinterleave_op = core_model_loading.Interleave(dim=1)
      nvfp4_patterns = ["w", "s", "a", "d"]
      ref_w13 = deq_op.convert(
          {
              "w": raw["model.llm.layers.0.mlp.experts.w13_weight"],
              "s": raw["model.llm.layers.0.mlp.experts.w13_weight_scale"],
              "a": raw["model.llm.layers.0.mlp.experts.w13_weight_amax"],
              "d": raw[
                  "model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator"
              ],
          },
          source_patterns=nvfp4_patterns,
          target_patterns=["w13"],
      )["w13"]
      ref_w13 = deinterleave_op.convert(
          {"w13": ref_w13}, source_patterns=["w13"], target_patterns=["w13"]
      )["w13"]
      ref_gate, ref_up = ref_w13.chunk(2, dim=1)
      torch.testing.assert_close(
          nvfp4_gate.float(),
          moe_lib.flatten_expert_weight(ref_gate.contiguous()).float(),
          atol=1e-5,
          rtol=1e-5,
      )
      torch.testing.assert_close(
          nvfp4_up.float(),
          moe_lib.flatten_expert_weight(ref_up.contiguous()).float(),
          atol=1e-5,
          rtol=1e-5,
      )

      # Compare randomized MXFP8 dequant against transformers ref.
      ref_w2 = deq_op.convert(
          {
              "w": raw["model.llm.layers.5.mlp.experts.w2_weight"],
              "s": raw["model.llm.layers.5.mlp.experts.w2_weight_scale"],
          },
          source_patterns=["w", "s", "a", "d"],
          target_patterns=["w2"],
      )["w2"]
      torch.testing.assert_close(
          mxfp8_w.float(),
          moe_lib.flatten_expert_weight(ref_w2.contiguous()).float(),
          atol=1e-5,
          rtol=1e-5,
      )

  def test_numerical_parity_against_transformers_inkling2_loop(self):
    if hf_inkling2_cfg is None or hf_inkling2_mod is None:
      self.skipTest("Requires transformers >= 5.24 with inkling2_loop support.")
    # Sequence length (10) exceeds both `sliding_window_size` (6) and
    # `rel_extent` (6) so sliding-window masking and relative-bias cutoff
    # both exercise non-trivial boundaries against upstream transformers.
    static_cfg = _tiny_config()
    static_cfg.sliding_window_size = 6
    static_cfg.rel_extent = 6
    hf_cfg = hf_inkling2_cfg.Inkling2LoopTextConfig(
        vocab_size=static_cfg.vocab_size,
        unpadded_vocab_size=static_cfg.unpadded_vocab_size,
        hidden_size=static_cfg.hidden_size,
        num_hidden_layers=static_cfg.num_hidden_layers,
        num_attention_heads=static_cfg.num_attention_heads,
        num_key_value_heads=static_cfg.num_key_value_heads,
        head_dim=static_cfg.head_dim,
        swa_num_attention_heads=static_cfg.swa_num_attention_heads,
        swa_num_key_value_heads=static_cfg.swa_num_key_value_heads,
        swa_head_dim=static_cfg.swa_head_dim,
        sliding_window_size=static_cfg.sliding_window_size,
        d_rel=static_cfg.d_rel,
        rel_extent=static_cfg.rel_extent,
        log_scaling_n_floor=static_cfg.log_scaling_n_floor,
        log_scaling_alpha=static_cfg.log_scaling_alpha,
        layer_types=list(static_cfg.layer_types),
        rms_norm_eps=static_cfg.rms_norm_eps,
        conv_kernel_size=static_cfg.conv_kernel_size,
        moe_intermediate_size=static_cfg.moe_intermediate_size,
        n_routed_experts=static_cfg.n_routed_experts,
        num_experts_per_tok=static_cfg.num_experts_per_tok,
        route_scale=static_cfg.route_scale,
        n_layers_per_attn_res_block=static_cfg.n_layers_per_attn_res_block,
        mlp_gate_softcap=static_cfg.mlp_gate_softcap,
        mlp_up_softcap=static_cfg.mlp_up_softcap,
        final_logit_softcapping=static_cfg.final_logit_softcapping,
        loop_layer_index_start=static_cfg.loop_layer_index_start,
        loop_layer_index_end=static_cfg.loop_layer_index_end,
        loop_num_passes=static_cfg.loop_num_passes,
        loop_gate_rank=static_cfg.loop_gate_rank,
    )
    hf_model = hf_inkling2_mod.Inkling2LoopForCausalLM(hf_cfg).eval()
    _init_random_weights(hf_model, seed=31)
    hf_sd = {k: v.detach().clone() for k, v in hf_model.state_dict().items()}

    static_model = inkling2_static.Inkling2LoopStaticForCausalLM(
        static_cfg
    ).eval()
    ext = inkling2_ext.Inkling2LoopExtension()
    resolved_sd = {}
    for name in static_model.state_dict():
      tensor = ext.resolve_checkpoint_tensor(name, hf_sd.get, static_cfg)
      self.assertIsNotNone(tensor, f"Failed to resolve {name} from HF state")
      resolved_sd[name] = tensor
    static_model.load_state_dict(resolved_sd, strict=True)

    tokens = torch.tensor([[3, 11, 27, 4, 19, 8, 15, 22, 9, 6]])
    with torch.no_grad():
      hf_logits = hf_model(input_ids=tokens.long(), use_cache=False).logits

    export_cfg = exportable_module_config.ExportableModuleConfig(
        model="inkling2_loop", cache_length=16, batch_size=1
    )
    # 1) Full 10-token one-shot parity.
    cache_full = inkling2_cache.Inkling2LoopLiteRTLMCache.create_from_config(
        static_cfg, export_cfg
    )
    pos_full = torch.arange(10, dtype=torch.int32)
    cache_full.set_cache_runtime_args({"cache_position": pos_full})
    mask_full = inkling2_exportable.create_causal_mask(10, 16, pos_full)
    with torch.no_grad():
      static_full, _ = static_model(
          tokens.to(torch.int32),
          pos_full.unsqueeze(0),
          past_key_values=cache_full,
          attention_mask=mask_full,
      )
    torch.testing.assert_close(
        static_full[:, :, : static_cfg.unpadded_vocab_size].float(),
        hf_logits.float(),
        atol=1e-4,
        rtol=1e-4,
    )

    # 2) Padded prefill (7 valid tokens padded to 8) + 3 decode steps crossing
    # the sliding window (6) and rel_extent (6) boundaries.
    cache_step = inkling2_cache.Inkling2LoopLiteRTLMCache.create_from_config(
        static_cfg, export_cfg
    )
    prefill_toks = torch.cat(
        [tokens[:, :7].to(torch.int32), torch.zeros((1, 1), dtype=torch.int32)],
        dim=1,
    )
    prefill_pos = torch.tensor([0, 1, 2, 3, 4, 5, 6, 0], dtype=torch.int32)
    prefill_valid = torch.tensor(
        [[1, 1, 1, 1, 1, 1, 1, 0]], dtype=torch.float32
    )
    cache_step.set_cache_runtime_args({"cache_position": prefill_pos})
    prefill_mask = inkling2_exportable.create_causal_mask(8, 16, prefill_pos)
    with torch.no_grad():
      logits_p, cache_step = static_model(
          prefill_toks,
          prefill_pos.unsqueeze(0),
          past_key_values=cache_step,
          attention_mask=prefill_mask,
          valid_mask=prefill_valid,
      )
      torch.testing.assert_close(
          logits_p[:, :7, : static_cfg.unpadded_vocab_size].float(),
          hf_logits[:, :7, :].float(),
          atol=1e-4,
          rtol=1e-4,
      )
      for step_idx in (7, 8, 9):
        step_tok = tokens[:, step_idx : step_idx + 1].to(torch.int32)
        step_pos = torch.tensor([step_idx], dtype=torch.int32)
        cache_step.set_cache_runtime_args({"cache_position": step_pos})
        step_mask = inkling2_exportable.create_causal_mask(1, 16, step_pos)
        logits_d, cache_step = static_model(
            step_tok,
            step_pos.unsqueeze(0),
            past_key_values=cache_step,
            attention_mask=step_mask,
        )
        torch.testing.assert_close(
            logits_d[:, 0, : static_cfg.unpadded_vocab_size].float(),
            hf_logits[:, step_idx, :].float(),
            atol=1e-4,
            rtol=1e-4,
        )

  def test_logits_to_keep_slices_before_lm_head(self):
    cfg = _tiny_config()
    model = inkling2_static.Inkling2LoopStaticForCausalLM(cfg).eval()
    _init_random_weights(model, seed=37)
    wrapper = inkling2_exportable.Inkling2LoopStaticModelHFWrapper(model)
    tokens = torch.tensor([[3, 11, 27, 4, 19, 8]], dtype=torch.int32)
    positions = torch.arange(6, dtype=torch.int32).unsqueeze(0)

    with torch.no_grad():
      full_logits, _ = model(tokens, positions, logits_to_keep=0)
      last1_logits, _ = model(tokens, positions, logits_to_keep=1)
      last3_logits, _ = model(tokens, positions, logits_to_keep=3)
      idx_logits, _ = model(
          tokens, positions, logits_to_keep=torch.tensor([1, 4])
      )
      wrapper_out = wrapper(
          input_ids=tokens, position_ids=positions, logits_to_keep=1
      )

    self.assertEqual(full_logits.shape[1], 6)
    self.assertEqual(last1_logits.shape[1], 1)
    self.assertEqual(last3_logits.shape[1], 3)
    self.assertEqual(idx_logits.shape[1], 2)
    self.assertEqual(wrapper_out.logits.shape[1], 1)
    torch.testing.assert_close(last1_logits, full_logits[:, -1:, :])
    torch.testing.assert_close(last3_logits, full_logits[:, -3:, :])
    torch.testing.assert_close(idx_logits, full_logits[:, [1, 4], :])
    torch.testing.assert_close(wrapper_out.logits, full_logits[:, -1:, :])

  def test_load_config_and_missing_recipe_error(self):
    ext = inkling2_ext.Inkling2LoopExtension()
    cfg = _tiny_config()
    with tempfile.TemporaryDirectory() as tmpdir:
      nested_dir = os.path.join(tmpdir, "nested")
      flat_dir = os.path.join(tmpdir, "flat")
      os.makedirs(nested_dir, exist_ok=True)
      os.makedirs(flat_dir, exist_ok=True)
      with open(os.path.join(nested_dir, "config.json"), "w") as f:
        json.dump(
            {
                "model_type": "inkling2_loop",
                "eos_token_id": 200006,
                "text_config": cfg.to_dict(),
            },
            f,
        )
      with open(os.path.join(flat_dir, "config.json"), "w") as f:
        json.dump(cfg.to_dict(), f)

      loaded_nested = ext.load_config(nested_dir)
      self.assertIsInstance(loaded_nested, inkling2_static.Inkling2LoopConfig)
      self.assertEqual(loaded_nested.model_type, "inkling2_loop")
      loaded_flat = ext.load_config(flat_dir)
      self.assertIsInstance(loaded_flat, inkling2_static.Inkling2LoopTextConfig)

    with mock.patch.object(os.path, "isfile", return_value=False):
      with self.assertRaisesRegex(FileNotFoundError, "recipe_w4b32_moe.json"):
        ext.get_export_defaults({})

  def test_torch_export_prefill_and_decode_rank_le_4(self):
    cfg = _tiny_config()
    model = inkling2_static.Inkling2LoopStaticForCausalLM(cfg).eval()
    _init_random_weights(model, seed=13)

    export_cfg = exportable_module_config.ExportableModuleConfig(
        model="inkling2_loop",
        prefill_lengths=[4],
        cache_length=16,
        batch_size=1,
        cache_implementation="Inkling2LoopLiteRTLMCache",
        apply_gpu_composites=False,
    )
    prefill_mod = (
        inkling2_exportable.LiteRTExportableModuleForInkling2LoopPrefill(
            model, export_cfg
        )
    )
    decode_mod = (
        inkling2_exportable.LiteRTExportableModuleForInkling2LoopGenerate(
            model, export_cfg
        )
    )

    prefill_samples = prefill_mod.get_sample_inputs(cfg)
    decode_samples = decode_mod.get_sample_inputs(cfg)

    ep_prefill = torch.export.export(
        prefill_mod, args=(), kwargs=prefill_samples["prefill_4"][0]
    )
    ep_decode = torch.export.export(
        decode_mod, args=(), kwargs=decode_samples["decode"][0]
    )

    # Verify every tensor node in both exported graphs has rank <= 4 (ML Drift
    # GPU invariant).
    for ep in (ep_prefill, ep_decode):
      for node in ep.graph.nodes:
        val = node.meta.get("val")
        if isinstance(val, torch.Tensor):
          self.assertLessEqual(
              val.ndim,
              4,
              f"Node {node.name} ({node.target}) has rank {val.ndim} > 4:"
              f" {tuple(val.shape)}",
          )

  def test_executor_metadata_buffers(self):
    cfg = _tiny_config()
    export_cfg = exportable_module_config.ExportableModuleConfig(
        model="inkling2_loop", cache_length=16, batch_size=1
    )

    class _Artifacts:
      model_config = cfg

    exec_meta = inkling2_metadata.build_inkling2_loop_executor_metadata(
        _Artifacts(), export_cfg, None
    )
    # 10 logical layers * (2 KV + 4 conv) = 60 state buffers.
    self.assertLen(exec_meta.llm_executor_metadata.state_buffers, 60)
    self.assertEqual(exec_meta.llm_executor_metadata.max_history_size, 0)

  def test_tiny_v2_export_and_quantize_w4b32_moe(self):
    if not converter_v2.is_supported():
      self.skipTest("Converter V2 requires a newer TensorFlow build.")
    cfg = _tiny_config()
    # BLOCKWISE_32 requires hidden_size and moe_intermediate_size % 32 == 0.
    cfg.moe_intermediate_size = 32
    model = inkling2_static.Inkling2LoopStaticForCausalLM(cfg).eval()
    _init_random_weights(model, seed=19)

    recipe_path = os.path.join(
        os.path.dirname(os.path.abspath(inkling2_ext.__file__)),
        "recipes",
        "recipe_w4b32_moe.json",
    )
    self.assertTrue(os.path.isfile(recipe_path))

    with tempfile.TemporaryDirectory() as tmpdir:
      ckpt_dir = os.path.join(tmpdir, "ckpt")
      out_dir = os.path.join(tmpdir, "out")
      os.makedirs(ckpt_dir, exist_ok=True)
      with open(os.path.join(ckpt_dir, "config.json"), "w") as f:
        json.dump(cfg.to_dict(), f)
      vocab = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3}
      for idx in range(4, cfg.vocab_size):
        vocab[f"tok_{idx}"] = idx
      with open(os.path.join(ckpt_dir, "tokenizer.json"), "w") as f:
        json.dump(
            {
                "version": "1.0",
                "truncation": None,
                "padding": None,
                "added_tokens": [],
                "normalizer": None,
                "pre_tokenizer": {"type": "Whitespace"},
                "post_processor": None,
                "decoder": None,
                "model": {
                    "type": "WordLevel",
                    "vocab": vocab,
                    "unk_token": "<unk>",
                },
            },
            f,
        )
      with open(os.path.join(ckpt_dir, "tokenizer_config.json"), "w") as f:
        json.dump(
            {
                "tokenizer_class": "PreTrainedTokenizerFast",
                "pad_token": "<pad>",
                "bos_token": "<bos>",
                "eos_token": "<eos>",
                "unk_token": "<unk>",
            },
            f,
        )
      sd = {
          k: v.detach().cpu().contiguous()
          for k, v in model.state_dict().items()
      }
      safetensors.torch.save_file(
          sd, os.path.join(ckpt_dir, "model.safetensors")
      )

      export_lib.export(
          model=ckpt_dir,
          output_dir=out_dir,
          prefill_lengths=[4],
          cache_length=16,
          quantization_recipe=recipe_path,
          use_v2=True,
          bundle_litert_lm=True,
          litert_lm_llm_metadata_override="none",
          apply_gpu_composites=False,
          externalize_weights=False,
          delete_in_memory_params=True,
      )

      litertlm_files = [
          f for f in os.listdir(out_dir) if f.endswith(".litertlm")
      ]
      self.assertNotEmpty(litertlm_files)
      self.assertGreater(
          os.path.getsize(os.path.join(out_dir, litertlm_files[0])), 0
      )

  def test_tiny_v2_export_bfloat16_and_buffer_sharing(self):
    if not converter_v2.is_supported():
      self.skipTest("Converter V2 requires a newer TensorFlow build.")
    cfg = _tiny_config()
    cfg.moe_intermediate_size = 32
    model = inkling2_static.Inkling2LoopStaticForCausalLM(cfg).eval()
    _init_random_weights(model, seed=23)

    recipe_path = os.path.join(
        os.path.dirname(os.path.abspath(inkling2_ext.__file__)),
        "recipes",
        "recipe_mixed_iq4_inspired.json",
    )
    self.assertTrue(os.path.isfile(recipe_path))

    with tempfile.TemporaryDirectory() as tmpdir:
      ckpt_dir = os.path.join(tmpdir, "ckpt")
      out_dir = os.path.join(tmpdir, "out")
      os.makedirs(ckpt_dir, exist_ok=True)
      with open(os.path.join(ckpt_dir, "config.json"), "w") as f:
        json.dump(cfg.to_dict(), f)
      vocab = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3}
      for idx in range(4, cfg.vocab_size):
        vocab[f"tok_{idx}"] = idx
      with open(os.path.join(ckpt_dir, "tokenizer.json"), "w") as f:
        json.dump(
            {
                "version": "1.0",
                "truncation": None,
                "padding": None,
                "added_tokens": [],
                "normalizer": None,
                "pre_tokenizer": {"type": "Whitespace"},
                "post_processor": None,
                "decoder": None,
                "model": {
                    "type": "WordLevel",
                    "vocab": vocab,
                    "unk_token": "<unk>",
                },
            },
            f,
        )
      with open(os.path.join(ckpt_dir, "tokenizer_config.json"), "w") as f:
        json.dump(
            {
                "tokenizer_class": "PreTrainedTokenizerFast",
                "pad_token": "<pad>",
                "bos_token": "<bos>",
                "eos_token": "<eos>",
                "unk_token": "<unk>",
            },
            f,
        )
      sd = {
          k: v.detach().cpu().to(torch.bfloat16).contiguous()
          for k, v in model.state_dict().items()
      }
      safetensors.torch.save_file(
          sd, os.path.join(ckpt_dir, "model.safetensors")
      )

      export_lib.export(
          model=ckpt_dir,
          output_dir=out_dir,
          prefill_lengths=[4],
          cache_length=16,
          quantization_recipe=recipe_path,
          model_dtype="bfloat16",
          experimental_use_fp16=False,
          use_v2=True,
          bundle_litert_lm=True,
          litert_lm_llm_metadata_override="none",
          keep_temporary_files=True,
          apply_gpu_composites=True,
          externalize_weights=False,
          delete_in_memory_params=True,
      )

      litertlm_files = [
          f for f in os.listdir(out_dir) if f.endswith(".litertlm")
      ]
      self.assertNotEmpty(litertlm_files)
      quant_tflite = os.path.join(out_dir, "model_quantized.tflite")
      self.assertTrue(os.path.isfile(quant_tflite))

      fb_model = tfl_flatbuffer_utils.read_model(quant_tflite)
      moe_gate_buffers_per_sg = []
      moe_scopes = []
      for sg in fb_model.subgraphs:
        sg_gate_bufs = []
        for op in sg.operators:
          code = tfl_flatbuffer_utils.get_custom_code(
              fb_model.operatorCodes[op.opcodeIndex]
          )
          if code == "moe":
            # Quantized MoE op has 10 inputs with INT4/INT8 weights.
            self.assertLen(op.inputs, 10)
            gate_tensor = sg.tensors[op.inputs[3]]
            self.assertIn(
                gate_tensor.type,
                (qtyping.TensorType.INT4, qtyping.TensorType.INT8),
            )
            sg_gate_bufs.append(gate_tensor.buffer)
            moe_scopes.append(tfl_flatbuffer_utils.get_op_scope(op, sg.tensors))
        if sg_gate_bufs:
          moe_gate_buffers_per_sg.append(sg_gate_bufs)

      self.assertNotEmpty(moe_gate_buffers_per_sg)
      # Tiny model has 10 logical layers from 6 physical layers: 10 MoE ops per
      # signature, sharing only 6 unique gate weight buffers across loop passes.
      for sg_gate_bufs in moe_gate_buffers_per_sg:
        self.assertLen(sg_gate_bufs, 10)
        self.assertLen(set(sg_gate_bufs), 6)
      # All signatures (prefill & decode) share the exact same 6 buffers.
      all_gate_bufs = set()
      for bufs in moe_gate_buffers_per_sg:
        all_gate_bufs.update(bufs)
      self.assertLen(all_gate_bufs, 6)

      # Verify full ML Drift GPU delegate compatibility: zero GATHER_ND ops,
      # zero constant-input RESHAPE / SLICE / STRIDED_SLICE / TRANSPOSE ops,
      # zero BFLOAT16 tensors (avoids YNNPACK CPU fallbacks), and every constant
      # GATHER input has a dtype accepted by `ObjectReader::AddConstInput`.
      gather_nd_ops = []
      const_input_gpu_unsupported_ops = []
      const_gather_bad_dtype_ops = []
      bf16_tensors = []
      composite_counts: dict[str, int] = {}
      const_forbidden_builtins = {
          22: "RESHAPE",
          39: "TRANSPOSE",
          45: "STRIDED_SLICE",
          65: "SLICE",
      }
      allowed_const_gather_dtypes = {
          qtyping.TensorType.FLOAT32,
          qtyping.TensorType.FLOAT16,
          qtyping.TensorType.BFLOAT16,
          qtyping.TensorType.INT8,
          qtyping.TensorType.UINT8,
          qtyping.TensorType.INT4,
          qtyping.TensorType.INT2,
          qtyping.TensorType.BOOL,
          qtyping.TensorType.INT32,
      }
      for sg_idx, sg in enumerate(fb_model.subgraphs):
        for t in sg.tensors:
          if t.type == qtyping.TensorType.BFLOAT16:
            bf16_tensors.append((sg_idx, t.name))
        for op_idx, op in enumerate(sg.operators):
          op_code = fb_model.operatorCodes[op.opcodeIndex]
          builtin = max(op_code.deprecatedBuiltinCode, op_code.builtinCode)
          if (
              builtin == qtyping.BuiltinOperator.STABLEHLO_COMPOSITE
              and getattr(op, "builtinOptions2", None) is not None
          ):
            comp_name = getattr(op.builtinOptions2, "name", b"")
            if isinstance(comp_name, bytes):
              comp_name = comp_name.decode("utf-8", errors="ignore")
            composite_counts[comp_name] = composite_counts.get(comp_name, 0) + 1
          # BuiltinOperator.GATHER_ND == 107, GATHER == 36.
          if builtin == 107:
            gather_nd_ops.append(
                (sg_idx, op_idx, sg.tensors[op.outputs[0]].name)
            )
          elif builtin == 36:
            for inp_pos, inp_idx in enumerate(op.inputs):
              if inp_idx < 0:
                continue
              in_t = sg.tensors[inp_idx]
              buf = fb_model.buffers[in_t.buffer]
              is_const = (buf.data is not None and len(buf.data) > 0) or (
                  getattr(buf, "size", 0) or 0
              ) > 0
              if is_const and in_t.type not in allowed_const_gather_dtypes:
                const_gather_bad_dtype_ops.append((
                    sg_idx,
                    op_idx,
                    inp_pos,
                    in_t.type,
                    in_t.name,
                    sg.tensors[op.outputs[0]].name,
                ))
          elif builtin in const_forbidden_builtins:
            in0 = sg.tensors[op.inputs[0]]
            buf = fb_model.buffers[in0.buffer]
            is_const = (buf.data is not None and len(buf.data) > 0) or (
                getattr(buf, "size", 0) or 0
            ) > 0
            if is_const:
              const_input_gpu_unsupported_ops.append((
                  const_forbidden_builtins[builtin],
                  sg_idx,
                  op_idx,
                  in0.name,
                  sg.tensors[op.outputs[0]].name,
              ))
      self.assertEmpty(gather_nd_ops, f"Found GATHER_ND ops: {gather_nd_ops}")
      self.assertEmpty(
          const_input_gpu_unsupported_ops,
          "Found constant-input GPU-unsupported ops:"
          f" {const_input_gpu_unsupported_ops}",
      )
      self.assertEmpty(
          const_gather_bad_dtype_ops,
          "Found constant-input GATHER ops with unsupported ML Drift"
          f" ObjectReader::AddConstInput dtype: {const_gather_bad_dtype_ops}",
      )
      self.assertEmpty(bf16_tensors, f"Found BFLOAT16 tensors: {bf16_tensors}")
      # Verify sensitive small routing / position / AttnRes weights stay float
      # (MessageAttentionResidual emits F.linear only if loop_len > block_size)
      # and no INT8 FC weight has a zero per-channel scale (XNNPACK CPU req).
      float_fc_hits = {
          "Inkling2LoopTopKRouter": 0,
          "Inkling2LoopRelativePositionBias": 0,
          "Inkling2LoopBlockAttentionResidual": 0,
      }
      for sg in fb_model.subgraphs:
        for op in sg.operators:
          op_code = fb_model.operatorCodes[op.opcodeIndex]
          builtin = max(op_code.deprecatedBuiltinCode, op_code.builtinCode)
          if builtin == qtyping.BuiltinOperator.FULLY_CONNECTED:
            scope = tfl_flatbuffer_utils.get_op_scope(op, sg.tensors)
            w_tensor = sg.tensors[op.inputs[1]]
            for key in float_fc_hits:
              if key in scope:
                self.assertEqual(
                    w_tensor.type,
                    qtyping.TensorType.FLOAT32,
                    f"Expected float32 weight for {scope}, got {w_tensor.type}",
                )
                float_fc_hits[key] += 1
            if (
                w_tensor.type == qtyping.TensorType.INT8
                and w_tensor.quantization is not None
                and w_tensor.quantization.scale is not None
            ):
              self.assertTrue(
                  all(s > 0.0 for s in w_tensor.quantization.scale),
                  f"Zero INT8 scale found in {scope}",
              )
      for key, count in float_fc_hits.items():
        self.assertGreater(
            count, 0, f"Expected >= 1 float32 FC matching {key}, got 0"
        )
      for expected_comp in (
          "odml.rms_norm",
          "odml.cache_update",
          "odml.runtime_bmm",
          "odml.short_conv_step",
          "odml.l2_clip",
      ):
        self.assertGreater(
            composite_counts.get(expected_comp, 0),
            0,
            f"Expected {expected_comp} composites, got {composite_counts}",
        )

  def test_ring_buffer_defaults_validation_and_metadata(self):
    ext = inkling2_ext.Inkling2LoopExtension()
    cfg = _tiny_config()

    cpu_gpu_defaults = ext.get_export_defaults(
        {"text_config": {"sliding_window_size": 1024}}, target="cpu_gpu"
    )
    self.assertEqual(
        cpu_gpu_defaults.export_kwargs["sliding_window_ring_buffer_size"], 1024
    )
    npu_defaults = ext.get_export_defaults(
        {"text_config": {"sliding_window_size": 1024}}, target="npu"
    )
    self.assertNotIn(
        "sliding_window_ring_buffer_size", npu_defaults.export_kwargs
    )

    # Ring size < sliding_window_size is rejected.
    with self.assertRaisesRegex(ValueError, "sliding_window_size"):
      bad_small = exportable_module_config.ExportableModuleConfig(
          model="inkling2_loop",
          cache_length=64,
          prefill_lengths=[4],
          sliding_window_ring_buffer_size=32,
      )
      cfg_big_window = _tiny_config()
      cfg_big_window.sliding_window_size = 40
      ext.update_export_config(bad_small, cfg_big_window)

    # Ring size < max(prefill_lengths) is rejected to avoid write collisions.
    with self.assertRaisesRegex(ValueError, "max\\(prefill_lengths\\)"):
      bad_prefill = exportable_module_config.ExportableModuleConfig(
          model="inkling2_loop",
          cache_length=128,
          prefill_lengths=[64],
          sliding_window_ring_buffer_size=32,
      )
      ext.update_export_config(bad_prefill, cfg)

    # Ring size >= cache_length automatically falls back to linear cache.
    small_cache_cfg = exportable_module_config.ExportableModuleConfig(
        model="inkling2_loop",
        cache_length=32,
        prefill_lengths=[4],
        sliding_window_ring_buffer_size=32,
    )
    updated_small = ext.update_export_config(small_cache_cfg, cfg)
    self.assertIsNone(updated_small.sliding_window_ring_buffer_size)

    # Valid ring buffer config emits TYPE_LOCAL_* for sliding layers and
    # TYPE_GLOBAL_* for full layers in ExecutorMetadata.
    ring_cfg = exportable_module_config.ExportableModuleConfig(
        model="inkling2_loop",
        cache_length=64,
        prefill_lengths=[4],
        sliding_window_ring_buffer_size=32,
    )
    updated_ring = ext.update_export_config(ring_cfg, cfg)
    self.assertEqual(updated_ring.sliding_window_ring_buffer_size, 32)

    class _Artifacts:
      model_config = cfg

    exec_meta = inkling2_metadata.build_inkling2_loop_executor_metadata(
        _Artifacts(), updated_ring, None
    )
    bufs_by_name = {
        b.prefill_input_name: b
        for b in exec_meta.llm_executor_metadata.state_buffers
    }
    # Logical layer 0 -> phys 0 (sliding), logical layer 1 -> phys 1 (full).
    self.assertEqual(bufs_by_name["kv_cache_k_0"].type, 3)  # TYPE_LOCAL_KEY
    self.assertEqual(bufs_by_name["kv_cache_v_0"].type, 4)  # TYPE_LOCAL_VALUE
    self.assertEqual(bufs_by_name["kv_cache_k_0"].maximum_sequence_length, 32)
    self.assertEqual(bufs_by_name["kv_cache_k_0"].minimum_sequence_length, 8)
    self.assertEqual(bufs_by_name["kv_cache_k_1"].type, 1)  # TYPE_GLOBAL_KEY
    self.assertEqual(bufs_by_name["kv_cache_v_1"].type, 2)  # TYPE_GLOBAL_VALUE
    self.assertEqual(bufs_by_name["kv_cache_k_1"].maximum_sequence_length, 64)
    self.assertEqual(
        exec_meta.llm_executor_metadata.attention_mask_settings.sliding_window_size,
        8,
    )

  def test_ring_buffer_multi_step_wrap_around_parity(self):
    cfg = _tiny_config()
    model = inkling2_static.Inkling2LoopStaticForCausalLM(cfg).eval()
    _init_random_weights(model, seed=101)

    total_tokens = 30
    gen = torch.Generator().manual_seed(7)
    all_tokens = torch.randint(
        1, cfg.unpadded_vocab_size, (1, total_tokens), generator=gen
    ).to(torch.int32)

    # Uncached full-sequence reference logits `[1, 30, vocab]`.
    with torch.no_grad():
      ref_logits, _ = model(
          all_tokens,
          torch.arange(total_tokens, dtype=torch.int32).unsqueeze(0),
      )

    for apply_gpu_composites in (False, True):
      with self.subTest(apply_gpu_composites=apply_gpu_composites):
        export_cfg = exportable_module_config.ExportableModuleConfig(
            model="inkling2_loop",
            cache_length=48,
            batch_size=1,
            apply_gpu_composites=apply_gpu_composites,
            use_sdpa_composite=False,
        )
        # Ring buffer size 12 (> sliding_window_size=8, < cache_length=48)
        # wraps multiple times across padded prefill chunks and decode steps.
        cache = inkling2_cache.Inkling2LoopLiteRTLMCache.create_from_config(
            cfg,
            export_cfg,
            batch_size=1,
            cache_length=48,
            sliding_window_ring_buffer_size=12,
        )
        layer0 = cache.layers[0]
        layer1 = cache.layers[1]
        assert isinstance(layer0, inkling2_cache.Inkling2LoopCacheLayer)
        assert isinstance(layer1, inkling2_cache.Inkling2LoopCacheLayer)
        assert layer0.keys is not None and layer1.keys is not None
        self.assertEqual(layer0.keys.shape[2], 12)
        self.assertEqual(layer1.keys.shape[2], 48)

        def _make_param(start: int, update_len: int) -> torch.Tensor:
          end = start + update_len
          return torch.tensor(
              [[[[start, end, end, update_len, 0, 0, 0]]]], dtype=torch.int32
          )

        # Prefill chunks: 6 (padded to 8), 8 (wraps past 12), 5 (padded to 8).
        chunks = [(0, 6, 8), (6, 8, 8), (14, 5, 8)]
        with torch.no_grad():
          for start, valid_len, chunk_len in chunks:
            toks = torch.zeros((1, chunk_len), dtype=torch.int32)
            toks[0, :valid_len] = all_tokens[0, start : start + valid_len]
            pos = torch.zeros((1, chunk_len), dtype=torch.int32)
            pos[0, :valid_len] = torch.arange(
                start, start + valid_len, dtype=torch.int32
            )
            vm = torch.zeros((1, chunk_len), dtype=torch.float32)
            vm[0, :valid_len] = 1.0
            full_mask = inkling2_exportable.create_causal_mask(
                chunk_len, 48, pos[0]
            )
            cache.set_cache_runtime_args({"cache_position": pos[0]})
            extra: dict[str, object] = {}
            if apply_gpu_composites:
              extra = {
                  "apply_gpu_composites": True,
                  "param_tensor": _make_param(start, valid_len),
              }
            logits, cache = model(
                toks,
                pos,
                past_key_values=cache,
                attention_mask=full_mask,
                valid_mask=vm,
                **extra,
            )
            torch.testing.assert_close(
                logits[:, :valid_len, :],
                ref_logits[:, start : start + valid_len, :],
                atol=1e-4,
                rtol=1e-4,
            )

          # Decode steps 19..29 (wraps past 24).
          for step in range(19, total_tokens):
            tok = all_tokens[:, step : step + 1]
            pos = torch.tensor([[step]], dtype=torch.int32)
            full_mask = inkling2_exportable.create_causal_mask(1, 48, pos[0])
            cache.set_cache_runtime_args({"cache_position": pos[0]})
            extra = {}
            if apply_gpu_composites:
              extra = {
                  "apply_gpu_composites": True,
                  "param_tensor": _make_param(step, 1),
              }
            logits, cache = model(
                tok,
                pos,
                past_key_values=cache,
                attention_mask=full_mask,
                **extra,
            )
            torch.testing.assert_close(
                logits,
                ref_logits[:, step : step + 1, :],
                atol=1e-4,
                rtol=1e-4,
            )

  def test_tiny_v2_export_ring_buffer_composites_and_shapes(self):
    if not converter_v2.is_supported():
      self.skipTest("Converter V2 requires a newer TensorFlow build.")
    cfg = _tiny_config()
    cfg.moe_intermediate_size = 32
    model = inkling2_static.Inkling2LoopStaticForCausalLM(cfg).eval()
    _init_random_weights(model, seed=31)

    with tempfile.TemporaryDirectory() as tmpdir:
      ckpt_dir = os.path.join(tmpdir, "ckpt")
      out_dir = os.path.join(tmpdir, "out")
      os.makedirs(ckpt_dir, exist_ok=True)
      with open(os.path.join(ckpt_dir, "config.json"), "w") as f:
        json.dump(cfg.to_dict(), f)
      vocab = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3}
      for idx in range(4, cfg.vocab_size):
        vocab[f"tok_{idx}"] = idx
      with open(os.path.join(ckpt_dir, "tokenizer.json"), "w") as f:
        json.dump(
            {
                "version": "1.0",
                "truncation": None,
                "padding": None,
                "added_tokens": [],
                "normalizer": None,
                "pre_tokenizer": {"type": "Whitespace"},
                "post_processor": None,
                "decoder": None,
                "model": {
                    "type": "WordLevel",
                    "vocab": vocab,
                    "unk_token": "<unk>",
                },
            },
            f,
        )
      with open(os.path.join(ckpt_dir, "tokenizer_config.json"), "w") as f:
        json.dump(
            {
                "tokenizer_class": "PreTrainedTokenizerFast",
                "pad_token": "<pad>",
                "bos_token": "<bos>",
                "eos_token": "<eos>",
                "unk_token": "<unk>",
            },
            f,
        )
      sd = {
          k: v.detach().cpu().contiguous()
          for k, v in model.state_dict().items()
      }
      safetensors.torch.save_file(
          sd, os.path.join(ckpt_dir, "model.safetensors")
      )

      export_lib.export(
          model=ckpt_dir,
          output_dir=out_dir,
          prefill_lengths=[4],
          cache_length=64,
          sliding_window_ring_buffer_size=32,
          quantization_recipe="none",
          use_v2=True,
          bundle_litert_lm=False,
          litert_lm_llm_metadata_override="none",
          keep_temporary_files=True,
          apply_gpu_composites=True,
          externalize_weights=False,
          delete_in_memory_params=True,
      )

      tflite_path = os.path.join(out_dir, "model.tflite")
      self.assertTrue(os.path.isfile(tflite_path))
      fb_model = tfl_flatbuffer_utils.read_model(tflite_path)

      # Verify sliding KV caches use ring size 32 and global caches use 64,
      # and no `local_mask` input is added.
      checked_sgs = 0
      for sig in fb_model.signatureDefs:
        sg = fb_model.subgraphs[sig.subgraphIndex]
        inp_shapes = {
            (
                inp.name.decode("utf-8")
                if isinstance(inp.name, bytes)
                else str(inp.name)
            ): list(sg.tensors[inp.tensorIndex].shape)
            for inp in sig.inputs
        }
        self.assertNotIn("local_mask", inp_shapes)
        if "kv_cache_k_0" in inp_shapes:
          checked_sgs += 1
          # Logical layer 0 (sliding): ring buffer 32; layer 1 (full): 64.
          self.assertEqual(inp_shapes["kv_cache_k_0"][2], 32)
          self.assertEqual(inp_shapes["kv_cache_v_0"][3], 32)
          self.assertEqual(inp_shapes["kv_cache_k_1"][2], 64)
          self.assertEqual(inp_shapes["kv_cache_v_1"][3], 64)
      self.assertGreaterEqual(checked_sgs, 2)

      # Verify zero GATHER_ND ops, zero 0D runtime inputs to rank-mismatched
      # binary elementwise ops (which ML Drift's `PreCheckTfLiteShape` rejects),
      # and presence of cache_update/runtime_bmm.
      composite_counts: dict[str, int] = {}
      binary_elem_ops = {
          qtyping.BuiltinOperator.ADD,
          qtyping.BuiltinOperator.SUB,
          qtyping.BuiltinOperator.MUL,
          qtyping.BuiltinOperator.LESS,
          qtyping.BuiltinOperator.LESS_EQUAL,
          qtyping.BuiltinOperator.GREATER,
          qtyping.BuiltinOperator.GREATER_EQUAL,
          qtyping.BuiltinOperator.FLOOR_MOD,
      }
      for sg in fb_model.subgraphs:
        for op in sg.operators:
          op_code = fb_model.operatorCodes[op.opcodeIndex]
          builtin = max(op_code.deprecatedBuiltinCode, op_code.builtinCode)
          self.assertNotEqual(builtin, 107, "Unexpected GATHER_ND op")
          if builtin in binary_elem_ops and len(op.inputs) == 2:
            t0 = sg.tensors[op.inputs[0]]
            t1 = sg.tensors[op.inputs[1]]
            b0 = fb_model.buffers[t0.buffer]
            b1 = fb_model.buffers[t1.buffer]
            is_rt0 = b0.data is None or len(b0.data) == 0
            is_rt1 = b1.data is None or len(b1.data) == 0
            if is_rt0 and is_rt1 and len(t0.shape) != len(t1.shape):
              self.assertNotEmpty(
                  t0.shape,
                  f"0D runtime input to rank-mismatched binary op {builtin}",
              )
              self.assertNotEmpty(
                  t1.shape,
                  f"0D runtime input to rank-mismatched binary op {builtin}",
              )
          if (
              builtin == qtyping.BuiltinOperator.STABLEHLO_COMPOSITE
              and getattr(op, "builtinOptions2", None) is not None
          ):
            comp_name = getattr(op.builtinOptions2, "name", b"")
            if isinstance(comp_name, bytes):
              comp_name = comp_name.decode("utf-8", errors="ignore")
            composite_counts[comp_name] = composite_counts.get(comp_name, 0) + 1
      self.assertGreater(composite_counts.get("odml.cache_update", 0), 0)
      self.assertGreater(composite_counts.get("odml.runtime_bmm", 0), 0)

      # Verify non-foldable SSA ordering in prefill: every sliding ring-buffer
      # `odml.cache_update` must have both `odml.runtime_bmm` ops reading that
      # layer's `(key_past, value_past)` as strict SSA ancestors via input 2
      # (`param_tensor`), preventing schedulers from reordering the write before
      # the reads.
      checked_prefill_ring_deps = 0
      for sig in fb_model.signatureDefs:
        sig_key = (
            sig.signatureKey.decode("utf-8")
            if isinstance(sig.signatureKey, bytes)
            else str(sig.signatureKey)
        )
        if not sig_key.startswith("prefill"):
          continue
        sg = fb_model.subgraphs[sig.subgraphIndex]
        producer_op: dict[int, int] = {}
        bmm_by_kv_tid: dict[int, list[int]] = {}
        ring_updates: list[tuple[int, int, int, int]] = []
        for op_idx, op in enumerate(sg.operators):
          for out_tid in op.outputs:
            producer_op[out_tid] = op_idx
          op_code = fb_model.operatorCodes[op.opcodeIndex]
          builtin = max(op_code.deprecatedBuiltinCode, op_code.builtinCode)
          if (
              builtin == qtyping.BuiltinOperator.STABLEHLO_COMPOSITE
              and getattr(op, "builtinOptions2", None) is not None
          ):
            comp_name = getattr(op.builtinOptions2, "name", b"")
            if isinstance(comp_name, bytes):
              comp_name = comp_name.decode("utf-8", errors="ignore")
            if comp_name == "odml.runtime_bmm":
              bmm_by_kv_tid.setdefault(op.inputs[1], []).append(op_idx)
            elif comp_name == "odml.cache_update":
              # Sliding ring layers read graph-input KV caches (len 32) directly
              # in `runtime_bmm` before `cache_update`.
              k_tid, v_tid = op.inputs[3], op.inputs[4]
              if (
                  len(sg.tensors[k_tid].shape) == 4
                  and sg.tensors[k_tid].shape[2] == 32
              ):
                ring_updates.append((op_idx, op.inputs[2], k_tid, v_tid))

        for cu_idx, param_tid, k_tid, v_tid in ring_updates:
          checked_prefill_ring_deps += 1
          self.assertIn(k_tid, bmm_by_kv_tid)
          self.assertIn(v_tid, bmm_by_kv_tid)
          # Walk SSA ancestors reachable from `param_tid` (input 2 of
          # `odml.cache_update`).
          ancestors: set[int] = set()
          stack = [param_tid]
          while stack:
            tid = stack.pop()
            p_idx = producer_op.get(tid)
            if p_idx is None or p_idx in ancestors:
              continue
            ancestors.add(p_idx)
            stack.extend(sg.operators[p_idx].inputs)
          for bmm_idx in bmm_by_kv_tid[k_tid] + bmm_by_kv_tid[v_tid]:
            self.assertIn(
                bmm_idx,
                ancestors,
                f"Prefill ring cache_update op#{cu_idx} is missing SSA"
                f" dependency on runtime_bmm op#{bmm_idx}",
            )
      self.assertGreater(checked_prefill_ring_deps, 0)


if __name__ == "__main__":
  absltest.main()
