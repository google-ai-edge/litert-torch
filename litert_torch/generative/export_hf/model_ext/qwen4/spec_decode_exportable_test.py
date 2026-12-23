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
"""Eager parity tests for Qwen4 speculative-decoding exporter side outputs."""

import copy
from typing import Any

from absl import app
from absl.testing import absltest
from litert_torch.generative.export_hf.core import exportable_module_config
from litert_torch.generative.export_hf.model_ext.qwen4 import cache as qwen4_cache
from litert_torch.generative.export_hf.model_ext.qwen4 import export_main as qwen4_export_main
from litert_torch.generative.export_hf.model_ext.qwen4 import exportable_module as qwen4_exportable
from litert_torch.generative.export_hf.model_ext.qwen4 import extension as qwen4_extension
from litert_torch.generative.export_hf.model_ext.qwen4 import modeling_qwen4_exp_static
from litert_torch.generative.export_hf.model_ext.qwen4 import mtp35b_exportable
from litert_torch.generative.export_hf.model_ext.qwen4 import patch as qwen4_patch
import torch

_CACHE_LEN = 32


def _tiny_config() -> Any:
  """Tiny hybrid GDN + QSA + MoE + PLE config using the fused GDN block."""
  qwen4_patch.ensure_hf_qwen4_exp_compat()
  cfg: dict[str, Any] = {
      "architectures": ["Qwen4ExpForCausalLM"],
      "model_type": "qwen4_exp_text",
      "vocab_size": 128,
      "hidden_size": 32,
      "intermediate_size": 64,
      "moe_intermediate_size": 32,
      "shared_expert_intermediate_size": 32,
      "num_hidden_layers": 2,
      "layer_types": ["linear_attention", "qwen_sparse_attention"],
      "num_attention_heads": 2,
      "num_key_value_heads": 1,
      "head_dim": 16,
      # `odml.gated_delta_block` (fused block) needs head_k_dim == 128.
      "linear_num_key_heads": 1,
      "linear_num_value_heads": 1,
      "linear_key_head_dim": 128,
      "linear_value_head_dim": 64,
      "linear_conv_kernel_dim": 4,
      "output_gate_type": "silu",
      "number_of_conv_states": 1,
      "hc_count": 2,
      "hc_lowrank": 8,
      "indexer_n_heads": 2,
      "indexer_kv_heads": 1,
      "indexer_head_dim": 16,
      "indexer_budget": 16,
      "indexer_compress_ratio": 4,
      "num_experts": 4,
      "num_experts_per_tok": 2,
      "rms_norm_eps": 1e-6,
      "pad_token_id": 0,
      "eos_token_id": 2,
      "tie_word_embeddings": False,
      "rope_parameters": {
          "rope_type": "default",
          "rope_theta": 10000.0,
          "partial_rotary_factor": 0.5,
      },
      "ple_layer_ids": [1],
      "ple_embed_dim": 16,
      "ngram_size": 3,
      "heads_per_ngram": 2,
      "ngram_vocab_size_base": 64,
      "make_ngram_vocab_size_divisible_by": 16,
      "split_ngram_parts": 2,
      "ple_conv_kernel_size": 4,
  }
  return modeling_qwen4_exp_static.Qwen4ExpTextConfig.from_dict(cfg)


def _rolling_state_names(cache: Any) -> dict[str, torch.Tensor]:
  """Returns `{suffix: tensor}` for GDN conv/recurrent and PLE rolling states."""
  out: dict[str, torch.Tensor] = {}
  for i, layer in enumerate(cache.layers):
    conv = getattr(layer, "conv_states", None)
    rec = getattr(layer, "recurrent_states", None)
    if isinstance(conv, torch.Tensor) and isinstance(rec, torch.Tensor):
      out[f"c_{i}"] = conv.clone()
      out[f"r_{i}"] = rec.clone()
    ple_ng = getattr(layer, "ple_ngram_states", None)
    if isinstance(ple_ng, torch.Tensor):
      out[f"ple_ng_{i}"] = ple_ng.clone()
    ple_c = getattr(layer, "ple_conv_states", None)
    if isinstance(ple_c, (list, tuple)):
      for s, st in enumerate(ple_c):
        out[f"ple_c_{i}_{s}"] = st.clone()
    elif isinstance(ple_c, torch.Tensor):
      out[f"ple_c_{i}"] = ple_c.clone()
    idx_ring = getattr(layer, "indexer_ring_k", None)
    if isinstance(idx_ring, torch.Tensor):
      out[f"idx_ring_k_{i}"] = idx_ring.clone()
  return out


class SpecDecodeExportableTest(absltest.TestCase):

  def _run(
      self,
      model: Any,
      tokens: list[int],
      positions: list[int],
      cache: Any,
      **kwargs: Any,
  ) -> Any:
    tok = torch.tensor([tokens], dtype=torch.long)
    pos = torch.tensor(positions, dtype=torch.long)
    cache.set_cache_runtime_args({"cache_position": pos})
    mask = qwen4_exportable.create_qwen4_exp_attention_mask(
        len(tokens), _CACHE_LEN, pos
    )
    return model(
        input_ids=tok,
        position_ids=pos.unsqueeze(0),
        attention_mask=mask,
        past_key_values=cache,
        use_cache=True,
        **kwargs,
    )

  def test_verify_step_states_match_sequential_decode(self):
    torch.manual_seed(7)
    cfg = _tiny_config()
    static_model = modeling_qwen4_exp_static.Qwen4ExpStaticForCausalLM(
        cfg
    ).eval()
    for module in static_model.modules():
      # Exports fuse z/b/a (`fuse_gdn_zba`), enabling `odml.gated_delta_block`.
      if hasattr(module, "fuse_zba_projections") and hasattr(
          module, "in_proj_zba"
      ):
        if module.in_proj_zba is None:
          module.fuse_zba_projections()
    model = qwen4_exportable.Qwen4ExpStaticModelHFWrapper(static_model).eval()
    model.set_attn_implementation("lrt_transposed_attention")
    export_cfg = exportable_module_config.ExportableModuleConfig(
        model="dummy",
        cache_length=_CACHE_LEN,
        model_extension=qwen4_extension.Qwen4ExpExtension(),
    )

    with torch.no_grad():
      cache = qwen4_cache.Qwen4ExpLiteRTLMCache.create_from_config(
          cfg, export_cfg, cache_length=_CACHE_LEN, batch_size=1
      )
      out = self._run(model, [5, 6, 7, 9, 11], [0, 1, 2, 3, 4], cache)
      base_cache = out.past_key_values

      # Sequential decode reference.
      seq_cache = copy.deepcopy(base_cache)
      verify_tokens = [13, 17, 19, 23]
      seq_states = []
      seq_logits = []
      for t, tok in enumerate(verify_tokens):
        dec = self._run(model, [tok], [5 + t], seq_cache)
        seq_cache = dec.past_key_values
        seq_states.append(_rolling_state_names(seq_cache))
        seq_logits.append(dec.logits[:, 0, :])

      # One verify(W=4) pass with per-row state sink + MTP hidden side output.
      ver_cache = copy.deepcopy(base_cache)
      sink: dict[str, Any] = {}
      mtp_hidden: list[torch.Tensor] = []
      qwen4_exportable._set_step_state_sink(model, sink)  # pylint: disable=protected-access
      try:
        ver = self._run(
            model,
            verify_tokens,
            [5, 6, 7, 8],
            ver_cache,
            mtp_hidden_out=mtp_hidden,
        )
      finally:
        qwen4_exportable._set_step_state_sink(model, None)  # pylint: disable=protected-access

    for t in range(len(verify_tokens)):
      torch.testing.assert_close(
          ver.logits[:, t, :], seq_logits[t], atol=2e-4, rtol=2e-4
      )

    expected_keys = set(seq_states[0].keys())
    self.assertNotEmpty(expected_keys)
    self.assertIn("ple_ng_0", expected_keys)
    self.assertSetEqual(set(sink.keys()), expected_keys)
    final_states = _rolling_state_names(ver.past_key_values)
    for name in expected_keys:
      ref_last = seq_states[-1][name]
      torch.testing.assert_close(
          final_states[name], ref_last, atol=2e-4, rtol=2e-4, msg=name
      )
      rows = ref_last.shape[1]
      value = sink[name]
      for t in range(len(verify_tokens) - 1):
        if isinstance(value, list):
          self.assertLen(value, len(verify_tokens) - 1)
          step = value[t]
        else:
          self.assertEqual(value.shape[1], rows * (len(verify_tokens) - 1))
          step = value[:, t * rows : (t + 1) * rows]
        torch.testing.assert_close(
            step,
            seq_states[t][name].to(step.dtype),
            atol=2e-4,
            rtol=2e-4,
            msg=f"{name} step {t}",
        )

    self.assertLen(mtp_hidden, 1)
    self.assertEqual(
        tuple(mtp_hidden[0].shape),
        (1, len(verify_tokens), cfg.hc_count * cfg.hidden_size),
    )

  def test_qsa_indexer_ring_step_states_prevent_cross_block_corruption(self):
    torch.manual_seed(17)
    cfg = _tiny_config()
    # Set `block_topk = 2` (`8 // 4`) so block scoring activates after 2
    # complete blocks (8 tokens), letting a cross-block partial rollback at
    # pos 9..12 directly affect downstream top-k selection and logits.
    cfg.indexer_budget = 8
    static_model = modeling_qwen4_exp_static.Qwen4ExpStaticForCausalLM(
        cfg
    ).eval()
    for module in static_model.modules():
      if hasattr(module, "fuse_zba_projections") and hasattr(
          module, "in_proj_zba"
      ):
        if module.in_proj_zba is None:
          module.fuse_zba_projections()
    model = qwen4_exportable.Qwen4ExpStaticModelHFWrapper(static_model).eval()
    model.set_attn_implementation("lrt_transposed_attention")
    export_cfg = exportable_module_config.ExportableModuleConfig(
        model="dummy",
        cache_length=_CACHE_LEN,
        model_extension=qwen4_extension.Qwen4ExpExtension(),
        extra_kwargs={"use_qsa_composites": True},
    )

    with torch.no_grad():
      cache = qwen4_cache.Qwen4ExpLiteRTLMCache.create_from_config(
          cfg, export_cfg, cache_length=_CACHE_LEN, batch_size=1
      )
      # Prefill 9 tokens (positions 0..8): 2 complete blocks + slot 0 of blk 2.
      prefill_tokens = [5, 6, 7, 9, 11, 13, 15, 17, 19]
      base_cache = self._run(
          model, prefill_tokens, list(range(len(prefill_tokens))), cache
      ).past_key_values
      self.assertIsNotNone(base_cache.layers[1].indexer_ring_k)

      # Verify(W=4) at positions [9, 10, 11, 12] crosses block 2 -> block 3.
      verify_tokens = [21, 23, 25, 27]
      ver_cache = copy.deepcopy(base_cache)
      sink: dict[str, Any] = {}
      qwen4_exportable._set_step_state_sink(model, sink)  # pylint: disable=protected-access
      try:
        ver = self._run(model, verify_tokens, [9, 10, 11, 12], ver_cache)
      finally:
        qwen4_exportable._set_step_state_sink(model, None)  # pylint: disable=protected-access

      self.assertIn("idx_ring_k_1", sink)
      self.assertLen(sink["idx_ring_k_1"], len(verify_tokens) - 1)

      # Partial acceptance: keep only the first 2 rows (pos 9, 10 -> next pos 11
      # is partway through block 2, whose last slot was written by verify).
      kept = 2
      follow_tokens = [31, 33, 35, 37]
      follow_positions = [11, 12, 13, 14]

      # Sequential decode ground truth for [pos 9, 10] + follow_tokens.
      seq_cache = copy.deepcopy(base_cache)
      for t in range(kept):
        seq_out = self._run(model, [verify_tokens[t]], [9 + t], seq_cache)
        seq_cache = seq_out.past_key_values
        torch.testing.assert_close(
            sink["idx_ring_k_1"][t],
            seq_cache.layers[1].indexer_ring_k,
            atol=1e-5,
            rtol=1e-5,
            msg=f"idx_ring_k_1 step {t}",
        )
      seq_follow_logits = []
      for tok, pos in zip(follow_tokens, follow_positions):
        seq_out = self._run(model, [tok], [pos], seq_cache)
        seq_cache = seq_out.past_key_values
        seq_follow_logits.append(seq_out.logits[:, 0, :])

      # Roll back all rolling states *including* idx_ring_k_1 (leaving
      # indexer_block_k untouched) and continue sequential decode.
      restored_cache = copy.deepcopy(ver.past_key_values)
      num_steps = len(verify_tokens) - 1
      for name, val in sink.items():
        step_t = (
            val[kept - 1]
            if isinstance(val, list)
            else val[
                :,
                (kept - 1)
                * (val.shape[1] // num_steps) : kept
                * (val.shape[1] // num_steps),
            ]
        )
        if name.startswith("c_"):
          restored_cache.layers[int(name[2:])].conv_states = step_t.clone()
        elif name.startswith("r_"):
          restored_cache.layers[int(name[2:])].recurrent_states = step_t.clone()
        elif name.startswith("ple_ng_"):
          restored_cache.layers[int(name[7:])].ple_ngram_states = step_t.clone()
        elif name.startswith("ple_c_"):
          parts = name[6:].split("_")
          layer_idx = int(parts[0])
          if len(parts) == 2:
            stages = list(restored_cache.layers[layer_idx].ple_conv_states)
            stages[int(parts[1])] = step_t.clone()
            restored_cache.layers[layer_idx].ple_conv_states = stages
          else:
            restored_cache.layers[layer_idx].ple_conv_states = step_t.clone()
        elif name.startswith("idx_ring_k_"):
          restored_cache.layers[int(name[11:])].indexer_ring_k = step_t.clone()
        else:
          self.fail(f"Unhandled step state: {name}")

      # Also build a control cache that rolls back GDN/PLE but skips idx_ring_k.
      unrestored_ring_cache = copy.deepcopy(restored_cache)
      unrestored_ring_cache.layers[1].indexer_ring_k = (
          ver.past_key_values.layers[1].indexer_ring_k.clone()
      )

      for i, (tok, pos) in enumerate(zip(follow_tokens, follow_positions)):
        res_out = self._run(model, [tok], [pos], restored_cache)
        restored_cache = res_out.past_key_values
        torch.testing.assert_close(
            res_out.logits[:, 0, :],
            seq_follow_logits[i],
            atol=2e-4,
            rtol=2e-4,
            msg=f"restored logits at pos {pos}",
        )
        unres_out = self._run(model, [tok], [pos], unrestored_ring_cache)
        unrestored_ring_cache = unres_out.past_key_values

      # Restoring idx_ring_k_1 reproduces block 2's pooled key exactly.
      torch.testing.assert_close(
          restored_cache.layers[1].indexer_block_k[:, :3, :],
          seq_cache.layers[1].indexer_block_k[:, :3, :],
          atol=2e-4,
          rtol=2e-4,
      )
      # Confirm the bug actually triggers without idx_ring_k_1 rollback.
      block2_diff = (
          (
              unrestored_ring_cache.layers[1].indexer_block_k[:, 2, :]
              - seq_cache.layers[1].indexer_block_k[:, 2, :]
          )
          .abs()
          .max()
          .item()
      )
      self.assertGreater(block2_diff, 1e-2)

  def test_mtp_ring_prime_matches_steps_and_dense_reference(self):
    torch.manual_seed(11)
    cfg = _tiny_config()
    block = mtp35b_exportable.Qwen4MtpBlock(cfg).eval()
    for p in block.parameters():
      with torch.no_grad():
        p.normal_(0.0, 0.2)
    lm_head = torch.nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
    drafter = mtp35b_exportable.LiteRTExportableQwen4MtpDrafter(
        block, lm_head, emit_logits=True
    ).eval()
    ring = 8
    rows = 4
    d = cfg.hidden_size
    hc = cfg.hc_count
    emb = torch.randn(1, rows, d)
    hid = torch.randn(1, rows, hc * d)
    neg = -1e9

    def mask_for(query_rows: list[int]) -> torch.Tensor:
      m = torch.full((1, 1, len(query_rows), ring), neg)
      for qi, q in enumerate(query_rows):
        m[0, 0, qi, : q + 1] = 0.0
      return m

    zeros = mtp35b_exportable.sample_inputs(cfg, rows, ring)
    with torch.no_grad():
      prime = drafter(
          emb,
          hid,
          torch.arange(rows, dtype=torch.int32),
          torch.arange(rows, dtype=torch.int32),
          mask_for(list(range(rows))),
          zeros[mtp35b_exportable.MTP_KV_K],
          zeros[mtp35b_exportable.MTP_KV_V],
      )
      k = zeros[mtp35b_exportable.MTP_KV_K]
      v = zeros[mtp35b_exportable.MTP_KV_V]
      step_proj = []
      step_logits = []
      for t in range(rows):
        out = drafter(
            emb[:, t : t + 1],
            hid[:, t : t + 1],
            torch.tensor([t], dtype=torch.int32),
            torch.tensor([t], dtype=torch.int32),
            mask_for([t]),
            k,
            v,
        )
        k = out[mtp35b_exportable.MTP_KV_K]
        v = out[mtp35b_exportable.MTP_KV_V]
        step_proj.append(out["projected"])
        step_logits.append(out["logits"])
      # Dense no-cache causal reference over the same rows.
      causal = torch.full((1, 1, rows, rows), neg).triu(1)
      ref_mixed, ref_streams = block(
          emb,
          hid,
          torch.arange(rows, dtype=torch.int32).view(1, rows),
          None,
          causal,
      )
    torch.testing.assert_close(
        prime["projected"], torch.cat(step_proj, dim=1), atol=1e-4, rtol=1e-4
    )
    torch.testing.assert_close(
        prime["logits"], torch.cat(step_logits, dim=1), atol=1e-4, rtol=1e-4
    )
    torch.testing.assert_close(
        prime[mtp35b_exportable.MTP_KV_K], k, atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        prime["projected"], ref_streams, atol=1e-4, rtol=1e-4
    )
    torch.testing.assert_close(
        prime["logits"], lm_head(ref_mixed), atol=1e-4, rtol=1e-4
    )
    self.assertTrue(
        torch.equal(prime["draft_ids"], prime["logits"].argmax(-1).int())
    )
    # Padding rows (`cache_slot=-1`) must not write the ring.
    with torch.no_grad():
      pad = drafter(
          emb[:, :1],
          hid[:, :1],
          torch.tensor([0], dtype=torch.int32),
          torch.tensor([-1], dtype=torch.int32),
          mask_for([0]),
          k,
          v,
      )
    torch.testing.assert_close(pad[mtp35b_exportable.MTP_KV_K], k)

  def test_bundled_embedder_prefill_emit_mtp_hidden(self):
    torch.manual_seed(13)
    cfg = _tiny_config()
    static_model = modeling_qwen4_exp_static.Qwen4ExpStaticForCausalLM(
        cfg
    ).eval()

    with torch.no_grad():
      cfg_off = exportable_module_config.ExportableModuleConfig(
          model="dummy",
          cache_length=_CACHE_LEN,
          prefill_lengths=[4],
          model_extension=qwen4_extension.Qwen4ExpExtension(),
          extra_kwargs={"emit_mtp_hidden": False},
      )
      mod_off = qwen4_exportable.LiteRTExportableModuleForQwen4ExpPrefill(
          copy.deepcopy(static_model), cfg_off
      )
      sample_off, _ = mod_off.get_sample_inputs(cfg)["prefill_4"]
      out_off = mod_off(**sample_off)
      self.assertNotIn("mtp_hidden", out_off)

      cfg_on = exportable_module_config.ExportableModuleConfig(
          model="dummy",
          cache_length=_CACHE_LEN,
          prefill_lengths=[4],
          model_extension=qwen4_extension.Qwen4ExpExtension(),
          extra_kwargs={"emit_mtp_hidden": True},
      )
      mod_on = qwen4_exportable.LiteRTExportableModuleForQwen4ExpPrefill(
          copy.deepcopy(static_model), cfg_on
      )
      sample_on, _ = mod_on.get_sample_inputs(cfg)["prefill_4"]
      out_on = mod_on(**sample_on)
      self.assertIn("mtp_hidden", out_on)
      self.assertEqual(
          tuple(out_on["mtp_hidden"].shape),
          (1, 4, cfg.hc_count * cfg.hidden_size),
      )

  def test_verify_extra_widths_validation(self):
    cfg = _tiny_config()
    static_model = modeling_qwen4_exp_static.Qwen4ExpStaticForCausalLM(
        cfg
    ).eval()
    for bad_widths in (2, "2,3", [1]):
      export_cfg = exportable_module_config.ExportableModuleConfig(
          model="dummy",
          cache_length=_CACHE_LEN,
          assistant_model="dummy",
          mtp_verifier_step=4,
          model_extension=qwen4_extension.Qwen4ExpExtension(),
          extra_kwargs={"verify_extra_widths": bad_widths},
      )
      mod = qwen4_exportable.LiteRTExportableModuleForQwen4ExpGenerate(
          copy.deepcopy(static_model), export_cfg
      )
      with self.assertRaises(ValueError):
        mod.get_sample_inputs(cfg)

  def test_build_export_kwargs_rejects_incompatible_mtp_flags(self):
    base = dict(model_dir="/tmp/ckpt", output_dir="/tmp/out", recipe="")
    with self.assertRaisesRegex(app.UsageError, "--emit_verify_step_states"):
      qwen4_export_main.build_export_kwargs(
          dict(base, emit_verify_step_states=True)
      )
    with self.assertRaisesRegex(app.UsageError, "--verify_extra_widths"):
      qwen4_export_main.build_export_kwargs(
          dict(base, verify_extra_widths="2,3")
      )
    with self.assertRaisesRegex(app.UsageError, "--split_cache"):
      qwen4_export_main.build_export_kwargs(
          dict(base, split_cache=True, emit_mtp_hidden=True)
      )
    with self.assertRaisesRegex(app.UsageError, "--split_cache"):
      qwen4_export_main.build_export_kwargs(
          dict(
              base,
              split_cache=True,
              export_verifier=True,
              emit_verify_step_states=True,
          )
      )


if __name__ == "__main__":
  absltest.main()
