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
"""Unit tests for Gemma 4 global-layer INT8 KV cache calibration."""

from __future__ import annotations

import json
import math
import os
import threading
from typing import Any
from unittest import mock

from absl import flags
from absl import logging
from absl.testing import absltest
from absl.testing import parameterized
from litert_torch.generative.export_hf.core.quantization_layer import kv_cache_config
from litert_torch.generative.export_hf.model_ext.gemma4 import calibrate_kv_int8 as calib
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM
from transformers.models.gemma4 import configuration_gemma4
from transformers.models.gemma4 import modeling_gemma4


def _make_tiny_text_config(
    *,
    num_hidden_layers: int = 6,
    layer_types: list[str] | None = None,
    head_dim: int = 16,
    global_head_dim: int = 32,
    num_attention_heads: int = 4,
    num_key_value_heads: int = 2,
    num_global_key_value_heads: int = 1,
    attention_k_eq_v: bool = True,
    num_kv_shared_layers: int = 0,
    hidden_size_per_layer_input: int = 0,
    **overrides: Any,
) -> configuration_gemma4.Gemma4TextConfig:
  if layer_types is None:
    layer_types = [
        "full_attention" if i in (2, 5) else "sliding_attention"
        for i in range(num_hidden_layers)
    ]
  extra_kwargs: dict[str, Any] = {
      "global_head_dim": global_head_dim,
      "num_global_key_value_heads": num_global_key_value_heads,
      **overrides,
  }
  return configuration_gemma4.Gemma4TextConfig(
      vocab_size=64,
      vocab_size_per_layer_input=64,
      hidden_size=32,
      intermediate_size=64,
      hidden_size_per_layer_input=hidden_size_per_layer_input,
      num_hidden_layers=num_hidden_layers,
      num_kv_shared_layers=num_kv_shared_layers,
      num_attention_heads=num_attention_heads,
      num_key_value_heads=num_key_value_heads,
      attention_k_eq_v=attention_k_eq_v,
      head_dim=head_dim,
      sliding_window=16,
      layer_types=layer_types,
      final_logit_softcapping=30.0,
      attention_dropout=0.0,
      hidden_activation="gelu_pytorch_tanh",
      **extra_kwargs,
  )


def _make_tiny_model(
    seed: int = 0, **cfg_kwargs
) -> tuple[configuration_gemma4.Gemma4TextConfig, modeling_gemma4.Gemma4ForCausalLM]:
  torch.manual_seed(seed)
  cfg = _make_tiny_text_config(**cfg_kwargs)
  model = modeling_gemma4.Gemma4ForCausalLM(cfg).eval()
  # Give k_norm non-unit scales on global layers so K and V distributions
  # genuinely differ even under attention_k_eq_v=True.
  layer_types = cfg.layer_types
  assert layer_types is not None
  with torch.no_grad():
    for idx, layer in enumerate(model.model.layers):
      if layer_types[idx] == "full_attention":
        layer.self_attn.k_norm.weight.copy_(
            torch.linspace(0.5, 2.5, cfg.per_layer_config[idx].head_dim)
        )
  for param in model.parameters():
    param.requires_grad_(False)
  return cfg, model


# A Mixture-of-Experts block in every decoder layer, as in the Gemma 4 MoE
# checkpoints: a router picks 2 of 4 experts for each token.
_TINY_MOE_CONFIG: dict[str, Any] = {
    "enable_moe_block": True,
    "num_experts": 4,
    "top_k_experts": 2,
    "moe_intermediate_size": 16,
}


def _write_minimal_tokenizer(path: str, vocab_size: int = 64) -> None:
  # Keep [PAD] at 0 (matching Gemma4TextConfig.pad_token_id=0) and [UNK] at 1
  # so unknown words in built-in English prompts map to a non-zero embedding.
  vocab = {"[PAD]": 0, "[UNK]": 1, "[BOS]": 2}
  common_words = ("the", "of", "and", "a", "to", "in", "is", "for", "that")
  for i in range(3, vocab_size):
    vocab[f"tok{i}"] = i
  for offset, word in enumerate(common_words):
    idx = vocab_size - len(common_words) + offset
    if idx >= 3:
      del vocab[f"tok{idx}"]
      vocab[word] = idx
  tokenizer_json = {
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
          "unk_token": "[UNK]",
      },
  }
  with open(os.path.join(path, "tokenizer.json"), "w", encoding="utf-8") as f:
    json.dump(tokenizer_json, f)
  with open(
      os.path.join(path, "tokenizer_config.json"), "w", encoding="utf-8"
  ) as f:
    json.dump(
        {"tokenizer_class": "PreTrainedTokenizerFast", "bos_token": "[BOS]"}, f
    )


def _sample_text_for_vocab(start: int, length: int, vocab_size: int = 64) -> str:
  # Use tok3..tok54 which are always present in _write_minimal_tokenizer.
  usable = vocab_size - 12
  return " ".join(
      f"tok{3 + ((start + i * 7) % usable)}" for i in range(length)
  )


class CalibrateKvInt8Test(parameterized.TestCase):

  def test_json_output_readable_for_all_percentiles_and_stat_invariants(self):
    cfg, model = _make_tiny_model(seed=1)
    expected_global_layers = [2, 5]
    global_head_dim = cfg.per_layer_config[expected_global_layers[0]].head_dim
    local_head_dim = cfg.per_layer_config[0].head_dim
    self.assertEqual(global_head_dim, 32)
    self.assertNotEqual(global_head_dim, local_head_dim)
    self.assertTrue(cfg.attention_k_eq_v)

    ckpt_dir = self.create_tempdir("ckpt").full_path
    model.save_pretrained(ckpt_dir)
    _write_minimal_tokenizer(ckpt_dir, vocab_size=cfg.vocab_size)

    prompts_path = os.path.join(
        self.create_tempdir("prompts").full_path, "prompts.json"
    )
    with open(prompts_path, "w", encoding="utf-8") as f:
      json.dump(
          [
              _sample_text_for_vocab(0, 32),
              _sample_text_for_vocab(11, 40),
              _sample_text_for_vocab(29, 28),
          ],
          f,
      )

    out_json = os.path.join(
        self.create_tempdir("out").full_path, "kv_scales.json"
    )
    result = calib.calibrate_checkpoint(
        model_path=ckpt_dir,
        output_json=out_json,
        dtype="float32",
        device="cpu",
        prompts=prompts_path,
        max_tokens_per_prompt=64,
        position_offsets=(0, 16384, 32768, 49152, 63488),
    )

    self.assertEqual(result["global_layers"], expected_global_layers)
    self.assertEqual(
        sorted(int(k) for k in result["activation_stats"]),
        expected_global_layers,
    )

    # AC-E2: readable by kv_cache_config.load_kv_cache_scales for all 4
    # percentiles, holding exactly the global layers.
    for percentile in ("p99_99", "p99_9", "mse", "max"):
      scales = kv_cache_config.load_kv_cache_scales(
          out_json, percentile=percentile
      )
      self.assertEqual(sorted(scales.keys()), expected_global_layers)
      for layer_idx, (scale_k, scale_v) in scales.items():
        self.assertGreater(scale_k, 0.0, f"layer {layer_idx} {percentile}")
        self.assertGreater(scale_v, 0.0, f"layer {layer_idx} {percentile}")
        self.assertTrue(math.isfinite(scale_k))
        self.assertTrue(math.isfinite(scale_v))

    # AC-E2: p99_9 <= p99_99 <= max_abs and v.max_abs <= sqrt(D_g)*(1+1e-3).
    v_bound = math.sqrt(global_head_dim) * (1.0 + 1e-3)
    for layer_idx in expected_global_layers:
      layer_stats = result["activation_stats"][str(layer_idx)]
      for tensor_key in ("k_post", "v"):
        st = layer_stats[tensor_key]
        self.assertLessEqual(st["p99_9"], st["p99_99"])
        self.assertLessEqual(st["p99_99"], st["max_abs"])
        self.assertGreater(st["mse_opt"], 0.0)
        self.assertLessEqual(st["mse_opt"], st["max_abs"])
      self.assertLessEqual(layer_stats["v"]["max_abs"], v_bound)
      # Separate K and V distributions under attention_k_eq_v=True.
      self.assertNotAlmostEqual(
          layer_stats["k_post"]["max_abs"], layer_stats["v"]["max_abs"], places=2
      )

  def test_offset_rotated_k_matches_real_position_offset(self):
    _, model = _make_tiny_model(seed=2)
    seq = [3 + (i * 5) % 60 for i in range(24)]

    global_layers, collected_zero = calib.collect_global_kv_tensors(
        model, [seq], position_offset=0
    )
    rotary_emb = calib.get_text_model(model).rotary_emb

    # AC-E2: offset-rotated K equals K recorded with a real position offset
    # (allclose, 1e-4). Using offsets > seq_len and > sliding_window exercises
    # real shifts without float32 angle-ULP drift in HF's rotary_emb.
    for offset in (32, 128):
      _, collected_offset = calib.collect_global_kv_tensors(
          model, [seq], position_offset=offset
      )
      for layer_idx in global_layers:
        k_zero = collected_zero[layer_idx]["k_post"][0]
        k_rotated = calib.rotate_keys_by_offset(k_zero, rotary_emb, offset)
        k_real = collected_offset[layer_idx]["k_post"][0]
        self.assertTrue(
            torch.allclose(k_rotated, k_real, atol=1e-4, rtol=1e-4),
            f"layer {layer_idx} offset {offset}: max_diff="
            f"{(k_rotated - k_real).abs().max().item():.6e}",
        )

    # At 16k-64k offsets, verify proportional-RoPE unrotated dims stay exact,
    # vector L2 norms are preserved, and rotated K agrees with real-offset K
    # within float32 phase rounding.
    half_dim = 16  # global_head_dim=32 -> half=16; partial_rotary_factor=0.25 -> 4 pairs.
    nope_indices = list(range(4, half_dim)) + list(range(half_dim + 4, 32))
    for offset in (16384, 32768, 63488):
      _, collected_offset = calib.collect_global_kv_tensors(
          model, [seq], position_offset=offset
      )
      for layer_idx in global_layers:
        k_zero = collected_zero[layer_idx]["k_post"][0]
        k_rotated = calib.rotate_keys_by_offset(k_zero, rotary_emb, offset)
        k_real = collected_offset[layer_idx]["k_post"][0]
        torch.testing.assert_close(
            k_rotated[..., nope_indices],
            k_zero[..., nope_indices],
            rtol=0.0,
            atol=0.0,
        )
        torch.testing.assert_close(
            k_rotated.norm(dim=-1), k_zero.norm(dim=-1), rtol=1e-5, atol=1e-5
        )
        self.assertTrue(
            torch.allclose(k_rotated, k_real, atol=5e-2, rtol=5e-2),
            f"layer {layer_idx} offset {offset}: max_diff="
            f"{(k_rotated - k_real).abs().max().item():.6e}",
        )

  def test_position_shift_32768_preserves_float_logits_and_changes_k(self):
    _, model = _make_tiny_model(seed=3)
    global_layers = calib.get_global_kv_layer_indices(model.config)
    input_ids = torch.tensor(
        [[3 + (i * 11) % 60 for i in range(32)]], dtype=torch.long
    )
    seq_len = input_ids.shape[1]

    collected_0 = {idx: {"k_post": [], "v": []} for idx in global_layers}
    collected_32k = {idx: {"k_post": [], "v": []} for idx in global_layers}

    with torch.inference_mode():
      pos_0 = torch.arange(seq_len, dtype=torch.long).unsqueeze(0)
      pos_32k = pos_0 + 32768

      out_0 = model(
          input_ids=input_ids,
          position_ids=pos_0,
          cache=calib.Gemma4KvCalibrationCache(
              config=model.config,
              target_layers=global_layers,
              collected=collected_0,
          ),
          use_cache=True,
      )
      out_32k = model(
          input_ids=input_ids,
          position_ids=pos_32k,
          cache=calib.Gemma4KvCalibrationCache(
              config=model.config,
              target_layers=global_layers,
              collected=collected_32k,
          ),
          use_cache=True,
      )

    logits_0 = out_0.logits.float()
    logits_32k = out_32k.logits.float()
    self.assertTrue(
        torch.allclose(logits_0, logits_32k, atol=1e-3, rtol=1e-3),
        f"max logit diff: {(logits_0 - logits_32k).abs().max().item():.6e}",
    )

    for layer_idx in global_layers:
      k_0 = collected_0[layer_idx]["k_post"][0]
      k_32k = collected_32k[layer_idx]["k_post"][0]
      max_k_diff = float((k_0 - k_32k).abs().max().item())
      self.assertFalse(
          torch.allclose(k_0, k_32k, atol=1e-3, rtol=1e-3),
          f"layer {layer_idx} K unexpectedly unchanged under 32768 shift"
          f" (max_diff={max_k_diff:.6e})",
      )
      self.assertGreater(max_k_diff, 1e-2)

  def test_fake_quant_eval_identity_accuracy_and_monotonic_coarsening(self):
    _, model = _make_tiny_model(seed=4)
    cal_seqs = [
        [3 + (i * 3 + s * 7) % 60 for i in range(40)] for s in range(4)
    ]
    global_layers, collected = calib.collect_global_kv_tensors(model, cal_seqs)
    activation_stats = calib.compute_global_kv_stats(
        collected,
        global_layers,
        calib.get_text_model(model).rotary_emb,
        position_offsets=(0, 16384, 32768, 49152, 63488),
    )
    max_scales = calib.scales_from_activation_stats(activation_stats, "max")
    scales_4x = {
        idx: (sk * 4.0, sv * 4.0) for idx, (sk, sv) in max_scales.items()
    }
    scales_16x = {
        idx: (sk * 16.0, sv * 16.0) for idx, (sk, sv) in max_scales.items()
    }

    eval_chunks = [
        calib.EvalChunk(
            name="held_out_0",
            token_ids=tuple(3 + (i * 13 + 5) % 60 for i in range(48)),
            position_offset=0,
        ),
        calib.EvalChunk(
            name="held_out_1",
            token_ids=tuple(3 + (i * 17 + 9) % 60 for i in range(48)),
            position_offset=0,
        ),
        calib.EvalChunk(
            name="held_out_shifted",
            token_ids=tuple(3 + (i * 19 + 2) % 60 for i in range(48)),
            position_offset=32768,
        ),
    ]

    results = calib.evaluate_fake_quant(
        model,
        eval_chunks,
        candidate_scales={
            "off": None,
            "max": max_scales,
            "max_4x": scales_4x,
            "max_16x": scales_16x,
        },
        global_layers=global_layers,
    )

    # AC-E2: quantization switched off reports KL == 0 and top-1 == 100%
    # exactly across overall, unshifted, and shifted splits.
    for split in ("overall", "unshifted", "shifted"):
      off = results["off"][split]
      self.assertGreater(off.num_tokens, 0)
      self.assertEqual(off.mean_kl, 0.0)
      self.assertEqual(off.top1_agreement, 1.0)
      self.assertEqual(off.quant_nll, off.float_nll)
      self.assertEqual(off.nll_rel_increase, 0.0)

    # AC-E2: with max_abs scales KL < 1e-2, and KL strictly rises at 4x and 16x.
    for split in ("overall", "unshifted", "shifted"):
      kl_max = results["max"][split].mean_kl
      kl_4x = results["max_4x"][split].mean_kl
      kl_16x = results["max_16x"][split].mean_kl
      self.assertLess(
          kl_max, 1e-2, f"{split} max_abs KL={kl_max:.6e} >= 1e-2"
      )
      self.assertGreater(
          kl_4x,
          kl_max,
          f"{split} KL did not rise from 1x ({kl_max:.6e}) to 4x ({kl_4x:.6e})",
      )
      self.assertGreater(
          kl_16x,
          kl_4x,
          f"{split} KL did not rise from 4x ({kl_4x:.6e}) to 16x"
          f" ({kl_16x:.6e})",
      )

  def test_end_to_end_multimodal_checkpoint_with_builtin_prompts_and_eval(self):
    torch.manual_seed(5)
    text_cfg = _make_tiny_text_config()
    vision_cfg = configuration_gemma4.Gemma4VisionConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        patch_size=4,
        pooling_kernel_size=1,
    )
    mm_cfg = configuration_gemma4.Gemma4Config(
        text_config=text_cfg,
        vision_config=vision_cfg,
        audio_config=None,
    )
    model = modeling_gemma4.Gemma4ForConditionalGeneration(mm_cfg).eval()

    ckpt_dir = self.create_tempdir("mm_ckpt").full_path
    model.save_pretrained(ckpt_dir)
    _write_minimal_tokenizer(ckpt_dir, vocab_size=text_cfg.vocab_size)

    eval_txt = os.path.join(
        self.create_tempdir("eval_txt").full_path, "held_out.txt"
    )
    with open(eval_txt, "w", encoding="utf-8") as f:
      f.write(_sample_text_for_vocab(100, 128))

    out_json = os.path.join(
        self.create_tempdir("mm_out").full_path, "mm_kv.json"
    )
    result = calib.calibrate_checkpoint(
        model_path=ckpt_dir,
        output_json=out_json,
        dtype="float32",
        device="cpu",
        prompts="builtin",
        prompts_mode="fast",
        max_tokens_per_prompt=32,
        position_offsets="0,32768",
        run_eval=True,
        eval_prompts=eval_txt,
        eval_stats="mse,p99_99,max",
        eval_shift_offset=32768,
        eval_shifted_fraction=0.25,
        min_eval_positions=0,
        min_shifted_positions=0,
    )

    self.assertEqual(result["global_layers"], [2, 5])
    self.assertEqual(result["dtype_mode"], "float32")
    self.assertIn("run_health", result)
    self.assertGreater(result["run_health"]["overall_tok_per_s"], 0.0)
    self.assertGreaterEqual(result["run_health"]["vm_hwm_gib"], 0.0)
    self.assertEqual(result["prompts_source"], "builtin:fast")
    for layer_idx in (2, 5):
      st = result["activation_stats"][str(layer_idx)]
      self.assertGreater(st["k_post"]["max_abs"], 0.1)
      self.assertGreater(st["v"]["max_abs"], 0.1)
    self.assertIn("eval", result)
    self.assertEqual(
        sorted(result["eval"]["stats"].keys()), ["max", "mse", "p99_99"]
    )
    for stat_name in ("mse", "p99_99", "max"):
      stat_eval = result["eval"]["stats"][stat_name]
      self.assertGreater(stat_eval["overall"]["num_tokens"], 0)
      self.assertGreater(stat_eval["unshifted"]["num_tokens"], 0)
      self.assertGreater(stat_eval["shifted"]["num_tokens"], 0)
    self.assertLess(result["eval"]["stats"]["max"]["overall"]["mean_kl"], 1e-2)

    # Verify JSON written with eval section still loads via kv_cache_config.
    for percentile in ("p99_99", "p99_9", "mse", "max"):
      scales = kv_cache_config.load_kv_cache_scales(
          out_json, percentile=percentile
      )
      self.assertEqual(sorted(scales.keys()), [2, 5])

  def test_select_best_stat_lowest_kl_and_mse_tiebreak(self):
    def _m(kl: float, top1: float = 0.99, nll_rel: float = 0.001):
      return {
          "overall": calib.EvalMetrics(
              num_tokens=100,
              mean_kl=kl,
              top1_agreement=top1,
              float_nll=2.0,
              quant_nll=2.0 * (1.0 + nll_rel),
              nll_rel_increase=nll_rel,
          )
      }

    # Lowest KL among passing stats wins; failing stat with lower KL excluded.
    self.assertEqual(
        calib.select_best_stat({
            "max": _m(kl=0.004),
            "p99_99": _m(kl=0.002),
            "mse": _m(kl=0.001, top1=0.90),  # Fails top-1 gate.
        }),
        "p99_99",
    )

    # Tie goes to 'mse'.
    self.assertEqual(
        calib.select_best_stat({
            "max": _m(kl=0.002),
            "mse": _m(kl=0.002),
            "p99_99": _m(kl=0.005),
        }),
        "mse",
    )

    # None passing returns None.
    self.assertIsNone(
        calib.select_best_stat({
            "max": _m(kl=0.02),
            "mse": _m(kl=0.005, nll_rel=0.01),
        })
    )

  def test_logits_to_keep_records_identical_kv(self):
    _, model = _make_tiny_model(seed=6)
    seq = [3 + (i * 5) % 60 for i in range(20)]
    layers_a, col_a = calib.collect_global_kv_tensors(
        model, [seq], logits_to_keep=0
    )
    layers_b, col_b = calib.collect_global_kv_tensors(
        model, [seq], logits_to_keep=1
    )
    self.assertEqual(layers_a, layers_b)
    for idx in layers_a:
      torch.testing.assert_close(
          col_a[idx]["k_post"][0], col_b[idx]["k_post"][0], rtol=0, atol=0
      )
      torch.testing.assert_close(
          col_a[idx]["v"][0], col_b[idx]["v"][0], rtol=0, atol=0
      )

  def test_cli_flags_parse_section4_invocation(self):
    fv = flags.FlagValues()
    holders = calib._define_cli_flags(flag_values=fv)  # pylint: disable=protected-access
    fv([
        "calibrate_kv_int8",
        "--model=/tmp/ckpt",
        "--output_json=/tmp/out.json",
        "--dtype=float32",
        "--num_threads=96",
        "--prompts=builtin",
        "--max_tokens_per_prompt=2048",
        "--position_offsets=0,16384,32768,49152,63488",
        "--eval",
        "--eval_prompts=/tmp/held_out.txt",
        "--eval_stats=mse,p99_99,max",
    ])
    self.assertEqual(holders["model"].value, "/tmp/ckpt")
    self.assertEqual(holders["output_json"].value, "/tmp/out.json")
    self.assertEqual(holders["dtype"].value, "float32")
    self.assertEqual(holders["num_threads"].value, 96)
    self.assertEqual(holders["prompts"].value, "builtin")
    self.assertEqual(holders["max_tokens_per_prompt"].value, 2048)
    self.assertEqual(
        calib.parse_position_offsets(holders["position_offsets"].value),
        (0, 16384, 32768, 49152, 63488),
    )
    self.assertTrue(holders["eval"].value)
    self.assertEqual(holders["eval_prompts"].value, "/tmp/held_out.txt")
    self.assertEqual(
        calib.parse_eval_stats(holders["eval_stats"].value),
        ("mse", "p99_99", "max"),
    )

  @parameterized.named_parameters(
      ("negative_offset", "-1,0"),
      ("bad_eval_stat", None),
  )
  def test_input_validation(self, bad_offsets):
    if bad_offsets is not None:
      with self.assertRaises(ValueError):
        calib.parse_position_offsets(bad_offsets)
    else:
      with self.assertRaises(ValueError):
        calib.parse_eval_stats("mse,not_a_stat")

  @parameterized.named_parameters(
      ("causal_lm", False, False),
      ("conditional_generation", True, False),
      ("causal_lm_moe", False, True),
      ("conditional_generation_moe", True, True),
  )
  def test_bf16_fast_path_matches_fp32_unpatched(
      self, multimodal: bool, moe: bool
  ):
    torch.manual_seed((11 if multimodal else 10) + (100 if moe else 0))
    text_cfg = _make_tiny_text_config(**(_TINY_MOE_CONFIG if moe else {}))
    if multimodal:
      vision_cfg = configuration_gemma4.Gemma4VisionConfig(
          hidden_size=16,
          intermediate_size=32,
          num_hidden_layers=1,
          num_attention_heads=2,
          num_key_value_heads=2,
          head_dim=8,
          patch_size=4,
          pooling_kernel_size=1,
      )
      mm_cfg = configuration_gemma4.Gemma4Config(
          text_config=text_cfg,
          vision_config=vision_cfg,
          audio_config=None,
      )
      base_model: Any = modeling_gemma4.Gemma4ForConditionalGeneration(
          mm_cfg
      ).eval()
    else:
      base_model = modeling_gemma4.Gemma4ForCausalLM(text_cfg).eval()

    text_model = calib.get_text_model(base_model)
    layer_types = text_cfg.layer_types
    assert layer_types is not None
    with torch.no_grad():
      for idx, layer in enumerate(text_model.layers):
        layer.layer_scalar.fill_(0.75 + 0.1 * idx)
        if layer_types[idx] == "full_attention":
          layer.self_attn.k_norm.weight.copy_(
              torch.linspace(0.5, 2.5, text_cfg.per_layer_config[idx].head_dim)
          )

    ckpt_dir = self.create_tempdir(
        f"bf16_ckpt_{'mm' if multimodal else 'lm'}{'_moe' if moe else ''}"
    ).full_path
    base_model.bfloat16().save_pretrained(ckpt_dir)

    fp32_model = AutoModelForCausalLM.from_pretrained(
        ckpt_dir,
        dtype=torch.float32,
        attn_implementation="sdpa",
        trust_remote_code=False,
    ).eval()
    bf16_model = AutoModelForCausalLM.from_pretrained(
        ckpt_dir,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        trust_remote_code=False,
    ).eval()

    # Confirm the fast-path weights actually live in BF16.
    self.assertEqual(
        calib.get_text_model(bf16_model).embed_tokens.weight.dtype,
        torch.bfloat16,
    )
    self.assertEqual(
        calib.get_text_model(bf16_model).layers[0].mlp.gate_proj.weight.dtype,
        torch.bfloat16,
    )

    input_ids = torch.tensor(
        [[3 + (i * 7) % 50 for i in range(36)]], dtype=torch.long
    )
    global_layers = calib.get_global_kv_layer_indices(bf16_model.config)

    # The expert projections of a MoE block are 3D parameters, not `nn.Linear`
    # layers. Record what the experts of every layer return, to compare them
    # like the logits.
    experts_out: dict[str, dict[int, torch.Tensor]] = {"ref": {}, "fast": {}}
    experts_before: dict[str, str | None] = {}
    if moe:
      for name, any_model in (("ref", fp32_model), ("fast", bf16_model)):
        for idx, layer in enumerate(calib.get_text_model(any_model).layers):
          layer.experts.register_forward_hook(
              lambda _module, _args, out, name=name, idx=idx: experts_out[
                  name
              ].__setitem__(idx, out.detach().clone())
          )
      self.assertEqual(
          calib.get_text_model(bf16_model).layers[0].experts.gate_up_proj.dtype,
          torch.bfloat16,
      )
      experts_before = bf16_model.get_experts_implementation()

    for offset in (0, 63488):
      position_ids = (
          torch.arange(input_ids.shape[1], dtype=torch.long) + offset
      ).unsqueeze(0)
      col_ref = {idx: {"k_post": [], "v": []} for idx in global_layers}
      col_fast = {idx: {"k_post": [], "v": []} for idx in global_layers}

      with torch.inference_mode():
        out_ref = fp32_model(
            input_ids=input_ids,
            position_ids=position_ids,
            cache=calib.Gemma4KvCalibrationCache(
                config=fp32_model.config,
                target_layers=global_layers,
                collected=col_ref,
            ),
            use_cache=True,
        )
        with calib.fast_bf16_cpu_fp32_compute(bf16_model, num_threads=4):
          out_fast = bf16_model(
              input_ids=input_ids,
              position_ids=position_ids,
              cache=calib.Gemma4KvCalibrationCache(
                  config=bf16_model.config,
                  target_layers=global_layers,
                  collected=col_fast,
              ),
              use_cache=True,
          )

      logits_ref = out_ref.logits
      logits_fast = out_fast.logits
      max_logit = float(logits_ref.abs().max().item())
      max_diff = float((logits_fast - logits_ref).abs().max().item())
      logging.info(
          "BF16 fast path vs FP32 (moe=%s, multimodal=%s, offset=%d):"
          " max|logit|=%.6e max|dlogit|=%.6e ratio=%.3e",
          moe,
          multimodal,
          offset,
          max_logit,
          max_diff,
          max_diff / max_logit,
      )
      for idx, ref_out in sorted(experts_out["ref"].items()):
        ref_max = float(ref_out.abs().max().item())
        fast_diff = float(
            (experts_out["fast"][idx].float() - ref_out).abs().max().item()
        )
        logging.info(
            "BF16 fast path vs FP32 (moe=%s, multimodal=%s, offset=%d):"
            " layer %d max|experts|=%.6e max|dexperts|=%.6e ratio=%.3e",
            moe,
            multimodal,
            offset,
            idx,
            ref_max,
            fast_diff,
            fast_diff / ref_max,
        )
      self.assertEqual(logits_fast.dtype, torch.float32)
      self.assertTrue(
          torch.equal(logits_fast.argmax(dim=-1), logits_ref.argmax(dim=-1)),
          f"offset={offset}: top-1 mismatch between BF16 fast path and FP32",
      )
      self.assertGreater(max_logit, 0.0)
      self.assertLessEqual(
          max_diff,
          1e-4 * max_logit,
          f"offset={offset}: max|dlogit|={max_diff:.6e} >"
          f" 1e-4 * max|logit| ({1e-4 * max_logit:.6e})",
      )

      for idx in global_layers:
        for key in ("k_post", "v"):
          t_ref = col_ref[idx][key][0]
          t_fast = col_fast[idx][key][0]
          self.assertEqual(t_fast.dtype, torch.float32)
          t_max = max(float(t_ref.abs().max().item()), 1e-6)
          self.assertLessEqual(
              float((t_fast - t_ref).abs().max().item()),
              1e-4 * t_max,
          )

      # The experts of every layer compute in FP32 too: BF16 arithmetic keeps 8
      # bits of mantissa and cannot come this close.
      if moe:
        self.assertLen(experts_out["ref"], text_cfg.num_hidden_layers)
        self.assertLen(experts_out["fast"], text_cfg.num_hidden_layers)
      for idx, ref_out in sorted(experts_out["ref"].items()):
        fast_out = experts_out["fast"][idx]
        self.assertEqual(fast_out.dtype, torch.float32)
        ref_max = float(ref_out.abs().max().item())
        self.assertGreater(ref_max, 0.0)
        fast_diff = float((fast_out - ref_out).abs().max().item())
        self.assertLessEqual(
            fast_diff,
            1e-4 * ref_max,
            f"offset={offset} layer {idx}: max|dexperts|={fast_diff:.6e} >"
            f" 1e-4 * max|experts| ({1e-4 * ref_max:.6e})",
        )
      experts_out["ref"].clear()
      experts_out["fast"].clear()

    # Leaving the context puts back the expert implementation of the model.
    if moe:
      self.assertEqual(bf16_model.get_experts_implementation(), experts_before)

  def test_calibrate_checkpoint_bf16_cpu_matches_float32_on_moe(self):
    cfg, model = _make_tiny_model(seed=31, **_TINY_MOE_CONFIG)
    with torch.no_grad():
      for idx, layer in enumerate(model.model.layers):
        layer.layer_scalar.fill_(0.75 + 0.1 * idx)
    ckpt_dir = self.create_tempdir("moe_ckpt").full_path
    model.bfloat16().save_pretrained(ckpt_dir)
    _write_minimal_tokenizer(ckpt_dir, vocab_size=cfg.vocab_size)
    prompts_path = os.path.join(
        self.create_tempdir("moe_prompts").full_path, "prompts.json"
    )
    with open(prompts_path, "w", encoding="utf-8") as f:
      json.dump(
          [_sample_text_for_vocab(0, 48), _sample_text_for_vocab(11, 48)], f
      )
    out_dir = self.create_tempdir("moe_out").full_path

    # The default CPU run loads BF16 weights and reports FP32 compute. On a MoE
    # checkpoint it must then collect the statistics of a FP32 run of the same
    # weights, with and without `--equalize`.
    results: dict[tuple[str, bool], dict[str, Any]] = {}
    for dtype in ("float32", "bfloat16"):
      for equalize in (False, True):
        results[dtype, equalize] = calib.calibrate_checkpoint(
            model_path=ckpt_dir,
            output_json=os.path.join(out_dir, f"{dtype}_{equalize}.json"),
            dtype=dtype,
            device="cpu",
            num_threads=2,
            prompts=prompts_path,
            max_calibration_tokens=96,
            max_tokens_per_prompt=48,
            equalize=equalize,
            position_offsets=(0, 32768),
        )
        self.assertEqual(results[dtype, equalize]["num_calibration_tokens"], 96)
    for equalize in (False, True):
      self.assertEqual(results["float32", equalize]["dtype_mode"], "float32")
      self.assertEqual(
          results["bfloat16", equalize]["dtype_mode"],
          "bfloat16_weights_fp32_compute",
      )

    # Each value of the BF16 run is within 1e-4 of the float32 run, relative.
    # The statistics are rounded to 4 decimals, which can move one by 1e-4.
    # `mse_opt` is left out: it is picked from a grid of candidates, so it is
    # no continuous function of the activations.
    compared: list[tuple[str, float, float, float]] = []
    ref_stats = results["float32", False]["activation_stats"]
    fast_stats = results["bfloat16", False]["activation_stats"]
    self.assertEqual(sorted(ref_stats), ["2", "5"])
    self.assertEqual(sorted(fast_stats), ["2", "5"])
    for layer_key in sorted(ref_stats):
      for kind in ("k_post", "v"):
        for stat in ("max_abs", "p99_99", "p99_9"):
          compared.append((
              f"activation_stats[{layer_key}].{kind}.{stat}",
              float(ref_stats[layer_key][kind][stat]),
              float(fast_stats[layer_key][kind][stat]),
              1.01e-4,
          ))
    ref_gains = results["float32", True]["channel_scales"]
    fast_gains = results["bfloat16", True]["channel_scales"]
    self.assertEqual(sorted(ref_gains), ["2", "5"])
    self.assertEqual(sorted(fast_gains), ["2", "5"])
    for layer_key in sorted(ref_gains):
      for kind in ("k", "v"):
        self.assertLen(
            fast_gains[layer_key][kind], len(ref_gains[layer_key][kind])
        )
        for channel, (ref_gain, fast_gain) in enumerate(
            zip(ref_gains[layer_key][kind], fast_gains[layer_key][kind])
        ):
          compared.append((
              f"channel_scales[{layer_key}].{kind}[{channel}]",
              float(ref_gain),
              float(fast_gain),
              0.0,
          ))

    for name, ref_val, _, _ in compared:
      self.assertGreater(abs(ref_val), 0.0, name)
    rel_diffs = {
        name: abs(fast_val - ref_val) / abs(ref_val)
        for name, ref_val, fast_val, _ in compared
    }
    out_of_tolerance = [
        f"{name}: bfloat16 run {fast_val!r} vs float32 run {ref_val!r}"
        f" (relative difference {rel_diffs[name]:.3e})"
        for name, ref_val, fast_val, abs_tol in compared
        if abs(fast_val - ref_val) > 1e-4 * abs(ref_val) + abs_tol
    ]
    worst = max(rel_diffs, key=lambda name: rel_diffs[name])
    logging.info(
        "BF16 CPU calibration vs float32 on MoE: %d values, max relative"
        " difference %.3e at %s, %d out of tolerance",
        len(compared),
        rel_diffs[worst],
        worst,
        len(out_of_tolerance),
    )
    self.assertEmpty(out_of_tolerance)

  def test_fast_bf16_refuses_moe_experts_that_do_not_become_eager(self):
    _, model = _make_tiny_model(seed=32, **_TINY_MOE_CONFIG)
    model = model.bfloat16()
    text_model = calib.get_text_model(model)
    orig_linear = torch.nn.functional.linear
    before = model.get_experts_implementation()
    self.assertNotEqual(before[""], "eager")

    # An expert implementation other than the eager one would compute in BF16
    # under a context that reports FP32. The context refuses the model then,
    # and leaves nothing patched.
    with mock.patch.object(
        type(text_model), "set_experts_implementation", autospec=True
    ):
      with self.assertRaisesRegex(
          ValueError,
          r"eager MoE expert implementation \(got \['auto'\]\).*"
          r"Use --dtype=float32",
      ):
        with calib.fast_bf16_cpu_fp32_compute(model, num_threads=2):
          self.fail("The context must not be entered.")
    self.assertIs(torch.nn.functional.linear, orig_linear)
    self.assertEqual(model.get_experts_implementation(), before)

    # The next context selects the eager experts and puts `auto` back, also
    # for a model that is attached twice.
    with calib.fast_bf16_cpu_fp32_compute(model, num_threads=2) as ctx:
      self.assertEqual(model.get_experts_implementation()[""], "eager")
      ctx.attach_model(model)
      self.assertEqual(model.get_experts_implementation()[""], "eager")
    self.assertEqual(model.get_experts_implementation(), before)

  def test_fast_bf16_exit_restores_patches_when_experts_cannot_be_put_back(
      self,
  ):
    _, model = _make_tiny_model(seed=33, **_TINY_MOE_CONFIG)
    model = model.bfloat16()
    embed_tokens = calib.get_text_model(model).embed_tokens
    orig_linear = torch.nn.functional.linear
    orig_sdpa = torch.nn.functional.scaled_dot_product_attention
    orig_threads = torch.get_num_threads()
    orig_hooks = len(embed_tokens._forward_hooks)  # pylint: disable=protected-access
    before = model.get_experts_implementation()

    # Putting the expert implementation back calls into Transformers and can
    # fail. The exit still restores the patched functions, the hooks and the
    # thread count, shuts the pool down, and reports the failure.
    pools: list[Any] = []
    with mock.patch.object(
        calib._EagerMoeExperts,  # pylint: disable=protected-access
        "remove",
        autospec=True,
        side_effect=RuntimeError("cannot put the experts back"),
    ):
      with self.assertRaisesRegex(RuntimeError, "cannot put the experts back"):
        with calib.fast_bf16_cpu_fp32_compute(model, num_threads=4) as ctx:
          pools.append(ctx.pool)
          self.assertIsNot(torch.nn.functional.linear, orig_linear)
          self.assertEqual(
              len(embed_tokens._forward_hooks),  # pylint: disable=protected-access
              orig_hooks + 1,
          )
    self.assertIs(torch.nn.functional.linear, orig_linear)
    self.assertIs(torch.nn.functional.scaled_dot_product_attention, orig_sdpa)
    self.assertEqual(torch.get_num_threads(), orig_threads)
    self.assertEqual(
        len(embed_tokens._forward_hooks),  # pylint: disable=protected-access
        orig_hooks,
    )
    with self.assertRaisesRegex(RuntimeError, "after shutdown"):
      pools[0].submit(int)

    # The lock is free, and the next context enters and leaves as usual.
    model.set_experts_implementation(before)
    with calib.fast_bf16_cpu_fp32_compute(model, num_threads=4):
      self.assertIsNot(torch.nn.functional.linear, orig_linear)
      self.assertEqual(model.get_experts_implementation()[""], "eager")
    self.assertIs(torch.nn.functional.linear, orig_linear)
    self.assertEqual(model.get_experts_implementation(), before)

  def test_fast_linear_chunked_pool_matches_fp32(self):
    torch.manual_seed(12)
    x = torch.randn(2, 16, 512, dtype=torch.float32)
    # out_features=1536 triggers both the >= 512 / >= 1<<21 pool path and
    # multi-chunk splitting past _LINEAR_MAX_CHUNK_ROWS (1024).
    w_bf16 = torch.randn(1536, 512, dtype=torch.bfloat16)
    b_bf16 = torch.randn(1536, dtype=torch.bfloat16)

    ref_no_bias = F.linear(x, w_bf16.float(), None)
    ref_bias = F.linear(x, w_bf16.float(), b_bf16.float())

    with calib.fast_bf16_cpu_fp32_compute(num_threads=4):
      fast_no_bias = F.linear(x, w_bf16, None)
      fast_bias = F.linear(x, w_bf16, b_bf16)

    # Also verify worker threads propagate inference_mode when weights have
    # requires_grad=True.
    w_req_grad = w_bf16.detach().clone().requires_grad_(True)
    with torch.inference_mode():
      with calib.fast_bf16_cpu_fp32_compute(num_threads=4):
        fast_infer = F.linear(x, w_req_grad, None)
    torch.testing.assert_close(fast_infer, ref_no_bias, atol=1e-4, rtol=1e-4)

    self.assertEqual(fast_no_bias.dtype, torch.float32)
    self.assertEqual(fast_bias.dtype, torch.float32)
    torch.testing.assert_close(fast_no_bias, ref_no_bias, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(fast_bias, ref_bias, atol=1e-4, rtol=1e-4)

  @parameterized.named_parameters(
      ("gqa_bool_broadcast_mask", 1, 8, 2, 16, 20, 32, "bool_broadcast", False),
      ("gqa_bool_per_head_mask", 2, 8, 2, 12, 16, 32, "bool_per_head", False),
      ("gqa_bool_3d_per_head_mask", 1, 4, 1, 10, 14, 16, "bool_3d", False),
      ("gqa_float_broadcast_mask", 1, 8, 2, 16, 20, 32, "float_broadcast", False),
      ("gqa_float_per_head_mask", 2, 8, 2, 12, 16, 32, "float_per_head", False),
      ("gqa_causal_no_mask", 1, 8, 2, 16, 16, 32, "none", True),
      ("mha_2d_bool_mask", 2, 4, 4, 10, 10, 24, "bool_2d", False),
  )
  def test_pooled_sdpa_matches_original(
      self,
      batch: int,
      h_q: int,
      h_kv: int,
      l_q: int,
      l_kv: int,
      head_dim: int,
      mask_kind: str,
      is_causal: bool,
  ):
    torch.manual_seed(20 + h_q + l_q)
    q = torch.randn(batch, h_q, l_q, head_dim, dtype=torch.float32)
    k = torch.randn(batch, h_kv, l_kv, head_dim, dtype=torch.float32)
    v = torch.randn(batch, h_kv, l_kv, head_dim, dtype=torch.float32)

    attn_mask: torch.Tensor | None = None
    if mask_kind == "bool_broadcast":
      mask = torch.rand(batch, 1, l_q, l_kv) > 0.3
      mask[..., 0] = True
      attn_mask = mask
    elif mask_kind == "bool_per_head":
      mask = torch.rand(batch, h_q, l_q, l_kv) > 0.3
      mask[..., 0] = True
      attn_mask = mask
    elif mask_kind == "bool_3d":
      mask = torch.rand(h_q, l_q, l_kv) > 0.3
      mask[..., 0] = True
      attn_mask = mask
    elif mask_kind == "bool_2d":
      attn_mask = torch.tril(torch.ones(l_q, l_kv, dtype=torch.bool))
    elif mask_kind == "float_broadcast":
      allow = torch.rand(batch, 1, l_q, l_kv) > 0.3
      allow[..., 0] = True
      attn_mask = torch.where(allow, 0.0, -1e9).to(torch.float32)
    elif mask_kind == "float_per_head":
      allow = torch.rand(batch, h_q, l_q, l_kv) > 0.3
      allow[..., 0] = True
      attn_mask = torch.where(allow, 0.0, -1e9).to(torch.float32)

    enable_gqa = h_q != h_kv
    orig_sdpa = F.scaled_dot_product_attention
    ref = orig_sdpa(
        q,
        k,
        v,
        attn_mask=attn_mask,
        dropout_p=0.0,
        is_causal=is_causal,
        scale=1.0,
        enable_gqa=enable_gqa,
    )

    with calib.fast_bf16_cpu_fp32_compute(num_threads=4):
      got = F.scaled_dot_product_attention(
          q,
          k,
          v,
          attn_mask=attn_mask,
          dropout_p=0.0,
          is_causal=is_causal,
          scale=1.0,
          enable_gqa=enable_gqa,
      )

    self.assertEqual(got.dtype, torch.float32)
    torch.testing.assert_close(got, ref, atol=1e-6, rtol=0.0)

  def test_fast_bf16_context_restores_patches_and_threads(self):
    _, model = _make_tiny_model(seed=13)
    embed_tokens = calib.get_text_model(model).embed_tokens

    orig_linear = torch.nn.functional.linear
    orig_sdpa = torch.nn.functional.scaled_dot_product_attention
    orig_threads = torch.get_num_threads()
    orig_hooks = len(embed_tokens._forward_hooks)  # pylint: disable=protected-access

    # Real unmocked normal exit and exception exit restore patches, hooks,
    # and thread count.
    with calib.fast_bf16_cpu_fp32_compute(model, num_threads=4):
      self.assertIsNot(torch.nn.functional.linear, orig_linear)
      self.assertIsNot(
          torch.nn.functional.scaled_dot_product_attention, orig_sdpa
      )
      self.assertEqual(
          len(embed_tokens._forward_hooks),  # pylint: disable=protected-access
          orig_hooks + 1,
      )

    self.assertIs(torch.nn.functional.linear, orig_linear)
    self.assertIs(torch.nn.functional.scaled_dot_product_attention, orig_sdpa)
    self.assertEqual(torch.get_num_threads(), orig_threads)
    self.assertEqual(
        len(embed_tokens._forward_hooks),  # pylint: disable=protected-access
        orig_hooks,
    )

    with self.assertRaisesRegex(RuntimeError, "injected boom"):
      with calib.fast_bf16_cpu_fp32_compute(num_threads=4) as ctx:
        ctx.attach_model(model)
        self.assertIsNot(torch.nn.functional.linear, orig_linear)
        self.assertEqual(
            len(embed_tokens._forward_hooks),  # pylint: disable=protected-access
            orig_hooks + 1,
        )
        raise RuntimeError("injected boom")

    self.assertIs(torch.nn.functional.linear, orig_linear)
    self.assertIs(torch.nn.functional.scaled_dot_product_attention, orig_sdpa)
    self.assertEqual(torch.get_num_threads(), orig_threads)
    self.assertEqual(
        len(embed_tokens._forward_hooks),  # pylint: disable=protected-access
        orig_hooks,
    )

    # Simulate a mutable intra-op thread backend (since PyTorch's native
    # parallel backend only honors the first set_num_threads call per process)
    # and verify entry sets 1 and both normal/exception exits restore 8.
    simulated_threads = [8]
    thread_calls: list[int] = []

    def _fake_set(n: int) -> None:
      thread_calls.append(n)
      simulated_threads[0] = n

    with (
        mock.patch.object(
            torch, "get_num_threads", side_effect=lambda: simulated_threads[0]
        ),
        mock.patch.object(torch, "set_num_threads", side_effect=_fake_set),
    ):
      with calib.fast_bf16_cpu_fp32_compute(model, num_threads=4):
        self.assertEqual(torch.get_num_threads(), 1)
      self.assertEqual(torch.get_num_threads(), 8)
      self.assertEqual(thread_calls, [1, 8])

      thread_calls.clear()
      with self.assertRaisesRegex(RuntimeError, "boom2"):
        with calib.fast_bf16_cpu_fp32_compute(model, num_threads=4):
          self.assertEqual(torch.get_num_threads(), 1)
          raise RuntimeError("boom2")
      self.assertEqual(torch.get_num_threads(), 8)
      self.assertEqual(thread_calls, [1, 8])

  def test_fast_bf16_overlapping_contexts_are_refused(self):
    orig_linear = torch.nn.functional.linear
    orig_sdpa = torch.nn.functional.scaled_dot_product_attention
    torch.manual_seed(41)
    x = torch.randn(2, 16, 512, dtype=torch.float32)
    # Large enough for the pooled, chunked path of the patched `F.linear`.
    w_bf16 = torch.randn(1536, 512, dtype=torch.bfloat16)
    ref = orig_linear(x, w_bf16.float(), None)

    def _enter_second(errors: list[str]) -> None:
      try:
        with calib.fast_bf16_cpu_fp32_compute(num_threads=4):
          pass
      except RuntimeError as e:
        errors.append(str(e))

    with calib.fast_bf16_cpu_fp32_compute(num_threads=4):
      linear_a = torch.nn.functional.linear
      sdpa_a = torch.nn.functional.scaled_dot_product_attention
      self.assertIsNot(linear_a, orig_linear)
      self.assertIsNot(sdpa_a, orig_sdpa)

      # A second entry is refused, in this thread and in another one, before it
      # saves the wrappers of the first context as the functions to restore.
      same_thread_errors: list[str] = []
      _enter_second(same_thread_errors)
      other_thread_errors: list[str] = []
      thread = threading.Thread(
          target=_enter_second, args=(other_thread_errors,)
      )
      thread.start()
      thread.join()
      for errors in (same_thread_errors, other_thread_errors):
        self.assertLen(errors, 1)
        self.assertIn("already active", errors[0])

      # The refused entries changed nothing, and the first context still
      # computes through its pool.
      self.assertIs(torch.nn.functional.linear, linear_a)
      self.assertIs(torch.nn.functional.scaled_dot_product_attention, sdpa_a)
      torch.testing.assert_close(
          F.linear(x, w_bf16, None), ref, atol=1e-4, rtol=1e-4
      )

    # Nothing of the first context is left: a linear call of the pooled size
    # runs the original function.
    self.assertIs(torch.nn.functional.linear, orig_linear)
    self.assertIs(torch.nn.functional.scaled_dot_product_attention, orig_sdpa)
    torch.testing.assert_close(
        F.linear(x, w_bf16.float(), None), ref, atol=0.0, rtol=0.0
    )

    # The next context can enter, also after one that ended with an error.
    with self.assertRaisesRegex(RuntimeError, "injected"):
      with calib.fast_bf16_cpu_fp32_compute(num_threads=4):
        raise RuntimeError("injected")
    with calib.fast_bf16_cpu_fp32_compute(num_threads=4):
      torch.testing.assert_close(
          F.linear(x, w_bf16, None), ref, atol=1e-4, rtol=1e-4
      )
    self.assertIs(torch.nn.functional.linear, orig_linear)
    self.assertIs(torch.nn.functional.scaled_dot_product_attention, orig_sdpa)

  def test_calibrate_checkpoint_sets_single_torch_thread_before_load(self):
    cfg, model = _make_tiny_model(seed=17)
    ckpt_dir = self.create_tempdir("order_ckpt").full_path
    model.bfloat16().save_pretrained(ckpt_dir)
    _write_minimal_tokenizer(ckpt_dir, vocab_size=cfg.vocab_size)
    prompts_path = os.path.join(
        self.create_tempdir("order_prompts").full_path, "p.json"
    )
    with open(prompts_path, "w", encoding="utf-8") as f:
      json.dump([_sample_text_for_vocab(0, 16)], f)
    out_json = os.path.join(
        self.create_tempdir("order_out").full_path, "kv.json"
    )

    events: list[str] = []
    orig_from_pretrained = calib.AutoModelForCausalLM.from_pretrained
    simulated_threads = [64]

    def _spy_set_threads(n: int) -> None:
      events.append(f"set_num_threads({n})")
      simulated_threads[0] = n

    def _spy_from_pretrained(*args: Any, **kwargs: Any) -> Any:
      events.append(f"from_pretrained(threads={simulated_threads[0]})")
      return orig_from_pretrained(*args, **kwargs)

    with (
        mock.patch.object(
            torch, "get_num_threads", side_effect=lambda: simulated_threads[0]
        ),
        mock.patch.object(
            torch, "set_num_threads", side_effect=_spy_set_threads
        ),
        mock.patch.object(
            calib.AutoModelForCausalLM,
            "from_pretrained",
            side_effect=_spy_from_pretrained,
        ),
    ):
      calib.calibrate_checkpoint(
          model_path=ckpt_dir,
          output_json=out_json,
          dtype="bfloat16",
          device="cpu",
          num_threads=2,
          prompts=prompts_path,
          max_calibration_tokens=16,
      )

    self.assertEqual(
        events,
        [
            "set_num_threads(1)",
            "from_pretrained(threads=1)",
            "set_num_threads(64)",
        ],
    )

  def test_max_calibration_tokens_honored_exact(self):
    cfg, model = _make_tiny_model(seed=14)
    ckpt_dir = self.create_tempdir("budget_ckpt").full_path
    model.bfloat16().save_pretrained(ckpt_dir)
    _write_minimal_tokenizer(ckpt_dir, vocab_size=cfg.vocab_size)
    tokenizer = calib.calibrate_qsa_kv_int8.load_tokenizer(ckpt_dir)

    prompt_map = {
        "p0": _sample_text_for_vocab(0, 30),
        "p1": _sample_text_for_vocab(10, 40),
        "p2": _sample_text_for_vocab(20, 50),
    }
    seqs = calib.tokenize_calibration_prompts(
        prompt_map,
        tokenizer,
        max_tokens_per_prompt=64,
        max_calibration_tokens=47,
    )
    self.assertEqual(sum(len(ids) for _, ids in seqs), 47)
    self.assertEqual(len(seqs), 2)
    self.assertEqual(len(seqs[0][1]), 30)
    self.assertEqual(len(seqs[1][1]), 17)

    # Plain-text chunking also respects the exact cap.
    doc_seqs = calib.tokenize_calibration_prompts(
        {"doc": _sample_text_for_vocab(0, 100)},
        tokenizer,
        max_tokens_per_prompt=20,
        chunk_long_docs=True,
        max_calibration_tokens=33,
    )
    self.assertEqual(sum(len(ids) for _, ids in doc_seqs), 33)
    self.assertEqual([len(ids) for _, ids in doc_seqs], [20, 13])

    # End-to-end calibrate_checkpoint with BF16 fast path & token budget.
    prompts_path = os.path.join(
        self.create_tempdir("budget_prompts").full_path, "prompts.json"
    )
    with open(prompts_path, "w", encoding="utf-8") as f:
      json.dump(prompt_map, f)
    out_json = os.path.join(
        self.create_tempdir("budget_out").full_path, "kv.json"
    )
    result = calib.calibrate_checkpoint(
        model_path=ckpt_dir,
        output_json=out_json,
        dtype="bfloat16",
        device="cpu",
        num_threads=2,
        prompts=prompts_path,
        max_calibration_tokens=55,
        max_tokens_per_prompt=64,
        position_offsets=(0, 32768),
    )
    self.assertEqual(result["num_calibration_tokens"], 55)
    self.assertEqual(result["max_calibration_tokens"], 55)
    self.assertEqual(result["dtype"], "bfloat16")
    self.assertEqual(result["dtype_mode"], "bfloat16_weights_fp32_compute")
    self.assertEqual(result["run_health"]["calibration_tokens"], 55)
    self.assertGreater(result["run_health"]["overall_tok_per_s"], 0.0)
    self.assertGreaterEqual(result["run_health"]["vm_hwm_gib"], 0.0)

  def test_memory_guards_abort_over_limit_and_pass_under_limit(self):
    parsed = calib.parse_proc_status_memory(
        "Name:\tpython3\n"
        "VmPeak:\t497549312 kB\n"
        "VmHWM:\t78643200 kB\n"
        "VmRSS:\t75497472 kB\n"
        "VmSwap:\t262144 kB\n"
    )
    self.assertAlmostEqual(parsed.vm_hwm_gib, 75.0, places=4)
    self.assertAlmostEqual(parsed.vm_rss_gib, 72.0, places=4)
    self.assertAlmostEqual(parsed.vm_swap_gib, 0.25, places=4)

    cfg, model = _make_tiny_model(seed=15)
    ckpt_dir = self.create_tempdir("guard_ckpt").full_path
    model.bfloat16().save_pretrained(ckpt_dir)
    _write_minimal_tokenizer(ckpt_dir, vocab_size=cfg.vocab_size)
    prompts_path = os.path.join(
        self.create_tempdir("guard_prompts").full_path, "p.json"
    )
    with open(prompts_path, "w", encoding="utf-8") as f:
      json.dump([_sample_text_for_vocab(0, 24)], f)
    out_json = os.path.join(
        self.create_tempdir("guard_out").full_path, "kv.json"
    )

    orig_linear = torch.nn.functional.linear
    orig_sdpa = torch.nn.functional.scaled_dot_product_attention

    # Over swap limit -> aborts and restores patches.
    with self.assertRaisesRegex(calib.MemoryLimitExceededError, "VmSwap"):
      calib.calibrate_checkpoint(
          model_path=ckpt_dir,
          output_json=out_json,
          dtype="bfloat16",
          device="cpu",
          num_threads=2,
          prompts=prompts_path,
          max_calibration_tokens=24,
          max_swap_gib=0.25,
          max_rss_gib=85.0,
          memory_reader=lambda: calib.ProcessMemory(
              vm_rss_gib=65.0, vm_hwm_gib=66.0, vm_swap_gib=0.30
          ),
      )
    self.assertIs(torch.nn.functional.linear, orig_linear)
    self.assertIs(torch.nn.functional.scaled_dot_product_attention, orig_sdpa)

    # Over RSS limit -> aborts.
    with self.assertRaisesRegex(calib.MemoryLimitExceededError, "VmRSS"):
      calib.calibrate_checkpoint(
          model_path=ckpt_dir,
          output_json=out_json,
          dtype="bfloat16",
          device="cpu",
          num_threads=2,
          prompts=prompts_path,
          max_calibration_tokens=24,
          max_swap_gib=0.25,
          max_rss_gib=85.0,
          memory_reader=lambda: calib.ProcessMemory(
              vm_rss_gib=86.0, vm_hwm_gib=86.0, vm_swap_gib=0.0
          ),
      )

    # Under both limits -> succeeds and records VmHWM.
    res = calib.calibrate_checkpoint(
        model_path=ckpt_dir,
        output_json=out_json,
        dtype="bfloat16",
        device="cpu",
        num_threads=2,
        prompts=prompts_path,
        max_calibration_tokens=24,
        max_swap_gib=0.25,
        max_rss_gib=85.0,
        memory_reader=lambda: calib.ProcessMemory(
            vm_rss_gib=72.5, vm_hwm_gib=74.25, vm_swap_gib=0.20
        ),
    )
    self.assertAlmostEqual(res["run_health"]["vm_hwm_gib"], 74.25, places=4)
    self.assertAlmostEqual(res["run_health"]["vm_swap_gib"], 0.20, places=4)

    # max_rss_gib=0 disables the RSS guard even for high RSS readings.
    res_no_rss_guard = calib.calibrate_checkpoint(
        model_path=ckpt_dir,
        output_json=out_json,
        dtype="bfloat16",
        device="cpu",
        num_threads=2,
        prompts=prompts_path,
        max_calibration_tokens=24,
        max_swap_gib=0.25,
        max_rss_gib=0.0,
        memory_reader=lambda: calib.ProcessMemory(
            vm_rss_gib=200.0, vm_hwm_gib=200.0, vm_swap_gib=0.0
        ),
    )
    self.assertAlmostEqual(
        res_no_rss_guard["run_health"]["vm_hwm_gib"], 200.0, places=4
    )

  def test_eval_refuses_below_min_positions_and_eager_cpu_rejected(self):
    cfg, model = _make_tiny_model(seed=16)
    ckpt_dir = self.create_tempdir("minpos_ckpt").full_path
    model.bfloat16().save_pretrained(ckpt_dir)
    _write_minimal_tokenizer(ckpt_dir, vocab_size=cfg.vocab_size)
    eval_txt = os.path.join(
        self.create_tempdir("minpos_eval").full_path, "held_out.txt"
    )
    with open(eval_txt, "w", encoding="utf-8") as f:
      f.write(_sample_text_for_vocab(0, 128))
    out_json = os.path.join(
        self.create_tempdir("minpos_out").full_path, "kv.json"
    )

    # Default minimums (8000 / 2000) refuse tiny eval set before starting.
    with self.assertRaisesRegex(ValueError, "--min_eval_positions"):
      calib.calibrate_checkpoint(
          model_path=ckpt_dir,
          output_json=out_json,
          dtype="bfloat16",
          device="cpu",
          prompts="builtin",
          prompts_mode="fast",
          max_calibration_tokens=32,
          max_tokens_per_prompt=32,
          run_eval=True,
          eval_prompts=eval_txt,
      )

    # Passing total minimum but failing shifted minimum also refuses.
    eval_chunks = [
        calib.EvalChunk("c0", tuple(range(3, 51)), position_offset=0),
        calib.EvalChunk("c1", tuple(range(3, 51)), position_offset=0),
        calib.EvalChunk("c2", tuple(range(3, 51)), position_offset=63488),
    ]
    # 3 chunks * 47 positions = 141 total, 47 shifted.
    with self.assertRaisesRegex(ValueError, "--min_eval_positions"):
      calib.evaluate_fake_quant(
          model,
          eval_chunks,
          {"off": None},
          min_eval_positions=142,
          min_shifted_positions=0,
      )
    with self.assertRaisesRegex(ValueError, "--min_shifted_positions"):
      calib.evaluate_fake_quant(
          model,
          eval_chunks,
          {"off": None},
          min_eval_positions=100,
          min_shifted_positions=48,
      )
    # Exact match passes.
    res = calib.evaluate_fake_quant(
        model,
        eval_chunks,
        {"off": None},
        min_eval_positions=141,
        min_shifted_positions=47,
    )
    self.assertEqual(res["off"]["overall"].num_tokens, 141)
    self.assertEqual(res["off"]["shifted"].num_tokens, 47)

    # --attn_implementation=eager on CPU is rejected.
    with self.assertRaisesRegex(ValueError, "eager"):
      calib.calibrate_checkpoint(
          model_path=ckpt_dir,
          output_json=out_json,
          dtype="bfloat16",
          device="cpu",
          attn_implementation="eager",
      )

  def test_cli_flags_defaults_and_section7_invocation(self):
    # Check updated defaults (R1, R4, R5, R6, R7).
    fv_def = flags.FlagValues()
    holders_def = calib._define_cli_flags(flag_values=fv_def)  # pylint: disable=protected-access
    fv_def([
        "calibrate_kv_int8",
        "--model=/tmp/ckpt",
        "--output_json=/tmp/out.json",
    ])
    self.assertEqual(holders_def["dtype"].value, "bfloat16")
    self.assertEqual(holders_def["load_calibration_json"].value, "")
    self.assertEqual(holders_def["max_calibration_tokens"].value, 8192)
    self.assertEqual(holders_def["eval_stats"].value, ["mse", "p99_99"])
    self.assertEqual(holders_def["eval_variants"].value, [])
    self.assertTrue(holders_def["eval_prepend_bos"].value)
    self.assertEqual(holders_def["min_eval_positions"].value, 8000)
    self.assertEqual(holders_def["min_shifted_positions"].value, 2000)
    self.assertEqual(holders_def["max_rss_gib"].value, 0.0)
    self.assertEqual(holders_def["max_swap_gib"].value, 2.0)
    self.assertLessEqual(calib._EVAL_LOGIT_CHUNK_TOKENS, 128)  # pylint: disable=protected-access

    # Check Section 7.5 CLI flags parse cleanly.
    fv = flags.FlagValues()
    holders = calib._define_cli_flags(flag_values=fv)  # pylint: disable=protected-access
    fv([
        "calibrate_kv_int8",
        "--model=/tmp/ckpt",
        "--output_json=/tmp/out.json",
        "--dtype=bfloat16",
        "--device=cpu",
        "--num_threads=64",
        "--prompts=builtin",
        "--prompts_mode=standard",
        "--max_calibration_tokens=8192",
        "--max_tokens_per_prompt=1024",
        "--position_offsets=0,16384,32768,49152,63488",
        "--eval",
        "--eval_prompts=/tmp/held_out.txt",
        "--eval_start_token=65536",
        "--eval_max_tokens=8192",
        "--eval_shift_offset=63488",
        "--eval_shifted_fraction=0.25",
        "--eval_stats=mse,p99_99",
        "--max_rss_gib=85",
        "--max_swap_gib=0.25",
    ])
    self.assertEqual(holders["dtype"].value, "bfloat16")
    self.assertEqual(holders["num_threads"].value, 64)
    self.assertEqual(holders["prompts_mode"].value, "standard")
    self.assertEqual(holders["max_calibration_tokens"].value, 8192)
    self.assertEqual(holders["max_tokens_per_prompt"].value, 1024)
    self.assertEqual(holders["eval_start_token"].value, 65536)
    self.assertEqual(holders["eval_max_tokens"].value, 8192)
    self.assertEqual(holders["eval_shift_offset"].value, 63488)
    self.assertEqual(holders["max_rss_gib"].value, 85.0)
    self.assertEqual(holders["max_swap_gib"].value, 0.25)

    # Check Section 8.4 diagnostic CLI invocation parses cleanly.
    fv8 = flags.FlagValues()
    h8 = calib._define_cli_flags(flag_values=fv8)  # pylint: disable=protected-access
    fv8([
        "calibrate_kv_int8",
        "--model=/tmp/ckpt",
        "--load_calibration_json=/tmp/cal.json",
        "--output_json=/tmp/diag.json",
        "--dtype=bfloat16",
        "--device=cpu",
        "--num_threads=64",
        "--max_tokens_per_prompt=1024",
        "--eval",
        "--eval_prepend_bos",
        "--eval_prompts=/tmp/prompt_128k.txt",
        "--eval_start_token=65536",
        "--eval_max_tokens=2048",
        "--eval_shift_offset=63488",
        "--eval_shifted_fraction=0.5",
        "--eval_stats=max",
        "--eval_variants=k:max/v:float,k:float/v:max,k:chan/v:chan",
        "--min_eval_positions=2000",
        "--min_shifted_positions=1000",
        "--max_rss_gib=85",
        "--max_swap_gib=2.0",
    ])
    self.assertEqual(h8["load_calibration_json"].value, "/tmp/cal.json")
    self.assertTrue(h8["eval_prepend_bos"].value)
    self.assertEqual(h8["eval_stats"].value, ["max"])
    self.assertEqual(
        [v.name for v in calib.parse_eval_variants(h8["eval_variants"].value)],
        ["k:max/v:float", "k:float/v:max", "k:chan/v:chan"],
    )
    self.assertEqual(h8["min_eval_positions"].value, 2000)
    self.assertEqual(h8["min_shifted_positions"].value, 1000)
    self.assertEqual(h8["max_swap_gib"].value, 2.0)

  def test_load_calibration_json_reproduces_scales_with_zero_cal_passes(self):
    cfg, model = _make_tiny_model(seed=21)
    ckpt_dir = self.create_tempdir("d1_ckpt").full_path
    model.bfloat16().save_pretrained(ckpt_dir)
    _write_minimal_tokenizer(ckpt_dir, vocab_size=cfg.vocab_size)

    prompts_path = os.path.join(
        self.create_tempdir("d1_prompts").full_path, "prompts.json"
    )
    with open(prompts_path, "w", encoding="utf-8") as f:
      json.dump([_sample_text_for_vocab(0, 32), _sample_text_for_vocab(5, 32)], f)

    eval_txt = os.path.join(
        self.create_tempdir("d1_eval").full_path, "held_out.txt"
    )
    with open(eval_txt, "w", encoding="utf-8") as f:
      f.write(_sample_text_for_vocab(100, 128))

    out_dir = self.create_tempdir("d1_out").full_path
    cal_json = os.path.join(out_dir, "cal.json")
    diag_json = os.path.join(out_dir, "diag.json")
    no_eval_json = os.path.join(out_dir, "no_eval.json")

    orig_result = calib.calibrate_checkpoint(
        model_path=ckpt_dir,
        output_json=cal_json,
        dtype="bfloat16",
        device="cpu",
        num_threads=2,
        prompts=prompts_path,
        max_calibration_tokens=64,
        max_tokens_per_prompt=32,
        position_offsets=(0, 32768),
    )

    # Loading JSON with --eval must make zero calibration passes and reproduce
    # identical scales for every percentile.
    with mock.patch.object(
        calib,
        "collect_global_kv_tensors",
        side_effect=AssertionError("calibration pass must be skipped"),
    ):
      diag_result = calib.calibrate_checkpoint(
          model_path=ckpt_dir,
          load_calibration_json=cal_json,
          output_json=diag_json,
          dtype="bfloat16",
          device="cpu",
          num_threads=2,
          max_tokens_per_prompt=32,
          run_eval=True,
          eval_prompts=eval_txt,
          eval_max_tokens=64,
          eval_shift_offset=63488,
          eval_shifted_fraction=0.5,
          eval_stats="max",
          min_eval_positions=0,
          min_shifted_positions=0,
      )

    self.assertEqual(diag_result["loaded_calibration_json"], cal_json)
    self.assertEqual(diag_result["run_health"]["calibration_tokens"], 0)
    self.assertEqual(
        diag_result["activation_stats"], orig_result["activation_stats"]
    )
    for percentile in ("p99_99", "p99_9", "mse", "max"):
      self.assertEqual(
          kv_cache_config.load_kv_cache_scales(diag_json, percentile=percentile),
          kv_cache_config.load_kv_cache_scales(cal_json, percentile=percentile),
      )

    # Loading JSON without --eval also skips model weight load & calibration.
    with (
        mock.patch.object(
            calib,
            "collect_global_kv_tensors",
            side_effect=AssertionError("calibration pass must be skipped"),
        ),
        mock.patch.object(
            calib.AutoModelForCausalLM,
            "from_pretrained",
            side_effect=AssertionError("model load not needed without --eval"),
        ),
    ):
      calib.calibrate_checkpoint(
          model_path=ckpt_dir,
          load_calibration_json=cal_json,
          output_json=no_eval_json,
          percentile="max",
          run_eval=False,
      )
    self.assertEqual(
        kv_cache_config.load_kv_cache_scales(no_eval_json, percentile="max"),
        kv_cache_config.load_kv_cache_scales(cal_json, percentile="max"),
    )

    # Layer-set mismatch fails closed before model load.
    bad_json = os.path.join(out_dir, "bad.json")
    bad_payload = dict(orig_result)
    bad_payload["activation_stats"] = {"99": orig_result["activation_stats"]["2"]}
    with open(bad_json, "w", encoding="utf-8") as f:
      json.dump(bad_payload, f)
    with self.assertRaisesRegex(ValueError, "expected global layers"):
      calib.calibrate_checkpoint(
          model_path=ckpt_dir,
          load_calibration_json=bad_json,
          output_json=os.path.join(out_dir, "unused.json"),
      )

  def test_eval_prepend_bos_first_in_every_chunk_and_positions_unchanged(self):
    ckpt_dir = self.create_tempdir("d2_tok").full_path
    _write_minimal_tokenizer(ckpt_dir, vocab_size=64)
    tokenizer = calib.calibrate_qsa_kv_int8.load_tokenizer(ckpt_dir)
    self.assertEqual(tokenizer.bos_token_id, 2)

    long_text = {"doc": _sample_text_for_vocab(0, 3000)}

    chunks_no_bos = calib.build_eval_chunks(
        long_text,
        tokenizer,
        max_tokens_per_chunk=32,
        start_token=10,
        max_total_tokens=64,
        shift_offset=63488,
        shifted_fraction=0.5,
        prepend_bos=False,
    )
    chunks_bos = calib.build_eval_chunks(
        long_text,
        tokenizer,
        max_tokens_per_chunk=32,
        start_token=10,
        max_total_tokens=64,
        shift_offset=63488,
        shifted_fraction=0.5,
        prepend_bos=True,
    )

    self.assertEqual(len(chunks_bos), len(chunks_no_bos))
    self.assertEqual(len(chunks_bos), 2)
    for c_bos, c_no in zip(chunks_bos, chunks_no_bos):
      self.assertEqual(c_bos.token_ids[0], 2)
      self.assertNotEqual(c_no.token_ids[0], 2)
      self.assertEqual(len(c_bos.token_ids), len(c_no.token_ids))
      self.assertEqual(len(c_bos.token_ids), 32)
      self.assertEqual(c_bos.position_offset, c_no.position_offset)

    pos_no = calib.validate_eval_sample_sizes(
        chunks_no_bos, min_eval_positions=0, min_shifted_positions=0
    )
    pos_bos = calib.validate_eval_sample_sizes(
        chunks_bos, min_eval_positions=0, min_shifted_positions=0
    )
    self.assertEqual(pos_bos, pos_no)
    self.assertEqual(pos_bos, (62, 31))

    # Section 8.4 two-chunk budget: 2 chunks of 1024 -> 2046 total, 1023 shifted.
    chunks_diag = calib.build_eval_chunks(
        long_text,
        tokenizer,
        max_tokens_per_chunk=1024,
        start_token=100,
        max_total_tokens=2048,
        shift_offset=63488,
        shifted_fraction=0.5,
        prepend_bos=True,
    )
    self.assertEqual(len(chunks_diag), 2)
    self.assertTrue(all(c.token_ids[0] == 2 for c in chunks_diag))
    self.assertTrue(all(len(c.token_ids) == 1024 for c in chunks_diag))
    self.assertEqual(
        calib.validate_eval_sample_sizes(
            chunks_diag, min_eval_positions=2000, min_shifted_positions=1000
        ),
        (2046, 1023),
    )

  def test_eval_variants_quantize_only_named_tensors_and_layers(self):
    cfg, model = _make_tiny_model(seed=22)
    global_layers = calib.get_global_kv_layer_indices(cfg)
    self.assertEqual(global_layers, [2, 5])
    # Deliberately coarse scales so any quantized tensor clearly moves.
    activation_stats = {
        "2": {
            "k_post": {
                "max_abs": 25.4,
                "p99_9": 12.7,
                "p99_99": 12.7,
                "mse_opt": 12.7,
            },
            "v": {
                "max_abs": 25.4,
                "p99_9": 12.7,
                "p99_99": 12.7,
                "mse_opt": 12.7,
            },
        },
        "5": {
            "k_post": {
                "max_abs": 25.4,
                "p99_9": 12.7,
                "p99_99": 12.7,
                "mse_opt": 12.7,
            },
            "v": {
                "max_abs": 25.4,
                "p99_9": 12.7,
                "p99_99": 12.7,
                "mse_opt": 12.7,
            },
        },
    }

    torch.manual_seed(23)
    k_in = {idx: torch.randn(1, 1, 8, 32) + 0.13 for idx in global_layers}
    v_in = {idx: torch.randn(1, 1, 8, 32) + 0.17 for idx in global_layers}

    def _run_variant_cache(spec_str: str):
      spec = calib.parse_eval_variants(spec_str)[0]
      scales = calib.resolve_variant_scales(
          spec, global_layers, activation_stats=activation_stats
      )
      cache = calib.Gemma4KvCalibrationCache(
          config=cfg, target_layers=global_layers, fake_quant_scales=scales
      )
      out = {}
      for idx in global_layers:
        out[idx] = cache.update(k_in[idx].clone(), v_in[idx].clone(), idx)
      return out

    # k:max/v:float -> K changed on layers 2 and 5; V untouched on both.
    out_k_only = _run_variant_cache("k:max/v:float")
    for idx in global_layers:
      self.assertFalse(torch.equal(out_k_only[idx][0], k_in[idx]))
      self.assertTrue(torch.equal(out_k_only[idx][1], v_in[idx]))

    # k:float/v:max -> V changed on layers 2 and 5; K untouched on both.
    out_v_only = _run_variant_cache("k:float/v:max")
    for idx in global_layers:
      self.assertTrue(torch.equal(out_v_only[idx][0], k_in[idx]))
      self.assertFalse(torch.equal(out_v_only[idx][1], v_in[idx]))

    # k:max/v:max@L2 -> only layer 2 K & V changed; layer 5 K & V untouched.
    out_l2 = _run_variant_cache("k:max/v:max@L2")
    self.assertFalse(torch.equal(out_l2[2][0], k_in[2]))
    self.assertFalse(torch.equal(out_l2[2][1], v_in[2]))
    self.assertTrue(torch.equal(out_l2[5][0], k_in[5]))
    self.assertTrue(torch.equal(out_l2[5][1], v_in[5]))

    # k:max/v:float@L5 -> only layer 5 K changed; all other 3 tensors untouched.
    out_l5k = _run_variant_cache("k:max/v:float@L5")
    self.assertTrue(torch.equal(out_l5k[2][0], k_in[2]))
    self.assertTrue(torch.equal(out_l5k[2][1], v_in[2]))
    self.assertFalse(torch.equal(out_l5k[5][0], k_in[5]))
    self.assertTrue(torch.equal(out_l5k[5][1], v_in[5]))

    # Malformed variant or non-global layer raises ValueError.
    with self.assertRaises(ValueError):
      calib.parse_eval_variants("bad_spec")
    with self.assertRaises(ValueError):
      calib.parse_eval_variants("k:unknown/v:float")
    with self.assertRaisesRegex(ValueError, "not a global KV layer"):
      calib.resolve_variant_scales(
          calib.parse_eval_variants("k:max/v:max@L0")[0],
          global_layers,
          activation_stats=activation_stats,
      )

  def test_chan_equals_normalized_quant_and_shares_rotated_pairs(self):
    cfg, model = _make_tiny_model(seed=24)
    # global_head_dim=32, partial_rotary_factor=0.25 -> half=16, rope_angles=4.
    self.assertEqual(calib.get_full_attention_rope_angles(cfg, 32), 4)

    k_cmax = torch.ones(32, dtype=torch.float32)
    v_cmax = torch.linspace(1.0, 10.0, 32, dtype=torch.float32)
    # Rotated pair (0, 16): make channel 0 much larger than channel 16.
    k_cmax[0] = 10.0
    k_cmax[16] = 1.0
    # Rotated pair (3, 19): make channel 19 larger than channel 3.
    k_cmax[3] = 2.0
    k_cmax[19] = 9.0
    # Unrotated channels (5, 21): keep distinct.
    k_cmax[5] = 8.0
    k_cmax[21] = 2.0

    chan_scales = calib.build_per_channel_kv_scales(
        {2: k_cmax}, {2: v_cmax}, cfg
    )
    k_scale, v_scale = chan_scales[2]
    # Rotated pairs share the larger maximum / 127.
    for d in range(4):
      self.assertEqual(float(k_scale[d].item()), float(k_scale[d + 16].item()))
    self.assertAlmostEqual(float(k_scale[0].item()), 10.0 / 127.0, places=6)
    self.assertAlmostEqual(float(k_scale[16].item()), 10.0 / 127.0, places=6)
    self.assertAlmostEqual(float(k_scale[3].item()), 9.0 / 127.0, places=6)
    self.assertAlmostEqual(float(k_scale[19].item()), 9.0 / 127.0, places=6)
    # Unrotated channels keep independent scales.
    self.assertAlmostEqual(float(k_scale[5].item()), 8.0 / 127.0, places=6)
    self.assertAlmostEqual(float(k_scale[21].item()), 2.0 / 127.0, places=6)

    # `chan` fake quantization equals per-tensor quantization of the
    # channel-normalized tensor multiplied back by the channel gain vector.
    torch.manual_seed(25)
    x = torch.randn(1, 2, 16, 32, dtype=torch.float32)
    g_k = k_scale * 127.0
    g_v = v_scale * 127.0
    q_chan_k = calib.fake_quantize_int8(x, k_scale)
    q_norm_k = calib.fake_quantize_int8(x / g_k, 1.0 / 127.0) * g_k
    torch.testing.assert_close(q_chan_k, q_norm_k, atol=1e-5, rtol=1e-5)

    q_chan_v = calib.fake_quantize_int8(x, v_scale)
    q_norm_v = calib.fake_quantize_int8(x / g_v, 1.0 / 127.0) * g_v
    torch.testing.assert_close(q_chan_v, q_norm_v, atol=1e-5, rtol=1e-5)

    # Two-phase D4 execution: all float passes run before any quantized pass,
    # and D5 diagnostics are populated for every global layer.
    global_layers = calib.get_global_kv_layer_indices(cfg)
    _, collected = calib.collect_global_kv_tensors(
        model, [[2] + [3 + i % 50 for i in range(23)]]
    )
    act_stats = calib.compute_global_kv_stats(
        collected,
        global_layers,
        calib.get_text_model(model).rotary_emb,
        position_offsets=(0, 32768),
    )
    eval_chunks = [
        calib.EvalChunk(
            "c0", tuple([2] + [3 + (i * 5) % 50 for i in range(23)]), 0
        ),
        calib.EvalChunk(
            "c1", tuple([2] + [3 + (i * 7) % 50 for i in range(23)]), 63488
        ),
    ]
    call_phases: list[str] = []
    orig_forward = model.forward

    def _recording_forward(*args: Any, **kwargs: Any) -> Any:
      cache = kwargs.get("cache")
      is_quant = bool(
          cache is not None and getattr(cache, "fake_quant_scales", None)
      )
      call_phases.append("quant" if is_quant else "float")
      return orig_forward(*args, **kwargs)

    variants = calib.parse_eval_variants(
        "k:max/v:float,k:float/v:max,k:chan/v:chan"
    )
    with mock.patch.object(model, "forward", side_effect=_recording_forward):
      report = calib.evaluate_fake_quant_detailed(
          model,
          eval_chunks,
          {"max": calib.scales_from_activation_stats(act_stats, "max")},
          variant_specs=variants,
          activation_stats=act_stats,
          global_layers=global_layers,
      )

    # 2 chunks -> first 2 calls are float, remaining 8 are quant (4 per chunk).
    self.assertEqual(call_phases[:2], ["float", "float"])
    self.assertEqual(call_phases[2:], ["quant"] * 8)
    self.assertIn("k:chan/v:chan", report.variants)
    self.assertGreater(report.float_nll["overall"], 0.0)
    self.assertGreater(report.float_nll["unshifted"], 0.0)
    self.assertGreater(report.float_nll["shifted"], 0.0)

    # Verify D5 diagnostics schema and invariants.
    for layer_idx in global_layers:
      diag = report.diagnostics[str(layer_idx)]
      for tensor_key in ("k_post", "v"):
        td = diag[tensor_key]
        self.assertGreaterEqual(td["max"], td["median"])
        self.assertGreaterEqual(td["count_gt_2x_median"], 0)
        self.assertEqual(len(td["top8"]), 8)
        vals = [entry["max_abs"] for entry in td["top8"]]
        self.assertEqual(vals, sorted(vals, reverse=True))
        self.assertAlmostEqual(vals[0], td["max"], places=4)
      top5 = diag["top5_v_tokens"]
      self.assertEqual(len(top5), 5)
      v_vals = [e["value"] for e in top5]
      self.assertEqual(v_vals, sorted(v_vals, reverse=True))
      for entry in top5:
        self.assertIn(entry["chunk"], ("c0", "c1"))
        self.assertGreaterEqual(entry["position"], 0)
        self.assertLess(entry["position"], 24)
        self.assertGreaterEqual(entry["channel"], 0)
        self.assertLess(entry["channel"], 32)
        self.assertGreaterEqual(entry["token_id"], 0)

  def test_eval_variants_never_become_recommended_stat(self):
    cfg, model = _make_tiny_model(seed=26)
    ckpt_dir = self.create_tempdir("rec_ckpt").full_path
    model.bfloat16().save_pretrained(ckpt_dir)
    _write_minimal_tokenizer(ckpt_dir, vocab_size=cfg.vocab_size)

    eval_txt = os.path.join(
        self.create_tempdir("rec_eval").full_path, "held_out.txt"
    )
    with open(eval_txt, "w", encoding="utf-8") as f:
      f.write(_sample_text_for_vocab(0, 128))

    out_dir = self.create_tempdir("rec_out").full_path
    # Deliberately extreme scales so `--eval_stats=max` fails quality gates,
    # while variant `k:float/v:float` passes with KL == 0 and top-1 == 100%.
    bad_cal_json = os.path.join(out_dir, "bad_cal.json")
    bad_layer = {
        "k_post": {
            "max_abs": 1e-4,
            "p99_9": 1e-4,
            "p99_99": 1e-4,
            "mse_opt": 1e-4,
        },
        "v": {
            "max_abs": 1e-4,
            "p99_9": 1e-4,
            "p99_99": 1e-4,
            "mse_opt": 1e-4,
        },
    }
    with open(bad_cal_json, "w", encoding="utf-8") as f:
      json.dump(
          {"global_layers": [2, 5], "activation_stats": {"2": bad_layer, "5": bad_layer}},
          f,
      )

    out_json = os.path.join(out_dir, "diag.json")
    result = calib.calibrate_checkpoint(
        model_path=ckpt_dir,
        load_calibration_json=bad_cal_json,
        output_json=out_json,
        dtype="bfloat16",
        device="cpu",
        num_threads=2,
        max_tokens_per_prompt=32,
        run_eval=True,
        eval_prompts=eval_txt,
        eval_max_tokens=64,
        eval_shift_offset=63488,
        eval_shifted_fraction=0.5,
        eval_stats="max",
        eval_variants="k:float/v:float,k:chan/v:chan",
        min_eval_positions=0,
        min_shifted_positions=0,
    )

    ev = result["eval"]
    self.assertTrue(ev["eval_prepend_bos"])
    self.assertTrue(ev["variants"]["k:float/v:float"]["passes_gates"])
    self.assertEqual(ev["variants"]["k:float/v:float"]["overall"]["mean_kl"], 0.0)
    self.assertFalse(ev["stats"]["max"]["passes_gates"])
    # Variant passed every gate, yet recommended_stat MUST remain None.
    self.assertIsNone(ev["recommended_stat"])
    self.assertIn("diagnostics", ev)
    self.assertEqual(sorted(int(k) for k in ev["diagnostics"]), [2, 5])

  def test_equalization_pair_norm_invariance_bounds_headroom_and_floor(self):
    cfg, model = _make_tiny_model(seed=31)
    global_layers = calib.get_global_kv_layer_indices(cfg)
    d = cfg.per_layer_config[global_layers[0]].head_dim  # 32
    half = d // 2  # 16
    rope_angles = calib.get_full_attention_rope_angles(cfg, d)  # 4
    self.assertEqual(rope_angles, 4)

    seq = [2] + [3 + (i * 5) % 45 for i in range(23)]
    # 1. Exact pair-norm invariance across RoPE offset 0 vs 63,488 on every
    # global layer of the multi-layer model (same pre-RoPE K rotated by 63488).
    _, collected_zero = calib.collect_global_kv_tensors(
        model, [seq], position_offset=0
    )
    rotary_emb = calib.get_text_model(model).rotary_emb
    c_rot0 = calib._EqualizationStatsCollector(global_layers, cfg)  # pylint: disable=protected-access
    c_rot64k = calib._EqualizationStatsCollector(global_layers, cfg)  # pylint: disable=protected-access
    for layer_idx in global_layers:
      k_zero = collected_zero[layer_idx]["k_post"][0]
      v_zero = collected_zero[layer_idx]["v"][0]
      k_64k = calib.rotate_keys_by_offset(k_zero, rotary_emb, 63488)
      c_rot0.record(layer_idx, k_zero, v_zero)
      c_rot64k.record(layer_idx, k_64k, v_zero)
      torch.testing.assert_close(
          c_rot0.k_raw_max[layer_idx],
          c_rot64k.k_raw_max[layer_idx],
          atol=1e-5,
          rtol=1e-5,
      )
      torch.testing.assert_close(
          c_rot0.k_raw_max[layer_idx][:rope_angles],
          c_rot0.k_raw_max[layer_idx][half : half + rope_angles],
      )

    # 2. Real forward pass at position_offset=0 vs position_offset=63,488 on a
    # single global layer (identical input hidden states).
    cfg1, model1 = _make_tiny_model(
        seed=31, num_hidden_layers=1, layer_types=["full_attention"]
    )
    c0 = calib._EqualizationStatsCollector([0], cfg1)  # pylint: disable=protected-access
    calib.collect_global_kv_tensors(
        model1, [seq], position_offset=0, equalization_collector=c0
    )
    c64k = calib._EqualizationStatsCollector([0], cfg1)  # pylint: disable=protected-access
    calib.collect_global_kv_tensors(
        model1, [seq], position_offset=63488, equalization_collector=c64k
    )
    torch.testing.assert_close(
        c0.k_raw_max[0], c64k.k_raw_max[0], atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        c0.k_raw_max[0][:rope_angles],
        c0.k_raw_max[0][half : half + rope_angles],
    )

    # Synthetic check of headroom, bounds (`>= 0.8 * bound -> bound`), and floor
    # (`m >= 1e-3 * median(m)`).
    sqrt_d = math.sqrt(d)
    w_k = torch.ones(d, dtype=torch.float32) * 2.0
    w_k[0] = 3.0
    w_k[half] = 1.0  # Rotated pair (0, half) uses max(|w_k|) = 3.0.
    k_raw = torch.full((d,), 2.0, dtype=torch.float32)
    k_raw[0] = 0.85 * 3.0 * sqrt_d  # >= 0.8 * bound_k[0] -> gets bound_k[0].
    k_raw[half] = k_raw[0]
    k_raw[5] = 1e-7  # Tiny channel -> clamped to 1e-3 * median(m_k).
    v_raw = torch.full((d,), 1.0, dtype=torch.float32)
    v_raw[7] = 0.85 * sqrt_d  # >= 0.8 * sqrt(D) -> gets sqrt(D).
    v_raw[9] = 1e-7  # Tiny channel -> clamped to 1e-3 * median(m_v).

    ch_scales, eq_meta = calib.compute_equalization_channel_scales(
        {2: k_raw}, {2: v_raw}, {2: w_k}, cfg, headroom=1.25
    )
    self.assertEqual(
        eq_meta, {"headroom": 1.25, "rotated_channels": rope_angles, "pair_offset": half}
    )
    mk = ch_scales["2"]["k"]
    mv = ch_scales["2"]["v"]
    self.assertEqual(mk[0], mk[half])
    self.assertAlmostEqual(mk[0], 3.0 * sqrt_d, places=4)
    self.assertAlmostEqual(mk[6], 1.25 * 2.0, places=5)
    self.assertAlmostEqual(mk[5], 1e-3 * 2.5, places=5)
    self.assertAlmostEqual(mv[7], sqrt_d, places=4)
    self.assertAlmostEqual(mv[6], 1.25 * 1.0, places=5)
    self.assertAlmostEqual(mv[9], 1e-3 * 1.25, places=5)
    self.assertLessEqual(max(mv), sqrt_d * (1.0 + 1e-5))

  def test_equalization_float_exactness_on_tiny_model(self):
    cfg, model = _make_tiny_model(seed=32)
    global_layers = calib.get_global_kv_layer_indices(cfg)
    seq = [2] + [3 + (i * 3) % 45 for i in range(23)]

    eq_collector = calib._EqualizationStatsCollector(global_layers, cfg)  # pylint: disable=protected-access
    calib.collect_global_kv_tensors(
        model, [seq], position_offset=0, equalization_collector=eq_collector
    )
    k_norm_w = calib.extract_k_norm_weights(model, global_layers)
    ch_scales, _ = calib.compute_equalization_channel_scales(
        eq_collector.k_raw_max, eq_collector.v_raw_max, k_norm_w, cfg
    )

    input_ids = torch.tensor([seq], dtype=torch.long)
    pos_ids = torch.arange(len(seq), dtype=torch.long).unsqueeze(0)
    with torch.inference_mode():
      # Capture Q, K, V, and attention output of the first global layer.
      layer_idx = global_layers[0]
      attn = calib.get_text_model(model).layers[layer_idx].self_attn
      hidden_inputs: list[torch.Tensor] = []

      def _cap_in(_m, args, kwargs):
        h = args[0] if args else kwargs["hidden_states"]
        hidden_inputs.append(h.detach().clone())

      handle = attn.register_forward_pre_hook(_cap_in, with_kwargs=True)
      try:
        model(input_ids=input_ids, position_ids=pos_ids, use_cache=False)
      finally:
        handle.remove()

      h_in = hidden_inputs[0]
      cos, sin = calib.get_text_model(model).rotary_emb(
          h_in, pos_ids, "full_attention"
      )
      b, t, _ = h_in.shape
      hd = attn.head_dim
      q_raw = attn.q_proj(h_in).view(b, t, -1, hd)
      k_raw = attn.k_proj(h_in).view(b, t, -1, hd)
      v_raw = k_raw  # attention_k_eq_v=True

      q_orig = modeling_gemma4.apply_rotary_pos_emb(
          attn.q_norm(q_raw), cos, sin, unsqueeze_dim=2
      ).transpose(1, 2)
      k_orig = modeling_gemma4.apply_rotary_pos_emb(
          attn.k_norm(k_raw), cos, sin, unsqueeze_dim=2
      ).transpose(1, 2)
      v_orig = attn.v_norm(v_raw).transpose(1, 2)

      m_k = torch.tensor(ch_scales[str(layer_idx)]["k"], dtype=torch.float32)
      m_v = torch.tensor(ch_scales[str(layer_idx)]["v"], dtype=torch.float32)
      # Fold m_k into Q/K RMSNorm gains (before RoPE) and 1/m_v on V.
      q_norm_eq = attn.q_norm(q_raw) * m_k
      k_norm_eq = attn.k_norm(k_raw) / m_k
      q_eq = modeling_gemma4.apply_rotary_pos_emb(
          q_norm_eq, cos, sin, unsqueeze_dim=2
      ).transpose(1, 2)
      k_eq = modeling_gemma4.apply_rotary_pos_emb(
          k_norm_eq, cos, sin, unsqueeze_dim=2
      ).transpose(1, 2)
      v_eq = v_orig / m_v

      # Q' . K' == Q . K and out' * m_v == out to 1e-5.
      g_rep = q_orig.shape[1] // k_orig.shape[1]
      scores_orig = torch.matmul(
          q_orig, k_orig.repeat_interleave(g_rep, dim=1).transpose(-2, -1)
      )
      scores_eq = torch.matmul(
          q_eq, k_eq.repeat_interleave(g_rep, dim=1).transpose(-2, -1)
      )
      torch.testing.assert_close(scores_eq, scores_orig, atol=1e-5, rtol=1e-5)

      probs = F.softmax(scores_orig, dim=-1)
      out_orig = torch.matmul(probs, v_orig.repeat_interleave(g_rep, dim=1))
      out_eq = (
          torch.matmul(probs, v_eq.repeat_interleave(g_rep, dim=1)) * m_v
      )
      torch.testing.assert_close(out_eq, out_orig, atol=1e-5, rtol=1e-5)

  def test_equalized_json_contract_cal_text_and_eq_clipping_spike(self):
    cfg, model = _make_tiny_model(seed=33)
    ckpt_dir = self.create_tempdir("eq_ckpt").full_path
    model.save_pretrained(ckpt_dir)
    _write_minimal_tokenizer(ckpt_dir, vocab_size=cfg.vocab_size)

    cal_txt = os.path.join(
        self.create_tempdir("cal_txt").full_path, "cal_doc.txt"
    )
    with open(cal_txt, "w", encoding="utf-8") as f:
      f.write(_sample_text_for_vocab(0, 120))

    eval_txt = os.path.join(
        self.create_tempdir("eq_eval").full_path, "eval_doc.txt"
    )
    with open(eval_txt, "w", encoding="utf-8") as f:
      f.write(_sample_text_for_vocab(5, 128))

    out_json = os.path.join(
        self.create_tempdir("eq_out").full_path, "gemma4_eq.json"
    )
    result = calib.calibrate_checkpoint(
        model_path=ckpt_dir,
        output_json=out_json,
        dtype="float32",
        device="cpu",
        prompts="builtin",
        prompts_mode="fast",
        max_calibration_tokens=192,
        max_tokens_per_prompt=32,
        calibration_text=cal_txt,
        calibration_text_tokens=64,
        equalize=True,
        equalize_headroom=1.25,
        run_eval=True,
        eval_prompts=eval_txt,
        eval_max_tokens=64,
        eval_shift_offset=63488,
        eval_shifted_fraction=0.5,
        eval_stats="eq",
        eval_variants="k:chan/v:chan",
        min_eval_positions=0,
        min_shifted_positions=0,
    )

    # Equalized JSON contract: no top-level `activation_stats`, scales are 1/127 pairs.
    self.assertNotIn("activation_stats", result)
    self.assertIn("raw_activation_stats", result)
    self.assertIn("channel_scales", result)
    self.assertIn("equalization", result)
    self.assertGreater(result["num_calibration_text_tokens"], 0)
    self.assertLessEqual(result["num_calibration_tokens"], 192)
    self.assertGreater(
        result["num_calibration_tokens"], result["num_calibration_text_tokens"]
    )

    loaded_scales = kv_cache_config.load_kv_cache_scales(out_json)
    self.assertEqual(sorted(loaded_scales), [2, 5])
    for sk, sv in loaded_scales.values():
      self.assertAlmostEqual(sk, 1.0 / 127.0, places=7)
      self.assertAlmostEqual(sv, 1.0 / 127.0, places=7)

    # Also readable by `--load_calibration_json` without recalibrating.
    reloaded_json = os.path.join(
        self.create_tempdir("eq_reload").full_path, "reloaded.json"
    )
    reloaded = calib.calibrate_checkpoint(
        model_path=ckpt_dir,
        load_calibration_json=out_json,
        output_json=reloaded_json,
        dtype="float32",
        device="cpu",
        run_eval=False,
    )
    self.assertEqual(reloaded["channel_scales"], result["channel_scales"])
    self.assertNotIn("activation_stats", reloaded)

    # Plant an evaluation-only spike on layer 2 V channel 3 via a cache wrapper
    # or shrunk channel scale and verify `eq` clips and counts it!
    tiny_ch = {
        2: (
            torch.tensor(result["channel_scales"]["2"]["k"], dtype=torch.float32),
            torch.tensor(result["channel_scales"]["2"]["v"], dtype=torch.float32),
        ),
        5: (
            torch.tensor(result["channel_scales"]["5"]["k"], dtype=torch.float32),
            torch.tensor(result["channel_scales"]["5"]["v"], dtype=torch.float32),
        ),
    }
    # Force channel 3 of layer 2 V to a tiny calibration max (0.05) so eval
    # values on channel 3 exceed m[3] by a large ratio.
    tiny_ch[2][1][3] = 0.05
    eq_sc = {
        l: (mk / 127.0, mv / 127.0) for l, (mk, mv) in tiny_ch.items()
    }
    chunks = [
        calib.EvalChunk("c0", tuple([2] + [3 + (i * 5) % 45 for i in range(23)]), 0)
    ]
    eval_rep = calib.evaluate_fake_quant_detailed(
        model,
        chunks,
        {"eq": eq_sc},
        eq_scales=eq_sc,
        eq_channel_scales=tiny_ch,
        global_layers=[2, 5],
    )
    l2_v_clip = eval_rep.clipping["2"]["v"]
    self.assertGreater(l2_v_clip["clipped_elements"], 0)
    self.assertGreater(l2_v_clip["clip_fraction"], 0.0)
    self.assertGreater(l2_v_clip["max_ratio"], 2.0)

    # Guard: --calibration_text_tokens without --calibration_text is rejected.
    with self.assertRaisesRegex(ValueError, "calibration_text_tokens"):
      calib.calibrate_checkpoint(
          model_path=ckpt_dir,
          output_json=out_json,
          calibration_text_tokens=16,
      )

  def test_chat_eval_tasks_model_turn_scoring_and_copy_sanity_fail_closed(self):
    cfg, model = _make_tiny_model(seed=34)
    ckpt_dir = self.create_tempdir("task_ckpt").full_path
    model.save_pretrained(ckpt_dir)
    _write_minimal_tokenizer(ckpt_dir, vocab_size=cfg.vocab_size)
    # Add turn-marker tokens and a Gemma-style Jinja chat template.
    tok_json_path = os.path.join(ckpt_dir, "tokenizer.json")
    with open(tok_json_path, "r", encoding="utf-8") as f:
      tok_data = json.load(f)
    vocab = tok_data["model"]["vocab"]
    # Replace 3 unused tokens with explicit chat turn markers and use
    # WhitespaceSplit so punctuation in turn markers stays intact.
    tok_data["pre_tokenizer"] = {"type": "WhitespaceSplit"}
    for old_tok, marker in (
        ("tok50", "<|turn>user"),
        ("tok51", "<turn|>"),
        ("tok52", "<|turn>model"),
    ):
      idx = vocab.pop(old_tok)
      vocab[marker] = idx
    with open(tok_json_path, "w", encoding="utf-8") as f:
      json.dump(tok_data, f)
    tok_cfg_path = os.path.join(ckpt_dir, "tokenizer_config.json")
    with open(tok_cfg_path, "r", encoding="utf-8") as f:
      tok_cfg = json.load(f)
    tok_cfg["chat_template"] = (
        "{{ bos_token }} "
        "{% for m in messages %}"
        "<|turn>{{ m['role'] }} {{ m['content'] }} <turn|> "
        "{% endfor %}"
        "{% if add_generation_prompt %}<|turn>model {% endif %}"
    )
    with open(tok_cfg_path, "w", encoding="utf-8") as f:
      json.dump(tok_cfg, f)

    tokenizer = calib.calibrate_qsa_kv_int8.load_tokenizer(ckpt_dir)
    doc_text = " ".join(f"tok{3 + (i % 40)}" for i in range(600))
    chunks = calib.build_task_eval_chunks(
        {"doc": doc_text},
        tokenizer,
        tasks=("continue", "copy"),
        max_tokens_per_chunk=48,
        start_token=0,
        max_total_tokens=192,
        shift_offset=63488,
        shifted_fraction=0.25,
    )
    self.assertGreaterEqual(len(chunks), 4)
    self.assertEqual([c.task for c in chunks[:4]], ["continue", "copy", "continue", "copy"])
    user_marker_id = tokenizer.convert_tokens_to_ids("<|turn>user")
    end_marker_id = tokenizer.convert_tokens_to_ids("<turn|>")
    model_marker_id = tokenizer.convert_tokens_to_ids("<|turn>model")
    for c in chunks:
      self.assertLessEqual(len(c.token_ids), 48)
      self.assertEqual(c.token_ids[0], tokenizer.bos_token_id)
      self.assertIn(user_marker_id, c.token_ids)
      self.assertIn(end_marker_id, c.token_ids)
      self.assertIn(model_marker_id, c.token_ids)
      # score_start is the final token of the prefix (`<|turn>model`), so
      # prediction targets starting at score_start are the model turn only.
      self.assertEqual(c.token_ids[c.score_start], model_marker_id)
      self.assertGreater(c.scored_positions, 0)

    # 1. Fail-closed copy sanity check on random-weight model (float copy NLL
    # ~ln(64) ~= 4.16 >= 0.5): even with ZERO quantization error (`None` scales),
    # `copy_sanity.passed` is False and `recommended_stat` MUST be None!
    eval_txt = os.path.join(
        self.create_tempdir("task_eval").full_path, "held_out.txt"
    )
    with open(eval_txt, "w", encoding="utf-8") as f:
      f.write(doc_text)
    out_json = os.path.join(
        self.create_tempdir("task_out").full_path, "task_eq.json"
    )
    res_fail = calib.calibrate_checkpoint(
        model_path=ckpt_dir,
        output_json=out_json,
        dtype="float32",
        device="cpu",
        prompts="builtin",
        prompts_mode="fast",
        max_calibration_tokens=32,
        max_tokens_per_prompt=48,
        equalize=True,
        run_eval=True,
        eval_prompts=eval_txt,
        eval_tasks="continue,copy",
        eval_max_tokens=192,
        eval_shift_offset=63488,
        eval_shifted_fraction=0.25,
        eval_stats="eq",
        min_eval_positions=0,
        min_shifted_positions=0,
    )
    ev = res_fail["eval"]
    self.assertEqual(ev["eval_tasks"], ["continue", "copy"])
    self.assertIn("copy_sanity", ev)
    self.assertFalse(ev["copy_sanity"]["passed"])
    self.assertGreaterEqual(ev["copy_sanity"]["copy_float_nll"], 0.5)
    self.assertFalse(ev["stats"]["eq"]["passes_gates"])
    self.assertIsNone(ev["recommended_stat"])
    # User-turn positions reported separately and partition all positions.
    eq_overall_n = ev["stats"]["eq"]["overall"]["num_tokens"]
    eq_user_n = ev["stats"]["eq"]["user_turn"]["num_tokens"]
    total_raw_pos = sum(len(c.token_ids) - 1 for c in chunks)
    self.assertEqual(eq_overall_n + eq_user_n, total_raw_pos)
    self.assertEqual(
        ev["stats"]["eq"]["by_task"]["continue"]["num_tokens"]
        + ev["stats"]["eq"]["by_task"]["copy"]["num_tokens"],
        eq_overall_n,
    )
    # Even if KL == 0 and top-1 == 100%, select_best_stat fails closed when
    # copy_sanity_passed is False.
    perfect = calib.EvalMetrics(
        num_tokens=100,
        mean_kl=0.0,
        top1_agreement=1.0,
        float_nll=4.0,
        quant_nll=4.0,
        nll_rel_increase=0.0,
    )
    self.assertIsNone(
        calib.select_best_stat(
            {"eq": {"overall": perfect}},
            max_kl=calib.EQUALIZED_GATE_MAX_KL,
            min_top1_agreement=calib.EQUALIZED_GATE_MIN_TOP1_AGREEMENT,
            copy_sanity_passed=False,
        )
    )
    self.assertEqual(
        calib.select_best_stat(
            {"eq": {"overall": perfect}},
            max_kl=calib.EQUALIZED_GATE_MAX_KL,
            min_top1_agreement=calib.EQUALIZED_GATE_MIN_TOP1_AGREEMENT,
            copy_sanity_passed=True,
        ),
        "eq",
    )

    # 2. Verify passing copy sanity check when model predicts copy targets
    # accurately (copy float NLL < 0.5).
    class _PerfectCopyOutput:

      def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits

    def _sharp_copy_forward(input_ids: torch.Tensor, **_kwargs: Any):
      seq_len = int(input_ids.shape[1])
      logits = torch.full((1, seq_len, cfg.vocab_size), -5.0)
      for pos in range(seq_len - 1):
        target_id = int(input_ids[0, pos + 1].item())
        logits[0, pos, target_id] = 10.0
      return _PerfectCopyOutput(logits)

    with mock.patch.object(model, "forward", side_effect=_sharp_copy_forward):
      pass_rep = calib.evaluate_fake_quant_detailed(
          model,
          chunks,
          {"eq": None},
          global_layers=[2, 5],
      )
    self.assertIsNotNone(pass_rep.copy_sanity)
    assert pass_rep.copy_sanity is not None
    self.assertTrue(pass_rep.copy_sanity["passed"])
    self.assertLess(pass_rep.copy_sanity["copy_float_nll"], 0.5)
    self.assertEqual(
        calib.select_best_stat(
            pass_rep.stats,
            max_kl=calib.EQUALIZED_GATE_MAX_KL,
            min_top1_agreement=calib.EQUALIZED_GATE_MIN_TOP1_AGREEMENT,
            copy_sanity_passed=pass_rep.copy_sanity["passed"],
        ),
        "eq",
    )

  def test_equalization_cli_flags_parse(self):
    fv = flags.FlagValues()
    holders = calib._define_cli_flags(flag_values=fv)  # pylint: disable=protected-access
    fv([
        "calibrate_kv_int8",
        "--model=/tmp/ckpt",
        "--output_json=/tmp/eq.json",
        "--calibration_text=/tmp/doc.txt",
        "--calibration_text_tokens=12288",
        "--equalize",
        "--equalize_headroom=1.25",
        "--eval",
        "--eval_tasks=continue,copy",
        "--eval_prompts=/tmp/doc.txt",
        "--eval_stats=eq",
        "--min_eval_positions=5000",
        "--min_shifted_positions=1500",
    ])
    self.assertTrue(holders["equalize"].value)
    self.assertAlmostEqual(holders["equalize_headroom"].value, 1.25)
    self.assertEqual(holders["calibration_text"].value, "/tmp/doc.txt")
    self.assertEqual(holders["calibration_text_tokens"].value, 12288)
    self.assertEqual(holders["eval_tasks"].value, ["continue", "copy"])
    self.assertEqual(holders["eval_stats"].value, ["eq"])

  def test_task_eval_chunks_no_runt_and_position_weighted_shift(self):
    # Short `copy` chunks can leave 20-120 tokens in `budget_remaining` after
    # 10 chunks of 1024. `build_task_eval_chunks` must not emit a tiny runt
    # 11th chunk that steals a shifted slot, and `_assign_shifted_offsets`
    # must cover >= shifted_fraction of scored positions even when the last
    # chunk is short.
    cfg, model = _make_tiny_model(seed=35)
    ckpt_dir = self.create_tempdir("f1_ckpt").full_path
    model.save_pretrained(ckpt_dir)
    _write_minimal_tokenizer(ckpt_dir, vocab_size=cfg.vocab_size)
    tok_json_path = os.path.join(ckpt_dir, "tokenizer.json")
    with open(tok_json_path, "r", encoding="utf-8") as f:
      tok_data = json.load(f)
    vocab = tok_data["model"]["vocab"]
    tok_data["pre_tokenizer"] = {"type": "WhitespaceSplit"}
    for old_tok, marker in (
        ("tok50", "<|turn>user"),
        ("tok51", "<turn|>"),
        ("tok52", "<|turn>model"),
    ):
      idx = vocab.pop(old_tok)
      vocab[marker] = idx
    with open(tok_json_path, "w", encoding="utf-8") as f:
      json.dump(tok_data, f)
    tok_cfg_path = os.path.join(ckpt_dir, "tokenizer_config.json")
    with open(tok_cfg_path, "r", encoding="utf-8") as f:
      tok_cfg = json.load(f)
    # 13-token fixed prompt overhead + odd length so every `copy` chunk uses
    # <= 1023 tokens and leaves leftover tokens in budget_remaining.
    tok_cfg["chat_template"] = (
        "{{ bos_token }} "
        "{% for m in messages %}"
        "<|turn>{{ m['role'] }} tok3 tok4 tok5 {{ m['content'] }} <turn|> "
        "{% endfor %}"
        "{% if add_generation_prompt %}<|turn>model {% endif %}"
    )
    with open(tok_cfg_path, "w", encoding="utf-8") as f:
      json.dump(tok_cfg, f)

    tokenizer = calib.calibrate_qsa_kv_int8.load_tokenizer(ckpt_dir)
    doc_text = " ".join(f"tok{6 + (i % 40)}" for i in range(25000))
    chunks = calib.build_task_eval_chunks(
        {"doc": doc_text},
        tokenizer,
        tasks=("continue", "copy"),
        max_tokens_per_chunk=1024,
        start_token=0,
        max_total_tokens=10240,
        shift_offset=63488,
        shifted_fraction=0.25,
    )
    self.assertEqual(len(chunks), 10)
    total_scored, shifted_scored = calib.validate_eval_sample_sizes(
        chunks,
        min_eval_positions=5000,
        min_shifted_positions=1500,
    )
    self.assertGreaterEqual(total_scored, 5000)
    self.assertGreaterEqual(shifted_scored, 1500)

    # Even if raw_chunks ends with a short tail chunk (e.g. EOF), position-
    # weighted shift selection reaches >= ceil(total_scored * 0.25).
    raw_with_short_tail = [
        (f"c{i}", tuple([2] + [6] * 1023), "continue", 420) for i in range(9)
    ] + [("c9", tuple([2] + [6] * 50), "continue", 25)]
    assigned = calib._assign_shifted_offsets(  # pylint: disable=protected-access
        raw_with_short_tail, shift_offset=63488, shifted_fraction=0.25
    )
    tot = sum(c.scored_positions for c in assigned)
    sh = sum(c.scored_positions for c in assigned if c.position_offset > 0)
    self.assertGreaterEqual(sh, math.ceil(tot * 0.25))

  def test_reloaded_statistics_must_be_finite_non_negative_magnitudes(self):
    cfg, model = _make_tiny_model(seed=43)
    ckpt_dir = self.create_tempdir("magnitude_ckpt").full_path
    model.save_pretrained(ckpt_dir)
    _write_minimal_tokenizer(ckpt_dir, vocab_size=cfg.vocab_size)
    out_dir = self.create_tempdir("magnitude_out").full_path
    eval_txt = os.path.join(out_dir, "eval.txt")
    with open(eval_txt, "w", encoding="utf-8") as f:
      f.write(_sample_text_for_vocab(0, 64))
    good = {"max_abs": 2.0, "p99_9": 1.8, "p99_99": 1.9, "mse_opt": 1.7}
    inv_127 = 1.0 / 127.0

    def _write(
        name: str, table_key: str, bad_stat: str, bad_value: float
    ) -> str:
      table = {
          layer: {"k_post": dict(good), "v": dict(good)} for layer in ("2", "5")
      }
      table["2"]["v"][bad_stat] = bad_value
      payload: dict[str, Any] = {"global_layers": [2, 5], table_key: table}
      if table_key == "raw_activation_stats":
        # An equalized file keeps the per-tensor statistics for comparison.
        payload["scales"] = {"2": [inv_127, inv_127], "5": [inv_127, inv_127]}
        payload["channel_scales"] = {
            layer: {"k": [1.5] * 32, "v": [1.5] * 32} for layer in ("2", "5")
        }
      path = os.path.join(out_dir, name)
      with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f)
      return path

    # The export's loader refuses a negative or non-finite statistic. Without a
    # check, the evaluation would turn `-1` into the smallest step and score it.
    cases = (
        _write("negative.json", "activation_stats", "p99_99", -1.0),
        # Every statistic of the table counts, also one that this run does not
        # read.
        _write("negative_unused.json", "activation_stats", "p99_9", -1.0),
        _write("nan.json", "activation_stats", "max_abs", float("nan")),
        _write("inf.json", "activation_stats", "mse_opt", float("inf")),
        _write("negative_raw.json", "raw_activation_stats", "p99_99", -1.0),
    )
    for path in cases:
      for run_eval in (False, True):
        with mock.patch.object(
            calib.AutoModelForCausalLM,
            "from_pretrained",
            side_effect=AssertionError("refused before the model loads"),
        ):
          with self.assertRaisesRegex(
              ValueError, "magnitude must be finite and non-negative"
          ):
            calib.calibrate_checkpoint(
                model_path=ckpt_dir,
                load_calibration_json=path,
                output_json=os.path.join(out_dir, "out.json"),
                run_eval=run_eval,
                eval_prompts=eval_txt if run_eval else "",
                min_eval_positions=0,
                min_shifted_positions=0,
            )

  def test_raw_statistics_without_channel_scales_are_refused(self):
    cfg, model = _make_tiny_model(seed=44)
    ckpt_dir = self.create_tempdir("raw_only_ckpt").full_path
    model.save_pretrained(ckpt_dir)
    _write_minimal_tokenizer(ckpt_dir, vocab_size=cfg.vocab_size)
    out_dir = self.create_tempdir("raw_only_out").full_path
    eval_txt = os.path.join(out_dir, "eval.txt")
    with open(eval_txt, "w", encoding="utf-8") as f:
      f.write(_sample_text_for_vocab(0, 64))
    # An equalized file that lost its `channel_scales`. An export of this file
    # takes the `1/127` pairs of `scales` for every `--kv_percentile`. Scored
    # from the raw table, `mse` would be a step of `2/127`.
    stats = {"max_abs": 2.5, "p99_9": 1.8, "p99_99": 1.9, "mse_opt": 2.0}
    inv_127 = 1.0 / 127.0
    path = os.path.join(out_dir, "raw_only.json")
    with open(path, "w", encoding="utf-8") as f:
      json.dump(
          {
              "global_layers": [2, 5],
              "scales": {"2": [inv_127, inv_127], "5": [inv_127, inv_127]},
              "raw_activation_stats": {
                  layer: {"k_post": dict(stats), "v": dict(stats)}
                  for layer in ("2", "5")
              },
          },
          f,
      )
    for run_eval in (False, True):
      with mock.patch.object(
          calib.AutoModelForCausalLM,
          "from_pretrained",
          side_effect=AssertionError("refused before the model loads"),
      ):
        with self.assertRaisesRegex(
            ValueError, "'raw_activation_stats' without 'channel_scales'"
        ):
          calib.calibrate_checkpoint(
              model_path=ckpt_dir,
              load_calibration_json=path,
              output_json=os.path.join(out_dir, "out.json"),
              run_eval=run_eval,
              eval_prompts=eval_txt if run_eval else "",
              min_eval_positions=0,
              min_shifted_positions=0,
          )

  def test_shifted_offsets_select_by_scored_coverage_without_duplicates(self):
    def _assign(scored_counts, fraction, shift_offset=63488):
      # With `score_start=0` a chunk of n + 1 tokens has n scored positions.
      raw = [
          (f"c{i}", tuple([2] + [6] * n), "raw", 0)
          for i, n in enumerate(scored_counts)
      ]
      chunks = calib._assign_shifted_offsets(  # pylint: disable=protected-access
          raw, shift_offset=shift_offset, shifted_fraction=fraction
      )
      # Every chunk comes back once, in order, with its own tokens.
      self.assertEqual([c.name for c in chunks], [name for name, *_ in raw])
      self.assertEqual(
          [c.token_ids for c in chunks], [ids for _, ids, *_ in raw]
      )
      self.assertEqual(
          [c.scored_positions for c in chunks], list(scored_counts)
      )
      return [c.position_offset for c in chunks]

    # One chunk is never returned twice. With the fraction 1.0 every score is
    # shifted.
    self.assertEqual(_assign([100], 1.0), [63488])
    # One chunk cannot be split, so any positive fraction shifts all of it.
    self.assertEqual(_assign([100], 0.25), [63488])
    self.assertEqual(_assign([100], 0.0), [0])
    self.assertEqual(_assign([100], 0.25, shift_offset=0), [0])

    # Two chunks of 1,023 and 1 scored positions at 25%: the target is 256
    # shifted positions, and the last chunk alone has 1.
    self.assertEqual(_assign([1023, 1], 0.25), [63488, 63488])
    # In the other order the last chunk alone reaches the target.
    self.assertEqual(_assign([1, 1023], 0.25), [0, 63488])

    # Equal chunks: the shortest run at the end that reaches the target.
    self.assertEqual(_assign([100] * 4, 0.25), [0, 0, 0, 63488])
    self.assertEqual(_assign([100] * 4, 0.3), [0, 0, 63488, 63488])
    self.assertEqual(_assign([100] * 4, 0.5), [0, 0, 63488, 63488])
    self.assertEqual(_assign([100] * 4, 1.0), [63488] * 4)
    # The fraction 1.0 also shifts a chunk that has no scored position.
    self.assertEqual(_assign([0, 100], 1.0), [63488, 63488])

  def test_eq_eval_step_is_the_saved_gain_without_a_floor(self):
    # The export divides by the saved gain and clips at code 127. With
    # `m_v = 1e-5` and `V = 2e-5` it stores code 127 and reads back `1e-5`. A
    # floor of `MIN_KV_SCALE` on the evaluation step would store code 20 and
    # read back `2e-5`, which is another quantizer than the exported one.
    self.assertLess(1e-5 / 127.0, kv_cache_config.MIN_KV_SCALE)
    head_dim = 4
    channel_scales = {
        "2": {"k": [1e-5] * head_dim, "v": [1e-5] * head_dim},
        "5": {"k": [0.5, 2.0, 0.5, 2.0], "v": [1.5, 3.0, 4.5, 6.0]},
    }
    eq_scales = calib.eq_scales_from_channel_scales(channel_scales)
    self.assertEqual(sorted(eq_scales), [2, 5])
    for layer_key, entry in channel_scales.items():
      steps = eq_scales[int(layer_key)]
      for step, gains in zip(steps, (entry["k"], entry["v"])):
        torch.testing.assert_close(
            step,
            torch.tensor(gains, dtype=torch.float32) / 127.0,
            rtol=0.0,
            atol=0.0,
        )

    value = torch.full((1, 1, 3, head_dim), 2e-5, dtype=torch.float32)
    m_v = torch.tensor(channel_scales["2"]["v"], dtype=torch.float32)
    exported = (
        torch.clamp(torch.round(value / m_v * 127.0), -128.0, 127.0)
        / 127.0
        * m_v
    )
    evaluated = calib.fake_quantize_int8(value, eq_scales[2][1])
    torch.testing.assert_close(evaluated, exported, rtol=1e-6, atol=0.0)
    torch.testing.assert_close(
        evaluated, torch.full_like(value, 1e-5), rtol=1e-6, atol=0.0
    )

  def test_equalize_with_non_equalized_loaded_json_rejected_upfront(self):
    cfg, model = _make_tiny_model(seed=36)
    ckpt_dir = self.create_tempdir("f4_ckpt").full_path
    model.save_pretrained(ckpt_dir)
    _write_minimal_tokenizer(ckpt_dir, vocab_size=cfg.vocab_size)
    out_dir = self.create_tempdir("f4_out").full_path
    non_eq_json = os.path.join(out_dir, "plain.json")
    layer_stats = {
        "k_post": {"max_abs": 2.0, "p99_9": 1.8, "p99_99": 1.9, "mse_opt": 1.7},
        "v": {"max_abs": 1.5, "p99_9": 1.3, "p99_99": 1.4, "mse_opt": 1.2},
    }
    with open(non_eq_json, "w", encoding="utf-8") as f:
      json.dump(
          {
              "global_layers": [2, 5],
              "activation_stats": {"2": layer_stats, "5": layer_stats},
          },
          f,
      )
    eval_txt = os.path.join(out_dir, "eval.txt")
    with open(eval_txt, "w", encoding="utf-8") as f:
      f.write(_sample_text_for_vocab(0, 64))

    for run_eval in (False, True):
      with self.assertRaisesRegex(ValueError, "channel_scales"):
        calib.calibrate_checkpoint(
            model_path=ckpt_dir,
            load_calibration_json=non_eq_json,
            output_json=os.path.join(out_dir, "out.json"),
            equalize=True,
            run_eval=run_eval,
            eval_prompts=eval_txt if run_eval else "",
            eval_stats="eq" if run_eval else "mse",
            min_eval_positions=0,
            min_shifted_positions=0,
        )

  def test_reloaded_file_passes_the_export_validation(self):
    cfg, model = _make_tiny_model(seed=42)
    ckpt_dir = self.create_tempdir("reload_ckpt").full_path
    model.save_pretrained(ckpt_dir)
    _write_minimal_tokenizer(ckpt_dir, vocab_size=cfg.vocab_size)
    out_dir = self.create_tempdir("reload_out").full_path
    eval_txt = os.path.join(out_dir, "eval.txt")
    with open(eval_txt, "w", encoding="utf-8") as f:
      f.write(_sample_text_for_vocab(0, 64))
    head_dim = 32  # `global_head_dim` of the tiny model.
    inv_127 = 1.0 / 127.0

    def _write(name: str, k_vec: list[float], v_vec: list[float]) -> str:
      path = os.path.join(out_dir, name)
      with open(path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "global_layers": [2, 5],
                "scales": {"2": [inv_127, inv_127], "5": [inv_127, inv_127]},
                "channel_scales": {
                    "2": {"k": [1.5] * head_dim, "v": [1.5] * head_dim},
                    "5": {"k": k_vec, "v": v_vec},
                },
            },
            f,
        )
      return path

    def _reload(path: str, *, run_eval: bool) -> dict[str, Any]:
      return calib.calibrate_checkpoint(
          model_path=ckpt_dir,
          load_calibration_json=path,
          output_json=os.path.join(out_dir, "out.json"),
          run_eval=run_eval,
          eval_prompts=eval_txt if run_eval else "",
          min_eval_positions=0,
          min_shifted_positions=0,
      )

    # A vector of one element broadcasts over the head in the evaluation and
    # scores, and no export takes it. With the first two rotated pairs unequal
    # the export cannot fold the K gain into Q and K.
    one_element = _write("one_element.json", [1.5], [1.5])
    unequal_pair_k = [1.5] * head_dim
    unequal_pair_k[head_dim // 2] = 2.0
    unequal_pair = _write("unequal_pair.json", unequal_pair_k, [1.5] * head_dim)
    for path, regex in (
        (one_element, r"must have length 32, got 1"),
        (unequal_pair, r"unequal\s+rotated pair \(0, 16\)"),
    ):
      for run_eval in (False, True):
        with mock.patch.object(
            calib.AutoModelForCausalLM,
            "from_pretrained",
            side_effect=AssertionError("refused before the model loads"),
        ):
          with self.assertRaisesRegex(ValueError, regex) as ctx:
            _reload(path, run_eval=run_eval)
        self.assertIn("--load_calibration_json", str(ctx.exception))
        self.assertIn("--kv_scales_json", str(ctx.exception))

    # A file that the export accepts reloads as before.
    valid = _write("valid.json", [1.5] * head_dim, [2.5] * head_dim)
    result = _reload(valid, run_eval=False)
    self.assertEqual(result["channel_scales"]["5"]["v"], [2.5] * head_dim)

    # A plain file goes through the same validation, for the statistic of the
    # output scales and for each statistic that the evaluation scores. `1e41`
    # is a magnitude, and its scale is too large for float32.
    good = {"max_abs": 2.0, "p99_9": 1.8, "p99_99": 1.9, "mse_opt": 1.7}
    table = {
        layer: {"k_post": dict(good), "v": dict(good)} for layer in ("2", "5")
    }
    table["5"]["v"]["mse_opt"] = 1e41
    plain = os.path.join(out_dir, "plain_overflow.json")
    with open(plain, "w", encoding="utf-8") as f:
      json.dump({"global_layers": [2, 5], "activation_stats": table}, f)

    def _reload_plain(**kwargs: Any) -> dict[str, Any]:
      with mock.patch.object(
          calib.AutoModelForCausalLM,
          "from_pretrained",
          side_effect=AssertionError("refused before the model loads"),
      ):
        return calib.calibrate_checkpoint(
            model_path=ckpt_dir,
            load_calibration_json=plain,
            output_json=os.path.join(out_dir, "plain_out.json"),
            eval_prompts=eval_txt if kwargs.get("run_eval") else "",
            min_eval_positions=0,
            min_shifted_positions=0,
            **kwargs,
        )

    # No statistic that this run reads is `mse`.
    result = _reload_plain(percentile="p99_99")
    self.assertEqual(result["activation_stats"]["5"]["v"]["mse_opt"], 1e41)
    for kwargs in (
        dict(percentile="mse"),
        dict(run_eval=True, eval_stats="mse"),
        dict(run_eval=True, eval_stats=(), eval_variants="k:float/v:mse"),
    ):
      with self.assertRaisesRegex(ValueError, "overflows float32") as ctx:
        _reload_plain(**kwargs)
      self.assertIn("--load_calibration_json", str(ctx.exception))

  def test_model_that_no_export_takes_is_refused_before_the_model_loads(self):
    # The export refuses INT8 KV scales for a model with KV-shared layers, so a
    # calibration of that model would write a file that no export accepts.
    cfg = _make_tiny_text_config(num_kv_shared_layers=2)
    ckpt_dir = self.create_tempdir("kv_shared_ckpt").full_path
    cfg.save_pretrained(ckpt_dir)
    out_dir = self.create_tempdir("kv_shared_out").full_path
    with mock.patch.object(
        calib.AutoModelForCausalLM,
        "from_pretrained",
        side_effect=AssertionError("refused before the model loads"),
    ):
      with self.assertRaisesRegex(
          ValueError, "nothing to calibrate.*KV-shared layers"
      ):
        calib.calibrate_checkpoint(
            model_path=ckpt_dir,
            output_json=os.path.join(out_dir, "out.json"),
        )

  def test_missing_requested_eval_task_rejected_before_model_load(self):
    cfg, model = _make_tiny_model(seed=37)
    ckpt_dir = self.create_tempdir("missing_task_ckpt").full_path
    model.save_pretrained(ckpt_dir)
    _write_minimal_tokenizer(ckpt_dir, vocab_size=cfg.vocab_size)
    tok_json_path = os.path.join(ckpt_dir, "tokenizer.json")
    with open(tok_json_path, "r", encoding="utf-8") as f:
      tok_data = json.load(f)
    vocab = tok_data["model"]["vocab"]
    tok_data["pre_tokenizer"] = {"type": "WhitespaceSplit"}
    for old_tok, marker in (
        ("tok50", "<|turn>user"),
        ("tok51", "<turn|>"),
        ("tok52", "<|turn>model"),
    ):
      idx = vocab.pop(old_tok)
      vocab[marker] = idx
    with open(tok_json_path, "w", encoding="utf-8") as f:
      json.dump(tok_data, f)
    tok_cfg_path = os.path.join(ckpt_dir, "tokenizer_config.json")
    with open(tok_cfg_path, "r", encoding="utf-8") as f:
      tok_cfg = json.load(f)
    tok_cfg["chat_template"] = (
        "{{ bos_token }} "
        "{% for m in messages %}"
        "<|turn>{{ m['role'] }} {{ m['content'] }} <turn|> "
        "{% endfor %}"
        "{% if add_generation_prompt %}<|turn>model {% endif %}"
    )
    with open(tok_cfg_path, "w", encoding="utf-8") as f:
      json.dump(tok_cfg, f)

    eval_txt = os.path.join(
        self.create_tempdir("missing_task_eval").full_path, "doc.txt"
    )
    with open(eval_txt, "w", encoding="utf-8") as f:
      f.write(" ".join(f"tok{3 + (i % 40)}" for i in range(400)))
    out_json = os.path.join(
        self.create_tempdir("missing_task_out").full_path, "missing_task.json"
    )

    # A 1-chunk budget emits only `continue`, missing `copy`; must raise
    # ValueError naming `copy` BEFORE loading model weights.
    with mock.patch.object(
        calib.AutoModelForCausalLM,
        "from_pretrained",
        side_effect=AssertionError("Model must not be loaded"),
    ):
      with self.assertRaisesRegex(ValueError, "copy"):
        calib.calibrate_checkpoint(
            model_path=ckpt_dir,
            output_json=out_json,
            dtype="float32",
            device="cpu",
            prompts="builtin",
            prompts_mode="fast",
            max_calibration_tokens=32,
            max_tokens_per_prompt=48,
            equalize=True,
            run_eval=True,
            eval_prompts=eval_txt,
            eval_tasks="continue,copy",
            eval_max_tokens=48,
            min_eval_positions=0,
            min_shifted_positions=0,
        )

    # `select_best_stat` also refuses to recommend when a requested task report
    # is missing.
    perfect = calib.EvalMetrics(
        num_tokens=100,
        mean_kl=0.0,
        top1_agreement=1.0,
        float_nll=1.0,
        quant_nll=1.0,
        nll_rel_increase=0.0,
    )
    self.assertIsNone(
        calib.select_best_stat(
            {"eq": {"overall": perfect}},
            required_tasks=("continue", "copy"),
            stats_by_task={"eq": {"continue": perfect}},
            equalized=True,
        )
    )

  def test_equalize_eval_stats_default_and_per_tensor_never_recommended(self):
    cfg, model = _make_tiny_model(seed=38)
    ckpt_dir = self.create_tempdir("eq_eval_default_ckpt").full_path
    model.save_pretrained(ckpt_dir)
    _write_minimal_tokenizer(ckpt_dir, vocab_size=cfg.vocab_size)
    eval_txt = os.path.join(
        self.create_tempdir("eq_eval_default_eval").full_path, "eval.txt"
    )
    with open(eval_txt, "w", encoding="utf-8") as f:
      f.write(_sample_text_for_vocab(0, 128))
    out_dir = self.create_tempdir("eq_eval_default_out").full_path

    # 1. Default `--eval_stats` under `--equalize` is `eq` (not `mse,p99_99`).
    res_default = calib.calibrate_checkpoint(
        model_path=ckpt_dir,
        output_json=os.path.join(out_dir, "default.json"),
        dtype="float32",
        device="cpu",
        prompts="builtin",
        prompts_mode="fast",
        max_calibration_tokens=32,
        max_tokens_per_prompt=32,
        equalize=True,
        run_eval=True,
        eval_prompts=eval_txt,
        eval_max_tokens=64,
        min_eval_positions=0,
        min_shifted_positions=0,
    )
    self.assertEqual(list(res_default["eval"]["stats"].keys()), ["eq"])

    # 2. `mse,eq` reports both, and recommends ONLY `eq` (never `mse`), even if
    # `mse` had lower KL.
    res_both = calib.calibrate_checkpoint(
        model_path=ckpt_dir,
        output_json=os.path.join(out_dir, "both.json"),
        load_calibration_json=os.path.join(out_dir, "default.json"),
        dtype="float32",
        device="cpu",
        max_tokens_per_prompt=32,
        equalize=True,
        run_eval=True,
        eval_prompts=eval_txt,
        eval_max_tokens=64,
        eval_stats="mse,eq",
        min_eval_positions=0,
        min_shifted_positions=0,
    )
    self.assertEqual(sorted(res_both["eval"]["stats"].keys()), ["eq", "mse"])
    self.assertIn(res_both["eval"]["recommended_stat"], ("eq", None))

    better_mse = calib.EvalMetrics(
        num_tokens=100,
        mean_kl=0.0001,
        top1_agreement=1.0,
        float_nll=1.0,
        quant_nll=1.0,
        nll_rel_increase=0.0,
    )
    passing_eq = calib.EvalMetrics(
        num_tokens=100,
        mean_kl=0.005,
        top1_agreement=0.99,
        float_nll=1.0,
        quant_nll=1.0,
        nll_rel_increase=0.0,
    )
    self.assertEqual(
        calib.select_best_stat(
            {"mse": {"overall": better_mse}, "eq": {"overall": passing_eq}},
            max_kl=calib.EQUALIZED_GATE_MAX_KL,
            min_top1_agreement=calib.EQUALIZED_GATE_MIN_TOP1_AGREEMENT,
            equalized=True,
        ),
        "eq",
    )

    # 3. `mse` alone under `--equalize`: reported in `eval.stats`, never
    # recommended (`recommended_stat` is None) with warning logged.
    with self.assertLogs(level="WARNING") as cm:
      res_mse_only = calib.calibrate_checkpoint(
          model_path=ckpt_dir,
          output_json=os.path.join(out_dir, "mse_only.json"),
          load_calibration_json=os.path.join(out_dir, "default.json"),
          dtype="float32",
          device="cpu",
          max_tokens_per_prompt=32,
          equalize=True,
          run_eval=True,
          eval_prompts=eval_txt,
          eval_max_tokens=64,
          eval_stats="mse",
          min_eval_positions=0,
          min_shifted_positions=0,
      )
    self.assertEqual(list(res_mse_only["eval"]["stats"].keys()), ["mse"])
    self.assertIsNone(res_mse_only["eval"]["recommended_stat"])
    self.assertTrue(
        any("equalized calibration only recommends 'eq'" in m for m in cm.output),
        cm.output,
    )

    # 4. CLI main() without --eval_stats under --equalize passes eval_stats=None
    # so it defaults to `eq`.
    fv = flags.FlagValues()
    holders = calib._define_cli_flags(flag_values=fv)  # pylint: disable=protected-access
    fv([
        "calibrate_kv_int8",
        f"--model={ckpt_dir}",
        f"--output_json={os.path.join(out_dir, 'cli_default.json')}",
        f"--load_calibration_json={os.path.join(out_dir, 'default.json')}",
        "--dtype=float32",
        "--device=cpu",
        "--max_tokens_per_prompt=32",
        "--equalize",
        "--eval",
        f"--eval_prompts={eval_txt}",
        "--eval_max_tokens=64",
        "--min_eval_positions=0",
        "--min_shifted_positions=0",
    ])
    orig_flags = dict(calib._CLI_FLAGS)  # pylint: disable=protected-access
    try:
      calib._CLI_FLAGS.clear()  # pylint: disable=protected-access
      calib._CLI_FLAGS.update(holders)  # pylint: disable=protected-access
      calib.main(["calibrate_kv_int8"])
    finally:
      calib._CLI_FLAGS.clear()  # pylint: disable=protected-access
      calib._CLI_FLAGS.update(orig_flags)  # pylint: disable=protected-access
    with open(
        os.path.join(out_dir, "cli_default.json"), "r", encoding="utf-8"
    ) as f:
      cli_payload = json.load(f)
    self.assertEqual(list(cli_payload["eval"]["stats"].keys()), ["eq"])

  def test_default_rope_type_ties_all_pairs_and_rejects_unsupported(self):
    # With rope_type="default" and partial_rotary_factor=0.25, HF rotates all
    # head_dim // 2 pairs (not just the first 25%).
    cfg_default = _make_tiny_text_config(global_head_dim=512)
    cfg_default.rope_parameters = {
        "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
        "full_attention": {
            "rope_type": "default",
            "partial_rotary_factor": 0.25,
            "rope_theta": 1000000.0,
        },
    }
    self.assertEqual(calib.get_full_attention_rope_angles(cfg_default, 512), 256)

    # Pair (100, 356) lies outside the first 64 pairs; both per-channel and
    # equalization collectors must tie pair (100, 356) under rope_type="default".
    k_cmax = torch.ones(512, dtype=torch.float32)
    k_cmax[100] = 9.0
    k_cmax[356] = 2.0
    v_cmax = torch.ones(512, dtype=torch.float32)
    scales = calib.build_per_channel_kv_scales(
        {2: k_cmax}, {2: v_cmax}, cfg_default
    )
    k_scale, _ = scales[2]
    self.assertAlmostEqual(float(k_scale[100]), float(k_scale[356]), places=6)
    self.assertAlmostEqual(float(k_scale[100]), 9.0 / 127.0, places=6)

    eq_collector = calib._EqualizationStatsCollector([2], cfg_default)  # pylint: disable=protected-access
    k_sample = torch.zeros(1, 1, 2, 512, dtype=torch.float32)
    k_sample[0, 0, 0, 100] = 3.0
    k_sample[0, 0, 0, 356] = 4.0  # hypot(3, 4) = 5.0
    v_sample = torch.ones(1, 1, 2, 512, dtype=torch.float32)
    eq_collector.record(2, k_sample, v_sample)
    m_k_raw = eq_collector.k_raw_max[2]
    self.assertAlmostEqual(float(m_k_raw[100]), 5.0, places=5)
    self.assertAlmostEqual(float(m_k_raw[356]), 5.0, places=5)

    # Unsupported rope_type raises ValueError consistently.
    cfg_linear = _make_tiny_text_config(global_head_dim=512)
    cfg_linear.rope_parameters = {
        "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
        "full_attention": {
            "rope_type": "linear",
            "factor": 2.0,
            "rope_theta": 1000000.0,
        },
    }
    with self.assertRaisesRegex(ValueError, "Unsupported full_attention rope_type"):
      calib.get_full_attention_rope_angles(cfg_linear, 512)

  def test_max_calibration_tokens_caps_combined_prompts_and_text(self):
    cfg, model = _make_tiny_model(seed=45)
    ckpt_dir = self.create_tempdir("cap_ckpt").full_path
    model.save_pretrained(ckpt_dir)
    _write_minimal_tokenizer(ckpt_dir, vocab_size=cfg.vocab_size)
    out_dir = self.create_tempdir("cap_out").full_path

    cal_txt = os.path.join(out_dir, "cal.txt")
    with open(cal_txt, "w", encoding="utf-8") as f:
      f.write(_sample_text_for_vocab(2, 200))

    # Measure exact prompt-only token count with max_tokens_per_prompt=16.
    prompt_only = calib.calibrate_checkpoint(
        model_path=ckpt_dir,
        output_json=os.path.join(out_dir, "prompts_only.json"),
        dtype="float32",
        device="cpu",
        prompts="builtin",
        prompts_mode="fast",
        max_calibration_tokens=0,
        max_tokens_per_prompt=16,
    )
    prompt_tokens = prompt_only["num_calibration_tokens"]
    self.assertGreater(prompt_tokens, 20)

    # (a) Exhausted budget: max_calibration_tokens smaller than prompt tokens
    # caps prompts and skips appended text so total <= max_calibration_tokens.
    exhausted = calib.calibrate_checkpoint(
        model_path=ckpt_dir,
        output_json=os.path.join(out_dir, "exhausted.json"),
        dtype="float32",
        device="cpu",
        prompts="builtin",
        prompts_mode="fast",
        max_calibration_tokens=20,
        max_tokens_per_prompt=16,
        calibration_text=cal_txt,
        calibration_text_tokens=64,
    )
    self.assertEqual(exhausted["num_calibration_text_tokens"], 0)
    self.assertLessEqual(exhausted["num_calibration_tokens"], 20)

    # (b) Partial remaining budget: trims appended text (including BOS) to fit
    # strictly within max_calibration_tokens.
    extra_budget = 11
    partial_cap = prompt_tokens + extra_budget
    partial = calib.calibrate_checkpoint(
        model_path=ckpt_dir,
        output_json=os.path.join(out_dir, "partial.json"),
        dtype="float32",
        device="cpu",
        prompts="builtin",
        prompts_mode="fast",
        max_calibration_tokens=partial_cap,
        max_tokens_per_prompt=16,
        calibration_text=cal_txt,
        calibration_text_tokens=64,
    )
    self.assertEqual(partial["num_calibration_text_tokens"], extra_budget)
    self.assertEqual(partial["num_calibration_tokens"], partial_cap)

    # (c) max_calibration_tokens=0 is unlimited: all prompts plus requested
    # calibration_text_tokens are included.
    unlimited = calib.calibrate_checkpoint(
        model_path=ckpt_dir,
        output_json=os.path.join(out_dir, "unlimited.json"),
        dtype="float32",
        device="cpu",
        prompts="builtin",
        prompts_mode="fast",
        max_calibration_tokens=0,
        max_tokens_per_prompt=16,
        calibration_text=cal_txt,
        calibration_text_tokens=48,
    )
    self.assertEqual(unlimited["num_calibration_text_tokens"], 48)
    self.assertEqual(unlimited["num_calibration_tokens"], prompt_tokens + 48)

  def test_eval_fails_closed_when_model_skips_global_cache_hook(self):
    cfg, real_model = _make_tiny_model(seed=46)
    global_layers = calib.get_global_kv_layer_indices(cfg)
    self.assertEqual(global_layers, [2, 5])

    class _SkippingCacheModel(torch.nn.Module):
      """Dummy model that only updates layer 2 and skips global layer 5."""

      def __init__(self, inner: Any):
        super().__init__()
        self.config: Any = inner.config
        self._dummy_param = torch.nn.Parameter(torch.zeros(1))

      def forward(self, input_ids, position_ids=None, cache=None, use_cache=True):
        del position_ids, use_cache
        bsz, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
        if cache is not None:
          layer_cfg = self.config.per_layer_config[2]
          dummy_kv = torch.zeros(
              bsz,
              int(layer_cfg.num_key_value_heads),
              seq_len,
              int(layer_cfg.head_dim),
              dtype=torch.float32,
          )
          # Invoke hook on layer 2 only, intentionally skipping layer 5.
          cache.update(dummy_kv, dummy_kv, 2)
        logits = torch.zeros(
            bsz, seq_len, int(self.config.vocab_size), dtype=torch.float32
        )
        return type("_Out", (), {"logits": logits})()

    dummy_model = _SkippingCacheModel(real_model)
    chunks = [calib.EvalChunk("c0", tuple([2, 3, 4, 5, 6, 7]), 0)]
    candidate_scales = {"max": {2: (0.05, 0.05), 5: (0.05, 0.05)}}
    with self.assertRaisesRegex(
        RuntimeError, r"did not invoke the KV cache quantization hook.*\[5\]"
    ):
      calib.evaluate_fake_quant_detailed(
          dummy_model,
          chunks,
          candidate_scales,
          global_layers=global_layers,
      )


if __name__ == "__main__":
  absltest.main()
