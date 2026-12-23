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
"""Tests for Qwen4 export presets and quantization recipe files."""

import json
import os
import re
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
from litert_quantizer import recipe_manager
from litert_torch.generative.export_hf.model_ext.qwen4 import export_main as qwen4_export_main
from litert_torch.generative.export_hf.model_ext.qwen4 import presets as qwen4_presets


def _load_recipe(alias: str) -> list[dict[str, Any]]:
  path = qwen4_export_main.resolve_recipe(alias)
  assert path is not None and os.path.isfile(path), alias
  with open(path) as f:
    return json.load(f)


def _bits_for(recipe: list[dict[str, Any]], name: str, op: str) -> int:
  """Returns the weight bits the last matching rule assigns (last wins)."""
  bits = None
  for rule in recipe:
    regex = str(rule["regex"])
    rule_op = str(rule["operation"])
    if rule_op not in ("*", op):
      continue
    if re.search(regex, name):
      bits = rule["op_config"]["weight_tensor_config"]["num_bits"]
  assert bits is not None, (name, op)
  return int(bits)


class PresetsTest(parameterized.TestCase):

  @parameterized.parameters(
      ("35b_moe_ple_qsa256k_m48h4", "recipe_m48h4_moe.json"),
      ("35b_moe_ple_qsa256k_m48h8", "recipe_m48h8_moe.json"),
      ("35b_moe_ple_qsa4k_m48h4", "recipe_m48h4_moe.json"),
      ("35b_moe_ple_qsa4k_m48h8", "recipe_m48h8_moe.json"),
  )
  def test_preset_resolves_recipe(self, preset_name, recipe_file):
    kwargs = qwen4_export_main.build_export_kwargs(
        {
            "preset": preset_name,
            "model_dir": "/tmp/qwen4_ckpt",
            "dry_run": True,
        },
        present_flags={"preset", "model_dir", "dry_run"},
    )
    preset = qwen4_presets.resolve_preset(preset_name)
    self.assertEqual(kwargs["model"], "/tmp/qwen4_ckpt")
    self.assertNotIn("model_dir", preset.flag_overrides)
    self.assertTrue(kwargs["quantization_recipe"].endswith(recipe_file))
    self.assertTrue(os.path.isfile(kwargs["quantization_recipe"]))
    self.assertTrue(kwargs["use_qsa_composites"])
    if "256k" in preset_name:
      self.assertTrue(kwargs["enable_qsa_indexer"])
      self.assertEqual(
          kwargs["qsa_dynamic_blocks"], qwen4_presets.QSA_256K_DYNAMIC_BLOCKS
      )
    else:
      self.assertFalse(kwargs.get("qsa_dynamic_blocks"))
    if preset_name.startswith("35b"):
      self.assertIs(preset.flag_overrides["externalize_moe_weights"], False)

  def test_no_moe_preset_claims_non_ple(self):
    # All 35B MoE checkpoints have PLE (`ple_layer_ids=[2]`).
    for name, preset in qwen4_presets.EXPORT_PRESETS.items():
      if name.startswith("35b_moe"):
        self.assertIn("_ple_", name)
        self.assertIn("PLE", preset.description)

  def test_m48h8_moe_keeps_head_and_embedding_int8(self):
    h4 = _load_recipe("m48h4_moe")
    h8 = _load_recipe("m48h8_moe")
    head = "model.decode_logits_output.weight"
    self.assertEqual(_bits_for(h4, head, "FULLY_CONNECTED"), 4)
    self.assertEqual(_bits_for(h8, head, "FULLY_CONNECTED"), 8)
    self.assertEqual(_bits_for(h4, "embed_tokens", "EMBEDDING_LOOKUP"), 4)
    self.assertEqual(_bits_for(h8, "embed_tokens", "EMBEDDING_LOOKUP"), 8)
    # Everything else is identical: MLP 4-bit b32, experts 4-bit, rest INT8.
    for recipe in (h4, h8):
      self.assertEqual(
          _bits_for(recipe, "layers.3.mlp.gate_up_proj", "FULLY_CONNECTED"), 4
      )
      self.assertEqual(_bits_for(recipe, "experts", "CUSTOM_OP"), 4)
      self.assertEqual(
          _bits_for(recipe, "layers.3.attn.q_proj", "FULLY_CONNECTED"), 8
      )
    self.assertEqual(h8, h4[:3])

  @parameterized.parameters(
      (
          "35b_moe_ple_qsa256k_cw_b32",
          None,
          "recipe_35b_moe_cw_b32.json",
          False,
          8,
          8,
      ),
      (
          None,
          "cw_h256_moe",
          "recipe_35b_moe_cw_h256.json",
          True,
          8,
          8,
      ),
      (
          None,
          "cw_h256_moe_ultra",
          "recipe_35b_moe_cw_h256_ultra.json",
          True,
          4,
          4,
      ),
  )
  def test_35b_moe_cw_presets_and_recipes(
      self,
      preset_name,
      recipe_alias,
      recipe_file,
      expect_two_pass,
      expected_head_bits,
      expected_shared_bits,
  ):
    if preset_name is not None:
      kwargs = qwen4_export_main.build_export_kwargs(
          {
              "preset": preset_name,
              "model_dir": "/tmp/qwen4_35b_moe",
              "dry_run": True,
          },
          present_flags={"preset", "model_dir", "dry_run"},
      )
    else:
      kwargs = qwen4_export_main.build_export_kwargs(
          {
              "preset": "",
              "model_dir": "/tmp/qwen4_35b_moe",
              "recipe": recipe_alias,
              "dry_run": True,
          },
          present_flags={"model_dir", "recipe", "dry_run"},
      )
    quant_recipe = kwargs["quantization_recipe"]
    if expect_two_pass:
      parts = quant_recipe.split(",")
      self.assertLen(parts, 2)
      recipe_path, second_pass = parts
      self.assertEqual(second_pass, "dynamic_wi8_afp32")
    else:
      self.assertNotIn(",", quant_recipe)
      recipe_path = quant_recipe
    self.assertTrue(recipe_path.endswith(recipe_file))
    self.assertTrue(os.path.isfile(recipe_path))
    with open(recipe_path) as f:
      recipe = json.load(f)
    # Validate the full recipe schema & op/algorithm registrations in
    # litert_quantizer (including CUSTOM_OP + OCTAV).
    rm = recipe_manager.RecipeManager()
    rm.load_quantization_recipe(recipe)
    self.assertEqual(_bits_for(recipe, "experts", "CUSTOM_OP"), 4)
    self.assertEqual(
        _bits_for(recipe, "layers.0.linear_attn.in_proj_qkv", "FULLY_CONNECTED"),
        4,
    )
    self.assertEqual(
        _bits_for(recipe, "layers.3.self_attn.qkv_proj", "FULLY_CONNECTED"), 4
    )
    self.assertEqual(
        _bits_for(recipe, "layers.3.self_attn.o_proj", "FULLY_CONNECTED"), 4
    )
    self.assertEqual(
        _bits_for(
            recipe, "layers.0.attn_hc.input_mix_weight_down;", "FULLY_CONNECTED"
        ),
        4,
    )
    self.assertEqual(
        _bits_for(
            recipe, "layers.0.attn_hc.input_mix_down_inject;", "FULLY_CONNECTED"
        ),
        4,
    )
    self.assertEqual(
        _bits_for(
            recipe,
            "layers.0.mlp.shared_expert.gate_proj",
            "FULLY_CONNECTED",
        ),
        expected_shared_bits,
    )
    self.assertEqual(
        _bits_for(recipe, "layers.0.mlp.gate.weight", "FULLY_CONNECTED"), 8
    )
    self.assertEqual(
        _bits_for(
            recipe, "model.decode_logits_output.weight", "FULLY_CONNECTED"
        ),
        expected_head_bits,
    )
    self.assertEqual(_bits_for(recipe, "embed_tokens", "EMBEDDING_LOOKUP"), 4)

  @parameterized.parameters(
      ("35b_moe_vl_ple_qsa256k_cw_b32", "recipe_35b_moe_cw_b32.json"),
      ("35b_moe_vl_ple_qsa256k_m48h8", "recipe_m48h8_moe.json"),
  )
  def test_35b_moe_vl_presets(self, preset_name, recipe_file):
    kwargs = qwen4_export_main.build_export_kwargs(
        {
            "preset": preset_name,
            "model_dir": "/tmp/qwen4_35b_moe_vl",
            "dry_run": True,
        },
        present_flags={"preset", "model_dir", "dry_run"},
    )
    preset = qwen4_presets.resolve_preset(preset_name)
    self.assertEqual(kwargs["model"], "/tmp/qwen4_35b_moe_vl")
    self.assertTrue(kwargs["export_vision_encoder"])
    self.assertEqual(kwargs["vision_image_size"], 768)
    self.assertTrue(kwargs["enable_qsa_indexer"])
    self.assertEqual(
        kwargs["qsa_dynamic_blocks"], qwen4_presets.QSA_256K_DYNAMIC_BLOCKS
    )
    self.assertIs(preset.flag_overrides["externalize_moe_weights"], False)
    quant_recipe = kwargs["quantization_recipe"]
    self.assertNotIn(",", quant_recipe)
    self.assertTrue(quant_recipe.endswith(recipe_file))
    self.assertTrue(os.path.isfile(quant_recipe))
    # The exporter's dynamic-QSA default context.
    self.assertIsNone(kwargs["llm_metadata_max_num_tokens_override"])

  def test_35b_moe_vl_qsa1m_rc_preset(self):
    preset_name = "35b_moe_vl_ple_qsa1m_rc"
    kwargs = qwen4_export_main.build_export_kwargs(
        {
            "preset": preset_name,
            "model_dir": "/tmp/qwen4_35b_moe_vl",
            "dry_run": True,
        },
        present_flags={"preset", "model_dir", "dry_run"},
    )
    preset = qwen4_presets.resolve_preset(preset_name)
    self.assertEqual(kwargs["model"], "/tmp/qwen4_35b_moe_vl")
    self.assertTrue(kwargs["export_vision_encoder"])
    self.assertEqual(kwargs["vision_image_size"], 768)
    self.assertTrue(kwargs["enable_qsa_indexer"])
    self.assertTrue(kwargs["use_qsa_composites"])
    self.assertEqual(
        kwargs["qsa_dynamic_blocks"], qwen4_presets.QSA_1M_DYNAMIC_BLOCKS
    )
    self.assertEqual(kwargs["llm_metadata_max_num_tokens_override"], 262144)
    self.assertTrue(kwargs["ple_lookup_on_cpu"])
    self.assertTrue(kwargs["externalize_embedder"])
    self.assertTrue(kwargs["fuse_hc_down_inject"])
    self.assertFalse(kwargs.get("use_hc_composites", False))
    self.assertTrue(kwargs["pre_flatten_moe_experts"])
    self.assertIs(preset.flag_overrides["externalize_moe_weights"], False)
    # Single pass fallback for float checkpoints (pre-quantized RC exports pass
    # `--recipe=none`).
    quant_recipe = kwargs["quantization_recipe"]
    self.assertNotIn(",", quant_recipe)
    self.assertTrue(quant_recipe.endswith("recipe_35b_moe_cw_b32.json"))
    self.assertTrue(os.path.isfile(quant_recipe))

    # Pre-quantized RC workflow (`quantize_safetensor --recipe_mode=rc_b32`
    # followed by `--model_dir=<prequant> --recipe=none`) skips post-conversion
    # quantization while preserving the 256K default context override.
    prequant_kwargs = qwen4_export_main.build_export_kwargs(
        {
            "preset": preset_name,
            "model_dir": "/tmp/qwen4_35b_prequant",
            "recipe": "none",
            "dry_run": True,
        },
        present_flags={"preset", "model_dir", "recipe", "dry_run"},
    )
    self.assertEqual(prequant_kwargs["model"], "/tmp/qwen4_35b_prequant")
    self.assertIsNone(prequant_kwargs["quantization_recipe"])
    self.assertEqual(
        prequant_kwargs["llm_metadata_max_num_tokens_override"], 262144
    )


if __name__ == "__main__":
  absltest.main()
