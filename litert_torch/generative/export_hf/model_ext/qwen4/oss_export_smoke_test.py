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
"""Pure-Python OSS end-to-end smoke tests for Qwen4 `export_hf` & `export`."""

import json
import os
from typing import Any
from unittest import mock

from absl.testing import absltest
from litert_torch.generative.export_hf import export as litert_torch_export
from litert_torch.generative.export_hf.model_ext import builtin_extensions
from litert_torch.generative.export_hf.model_ext import extension as extension_lib
from litert_torch.generative.export_hf.model_ext.qwen4 import calibrate_qsa_kv_int8
from litert_torch.generative.export_hf.model_ext.qwen4 import export as qwen4_export
from litert_torch.generative.export_hf.model_ext.qwen4 import export_main
from litert_torch.generative.export_hf.model_ext.qwen4 import metadata_builder
from litert_torch.generative.export_hf.model_ext.qwen4 import modeling_qwen4_exp_static
from litert_torch.generative.export_hf.model_ext.qwen4 import patch as qwen4_patch
from litert_torch.generative.export_hf.model_ext.qwen4 import quantize_safetensor
import safetensors.torch
import torch


def _write_tiny_tokenizer(ckpt_dir: str, vocab_size: int = 128) -> None:
  """Writes a minimal HF `tokenizer.json` and `tokenizer_config.json`."""
  vocab = {f"<tok_{i}>": i for i in range(vocab_size)}
  vocab["<|endoftext|>"] = 0
  vocab["<|im_start|>"] = 1
  vocab["<|im_end|>"] = 2
  tokenizer_json = {
      "version": "1.0",
      "truncation": None,
      "padding": None,
      "added_tokens": [
          {
              "id": 0,
              "content": "<|endoftext|>",
              "single_word": False,
              "lstrip": False,
              "rstrip": False,
              "normalized": False,
              "special": True,
          },
          {
              "id": 1,
              "content": "<|im_start|>",
              "single_word": False,
              "lstrip": False,
              "rstrip": False,
              "normalized": False,
              "special": True,
          },
          {
              "id": 2,
              "content": "<|im_end|>",
              "single_word": False,
              "lstrip": False,
              "rstrip": False,
              "normalized": False,
              "special": True,
          },
      ],
      "normalizer": None,
      "pre_tokenizer": {"type": "Whitespace"},
      "post_processor": None,
      "decoder": None,
      "model": {
          "type": "WordLevel",
          "vocab": vocab,
          "unk_token": "<|endoftext|>",
      },
  }
  with open(os.path.join(ckpt_dir, "tokenizer.json"), "w") as f:
    json.dump(tokenizer_json, f)
  with open(os.path.join(ckpt_dir, "tokenizer_config.json"), "w") as f:
    json.dump(
        {
            "tokenizer_class": "PreTrainedTokenizerFast",
            "bos_token": "<|im_start|>",
            "eos_token": "<|im_end|>",
            "pad_token": "<|endoftext|>",
        },
        f,
    )


def _write_tiny_qwen4_checkpoint(ckpt_dir: str) -> dict[str, Any]:
  """Writes a tiny 2-layer dense BF16 Qwen4 checkpoint (GDN + QSA)."""
  qwen4_patch.ensure_hf_qwen4_exp_compat()
  cfg_dict: dict[str, Any] = {
      "architectures": ["Qwen4MoeForCausalLM"],
      "model_type": "qwen4_moe_text",
      "vocab_size": 128,
      "hidden_size": 64,
      "intermediate_size": 128,
      "moe_intermediate_size": 64,
      "shared_expert_intermediate_size": 64,
      "num_hidden_layers": 2,
      "layer_types": ["linear_attention", "indexed_attention"],
      "num_attention_heads": 2,
      "num_key_value_heads": 1,
      "head_dim": 32,
      "linear_num_key_heads": 2,
      "linear_num_value_heads": 2,
      "linear_key_head_dim": 32,
      "linear_value_head_dim": 32,
      "linear_conv_kernel_dim": 4,
      "output_gate_type": "silu",
      "number_of_conv_states": 1,
      "hc_count": 2,
      "hc_lowrank": 32,
      "indexer_n_heads": 2,
      "indexer_kv_heads": 1,
      "indexer_head_dim": 32,
      "indexer_budget": 16,
      "indexer_compress_ratio": 4,
      "num_experts": 0,
      "num_experts_per_tok": 0,
      "rms_norm_eps": 1e-6,
      "pad_token_id": 0,
      "eos_token_id": 2,
      "tie_word_embeddings": False,
      "rope_parameters": {
          "rope_type": "default",
          "rope_theta": 10000.0,
          "partial_rotary_factor": 0.5,
      },
  }
  cfg = modeling_qwen4_exp_static.Qwen4ExpTextConfig.from_dict(cfg_dict)
  torch.manual_seed(0)
  model = modeling_qwen4_exp_static.Qwen4ExpStaticForCausalLM(cfg).eval()
  state = {
      k: v.detach().to(torch.bfloat16).contiguous()
      for k, v in model.state_dict().items()
      if not k.endswith("inv_freq")
  }
  os.makedirs(ckpt_dir, exist_ok=True)
  with open(os.path.join(ckpt_dir, "config.json"), "w") as f:
    json.dump(cfg_dict, f)
  safetensors.torch.save_file(
      state, os.path.join(ckpt_dir, "model-00001-of-00001.safetensors")
  )
  with open(os.path.join(ckpt_dir, "model.safetensors.index.json"), "w") as f:
    json.dump(
        {
            "metadata": {},
            "weight_map": {
                k: "model-00001-of-00001.safetensors" for k in state
            },
        },
        f,
    )
  _write_tiny_tokenizer(ckpt_dir, vocab_size=cfg_dict["vocab_size"])
  return cfg_dict


class Qwen4OssExportSmokeTest(absltest.TestCase):

  def test_cli_modules_coexist_without_duplicate_flag_errors(self):
    # Importing all exported Qwen4 CLI modules together in one process (as OSS
    # pytest collection does) must not collide on absl.flags registrations.
    self.assertIsNotNone(calibrate_qsa_kv_int8)
    self.assertIsNotNone(qwen4_export)
    self.assertIsNotNone(export_main)
    self.assertIsNotNone(quantize_safetensor)

  def test_canonical_metadata_raises_when_missing_if_qwen4_proto_exists(self):
    if not hasattr(metadata_builder.llm_model_type_pb2, "Qwen4"):
      self.skipTest("Installed llm_model_type_pb2 predates Qwen4.")
    canonical = metadata_builder.load_canonical_qwen4_llm_metadata()
    self.assertIsNotNone(canonical)
    with mock.patch.object(
        metadata_builder,
        "_canonical_metadata_candidates",
        return_value=["/nonexistent/LlmMetadataProto.pbtext"],
    ):
      with self.assertRaises(FileNotFoundError):
        metadata_builder.load_canonical_qwen4_llm_metadata()

  def test_get_export_defaults_prequant_detection(self):
    ext = builtin_extensions.Qwen4ExpExtension()
    litert_qcfg = {
        "quant_method": "litert_quant",
        "modules": {
            "model.embed_tokens": {"kind": "blockwise_embedding"},
        },
    }

    # Top-level `quantization_config` enables V2 and skips post-conversion PTQ.
    top_defaults = ext.get_export_defaults(
        {"model_type": "qwen4_moe", "quantization_config": litert_qcfg}
    )
    self.assertTrue(top_defaults.export_kwargs["use_v2"])
    self.assertIsNone(top_defaults.export_kwargs["quantization_recipe"])

    # Nested `text_config.quantization_config` is also detected.
    nested_defaults = ext.get_export_defaults({
        "model_type": "qwen4_moe",
        "text_config": {"quantization_config": litert_qcfg},
    })
    self.assertTrue(nested_defaults.export_kwargs["use_v2"])
    self.assertIsNone(nested_defaults.export_kwargs["quantization_recipe"])

    # Unsupported (e.g. fp8) and non-mapping configs do NOT trigger prequant
    # auto-skip; they keep the default PTQ recipe.
    for bad_qcfg in ({"quant_method": "fp8"}, "litert_quant", [], None):
      with self.subTest(quantization_config=bad_qcfg):
        defaults = ext.get_export_defaults(
            {"model_type": "qwen4_moe", "quantization_config": bad_qcfg}
        )
        self.assertIsNotNone(defaults.export_kwargs["quantization_recipe"])
        self.assertNotIn("use_v2", defaults.export_kwargs)

  def test_builtin_extensions_registers_qwen4_aliases(self):
    self.assertTrue(hasattr(builtin_extensions, "Qwen4ExpExtension"))
    for alias in (
        "qwen4",
        "qwen4_text",
        "qwen4_moe",
        "qwen4_moe_text",
        "qwen4_exp",
        "qwen4_exp_text",
    ):
      ext = extension_lib.get_model_extension(alias)
      self.assertIsInstance(ext, builtin_extensions.Qwen4ExpExtension, alias)

  def test_generic_export_hf_bf16_and_pure_python_prequant_end_to_end(self):
    bf16_dir = self.create_tempdir("tiny_qwen4_bf16").full_path
    prequant_dir = self.create_tempdir("tiny_qwen4_prequant").full_path
    bf16_out_dir = self.create_tempdir("out_bf16").full_path
    prequant_out_dir = self.create_tempdir("out_prequant").full_path

    _write_tiny_qwen4_checkpoint(bf16_dir)

    # 1. Generic `export_hf.export` on BF16 checkpoint with zero custom CLI /
    #    zero `extension_modules` argument.
    litert_torch_export.export(
        model=bf16_dir,
        output_dir=bf16_out_dir,
        prefill_lengths=[4],
        cache_length=16,
        quantization_recipe=None,
        use_v2=True,
    )
    self.assertTrue(
        os.path.isfile(os.path.join(bf16_out_dir, "model.litertlm"))
    )

    # 2. Pure-Python OCTAV pre-quantization (no `fast_octav_quant` C++ ext).
    with mock.patch.object(quantize_safetensor, "fast_octav_quant", None):
      quantize_safetensor.export_octav_checkpoint(
          bf16_dir, prequant_dir, recipe_mode="rc_b32", jobs=1
      )
    with open(os.path.join(prequant_dir, "config.json")) as f:
      prequant_cfg = json.load(f)
    self.assertEqual(
        prequant_cfg["quantization_config"]["quant_method"], "litert_quant"
    )

    # 3. Generic `export_hf.export` on pre-quantized `litert_quant` checkpoint
    #    auto-skips post-conversion quantization with zero custom CLI.
    plan = litert_torch_export.export(
        model=prequant_dir,
        output_dir=prequant_out_dir,
        prefill_lengths=[4],
        cache_length=16,
    )
    self.assertTrue(plan.export_kwargs["use_v2"])
    self.assertIsNone(plan.export_kwargs["quantization_recipe"])
    self.assertTrue(
        os.path.isfile(os.path.join(prequant_out_dir, "model.litertlm"))
    )

    # 4. Explicit caller overrides take precedence over pre-quant defaults.
    override_plan = litert_torch_export.export(
        model=prequant_dir,
        output_dir=prequant_out_dir,
        prefill_lengths=[4],
        cache_length=16,
        quantization_recipe="dynamic_wi8_afp32",
        dry_run=True,
    )
    self.assertEqual(
        override_plan.export_kwargs["quantization_recipe"],
        "dynamic_wi8_afp32",
    )


if __name__ == "__main__":
  absltest.main()
