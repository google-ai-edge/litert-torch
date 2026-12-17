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
"""Tests for quantization recipes and utilities."""

import json
import os
import tempfile
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import litert_torch
from litert_torch.generative.export_hf.core import quantization
from litert_torch.generative.layers import moe
import torch

from litert_quantizer import qtyping
from litert_quantizer import recipe as recipe_lib
from litert_quantizer import recipe_manager

_TFLOpName = recipe_lib.TFLOperationName
_QuantGranularity = recipe_lib.QuantGranularity
# Op output names from a Qwen3.5 `export_hf` model, with the Python module
# paths before each class name dropped.
_QWEN3_5_LAYER = (
    "Qwen3_5StaticModel_model/Qwen3_5StaticDecoderLayer_{layer}/{module}/"
    "torch.nn.modules.linear.Linear_{proj};1"
)
_QWEN3_5_MLP = "FusedQwen3_5MLP_mlp"
_QWEN3_5_GDN = "Qwen3_5StaticGatedDeltaNet_linear_attn"
_QWEN3_5_ATTN = "FusedQwen3_5Attention_self_attn"


class QuantizationTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("none_obj", None),
      ("empty", ""),
      ("none_str", "none"),
      ("null_str", "null"),
      ("false_str", "false"),
      ("upper_none", "NONE"),
  )
  def test_maybe_quantize_model_disabled_returns_original_path(self, recipe):
    self.assertEqual(
        quantization.maybe_quantize_model("/tmp/model.tflite", recipe),
        "/tmp/model.tflite",
    )

  def test_normalize_quant_recipe_and_is_quant_disabled(self):
    for disabled in (
        None,
        False,
        "",
        "  ",
        "none",
        "NONE",
        "null",
        "false",
        "none, null",
    ):
      self.assertIsNone(quantization.normalize_quant_recipe(disabled))
      self.assertTrue(quantization.is_quant_disabled(disabled))
    self.assertEqual(
        quantization.normalize_quant_recipe(
            " dynamic_wi8_afp32 , dynamic_wi4b32_afp32 "
        ),
        "dynamic_wi8_afp32,dynamic_wi4b32_afp32",
    )
    self.assertEqual(
        quantization.normalize_quant_recipe("none, dynamic_wi8_afp32, null"),
        "dynamic_wi8_afp32",
    )
    self.assertFalse(quantization.is_quant_disabled("dynamic_wi8_afp32"))

  @parameterized.named_parameters(
      ("cleanup", False),
      ("keep_temporary_files", True),
  )
  def test_quantize_and_cleanup_multi_pass_and_output_move(
      self, keep_temporary_files
  ):
    with tempfile.TemporaryDirectory() as tmp:
      fp32 = os.path.join(tmp, "sub_fp32.tflite")
      with open(fp32, "wb") as f:
        f.write(b"fp32")
      pass1 = os.path.join(tmp, "sub_p1.tflite")
      pass2 = os.path.join(tmp, "sub_p2.tflite")
      final_bin = os.path.join(tmp, "nested", "sub.bin")

      def fake_quantize(in_path: str, recipe: str | None) -> str:
        out = pass1 if recipe == "r1" else pass2
        with open(out, "wb") as f:
          f.write(f"{os.path.basename(in_path)}->{recipe}".encode())
        return out

      with mock.patch.object(
          quantization, "maybe_quantize_model", side_effect=fake_quantize
      ):
        result = quantization.quantize_and_cleanup(
            fp32,
            "r1, r2",
            keep_temporary_files=keep_temporary_files,
            output_path=final_bin,
        )

      self.assertEqual(result, final_bin)
      self.assertTrue(os.path.isfile(final_bin))
      self.assertEqual(os.path.exists(fp32), keep_temporary_files)
      self.assertEqual(os.path.exists(pass1), keep_temporary_files)
      self.assertFalse(os.path.exists(pass2))

  @parameterized.named_parameters(
      ("gc_enabled", True),
      ("gc_disabled", False),
  )
  def test_quantize_and_cleanup_disabled_recipe_gc(self, run_gc):
    with tempfile.TemporaryDirectory() as tmp:
      fp32 = os.path.join(tmp, "sub_fp32.tflite")
      with open(fp32, "wb") as f:
        f.write(b"fp32")
      with mock.patch.object(quantization.gc, "collect") as mock_gc:
        result = quantization.quantize_and_cleanup(fp32, "none", run_gc=run_gc)
      self.assertEqual(result, fp32)
      self.assertEqual(mock_gc.call_count, 1 if run_gc else 0)

  @parameterized.named_parameters(
      ("dynamic_wi8_emb4_afp32", "dynamic_wi8_emb4_afp32"),
      (
          "dynamic_fc_weight_only_conv_wi8_afp32",
          "dynamic_fc_weight_only_conv_wi8_afp32",
      ),
      ("dynamic_wi4b32_octav_afp32", "dynamic_wi4b32_octav_afp32"),
      ("gemma4_mixed48_b32_octav", "gemma4_mixed48_b32_octav"),
      ("qwen3_5_mixed48_b32", "qwen3_5_mixed48_b32"),
      ("qwen3_5_mixed48_h1024", "qwen3_5_mixed48_h1024"),
      ("dynamic_wi8_moe_afp32", "dynamic_wi8_moe_afp32"),
      ("dynamic_wi4_moe_afp32", "dynamic_wi4_moe_afp32"),
      ("dynamic_wi4b32_moe_afp32", "dynamic_wi4b32_moe_afp32"),
  )
  def test_local_quantization_recipes_are_valid(self, recipe_name):
    self.assertIn(recipe_name, quantization._LOCAL_QUANTIZATION_RECIPES)
    recipe = quantization._LOCAL_QUANTIZATION_RECIPES[recipe_name]()
    self.assertNotEmpty(recipe)
    rp_manager = recipe_manager.RecipeManager()
    rp_manager.load_quantization_recipe(recipe)
    self.assertNotEmpty(rp_manager.get_quantization_recipe())

  @parameterized.named_parameters(
      (
          "wi8_moe",
          "dynamic_wi8_moe_afp32",
          8,
          qtyping.QuantGranularity.CHANNELWISE,
      ),
      (
          "wi4_moe",
          "dynamic_wi4_moe_afp32",
          4,
          qtyping.QuantGranularity.CHANNELWISE,
      ),
      (
          "wi4b32_moe",
          "dynamic_wi4b32_moe_afp32",
          4,
          qtyping.QuantGranularity.BLOCKWISE_32,
      ),
  )
  def test_moe_recipes_quantize_moe_custom_op_model(
      self, recipe_name, expected_bits, expected_granularity
  ):
    rp_manager = recipe_manager.RecipeManager()
    rp_manager.load_quantization_recipe(
        quantization._LOCAL_QUANTIZATION_RECIPES[recipe_name]()
    )
    algo_key, op_cfg = rp_manager.get_quantization_configs(
        recipe_lib.TFLOperationName.CUSTOM_OP, "moe_layer"
    )
    self.assertEqual(algo_key, recipe_lib.AlgorithmName.MIN_MAX_UNIFORM_QUANT)
    self.assertIsNotNone(op_cfg.weight_tensor_config)
    assert op_cfg.weight_tensor_config is not None
    self.assertEqual(op_cfg.weight_tensor_config.num_bits, expected_bits)
    self.assertEqual(
        op_cfg.weight_tensor_config.granularity, expected_granularity
    )
    self.assertEqual(op_cfg.weight_tensor_config.quantized_dimensions, (0, 1))

    class _TinyMoeModule(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(32, 32, bias=False)
        self.register_buffer(
            "gate_w", moe.flatten_expert_weight(torch.randn(2, 64, 32))
        )
        self.register_buffer(
            "ff1_w", moe.flatten_expert_weight(torch.randn(2, 64, 32))
        )
        self.register_buffer(
            "down_w", moe.flatten_expert_weight(torch.randn(2, 32, 64))
        )
        self.register_buffer("expert_scale", torch.ones(1, 1, 1, 2))

      def forward(self, x, top_w, top_idx):
        h = self.proj(x)
        return moe.moe_experts(
            h,
            top_w,
            top_idx,
            self.gate_w,
            self.ff1_w,
            self.down_w,
            self.expert_scale,
            num_experts=2,
            num_active_experts=2,
            model_dim=32,
            hidden_dim=64,
        )

    torch.manual_seed(0)
    module = _TinyMoeModule().eval()
    sample_x = torch.randn(1, 2, 32)
    sample_w = torch.full((1, 2, 2), 0.5, dtype=torch.float32)
    sample_idx = torch.tensor([[[0, 1], [1, 0]]], dtype=torch.int32)
    edge_model = litert_torch.convert(module, (sample_x, sample_w, sample_idx))
    float_path = os.path.join(
        self.create_tempdir().full_path, f"tiny_{recipe_name}.tflite"
    )
    edge_model.export(float_path)
    quantized_path = quantization.quantize_model(float_path, recipe_name)
    self.assertTrue(os.path.exists(quantized_path))
    self.assertGreater(os.path.getsize(quantized_path), 0)

  def test_octav_recipes_configure_octav_algorithm_on_fc(self):
    wi4_octav = quantization._dynamic_wi4b32_octav_afp32()
    fc_rules = [
        r
        for r in wi4_octav
        if r.get("operation") == recipe_lib.TFLOperationName.FULLY_CONNECTED
    ]
    self.assertNotEmpty(fc_rules)
    self.assertEqual(
        fc_rules[-1]["algorithm_key"], recipe_lib.AlgorithmName.OCTAV
    )

    mixed48_octav = quantization._gemma4_mixed48_b32_octav()
    per_layer_rules = [
        r for r in mixed48_octav if r.get("regex") == "per_layer"
    ]
    self.assertLen(per_layer_rules, 1)
    self.assertEqual(
        per_layer_rules[0]["algorithm_key"], recipe_lib.AlgorithmName.OCTAV
    )
    self.assertEqual(
        per_layer_rules[0]["operation"],
        recipe_lib.TFLOperationName.FULLY_CONNECTED,
    )
    self.assertEqual(
        per_layer_rules[0]["op_config"]["weight_tensor_config"]["num_bits"], 8
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="embedding",
          op_name=_TFLOpName.EMBEDDING_LOOKUP,
          scope=(
              "Qwen3_5StaticModel_model/"
              "torch.nn.modules.sparse.Embedding_embed_tokens;1"
          ),
          num_bits=4,
          granularity=_QuantGranularity.BLOCKWISE_32,
      ),
      dict(
          testcase_name="lm_head",
          op_name=_TFLOpName.FULLY_CONNECTED,
          scope="decode_logits_output",
          num_bits=4,
          granularity=_QuantGranularity.BLOCKWISE_32,
      ),
      dict(
          testcase_name="down_proj_first_layer",
          op_name=_TFLOpName.FULLY_CONNECTED,
          scope=_QWEN3_5_LAYER.format(
              layer=0, module=_QWEN3_5_MLP, proj="down_proj"
          ),
          num_bits=8,
          granularity=_QuantGranularity.CHANNELWISE,
      ),
      dict(
          testcase_name="down_proj_last_layer",
          op_name=_TFLOpName.FULLY_CONNECTED,
          scope=_QWEN3_5_LAYER.format(
              layer=23, module=_QWEN3_5_MLP, proj="down_proj"
          ),
          num_bits=8,
          granularity=_QuantGranularity.CHANNELWISE,
      ),
      dict(
          testcase_name="gated_delta_net_out_proj",
          op_name=_TFLOpName.FULLY_CONNECTED,
          scope=_QWEN3_5_LAYER.format(
              layer=8, module=_QWEN3_5_GDN, proj="out_proj"
          ),
          num_bits=8,
          granularity=_QuantGranularity.CHANNELWISE,
      ),
      dict(
          testcase_name="attention_o_proj",
          op_name=_TFLOpName.FULLY_CONNECTED,
          scope=_QWEN3_5_LAYER.format(
              layer=3, module=_QWEN3_5_ATTN, proj="o_proj"
          ),
          num_bits=8,
          granularity=_QuantGranularity.CHANNELWISE,
      ),
      dict(
          testcase_name="mlp_gate_up_proj",
          op_name=_TFLOpName.FULLY_CONNECTED,
          scope=_QWEN3_5_LAYER.format(
              layer=0, module=_QWEN3_5_MLP, proj="gate_up_proj"
          ),
          num_bits=4,
          granularity=_QuantGranularity.BLOCKWISE_32,
      ),
      dict(
          testcase_name="gated_delta_net_in_proj_qkv",
          op_name=_TFLOpName.FULLY_CONNECTED,
          scope=_QWEN3_5_LAYER.format(
              layer=0, module=_QWEN3_5_GDN, proj="in_proj_qkv"
          ),
          num_bits=4,
          granularity=_QuantGranularity.BLOCKWISE_32,
      ),
      dict(
          testcase_name="attention_qkv_proj",
          op_name=_TFLOpName.FULLY_CONNECTED,
          scope=_QWEN3_5_LAYER.format(
              layer=3, module=_QWEN3_5_ATTN, proj="qkv_proj"
          ),
          num_bits=4,
          granularity=_QuantGranularity.BLOCKWISE_32,
      ),
  )
  def test_qwen3_5_mixed48_b32_weight_configs(
      self, op_name, scope, num_bits, granularity
  ):
    rp_manager = recipe_manager.RecipeManager()
    rp_manager.load_quantization_recipe(quantization._qwen3_5_mixed48_b32())

    _, op_config = rp_manager.get_quantization_configs(op_name, scope)

    weight_config = op_config.weight_tensor_config
    self.assertIsNotNone(weight_config)
    self.assertEqual(weight_config.num_bits, num_bits)
    self.assertEqual(weight_config.granularity, granularity)
    self.assertTrue(weight_config.symmetric)

  @parameterized.named_parameters(
      dict(
          testcase_name="embedding",
          op_name=_TFLOpName.EMBEDDING_LOOKUP,
          scope=(
              "Qwen3_5StaticModel_model/"
              "torch.nn.modules.sparse.Embedding_embed_tokens;1"
          ),
          num_bits=4,
          algorithm_key=recipe_lib.AlgorithmName.DECOMPOSED_HADAMARD_ROTATION,
      ),
      dict(
          testcase_name="lm_head",
          op_name=_TFLOpName.FULLY_CONNECTED,
          scope="decode_logits_output",
          num_bits=4,
          algorithm_key=recipe_lib.AlgorithmName.DECOMPOSED_HADAMARD_ROTATION,
      ),
      dict(
          testcase_name="down_proj_first_layer",
          op_name=_TFLOpName.FULLY_CONNECTED,
          scope=_QWEN3_5_LAYER.format(
              layer=0, module=_QWEN3_5_MLP, proj="down_proj"
          ),
          num_bits=8,
          algorithm_key=recipe_lib.AlgorithmName.MIN_MAX_UNIFORM_QUANT,
      ),
      dict(
          testcase_name="down_proj_last_layer",
          op_name=_TFLOpName.FULLY_CONNECTED,
          scope=_QWEN3_5_LAYER.format(
              layer=23, module=_QWEN3_5_MLP, proj="down_proj"
          ),
          num_bits=8,
          algorithm_key=recipe_lib.AlgorithmName.MIN_MAX_UNIFORM_QUANT,
      ),
      dict(
          testcase_name="gated_delta_net_out_proj",
          op_name=_TFLOpName.FULLY_CONNECTED,
          scope=_QWEN3_5_LAYER.format(
              layer=8, module=_QWEN3_5_GDN, proj="out_proj"
          ),
          num_bits=8,
          algorithm_key=recipe_lib.AlgorithmName.MIN_MAX_UNIFORM_QUANT,
      ),
      dict(
          testcase_name="attention_o_proj",
          op_name=_TFLOpName.FULLY_CONNECTED,
          scope=_QWEN3_5_LAYER.format(
              layer=3, module=_QWEN3_5_ATTN, proj="o_proj"
          ),
          num_bits=8,
          algorithm_key=recipe_lib.AlgorithmName.MIN_MAX_UNIFORM_QUANT,
      ),
      dict(
          testcase_name="mlp_gate_up_proj",
          op_name=_TFLOpName.FULLY_CONNECTED,
          scope=_QWEN3_5_LAYER.format(
              layer=0, module=_QWEN3_5_MLP, proj="gate_up_proj"
          ),
          num_bits=4,
          algorithm_key=recipe_lib.AlgorithmName.DECOMPOSED_HADAMARD_ROTATION,
      ),
      dict(
          testcase_name="gated_delta_net_in_proj_qkv",
          op_name=_TFLOpName.FULLY_CONNECTED,
          scope=_QWEN3_5_LAYER.format(
              layer=0, module=_QWEN3_5_GDN, proj="in_proj_qkv"
          ),
          num_bits=4,
          algorithm_key=recipe_lib.AlgorithmName.DECOMPOSED_HADAMARD_ROTATION,
      ),
      dict(
          testcase_name="gated_delta_net_in_proj_zba",
          op_name=_TFLOpName.FULLY_CONNECTED,
          scope=_QWEN3_5_LAYER.format(
              layer=0, module=_QWEN3_5_GDN, proj="in_proj_zba"
          ),
          num_bits=4,
          algorithm_key=recipe_lib.AlgorithmName.DECOMPOSED_HADAMARD_ROTATION,
      ),
      dict(
          testcase_name="attention_qkv_proj",
          op_name=_TFLOpName.FULLY_CONNECTED,
          scope=_QWEN3_5_LAYER.format(
              layer=3, module=_QWEN3_5_ATTN, proj="qkv_proj"
          ),
          num_bits=4,
          algorithm_key=recipe_lib.AlgorithmName.DECOMPOSED_HADAMARD_ROTATION,
      ),
  )
  def test_qwen3_5_mixed48_h1024_weight_configs(
      self, op_name, scope, num_bits, algorithm_key
  ):
    rp_manager = recipe_manager.RecipeManager()
    rp_manager.load_quantization_recipe(quantization._qwen3_5_mixed48_h1024())

    actual_algo, op_config = rp_manager.get_quantization_configs(op_name, scope)

    self.assertEqual(actual_algo, algorithm_key)
    weight_config = op_config.weight_tensor_config
    self.assertIsNotNone(weight_config)
    assert weight_config is not None
    self.assertEqual(weight_config.num_bits, num_bits)
    self.assertEqual(weight_config.granularity, _QuantGranularity.CHANNELWISE)
    self.assertTrue(weight_config.symmetric)
    if algorithm_key == recipe_lib.AlgorithmName.DECOMPOSED_HADAMARD_ROTATION:
      self.assertEqual(
          dict(weight_config.algorithm_params),
          {
              "max_hadamard_size": 1024,
              "q_init_mode": "none",
              "randomize": True,
              "sizing_mode": "max_power_of_two",
          },
      )
    else:
      self.assertEmpty(weight_config.algorithm_params)

  def test_qwen3_5_mixed48_h1024_two_pass_quantize_model(self):
    class _TinyBlock(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(16, 32)
        self.gate_up_proj = torch.nn.Linear(32, 64, bias=False)
        self.down_proj = torch.nn.Linear(64, 32, bias=False)

      def forward(self, ids):
        x = self.embed_tokens(ids)
        return self.down_proj(self.gate_up_proj(x))

    torch.manual_seed(0)
    module = _TinyBlock().eval()
    sample_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.int32)
    edge_model = litert_torch.convert(module, (sample_ids,))
    float_path = os.path.join(
        self.create_tempdir().full_path, "tiny_qwen3_5_h1024.tflite"
    )
    edge_model.export(float_path)

    pass1_path = quantization.quantize_model(
        float_path, "qwen3_5_mixed48_h1024"
    )
    pass2_path = quantization.quantize_model(pass1_path, "dynamic_wi8_afp32")
    self.assertTrue(os.path.exists(pass2_path))
    self.assertGreater(os.path.getsize(pass2_path), 0)

  def test_enable_direct_embedding_lookup_recipe_rules(self):
    for bits, wo_fn in (
        (8, recipe_lib.weight_only_wi8_afp32),
        (4, recipe_lib.weight_only_wi4_afp32),
    ):
      updated = quantization._enable_direct_embedding_lookup(wo_fn())
      rp_manager = recipe_manager.RecipeManager()
      rp_manager.load_quantization_recipe(updated)

      _, emb_cfg = rp_manager.get_quantization_configs(
          _TFLOpName.EMBEDDING_LOOKUP, "embed_tokens"
      )
      self.assertFalse(emb_cfg.explicit_dequantize)
      self.assertEqual(
          emb_cfg.compute_precision, qtyping.ComputePrecision.INTEGER
      )
      self.assertIsNotNone(emb_cfg.weight_tensor_config)
      assert emb_cfg.weight_tensor_config is not None
      self.assertEqual(emb_cfg.weight_tensor_config.num_bits, bits)

      # Non-embedding ops keep weight-only float compute.
      _, fc_cfg = rp_manager.get_quantization_configs(
          _TFLOpName.FULLY_CONNECTED, "lm_head"
      )
      self.assertTrue(fc_cfg.explicit_dequantize)
      self.assertEqual(fc_cfg.compute_precision, qtyping.ComputePrecision.FLOAT)

    # Dynamic recipes are left unchanged.
    dyn = recipe_lib.dynamic_wi8_afp32()
    self.assertEqual(quantization._enable_direct_embedding_lookup(dyn), dyn)

    # Explicit EMBEDDING_LOOKUP overrides on the same regex are preserved.
    explicit_emb = recipe_lib.weight_only_wi8_afp32() + (
        recipe_lib.dynamic_wi4c_afp32(
            operation_name=_TFLOpName.EMBEDDING_LOOKUP
        )
    )
    updated_explicit = quantization._enable_direct_embedding_lookup(
        explicit_emb
    )
    self.assertEqual(updated_explicit, explicit_emb)

    # Later NO_QUANTIZE rules keep precedence over the inserted override.
    no_quant_mgr = recipe_manager.RecipeManager()
    no_quant_mgr.load_quantization_recipe(recipe_lib.weight_only_wi8_afp32())
    no_quant_mgr.add_quantization_config(
        regex="skip_emb",
        operation_name=_TFLOpName.ALL_SUPPORTED,
        algorithm_key=recipe_lib.AlgorithmName.NO_QUANTIZE,
    )
    updated_nq = quantization._enable_direct_embedding_lookup(
        no_quant_mgr.get_quantization_recipe()
    )
    nq_mgr = recipe_manager.RecipeManager()
    nq_mgr.load_quantization_recipe(updated_nq)
    algo, _ = nq_mgr.get_quantization_configs(
        _TFLOpName.EMBEDDING_LOOKUP, "skip_emb"
    )
    self.assertEqual(algo, recipe_lib.AlgorithmName.NO_QUANTIZE)

    # Unsupported configs (e.g. asymmetric weight-only) are skipped cleanly.
    asym_recipe = [{
        "regex": ".*",
        "operation": "*",
        "algorithm_key": recipe_lib.AlgorithmName.MIN_MAX_UNIFORM_QUANT,
        "op_config": {
            "weight_tensor_config": {
                "num_bits": 8,
                "symmetric": False,
                "granularity": "CHANNELWISE",
                "dtype": "INT",
            },
            "compute_precision": "FLOAT",
            "explicit_dequantize": True,
        },
    }]
    self.assertEqual(
        quantization._enable_direct_embedding_lookup(asym_recipe), asym_recipe
    )

  @parameterized.named_parameters(
      ("weight_only_wi8", "weight_only_wi8_afp32"),
      ("weight_only_wi4", "weight_only_wi4_afp32"),
  )
  def test_direct_embedding_lookup_weight_only_offset_buffers_bit_exact(
      self, recipe_name
  ):
    from ai_edge_litert import interpreter as interpreter_lib
    from ai_edge_litert import schema_py_generated as schema_fb
    from ai_edge_litert.tools import flatbuffer_utils
    from ai_edge_litert.tools import mmap_utils
    import numpy as np

    class _OffsetBufferEmbedder(torch.nn.Module):

      def __init__(self):
        super().__init__()
        # 8192 x 128 => 1 MiB in int8 and 512 KiB in int4, both exceeding
        # litert_quantizer's 256 KiB offset-buffer serialization threshold.
        self.embed = torch.nn.Embedding(8192, 128)

      def forward(self, ids):
        return self.embed(ids)

    torch.manual_seed(7)
    module = _OffsetBufferEmbedder().eval()
    sample_ids = torch.tensor([[1, 5, 1024, 8191]], dtype=torch.int32)
    edge_model = litert_torch.convert(module, (sample_ids,))
    tmpdir = self.create_tempdir().full_path
    float_wo_path = os.path.join(tmpdir, f"emb_wo_{recipe_name}.tflite")
    float_direct_path = os.path.join(tmpdir, f"emb_direct_{recipe_name}.tflite")
    edge_model.export(float_wo_path)
    edge_model.export(float_direct_path)

    wo_path = quantization.quantize_model(float_wo_path, recipe_name)
    direct_path = quantization.quantize_model(
        float_direct_path, recipe_name, direct_embedding_lookup=True
    )

    # Confirm the quantized model actually uses offset buffers (>= 256 KiB).
    raw_fb = flatbuffer_utils.convert_bytearray_to_object(
        mmap_utils.get_file_contents(direct_path)
    )
    self.assertTrue(any(b.offset > 0 for b in raw_fb.buffers))

    fb = flatbuffer_utils.read_model(direct_path)
    op_codes = [
        flatbuffer_utils.get_builtin_code_from_operator_code(
            fb.operatorCodes[op.opcodeIndex]
        )
        for sg in fb.subgraphs
        for op in sg.operators
    ]
    self.assertNotIn(schema_fb.BuiltinOperator.DEQUANTIZE, op_codes)
    self.assertIn(schema_fb.BuiltinOperator.EMBEDDING_LOOKUP, op_codes)
    # No unused DEQUANTIZE operatorCode or orphaned *_dequant tensor.
    all_opcode_ids = [
        flatbuffer_utils.get_builtin_code_from_operator_code(oc)
        for oc in fb.operatorCodes
    ]
    self.assertNotIn(schema_fb.BuiltinOperator.DEQUANTIZE, all_opcode_ids)
    tensor_names = [
        t.name.decode() if isinstance(t.name, bytes) else (t.name or "")
        for sg in fb.subgraphs
        for t in sg.tensors
    ]
    self.assertFalse(any(name.endswith("_dequant") for name in tensor_names))

    def _run_tflite(path, ids_np):
      interp = interpreter_lib.Interpreter(model_path=path)
      interp.allocate_tensors()
      in_det = interp.get_input_details()[0]
      out_det = interp.get_output_details()[0]
      interp.set_tensor(in_det["index"], ids_np)
      interp.invoke()
      return interp.get_tensor(out_det["index"]).copy()

    ids_np = sample_ids.numpy()
    wo_out = _run_tflite(wo_path, ids_np)
    direct_out = _run_tflite(direct_path, ids_np)
    np.testing.assert_array_equal(direct_out, wo_out)

  def test_direct_embedding_lookup_shared_weight_with_fully_connected(self):
    from ai_edge_litert import interpreter as interpreter_lib
    from ai_edge_litert import schema_py_generated as schema_fb
    from ai_edge_litert.tools import flatbuffer_utils
    import numpy as np

    class _SharedTableModel(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(64, 32)

      def forward(self, ids):
        x = self.embed(ids)
        return torch.nn.functional.linear(x, self.embed.weight)

    torch.manual_seed(7)
    module = _SharedTableModel().eval()
    sample_ids = torch.tensor([[1, 5, 12, 63]], dtype=torch.int32)
    edge_model = litert_torch.convert(module, (sample_ids,))
    tmpdir = self.create_tempdir().full_path
    fp32_wo = os.path.join(tmpdir, "shared_wo.tflite")
    fp32_dir = os.path.join(tmpdir, "shared_dir.tflite")
    edge_model.export(fp32_wo)
    edge_model.export(fp32_dir)

    wo_path = quantization.quantize_model(fp32_wo, "weight_only_wi8_afp32")
    direct_path = quantization.quantize_model(
        fp32_dir, "weight_only_wi8_afp32", direct_embedding_lookup=True
    )

    fb = flatbuffer_utils.read_model(direct_path)
    sg = fb.subgraphs[0]
    emb_ops = [
        op
        for op in sg.operators
        if flatbuffer_utils.get_builtin_code_from_operator_code(
            fb.operatorCodes[op.opcodeIndex]
        )
        == schema_fb.BuiltinOperator.EMBEDDING_LOOKUP
    ]
    self.assertLen(emb_ops, 1)
    # EMBEDDING_LOOKUP reads the quantized INT8 table directly.
    self.assertEqual(
        sg.tensors[emb_ops[0].inputs[1]].type, schema_fb.TensorType.INT8
    )

    def _run(path):
      interp = interpreter_lib.Interpreter(model_path=path)
      interp.allocate_tensors()
      interp.set_tensor(
          interp.get_input_details()[0]["index"], sample_ids.numpy()
      )
      interp.invoke()
      return interp.get_tensor(interp.get_output_details()[0]["index"]).copy()

    np.testing.assert_array_equal(_run(direct_path), _run(wo_path))

  def test_direct_embedding_lookup_custom_json_recipe(self):
    from ai_edge_litert import schema_py_generated as schema_fb
    from ai_edge_litert.tools import flatbuffer_utils

    class _TinyEmbedder(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(32, 16)

      def forward(self, ids):
        return self.embed(ids)

    torch.manual_seed(7)
    edge_model = litert_torch.convert(
        _TinyEmbedder().eval(), (torch.tensor([[1, 2]], dtype=torch.int32),)
    )
    tmpdir = self.create_tempdir().full_path
    fp32_wildcard = os.path.join(tmpdir, "wild.tflite")
    fp32_explicit = os.path.join(tmpdir, "explicit.tflite")
    edge_model.export(fp32_wildcard)
    edge_model.export(fp32_explicit)

    wildcard_json = os.path.join(tmpdir, "wildcard.json")
    with open(wildcard_json, "w") as f:
      json.dump(recipe_lib.weight_only_wi8_afp32(), f)

    explicit_json = os.path.join(tmpdir, "explicit.json")
    explicit_recipe = recipe_lib.weight_only_wi8_afp32() + [{
        "regex": ".*",
        "operation": "EMBEDDING_LOOKUP",
        "algorithm_key": "min_max_uniform_quantize",
        "op_config": {
            "weight_tensor_config": {
                "num_bits": 8,
                "symmetric": True,
                "granularity": "CHANNELWISE",
                "dtype": "INT",
            },
            "compute_precision": "FLOAT",
            "explicit_dequantize": True,
        },
    }]
    with open(explicit_json, "w") as f:
      json.dump(explicit_recipe, f)

    wild_q = quantization.quantize_model(
        fp32_wildcard, wildcard_json, direct_embedding_lookup=True
    )
    exp_q = quantization.quantize_model(
        fp32_explicit, explicit_json, direct_embedding_lookup=True
    )

    def _op_codes(path):
      fb = flatbuffer_utils.read_model(path)
      return [
          flatbuffer_utils.get_builtin_code_from_operator_code(
              fb.operatorCodes[op.opcodeIndex]
          )
          for sg in fb.subgraphs
          for op in sg.operators
      ]

    self.assertNotIn(schema_fb.BuiltinOperator.DEQUANTIZE, _op_codes(wild_q))
    self.assertIn(schema_fb.BuiltinOperator.DEQUANTIZE, _op_codes(exp_q))


if __name__ == "__main__":
  absltest.main()
