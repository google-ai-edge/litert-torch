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
"""Hermetic tests for `compressed-tensors` V2 prequant & MiniCPM-o 5.5 LLM."""

import json
import os
from typing import Any

from litert_torch.generative.export_hf import export as export_api
from litert_torch.generative.export_hf.core import export_lib
from litert_torch.generative.export_hf.core import exportable_module_config
from litert_torch.generative.export_hf.core import quantization_layer
from litert_torch.generative.export_hf.core.quantization_layer import prequant_layers
from litert_torch.generative.export_hf.model_ext.minicpm_o import compressed_tensors_prequant
from litert_torch.generative.export_hf.model_ext.minicpm_o import extension as minicpm_o_ext
import numpy as np
import safetensors.torch
import torch
from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe

from absl.testing import absltest as googletest
from absl.testing import parameterized
from ai_edge_litert.litert_wrapper.compiled_model_wrapper.compiled_model import CompiledModel
from tensorflow.lite.python import schema_py_generated as schema_fb  # pylint: disable=g-direct-tensorflow-import


def _pack_compressed_tensors_int4(codes: torch.Tensor) -> torch.Tensor:
  """Packs signed int8 `[-8, 7]` into `compressed-tensors` int32 offset-8."""
  u = (codes.to(torch.int32) + 8).reshape(*codes.shape[:-1], -1, 8)
  packed = torch.zeros(u.shape[:-1], dtype=torch.int32)
  for bit_idx in range(8):
    packed |= (u[..., bit_idx] & 0xF) << (4 * bit_idx)
  return packed.contiguous()


def _quantize_to_compressed_tensors_int4(
    weight: torch.Tensor, group_size: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
  """Quantizes float weight to `(weight_packed, weight_scale, weight_shape, dequant)`."""
  rows, cols = weight.shape
  w_f32 = weight.to(torch.float32)
  blocks = w_f32.reshape(rows, cols // group_size, group_size)
  scales = (blocks.abs().amax(dim=-1) / 7.0).clamp(min=1e-4).to(torch.bfloat16)
  scales_f32 = scales.to(torch.float32)
  codes = (
      torch.round(blocks / scales_f32.unsqueeze(-1))
      .clamp(-8.0, 7.0)
      .to(torch.int8)
      .reshape(rows, cols)
  )
  packed = _pack_compressed_tensors_int4(codes)
  dequant = codes.to(torch.float32) * scales.to(torch.float16).to(
      torch.float32
  ).repeat_interleave(group_size, dim=-1)
  weight_shape = torch.tensor([rows, cols], dtype=torch.int64)
  return packed, scales, weight_shape, dequant


def _write_minimal_tokenizer(model_dir: str, vocab_size: int) -> None:
  """Writes a minimal WordLevel tokenizer for synthetic checkpoint tests."""
  vocab = {f"tok_{i}": i for i in range(vocab_size - 3)}
  vocab["<|endoftext|>"] = vocab_size - 3
  vocab["<|im_start|>"] = vocab_size - 2
  vocab["<|im_end|>"] = vocab_size - 1
  tok_json = {
      "version": "1.0",
      "truncation": None,
      "padding": None,
      "added_tokens": [
          {
              "id": vocab_size - 3,
              "content": "<|endoftext|>",
              "single_word": False,
              "lstrip": False,
              "rstrip": False,
              "normalized": False,
              "special": True,
          },
          {
              "id": vocab_size - 2,
              "content": "<|im_start|>",
              "single_word": False,
              "lstrip": False,
              "rstrip": False,
              "normalized": False,
              "special": True,
          },
          {
              "id": vocab_size - 1,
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
  with open(os.path.join(model_dir, "tokenizer.json"), "w") as f:
    json.dump(tok_json, f)
  with open(os.path.join(model_dir, "tokenizer_config.json"), "w") as f:
    json.dump(
        {
            "tokenizer_class": "PreTrainedTokenizerFast",
            "bos_token": "<|im_start|>",
            "eos_token": "<|im_end|>",
            "pad_token": "<|endoftext|>",
        },
        f,
    )


def _create_tiny_minicpm_o_5_5_checkpoint(
    model_dir: str,
    *,
    group_size: int = 32,
) -> tuple[dict[str, Any], modeling_qwen3_5_moe.Qwen3_5MoeForCausalLM]:
  """Writes a tiny Hub-layout MiniCPM-o 5.5 INT4 checkpoint & returns ref model."""
  torch.manual_seed(42)
  vocab_size = 128
  hidden_size = 64
  moe_inter = 64
  shared_inter = 64
  num_experts = 4
  top_k = 2
  head_dim = 32
  num_heads = 2
  num_kv_heads = 2
  cfg_dict: dict[str, Any] = {
      "architectures": ["MiniCPMO"],
      "model_type": "minicpmo",
      "text_model_type": "qwen3_5_moe_text",
      "version": "4.6",
      "vocab_size": vocab_size,
      "hidden_size": hidden_size,
      "intermediate_size": moe_inter,
      "moe_intermediate_size": moe_inter,
      "shared_expert_intermediate_size": shared_inter,
      "num_hidden_layers": 2,
      "layer_types": ["linear_attention", "full_attention"],
      "num_attention_heads": num_heads,
      "num_key_value_heads": num_kv_heads,
      "head_dim": head_dim,
      "attn_output_gate": True,
      "attention_bias": False,
      "linear_conv_kernel_dim": 4,
      "linear_key_head_dim": 16,
      "linear_num_key_heads": 2,
      "linear_value_head_dim": 16,
      "linear_num_value_heads": 4,
      "num_experts": num_experts,
      "num_experts_per_tok": top_k,
      "hidden_act": "silu",
      "rms_norm_eps": 1e-6,
      "max_position_embeddings": 128,
      "tie_word_embeddings": False,
      "pad_token_id": vocab_size - 3,
      "bos_token_id": vocab_size - 2,
      "eos_token_id": vocab_size - 1,
      "rope_parameters": {
          "rope_type": "default",
          "rope_theta": 10000000,
          "partial_rotary_factor": 0.25,
      },
      "quantization_config": {
          "quant_method": "compressed-tensors",
          "format": "pack-quantized",
          "quantization_status": "compressed",
          "config_groups": {
              "group_0": {
                  "format": "pack-quantized",
                  "targets": ["Linear"],
                  "weights": {
                      "num_bits": 4,
                      "group_size": group_size,
                      "symmetric": True,
                      "strategy": "group",
                      "type": "int",
                  },
              }
          },
      },
  }
  os.makedirs(model_dir, exist_ok=True)
  with open(os.path.join(model_dir, "config.json"), "w") as f:
    json.dump(cfg_dict, f)
  _write_minimal_tokenizer(model_dir, vocab_size)

  text_cfg = minicpm_o_ext.build_minicpm_o_5_5_text_config(cfg_dict)
  ref_model = modeling_qwen3_5_moe.Qwen3_5MoeForCausalLM(text_cfg).eval()
  with torch.no_grad():
    for name, param in ref_model.named_parameters():
      if "norm" in name or name.endswith(".A_log") or name.endswith(".dt_bias"):
        param.uniform_(-0.2, 0.2)
      else:
        param.normal_(0.0, 0.05)

  # Build Hub-layout `llm.*` checkpoint tensors with `compressed-tensors` INT4
  # experts and BF16 non-expert weights, updating `ref_model` to the exact
  # dequantized weights so CPU execution parity checks the quantization path.
  ckpt_tensors: dict[str, torch.Tensor] = {}
  with torch.no_grad():
    for name, param in ref_model.named_parameters():
      if ".mlp.experts." in name:
        continue
      bf16_w = param.detach().to(torch.bfloat16)
      ckpt_tensors[f"llm.{name}"] = bf16_w
      param.copy_(bf16_w.to(torch.float32))

    for layer_idx, layer in enumerate(ref_model.model.layers):
      experts = layer.mlp.experts
      gate_up_deq = torch.empty_like(experts.gate_up_proj)
      down_deq = torch.empty_like(experts.down_proj)
      for e in range(num_experts):
        gate_w, up_w = experts.gate_up_proj[e].chunk(2, dim=0)
        down_w = experts.down_proj[e]
        prefix = f"llm.model.layers.{layer_idx}.mlp.experts.{e}"

        g_p, g_s, g_sh, g_dq = _quantize_to_compressed_tensors_int4(
            gate_w, group_size
        )
        u_p, u_s, u_sh, u_dq = _quantize_to_compressed_tensors_int4(
            up_w, group_size
        )
        d_p, d_s, d_sh, d_dq = _quantize_to_compressed_tensors_int4(
            down_w, group_size
        )
        ckpt_tensors[f"{prefix}.gate_proj.weight_packed"] = g_p
        ckpt_tensors[f"{prefix}.gate_proj.weight_scale"] = g_s
        ckpt_tensors[f"{prefix}.gate_proj.weight_shape"] = g_sh
        ckpt_tensors[f"{prefix}.up_proj.weight_packed"] = u_p
        ckpt_tensors[f"{prefix}.up_proj.weight_scale"] = u_s
        ckpt_tensors[f"{prefix}.up_proj.weight_shape"] = u_sh
        ckpt_tensors[f"{prefix}.down_proj.weight_packed"] = d_p
        ckpt_tensors[f"{prefix}.down_proj.weight_scale"] = d_s
        ckpt_tensors[f"{prefix}.down_proj.weight_shape"] = d_sh

        gate_up_deq[e] = torch.cat([g_dq, u_dq], dim=0)
        down_deq[e] = d_dq

      experts.gate_up_proj.copy_(gate_up_deq)
      experts.down_proj.copy_(down_deq)

  safetensors.torch.save_file(
      ckpt_tensors, os.path.join(model_dir, "model.safetensors")
  )
  return cfg_dict, ref_model


class CompressedTensorsPrequantTest(parameterized.TestCase):
  """Tests for compressed-tensors INT4 pre-quantized MiniCPM-o 5.5 export."""

  def test_bit_repack_matches_reference_unpack_all_nibble_values(self):
    """Tests compressed-tensors INT4 nibble repacking against reference."""
    all_codes = torch.arange(-8, 8, dtype=torch.int8).repeat(4, 2)  # [4, 32]
    packed_i32 = _pack_compressed_tensors_int4(all_codes)

    unpacked_ref = compressed_tensors_prequant.unpack_compressed_tensors_int4(
        packed_i32, weight_shape=(4, 32)
    )
    torch.testing.assert_close(unpacked_ref, all_codes)

    tflite_u8 = (
        compressed_tensors_prequant.repack_compressed_tensors_int4_to_tflite(
            packed_i32
        )
    )
    self.assertEqual(tflite_u8.dtype, torch.uint8)
    self.assertEqual(tuple(tflite_u8.shape), (4, 16))
    unpacked_tflite = prequant_layers.unpack_tflite_int4(tflite_u8)
    torch.testing.assert_close(unpacked_tflite, all_codes)

  def test_on_the_fly_quantizers_avoid_zero_scales(self):
    """Tests on-the-fly INT8/INT4 quantizers handle all-zero weight rows."""
    w = torch.zeros((4, 64), dtype=torch.float32)
    w[1] = torch.linspace(-1.0, 1.0, 64)

    q8, s8 = compressed_tensors_prequant.quantize_symmetric_per_channel_int8(w)
    self.assertEqual(q8.dtype, torch.int8)
    self.assertTrue(bool((s8 > 0).all()))
    torch.testing.assert_close(q8[0], torch.zeros(64, dtype=torch.int8))
    torch.testing.assert_close(
        q8[1].float() * s8[1], w[1], atol=2e-2, rtol=2e-2
    )

    p4, s4 = compressed_tensors_prequant.quantize_symmetric_blockwise_int4(
        w, block_size=32
    )
    self.assertEqual(p4.dtype, torch.uint8)
    self.assertEqual(s4.dtype, torch.float16)
    self.assertTrue(bool((s4 > 0).all()))
    codes = prequant_layers.unpack_tflite_int4(p4)
    torch.testing.assert_close(codes[0], torch.zeros(64, dtype=torch.int8))

  def test_quant_config_predicate_and_dry_run_plan(self):
    """Tests compressed-tensors config detection and dry-run export plans."""
    tmp_dir = self.create_tempdir().full_path
    cfg_dict, _ = _create_tiny_minicpm_o_5_5_checkpoint(tmp_dir)
    self.assertTrue(
        quantization_layer.is_supported_quantization_config(
            cfg_dict["quantization_config"]
        )
    )
    self.assertFalse(
        compressed_tensors_prequant.is_compressed_tensors_int4_config(
            {"quant_method": "compressed-tensors", "config_groups": {}}
        )
    )

    text_plan = export_api.export(
        tmp_dir, task="text_generation", target="cpu_gpu", dry_run=True
    )
    self.assertEqual(text_plan.task, "text_generation")
    self.assertTrue(text_plan.export_kwargs["use_v2"])
    self.assertTrue(text_plan.export_kwargs["externalize_embedder"])
    self.assertTrue(text_plan.export_kwargs["experimental_use_fp16"])
    self.assertIsNone(text_plan.export_kwargs["quantization_recipe"])
    self.assertFalse(text_plan.export_kwargs["externalize_moe_weights"])
    self.assertEqual(text_plan.export_kwargs["cache_length"], 262147)

    omni_plan = export_api.export(
        tmp_dir, task="any_to_any", target="cpu_gpu", dry_run=True
    )
    self.assertEqual(omni_plan.task, "any_to_any")
    self.assertTrue(omni_plan.export_kwargs["use_v2"])
    self.assertFalse(omni_plan.export_kwargs["externalize_moe_weights"])
    self.assertEqual(omni_plan.export_kwargs["cache_length"], 262147)

  @parameterized.named_parameters(
      dict(testcase_name="fp32_kv", experimental_use_fp16=False),
      dict(testcase_name="fp16_kv", experimental_use_fp16=True),
  )
  def test_tiny_minicpm_o_5_5_v2_export_graph_checks(
      self, experimental_use_fp16: bool
  ):
    """Tests v2 export graph structure and parity on a tiny 5.5 checkpoint."""
    tmp_dir = self.create_tempdir().full_path
    model_dir = os.path.join(tmp_dir, "ckpt")
    out_dir = os.path.join(tmp_dir, "out")
    os.makedirs(out_dir, exist_ok=True)

    _create_tiny_minicpm_o_5_5_checkpoint(model_dir, group_size=32)
    export_cfg = exportable_module_config.ExportableModuleConfig(
        model=model_dir,
        output_dir=out_dir,
        work_dir=out_dir,
        task=exportable_module_config.ExportTask.TEXT_GENERATION,
        use_v2=True,
        delete_in_memory_params=False,
        externalize_embedder=True,
        single_token_embedder=True,
        apply_gpu_composites=True,
        experimental_use_fp16=experimental_use_fp16,
        quantization_recipe=None,
        prefill_lengths=[4],
        cache_length=16,
        bundle_litert_lm=False,
    )
    source = export_lib.load_model(
        model_dir,
        export_cfg,
        task=exportable_module_config.ExportTask.TEXT_GENERATION,
    )
    export_cfg = export_lib.update_export_config(export_cfg, source)
    artifacts = export_lib.ExportedModelArtifacts()
    artifacts = export_lib.export_embedder_model(source, export_cfg, artifacts)
    artifacts = export_lib.export_text_prefill_decode_model(
        source, export_cfg, artifacts
    )

    self.assertIsNotNone(artifacts.embedder_model_path)
    decoder_path = artifacts.prefill_decode_model_path
    self.assertIsNotNone(decoder_path)

    with open(decoder_path, "rb") as f:
      raw_decoder = f.read()
    fb = schema_fb.Model.GetRootAs(raw_decoder, 0)
    custom_codes = set()
    builtin_codes = set()
    composite_names = set()
    for i in range(fb.OperatorCodesLength()):
      oc = fb.OperatorCodes(i)
      builtin_codes.add(oc.BuiltinCode())
      if oc.CustomCode():
        custom_codes.add(oc.CustomCode().decode("utf-8"))
    self.assertIn("moe", custom_codes)
    self.assertIn("gated_delta_update", custom_codes)
    self.assertIn(schema_fb.BuiltinOperator.TOPK_V2, builtin_codes)
    self.assertIn(schema_fb.BuiltinOperator.STABLEHLO_COMPOSITE, builtin_codes)
    self.assertNotIn(
        schema_fb.BuiltinOperator.STABLEHLO_CUSTOM_CALL, builtin_codes
    )

    moe_count = 0
    for sg_idx in range(fb.SubgraphsLength()):
      sg = fb.Subgraphs(sg_idx)
      for op_idx in range(sg.OperatorsLength()):
        op = sg.Operators(op_idx)
        oc = fb.OperatorCodes(op.OpcodeIndex())
        if oc.BuiltinCode() == schema_fb.BuiltinOperator.STABLEHLO_COMPOSITE:
          opts = schema_fb.StableHLOCompositeOptions()
          opts.Init(op.BuiltinOptions2().Bytes, op.BuiltinOptions2().Pos)
          if opts.Name():
            composite_names.add(opts.Name().decode("utf-8"))
        elif (
            oc.BuiltinCode() == schema_fb.BuiltinOperator.CUSTOM
            and oc.CustomCode()
            and oc.CustomCode().decode("utf-8") == "moe"
        ):
          moe_count += 1
          # MoE activations stay FLOAT32 in FlatBuffer for XNNPACK CPU compat
          # (ML Drift GPU runs them in fp16 via `prefer_activation_type`).
          self.assertEqual(
              sg.Tensors(op.Inputs(0)).Type(), schema_fb.TensorType.FLOAT32
          )
          for w_in in (3, 5, 7):
            wt = sg.Tensors(op.Inputs(w_in))
            self.assertEqual(wt.Type(), schema_fb.TensorType.INT4)
            q = wt.Quantization()
            self.assertIsNotNone(q)
            self.assertTrue(np.all(q.ZeroPointAsNumpy() == 0))
          for s_in in (4, 6, 8):
            st = sg.Tensors(op.Inputs(s_in))
            self.assertEqual(st.Type(), schema_fb.TensorType.FLOAT16)

    self.assertGreaterEqual(moe_count, 2)
    self.assertIn("odml.short_conv_step", composite_names)
    self.assertIn("odml.gated_delta_block", composite_names)
    self.assertIn("odml.qkv_norm_rope", composite_names)

    # Verify KV cache dtype (`FLOAT16` when `experimental_use_fp16=True`) and
    # GDN conv/recurrent state dtype (`FLOAT32`).
    expected_kv_type = (
        schema_fb.TensorType.FLOAT16
        if experimental_use_fp16
        else schema_fb.TensorType.FLOAT32
    )
    kv_checked = 0
    gdn_checked = 0
    for sig_idx in range(fb.SignatureDefsLength()):
      sig = fb.SignatureDefs(sig_idx)
      sg = fb.Subgraphs(sig.SubgraphIndex())
      for inp_idx in range(sig.InputsLength()):
        tm = sig.Inputs(inp_idx)
        name = tm.Name().decode("utf-8")
        t_type = sg.Tensors(tm.TensorIndex()).Type()
        if name.startswith(("kv_cache_k_", "kv_cache_v_")):
          self.assertEqual(t_type, expected_kv_type)
          kv_checked += 1
        elif name.startswith(("kv_cache_c_", "kv_cache_r_")):
          self.assertEqual(t_type, schema_fb.TensorType.FLOAT32)
          gdn_checked += 1
    self.assertGreater(kv_checked, 0)
    self.assertGreater(gdn_checked, 0)

  @parameterized.named_parameters(
      dict(testcase_name="fp32_kv", experimental_use_fp16=False),
      dict(testcase_name="fp16_kv", experimental_use_fp16=True),
  )
  def test_tiny_minicpm_o_5_5_v2_export_cpu_parity(
      self, experimental_use_fp16: bool
  ):
    """Verifies live LiteRT XNNPACK CPU logits match PyTorch (`use_fused_gdn=False`)."""
    tmp_dir = self.create_tempdir().full_path
    model_dir = os.path.join(tmp_dir, "ckpt")
    out_dir = os.path.join(tmp_dir, "out")
    os.makedirs(out_dir, exist_ok=True)

    _, ref_model = _create_tiny_minicpm_o_5_5_checkpoint(
        model_dir, group_size=32
    )
    export_cfg = exportable_module_config.ExportableModuleConfig(
        model=model_dir,
        output_dir=out_dir,
        work_dir=out_dir,
        task=exportable_module_config.ExportTask.TEXT_GENERATION,
        use_v2=True,
        delete_in_memory_params=False,
        externalize_embedder=True,
        single_token_embedder=True,
        apply_gpu_composites=True,
        experimental_use_fp16=experimental_use_fp16,
        quantization_recipe=None,
        prefill_lengths=[4],
        cache_length=16,
        bundle_litert_lm=False,
        extra_kwargs={"use_fused_gdn": False},
    )
    source = export_lib.load_model(
        model_dir,
        export_cfg,
        task=exportable_module_config.ExportTask.TEXT_GENERATION,
    )
    export_cfg = export_lib.update_export_config(export_cfg, source)
    artifacts = export_lib.ExportedModelArtifacts()
    artifacts = export_lib.export_embedder_model(source, export_cfg, artifacts)
    artifacts = export_lib.export_text_prefill_decode_model(
        source, export_cfg, artifacts
    )

    embedder_path = artifacts.embedder_model_path
    decoder_path = artifacts.prefill_decode_model_path
    self.assertIsNotNone(embedder_path)
    self.assertIsNotNone(decoder_path)

    # Run embedder + prefill_4 + decode on LiteRT XNNPACK CPU and compare
    # against PyTorch reference logits!
    cm_emb = CompiledModel.from_file(embedder_path)
    cm_dec = CompiledModel.from_file(decoder_path)

    prompt_ids = [5, 17, 42, 7]
    next_id = 19

    def _run_embedder(tok_id: int) -> np.ndarray:
      emb_in = cm_emb.create_input_buffers(0)
      emb_out = cm_emb.create_output_buffers(0)
      emb_in[0].write(np.array([[tok_id]], dtype=np.int32))
      cm_emb.run_by_index(0, emb_in, emb_out)
      return emb_out[0].read(64, np.float32).reshape(1, 1, 64)

    prompt_embs = np.concatenate([_run_embedder(t) for t in prompt_ids], axis=1)
    next_emb = _run_embedder(next_id)

    sigs = cm_dec.get_signature_list()
    prefill_idx = list(sigs.keys()).index("prefill_4")
    decode_idx = list(sigs.keys()).index("decode")

    prefill_in_names = sigs["prefill_4"]["inputs"]
    prefill_out_names = sigs["prefill_4"]["outputs"]
    prefill_in_details = cm_dec.get_input_tensor_details("prefill_4")
    prefill_in = cm_dec.create_input_buffers(prefill_idx)
    prefill_out = cm_dec.create_output_buffers(prefill_idx)

    kv_dtype = np.float16 if experimental_use_fp16 else np.float32
    pos_4 = np.arange(4, dtype=np.int32)
    causal_bool_4 = (
        np.arange(16)[None, None, None, :] <= pos_4[None, None, :, None]
    )

    def _encode_mask(causal_bool: np.ndarray, dtype: Any) -> np.ndarray:
      if np.dtype(dtype) == np.bool_:
        return causal_bool.astype(np.bool_)
      return np.where(causal_bool, 0.0, -1e4).astype(dtype)

    def _make_param_tensor(
        shape: tuple[int, ...], start_pos: int, end_pos: int
    ) -> np.ndarray:
      arr = np.zeros(shape, dtype=np.int32)
      flat = arr.reshape(-1)
      if flat.size >= 4:
        flat[0] = start_pos
        flat[1] = end_pos
        flat[2] = end_pos
        flat[3] = end_pos - start_pos
      return arr

    for idx, name in enumerate(prefill_in_names):
      shape = tuple(prefill_in_details[name]["shape"])
      dtype = prefill_in_details[name]["dtype"]
      if name == "embeddings":
        prefill_in[idx].write(prompt_embs.astype(dtype))
      elif name == "input_pos":
        prefill_in[idx].write(pos_4.astype(dtype))
      elif name == "mask":
        prefill_in[idx].write(_encode_mask(causal_bool_4, dtype))
      elif name == "param_tensor":
        prefill_in[idx].write(_make_param_tensor(shape, 0, 4).astype(dtype))
      else:
        prefill_in[idx].write(np.zeros(shape, dtype=dtype))
    cm_dec.run_by_index(prefill_idx, prefill_in, prefill_out)

    # Transfer updated KV/GDN state tensors from prefill outputs to decode.
    prefill_state_map = {}
    prefill_out_details = cm_dec.get_output_tensor_details("prefill_4")
    for idx, name in enumerate(prefill_out_names):
      shape = tuple(prefill_out_details[name]["shape"])
      dtype = prefill_out_details[name]["dtype"]
      prefill_state_map[name] = (
          prefill_out[idx].read(int(np.prod(shape)), dtype).reshape(shape)
      )

    decode_in_names = sigs["decode"]["inputs"]
    decode_out_names = sigs["decode"]["outputs"]
    decode_in_details = cm_dec.get_input_tensor_details("decode")
    decode_in = cm_dec.create_input_buffers(decode_idx)
    decode_out = cm_dec.create_output_buffers(decode_idx)

    pos_1 = np.array([4], dtype=np.int32)
    causal_bool_1 = np.arange(16)[None, None, None, :] <= 4
    for idx, name in enumerate(decode_in_names):
      shape = tuple(decode_in_details[name]["shape"])
      dtype = decode_in_details[name]["dtype"]
      if name == "embeddings":
        decode_in[idx].write(next_emb.astype(dtype))
      elif name == "input_pos":
        decode_in[idx].write(pos_1.astype(dtype))
      elif name == "mask":
        decode_in[idx].write(_encode_mask(causal_bool_1, dtype))
      elif name == "param_tensor":
        decode_in[idx].write(_make_param_tensor(shape, 4, 5).astype(dtype))
      else:
        decode_in[idx].write(prefill_state_map[name].astype(dtype))
    cm_dec.run_by_index(decode_idx, decode_in, decode_out)
    logits_idx = decode_out_names.index("logits")
    actual_logits = decode_out[logits_idx].read(128, np.float32)

    # Reference PyTorch forward on `[prompt_ids, next_id]`: check both
    # end-to-end parity against unquantized float embeddings AND strict
    # decoder parity on the exact exported INT4 embedder outputs.
    full_ids = torch.tensor([prompt_ids + [next_id]], dtype=torch.long)
    full_embs = torch.from_numpy(
        np.concatenate([prompt_embs, next_emb], axis=1)
    )
    with torch.no_grad():
      ref_logits = ref_model(input_ids=full_ids).logits[0, -1].numpy()
      ref_from_qemb = ref_model(inputs_embeds=full_embs).logits[0, -1].numpy()

    self.assertTrue(np.all(np.isfinite(actual_logits)))
    cos_sim_e2e = float(
        np.dot(actual_logits, ref_logits)
        / (np.linalg.norm(actual_logits) * np.linalg.norm(ref_logits) + 1e-8)
    )
    cos_sim_dec = float(
        np.dot(actual_logits, ref_from_qemb)
        / (np.linalg.norm(actual_logits) * np.linalg.norm(ref_from_qemb) + 1e-8)
    )
    self.assertGreater(cos_sim_e2e, 0.985)
    self.assertGreater(cos_sim_dec, 0.998)
    del kv_dtype
    np.testing.assert_allclose(
        actual_logits, ref_from_qemb, atol=5e-2, rtol=1e-1
    )


if __name__ == "__main__":
  googletest.main()
