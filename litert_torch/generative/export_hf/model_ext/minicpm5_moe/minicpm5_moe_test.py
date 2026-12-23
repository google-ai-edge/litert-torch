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
"""Tiny-model tests for the MiniCPM5 MoE extension."""

import json
import os

from absl.testing import absltest
from litert_torch.generative.export_hf.core import exportable_module_config
from litert_torch.generative.export_hf.model_ext import testing as ext_testing
from litert_torch.generative.export_hf.model_ext.minicpm5_moe import extension as minicpm5_moe_ext
from litert_torch.generative.export_hf.model_ext.minicpm5_moe import patch as patch_lib
import safetensors.torch
import torch
from transformers.models.minicpm5_moe import configuration_minicpm5_moe
from transformers.models.minicpm5_moe import modeling_minicpm5_moe

from ai_edge_litert import schema_py_generated as schema_fb

_VOCAB = 256


def _tiny_config(**kwargs) -> configuration_minicpm5_moe.MiniCPM5MoeConfig:
  cfg = dict(
      vocab_size=_VOCAB,
      hidden_size=64,
      intermediate_size=128,
      num_hidden_layers=3,
      num_attention_heads=4,
      num_key_value_heads=2,
      head_dim=16,
      n_routed_experts=8,
      num_experts_per_tok=2,
      moe_intermediate_size=32,
      routed_scaling_factor=2.5,
      max_position_embeddings=256,
      bos_token_id=0,
      eos_token_id=[1],
      pad_token_id=1,
  )
  cfg.update(kwargs)
  return configuration_minicpm5_moe.MiniCPM5MoeConfig(**cfg)


def _tiny_model(**kwargs) -> modeling_minicpm5_moe.MiniCPM5MoeForCausalLM:
  torch.manual_seed(0)
  model = modeling_minicpm5_moe.MiniCPM5MoeForCausalLM(
      _tiny_config(**kwargs)
  ).to(torch.float32)
  with torch.no_grad():
    for name, p in model.named_parameters():
      if name.endswith("norm.weight"):
        p.copy_(1.0 + torch.randn_like(p) * 0.1)
      elif p.dim() >= 2:
        p.copy_(torch.randn_like(p) * 0.08)
    for name, b in model.named_buffers():
      if name.endswith("e_score_correction_bias"):
        b.copy_(torch.randn_like(b) * 0.05)
  return model.eval()


def _gpu_config(**kwargs) -> exportable_module_config.ExportableModuleConfig:
  kwargs.setdefault("externalize_embedder", True)
  return exportable_module_config.ExportableModuleConfig(
      model="dummy",
      apply_gpu_composites=True,
      model_extension=minicpm5_moe_ext.MiniCpm5MoeExtension(),
      **kwargs,
  )


def _write_module_layout_checkpoint(model, out_dir: str) -> None:
  """Writes `model.state_dict()` directly with module-layout keys."""
  tensors = {k: t.contiguous() for k, t in model.state_dict().items()}
  os.makedirs(out_dir, exist_ok=True)
  safetensors.torch.save_file(
      tensors, os.path.join(out_dir, "model.safetensors")
  )
  with open(os.path.join(out_dir, "model.safetensors.index.json"), "w") as f:
    json.dump({"weight_map": {k: "model.safetensors" for k in tensors}}, f)
  with open(os.path.join(out_dir, "config.json"), "w") as f:
    json.dump(model.config.to_dict(), f)


def _write_hub_layout_checkpoint(model, out_dir: str) -> None:
  """Writes `model` with the Hub key layout (`q_proj`, per-expert 2D)."""
  tensors = {}
  for key, t in model.state_dict().items():
    if key.endswith("self_attn.q_gate_proj.weight"):
      tensors[key.replace("q_gate_proj", "q_proj")] = t.contiguous()
    elif key.endswith("mlp.experts.gate_up_proj"):
      gate, up = t.chunk(2, dim=1)
      for i in range(t.shape[0]):
        base = key[: -len("gate_up_proj")]
        tensors[f"{base}{i}.gate_proj.weight"] = gate[i].contiguous()
        tensors[f"{base}{i}.up_proj.weight"] = up[i].contiguous()
    elif key.endswith("mlp.experts.down_proj"):
      base = key[: -len("down_proj")]
      for i in range(t.shape[0]):
        tensors[f"{base}{i}.down_proj.weight"] = t[i].contiguous()
    else:
      tensors[key] = t.contiguous()
  os.makedirs(out_dir, exist_ok=True)
  safetensors.torch.save_file(
      tensors, os.path.join(out_dir, "model.safetensors")
  )
  with open(os.path.join(out_dir, "model.safetensors.index.json"), "w") as f:
    json.dump({"weight_map": {k: "model.safetensors" for k in tensors}}, f)
  with open(os.path.join(out_dir, "config.json"), "w") as f:
    json.dump(model.config.to_dict(), f)


class MiniCpm5MoeTest(absltest.TestCase):

  def test_deinterleave_q_gate_matches_hf_chunk(self):
    num_heads, head_dim, hidden = 3, 4, 5
    w = torch.randn(2 * num_heads * head_dim, hidden)
    x = torch.randn(2, hidden)
    q, gate = patch_lib.deinterleave_q_gate(w, num_heads, head_dim)
    ref_q, ref_gate = (
        (x @ w.T).view(2, num_heads, 2 * head_dim).chunk(2, dim=-1)
    )
    torch.testing.assert_close(x @ q.T, ref_q.reshape(2, -1))
    torch.testing.assert_close(x @ gate.T, ref_gate.reshape(2, -1))

  def test_patch_numerical_parity_gpu_composites(self):
    model = _tiny_model()
    ext = minicpm5_moe_ext.MiniCpm5MoeExtension()
    export_config = _gpu_config()
    self.assertTrue(export_config.use_rope_composite)
    self.assertTrue(export_config.use_swiglu_composite)
    ids = torch.randint(0, _VOCAB, (1, 24))
    ext_testing.assert_patch_numerical_parity(
        ext,
        model,
        sample_kwargs={"input_ids": ids, "use_cache": False},
        export_config=export_config,
        atol=2e-4,
        rtol=2e-4,
    )

  def test_patch_numerical_parity_hf_rope(self):
    model = _tiny_model()
    ext = minicpm5_moe_ext.MiniCpm5MoeExtension()
    export_config = exportable_module_config.ExportableModuleConfig(
        model="dummy",
        model_extension=ext,
        fuse_qkv=True,
        fuse_gate_up=True,
        use_swiglu_composite=False,
        use_rope_composite=False,
    )
    self.assertFalse(export_config.use_rope_composite)
    ids = torch.randint(0, _VOCAB, (1, 17))
    ext_testing.assert_patch_numerical_parity(
        ext,
        model,
        sample_kwargs={"input_ids": ids, "use_cache": False},
        export_config=export_config,
        atol=2e-4,
        rtol=2e-4,
    )

  def test_v2_weights_resolvable_from_module_layout(self):
    model = _tiny_model()
    ckpt = self.create_tempdir().full_path
    _write_module_layout_checkpoint(model, ckpt)
    ext = minicpm5_moe_ext.MiniCpm5MoeExtension()
    names = ext_testing.assert_v2_weights_resolvable(
        ext, model, export_config=_gpu_config(use_v2=True), checkpoint_dir=ckpt
    )
    self.assertIn("model.model.layers.0.self_attn.qkvg_proj.weight", names)
    self.assertIn("model.model.layers.1.mlp.experts.gate_up_proj", names)

  def test_v2_weights_resolvable_from_hub_layout(self):
    model = _tiny_model()
    ckpt = self.create_tempdir().full_path
    _write_hub_layout_checkpoint(model, ckpt)
    names = ext_testing.assert_v2_weights_resolvable(
        minicpm5_moe_ext.MiniCpm5MoeExtension(),
        model,
        export_config=_gpu_config(use_v2=True),
        checkpoint_dir=ckpt,
    )
    self.assertIn("model.model.layers.2.mlp.experts.down_proj", names)
    self.assertIn(
        "model.model.layers.1.mlp.shared_experts.gate_up_proj.weight", names
    )
    unfused_names = ext_testing.assert_v2_weights_resolvable(
        minicpm5_moe_ext.MiniCpm5MoeExtension(),
        model,
        export_config=_gpu_config(use_v2=True, fuse_qkv=False),
        checkpoint_dir=ckpt,
    )
    self.assertIn(
        "model.model.layers.0.self_attn.q_gate_proj.weight", unfused_names
    )

  def test_tiny_prefill_decode_torch_export(self):
    ext_testing.assert_tiny_prefill_decode_torch_export(
        minicpm5_moe_ext.MiniCpm5MoeExtension(), _tiny_model()
    )

  def test_export_defaults_and_externalize_embedder_required(self):
    ext = minicpm5_moe_ext.MiniCpm5MoeExtension()
    cfg = {"model_type": "minicpm5_moe"}
    kw = ext.get_export_defaults(cfg).export_kwargs
    self.assertEqual(kw["quantization_recipe"], "dynamic_wi4b32_moe_afp32")
    self.assertTrue(kw["externalize_embedder"])
    self.assertTrue(kw["single_token_embedder"])
    npu = ext.get_export_defaults(cfg, target="npu:qualcomm").export_kwargs
    self.assertEqual(npu["quantization_recipe"], "dynamic_wi8_afp32")
    self.assertTrue(npu["externalize_embedder"])
    self.assertFalse(npu["single_token_embedder"])

    model_cfg = _tiny_config()
    ok_cfg = _gpu_config(externalize_embedder=True)
    self.assertIs(ext.update_export_config(ok_cfg, model_cfg), ok_cfg)
    with self.assertRaisesRegex(ValueError, "externalize_embedder"):
      ext.update_export_config(
          _gpu_config(externalize_embedder=False), model_cfg
      )

  def test_grouped_router_raises_and_leaves_model_unmodified(self):
    model = _tiny_model(n_group=2, topk_group=1)
    orig_attn_cls = type(model.model.layers[0].self_attn)
    orig_mlp_cls = type(model.model.layers[0].mlp)
    with self.assertRaisesRegex(NotImplementedError, "n_group > 1"):
      with patch_lib.patch_minicpm5_moe_model(model, _gpu_config()):
        pass
    self.assertIs(type(model.model.layers[0].self_attn), orig_attn_cls)
    self.assertIs(type(model.model.layers[0].mlp), orig_mlp_cls)

  def test_split_cache_skips_moe_custom_op_override(self):
    model = _tiny_model()
    split_cfg = exportable_module_config.ExportableModuleConfig(
        model="dummy",
        split_cache=True,
        externalize_embedder=True,
        model_extension=minicpm5_moe_ext.MiniCpm5MoeExtension(),
    )
    experts = [
        m
        for m in model.modules()
        if isinstance(m, modeling_minicpm5_moe.MiniCPM5MoeExperts)
    ]
    self.assertNotEmpty(experts)
    with patch_lib.patch_minicpm5_moe_model(model, split_cfg):
      for exp in experts:
        self.assertNotIn("forward", exp.__dict__)

  def test_tiny_v2_export_default_quantization_recipe(self):
    out_dir = self.create_tempdir().full_path
    sigs = ext_testing.assert_tiny_v2_export(
        minicpm5_moe_ext.MiniCpm5MoeExtension(),
        _tiny_model(),
        task="text_generation",
        output_dir=out_dir,
        export_kwargs={
            "apply_gpu_composites": True,
            "experimental_use_fp16": True,
        },
        execute_standard_tflites=False,
    )
    self.assertIn("model.tflite", sigs)
    self.assertEqual(sigs.get("embedder.tflite"), ["embedder"])
    with open(os.path.join(out_dir, "model.tflite"), "rb") as f:
      m = schema_fb.ModelT.InitFromPackedBuf(f.read(), 0)
    custom_codes = {
        oc.customCode.decode() for oc in m.operatorCodes if oc.customCode
    }
    self.assertIn("moe", custom_codes)

  def test_tiny_v2_export_emits_moe_and_topk(self):
    out_dir = self.create_tempdir().full_path
    sigs = ext_testing.assert_tiny_v2_export(
        minicpm5_moe_ext.MiniCpm5MoeExtension(),
        _tiny_model(),
        task="text_generation",
        output_dir=out_dir,
        export_kwargs={
            "apply_gpu_composites": True,
            "quantization_recipe": None,
            "experimental_use_fp16": True,
        },
        execute_standard_tflites=False,
    )
    self.assertIn("model.tflite", sigs)
    self.assertEqual(sigs.get("embedder.tflite"), ["embedder"])
    with open(os.path.join(out_dir, "model.tflite"), "rb") as f:
      m = schema_fb.ModelT.InitFromPackedBuf(f.read(), 0)
    codes = [
        (max(oc.builtinCode, oc.deprecatedBuiltinCode), oc.customCode)
        for oc in m.operatorCodes
    ]
    custom_codes = {c.decode() for _, c in codes if c}
    builtin_codes = {b for b, _ in codes}
    self.assertIn("moe", custom_codes)
    self.assertIn(schema_fb.BuiltinOperator.TOPK_V2, builtin_codes)
    fc_f16 = 0
    fc_f32_non_router = []
    moe_src_types = []
    n_experts = _tiny_config().n_routed_experts
    for sg in m.subgraphs:
      for op in sg.operators or []:
        b, c = codes[op.opcodeIndex]
        if b == schema_fb.BuiltinOperator.FULLY_CONNECTED:
          in_t = sg.tensors[op.inputs[0]]
          out_t = sg.tensors[op.outputs[0]]
          if in_t.type == schema_fb.TensorType.FLOAT16:
            fc_f16 += 1
          elif int(out_t.shape[-1]) != n_experts:
            fc_f32_non_router.append(
                (out_t.name.decode(), tuple(out_t.shape), in_t.type)
            )
        elif c == b"moe":
          moe_src_types.append(sg.tensors[op.inputs[0]].type)
    self.assertGreater(fc_f16, 0)
    self.assertEmpty(
        fc_f32_non_router,
        msg=f"Unexpected non-router fp32 FCs: {fc_f32_non_router}",
    )
    self.assertNotEmpty(moe_src_types)
    self.assertTrue(
        all(t == schema_fb.TensorType.FLOAT16 for t in moe_src_types),
        msg=f"Expected fp16 moe src inputs, got {moe_src_types}",
    )


if __name__ == "__main__":
  absltest.main()
