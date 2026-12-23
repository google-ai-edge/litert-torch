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
"""Tiny-model tests for the OLMo 3 extension."""

import os

from absl.testing import absltest
from litert_torch.generative.export_hf.core import exportable_module_config
from litert_torch.generative.export_hf.model_ext import patches as model_ext_patches
from litert_torch.generative.export_hf.model_ext import testing as ext_testing
from litert_torch.generative.export_hf.model_ext.olmo3 import extension as olmo3_ext
from litert_torch.generative.export_hf.model_ext.olmo3 import patch as patch_lib
import torch
from transformers.models.olmo3 import configuration_olmo3
from transformers.models.olmo3 import modeling_olmo3

from ai_edge_litert import schema_py_generated as schema_fb

_VOCAB = 256
_LAYER_TYPES = [
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "full_attention",
]


def _tiny_config(**kwargs) -> configuration_olmo3.Olmo3Config:
  cfg = dict(
      vocab_size=_VOCAB,
      hidden_size=64,
      intermediate_size=128,
      num_hidden_layers=4,
      num_attention_heads=4,
      num_key_value_heads=2,
      max_position_embeddings=256,
      layer_types=list(_LAYER_TYPES),
      sliding_window=16,
      # Same structure as the released 7B / 32B configs: YaRN on the
      # full-attention layers only.
      rope_parameters={
          "full_attention": {
              "rope_type": "yarn",
              "rope_theta": 500000.0,
              "factor": 8.0,
              "original_max_position_embeddings": 32,
              "attention_factor": 1.2079441541679836,
              "beta_fast": 32.0,
              "beta_slow": 1.0,
          },
          "sliding_attention": {"rope_type": "default", "rope_theta": 500000.0},
      },
      rms_norm_eps=1e-6,
      bos_token_id=0,
      eos_token_id=1,
      pad_token_id=1,
  )
  cfg.update(kwargs)
  return configuration_olmo3.Olmo3Config(**cfg)


def _tiny_model(**kwargs) -> modeling_olmo3.Olmo3ForCausalLM:
  torch.manual_seed(0)
  model = modeling_olmo3.Olmo3ForCausalLM(_tiny_config(**kwargs)).to(
      torch.float32
  )
  with torch.no_grad():
    for name, p in model.named_parameters():
      if name.endswith("norm.weight"):
        p.copy_(1.0 + torch.randn_like(p) * 0.1)
      elif p.dim() >= 2:
        p.copy_(torch.randn_like(p) * 0.08)
  return model.eval()


def _gpu_config(**kwargs) -> exportable_module_config.ExportableModuleConfig:
  kwargs.setdefault("externalize_embedder", True)
  return exportable_module_config.ExportableModuleConfig(
      model="dummy",
      apply_gpu_composites=True,
      model_extension=olmo3_ext.Olmo3Extension(),
      **kwargs,
  )


def _tflite_ops(out_dir: str) -> tuple[set[str], set[int], list[str]]:
  """Returns (custom codes, builtin codes, composite names) of all tflites."""
  tflites = []
  for root, _, files in os.walk(out_dir):
    tflites += [os.path.join(root, f) for f in files if f.endswith(".tflite")]
  custom_codes, builtin_codes, composites = set(), set(), []
  for path in tflites:
    with open(path, "rb") as f:
      m = schema_fb.ModelT.InitFromPackedBuf(f.read(), 0)
    codes = [
        (max(oc.builtinCode, oc.deprecatedBuiltinCode), oc.customCode)
        for oc in m.operatorCodes
    ]
    for oc_builtin, oc_custom in codes:
      if oc_custom:
        custom_codes.add(oc_custom.decode())
      builtin_codes.add(oc_builtin)
    for sg in m.subgraphs:
      for op in sg.operators or []:
        b, _ = codes[op.opcodeIndex]
        if b == schema_fb.BuiltinOperator.STABLEHLO_COMPOSITE:
          name = getattr(op.builtinOptions2, "name", None)
          if name:
            composites.append(
                name.decode() if isinstance(name, bytes) else name
            )
  return custom_codes, builtin_codes, composites


class Olmo3Test(absltest.TestCase):

  def test_rope_selection_per_layer_type(self):
    cfg = _tiny_config()
    self.assertTrue(patch_lib.uses_rope_composite_for(cfg, "sliding_attention"))
    self.assertFalse(patch_lib.uses_rope_composite_for(cfg, "full_attention"))
    no_yarn = _tiny_config(
        rope_parameters={
            "full_attention": {"rope_type": "default", "rope_theta": 1e4},
            "sliding_attention": {"rope_type": "default", "rope_theta": 1e4},
        }
    )
    self.assertTrue(
        patch_lib.uses_rope_composite_for(no_yarn, "full_attention")
    )

  def test_patched_attention_layout(self):
    model = _tiny_model()
    with patch_lib.patch_olmo3_model(model, _gpu_config()):
      attns = [layer.self_attn for layer in model.model.layers]
      self.assertTrue(
          all(isinstance(a, patch_lib.FusedOlmo3Attention) for a in attns)
      )
      self.assertEqual([a.layer_type for a in attns], _LAYER_TYPES)
      self.assertEqual(
          [a.use_rope_composite for a in attns], [True, True, True, False]
      )
      self.assertEqual(tuple(attns[0].q_norm.weight.shape), (64,))
      self.assertEqual(tuple(attns[0].k_norm.weight.shape), (32,))

  def test_patch_numerical_parity_gpu_composites(self):
    model = _tiny_model()
    ext = olmo3_ext.Olmo3Extension()
    export_config = _gpu_config()
    self.assertTrue(export_config.use_rope_composite)
    self.assertTrue(export_config.use_swiglu_composite)
    # Longer than `sliding_window` (16) and `original_max_position_embeddings`
    # (32) so both the sliding mask and the YaRN frequencies matter.
    ids = torch.randint(0, _VOCAB, (1, 48))
    ext_testing.assert_patch_numerical_parity(
        ext,
        model,
        sample_kwargs={"input_ids": ids, "use_cache": False},
        export_config=export_config,
        atol=2e-4,
        rtol=2e-4,
    )

  def test_patch_numerical_parity_fused_without_composites(self):
    model = _tiny_model()
    ext = olmo3_ext.Olmo3Extension()
    export_config = exportable_module_config.ExportableModuleConfig(
        model="dummy",
        model_extension=ext,
        fuse_qkv=True,
        fuse_gate_up=True,
        use_swiglu_composite=False,
        use_rope_composite=False,
    )
    ids = torch.randint(0, _VOCAB, (1, 40))
    ext_testing.assert_patch_numerical_parity(
        ext,
        model,
        sample_kwargs={"input_ids": ids, "use_cache": False},
        export_config=export_config,
        atol=2e-4,
        rtol=2e-4,
    )
    with model_ext_patches.get_patch_context("olmo3", export_config):
      norm_patched = modeling_olmo3.Olmo3ForCausalLM(_tiny_config()).to(
          torch.float32
      )
    self.assertIsInstance(
        norm_patched.model.layers[0].self_attn.q_norm, patch_lib.Olmo3RMSNorm
    )
    norm_patched.load_state_dict(model.state_dict())
    norm_patched.eval()
    with torch.no_grad():
      ref_logits = model(input_ids=ids, use_cache=False).logits
      patched_logits = norm_patched(input_ids=ids, use_cache=False).logits
    torch.testing.assert_close(patched_logits, ref_logits, atol=2e-4, rtol=2e-4)

  def test_v2_weights_resolvable_from_hub_layout(self):
    names = ext_testing.assert_v2_weights_resolvable(
        olmo3_ext.Olmo3Extension(),
        _tiny_model(),
        export_config=_gpu_config(use_v2=True),
    )
    self.assertIn("model.model.layers.0.self_attn.qkv_proj.weight", names)
    self.assertIn("model.model.layers.3.self_attn.q_norm.weight", names)
    self.assertIn("model.model.layers.1.mlp.gate_up_proj.weight", names)
    self.assertIn(
        "model.model.layers.2.post_feedforward_layernorm.weight", names
    )

  def test_tiny_prefill_decode_torch_export(self):
    ext_testing.assert_tiny_prefill_decode_torch_export(
        olmo3_ext.Olmo3Extension(), _tiny_model()
    )

  def test_tiny_prefill_decode_torch_export_gpu_ring_buffer(self):
    ext_testing.assert_tiny_prefill_decode_torch_export(
        olmo3_ext.Olmo3Extension(),
        _tiny_model(),
        export_config=_gpu_config(
            prefill_lengths=[8],
            cache_length=64,
            cache_lengths=[64],
            externalize_embedder=True,
            sliding_window_ring_buffer_size=32,
            use_fused_sdpa_cache_update=True,
            experimental_use_fp16=True,
            extra_kwargs={"use_bool_mask": True},
        ),
    )

  def test_export_defaults(self):
    ext = olmo3_ext.Olmo3Extension()
    cfg = {"model_type": "olmo3", "sliding_window": 4096}
    kw = ext.get_export_defaults(cfg).export_kwargs
    self.assertEqual(kw["sliding_window_ring_buffer_size"], 4224)
    self.assertTrue(kw["use_fused_sdpa_cache_update"])
    self.assertEqual(kw["quantization_recipe"], "dynamic_wi4b32_afp32")
    self.assertTrue(kw["externalize_embedder"])
    self.assertTrue(kw["single_token_embedder"])
    npu = ext.get_export_defaults(cfg, target="npu:qualcomm").export_kwargs
    self.assertEqual(npu["quantization_recipe"], "dynamic_wi8_afp32")
    self.assertTrue(npu["externalize_embedder"])
    self.assertFalse(npu["single_token_embedder"])
    self.assertNotIn("sliding_window_ring_buffer_size", npu)

    model_cfg = _tiny_config()
    ok_cfg = _gpu_config(externalize_embedder=True)
    self.assertIs(ext.update_export_config(ok_cfg, model_cfg), ok_cfg)
    cpu_cfg = exportable_module_config.ExportableModuleConfig(
        model="dummy",
        apply_gpu_composites=False,
        externalize_embedder=True,
        sliding_window_ring_buffer_size=4224,
        use_fused_sdpa_cache_update=True,
        model_extension=ext,
    )
    ext.update_export_config(cpu_cfg, model_cfg)
    self.assertIsNone(cpu_cfg.sliding_window_ring_buffer_size)
    self.assertFalse(cpu_cfg.use_fused_sdpa_cache_update)
    with self.assertRaisesRegex(ValueError, "externalize_embedder"):
      ext.update_export_config(
          _gpu_config(externalize_embedder=False), model_cfg
      )

  def test_tiny_v2_export_emits_composites(self):
    out_dir = self.create_tempdir().full_path
    sigs = ext_testing.assert_tiny_v2_export(
        olmo3_ext.Olmo3Extension(),
        _tiny_model(),
        task="text_generation",
        output_dir=out_dir,
        cache_length=64,
        export_kwargs={
            "apply_gpu_composites": True,
            "quantization_recipe": None,
            "experimental_use_fp16": True,
            "use_bool_mask": True,
            "sliding_window_ring_buffer_size": 32,
            "use_fused_sdpa_cache_update": True,
        },
        execute_standard_tflites=False,
    )
    self.assertIn("model.tflite", sigs)
    self.assertEqual(sigs.get("embedder.tflite"), ["embedder"])
    _, builtin_codes, composites = _tflite_ops(out_dir)
    self.assertNotIn(
        schema_fb.BuiltinOperator.STABLEHLO_CUSTOM_CALL, builtin_codes
    )
    names = set(composites)
    self.assertIn("odml.rms_norm", names)
    self.assertIn("odml.swiglu", names)
    self.assertIn("odml.rope", names)
    self.assertIn("odml.fused_sdpa_cache_update", names)

    with open(os.path.join(out_dir, "model.tflite"), "rb") as f:
      m = schema_fb.ModelT.InitFromPackedBuf(f.read(), 0)
    codes = [
        max(oc.builtinCode, oc.deprecatedBuiltinCode) for oc in m.operatorCodes
    ]
    fc_input_types = []
    for sg in m.subgraphs:
      for op in sg.operators or []:
        if codes[op.opcodeIndex] == schema_fb.BuiltinOperator.FULLY_CONNECTED:
          fc_input_types.append(sg.tensors[op.inputs[0]].type)
    self.assertNotEmpty(fc_input_types)
    self.assertTrue(
        all(t == schema_fb.TensorType.FLOAT16 for t in fc_input_types),
        msg=f"Expected all FCs to take FLOAT16, got {fc_input_types}",
    )


if __name__ == "__main__":
  absltest.main()
