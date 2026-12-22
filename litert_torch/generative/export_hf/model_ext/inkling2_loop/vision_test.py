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
"""Unit, HF parity, and Converter V2 export tests for Inkling-2-Mini vision."""

import json
import os
import tempfile
import types
from typing import Any, cast
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import litert_torch
from litert_torch._convert import interface as converter_utils
from litert_torch.generative.export_hf import export as export_lib
from litert_torch.generative.export_hf.core import exportable_module_config
from litert_torch.generative.export_hf.model_ext import extension as extension_lib
from litert_torch.generative.export_hf.model_ext.inkling2_loop import extension as inkling2_ext
from litert_torch.generative.export_hf.model_ext.inkling2_loop import metadata_builder as inkling2_metadata
from litert_torch.generative.export_hf.model_ext.inkling2_loop import modeling_inkling2_loop_static
from litert_torch.generative.export_hf.model_ext.inkling2_loop import modeling_inkling2_vision_static
from litert_torch.generative.export_hf.model_ext.inkling2_loop import vision_exportable
import numpy as np
import safetensors.torch
import torch

from litert_quantizer import qtyping
from litert_quantizer.utils import tfl_flatbuffer_utils
from litert_lm_builder.runtime.proto import llm_metadata_pb2

try:
  from transformers.models.inkling2 import configuration_inkling2 as hf_inkling2_cfg  # pylint: disable=g-import-not-at-top
  from transformers.models.inkling2 import modeling_inkling2 as hf_inkling2_mod  # pylint: disable=g-import-not-at-top
except ImportError:
  hf_inkling2_cfg = None
  hf_inkling2_mod = None


def _make_tiny_configs(
    *,
    hidden_size: int = 32,
    num_layers: int = 2,
    num_heads: int = 4,
    patch_size: int = 4,
    merge_size: int = 2,
    posemb_grid_size: int = 4,
    projection_hidden_dim: int = 48,
    text_hidden_size: int = 24,
):
  if hf_inkling2_cfg is not None:
    hf_cfg = hf_inkling2_cfg.Inkling2VisionConfig(
        hidden_size=hidden_size,
        num_hidden_layers=num_layers,
        num_attention_heads=num_heads,
        patch_size=patch_size,
        spatial_merge_size=merge_size,
        mlp_ratio=2.0,
        posemb_grid_size=posemb_grid_size,
        projection_hidden_dim=projection_hidden_dim,
        projector_bias=False,
        text_hidden_size=text_hidden_size,
        layer_norm_eps=1e-5,
        layer_scale_init_value=0.1,
    )
  else:
    hf_cfg = None
  static_cfg = modeling_inkling2_vision_static.Inkling2VisionConfig(
      hidden_size=hidden_size,
      num_hidden_layers=num_layers,
      num_attention_heads=num_heads,
      native_patch_size=patch_size,
      adapter_merge_size=merge_size,
      mlp_ratio=2.0,
      posemb_grid_size=posemb_grid_size,
      projection_hidden_dim=projection_hidden_dim,
      projector_bias=False,
      text_hidden_size=text_hidden_size,
      layer_norm_eps=1e-5,
      layer_scale_init_value=0.1,
  )
  return hf_cfg, static_cfg


def _copy_hf_to_static_via_extension(
    hf_vision: Any,
    static_vision: modeling_inkling2_vision_static.Inkling2StaticVisionModel,
    *,
    use_raw_keys: bool = False,
) -> None:
  """Copies weights from HF `Inkling2VisionModel` via `resolve_checkpoint_tensor`."""
  hf_sd = hf_vision.state_dict()
  if use_raw_keys:
    raw_sd: dict[str, torch.Tensor] = {}
    for k, v in hf_sd.items():
      if k == "embeddings.position_embedding.weight":
        raw_sd["model.visual.backbone.embeddings.position_embedding"] = v
      elif k.startswith("embeddings."):
        raw_sd[f"model.visual.backbone.{k}"] = v
      elif k.startswith("pre_layernorm."):
        suffix = k.removeprefix("pre_layernorm.")
        raw_sd[f"model.visual.backbone.ln_pre.{suffix}"] = v
      elif k.startswith("merger.linear_1."):
        suffix = k.removeprefix("merger.linear_1.")
        raw_sd[f"model.visual.proj_in.{suffix}"] = v
      elif k.startswith("merger.linear_2."):
        suffix = k.removeprefix("merger.linear_2.")
        raw_sd[f"model.visual.proj_out.{suffix}"] = v
      elif k.startswith("layers."):
        rest = k.removeprefix("layers.")
        idx, suffix = rest.split(".", 1)
        remap = {
            "layernorm_before.weight": "ln_1.weight",
            "layernorm_before.bias": "ln_1.bias",
            "layernorm_after.weight": "ln_2.weight",
            "layernorm_after.bias": "ln_2.bias",
            "lambda_1": "ls_1.gamma",
            "lambda_2": "ls_2.gamma",
            "mlp.fc1.weight": "mlp.c_fc.weight",
            "mlp.fc1.bias": "mlp.c_fc.bias",
            "mlp.fc2.weight": "mlp.c_proj.weight",
            "mlp.fc2.bias": "mlp.c_proj.bias",
        }
        mapped = remap.get(suffix, suffix)
        raw_sd[f"model.visual.backbone.layers.{idx}.{mapped}"] = v
      else:
        raise AssertionError(f"Unhandled HF vision key: {k}")
    source_sd = raw_sd
  else:
    source_sd = {f"model.vision_tower.{k}": v for k, v in hf_sd.items()}

  ext = inkling2_ext.Inkling2LoopExtension()
  resolved = {}
  for name, _ in static_vision.named_parameters():
    tensor = ext.resolve_checkpoint_tensor(
        f"model.visual.{name}", source_sd.get
    )
    if tensor is None:
      raise AssertionError(f"Failed to resolve vision parameter: {name}")
    resolved[name] = tensor
  static_vision.load_state_dict(resolved, strict=True)


def _make_super_patches_and_positions(
    rows: int,
    cols: int,
    max_groups: int,
    patch_size: int,
    merge_size: int,
    seed: int = 0,
):
  """Builds both HF `pixel_values` `[R*C, m*P, m*P, 3]` and LiteRT padded inputs."""
  gen = torch.Generator().manual_seed(seed)
  sp_side = patch_size * merge_size
  num_valid = rows * cols
  pixel_values = torch.randn((num_valid, sp_side, sp_side, 3), generator=gen)
  image_grid_thw = torch.tensor([[1, rows, cols]], dtype=torch.long)

  group_dim = sp_side * sp_side * 3
  images = torch.zeros((1, max_groups, group_dim), dtype=torch.float32)
  images[0, :num_valid] = pixel_values.reshape(num_valid, group_dim)

  positions_xy = torch.full((1, max_groups, 2), -1, dtype=torch.int32)
  idx = 0
  for mh in range(rows):
    for mw in range(cols):
      positions_xy[0, idx, 0] = mw
      positions_xy[0, idx, 1] = mh
      idx += 1
  return pixel_values, image_grid_thw, images, positions_xy


class Inkling2VisionTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name="smaller_than_posemb_grid_hf_keys",
          rows=1,
          cols=2,
          max_groups=6,
          posemb_grid_size=4,
          use_raw_keys=False,
      ),
      dict(
          testcase_name="exact_posemb_grid_raw_keys",
          rows=2,
          cols=2,
          max_groups=4,
          posemb_grid_size=4,
          use_raw_keys=True,
      ),
      dict(
          testcase_name="larger_than_posemb_grid_border_clamp_raw_keys",
          rows=3,
          cols=4,
          max_groups=16,
          posemb_grid_size=4,
          use_raw_keys=True,
      ),
      dict(
          testcase_name="rectangular_padded_raw_keys",
          rows=2,
          cols=5,
          max_groups=16,
          posemb_grid_size=4,
          use_raw_keys=True,
      ),
  )
  def test_static_vision_matches_hf_inkling2_vision(
      self,
      rows: int,
      cols: int,
      max_groups: int,
      posemb_grid_size: int,
      use_raw_keys: bool,
  ):
    if hf_inkling2_mod is None:
      self.skipTest("transformers.models.inkling2 not installed.")
    torch.manual_seed(42)
    hf_cfg, static_cfg = _make_tiny_configs(posemb_grid_size=posemb_grid_size)
    hf_vision = hf_inkling2_mod.Inkling2VisionModel(hf_cfg).eval()
    # Initialize non-zero class/pos embeddings so [CLS]/LayerScale are tested.
    with torch.no_grad():
      hf_vision.embeddings.class_embedding.normal_(0.0, 0.2)
      hf_vision.embeddings.cls_position_embedding.normal_(0.0, 0.2)
      hf_vision.embeddings.position_embedding.weight.normal_(0.0, 0.2)

    static_vision = modeling_inkling2_vision_static.Inkling2StaticVisionModel(
        static_cfg
    ).eval()
    _copy_hf_to_static_via_extension(
        hf_vision, static_vision, use_raw_keys=use_raw_keys
    )

    pixel_values, image_grid_thw, images, positions_xy = (
        _make_super_patches_and_positions(
            rows=rows,
            cols=cols,
            max_groups=max_groups,
            patch_size=static_cfg.patch_size,
            merge_size=static_cfg.spatial_merge_size,
            seed=123,
        )
    )

    with torch.no_grad():
      hf_out = hf_vision(
          pixel_values=pixel_values, image_grid_thw=image_grid_thw
      )
      hf_mm = hf_out.pooler_output  # [rows*cols, text_hidden_size]

      features = static_vision.encode_super_patches_dynamic(
          images, positions_xy
      )
      static_mm = static_vision.merge_features(features)[0, : rows * cols]

    max_diff = (hf_mm - static_mm).abs().max().item()
    self.assertLess(
        max_diff,
        1e-4,
        f"Static vision mismatch against HF (rows={rows}, cols={cols}, "
        f"max_groups={max_groups}): max_abs_diff={max_diff}",
    )

  def test_converter_v2_export_vision_encoder_and_adapter(self):
    if hf_inkling2_mod is None:
      self.skipTest("transformers.models.inkling2 not installed.")
    torch.manual_seed(7)
    hf_cfg, static_cfg = _make_tiny_configs(
        hidden_size=32,
        num_layers=2,
        num_heads=4,
        patch_size=4,
        merge_size=2,
        posemb_grid_size=4,
        projection_hidden_dim=48,
        text_hidden_size=24,
    )
    hf_vision = hf_inkling2_mod.Inkling2VisionModel(hf_cfg).eval()
    with torch.no_grad():
      hf_vision.embeddings.class_embedding.normal_(0.0, 0.2)
      hf_vision.embeddings.cls_position_embedding.normal_(0.0, 0.2)
      hf_vision.embeddings.position_embedding.weight.normal_(0.0, 0.2)

    text_cfg = modeling_inkling2_loop_static.Inkling2LoopTextConfig(
        hidden_size=24,
        num_hidden_layers=4,
        vocab_size=64,
        unpadded_vocab_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        swa_head_dim=8,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        local_layer_ids=[0, 1, 2],
        n_layers_per_attn_res_block=2,
        loop_config={
            "core_start": 1,
            "core_end": 3,
            "num_passes": 2,
            "gate_rank": 8,
            "is_varloop": False,
        },
    )
    composite_cfg = modeling_inkling2_loop_static.Inkling2LoopConfig(
        text_config=text_cfg,
        vision_config=vars(static_cfg),
    )
    mm_model = (
        modeling_inkling2_vision_static.Inkling2LoopStaticForConditionalGeneration(
            composite_cfg
        ).eval()
    )
    _copy_hf_to_static_via_extension(
        hf_vision, mm_model.model.visual, use_raw_keys=True
    )

    export_cfg = exportable_module_config.ExportableModuleConfig(
        model="tiny_inkling2",
        task=extension_lib.ExportTask.IMAGE_TEXT_TO_TEXT,
        use_v2=True,
        apply_gpu_composites=True,
        extra_kwargs={"vision_image_size": 32},
    )
    encoder_mod = (
        vision_exportable.LiteRTExportableModuleForInkling2VisionEncoder(
            mm_model, export_cfg
        ).eval()
    )
    adapter_mod = (
        vision_exportable.LiteRTExportableModuleForInkling2VisionAdapter(
            mm_model, export_cfg, tokenizer=None
        ).eval()
    )

    enc_samples = encoder_mod.get_sample_inputs(
        composite_cfg, vision_image_size=32
    )
    self.assertIn("vision_16", enc_samples)
    adap_samples = adapter_mod.get_sample_inputs(
        composite_cfg, vision_image_size=32
    )
    self.assertIn("vision_adapter", adap_samples)

    with tempfile.TemporaryDirectory() as tmpdir:
      enc_path = os.path.join(tmpdir, "vision_encoder.tflite")
      adap_path = os.path.join(tmpdir, "vision_adapter.tflite")

      enc_converter = converter_utils.Converter()
      for sig_name, (sig_inputs, _) in enc_samples.items():
        enc_converter.add_signature(
            sig_name, encoder_mod, sample_kwargs=sig_inputs
        )
      enc_converter.convert(use_v2=True, output_file_path=enc_path)

      adap_converter = converter_utils.Converter()
      for sig_name, (sig_inputs, _) in adap_samples.items():
        adap_converter.add_signature(
            sig_name, adapter_mod, sample_kwargs=sig_inputs
        )
      adap_converter.convert(use_v2=True, output_file_path=adap_path)

      self.assertTrue(os.path.isfile(enc_path))
      self.assertTrue(os.path.isfile(adap_path))
      with open(enc_path, "rb") as f:
        self.assertIn(b"odml.scaled_dot_product_attention", f.read())

      # Verify numerical parity between exported TFLite models and HF on a
      # padded rectangular image (2x3 super-patches inside 16-slot budget).
      pixel_values, image_grid_thw, images, positions_xy = (
          _make_super_patches_and_positions(
              rows=2,
              cols=3,
              max_groups=16,
              patch_size=static_cfg.patch_size,
              merge_size=static_cfg.spatial_merge_size,
              seed=99,
          )
      )
      with torch.no_grad():
        hf_mm = (
            hf_vision(pixel_values=pixel_values, image_grid_thw=image_grid_thw)
            .pooler_output.numpy()
        )

      enc_loaded = litert_torch.load(enc_path)
      enc_out = cast(
          dict[str, Any],
          enc_loaded(
              images=images.numpy(),
              positions_xy=positions_xy.numpy(),
              signature_name="vision_16",
          ),
      )
      adap_loaded = litert_torch.load(adap_path)
      adap_out = cast(
          dict[str, Any],
          adap_loaded(
              soft_tokens=enc_out["features"],
              signature_name="vision_adapter",
          ),
      )
      tfl_mm = np.asarray(adap_out["mm_embedding"])[0, :6]
      max_diff = float(np.max(np.abs(hf_mm - tfl_mm)))
      self.assertLess(
          max_diff, 1e-3, f"TFLite vs HF diff too large: {max_diff}"
      )

  def test_extension_defaults_and_multimodal_hooks(self):
    ext = inkling2_ext.Inkling2LoopExtension()
    vlm_defaults = ext.get_export_defaults(
        {"vision_config": {"hidden_size": 1024}}
    )
    self.assertEqual(
        vlm_defaults.task, extension_lib.ExportTask.IMAGE_TEXT_TO_TEXT
    )
    self.assertTrue(vlm_defaults.export_kwargs["export_vision_encoder"])
    self.assertTrue(vlm_defaults.export_kwargs["externalize_embedder"])

    text_defaults = ext.get_export_defaults(
        {"vision_config": {"hidden_size": 1024}},
        task=extension_lib.ExportTask.TEXT_GENERATION,
    )
    self.assertEqual(
        text_defaults.task, extension_lib.ExportTask.TEXT_GENERATION
    )
    self.assertNotIn("export_vision_encoder", text_defaults.export_kwargs)

    spec = ext.get_vision_exportables(
        modeling_inkling2_loop_static.Inkling2LoopConfig()
    )
    self.assertIs(
        spec.encoder_cls,
        vision_exportable.LiteRTExportableModuleForInkling2VisionEncoder,
    )
    self.assertIs(
        spec.adapter_cls,
        vision_exportable.LiteRTExportableModuleForInkling2VisionAdapter,
    )
    self.assertIsNone(spec.eoi_cls)

    # Verify `model.language_model.*` prefix normalization for VLM wrapper.
    fake_raw = {"model.llm.embed.weight": torch.ones((4, 8))}
    resolved = ext.resolve_checkpoint_tensor(
        "model.language_model.embed_tokens.weight", fake_raw.get
    )
    self.assertIsNotNone(resolved)
    self.assertTrue(torch.equal(resolved, fake_raw["model.llm.embed.weight"]))

  def test_sdpa_composite_parity_and_all_padded_finite(self):
    torch.manual_seed(13)
    _, static_cfg = _make_tiny_configs()
    static_vision = modeling_inkling2_vision_static.Inkling2StaticVisionModel(
        static_cfg
    ).eval()
    _, _, images, positions_xy = _make_super_patches_and_positions(
        rows=2,
        cols=3,
        max_groups=16,
        patch_size=static_cfg.patch_size,
        merge_size=static_cfg.spatial_merge_size,
        seed=21,
    )
    with torch.no_grad():
      static_vision.set_use_sdpa_composite(False)
      out_eager = static_vision.encode_super_patches_dynamic(
          images, positions_xy
      )
      static_vision.set_use_sdpa_composite(True)
      out_composite = static_vision.encode_super_patches_dynamic(
          images, positions_xy
      )
    self.assertLess(
        (out_eager - out_composite).abs().max().item(),
        1e-5,
    )

    # All-padded `positions_xy == -1` must not divide by zero (`grid_w == 0`).
    all_padded_pos = torch.full((1, 16, 2), -1, dtype=torch.int32)
    with torch.no_grad():
      out_padded = static_vision.encode_super_patches_dynamic(
          torch.zeros_like(images), all_padded_pos
      )
    self.assertTrue(torch.isfinite(out_padded).all().item())

  def test_vision_image_size_validation(self):
    ext = inkling2_ext.Inkling2LoopExtension()
    cfg = modeling_inkling2_loop_static.Inkling2LoopConfig(
        vision_config={"native_patch_size": 20, "adapter_merge_size": 2}
    )
    for bad_size in (0, -40):
      with self.assertRaises(ValueError):
        vision_exportable.resolve_vision_image_size(cfg, bad_size)

    bad_export_cfg = exportable_module_config.ExportableModuleConfig(
        model="tiny",
        task=exportable_module_config.ExportTask.IMAGE_TEXT_TO_TEXT,
        export_vision_encoder=True,
        extra_kwargs={"vision_image_size": 0},
    )
    with self.assertRaises(ValueError):
      ext.build_llm_metadata(
          types.SimpleNamespace(model_config=cfg),
          bad_export_cfg,
          types.SimpleNamespace(),
          llm_metadata_pb2.LlmMetadata(),
      )

  def test_build_llm_metadata_loads_canonical_and_syncs_vision_image_size(self):
    ext = inkling2_ext.Inkling2LoopExtension()
    cfg = modeling_inkling2_loop_static.Inkling2LoopConfig(
        vision_config={"native_patch_size": 20, "adapter_merge_size": 2}
    )
    vlm_export = exportable_module_config.ExportableModuleConfig(
        model="tiny",
        task=exportable_module_config.ExportTask.IMAGE_TEXT_TO_TEXT,
        cache_length=8192,
        export_vision_encoder=True,
        extra_kwargs={"vision_image_size": 640},
    )
    vlm_meta = ext.build_llm_metadata(
        types.SimpleNamespace(model_config=cfg),
        vlm_export,
        types.SimpleNamespace(),
        llm_metadata_pb2.LlmMetadata(),
    )
    has_canonical = (
        inkling2_metadata.load_canonical_inkling2_llm_metadata() is not None
    )
    self.assertEqual(vlm_meta.max_num_tokens, 8192)
    if has_canonical:
      self.assertTrue(vlm_meta.supports_thinking)
      self.assertTrue(vlm_meta.supports_function_calling)
      self.assertTrue(vlm_meta.jinja_prompt_template)
    self.assertTrue(vlm_meta.llm_model_type.generic_model.image_enabled)
    self.assertEqual(vlm_meta.llm_model_type.generic_model.patch_width, 20)
    self.assertEqual(vlm_meta.llm_model_type.generic_model.patch_height, 20)
    self.assertEqual(
        vlm_meta.llm_model_type.generic_model.max_num_patches, 1024
    )

    text_export = exportable_module_config.ExportableModuleConfig(
        model="tiny",
        cache_length=4096,
        export_vision_encoder=False,
    )
    text_meta = ext.build_llm_metadata(
        types.SimpleNamespace(model_config=cfg),
        text_export,
        types.SimpleNamespace(),
        llm_metadata_pb2.LlmMetadata(),
    )
    self.assertEqual(text_meta.max_num_tokens, 4096)
    if has_canonical:
      self.assertTrue(text_meta.jinja_prompt_template)
    self.assertFalse(text_meta.llm_model_type.generic_model.image_enabled)

    # Verify canonical copy + `use_jinja_template=False` opt-out even in OSS
    # environments where the canonical pbtext file is not bundled on disk.
    fake_canonical = llm_metadata_pb2.LlmMetadata(
        jinja_prompt_template="<canonical>",
    )
    fake_canonical.stop_tokens.add().token_str = "<canonical_stop>"
    with mock.patch.object(
        inkling2_metadata,
        "load_canonical_inkling2_llm_metadata",
        return_value=fake_canonical,
    ):
      copied = ext.build_llm_metadata(
          types.SimpleNamespace(model_config=cfg),
          text_export,
          types.SimpleNamespace(),
          llm_metadata_pb2.LlmMetadata(),
      )
      self.assertEqual(copied.jinja_prompt_template, "<canonical>")
      self.assertEqual(
          [t.token_str for t in copied.stop_tokens], ["<canonical_stop>"]
      )

      # Disabling canonical metadata via `use_jinja_template=False` (as
      # `export._resolve_plan` sets for `"none"` override) must preserve
      # synthesized metadata instead of overwriting it.
      custom_meta = llm_metadata_pb2.LlmMetadata()
      custom_meta.stop_tokens.add().token_str = "<custom_stop>"
      custom_export = exportable_module_config.ExportableModuleConfig(
          model="tiny",
          cache_length=4096,
          use_jinja_template=False,
          export_vision_encoder=False,
      )
      preserved = ext.build_llm_metadata(
          types.SimpleNamespace(model_config=cfg),
          custom_export,
          types.SimpleNamespace(),
          custom_meta,
      )
      self.assertEqual(
          [t.token_str for t in preserved.stop_tokens], ["<custom_stop>"]
      )
      self.assertEqual(preserved.jinja_prompt_template, "")

  def test_vision_config_from_unwrapped_text_config_and_guard(self):
    # Bare text-only config must not silently fall through to defaults.
    text_only_cfg = modeling_inkling2_loop_static.Inkling2LoopTextConfig()
    with self.assertRaises(ValueError):
      modeling_inkling2_vision_static.Inkling2VisionConfig.from_any(
          text_only_cfg
      )

    # Unwrapped text config from Inkling2LoopStaticForConditionalGeneration
    # retains access to custom vision_config dimensions for
    # `get_llm_model_type_proto`.
    tiny_text_cfg = modeling_inkling2_loop_static.Inkling2LoopTextConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        local_layer_ids=[0, 1],
        n_layers_per_attn_res_block=2,
        loop_config={
            "core_start": 0,
            "core_end": 2,
            "num_passes": 1,
            "gate_rank": 4,
            "is_varloop": False,
        },
    )
    composite_cfg = modeling_inkling2_loop_static.Inkling2LoopConfig(
        text_config=tiny_text_cfg,
        vision_config={
            "model_type": "inkling2_vision",
            "hidden_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "native_patch_size": 16,
            "adapter_merge_size": 4,
            "mlp_ratio": 2.0,
            "posemb_grid_size": 4,
            "projection_hidden_dim": 16,
            "text_hidden_size": 16,
        },
    )
    vlm = modeling_inkling2_vision_static.Inkling2LoopStaticForConditionalGeneration(
        composite_cfg
    )
    unwrapped_text_cfg = vlm.get_text_model().config
    ext = inkling2_ext.Inkling2LoopExtension()
    vlm_export = exportable_module_config.ExportableModuleConfig(
        model="tiny",
        task=exportable_module_config.ExportTask.IMAGE_TEXT_TO_TEXT,
        export_vision_encoder=True,
        extra_kwargs={"vision_image_size": 128},
    )
    model_type = ext.get_llm_model_type_proto(unwrapped_text_cfg, vlm_export)
    self.assertEqual(model_type.generic_model.patch_width, 16)
    self.assertEqual(model_type.generic_model.patch_height, 16)
    self.assertEqual(model_type.generic_model.pooling_kernel_size, 4)
    self.assertEqual(model_type.generic_model.max_num_patches, 64)

  def test_get_llm_model_type_proto(self):
    ext = inkling2_ext.Inkling2LoopExtension()
    cfg = modeling_inkling2_loop_static.Inkling2LoopConfig(
        vision_config={"native_patch_size": 20, "adapter_merge_size": 2}
    )
    vlm_export = exportable_module_config.ExportableModuleConfig(
        model="tiny",
        task=exportable_module_config.ExportTask.IMAGE_TEXT_TO_TEXT,
        export_vision_encoder=True,
        extra_kwargs={"vision_image_size": 160},
    )
    vlm_type = ext.get_llm_model_type_proto(cfg, vlm_export)
    gm = vlm_type.generic_model
    self.assertTrue(gm.image_enabled)
    self.assertEqual(gm.patch_width, 20)
    self.assertEqual(gm.patch_height, 20)
    self.assertEqual(gm.pooling_kernel_size, 2)
    self.assertEqual(gm.max_num_patches, 64)
    self.assertFalse(gm.add_image_end)
    if "emit_positions" in gm.DESCRIPTOR.fields_by_name:
      self.assertTrue(gm.emit_positions)
    if "merge_patches" in gm.DESCRIPTOR.fields_by_name:
      self.assertTrue(gm.merge_patches)
    if "normalization_config" in gm.DESCRIPTOR.fields_by_name:
      self.assertTrue(gm.HasField("normalization_config"))
      self.assertSequenceEqual(
          list(gm.normalization_config.mean), [0.5, 0.5, 0.5]
      )
      self.assertSequenceEqual(
          list(gm.normalization_config.std), [0.5, 0.5, 0.5]
      )
      self.assertAlmostEqual(
          gm.normalization_config.rescale_factor, 1.0 / 255.0, places=6
      )

    text_export = exportable_module_config.ExportableModuleConfig(
        model="tiny",
        export_vision_encoder=False,
    )
    text_type = ext.get_llm_model_type_proto(cfg, text_export)
    text_gm = text_type.generic_model
    self.assertFalse(text_gm.image_enabled)
    if "normalization_config" in text_gm.DESCRIPTOR.fields_by_name:
      self.assertFalse(text_gm.HasField("normalization_config"))

  def test_end_to_end_multimodal_export_pipeline(self):
    torch.manual_seed(11)
    # Dimensions divisible by 32 for recipe_w4b32_moe.json BLOCKWISE_32 MoE.
    text_cfg = modeling_inkling2_loop_static.Inkling2LoopTextConfig(
        hidden_size=32,
        num_hidden_layers=4,
        vocab_size=64,
        unpadded_vocab_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        swa_head_dim=8,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        local_layer_ids=[0, 1, 2],
        n_layers_per_attn_res_block=2,
        loop_config={
            "core_start": 1,
            "core_end": 3,
            "num_passes": 2,
            "gate_rank": 8,
            "is_varloop": False,
        },
    )
    vision_dict = {
        "model_type": "inkling2_vision",
        "hidden_size": 32,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "native_patch_size": 4,
        "adapter_merge_size": 2,
        "mlp_ratio": 2.0,
        "posemb_grid_size": 4,
        "projection_hidden_dim": 32,
        "projector_bias": False,
        "text_hidden_size": 32,
        "layer_norm_eps": 1e-5,
    }
    composite_cfg = modeling_inkling2_loop_static.Inkling2LoopConfig(
        text_config=text_cfg,
        vision_config=vision_dict,
    )
    mm_model = (
        modeling_inkling2_vision_static.Inkling2LoopStaticForConditionalGeneration(
            composite_cfg
        ).eval()
    )
    with torch.no_grad():
      for p in mm_model.parameters():
        p.normal_(0.0, 0.05)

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
      cfg_json = {
          "model_type": "inkling2_loop",
          "eos_token_id": 2,
          "text_config": text_cfg.to_dict(),
          "vision_config": vision_dict,
      }
      with open(os.path.join(ckpt_dir, "config.json"), "w") as f:
        json.dump(cfg_json, f)
      vocab = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3}
      for idx in range(4, text_cfg.vocab_size):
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
      with open(os.path.join(ckpt_dir, "processor_config.json"), "w") as f:
        json.dump(
            {
                "image_processor": {
                    "do_convert_rgb": True,
                    "do_normalize": True,
                    "do_rescale": True,
                    "image_mean": [0.5, 0.5, 0.5],
                    "image_processor_type": "Inkling2ImageProcessor",
                    "image_std": [0.5, 0.5, 0.5],
                    "rescale_factor": 1.0 / 255.0,
                    "size": {"height": 8, "width": 8},
                },
                "image_token": "<|unused_200054|>",
                "processor_class": "Inkling2Processor",
            },
            f,
        )
      # Save weights with `model.language_model.*` + raw `model.visual.*`
      # keys to verify full Converter V2 multimodal streaming end-to-end.
      sd: dict[str, torch.Tensor] = {}
      for k, v in mm_model.state_dict().items():
        t = v.detach().cpu().to(torch.bfloat16).contiguous()
        if k == "model.visual.backbone.embeddings.pos_embed_proj.weight":
          sd["model.visual.backbone.embeddings.position_embedding"] = (
              t.transpose(0, 1).contiguous()
          )
        elif k.endswith(".ls_1_gamma"):
          sd[k.removesuffix(".ls_1_gamma") + ".ls_1.gamma"] = t
        elif k.endswith(".ls_2_gamma"):
          sd[k.removesuffix(".ls_2_gamma") + ".ls_2.gamma"] = t
        elif k.startswith("model.visual.merger."):
          sd["model.visual." + k.removeprefix("model.visual.merger.")] = t
        else:
          sd[k] = t
      safetensors.torch.save_file(
          sd, os.path.join(ckpt_dir, "model.safetensors")
      )

      export_lib.export(
          model=ckpt_dir,
          output_dir=out_dir,
          task="image_text_to_text",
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
          vision_image_size=32,
      )

      out_files = set(os.listdir(out_dir))
      self.assertTrue(
          any(f.endswith(".litertlm") for f in out_files),
          f"Expected .litertlm output in {sorted(out_files)}",
      )
      for expected_name in (
          "embedder",
          "vision_encoder",
          "vision_adapter",
      ):
        self.assertTrue(
            any(
                expected_name in f and f.endswith(".tflite") for f in out_files
            ),
            f"Expected {expected_name} .tflite in {sorted(out_files)}",
        )

      # Verify GPU delegate compatibility of the exported vision encoder:
      # `odml.scaled_dot_product_attention` composites are present, with zero
      # `BFLOAT16` tensors (rejected by ML Drift GPU) and zero `RELU_0_TO_1`
      # ops (unsupported by OpenCL/XNNPACK).
      ve_files = [
          f
          for f in sorted(out_files)
          if "vision_encoder" in f and f.endswith(".tflite")
      ]
      self.assertNotEmpty(ve_files)
      fb_model = tfl_flatbuffer_utils.read_model(
          os.path.join(out_dir, ve_files[0])
      )
      bf16_tensors = []
      relu_0_to_1_ops = []
      sdpa_composites = 0
      for sg_idx, sg in enumerate(fb_model.subgraphs):
        for t in sg.tensors:
          if t.type == qtyping.TensorType.BFLOAT16:
            bf16_tensors.append((sg_idx, t.name))
        for op_idx, op in enumerate(sg.operators):
          op_code = fb_model.operatorCodes[op.opcodeIndex]
          builtin = max(op_code.deprecatedBuiltinCode, op_code.builtinCode)
          if builtin == qtyping.BuiltinOperator.RELU_0_TO_1:
            relu_0_to_1_ops.append((sg_idx, op_idx))
          elif (
              builtin == qtyping.BuiltinOperator.STABLEHLO_COMPOSITE
              and getattr(op, "builtinOptions2", None) is not None
          ):
            comp_name = getattr(op.builtinOptions2, "name", b"")
            if isinstance(comp_name, bytes):
              comp_name = comp_name.decode("utf-8", errors="ignore")
            if comp_name == "odml.scaled_dot_product_attention":
              sdpa_composites += 1
      self.assertEqual(
          sdpa_composites,
          2,
          "Expected 2 SDPA composites in vision encoder, got"
          f" {sdpa_composites}",
      )
      self.assertEmpty(
          bf16_tensors,
          f"Found BFLOAT16 tensors in vision encoder: {bf16_tensors}",
      )
      self.assertEmpty(
          relu_0_to_1_ops,
          f"Found RELU_0_TO_1 ops in vision encoder: {relu_0_to_1_ops}",
      )


if __name__ == "__main__":
  absltest.main()
