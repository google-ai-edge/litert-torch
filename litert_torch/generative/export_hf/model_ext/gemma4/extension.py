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
"""Built-in `ModelExtension` for Gemma 4 (`gemma4`, `gemma4_text`).

Full-featured multimodal extension illustrating:
- Custom architecture-specific export flag registration via `extra_kwargs_keys`
  (`'gemma4_vision_token_budgets'`, e.g. `--gemma4_vision_token_budgets=70,140`,
  and the legacy single-budget `'gemma4_vision_max_soft_tokens'`; see
  `gemma4/vision_budgets.py`).
- Conditional custom prefill/decode exportables (both standard and split-cache)
  and `'per_layer_embedder'` auxiliary submodel when
  `hidden_size_per_layer_input` is active (`gemma4/exportable_module.py`,
  `gemma4/split_cache_exportable_module.py`).
- Vision encoder, adapter, and end-of-image (EOI) exportables
  (`gemma4/vision_exportable.py`).
- Audio encoder, adapter, and end-of-audio (EOA) exportables
  (`gemma4/audio_exportable.py`).
- Multimodal `LlmMetadata` builder (`gemma4/metadata_builder.py`) and runtime
  layer patches (`gemma4/patch.py`).
"""

import dataclasses
from typing import Any, Callable

from litert_torch.generative.export_hf.model_ext import extension as extension_lib
from litert_torch.generative.export_hf.model_ext.gemma4 import audio_exportable as gemma4_audio_exportable
from litert_torch.generative.export_hf.model_ext.gemma4 import exportable_module as gemma4_exportable
from litert_torch.generative.export_hf.model_ext.gemma4 import metadata_builder as gemma4_metadata_builder
# Registers gemma4 patches.
from litert_torch.generative.export_hf.model_ext.gemma4 import patch as _
from litert_torch.generative.export_hf.model_ext.gemma4 import split_cache_exportable_module as gemma4_split_cache_exportable_module
from litert_torch.generative.export_hf.model_ext.gemma4 import vision_budgets as gemma4_vision_budgets
from litert_torch.generative.export_hf.model_ext.gemma4 import vision_exportable as gemma4_vision_exportable

import torch


@extension_lib.register_model_extension(override=False)
class Gemma4Extension(extension_lib.ModelExtension):
  """Built-in extension for Gemma 4 text, vision, and audio models."""

  model_types = (
      'gemma4',
      'gemma4_text',
  )
  extra_kwargs_keys = gemma4_vision_budgets.EXTRA_KWARGS_KEYS

  def resolve_checkpoint_tensor(
      self,
      param_name: str,
      try_load: Callable[[str], Any],
      model_config: Any = None,
      export_config: Any = None,
  ) -> torch.Tensor | None:
    """Builds `qkv_proj` of `attention_k_eq_v` layers for the composite.

    With `use_qkv_norm_rope_composite`, these layers fuse `k_proj` into the
    value slot of `qkv_proj` (`FusedGemma4TextAttention.value_from_key`), so
    the fused weight is `[q_proj; k_proj; k_proj]`.

    Args:
      param_name: Export module parameter name.
      try_load: Loads a checkpoint tensor by name, or returns `None`.
      model_config: The loaded model config.
      export_config: The active `ExportableModuleConfig`.

    Returns:
      The fused tensor, or `None` to fall back to the standard resolution.
    """
    if not getattr(export_config, 'use_qkv_norm_rope_composite', False):
      return None
    head, sep, tail = param_name.rpartition('.self_attn.qkv_proj.')
    if not sep or tail not in ('weight', 'bias'):
      return None
    text_config = (
        model_config.get_text_config()
        if hasattr(model_config, 'get_text_config')
        else getattr(model_config, 'text_config', model_config)
    )
    if not getattr(text_config, 'attention_k_eq_v', False):
      return None
    layer_idx = head.rpartition('.')[2]
    layer_types = getattr(text_config, 'layer_types', None)
    if (
        not layer_idx.isdigit()
        or not layer_types
        or layer_types[int(layer_idx)] == 'sliding_attention'
    ):
      return None
    q = try_load(f'{head}.self_attn.q_proj.{tail}')
    k = try_load(f'{head}.self_attn.k_proj.{tail}')
    if q is None or k is None:
      return None
    return torch.cat([q, k, k], dim=0)

  def update_export_config(self, export_config, model_config):
    """See base class."""
    text_config = (
        model_config.get_text_config()
        if hasattr(model_config, 'get_text_config')
        else getattr(model_config, 'text_config', model_config)
    )
    if (
        getattr(text_config, 'hidden_size_per_layer_input', 0)
        and not export_config.externalize_embedder
    ):
      export_config = dataclasses.replace(
          export_config,
          externalize_embedder=True,
          single_token_embedder=not export_config.split_cache,
      )
    return export_config

  def get_export_defaults(self, config_dict, task=None, target='cpu_gpu'):
    """See base class."""
    model_type = config_dict.get('model_type')
    has_audio = bool(config_dict.get('audio_config'))
    has_vision = (
        model_type == 'gemma4'
        and config_dict.get('vision_config', True) is not None
    )
    if task is None:
      if model_type == 'gemma4' and has_audio:
        resolved_task = extension_lib.ExportTask.MULTIMODAL_LM
      elif model_type == 'gemma4' and has_vision:
        resolved_task = extension_lib.ExportTask.IMAGE_TEXT_TO_TEXT
      else:
        resolved_task = extension_lib.ExportTask.TEXT_GENERATION
    else:
      resolved_task = task
    export_vision = resolved_task in (
        extension_lib.ExportTask.IMAGE_TEXT_TO_TEXT,
        extension_lib.ExportTask.MULTIMODAL_LM,
    )
    export_audio = resolved_task == extension_lib.ExportTask.MULTIMODAL_LM
    is_npu = str(target or '').startswith('npu')
    return extension_lib.ExportDefaults(
        task=resolved_task,
        export_kwargs={
            'quantization_recipe': (
                'dynamic_wi8_afp32' if is_npu else 'dynamic_wi4b32_afp32'
            ),
            'externalize_embedder': True,
            'single_token_embedder': not is_npu,
            'export_vision_encoder': export_vision,
            'export_audio_encoder': export_audio,
            **gemma4_metadata_builder.default_export_metadata_kwargs(
                extension_lib.text_config_dict(config_dict)
            ),
        },
    )

  def get_prefill_decode_exportables(self, model_config, export_config):
    """See base class."""
    if model_config.get_text_config().hidden_size_per_layer_input:
      assert (
          export_config.externalize_embedder
      ), 'External embedder is required for Gemma4.'
      print('Using Gemma4 exportables.')
      if export_config.split_cache:
        return (
            gemma4_split_cache_exportable_module.LiteRTSplitCacheExportableModuleForDecoderOnlyLMPrefill,
            gemma4_split_cache_exportable_module.LiteRTSplitCacheExportableModuleForDecoderOnlyLMGenerate,
        )
      return (
          gemma4_exportable.LiteRTExportableModuleForDecoderOnlyLMPrefillExternalEmbedder,
          gemma4_exportable.LiteRTExportableModuleForDecoderOnlyLMGenerateExternalEmbedder,
      )
    return None

  def get_vision_exportables(self, model_config, export_config=None):
    """See base class."""
    del model_config, export_config
    return extension_lib.VisionExportablesSpec(
        encoder_cls=(
            gemma4_vision_exportable.LiteRTExportableModuleForGemma4VisionEncoder
        ),
        adapter_cls=(
            gemma4_vision_exportable.LiteRTExportableModuleForGemma4VisionAdapter
        ),
        eoi_cls=(
            gemma4_vision_exportable.LiteRTExportableModuleForGemma4EndOfImage
        ),
    )

  def get_audio_exportables(self, model_config, export_config=None):
    """See base class."""
    del model_config, export_config
    return extension_lib.AudioExportablesSpec(
        encoder_cls=(
            gemma4_audio_exportable.LiteRTExportableModuleForGemma4AudioEncoder
        ),
        adapter_cls=(
            gemma4_audio_exportable.LiteRTExportableModuleForGemma4AudioAdapter
        ),
        eoa_cls=(
            gemma4_audio_exportable.LiteRTExportableModuleForGemma4EndOfAudio
        ),
    )

  def get_additional_exportables(self, model_config, export_config=None):
    """See base class."""
    del export_config
    if not model_config.get_text_config().hidden_size_per_layer_input:
      return {}
    return {
        'per_layer_embedder': (
            gemma4_exportable.LiteRTExportableModuleForPerLayerEmbedder
        ),
    }

  def build_llm_metadata(
      self,
      source_model_artifacts,
      export_config,
      exported_model_artifacts,
      llm_metadata,
  ):
    """See base class."""
    if (
        getattr(source_model_artifacts.model_config, 'model_type', None)
        == 'gemma4_text'
    ):
      return llm_metadata
    return gemma4_metadata_builder.build_llm_metadata(
        source_model_artifacts,
        export_config,
        exported_model_artifacts,
        llm_metadata,
    )
