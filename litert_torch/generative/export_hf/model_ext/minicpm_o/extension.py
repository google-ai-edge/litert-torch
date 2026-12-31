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
"""Built-in `ModelExtension` for MiniCPM-o (`minicpmo`, `minicpm_o`).

Covers:
- MiniCPM-o 4.5 (`any_to_any` omni-modal Qwen3-8B + SigLIP + Whisper + TTS).
- MiniCPM-o 5.5 (`openbmb/MiniCPM-o-5_5-int4`, Qwen3.5-MoE hybrid linear/full
  attention backbone with `compressed-tensors` INT4 pre-quantized experts),
  supporting both `text_generation` and `any_to_any` export via Converter V2.
"""

from collections.abc import Callable, Mapping
import contextlib
import os
import re
from typing import Any

from litert_torch.generative.export_hf.core import quantization_layer
from litert_torch.generative.export_hf.model_ext import extension as extension_lib
from litert_torch.generative.export_hf.model_ext.minicpm_o import backbone_5_5
from litert_torch.generative.export_hf.model_ext.minicpm_o import compressed_tensors_prequant
from litert_torch.generative.export_hf.model_ext.minicpm_o import minicpm_o as minicpm_o_lib
from litert_torch.generative.export_hf.model_ext.qwen3_5 import extension as qwen3_5_ext
import torch
import transformers
from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe

from litert_lm_builder.runtime.proto import llm_model_type_pb2

# Register `compressed-tensors` INT4 pre-quantized V2 loader on import.
compressed_tensors_prequant.register()

# Re-export MiniCPM-o 5.5 helpers for callers importing from `extension`.
is_minicpm_o_5_5_config = backbone_5_5.is_minicpm_o_5_5_config
build_minicpm_o_5_5_text_config = backbone_5_5.build_minicpm_o_5_5_text_config
MiniCpmO55PrefillExternalEmbedder = (
    backbone_5_5.MiniCpmO55PrefillExternalEmbedder
)
MiniCpmO55GenerateExternalEmbedder = (
    backbone_5_5.MiniCpmO55GenerateExternalEmbedder
)

_MINICPM5_PATTERN = re.compile(r'minicpm5', re.IGNORECASE)
# Matches MiniCPM-o repo IDs / paths (e.g. `openbmb/MiniCPM-o-4_5`,
# `openbmb/MiniCPM-o-5_5-int4`, `minicpm_o`, `minicpmo`) but not other MiniCPM
# families (`MiniCPM-V`, `MiniCPM3`, `MiniCPM4`, `MiniCPM5`).
_MINICPM_O_PATTERN = re.compile(r'minicpm[._-]?o(?![a-z])', re.IGNORECASE)

_QWEN3_5_DELEGATE = qwen3_5_ext.Qwen3_5Extension()


@extension_lib.register_model_extension(override=False)
class MiniCpm5Extension(extension_lib.ModelExtension):
  """Built-in extension for MiniCPM5 LLMs (which ship with `model_type='llama'`)."""

  model_types = ('minicpm5',)

  @classmethod
  def match_checkpoint(cls, model_path, task=None, config_dict=None) -> bool:
    """Matches MiniCPM5 checkpoints by repo ID or `_name_or_path`."""
    task_val = getattr(task, 'value', task)
    if task_val not in (
        None,
        extension_lib.ExportTask.TEXT_GENERATION.value,
    ):
      return False
    name_or_path = (config_dict or {}).get('_name_or_path') or ''
    return bool(
        _MINICPM5_PATTERN.search(str(model_path or ''))
        or _MINICPM5_PATTERN.search(str(name_or_path))
    )

  def get_export_defaults(self, config_dict, task=None, target='cpu_gpu'):
    """See base class."""
    del config_dict, target
    return extension_lib.ExportDefaults(
        task=task or extension_lib.ExportTask.TEXT_GENERATION,
        export_kwargs={
            'use_jinja_template': True,
            'litert_lm_llm_metadata_override': 'minicpm5',
        },
    )


@extension_lib.register_model_extension(override=False)
class MiniCpmOExtension(extension_lib.ModelExtension):
  """Built-in extension for MiniCPM-o 4.5 / 5.5 Any2Any & 5.5 LLM models."""

  model_types = (
      'minicpmo',
      'minicpm_o',
      'minicpm-o',
      'minicpm-o-4.5',
      'minicpm-o-4_5',
      'MiniCPM-o-4_5',
      'minicpm-o-5.5',
      'minicpm-o-5_5',
      'MiniCPM-o-5_5',
      'MiniCPM-o-5_5-int4',
      'minicpm-o-5_5-int4',
      'MiniCPMO',
  )
  checkpoint_key_prefixes = ('llm.model.', 'llm.')
  fused_weight_specs = qwen3_5_ext.Qwen3_5Extension.fused_weight_specs
  extra_kwargs_keys = qwen3_5_ext.Qwen3_5Extension.extra_kwargs_keys
  is_causal_text_model = True

  @classmethod
  def match_checkpoint(cls, model_path, task=None, config_dict=None) -> bool:
    """Matches MiniCPM-o checkpoints for `any_to_any` and 5.5 text export."""
    task_val = getattr(task, 'value', task)
    if task_val == extension_lib.ExportTask.TEXT_GENERATION.value:
      return bool(config_dict) and is_minicpm_o_5_5_config(config_dict)
    if task_val != extension_lib.ExportTask.ANY_TO_ANY.value:
      return False
    if config_dict and config_dict.get('model_type') in cls.model_types:
      return True
    if config_dict and config_dict.get('model_type'):
      # Never override a checkpoint that declares another `model_type`.
      return False
    return bool(_MINICPM_O_PATTERN.search(str(model_path or '')))

  def get_export_defaults(self, config_dict, task=None, target='cpu_gpu'):
    """See base class."""
    task_val = getattr(task, 'value', task)
    is_npu = str(target or '').startswith('npu')
    is_5_5 = is_minicpm_o_5_5_config(config_dict)
    raw_qcfg = (
        config_dict.get('quantization_config')
        if isinstance(config_dict, Mapping)
        else None
    )
    is_prequant = isinstance(
        raw_qcfg, Mapping
    ) and quantization_layer.is_supported_quantization_config(raw_qcfg)

    # MiniCPM-o 5.5 native context length is 262,144 (256K). Export with magic
    # prime 262,147 (2^18 + 3) so LiteRT-LM dynamically resizes the KV cache at
    # load time from any smaller `--max_num_tokens` (e.g. 4096/8192) up to the
    # full 256K native window.
    native_256k_magic_cache_length = 262147

    if task_val == extension_lib.ExportTask.TEXT_GENERATION.value and is_5_5:
      export_kwargs: dict[str, Any] = {
          'use_v2': True,
          'delete_in_memory_params': True,
          'externalize_embedder': True,
          'single_token_embedder': not is_npu,
          'externalize_weights': True,
          'externalize_moe_weights': False,
          'experimental_use_fp16': not is_npu,
          'use_jinja_template': True,
          'litert_lm_llm_metadata_override': 'qwen3_5',
          'quantization_recipe': None if is_prequant else 'dynamic_wi8_afp32',
      }
      if not is_npu:
        export_kwargs['cache_length'] = native_256k_magic_cache_length
      return extension_lib.ExportDefaults(
          task=extension_lib.ExportTask.TEXT_GENERATION,
          export_kwargs=export_kwargs,
      )

    if is_5_5:
      omni_kwargs: dict[str, Any] = {
          'use_v2': True,
          'delete_in_memory_params': True,
          'externalize_weights': True,
          'externalize_moe_weights': False,
          'experimental_use_fp16': not is_npu,
          'apply_gpu_composites': not is_npu,
          'quantization_recipe': None if is_prequant else 'dynamic_wi8_afp32',
      }
      if not is_npu:
        omni_kwargs['cache_length'] = native_256k_magic_cache_length
        omni_kwargs['prefill_lengths'] = (128, 1024)
      return extension_lib.ExportDefaults(
          task=extension_lib.ExportTask.ANY_TO_ANY,
          export_kwargs=omni_kwargs,
      )

    return extension_lib.ExportDefaults(
        task=extension_lib.ExportTask.ANY_TO_ANY,
    )

  def load_config(
      self,
      model_path: str,
      export_config: Any = None,
      trust_remote_code: bool = False,
  ) -> Any:
    """Loads MiniCPM-o 5.5 text backbone config without remote code."""
    del export_config
    is_local = os.path.exists(str(model_path))
    config_dict, _ = transformers.PretrainedConfig.get_config_dict(
        model_path,
        trust_remote_code=trust_remote_code,
        local_files_only=is_local,
    )
    if not config_dict or not is_minicpm_o_5_5_config(config_dict):
      return None
    return build_minicpm_o_5_5_text_config(config_dict)

  def get_hf_model_cls(
      self, task: Any, model_config: Any, export_config: Any = None
  ) -> Any:
    """Returns `Qwen3_5MoeForCausalLM` for MiniCPM-o 5.5 text export."""
    del export_config
    task_val = getattr(task, 'value', task)
    if task_val == extension_lib.ExportTask.TEXT_GENERATION.value and (
        is_minicpm_o_5_5_config(model_config)
    ):
      return modeling_qwen3_5_moe.Qwen3_5MoeForCausalLM
    return None

  def update_export_config(
      self,
      export_config: Any,
      model_config: transformers.PretrainedConfig,
  ) -> Any:
    """Applies MiniCPM-o 5.5 pre-quantized export invariants."""
    if not is_minicpm_o_5_5_config(model_config):
      return export_config
    pad_id = getattr(model_config, 'pad_token_id', None)
    if (
        pad_id is not None
        and getattr(export_config, 'pad_token_id', None) is None
    ):
      export_config.pad_token_id = int(pad_id)
    return export_config

  def patch_context(self):
    """See base class."""
    return _QWEN3_5_DELEGATE.patch_context()

  def patch_model(self, model, export_config):
    """See base class."""
    if is_minicpm_o_5_5_config(getattr(model, 'config', None)):
      return _QWEN3_5_DELEGATE.patch_model(model, export_config)
    return contextlib.nullcontext()

  def get_llm_model_type_proto(self, model_config, export_config=None):
    """See base class."""
    if is_minicpm_o_5_5_config(model_config):
      return llm_model_type_pb2.LlmModelType(qwen3=llm_model_type_pb2.Qwen3())
    return None

  def get_prefill_decode_exportables(self, model_config, export_config):
    """Returns MiniCPM-o 5.5 prefill/decode exportables (CPU+GPU fp16 KV)."""
    if not is_minicpm_o_5_5_config(model_config):
      return None
    if export_config.split_cache:
      return _QWEN3_5_DELEGATE.get_prefill_decode_exportables(
          model_config, export_config
      )
    if export_config.externalize_embedder:
      return (
          MiniCpmO55PrefillExternalEmbedder,
          MiniCpmO55GenerateExternalEmbedder,
      )
    return _QWEN3_5_DELEGATE.get_prefill_decode_exportables(
        model_config, export_config
    )

  def resolve_checkpoint_tensor(
      self,
      param_name: str,
      try_load: Callable[[str], Any],
      model_config: Any = None,
      export_config: Any = None,
  ) -> torch.Tensor | None:
    """Delegates Qwen3.5 RMSNorm `(1 + w)` and `qkv_proj` resolution."""
    if is_minicpm_o_5_5_config(model_config):
      return _QWEN3_5_DELEGATE.resolve_checkpoint_tensor(
          param_name, try_load, model_config, export_config
      )
    return None

  def get_any2any_model_cls(self, model_type: str):
    """See base class."""
    del model_type
    return minicpm_o_lib.MiniCpmO
