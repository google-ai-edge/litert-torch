# Copyright 2025 The LiteRT Torch Authors.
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
"""Export library for HF integration."""

import contextlib
import copy
import dataclasses
import gc
import itertools
import json
import os
from typing import Any, cast

from absl import logging
import huggingface_hub
from litert_torch import fx_infra
from litert_torch import progress
from litert_torch._convert import interface as converter_utils
from litert_torch.backend.experimental import torch_tfl
from litert_torch.generative.export_hf.core import attention as _
from litert_torch.generative.export_hf.core import exportable_module
from litert_torch.generative.export_hf.core import exportable_module_config
from litert_torch.generative.export_hf.core import patches as _
from litert_torch.generative.export_hf.core import quantization
from litert_torch.generative.export_hf.core import quantization_layer
from litert_torch.generative.export_hf.core import utils
from litert_torch.generative.export_hf.core import weights_loader as weights_loader_lib
from litert_torch.generative.export_hf.core.external_emb import exportable_module as external_emb_module
from litert_torch.generative.export_hf.core.external_rope import exportable_module as external_rope_module
from litert_torch.generative.export_hf.core.external_rope import preprocess_model as external_rope_preprocess_model
from litert_torch.generative.export_hf.core.mu import mu_pass_lib
from litert_torch.generative.export_hf.core.speech import asr_model
from litert_torch.generative.export_hf.core.speech import exportables as speech_exportables
from litert_torch.generative.export_hf.core.split_cache import attention as _
from litert_torch.generative.export_hf.core.split_cache import combined_layers
from litert_torch.generative.export_hf.core.split_cache import exportable_module as split_cache_module
from litert_torch.generative.export_hf.experimental.litert_lm_npu_compiler import litert_lm_npu_compiler
from litert_torch.generative.export_hf.model_ext import exportables as model_ext_exportables
from litert_torch.generative.export_hf.model_ext import extension as model_ext_extension
from litert_torch.generative.export_hf.model_ext import patches as model_ext_patches
from litert_torch.generative.layers import moe
from litert_torch.generative.tools import tokenizer_to_sentencepiece_lib as tokenizer_lib
import torch
from torch import nn
import transformers

from ai_edge_litert.aot import aot_compile
from ai_edge_litert.aot.core import aot_types
from ai_edge_litert.aot.vendors import import_vendor

ExportTask = exportable_module_config.ExportTask


@dataclasses.dataclass
class SourceModelArtifacts:
  """Source model artifacts."""

  model: torch.nn.Module
  model_config: transformers.PretrainedConfig
  text_model_config: transformers.PretrainedConfig
  tokenizer: transformers.PreTrainedTokenizerBase

  image_processor: transformers.AutoImageProcessor | None = None
  feature_extractor: transformers.AutoFeatureExtractor | None = None
  # Set for Converter V2 export: the model is on `meta` and weights are
  # streamed from the checkpoint at serialization time.
  weights_loader: (
      weights_loader_lib.HFCheckpointWeightsLoader
      | weights_loader_lib.WeightsLoader
      | None
  ) = None
  # Unmutated copy of `model.generation_config` captured before `load_model`
  # forces `do_sample = False` for deterministic verification.
  generation_config: transformers.GenerationConfig | None = None


@dataclasses.dataclass
class ExportedModelArtifacts:
  """Exported model artifacts."""

  prefill_decode_model_path: str | None = None
  embedder_model_path: str | None = None
  vision_encoder_model_path: str | None = None
  vision_adapter_model_path: str | None = None
  eoi_model_path: str | None = None
  audio_encoder_model_path: str | None = None
  audio_adapter_model_path: str | None = None
  eoa_model_path: str | None = None
  auxiliary_model_path: str | None = None
  tokenizer_model_path: str | None = None
  additional_model_paths: dict[str, str] | None = None

  litert_lm_model_path: str | None = None


def verify_model_compatibility(model, model_config, text_model_config):
  """Verifies model compatibility."""
  # Validating compatibility...
  # NOTE: Currently we don't throw errors for model incompatibilities.
  rope_type = getattr(text_model_config, 'rope_type', None) or 'default'
  if 'dynamic' in rope_type or 'longrope' in rope_type:
    print(utils.ERROR_MESSAGE)
    print('Dynamic and longrope are not supported yet.')
    raise NotImplementedError('Dynamic and longrope are not supported yet.')
  can_compile_fullgraph = getattr(model, '_can_compile_fullgraph', None)
  if can_compile_fullgraph is None:
    print(utils.WARNING_MESSAGE)
    print(
        "Model didn't specify _can_compile_fullgraph. It might not be"
        ' exportable.'
    )
  elif not can_compile_fullgraph:
    print(utils.ERROR_MESSAGE)
    print('Model is not fully compilable.')

  supports_attention_backend = getattr(
      model, '_supports_attention_backend', None
  )
  if supports_attention_backend is None:
    print(utils.WARNING_MESSAGE)
    print(
        "Model didn't specify supports_attention_backend. It might not be"
        ' correctly exported.'
    )
  elif not supports_attention_backend:
    print(utils.ERROR_MESSAGE)
    print('Model does not support attention backend.')

  quant_config = quantization_layer.get_quantization_config(model_config)
  if quant_config and not quantization_layer.is_supported_quantization_config(
      quant_config
  ):
    print(utils.ERROR_MESSAGE)
    raise NotImplementedError('Quantized checkpoint is not supported yet.')


@contextlib.contextmanager
def patch_builtin_tuple_for_export():
  """Temporarily injects a .to() method into Python's built-in tuple type.

  Safely removes it upon exiting the scope.
  """
  tuple_dict = gc.get_referents(tuple.__dict__)[0]

  had_original = 'to' in tuple_dict
  original_to = tuple_dict.get('to')

  def tuple_to(self, *args, **kwargs):
    return tuple(
        item.to(*args, **kwargs) if hasattr(item, 'to') else item
        for item in self
    )

  tuple_dict['to'] = tuple_to

  try:
    yield
  finally:
    if had_original:
      tuple_dict['to'] = original_to
    else:
      del tuple_dict['to']


def _is_moe_experts(module: nn.Module) -> bool:
  """Returns whether `module` holds MoE expert weights rewritten for export."""
  return getattr(module, 'num_experts', None) is not None and (
      hasattr(module, 'gate_up_proj') or hasattr(module, 'gate_proj')
  )


def pre_split_model_experts(model: nn.Module) -> nn.Module:
  """Splits 3D expert weight tensors into separate parameters to bypass LiteRT constant folding."""
  for module in model.modules():
    # Identify native MoE Experts modules
    if (
        hasattr(module, 'gate_up_proj')
        and getattr(module, 'num_experts', None) is not None
    ):

      # 1. Pre-split gate_up_proj [num_experts, out_features, in_features]
      gate_up_splits = torch.unbind(module.gate_up_proj.data, dim=0)
      module.split_gate_up_proj = nn.ParameterList(
          [nn.Parameter(w) for w in gate_up_splits]
      )
      delattr(module, 'gate_up_proj')  # Deletes the original 3D parameter

      # 2. Pre-split down_proj [num_experts, out_features, in_features]
      down_splits = torch.unbind(module.down_proj.data, dim=0)
      module.split_down_proj = nn.ParameterList(
          [nn.Parameter(w) for w in down_splits]
      )
      delattr(module, 'down_proj')

      # 3. Pre-split optional biases if they exist
      if getattr(module, 'gate_up_bias', None) is not None:
        gate_up_bias_splits = torch.unbind(module.gate_up_bias.data, dim=0)
        module.split_gate_up_bias = nn.ParameterList(
            [nn.Parameter(b) for b in gate_up_bias_splits]
        )
        delattr(module, 'gate_up_bias')

      if getattr(module, 'down_bias', None) is not None:
        down_bias_splits = torch.unbind(module.down_bias.data, dim=0)
        module.split_down_bias = nn.ParameterList(
            [nn.Parameter(b) for b in down_bias_splits]
        )
        delattr(module, 'down_bias')

  return model


def pre_flatten_model_experts(model: nn.Module) -> nn.Module:
  """Flattens 3D expert weight tensors into 4D delegate layout parameters to bypass LiteRT runtime slicing and reshaping."""
  for module in model.modules():
    if (
        hasattr(module, 'gate_up_proj')
        and hasattr(module, 'down_proj')
        and getattr(module, 'num_experts', None) is not None
    ):
      num_experts = int(getattr(module, 'num_experts'))
      gate_w, ff1_w = module.gate_up_proj.data.chunk(2, dim=1)
      module.flattened_gate_weight = nn.Parameter(
          moe.flatten_expert_weight(gate_w)
      )
      module.flattened_ff1_weight = nn.Parameter(
          moe.flatten_expert_weight(ff1_w)
      )
      delattr(module, 'gate_up_proj')

      module.flattened_linear_weight = nn.Parameter(
          moe.flatten_expert_weight(module.down_proj.data)
      )
      delattr(module, 'down_proj')

      module.per_expert_scale = nn.Parameter(
          torch.ones((1, 1, 1, num_experts), dtype=torch.float32),
          requires_grad=False,
      )
      gc.collect()
    elif (
        hasattr(module, 'gate_proj')
        and hasattr(module, 'up_proj')
        and hasattr(module, 'down_proj')
        and getattr(module, 'num_experts', None) is not None
    ):
      num_experts = int(getattr(module, 'num_experts'))
      module.flattened_gate_weight = nn.Parameter(
          moe.flatten_expert_weight(module.gate_proj.data)
      )
      delattr(module, 'gate_proj')
      module.flattened_ff1_weight = nn.Parameter(
          moe.flatten_expert_weight(module.up_proj.data)
      )
      delattr(module, 'up_proj')
      module.flattened_linear_weight = nn.Parameter(
          moe.flatten_expert_weight(module.down_proj.data)
      )
      delattr(module, 'down_proj')
      module.per_expert_scale = nn.Parameter(
          torch.ones((1, 1, 1, num_experts), dtype=torch.float32),
          requires_grad=False,
      )
      gc.collect()

  return model


def _load_tts_config(
    model_path: str,
    trust_remote_code: bool,
    export_config: exportable_module.ExportableModuleConfig | None = None,
) -> transformers.PretrainedConfig:
  """Loads the config of a text-to-speech model.

  TTS checkpoints are often not transformers architectures (e.g. Kokoro ships a
  plain `config.json` without `model_type`), so this falls back to the raw
  config dict and lets the model_ext registry infer the model type.

  Args:
    model_path: HF repo id or local checkpoint directory.
    trust_remote_code: Whether to trust remote code.
    export_config: Optional export config carrying extension registrations.

  Returns:
    The model config, with `model_type` set.

  Raises:
    OSError: If no config can be loaded and the model type cannot be inferred.
  """
  try:
    return transformers.AutoConfig.from_pretrained(
        model_path,
        dtype=torch.float32,
        trust_remote_code=trust_remote_code,
    )
  except (KeyError, ValueError, OSError):
    pass
  try:
    config_dict, _ = transformers.PretrainedConfig.get_config_dict(
        model_path, trust_remote_code=trust_remote_code
    )
  except OSError:
    if (
        model_ext_exportables.infer_tts_model_type(
            {}, model_path, export_config
        )
        is None
    ):
      raise
    config_dict = {}
  if 'model_type' not in config_dict:
    inferred = model_ext_exportables.infer_tts_model_type(
        config_dict, model_path, export_config
    )
    if inferred is not None:
      config_dict['model_type'] = inferred
  return transformers.PretrainedConfig.from_dict(config_dict)


def _apply_extension_config_defaults(
    cfg: Any,
    ext: model_ext_extension.ModelExtension | None,
) -> Any:
  """Populates config defaults declared on `ext` (such as `layer_types`)."""
  if ext is None or ext.sliding_window_layers not in ('all', 'none'):
    return cfg
  text_cfg = getattr(cfg, 'text_config', None) or cfg
  num_layers = getattr(text_cfg, 'num_hidden_layers', None)
  if getattr(text_cfg, 'layer_types', None) is None and num_layers:
    default_layer_type = (
        'sliding_attention'
        if ext.sliding_window_layers == 'all'
        else 'full_attention'
    )
    text_cfg.layer_types = [default_layer_type] * int(num_layers)
  return cfg


def _load_hf_config(
    model_path: str,
    export_config: exportable_module.ExportableModuleConfig,
    trust_remote_code: bool,
    task: ExportTask | str,
) -> transformers.PretrainedConfig:
  """Loads `PretrainedConfig`, consulting any active `ModelExtension` first.

  Enters the resolved extension's `patch_context()`, gives
  `ModelExtension.load_config` first chance to construct the config, and falls
  back to `transformers.AutoConfig.from_pretrained` (or raw `config.json` +
  `infer_model_type_from_extensions` for out-of-tree architectures not built
  into `transformers`).

  Args:
    model_path: Local checkpoint directory or HuggingFace repo ID.
    export_config: Active `ExportableModuleConfig`.
    trust_remote_code: Whether remote code execution is enabled.
    task: Active export task enum or string.

  Returns:
    Loaded `transformers.PretrainedConfig` instance.
  """
  try:
    config_dict, _ = transformers.PretrainedConfig.get_config_dict(
        model_path, trust_remote_code=trust_remote_code
    )
  except Exception:  # pylint: disable=broad-exception-caught
    config_dict = {}

  model_type = export_config.litert_lm_model_type_override or config_dict.get(
      'model_type'
  )
  if not model_type:
    model_type = model_ext_extension.infer_model_type_from_extensions(
        model_path=model_path,
        task=task,
        config_dict=config_dict or None,
        export_config=export_config,
    )

  ext = model_ext_extension.resolve_model_extension(model_type, export_config)
  patch_cm = (
      model_ext_patches.get_patch_context(model_type or '', export_config)
      if (model_type or ext is not None)
      else contextlib.nullcontext()
  )
  with patch_cm:
    if ext is not None:
      custom_cfg = ext.load_config(
          model_path, export_config, trust_remote_code=trust_remote_code
      )
      if custom_cfg is not None:
        return _apply_extension_config_defaults(custom_cfg, ext)
    try:
      cfg = transformers.AutoConfig.from_pretrained(
          model_path,
          dtype=torch.float32,
          trust_remote_code=trust_remote_code,
      )
      return _apply_extension_config_defaults(cfg, ext)
    except (KeyError, ValueError):
      if not config_dict:
        config_dict, _ = transformers.PretrainedConfig.get_config_dict(
            model_path, trust_remote_code=trust_remote_code
        )
      if model_type and 'model_type' not in config_dict:
        config_dict['model_type'] = model_type
      cfg = transformers.PretrainedConfig.from_dict(config_dict)
      return _apply_extension_config_defaults(cfg, ext)


def _load_tokenizer(model_path: str, trust_remote_code: bool) -> Any:
  """Loads an HF tokenizer, falling back to `tokenizer-compat/` or `tokenizer.json`.

  Some checkpoints keep a remote-code tokenizer at the top level and a standard
  HF tokenizer under `tokenizer-compat/`. The fallbacks only run for local
  only run for local directories when `AutoTokenizer` fails on `model_path`;
  each one logs a warning, and if all of them fail the original error is
  re-raised.

  Args:
    model_path: HF hub id or local checkpoint directory.
    trust_remote_code: Passed through to `AutoTokenizer.from_pretrained`.

  Returns:
    The loaded tokenizer.
  """
  compat_dir = os.path.join(model_path, 'tokenizer-compat')
  has_compat = os.path.isdir(model_path) and os.path.isdir(compat_dir)
  try:
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=trust_remote_code
    )
  except Exception as root_error:  # pylint: disable=broad-exception-caught
    if not os.path.isdir(model_path):
      raise
    if has_compat:
      try:
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            compat_dir, trust_remote_code=trust_remote_code
        )
        logging.warning(
            'AutoTokenizer failed on %s (%r); using the tokenizer in %s.',
            model_path,
            root_error,
            compat_dir,
        )
        return tokenizer
      except (OSError, ValueError, KeyError, ImportError, TypeError) as e:
        compat_json = os.path.join(compat_dir, 'tokenizer.json')
        if os.path.exists(compat_json):
          logging.warning(
              'AutoTokenizer failed on %s (%r) and %s (%r); loading %s as a'
              ' bare PreTrainedTokenizerFast (special tokens and chat template'
              ' from tokenizer_config.json are not applied).',
              model_path,
              root_error,
              compat_dir,
              e,
              compat_json,
          )
          return transformers.PreTrainedTokenizerFast(
              tokenizer_file=compat_json
          )
        logging.warning('AutoTokenizer also failed on %s: %r', compat_dir, e)
    tokenizer_json = os.path.join(model_path, 'tokenizer.json')
    if os.path.exists(tokenizer_json):
      logging.warning(
          'AutoTokenizer failed on %s (%r); loading %s as a bare'
          ' PreTrainedTokenizerFast.',
          model_path,
          root_error,
          tokenizer_json,
      )
      return transformers.PreTrainedTokenizerFast(tokenizer_file=tokenizer_json)
    raise
  if has_compat:
    logging.warning(
        'Loaded the tokenizer from %s (trust_remote_code=%s), which also has'
        ' %s. The exported tokenizer may differ from the standard HF tokenizer'
        ' in %s; export with trust_remote_code=False to use it.',
        model_path,
        trust_remote_code,
        compat_dir,
        compat_dir,
    )
  return tokenizer


def _instantiate_hf_model_from_config(
    model_cls: Any,
    config: Any,
    model_dtype: torch.dtype,
    trust_remote_code: bool,
) -> Any:
  """Instantiates an `AutoModel*`, `PreTrainedModel`, or plain `nn.Module`.

  Supports all three class shapes returned by `ModelExtension.get_hf_model_cls`
  or `transformers.AutoModelFor*` when constructing a model from `config`
  without `from_pretrained` (for example on the meta device under `use_v2=True`
  or before loading weights manually).

  Args:
    model_cls: Model factory or `nn.Module` subclass.
    config: Loaded `PretrainedConfig`.
    model_dtype: Target parameter `torch.dtype`.
    trust_remote_code: Passed to `model_cls.from_config` when supported.

  Returns:
    Instantiated PyTorch model.
  """
  if hasattr(model_cls, 'from_config'):
    return model_cls.from_config(
        config=config,
        torch_dtype=model_dtype,
        trust_remote_code=trust_remote_code,
    )
  if hasattr(model_cls, '_from_config'):
    return model_cls._from_config(config, torch_dtype=model_dtype)  # pylint: disable=protected-access
  return model_cls(config)


def _build_checkpoint_weights_loader(
    model_path: str,
    model: nn.Module,
    resolved_ext: model_ext_extension.ModelExtension | None,
    *,
    config: Any,
    export_config: exportable_module.ExportableModuleConfig,
) -> weights_loader_lib.HFCheckpointWeightsLoader:
  """Builds an `HFCheckpointWeightsLoader` wired to `ModelExtension` hooks.

  Detects tied input/output embeddings on `model` and forwards
  `checkpoint_key_prefixes`, `fused_weight_specs`, and
  `resolve_checkpoint_tensor` from `resolved_ext` (when present).

  Args:
    model_path: Local checkpoint directory or HuggingFace repo ID.
    model: Meta-device model instance being exported.
    resolved_ext: Active `ModelExtension` for `model`, or `None`.
    config: Loaded HuggingFace model config, used for architecture-specific
      weight layout adjustments (e.g. Qwen3.5 `odml.qkv_norm_rope`).
    export_config: Active `ExportableModuleConfig`, which selects composite
      weight transformations.

  Returns:
    Configured `HFCheckpointWeightsLoader` instance.
  """
  input_emb = (
      model.get_input_embeddings()
      if hasattr(model, 'get_input_embeddings')
      else None
  )
  output_emb = (
      model.get_output_embeddings()
      if hasattr(model, 'get_output_embeddings')
      else None
  )
  return weights_loader_lib.HFCheckpointWeightsLoader(
      model_path,
      tie_word_embeddings=(
          input_emb is not None
          and output_emb is not None
          and getattr(output_emb, 'weight', None)
          is getattr(input_emb, 'weight', None)
          and getattr(input_emb, 'weight', None) is not None
      ),
      extra_prefixes=(
          resolved_ext.checkpoint_key_prefixes
          if resolved_ext is not None
          else ()
      ),
      extra_fused_specs=(
          resolved_ext.fused_weight_specs if resolved_ext is not None else ()
      ),
      tensor_resolver=(
          resolved_ext.resolve_checkpoint_tensor
          if resolved_ext is not None
          else None
      ),
      config=config,
      export_config=export_config,
      weights_dir=export_config.weights_dir,
  )


@progress.task('Load source model')
def load_model(
    model_path: str,
    export_config: exportable_module.ExportableModuleConfig,
    trust_remote_code: bool = False,
    auto_model_override: str | None = None,
    task: ExportTask | str = ExportTask.TEXT_GENERATION,
) -> SourceModelArtifacts:
  """Loads model from checkpoint."""
  if getattr(export_config, 'extension_modules', None):
    model_ext_extension.load_extension_modules(export_config.extension_modules)
  # Handle TEXT_TO_IMAGE before transformers.AutoConfig.from_pretrained()
  # because Diffusers multi-component pipeline directories (e.g. FLUX.2) use a
  # top-level model_index.json with component subdirectories rather than a
  # single root-level transformers config.json.
  if task == ExportTask.TEXT_TO_IMAGE:
    local_model_dir = (
        model_path
        if os.path.exists(model_path)
        else huggingface_hub.snapshot_download(model_path)
    )
    model_type = export_config.litert_lm_model_type_override
    if not model_type:
      model_index_path = os.path.join(local_model_dir, 'model_index.json')
      config_path = os.path.join(local_model_dir, 'config.json')
      raw_cfg = None
      if os.path.exists(model_index_path):
        with open(model_index_path, 'r') as f:
          raw_cfg = json.load(f)
      elif os.path.exists(config_path):
        with open(config_path, 'r') as f:
          raw_cfg = json.load(f)
      inferred = model_ext_exportables.infer_model_type(
          model_path=model_path,
          task=task,
          config_dict=raw_cfg,
          export_config=export_config,
      )
      if inferred:
        model_type = inferred
      elif raw_cfg and '_class_name' in raw_cfg:
        model_type = raw_cfg.get('_class_name', '')
      elif raw_cfg and 'model_type' in raw_cfg:
        model_type = raw_cfg.get('model_type', '')
      else:
        model_type = ''
    if getattr(export_config, 'model_extension', None) is not None:
      model_cls = model_ext_exportables.get_image_gen_model_cls(
          model_type, export_config
      )
    else:
      model_cls = model_ext_exportables.get_image_gen_model_cls(model_type)
    model = model_cls(local_model_dir, export_config=export_config)
    tok_dir = os.path.join(model.model_dir, 'tokenizer')
    if not os.path.exists(tok_dir):
      tok_dir = model.model_dir
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        tok_dir, trust_remote_code=trust_remote_code
    )
    config = transformers.PretrainedConfig.from_dict({'model_type': model_type})
    return SourceModelArtifacts(
        model=model,
        model_config=config,
        text_model_config=config,
        tokenizer=tokenizer,  # pyrefly: ignore[bad-argument-type]
    )

  if task == ExportTask.ANY_TO_ANY:
    local_model_dir = (
        model_path
        if os.path.exists(model_path)
        else huggingface_hub.snapshot_download(model_path)
    )
    model_type = export_config.litert_lm_model_type_override
    if not model_type:
      config_path = os.path.join(local_model_dir, 'config.json')
      raw_cfg = None
      if os.path.exists(config_path):
        with open(config_path, 'r') as f:
          raw_cfg = json.load(f)
      inferred = model_ext_exportables.infer_model_type(
          model_path=model_path,
          task=task,
          config_dict=raw_cfg,
          export_config=export_config,
      )
      if inferred:
        model_type = inferred
      elif raw_cfg and 'model_type' in raw_cfg:
        model_type = raw_cfg.get('model_type', '')
      else:
        model_type = ''
    if getattr(export_config, 'model_extension', None) is not None:
      model_cls = model_ext_exportables.get_any2any_model_cls(
          model_type, export_config
      )
    else:
      model_cls = model_ext_exportables.get_any2any_model_cls(model_type)
    model = model_cls(local_model_dir, export_config=export_config)
    tokenizer = _load_tokenizer(model.model_dir, trust_remote_code)
    config = transformers.PretrainedConfig.from_dict({'model_type': model_type})
    return SourceModelArtifacts(
        model=model,
        model_config=config,
        text_model_config=config,
        tokenizer=tokenizer,  # pyrefly: ignore[bad-argument-type]
    )

  if task == ExportTask.TEXT_TO_SPEECH:
    config = _load_tts_config(model_path, trust_remote_code, export_config)
    model_cls = model_ext_exportables.get_tts_model_cls(
        config.model_type, export_config
    )
    model = model_cls(model_path, export_config=export_config)
    try:
      tokenizer = transformers.AutoTokenizer.from_pretrained(
          model_path, trust_remote_code=trust_remote_code
      )
    except Exception:  # pylint: disable=broad-exception-caught
      tokenizer = None
    return SourceModelArtifacts(
        model=model,
        model_config=config,
        text_model_config=config,
        tokenizer=tokenizer,  # pyrefly: ignore[bad-argument-type]
    )

  config = _load_hf_config(
      model_path,
      export_config,
      trust_remote_code=trust_remote_code,
      task=task,
  )

  # Opt-in to global access for per-layer config attributes to avoid blocking heterogeneous pipelines
  if hasattr(config, 'allow_global_per_layer_attribute_access'):
    config.allow_global_per_layer_attribute_access = True
  if hasattr(config, 'text_config') and hasattr(
      config.text_config, 'allow_global_per_layer_attribute_access'
  ):
    config.text_config.allow_global_per_layer_attribute_access = True

  if task == ExportTask.AUTOMATIC_SPEECH_RECOGNITION:
    model_cls = model_ext_exportables.get_speech_model_cls(
        config.model_type, export_config
    )
    model = model_cls(model_path, override_transformers=True)
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_path)
    return SourceModelArtifacts(
        model=model,
        model_config=config,
        text_model_config=getattr(config, 'text_config', config),
        tokenizer=tokenizer,  # pyrefly: ignore[bad-argument-type]
    )

  if task == ExportTask.SEQ2SEQ:
    model_cls = model_ext_exportables.get_seq2seq_model_cls(
        config.model_type, export_config
    )
    model = model_cls(model_path, export_config=export_config)
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_path)
    return SourceModelArtifacts(
        model=model,
        model_config=config,
        text_model_config=getattr(config, 'text_config', config),
        tokenizer=tokenizer,
    )

  config._attn_implementation = 'lrt_transposed_attention'  # pylint: disable=protected-access

  if export_config.moe_exports_implementation:
    model_ext_extension.ensure_moe_experts_registered()
    config._experts_implementation = export_config.moe_exports_implementation  # pylint: disable=protected-access
    if hasattr(config, 'text_config'):
      config.text_config._experts_implementation = export_config.moe_exports_implementation  # pylint: disable=protected-access

  for subcfg_name in ('text_config', 'vision_config', 'audio_config'):
    subcfg = getattr(config, subcfg_name, None)
    if subcfg is not None and hasattr(subcfg, 'dtype'):
      subcfg.dtype = torch.float32

  resolved_ext = model_ext_extension.resolve_model_extension(
      getattr(config, 'model_type', None), export_config
  )
  ext_model_cls = (
      resolved_ext.get_hf_model_cls(task, config, export_config)
      if resolved_ext is not None
      else None
  )
  if auto_model_override is not None:
    auto_model_cls = transformers.__dict__[auto_model_override]
  elif ext_model_cls is not None:
    auto_model_cls = ext_model_cls
  elif task == ExportTask.TEXT_GENERATION:
    auto_model_cls = transformers.AutoModelForCausalLM
  elif task == ExportTask.IMAGE_TEXT_TO_TEXT:
    auto_model_cls = transformers.AutoModelForImageTextToText
  elif task == ExportTask.MULTIMODAL_LM:
    auto_model_cls = transformers.AutoModelForMultimodalLM
  else:
    raise ValueError(f'Unsupported task: {task}')

  weights_loader = None
  model_dtype = export_config.get_torch_dtype()
  with model_ext_patches.get_patch_context(config.model_type, export_config):
    if export_config.use_v2 and not export_config.use_random_weights:
      with weights_loader_lib.init_params_on_meta():
        model = _instantiate_hf_model_from_config(
            auto_model_cls,
            config=config,
            model_dtype=model_dtype,
            trust_remote_code=trust_remote_code,
        )
      weights_loader = _build_checkpoint_weights_loader(
          model_path,
          model,
          resolved_ext,
          config=config,
          export_config=export_config,
      )
      quant_config = quantization_layer.get_quantization_config(config)
      if quantization_layer.is_supported_quantization_config(quant_config):
        weights_loader = quantization_layer.prepare_quantized_model_for_export(
            model, quant_config, weights_loader, export_config=export_config
        )
      weights_loader_lib.load_persistent_buffers_(model, weights_loader)
      # `from_config` only initializes `generation_config` from `config.json`.
      # Load `generation_config.json` when present (matching `from_pretrained`),
      # ignoring `OSError` when the checkpoint has no `generation_config.json`.
      with contextlib.suppress(OSError):
        model.generation_config = transformers.GenerationConfig.from_pretrained(
            model_path,
            trust_remote_code=trust_remote_code,
        )
    elif export_config.use_random_weights:
      model = _instantiate_hf_model_from_config(
          auto_model_cls,
          config=config,
          model_dtype=model_dtype,
          trust_remote_code=trust_remote_code,
      )
    else:
      if hasattr(auto_model_cls, 'from_pretrained'):
        model = auto_model_cls.from_pretrained(
            model_path,
            config=config,
            torch_dtype=model_dtype,
            trust_remote_code=trust_remote_code,
        )
      else:
        model = _instantiate_hf_model_from_config(
            auto_model_cls,
            config=config,
            model_dtype=model_dtype,
            trust_remote_code=trust_remote_code,
        )
        with _build_checkpoint_weights_loader(
            model_path,
            model,
            resolved_ext,
            config=config,
            export_config=export_config,
        ) as ckpt_loader:
          with torch.no_grad():
            for name, param in model.named_parameters():
              param.copy_(ckpt_loader(name).to(dtype=param.dtype))
          weights_loader_lib.load_persistent_buffers_(model, ckpt_loader)
    if model_dtype == torch.float32:
      model = model.to(model_dtype)
    else:
      # Keep float32 buffers (e.g. RoPE inv_freq) in float32.
      model = weights_loader_lib.cast_params_(model, model_dtype)

  gen_cfg: Any = getattr(model, 'generation_config', None)
  orig_gen_cfg = copy.deepcopy(gen_cfg) if gen_cfg is not None else None
  if task == ExportTask.TEXT_GENERATION and gen_cfg is not None:
    gen_cfg.cache_implementation = 'static'
    gen_cfg.do_sample = False

  text_model_config = config
  if hasattr(config, 'text_config'):
    text_model_config = config.text_config

  if task == ExportTask.TEXT_GENERATION:
    verify_model_compatibility(model, config, text_model_config)
  else:
    # TODO(weiyiw): Add support for other tasks.
    pass

  if (
      task in (ExportTask.IMAGE_TEXT_TO_TEXT, ExportTask.MULTIMODAL_LM)
      and export_config.export_vision_encoder
  ):
    image_processor = transformers.AutoImageProcessor.from_pretrained(
        model_path
    )
  else:
    image_processor = None

  if task == ExportTask.MULTIMODAL_LM and export_config.export_audio_encoder:
    feature_extractor = transformers.AutoFeatureExtractor.from_pretrained(
        model_path
    )
  else:
    feature_extractor = None

  tokenizer = _load_tokenizer(model_path, trust_remote_code)
  if not hasattr(tokenizer, 'chat_template') or not tokenizer.chat_template:
    try:
      if utils.get_model_path_type(model_path) == 'repo_id':
        template_file = huggingface_hub.hf_hub_download(
            model_path, filename='chat_template.json'
        )
      else:
        template_file = os.path.join(model_path, 'chat_template.json')
      with open(template_file, 'rt') as f:
        chat_template_str = f.read()
      chat_template_dict = json.loads(chat_template_str)
      if 'chat_template' in chat_template_dict:
        tokenizer.chat_template = chat_template_dict['chat_template']  # pyrefly: ignore[missing-attribute]
    except Exception as e:  # pylint: disable=broad-exception-caught
      print(f'Failed to load chat template: {e}')

  if export_config.moe_exports_implementation and export_config.use_v2:
    if any(_is_moe_experts(m) for m in model.modules()):
      raise NotImplementedError(
          '`moe_exports_implementation` (implied by `split_cache`) is not'
          ' supported for models with experts when `use_v2=True`.'
      )
  if export_config.moe_exports_implementation == 'litert_moe_sequential':
    model = pre_split_model_experts(model)
  elif export_config.moe_exports_implementation == 'litert_moe':
    model = pre_flatten_model_experts(model)
    model = moe.bind_per_expert_scale(model)

  return SourceModelArtifacts(
      model=model,
      model_config=config,
      text_model_config=text_model_config,
      tokenizer=tokenizer,  # pyrefly: ignore[bad-argument-type]
      image_processor=image_processor,
      feature_extractor=feature_extractor,
      weights_loader=weights_loader,
      generation_config=orig_gen_cfg,
  )


def _v2_convert_kwargs(
    export_config: exportable_module.ExportableModuleConfig,
    weights_loader: weights_loader_lib.WeightsLoader | None,
    output_path: str,
    delete_in_memory_params: bool = False,
) -> dict[str, Any]:
  """Returns extra `Converter.convert()` kwargs for Converter V2 export.

  Args:
    export_config: The export config.
    weights_loader: Streams weights for meta-device parameters, if any.
    output_path: Path of the `.tflite` file Converter V2 writes.
    delete_in_memory_params: Whether to free in-memory parameters once they
      are serialized. Only safe if no later task needs them.

  Returns:
    An empty dict if V2 is disabled.
  """
  if not export_config.use_v2:
    return {}
  kwargs = {
      'use_v2': True,
      'delete_in_memory_params': delete_in_memory_params,
      'allow_reuse_intermediates': False,
      'weights_loader': weights_loader,
      'output_file_path': output_path,
      # Equivalent of `mu_pass_lib`'s `fuse_fp32cast_fc_fp16cast`, which the
      # legacy path applies after conversion.
      '_litert_converter_flags': {
          'fold_fp16_casts_into_fully_connected': True,
      },
  }
  # Without `export_dir`, Converter V2 writes its intermediates (`*.mlirbc`,
  # `params.bin`) to a scratch directory that it deletes after conversion.
  # Only pin them next to the output when the user asked to keep them.
  if export_config.keep_temporary_files:
    kwargs['export_dir'] = os.path.splitext(output_path)[0] + '_intermediates'
  return kwargs


def _quantize_and_cleanup(
    model_path: str,
    quantization_recipe: str | None,
    *,
    keep_temporary_files: bool,
) -> str:
  """Applies each comma-separated recipe in `quantization_recipe` in order.

  Args:
    model_path: Path of the TFLite model to quantize.
    quantization_recipe: Comma-separated quantization recipes, or `None`.
    keep_temporary_files: If False, deletes each input `.tflite` once its
      quantized version is written, so only the final model stays on disk.

  Returns:
    Path of the final (possibly unchanged) TFLite model.
  """
  return quantization.quantize_and_cleanup(
      model_path,
      quantization_recipe,
      keep_temporary_files=keep_temporary_files,
  )


def update_export_config(
    export_config: exportable_module.ExportableModuleConfig,
    source_model_artifacts: SourceModelArtifacts,
) -> exportable_module.ExportableModuleConfig:
  """Updates export config."""
  return model_ext_extension.update_export_config(
      export_config, source_model_artifacts.model_config
  )


def get_prefill_decode_exportable_cls(
    model_config: transformers.PretrainedConfig,
    export_config: exportable_module.ExportableModuleConfig,
):
  """Gets exportable module class."""
  model_specific_exportables = (
      model_ext_exportables.get_prefill_decode_exportables(
          model_config, export_config
      )
  )
  if export_config.split_cache_combined_layers:
    # Adds the combined KV cache layout to the selected split-cache classes,
    # model-specific (e.g. Gemma 4) or generic.
    prefill_cls, decode_cls = model_specific_exportables or (
        split_cache_module.LiteRTSplitCacheExportableModuleForDecoderOnlyLMPrefill,
        split_cache_module.LiteRTSplitCacheExportableModuleForDecoderOnlyLMGenerate,
    )
    return (
        combined_layers.with_combined_layers(prefill_cls),
        combined_layers.with_combined_layers(decode_cls),
    )
  if model_specific_exportables:
    return model_specific_exportables
  if export_config.split_cache:
    return (
        split_cache_module.LiteRTSplitCacheExportableModuleForDecoderOnlyLMPrefill,
        split_cache_module.LiteRTSplitCacheExportableModuleForDecoderOnlyLMGenerate,
    )
  elif export_config.externalize_embedder:
    return (
        external_emb_module.LiteRTExportableModuleForDecoderOnlyLMPrefillExternalEmbedder,
        external_emb_module.LiteRTExportableModuleForDecoderOnlyLMGenerateExternalEmbedder,
    )
  else:
    return (
        exportable_module.LiteRTExportableModuleForDecoderOnlyLMPrefill,
        exportable_module.LiteRTExportableModuleForDecoderOnlyLMGenerate,
    )


@progress.task('Export text prefill-decode model')
def export_text_prefill_decode_model(
    source_model_artifacts: SourceModelArtifacts,
    export_config: exportable_module.ExportableModuleConfig,
    exported_model_artifacts: ExportedModelArtifacts,
):
  """Exports text model to tflite."""
  model = source_model_artifacts.model
  if hasattr(model, 'get_text_model'):
    model = model.get_text_model()

  model_type = (
      source_model_artifacts.text_model_config.model_type
      if hasattr(source_model_artifacts, 'text_model_config')
      and source_model_artifacts.text_model_config
      else source_model_artifacts.model_config.model_type
  )

  # Patch model instance for export.
  with model_ext_patches.patch_model(
      model, model_type, export_config
  ):
    text_model_config = source_model_artifacts.text_model_config
    quantization_recipe = export_config.quantization_recipe
    work_dir = export_config.work_dir
    assert work_dir is not None
    has_dynamic_shape = (
        export_config.cache_length_dim is not None
        or export_config.prefill_length_dim is not None
    )
    if export_config.externalize_rope:
      model = external_rope_preprocess_model.inject_rotary_position_embedding(
          model
      )
    if export_config.split_cache:
      assert (
          not has_dynamic_shape
      ), 'Dynamic shape is not supported for split cache.'
      model.set_attn_implementation('lrt_split_cache_attention')
      # In case of the attn_implementation is not set.
      cast(Any, model).config._attn_implementation = 'lrt_split_cache_attention'  # pylint: disable=protected-access
    else:
      model.set_attn_implementation('lrt_transposed_attention')

    signatures = []
    assert export_config.cache_lengths is not None
    for cache_len in export_config.cache_lengths:
      iter_config = dataclasses.replace(export_config, cache_length=cache_len)
      prefill_module_cls, decode_module_cls = get_prefill_decode_exportable_cls(
          source_model_artifacts.model_config, iter_config
      )
      prefill_module = prefill_module_cls(
          model, iter_config, source_model_artifacts
      )
      decode_module = decode_module_cls(
          model, iter_config, source_model_artifacts
      )
      for module in (prefill_module, decode_module):
        for signature_name, (
            inputs,
            dynamic_shapes,
        ) in module.get_sample_inputs(text_model_config).items():
          sig_name = signature_name
          if len(export_config.cache_lengths) > 1:
            sig_name = f'{signature_name}_cache_{cache_len}'
          signatures.append((sig_name, module, inputs, dynamic_shapes))

    weights_loader = source_model_artifacts.weights_loader
    signature_modules = list({id(s[1]): s[1] for s in signatures}.values())
    model_path = os.path.join(work_dir, 'model.tflite')  # pyrefly: ignore[no-matching-overload]
    with contextlib.ExitStack() as stack:
      if weights_loader is not None:
        # Pre-quantized checkpoints: replace the layers model extensions built.
        stack.enter_context(
            quantization_layer.prepare_quantized_export_modules(
                weights_loader, *signature_modules
            )
        )
        # Parameters are on meta, so tracing runs on meta: move real buffers
        # (e.g. RoPE inv_freq) there too and serve their values and any custom
        # module weights to the converter through the weights loader.
        weights_loader = stack.enter_context(
            weights_loader_lib.prepare_for_export(
                weights_loader, *signature_modules
            )
        )
      converter = converter_utils.Converter()
      for sig_name, module, inputs, dynamic_shapes in signatures:
        if has_dynamic_shape:
          ep = torch.export.export(
              module,
              args=(),
              kwargs=inputs,
              dynamic_shapes=dynamic_shapes,
          )
          ep = fx_infra.safe_run_decompositions(
              ep, fx_infra.decomp.pre_lower_decomp()
          )
          ep = ep.run_decompositions(torch_tfl.decomps)
          converter.add_signature(
              sig_name,
              ep.module(),
              sample_kwargs=inputs,
              dynamic_shapes=dynamic_shapes,
          )
        else:
          converter.add_signature(
              sig_name,
              module.eval(),
              sample_kwargs=inputs,
          )

      with patch_builtin_tuple_for_export():
        lrt_model = converter.convert(
            lightweight_conversion=export_config.experimental_lightweight_conversion,
            strict_export=False,
            **_v2_convert_kwargs(
                export_config,
                weights_loader,
                model_path,
                delete_in_memory_params=export_config.delete_in_memory_params,
            ),
        )

  # Converter V2 writes `model_path` directly. The equivalents of
  # `mu_pass_lib.update_model` run inside the converter: sum->mean fusion is
  # part of the default pipeline and the fp16 cast fold around fully connected
  # ops is enabled via `_v2_convert_kwargs`. `experimental_use_mixed_precision`
  # is rejected for V2 by `ExportableModuleConfig` validation.
  if not export_config.use_v2:
    lrt_model = mu_pass_lib.update_model(lrt_model)  # pyrefly: ignore[bad-argument-type]
    if export_config.experimental_use_mixed_precision:
      print('Applying mixed precision to model...')
      lrt_model = mu_pass_lib.apply_mixed_precision(lrt_model)
    lrt_model.export(model_path)

  del lrt_model
  del converter
  gc.collect()

  # Quantization
  model_path = _quantize_and_cleanup(
      model_path,
      quantization_recipe,
      keep_temporary_files=export_config.keep_temporary_files,
  )

  ext = model_ext_extension.resolve_model_extension(
      source_model_artifacts.model_config, export_config
  )
  if ext is not None:
    model_path = ext.postprocess_prefill_decode_model(
        model_path, source_model_artifacts.model_config, export_config
    )

  return dataclasses.replace(
      exported_model_artifacts,
      prefill_decode_model_path=model_path,
  )


# Re-exported for existing callers; implemented in `quantization` so model
# extensions can share it without importing `export_lib`.
maybe_quantize_model = quantization.maybe_quantize_model
quantize_model = quantization.quantize_model


@progress.task('Export embedder model')
def export_embedder_model(
    source_model_artifacts: SourceModelArtifacts,
    export_config: exportable_module.ExportableModuleConfig,
    exported_model_artifacts: ExportedModelArtifacts,
):
  """Exports embedder."""
  model = source_model_artifacts.model
  if hasattr(model, 'get_text_model'):
    model = model.get_text_model()
  text_model_config = source_model_artifacts.text_model_config
  quantization_recipe = export_config.quantization_recipe
  work_dir = export_config.work_dir
  assert work_dir is not None

  model_type = (
      source_model_artifacts.text_model_config.model_type
      if hasattr(source_model_artifacts, 'text_model_config')
      and source_model_artifacts.text_model_config
      else source_model_artifacts.model_config.model_type
  )
  # Patch model instance for export.
  with model_ext_patches.patch_model(model, model_type, export_config):
    embedding = model.get_input_embeddings()
    embedder_module = external_emb_module.LiteRTExportableModuleForEmbedder(
        embedding
    )
    weights_loader = source_model_artifacts.weights_loader
    if weights_loader is not None:
      weights_loader = weights_loader_lib.submodule_weights_loader(
          weights_loader, source_model_artifacts.model, embedding
      )
    sample_inputs = embedder_module.get_sample_inputs(
        text_model_config, export_config
    )
    model_path = os.path.join(work_dir, 'embedder.tflite')  # pyrefly: ignore[no-matching-overload]
    with contextlib.ExitStack() as stack:
      if export_config.use_v2 and weights_loader is not None:
        stack.enter_context(
            quantization_layer.prepare_quantized_export_modules(
                weights_loader, embedder_module
            )
        )
        weights_loader = stack.enter_context(
            weights_loader_lib.prepare_for_export(
                weights_loader, embedder_module
            )
        )
      device = next(
          itertools.chain(
              embedder_module.parameters(), embedder_module.buffers()
          ),
          torch.empty(0),
      ).device
      converter = converter_utils.Converter()
      for signature_name, (sig_inputs, _) in sample_inputs.items():
        if export_config.use_v2 and weights_loader is not None:
          sig_inputs = {k: v.to(device) for k, v in sig_inputs.items()}
        converter.add_signature(
            signature_name,
            embedder_module.eval(),
            sample_kwargs=sig_inputs,
        )
      lrt_model = converter.convert(
          lightweight_conversion=export_config.experimental_lightweight_conversion,
          strict_export=False,
          **_v2_convert_kwargs(export_config, weights_loader, model_path),
      )
  if not export_config.use_v2:
    lrt_model.export(model_path)
  model_path = _quantize_and_cleanup(
      model_path,
      quantization_recipe,
      keep_temporary_files=export_config.keep_temporary_files,
  )
  return dataclasses.replace(
      exported_model_artifacts,
      embedder_model_path=model_path,
  )


def _convert_and_export_module(
    module: torch.nn.Module,
    sample_inputs: dict[str, tuple[dict[str, torch.Tensor], Any]],
    model_path: str,
    export_config: exportable_module.ExportableModuleConfig,
    weights_loader: weights_loader_lib.WeightsLoader | None,
) -> None:
  """Converts and exports a single exportable module (V1 or V2)."""
  use_v2 = export_config.use_v2
  with contextlib.ExitStack() as stack:
    if not use_v2:
      v2_kwargs = {}
      trace_on_meta = False
    else:
      if weights_loader is not None:
        stack.enter_context(
            quantization_layer.prepare_quantized_export_modules(
                weights_loader, module
            )
        )
        # Parameters are on meta (Converter V2): trace on meta and serve real
        # buffer values and custom module weights to the converter, as for the
        # prefill/decode model.
        weights_loader = stack.enter_context(
            weights_loader_lib.prepare_for_export(weights_loader, module)
        )
      v2_kwargs = _v2_convert_kwargs(export_config, weights_loader, model_path)
      trace_on_meta = weights_loader is not None
    device = next(
        itertools.chain(module.parameters(), module.buffers()),
        torch.empty(0),
    ).device
    converter = converter_utils.Converter()
    for signature_name, (sig_inputs, _) in sample_inputs.items():
      if trace_on_meta:
        sig_inputs = {k: v.to(device) for k, v in sig_inputs.items()}
      converter.add_signature(
          signature_name,
          module.eval(),
          sample_kwargs=sig_inputs,
      )
    converter_flags = dict(getattr(module, 'converter_flags', None) or {})
    if (
        '_litert_converter_flags' in v2_kwargs
        and '_litert_converter_flags' in converter_flags
    ):
      converter_flags['_litert_converter_flags'] = {
          **v2_kwargs['_litert_converter_flags'],
          **converter_flags['_litert_converter_flags'],
      }
    lrt_model = converter.convert(
        strict_export=False,
        **{**v2_kwargs, **converter_flags},
    )
  if not use_v2:
    lrt_model.export(model_path)


@progress.task('Export vision encoder models')
def export_vision_encoder_models(
    source_model_artifacts: SourceModelArtifacts,
    export_config: exportable_module.ExportableModuleConfig,
    exported_model_artifacts: ExportedModelArtifacts,
):
  """Exports vision encoder models."""
  model = source_model_artifacts.model
  image_processor = source_model_artifacts.image_processor
  model_config = source_model_artifacts.model_config
  tokenizer = source_model_artifacts.tokenizer
  weights_loader = source_model_artifacts.weights_loader
  quantization_recipe = (
      export_config.vision_encoder_quantization_recipe
      if export_config.vision_encoder_quantization_recipe is not None
      else export_config.quantization_recipe
  )
  work_dir = export_config.work_dir

  model.set_attn_implementation('eager')
  encoder_module_cls, adapter_module_cls, eoi_module_cls = (
      model_ext_exportables.get_vision_exportables(model_config, export_config)
  )
  encode_module = encoder_module_cls(model, export_config)
  if adapter_module_cls is not None:
    adapter_module = adapter_module_cls(model, export_config, tokenizer)
  else:
    adapter_module = None
  if eoi_module_cls is not None:
    eoi_module = eoi_module_cls(model, export_config, tokenizer)
  else:
    eoi_module = None
  sample_inputs = encode_module.get_sample_inputs(
      model_config,
      image_processor=image_processor,
      **export_config.extra_kwargs,
  )
  vision_encoder_path = os.path.join(work_dir, 'vision_encoder.tflite')  # pyrefly: ignore[no-matching-overload]
  _convert_and_export_module(
      encode_module,
      sample_inputs,
      vision_encoder_path,
      export_config,
      weights_loader,
  )
  vision_encoder_path = _quantize_and_cleanup(
      vision_encoder_path,
      quantization_recipe,
      keep_temporary_files=export_config.keep_temporary_files,
  )

  if adapter_module:
    sample_inputs = adapter_module.get_sample_inputs(
        model_config,
        image_processor=image_processor,
        **export_config.extra_kwargs,
    )
    adapter_path = os.path.join(work_dir, 'vision_adapter.tflite')  # pyrefly: ignore[no-matching-overload]
    _convert_and_export_module(
        adapter_module,
        sample_inputs,
        adapter_path,
        export_config,
        weights_loader,
    )
    adapter_path = _quantize_and_cleanup(
        adapter_path,
        quantization_recipe,
        keep_temporary_files=export_config.keep_temporary_files,
    )
  else:
    adapter_path = None

  if eoi_module:
    sample_inputs = eoi_module.get_sample_inputs(
        model_config,
        **export_config.extra_kwargs,
    )
    eoi_path = os.path.join(work_dir, 'eoi.tflite')  # pyrefly: ignore[no-matching-overload]
    _convert_and_export_module(
        eoi_module,
        sample_inputs,
        eoi_path,
        export_config,
        weights_loader,
    )
  else:
    eoi_path = None

  return dataclasses.replace(
      exported_model_artifacts,
      vision_encoder_model_path=vision_encoder_path,
      vision_adapter_model_path=adapter_path,
      eoi_model_path=eoi_path,
  )


@progress.task('Export audio encoder models for LLM')
def export_audio_encoder_models_for_llm(
    source_model_artifacts: SourceModelArtifacts,
    export_config: exportable_module.ExportableModuleConfig,
    exported_model_artifacts: ExportedModelArtifacts,
) -> ExportedModelArtifacts:
  """Exports audio encoder models for multimodal LLM."""
  model = source_model_artifacts.model
  feature_extractor = source_model_artifacts.feature_extractor
  if feature_extractor is None:
    print('Feature extractor not found. Skipping audio encoder export.')
    return exported_model_artifacts
  model_config = source_model_artifacts.model_config
  tokenizer = source_model_artifacts.tokenizer
  weights_loader = source_model_artifacts.weights_loader
  quantization_recipe = (
      export_config.audio_encoder_quantization_recipe
      if export_config.audio_encoder_quantization_recipe is not None
      else export_config.quantization_recipe
  )
  work_dir = export_config.work_dir

  model.set_attn_implementation('eager')
  encoder_module_cls, adapter_module_cls, eoa_module_cls = (
      model_ext_exportables.get_audio_exportables(model_config, export_config)
  )
  encode_module = encoder_module_cls(model, export_config)
  adapter_module = (
      adapter_module_cls(model, export_config, tokenizer)
      if adapter_module_cls is not None
      else None
  )
  eoa_module = (
      eoa_module_cls(model, export_config, tokenizer)
      if eoa_module_cls is not None
      else None
  )
  sample_inputs = encode_module.get_sample_inputs(
      model_config,
      feature_extractor=feature_extractor,
      **export_config.extra_kwargs,
  )
  audio_encoder_path = os.path.join(work_dir, 'audio_encoder.tflite')  # pyrefly: ignore[no-matching-overload]
  _convert_and_export_module(
      encode_module,
      sample_inputs,
      audio_encoder_path,
      export_config,
      weights_loader,
  )
  audio_encoder_path = _quantize_and_cleanup(
      audio_encoder_path,
      quantization_recipe,
      keep_temporary_files=export_config.keep_temporary_files,
  )

  if adapter_module is not None:
    sample_inputs = adapter_module.get_sample_inputs(
        model_config,
        feature_extractor=feature_extractor,
        **export_config.extra_kwargs,
    )
    adapter_path = os.path.join(work_dir, 'audio_adapter.tflite')  # pyrefly: ignore[no-matching-overload]
    _convert_and_export_module(
        adapter_module,
        sample_inputs,
        adapter_path,
        export_config,
        weights_loader,
    )
    adapter_path = _quantize_and_cleanup(
        adapter_path,
        quantization_recipe,
        keep_temporary_files=export_config.keep_temporary_files,
    )
  else:
    adapter_path = None

  if eoa_module is not None:
    sample_inputs = eoa_module.get_sample_inputs(
        model_config,
        **export_config.extra_kwargs,
    )
    eoa_path = os.path.join(work_dir, 'eoa.tflite')  # pyrefly: ignore[no-matching-overload]
    _convert_and_export_module(
        eoa_module,
        sample_inputs,
        eoa_path,
        export_config,
        weights_loader,
    )
  else:
    eoa_path = None
  return dataclasses.replace(
      exported_model_artifacts,
      audio_encoder_model_path=audio_encoder_path,
      audio_adapter_model_path=adapter_path,
      eoa_model_path=eoa_path,
  )


@progress.task('Export audio encoder models')
def export_audio_encoder_models(
    source_model_artifacts: SourceModelArtifacts,
    export_config: exportable_module.ExportableModuleConfig,
    exported_model_artifacts: ExportedModelArtifacts,
) -> ExportedModelArtifacts:
  """Exports audio encoder models."""

  asr_model_obj = source_model_artifacts.model
  model_config = source_model_artifacts.model_config
  quantization_recipe = export_config.quantization_recipe
  work_dir = export_config.work_dir

  if isinstance(asr_model_obj, asr_model.AsrModel):
    encode_module = speech_exportables.LiteRTExportableModuleForAsrEncode(
        asr_model_obj, export_config
    )
  else:
    exportables = model_ext_exportables.get_speech_exportables(
        model_config, export_config
    )
    encode_module_cls = exportables[0]
    encode_module = encode_module_cls(asr_model_obj, export_config)

  sample_inputs = encode_module.get_sample_inputs(model_config)
  converter = converter_utils.Converter()
  for signature_name, (sample_args, _) in sample_inputs.items():
    if isinstance(sample_args, dict):
      converter.add_signature(
          signature_name,
          encode_module.eval(),
          sample_kwargs=sample_args,
      )
    else:
      converter.add_signature(
          signature_name,
          encode_module.eval(),
          sample_args=sample_args,
      )

  with patch_builtin_tuple_for_export():
    lrt_model = converter.convert(
        lightweight_conversion=export_config.experimental_lightweight_conversion,
        strict_export=False,
    )

  lrt_model = mu_pass_lib.update_model(lrt_model)  # pyrefly: ignore[bad-argument-type]
  if export_config.experimental_use_mixed_precision:
    print('Applying mixed precision to model...')
    lrt_model = mu_pass_lib.apply_mixed_precision(lrt_model)

  audio_encoder_path = os.path.join(work_dir, 'audio_encoder.tflite')  # pyrefly: ignore[no-matching-overload]
  lrt_model.export(audio_encoder_path)

  del lrt_model
  del converter
  gc.collect()

  audio_encoder_path = _quantize_and_cleanup(
      audio_encoder_path,
      quantization_recipe,
      keep_temporary_files=export_config.keep_temporary_files,
  )

  return dataclasses.replace(
      exported_model_artifacts,
      audio_encoder_model_path=audio_encoder_path,
  )


@progress.task('Export ASR models')
def export_asr_models(
    source_model_artifacts: SourceModelArtifacts,
    export_config: exportable_module.ExportableModuleConfig,
    exported_model_artifacts: ExportedModelArtifacts,
):
  """Exports ASR models."""
  asr_model = source_model_artifacts.model
  model_config = source_model_artifacts.model_config
  quantization_recipe = export_config.quantization_recipe
  work_dir = export_config.work_dir

  exportables = model_ext_exportables.get_speech_exportables(
      model_config, export_config
  )
  encode_module_cls = exportables[0]
  decode_module_cls: Any = exportables[1] if len(exportables) > 1 else None

  encode_module = encode_module_cls(asr_model, export_config)
  encoder_sample_inputs_dict = encode_module.get_sample_inputs(model_config)
  encoder_inputs, _ = encoder_sample_inputs_dict['encode']

  decode_module = None
  if decode_module_cls is not None:
    with torch.no_grad():
      encoder_output = encode_module(*encoder_inputs)
    decode_module = decode_module_cls(
        asr_model, export_config, encoder_output=encoder_output
    )

  converter = converter_utils.Converter()

  converter.add_signature(
      'encode',
      encode_module.eval(),
      sample_args=encoder_inputs,
  )

  if decode_module is not None:
    decoder_sample_inputs_dict = decode_module.get_sample_inputs(model_config)
    for signature_name, (sample_args, _) in decoder_sample_inputs_dict.items():
      converter.add_signature(
          signature_name,
          decode_module.eval(),
          sample_args=sample_args,
      )

  with patch_builtin_tuple_for_export():
    lrt_model = converter.convert(
        lightweight_conversion=export_config.experimental_lightweight_conversion,
        strict_export=False,
    )

  lrt_model = mu_pass_lib.update_model(lrt_model)  # pyrefly: ignore[bad-argument-type]
  if export_config.experimental_use_mixed_precision:
    print('Applying mixed precision to model...')
    lrt_model = mu_pass_lib.apply_mixed_precision(lrt_model)

  model_path = os.path.join(work_dir, 'asr_model.tflite')  # pyrefly: ignore[no-matching-overload]
  lrt_model.export(model_path)

  del lrt_model
  del converter
  gc.collect()

  model_path = _quantize_and_cleanup(
      model_path,
      quantization_recipe,
      keep_temporary_files=export_config.keep_temporary_files,
  )

  return dataclasses.replace(
      exported_model_artifacts,
      prefill_decode_model_path=model_path,
  )


@progress.task('Export TTS models')
def export_tts_models(
    source_model_artifacts: SourceModelArtifacts,
    export_config: exportable_module.ExportableModuleConfig,
    exported_model_artifacts: ExportedModelArtifacts,
):
  """Exports TTS models."""
  tts_model = source_model_artifacts.model
  artifacts = tts_model.export(export_config)
  return dataclasses.replace(
      exported_model_artifacts,
      additional_model_paths=artifacts,
  )


@progress.task('Export ImageGen models')
def export_image_gen_models(
    source_model_artifacts: SourceModelArtifacts,
    export_config: exportable_module.ExportableModuleConfig,
    exported_model_artifacts: ExportedModelArtifacts,
):
  """Exports ImageGen models."""
  image_gen_model = source_model_artifacts.model
  artifacts = image_gen_model.export(export_config)
  return dataclasses.replace(
      exported_model_artifacts,
      additional_model_paths=artifacts,
  )


@progress.task('Export Any2Any models')
def export_any2any_models(
    source_model_artifacts: SourceModelArtifacts,
    export_config: exportable_module.ExportableModuleConfig,
    exported_model_artifacts: ExportedModelArtifacts,
):
  """Exports Any2Any multimodal models."""
  any2any_model = source_model_artifacts.model
  artifacts = any2any_model.export(export_config)
  return dataclasses.replace(
      exported_model_artifacts,
      additional_model_paths=artifacts,
  )


@progress.task('Export seq2seq models')
def export_seq2seq_models(
    source_model_artifacts: SourceModelArtifacts,
    export_config: exportable_module.ExportableModuleConfig,
    exported_model_artifacts: ExportedModelArtifacts,
):
  """Exports seq2seq (encoder-decoder) models."""
  seq2seq_model = source_model_artifacts.model
  model_config = source_model_artifacts.model_config
  quantization_recipe = export_config.quantization_recipe
  work_dir = export_config.work_dir

  exportables = model_ext_exportables.get_seq2seq_exportables(
      model_config, export_config
  )
  encode_module_cls = exportables[0]
  decode_module_cls = exportables[1] if len(exportables) > 1 else None

  converter = converter_utils.Converter()

  with (
      model_ext_patches.get_patch_context(
          model_config.model_type, export_config
      ),
      model_ext_patches.patch_model(
          seq2seq_model,
          model_config.model_type,
          export_config,
      ),
  ):
    for seq_len in export_config.prefill_lengths:
      suffix = f'_{seq_len}' if len(export_config.prefill_lengths) > 1 else ''

      encode_module = encode_module_cls(
          seq2seq_model, export_config, seq_len=seq_len
      )

      ((encoder_name, (encoder_inputs, _)),) = encode_module.get_sample_inputs(
          model_config
      ).items()

      converter.add_signature(
          f'{encoder_name}{suffix}',
          encode_module.eval(),
          sample_kwargs=encoder_inputs,
      )

      if decode_module_cls is not None:
        with torch.no_grad():
          encoder_output = encode_module(**encoder_inputs)['last_hidden_state']
        decode_module = decode_module_cls(
            seq2seq_model, export_config, encoder_output=encoder_output
        )
        for decoder_name, (sample_inputs, _) in decode_module.get_sample_inputs(
            model_config
        ).items():
          converter.add_signature(
              f'{decoder_name}{suffix}',
              decode_module.eval(),
              sample_kwargs=sample_inputs,
          )

    with patch_builtin_tuple_for_export():
      lrt_model = converter.convert(
          lightweight_conversion=export_config.experimental_lightweight_conversion,
          strict_export=False,
      )

  lrt_model = mu_pass_lib.update_model(lrt_model)
  model_path = os.path.join(work_dir, 'seq2seq_model.tflite')
  lrt_model.export(model_path)
  del lrt_model, converter
  gc.collect()
  model_path = _quantize_and_cleanup(
      model_path,
      quantization_recipe,
      keep_temporary_files=export_config.keep_temporary_files,
  )
  return dataclasses.replace(
      exported_model_artifacts,
      prefill_decode_model_path=model_path,
  )


@progress.task('Export auxiliary model')
def export_auxiliary_model(
    source_model_artifacts: SourceModelArtifacts,
    export_config: exportable_module.ExportableModuleConfig,
    exported_model_artifacts: ExportedModelArtifacts,
):
  """Exports auxiliary model."""
  model = source_model_artifacts.model
  text_model = (
      model.get_text_model() if hasattr(model, 'get_text_model') else model
  )
  text_model_config = source_model_artifacts.text_model_config
  model_type = (
      getattr(text_model_config, 'model_type', None)
      or getattr(source_model_artifacts.model_config, 'model_type', None)
      or ''
  )
  work_dir = export_config.work_dir
  converter = converter_utils.Converter()
  with (
      model_ext_patches.get_patch_context(model_type, export_config),
      model_ext_patches.patch_model(text_model, model_type, export_config),
  ):
    # RoPE (does not depend on cache_length, export once)
    rope_module = external_rope_module.RoPEEmbedder(text_model)
    sample_inputs = rope_module.get_sample_inputs(
        text_model_config, export_config
    )
    for signature_name, (sample_input, _) in sample_inputs.items():
      converter.add_signature(
          signature_name,
          rope_module.eval(),
          sample_kwargs=sample_input,
      )
    # Attention Mask and Cache Update (depend on cache_length, export for each)
    assert export_config.cache_lengths is not None
    for cache_len in export_config.cache_lengths:
      iter_config = dataclasses.replace(export_config, cache_length=cache_len)

      # Attention Mask
      sliding_window_sizes = [
          getattr(text_model_config, 'sliding_window', None)
      ]
      attention_mask_module = split_cache_module.SplitAttentionMaskBuilder(
          iter_config,
          sliding_window_sizes=sliding_window_sizes,
      )
      # Cache Update
      if iter_config.split_cache_combined_layers:
        cache_update_module = combined_layers.CombinedCacheUpdate.from_config(
            text_model_config, iter_config
        )
      else:
        cache_update_module = split_cache_module.CacheUpdate()

      aux_modules = [
          (
              attention_mask_module,
              attention_mask_module.get_sample_inputs(
                  text_model_config, iter_config
              ),
          ),
          (
              cache_update_module,
              cache_update_module.get_sample_inputs(
                  text_model_config, iter_config
              ),
          ),
      ]
      for module, sample_inputs in aux_modules:
        for signature_name, (sample_input, _) in sample_inputs.items():
          sig_name = signature_name
          if (
              export_config.cache_lengths
              and len(export_config.cache_lengths) > 1
          ):
            sig_name = f'{signature_name}_cache_{cache_len}'
          converter.add_signature(
              sig_name,
              module.eval(),
              sample_kwargs=sample_input,
          )
    model_path = os.path.join(work_dir, 'auxiliary.tflite')  # pyrefly: ignore[no-matching-overload]
    # The auxiliary modules hold no model parameters, only small real buffers
    # (e.g. RoPE `inv_freq`), so Converter V2 needs no weights loader here.
    lrt_model = converter.convert(
        strict_export=False,
        **_v2_convert_kwargs(export_config, None, model_path),
    )
    if not export_config.use_v2:
      lrt_model.export(model_path)
  return dataclasses.replace(
      exported_model_artifacts,
      auxiliary_model_path=model_path,
  )


def export_additional_models_impl(
    name: str,
    exportable_module_cls: torch.nn.Module,
    source_model_artifacts: SourceModelArtifacts,
    export_config: exportable_module.ExportableModuleConfig,
    exported_model_artifacts: ExportedModelArtifacts,
) -> ExportedModelArtifacts:
  """Exports additional model."""
  model = source_model_artifacts.model
  text_model_config = source_model_artifacts.text_model_config
  quantization_recipe = export_config.quantization_recipe
  work_dir = export_config.work_dir
  assert work_dir is not None
  embedder_module = exportable_module_cls(model)
  model_path = os.path.join(work_dir, f'{name}.tflite')
  sample_inputs = embedder_module.get_sample_inputs(
      text_model_config, export_config
  )
  _convert_and_export_module(
      embedder_module,
      sample_inputs,
      model_path,
      export_config,
      source_model_artifacts.weights_loader,
  )
  model_path = _quantize_and_cleanup(
      model_path,
      quantization_recipe,
      keep_temporary_files=export_config.keep_temporary_files,
  )
  additional_models = exported_model_artifacts.additional_model_paths or {}
  additional_models[name] = model_path
  return dataclasses.replace(
      exported_model_artifacts,
      additional_model_paths=additional_models,
  )


def export_additional_models(
    source_model_artifacts: SourceModelArtifacts,
    export_config: exportable_module.ExportableModuleConfig,
    exported_model_artifacts: ExportedModelArtifacts,
) -> ExportedModelArtifacts:
  """Exports embedder."""
  exportable_model_cls_dict = model_ext_exportables.get_additional_exportables(
      source_model_artifacts.model_config, export_config
  )
  for name, exportable_module_cls in exportable_model_cls_dict.items():
    with progress.task(f'Export {name} model'):
      exported_model_artifacts = export_additional_models_impl(
          name,
          exportable_module_cls,
          source_model_artifacts,
          export_config,
          exported_model_artifacts,
      )
  return exported_model_artifacts


def _maybe_patch_tokenizer(tokenizer_path: str) -> None:
  """Patches BPE tokenizer if it has Metaspace pre-tokenizer but BPE chars in vocab."""
  if not tokenizer_path.endswith('.json'):
    return
  with open(tokenizer_path, 'r') as f:
    try:
      data = json.load(f)
    except json.JSONDecodeError:
      return

  model = data.get('model') or {}
  pre_tokenizer = data.get('pre_tokenizer') or {}
  is_bpe = model.get('type') == 'BPE'
  has_metaspace = pre_tokenizer.get('type') == 'Metaspace'
  if not (is_bpe and has_metaspace):
    return

  vocab = model.get('vocab') or {}
  if not isinstance(vocab, dict):
    return
  # Compare ByteLevel marker frequency against Metaspace replacement frequency.
  # Genuine multilingual SentencePiece/Metaspace BPE tokenizers (e.g.
  # Parakeet-TDT-0.6B-v3) can include literal Maltese letters 'Ġ' / 'Ċ'
  # alongside thousands of '▁' metaspace tokens, whereas misconfigured
  # ByteLevel-BPE tokenizers predominantly use 'Ġ' / 'Ċ' as whitespace markers.
  replacement = pre_tokenizer.get('replacement') or '▁'
  bpe_char_count = sum(1 for k in vocab if 'Ġ' in k or 'Ċ' in k)
  metaspace_count = sum(1 for k in vocab if replacement in k)
  has_bpe_chars = bpe_char_count > 0 and bpe_char_count > metaspace_count

  if has_bpe_chars:
    print(
        'WARNING: Detected BPE tokenizer with Metaspace pre-tokenizer but BPE'
        ' characters in vocab. Patching to ByteLevel.'
    )
    data['pre_tokenizer'] = {
        'type': 'ByteLevel',
        'add_prefix_space': False,
        'trim_offsets': True,
        'use_regex': True,
    }
    data['decoder'] = {
        'type': 'ByteLevel',
        'add_prefix_space': True,
        'trim_offsets': False,
        'use_regex': True,
    }
    with open(tokenizer_path, 'w') as f:
      json.dump(data, f, indent=2)


@progress.task('Export tokenizer')
def export_tokenizer(
    source_model_artifacts: SourceModelArtifacts,
    export_config: exportable_module.ExportableModuleConfig,
    exported_model_artifacts: ExportedModelArtifacts,
) -> ExportedModelArtifacts:
  """Exports tokenizer."""
  tokenizer = source_model_artifacts.tokenizer
  work_dir = export_config.work_dir
  if hasattr(tokenizer, 'vocab_file') and tokenizer.vocab_file:
    tokenizer_path = tokenizer.vocab_file
    if tokenizer_path.endswith('tokenizer.model'):
      with open(tokenizer_path, 'rb') as f:
        with open(os.path.join(work_dir, 'tokenizer.model'), 'wb') as f_out:  # pyrefly: ignore[no-matching-overload]
          f_out.write(f.read())
      tokenizer_path = os.path.join(work_dir, 'tokenizer.model')  # pyrefly: ignore[no-matching-overload]
      return dataclasses.replace(
          exported_model_artifacts,
          tokenizer_model_path=tokenizer_path,
      )
  try:
    tokenizer_path = tokenizer.save_pretrained(work_dir, legacy_format=False)  # pyrefly: ignore[bad-argument-type]
    # TODO(weiyiw): This is rough... polish it.
    if isinstance(tokenizer_path, tuple):
      tokenizer_path = [
          x for x in tokenizer_path if x.endswith('tokenizer.json')
      ]
      assert len(tokenizer_path) == 1
      tokenizer_path = tokenizer_path[0]
    _maybe_patch_tokenizer(tokenizer_path)
    return dataclasses.replace(
        exported_model_artifacts,
        tokenizer_model_path=tokenizer_path,
    )
  except Exception:  # pylint: disable=broad-exception-caught
    # Fallback to convert tokenizer to sentencepiece.
    print('Failed to export tokenizer. Converting to sentencepiece.')
    spm_serialized = tokenizer_lib.convert(tokenizer)
    tokenizer_path = os.path.join(work_dir, 'tokenizer.spiece')  # pyrefly: ignore[no-matching-overload]
    with open(tokenizer_path, 'wb') as f:
      f.write(spm_serialized)
  return dataclasses.replace(
      exported_model_artifacts,
      tokenizer_model_path=tokenizer_path,
  )


@progress.task('AOT Compilation')
def aot_compile_model(
    source_model_artifacts: SourceModelArtifacts,
    export_config: exportable_module.ExportableModuleConfig,
    exported_model_artifacts: ExportedModelArtifacts,
):
  """AOT compiles the model.

  DEPRECATED: This legacy compilation workflow (which compiles individual
  sub-models before packaging) is deprecated and will be removed soon. Please
  use the LiteRT-LM package compiler `compile_litertlm` instead.
  """
  del source_model_artifacts  # Unused.
  assert export_config.aot_backend is not None
  assert export_config.aot_soc_model is not None
  config = {
      'backend_id': export_config.aot_backend,
      'soc_model': export_config.aot_soc_model,
  }
  if export_config.aot_compilation_config_dict is not None:
    config['compilation_config'] = export_config.aot_compilation_config_dict  # pyrefly: ignore[bad-assignment]

  backend_class = import_vendor.import_vendor(export_config.aot_backend)
  backend = backend_class.create(config)

  target = backend.target
  source_model = exported_model_artifacts.prefill_decode_model_path
  assert source_model is not None, 'Prefill-decode model is not found.'
  output_dir = export_config.work_dir
  output_path = source_model.removesuffix('.tflite') + '_aot_compiled.tflite'
  config_dict = export_config.aot_compilation_config_dict or {}
  aot_config = aot_types.CompilationConfig(
      target=target,
      **config_dict,
  )
  aot_results = aot_compile.aot_compile(
      source_model,
      output_dir=output_dir,
      config=aot_config,
  )
  assert aot_results.models, 'AOT compilation failed.'
  assert len(aot_results.models) == 1, 'Currently only support one target.'
  aot_results.models[0].save(output_path, export_only=True)
  return dataclasses.replace(
      exported_model_artifacts,
      prefill_decode_model_path=output_path,
  )


@progress.task('NPU Package Compilation')
def compile_litertlm_bundle(
    source_model_artifacts: SourceModelArtifacts,
    export_config: exportable_module.ExportableModuleConfig,
    exported_model_artifacts: ExportedModelArtifacts,
):
  """Compiles the packaged .litertlm file using the new NPU compiler."""

  model_name = source_model_artifacts.model_config.model_type
  litert_lm_model_path = exported_model_artifacts.litert_lm_model_path
  assert litert_lm_model_path is not None, 'LiteRT-LM model path not found.'

  backend = export_config.aot_backend
  soc_model = export_config.aot_soc_model
  assert backend is not None, 'aot_backend is required for compilation.'
  assert soc_model is not None, 'aot_soc_model is required for compilation.'

  litert_lm_npu_compiler.compile_litertlm(
      input_litertlm=litert_lm_model_path,
      output_litertlm=litert_lm_model_path,
      backend=backend,
      soc_model=soc_model,
      compile_configs=export_config.compile_configs,
      model_name=model_name,
      overwrite=True,
  )
  return exported_model_artifacts
