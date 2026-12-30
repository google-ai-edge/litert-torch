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
"""MiniCPM-o 5.5 Qwen3.5-MoE backbone config and exportable wrappers."""

from __future__ import annotations

from collections.abc import Mapping
import copy
import inspect
from typing import Any

from litert_torch.generative.export_hf.model_ext.qwen3_5 import exportable_module as qwen3_5_exportable
import torch
import transformers
from transformers.models.qwen3_5_moe import configuration_qwen3_5_moe

_QWEN3_5_MOE_TEXT_MODEL_TYPES = frozenset({'qwen3_5_moe_text', 'qwen3_5_moe'})


def is_minicpm_o_5_5_config(config_or_dict: Any) -> bool:
  """Returns whether `config_or_dict` describes MiniCPM-o 5.5 (Qwen3.5 MoE)."""
  if config_or_dict is None:
    return False
  if isinstance(config_or_dict, Mapping):
    text_type = config_or_dict.get('text_model_type')
    return str(text_type or '') in _QWEN3_5_MOE_TEXT_MODEL_TYPES
  text_type = getattr(config_or_dict, 'text_model_type', None)
  return str(text_type or '') in _QWEN3_5_MOE_TEXT_MODEL_TYPES


def build_minicpm_o_5_5_text_config(
    raw_dict: Mapping[str, Any],
) -> configuration_qwen3_5_moe.Qwen3_5MoeTextConfig:
  """Builds a `Qwen3_5MoeTextConfig` from a MiniCPM-o 5.5 `config.json` dict."""
  data = copy.deepcopy(dict(raw_dict))
  data.pop('dtype', None)
  data.pop('torch_dtype', None)
  quant_config = data.get('quantization_config')

  sig = inspect.signature(
      configuration_qwen3_5_moe.Qwen3_5MoeTextConfig.__init__
  )
  known = {
      name
      for name, param in sig.parameters.items()
      if name != 'self' and param.kind != inspect.Parameter.VAR_KEYWORD
  }
  base_keys = set(
      inspect.signature(transformers.PretrainedConfig.__init__).parameters
  ) - {'self', 'kwargs'}
  allowed = known | base_keys
  filtered = {k: v for k, v in data.items() if k in allowed}
  # Keep `model_type` compatible during `@strict` init, then restore `minicpmo`
  # so `resolve_model_extension(cfg)` routes back to `MiniCpmOExtension`.
  filtered['model_type'] = 'qwen3_5_moe_text'
  cfg = configuration_qwen3_5_moe.Qwen3_5MoeTextConfig(**filtered)
  setattr(cfg, 'model_type', str(raw_dict.get('model_type') or 'minicpmo'))
  setattr(
      cfg,
      'text_model_type',
      str(raw_dict.get('text_model_type') or 'qwen3_5_moe_text'),
  )
  if quant_config is not None:
    setattr(cfg, 'quantization_config', copy.deepcopy(quant_config))
  return cfg


def keep_gdn_conv_states_fp32(kv_cache: Any) -> None:
  """Keeps GDN `conv_states` in float32 for hybrid GDN/attention caches.

  Keeping `inputs_embeds` and `conv_states` in float32 while storing attention
  `kv_cache_{k,v}` in float16 ensures `tfl.gather` in `odml.short_conv_step`,
  XNNPACK CPU `moe`, and CPU `FULLY_CONNECTED` all receive float32 activations,
  while ML Drift GPU runs activations in fp16 via `prefer_activation_type`.

  Args:
    kv_cache: Hybrid cache object with a `layers` sequence.
  """
  for layer in getattr(kv_cache, 'layers', ()):
    conv_states = getattr(layer, 'conv_states', None)
    if (
        isinstance(conv_states, torch.Tensor)
        and conv_states.dtype != torch.float32
    ):
      layer.conv_states = conv_states.to(torch.float32)


class _MiniCpmO55ExternalEmbedderMixin:
  """Mixin keeping `inputs_embeds` and GDN `conv_states` in fp32 for CPU+GPU."""

  export_config: Any

  def adapt_inputs(
      self,
      tokens,
      embeddings,
      input_pos,
      kv_cache,
      mask,
      use_bool_mask: bool = False,
      **kwargs,
  ):
    """Adapts model inputs while preserving fp32 GDN conv states."""
    ret = super().adapt_inputs(  # pyrefly: ignore[missing-attribute]
        tokens,
        embeddings,
        input_pos,
        kv_cache,
        mask,
        use_bool_mask=use_bool_mask,
        **kwargs,
    )
    if embeddings is not None:
      trace_dtype = (
          self.export_config.get_torch_dtype()
          if hasattr(self.export_config, 'get_torch_dtype')
          else torch.float32
      )
      ret['inputs_embeds'] = embeddings.to(trace_dtype)
    return ret

  def _update_sample_masks(self, sample_dict: dict[str, Any]) -> dict[str, Any]:
    """Replaces `-1e38` masks with fp16-safe `-1e4` and keeps GDN conv fp32."""
    for sample_val in sample_dict.values():
      samples = sample_val if isinstance(sample_val, list) else [sample_val]
      for entry in samples:
        sample = entry[0] if isinstance(entry, tuple) else entry
        if not isinstance(sample, dict):
          continue
        if 'kv_cache' in sample:
          keep_gdn_conv_states_fp32(sample['kv_cache'])
        if 'mask' in sample and 'input_pos' in sample:
          if 'tokens' in sample:
            seq_len = sample['tokens'].shape[1]
            device = sample['tokens'].device
          elif 'embeddings' in sample:
            seq_len = sample['embeddings'].shape[1]
            device = sample['embeddings'].device
          else:
            seq_len = sample['input_pos'].shape[0]
            device = sample['input_pos'].device
          mask_val = sample['mask']
          if isinstance(mask_val, torch.Tensor):
            cache_len = mask_val.shape[-1]
            mask_dtype = mask_val.dtype
            cache_positions = torch.arange(cache_len, device=device).view(
                1, 1, 1, cache_len
            )
            q_pos = sample['input_pos'].view(1, 1, seq_len, 1).to(device=device)
            causal_bool = cache_positions <= q_pos
            if mask_dtype == torch.bool:
              sample['mask'] = causal_bool
            else:
              fill = -1e4 if mask_dtype == torch.float16 else -1e38
              sample['mask'] = torch.where(
                  causal_bool,
                  torch.zeros((1,), dtype=mask_dtype, device=device),
                  torch.full((1,), fill, dtype=mask_dtype, device=device),
              )
    return sample_dict


class MiniCpmO55PrefillExternalEmbedder(
    _MiniCpmO55ExternalEmbedderMixin,
    qwen3_5_exportable.LiteRTExportableModuleForQwen3_5PrefillExternalEmbedder,
):
  """MiniCPM-o 5.5 external-embedder prefill exportable (CPU + GPU fp16 KV)."""


class MiniCpmO55GenerateExternalEmbedder(
    _MiniCpmO55ExternalEmbedderMixin,
    qwen3_5_exportable.LiteRTExportableModuleForQwen3_5GenerateExternalEmbedder,
):
  """MiniCPM-o 5.5 external-embedder decode exportable (CPU + GPU fp16 KV)."""


class MiniCpmO55Any2AnyGenerateModule(MiniCpmO55GenerateExternalEmbedder):
  """Any2Any decode module concatenating `[logits, last_hidden_state]`."""

  # pylint: disable=arguments-renamed
  def forward(
      self,
      embeddings,
      input_pos,
      kv_cache,
      mask,
      local_mask=None,
      **kwargs,
  ):
    include_hidden = bool(
        self.export_config.extra_kwargs.get(
            'include_decode_hidden_states', True
        )
    )
    if not include_hidden:
      return super().forward(
          embeddings, input_pos, kv_cache, mask, local_mask=local_mask, **kwargs
      )
    kwargs.update(self.composite_flags())
    inputs = self.adapt_inputs(
        None,
        embeddings,
        input_pos,
        kv_cache,
        mask,
        local_mask=local_mask,
        use_bool_mask=self.export_config.extra_kwargs.get(
            'use_bool_mask', False
        ),
        **kwargs,
    )
    inputs |= self.attention_kwargs()
    inputs_embeds = inputs['inputs_embeds']
    positions = inputs.get('position_ids')
    if positions is None:
      positions = inputs.get('cache_position')
    if positions is None:
      positions = torch.arange(
          inputs_embeds.shape[1],
          device=inputs_embeds.device,
          dtype=torch.int32,
      ).unsqueeze(0)
    positions = positions.to(torch.int32)
    if positions.ndim == 3:
      positions = positions[0]
    if positions.ndim == 1:
      positions = positions.unsqueeze(0)
    merged_kwargs = {
        k: v
        for k, v in inputs.items()
        if k not in (
            'input_ids',
            'inputs_embeds',
            'position_ids',
            'past_key_values',
            'cache_position',
            'valid_mask',
        )
    }
    static_model = self.model.static_model
    hidden_states, past_key_values = static_model.model(
        None,
        positions,
        past_key_values=inputs.get('past_key_values'),
        valid_mask=inputs.get('valid_mask'),
        inputs_embeds=inputs_embeds,
        **merged_kwargs,
    )
    logits = static_model.lm_head(hidden_states)
    combined = torch.cat(
        [logits.to(torch.float32), hidden_states.to(torch.float32)], dim=-1
    )
    return {
        'kv_cache': past_key_values,
        'logits': combined,
    }
