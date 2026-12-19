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
"""Exportable module for split cache attention models."""

import copy
from litert_torch.generative.export_hf.core import cache as base_cache_lib
from litert_torch.generative.export_hf.core import exportable_module as base_exportable_module
from litert_torch.generative.export_hf.core import utils
from litert_torch.generative.export_hf.core.split_cache import attention_mask
from litert_torch.generative.export_hf.core.split_cache import cache as kv_cache_lib
import torch
from torch import nn


class LiteRTSplitCacheExportableModuleForDecoderOnlyLM(
    base_exportable_module.LiteRTExportableModuleForDecoderOnlyLM
):
  """Exportable module for decoder only LM."""

  def adapt_inputs(  # pyrefly: ignore[bad-override]
      self,
      embeddings,
      pos_emb,
      mask,
      kv_cache,
  ):
    mask_global = mask['global']
    if 'local' in mask:
      mask_local = mask['local']
    else:
      mask_local = None
    pos_emb_cos = pos_emb['cos']
    pos_emb_sin = pos_emb['sin']
    if 'local_cos' in pos_emb:
      pos_emb_local_cos = pos_emb['local_cos']
      pos_emb_local_sin = pos_emb['local_sin']
    else:
      pos_emb_local_cos = None
      pos_emb_local_sin = None
    sliding_window = getattr(self.model.config, 'sliding_window', None)
    if not sliding_window:
      try:
        sliding_window = getattr(
            self.model.config.text_config, 'sliding_window'
        )
      except AttributeError:
        sliding_window = None

    if sliding_window is not None:
      masks = {
          'full_attention': mask_global,
      }
      if utils.has_sliding_attention(self.model):
        masks['sliding_attention'] = mask_local
    else:
      masks = mask_global

    ret = {}
    # With experimental_use_fp16 the decoder computes in fp16 (as in the
    # non-split CPU/GPU path); model-specific fp32 islands such as RMSNorm and
    # softmax upcast internally. Model inputs stay fp32 so that the runtime
    # interface is unchanged.
    compute_dtype = (
        torch.float16
        if self.export_config.experimental_use_fp16
        else embeddings.dtype
    )
    ret['inputs_embeds'] = embeddings.to(compute_dtype)

    # Positions follow the inputs' device (`meta` for V2 export).
    seq_len = embeddings.shape[1]
    device = embeddings.device
    cache_runtime_args = {
        'cache_position': torch.arange(seq_len, device=device)
    }
    kv_cache.set_cache_runtime_args(cache_runtime_args)

    ret.update({
        'position_ids': torch.arange(seq_len, device=device)[None, :],
        'past_key_values': kv_cache,
        'cache_position': torch.arange(seq_len, device=device),
        'attention_mask': masks,
        # Other common settings
        'use_cache': True,
    })

    language_model = self.model.model
    if hasattr(self.model.model, 'language_model'):
      language_model = self.model.model.language_model

    assert language_model.original_rotary_emb is not None
    language_model.rotary_emb.data = (  # pyrefly: ignore[missing-attribute]
        pos_emb_cos.permute(0, 2, 1, 3).squeeze(0).to(compute_dtype),
        pos_emb_sin.permute(0, 2, 1, 3).squeeze(0).to(compute_dtype),
    )
    if utils.has_local_rope(self.model):
      assert pos_emb_local_cos is not None
      assert pos_emb_local_sin is not None
      rope_data = {
          'full_attention': language_model.rotary_emb.data,
          'sliding_attention': (
              pos_emb_local_cos.permute(0, 2, 1, 3)
              .squeeze(0)
              .to(compute_dtype),
              pos_emb_local_sin.permute(0, 2, 1, 3)
              .squeeze(0)
              .to(compute_dtype),
          ),
      }
      language_model.rotary_emb.data = rope_data  # pyrefly: ignore[missing-attribute]

    return ret

  def post_process_kv_cache(self, output_cache):
    assert isinstance(output_cache, kv_cache_lib.LiteRTLMSplitCache)
    # Keyed by the real decoder layer index (matching `_flatten_kvc_t`'s
    # `f"{i}"`-style naming for kv_cache_* inputs) rather than a plain list,
    # so the exported output tensor names (e.g. kv_slice_k_{i}_output) use
    # the real layer id instead of a position-in-list counter that only
    # covers the subset of layers handled by each branch below.
    k_slices = {}
    v_slices = {}
    c_slices = {}
    r_slices = {}
    for i, layer in enumerate(output_cache.layers):
      # Linear-attention layers (e.g. Qwen3.5's GatedDeltaNet) keep
      # `conv_states`/`recurrent_states` instead of `keys`/`values`. They're
      # still `isinstance`-compatible with a dummy `(1, 1, 1, 1)` `keys`
      # placeholder for interface compatibility, so check the concrete type,
      # not `hasattr`. `conv_states`/`recurrent_states` already hold the full
      # updated state (a whole-state replace, not an incremental slice like
      # keys/values), so they can be externalized as-is for the cache update.
      if isinstance(layer, base_cache_lib.LiteRTLMConvCacheLayer):
        c_slices[str(i)] = layer.conv_states
        if layer.recurrent_states is not None:
          r_slices[str(i)] = layer.recurrent_states
        continue
      k_slices[str(i)] = layer.keys[1]  # pyrefly: ignore[missing-attribute]
      v_slices[str(i)] = layer.values[1]  # pyrefly: ignore[missing-attribute]
    assert all(x is not None for x in k_slices.values())
    assert all(x is not None for x in v_slices.values())
    assert all(x is not None for x in c_slices.values())
    assert all(x is not None for x in r_slices.values())
    # Only non-empty groups: `flat_dict_names` still names an empty dict, so an
    # empty group would shift every later output name (e.g. `logits` would be
    # exported as `kv_slice_c` for a model without linear-attention layers).
    groups = {
        'kv_slice_k': k_slices,
        'kv_slice_v': v_slices,
        'kv_slice_c': c_slices,
        'kv_slice_r': r_slices,
    }
    return {name: slices for name, slices in groups.items() if slices}

  def _get_input(self, batch_size, input_length, cache_length):

    export_config = self.export_config

    model_config = self.model.model.config
    if hasattr(model_config, 'text_config'):
      model_config = model_config.text_config
    if hasattr(model_config, 'allow_global_per_layer_attribute_access'):
      setattr(model_config, 'allow_global_per_layer_attribute_access', True)

    embed_size_per_head = getattr(model_config, 'head_dim', None)
    if (
        embed_size_per_head is None
        and hasattr(model_config, 'hidden_size')
        and hasattr(model_config, 'num_attention_heads')
    ):
      embed_size_per_head = (
          model_config.hidden_size // model_config.num_attention_heads  # pyrefly: ignore[unsupported-operation]
      )

    global_head_dim = getattr(model_config, 'global_head_dim', None)
    if global_head_dim is None:
      layer_types = getattr(model_config, 'layer_types', None)
      per_layer_config = getattr(model_config, 'per_layer_config', None)
      if layer_types is not None and per_layer_config is not None:
        for idx, layer_type in enumerate(layer_types):
          if layer_type == 'full_attention':
            layer_cfg = None
            if isinstance(per_layer_config, dict):
              layer_cfg = per_layer_config.get(idx) or per_layer_config.get(
                  str(idx)
              )
            elif idx < len(per_layer_config):
              layer_cfg = per_layer_config[idx]

            if layer_cfg is not None:
              if isinstance(layer_cfg, dict):
                global_head_dim = layer_cfg.get('head_dim')
              else:
                global_head_dim = getattr(layer_cfg, 'head_dim', None)
              if global_head_dim is not None:
                break

    global_embed_size_per_head = global_head_dim or embed_size_per_head

    # Sample inputs must live on the model's device (`meta` for V2 export).
    device = self.device
    sample_inputs = {
        'embeddings': torch.ones(  # pyrefly: ignore[no-matching-overload]
            (batch_size, input_length, model_config.hidden_size),
            dtype=torch.float32,
            device=device,
        ),
    }
    pos_emb = {
        'cos': torch.ones(  # pyrefly: ignore[no-matching-overload]
            (1, input_length, 1, global_embed_size_per_head),
            dtype=torch.float32,
            device=device,
        ),
        'sin': torch.ones(  # pyrefly: ignore[no-matching-overload]
            (1, input_length, 1, global_embed_size_per_head),
            dtype=torch.float32,
            device=device,
        ),
    }
    if utils.has_local_rope(self.model):
      pos_emb.update({
          'local_cos': torch.ones(  # pyrefly: ignore[no-matching-overload]
              (1, input_length, 1, embed_size_per_head),
              dtype=torch.float32,
              device=device,
          ),
          'local_sin': torch.ones(  # pyrefly: ignore[no-matching-overload]
              (1, input_length, 1, embed_size_per_head),
              dtype=torch.float32,
              device=device,
          ),
      })

    mask_shape = (1, 1, input_length, cache_length + input_length)

    mask = {
        'global': torch.ones(mask_shape, dtype=torch.float32, device=device),
    }
    if utils.has_sliding_attention(self.model):
      if export_config.sliding_window_ring_buffer_size is not None:
        local_mask_shape = (
            1,
            1,
            input_length,
            export_config.sliding_window_ring_buffer_size + input_length,
        )
      else:
        local_mask_shape = mask_shape
      mask.update({
          'local': torch.ones(
              local_mask_shape, dtype=torch.float32, device=device
          ),
      })
    sample_inputs.update({
        'mask': mask,
        'pos_emb': pos_emb,
    })
    return sample_inputs


class LiteRTSplitCacheExportableModuleForDecoderOnlyLMPrefill(
    LiteRTSplitCacheExportableModuleForDecoderOnlyLM
):
  """Exportable module for decoder only LM."""

  def forward(
      self,
      embeddings,
      pos_emb,
      mask,
      kv_cache,
  ):
    inputs = self.adapt_inputs(
        embeddings,
        pos_emb,
        mask,
        kv_cache,
    )
    inputs |= self.attention_kwargs()
    output = self.model(**inputs)
    output_cache = output.past_key_values
    return self.post_process_kv_cache(output_cache)

  def get_sample_inputs(
      self,
      model_config,
      **kwargs,
  ):
    export_config = self.export_config
    kv_cache_inputs, _ = self.get_sample_kv_cache(model_config)

    sample_inputs = {}
    for prefill_length in export_config.prefill_lengths:
      inputs = {
          **kv_cache_inputs,
          **self._get_input(
              export_config.batch_size,
              prefill_length,
              export_config.cache_length,
          ),
      }
      sample_inputs[f'prefill_{prefill_length}'] = (inputs, {})
    return sample_inputs


class LiteRTSplitCacheExportableModuleForDecoderOnlyLMGenerate(
    LiteRTSplitCacheExportableModuleForDecoderOnlyLM
):
  """Exportable module for decoder only LM."""

  def forward(
      self,
      embeddings,
      pos_emb,
      mask,
      kv_cache,
  ):
    inputs = self.adapt_inputs(
        embeddings,
        pos_emb,
        mask,
        kv_cache,
    )
    inputs |= self.attention_kwargs()
    output = self.model(**inputs)
    output_cache = output.past_key_values
    ret = self.post_process_kv_cache(output_cache)
    # Logits are always emitted in fp32: the runtime samplers expect fp32.
    ret['logits'] = output.logits.to(torch.float32)
    return ret

  def get_sample_inputs(
      self,
      model_config,
      **kwargs,
  ):
    export_config = self.export_config
    kv_cache_inputs, _ = self.get_sample_kv_cache(model_config)
    sample_inputs = {
        **kv_cache_inputs,
        **self._get_input(
            export_config.batch_size,
            1,
            export_config.cache_length,
        ),
    }
    return {'decode': (sample_inputs, {})}


class SplitAttentionMaskBuilder(nn.Module):
  """Split attention mask builder."""

  def __init__(
      self,
      export_config: base_exportable_module.ExportableModuleConfig,
      sliding_window_sizes: list[int | None] | None = None,
  ):
    super().__init__()
    context_size = export_config.cache_length
    sliding_window_ring_buffer_size = (
        export_config.sliding_window_ring_buffer_size
    )
    if sliding_window_sizes is None:
      sliding_window_sizes = [None]
    local_masks = {}
    self.global_mask = attention_mask.SplitAttentionMask(
        context_size, None, sliding_window_ring_buffer_size
    )
    for sliding_window_size in sliding_window_sizes:
      if sliding_window_size is not None:
        local_masks[sliding_window_size] = attention_mask.SplitAttentionMask(
            context_size, sliding_window_size, sliding_window_ring_buffer_size
        )
      else:
        self.global_mask = attention_mask.SplitAttentionMask(
            context_size, None, sliding_window_ring_buffer_size
        )
    self.local_masks = local_masks

  def forward(
      self,
      input_tokens: torch.Tensor,
      time_step: torch.Tensor,
      valid_mask: torch.Tensor,
  ) -> dict[str, attention_mask.SplitMask]:
    if self.global_mask is None:
      global_mask = None
    else:
      global_mask = self.global_mask(input_tokens, time_step, valid_mask)
    local_masks = {
        window_size: builder(input_tokens, time_step, valid_mask)
        for window_size, builder in self.local_masks.items()
    }

    if len(local_masks) == 1:
      local_masks = list(local_masks.values())[0]
    elif not len(local_masks):
      local_masks = None
    return {
        'mask': attention_mask.SplitMask(
            mask=global_mask, local_masks=local_masks
        )
    }

  @classmethod
  def get_sample_inputs(
      cls,
      model_config,
      export_config: base_exportable_module.ExportableModuleConfig,
  ):
    """Gets sample inputs."""
    del model_config
    sample_inputs = {}
    for prefill_length in export_config.prefill_lengths:
      inputs = {
          'input_tokens': torch.full((1, prefill_length), 0, dtype=torch.int32),
          'time_step': torch.tensor(1, dtype=torch.int32),
          'valid_mask': torch.ones((1, prefill_length), dtype=torch.bool),
      }
      sample_inputs[f'prefill_mask_{prefill_length}'] = (inputs, {})
    decode_inputs = {
        'input_tokens': torch.full((1, 1), 0, dtype=torch.int32),
        'time_step': torch.tensor(1, dtype=torch.int32),
        'valid_mask': torch.ones((1, 1), dtype=torch.bool),
    }
    sample_inputs['decode_mask'] = (decode_inputs, {})
    return sample_inputs


class CacheUpdate(torch.nn.Module):
  """Exportable module for decoder only LM running on NPU."""

  def forward(
      self,
      kv_slice: base_cache_lib.LiteRTLMCache,
      kv_cache: base_cache_lib.LiteRTLMCache,
      input_pos: torch.Tensor,
      valid_mask: torch.Tensor | None = None,
  ):
    assert len(kv_slice.layers) == len(kv_cache.layers)
    num_layers = len(kv_slice.layers)

    cache_kwargs = {'cache_position': input_pos, 'kv_slice_preprocessed': True}
    if valid_mask is not None:
      cache_kwargs['valid_mask'] = valid_mask
    kv_cache.set_cache_runtime_args(cache_kwargs)

    for i in range(num_layers):
      # Linear-attention layers (e.g. Qwen3.5's GatedDeltaNet) keep their own
      # `conv_states`/`recurrent_states`, not `keys`/`values`. They're still
      # `isinstance`-compatible with a dummy `(1, 1, 1, 1)` `keys` placeholder
      # for interface compatibility, so check the concrete type, not
      # `hasattr`. The main graph computes a full-state replacement (not an
      # incremental new-token chunk), so copy it into the persistent cache
      # directly rather than through `update_conv_state`'s incremental-append
      # logic, which assumes its input is only the newly-seen tokens.
      slice_layer = kv_slice.layers[i]
      if isinstance(slice_layer, base_cache_lib.LiteRTLMConvCacheLayer):
        cache_layer = kv_cache.layers[i]
        assert isinstance(cache_layer, base_cache_lib.LiteRTLMConvCacheLayer)
        cache_layer.conv_states.copy_(slice_layer.conv_states)
        if slice_layer.recurrent_states is not None:
          cache_layer.update_recurrent_state(slice_layer.recurrent_states)
        continue
      assert hasattr(kv_slice.layers[i], 'values')
      k_slice = kv_slice.layers[i].keys  # pyrefly: ignore[missing-attribute]
      v_slice = kv_slice.layers[i].values  # pyrefly: ignore[missing-attribute]
      kv_cache.update(k_slice, v_slice, i)

    return {'kv_cache': kv_cache}

  @classmethod
  def _get_input(
      cls,
      model_config,
      input_length,
      export_config: base_exportable_module.ExportableModuleConfig,
  ):
    """Gets sample inputs for the model."""
    kv_cache = base_cache_lib.LiteRTLMCache.create_from_config(
        model_config, export_config
    )
    slice_export_config = copy.deepcopy(export_config)
    slice_export_config.cache_length = input_length
    if slice_export_config.sliding_window_ring_buffer_size is not None:
      slice_export_config.sliding_window_ring_buffer_size = input_length
    kv_slice = base_cache_lib.LiteRTLMCache.create_from_config(
        model_config, slice_export_config
    )
    return {
        'kv_cache': kv_cache,
        'kv_slice': kv_slice,
        'input_pos': torch.ones((input_length), dtype=torch.int32),
        'valid_mask': torch.ones((1, input_length), dtype=torch.bool),
    }

  @classmethod
  def get_sample_inputs(
      cls,
      model_config,
      export_config: base_exportable_module.ExportableModuleConfig,
  ):
    """Gets sample inputs."""
    sample_inputs = {}
    for prefill_length in export_config.prefill_lengths:
      inputs = cls._get_input(
          model_config,
          prefill_length,
          export_config,
      )
      sample_inputs[f'prefill_cache_update_{prefill_length}'] = (inputs, {})
    decode_inputs = cls._get_input(
        model_config,
        1,
        export_config,
    )
    sample_inputs['decode_cache_update'] = (decode_inputs, {})
    return sample_inputs
