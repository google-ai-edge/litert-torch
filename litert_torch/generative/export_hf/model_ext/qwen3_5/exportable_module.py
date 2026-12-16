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

"""Qwen 3.5 exportable modules for LiteRT-LM using Full Model Reauthoring."""

from typing import Any, Dict, Optional
from litert_torch.generative.export_hf.core import attention as _
from litert_torch.generative.export_hf.core import exportable_module
from litert_torch.generative.export_hf.core import utils
from litert_torch.generative.export_hf.core.external_emb import exportable_module as external_emb_module
from litert_torch.generative.export_hf.core.external_rope.preprocess_model import RotaryPositionEmbeddingInjector
from litert_torch.generative.export_hf.core.split_cache import attention as _
from litert_torch.generative.export_hf.core.split_cache import exportable_module as split_cache_module
from litert_torch.generative.export_hf.model_ext.qwen3_5 import patch as qwen3_5_patch
from litert_torch.generative.export_hf.model_ext.qwen3_5.modeling_qwen3_5_static import Qwen3_5StaticForCausalLM
from litert_torch.generative.export_hf.model_ext.qwen3_5.modeling_qwen3_5_static import Qwen3_5StaticRotaryEmbedding
import torch
import torch.nn as nn
from transformers.modeling_outputs import CausalLMOutputWithPast


def create_qwen3_5_attention_mask(
    seq_len: int,
    cache_length: int,
    input_pos: torch.Tensor,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Creates an attention mask of shape (1, 1, seq_len, cache_length) where valid positions are 0.0 (or True) and future/padding positions are -1e38 (or False)."""
    cache_positions = torch.arange(cache_length, device=device).view(1, 1, 1, cache_length)
    q_pos = input_pos.view(1, 1, seq_len, 1).to(device=device)
    causal_bool = cache_positions <= q_pos
    if dtype == torch.bool:
        return causal_bool
    if not dtype.is_floating_point:
        dtype = torch.float32
    return torch.where(
        causal_bool,
        torch.zeros((1,), dtype=dtype, device=device),
        torch.full((1,), -1e38, dtype=dtype, device=device),
    )


def valid_mask_from_split_mask(
    embeddings: torch.Tensor, mask: Dict[str, torch.Tensor]
) -> torch.Tensor:
  """Returns a float [1, T] valid mask from the split mask.

  The mask is read from the diagonal of the split mask's right [T, T] block:
  a padded token masks its own column, a real token attends to itself.
  """
  seq_len = embeddings.shape[1]
  right = mask["global"][0, 0, :, -seq_len:]
  # Stride T+1 on the flattened block picks the diagonal; avoids eye's
  # int64/ui8 Equal.
  diag = right.reshape(-1)[:: seq_len + 1]
  # The diagonal is 0 for real tokens and a large negative value (-100, -1e9,
  # -inf, or the lowest int8/int16 level) for padding. Compare it instead of
  # computing `1 + diag`: when the mask is quantized to integers, its
  # quantization step is far larger than 1, so the sum would round to the
  # padding value and mark every token as padding.
  return (diag >= -1.0).to(torch.float32).unsqueeze(0)


class Qwen3_5StaticModelHFWrapper(nn.Module):
  """HF-compatible wrapper around Qwen3_5StaticForCausalLM that bridges dynamic cache objects to static state tensors while preserving Hugging Face model metadata."""
  _can_compile_fullgraph = True
  _supports_attention_backend = True

  def __init__(self, hf_model: Any):
    super().__init__()
    if isinstance(hf_model, Qwen3_5StaticForCausalLM):
      self.static_model = hf_model
      self.__dict__["original_hf_model"] = None
      cfg = hf_model.config
    else:
      # Store outside `self._modules` so `named_parameters()` and
      # `named_buffers()` only expose `static_model` tensors.
      self.__dict__["original_hf_model"] = hf_model
      self.static_model = Qwen3_5StaticForCausalLM.from_hf_model(hf_model)
      cfg = self.static_model.config
    self.config = getattr(cfg, "text_config", cfg)
    if isinstance(self.config, dict) or self.config is None:
      self.config = cfg

  def get_input_embeddings(self) -> Any:
    return self.static_model.get_input_embeddings()

  def set_input_embeddings(self, value: Any) -> None:
    self.static_model.set_input_embeddings(value)

  def get_output_embeddings(self) -> Any:
    return self.static_model.get_output_embeddings()

  def set_output_embeddings(self, new_embeddings: Any) -> None:
    self.static_model.set_output_embeddings(new_embeddings)

  def set_attn_implementation(self, implementation: str) -> None:
    self.static_model.set_attn_implementation(implementation)

  def __getattr__(self, name: str) -> Any:
    try:
      return super().__getattr__(name)
    except AttributeError:
      if (
          "original_hf_model" in self.__dict__
          and self.original_hf_model is not None
          and hasattr(self.original_hf_model, name)
      ):
        return getattr(self.original_hf_model, name)
      if "static_model" in self.__dict__ and hasattr(self.static_model, name):
        return getattr(self.static_model, name)
      raise

  def forward(
      self,
      input_ids: Optional[torch.Tensor] = None,
      inputs_embeds: Optional[torch.Tensor] = None,
      position_ids: Optional[torch.Tensor] = None,
      past_key_values: Optional[Any] = None,
      cache_position: Optional[torch.Tensor] = None,
      attention_mask: Optional[torch.Tensor] = None,
      valid_mask: Optional[torch.Tensor] = None,
      **kwargs: Any,
  ) -> CausalLMOutputWithPast:
    tokens = input_ids if input_ids is not None else inputs_embeds
    if tokens is None:
      raise ValueError("Either input_ids or inputs_embeds must be provided.")
    if tokens.ndim == 1:
      tokens = tokens.unsqueeze(0)
    if tokens.dtype in (torch.int64, torch.int32):
      tokens = tokens.to(torch.int32)

    positions = position_ids if position_ids is not None else cache_position
    if positions is None:
      positions = torch.arange(
          tokens.shape[1], device=tokens.device, dtype=torch.int32
      ).unsqueeze(0)
    positions = positions.to(torch.int32)
    if positions.ndim == 3:
      positions = positions[0]
    if positions.ndim == 1:
      positions = positions.unsqueeze(0)

    if valid_mask is None and tokens.shape[1] > 1 and input_ids is not None:
      pad_token_id = getattr(self.config, "pad_token_id", None)
      if pad_token_id is not None and pad_token_id >= 0:
        valid_mask = (tokens != pad_token_id).to(torch.float32)
    if valid_mask is not None and valid_mask.ndim == 1:
      valid_mask = valid_mask.unsqueeze(0)

    merged_kwargs = dict(kwargs)
    if attention_mask is not None:
      merged_kwargs["attention_mask"] = attention_mask

    if inputs_embeds is not None:
      logits, past_key_values = self.static_model(
          None,
          positions,
          past_key_values=past_key_values,
          valid_mask=valid_mask,
          inputs_embeds=inputs_embeds,
          **merged_kwargs,
      )
    else:
      logits, past_key_values = self.static_model(
          tokens,
          positions,
          past_key_values=past_key_values,
          valid_mask=valid_mask,
          **merged_kwargs,
      )
    return CausalLMOutputWithPast(
        logits=logits,
        **utils.model_output_cache_kwargs(
            CausalLMOutputWithPast, past_key_values
        ),
    )


class Qwen3_5ExportableMixin:
  """Mixin that wraps the source HF model with Qwen3_5StaticModelHFWrapper and sets up the attention implementation."""
  model: Any

  def __init__(
      self,
      model: torch.nn.Module,
      export_config: Any,
      source_model_artifacts: Any = None,
  ):
    if not isinstance(model, Qwen3_5StaticModelHFWrapper):
      model_id = id(model)
      cached_wrapper = qwen3_5_patch.CACHED_STATIC_WRAPPERS.get(model_id)
      if cached_wrapper is not None:
        model = cached_wrapper
      else:
        wrapper = Qwen3_5StaticModelHFWrapper(model)
        qwen3_5_patch.apply_qwen3_5_model_patches(
            wrapper.static_model, export_config
        )
        if model_id in qwen3_5_patch.CACHED_STATIC_WRAPPERS:
          qwen3_5_patch.CACHED_STATIC_WRAPPERS[model_id] = wrapper
        model = wrapper
    super().__init__(model, export_config, source_model_artifacts)  # pyrefly: ignore[bad-argument-count]
    if (
        getattr(export_config, "split_cache", False)
        or getattr(export_config, "cache_implementation", None) == "SplitCache"
    ):
      self.model.set_attn_implementation("lrt_split_cache_attention")
    elif (
        getattr(export_config, "cache_implementation", None) == "LiteRTLMCache"
    ):
      self.model.set_attn_implementation("lrt_transposed_attention")

  def _update_sample_masks(self, sample_dict: Dict[str, Any]) -> Dict[str, Any]:
    for sample_list in sample_dict.values():
      for sample in sample_list:
        if "mask" in sample and "input_pos" in sample:
          if "tokens" in sample:
            seq_len = sample["tokens"].shape[1]
            device = sample["tokens"].device
          elif "embeddings" in sample:
            seq_len = sample["embeddings"].shape[1]
            device = sample["embeddings"].device
          else:
            seq_len = sample["input_pos"].shape[0]
            device = sample["input_pos"].device
          cache_len = sample["mask"].shape[-1]
          mask_dtype = (
              sample["mask"].dtype
              if hasattr(sample["mask"], "dtype")
              else torch.float32
          )
          sample["mask"] = create_qwen3_5_attention_mask(
              seq_len, cache_len, sample["input_pos"], mask_dtype, device
          )
    return sample_dict


class LiteRTExportableModuleForQwen3_5Prefill(Qwen3_5ExportableMixin, exportable_module.LiteRTExportableModuleForDecoderOnlyLMPrefill):
    def get_sample_inputs(self, model_config: Any, **kwargs: Any) -> Dict[str, Any]:
        return self._update_sample_masks(super().get_sample_inputs(model_config, **kwargs))


class LiteRTExportableModuleForQwen3_5Generate(Qwen3_5ExportableMixin, exportable_module.LiteRTExportableModuleForDecoderOnlyLMGenerate):

  def get_sample_inputs(
      self, model_config: Any, **kwargs: Any
  ) -> Dict[str, Any]:
    return self._update_sample_masks(
        super().get_sample_inputs(model_config, **kwargs)
    )


class LiteRTExportableModuleForQwen3_5PrefillExternalEmbedder(
    Qwen3_5ExportableMixin,
    external_emb_module.LiteRTExportableModuleForDecoderOnlyLMPrefillExternalEmbedder,
):

  def get_sample_inputs(
      self, model_config: Any, **kwargs: Any
  ) -> Dict[str, Any]:
    return self._update_sample_masks(
        super().get_sample_inputs(model_config, **kwargs)
    )


class LiteRTExportableModuleForQwen3_5GenerateExternalEmbedder(
    Qwen3_5ExportableMixin,
    external_emb_module.LiteRTExportableModuleForDecoderOnlyLMGenerateExternalEmbedder,
):

  def get_sample_inputs(
      self, model_config: Any, **kwargs: Any
  ) -> Dict[str, Any]:
    return self._update_sample_masks(
        super().get_sample_inputs(model_config, **kwargs)
    )


class Qwen3_5SplitCacheMixin:
  """Feeds external partial-RoPE pos_emb and valid_mask to the static model."""

  def __init__(self, *args: Any, **kwargs: Any):
    super().__init__(*args, **kwargs)
    # Base class only injects the HF model; the static copy keeps its own RoPE.
    lm = self.model.static_model.model
    self._rotary_dim = (
        2 * Qwen3_5StaticRotaryEmbedding(lm.config).inv_freq.shape[-1]
    )
    if not isinstance(lm.rotary_emb, RotaryPositionEmbeddingInjector):
      lm.rotary_emb = RotaryPositionEmbeddingInjector(lm.config)

  def _get_input(self, batch_size, input_length, cache_length):
    inputs = super()._get_input(batch_size, input_length, cache_length)
    # cos/sin width is rotary_dim (head_dim * partial_rotary_factor), not
    # head_dim.
    for key in ("cos", "sin"):
      old = inputs["pos_emb"][key]
      inputs["pos_emb"][key] = torch.ones(
          (*old.shape[:-1], self._rotary_dim),
          dtype=old.dtype,
          device=old.device,
      )
    return inputs

  def adapt_inputs(self, embeddings, pos_emb, mask, kv_cache):
    ret = super().adapt_inputs(embeddings, pos_emb, mask, kv_cache)
    dtype = ret["inputs_embeds"].dtype
    self.model.static_model.model.rotary_emb.data = (
        pos_emb["cos"].permute(0, 2, 1, 3).squeeze(0).to(dtype),
        pos_emb["sin"].permute(0, 2, 1, 3).squeeze(0).to(dtype),
    )
    # A decode step has no padding. Like the non-split decode graph, it gets no
    # valid mask, so its linear-attention layers do not depend on the mask.
    if embeddings.shape[1] > 1:
      ret["valid_mask"] = valid_mask_from_split_mask(embeddings, mask)
    return ret


class LiteRTSplitCacheExportableModuleForQwen3_5Prefill(
    Qwen3_5SplitCacheMixin,
    Qwen3_5ExportableMixin,
    split_cache_module.LiteRTSplitCacheExportableModuleForDecoderOnlyLMPrefill,
):

  def get_sample_inputs(
      self, model_config: Any, **kwargs: Any
  ) -> Dict[str, Any]:
    return self._update_sample_masks(
        super().get_sample_inputs(model_config, **kwargs)
    )


class LiteRTSplitCacheExportableModuleForQwen3_5Generate(
    Qwen3_5SplitCacheMixin,
    Qwen3_5ExportableMixin,
    split_cache_module.LiteRTSplitCacheExportableModuleForDecoderOnlyLMGenerate,
):

  def get_sample_inputs(
      self, model_config: Any, **kwargs: Any
  ) -> Dict[str, Any]:
    return self._update_sample_masks(
        super().get_sample_inputs(model_config, **kwargs)
    )
