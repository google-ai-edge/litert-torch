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
"""Qwen4-Exp exportable modules for LiteRT-LM (CPU, GPU, and split-cache)."""

from typing import Any, cast

from litert_torch.generative.export_hf.core import attention as _
from litert_torch.generative.export_hf.core import exportable_module
from litert_torch.generative.export_hf.core import utils
from litert_torch.generative.export_hf.core.external_emb import exportable_module as external_emb_module
from litert_torch.generative.export_hf.core.split_cache import attention as _
from litert_torch.generative.export_hf.core.split_cache import exportable_module as split_cache_module
from litert_torch.generative.export_hf.model_ext.qwen4 import cache as qwen4_cache
from litert_torch.generative.export_hf.model_ext.qwen4 import modeling_qwen4_exp_static
from litert_torch.generative.export_hf.model_ext.qwen4 import patch as qwen4_patch
import torch
from torch import nn
from torch.utils import _pytree as pytree
from transformers import modeling_outputs


def create_qwen4_exp_attention_mask(
    seq_len: int,
    cache_length: int,
    input_pos: torch.Tensor,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
  """Creates fp16-safe causal attention mask `(1, 1, seq_len, cache_length)`."""
  cache_positions = torch.arange(cache_length, device=device).view(
      1, 1, 1, cache_length
  )
  q_pos = input_pos.view(1, 1, seq_len, 1).to(device=device)
  causal_bool = cache_positions <= q_pos
  if dtype == torch.bool:
    return causal_bool
  if not dtype.is_floating_point:
    dtype = torch.float32
  return torch.where(
      causal_bool,
      torch.zeros((1,), dtype=dtype, device=device),
      torch.full((1,), -1e4, dtype=dtype, device=device),
  )


class Qwen4ExpStaticModelHFWrapper(nn.Module):
  """HF-compatible wrapper bridging `Qwen4ExpStaticForCausalLM` to export_hf."""

  _can_compile_fullgraph = True
  _supports_attention_backend = True
  original_hf_model: Any

  def __init__(self, hf_model: Any):
    """Wraps a `Qwen4ExpStaticForCausalLM` or converts an HF model."""
    super().__init__()
    if isinstance(
        hf_model, modeling_qwen4_exp_static.Qwen4ExpStaticForCausalLM
    ):
      self.static_model = hf_model
      self.__dict__["original_hf_model"] = None
      cfg = hf_model.config
    elif isinstance(
        hf_model,
        modeling_qwen4_exp_static.Qwen4ExpStaticForConditionalGeneration,
    ):
      self.static_model = hf_model.get_text_model()
      self.__dict__["original_hf_model"] = hf_model
      cfg = self.static_model.config
    else:
      self.__dict__["original_hf_model"] = hf_model
      self.static_model = (
          modeling_qwen4_exp_static.Qwen4ExpStaticForCausalLM.from_hf_model(
              hf_model
          )
      )
      cfg = self.static_model.config
    self.config = modeling_qwen4_exp_static.unwrap_config(cfg)

  def get_input_embeddings(self) -> Any:
    """Returns input token embedding layer."""
    return self.static_model.get_input_embeddings()

  def set_input_embeddings(self, value: Any) -> None:
    """Replaces input token embedding layer."""
    self.static_model.set_input_embeddings(value)

  def get_output_embeddings(self) -> Any:
    """Returns output LM head layer."""
    return self.static_model.get_output_embeddings()

  def set_output_embeddings(self, new_embeddings: Any) -> None:
    """Replaces output LM head layer."""
    self.static_model.set_output_embeddings(new_embeddings)

  def set_attn_implementation(self, implementation: str) -> None:
    """Sets attention backend implementation."""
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
      input_ids: torch.Tensor | None = None,
      inputs_embeds: torch.Tensor | None = None,
      position_ids: torch.Tensor | None = None,
      past_key_values: Any = None,
      cache_position: torch.Tensor | None = None,
      attention_mask: torch.Tensor | dict[str, Any] | None = None,
      valid_mask: torch.Tensor | None = None,
      **kwargs: Any,
  ) -> modeling_outputs.CausalLMOutputWithPast:
    """Runs the static Qwen4-Exp model and wraps logits + updated cache."""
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

    if valid_mask is None and tokens.shape[1] > 1:
      if input_ids is not None:
        pad_token_id = getattr(self.config, "pad_token_id", None)
        if pad_token_id is not None and pad_token_id >= 0:
          valid_mask = (tokens != pad_token_id).to(torch.float32)
      elif positions is not None:
        seq_idx = torch.arange(
            tokens.shape[1], device=positions.device, dtype=positions.dtype
        ).unsqueeze(0)
        valid_mask = ((positions > 0) | (seq_idx == 0)).to(torch.float32)
    if valid_mask is not None and valid_mask.ndim == 1:
      valid_mask = valid_mask.unsqueeze(0)

    if (
        past_key_values is not None
        and hasattr(past_key_values, "set_cache_runtime_args")
        and getattr(past_key_values, "layers", None)
    ):
      existing_args = past_key_values.layers[0].get_cache_runtime_args()
      if not existing_args or "cache_position" not in existing_args:
        pos_1d = positions[0] if positions.ndim == 2 else positions.view(-1)
        past_key_values.set_cache_runtime_args({"cache_position": pos_1d})

    merged_kwargs = dict(kwargs)
    if attention_mask is not None:
      merged_kwargs["attention_mask"] = attention_mask
    if past_key_values is not None and getattr(past_key_values, "layers", None):
      if "k_ts_idx" not in merged_kwargs or "v_ts_idx" not in merged_kwargs:
        for cache_layer in past_key_values.layers:
          ltype = getattr(cache_layer, "layer_type", "")
          if ltype in qwen4_cache.ATTENTION_LAYER_TYPES and hasattr(
              cache_layer, "get_k_ts_idx"
          ):
            merged_kwargs.setdefault("k_ts_idx", cache_layer.get_k_ts_idx())
            merged_kwargs.setdefault("v_ts_idx", cache_layer.get_v_ts_idx())
            break

    if inputs_embeds is not None:
      embed_weight = self.static_model.get_input_embeddings().weight
      embed_dtype = (
          embed_weight.dtype
          if embed_weight.is_floating_point()
          else inputs_embeds.dtype
      )
      res = self.static_model(
          None,
          positions,
          past_key_values=past_key_values,
          valid_mask=valid_mask,
          inputs_embeds=inputs_embeds.to(embed_dtype),
          **merged_kwargs,
      )
    else:
      res = self.static_model(
          tokens,
          positions,
          past_key_values=past_key_values,
          valid_mask=valid_mask,
          **merged_kwargs,
      )
    if len(res) == 3:
      logits, past_key_values, hidden_states = res
      return modeling_outputs.CausalLMOutputWithPast(
          logits=logits,
          hidden_states=(hidden_states,),
          **utils.model_output_cache_kwargs(
              modeling_outputs.CausalLMOutputWithPast, past_key_values
          ),
      )
    logits, past_key_values = res
    return modeling_outputs.CausalLMOutputWithPast(
        logits=logits,
        **utils.model_output_cache_kwargs(
            modeling_outputs.CausalLMOutputWithPast, past_key_values
        ),
    )


def _per_layer_embedding_dim(text_cfg: Any, export_config: Any) -> int:
  """Returns the decoder `per_layer_embeddings` channel size."""
  # `ple_embed_dim` (pre-gathered n-gram embeddings from the CPU embedder) with
  # `ple_lookup_on_cpu`, or `PLE_TOKEN_LIMB_DIM` (token limbs) by default.
  if qwen4_cache.is_ple_lookup_on_cpu(export_config):
    return int(text_cfg.ple_embed_dim or text_cfg.hidden_size)
  return modeling_qwen4_exp_static.PLE_TOKEN_LIMB_DIM


# Output prefix of per-row states emitted by `verify(W)` when
# `emit_verify_step_states` is set: `kv_cache_vstep<t>_<suffix>` holds the
# state named `kv_cache_<suffix>` after rows `0..t` (`t = 0..W-2`), with the
# state's shape. The `kv_cache_` prefix gives them the GPU storage and layout of
# the states they restore, so the runtime can copy whole buffers.
VERIFY_STEP_STATE_PREFIX = "kv_cache_vstep"


def _set_step_state_sink(model: nn.Module, sink: dict[str, Any] | None) -> None:
  """Attaches (or detaches) a per-row verify state sink to rolling-state modules."""
  for module in model.modules():
    if isinstance(
        module,
        (
            modeling_qwen4_exp_static.Qwen4ExpStaticGatedDeltaNet,
            modeling_qwen4_exp_static.Qwen4ExpStaticNGramEmbedding,
            modeling_qwen4_exp_static.Qwen4ExpStaticPLELayer,
            modeling_qwen4_exp_static.Qwen4ExpStaticQSAIndexer,
        ),
    ):
      if sink is None:
        if hasattr(module, "_step_state_sink"):
          delattr(module, "_step_state_sink")
      else:
        setattr(module, "_step_state_sink", sink)


class Qwen4ExpExportableMixin:
  """Mixin configuring `Qwen4ExpStaticModelHFWrapper`, cache, and masks."""

  model: Any
  export_config: Any
  device: Any

  def __init__(
      self,
      model: nn.Module,
      export_config: Any,
      source_model_artifacts: Any = None,
  ):
    """Wraps and patches `model` before initializing the base exportable."""
    if not isinstance(model, Qwen4ExpStaticModelHFWrapper):
      model = Qwen4ExpStaticModelHFWrapper(model)
      qwen4_patch.apply_qwen4_exp_model_patches(
          model.static_model, export_config
      )
    cast(Any, super()).__init__(model, export_config, source_model_artifacts)
    cache_impl = getattr(export_config, "cache_implementation", None)
    if getattr(export_config, "split_cache", False) or cache_impl in (
        "SplitCache",
        "LiteRTLMSplitCache",
        "Qwen4ExpSplitCache",
    ):
      self.model.set_attn_implementation("lrt_split_cache_attention")
    elif cache_impl in (None, "LiteRTLMCache", "Qwen4ExpLiteRTLMCache"):
      self.model.set_attn_implementation("lrt_transposed_attention")

  def get_sample_kv_cache(
      self, model_config: Any
  ) -> tuple[dict[str, Any], dict[str, Any]]:
    """Builds Qwen4-Exp sample state cache (GDN + KV + QSA `idx_k` + PLE)."""
    export_config = self.export_config
    if getattr(export_config, "split_cache", False):
      cache_cls = qwen4_cache.Qwen4ExpSplitCache
    else:
      cache_cls = qwen4_cache.Qwen4ExpLiteRTLMCache

    kv_cache = cache_cls.create_from_config(
        model_config,
        export_config,
        batch_size=export_config.batch_size,
        cache_length=export_config.cache_length,
    )
    kv_cache = kv_cache.to(self.device)
    inputs = {"kv_cache": kv_cache}
    if export_config.cache_length_dim is None:
      flat_tensors, _ = pytree.tree_flatten(kv_cache)
      return inputs, {"kv_cache": [None] * len(flat_tensors)}

    flat_shapes: list[dict[int, Any] | None] = []
    for layer in kv_cache.layers:
      ltype = getattr(layer, "layer_type", "full_attention")
      if ltype == "conv":
        flat_shapes.append(None)
      elif ltype == "linear_attention":
        flat_shapes.append(None)
        flat_shapes.append(None)
      else:
        k_ts = int(getattr(layer, "k_ts_idx", 2))
        v_ts = int(getattr(layer, "v_ts_idx", 3))
        flat_shapes.append({k_ts: export_config.cache_length_dim})
        flat_shapes.append({v_ts: export_config.cache_length_dim})
        if getattr(layer, "indexer_keys", None) is not None:
          flat_shapes.append({1: export_config.cache_length_dim})
        if (
            getattr(layer, "indexer_ring_k", None) is not None
            and getattr(layer, "indexer_block_k", None) is not None
        ):
          flat_shapes.append(None)
          flat_shapes.append(None)
      if getattr(layer, "ple_ngram_states", None) is not None:
        flat_shapes.append(None)
      ple_c = getattr(layer, "ple_conv_states", None)
      if isinstance(ple_c, (list, tuple)):
        flat_shapes.extend([None] * len(ple_c))
      elif ple_c is not None:
        flat_shapes.append(None)
    return inputs, {"kv_cache": flat_shapes}

  def adapt_inputs(
      self,
      tokens: torch.Tensor | None,
      embeddings: torch.Tensor | None,
      input_pos: torch.Tensor,
      kv_cache: Any,
      mask: torch.Tensor,
      local_mask: torch.Tensor | None = None,
      use_bool_mask: bool = False,
      per_layer_embeddings: torch.Tensor | None = None,
      **kwargs: Any,
  ) -> dict[str, Any]:
    """Keeps `inputs_embeds` and `per_layer_embeddings` in model tracing dtype."""
    ret = cast(Any, super()).adapt_inputs(
        tokens,
        embeddings,
        input_pos,
        kv_cache,
        mask,
        local_mask=local_mask,
        use_bool_mask=use_bool_mask,
        **kwargs,
    )
    embed_dtype = torch.float32
    if hasattr(self.export_config, "get_torch_dtype"):
      embed_dtype = self.export_config.get_torch_dtype()
    if embeddings is not None:
      ret["inputs_embeds"] = embeddings.to(embed_dtype)
    if per_layer_embeddings is not None:
      if (
          per_layer_embeddings.shape[-1]
          == modeling_qwen4_exp_static.PLE_TOKEN_LIMB_DIM
      ):
        ret["per_layer_embeddings"] = per_layer_embeddings.to(torch.float32)
      else:
        ret["per_layer_embeddings"] = per_layer_embeddings.to(embed_dtype)
    return ret

  def _update_sample_masks(self, sample_dict: dict[str, Any]) -> dict[str, Any]:
    """Replaces `-inf` / `-1e38` masks with fp16-safe `-1e4` causal masks."""
    for sample_val in sample_dict.values():
      samples = sample_val if isinstance(sample_val, list) else [sample_val]
      for entry in samples:
        sample = entry[0] if isinstance(entry, tuple) else entry
        if not isinstance(sample, dict):
          continue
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
          mask_val = sample["mask"]
          if isinstance(mask_val, torch.Tensor):
            cache_len = mask_val.shape[-1]
            sample["mask"] = create_qwen4_exp_attention_mask(
                seq_len, cache_len, sample["input_pos"], mask_val.dtype, device
            )
    return sample_dict

  def _fix_verify_sample_inputs(
      self, sample_dict: dict[str, Any]
  ) -> dict[str, Any]:
    """Aligns `verify` sample inputs with `decode` mask dtype and `param_tensor`."""
    for verify_key in [k for k in sample_dict if k.startswith("verify")]:
      verify_inputs, _ = sample_dict[verify_key]
      decode_inputs, _ = sample_dict["decode"]
      extra_kwargs = getattr(self.export_config, "extra_kwargs", None) or {}
      use_bool_mask = bool(extra_kwargs.get("use_bool_mask", False))
      verify_mask = verify_inputs.get("mask")
      if (
          not use_bool_mask
          and isinstance(verify_mask, torch.Tensor)
          and verify_mask.dtype == torch.bool
      ):
        verify_inputs["mask"] = verify_mask.to(torch.float32)
      if (
          "param_tensor" in decode_inputs
          and "param_tensor" not in verify_inputs
      ):
        verify_inputs["param_tensor"] = decode_inputs["param_tensor"].clone()
    return self._update_sample_masks(sample_dict)

  def _forward_generate(
      self,
      tokens: torch.Tensor | None,
      embeddings: torch.Tensor | None,
      input_pos: torch.Tensor,
      kv_cache: Any,
      mask: torch.Tensor,
      local_mask: torch.Tensor | None = None,
      **kwargs: Any,
  ) -> dict[str, Any]:
    """Runs single- or multi-token (`verify`) forward returning logits + cache."""
    self_any = cast(Any, self)
    kwargs.update(self_any.composite_flags())
    extra_kwargs = getattr(self.export_config, "extra_kwargs", None) or {}
    inputs = self.adapt_inputs(
        tokens,
        embeddings,
        input_pos,
        kv_cache,
        mask,
        local_mask=local_mask,
        use_bool_mask=bool(extra_kwargs.get("use_bool_mask", False)),
        **kwargs,
    )
    inputs |= self_any.attention_kwargs()
    emit_activations = bool(
        getattr(self, "export_verifier", False)
        and extra_kwargs.get("export_mtp_drafter", False)
    )
    mtp_hidden_out: list[torch.Tensor] | None = (
        [] if extra_kwargs.get("emit_mtp_hidden", False) else None
    )
    if mtp_hidden_out is not None:
      inputs["mtp_hidden_out"] = mtp_hidden_out
    seq_source = tokens if tokens is not None else embeddings
    assert seq_source is not None
    seq_len = int(seq_source.shape[1])
    step_sink: dict[str, Any] | None = None
    if extra_kwargs.get("emit_verify_step_states", False) and seq_len > 1:
      step_sink = {}
      _set_step_state_sink(self.model, step_sink)
    try:
      output = self.model(**inputs, output_hidden_states=emit_activations)
    finally:
      if step_sink is not None:
        _set_step_state_sink(self.model, None)
    result: dict[str, Any] = {
        "kv_cache": output.past_key_values,
        "logits": output.logits.to(torch.float32),
    }
    if emit_activations:
      assert output.hidden_states is not None
      result["activations"] = output.hidden_states[-1].to(torch.float32)
    if mtp_hidden_out:
      result["mtp_hidden"] = mtp_hidden_out[0].to(torch.float32)
    if step_sink is not None:
      if not step_sink:
        raise ValueError("emit_verify_step_states produced no step states.")
      # One output per row and state with the exact state shape, so the
      # runtime can copy a whole buffer regardless of the GPU memory layout.
      num_steps = seq_len - 1
      for name in sorted(step_sink):
        value = step_sink[name]
        if isinstance(value, (list, tuple)):
          # Per-row list states (GDN recurrent blocks and QSA indexer rings).
          assert len(value) == num_steps
          for t in range(num_steps):
            result[f"{VERIFY_STEP_STATE_PREFIX}{t}_{name}"] = value[t]
          continue
        rows = int(value.shape[1]) // num_steps
        for t in range(num_steps):
          result[f"{VERIFY_STEP_STATE_PREFIX}{t}_{name}"] = value[
              :, t * rows : (t + 1) * rows
          ]
    return result

  def _forward_prefill_with_side_outputs(
      self,
      tokens: torch.Tensor | None,
      embeddings: torch.Tensor | None,
      input_pos: torch.Tensor,
      kv_cache: Any,
      mask: torch.Tensor,
      local_mask: torch.Tensor | None = None,
      per_layer_embeddings: torch.Tensor | None = None,
      **kwargs: Any,
  ) -> dict[str, Any]:
    """Mirrors base prefill forward, plus optional speculative side outputs."""
    self_any = cast(Any, self)
    extra_kwargs = getattr(self.export_config, "extra_kwargs", None) or {}
    kwargs.update(self_any.composite_flags())
    inputs = self.adapt_inputs(
        tokens,
        embeddings,
        input_pos,
        kv_cache,
        mask,
        local_mask=local_mask,
        use_bool_mask=bool(extra_kwargs.get("use_bool_mask", False)),
        per_layer_embeddings=per_layer_embeddings,
        **kwargs,
    )
    inputs |= self_any.attention_kwargs()
    emit_logits = bool(self.export_config.prefill_logits)
    if emit_logits:
      inputs["logits_to_keep"] = 1
    inputs["prefill_logits"] = emit_logits
    mtp_hidden_out: list[torch.Tensor] | None = (
        [] if extra_kwargs.get("emit_mtp_hidden", False) else None
    )
    if mtp_hidden_out is not None:
      inputs["mtp_hidden_out"] = mtp_hidden_out
    output = self.model(**inputs)
    outputs: dict[str, Any] = {"kv_cache": output.past_key_values}
    if emit_logits:
      outputs["logits"] = output.logits.to(torch.float32)
    if mtp_hidden_out:
      outputs["mtp_hidden"] = mtp_hidden_out[0].to(torch.float32)
    return outputs


class LiteRTExportableModuleForQwen4ExpPrefill(
    Qwen4ExpExportableMixin,
    exportable_module.LiteRTExportableModuleForDecoderOnlyLMPrefill,
):
  """Bundled-embedder prefill exportable module for Qwen4-Exp."""

  def forward(  # pyrefly: ignore[bad-override]
      self,
      tokens: torch.Tensor,
      input_pos: torch.Tensor,
      kv_cache: Any,
      mask: torch.Tensor,
      local_mask: torch.Tensor | None = None,
      **kwargs: Any,
  ) -> dict[str, Any]:
    """See base class."""
    extra_kwargs = getattr(self.export_config, "extra_kwargs", None) or {}
    if not extra_kwargs.get("emit_mtp_hidden", False):
      return super().forward(
          tokens,
          input_pos,
          kv_cache,
          mask,
          local_mask=local_mask,
          **kwargs,
      )
    return self._forward_prefill_with_side_outputs(
        tokens,
        None,
        input_pos,
        kv_cache,
        mask,
        local_mask=local_mask,
        **kwargs,
    )

  def get_sample_inputs(
      self, model_config: Any, **kwargs: Any
  ) -> dict[str, Any]:
    """See base class."""
    return self._update_sample_masks(
        super().get_sample_inputs(model_config, **kwargs)
    )


class LiteRTExportableModuleForQwen4ExpGenerate(
    Qwen4ExpExportableMixin,
    exportable_module.LiteRTExportableModuleForDecoderOnlyLMGenerate,
):
  """Bundled-embedder decode & verify exportable module for Qwen4-Exp."""

  def forward(  # pyrefly: ignore[bad-override]
      self,
      tokens: torch.Tensor,
      input_pos: torch.Tensor,
      kv_cache: Any,
      mask: torch.Tensor,
      local_mask: torch.Tensor | None = None,
      **kwargs: Any,
  ) -> dict[str, Any]:
    """See base class."""
    return self._forward_generate(
        tokens,
        None,
        input_pos,
        kv_cache,
        mask,
        local_mask=local_mask,
        **kwargs,
    )

  def get_sample_inputs(
      self, model_config: Any, **kwargs: Any
  ) -> dict[str, Any]:
    """See base class."""
    return self._fix_verify_sample_inputs(
        super().get_sample_inputs(model_config, **kwargs)
    )


class LiteRTExportableModuleForQwen4ExpPrefillExternalEmbedder(
    Qwen4ExpExportableMixin,
    external_emb_module.LiteRTExportableModuleForDecoderOnlyLMPrefillExternalEmbedder,
):
  """External-embedder prefill exportable module for Qwen4-Exp."""

  def forward(  # pyrefly: ignore[bad-override]
      self,
      embeddings: torch.Tensor,
      input_pos: torch.Tensor,
      kv_cache: Any,
      mask: torch.Tensor,
      local_mask: torch.Tensor | None = None,
      per_layer_embeddings: torch.Tensor | None = None,
      **kwargs: Any,
  ) -> dict[str, Any]:
    """See base class."""
    extra_kwargs = getattr(self.export_config, "extra_kwargs", None) or {}
    if not extra_kwargs.get("emit_mtp_hidden", False):
      return super().forward(
          embeddings,
          input_pos,
          kv_cache,
          mask,
          local_mask=local_mask,
          per_layer_embeddings=per_layer_embeddings,
          **kwargs,
      )
    return self._forward_prefill_with_side_outputs(
        None,
        embeddings,
        input_pos,
        kv_cache,
        mask,
        local_mask=local_mask,
        per_layer_embeddings=per_layer_embeddings,
        **kwargs,
    )

  def _get_input(
      self,
      batch_size: int,
      prefill_length: int,
      prefill_length_dim: Any,
      model_config: Any,
  ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    embeddings, embeddings_dynamic_shape = super()._get_input(
        batch_size, prefill_length, prefill_length_dim, model_config
    )
    text_cfg = modeling_qwen4_exp_static.unwrap_config(model_config)
    ple_layer_ids = getattr(text_cfg, "ple_layer_ids", None) or []
    if ple_layer_ids:
      ple_token_dim = _per_layer_embedding_dim(text_cfg, self.export_config)
      embeddings["per_layer_embeddings"] = torch.zeros(
          (batch_size, prefill_length, len(ple_layer_ids), ple_token_dim),
          dtype=torch.float32,
          device=self.device,
      )
      if prefill_length_dim:
        embeddings_dynamic_shape["per_layer_embeddings"] = {
            1: prefill_length_dim
        }
    return embeddings, embeddings_dynamic_shape

  def get_sample_inputs(
      self, model_config: Any, **kwargs: Any
  ) -> dict[str, Any]:
    """See base class."""
    return self._update_sample_masks(
        super().get_sample_inputs(model_config, **kwargs)
    )


class LiteRTExportableModuleForQwen4ExpGenerateExternalEmbedder(
    Qwen4ExpExportableMixin,
    external_emb_module.LiteRTExportableModuleForDecoderOnlyLMGenerateExternalEmbedder,
):
  """External-embedder decode & verify exportable module for Qwen4-Exp."""

  def forward(  # pyrefly: ignore[bad-override]
      self,
      embeddings: torch.Tensor,
      input_pos: torch.Tensor,
      kv_cache: Any,
      mask: torch.Tensor,
      local_mask: torch.Tensor | None = None,
      per_layer_embeddings: torch.Tensor | None = None,
      **kwargs: Any,
  ) -> dict[str, Any]:
    """See base class."""
    return self._forward_generate(
        None,
        embeddings,
        input_pos,
        kv_cache,
        mask,
        local_mask=local_mask,
        per_layer_embeddings=per_layer_embeddings,
        **kwargs,
    )

  def _get_input(
      self,
      batch_size: int,
      decode_length: int,
      decode_length_dim: Any,
      model_config: Any,
  ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    embeddings, embeddings_dynamic_shape = super()._get_input(
        batch_size, decode_length, decode_length_dim, model_config
    )
    text_cfg = modeling_qwen4_exp_static.unwrap_config(model_config)
    ple_layer_ids = getattr(text_cfg, "ple_layer_ids", None) or []
    if ple_layer_ids:
      ple_token_dim = _per_layer_embedding_dim(text_cfg, self.export_config)
      embeddings["per_layer_embeddings"] = torch.zeros(
          (batch_size, decode_length, len(ple_layer_ids), ple_token_dim),
          dtype=torch.float32,
          device=self.device,
      )
      if decode_length_dim:
        embeddings_dynamic_shape["per_layer_embeddings"] = None
    return embeddings, embeddings_dynamic_shape

  def get_sample_inputs(
      self, model_config: Any, **kwargs: Any
  ) -> dict[str, Any]:
    """See base class."""
    return self._fix_verify_sample_inputs(
        super().get_sample_inputs(model_config, **kwargs)
    )


class LiteRTExportableModuleForQwen4ExpPerLayerEmbedder(nn.Module):
  """1-input per-layer PLE encoder (`per_layer_embedder.tflite`).

  Supports two modes determined by the `token_ids` input width:
    - Default (`ple_lookup_on_cpu=False`, `token_ids: int32[B, 1]`): encodes
      `token_ids` into 3 signed base-2048 limb deltas relative to `eos_token_id`
      (plus 1 pad lane) of shape `[B, 1, num_ple_layers, 4]` (`float32`),
      matching unmodified LiteRT-LM `EmbeddingLookupText`. The main
      `model.tflite` tracks the rolling `(ngram_size - 1)` token history
      in-place via `odml.short_conv_step` (`kv_cache_ple_ng_*`) and performs the
      exact `int32` limb n-gram hash and embedding lookup.
    - CPU lookup (`ple_lookup_on_cpu=True`, `token_ids: int32[B, ngram_size]`):
      takes the sliding token window `[t - (N - 1), ..., t]` from the runtime
      and performs the n-gram hash and `ngram_embedding` gather on CPU,
      returning `[B, 1, num_ple_layers, ple_embed_dim]` (`float32`).
  """

  def __init__(self, model: nn.Module):
    super().__init__()
    self.model = model

  @property
  def device(self) -> torch.device:
    """Device of the wrapped model's parameters (`meta` for V2 export)."""
    for t in self.model.parameters():
      if t.device.type == "meta":
        return t.device
      return t.device
    return torch.empty(0).device

  def _get_text_backbone(self) -> Any:
    text_model = (
        self.model.get_text_model()
        if hasattr(self.model, "get_text_model")
        else self.model
    )
    return getattr(text_model, "model", text_model)

  def forward(
      self,
      token_ids: torch.Tensor,
  ) -> dict[str, torch.Tensor]:
    """Computes per-layer PLE inputs for the current token.

    Args:
      token_ids: `int32[B, 1]` current token (limb mode), or `int32[B, N]` token
        window `[t - (N - 1), ..., t]` (oldest first; negative ids reset the
        n-gram context like EOS) with `ple_lookup_on_cpu`, `N = ngram_size`.

    Returns:
      `{"embeddings": float32[B, 1, num_ple_layers, D]}` where `D` is 4 (token
      limb deltas) or `ple_embed_dim` (gathered n-gram embeddings).
    """
    backbone = self._get_text_backbone()
    per_layer_outputs: list[torch.Tensor] = []
    for layer in backbone.layers:
      ple = getattr(layer, "ple", None)
      if ple is None:
        continue
      if token_ids.shape[-1] > 1:
        emb = ple.ple_embedding.lookup_with_prefix(
            token_ids[:, -1:], token_ids[:, :-1]
        )
        per_layer_outputs.append(emb.to(torch.float32))
      else:
        limbs = ple.ple_embedding.encode_tokens(token_ids)
        per_layer_outputs.append(limbs.to(torch.float32))
    stacked = torch.stack(per_layer_outputs, dim=2)
    return {"embeddings": stacked}

  def get_sample_inputs(
      self,
      model_config: Any,
      export_config: Any,
      **kwargs: Any,
  ) -> dict[str, Any]:
    """Returns `token_ids: int32[B, 1]` (or `[B, ngram_size]`) sample input."""
    del kwargs
    batch_size = int(getattr(export_config, "batch_size", 1))
    window = 1
    if qwen4_cache.is_ple_lookup_on_cpu(export_config):
      text_cfg = modeling_qwen4_exp_static.unwrap_config(model_config)
      window = int(getattr(text_cfg, "ngram_size", 3) or 3)
    device = self.device
    inputs = {
        "token_ids": torch.ones(
            (batch_size, window), dtype=torch.int32, device=device
        ),
    }
    return {"per_layer_embedder": (inputs, {})}


class _Qwen4ExpSplitCacheMixin(Qwen4ExpExportableMixin):
  """Hybrid GDN + QSA split-cache output post-processing mixin."""

  def post_process_kv_cache(self, output_cache: Any) -> dict[str, Any]:
    """Extracts updated attention KV slices, GDN states, and QSA slices."""
    k_slices: list[torch.Tensor] = []
    v_slices: list[torch.Tensor] = []
    idx_slices: list[torch.Tensor] = []
    gdn_states: dict[str, torch.Tensor] = {}
    for i, layer in enumerate(output_cache.layers):
      ltype = getattr(layer, "layer_type", "full_attention")
      if ltype == "conv":
        gdn_states[f"c_{i}"] = layer.conv_states
      elif ltype == "linear_attention":
        gdn_states[f"c_{i}"] = layer.conv_states
        gdn_states[f"r_{i}"] = layer.recurrent_states
      else:
        assert layer.keys[1] is not None and layer.values[1] is not None
        k_slices.append(layer.keys[1])
        v_slices.append(layer.values[1])
        if getattr(layer, "indexer_slice", None) is not None:
          idx_slices.append(layer.indexer_slice)
    result: dict[str, Any] = {
        "kv_slice_k": k_slices,
        "kv_slice_v": v_slices,
    }
    if idx_slices:
      result["kv_slice_idx_k"] = idx_slices
    if gdn_states:
      result["linear_states"] = gdn_states
    return result


class LiteRTSplitCacheExportableModuleForQwen4ExpPrefill(
    _Qwen4ExpSplitCacheMixin,
    split_cache_module.LiteRTSplitCacheExportableModuleForDecoderOnlyLMPrefill,
):
  """Split-cache prefill exportable module for Qwen4-Exp."""


class LiteRTSplitCacheExportableModuleForQwen4ExpGenerate(
    _Qwen4ExpSplitCacheMixin,
    split_cache_module.LiteRTSplitCacheExportableModuleForDecoderOnlyLMGenerate,
):
  """Split-cache decode exportable module for Qwen4-Exp."""
