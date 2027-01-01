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
"""Exportable module for the Gemma 4 MTP drafter (`gemma4_assistant`).

A Gemma 4 assistant is a small decoder that drafts tokens for speculative
decoding. It has no key/value projections of its own: every layer attends over
the KV cache of the target model's last non-shared layer of the same attention
type. One `draft` step maps the target model's last activation, concatenated
with the embedding of the last token, to the logits of the next token and to
the activation that feeds the following `draft` step.
"""

import json
import os
from typing import Any

from litert_torch.generative.export_hf.core import cache as cache_lib
from litert_torch.generative.export_hf.core import exportable_module as base_exportable_module
from litert_torch.generative.export_hf.core import utils
from litert_torch.generative.export_hf.core import weights_loader
from litert_torch.generative.export_hf.model_ext.gemma4 import patch as gemma4_patch
import torch

# Name of the exported submodel; `Gemma4Extension` maps it to the
# `TF_LITE_MTP_DRAFTER` section.
SUBMODEL_NAME = "mtp_drafter"
# Signature key of the drafter. LiteRT-LM runs the first signature of the
# drafter model whatever its key.
SIGNATURE_NAME = "draft"

_ASSISTANT_MODEL_TYPE = "gemma4_assistant"
_ATTN_IMPLEMENTATION = "lrt_transposed_attention"
_SLIDING = "sliding_attention"
_FULL = "full_attention"


def is_placeholder_assistant(assistant_model: str | None) -> bool:
  """Returns whether `assistant_model` only asks for the `verify` signature.

  Exports that bring their own drafter, and tests of the `verify` signature,
  set `assistant_model` to a placeholder such as `"dummy"`. Any other value
  must name a `gemma4_assistant` checkpoint.

  Args:
    assistant_model: The `assistant_model` export option.
  """
  if not assistant_model:
    return True
  return str(assistant_model).strip().lower().startswith("dummy")


def should_export_drafter(export_config: Any) -> bool:
  """Returns whether `export_config` asks for a Gemma 4 drafter submodel."""
  if export_config is None:
    return False
  return not is_placeholder_assistant(
      getattr(export_config, "assistant_model", None)
  )


def _text_config(config: Any) -> Any:
  if hasattr(config, "get_text_config"):
    return config.get_text_config()
  return getattr(config, "text_config", config)


def donor_layers(
    main_text_config: Any, layer_types: list[str]
) -> dict[str, int]:
  """Maps each attention type to the target model layer whose cache it reads.

  The donor is the last layer of that type among the target model's layers
  that own a KV cache, i.e. the layers before its KV-shared tail.

  Args:
    main_text_config: Text config of the target model.
    layer_types: Attention types of the drafter's layers.

  Returns:
    `{layer_type: target_layer_index}` for every type in `layer_types`.

  Raises:
    ValueError: If the target model has no cache-owning layer of a type.
  """
  main_layer_types = getattr(main_text_config, "layer_types", None)
  if not main_layer_types:
    raise ValueError(
        "The MTP drafter needs a target model with `layer_types`; the target"
        " config has none."
    )
  num_layers = int(main_text_config.num_hidden_layers)
  num_shared = int(getattr(main_text_config, "num_kv_shared_layers", 0) or 0)
  owners = list(main_layer_types)[: num_layers - num_shared]
  donors = {}
  for layer_type in dict.fromkeys(layer_types):
    if layer_type not in owners:
      raise ValueError(
          f"The MTP drafter has a {layer_type!r} layer but the target model"
          " has no such layer that owns a KV cache (layer types of the"
          f" cache-owning layers: {sorted(set(owners))})."
      )
    donors[layer_type] = len(owners) - 1 - owners[::-1].index(layer_type)
  return donors


def _cache_shapes(
    text_config: Any, layer_index: int, export_config: Any
) -> tuple[tuple[int, ...], tuple[int, ...]]:
  # Shapes only: the caches themselves can be hundreds of megabytes.
  key_shape, value_shape, _ = (
      cache_lib.LiteRTLMCacheLayer._infer_cache_shape_from_config(  # pylint: disable=protected-access
          text_config, layer_index, export_config
      )
  )
  return tuple(key_shape), tuple(value_shape)


def validate_assistant_config(
    assistant_config: Any, main_config: Any, export_config: Any
) -> dict[str, int]:
  """Checks that the drafter can run on the target model's KV caches.

  Args:
    assistant_config: `Gemma4AssistantConfig` of the drafter.
    main_config: Config of the target model.
    export_config: The active `ExportableModuleConfig`.

  Returns:
    The donor layers, see `donor_layers`.

  Raises:
    ValueError: If the drafter does not match the target model, or uses a
      feature this export does not support.
  """
  main_text = _text_config(main_config)
  text = _text_config(assistant_config)
  if getattr(assistant_config, "use_ordered_embeddings", False):
    raise ValueError(
        "MTP drafters with `use_ordered_embeddings=True` (centroid head) are"
        " not supported."
    )
  backbone_hidden_size = int(assistant_config.backbone_hidden_size)
  if backbone_hidden_size != int(main_text.hidden_size):
    raise ValueError(
        f"The MTP drafter expects a target model with hidden size"
        f" {backbone_hidden_size}, but the target model has"
        f" {int(main_text.hidden_size)}."
    )
  for name in ("vocab_size", "sliding_window"):
    if getattr(text, name, None) != getattr(main_text, name, None):
      raise ValueError(
          f"The MTP drafter and the target model disagree on `{name}`:"
          f" {getattr(text, name, None)} vs {getattr(main_text, name, None)}."
      )
  layer_types = list(getattr(text, "layer_types", None) or [])
  num_layers = int(text.num_hidden_layers)
  if len(layer_types) != num_layers:
    raise ValueError(
        "The MTP drafter config must list one layer type per layer, got"
        f" {layer_types} for {num_layers} layers."
    )
  if int(getattr(text, "num_kv_shared_layers", 0) or 0) != num_layers:
    raise ValueError(
        "Every layer of an MTP drafter must share the target model's KV cache"
        f" (`num_kv_shared_layers == num_hidden_layers`), got"
        f" {getattr(text, 'num_kv_shared_layers', None)} of {num_layers}."
    )
  donors = donor_layers(main_text, layer_types)
  for layer_type, donor in donors.items():
    drafter_shapes = _cache_shapes(
        text, layer_types.index(layer_type), export_config
    )
    donor_shapes = _cache_shapes(main_text, donor, export_config)
    if drafter_shapes != donor_shapes:
      raise ValueError(
          f"The {layer_type!r} layers of the MTP drafter expect KV caches of"
          f" shapes {drafter_shapes}, but layer {donor} of the target model"
          f" has {donor_shapes}."
      )
  return donors


def load_assistant_model(export_config: Any) -> torch.nn.Module:
  """Loads the `gemma4_assistant` checkpoint named by `assistant_model`.

  The weights are loaded into memory: the drafter is small, and its checkpoint
  is not the one the target model's weights are streamed from.

  Args:
    export_config: The active `ExportableModuleConfig`.

  Returns:
    The `Gemma4AssistantForCausalLM`, built from LiteRT-compatible layers.

  Raises:
    ValueError: If `assistant_model` is not a `gemma4_assistant` checkpoint.
  """
  # Deferred: `transformers` releases without the assistant can still export
  # Gemma 4 without a drafter.
  from transformers.models.gemma4_assistant import configuration_gemma4_assistant  # pylint: disable=g-import-not-at-top
  from transformers.models.gemma4_assistant import modeling_gemma4_assistant  # pylint: disable=g-import-not-at-top

  path = str(export_config.assistant_model)
  config_path = os.path.join(path, "config.json")
  if os.path.isdir(path):
    if not os.path.isfile(config_path):
      raise ValueError(
          f"`assistant_model` {path!r} has no `config.json`; it must be a"
          f" {_ASSISTANT_MODEL_TYPE!r} checkpoint."
      )
    with open(config_path, "r") as f:
      model_type = json.load(f).get("model_type")
    if model_type != _ASSISTANT_MODEL_TYPE:
      raise ValueError(
          f"`assistant_model` {path!r} has model type {model_type!r}; the"
          f" Gemma 4 MTP drafter must be a {_ASSISTANT_MODEL_TYPE!r}"
          " checkpoint."
      )
  config_cls = configuration_gemma4_assistant.Gemma4AssistantConfig
  config = config_cls.from_pretrained(path)
  for cfg in (config, _text_config(config)):
    cfg._attn_implementation = _ATTN_IMPLEMENTATION  # pylint: disable=protected-access
    # The local and global layers have different KV head counts; as for the
    # target model, the export reads the global value and adjusts per layer.
    if hasattr(cfg, "allow_global_per_layer_attribute_access"):
      cfg.allow_global_per_layer_attribute_access = True
  model_cls = modeling_gemma4_assistant.Gemma4AssistantForCausalLM
  dtype = export_config.get_torch_dtype()
  with gemma4_patch.gemma4_litert_patch():
    if export_config.use_random_weights:
      model = model_cls(config)
    else:
      model = model_cls.from_pretrained(path, config=config, torch_dtype=dtype)
  # Parameters only: casting buffers would lose RoPE precision.
  weights_loader.cast_params_(model, dtype)
  model = model.eval()
  _text_config(model.config)._attn_implementation = _ATTN_IMPLEMENTATION  # pylint: disable=protected-access
  model.model.config._attn_implementation = _ATTN_IMPLEMENTATION  # pylint: disable=protected-access
  return model


class Gemma4MtpDrafterExportable(
    base_exportable_module.LiteRTExportableModuleForDecoderOnlyLM
):
  """Exportable module for one `draft` step of a Gemma 4 assistant.

  Inputs of the `draft` signature:
    activations: `[1, 1, 2 * backbone_hidden_size]`, the embedding of the last
      token followed by the target model's last activation.
    input_pos: `[1]`, the position of the last token.
    mask, local_mask, param_tensor: As for the target model's `decode`.
    kv_cache: `k_<i>` / `v_<i>` of the donor layers, named and shaped like the
      target model's own caches.

  Outputs: `logits` `[1, 1, vocab_size]` and `projected_activations`
  `[1, 1, backbone_hidden_size]`.
  """

  # `export_additional_models_impl` reads this: the weights are in memory and
  # are not part of the target model's checkpoint.
  weights_in_memory = True

  def __init__(
      self,
      main_model: torch.nn.Module,
      export_config: Any,
      assistant: torch.nn.Module | None = None,
  ):
    """Initializes the module.

    Args:
      main_model: The target model; only its config is read.
      export_config: The active `ExportableModuleConfig`.
      assistant: The drafter. Loaded from `export_config.assistant_model` when
        not given.
    """
    if export_config.split_cache:
      raise ValueError(
          "Exporting a Gemma 4 MTP drafter does not support `split_cache`."
      )
    if (
        export_config.cache_length_dim is not None
        or export_config.prefill_length_dim is not None
    ):
      raise ValueError(
          "Exporting a Gemma 4 MTP drafter does not support dynamic shapes."
      )
    if assistant is None:
      assistant = load_assistant_model(export_config)
    super().__init__(assistant, export_config)
    self.main_text_config = _text_config(main_model.config)
    self.donor_layers = validate_assistant_config(
        assistant.config, main_model.config, export_config
    )
    # Swap in the fused attention and MLP layers selected by `export_config`.
    # The drafter is only used for this export, so the patch is kept applied.
    self._model_patch = gemma4_patch.patch_gemma4_model(
        assistant, export_config
    )
    self._model_patch.__enter__()

  def _assistant_text_config(self) -> Any:
    return _text_config(self.model.config)

  def _has_sliding_layers(self) -> bool:
    return _SLIDING in self.donor_layers

  def _uses_ring_buffer(self) -> bool:
    return (
        self._has_sliding_layers()
        and self.export_config.sliding_window_ring_buffer_size is not None
    )

  def forward(
      self,
      activations,
      input_pos,
      kv_cache,
      mask,
      local_mask=None,
      param_tensor=None,
  ):
    export_config = self.export_config
    flags = self.composite_flags()
    apply_gpu_composites = flags.get("apply_gpu_composites", False)
    use_bool_mask = bool(export_config.extra_kwargs.get("use_bool_mask", False))
    k_ts_idx = export_config.k_ts_idx

    if param_tensor is not None:
      # Same rewrite as for the target model: slot 3 carries the update length.
      update_length = param_tensor[..., 1:2] - param_tensor[..., 0:1]
      param_tensor = torch.cat(
          [param_tensor[..., :3], update_length, param_tensor[..., 4:]],
          dim=-1,
      )

    masks = {}
    shared_kv_states = {}
    for layer_type, donor in self.donor_layers.items():
      keys = kv_cache[f"k_{donor}"]
      values = kv_cache[f"v_{donor}"]
      if layer_type != _SLIDING:
        masks[layer_type] = mask
        shared_kv_states[layer_type] = (keys, values)
        continue
      if local_mask is not None:
        masks[layer_type] = local_mask
      else:
        sliding_mask = utils.create_sliding_mask(
            input_pos.clone().unsqueeze(0),
            keys.shape[k_ts_idx],
            self._assistant_text_config().sliding_window,
            use_bool_mask=use_bool_mask,
        )
        if not use_bool_mask:
          sliding_mask = sliding_mask + mask
        masks[layer_type] = sliding_mask
      if self._uses_ring_buffer() and apply_gpu_composites:
        # The ring-buffer attention takes the cache layer along with the cache
        # tensors. The drafter never writes the cache, so the "new" states are
        # unused placeholders.
        layer = cache_lib.LiteRTLMCacheLayer(
            keys,
            values,
            _SLIDING,
            batch_size=export_config.batch_size,
            k_ts_idx=export_config.k_ts_idx,
            v_ts_idx=export_config.v_ts_idx,
        )
        shared_kv_states[layer_type] = (
            (keys, keys, layer, input_pos, param_tensor),
            (values, values, layer),
        )
      else:
        shared_kv_states[layer_type] = (keys, values)

    inputs = {
        "input_ids": None,
        "inputs_embeds": self.model.pre_projection(
            activations.to(self.model.pre_projection.weight.dtype)
        ),
        "position_ids": input_pos.clone().unsqueeze(0),
        "attention_mask": masks,
        "shared_kv_states": shared_kv_states,
        "use_cache": False,
    }
    inputs.update(flags)
    if param_tensor is not None:
      inputs["param_tensor"] = param_tensor
    if self._uses_ring_buffer():
      inputs["enable_ring_buffer"] = True
    inputs |= self.attention_kwargs()
    hidden_states = self.model.model(**inputs).last_hidden_state
    return {
        "logits": self.model.lm_head(hidden_states).to(torch.float32),
        "projected_activations": self.model.post_projection(hidden_states).to(
            torch.float32
        ),
    }

  def get_sample_inputs(self, model_config=None, export_config=None, **kwargs):  # pyrefly: ignore[bad-override]
    del model_config, export_config, kwargs  # The module holds its configs.
    export_config = self.export_config
    device = self.device
    use_bool_mask = bool(export_config.extra_kwargs.get("use_bool_mask", False))
    mask_dtype = torch.bool if use_bool_mask else torch.float32
    inputs = {
        "activations": torch.ones(
            (
                export_config.batch_size,
                1,
                2 * int(self.model.config.backbone_hidden_size),
            ),
            dtype=torch.float32,
            device=device,
        ),
        "input_pos": torch.ones((1,), dtype=torch.int32, device=device),
        "mask": torch.ones(
            (1, 1, 1, export_config.cache_length),
            dtype=mask_dtype,
            device=device,
        ),
    }
    if self._uses_ring_buffer():
      inputs["local_mask"] = torch.ones(
          (1, 1, 1, export_config.sliding_window_ring_buffer_size),
          dtype=mask_dtype,
          device=device,
      )
    if export_config.apply_gpu_composites:
      inputs["param_tensor"] = torch.ones(
          (1, 1, 1, 7), dtype=torch.int32, device=device
      )
    kv_cache = {}
    for donor in sorted(set(self.donor_layers.values())):
      layer = cache_lib.LiteRTLMCacheLayer.create_from_config(
          self.main_text_config, donor, export_config
      ).to(device)
      kv_cache[f"k_{donor}"] = layer.keys
      kv_cache[f"v_{donor}"] = layer.values
    inputs["kv_cache"] = kv_cache
    return {SIGNATURE_NAME: (inputs, {})}
