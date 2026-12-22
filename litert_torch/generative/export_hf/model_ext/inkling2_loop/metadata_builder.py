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
"""LiteRT-LM `LlmMetadata` and `ExecutorMetadata` builders for Inkling-2-Mini."""

import os
from typing import Any

from google.protobuf import text_format
from litert_torch.generative.export_hf.model_ext.inkling2_loop import modeling_inkling2_vision_static
from litert_torch.generative.export_hf.model_ext.inkling2_loop import vision_exportable

from litert_lm_builder.runtime.proto import executor_metadata_pb2
from litert_lm_builder.runtime.proto import llm_metadata_pb2
from litert_lm_builder.runtime.proto import llm_model_type_pb2

# Submitted LiteRT-LM Inkling-2 metadata (template, tool-call parser config,
# thought channel, and stop/pad tokens) reused verbatim by exported bundles.
CANONICAL_INKLING2_METADATA = (
    "third_party/odml/litert_lm/models/inkling2/LlmMetadataProto.pbtext"
)


def load_canonical_inkling2_llm_metadata() -> (
    llm_metadata_pb2.LlmMetadata | None
):
  """Parses the submitted Inkling-2 `LlmMetadataProto.pbtext`, if available."""
  # This file is 7 directories below the repo root; the pbtext is a runfiles
  # data dependency at `<repo root>/CANONICAL_INKLING2_METADATA`.
  repo_root = os.path.abspath(
      os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."] * 7)
  )
  path = os.path.join(repo_root, CANONICAL_INKLING2_METADATA)
  if not os.path.exists(path):
    return None
  with open(path, "rt") as f:
    return text_format.Parse(
        f.read(), llm_metadata_pb2.LlmMetadata(), allow_unknown_field=True
    )


def populate_inkling2_generic_model(
    gm: Any,
    model_config: Any,
    export_config: Any,
) -> Any:
  """Populates or clears `GenericModel` vision fields for Inkling-2-Mini."""
  field_names = gm.DESCRIPTOR.fields_by_name
  if not getattr(export_config, "export_vision_encoder", False):
    gm.image_enabled = False
    for clear_field in (
        "delimiter_regex",
        "image_token_regex",
        "patch_width",
        "patch_height",
        "max_num_patches",
        "pooling_kernel_size",
        "add_image_end",
        "emit_positions",
        "merge_patches",
        "normalization_config",
    ):
      if clear_field in field_names:
        gm.ClearField(clear_field)
    return gm

  vision_cfg = modeling_inkling2_vision_static.Inkling2VisionConfig.from_any(
      model_config
  )
  extra = getattr(export_config, "extra_kwargs", None) or {}
  _, _, max_num_patches, _ = vision_exportable.resolve_vision_image_size(
      model_config, extra.get("vision_image_size")
  )
  gm.image_enabled = True
  gm.delimiter_regex = r"(<\|unused_200054\|>)"
  gm.image_token_regex = r"(<\|unused_200054\|>)"
  gm.patch_width = vision_cfg.patch_size
  gm.patch_height = vision_cfg.patch_size
  gm.max_num_patches = max_num_patches
  gm.pooling_kernel_size = vision_cfg.spatial_merge_size
  gm.add_image_end = False
  # Populate fields introduced in newer LiteRT-LM protos when available.
  if "emit_positions" in field_names:
    setattr(gm, "emit_positions", True)
  if "merge_patches" in field_names:
    setattr(gm, "merge_patches", True)
  if "normalization_config" in field_names:
    gm.ClearField("normalization_config")
    norm_cfg = gm.normalization_config
    norm_cfg.mean.extend([0.5, 0.5, 0.5])
    norm_cfg.std.extend([0.5, 0.5, 0.5])
    norm_cfg.rescale_factor = 1.0 / 255.0
  return gm


def build_inkling2_loop_llm_metadata(
    source_model_artifacts: Any,
    export_config: Any,
    exported_model_artifacts: Any,
    llm_metadata: llm_metadata_pb2.LlmMetadata | Any,
) -> Any:
  """Populates Inkling-2-Mini `LlmMetadata` from canonical config and vision."""
  del exported_model_artifacts
  max_num_tokens = (
      getattr(export_config, "llm_metadata_max_num_tokens_override", None)
      or getattr(export_config, "cache_length", None)
      or llm_metadata.max_num_tokens
  )
  keep_template = bool(
      getattr(export_config, "jinja_chat_template_override", None)
  )
  saved_template = llm_metadata.jinja_prompt_template if keep_template else None

  override = (
      str(getattr(export_config, "litert_lm_llm_metadata_override", "") or "")
      .strip()
      .lower()
  )
  # `export._resolve_plan` normalizes `litert_lm_llm_metadata_override="none"`
  # into `None` and sets `use_jinja_template=False`; honor both signals so
  # callers opting out of canonical metadata keep synthesized templates/tokens.
  use_canonical = bool(getattr(export_config, "use_jinja_template", True)) and (
      override != "none"
  )
  if use_canonical:
    canonical = load_canonical_inkling2_llm_metadata()
    if canonical is not None:
      llm_metadata.CopyFrom(canonical)
      if keep_template and saved_template is not None:
        llm_metadata.jinja_prompt_template = saved_template

  if max_num_tokens:
    llm_metadata.max_num_tokens = int(max_num_tokens)

  model_cfg = getattr(source_model_artifacts, "model_config", None)
  if model_cfg is None:
    model_cfg = getattr(
        getattr(source_model_artifacts, "model", None), "config", None
    )
  if model_cfg is not None:
    if not llm_metadata.llm_model_type.HasField("generic_model"):
      llm_metadata.llm_model_type.generic_model.CopyFrom(
          llm_model_type_pb2.GenericModel()
      )
    populate_inkling2_generic_model(
        llm_metadata.llm_model_type.generic_model,
        model_cfg,
        export_config,
    )
  return llm_metadata


def build_inkling2_loop_executor_metadata(
    source_model_artifacts: Any,
    export_config: Any,
    exported_model_artifacts: Any,
    executor_metadata: Any = None,
) -> Any:
  """Populates `ExecutorMetadata` for all 48 KV caches and 192 conv states."""
  del exported_model_artifacts
  if executor_metadata is None:
    executor_metadata = executor_metadata_pb2.ExecutorMetadata()

  text_cfg: Any = getattr(source_model_artifacts, "model_config", None)
  if text_cfg is None:
    return executor_metadata
  if hasattr(text_cfg, "text_config") and text_cfg.text_config is not None:
    text_cfg = text_cfg.text_config

  llm_exec = executor_metadata.llm_executor_metadata
  max_cache_len = int(export_config.cache_length)
  ring_size = getattr(export_config, "sliding_window_ring_buffer_size", None)
  use_ring_buffer = ring_size is not None
  local_cache_len = int(ring_size) if use_ring_buffer else max_cache_len
  sliding_window = int(getattr(text_cfg, "sliding_window_size", 1024) or 1024)
  total_layers = int(text_cfg.total_num_hidden_layers)
  num_convs = int(getattr(text_cfg, "number_of_conv_states", 4) or 4)
  k_ts = (
      int(export_config.k_ts_idx) if export_config.k_ts_idx is not None else 2
  )
  v_ts = (
      int(export_config.v_ts_idx) if export_config.v_ts_idx is not None else 3
  )

  policy_default = executor_metadata_pb2.StateBuffer.POLICY_DEFAULT
  type_global_k = executor_metadata_pb2.StateBuffer.TYPE_GLOBAL_KEY_CACHE
  type_global_v = executor_metadata_pb2.StateBuffer.TYPE_GLOBAL_VALUE_CACHE
  type_local_k = executor_metadata_pb2.StateBuffer.TYPE_LOCAL_KEY_CACHE
  type_local_v = executor_metadata_pb2.StateBuffer.TYPE_LOCAL_VALUE_CACHE
  type_linear_attn = executor_metadata_pb2.StateBuffer.TYPE_LINEAR_ATTENTION

  def _add_buf(
      name: str,
      buf_type: Any,
      seq_axis: int | None = None,
      max_seq_len: int | None = None,
      min_seq_len: int | None = None,
  ) -> None:
    buf = llm_exec.state_buffers.add()
    buf.prefill_input_name = name
    buf.prefill_output_name = name
    buf.decode_input_name = name
    buf.decode_output_name = name
    buf.policy = policy_default
    buf.type = buf_type
    if seq_axis is not None:
      buf.sequence_axis = seq_axis
    if max_seq_len is not None:
      buf.maximum_sequence_length = max_seq_len
    if min_seq_len is not None:
      buf.minimum_sequence_length = min_seq_len

  for i in range(total_layers):
    phys_idx = text_cfg.physical_layer_index_for_cache(i)
    is_sliding = text_cfg.layer_types[phys_idx] == "hybrid_sliding"
    if use_ring_buffer and is_sliding:
      _add_buf(
          f"kv_cache_k_{i}",
          type_local_k,
          seq_axis=k_ts,
          max_seq_len=local_cache_len,
          min_seq_len=sliding_window,
      )
      _add_buf(
          f"kv_cache_v_{i}",
          type_local_v,
          seq_axis=v_ts,
          max_seq_len=local_cache_len,
          min_seq_len=sliding_window,
      )
    else:
      _add_buf(
          f"kv_cache_k_{i}",
          type_global_k,
          seq_axis=k_ts,
          max_seq_len=max_cache_len,
      )
      _add_buf(
          f"kv_cache_v_{i}",
          type_global_v,
          seq_axis=v_ts,
          max_seq_len=max_cache_len,
      )
    for c_idx in range(num_convs):
      _add_buf(f"kv_cache_c_{i}_{c_idx}", type_linear_attn)

  if use_ring_buffer:
    llm_exec.attention_mask_settings.attention_mask_type = (
        executor_metadata_pb2.ATTENTION_MASK_TYPE_CAUSAL
    )
    llm_exec.attention_mask_settings.local_attention_mask_type = (
        executor_metadata_pb2.ATTENTION_MASK_TYPE_CAUSAL
    )
    llm_exec.attention_mask_settings.sliding_window_size = sliding_window

  # Short convolution states cannot be rolled back by truncating KV history.
  llm_exec.max_history_size = 0
  return executor_metadata
