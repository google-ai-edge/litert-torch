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
"""LiteRT-LM `ExecutorMetadata` builder for Inkling-2-Mini."""

from typing import Any

from litert_lm_builder.runtime.proto import executor_metadata_pb2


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
  type_linear_attn = executor_metadata_pb2.StateBuffer.TYPE_LINEAR_ATTENTION

  def _add_buf(
      name: str,
      buf_type: Any,
      seq_axis: int | None = None,
      max_seq_len: int | None = None,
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

  # Known limitation: sliding-window layers currently use full `cache_length`
  # linear KV buffers (`TYPE_GLOBAL_{KEY,VALUE}_CACHE`) with windowing applied
  # in the attention mask, because `odml.fused_sdpa_cache_update` / ring-buffer
  # `TYPE_LOCAL_*` caches do not yet support per-head 4D `position_bias` and
  # per-token `sinks`.
  for i in range(total_layers):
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

  # Short convolution states cannot be rolled back by truncating KV history.
  llm_exec.max_history_size = 0
  return executor_metadata
