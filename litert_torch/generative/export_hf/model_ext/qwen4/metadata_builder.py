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
"""LiteRT-LM `LlmMetadata` and `ExecutorMetadata` builders for Qwen4-Exp."""

import os
from typing import Any

from google.protobuf import text_format

from litert_lm_builder.runtime.proto import executor_metadata_pb2
from litert_lm_builder.runtime.proto import llm_metadata_pb2
from litert_lm_builder.runtime.proto import llm_model_type_pb2

DEFAULT_QWEN4_PAD_TOKEN_ID = 248044

# Submitted LiteRT-LM Qwen4 metadata (template, tool-call parser config, thought
# channel and ViT patchify defaults) that exported bundles reuse verbatim.
CANONICAL_QWEN4_METADATA = (
    "third_party/odml/litert_lm/models/qwen4/LlmMetadataProto.pbtext"
)
DEFAULT_QWEN4_MAX_NUM_PATCHES = 2304
DEFAULT_QWEN4_REASONING_EFFORT = "high"
QWEN4_REASONING_EFFORTS = ("xhigh", "high", "low", "off")
# First LiteRT-LM runtime version that fills `images_t1` for two-frame vision
# encoders (`temporal_patch_size == 2`).
MIN_TEMPORAL_VISION_RUNTIME_VERSION = "0.20.0"

# Minijinja-compatible Qwen4 / Qwen3.5 chat template supporting both LiteRT-LM
# `Conversation` content-part arrays (`[{"type": "text", "text": "..."}]`,
# multimodal image/video items, `tool_response`) and plain strings, while
# preserving append-only multi-turn prefixes and JSON `<tool_call>` blocks for
# LiteRT-LM's `qwen3` parser.
CANONICAL_QWEN4_MINIJINJA_TEMPLATE = (
    "{%- macro format_content(content) -%}\n"
    "    {%- if content is string -%}\n"
    "        {{- content -}}\n"
    "    {%- elif content is iterable and content is not mapping -%}\n"
    "        {%- for item in content -%}\n"
    "            {%- if item is string -%}\n"
    "                {{- item -}}\n"
    "            {%- elif 'image' in item or 'image_url' in item or ('type' in"
    " item and item['type'] == 'image') -%}\n"
    "                {{- '<|vision_start|><|image_pad|><|vision_end|>' -}}\n"
    "            {%- elif 'video' in item or ('type' in item and item['type']"
    " == 'video') -%}\n"
    "                {{- '<|vision_start|><|video_pad|><|vision_end|>' -}}\n"
    "            {%- elif 'type' in item and item['type'] == 'tool_response'"
    " -%}\n"
    "                {%- if item['response'] is mapping or (item['response'] is"
    " sequence and item['response'] is not string) -%}\n"
    "                    {{- item['response'] | tojson -}}\n"
    "                {%- else -%}\n"
    "                    {{- item['response'] | string -}}\n"
    "                {%- endif -%}\n"
    "            {%- elif 'text' in item -%}\n"
    "                {{- item['text'] -}}\n"
    "            {%- endif -%}\n"
    "        {%- endfor -%}\n"
    "    {%- endif -%}\n"
    "{%- endmacro -%}\n"
    "{%- set is_first_system = messages and messages[0]['role'] == 'system'"
    " -%}\n"
    "{%- set loop_messages = messages[1:] if is_first_system else messages"
    " -%}\n"
    "{%- if tools or is_first_system -%}\n"
    "    {{- '<|im_start|>system\\n' -}}\n"
    "    {%- if is_first_system -%}\n"
    "        {{- format_content(messages[0]['content']) -}}\n"
    "    {%- endif -%}\n"
    "    {%- if tools -%}\n"
    "        {%- if is_first_system -%}\n"
    "            {{- '\\n\\n' -}}\n"
    "        {%- endif -%}\n"
    "        {{- '# Tools\\n\\nYou may call one or more functions to assist"
    " with the user query.\\n\\nYou are provided with function signatures"
    " within <tools></tools> XML tags:\\n<tools>' -}}\n"
    "        {%- for tool in tools -%}\n"
    "            {{- '\\n' + (tool | tojson) -}}\n"
    "        {%- endfor -%}\n"
    "        {{- '\\n</tools>\\n\\nFor each function call, return a json object"
    " with function name and arguments within <tool_call></tool_call> XML"
    ' tags:\\n<tool_call>\\n{"name": <function-name>, "arguments":'
    " <args-json-object>}\\n</tool_call>' -}}\n"
    "    {%- endif -%}\n"
    "    {{- '<|im_end|>\\n' -}}\n"
    "{%- endif -%}\n"
    "{%- for message in loop_messages -%}\n"
    "    {%- if message['role'] == 'user' or message['role'] == 'system' -%}\n"
    "        {{- '<|im_start|>' + message['role'] + '\\n' +"
    " format_content(message['content']) + '<|im_end|>\\n' -}}\n"
    "    {%- elif message['role'] == 'assistant' -%}\n"
    "        {%- set content = format_content(message['content']) -%}\n"
    "        {%- if '</think>' in content -%}\n"
    "            {%- set content = content.split('</think>')[-1].lstrip('\\n')"
    " -%}\n"
    "        {%- endif -%}\n"
    "        {{- '<|im_start|>' + message['role'] + '\\n' + content -}}\n"
    "        {%- if message['tool_calls'] -%}\n"
    "            {%- for tool_call in message['tool_calls'] -%}\n"
    "                {%- if content or not loop.first -%}\n"
    "                    {{- '\\n' -}}\n"
    "                {%- endif -%}\n"
    "                {%- set function = tool_call['function'] if 'function' in"
    " tool_call else tool_call -%}\n"
    "                {%- set args = function['arguments'] if"
    " function['arguments'] is string else function['arguments'] | tojson -%}\n"
    "                {{- '<tool_call>\\n{\"name\": \"' + function['name'] +"
    " '\", \"arguments\": ' + args + '}\\n</tool_call>' -}}\n"
    "            {%- endfor -%}\n"
    "        {%- endif -%}\n"
    "        {{- '<|im_end|>\\n' -}}\n"
    "    {%- elif message['role'] == 'tool' -%}\n"
    "        {%- if loop.first or loop_messages[loop.index0 - 1]['role'] !="
    " 'tool' -%}\n"
    "            {{- '<|im_start|>user' -}}\n"
    "        {%- endif -%}\n"
    "        {%- if message['content'] is string -%}\n"
    "            {{- '\\n<tool_response>\\n' + message['content'] +"
    " '\\n</tool_response>' -}}\n"
    "        {%- else -%}\n"
    "            {%- for item in message['content'] -%}\n"
    "                {{- '\\n<tool_response>\\n' + format_content([item]) +"
    " '\\n</tool_response>' -}}\n"
    "            {%- endfor -%}\n"
    "        {%- endif -%}\n"
    "        {%- if loop.last or loop_messages[loop.index0 + 1]['role'] !="
    " 'tool' -%}\n"
    "            {{- '<|im_end|>\\n' -}}\n"
    "        {%- endif -%}\n"
    "    {%- endif -%}\n"
    "{%- endfor -%}\n"
    "{%- if add_generation_prompt -%}\n"
    "    {{- '<|im_start|>assistant\\n' -}}\n"
    "    {%- if enable_thinking is defined and enable_thinking is false -%}\n"
    "        {{- '<think>\\n\\n</think>\\n\\n' -}}\n"
    "    {%- else -%}\n"
    "        {{- '<think>\\n' -}}\n"
    "    {%- endif -%}\n"
    "{%- endif -%}\n"
)

_MINIJINJA_UNSUPPORTED_TOKENS = (
    "namespace(",
    "loop.previtem",
    "loop.nextitem",
    "raise_exception(",
    "[::-1]",
)


def rewrite_qwen4_chat_template_for_qwen3_parser(template: str) -> str:
  """Converts HF Qwen4 ChatML templates to LiteRT-LM MiniJinja JSON format."""
  if not template:
    return CANONICAL_QWEN4_MINIJINJA_TEMPLATE
  if "<|im_start|>" in template:
    if any(tok in template for tok in _MINIJINJA_UNSUPPORTED_TOKENS):
      return CANONICAL_QWEN4_MINIJINJA_TEMPLATE
    if (
        "<function=" in template
        or "reasoning_content" in template
        or (
            "message.content is string" in template
            and "format_content" not in template
        )
    ):
      return CANONICAL_QWEN4_MINIJINJA_TEMPLATE
  return template


def _canonical_metadata_candidates() -> list[str]:
  """Returns candidate paths for `LlmMetadataProto.pbtext`."""
  pkg_dir = os.path.dirname(os.path.abspath(__file__))
  repo_root = os.path.abspath(os.path.join(pkg_dir, *[".."] * 7))
  candidates = [
      os.path.join(pkg_dir, "LlmMetadataProto.pbtext"),
      os.path.join(repo_root, CANONICAL_QWEN4_METADATA),
  ]
  for env_var in ("RUNFILES_DIR", "TEST_SRCDIR"):
    root = os.environ.get(env_var)
    if not root or not os.path.isdir(root):
      continue
    candidates.append(os.path.join(root, CANONICAL_QWEN4_METADATA))
    try:
      for entry in sorted(os.listdir(root)):
        sub = os.path.join(root, entry, CANONICAL_QWEN4_METADATA)
        if os.path.isfile(sub):
          candidates.append(sub)
    except OSError:
      pass
  return candidates


def load_canonical_qwen4_llm_metadata() -> Any | None:
  """Parses the packaged Qwen4 `LlmMetadataProto.pbtext`.

  Returns:
    The `LlmMetadata` proto, or None when the installed `llm_model_type_pb2`
    proto predates `Qwen4`.

  Raises:
    FileNotFoundError: If `llm_model_type_pb2.Qwen4` is available but the
      packaged `LlmMetadataProto.pbtext` cannot be found.
  """
  if not hasattr(llm_model_type_pb2, "Qwen4"):
    return None
  candidates = _canonical_metadata_candidates()
  for path in candidates:
    if os.path.isfile(path):
      with open(path) as f:
        return text_format.Parse(f.read(), llm_metadata_pb2.LlmMetadata())
  raise FileNotFoundError(
      "Could not locate canonical Qwen4 LlmMetadataProto.pbtext; searched:"
      f" {candidates}"
  )


def get_qwen4_exp_llm_model_type_proto(
    max_num_patches: int = DEFAULT_QWEN4_MAX_NUM_PATCHES,
    patch_size: int = 16,
    pooling_kernel_size: int = 2,
    temporal_patch_size: int | None = None,
    text_only: bool = False,
) -> Any:
  """Returns `LlmModelType(qwen4=...)` (`qwen3` without the Qwen4 proto).

  Args:
    max_num_patches: ViT patch budget per image; must match the exported static
      vision encoder (`(image_size / patch_size)^2`).
    patch_size: ViT patch size in pixels.
    pooling_kernel_size: Spatial merge size of the ViT patch merger.
    temporal_patch_size: Set to 2 when the exported vision encoder takes the
      second `images_t1` frame input (`vision_temporal_inputs`); `None` leaves
      the field unset (single folded `images` input).
    text_only: If True (no vision encoder is exported, e.g. text-only
      checkpoints such as the Qwen4 35B MoE), leaves all vision fields unset so
      the bundle does not advertise a vision token budget.

  Returns:
    The `LlmModelType` proto for `LlmMetadata.llm_model_type`.
  """
  model_type_proto = llm_model_type_pb2.LlmModelType()
  if not hasattr(llm_model_type_pb2, "Qwen4"):
    model_type_proto.qwen3.CopyFrom(llm_model_type_pb2.Qwen3())
    return model_type_proto
  qwen4 = model_type_proto.qwen4
  qwen4.SetInParent()
  if text_only:
    return model_type_proto
  qwen4.patch_width = patch_size
  qwen4.patch_height = patch_size
  qwen4.max_num_patches = max_num_patches
  qwen4.pooling_kernel_size = pooling_kernel_size
  if temporal_patch_size is not None:
    qwen4.temporal_patch_size = temporal_patch_size
  return model_type_proto


def _collect_eos_stop_token_ids(source_model_artifacts: Any) -> list[int]:
  """Collects deduplicated integer EOS / `<|im_end|>` / `<|endoftext|>` IDs."""
  text_cfg = getattr(source_model_artifacts, "text_model_config", None)
  if text_cfg is None:
    text_cfg = getattr(source_model_artifacts, "model_config", None)
    if hasattr(text_cfg, "text_config") and text_cfg.text_config is not None:
      text_cfg = text_cfg.text_config
  vocab_size = int(getattr(text_cfg, "vocab_size", 0) or 0)

  model = getattr(source_model_artifacts, "model", None)
  gen_cfg = getattr(model, "generation_config", None) if model else None
  tokenizer = getattr(source_model_artifacts, "tokenizer", None)
  unk_id = getattr(tokenizer, "unk_token_id", None) if tokenizer else None

  candidates: list[int] = []

  def _add(raw: Any) -> None:
    if raw is None:
      return
    if isinstance(raw, (list, tuple)):
      for item in raw:
        _add(item)
      return
    if isinstance(raw, int):
      if raw < 0:
        return
      if vocab_size > 0 and raw >= vocab_size:
        return
      if raw not in candidates:
        candidates.append(raw)

  if gen_cfg is not None:
    _add(getattr(gen_cfg, "eos_token_id", None))
  if text_cfg is not None:
    _add(getattr(text_cfg, "eos_token_id", None))
  if tokenizer is not None:
    _add(getattr(tokenizer, "eos_token_id", None))
    if hasattr(tokenizer, "convert_tokens_to_ids"):
      for special in ("<|im_end|>", "<|endoftext|>"):
        try:
          tid = tokenizer.convert_tokens_to_ids(special)
        except Exception:  # pylint: disable=broad-exception-caught
          tid = None
        if isinstance(tid, int) and tid != unk_id:
          _add(tid)
  return candidates


def _parse_semver(version: str) -> tuple[int, ...]:
  """Parses a dotted numeric version string into an integer tuple."""
  return tuple(int(part) for part in version.split(".") if part)


def _max_runtime_version(current: str, minimum: str) -> str:
  """Returns the newer of `current` and `minimum` dotted version strings."""
  if not current:
    return minimum
  try:
    if _parse_semver(current) >= _parse_semver(minimum):
      return current
  except ValueError:
    pass
  return minimum


def _apply_canonical_qwen4_metadata(
    llm_metadata: Any,
    canonical: Any,
    keep_template: bool,
    default_reasoning_effort: str = DEFAULT_QWEN4_REASONING_EFFORT,
) -> None:
  """Copies template, tool-call parser, channels & Qwen4 type from canonical."""
  if default_reasoning_effort not in QWEN4_REASONING_EFFORTS:
    raise ValueError(
        f"Unsupported Qwen4 default_reasoning_effort {default_reasoning_effort!r};"
        f" expected one of {QWEN4_REASONING_EFFORTS}."
    )
  if not llm_metadata.llm_model_type.HasField("qwen4"):
    llm_metadata.llm_model_type.qwen4.CopyFrom(canonical.llm_model_type.qwen4)
  llm_metadata.tool_call_config.CopyFrom(canonical.tool_call_config)
  if not keep_template:
    tpl = canonical.jinja_prompt_template
    for orig_default in ("high", "xhigh"):
      tpl = tpl.replace(
          f"reasoning_effort | default('{orig_default}')",
          f"reasoning_effort | default('{default_reasoning_effort}')",
      )
    llm_metadata.jinja_prompt_template = tpl
  del llm_metadata.channels[:]
  llm_metadata.channels.extend(canonical.channels)
  llm_metadata.supports_thinking = canonical.supports_thinking
  llm_metadata.supports_function_calling = canonical.supports_function_calling
  min_version = canonical.min_runtime_version
  if (
      llm_metadata.llm_model_type.HasField("qwen4")
      and llm_metadata.llm_model_type.qwen4.temporal_patch_size > 1
  ):
    min_version = _max_runtime_version(
        min_version, MIN_TEMPORAL_VISION_RUNTIME_VERSION
    )
  llm_metadata.min_runtime_version = min_version


def _apply_legacy_qwen3_metadata(
    llm_metadata: Any, keep_template: bool
) -> None:
  """OSS fallback: JSON `<tool_call>` template for the `qwen3` parser."""
  if not keep_template:
    current_tpl = getattr(llm_metadata, "jinja_prompt_template", "") or ""
    llm_metadata.jinja_prompt_template = (
        rewrite_qwen4_chat_template_for_qwen3_parser(current_tpl)
    )

  if hasattr(llm_metadata, "supports_thinking"):
    llm_metadata.supports_thinking = True
  if hasattr(llm_metadata, "supports_function_calling"):
    llm_metadata.supports_function_calling = True

  if hasattr(llm_metadata, "channels") and not llm_metadata.channels:
    tpl = getattr(llm_metadata, "jinja_prompt_template", "") or ""
    channel = llm_metadata.channels.add()
    channel.channel_name = "thought"
    if "<think>\\n" in tpl or "<think>\n" in tpl:
      channel.start = "<think>\n"
      channel.end = "\n</think>"
    else:
      channel.start = "<think>"
      channel.end = "</think>"


def build_qwen4_exp_llm_metadata(
    source_model_artifacts: Any,
    export_config: Any,
    exported_model_artifacts: Any,
    llm_metadata: llm_metadata_pb2.LlmMetadata | Any,
) -> Any:
  """Populates clean Qwen4-Exp `LlmMetadata` without post-export edits."""
  del exported_model_artifacts
  text_cfg = getattr(source_model_artifacts, "text_model_config", None)
  if text_cfg is None:
    text_cfg = getattr(source_model_artifacts, "model_config", None)
    if hasattr(text_cfg, "text_config") and text_cfg.text_config is not None:
      text_cfg = text_cfg.text_config

  stop_ids = _collect_eos_stop_token_ids(source_model_artifacts)
  if stop_ids:
    del llm_metadata.stop_tokens[:]
    for tid in stop_ids:
      entry = llm_metadata.stop_tokens.add()
      entry.token_ids.ids.append(int(tid))

  if hasattr(llm_metadata, "HasField") and hasattr(llm_metadata, "pad_token"):
    pad_id = getattr(export_config, "pad_token_id", None)
    if pad_id is None and text_cfg is not None:
      pad_id = getattr(text_cfg, "pad_token_id", None)
    if pad_id is None:
      tokenizer = getattr(source_model_artifacts, "tokenizer", None)
      pad_id = getattr(tokenizer, "pad_token_id", None) if tokenizer else None
    if pad_id is None:
      vocab_sz = int(getattr(text_cfg, "vocab_size", 0) or 0)
      if vocab_sz > DEFAULT_QWEN4_PAD_TOKEN_ID:
        pad_id = DEFAULT_QWEN4_PAD_TOKEN_ID
      else:
        pad_id = 0
    llm_metadata.ClearField("pad_token")
    llm_metadata.pad_token.token_ids.ids[:] = [int(pad_id)]

  override_tpl = getattr(export_config, "jinja_chat_template_override", None)
  extra_kwargs = getattr(export_config, "extra_kwargs", None) or {}
  default_effort = str(
      extra_kwargs.get("default_reasoning_effort")
      or DEFAULT_QWEN4_REASONING_EFFORT
  )
  canonical = load_canonical_qwen4_llm_metadata()
  if canonical is not None:
    _apply_canonical_qwen4_metadata(
        llm_metadata,
        canonical,
        keep_template=bool(override_tpl),
        default_reasoning_effort=default_effort,
    )
  else:
    _apply_legacy_qwen3_metadata(llm_metadata, keep_template=bool(override_tpl))

  if hasattr(llm_metadata, "max_num_tokens"):
    cache_lengths = getattr(export_config, "cache_lengths", None) or [
        getattr(export_config, "cache_length", 0)
    ]
    raw_cache_len = max((int(c or 0) for c in cache_lengths), default=0)
    effective_cap = 4096 if raw_cache_len == 32771 else raw_cache_len
    if not llm_metadata.max_num_tokens and effective_cap > 0:
      llm_metadata.max_num_tokens = effective_cap
    elif (
        raw_cache_len > 0
        and raw_cache_len != 32771
        and llm_metadata.max_num_tokens > raw_cache_len
    ):
      llm_metadata.max_num_tokens = raw_cache_len

  return llm_metadata


def _should_emit_qsa_indexer_cache(
    text_cfg: Any, export_config: Any, max_cache_len: int
) -> bool:
  """Mirrors `cache.should_emit_qsa_indexer_cache` without torch imports."""
  layer_types = getattr(text_cfg, "layer_types", None)
  if layer_types is not None and not any(
      lt in ("qwen_sparse_attention", "indexed_attention") for lt in layer_types
  ):
    return False
  indexer_budget = int(getattr(text_cfg, "indexer_budget", 0) or 0)
  indexer_head_dim = int(getattr(text_cfg, "indexer_head_dim", 0) or 0)
  if indexer_budget <= 0 or indexer_head_dim <= 0:
    return False
  extra_kwargs = getattr(export_config, "extra_kwargs", None) or {}
  explicit_qsa = extra_kwargs.get("enable_qsa_indexer")
  if explicit_qsa is not None and not explicit_qsa:
    return False
  if explicit_qsa is None and bool(
      getattr(export_config, "enable_gpu_dynamic_cache", False)
  ):
    return False
  return max_cache_len > indexer_budget


def build_qwen4_exp_executor_metadata(
    source_model_artifacts: Any,
    export_config: Any,
    exported_model_artifacts: Any,
    executor_metadata: Any = None,
) -> Any:
  """Populates `ExecutorMetadata` state buffers for GDN, QSA, and PLE."""
  del exported_model_artifacts
  if executor_metadata is None:
    if executor_metadata_pb2 is None:
      return None
    executor_metadata = executor_metadata_pb2.ExecutorMetadata()

  text_cfg: Any = getattr(source_model_artifacts, "model_config", None)
  if text_cfg is None:
    return executor_metadata
  if hasattr(text_cfg, "text_config") and text_cfg.text_config is not None:
    text_cfg = text_cfg.text_config

  llm_exec = executor_metadata.llm_executor_metadata
  max_cache_len = int(export_config.cache_length)
  num_layers = int(text_cfg.num_hidden_layers) - int(
      getattr(text_cfg, "num_kv_shared_layers", 0) or 0
  )
  layer_types = getattr(text_cfg, "layer_types", None) or (
      ["full_attention"] * num_layers
  )
  ple_layer_ids = getattr(text_cfg, "ple_layer_ids", None) or []
  emit_idx_cache = _should_emit_qsa_indexer_cache(
      text_cfg, export_config, max_cache_len
  )
  extra_kwargs = getattr(export_config, "extra_kwargs", None) or {}
  use_qsa_composites = bool(extra_kwargs.get("use_qsa_composites", False))
  ple_lookup_on_cpu = bool(extra_kwargs.get("ple_lookup_on_cpu", False))

  def _enum_val(attr: str, fallback: int) -> Any:
    if executor_metadata_pb2 is not None:
      return getattr(executor_metadata_pb2.StateBuffer, attr, fallback)
    return fallback

  policy_default = _enum_val("POLICY_DEFAULT", 0)
  type_global_k = _enum_val("TYPE_GLOBAL_KEY_CACHE", 1)
  type_global_v = _enum_val("TYPE_GLOBAL_VALUE_CACHE", 2)
  type_linear_attn = _enum_val("TYPE_LINEAR_ATTENTION", 5)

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

  for i, ltype in enumerate(layer_types[:num_layers]):
    if ltype == "linear_attention":
      _add_buf(f"kv_cache_c_{i}", type_linear_attn)
      _add_buf(f"kv_cache_r_{i}", type_linear_attn)
    elif ltype == "conv":
      _add_buf(f"kv_cache_c_{i}", type_linear_attn)
    elif ltype in (
        "full_attention",
        "sliding_attention",
        "qwen_sparse_attention",
        "indexed_attention",
    ):
      _add_buf(
          f"kv_cache_k_{i}",
          type_global_k,
          seq_axis=export_config.k_ts_idx,
          max_seq_len=max_cache_len,
      )
      _add_buf(
          f"kv_cache_v_{i}",
          type_global_v,
          seq_axis=export_config.v_ts_idx,
          max_seq_len=max_cache_len,
      )
      if (
          ltype in ("qwen_sparse_attention", "indexed_attention")
          and emit_idx_cache
      ):
        if use_qsa_composites:
          _add_buf(f"kv_cache_idx_ring_k_{i}", type_linear_attn)
          _add_buf(f"kv_cache_idx_block_k_{i}", type_linear_attn)
        else:
          _add_buf(
              f"kv_cache_idx_k_{i}",
              type_global_k,
              seq_axis=1,
              max_seq_len=max_cache_len,
          )
    else:
      raise ValueError(f"Unsupported Qwen4-Exp layer type: {ltype}")

    if (i + 1) in ple_layer_ids:
      if not ple_lookup_on_cpu:
        # With `ple_lookup_on_cpu` the n-gram history lives in the runtime.
        _add_buf(f"kv_cache_ple_ng_{i}", type_linear_attn)
      conv_k = int(getattr(text_cfg, "ple_conv_kernel_size", 4) or 4)
      ngram_size = int(getattr(text_cfg, "ngram_size", 3) or 3)
      num_taps = (conv_k - 1) * ngram_size + 1
      if num_taps > 4 and 1 <= ngram_size <= 3:
        for stage_idx in range(conv_k - 1):
          _add_buf(f"kv_cache_ple_c_{i}_{stage_idx}", type_linear_attn)
      else:
        _add_buf(f"kv_cache_ple_c_{i}", type_linear_attn)

  if any(lt in ("linear_attention", "conv") for lt in layer_types[:num_layers]):
    llm_exec.max_history_size = 0
  else:
    llm_exec.max_history_size = max_cache_len

  return executor_metadata
