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
"""Litert LM builder for packing exported models."""

import dataclasses
import logging
import math
import numbers
import os
import pathlib
import re
from typing import Any
import urllib.error
import urllib.request

from google.protobuf import message
from google.protobuf import text_format
from litert_torch import progress
from litert_torch.generative.export_hf.core import export_lib
from litert_torch.generative.export_hf.core import exportable_module
from litert_torch.generative.export_hf.experimental.minijinja_transpile import transpile as transpile_lib
from litert_torch.generative.export_hf.model_ext import exportables as model_ext_exportables
from litert_torch.generative.export_hf.model_ext import extension as extension_lib
from litert_torch.generative.export_hf.model_ext import metadata_builder as metadata_builder_lib

import litert_lm_builder as litertlm_builder
from litert_lm_builder.runtime.proto import llm_metadata_pb2
from litert_lm_builder.runtime.proto import llm_model_type_pb2
from litert_lm_builder.runtime.proto import sampler_params_pb2
try:
  from litert_lm_builder.runtime.proto import speech2text_metadata_pb2
except ImportError:
  speech2text_metadata_pb2 = None

_PH = 'KIMAIRA'

_STOP_TOKEN_PREFIXES = [
    ' ',
    '.',
    ',',
    '?',
    '!',
    ':',
    ';',
    '"',
    "'",
    ')',
    ']',
    '}',
    '*',
]


def parse_chat_template(tokenizer):
  """Parses the chat template into (system, user, model) (prefix, suffix) pairs.

  Each pair is what the template renders around that role's content. The
  model prefix is the generation prompt (`add_generation_prompt=True`): the
  runtime sends `prompt_templates.model.prefix` after every user turn to
  start the model's reply, so it must be the string the template renders at
  generation time, not the opening of an assistant turn in history. See
  `_render_generation_prompt`.

  Returns:
    None if the tokenizer has no chat template; a tuple of three
    `(prefix, suffix)` pairs, each `(None, None)` when parsing failed.
  """
  if tokenizer.chat_template is None:
    return None
  try:
    messages = [
        {'role': 'system', 'content': _PH},
    ]
    sys_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        enable_thinking=False,
        add_generation_prompt=False,
    )
    sys_prompt_parts = sys_prompt.split(_PH)
    no_sys_prompt = False
    if len(sys_prompt_parts) == 1:
      sys_prompt_parts = [sys_prompt_parts[0], '']
      no_sys_prompt = True
    if len(sys_prompt_parts) != 2:
      raise ValueError(
          f'System prompt {_PH} not found in chat template: {sys_prompt}'
      )
    if sys_prompt_parts[0].startswith(str(tokenizer.bos_token)):
      sys_prompt_parts[0] = sys_prompt_parts[0][len(tokenizer.bos_token) :]

    if no_sys_prompt:
      messages = [{'role': 'user', 'content': _PH}]
    else:
      messages.append({'role': 'user', 'content': _PH})
    user_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        enable_thinking=False,
        add_generation_prompt=False,
    )
    if not user_prompt.startswith(sys_prompt):
      raise ValueError('Cannot guess user prompt from prompt template.')
    user_prompt_substr = user_prompt[len(sys_prompt) :]
    user_prompt_parts = user_prompt_substr.split(_PH)
    if len(user_prompt_parts) != 2:
      raise ValueError(
          f'User prompt {_PH} not found in chat template: {user_prompt_substr}'
      )
    messages.append({'role': 'assistant', 'content': _PH})
    model_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        enable_thinking=False,
        add_generation_prompt=False,
    )
    if not model_prompt.startswith(user_prompt):
      raise ValueError('Cannot guess model prompt from prompt template.')
    model_prompt_substr = model_prompt[len(user_prompt) :]
    model_prompt_parts = model_prompt_substr.split(_PH)
    if len(model_prompt_parts) != 2:
      raise ValueError(
          f'Model prompt {_PH} not found in chat template:'
          f' {model_prompt_substr}'
      )
    model_prompt_parts[0] = _render_generation_prompt(
        tokenizer, messages[:-1], user_prompt, model_prompt_parts[0]
    )
    return sys_prompt_parts, user_prompt_parts, model_prompt_parts
  except ValueError as e:
    print(f'Failed to parse chat template: {e}')
    return (None, None), (None, None), (None, None)
  except Exception as e:  # pylint: disable=broad-except
    print(f'Failed to parse chat template: {e}')
    return (None, None), (None, None), (None, None)


def _render_generation_prompt(tokenizer, messages, user_prompt, history_prefix):
  """Returns the assistant prefix the chat template renders at generation time.

  The runtime appends `prompt_templates.model.prefix` after every user turn
  as the generation prompt, i.e. the string `apply_chat_template(...,
  add_generation_prompt=True)` adds after the last user turn. For most
  templates that is the same string that opens an assistant turn in history,
  but thinking templates diverge there: Qwen3-*-Thinking-2507 opens a
  generation with `<think>\n` and renders a past assistant turn with the
  reasoning already closed (`<think>\n\n</think>\n\n`). A prefix read from
  the history turn then tells the model its thinking is over before it
  started, and the reasoning spills into the answer text.

  Args:
    tokenizer: Tokenizer whose chat template is being parsed.
    messages: The conversation up to and including the last user turn.
    user_prompt: `messages` rendered with `add_generation_prompt=False`.
    history_prefix: The prefix of an assistant turn rendered in history; used
      when the template cannot render a generation prompt.

  Returns:
    The generation prompt, or `history_prefix` when the template does not
    render one (renders nothing after the user turn, does not extend the
    user rendering, or raises).
  """
  try:
    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        # As in the three renders in parse_chat_template, so that hybrid
        # templates (Qwen3) keep their non-thinking prefix. Thinking-only
        # templates (Qwen3-*-Thinking-2507) ignore it and still open with
        # `<think>\n`.
        enable_thinking=False,
        add_generation_prompt=True,
    )
  except Exception as e:  # pylint: disable=broad-except
    print(
        f'WARNING: Cannot render the generation prompt ({e}); using the'
        f' assistant history prefix {history_prefix!r} as model prefix.'
    )
    return history_prefix
  if not rendered.startswith(user_prompt) or rendered == user_prompt:
    print(
        'WARNING: Chat template renders no generation prompt after the user'
        f' turn; using the assistant history prefix {history_prefix!r} as'
        ' model prefix.'
    )
    return history_prefix
  generation_prefix = rendered[len(user_prompt) :]
  if generation_prefix != history_prefix:
    print(
        f'Chat template opens a generation with {generation_prefix!r} but an'
        f' assistant turn in history with {history_prefix!r}; using the'
        ' generation prompt as model prefix. The runtime renders past'
        ' assistant turns from the same prefix.'
    )
  return generation_prefix


def _tokenizer_prepends_bos(tokenizer, chat_template=None) -> bool:
  """Checks whether the model input actually starts with the BOS token.

  A declared `bos_token` does not guarantee the model ever sees it: a
  tokenizer with `add_bos_token: false` declares a BOS that HF-side
  tokenization never prepends, and writing it as `start_token` makes the
  runtime prepend a token the checkpoint never sees in that position. When
  the BOS is also the EOS, the model reads the prompt as a finished document
  and can degenerate into echoing it.

  Two probes cover the ways the model input gets a BOS: plain tokenization
  (covers `add_bos_token: true` and post-processors), and the rendered chat
  template (covers templates that begin with the BOS, e.g. `{{ bos_token }}`
  — the template prefix is stripped in parse_chat_template, or rendered
  empty by the runtime's jinja engine, and restored from `start_token`, so
  such models still need the field).

  Args:
    tokenizer: Tokenizer of the source model.
    chat_template: The jinja chat template being shipped, when it is not
      `tokenizer.chat_template` (e.g. jinja_chat_template_override).

  Returns:
    True if either probe yields the BOS token id first, or if the tokenizer
    cannot be probed (preserving the previous behavior of trusting the
    declared `bos_token`).
  """
  try:
    input_ids = tokenizer('x').input_ids
    bos_token_id = getattr(tokenizer, 'bos_token_id', None)
    if bos_token_id is None and isinstance(tokenizer.bos_token, int):
      bos_token_id = tokenizer.bos_token
    if bos_token_id is None:
      return False
    if len(input_ids) > 0 and input_ids[0] == bos_token_id:
      return True
    chat_template = chat_template or getattr(tokenizer, 'chat_template', None)
    if chat_template:
      rendered = tokenizer.apply_chat_template(
          [{'role': 'user', 'content': 'x'}],
          chat_template=chat_template,
          tokenize=False,
          add_generation_prompt=False,
      )
      input_ids = tokenizer(rendered, add_special_tokens=False).input_ids
      return len(input_ids) > 0 and input_ids[0] == bos_token_id
    return False
  except Exception:  # pylint: disable=broad-except
    return True


_DEFAULT_TOP_P_FALLBACK_K = 50

_KNOWN_THOUGHT_CHANNEL_MARKERS: tuple[tuple[str, str], ...] = (
    ('<think>', '</think>'),
    ('[THINK]', '[/THINK]'),
)

_THINKING_TEMPLATE_HINT_RE = re.compile(
    r'\b(?:enable_thinking|reasoning_content)\b'
)


def _populate_thought_channel(
    tokenizer: Any,
    export_config: exportable_module.ExportableModuleConfig,
    chat_templates: tuple[tuple, tuple, tuple] | str | None,  # pylint: disable=g-bare-generic
    llm_metadata: llm_metadata_pb2.LlmMetadata,
    *,
    original_chat_template: str | None = None,
) -> None:
  """Populates `llm_metadata.channels` with a `thought` channel when applicable.

  Precedence:
  1. Explicit `export_config.thought_channel_start` and
     `export_config.thought_channel_end` (replaces an existing `thought`
     channel or appends one).
  2. Any channels already populated by a model-specific metadata builder.
  3. Automatic detection of known thought markers (`<think>`/`</think>`,
     `[THINK]`/`[/THINK]`) from the bundled jinja template, or from
     `tokenizer.chat_template` and structured prompt parts when
     `use_jinja_template=False`.

  Logs a warning if no channel is declared but the chat template references
  thinking/reasoning variables.
  """
  start = export_config.thought_channel_start
  end = export_config.thought_channel_end
  if start is not None or end is not None:
    if (
        not isinstance(start, str)
        or not isinstance(end, str)
        or not start
        or not end
    ):
      raise ValueError(
          'thought_channel_start and thought_channel_end must both be '
          f'non-empty strings, got start={start!r}, end={end!r}.'
      )
    for existing in llm_metadata.channels:
      if existing.channel_name == 'thought':
        existing.start = start
        existing.end = end
        return
    channel = llm_metadata.channels.add()
    channel.channel_name = 'thought'
    channel.start = start
    channel.end = end
    return

  if llm_metadata.channels:
    return

  if original_chat_template is not None:
    template_source = original_chat_template
  elif isinstance(chat_templates, str):
    template_source = chat_templates
  else:
    template_source = getattr(tokenizer, 'chat_template', None)

  candidate_texts: list[str] = []
  if isinstance(template_source, str):
    candidate_texts.append(template_source)
  if isinstance(chat_templates, tuple):
    for role_parts in chat_templates:
      if isinstance(role_parts, (tuple, list)):
        for part in role_parts:
          if isinstance(part, str) and part:
            candidate_texts.append(part)

  for marker_start, marker_end in _KNOWN_THOUGHT_CHANNEL_MARKERS:
    if any(marker_start in text for text in candidate_texts):
      channel = llm_metadata.channels.add()
      channel.channel_name = 'thought'
      channel.start = marker_start
      channel.end = marker_end
      return

  if isinstance(template_source, str) and _THINKING_TEMPLATE_HINT_RE.search(
      template_source
  ):
    logging.warning(
        'Chat template references thinking/reasoning, but no thought channel'
        ' was declared in LlmMetadata.channels. Pass thought_channel_start and'
        ' thought_channel_end to declare custom markers explicitly.'
    )


def _parse_valid_top_k(value: Any) -> int | None:
  if (
      not isinstance(value, bool)
      and isinstance(value, numbers.Integral)
      and int(value) >= 1
  ):
    return int(value)
  return None


def _parse_valid_top_p(value: Any) -> float | None:
  if (
      not isinstance(value, bool)
      and isinstance(value, numbers.Real)
      and math.isfinite(float(value))
      and 0.0 < float(value) <= 1.0
  ):
    return float(value)
  return None


def _parse_valid_temperature(value: Any) -> float | None:
  if (
      not isinstance(value, bool)
      and isinstance(value, numbers.Real)
      and math.isfinite(float(value))
      and float(value) >= 0.0
  ):
    return float(value)
  return None


def _populate_sampler_params(
    source_model_artifacts: export_lib.SourceModelArtifacts,
    export_config: exportable_module.ExportableModuleConfig,
    gen_config: Any,
    llm_metadata: llm_metadata_pb2.LlmMetadata,
) -> None:
  """Populates `llm_metadata.sampler_params` from CLI flags or `gen_config`."""
  sampler_top_k = export_config.sampler_top_k
  sampler_top_p = export_config.sampler_top_p
  sampler_temperature = export_config.sampler_temperature

  cli_top_k = None
  if sampler_top_k is not None:
    cli_top_k = _parse_valid_top_k(sampler_top_k)
    if cli_top_k is None:
      raise ValueError(
          f'sampler_top_k must be an integer >= 1, got {sampler_top_k!r}'
      )

  cli_top_p = None
  if sampler_top_p is not None:
    cli_top_p = _parse_valid_top_p(sampler_top_p)
    if cli_top_p is None:
      raise ValueError(
          f'sampler_top_p must be a float in (0, 1], got {sampler_top_p!r}'
      )

  cli_temperature = None
  if sampler_temperature is not None:
    cli_temperature = _parse_valid_temperature(sampler_temperature)
    if cli_temperature is None:
      raise ValueError(
          'sampler_temperature must be a finite float >= 0, got'
          f' {sampler_temperature!r}'
      )

  has_custom_sampler = (
      cli_top_k is not None
      or cli_top_p is not None
      or cli_temperature is not None
  )
  orig_gen_cfg = (
      getattr(source_model_artifacts, 'generation_config', None) or gen_config
  )
  raw_do_sample = (
      getattr(orig_gen_cfg, 'do_sample', False) if orig_gen_cfg else False
  )
  do_sample = isinstance(raw_do_sample, bool) and raw_do_sample
  if not (has_custom_sampler or do_sample):
    return

  sampler_params = llm_metadata.sampler_params
  gen_top_k = getattr(orig_gen_cfg, 'top_k', None) if orig_gen_cfg else None
  gen_top_p = getattr(orig_gen_cfg, 'top_p', None) if orig_gen_cfg else None
  gen_temp = (
      getattr(orig_gen_cfg, 'temperature', None) if orig_gen_cfg else None
  )

  if cli_top_k is not None:
    final_top_k = cli_top_k
  elif (
      not isinstance(gen_top_k, bool)
      and isinstance(gen_top_k, numbers.Integral)
      and int(gen_top_k) == 0
  ):
    # In HuggingFace `GenerationConfig`, `top_k=0` disables top-k filtering.
    # Map it to `vocab_size` so `TOP_P` does not silently add a top-k cap.
    text_cfg = getattr(source_model_artifacts, 'text_model_config', None)
    model_cfg = getattr(source_model_artifacts, 'model_config', None)
    vocab_size = getattr(text_cfg, 'vocab_size', None) or getattr(
        model_cfg, 'vocab_size', None
    )
    final_top_k = _parse_valid_top_k(vocab_size)
  else:
    final_top_k = _parse_valid_top_k(gen_top_k)
  final_top_p = (
      cli_top_p if cli_top_p is not None else _parse_valid_top_p(gen_top_p)
  )
  final_temperature = (
      cli_temperature
      if cli_temperature is not None
      else _parse_valid_temperature(gen_temp)
  )

  if final_top_p is not None:
    sampler_params.p = final_top_p
  if final_temperature is not None:
    sampler_params.temperature = final_temperature

  if final_top_k == 1 or final_temperature == 0.0:
    sampler_params.type = sampler_params_pb2.SamplerParameters.GREEDY
    sampler_params.k = 1
  else:
    if final_temperature is None:
      sampler_params.temperature = 1.0
    if final_top_p is not None:
      sampler_params.type = sampler_params_pb2.SamplerParameters.TOP_P
      if final_top_k is not None:
        sampler_params.k = final_top_k
      else:
        logging.warning(
            'Sampler TOP_P has no valid top_k; defaulting sampler_params.k=%d.',
            _DEFAULT_TOP_P_FALLBACK_K,
        )
        sampler_params.k = _DEFAULT_TOP_P_FALLBACK_K
    elif final_top_k is not None:
      sampler_params.type = sampler_params_pb2.SamplerParameters.TOP_K
      sampler_params.k = final_top_k
    else:
      logging.warning(
          'Sampler has no top_k or top_p; defaulting to TOP_P with'
          ' k=%d, p=1.0.',
          _DEFAULT_TOP_P_FALLBACK_K,
      )
      sampler_params.type = sampler_params_pb2.SamplerParameters.TOP_P
      sampler_params.k = _DEFAULT_TOP_P_FALLBACK_K
      sampler_params.p = 1.0


def _template_formats_tool_declarations(tokenizer, chat_template) -> bool:
  """Checks whether the chat template renders tool declarations by itself.

  LiteRT-LM's FunctionGemma data processor formats tools in one of two
  places. By default it renders every declaration in C++ and hands the
  template the finished strings; with `use_template_for_fc_format` it hands
  the template the tool dicts (tool calls and tool responses follow the same
  switch). A template only works with the matching mode: the HF FunctionGemma
  chat template reads `tool['function']['name']`, so given the pre-rendered
  strings it fails to render any prompt that declares tools, while a
  `{{ tool | trim }}` template needs those strings.

  The check looks for FunctionGemma's declaration syntax
  (`declaration:<name>{...}`), so it is only meant for FunctionGemma: a
  template that renders the tool dict in any other shape returns False.

  Args:
    tokenizer: Tokenizer of the source model.
    chat_template: The jinja chat template being bundled, as written (before
      any rewrite for the runtime's jinja engine).

  Returns:
    True if the template renders an FC declaration from a tool dict; False if
    it does not, or if the tokenizer cannot render the template with tools
    (preserving the previous metadata, with a warning).
  """
  tool = {
      'type': 'function',
      'function': {
          'name': 'probe_tool',
          'description': '',
          # The HF FunctionGemma template reads `required` without a default.
          'parameters': {'type': 'object', 'properties': {}, 'required': []},
      },
  }
  try:
    rendered = tokenizer.apply_chat_template(
        [{'role': 'user', 'content': 'x'}],
        tools=[tool],
        chat_template=chat_template,
        tokenize=False,
        add_generation_prompt=False,
    )
  except Exception as e:  # pylint: disable=broad-except
    logging.warning(
        'Not setting use_template_for_fc_format: the chat template failed to'
        ' render a probe tool (%r).',
        e,
    )
    return False
  return 'declaration:probe_tool' in rendered


def build_llm_metadata(
    source_model_artifacts: export_lib.SourceModelArtifacts,
    export_config: exportable_module.ExportableModuleConfig,
    chat_templates: tuple[tuple, tuple, tuple] | str,  # pylint: disable=g-bare-generic,
    exported_model_artifacts: export_lib.ExportedModelArtifacts,
    litert_lm_model_type_override: str | None = None,
):
  """Builds LLM metadata."""
  model = source_model_artifacts.model
  if hasattr(model, 'get_text_model'):
    model = model.get_text_model()
  tokenizer = source_model_artifacts.tokenizer
  context_length = export_config.cache_length

  llm_metadata = llm_metadata_pb2.LlmMetadata()

  if (
      hasattr(tokenizer, 'bos_token')
      and tokenizer.bos_token
      and _tokenizer_prepends_bos(
          tokenizer,
          chat_templates if isinstance(chat_templates, str) else None,
      )
  ):
    if isinstance(tokenizer.bos_token, int):
      llm_metadata.start_token.token_ids.ids.append(tokenizer.bos_token)
    elif isinstance(tokenizer.bos_token, str):
      llm_metadata.start_token.token_str = tokenizer.bos_token
    else:
      llm_metadata.start_token.token_str = str(tokenizer.bos_token)

  pad_token = getattr(tokenizer, 'pad_token', None)
  pad_token_id = getattr(tokenizer, 'pad_token_id', None)
  if pad_token:
    if isinstance(pad_token, int):
      llm_metadata.pad_token.token_ids.ids.append(pad_token)
    elif isinstance(pad_token, str):
      llm_metadata.pad_token.token_str = pad_token
    else:
      llm_metadata.pad_token.token_str = str(pad_token)
  elif pad_token_id is not None:
    if isinstance(pad_token_id, int):
      llm_metadata.pad_token.token_ids.ids.append(pad_token_id)
    elif isinstance(pad_token_id, str):
      llm_metadata.pad_token.token_str = pad_token_id

  stop_tokens = set()
  gen_config = getattr(model, 'generation_config', None)
  has_eos_token_id = False
  if gen_config:
    if hasattr(gen_config, 'eos_token_id'):
      has_eos_token_id = True
      if isinstance(gen_config.eos_token_id, int):
        stop_tokens.add(gen_config.eos_token_id)
      elif isinstance(gen_config.eos_token_id, list):
        for token_id in gen_config.eos_token_id:
          stop_tokens.add(token_id)
  if (
      not has_eos_token_id
      and hasattr(tokenizer, 'eos_token')
      and tokenizer.eos_token
  ):
    stop_tokens.add(tokenizer.eos_token)

  if isinstance(chat_templates, tuple):
    _, _, model_prompt_parts = chat_templates
    if model_prompt_parts[1]:
      stop_tokens.add(model_prompt_parts[1])
  else:
    parsed_templates = parse_chat_template(tokenizer)
    if parsed_templates is not None:
      _, _, model_prompt_parts = parsed_templates
      if model_prompt_parts[1]:
        stop_tokens.add(model_prompt_parts[1])

  expanded_stop_tokens = set()
  for stop_token in stop_tokens:
    if isinstance(stop_token, str):
      expanded_stop_tokens.add(stop_token)
      # Generates punctuation-prefixed variations to handle SentencePiece
      # greedy token merging.
      for prefix in _STOP_TOKEN_PREFIXES:
        expanded_stop_tokens.add(prefix + stop_token)
    else:
      expanded_stop_tokens.add(stop_token)

  # Sorted, because set order follows the per-process string hash seed and
  # would make two exports of the same model differ.
  for stop_token in sorted(
      expanded_stop_tokens, key=lambda t: (isinstance(t, str), str(t))
  ):
    if isinstance(stop_token, int):
      tu = llm_metadata.stop_tokens.add()
      tu.token_ids.ids.append(stop_token)
    elif isinstance(stop_token, str):
      tu = llm_metadata.stop_tokens.add()
      tu.token_str = stop_token

  _populate_sampler_params(
      source_model_artifacts, export_config, gen_config, llm_metadata
  )

  if gen_config and getattr(gen_config, 'suppress_tokens', None):
    suppress_tokens = gen_config.suppress_tokens
    for s_token in suppress_tokens:
      llm_metadata.suppress_tokens.ids.append(s_token)

  # Kept for the FunctionGemma probe, which renders with HF jinja2: the block
  # below rewrites the template for the runtime's jinja engine.
  original_chat_template = (
      chat_templates if isinstance(chat_templates, str) else None
  )
  if chat_templates is not None:
    if isinstance(chat_templates, str):
      if export_config.experimental_transpile_chat_template_for_minijinja:
        chat_templates = transpile_lib.transpile_jinja2(chat_templates)
      chat_templates = re.sub(
          r'\{%-?\s*(?:end)?generation\s*-?%\}', '', chat_templates
      )
      chat_templates = re.sub(
          r'\.get\(\s*([\'\"][^\'\"]+[\'\"])\s*\)', r'[\1]', chat_templates
      )
      llm_metadata.jinja_prompt_template = chat_templates
    else:
      sys_prompt_parts, user_prompt_parts, model_prompt_parts = chat_templates
      pairs = []
      if sys_prompt_parts[0] is not None:
        pairs.append((sys_prompt_parts, llm_metadata.prompt_templates.system))
      if user_prompt_parts[0] is not None:
        pairs.append((user_prompt_parts, llm_metadata.prompt_templates.user))
      if model_prompt_parts[0] is not None:
        pairs.append((model_prompt_parts, llm_metadata.prompt_templates.model))
      for pts, fld in pairs:
        fld.prefix = pts[0]
        fld.suffix = pts[1]

  llm_metadata.max_num_tokens = context_length
  if export_config.llm_metadata_max_num_tokens_override:
    llm_metadata.max_num_tokens = (
        export_config.llm_metadata_max_num_tokens_override
    )

  model_cfg = getattr(model, 'config', source_model_artifacts.model_config)
  text_cfg = getattr(model_cfg, 'text_config', model_cfg)
  model_type = (
      litert_lm_model_type_override
      or getattr(text_cfg, 'model_type', getattr(model_cfg, 'model_type', ''))
  )

  if litert_lm_model_type_override:
    ext = extension_lib.resolve_model_extension(
        litert_lm_model_type_override, export_config
    )
  else:
    ext = extension_lib.resolve_model_extension(model_cfg, export_config)
  ext_model_type_proto = (
      ext.get_llm_model_type_proto(model_cfg, export_config)
      if ext is not None
      else None
  )
  if ext_model_type_proto is not None:
    llm_metadata.llm_model_type.CopyFrom(ext_model_type_proto)
  else:
    match (model_type):
      case 'qwen3' | 'qwen3_text' | 'qwen3_asr':
        llm_metadata.llm_model_type.CopyFrom(
            llm_model_type_pb2.LlmModelType(qwen3=llm_model_type_pb2.Qwen3())
        )
      case 'qwen2' | 'qwen2p5':
        llm_metadata.llm_model_type.CopyFrom(
            llm_model_type_pb2.LlmModelType(
                qwen2p5=llm_model_type_pb2.Qwen2p5()
            )
        )
      case 'lfm2' | 'lfm2_vl':
        llm_metadata.llm_model_type.CopyFrom(
            llm_model_type_pb2.LlmModelType(lfm2=llm_model_type_pb2.Lfm2())
        )
      case 'gemma3' | 'gemma3_text':
        llm_metadata.llm_model_type.CopyFrom(
            llm_model_type_pb2.LlmModelType(gemma3=llm_model_type_pb2.Gemma3())
        )
      case 'function_gemma':
        function_gemma = llm_model_type_pb2.FunctionGemma()
        use_template_for_fc_format = (
            export_config.function_gemma_use_template_for_fc_format
        )
        source = 'override'
        if use_template_for_fc_format is None and original_chat_template:
          # Pair the bundled jinja template with the tool format it expects.
          use_template_for_fc_format = _template_formats_tool_declarations(
              tokenizer, original_chat_template
          )
          source = 'probe'
        if use_template_for_fc_format is not None:
          function_gemma.use_template_for_fc_format = use_template_for_fc_format
          logging.info(
              'FunctionGemma use_template_for_fc_format=%s (%s)',
              use_template_for_fc_format,
              source,
          )
        llm_metadata.llm_model_type.CopyFrom(
            llm_model_type_pb2.LlmModelType(function_gemma=function_gemma)
        )
      case 'gemma3n':
        llm_metadata.llm_model_type.CopyFrom(
            llm_model_type_pb2.LlmModelType(
                gemma3n=llm_model_type_pb2.Gemma3N()
            )
        )
      case 'gemma4' | 'gemma4_text':
        llm_metadata.llm_model_type.CopyFrom(
            llm_model_type_pb2.LlmModelType(gemma4=llm_model_type_pb2.Gemma4())
        )
      case _:
        llm_metadata.llm_model_type.CopyFrom(
            llm_model_type_pb2.LlmModelType(
                generic_model=llm_model_type_pb2.GenericModel()
            )
        )

  # Model specific metadata builders.
  if not litert_lm_model_type_override:
    metadata_builder = metadata_builder_lib.get_metadata_builder(
        model_cfg, export_config  # pyrefly: ignore[bad-argument-type]
    )
    llm_metadata = metadata_builder(
        source_model_artifacts,
        export_config,
        exported_model_artifacts,
        llm_metadata,
    )
  # Check thinking channel is properly set up.
  _populate_thought_channel(
      tokenizer,
      export_config,
      chat_templates,
      llm_metadata,
      original_chat_template=original_chat_template,
  )

  return llm_metadata


_IMAGE_GEN_TFLITE_MODEL_TYPES = {
    'text_encoder': 'tf_lite_text_encoder',
    'text_encoder_0': 'tf_lite_text_encoder_0',
    'text_encoder_1': 'tf_lite_text_encoder_1',
    'text_encoder_2': 'tf_lite_text_encoder_2',
    'dit': 'tf_lite_image_denoiser',
    'dit_initial': 'tf_lite_diffusion_transformer_initial',
    'dit_double_block_0': 'tf_lite_diffusion_transformer_double_block_0',
    'dit_double_block_1': 'tf_lite_diffusion_transformer_double_block_1',
    'dit_single_block_0': 'tf_lite_diffusion_transformer_single_block_0',
    'dit_single_block_1': 'tf_lite_diffusion_transformer_single_block_1',
    'dit_single_block_2': 'tf_lite_diffusion_transformer_single_block_2',
    'dit_single_block_3': 'tf_lite_diffusion_transformer_single_block_3',
    'dit_final': 'tf_lite_diffusion_transformer_final',
    'vae_decoder': 'tf_lite_image_decoder',
    'vae_encoder': 'tf_lite_image_encoder',
}


def package_image_gen_model(
    source_model_artifacts: export_lib.SourceModelArtifacts,
    export_config: exportable_module.ExportableModuleConfig,
    exported_model_artifacts: export_lib.ExportedModelArtifacts,
) -> export_lib.ExportedModelArtifacts:
  """Packs exported ImageGen submodels and metadata into a .litertlm file."""
  work_dir = export_config.work_dir or export_config.output_dir
  output_dir = export_config.output_dir or export_config.work_dir
  tokenizer_model_path = (
      export_config.tokenizer_path_override
      or exported_model_artifacts.tokenizer_model_path
  )

  image_gen_model = source_model_artifacts.model
  image_gen_metadata = image_gen_model.get_image_gen_metadata(export_config)
  image_gen_metadata_path = os.path.join(work_dir, 'image_gen_metadata.pb')  # pyrefly: ignore[no-matching-overload]
  with open(image_gen_metadata_path, 'wb') as f:
    f.write(image_gen_metadata.SerializeToString())

  builder = litertlm_builder.LitertLmFileBuilder()
  builder.add_system_metadata(
      litertlm_builder.Metadata(
          key='Authors',
          value='ODML',
          dtype=litertlm_builder.DType.STRING,
      )
  )
  builder.add_text2image_metadata(image_gen_metadata_path)
  if tokenizer_model_path:
    if tokenizer_model_path.endswith('.json'):
      builder.add_hf_tokenizer(tokenizer_model_path)
    else:
      builder.add_sentencepiece_tokenizer(tokenizer_model_path)

  ext = extension_lib.resolve_model_extension(
      source_model_artifacts.model_config, export_config
  )
  section_types = dict(_IMAGE_GEN_TFLITE_MODEL_TYPES)
  if ext is not None:
    section_types.update(ext.get_litert_lm_section_types())

  if exported_model_artifacts.additional_model_paths:
    for (
        name,
        submodel_path,
    ) in exported_model_artifacts.additional_model_paths.items():
      if name in section_types:
        builder.add_tflite_model(
            submodel_path,
            section_types[name],
        )
      elif submodel_path.endswith('.bin'):
        builder.add_generic_binary_data(
            submodel_path,
            additional_metadata=[
                litertlm_builder.Metadata(
                    key='name',
                    value=name,
                    dtype=litertlm_builder.DType.STRING,
                )
            ],
        )
      else:
        raise ValueError(f'Unsupported ImageGen model component: {name}')

  return _build_litert_lm_file(
      builder, export_config, exported_model_artifacts, output_dir, work_dir
  )


def _build_litert_lm_file(
    builder: litertlm_builder.LitertLmFileBuilder,
    export_config: exportable_module.ExportableModuleConfig,
    exported_model_artifacts: export_lib.ExportedModelArtifacts,
    output_dir: str | None,
    work_dir: str | None,
) -> export_lib.ExportedModelArtifacts:
  """Writes `model.litertlm` into `output_dir` and returns updated artifacts."""
  model_path = os.path.join(output_dir, 'model.litertlm')  # pyrefly: ignore[no-matching-overload]
  with open(model_path, 'wb') as f:
    if export_config.externalize_weights:
      build_kwargs = {}
      if export_config.externalize_moe_weights:
        # Only passed when set so that older litert-lm-builder releases without
        # this option keep working with the default.
        build_kwargs['moe_weights_in_model_graph'] = False
      builder.build(
          f,
          weights_in_model_graph=False,
          externalization_work_dir=(
              os.path.join(work_dir, 'externalize_weights')
              if work_dir
              else None
          ),
          **build_kwargs,
      )
    else:
      # Set the weight placement explicitly instead of relying on the default
      # of `build`, which depends on the litert-lm-builder version.
      builder.build(f, weights_in_model_graph=True)
  return dataclasses.replace(
      exported_model_artifacts,
      litert_lm_model_path=model_path,
  )


def package_speech2text_model(
    source_model_artifacts: export_lib.SourceModelArtifacts,
    export_config: exportable_module.ExportableModuleConfig,
    exported_model_artifacts: export_lib.ExportedModelArtifacts,
) -> export_lib.ExportedModelArtifacts:
  """Packs a standalone ASR model, its metadata and tokenizer into .litertlm."""
  if speech2text_metadata_pb2 is None or not hasattr(
      litertlm_builder.LitertLmFileBuilder, 'add_speech2text_metadata'
  ):
    raise ImportError(
        'litert_lm_builder does not support Speech2TextMetadata packaging yet; '
        'please upgrade litert-lm-builder or pass bundle_litert_lm=False.'
    )
  work_dir = export_config.work_dir or export_config.output_dir
  output_dir = export_config.output_dir or export_config.work_dir
  tokenizer_model_path = (
      export_config.tokenizer_path_override
      or exported_model_artifacts.tokenizer_model_path
  )

  asr_model = source_model_artifacts.model
  speech2text_metadata = asr_model.get_speech2text_metadata(export_config)
  speech2text_metadata_path = os.path.join(work_dir, 'speech2text_metadata.pb')  # pyrefly: ignore[no-matching-overload]
  with open(speech2text_metadata_path, 'wb') as f:
    f.write(speech2text_metadata.SerializeToString())

  builder = litertlm_builder.LitertLmFileBuilder()
  builder.add_system_metadata(
      litertlm_builder.Metadata(
          key='Authors',
          value='ODML',
          dtype=litertlm_builder.DType.STRING,
      )
  )
  builder.add_speech2text_metadata(speech2text_metadata_path)
  if tokenizer_model_path:
    if tokenizer_model_path.endswith('.json'):
      builder.add_hf_tokenizer(tokenizer_model_path)
    else:
      builder.add_sentencepiece_tokenizer(tokenizer_model_path)

  speech_exportables = model_ext_exportables.get_speech_exportables(
      source_model_artifacts.model_config, export_config
  )
  tflite_model_type = (
      speech2text_metadata_pb2.Speech2TextMetadata.TF_LITE_ENCODER_DECODER
      if len(speech_exportables) > 1
      else speech2text_metadata_pb2.Speech2TextMetadata.TF_LITE_AUDIO_ENCODER
  )
  builder.add_tflite_model(
      exported_model_artifacts.prefill_decode_model_path,  # pyrefly: ignore[bad-argument-type]
      tflite_model_type,
  )

  return _build_litert_lm_file(
      builder, export_config, exported_model_artifacts, output_dir, work_dir
  )


_ANY2ANY_TFLITE_MODEL_TYPES: dict[str, str] = {
    'text_embedder': 'tf_lite_text_embedder',
    'vision_encoder': 'tf_lite_vision_encoder',
    'audio_encoder': 'tf_lite_audio_encoder',
    'llm_backbone': 'tf_lite_llm_backbone',
    'tts_projector': 'tf_lite_tts_projector',
    'tts_decoder': 'tf_lite_tts_decoder',
    'audio_vocoder': 'tf_lite_audio_vocoder',
}


def package_any2any_model(
    source_model_artifacts: export_lib.SourceModelArtifacts,
    export_config: exportable_module.ExportableModuleConfig,
    exported_model_artifacts: export_lib.ExportedModelArtifacts,
) -> export_lib.ExportedModelArtifacts:
  """Packs exported Any2Any submodels and metadata into a .litertlm file."""
  work_dir = export_config.work_dir or export_config.output_dir
  output_dir = export_config.output_dir or export_config.work_dir
  tokenizer_model_path = (
      export_config.tokenizer_path_override
      or exported_model_artifacts.tokenizer_model_path
  )

  any2any_model = source_model_artifacts.model
  any2any_metadata = any2any_model.get_any2any_metadata(export_config)
  any2any_metadata_path = os.path.join(work_dir, 'any2any_metadata.pb')  # pyrefly: ignore[no-matching-overload]
  with open(any2any_metadata_path, 'wb') as f:
    f.write(any2any_metadata.SerializeToString())

  builder = litertlm_builder.LitertLmFileBuilder()
  builder.add_system_metadata(
      litertlm_builder.Metadata(
          key='Authors',
          value='ODML',
          dtype=litertlm_builder.DType.STRING,
      )
  )
  builder.add_any2any_metadata(any2any_metadata_path)
  if tokenizer_model_path:
    if tokenizer_model_path.endswith('.json'):
      builder.add_hf_tokenizer(tokenizer_model_path)
    else:
      builder.add_sentencepiece_tokenizer(tokenizer_model_path)

  ext = extension_lib.resolve_model_extension(
      source_model_artifacts.model_config, export_config
  )
  section_types = dict(_ANY2ANY_TFLITE_MODEL_TYPES)
  if ext is not None:
    section_types.update(ext.get_litert_lm_section_types())

  if exported_model_artifacts.additional_model_paths:
    for (
        name,
        submodel_path,
    ) in exported_model_artifacts.additional_model_paths.items():
      if name in section_types:
        builder.add_tflite_model(
            submodel_path,
            section_types[name],
        )
      elif submodel_path.endswith('.bin'):
        builder.add_generic_binary_data(
            submodel_path,
            additional_metadata=[
                litertlm_builder.Metadata(
                    key='name',
                    value=name,
                    dtype=litertlm_builder.DType.STRING,
                )
            ],
        )
      else:
        raise ValueError(f'Unsupported Any2Any model component: {name}')

  return _build_litert_lm_file(
      builder, export_config, exported_model_artifacts, output_dir, work_dir
  )


_PBTEXT_SUFFIXES = ('.pbtext', '.pbtxt', '.textproto', '.txtpb', '.textpb')

DEFAULT_LITERT_LM_MODELS_REF = 'main'
LITERT_LM_MODELS_REF_ENV_VAR = 'LITERT_LM_MODELS_REF'
_COMMIT_SHA = re.compile(r'^[0-9a-f]{7,40}$')
_CANONICAL_LITERT_LM_METADATA_RELPATHS = {
    'qwen3': 'qwen3/LlmMetadataProto.pbtext',
    'qwen2_5': 'qwen2_5/LlmMetadataProto.pbtext',
    'qwen3_5': 'qwen3_5/LlmMetadataProto.pbtext',
    'lfm2': 'lfm2/LlmMetadataProto.pbtext',
    'minicpm5': 'minicpm5/LlmMetadataProto.pbtext',
    'gemma4': 'gemma4/LlmMetadataProto.pbtext',
    'gemma4_12b': 'gemma4/LlmMetadataProto_12b.pbtext',
    'gemma4_26b_31b': 'gemma4/LlmMetadataProto_26b_31b.pbtext',
    'inkling2': 'inkling2/LlmMetadataProto.pbtext',
}
CANONICAL_LITERT_LM_FAMILIES = frozenset(
    _CANONICAL_LITERT_LM_METADATA_RELPATHS
)

_RAW_URL_TEMPLATE = (
    'https://raw.githubusercontent.com/google-ai-edge/LiteRT-LM/'
    '{ref}/models/{relpath}'
)
_CACHE_SUBDIR = os.path.join('litert-torch', 'litert_lm_models')
_LEGACY_CLI_CACHE_SUBDIR = os.path.join('litert-cli', 'litert_lm_models')


def _default_cache_root() -> pathlib.Path:
  xdg = os.environ.get('XDG_CACHE_HOME')
  return pathlib.Path(xdg) if xdg else (pathlib.Path.home() / '.cache')


def fetch_canonical_metadata(
    family: str,
    *,
    ref: str | None = None,
    cache_dir: pathlib.Path | str | None = None,
) -> pathlib.Path:
  """Returns the local path to canonical `<family>` metadata, fetching if needed.

  A commit SHA ref is served from the local cache once fetched. Moving refs
  such as `main` are fetched on every call; the cached copy is used when the
  fetch fails (e.g. offline).

  Args:
    family: LiteRT-LM model family key (e.g. `'qwen3'`, `'gemma4_12b'`).
    ref: LiteRT-LM git ref; defaults to `LITERT_LM_MODELS_REF` or `'main'`.
    cache_dir: Optional directory override for cached `.pbtext` files.

  Returns:
    Path to the local `.pbtext` file.

  Raises:
    RuntimeError: If the config cannot be fetched and is not cached.
  """
  resolved_ref = (
      ref
      or os.environ.get(LITERT_LM_MODELS_REF_ENV_VAR)
      or DEFAULT_LITERT_LM_MODELS_REF
  )
  cache_root = _default_cache_root()
  resolved_cache_dir = (
      pathlib.Path(cache_dir)
      if cache_dir is not None
      else (cache_root / _CACHE_SUBDIR)
  )
  cached = resolved_cache_dir / resolved_ref / f'{family}.pbtext'
  legacy_cached = (
      cache_root / _LEGACY_CLI_CACHE_SUBDIR / resolved_ref / f'{family}.pbtext'
      if cache_dir is None
      else None
  )
  if _COMMIT_SHA.match(resolved_ref):
    if cached.is_file():
      return cached
    if legacy_cached is not None and legacy_cached.is_file():
      return legacy_cached

  relpath = _CANONICAL_LITERT_LM_METADATA_RELPATHS.get(
      family, f'{family}/LlmMetadataProto.pbtext'
  )
  url = _RAW_URL_TEMPLATE.format(ref=resolved_ref, relpath=relpath)
  try:
    req = urllib.request.Request(
        url, headers={'User-Agent': 'litert-torch'}
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
      data = resp.read()
  except (urllib.error.URLError, OSError, TimeoutError) as exc:
    if cached.is_file():
      return cached
    if legacy_cached is not None and legacy_cached.is_file():
      return legacy_cached
    raise RuntimeError(
        f"Could not fetch canonical LiteRT-LM config for '{family}' from {url}:"
        f' {exc}'
    ) from exc

  try:
    cached.parent.mkdir(parents=True, exist_ok=True)
    tmp = cached.with_suffix('.pbtext.tmp')
    tmp.write_bytes(data)
    tmp.replace(cached)
  except OSError as exc:
    raise RuntimeError(
        f'Fetched {url} but could not write cache file {cached}: {exc}'
    ) from exc
  return cached


def _parse_llm_metadata_override_file(
    filepath: str,
    llm_metadata: llm_metadata_pb2.LlmMetadata,
    *,
    allow_unknown_field: bool = False,
) -> None:
  """Parses a textproto or binary `LlmMetadata` file into `llm_metadata`."""
  with open(filepath, 'rb') as f:
    raw = f.read()
  text_parse_error = None
  if not override_is_binary_only(filepath):
    try:
      text_format.Parse(
          raw.decode('utf-8'),
          llm_metadata,
          allow_unknown_field=allow_unknown_field,
      )
      return
    except UnicodeDecodeError:
      if filepath.endswith(_PBTEXT_SUFFIXES):
        raise
    except text_format.ParseError as e:
      if filepath.endswith(_PBTEXT_SUFFIXES):
        raise
      text_parse_error = e
      llm_metadata.Clear()
  try:
    llm_metadata.ParseFromString(raw)
  except message.DecodeError as e:
    if text_parse_error is not None:
      raise text_parse_error from e
    raise ValueError(
        f'Failed to parse LlmMetadata from {filepath}: {e}'
    ) from e


def override_is_binary_only(filepath: str) -> bool:
  """Returns True when `filepath` explicitly ends with `.pb`."""
  return filepath.endswith('.pb')


def _resolve_llm_metadata_override_path(
    override: str,
    export_config: exportable_module.ExportableModuleConfig,
    work_dir: str | None,
) -> str | None:
  """Returns the `LlmMetadata` override path, syncing `max_num_tokens`."""
  if not override or override.lower() == 'none':
    return None
  target_dir = work_dir or export_config.output_dir or '.'
  max_num_tokens = (
      export_config.llm_metadata_max_num_tokens_override
      or export_config.cache_length
  )
  llm_metadata = llm_metadata_pb2.LlmMetadata()
  if os.path.exists(override):
    _parse_llm_metadata_override_file(override, llm_metadata)
  elif override in CANONICAL_LITERT_LM_FAMILIES:
    try:
      canonical_path = fetch_canonical_metadata(override)
    except RuntimeError as exc:
      print(
          f'Warning: {exc}\n'
          'Falling back to the metadata generated by export_hf.'
      )
      return None
    _parse_llm_metadata_override_file(
        str(canonical_path), llm_metadata, allow_unknown_field=True
    )
  elif override.endswith((*_PBTEXT_SUFFIXES, '.pb')) or (
      ':' not in override and '{' not in override
  ):
    raise FileNotFoundError(f'LlmMetadata override file not found: {override}')
  else:
    text_format.Parse(override, llm_metadata)
  llm_metadata.max_num_tokens = max_num_tokens
  out_path = os.path.join(target_dir, 'llm_metadata.pb')
  with open(out_path, 'wb') as f:
    f.write(llm_metadata.SerializeToString())
  return out_path


def _resolve_chat_templates(
    tokenizer,
    export_config: exportable_module.ExportableModuleConfig,
    *,
    use_jinja_template: bool,
):
  """Resolves the chat template string or parsed prompt template tuples."""
  if export_config.jinja_chat_template_override:
    if os.path.exists(export_config.jinja_chat_template_override):
      with open(export_config.jinja_chat_template_override, 'rt') as f:
        return f.read()
    try:
      # pylint: disable=g-import-not-at-top
      import huggingface_hub
    except ImportError as e:
      raise ImportError(
          'Please install huggingface_hub to use remote chat template.'
      ) from e
    repo_id = export_config.jinja_chat_template_override
    filename = 'chat_template.jinja'
    try:
      chat_templates_path = huggingface_hub.hf_hub_download(
          repo_id=repo_id, filename=filename
      )
      with open(chat_templates_path, 'rt') as f:
        return f.read()
    except (
        huggingface_hub.utils.EntryNotFoundError,
        huggingface_hub.utils.HfHubHTTPError,
        OSError,
        ValueError,
    ) as exc:
      print(
          'Warning: Could not download remote chat template from'
          f" '{repo_id}/{filename}': {exc}\n"
          "Falling back to the tokenizer's chat template."
      )
  if use_jinja_template:
    return getattr(tokenizer, 'chat_template', '')
  return parse_chat_template(tokenizer)


def get_prefill_decode_prefer_activation_type(
    model_config: Any,
    export_config: exportable_module.ExportableModuleConfig,
) -> str | None:
  """Returns the `prefer_activation_type` of the prefill/decode section.

  A registered `ModelExtension` can override it via
  `get_prefill_decode_prefer_activation_type`; otherwise fp16 exports use
  `'fp32_fp16'` and fp32 exports leave it unset.

  Args:
    model_config: Loaded model config.
    export_config: Active export config.

  Returns:
    The LiteRT-LM `prefer_activation_type` string, or `None` if unset.
  """
  ext = extension_lib.resolve_model_extension(model_config, export_config)
  if ext is not None:
    override = ext.get_prefill_decode_prefer_activation_type(
        model_config, export_config
    )
    if override is not None:
      return override
  return 'fp32_fp16' if export_config.experimental_use_fp16 else None


@progress.task('Package model')
def package_model(
    source_model_artifacts: export_lib.SourceModelArtifacts,
    export_config: exportable_module.ExportableModuleConfig,
    exported_model_artifacts: export_lib.ExportedModelArtifacts,
):
  """Packs models to LiteRT LM."""
  if export_config.task == export_lib.ExportTask.TEXT_TO_IMAGE:
    return package_image_gen_model(
        source_model_artifacts,
        export_config,
        exported_model_artifacts,
    )
  if export_config.task == export_lib.ExportTask.ANY_TO_ANY:
    return package_any2any_model(
        source_model_artifacts,
        export_config,
        exported_model_artifacts,
    )
  if (
      export_config.task == export_lib.ExportTask.AUTOMATIC_SPEECH_RECOGNITION
      and not export_config.export_audio_encoder
  ):
    return package_speech2text_model(
        source_model_artifacts,
        export_config,
        exported_model_artifacts,
    )
  work_dir = export_config.work_dir
  output_dir = export_config.output_dir
  use_jinja_template = export_config.use_jinja_template
  litert_lm_model_type_override = export_config.litert_lm_model_type_override
  tokenizer = source_model_artifacts.tokenizer
  tokenizer_model_path = exported_model_artifacts.tokenizer_model_path
  if export_config.tokenizer_path_override:
    tokenizer_model_path = export_config.tokenizer_path_override
  override = export_config.litert_lm_llm_metadata_override
  llm_metadata_path = None
  canonical_fallback = False
  if override and str(override).lower() != 'none':
    llm_metadata_path = _resolve_llm_metadata_override_path(
        override, export_config, work_dir
    )
    if llm_metadata_path is None:
      canonical_fallback = True
  if llm_metadata_path is None:
    chat_templates = _resolve_chat_templates(
        tokenizer,
        export_config,
        use_jinja_template=use_jinja_template and not canonical_fallback,
    )
    if not chat_templates:
      print('WARNING: Chat template is not found. Using empty template.')
    llm_metadata = build_llm_metadata(
        source_model_artifacts,
        export_config,
        chat_templates,
        exported_model_artifacts,
        litert_lm_model_type_override,
    )
    llm_metadata_path = os.path.join(work_dir, 'llm_metadata.pb')  # pyrefly: ignore[no-matching-overload]
    with open(llm_metadata_path, 'wb') as f:
      f.write(llm_metadata.SerializeToString())

  model_cfg = getattr(
      source_model_artifacts.model,
      'config',
      source_model_artifacts.model_config,
  )
  executor_metadata_builder = (
      metadata_builder_lib.get_executor_metadata_builder(
          model_cfg, export_config
      )
  )
  if executor_metadata_builder:
    executor_metadata = executor_metadata_builder(
        source_model_artifacts,
        export_config,
        exported_model_artifacts,
    )
    executor_metadata_path = os.path.join(work_dir, 'executor_metadata.pb')  # pyrefly: ignore[no-matching-overload]
    with open(executor_metadata_path, 'wb') as f:
      f.write(executor_metadata.SerializeToString())
  else:
    executor_metadata_path = None

  builder = litertlm_builder.LitertLmFileBuilder()
  builder.add_system_metadata(
      litertlm_builder.Metadata(
          key='Authors',
          value='ODML',
          dtype=litertlm_builder.DType.STRING,
      )
  )
  builder.add_llm_metadata(llm_metadata_path)
  if executor_metadata_path:
    builder.add_executor_metadata(executor_metadata_path)
  assert (
      tokenizer_model_path is not None
  ), 'Exported tokenizer model path is not found.'
  if tokenizer_model_path.endswith('.json'):
    builder.add_hf_tokenizer(tokenizer_model_path)
  else:
    builder.add_sentencepiece_tokenizer(tokenizer_model_path)
  builder.add_tflite_model(
      exported_model_artifacts.prefill_decode_model_path,  # pyrefly: ignore[bad-argument-type]
      llm_metadata_pb2.LlmMetadata.TF_LITE_PREFILL_DECODE,
      prefer_activation_type=get_prefill_decode_prefer_activation_type(
          model_cfg, export_config
      ),
  )
  if exported_model_artifacts.embedder_model_path:
    builder.add_tflite_model(
        exported_model_artifacts.embedder_model_path,
        llm_metadata_pb2.LlmMetadata.TF_LITE_EMBEDDER,
    )
  if exported_model_artifacts.vision_encoder_model_path:
    builder.add_tflite_model(
        exported_model_artifacts.vision_encoder_model_path,
        llm_metadata_pb2.LlmMetadata.TF_LITE_VISION_ENCODER,
    )
  if exported_model_artifacts.vision_adapter_model_path:
    builder.add_tflite_model(
        exported_model_artifacts.vision_adapter_model_path,
        llm_metadata_pb2.LlmMetadata.TF_LITE_VISION_ADAPTER,
    )
  if exported_model_artifacts.eoi_model_path:
    builder.add_tflite_model(
        exported_model_artifacts.eoi_model_path,
        llm_metadata_pb2.LlmMetadata.TF_LITE_END_OF_VISION,
    )
  if exported_model_artifacts.audio_encoder_model_path:
    builder.add_tflite_model(
        exported_model_artifacts.audio_encoder_model_path,
        llm_metadata_pb2.LlmMetadata.TF_LITE_AUDIO_ENCODER_HW,
    )
  if exported_model_artifacts.audio_adapter_model_path:
    builder.add_tflite_model(
        exported_model_artifacts.audio_adapter_model_path,
        llm_metadata_pb2.LlmMetadata.TF_LITE_AUDIO_ADAPTER,
    )
  if exported_model_artifacts.eoa_model_path:
    builder.add_tflite_model(
        exported_model_artifacts.eoa_model_path,
        llm_metadata_pb2.LlmMetadata.TF_LITE_END_OF_AUDIO,
    )
  if exported_model_artifacts.auxiliary_model_path:
    builder.add_tflite_model(
        exported_model_artifacts.auxiliary_model_path,
        llm_metadata_pb2.LlmMetadata.TF_LITE_AUX,
    )
  if exported_model_artifacts.additional_model_paths:
    ext = extension_lib.resolve_model_extension(model_cfg, export_config)
    ext_section_types = (
        ext.get_litert_lm_section_types() if ext is not None else {}
    )
    for (
        name,
        model_path,
    ) in exported_model_artifacts.additional_model_paths.items():
      if name in ext_section_types:
        model_type = ext_section_types[name]
      elif name == 'per_layer_embedder':
        model_type = llm_metadata_pb2.LlmMetadata.TF_LITE_PER_LAYER_EMBEDDER
      else:
        raise ValueError(f'Unsupported additional model type: {name}')
      builder.add_tflite_model(
          model_path,
          model_type,
      )
  return _build_litert_lm_file(
      builder, export_config, exported_model_artifacts, output_dir, work_dir
  )
