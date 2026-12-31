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
"""Tests for litert_lm_builder."""

import io
import os
import types
from unittest import mock
import urllib.error
from absl.testing import absltest
from absl.testing import parameterized
from litert_torch.generative.export_hf.core import export_lib
from litert_torch.generative.export_hf.core import exportable_module
from litert_torch.generative.export_hf.core import litert_lm_builder
import litert_lm_builder as litertlm_builder
import transformers

_EMPTY_CHAT_TEMPLATES = ((None, None), (None, None), (None, None))


class _FakeEncoding:

  def __init__(self, input_ids):
    self.input_ids = input_ids


class _FakeTokenizer:
  """Minimal tokenizer stub for start_token gating tests."""

  def __init__(
      self,
      bos_token,
      bos_token_id,
      prepends_bos,
      eos_token="</s>",
      template_carries_bos=None,
  ):
    self.bos_token = bos_token
    self.bos_token_id = bos_token_id
    self.eos_token = eos_token
    # None: no chat template. True/False: template present, starting with the
    # BOS or not (like the OLMo-2 `{{ bos_token }}...` vs granite templates).
    self.chat_template = None
    if template_carries_bos is not None:
      prefix = "{{ bos_token }}" if template_carries_bos else ""
      self.chat_template = prefix + "<|user|>{{ content }}"
    self._prepends_bos = prepends_bos

  def __call__(self, text, add_special_tokens=True):
    ids = []
    if add_special_tokens and self._prepends_bos:
      ids.append(self.bos_token_id)
    if isinstance(self.bos_token, str) and text.startswith(self.bos_token):
      ids.append(self.bos_token_id)
    ids.extend([7, 8])
    return _FakeEncoding(ids)

  def apply_chat_template(
      self,
      messages,
      chat_template=None,
      tokenize=False,
      add_generation_prompt=False,
  ):
    template = (
        chat_template if chat_template is not None else self.chat_template
    )
    rendered = template.replace("{{ bos_token }}", str(self.bos_token))
    return rendered.replace("{{ content }}", messages[0]["content"])


class _UnprobeableTokenizer:
  """Tokenizer that cannot be called, e.g. a non-HF tokenizer."""

  def __init__(self, bos_token, eos_token="</s>"):
    self.bos_token = bos_token
    self.eos_token = eos_token
    self.chat_template = None


class _FakeChatMlTokenizer:
  """ChatML tokenizer stub whose assistant opener depends on the render mode.

  Thinking templates render an assistant turn differently in history and at
  generation time: Qwen3-*-Thinking-2507 opens a generation with `<think>\n`
  but renders a past turn with the reasoning closed (`<think>\n\n</think>\n\n`).
  `history_opener` / `generation_opener` reproduce that shape.
  `thinking_generation_opener` is what a hybrid template (Qwen3) opens a
  generation with when `enable_thinking` is not False; by default the stub
  ignores `enable_thinking`, like a thinking-only template.
  """

  bos_token = None
  eos_token = "<|im_end|>"

  def __init__(
      self,
      history_opener="",
      generation_opener=None,
      renders_generation_prompt=True,
      thinking_generation_opener=None,
  ):
    self.chat_template = "<jinja>"  # Present; the stub renders in Python.
    self._history_opener = history_opener
    self._generation_opener = (
        history_opener if generation_opener is None else generation_opener
    )
    self._thinking_generation_opener = (
        self._generation_opener
        if thinking_generation_opener is None
        else thinking_generation_opener
    )
    self._renders_generation_prompt = renders_generation_prompt

  def apply_chat_template(
      self,
      messages,
      tokenize=False,
      add_generation_prompt=False,
      enable_thinking=None,
      **kwargs,
  ):
    del tokenize, kwargs
    rendered = ""
    for message in messages:
      opener = self._history_opener if message["role"] == "assistant" else ""
      rendered += (
          f"<|im_start|>{message['role']}\n{opener}{message['content']}"
          "<|im_end|>\n"
      )
    if add_generation_prompt and self._renders_generation_prompt:
      # Like Qwen3, thinking is on unless enable_thinking is False.
      generation_opener = (
          self._generation_opener
          if enable_thinking is False
          else self._thinking_generation_opener
      )
      rendered += f"<|im_start|>assistant\n{generation_opener}"
    return rendered


class _RaisingOnGenerationPromptTokenizer(_FakeChatMlTokenizer):
  """Template that fails to render with add_generation_prompt=True."""

  def apply_chat_template(self, messages, add_generation_prompt=False, **kw):
    if add_generation_prompt:
      raise ValueError("add_generation_prompt is not supported")
    return super().apply_chat_template(messages, **kw)


class _FakeModel:
  generation_config = None


def _build_llm_metadata(
    tokenizer,
    chat_templates=_EMPTY_CHAT_TEMPLATES,
    litert_lm_model_type_override="generic",
    transpile_chat_template=False,
    function_gemma_use_template_for_fc_format=None,
):
  return litert_lm_builder.build_llm_metadata(
      source_model_artifacts=export_lib.SourceModelArtifacts(
          model=_FakeModel(),
          model_config=None,
          text_model_config=None,
          tokenizer=tokenizer,
      ),
      export_config=exportable_module.ExportableModuleConfig(
          model="test-model",
          experimental_transpile_chat_template_for_minijinja=(
              transpile_chat_template
          ),
          function_gemma_use_template_for_fc_format=(
              function_gemma_use_template_for_fc_format
          ),
      ),
      chat_templates=chat_templates,
      exported_model_artifacts=export_lib.ExportedModelArtifacts(),
      litert_lm_model_type_override=litert_lm_model_type_override,
  )


# The two shapes of FunctionGemma chat template. The HF one formats each tool
# declaration itself from the tool dict; LiteRT-LM's
# `google-function-gemma.jinja` prints declarations the runtime already
# rendered.
_DICT_TOOLS_TEMPLATE = "declaration:{{ tool['function']['name'] }}"
_STRING_TOOLS_TEMPLATE = "{{ tool | trim }}"


class _FakeFunctionGemmaTokenizer:
  """FunctionGemma tokenizer stub; renders the template shape it is given."""

  bos_token = None
  eos_token = "<end_of_turn>"

  def __init__(self, chat_template):
    self.chat_template = chat_template

  def apply_chat_template(
      self,
      messages,
      tools=None,
      chat_template=None,
      tokenize=False,
      add_generation_prompt=False,
  ):
    del tokenize, add_generation_prompt
    template = (
        chat_template if chat_template is not None else self.chat_template
    )
    rendered = ""
    for tool in tools or []:
      if template == _DICT_TOOLS_TEMPLATE:
        declaration = f"declaration:{tool['function']['name']}{{}}"
      else:
        declaration = str(tool).strip()
      rendered += (
          f"<start_function_declaration>{declaration}"
          "<end_function_declaration>"
      )
    for message in messages:
      rendered += (
          f"<start_of_turn>{message['role']}\n{message['content']}"
          "<end_of_turn>\n"
      )
    return rendered


# The HF FunctionGemma chat template: a verbatim copy of
# runtime/components/testdata/google-function-gemma-hf.jinja in
# google-ai-edge/LiteRT-LM at commit d3bcc69cbb3f.
# pylint: disable=line-too-long
_HF_FUNCTION_GEMMA_TEMPLATE = r"""{# --- MACRO DEFINITION --- #}
{% macro format_parameters(properties, required) -%}
    {%- set standard_keys = ['description', 'type', 'properties', 'required', 'nullable'] -%}
    {%- set ns = namespace(found_first=false) -%}
    {%- for key, value in properties.items() -%}
        {%- if key not in standard_keys -%}
            {%- if ns.found_first %},{% endif -%}
            {%- set ns.found_first = true -%}
            {{- key }}:{description:<escape>{{ value['description'] }}<escape>,nullable:{{ 'false' if key in required else 'true' }},type:<escape>{{ value['type'] | upper }}<escape>
            {%- if value['type'] | upper == 'STRING' -%}
                {%- if value['enum'] is not none -%}
                    ,enum:{{ format_argument(value['enum']) }}
                {%- endif -%}
            {%- elif value['type'] | upper == 'OBJECT' -%}
                ,properties:{
                {%- if value['properties'] is defined and value['properties'] is mapping -%}
                    {{- format_parameters(value['properties'], value['required'] | default([])) -}}
                {%- elif value is mapping -%}
                    {{- format_parameters(value, value['required'] | default([])) -}}
                {%- endif -%}
                },required:[
                {%- for item in value['required'] | default([]) -%}
                    <escape>{{- item -}}<escape>
                    {%- if not loop.last %},{% endif -%}
                {%- endfor -%}
                ]
            {%- elif value['type'] | upper == 'ARRAY' -%}
                {%- if value['items'] is mapping and value['items'] -%}
                    ,items:{
                    {%- set ns_items = namespace(found_first=false) -%}
                    {%- for item_key, item_value in value['items'].items() -%}
                        {%- if item_value is not none -%}
                            {%- if ns_items.found_first %},{% endif -%}
                            {%- set ns_items.found_first = true -%}
                            {%- if item_key == 'properties' -%}
                                properties:{
                                {%- if item_value is mapping -%}
                                    {{- format_parameters(item_value, value['items']['required'] | default([])) -}}
                                {%- endif -%}
                                }
                            {%- elif item_key == 'required' -%}
                                required:[
                                {%- for req_item in item_value -%}
                                    <escape>{{- req_item -}}<escape>
                                    {%- if not loop.last %},{% endif -%}
                                {%- endfor -%}
                                ]
                            {%- elif item_key == 'type' -%}
                                type:<escape>{{ item_value | upper }}<escape>
                            {%- else -%}
                                {{ item_key }}:{{ item_value }}
                            {%- endif -%}
                        {%- endif -%}
                    {%- endfor -%}
                    }
                {%- endif -%}
            {%- endif -%}
            }
        {%- endif -%}
    {%- endfor -%}
{%- endmacro %}
{% macro format_function_declaration(tool_data) -%}
declaration:{{- tool_data['function']['name'] -}}
{description:<escape>{{- tool_data['function']['description'] -}}
<escape>,parameters:{properties:{
{{- format_parameters(tool_data['function']['parameters']['properties'], tool_data['function']['parameters']['required']) -}}},required:[
{%- for item in tool_data['function']['parameters']['required'] -%}
<escape>{{- item -}}<escape>
{%- if not loop.last %},{% endif -%}
{%- endfor -%} ],type:<escape>{{ tool_data['function']['parameters']['type'] | upper }}<escape>}}
{%- endmacro %}
{% macro format_argument(argument) -%}
{%- if argument is string -%}
    {{- '<escape>' + argument + '<escape>' -}}
{%- elif argument is boolean -%}
    {%- if argument -%}
        {{- '<escape>true<escape>' -}}
    {%- else -%}
        {{- '<escape>false<escape>' -}}
    {%- endif -%}
{%- elif argument is mapping -%}
    {{- '{' -}}
    {%- set ns = namespace(found_first=false) -%}
    {%- for key, value in argument.items() -%}
        {%- if ns.found_first %},{% endif -%}
        {%- set ns.found_first = true -%}
        {{- '<escape>' + key + '<escape>' -}}:{{- format_argument(value) -}}
    {%- endfor -%}
    {{- '}' -}}
{%- elif argument is sequence -%}
    {{- '[' -}}
    {%- for item in argument -%}
        {{- format_argument(item) -}}
        {%- if not loop.last %},{% endif -%}
    {%- endfor -%}
    {{- ']' -}}
{%- else -%}
    {{- argument -}}
{%- endif -%}
{%- endmacro %}
{{ bos_token }}
{%- set ns = namespace(prev_message_type=None) -%}
{#- Tool Declarations -#}
{%- set loop_messages = messages -%}
{%- if tools or (messages and (messages[0]['role'] == 'system' or messages[0]['role'] == 'developer')) -%}
    {{- '<start_of_turn>developer
' -}}
    {%- if messages and (messages[0]['role'] == 'system' or messages[0]['role'] == 'developer') -%}
        {%- if messages[0]['content'] is string -%}
            {{- messages[0]['content'] | trim -}}
        {%- elif messages[0]['content'] is sequence -%}
            {%- for item in messages[0]['content'] -%}
                {%- if item['type'] == 'text' -%}
                    {{- item['text'] | trim -}}
                {%- endif -%}
            {%- endfor -%}
        {%- endif -%}
        {%- set loop_messages = messages[1:] -%}
    {%- endif -%}
    {%- for tool in tools %}
        {{- '<start_function_declaration>' -}}
        {{- format_function_declaration(tool) | trim }}
        {{- '<end_function_declaration>' -}}
    {%- endfor %}
    {{- '<end_of_turn>
'}}
{%- endif %}
{#- Loop through messages. -#}
{%- for message in loop_messages -%}
    {%- if (message['role'] == 'assistant') -%}
        {#- Rename "assistant" to "model". -#}
        {%- set role = "model" -%}
    {%- else -%}
        {%- set role = message['role'] -%}
    {%- endif -%}
    {%- if role != 'tool' -%}
        {%- if ns.prev_message_type == 'tool_call' -%}
            {{ raise_exception("Tool call must be followed by a tool response.") }}
        {%- endif -%}
        {%- if ns.prev_message_type != 'tool_response' -%}
            {{- '<start_of_turn>' + role + '
'}}
        {%- endif -%}
        {%- set ns.prev_message_type = None -%}
        {%- if 'content' in message and message['content'] is not none -%}
            {%- if message['content'] is string -%}
                {{ message['content'] | trim }}
            {%- elif message['content'] is sequence -%}
                {%- for item in message['content'] -%}
                    {%- if item['type'] == 'image' -%}
                        {{ '<start_of_image>' }}
                    {%- elif item['type'] == 'text' -%}
                        {{ item['text'] | trim }}
                    {%- endif -%}
                {%- endfor -%}
            {%- else -%}
                {{ raise_exception("Invalid content type in user/assistant message") }}
            {%- endif -%}
            {%- set ns.prev_message_type = 'content' -%}
        {%- endif -%}
        {%- if 'tool_calls' in message and message['tool_calls'] and message['tool_calls'] is iterable -%}
            {#- Tool Calls -#}
            {%- for tool_call in message['tool_calls'] -%}
                {% set function = tool_call['function'] %}
                {{-  '<start_function_call>call:' + function['name'] + '{' -}}
                {%- if 'arguments' in function -%}
                    {%- if function['arguments'] is mapping -%}
                        {%- set ns = namespace(found_first=false) -%}
                        {%- for key, value in function['arguments'].items() -%}
                            {%- if ns.found_first %},{% endif -%}
                            {%- set ns.found_first = true -%}
                            {{- key -}}:{{- format_argument(value) -}}
                        {%- endfor -%}
                    {%- elif function['arguments'] is string -%}
                        {# This handles string-JSON, just in case #}
                    {{ function['arguments'] }}
                    {%- endif %}
                    {{- '}<end_function_call>' -}}
                {%- endif -%}
            {%- endfor -%}
            {%- if loop.last -%}
                {{ '<start_function_response>' }}
            {%- endif -%}
            {%- set ns.prev_message_type = 'tool_call' -%}
        {%- endif -%}
    {%- else -%}
        {#- Tool Responses -#}
        {%- if 'content' in message and message['content'] is not none -%}
            {%- if message['content'] is mapping -%}
                {%- if 'name' in message['content'] and 'response' in message['content'] -%}
                    {{ '<start_function_response>response:' + message['content']['name'] | trim + '{' }}
                    {%- set response_ns = namespace(found_first=false) -%}
                    {%- for key, value in message['content']['response'].items() -%}
                        {%- if response_ns.found_first %},{% endif -%}
                        {%- set response_ns.found_first = true -%}
                        {{- key -}}:{{- format_argument(value) -}}
                    {%- endfor -%}
                    {{- '}<end_function_response>' -}}
                {%- else -%}
                    {{ raise_exception("Invalid tool response mapping: must contain 'name' and 'response' keys.") }}
                {%- endif -%}
            {%- elif message['content'] is string -%}
                {{ '<start_function_response>' + message['content'] | trim + '<end_function_response>' }}
            {%- elif message['content'] is sequence -%}
                {%- for item in message['content'] -%}
                    {%- if item is mapping -%}
                        {%- if 'name' in item and 'response' in item -%}
                            {{ '<start_function_response>response:' + item['name'] | trim + '{' }}
                            {%- set response_ns = namespace(found_first=false) -%}
                            {%- for key, value in item['response'].items() -%}
                                {%- if response_ns.found_first %},{% endif -%}
                                {%- set response_ns.found_first = true -%}
                                {{- key -}}:{{- format_argument(value) -}}
                            {%- endfor -%}
                            {{- '}<end_function_response>' -}}
                        {%- else -%}
                            {{ raise_exception("Invalid tool response mapping in sequence: must contain 'name' and 'response' keys.") }}
                        {%- endif -%}
                    {%- elif item is string -%}
                    {{ '<start_function_response>' + item | trim + '<end_function_response>' }}
                    {%- else -%}
                        {{ raise_exception("Invalid item type in tool response sequence: must be mapping or string.") }}
                    {%- endif -%}
                {%- endfor -%}
            {%- else -%}
                {{ raise_exception("Invalid content type in tool message") }}
            {%- endif -%}
        {%- endif -%}
        {%- set ns.prev_message_type = 'tool_response' -%}
    {%- endif -%}
    {%- if ns.prev_message_type not in ['tool_call', 'tool_response'] -%}
        {{ '<end_of_turn>
' }}
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {%- if ns.prev_message_type != 'tool_response' -%}
        {{- '<start_of_turn>model\n' -}}
    {%- endif -%}
{%- endif -%}"""
# pylint: enable=line-too-long


class _HfTemplateTokenizer(transformers.PreTrainedTokenizer):
  """A transformers tokenizer with no vocabulary, for rendering templates.

  Its `apply_chat_template(..., tokenize=False)` is transformers' own, so the
  template renders the way it does for the source model's tokenizer.
  """

  def get_vocab(self):
    return {}


class TokenizerPrependsBosTest(parameterized.TestCase):

  def test_true_when_bos_is_prepended(self):
    tokenizer = _FakeTokenizer(
        bos_token="<s>", bos_token_id=1, prepends_bos=True
    )
    self.assertTrue(litert_lm_builder._tokenizer_prepends_bos(tokenizer))

  def test_false_when_declared_bos_is_not_prepended(self):
    # add_bos_token: false checkpoints (e.g. granite-4.1) declare a BOS that
    # tokenization never prepends.
    tokenizer = _FakeTokenizer(
        bos_token="<|end_of_text|>",
        bos_token_id=100257,
        prepends_bos=False,
        eos_token="<|end_of_text|>",
    )
    self.assertFalse(litert_lm_builder._tokenizer_prepends_bos(tokenizer))

  def test_true_when_chat_template_carries_the_bos(self):
    # OLMo-2-style: tokenization never prepends the BOS, but the chat
    # template begins with `{{ bos_token }}`. parse_chat_template strips that
    # prefix on the assumption start_token restores it, so it must be kept.
    tokenizer = _FakeTokenizer(
        bos_token="<|endoftext|>",
        bos_token_id=100257,
        prepends_bos=False,
        eos_token="<|endoftext|>",
        template_carries_bos=True,
    )
    self.assertTrue(litert_lm_builder._tokenizer_prepends_bos(tokenizer))

  def test_false_when_chat_template_does_not_carry_the_bos(self):
    tokenizer = _FakeTokenizer(
        bos_token="<|end_of_text|>",
        bos_token_id=100257,
        prepends_bos=False,
        eos_token="<|end_of_text|>",
        template_carries_bos=False,
    )
    self.assertFalse(litert_lm_builder._tokenizer_prepends_bos(tokenizer))

  def test_true_when_shipped_template_carries_the_bos(self):
    # jinja_chat_template_override case: the shipped template is not the
    # tokenizer's own (which may not exist), so the gate must probe the
    # template that is actually packaged.
    tokenizer = _FakeTokenizer(
        bos_token="<|endoftext|>",
        bos_token_id=100257,
        prepends_bos=False,
        eos_token="<|endoftext|>",
    )
    self.assertTrue(
        litert_lm_builder._tokenizer_prepends_bos(
            tokenizer, "{{ bos_token }}<|user|>{{ content }}"
        )
    )
    self.assertFalse(
        litert_lm_builder._tokenizer_prepends_bos(
            tokenizer, "<|user|>{{ content }}"
        )
    )

  def test_false_when_bos_token_id_is_unresolvable(self):
    tokenizer = _FakeTokenizer(
        bos_token="<s>", bos_token_id=None, prepends_bos=False
    )
    self.assertFalse(litert_lm_builder._tokenizer_prepends_bos(tokenizer))

  def test_int_bos_token_used_as_id_when_id_attribute_is_missing(self):
    class _IntBosTokenizer:
      bos_token = 5
      eos_token = "</s>"

      def __call__(self, text):
        return _FakeEncoding([5, 7, 8])

    self.assertTrue(
        litert_lm_builder._tokenizer_prepends_bos(_IntBosTokenizer())
    )

  def test_true_when_tokenizer_cannot_be_probed(self):
    # Preserves the previous behavior for tokenizers we cannot call.
    self.assertTrue(
        litert_lm_builder._tokenizer_prepends_bos(
            _UnprobeableTokenizer(bos_token="<s>")
        )
    )


class BuildLlmMetadataFunctionGemmaTest(parameterized.TestCase):

  def _function_gemma(self, tokenizer, chat_templates, fc_format_override=None):
    llm_metadata = _build_llm_metadata(
        tokenizer,
        chat_templates=chat_templates,
        litert_lm_model_type_override="function_gemma",
        function_gemma_use_template_for_fc_format=fc_format_override,
    )
    self.assertTrue(llm_metadata.llm_model_type.HasField("function_gemma"))
    return llm_metadata.llm_model_type.function_gemma

  def test_template_formats_fc_when_it_renders_declarations(self):
    # The runtime formats tool declarations in C++ by default and hands the
    # template strings. A bundled template that reads the tool dict (the HF
    # FunctionGemma template) then fails to render any prompt with tools, so
    # it must be paired with use_template_for_fc_format.
    tokenizer = _FakeFunctionGemmaTokenizer(_DICT_TOOLS_TEMPLATE)
    function_gemma = self._function_gemma(tokenizer, _DICT_TOOLS_TEMPLATE)
    self.assertTrue(function_gemma.use_template_for_fc_format)

  def test_runtime_formats_fc_when_template_prints_tools(self):
    # `{{ tool | trim }}` templates need the declarations the runtime
    # rendered; the probe tool's name shows up in the output either way.
    tokenizer = _FakeFunctionGemmaTokenizer(_STRING_TOOLS_TEMPLATE)
    function_gemma = self._function_gemma(tokenizer, _STRING_TOOLS_TEMPLATE)
    self.assertFalse(function_gemma.use_template_for_fc_format)

  @parameterized.named_parameters(
      ("override_true", True, False, True, "override"),
      ("override_false", False, True, False, "override"),
      ("probe_true", None, True, True, "probe"),
      ("probe_false", None, False, False, "probe"),
  )
  def test_fc_format_resolution_and_log(
      self, override, probe_result, expected_value, expected_source
  ):
    tokenizer = _FakeFunctionGemmaTokenizer(_DICT_TOOLS_TEMPLATE)
    with mock.patch.object(
        litert_lm_builder,
        "_template_formats_tool_declarations",
        return_value=probe_result,
    ) as probe:
      with self.assertLogs(level="INFO") as logs:
        function_gemma = self._function_gemma(
            tokenizer, _DICT_TOOLS_TEMPLATE, fc_format_override=override
        )
    if override is None:
      probe.assert_called_once_with(tokenizer, _DICT_TOOLS_TEMPLATE)
    else:
      probe.assert_not_called()
    self.assertEqual(function_gemma.use_template_for_fc_format, expected_value)
    self.assertEqual(
        [record.getMessage() for record in logs.records],
        [
            f"FunctionGemma use_template_for_fc_format={expected_value}"
            f" ({expected_source})"
        ],
    )

  @parameterized.named_parameters(
      ("dict_tools_override", _STRING_TOOLS_TEMPLATE, _DICT_TOOLS_TEMPLATE),
      ("string_tools_override", _DICT_TOOLS_TEMPLATE, _STRING_TOOLS_TEMPLATE),
  )
  def test_fc_format_follows_the_bundled_jinja_template(
      self, tokenizer_template, bundled_template
  ):
    # jinja_chat_template_override case: the bundled template is not the
    # tokenizer's own, and the bundled one is what the runtime renders.
    tokenizer = _FakeFunctionGemmaTokenizer(tokenizer_template)
    function_gemma = self._function_gemma(tokenizer, bundled_template)
    self.assertEqual(
        function_gemma.use_template_for_fc_format,
        bundled_template == _DICT_TOOLS_TEMPLATE,
    )

  def test_runtime_formats_fc_without_a_jinja_template(self):
    # prompt_templates (prefix/suffix) path: the runtime falls back to its
    # own template, which expects pre-rendered declarations.
    tokenizer = _FakeFunctionGemmaTokenizer(_DICT_TOOLS_TEMPLATE)
    function_gemma = self._function_gemma(tokenizer, _EMPTY_CHAT_TEMPLATES)
    self.assertFalse(function_gemma.use_template_for_fc_format)

  def test_runtime_formats_fc_when_template_cannot_render_tools(self):
    # _FakeTokenizer.apply_chat_template takes no `tools`; a tokenizer that
    # cannot be probed keeps the previous metadata and says why.
    tokenizer = _FakeTokenizer(
        bos_token=None, bos_token_id=None, prepends_bos=False
    )
    with self.assertLogs(level="WARNING") as logs:
      function_gemma = self._function_gemma(tokenizer, "<|user|>{{ content }}")
    self.assertFalse(function_gemma.use_template_for_fc_format)
    warning = "\n".join(logs.output)
    self.assertIn("use_template_for_fc_format", warning)
    self.assertIn("unexpected keyword argument 'tools'", warning)

  def test_hf_template_formats_fc(self):
    tokenizer = _HfTemplateTokenizer(chat_template=_HF_FUNCTION_GEMMA_TEMPLATE)
    self.assertTrue(
        litert_lm_builder._template_formats_tool_declarations(
            tokenizer, _HF_FUNCTION_GEMMA_TEMPLATE
        )
    )

  def test_template_formats_fc_when_it_reads_required(self):
    # Like the HF template, this one reads the tool's `required` list without
    # a default; `tojson` fails on a missing one unless the probe sets it.
    template = (
        "{% for tool in tools %}declaration:{{ tool['function']['name'] }}"
        "{{ tool['function']['parameters']['required'] | tojson }}"
        "{% endfor %}"
    )
    tokenizer = _HfTemplateTokenizer(chat_template=template)
    self.assertTrue(
        litert_lm_builder._template_formats_tool_declarations(
            tokenizer, template
        )
    )

  def test_fc_format_probes_the_template_before_the_minijinja_rewrite(self):
    # The minijinja transpile turns `.split()` into a `split` filter, which
    # jinja2 does not have, so the probe renders the template as written.
    template = (
        "{% for tool in tools %}declaration:{{ tool['function']['name'] }}"
        "{% endfor %}{{ messages[0]['content'].split() | join(' ') }}"
    )
    llm_metadata = _build_llm_metadata(
        _HfTemplateTokenizer(chat_template=template),
        chat_templates=template,
        litert_lm_model_type_override="function_gemma",
        transpile_chat_template=True,
    )
    self.assertIn("| split", llm_metadata.jinja_prompt_template)
    self.assertTrue(
        llm_metadata.llm_model_type.function_gemma.use_template_for_fc_format
    )


class BuildLlmMetadataStartTokenTest(parameterized.TestCase):

  def test_no_start_token_when_bos_is_not_prepended(self):
    # Regression test for https://github.com/google-ai-edge/litert-torch/issues/1194:
    # a bos == eos checkpoint with add_bos_token: false must not get a
    # start_token, otherwise the runtime prepends the EOS to the first turn.
    tokenizer = _FakeTokenizer(
        bos_token="<|end_of_text|>",
        bos_token_id=100257,
        prepends_bos=False,
        eos_token="<|end_of_text|>",
    )
    llm_metadata = _build_llm_metadata(tokenizer)
    self.assertFalse(llm_metadata.HasField("start_token"))

  def test_start_token_written_when_bos_is_prepended(self):
    tokenizer = _FakeTokenizer(
        bos_token="<s>", bos_token_id=1, prepends_bos=True
    )
    llm_metadata = _build_llm_metadata(tokenizer)
    self.assertEqual(llm_metadata.start_token.token_str, "<s>")

  def test_start_token_written_when_chat_template_carries_the_bos(self):
    tokenizer = _FakeTokenizer(
        bos_token="<|endoftext|>",
        bos_token_id=100257,
        prepends_bos=False,
        eos_token="<|endoftext|>",
        template_carries_bos=True,
    )
    llm_metadata = _build_llm_metadata(tokenizer)
    self.assertEqual(llm_metadata.start_token.token_str, "<|endoftext|>")

  def test_start_token_follows_the_shipped_jinja_template(self):
    # A tokenizer with no template of its own, packaged with an override
    # template: the BOS must follow the template actually shipped.
    tokenizer = _FakeTokenizer(
        bos_token="<|endoftext|>",
        bos_token_id=100257,
        prepends_bos=False,
        eos_token="<|endoftext|>",
    )
    with_bos = _build_llm_metadata(
        tokenizer, chat_templates="{{ bos_token }}<|user|>{{ content }}"
    )
    self.assertEqual(with_bos.start_token.token_str, "<|endoftext|>")
    without_bos = _build_llm_metadata(
        tokenizer, chat_templates="<|user|>{{ content }}"
    )
    self.assertFalse(without_bos.HasField("start_token"))

  def test_start_token_written_when_tokenizer_cannot_be_probed(self):
    llm_metadata = _build_llm_metadata(_UnprobeableTokenizer(bos_token="<s>"))
    self.assertEqual(llm_metadata.start_token.token_str, "<s>")

  def test_no_start_token_when_bos_token_is_missing(self):
    tokenizer = _FakeTokenizer(
        bos_token=None, bos_token_id=None, prepends_bos=False
    )
    llm_metadata = _build_llm_metadata(tokenizer)
    self.assertFalse(llm_metadata.HasField("start_token"))

  def test_build_llm_metadata_qwen3_asr_model_type(self):
    class _FakeConfig:
      model_type = "qwen3_asr"
      text_config = types.SimpleNamespace(model_type="qwen3")
    class _FakeAsrModel:
      config = _FakeConfig()
      generation_config = None
    tokenizer = _FakeTokenizer(bos_token=None, bos_token_id=None, prepends_bos=False)
    source_artifacts = export_lib.SourceModelArtifacts(
        model=_FakeAsrModel(),
        model_config=_FakeConfig(),  # pyrefly: ignore[bad-argument-type]
        text_model_config=_FakeConfig.text_config,  # pyrefly: ignore[bad-argument-type]
        tokenizer=tokenizer,
    )
    export_config = exportable_module.ExportableModuleConfig(
        model="dummy",
        task=export_lib.exportable_module_config.ExportTask.AUTOMATIC_SPEECH_RECOGNITION,
    )
    exported_artifacts = export_lib.ExportedModelArtifacts()
    metadata = litert_lm_builder.build_llm_metadata(
        source_artifacts, export_config, "", exported_artifacts
    )
    self.assertTrue(metadata.llm_model_type.HasField("qwen3"))

  @parameterized.named_parameters(
      ("gemma3_text", "gemma3_text", "gemma3"),
      ("gemma4_text", "gemma4_text", "gemma4"),
      ("qwen3_text", "qwen3_text", "qwen3"),
      ("qwen3_5", "qwen3_5", "qwen3"),
      ("qwen3_5_text", "qwen3_5_text", "qwen3"),
      ("lfm2", "lfm2", "lfm2"),
      ("lfm2_vl", "lfm2_vl", "lfm2"),
  )
  def test_build_llm_metadata_model_types(self, model_type, expected_field):
    class _FakeConfig:
      pass

    _FakeConfig.model_type = model_type

    class _FakeModelWithConfig:
      config = _FakeConfig()
      generation_config = None

    tokenizer = _FakeTokenizer(
        bos_token=None, bos_token_id=None, prepends_bos=False
    )
    source_artifacts = export_lib.SourceModelArtifacts(
        model=_FakeModelWithConfig(),
        model_config=_FakeConfig(),  # pyrefly: ignore[bad-argument-type]
        text_model_config=_FakeConfig(),  # pyrefly: ignore[bad-argument-type]
        tokenizer=tokenizer,
    )
    export_config = exportable_module.ExportableModuleConfig(
        model="dummy",
    )
    exported_artifacts = export_lib.ExportedModelArtifacts()
    metadata = litert_lm_builder.build_llm_metadata(
        source_artifacts, export_config, "", exported_artifacts
    )
    self.assertTrue(metadata.llm_model_type.HasField(expected_field))

  def test_build_llm_metadata_sanitizes_jinja_generation_and_dict_get(self):
    tokenizer = _FakeTokenizer(
        bos_token=None, bos_token_id=None, prepends_bos=False
    )
    raw_template = (
        "{%- generation -%}{%- if message.get('content') -%}"
        '{{- message.get("content") -}}{%- endif -%}{%- endgeneration -%}'
    )
    metadata = _build_llm_metadata(tokenizer, chat_templates=raw_template)
    self.assertNotIn("generation", metadata.jinja_prompt_template)
    self.assertNotIn(".get(", metadata.jinja_prompt_template)
    self.assertIn("message['content']", metadata.jinja_prompt_template)
    self.assertIn('message["content"]', metadata.jinja_prompt_template)

  @parameterized.named_parameters(
      (
          "pbtext_file",
          "custom_metadata.pbtext",
          b"max_num_tokens: 128\nllm_model_type { qwen3 {} }\n",
      ),
      (
          "pbtxt_file",
          "custom_metadata.pbtxt",
          b"max_num_tokens: 128\nllm_model_type { qwen3 {} }\n",
      ),
      (
          "textpb_file",
          "custom_metadata.textpb",
          b"max_num_tokens: 128\nllm_model_type { qwen3 {} }\n",
      ),
      (
          "extensionless_file",
          "custom_metadata",
          b"max_num_tokens: 128\nllm_model_type { qwen3 {} }\n",
      ),
      (
          "binary_pb_file",
          "custom_metadata.pb",
          litert_lm_builder.llm_metadata_pb2.LlmMetadata(
              max_num_tokens=128,
              llm_model_type={"qwen3": {}},
          ).SerializeToString(),
      ),
      (
          "inline_colon",
          None,
          "max_num_tokens: 128\nllm_model_type { qwen3 {} }",
      ),
      ("inline_braces_only", None, "llm_model_type { qwen3 {} }"),
  )
  def test_package_model_syncs_max_num_tokens_in_pbtext_override(
      self, filename, override_content
  ):
    temp_dir = self.create_tempdir().full_path
    prefill_decode_path = os.path.join(temp_dir, "prefill_decode.tflite")
    tok_path = os.path.join(temp_dir, "tokenizer.json")
    for p, content in [
        (prefill_decode_path, b"TFL3_PREFILL_DECODE"),
        (tok_path, b'{"version": "1.0"}'),
    ]:
      with open(p, "wb") as f:
        f.write(content)
    if filename is not None:
      override = os.path.join(temp_dir, filename)
      with open(override, "wb") as f:
        f.write(override_content)
    else:
      override = override_content

    fake_config = types.SimpleNamespace(model_type="qwen3", num_hidden_layers=2)
    source_artifacts = export_lib.SourceModelArtifacts(
        model=_FakeModel(),  # pyrefly: ignore[bad-argument-type]
        model_config=fake_config,  # pyrefly: ignore[bad-argument-type]
        text_model_config=fake_config,  # pyrefly: ignore[bad-argument-type]
        tokenizer=_FakeTokenizer(
            bos_token=None, bos_token_id=None, prepends_bos=False
        ),
    )
    export_config = exportable_module.ExportableModuleConfig(
        model="test-model",
        output_dir=temp_dir,
        work_dir=temp_dir,
        cache_length=32771,
        llm_metadata_max_num_tokens_override=4096,
        litert_lm_llm_metadata_override=override,
    )
    exported_artifacts = export_lib.ExportedModelArtifacts(
        prefill_decode_model_path=prefill_decode_path,
        tokenizer_model_path=tok_path,
    )
    litert_lm_builder.package_model(
        source_artifacts, export_config, exported_artifacts
    )
    rewritten = os.path.join(temp_dir, "llm_metadata.pb")
    self.assertTrue(os.path.exists(rewritten))
    parsed = litert_lm_builder.llm_metadata_pb2.LlmMetadata()
    with open(rewritten, "rb") as f:
      parsed.ParseFromString(f.read())
    self.assertEqual(parsed.max_num_tokens, 4096)
    self.assertTrue(parsed.llm_model_type.HasField("qwen3"))

  def test_resolve_llm_metadata_override_missing_file_raises(self):
    temp_dir = self.create_tempdir().full_path
    export_config = exportable_module.ExportableModuleConfig(
        model="test-model",
        output_dir=temp_dir,
        work_dir=temp_dir,
    )
    with self.assertRaises(FileNotFoundError):
      litert_lm_builder._resolve_llm_metadata_override_path(
          os.path.join(temp_dir, "missing.pbtext"), export_config, temp_dir
      )
    with self.assertRaises(FileNotFoundError):
      litert_lm_builder._resolve_llm_metadata_override_path(
          os.path.join(temp_dir, "missing.pbtxt"), export_config, temp_dir
      )

  def test_fetch_canonical_metadata_and_family_override(self):
    cache_root = self.create_tempdir().full_path
    temp_dir = self.create_tempdir().full_path
    pbtext = (
        "max_num_tokens: 32768\n"
        "llm_model_type { qwen3 {} }\n"
        'jinja_prompt_template: "{{ messages }}"\n'
    )
    with mock.patch.dict(
        os.environ, {"XDG_CACHE_HOME": cache_root}, clear=False
    ):
      os.environ.pop("LITERT_LM_MODELS_REF", None)
      with mock.patch.object(
          litert_lm_builder.urllib.request,
          "urlopen",
          side_effect=lambda *a, **k: io.BytesIO(pbtext.encode("utf-8")),
      ) as urlopen_mock:
        p1 = litert_lm_builder.fetch_canonical_metadata("qwen3")
        p2 = litert_lm_builder.fetch_canonical_metadata("qwen3")
        self.assertEqual(p1, p2)
        self.assertEqual(urlopen_mock.call_count, 2)

        # Commit SHA ref is served from cache on the second call.
        litert_lm_builder.fetch_canonical_metadata("qwen3", ref="4a363c07")
        litert_lm_builder.fetch_canonical_metadata("qwen3", ref="4a363c07")
        self.assertEqual(urlopen_mock.call_count, 3)

        # Gemma 4 12B and 26B/31B map to their files under models/gemma4/.
        litert_lm_builder.fetch_canonical_metadata(
            "gemma4_12b", ref="4a363c07"
        )
        self.assertEqual(
            urlopen_mock.call_args[0][0].full_url,
            "https://raw.githubusercontent.com/google-ai-edge/LiteRT-LM/"
            "4a363c07/models/gemma4/LlmMetadataProto_12b.pbtext",
        )
        litert_lm_builder.fetch_canonical_metadata(
            "gemma4_26b_31b", ref="4a363c07"
        )
        self.assertEqual(
            urlopen_mock.call_args[0][0].full_url,
            "https://raw.githubusercontent.com/google-ai-edge/LiteRT-LM/"
            "4a363c07/models/gemma4/LlmMetadataProto_26b_31b.pbtext",
        )
        litert_lm_builder.fetch_canonical_metadata("inkling2", ref="4a363c07")
        self.assertEqual(
            urlopen_mock.call_args[0][0].full_url,
            "https://raw.githubusercontent.com/google-ai-edge/LiteRT-LM/"
            "4a363c07/models/inkling2/LlmMetadataProto.pbtext",
        )

      # Offline fallback uses cached `main` copy.
      with mock.patch.object(
          litert_lm_builder.urllib.request,
          "urlopen",
          side_effect=urllib.error.URLError("offline"),
      ):
        export_config = exportable_module.ExportableModuleConfig(
            model="Qwen/Qwen3-0.6B",
            output_dir=temp_dir,
            work_dir=temp_dir,
            cache_length=32771,
            llm_metadata_max_num_tokens_override=4096,
            litert_lm_llm_metadata_override="qwen3",
        )
        out_path = litert_lm_builder._resolve_llm_metadata_override_path(
            "qwen3", export_config, temp_dir
        )
        self.assertIsNotNone(out_path)
        parsed = litert_lm_builder.llm_metadata_pb2.LlmMetadata()
        with open(out_path, "rb") as f:
          parsed.ParseFromString(f.read())
        self.assertEqual(parsed.max_num_tokens, 4096)
        self.assertEqual(parsed.jinja_prompt_template, "{{ messages }}")

  def test_canonical_family_offline_without_cache_falls_back_to_generated_metadata(
      self,
  ):
    cache_root = self.create_tempdir().full_path
    temp_dir = self.create_tempdir().full_path
    prefill_decode_path = os.path.join(temp_dir, "prefill_decode.tflite")
    tok_path = os.path.join(temp_dir, "tokenizer.json")
    for p, content in [
        (prefill_decode_path, b"TFL3_PREFILL_DECODE"),
        (tok_path, b'{"version": "1.0"}'),
    ]:
      with open(p, "wb") as f:
        f.write(content)

    fake_config = types.SimpleNamespace(model_type="qwen3", num_hidden_layers=2)
    source_artifacts = export_lib.SourceModelArtifacts(
        model=_FakeModel(),  # pyrefly: ignore[bad-argument-type]
        model_config=fake_config,  # pyrefly: ignore[bad-argument-type]
        text_model_config=fake_config,  # pyrefly: ignore[bad-argument-type]
        tokenizer=_FakeChatMlTokenizer(),
    )
    export_config = exportable_module.ExportableModuleConfig(
        model="Qwen/Qwen3-0.6B",
        output_dir=temp_dir,
        work_dir=temp_dir,
        use_jinja_template=True,
        litert_lm_llm_metadata_override="qwen3",
    )
    exported_artifacts = export_lib.ExportedModelArtifacts(
        prefill_decode_model_path=prefill_decode_path,
        tokenizer_model_path=tok_path,
    )
    with mock.patch.dict(
        os.environ, {"XDG_CACHE_HOME": cache_root}, clear=False
    ):
      with mock.patch.object(
          litert_lm_builder.urllib.request,
          "urlopen",
          side_effect=urllib.error.URLError("offline"),
      ):
        with mock.patch.object(
            litertlm_builder.LitertLmFileBuilder, "build", autospec=True
        ):
          litert_lm_builder.package_model(
              source_artifacts, export_config, exported_artifacts
          )
    rewritten = os.path.join(temp_dir, "llm_metadata.pb")
    self.assertTrue(os.path.exists(rewritten))
    parsed = litert_lm_builder.llm_metadata_pb2.LlmMetadata()
    with open(rewritten, "rb") as f:
      parsed.ParseFromString(f.read())
    self.assertFalse(parsed.HasField("jinja_prompt_template"))
    self.assertEqual(
        parsed.prompt_templates.user.prefix, "<|im_start|>user\n"
    )


class ParseChatTemplateTest(parameterized.TestCase):

  def test_model_prefix_is_the_generation_prompt(self):
    # Regression test for https://github.com/google-ai-edge/litert-torch/issues/1209:
    # the runtime sends model.prefix as the generation prompt, so it must be
    # what the template renders with add_generation_prompt=True, not the
    # opening of an assistant turn in history (Qwen3-*-Thinking-2507 shape).
    tokenizer = _FakeChatMlTokenizer(
        history_opener="<think>\n\n</think>\n\n", generation_opener="<think>\n"
    )
    system, user, model = litert_lm_builder.parse_chat_template(tokenizer)
    self.assertEqual(system, ["<|im_start|>system\n", "<|im_end|>\n"])
    self.assertEqual(user, ["<|im_start|>user\n", "<|im_end|>\n"])
    self.assertEqual(
        model, ["<|im_start|>assistant\n<think>\n", "<|im_end|>\n"]
    )

  def test_model_prefix_unchanged_when_history_and_generation_agree(self):
    # Plain ChatML: the history opener is the generation prompt, so the parse
    # is unchanged.
    tokenizer = _FakeChatMlTokenizer()
    _, _, model = litert_lm_builder.parse_chat_template(tokenizer)
    self.assertEqual(model, ["<|im_start|>assistant\n", "<|im_end|>\n"])

  def test_hybrid_template_keeps_its_non_thinking_prefix(self):
    # Hybrid Qwen3 adds an empty think block to the generation prompt only when
    # enable_thinking=False; with thinking on it adds nothing. The parse passes
    # enable_thinking=False, so the model prefix keeps the empty block.
    tokenizer = _FakeChatMlTokenizer(
        history_opener="<think>\n\n</think>\n\n", thinking_generation_opener=""
    )
    _, _, model = litert_lm_builder.parse_chat_template(tokenizer)
    self.assertEqual(
        model,
        ["<|im_start|>assistant\n<think>\n\n</think>\n\n", "<|im_end|>\n"],
    )

  def test_model_prefix_falls_back_to_history_when_no_generation_prompt(self):
    # A template that ignores add_generation_prompt renders nothing after the
    # user turn; the history opener is the only prefix available.
    tokenizer = _FakeChatMlTokenizer(
        history_opener="<think></think>", renders_generation_prompt=False
    )
    _, _, model = litert_lm_builder.parse_chat_template(tokenizer)
    self.assertEqual(
        model, ["<|im_start|>assistant\n<think></think>", "<|im_end|>\n"]
    )

  def test_model_prefix_falls_back_to_history_when_render_raises(self):
    # Rendering the generation prompt must not turn a parseable template into
    # the all-None result that drops prompt_templates from the metadata.
    tokenizer = _RaisingOnGenerationPromptTokenizer(
        history_opener="<think></think>"
    )
    system, user, model = litert_lm_builder.parse_chat_template(tokenizer)
    self.assertEqual(system, ["<|im_start|>system\n", "<|im_end|>\n"])
    self.assertEqual(user, ["<|im_start|>user\n", "<|im_end|>\n"])
    self.assertEqual(
        model, ["<|im_start|>assistant\n<think></think>", "<|im_end|>\n"]
    )

  def test_no_chat_template(self):
    tokenizer = _FakeChatMlTokenizer()
    tokenizer.chat_template = None
    self.assertIsNone(litert_lm_builder.parse_chat_template(tokenizer))


class BuildLlmMetadataPromptTemplatesTest(parameterized.TestCase):

  def test_model_prefix_written_from_the_generation_prompt(self):
    tokenizer = _FakeChatMlTokenizer(
        history_opener="<think>\n\n</think>\n\n", generation_opener="<think>\n"
    )
    llm_metadata = _build_llm_metadata(
        tokenizer,
        chat_templates=litert_lm_builder.parse_chat_template(tokenizer),
    )
    self.assertEqual(
        llm_metadata.prompt_templates.model.prefix,
        "<|im_start|>assistant\n<think>\n",
    )
    self.assertEqual(llm_metadata.prompt_templates.model.suffix, "<|im_end|>\n")
    self.assertEqual(
        llm_metadata.prompt_templates.user.prefix, "<|im_start|>user\n"
    )
    stop_tokens = [t.token_str for t in llm_metadata.stop_tokens]
    self.assertIn("<|im_end|>\n", stop_tokens)


class BuildLlmMetadataSamplerParamsTest(parameterized.TestCase):

  def _build_with_sampler(
      self,
      *,
      model_gen_cfg=None,
      orig_gen_cfg=None,
      eos_token="</s>",
      sampler_top_k=None,
      sampler_top_p=None,
      sampler_temperature=None,
      vocab_size=None,
  ):
    model = types.SimpleNamespace(generation_config=model_gen_cfg)
    tokenizer = _FakeTokenizer(
        bos_token=None,
        bos_token_id=None,
        prepends_bos=False,
        eos_token=eos_token,
    )
    source_artifacts = export_lib.SourceModelArtifacts(
        model=model,  # pyrefly: ignore[bad-argument-type]
        model_config=types.SimpleNamespace(
            model_type="generic", vocab_size=vocab_size
        ),  # pyrefly: ignore[bad-argument-type]
        text_model_config=types.SimpleNamespace(
            model_type="generic", vocab_size=vocab_size
        ),  # pyrefly: ignore[bad-argument-type]
        tokenizer=tokenizer,  # pyrefly: ignore[bad-argument-type]
        generation_config=orig_gen_cfg,
    )
    export_config = exportable_module.ExportableModuleConfig(
        model="test-model",
        sampler_top_k=sampler_top_k,
        sampler_top_p=sampler_top_p,
        sampler_temperature=sampler_temperature,
    )
    return litert_lm_builder.build_llm_metadata(
        source_model_artifacts=source_artifacts,
        export_config=export_config,
        chat_templates=_EMPTY_CHAT_TEMPLATES,
        exported_model_artifacts=export_lib.ExportedModelArtifacts(),
        litert_lm_model_type_override="generic",
    )

  def test_preserves_unmutated_checkpoint_generation_config_defaults(self):
    # `load_model` sets `model.generation_config.do_sample = False` in place,
    # while `SourceModelArtifacts.generation_config` retains the checkpoint's
    # original `do_sample = True` defaults (even when `stop_tokens` is empty).
    mutated = types.SimpleNamespace(
        do_sample=False, top_k=50, top_p=0.95, temperature=0.1
    )
    original = types.SimpleNamespace(
        do_sample=True, top_k=50, top_p=0.95, temperature=0.1
    )
    meta = self._build_with_sampler(
        model_gen_cfg=mutated, orig_gen_cfg=original, eos_token=None
    )
    self.assertEmpty(meta.stop_tokens)
    self.assertEqual(
        meta.sampler_params.type,
        type(meta.sampler_params).TOP_P,
    )
    self.assertEqual(meta.sampler_params.k, 50)
    self.assertAlmostEqual(meta.sampler_params.p, 0.95)
    self.assertAlmostEqual(meta.sampler_params.temperature, 0.1)

  def test_top_p_or_temperature_without_top_k_defaults_k_ge_1(self):
    meta_p = self._build_with_sampler(sampler_top_p=0.9)
    self.assertEqual(
        meta_p.sampler_params.type, type(meta_p.sampler_params).TOP_P
    )
    self.assertEqual(meta_p.sampler_params.k, 50)
    self.assertAlmostEqual(meta_p.sampler_params.p, 0.9)
    self.assertAlmostEqual(meta_p.sampler_params.temperature, 1.0)

    meta_k = self._build_with_sampler(sampler_top_k=40)
    self.assertEqual(
        meta_k.sampler_params.type, type(meta_k.sampler_params).TOP_K
    )
    self.assertEqual(meta_k.sampler_params.k, 40)
    self.assertAlmostEqual(meta_k.sampler_params.temperature, 1.0)

    meta_t = self._build_with_sampler(sampler_temperature=0.4)
    self.assertEqual(
        meta_t.sampler_params.type, type(meta_t.sampler_params).TOP_P
    )
    self.assertEqual(meta_t.sampler_params.k, 50)
    self.assertAlmostEqual(meta_t.sampler_params.p, 1.0)
    self.assertAlmostEqual(meta_t.sampler_params.temperature, 0.4)

    meta_zero_t = self._build_with_sampler(sampler_temperature=0.0)
    self.assertEqual(
        meta_zero_t.sampler_params.type, type(meta_zero_t.sampler_params).GREEDY
    )
    self.assertEqual(meta_zero_t.sampler_params.k, 1)

  def test_generation_config_top_k_zero_maps_to_vocab_size_or_warns(self):
    orig = types.SimpleNamespace(
        do_sample=True, top_k=0, top_p=0.95, temperature=0.7
    )
    meta = self._build_with_sampler(orig_gen_cfg=orig, vocab_size=128000)
    self.assertEqual(meta.sampler_params.type, type(meta.sampler_params).TOP_P)
    self.assertEqual(meta.sampler_params.k, 128000)
    self.assertAlmostEqual(meta.sampler_params.p, 0.95)
    self.assertAlmostEqual(meta.sampler_params.temperature, 0.7)

    with self.assertLogs(level="WARNING") as logs:
      meta_fallback = self._build_with_sampler(orig_gen_cfg=orig)
    self.assertEqual(meta_fallback.sampler_params.k, 50)
    self.assertIn("defaulting sampler_params.k=50", "\n".join(logs.output))

  @parameterized.named_parameters(
      ("zero_top_k", {"sampler_top_k": 0}),
      ("neg_top_k", {"sampler_top_k": -3}),
      ("bool_top_k", {"sampler_top_k": True}),
      ("zero_top_p", {"sampler_top_p": 0.0}),
      ("gt1_top_p", {"sampler_top_p": 1.2}),
      ("bool_top_p", {"sampler_top_p": False}),
      ("neg_temp", {"sampler_temperature": -0.1}),
      ("bool_temp", {"sampler_temperature": True}),
  )
  def test_invalid_cli_sampler_flags_raise_value_error(self, kwargs):
    with self.assertRaises(ValueError):
      self._build_with_sampler(**kwargs)


class BuildLlmMetadataStopTokenTest(parameterized.TestCase):

  def test_stop_tokens_are_written_in_sorted_order(self):
    # Regression test for https://github.com/google-ai-edge/litert-torch/issues/1346:
    # the stop tokens were written in set order, which follows the per-process
    # string hash seed, so two exports of one checkpoint differed.
    class _FakeModelWithEosIds:
      generation_config = types.SimpleNamespace(eos_token_id=[106, 1])

    tokenizer = _FakeTokenizer(
        bos_token=None, bos_token_id=None, prepends_bos=False
    )
    llm_metadata = litert_lm_builder.build_llm_metadata(
        source_model_artifacts=export_lib.SourceModelArtifacts(
            model=_FakeModelWithEosIds(),
            model_config=None,
            text_model_config=None,
            tokenizer=tokenizer,
        ),
        export_config=exportable_module.ExportableModuleConfig(
            model="test-model"
        ),
        chat_templates=(
            (None, None),
            (None, None),
            ("<start_of_turn>model\n", "<end_of_turn>"),
        ),
        exported_model_artifacts=export_lib.ExportedModelArtifacts(),
        litert_lm_model_type_override="generic",
    )
    written = [
        tu.token_str if tu.HasField("token_str") else tu.token_ids.ids[0]
        for tu in llm_metadata.stop_tokens
    ]
    expected_strs = sorted(
        prefix + "<end_of_turn>"
        for prefix in [""] + litert_lm_builder._STOP_TOKEN_PREFIXES
    )
    self.assertEqual(written, [1, 106] + expected_strs)


class BuildLlmMetadataThoughtChannelTest(parameterized.TestCase):

  def _build(
      self,
      *,
      chat_templates,
      tokenizer_chat_template=None,
      thought_channel_start=None,
      thought_channel_end=None,
      model_type_override="generic",
  ):
    tokenizer = _FakeTokenizer(
        bos_token=None,
        bos_token_id=None,
        prepends_bos=False,
    )
    tokenizer.chat_template = tokenizer_chat_template
    source_artifacts = export_lib.SourceModelArtifacts(
        model=types.SimpleNamespace(generation_config=None),  # pyrefly: ignore[bad-argument-type]
        model_config=types.SimpleNamespace(model_type="generic"),  # pyrefly: ignore[bad-argument-type]
        text_model_config=types.SimpleNamespace(model_type="generic"),  # pyrefly: ignore[bad-argument-type]
        tokenizer=tokenizer,  # pyrefly: ignore[bad-argument-type]
    )
    export_config = exportable_module.ExportableModuleConfig(
        model="test-model",
        thought_channel_start=thought_channel_start,
        thought_channel_end=thought_channel_end,
    )
    return litert_lm_builder.build_llm_metadata(
        source_model_artifacts=source_artifacts,
        export_config=export_config,
        chat_templates=chat_templates,
        exported_model_artifacts=export_lib.ExportedModelArtifacts(),
        litert_lm_model_type_override=model_type_override,
    )

  @parameterized.named_parameters(
      (
          "jinja_xml_think",
          "<|assistant|><think>\n{{ content }}</think>",
          None,
          "<think>",
          "</think>",
      ),
      (
          "structured_tokenizer_xml_think",
          (("", ""), ("<|user|>", ""), ("<|assistant|>", "<|end|>")),
          "{% if enable_thinking %}<think>{% endif %}{{ content }}",
          "<think>",
          "</think>",
      ),
      (
          "structured_model_prefix_xml_think",
          (("", ""), ("<|user|>", ""), ("<|assistant|><think>\n", "<|end|>")),
          None,
          "<think>",
          "</think>",
      ),
      (
          "jinja_bracket_think",
          "[INST]{{ content }}[/INST][THINK]",
          None,
          "[THINK]",
          "[/THINK]",
      ),
      (
          "structured_tokenizer_bracket_think",
          (("", ""), ("[INST]", "[/INST]"), ("", "</s>")),
          "[INST]{{ content }}[/INST][THINK]",
          "[THINK]",
          "[/THINK]",
      ),
  )
  def test_auto_detects_thought_channel(
      self,
      chat_templates,
      tokenizer_chat_template,
      expected_start,
      expected_end,
  ):
    meta = self._build(
        chat_templates=chat_templates,
        tokenizer_chat_template=tokenizer_chat_template,
    )
    self.assertLen(meta.channels, 1)
    self.assertEqual(meta.channels[0].channel_name, "thought")
    self.assertEqual(meta.channels[0].start, expected_start)
    self.assertEqual(meta.channels[0].end, expected_end)

  def test_explicit_thought_channel_declares_custom_markers(self):
    meta = self._build(
        chat_templates=_EMPTY_CHAT_TEMPLATES,
        tokenizer_chat_template="<|user|>{{ content }}<|assistant|>",
        thought_channel_start="<|thought|>",
        thought_channel_end="<|/thought|>",
    )
    self.assertLen(meta.channels, 1)
    self.assertEqual(meta.channels[0].channel_name, "thought")
    self.assertEqual(meta.channels[0].start, "<|thought|>")
    self.assertEqual(meta.channels[0].end, "<|/thought|>")

  def test_explicit_thought_channel_overrides_builder_channel(self):
    def _fake_builder(
        source_model_artifacts,
        export_config,
        exported_model_artifacts,
        llm_metadata,
    ):
      del source_model_artifacts, export_config, exported_model_artifacts
      ch = llm_metadata.channels.add()
      ch.channel_name = "thought"
      ch.start = "<|channel>thought\n"
      ch.end = "<channel|>"
      return llm_metadata

    with mock.patch.object(
        litert_lm_builder.metadata_builder_lib,
        "get_metadata_builder",
        return_value=_fake_builder,
    ):
      meta = self._build(
          chat_templates="<|assistant|><think>",
          thought_channel_start="[THINK]",
          thought_channel_end="[/THINK]",
          model_type_override=None,
      )
    self.assertLen(meta.channels, 1)
    self.assertEqual(meta.channels[0].channel_name, "thought")
    self.assertEqual(meta.channels[0].start, "[THINK]")
    self.assertEqual(meta.channels[0].end, "[/THINK]")

  def test_preserves_builder_channels_without_explicit_override(self):
    def _fake_builder(
        source_model_artifacts,
        export_config,
        exported_model_artifacts,
        llm_metadata,
    ):
      del source_model_artifacts, export_config, exported_model_artifacts
      ch = llm_metadata.channels.add()
      ch.channel_name = "thought"
      ch.start = "<|channel>thought\n"
      ch.end = "<channel|>"
      return llm_metadata

    with mock.patch.object(
        litert_lm_builder.metadata_builder_lib,
        "get_metadata_builder",
        return_value=_fake_builder,
    ):
      meta = self._build(
          chat_templates="<|assistant|><think>",
          model_type_override=None,
      )
    self.assertLen(meta.channels, 1)
    self.assertEqual(meta.channels[0].start, "<|channel>thought\n")
    self.assertEqual(meta.channels[0].end, "<channel|>")

  @parameterized.named_parameters(
      ("only_start", "<think>", None),
      ("only_end", None, "</think>"),
      ("empty_start", "", "</think>"),
      ("empty_end", "<think>", ""),
  )
  def test_invalid_explicit_thought_channel_raises(self, start, end):
    with self.assertRaises(ValueError):
      self._build(
          chat_templates=_EMPTY_CHAT_TEMPLATES,
          thought_channel_start=start,
          thought_channel_end=end,
      )

  def test_warns_when_template_mentions_thinking_without_known_markers(self):
    with self.assertLogs(level="WARNING") as logs:
      meta = self._build(
          chat_templates=_EMPTY_CHAT_TEMPLATES,
          tokenizer_chat_template=(
              "{% if enable_thinking %}<|custom_reason|>{% endif %}"
          ),
      )
    self.assertEmpty(meta.channels)
    self.assertIn("thought_channel_start", "\n".join(logs.output))

  def test_plain_template_emits_no_channel(self):
    meta = self._build(
        chat_templates="<|user|>{{ content }}<|assistant|>",
    )
    self.assertEmpty(meta.channels)


if __name__ == "__main__":
  absltest.main()
