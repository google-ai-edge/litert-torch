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
"""Reusable helpers for `ModelExtension` matching, metadata, and bundling."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
import contextlib
import os
import re
import tempfile
from typing import Any, TypeVar

from google.protobuf import message

import litert_lm_builder as litertlm_builder

_MetadataT = TypeVar('_MetadataT', bound=message.Message)

_DEFAULT_MODEL_TYPE_FIELDS: tuple[str, ...] = (
    'any2any_model_type',
    'tts_model_type',
    'image_gen_model_type',
    'asr_model_type',
)

_METADATA_DESCRIPTOR_TO_KIND: tuple[tuple[str, str], ...] = (
    ('Any2AnyMetadata', 'any2any'),
    ('Text2SpeechMetadata', 'text2speech'),
    ('Speech2TextMetadata', 'speech2text'),
    ('Text2ImageMetadata', 'text2image'),
    ('LlmMetadata', 'llm'),
)

_METADATA_KIND_TO_METHOD: tuple[tuple[str, str], ...] = (
    ('any2any', 'add_any2any_metadata'),
    ('text2speech', 'add_text2speech_metadata'),
    ('speech2text', 'add_speech2text_metadata'),
    ('text2image', 'add_text2image_metadata'),
    ('llm', 'add_llm_metadata'),
)


def match_checkpoint_by_metadata(
    model_path: str,
    task: Any = None,
    config_dict: Mapping[str, Any] | None = None,
    *,
    allowed_tasks: Collection[Any] = (),
    model_types: Collection[str] = (),
    architectures: Collection[str] = (),
    class_names: Collection[str] = (),
    path_substrings: Collection[str] = (),
    path_pattern: str | re.Pattern[str] | None = None,
) -> bool:
  """Matches a checkpoint against task, config metadata, and path heuristics.

  Args:
    model_path: Local path or HuggingFace repo ID.
    task: Requested export task (`None`, `'auto'`, `ExportTask`, or `str`).
    config_dict: Parsed `config.json` (or `model_index.json`) mapping, if any.
    allowed_tasks: Allowed task values (in addition to `'auto'`). When
      non-empty, `task=None` is rejected unless `None` is explicitly included in
      `allowed_tasks`. When empty, all tasks are accepted.
    model_types: Exact `config_dict['model_type']` or
      `config_dict['architecture']` values that identify this model. When
      non-empty and `config_dict` declares a different non-empty string
      `model_type` or `architecture`, path fallback is skipped so unrelated
      checkpoints are not hijacked.
    architectures: Exact entries in `config_dict['architectures']` that identify
      this model.
    class_names: Exact `config_dict['_class_name']` values (e.g. Diffusers
      pipeline classes) that identify this model. When non-empty and
      `config_dict` declares a different non-empty string `_class_name`, path
      fallback is skipped.
    path_substrings: Case-insensitive substrings checked against `model_path`
      and `config_dict['_name_or_path']`.
    path_pattern: Optional regex (compiled case-insensitively if passed as
      `str`) checked against `model_path` and `config_dict['_name_or_path']`.

  Returns:
    True if the checkpoint matches the given criteria, False otherwise.
  """
  if allowed_tasks:
    task_name = getattr(task, 'value', task)
    if task_name is not None and not isinstance(task_name, str):
      return False
    allowed = {'auto'} | {getattr(t, 'value', t) for t in allowed_tasks}
    if task_name not in allowed:
      return False

  cfg = config_dict or {}
  cfg_model_type = cfg.get('model_type')
  cfg_architecture = cfg.get('architecture')
  if model_types:
    model_type_set = set(model_types)
    if (
        isinstance(cfg_model_type, str) and cfg_model_type in model_type_set
    ) or (
        isinstance(cfg_architecture, str) and cfg_architecture in model_type_set
    ):
      return True

  if architectures:
    arch_set = set(architectures)
    cfg_archs = cfg.get('architectures')
    if isinstance(cfg_archs, Sequence) and not isinstance(
        cfg_archs, (str, bytes)
    ):
      if any(isinstance(arch, str) and arch in arch_set for arch in cfg_archs):
        return True

  cfg_class_name = cfg.get('_class_name')
  if (
      class_names
      and isinstance(cfg_class_name, str)
      and cfg_class_name in set(class_names)
  ):
    return True

  # Do not fall through to path heuristics when config_dict explicitly declares
  # a different model_type/architecture or Diffusers _class_name.
  if model_types and (
      (isinstance(cfg_model_type, str) and cfg_model_type)
      or (isinstance(cfg_architecture, str) and cfg_architecture)
  ):
    return False
  if class_names and isinstance(cfg_class_name, str) and cfg_class_name:
    return False

  raw_name_or_path = cfg.get('_name_or_path')
  name_or_path = raw_name_or_path if isinstance(raw_name_or_path, str) else ''
  candidates = (str(model_path or ''), name_or_path)
  if path_substrings:
    lowered_subs = tuple(sub.lower() for sub in path_substrings if sub)
    for text in candidates:
      lowered = text.lower()
      if any(sub in lowered for sub in lowered_subs):
        return True

  if path_pattern is not None:
    regex = (
        re.compile(path_pattern, re.IGNORECASE)
        if isinstance(path_pattern, str)
        else path_pattern
    )
    if any(regex.search(text) for text in candidates if text):
      return True

  return False


def pack_custom_model_metadata(
    metadata: _MetadataT,
    custom_proto: message.Message,
    *,
    model_type_field: str | None = None,
) -> _MetadataT:
  """Packs `custom_proto` into `metadata.<model_type_field>.custom_model`.

  Args:
    metadata: Capability metadata protobuf (e.g. `Any2AnyMetadata`,
      `Text2SpeechMetadata`, `Text2ImageMetadata`, or `Speech2TextMetadata`).
    custom_proto: Model-specific protobuf message packed into
      `google.protobuf.Any`.
    model_type_field: Optional explicit field name on `metadata` containing
      `.custom_model`. When `None`, auto-detects from standard Omni capability
      metadata field names.

  Returns:
    The mutated `metadata` protobuf for chaining.

  Raises:
    ValueError: If no matching `model_type_field` with `.custom_model` exists
      on `metadata`.
  """
  field_name = model_type_field
  if field_name is None:
    for candidate in _DEFAULT_MODEL_TYPE_FIELDS:
      if hasattr(metadata, candidate):
        field_name = candidate
        break
  if field_name is None or not hasattr(metadata, field_name):
    raise ValueError(
        f'Cannot locate model_type field on {type(metadata).__name__}; '
        'specify `model_type_field` explicitly.'
    )
  model_type_msg = getattr(metadata, field_name)
  if not hasattr(model_type_msg, 'custom_model'):
    raise ValueError(
        f'{type(metadata).__name__}.{field_name} has no `custom_model` Any '
        'field.'
    )
  model_type_msg.custom_model.Pack(custom_proto)
  return metadata


def _resolve_metadata_kind(
    metadata: message.Message, metadata_kind: str | None
) -> str:
  """Resolves the `LitertLmFileBuilder` metadata kind string."""
  if metadata_kind is not None:
    kind = metadata_kind.strip().lower()
    valid = dict(_METADATA_KIND_TO_METHOD)
    if kind not in valid:
      raise ValueError(
          f'Unsupported metadata_kind {metadata_kind!r}; expected one of '
          f'{sorted(valid)}.'
      )
    return kind
  descriptor_name = metadata.DESCRIPTOR.name
  mapping = dict(_METADATA_DESCRIPTOR_TO_KIND)
  if descriptor_name not in mapping:
    raise ValueError(
        f'Cannot infer metadata_kind for protobuf {descriptor_name!r}; '
        'pass `metadata_kind` explicitly.'
    )
  return mapping[descriptor_name]


def build_litertlm_bundle(
    output_path: str,
    *,
    tflite_sections: Sequence[tuple[str, int | str]] = (),
    metadata: message.Message | None = None,
    metadata_kind: str | None = None,
    hf_tokenizer_path: str | None = None,
    sp_tokenizer_path: str | None = None,
    generic_binary_sections: Sequence[tuple[str, str]] = (),
    system_metadata: Mapping[str, str] | None = None,
    weights_in_model_graph: bool = True,
) -> str:
  """Builds a multi-submodel `.litertlm` bundle from TFLite and metadata inputs.

  Args:
    output_path: Destination `.litertlm` file path.
    tflite_sections: Ordered sequence of `(tflite_path, section_type)` pairs
      added via `LitertLmFileBuilder.add_tflite_model`.
    metadata: Optional capability metadata protobuf (`Any2AnyMetadata`,
      `Text2SpeechMetadata`, `Speech2TextMetadata`, `Text2ImageMetadata`, or
      `LlmMetadata`).
    metadata_kind: Optional explicit metadata kind (`'any2any'`,
      `'text2speech'`, `'speech2text'`, `'text2image'`, or `'llm'`).
      Auto-inferred from `metadata.DESCRIPTOR.name` when omitted.
    hf_tokenizer_path: Optional path to HuggingFace `tokenizer.json` (or
      `.zlib`).
    sp_tokenizer_path: Optional path to a SentencePiece tokenizer model.
    generic_binary_sections: Optional sequence of `(section_name, file_path)`
      pairs added as named `GenericBinaryData` sections (`key='name'`).
    system_metadata: Optional string key/value pairs added as system metadata.
    weights_in_model_graph: Whether to keep TFLite weights inside each
      submodel's FlatBuffer (`True`, default) instead of externalizing them into
      `TFLiteWeights` sections (`False`). Passed explicitly to
      `LitertLmFileBuilder.build` to keep behavior consistent across build
      environments.

  Returns:
    `output_path`.

  Raises:
    FileNotFoundError: If any referenced tokenizer, TFLite, or binary section
      file does not exist.
    ValueError: If `metadata_kind` is invalid or cannot be inferred.
  """
  out_dir = os.path.dirname(os.path.abspath(output_path))
  os.makedirs(out_dir, exist_ok=True)

  builder = litertlm_builder.LitertLmFileBuilder()
  if system_metadata:
    for key, value in system_metadata.items():
      builder.add_system_metadata(
          litertlm_builder.Metadata(
              key=key,
              value=str(value),
              dtype=litertlm_builder.DType.STRING,
          )
      )

  with tempfile.TemporaryDirectory(prefix='litertlm_meta_') as tmp_dir:
    if metadata is not None:
      kind = _resolve_metadata_kind(metadata, metadata_kind)
      method_name = dict(_METADATA_KIND_TO_METHOD)[kind]
      meta_pb_path = os.path.join(tmp_dir, f'{kind}_metadata.pb')
      with open(meta_pb_path, 'wb') as f:
        f.write(metadata.SerializeToString())
      getattr(builder, method_name)(meta_pb_path)

    if hf_tokenizer_path is not None:
      builder.add_hf_tokenizer(hf_tokenizer_path)
    if sp_tokenizer_path is not None:
      builder.add_sentencepiece_tokenizer(sp_tokenizer_path)

    for model_path, section_type in tflite_sections:
      builder.add_tflite_model(model_path, section_type)

    for section_name, binary_path in generic_binary_sections:
      builder.add_generic_binary_data(
          binary_path,
          additional_metadata=[
              litertlm_builder.Metadata(
                  key='name',
                  value=section_name,
                  dtype=litertlm_builder.DType.STRING,
              )
          ],
      )

    fd, tmp_output_path = tempfile.mkstemp(
        prefix='.litertlm_tmp_',
        suffix='.tmp',
        dir=out_dir,
    )
    try:
      # Open read/write so LitertLmFileBuilder hashes sections in-place without
      # reopening `stream.name` (which is an int fd for `open(fd, ...)`).
      with open(fd, 'w+b') as out_f:
        builder.build(
            out_f,
            weights_in_model_graph=weights_in_model_graph,
        )
      os.replace(tmp_output_path, output_path)
      tmp_output_path = None
    finally:
      if tmp_output_path is not None:
        # Best-effort cleanup so build exceptions are not masked.
        with contextlib.suppress(OSError):
          os.unlink(tmp_output_path)

  return output_path
