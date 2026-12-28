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
r"""Exports the vision tower of a NemoChonk checkpoint for a `.litertlm` bundle.

The vision encoder is one model with a signature per static image size, or
bucket (see `VISION_RUNTIME_CONTRACT.md`). The export runs in stages:

A. Plan: read the vision section of `params.json`, resolve the image sizes and
   check the weight recipe.
B. Preflight: check, from the safetensors headers and `tekken.json` only, that
   the checkpoint holds the tower and names the image tokens.
C. Convert the tower to a `.tflite` vision encoder (weights are streamed from
   the checkpoint one tensor at a time).
D. Attach: move the weights of the encoder to a weights file, add both as
   sections of a bundle whose text model takes embeddings, and describe the
   image frontend in the bundle's LLM metadata.
E. Verify the bundle and write `vision_export_report.json`.

The image frontend is the `pixtral` field of the generic model metadata. The
metadata schema this exporter is built against may not have the field yet, in
which case it is written as wire bytes. A tool that unpacks the bundle and
packs it again with such a schema drops the field, so the vision encoder must
be attached last; stage E reads the field back from the final file.

`export_nemochonk_main --export_vision` runs these stages as part of the text
export. This binary runs them alone, on an existing bundle:

  export_nemochonk_vision_main --input_dir=/path/to/checkpoint \
    --output_dir=/path/to/output --litertlm_in=/path/to/model.litertlm

Without `--litertlm_in` only the `.tflite` vision encoder is written.
"""

from collections.abc import Mapping, Sequence
import dataclasses
import io
import json
import os
import pathlib
import re
import shutil
import tomllib
from typing import Any

from absl import app
from absl import flags
from google.protobuf import text_format
from litert_torch.generative.export_hf.model_ext.nemochonk import extension as extension_lib
from litert_torch.generative.export_hf.model_ext.nemochonk import patch
from litert_torch.generative.export_hf.model_ext.nemochonk import verify_nemochonk_export as verify
from litert_torch.generative.export_hf.model_ext.nemochonk import vision_exportable
from litert_torch.generative.export_hf.model_ext.nemochonk import vision_modeling
import numpy as np

from litert_lm_builder import externalize_tflite_flatbuffer
import litert_lm_builder as litertlm_builder
from litert_lm_builder import litertlm_peek
from litert_lm_builder.runtime.proto import llm_metadata_pb2

DEFAULT_VISION_IMAGE_SIZE = "896"
DEFAULT_VISION_QUANT = vision_exportable.DEFAULT_VISION_QUANT

# Also flags of `export_nemochonk_main`, which imports this module.
VISION_IMAGE_SIZE = flags.DEFINE_string(
    "vision_image_size",
    DEFAULT_VISION_IMAGE_SIZE,
    "Static image sizes (buckets) of the vision encoder, in pixels: a"
    " comma-separated list of S or HxW. Each side must be a multiple of 28 and"
    " at most 1540. The runtime resizes an image to the bucket closest in"
    " aspect ratio.",
)
VISION_QUANT = flags.DEFINE_enum(
    "vision_quant",
    DEFAULT_VISION_QUANT,
    # `bf16` is accepted by the flag so that it is refused with its reason.
    list(vision_exportable.VISION_QUANTS) + [vision_exportable.QUANT_BF16],
    "Weights of the vision encoder: int8 is per-row INT8; int4 is OCTAV INT4"
    " block-32 in the transformer blocks (the patch count of every bucket must"
    " be a multiple of 128). In both the patch embedding stays float32. fp32"
    " and fp16 keep float weights. bf16 is not supported.",
)

CONTRACT_ID = "nemochonk.vision.static_buckets.v2"
CONTRACT_KEY = "nemochonk_vision_contract"
REPORT_NAME = "vision_export_report.json"
LITERTLM_NAME = "model.litertlm"
VISION_TFLITE_NAME = "vision_encoder.tflite"

# Image normalization the runtime applies before the encoder:
# `(pixel * RESCALE_FACTOR - mean) / std`, per RGB channel. The runtime needs
# the rescale factor to be exactly the float32 value of 1/255.
IMAGE_MEAN = (0.48145466, 0.4578275, 0.40821073)
IMAGE_STD = (0.26862954, 0.26130258, 0.27577711)
RESCALE_FACTOR = float(np.float32(1.0 / 255.0))

# Field numbers of the image frontends of `GenericModel` (a oneof), and of the
# `PixtralImage` message and its `Bucket`.
PIXTRAL_FIELD = 45
_RADIO_FIELD = 46
_PIXTRAL_BUCKETS = 1
_PIXTRAL_PAD_TO_BUCKET = 2
_PIXTRAL_INT_FIELDS = {
    "longest_edge": 3,
    "patch_size": 4,
    "spatial_merge_size": 5,
    "image_token_id": 6,
    "image_break_token_id": 7,
    "image_end_token_id": 8,
}
_BUCKET_HEIGHT = 1
_BUCKET_WIDTH = 2
_WIRE_VARINT = 0
_WIRE_FIXED64 = 1
_WIRE_BYTES = 2
_WIRE_FIXED32 = 5

_SECTION_MODEL = "TFLiteModel"
_SECTION_WEIGHTS = "TFLiteWeights"
_SECTION_LLM_METADATA = "LlmMetadata"
_VISION_ENCODER = "vision_encoder"
_PREFILL_DECODE = "prefill_decode"
# Vision model types this export never writes. A bundle that holds one was not
# produced for this contract.
_OTHER_VISION_MODELS = ("vision_adapter", "end_of_vision")
_VISION_DIR = "vision_encoder"
_LLM_METADATA_FILE = "LlmMetadata.binarypb"
_WEIGHTS_THRESHOLD = 256

# `GenericModel` fields that must stay unset. The runtime rejects a fixed image
# size or a patchify field next to an image frontend, and the image delimiters
# are inserted by the runtime from the frontend's token ids.
UNSET_GENERIC_MODEL_FIELDS = (
    "image_tensor_height",
    "image_tensor_width",
    "patch_width",
    "patch_height",
    "max_num_patches",
    "pooling_kernel_size",
    "emit_positions",
    "merge_patches",
    "start_of_image_token",
    "end_of_image_token",
    "image_prefix",
    "image_suffix",
)

_NO_TEMPLATE_WARNING = (
    "The bundle has no Jinja prompt template; the template used at run time"
    f" must render each image part as {vision_exportable.IMAGE_TOKEN!r}."
)


@dataclasses.dataclass(frozen=True)
class VisionPlan:
  """What a vision export produces.

  Attributes:
    config: The tower config.
    grids: The static image sizes, one signature each.
    quant: The weight recipe, one of `vision_exportable.VISION_QUANTS`.
  """

  config: vision_modeling.VisionConfig
  grids: tuple[vision_modeling.Grid, ...]
  quant: str

  @property
  def image_token_regex(self) -> str:
    """A regular expression with one group that matches the image token."""
    return "(" + re.escape(vision_exportable.IMAGE_TOKEN) + ")"

  @property
  def max_image_positions(self) -> int:
    """The most prompt positions an image takes, separators included."""
    return max(grid.num_positions for grid in self.grids)

  def pixtral(self) -> dict[str, Any]:
    """The image frontend of the bundle: the fields of `PixtralImage`.

    `pad_to_bucket` is false: the encoder has no patch mask input, so an image
    is resized to a bucket, never padded.

    Returns:
      The fields by name. `buckets` holds one `[height, width]` pair per image
      size, in the order of `grids`.
    """
    config = self.config
    return {
        "buckets": [
            [grid.image_height, grid.image_width] for grid in self.grids
        ],
        "pad_to_bucket": False,
        "longest_edge": config.max_image_size,
        "patch_size": config.patch_size,
        "spatial_merge_size": config.spatial_merge_size,
        "image_token_id": config.image_token_id,
        "image_break_token_id": config.image_break_token_id,
        "image_end_token_id": config.image_end_token_id,
    }

  def section_metadata(self) -> list[tuple[str, Any, str]]:
    """The metadata of the vision model section: `(key, value, type)`."""
    config = self.config
    return [
        (CONTRACT_KEY, CONTRACT_ID, "string"),
        ("vision_buckets", ",".join(g.name for g in self.grids), "string"),
        ("max_image_tokens", self.max_image_positions, "int32"),
        ("patch_size", config.patch_size, "int32"),
        ("spatial_merge_size", config.spatial_merge_size, "int32"),
        ("image_token_id", config.image_token_id, "int32"),
        ("image_break_token_id", config.image_break_token_id, "int32"),
        ("image_end_token_id", config.image_end_token_id, "int32"),
        ("vision_quant", self.quant, "string"),
    ]

  def contract(self) -> dict[str, Any]:
    """A JSON-serializable description of the exported contract."""
    out = {key: value for key, value, _ in self.section_metadata()}
    out["buckets"] = [
        {
            "signature": vision_exportable.signature_key(grid),
            "image_height": grid.image_height,
            "image_width": grid.image_width,
            "tokens_height": grid.tokens_height,
            "tokens_width": grid.tokens_width,
            "num_patches": grid.num_patches,
            "num_image_tokens": grid.num_image_tokens,
            "num_positions": grid.num_positions,
        }
        for grid in self.grids
    ]
    out["pixtral"] = self.pixtral()
    out["image_token_regex"] = self.image_token_regex
    out["image_mean"] = list(IMAGE_MEAN)
    out["image_std"] = list(IMAGE_STD)
    out["rescale_factor"] = RESCALE_FACTOR
    return out


def plan_vision_export(
    input_dir: str,
    *,
    image_size: Any = DEFAULT_VISION_IMAGE_SIZE,
    quant: str = DEFAULT_VISION_QUANT,
    max_num_tokens: int | None = None,
) -> VisionPlan:
  """Resolves what a vision export of a checkpoint produces.

  Args:
    input_dir: Checkpoint directory with `params.json`.
    image_size: The static image sizes: one size (`S`, `'S'`, `'HxW'` or `(H,
      W)`), a comma-separated string of sizes, or a list of sizes.
    quant: The weight recipe.
    max_num_tokens: If given, the context length of the text model; an image of
      the largest size must fit in it.

  Returns:
    The plan.

  Raises:
    ValueError: If the checkpoint has no vision tower, an image size or the
      recipe is not valid, or an image does not fit in `max_num_tokens`.
    NotImplementedError: If the tower is a variant this export does not
      implement.
  """
  config = vision_modeling.VisionConfig.from_params(
      extension_lib.read_params(input_dir)
  )
  grids = vision_modeling.resolve_grids(config, image_size)
  vision_exportable.validate_quant(quant, grids)
  plan = VisionPlan(config=config, grids=tuple(grids), quant=quant)
  if max_num_tokens is not None:
    _check_image_fits(plan, max_num_tokens)
  return plan


def _check_image_fits(plan: VisionPlan, max_num_tokens: int) -> None:
  grid = max(plan.grids, key=lambda g: g.num_positions)
  if grid.num_positions >= max_num_tokens:
    raise ValueError(
        f"An image of {grid.name} takes {grid.num_positions} positions"
        f" ({grid.num_image_tokens} image tokens and {grid.tokens_height} row"
        " separators), which does not fit in max_num_tokens"
        f" ({max_num_tokens}). Use smaller --vision_image_size buckets or a"
        " longer context."
    )


def check_prompt_template(template: str | None) -> list[str]:
  """Checks that a Jinja prompt template can render image parts.

  Args:
    template: The template, or `None` or empty if there is none.

  Returns:
    Warnings to report: one if there is no template.

  Raises:
    ValueError: If there is a template without the image token.
  """
  if not template:
    return [_NO_TEMPLATE_WARNING]
  if vision_exportable.IMAGE_TOKEN not in template:
    raise ValueError(
        "The Jinja prompt template never emits"
        f" {vision_exportable.IMAGE_TOKEN!r}: it must render each image part"
        " as that literal for the runtime to place the image embeddings."
    )
  return []


def check_llm_metadata_pbtext(path: str | None) -> list[str]:
  """`check_prompt_template` for an `LlmMetadata` text proto file."""
  if not path:
    return [_NO_TEMPLATE_WARNING]
  return check_prompt_template(_read_llm_metadata(path).jinja_prompt_template)


def vision_report(plan: VisionPlan, input_dir: str) -> dict[str, Any]:
  """Returns the `vision` entry of an export report: contract and preflight."""
  return {
      "contract": plan.contract(),
      "preflight": vision_exportable.preflight(input_dir, plan.config),
  }


def export_vision_tflite(
    plan: VisionPlan,
    input_dir: str,
    work_dir: str,
    *,
    octav_iters: int = patch.DEFAULT_OCTAV_ITERS,
) -> str:
  """Converts the tower to a `.tflite` under `<work_dir>/vision`.

  Args:
    plan: The vision plan.
    input_dir: Checkpoint directory.
    work_dir: Scratch directory.
    octav_iters: OCTAV refinement steps of the INT4 quantizer.

  Returns:
    The path of the `.tflite` file.
  """
  export_dir = os.path.join(work_dir, "vision")
  if os.path.exists(export_dir):
    shutil.rmtree(export_dir)
  return vision_exportable.export_vision_tflite(
      input_dir,
      plan.config,
      plan.grids,
      quant=plan.quant,
      work_dir=export_dir,
      octav_iters=octav_iters,
  )


# ------------------------------------------------------------------------------
# The image frontend field, at the wire level.
# ------------------------------------------------------------------------------


def _varint(value: int) -> bytes:
  if value < 0:
    raise ValueError(f"Cannot encode the negative value {value}.")
  out = bytearray()
  while True:
    low, value = value & 0x7F, value >> 7
    out.append(low | (0x80 if value else 0))
    if not value:
      return bytes(out)


def _int_field(field: int, value: int) -> bytes:
  return _varint(field << 3 | _WIRE_VARINT) + _varint(value)


def _bytes_field(field: int, payload: bytes) -> bytes:
  return _varint(field << 3 | _WIRE_BYTES) + _varint(len(payload)) + payload


def pixtral_image_bytes(pixtral: Mapping[str, Any]) -> bytes:
  """Serializes a `PixtralImage` message.

  Args:
    pixtral: The fields, as `VisionPlan.pixtral` returns them.

  Returns:
    The wire bytes, with the fields in field-number order as the protobuf
    runtime writes them.
  """
  out = bytearray()
  for height, width in pixtral["buckets"]:
    out += _bytes_field(
        _PIXTRAL_BUCKETS,
        _int_field(_BUCKET_HEIGHT, height) + _int_field(_BUCKET_WIDTH, width),
    )
  if pixtral.get("pad_to_bucket"):
    out += _int_field(_PIXTRAL_PAD_TO_BUCKET, 1)
  for name, field in _PIXTRAL_INT_FIELDS.items():
    if pixtral.get(name) is not None:
      out += _int_field(field, pixtral[name])
  return bytes(out)


def pixtral_field_bytes(pixtral: Mapping[str, Any]) -> bytes:
  """Serializes the `pixtral` field of a `GenericModel` (tag, length, body)."""
  return _bytes_field(PIXTRAL_FIELD, pixtral_image_bytes(pixtral))


def _parse_fields(data: bytes) -> list[tuple[int, int, Any]]:
  """Splits wire bytes into `(field number, wire type, value)`.

  A varint value is an int; the other wire types yield their payload bytes.

  Args:
    data: A serialized message.

  Returns:
    The fields in the order in which they appear in `data`.

  Raises:
    ValueError: If the bytes are not a well-formed message.
  """

  def varint(pos: int) -> tuple[int, int]:
    value = shift = 0
    while True:
      if pos >= len(data) or shift > 63:
        raise ValueError("Malformed varint in the serialized message.")
      byte = data[pos]
      pos += 1
      value |= (byte & 0x7F) << shift
      shift += 7
      if not byte & 0x80:
        return value, pos

  fields = []
  pos = 0
  while pos < len(data):
    tag, pos = varint(pos)
    field, wire_type = tag >> 3, tag & 7
    if wire_type == _WIRE_VARINT:
      value, pos = varint(pos)
    else:
      if wire_type == _WIRE_BYTES:
        size, pos = varint(pos)
      elif wire_type in (_WIRE_FIXED64, _WIRE_FIXED32):
        size = 8 if wire_type == _WIRE_FIXED64 else 4
      else:
        raise ValueError(f"Unsupported wire type {wire_type}.")
      if pos + size > len(data):
        raise ValueError("Truncated field in the serialized message.")
      value = data[pos : pos + size]
      pos += size
    fields.append((field, wire_type, value))
  return fields


def _parse_pixtral_image(data: bytes) -> dict[str, Any]:
  """Decodes a serialized `PixtralImage`, as `VisionPlan.pixtral` returns it."""
  names = {field: name for name, field in _PIXTRAL_INT_FIELDS.items()}
  pixtral: dict[str, Any] = {"buckets": [], "pad_to_bucket": False}
  for field, wire_type, value in _parse_fields(data):
    if field == _PIXTRAL_BUCKETS and wire_type == _WIRE_BYTES:
      sides = {_BUCKET_HEIGHT: 0, _BUCKET_WIDTH: 0}
      for side, side_type, side_value in _parse_fields(value):
        if side not in sides or side_type != _WIRE_VARINT:
          raise ValueError(f"Unexpected field {side} in a pixtral bucket.")
        sides[side] = side_value
      pixtral["buckets"].append([sides[_BUCKET_HEIGHT], sides[_BUCKET_WIDTH]])
    elif field == _PIXTRAL_PAD_TO_BUCKET and wire_type == _WIRE_VARINT:
      pixtral["pad_to_bucket"] = bool(value)
    elif field in names and wire_type == _WIRE_VARINT:
      pixtral[names[field]] = value
    else:
      raise ValueError(f"Unexpected field {field} in the pixtral frontend.")
  return pixtral


def _image_frontends(generic_model: Any) -> list[tuple[int, bytes]]:
  """Returns `(field number, payload)` of the image frontends that are set."""
  return [
      (field, bytes(value))
      for field, wire_type, value in _parse_fields(
          generic_model.SerializeToString()
      )
      if field in (PIXTRAL_FIELD, _RADIO_FIELD) and wire_type == _WIRE_BYTES
  ]


def read_pixtral(generic_model: Any) -> dict[str, Any] | None:
  """Reads the `pixtral` image frontend of a `GenericModel` message.

  The field is found in the serialized message, so it is read the same way
  whether or not the message class knows it.

  Args:
    generic_model: A `GenericModel` message.

  Returns:
    The frontend in the form of `VisionPlan.pixtral`, or `None` if it is not
    set.

  Raises:
    ValueError: If the field is set more than once or cannot be decoded.
  """
  payloads = [
      payload
      for field, payload in _image_frontends(generic_model)
      if field == PIXTRAL_FIELD
  ]
  if not payloads:
    return None
  if len(payloads) > 1:
    raise ValueError("The pixtral image frontend is set more than once.")
  return _parse_pixtral_image(payloads[0])


def set_pixtral(generic_model: Any, pixtral: Mapping[str, Any]) -> None:
  """Sets the `pixtral` image frontend of a `GenericModel` message.

  If the message class has the field, it is set as a regular field. Otherwise
  its wire bytes are merged into the message, which keeps them as an unknown
  field: they are part of the binary serialization but not of the text one.

  Args:
    generic_model: A `GenericModel` message, updated in place.
    pixtral: The frontend, as `VisionPlan.pixtral` returns it.

  Raises:
    ValueError: If the message already selects another image frontend.
  """
  payload = pixtral_image_bytes(pixtral)
  frontends = _image_frontends(generic_model)
  if frontends == [(PIXTRAL_FIELD, payload)]:
    return
  if frontends:
    raise ValueError(
        "The LLM metadata already selects an image frontend (fields"
        f" {sorted(field for field, _ in frontends)} of generic_model)."
    )
  if "pixtral" in generic_model.DESCRIPTOR.fields_by_name:
    generic_model.pixtral.ParseFromString(payload)
  else:
    generic_model.MergeFromString(_bytes_field(PIXTRAL_FIELD, payload))


# ------------------------------------------------------------------------------
# D. Attach.
# ------------------------------------------------------------------------------


def _read_llm_metadata(path: str) -> Any:
  """Parses an `LlmMetadata` file, text or binary."""
  with open(path, "rb") as f:
    data = f.read()
  message = llm_metadata_pb2.LlmMetadata()
  try:
    text_format.Parse(data.decode("utf-8"), message)
    return message
  except (UnicodeDecodeError, text_format.ParseError):
    message = llm_metadata_pb2.LlmMetadata()
    message.ParseFromString(data)
    return message


def describe_image_input(llm_metadata: Any, plan: VisionPlan) -> list[str]:
  """Describes the image input of the vision encoder in the LLM metadata.

  Sets the `generic_model` fields the runtime needs to turn an image into the
  encoder's input and to place its output in a prompt: the image frontend with
  the buckets, the normalization and the image placeholder; and clears the
  fields that select another image path.

  Args:
    llm_metadata: An `LlmMetadata` message, updated in place.
    plan: The vision plan.

  Returns:
    Warnings to report.

  Raises:
    ValueError: If the metadata is for another model type or image frontend,
      an image does not fit in its `max_num_tokens`, or its prompt template
      cannot render image parts.
  """
  model_type = llm_metadata.llm_model_type
  active = model_type.WhichOneof("model_type")
  if active not in (None, "generic_model"):
    raise ValueError(
        f"The LLM metadata is for model type '{active}'; the vision encoder"
        " needs 'generic_model'."
    )
  if llm_metadata.max_num_tokens > 0:
    _check_image_fits(plan, llm_metadata.max_num_tokens)
  warnings = check_prompt_template(llm_metadata.jinja_prompt_template)
  generic = model_type.generic_model
  set_pixtral(generic, plan.pixtral())
  generic.image_enabled = True
  generic.delimiter_regex = plan.image_token_regex
  generic.image_token_regex = plan.image_token_regex
  generic.ClearField("normalization_config")
  generic.normalization_config.mean.extend(IMAGE_MEAN)
  generic.normalization_config.std.extend(IMAGE_STD)
  generic.normalization_config.rescale_factor = RESCALE_FACTOR
  # The runtime adds the end token from the frontend's token ids.
  generic.add_image_end = False
  for field in UNSET_GENERIC_MODEL_FIELDS:
    generic.ClearField(field)
  return warnings


def _toml_sections(toml_path: str) -> list[dict[str, Any]]:
  with open(toml_path, "rb") as f:
    return list(tomllib.load(f).get("section", []))


def _section_path(toml_path: str, section: Mapping[str, Any]) -> str:
  path = section["data_path"]
  if os.path.isabs(path):
    return path
  return os.path.join(os.path.dirname(toml_path), path)


def _model_type(section: Mapping[str, Any]) -> str:
  return str(section.get("model_type", "")).lower()


def _toml_value(value: Any) -> str:
  return json.dumps(value) if isinstance(value, str) else str(int(value))


def _vision_sections_toml(plan: VisionPlan, has_weights: bool) -> str:
  """Returns the `model.toml` text of the sections of the vision encoder."""
  metadata = "".join(
      f'  {{ key = "{key}", value = {_toml_value(value)},'
      f' value_type = "{value_type}" }},\n'
      for key, value, value_type in plan.section_metadata()
  )
  sections = (
      "\n[[section]]\n"
      f'section_type = "{_SECTION_MODEL}"\n'
      f'model_type = "{_VISION_ENCODER}"\n'
      f'data_path = "{_VISION_DIR}/model.tflite"\n'
      f"additional_metadata = [\n{metadata}]\n"
  )
  if has_weights:
    sections += (
        "\n[[section]]\n"
        f'section_type = "{_SECTION_WEIGHTS}"\n'
        f'model_type = "{_VISION_ENCODER}"\n'
        f'data_path = "{_VISION_DIR}/{patch.WEIGHT_GROUP}"\n'
    )
  return sections


def _write_binary_llm_metadata(
    toml_path: str, section: Mapping[str, Any], llm_metadata: Any
) -> None:
  """Stores the LLM metadata of an unpacked bundle as a binary file.

  An unpacked bundle holds the metadata as text, which cannot carry a field
  the message class does not know. The message is written next to it in binary
  form and the section in `model.toml` is pointed at the new file.

  Args:
    toml_path: The `model.toml` of the unpacked bundle.
    section: The parsed `LlmMetadata` section of `model.toml`.
    llm_metadata: The message to store.
  """
  binary_path = os.path.join(os.path.dirname(toml_path), _LLM_METADATA_FILE)
  with open(binary_path, "wb") as f:
    f.write(llm_metadata.SerializeToString())
  old = f"data_path = {json.dumps(section['data_path'])}"
  new = f"data_path = {json.dumps(_LLM_METADATA_FILE)}"
  with open(toml_path, "r") as f:
    lines = f.read().split("\n")
  matches = [index for index, line in enumerate(lines) if line.strip() == old]
  if len(matches) != 1:
    raise ValueError(
        f"Cannot find the LLM metadata section ({old}) in {toml_path}."
    )
  lines[matches[0]] = new
  with open(toml_path, "w") as f:
    f.write("\n".join(lines))


def attach_vision_sections(
    toml_path: str, vision_tflite: str, plan: VisionPlan
) -> dict[str, Any]:
  """Adds the vision encoder to an unpacked bundle.

  The weights of the encoder are moved to a weights file next to the model,
  both are appended to `model.toml` as sections, and the LLM metadata of the
  bundle is updated (`describe_image_input`) and stored in binary form. With
  the `fp16` recipe the weights are constants behind `DEQUANTIZE` ops, which
  stay in the model: there is no weights section then. The other sections are
  not touched. Pack the bundle with
  `weights_in_model_graph=True` afterwards, so that every section is written
  as it is, and do not unpack and pack the result again with a tool whose
  metadata schema lacks the image frontend: that drops it.

  Args:
    toml_path: The `model.toml` of the unpacked bundle.
    vision_tflite: The `.tflite` vision encoder, weights in the file.
    plan: The vision plan.

  Returns:
    `tflite_bytes` and `weights_bytes` of the model and weights sections
    (`weights_bytes` is 0 if there is no weights section), and `warnings`.

  Raises:
    ValueError: If the bundle already has a vision model, its text model takes
      token ids instead of embeddings, it has no embedder, or its LLM metadata
      cannot describe the image input.
  """
  sections = _toml_sections(toml_path)
  by_type: dict[str, list[dict[str, Any]]] = {}
  for section in sections:
    by_type.setdefault(section.get("section_type", ""), []).append(section)
  models = by_type.get(_SECTION_MODEL, [])
  for section in models:
    model_type = _model_type(section)
    if model_type.endswith((_VISION_ENCODER,) + _OTHER_VISION_MODELS):
      raise ValueError(
          f"The bundle already has a vision model ('{model_type}')."
      )
  text_models = [s for s in models if _model_type(s).endswith(_PREFILL_DECODE)]
  if len(text_models) != 1:
    raise ValueError("The bundle has no prefill/decode model section.")
  with open(_section_path(toml_path, text_models[0]), "rb") as f:
    problems = verify.check_embeddings_input(
        verify.load_model(f.read()), plan.config.text_dim
    )
  if problems:
    raise ValueError(
        "The text model of the bundle does not take embeddings (export it"
        " with --embeddings_input):\n"
        + "\n".join(problems)
    )
  # The runtime embeds the row separators of an image with the embedder.
  if not any(_model_type(s).endswith("embedder") for s in models):
    raise ValueError("The bundle has no embedder model section.")
  metadata_sections = by_type.get(_SECTION_LLM_METADATA, [])
  if len(metadata_sections) != 1:
    raise ValueError("The bundle has no LLM metadata section.")

  llm_metadata = _read_llm_metadata(
      _section_path(toml_path, metadata_sections[0])
  )
  warnings = describe_image_input(llm_metadata, plan)
  _write_binary_llm_metadata(toml_path, metadata_sections[0], llm_metadata)

  vision_dir = pathlib.Path(os.path.dirname(toml_path)) / _VISION_DIR
  if vision_dir.exists():
    shutil.rmtree(vision_dir)
  externalize_tflite_flatbuffer.externalize(
      pathlib.Path(vision_tflite),
      vision_dir,
      patch.WEIGHT_GROUP,
      _WEIGHTS_THRESHOLD,
  )
  weights_bytes = os.path.getsize(vision_dir / patch.WEIGHT_GROUP)
  with open(toml_path, "a") as f:
    f.write(_vision_sections_toml(plan, has_weights=weights_bytes > 0))
  return {
      "tflite_bytes": os.path.getsize(vision_dir / "model.tflite"),
      "weights_bytes": weights_bytes,
      "warnings": warnings,
  }


def attach_vision_encoder(
    litertlm_in: str,
    litertlm_out: str,
    vision_tflite: str,
    plan: VisionPlan,
    work_dir: str,
) -> dict[str, Any]:
  """Adds the vision encoder to a bundle.

  Args:
    litertlm_in: A bundle whose text model takes embeddings.
    litertlm_out: The bundle to write.
    vision_tflite: The `.tflite` vision encoder.
    plan: The vision plan.
    work_dir: Scratch directory.

  Returns:
    See `attach_vision_sections`.
  """
  unpack_dir = os.path.join(work_dir, "vision_unpacked")
  if os.path.exists(unpack_dir):
    shutil.rmtree(unpack_dir)
  toml_path = litertlm_builder.unpack(litertlm_in, unpack_dir)
  attached = attach_vision_sections(toml_path, vision_tflite, plan)
  os.makedirs(os.path.dirname(os.path.abspath(litertlm_out)), exist_ok=True)
  # The sections are written as they are: weights are already external and
  # the bytes of the other sections must not change.
  litertlm_builder.pack(toml_path, litertlm_out, weights_in_model_graph=True)
  return attached


# ------------------------------------------------------------------------------
# E. Verify.
# ------------------------------------------------------------------------------


def _text(value: Any) -> str:
  if value is None:
    return ""
  if isinstance(value, (bytes, bytearray)):
    return bytes(value).decode("utf-8")
  return str(value)


def read_section_metadata(litertlm_path: str) -> list[dict[str, Any]]:
  """Returns the key-value metadata of every section of a bundle, in order."""
  header = litertlm_peek.read_litertlm_header(litertlm_path, io.StringIO())
  section_metadata = header.SectionMetadata()
  out = []
  for i in range(section_metadata.ObjectsLength() if section_metadata else 0):
    section = section_metadata.Objects(i)
    items = {}
    for j in range(section.ItemsLength()):
      item = litertlm_peek.kvp_to_dict(section.Items(j))
      items[item["key"]] = item["value"]
    out.append(items)
  return out


def read_llm_metadata(litertlm_path: str) -> Any:
  """Returns the `LlmMetadata` of a bundle."""
  sections = [
      s
      for s in verify.read_sections(litertlm_path)
      if s.data_type == "LlmMetadataProto"
  ]
  if len(sections) != 1:
    raise ValueError(f"{litertlm_path} has no LLM metadata section.")
  with open(litertlm_path, "rb") as f:
    f.seek(sections[0].begin)
    return llm_metadata_pb2.LlmMetadata.FromString(
        f.read(sections[0].end - sections[0].begin)
    )


def check_llm_metadata(llm_metadata: Any, plan: VisionPlan) -> list[str]:
  """Checks the image fields of the LLM metadata of a bundle.

  Args:
    llm_metadata: The `LlmMetadata` message of the bundle.
    plan: The vision plan.

  Returns:
    The problems found.
  """
  problems = []
  model_type = llm_metadata.llm_model_type
  if model_type.WhichOneof("model_type") != "generic_model":
    return ["the LLM metadata has no generic_model."]
  generic = model_type.generic_model
  wanted = {
      "image_enabled": True,
      "delimiter_regex": plan.image_token_regex,
      "image_token_regex": plan.image_token_regex,
      "add_image_end": False,
  }
  for field, value in wanted.items():
    got = getattr(generic, field) if generic.HasField(field) else None
    if got != value:
      problems.append(f"generic_model.{field} is {got!r}, expected {value!r}.")
  try:
    pixtral = read_pixtral(generic)
  except ValueError as error:
    problems.append(f"generic_model.pixtral cannot be read: {error}")
  else:
    if pixtral is None:
      problems.append(
          f"generic_model.pixtral (field {PIXTRAL_FIELD}) is not set; a tool"
          " that rewrites the metadata without knowing the field drops it."
      )
    elif pixtral != plan.pixtral():
      problems.append(
          f"generic_model.pixtral is {pixtral}, expected {plan.pixtral()}."
      )
  normalization = generic.normalization_config
  got = (
      list(normalization.mean),
      list(normalization.std),
      normalization.rescale_factor,
  )
  want = (
      [float(np.float32(value)) for value in IMAGE_MEAN],
      [float(np.float32(value)) for value in IMAGE_STD],
      RESCALE_FACTOR,
  )
  if got != want:
    problems.append(
        f"generic_model.normalization_config is {got}, expected {want}."
    )
  for field in UNSET_GENERIC_MODEL_FIELDS:
    if generic.HasField(field):
      problems.append(f"generic_model.{field} is set; it must stay unset.")
  if 0 < llm_metadata.max_num_tokens <= plan.max_image_positions:
    problems.append(
        f"max_num_tokens ({llm_metadata.max_num_tokens}) does not exceed the"
        f" positions of an image ({plan.max_image_positions})."
    )
  return problems


def verify_vision_bundle(
    litertlm_path: str, plan: VisionPlan, *, strict: bool = True
) -> dict[str, Any]:
  """Verifies the vision part of a bundle.

  Checked: the vision model and weights sections and their metadata, the graph
  (`vision_exportable.check_vision_graph`), that its weights are in the weights
  section, that no other vision model is present, that the text model takes
  embeddings from an embedder model, and the image fields of the LLM metadata,
  read from the file itself.

  Args:
    litertlm_path: The `.litertlm` file.
    plan: The vision plan.
    strict: Whether to raise if a problem is found.

  Returns:
    A report with the `problems`, the `signatures` and their `op_counts`.

  Raises:
    ValueError: If `strict` and a problem is found.
  """
  problems: list[str] = []
  report: dict[str, Any] = {"problems": problems}
  sections = verify.read_sections(litertlm_path)
  metadata = read_section_metadata(litertlm_path)
  model_index = weights_index = None
  for index, section in enumerate(sections):
    model_type = section.model_type.lower()
    if model_type.endswith(_OTHER_VISION_MODELS):
      problems.append(f"unexpected vision model section '{model_type}'.")
    if not model_type.endswith(_VISION_ENCODER):
      continue
    if section.data_type == _SECTION_MODEL and model_index is None:
      model_index = index
    elif section.data_type == _SECTION_WEIGHTS and weights_index is None:
      weights_index = index
    else:
      problems.append(f"unexpected section {section.data_type} '{model_type}'.")
  if model_index is None:
    problems.append("the bundle has no vision model section.")
  else:
    for key, value, _ in plan.section_metadata():
      if metadata[model_index].get(key) != value:
        problems.append(
            f"vision section metadata '{key}' is"
            f" {metadata[model_index].get(key)!r}, expected {value!r}."
        )
    model_t = verify.load_model(
        verify.read_model_section(litertlm_path, _VISION_ENCODER)
    )
    problems.extend(
        vision_exportable.check_vision_graph(
            model_t, plan.config, plan.grids, quant=plan.quant
        )
    )
    report["signatures"] = verify.signature_keys(model_t)
    report["op_counts"] = {
        key: vision_exportable.op_counts(model_t, key)
        for key in report["signatures"]
    }
    groups = [_text(g.name) for g in model_t.externalBufferGroups or []]
    externals = model_t.externalBuffers or []
    report["external_buffers"] = len(externals)
    # Weights behind `DEQUANTIZE` ops (`fp16`) stay in the model.
    wants_external = plan.quant != vision_exportable.QUANT_FP16
    if wants_external != bool(externals):
      problems.append(
          f"the vision model has {len(externals)} external weight buffers;"
          f" vision_quant='{plan.quant}' has"
          f" {'its weights' if wants_external else 'none'} in the weights"
          " section."
      )
    if bool(externals) != (weights_index is not None):
      problems.append(
          f"the vision model has {len(externals)} external weight buffers and"
          f" the bundle has {'a' if weights_index is not None else 'no'}"
          " vision weights section."
      )
    weights_size = 0
    if weights_index is not None:
      weights = sections[weights_index]
      weights_size = weights.end - weights.begin
    for external in externals:
      group = int(external.group)
      if group >= len(groups) or groups[group] != patch.WEIGHT_GROUP:
        problems.append(
            f"vision weight buffer {external.id} is not in group"
            f" '{patch.WEIGHT_GROUP}'."
        )
      if int(external.offset) + int(external.length) > weights_size:
        problems.append(
            f"vision weight buffer {external.id} exceeds the weights section."
        )
  try:
    text_model = verify.load_model(
        verify.read_model_section(litertlm_path, _PREFILL_DECODE)
    )
    problems.extend(
        verify.check_embeddings_input(text_model, plan.config.text_dim)
    )
    problems.extend(
        verify.check_embedder(
            verify.read_model_section(litertlm_path, "embedder"),
            plan.config.text_dim,
        )
    )
  except ValueError as error:
    problems.append(str(error))
  try:
    problems.extend(check_llm_metadata(read_llm_metadata(litertlm_path), plan))
  except ValueError as error:
    problems.append(str(error))
  if strict and problems:
    raise ValueError(
        f"{litertlm_path} failed vision verification:\n" + "\n".join(problems)
    )
  return report


# ------------------------------------------------------------------------------
# Driver.
# ------------------------------------------------------------------------------


def run_vision_export(
    *,
    input_dir: str,
    output_dir: str,
    work_dir: str | None = None,
    image_size: Any = DEFAULT_VISION_IMAGE_SIZE,
    quant: str = DEFAULT_VISION_QUANT,
    octav_iters: int = patch.DEFAULT_OCTAV_ITERS,
    litertlm_in: str | None = None,
    litertlm_out: str | None = None,
    dry_run: bool = False,
    verify_export: bool = True,
    keep_work_dir: bool = False,
) -> dict[str, Any]:
  """Exports the vision tower of a checkpoint; returns the export report.

  Args:
    input_dir: Checkpoint directory.
    output_dir: Receives the outputs and `vision_export_report.json`.
    work_dir: Scratch directory; defaults to `<output_dir>/vision_work`.
    image_size: The static image sizes: one size (`S`, `'S'`, `'HxW'` or `(H,
      W)`), a comma-separated string of sizes, or a list of sizes.
    quant: The weight recipe.
    octav_iters: OCTAV refinement steps of the INT4 quantizer.
    litertlm_in: A bundle whose text model takes embeddings. If given, the
      encoder is added to it; otherwise only `vision_encoder.tflite` is written.
    litertlm_out: The bundle to write; defaults to
      `<output_dir>/model.litertlm`.
    dry_run: Only resolve the plan and run the preflight.
    verify_export: Whether to verify the result.
    keep_work_dir: Whether to keep the scratch directory.

  Returns:
    The report, also written to `<output_dir>/vision_export_report.json`
    unless `dry_run`.

  Raises:
    ValueError: If the options are not valid, or the preflight or the
      verification finds problems.
  """
  plan = plan_vision_export(input_dir, image_size=image_size, quant=quant)
  report: dict[str, Any] = {
      "input_dir": input_dir,
      "vision": vision_report(plan, input_dir),
  }
  vision = report["vision"]
  if dry_run:
    return report
  if vision["preflight"]["problems"]:
    raise ValueError(
        "The checkpoint does not fit the vision tower:\n"
        + "\n".join(vision["preflight"]["problems"])
    )
  if work_dir is None:
    work_dir = os.path.join(output_dir, "vision_work")
  os.makedirs(work_dir, exist_ok=True)
  os.makedirs(output_dir, exist_ok=True)
  vision_tflite = export_vision_tflite(
      plan, input_dir, work_dir, octav_iters=octav_iters
  )
  if litertlm_in:
    litertlm_path = litertlm_out or os.path.join(output_dir, LITERTLM_NAME)
    vision.update(
        attach_vision_encoder(
            litertlm_in, litertlm_path, vision_tflite, plan, work_dir
        )
    )
    report["litertlm_path"] = litertlm_path
    report["litertlm_bytes"] = os.path.getsize(litertlm_path)
    if verify_export:
      vision["verification"] = verify_vision_bundle(litertlm_path, plan)
  else:
    tflite_path = os.path.join(output_dir, VISION_TFLITE_NAME)
    shutil.copyfile(vision_tflite, tflite_path)
    report["tflite_path"] = tflite_path
    vision["tflite_bytes"] = os.path.getsize(tflite_path)
    if verify_export:
      problems = vision_exportable.check_vision_graph(
          tflite_path, plan.config, plan.grids, quant=plan.quant
      )
      if problems:
        raise ValueError(
            f"{tflite_path} failed verification:\n" + "\n".join(problems)
        )
      signatures = [vision_exportable.signature_key(g) for g in plan.grids]
      vision["verification"] = {
          "problems": problems,
          "signatures": signatures,
          "op_counts": {
              key: vision_exportable.op_counts(tflite_path, key)
              for key in signatures
          },
      }
  with open(os.path.join(output_dir, REPORT_NAME), "w") as f:
    json.dump(report, f, indent=2)
  if not keep_work_dir:
    shutil.rmtree(work_dir, ignore_errors=True)
  return report


def _define_flags() -> dict[str, Any]:
  """Defines the flags of the standalone binary.

  They share names with flags of `export_nemochonk_main`, which imports this
  module, so they are only defined when this module is the program.

  Returns:
    The flag holders by flag name.
  """
  return {
      "input_dir": flags.DEFINE_string(
          "input_dir",
          None,
          "Checkpoint directory (params.json, tekken.json, shards).",
      ),
      "output_dir": flags.DEFINE_string(
          "output_dir",
          None,
          "Directory for the outputs and vision_export_report.json.",
      ),
      "work_dir": flags.DEFINE_string(
          "work_dir",
          None,
          "Scratch directory. Defaults to <output_dir>/vision_work.",
      ),
      "litertlm_in": flags.DEFINE_string(
          "litertlm_in",
          None,
          "A bundle exported with --embeddings_input to add the vision encoder"
          " to. Without it only vision_encoder.tflite is written.",
      ),
      "litertlm_out": flags.DEFINE_string(
          "litertlm_out",
          None,
          "The bundle to write. Defaults to <output_dir>/model.litertlm.",
      ),
      "octav_iters": flags.DEFINE_integer(
          "octav_iters",
          patch.DEFAULT_OCTAV_ITERS,
          "OCTAV clipping refinement steps of the INT4 quantizer (0: abs-max).",
          lower_bound=0,
      ),
      "dry_run": flags.DEFINE_bool(
          "dry_run",
          False,
          "Print the plan and the preflight report as JSON and exit, without"
          " reading tensor data.",
      ),
      "verify": flags.DEFINE_bool("verify", True, "Verify the result."),
      "keep_work_dir": flags.DEFINE_bool(
          "keep_work_dir", False, "Keep the scratch directory."
      ),
  }


_FLAGS: dict[str, Any] = {}


def main(argv: Sequence[str]) -> None:
  if len(argv) > 1:
    raise app.UsageError(f"Unexpected positional arguments: {argv[1:]}")
  values = {name: holder.value for name, holder in _FLAGS.items()}
  if not values["input_dir"]:
    raise app.UsageError("--input_dir is required.")
  if not values["output_dir"] and not values["dry_run"]:
    raise app.UsageError("--output_dir is required unless --dry_run.")
  report = run_vision_export(
      input_dir=values["input_dir"],
      output_dir=values["output_dir"],
      work_dir=values["work_dir"],
      image_size=VISION_IMAGE_SIZE.value,
      quant=VISION_QUANT.value,
      octav_iters=values["octav_iters"],
      litertlm_in=values["litertlm_in"],
      litertlm_out=values["litertlm_out"],
      dry_run=values["dry_run"],
      verify_export=values["verify"],
      keep_work_dir=values["keep_work_dir"],
  )
  print(json.dumps(report, indent=2))
  problems = report["vision"]["preflight"]["problems"]
  if problems:
    raise app.UsageError(
        "The checkpoint does not fit the vision tower:\n" + "\n".join(problems)
    )


if __name__ == "__main__":
  _FLAGS.update(_define_flags())
  app.run(main)
