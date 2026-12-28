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
"""Export of the NemoChonk vision tower to a `.tflite` vision encoder.

The exported model has one signature per static image size (bucket),
`vision_{H}x{W}`. Each maps a normalized NHWC image `images` (`[1, H, W, C]`,
float32) to `features` (`[1, T, E]`, float32): one embedding per image token,
row by row, in the width of the text model. The patch merger and the adapter
are part of the graph, and the signatures share one set of weights. The
separators between rows of image tokens are not part of the output.

* `VisionCheckpoint` reads the tower's tensors from the safetensors shards, one
  tensor at a time, and `preflight` checks them from the shard headers only.
* `export_vision_tflite` builds the tower with storage-less parameters, swaps
  its lowering points for composites (`odml.rms_norm` and an unmasked
  `odml.scaled_dot_product_attention`), applies a weight recipe and converts
  it while the weights are streamed from the checkpoint.
* `check_vision_graph` checks the result against what the config implies.

Weight recipes (`VISION_QUANTS`):

* `int8`: the linears are per-row symmetric INT8, quantized while streamed.
* `int4`: the linears of the transformer blocks are OCTAV INT4 with one scale
  per 32 inputs; the patch merger and the adapter are INT8.
* `fp32`: float32 weights.
* `fp16`: float16 weights behind `DEQUANTIZE` ops, cast after conversion.

In `int8` and `int4` the patch embedding stays float32: it is the layer that
reads the pixels, it is small, and its input width (`P * P * C`) is not a
multiple of what the integer matrix kernels of accelerators take.

There is no `bf16` recipe: the converter stores bfloat16 parameters as float32
constants, so such a model would be an `fp32` one. `fp16` holds the values of a
bfloat16 checkpoint exactly, except below `2 ** -17` in magnitude.
"""

import collections
from collections.abc import Mapping, Sequence
import json
import math
import os
import types
from typing import Any

from litert_torch.backend import composite
from litert_torch.generative.export_hf.core import export_lib
from litert_torch.generative.export_hf.core import exportable_module
from litert_torch.generative.export_hf.core import exportable_module_config
from litert_torch.generative.export_hf.core import weights_loader as weights_loader_lib
from litert_torch.generative.export_hf.experimental.composites import bidirectional_sdpa as bidirectional_sdpa_lib
from litert_torch.generative.export_hf.model_ext import extension as model_ext_extension
from litert_torch.generative.export_hf.model_ext.nemochonk import extension as extension_lib
from litert_torch.generative.export_hf.model_ext.nemochonk import patch
from litert_torch.generative.export_hf.model_ext.nemochonk import verify_nemochonk_export as verify
from litert_torch.generative.export_hf.model_ext.nemochonk import vision_modeling
import torch
from torch import nn

from tensorflow.lite.python import schema_py_generated as schema  # pylint: disable=g-direct-tensorflow-import

QUANT_INT8 = "int8"
QUANT_INT4 = "int4"
QUANT_FP32 = "fp32"
QUANT_FP16 = "fp16"
VISION_QUANTS = (QUANT_INT8, QUANT_INT4, QUANT_FP32, QUANT_FP16)
# Not a recipe (see the module docstring); named to refuse it with a reason.
QUANT_BF16 = "bf16"
DEFAULT_VISION_QUANT = QUANT_INT8

RMS_NORM_COMPOSITE = "odml.rms_norm"
SDPA_COMPOSITE = bidirectional_sdpa_lib.COMPOSITE_NAME

# Ops of the signature subgraph. Every one is accepted by the default partition
# policy of the TensorRT-RTX compiler plugin.
TRT_ALLOWED_OPS = frozenset({
    "RESHAPE",
    "TRANSPOSE",
    "FULLY_CONNECTED",
    "STABLEHLO_COMPOSITE",
    "MUL",
    "ADD",
    "LOGISTIC",
    "SLICE",
    "CONCATENATION",
    "GELU",
})
# Ops a recipe adds to `TRT_ALLOWED_OPS`.
_RECIPE_OPS = {QUANT_FP16: frozenset({"DEQUANTIZE"})}

# The INT4 matrix kernel of the TensorRT-RTX plugin takes activations in groups
# of this many rows, so an INT4 tower needs a patch count that is a multiple.
INT4_ACTIVATION_ROWS = 128

IMAGE_TOKEN = "[IMG]"
IMAGE_BREAK_TOKEN = "[IMG_BREAK]"
IMAGE_END_TOKEN = "[IMG_END]"
TEKKEN_FILE = "tekken.json"

_MODEL_TYPE = "nemochonk_vision"
_TOWER_PREFIX = "tower."
_FP16_RECIPE_FILE = "vision_fp16_recipe.json"
_FP16_RECIPE = [{
    "regex": ".*",
    "operation": "FULLY_CONNECTED",
    "algorithm_key": "float_casting",
    "op_config": {
        "weight_tensor_config": {"num_bits": 16, "dtype": "FLOAT"},
        "compute_precision": "FLOAT",
        "explicit_dequantize": True,
    },
}]

_FLOAT_DTYPES = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "F64": torch.float64,
}

_KIND_INT8 = "int8"
_KIND_INT4 = "int4"
_KIND_FLOAT = "float"
# The module name of the patch embedding in `vision_modeling.VisionTower`.
_PATCH_EMBED = "patch_embed"

_BUILTIN_NAMES = {
    value: name
    for name, value in vars(schema.BuiltinOperator).items()
    if isinstance(value, int) and not name.startswith("_")
}
_TENSOR_TYPE_NAMES = {
    value: name
    for name, value in vars(schema.TensorType).items()
    if isinstance(value, int) and not name.startswith("_")
}


def validate_quant(quant: str, grids: Sequence[vision_modeling.Grid]) -> None:
  """Checks that a weight recipe can be used for a set of image sizes.

  Args:
    quant: One of `VISION_QUANTS`.
    grids: The static image sizes.

  Raises:
    ValueError: If the recipe is unknown or `bf16`, or is `int4` and a size
      has a patch count the INT4 kernel cannot take.
  """
  if quant == QUANT_BF16:
    raise ValueError(
        "vision_quant='bf16' is not supported: the converter stores bfloat16"
        " parameters as FLOAT32 constants, so the model would be an 'fp32'"
        " one. Use 'fp16' for 16-bit float weights (it holds bfloat16"
        " checkpoint values exactly, except below 2**-17 in magnitude), or"
        " 'fp32'."
    )
  if quant not in VISION_QUANTS:
    raise ValueError(
        f"Unknown vision_quant: {quant!r} (expected one of {VISION_QUANTS})."
    )
  if quant != QUANT_INT4:
    return
  for grid in grids:
    if grid.num_patches % INT4_ACTIVATION_ROWS != 0:
      raise ValueError(
          "vision_quant='int4' needs a patch count that is a multiple of"
          f" {INT4_ACTIVATION_ROWS}; an image of {grid.name} has"
          f" {grid.num_patches} patches. Use another image size or"
          " vision_quant='int8'."
      )


# ------------------------------------------------------------------------------
# Checkpoint.
# ------------------------------------------------------------------------------


class VisionCheckpoint:
  """Reads float tensors of a checkpoint directory, one tensor at a time.

  Only the shard headers are read when the object is created.
  """

  def __init__(self, weights_dir: str):
    self.index = extension_lib.read_safetensors_index(weights_dir)
    self._files: dict[str, Any] = {}

  def __enter__(self) -> "VisionCheckpoint":
    return self

  def __exit__(self, *unused_exc_info: Any) -> None:
    self.close()

  def close(self) -> None:
    for f in self._files.values():
      f.close()
    self._files = {}

  def _entry(self, key: str) -> extension_lib.TensorEntry:
    entry = self.index.get(key)
    if entry is None:
      raise KeyError(key)
    if entry.dtype not in _FLOAT_DTYPES:
      raise ValueError(
          f"Checkpoint tensor '{key}' has dtype {entry.dtype}; expected one of"
          f" {sorted(_FLOAT_DTYPES)}."
      )
    return entry

  def _read(
      self, key: str, entry: extension_lib.TensorEntry, begin: int, size: int
  ) -> torch.Tensor:
    if entry.path not in self._files:
      self._files[entry.path] = open(entry.path, "rb")
    f = self._files[entry.path]
    f.seek(begin)
    data = bytearray(f.read(size))
    if len(data) != size:
      raise ValueError(f"Checkpoint tensor '{key}' is truncated.")
    return torch.frombuffer(data, dtype=_FLOAT_DTYPES[entry.dtype])

  def read(self, key: str) -> torch.Tensor:
    """Returns a tensor in its checkpoint dtype.

    Args:
      key: The checkpoint key.

    Raises:
      KeyError: If the checkpoint has no such tensor.
      ValueError: If the tensor is not a float tensor or is truncated.
    """
    entry = self._entry(key)
    itemsize = _FLOAT_DTYPES[entry.dtype].itemsize
    size = math.prod(entry.shape) * itemsize
    if entry.end - entry.begin != size:
      raise ValueError(f"Checkpoint tensor '{key}' is truncated.")
    return self._read(key, entry, entry.begin, size).reshape(entry.shape)


def load_eager_tower(
    weights_dir: str,
    config: vision_modeling.VisionConfig,
    grids: Sequence[vision_modeling.Grid],
) -> vision_modeling.VisionTower:
  """Loads the eager float32 reference tower of a checkpoint.

  Args:
    weights_dir: Directory with the safetensors shards.
    config: The tower config.
    grids: The static image sizes.

  Returns:
    The tower in eval mode with every parameter loaded.
  """
  with VisionCheckpoint(weights_dir) as checkpoint:
    tower = vision_modeling.VisionTower(config, grids).eval()
    return vision_modeling.load_parameters(tower, checkpoint.read)


def check_image_tokens(
    tekken: Mapping[str, Any], config: vision_modeling.VisionConfig
) -> tuple[dict[str, str | None], list[str]]:
  """Checks the image token ids of the config against the tokenizer.

  Args:
    tekken: The parsed `tekken.json`.
    config: The tower config.

  Returns:
    `(token strings by role, problems)`.
  """
  by_rank = {
      entry.get("rank"): entry.get("token_str")
      for entry in tekken.get("special_tokens", [])
      if isinstance(entry, Mapping)
  }
  wanted = (
      ("image_token", config.image_token_id, IMAGE_TOKEN),
      ("image_break_token", config.image_break_token_id, IMAGE_BREAK_TOKEN),
      ("image_end_token", config.image_end_token_id, IMAGE_END_TOKEN),
  )
  tokens: dict[str, str | None] = {}
  problems = []
  for role, token_id, expected in wanted:
    tokens[role] = by_rank.get(token_id)
    if tokens[role] != expected:
      problems.append(
          f"Tokenizer special token {token_id} is {tokens[role]!r}; the"
          f" {role} must be {expected!r}."
      )
  return tokens, problems


def preflight(
    input_dir: str, config: vision_modeling.VisionConfig
) -> dict[str, Any]:
  """Checks the checkpoint against the tower, from the shard headers only.

  Every tensor of the tower must exist as a float tensor of the expected shape,
  the checkpoint must hold no other vision tensor (a bias, another projector),
  and the tokenizer must name the image tokens.

  Args:
    input_dir: Checkpoint directory with the shards and `tekken.json`.
    config: The tower config.

  Returns:
    A JSON-serializable report. `problems` is empty if the checkpoint fits.
    `manifest_sha256` is the hash of the manifest (see
    `vision_modeling.manifest_tsv`) of the tower tensors found.
  """
  index = extension_lib.read_safetensors_index(input_dir)
  expected = vision_modeling.expected_checkpoint_tensors(config)
  problems: list[str] = []
  manifest = []
  checkpoint_bytes = 0
  num_parameters = 0
  for name, shape in expected.items():
    entry = index.get(name)
    if entry is None:
      problems.append(f"Checkpoint tensor '{name}' is missing.")
      continue
    num_bytes = entry.end - entry.begin
    manifest.append(
        vision_modeling.manifest_line(name, entry.dtype, entry.shape, num_bytes)
    )
    checkpoint_bytes += num_bytes
    num_parameters += math.prod(entry.shape)
    dtype = _FLOAT_DTYPES.get(entry.dtype)
    if dtype is None:
      problems.append(
          f"Checkpoint tensor '{name}' has dtype {entry.dtype}; expected one"
          f" of {sorted(_FLOAT_DTYPES)}."
      )
    elif entry.shape != shape:
      problems.append(
          f"Checkpoint tensor '{name}' has shape {entry.shape}, expected"
          f" {shape}."
      )
    elif num_bytes != math.prod(shape) * dtype.itemsize:
      problems.append(f"Checkpoint tensor '{name}' is truncated.")
  for name in sorted(index):
    if name not in expected and name.startswith(
        vision_modeling.CHECKPOINT_KEY_PREFIXES
    ):
      problems.append(
          f"Checkpoint tensor '{name}' is not part of the supported vision"
          " tower."
      )

  tokens: dict[str, str | None] = {}
  tekken_path = os.path.join(input_dir, TEKKEN_FILE)
  if os.path.isfile(tekken_path):
    with open(tekken_path, "rb") as f:
      tokens, token_problems = check_image_tokens(json.load(f), config)
    problems.extend(token_problems)
  else:
    problems.append(f"{tekken_path} is missing.")
  return {
      "num_tensors": len(manifest),
      "num_expected_tensors": len(expected),
      "num_parameters": num_parameters,
      "checkpoint_bytes": checkpoint_bytes,
      "manifest_sha256": vision_modeling.manifest_sha256("".join(manifest)),
      "image_tokens": tokens,
      "problems": problems,
  }


# ------------------------------------------------------------------------------
# Weight recipes.
# ------------------------------------------------------------------------------


def _linear_kind(quant: str, name: str, in_features: int) -> str:
  """The storage of a tower linear under a recipe, by module name."""
  if name == _PATCH_EMBED:
    # Float in every recipe; see the module docstring.
    return _KIND_FLOAT
  if quant == QUANT_INT8:
    return _KIND_INT8
  if quant == QUANT_INT4:
    in_block = name.startswith("layers.")
    return (
        _KIND_INT4
        if in_block and in_features % patch.INT4_BLOCK == 0
        else _KIND_INT8
    )
  return _KIND_FLOAT


def linear_quant_plan(
    tower: vision_modeling.VisionTower, quant: str
) -> dict[str, str]:
  """Maps each linear of the tower to `int8`, `int4` or `float`."""
  return {
      name: _linear_kind(quant, name, module.in_features)
      for name, module in tower.named_modules()
      if isinstance(module, nn.Linear)
  }


def expected_weight_types(
    config: vision_modeling.VisionConfig, quant: str
) -> dict[str, int]:
  """Counts the `FULLY_CONNECTED` weights of an export by tensor type name."""
  d, f = config.hidden_size, config.intermediate_size
  block_inputs = {"wq": d, "wk": d, "wv": d, "wo": d, "w1": d, "w2": f, "w3": d}
  kinds = [
      _linear_kind(quant, f"layers.0.{name}", in_features)
      for name, in_features in block_inputs.items()
  ] * config.num_hidden_layers
  kinds += [
      _linear_kind(quant, name, in_features)
      for name, in_features in (
          (_PATCH_EMBED, config.patch_dim),
          ("merger", config.merge_dim),
          ("w_in", d),
          ("w_out", config.text_dim),
      )
  ]
  float_type = "FLOAT16" if quant == QUANT_FP16 else "FLOAT32"
  type_names = {_KIND_INT8: "INT8", _KIND_INT4: "INT4", _KIND_FLOAT: float_type}
  return dict(collections.Counter(type_names[kind] for kind in kinds))


def dequantized_weight(
    weight: torch.Tensor,
    kind: str,
    *,
    octav_iters: int = patch.DEFAULT_OCTAV_ITERS,
) -> torch.Tensor:
  """Returns the float value an exported linear weight stands for.

  Args:
    weight: Float `[out, in]`.
    kind: `int8`, `int4` or `float` (see `linear_quant_plan`).
    octav_iters: OCTAV refinement steps of the INT4 quantizer.

  Returns:
    Float32 `[out, in]`.
  """
  weight = weight.to(torch.float32)
  if kind == _KIND_INT8:
    scales = patch.int8_row_scales(weight)
    codes = patch.int8_per_channel(weight, scales)
    return codes.to(torch.float32) * scales[:, None]
  if kind == _KIND_INT4:
    codes, scales = patch.octav_int4_block32(weight, iters=octav_iters)
    return codes.to(torch.float32) * scales.to(torch.float32).repeat_interleave(
        patch.INT4_BLOCK, dim=-1
    )
  return weight


class _FloatWeight:
  """Returns the float32 checkpoint weight of one tower linear on request."""

  def __init__(
      self,
      checkpoint: VisionCheckpoint,
      config: vision_modeling.VisionConfig,
      name: str,
  ):
    self._checkpoint = checkpoint
    self._config = config
    self._name = name

  def __call__(self, weights_loader: Any = None, prefix: str = "") -> Any:
    del weights_loader, prefix  # The module was bound to its tensor.
    value = vision_modeling.resolve_parameter(
        self._name, self._checkpoint.read, self._config
    )
    if value is None:
      raise ValueError(f"No checkpoint mapping for '{self._name}'.")
    return value.to(torch.float32)


def _set_submodule(root: nn.Module, name: str, module: nn.Module) -> None:
  parent_name, _, child = name.rpartition(".")
  parent = root.get_submodule(parent_name) if parent_name else root
  setattr(parent, child, module)


def _apply_weight_recipe(
    tower: vision_modeling.VisionTower,
    quant: str,
    checkpoint: VisionCheckpoint,
    octav_iters: int,
) -> None:
  """Prepares a storage-less tower for a weight recipe, in place.

  This reads every weight that becomes INT8 once to compute its row scales,
  which are graph attributes.

  Args:
    tower: The tower. Each linear that the recipe stores as INT8 or INT4 is
      replaced by a streamed quantized linear. The other linears are kept.
    quant: The weight recipe, one of `VISION_QUANTS`.
    checkpoint: The open checkpoint the float weights are read from.
    octav_iters: OCTAV refinement steps of the INT4 quantizer.
  """
  for name, kind in linear_quant_plan(tower, quant).items():
    module = tower.get_submodule(name)
    float_weight = _FloatWeight(checkpoint, tower.config, f"{name}.weight")
    if kind == _KIND_INT4:
      replacement = patch.StreamedInt4Linear(
          module.out_features, module.in_features, float_weight, octav_iters
      )
    elif kind == _KIND_INT8:
      replacement = patch.StreamedInt8Linear(
          module.out_features,
          module.in_features,
          float_weight,
          patch.int8_row_scales(float_weight()),
      )
    else:
      continue
    _set_submodule(tower, name, replacement)


class _TowerWeightsLoader:
  """Serves the float32 parameters of an exported tower to the converter.

  Names are relative to the exportable module (`tower.<parameter>`).
  """

  def __init__(
      self,
      checkpoint: VisionCheckpoint,
      config: vision_modeling.VisionConfig,
  ):
    self._checkpoint = checkpoint
    self._config = config

  def __call__(self, name: str) -> torch.Tensor:
    if not name.startswith(_TOWER_PREFIX):
      raise KeyError(name)
    value = vision_modeling.resolve_parameter(
        name.removeprefix(_TOWER_PREFIX), self._checkpoint.read, self._config
    )
    if value is None:
      raise KeyError(name)
    return value.to(torch.float32)


# ------------------------------------------------------------------------------
# Export.
# ------------------------------------------------------------------------------


class ExportVisionOps(vision_modeling.VisionOps):
  """Lowering points used while the tower is traced for export."""

  def rms_norm(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    builder = composite.StableHLOCompositeBuilder(
        name=RMS_NORM_COMPOSITE,
        attr={"epsilon": vision_modeling.VISION_NORM_EPS},
    )
    x, weight = builder.mark_inputs(x, weight)
    return builder.mark_outputs(
        vision_modeling.rms_norm(x, weight, eps=vision_modeling.VISION_NORM_EPS)
    )

  def attention(
      self,
      query: torch.Tensor,
      key: torch.Tensor,
      value: torch.Tensor,
      *,
      scale: float,
  ) -> torch.Tensor:
    # Unmasked: the composite has the three operands and `scale` only.
    return bidirectional_sdpa_lib.bidirectional_sdpa(query, key, value, scale)


class NemoChonkVisionEncoderExportable(exportable_module.ExportableModuleBase):
  """The vision encoder: `images` `[1, H, W, C]` -> `features` `[1, T, E]`.

  It has one signature per image size of the tower.
  """

  def __init__(self, model: vision_modeling.VisionTower, export_config: Any):
    super().__init__(export_config)
    self.tower = model

  def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
    return {"features": self.tower(images)}

  def get_sample_inputs(
      self, model_config: Any, **kwargs: Any
  ) -> dict[str, tuple[dict[str, torch.Tensor], dict[str, Any]]]:
    del model_config, kwargs
    channels = self.tower.config.num_channels
    return {
        signature_key(grid): (
            {
                "images": torch.zeros(
                    (1, grid.image_height, grid.image_width, channels),
                    dtype=torch.float32,
                )
            },
            {},
        )
        for grid in self.tower.grids
    }


class _VisionExportExtension(model_ext_extension.ModelExtension):
  """Hands the encoder exportable to the vision export stage."""

  def get_vision_exportables(
      self, model_config: Any, export_config: Any = None
  ) -> model_ext_extension.VisionExportablesSpec:
    del model_config, export_config
    return model_ext_extension.VisionExportablesSpec(
        encoder_cls=NemoChonkVisionEncoderExportable
    )


def signature_key(grid: vision_modeling.Grid) -> str:
  """The name of the signature of an image size: `vision_{H}x{W}`."""
  return f"vision_{grid.name}"


def export_vision_tflite(
    weights_dir: str,
    config: vision_modeling.VisionConfig,
    grids: Sequence[vision_modeling.Grid],
    *,
    quant: str,
    work_dir: str,
    octav_iters: int = patch.DEFAULT_OCTAV_ITERS,
) -> str:
  """Converts the vision tower of a checkpoint to a `.tflite` file.

  The tower is traced with storage-less parameters and each weight is read from
  the checkpoint when the converter serializes it, so the peak memory is about
  one weight tensor. The tower is traced once per image size; the signatures
  share the weights.

  Args:
    weights_dir: Directory with the safetensors shards.
    config: The tower config.
    grids: The static image sizes, one signature each.
    quant: One of `VISION_QUANTS`.
    work_dir: Directory the model is written to.
    octav_iters: OCTAV refinement steps of the INT4 quantizer.

  Returns:
    The path of the `.tflite` file.

  Raises:
    ValueError: If the recipe cannot be used for the image sizes.
  """
  validate_quant(quant, grids)
  if octav_iters < 0:
    raise ValueError(f"octav_iters must not be negative, got {octav_iters}.")
  os.makedirs(work_dir, exist_ok=True)
  recipe = "none"
  if quant == QUANT_FP16:
    recipe = os.path.join(work_dir, _FP16_RECIPE_FILE)
    with open(recipe, "w") as f:
      json.dump(_FP16_RECIPE, f, indent=2)
  with VisionCheckpoint(weights_dir) as checkpoint:
    with weights_loader_lib.init_params_on_meta():
      tower = vision_modeling.VisionTower(config, grids).eval()
    tower.ops = ExportVisionOps()
    _apply_weight_recipe(tower, quant, checkpoint, octav_iters)
    export_config = exportable_module_config.ExportableModuleConfig(
        model=weights_dir,
        task=exportable_module_config.ExportTask.IMAGE_TEXT_TO_TEXT,
        work_dir=work_dir,
        use_v2=True,
        bundle_litert_lm=False,
        quantization_recipe=None,
        vision_encoder_quantization_recipe=recipe,
        model_extension=_VisionExportExtension(),
    )
    artifacts = export_lib.SourceModelArtifacts(
        model=tower,
        model_config=types.SimpleNamespace(model_type=_MODEL_TYPE),
        text_model_config=None,
        tokenizer=None,
        weights_loader=_TowerWeightsLoader(checkpoint, config),
    )
    exported = export_lib.export_vision_encoder_models(
        artifacts, export_config, export_lib.ExportedModelArtifacts()
    )
  return exported.vision_encoder_model_path


# ------------------------------------------------------------------------------
# Graph checks.
# ------------------------------------------------------------------------------


def _shape(tensor: Any) -> list[int]:
  return [] if tensor.shape is None else [int(dim) for dim in tensor.shape]


def _is_dynamic(tensor: Any) -> bool:
  signature = tensor.shapeSignature
  return signature is not None and any(int(dim) < 0 for dim in signature)


def builtin_name(model_t: Any, op: Any) -> str:
  """The name of the builtin operator of an op, e.g. `FULLY_CONNECTED`."""
  code = model_t.operatorCodes[op.opcodeIndex]
  builtin = max(int(code.builtinCode), int(code.deprecatedBuiltinCode))
  return _BUILTIN_NAMES.get(builtin, str(builtin))


def tensor_type_name(tensor: Any) -> str:
  """The name of the element type of a tensor, e.g. `FLOAT32`."""
  return _TENSOR_TYPE_NAMES.get(int(tensor.type), str(tensor.type))


def _text(value: Any) -> str:
  if value is None:
    return ""
  if isinstance(value, (bytes, bytearray)):
    return bytes(value).decode("utf-8")
  return str(value)


def _signature(model_t: Any, key: str | None) -> Any:
  """Returns the signature `key` of a model, or its only signature."""
  signatures = model_t.signatureDefs or []
  if key is None:
    if len(signatures) != 1:
      raise ValueError(
          f"The model has {len(signatures)} signatures; name one of"
          f" {verify.signature_keys(model_t)}."
      )
    return signatures[0]
  for sig in signatures:
    if _text(sig.signatureKey) == key:
      return sig
  raise KeyError(f"No signature '{key}' in {verify.signature_keys(model_t)}.")


def op_counts(model: Any, key: str | None = None) -> dict[str, int]:
  """Counts the ops of a signature subgraph of a vision encoder by name.

  Ops inside composite decompositions are other subgraphs and are not counted.

  Args:
    model: Path, bytes or unpacked `ModelT` of the `.tflite`.
    key: The signature; may be omitted if the model has one.

  Returns:
    The number of ops of the subgraph for each operator name.
  """
  model_t = verify.load_model(model)
  subgraph = model_t.subgraphs[_signature(model_t, key).subgraphIndex]
  return dict(
      collections.Counter(
          builtin_name(model_t, op) for op in subgraph.operators or []
      )
  )


def fully_connected_weights(
    model: Any, key: str | None = None
) -> list[tuple[str, tuple[Any, ...]]]:
  """Lists the weight of every `FULLY_CONNECTED` op of a signature.

  A weight behind a `DEQUANTIZE` op is listed as the constant it is stored in.

  Args:
    model: Path, bytes or unpacked `ModelT` of the `.tflite`.
    key: The signature; may be omitted if the model has one.

  Returns:
    In op order, `(tensor type name, storage)`, where storage identifies the
    bytes of the constant: `('buffer', index)` for a buffer of the model, or
    `('external', group, offset, length)` for a range of an external weights
    file. Two weights with the same storage are stored once.
  """
  model_t = verify.load_model(model)
  subgraph = model_t.subgraphs[_signature(model_t, key).subgraphIndex]
  externals = {
      int(external.id): external for external in model_t.externalBuffers or []
  }
  dequantized = {}
  for op in subgraph.operators or []:
    if builtin_name(model_t, op) == "DEQUANTIZE":
      dequantized[int(op.outputs[0])] = int(op.inputs[0])
  weights = []
  for op in subgraph.operators or []:
    if builtin_name(model_t, op) != "FULLY_CONNECTED":
      continue
    index = int(op.inputs[1])
    tensor = subgraph.tensors[dequantized.get(index, index)]
    external = externals.get(int(getattr(tensor, "externalBuffer", 0) or 0))
    if external is None:
      storage = ("buffer", int(tensor.buffer))
    else:
      storage = (
          "external",
          int(external.group),
          int(external.offset),
          int(external.length),
      )
    weights.append((tensor_type_name(tensor), storage))
  return weights


def weight_types(model: Any, key: str | None = None) -> dict[str, int]:
  """Counts the `FULLY_CONNECTED` weights of a signature by type name.

  Args:
    model: Path, bytes or unpacked `ModelT` of the `.tflite`.
    key: The signature; may be omitted if the model has one.

  Returns:
    The number of `FULLY_CONNECTED` weights for each tensor type name.
  """
  return dict(
      collections.Counter(
          type_name for type_name, _ in fully_connected_weights(model, key)
      )
  )


def _check_signature(
    model_t: Any,
    config: vision_modeling.VisionConfig,
    grid: vision_modeling.Grid,
    quant: str | None,
) -> list[str]:
  """Checks the signature of one image size; see `check_vision_graph`."""
  problems: list[str] = []
  key = signature_key(grid)
  sig = _signature(model_t, key)
  subgraph = model_t.subgraphs[sig.subgraphIndex]
  tensors = subgraph.tensors

  wanted_io = (
      (
          "input",
          sig.inputs,
          "images",
          [1, grid.image_height, grid.image_width, config.num_channels],
      ),
      (
          "output",
          sig.outputs,
          "features",
          [1, grid.num_image_tokens, config.text_dim],
      ),
  )
  for kind, entries, name, shape in wanted_io:
    found = {_text(m.name): tensors[m.tensorIndex] for m in entries or []}
    if sorted(found) != [name]:
      problems.append(f"{kind}s are {sorted(found)}, expected ['{name}'].")
      continue
    tensor = found[name]
    if tensor_type_name(tensor) != "FLOAT32" or _shape(tensor) != shape:
      problems.append(
          f"{kind} '{name}' is {tensor_type_name(tensor)} {_shape(tensor)},"
          f" expected FLOAT32 {shape}."
      )

  allowed = TRT_ALLOWED_OPS | _RECIPE_OPS.get(quant, frozenset())
  if quant is None:
    allowed = allowed.union(*_RECIPE_OPS.values())
  counts = op_counts(model_t, key)
  for name in sorted(set(counts) - allowed):
    problems.append(f"{counts[name]} {name} ops; {name} is not allowed.")
  layers = config.num_hidden_layers
  for name, want in (("FULLY_CONNECTED", 7 * layers + 4), ("GELU", 1)):
    if counts.get(name, 0) != want:
      problems.append(f"{counts.get(name, 0)} {name} ops, expected {want}.")

  heads = [1, grid.num_patches, config.num_attention_heads, config.head_dim]
  found_composites: collections.Counter[str] = collections.Counter()
  for op in subgraph.operators or []:
    builtin = builtin_name(model_t, op)
    if builtin == "GELU":
      approximate = bool(getattr(op.builtinOptions, "approximate", False))
      if approximate != config.gelu_tanh_approximate:
        problems.append(
            f"GELU has approximate={approximate}, expected"
            f" {config.gelu_tanh_approximate}."
        )
    if builtin != "STABLEHLO_COMPOSITE":
      continue
    name = _text(getattr(op.builtinOptions2, "name", None))
    found_composites[name] += 1
    attrs = verify.composite_attrs(op)
    operands = [tensors[int(i)] for i in op.inputs]
    if name == RMS_NORM_COMPOSITE:
      if len(operands) != 2:
        problems.append(f"{name} has {len(operands)} operands, expected 2.")
      epsilon = attrs.get("epsilon")
      if epsilon is None or not math.isclose(
          float(epsilon), vision_modeling.VISION_NORM_EPS, rel_tol=1e-5
      ):
        problems.append(
            f"{name} has epsilon={epsilon!r}, expected"
            f" {vision_modeling.VISION_NORM_EPS}."
        )
    elif name == SDPA_COMPOSITE:
      if [_shape(t) for t in operands] != [heads] * 3:
        problems.append(
            f"{name} has operands {[_shape(t) for t in operands]}, expected"
            f" three of {heads} (no mask)."
        )
      scale = attrs.get("scale")
      if sorted(attrs) != ["scale"] or not math.isclose(
          float(scale), 1.0 / math.sqrt(config.head_dim), rel_tol=1e-5
      ):
        problems.append(
            f"{name} has attributes {attrs!r}, expected only scale="
            f"{1.0 / math.sqrt(config.head_dim)}."
        )
  want_composites = {RMS_NORM_COMPOSITE: 2 * layers + 2, SDPA_COMPOSITE: layers}
  if dict(found_composites) != want_composites:
    problems.append(
        f"composites are {dict(found_composites)}, expected {want_composites}."
    )

  if quant is not None:
    got_types = weight_types(model_t, key)
    want_types = expected_weight_types(config, quant)
    if got_types != want_types:
      problems.append(
          f"FULLY_CONNECTED weights are stored as {got_types}, expected"
          f" {want_types} for vision_quant='{quant}'."
      )
  return problems


def check_vision_graph(
    model: Any,
    config: vision_modeling.VisionConfig,
    grids: Sequence[vision_modeling.Grid],
    *,
    quant: str | None = None,
) -> list[str]:
  """Checks an exported vision encoder against the config and the image sizes.

  Checked: that there is exactly one signature per image size; for each, its
  single input and output, that every op of its subgraph is in
  `TRT_ALLOWED_OPS` (plus what the recipe adds), the number of
  `FULLY_CONNECTED`, `GELU` and composite ops, the composite attributes and
  operands and, if `quant` is given, how the weights are stored; that the
  signatures share their weights; and that every tensor is static with rank at
  most 4.

  Args:
    model: Path, bytes or unpacked `ModelT` of the `.tflite`.
    config: The tower config.
    grids: The static image sizes.
    quant: The weight recipe of the export, if known.

  Returns:
    The problems found; empty if the graph is as expected.
  """
  model_t = verify.load_model(model)
  want_keys = [signature_key(grid) for grid in grids]
  keys = verify.signature_keys(model_t)
  if sorted(keys) != sorted(want_keys):
    return [f"signatures are {keys}, expected {want_keys}."]
  problems: list[str] = []
  for grid in grids:
    problems.extend(
        f"[{signature_key(grid)}] {message}"
        for message in _check_signature(model_t, config, grid, quant)
    )
  shared = fully_connected_weights(model_t, want_keys[0])
  for key in want_keys[1:]:
    if fully_connected_weights(model_t, key) != shared:
      problems.append(
          f"[{key}] the FULLY_CONNECTED weights are not the constants of"
          f" '{want_keys[0]}'; every signature must share one set of weights."
      )
  for index, graph in enumerate(model_t.subgraphs):
    for tensor in graph.tensors or []:
      if len(_shape(tensor)) > 4 or _is_dynamic(tensor):
        problems.append(
            f"tensor '{_text(tensor.name)}' of subgraph {index} has shape"
            f" {_shape(tensor)} (signature {tensor.shapeSignature}); every"
            " tensor must be static with rank at most 4."
        )
  return problems
