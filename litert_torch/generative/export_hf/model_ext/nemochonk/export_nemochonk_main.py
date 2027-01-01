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
r"""Exports a NemoChonk checkpoint to a `.litertlm` bundle.

The checkpoint directory holds `params.json`, `tekken.json` and safetensors
shards in the upstream layout. The export runs in stages:

A. Stage an HF-style view (`config.json`, converted `tokenizer.json`).
B. Preflight: check, from the safetensors headers only, that every tensor the
   selected blocks need exists with the expected shape and dtype.
C. Trace and convert the prefill/decode graph through `export_hf` (weights are
   streamed from the checkpoint one tensor at a time).
D. Attach the routed expert bank: the packed MXFP4 experts are copied from the
   checkpoint, one expert at a time, into the weights section of the bundle as
   4 KiB-aligned records, and the `moe` ops are bound to them.
E. Verify the bundle and write `export_report.json`.

With `--embeddings_input` the prefill/decode graph takes `embeddings` instead
of token ids and the embedding table becomes an embedder model of the bundle.
With `--export_vision` (which implies it) the vision tower is exported too and
added to the bundle as a vision encoder: it is checked in stage B, converted
before stage C and attached in stage D, in the pass that attaches the expert
bank (see `export_nemochonk_vision_main`). The image frontend it adds to the
LLM metadata does not survive a later unpack and repack of the bundle by a
tool that does not know the field.

Example:

  export_nemochonk_main --input_dir=/path/to/checkpoint \
    --output_dir=/path/to/output --max_blocks=4

With `--export_mtp` the graph also serves an MTP drafter (see
`mtp_exportable.py`): every signature returns `mtp_hidden`, and `verify_{W}`
signatures return the logits of `W` rows and the states to roll back to. The
drafter itself is exported and added to the bundle by
`export_nemochonk_mtp_main`.

Long contexts: `--cache_length` sets the positions the DSA caches hold (e.g.
32768, 131072 or 1048576); the report lists the bytes they take
(`kv_cache_bytes`). `--attention_mask_input` drops the unused `mask` input,
which grows with the cache, and `--dsa_topk` caps the keys the sparse attention
selects.
"""

from collections.abc import Callable, Iterator, Mapping, Sequence
import contextlib
import json
import os
import re
import resource
import shlex
import shutil
import tomllib
from typing import Any

from absl import app
from absl import flags
import flatbuffers
from litert_torch.generative.export_hf import export as export_pkg
from litert_torch.generative.export_hf.model_ext.nemochonk import config as config_lib
from litert_torch.generative.export_hf.model_ext.nemochonk import export_nemochonk_vision_main as vision_main
from litert_torch.generative.export_hf.model_ext.nemochonk import extension as extension_lib
from litert_torch.generative.export_hf.model_ext.nemochonk import modeling_nemochonk
from litert_torch.generative.export_hf.model_ext.nemochonk import mtp_exportable
from litert_torch.generative.export_hf.model_ext.nemochonk import patch
from litert_torch.generative.export_hf.model_ext.nemochonk import tekken_tokenizer
from litert_torch.generative.export_hf.model_ext.nemochonk import verify_nemochonk_export as verify
import numpy as np
import torch

import litert_lm_builder as litertlm_builder
from tensorflow.lite.python import schema_py_generated as schema  # pylint: disable=g-direct-tensorflow-import

_INPUT_DIR = flags.DEFINE_string(
    "input_dir",
    None,
    "Checkpoint directory (params.json, tekken.json, shards).",
)
_OUTPUT_DIR = flags.DEFINE_string(
    "output_dir", None, "Directory for model.litertlm and export_report.json."
)
_WORK_DIR = flags.DEFINE_string(
    "work_dir", None, "Scratch directory. Defaults to <output_dir>/work."
)
_MAX_BLOCKS = flags.DEFINE_integer(
    "max_blocks", None, "Export only the first N fused blocks."
)
_BLOCK_INDICES = flags.DEFINE_string(
    "block_indices",
    None,
    "Comma-separated fused-block ids to export (strictly increasing).",
)
_EXPERT_FORMAT = flags.DEFINE_enum(
    "expert_format",
    extension_lib.EXPERT_FORMAT_MXFP4,
    [extension_lib.EXPERT_FORMAT_MXFP4, extension_lib.EXPERT_FORMAT_INT4],
    "Format of the routed experts in the bundle: the checkpoint's packed"
    " MXFP4, or INT4 block-32 quantized with OCTAV (in-graph constants).",
)
_EXTERNALIZE_EXPERTS = flags.DEFINE_bool(
    "externalize_experts",
    True,
    "Store the routed experts as an external record bank in the weights"
    " section instead of in-graph constants.",
)
_MOE_IMPLEMENTATION = flags.DEFINE_enum(
    "moe_implementation",
    extension_lib.MOE_IMPLEMENTATION_CUSTOM_OP,
    [
        extension_lib.MOE_IMPLEMENTATION_CUSTOM_OP,
        extension_lib.MOE_IMPLEMENTATION_DECOMPOSED,
    ],
    "custom_op: routed experts are the `moe` custom op. decomposed: an exact"
    " dense decomposition with standard ops (CPU-runnable, small models only).",
)
_OCTAV_ITERS = flags.DEFINE_integer(
    "octav_iters",
    patch.DEFAULT_OCTAV_ITERS,
    "OCTAV clipping refinement steps of the INT4 quantizer (0: abs-max).",
    lower_bound=0,
)
_DENSE_QUANT = flags.DEFINE_enum(
    "dense_quant",
    patch.DENSE_QUANT_NONE,
    list(patch.DENSE_QUANT_MODES),
    "Dense weights: none keeps float32; recipe applies --quantization_recipe"
    " after conversion; octav quantizes each weight while it is streamed from"
    " the checkpoint (INT4 block-32 or per-row INT8), which keeps the graph"
    " small before any whole-file pass.",
)
_QUANTIZATION_RECIPE = flags.DEFINE_string(
    "quantization_recipe",
    None,
    "Post-conversion quantization recipe, for --dense_quant=recipe.",
)
_PREFILL_LENGTHS = flags.DEFINE_list(
    "prefill_lengths", ["128"], "Prefill signature lengths."
)
_CACHE_LENGTH = flags.DEFINE_integer(
    "cache_length", 4096, "Number of positions the DSA caches hold."
)
_MAX_NUM_TOKENS = flags.DEFINE_integer(
    "max_num_tokens",
    None,
    "max_num_tokens of the bundle's LLM metadata. Defaults to, and may not"
    " exceed, --cache_length minus the longest prefill length.",
)
_LLM_METADATA_PBTEXT = flags.DEFINE_string(
    "llm_metadata_pbtext",
    None,
    "LlmMetadata text proto to package. Without it the metadata is built from"
    " the tokenizer, with an empty prompt template.",
)
_DRY_RUN = flags.DEFINE_bool(
    "dry_run",
    False,
    "Print the export plan and the preflight report as JSON and exit, without"
    " reading tensor data.",
)
_VERIFY = flags.DEFINE_bool("verify", True, "Verify the exported bundle.")
_EMIT_ODML_LUT_MOE = flags.DEFINE_bool(
    "emit_odml_lut_moe",
    False,
    "Rewrite externalized routed-expert ops to canonical `odml.lut_moe`"
    " (4 inputs `[x, top_indices, top_weights, bank]`) and prepend the"
    " `ODMLLUTM` CRC-32C header to each layer bank for LiteRT NVIDIA"
    " streaming MoE execution.",
)
_KEEP_WORK_DIR = flags.DEFINE_bool(
    "keep_work_dir", False, "Keep the scratch directory."
)
_EMBEDDINGS_INPUT = flags.DEFINE_bool(
    "embeddings_input",
    False,
    "Export a prefill/decode graph that takes `embeddings` instead of token"
    " ids, and the embedding table as a separate embedder model.",
)
# --vision_image_size and --vision_quant are defined by the vision driver.
_EXPORT_VISION = flags.DEFINE_bool(
    "export_vision",
    False,
    "Also export the vision tower as a vision encoder model of the bundle."
    " Implies --embeddings_input.",
)
_EXPORT_MTP = flags.DEFINE_bool(
    "export_mtp",
    False,
    "Export the target side of MTP speculative decoding: an `mtp_hidden`"
    " output on every signature, and `verify_{W}` signatures with the states"
    " to roll back to. The drafter is added by `export_nemochonk_mtp_main`.",
)
_VERIFY_WIDTHS = flags.DEFINE_list(
    "verify_widths",
    None,
    "Rows of the verify signatures, with --export_mtp: each in [2, 8] and at"
    " most the MTP depth plus one. Defaults to 4.",
)
_ATTENTION_MASK_INPUT = flags.DEFINE_enum(
    "attention_mask_input",
    mtp_exportable.ATTENTION_MASK_AUTO,
    list(mtp_exportable.ATTENTION_MASK_INPUTS),
    "Whether the signatures keep the `mask` input, which the model does not"
    " read and which takes rows x cache_length floats. auto omits it once the"
    " largest mask would exceed 64 MiB.",
)
_ALIAS_PADDING_ROUTES = flags.DEFINE_bool(
    "alias_padding_routes",
    None,
    "Padding rows take the routed experts of row 0 with zero weights, so that"
    " they do not make the runtime fetch other experts. Defaults to"
    " --export_mtp.",
)
_DSA_TOPK = flags.DEFINE_integer(
    "dsa_topk",
    None,
    "Cap of the keys the sparse attention selects, at most the checkpoint's"
    " dsa.topk.",
    lower_bound=1,
)

LITERTLM_NAME = "model.litertlm"
REPORT_NAME = "export_report.json"
_PREFILL_DECODE_SUFFIX = "prefill_decode"
_SECTION_MODEL = "TFLiteModel"
_SECTION_WEIGHTS = "TFLiteWeights"
_MAX_INLINE_BYTES = 1 << 30
_COPY_CHUNK = 1 << 20

# Limits of the sparse-attention kernels of the runtime this export targets.
# They may still move, so exceeding one is reported, not rejected.
RUNTIME_MAX_CACHE_LENGTH = 1 << 24
RUNTIME_MAX_DSA_TOPK = 2048

# Problems the structural checker reports for a verify signature because it
# only knows prefill and decode graphs: the per-row state outputs, and one
# GDP3 recurrence per row. `mtp_exportable.check_main_mtp_contract` checks
# those signatures instead.
VERIFY_SIGNATURE_PROBLEM = re.compile(
    r"^\[verify_\d+\] (state outputs are |marker \d+ is"
    r"|\d+ markers, expected )"
)

_SAFETENSORS_DTYPES = {
    "BOOL": torch.bool,
    "U8": torch.uint8,
    "I8": torch.int8,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F64": torch.float64,
}

RecordSource = Callable[[int, int], bytes]


def _peak_rss_bytes() -> int:
  return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def _moe_blocks(cfg: config_lib.NemoChonkConfig) -> list[config_lib.BlockSpec]:
  return [block for block in cfg.blocks if block.has_moe]


# ------------------------------------------------------------------------------
# A. HF-style view.
# ------------------------------------------------------------------------------


def stage_hf_view(input_dir: str, work_dir: str) -> str:
  """Writes the directory the export pipeline loads config and tokenizer from.

  Args:
    input_dir: Checkpoint directory with `params.json` and `tekken.json`.
    work_dir: Scratch directory; the view is `<work_dir>/hf_view`.

  Returns:
    The view directory, holding `config.json` (the `params.json` fields plus
    `model_type` and the special token ids), `tokenizer.json` and
    `tokenizer_config.json`.
  """
  view = os.path.join(work_dir, "hf_view")
  os.makedirs(view, exist_ok=True)
  with open(os.path.join(input_dir, extension_lib.PARAMS_FILE), "r") as f:
    params = json.load(f)
  with open(os.path.join(input_dir, "tekken.json"), "rb") as f:
    tekken = json.load(f)
  staged = {"model_type": config_lib.MODEL_TYPE, **params}
  if "quantization" in staged:
    staged["mistral_quantization"] = staged.pop("quantization")
  staged.update(tekken_tokenizer.special_token_ids(tekken))
  with open(os.path.join(view, extension_lib.CONFIG_FILE), "w") as f:
    json.dump(staged, f, indent=2)
  with open(os.path.join(view, "tokenizer.json"), "w", encoding="utf-8") as f:
    json.dump(
        tekken_tokenizer.convert_tekken_dict_to_hf(tekken),
        f,
        ensure_ascii=False,
    )
  with open(os.path.join(view, "tokenizer_config.json"), "w") as f:
    json.dump(tekken_tokenizer.build_tokenizer_config(tekken), f, indent=2)
  return view


# ------------------------------------------------------------------------------
# B. Preflight.
# ------------------------------------------------------------------------------


def _expert_tensor_shapes(
    cfg: config_lib.NemoChonkConfig,
) -> dict[str, tuple[int, int]]:
  """Shapes of the four packed tensors of one expert, by key suffix."""
  hidden, latent = cfg.moe_hidden_dim, cfg.moe_latent_dim
  block = patch.MXFP4_BLOCK
  return {
      "w1.weight": (hidden, latent // 2),
      "w1.weight_scale": (hidden, latent // block),
      "w2.weight": (latent, hidden // 2),
      "w2.weight_scale": (latent, hidden // block),
  }


def preflight(
    input_dir: str, cfg: config_lib.NemoChonkConfig
) -> dict[str, Any]:
  """Checks the checkpoint against the model, from the shard headers only.

  Every parameter of the model built from `cfg` must resolve to checkpoint
  tensors of the right shape, and every routed expert must have its four
  packed tensors (or float matrices) with exact shapes. The record bank of
  `lut_records` storage copies the packed bytes, so it takes no float matrix.

  Args:
    input_dir: Directory with the safetensors shards.
    cfg: The (possibly truncated) model config.

  Returns:
    A JSON-serializable report. `problems` is empty if the checkpoint fits.
  """
  index = extension_lib.read_safetensors_index(input_dir)
  used: set[str] = set()
  problems: list[str] = []

  def try_load(key: str) -> torch.Tensor | None:
    entry = index.get(key)
    if entry is None:
      return None
    used.add(key)
    dtype = _SAFETENSORS_DTYPES.get(entry.dtype, torch.float32)
    return torch.empty(entry.shape, dtype=dtype, device="meta")

  # Parameters created under the meta device carry shapes but no storage.
  with torch.device("meta"):
    model = modeling_nemochonk.NemoChonkForCausalLM(cfg)
  dense_bytes = 0
  num_parameters = 0
  for name, param in model.named_parameters():
    if name.endswith(("moe.experts.up", "moe.experts.down")):
      continue  # Checked per expert below.
    num_parameters += 1
    try:
      value = extension_lib.resolve_float_tensor(name, try_load, cfg)
    except ValueError as error:
      problems.append(str(error))
      continue
    if value is None:
      problems.append(f"No checkpoint mapping for parameter '{name}'.")
    elif tuple(value.shape) != tuple(param.shape):
      problems.append(
          f"Parameter '{name}' resolves to shape {tuple(value.shape)}, expected"
          f" {tuple(param.shape)}."
      )
    else:
      dense_bytes += param.numel() * 4

  moe_blocks = _moe_blocks(cfg)
  expert_bytes = 0
  if moe_blocks:
    packed_shapes = _expert_tensor_shapes(cfg)
    float_shapes = {
        "w1.weight": (cfg.moe_hidden_dim, cfg.moe_latent_dim),
        "w2.weight": (cfg.moe_latent_dim, cfg.moe_hidden_dim),
    }
    for block in moe_blocks:
      for expert in range(cfg.moe_num_experts):
        prefix = f"layers.{block.ffn_layer}.experts.{expert}"
        for suffix, shape in packed_shapes.items():
          key = f"{prefix}.{suffix}"
          entry = index.get(key)
          if entry is None:
            if suffix.endswith("_scale"):
              weight = index.get(key[: -len("_scale")])
              if weight is not None and weight.dtype != "U8":
                continue  # A float expert matrix has no scale tensor.
            problems.append(f"Checkpoint tensor '{key}' is missing.")
            continue
          used.add(key)
          expert_bytes += entry.end - entry.begin
          if entry.dtype == "U8":
            if entry.shape != shape:
              problems.append(
                  f"Checkpoint tensor '{key}' has shape {entry.shape}, expected"
                  f" {shape}."
              )
          elif cfg.expert_storage == config_lib.EXPERT_STORAGE_LUT_RECORDS:
            # The record bank copies the packed bytes as they are.
            problems.append(
                f"Checkpoint tensor '{key}' has dtype {entry.dtype} and shape"
                f" {entry.shape}; a packed MXFP4 expert needs U8 {shape}."
            )
          elif entry.shape != float_shapes.get(suffix):
            problems.append(
                f"Checkpoint tensor '{key}' has dtype {entry.dtype} and shape"
                f" {entry.shape}; expected packed {shape} or float"
                f" {float_shapes.get(suffix)}."
            )

  ignored: dict[str, int] = {}
  for key in index:
    if key not in used:
      group = key.split(".", 1)[0]
      ignored[group] = ignored.get(group, 0) + 1
  layout = (
      patch.record_layout(cfg.moe_hidden_dim, cfg.moe_latent_dim)
      if moe_blocks
      else None
  )
  if (
      layout is not None
      and cfg.expert_storage == config_lib.EXPERT_STORAGE_LUT_RECORDS
  ):
    bank_bytes = len(moe_blocks) * cfg.moe_num_experts * layout.stride
  else:
    bank_bytes = 0
  return {
      "blocks": [
          {
              "index": block.index,
              "block_index": block.block_index,
              "code": block.code,
              "mixer_layer": block.mixer_layer,
              "ffn_layer": block.ffn_layer,
          }
          for block in cfg.blocks
      ],
      "expert_storage": cfg.expert_storage,
      "num_checkpoint_tensors": len(index),
      "num_dense_parameters": num_parameters,
      "dense_bytes_fp32": dense_bytes,
      "expert_checkpoint_bytes": expert_bytes,
      "bank_bytes": bank_bytes,
      "ignored_key_groups": dict(sorted(ignored.items())),
      "problems": problems,
  }


# ------------------------------------------------------------------------------
# D. Expert bank.
# ------------------------------------------------------------------------------


class SafetensorsRecordSource:
  """Reads the records of the routed experts straight from the checkpoint.

  A record is the raw bytes of an expert's four packed tensors, in the order
  up codes, up scales, down codes, down scales. Nothing is decoded.
  """

  def __init__(
      self,
      input_dir: str,
      cfg: config_lib.NemoChonkConfig,
      layer_prefix: str = "layers",
  ):
    """Indexes the checkpoint.

    Args:
      input_dir: Directory with the safetensors shards.
      cfg: The exported model config.
      layer_prefix: Key prefix of the layers: the experts of MoE layer `n` are
        `{layer_prefix}.{n}.experts.{e}`.
    """
    self._index = extension_lib.read_safetensors_index(input_dir)
    self._layer_prefix = layer_prefix
    self._layers = [block.ffn_layer for block in _moe_blocks(cfg)]
    self._shapes = _expert_tensor_shapes(cfg)
    self._files: dict[str, Any] = {}

  def _read(self, key: str, shape: tuple[int, int]) -> bytes:
    """Returns the bytes of checkpoint tensor `key`, a U8 tensor of `shape`."""
    entry = self._index.get(key)
    if entry is None:
      raise ValueError(f"Checkpoint tensor '{key}' is missing.")
    if entry.dtype != "U8" or entry.shape != shape:
      raise ValueError(
          f"Checkpoint tensor '{key}' has dtype {entry.dtype} and shape"
          f" {entry.shape}; a packed MXFP4 expert needs U8 {shape}."
      )
    if entry.path not in self._files:
      self._files[entry.path] = open(entry.path, "rb")
    f = self._files[entry.path]
    f.seek(entry.begin)
    data = f.read(entry.end - entry.begin)
    if len(data) != shape[0] * shape[1]:
      raise ValueError(f"Checkpoint tensor '{key}' is truncated.")
    return data

  def __call__(self, bank_index: int, expert: int) -> bytes:
    layer = self._layers[bank_index]
    prefix = f"{self._layer_prefix}.{layer}.experts.{expert}"
    return b"".join(
        self._read(f"{prefix}.{suffix}", shape)
        for suffix, shape in self._shapes.items()
    )

  def close(self) -> None:
    for f in self._files.values():
      f.close()
    self._files.clear()


def write_expert_bank(
    weights_file: str,
    cfg: config_lib.NemoChonkConfig,
    record_source: RecordSource,
    *,
    emit_odml_lut_moe: bool = False,
) -> list[dict[str, int]]:
  """Appends the record bank of every MoE layer to the weights file.

  The bank starts at the next multiple of the record alignment. A layer's
  records are consecutive, one per expert, each zero-padded to the stride.
  When `emit_odml_lut_moe` is True, each layer bank begins with its canonical
  `ODMLLUTM` region-0 header before the records.

  Args:
    weights_file: The weights file of the prefill/decode model; created if
      absent.
    cfg: The exported model config.
    record_source: `(bank_index, expert) -> record bytes`.
    emit_odml_lut_moe: Whether to prepend the `ODMLLUTM` region-0 header.

  Returns:
    Per MoE layer, in block order: `bank_index`, `block_index` and the
    `offset` and `length` of its records in the weights file.
  """
  layout = patch.record_layout(cfg.moe_hidden_dim, cfg.moe_latent_dim)
  if emit_odml_lut_moe:
    region0 = patch.serialize_lut_moe_bank_header(
        num_experts=cfg.moe_num_experts,
        model_dim=cfg.moe_latent_dim,
        hidden_dim=cfg.moe_hidden_dim,
        activation_limit=cfg.clamp_scale,
    )
  else:
    region0 = b""
  layers = []
  with open(weights_file, "ab") as f:
    position = f.seek(0, os.SEEK_END)
    padding = -position % patch.RECORD_ALIGNMENT
    f.write(bytes(padding))
    position += padding
    record_padding = bytes(layout.stride - layout.payload)
    for bank_index, block in enumerate(_moe_blocks(cfg)):
      offset = position
      if region0:
        f.write(region0)
        position += len(region0)
      for expert in range(cfg.moe_num_experts):
        record = record_source(bank_index, expert)
        if len(record) != layout.payload:
          raise ValueError(
              f"Record of expert {expert} in MoE layer {bank_index} has"
              f" {len(record)} bytes, expected {layout.payload}."
          )
        f.write(record)
        f.write(record_padding)
        position += layout.stride
      layers.append({
          "bank_index": bank_index,
          "block_index": block.block_index,
          "offset": offset,
          "length": position - offset,
      })
  return layers


def _bank_metadata(
    cfg: config_lib.NemoChonkConfig, layers: Sequence[Mapping[str, int]]
) -> dict[str, Any]:
  return patch.bank_metadata(
      num_experts=cfg.moe_num_experts,
      latent_dim=cfg.moe_latent_dim,
      hidden_dim=cfg.moe_hidden_dim,
      layers=layers,
  )


def _inline_appended_payloads(model: Any, model_bytes: bytes) -> None:
  """Moves payloads stored after the flatbuffer back into the object tree.

  A `.tflite` may keep large buffers and custom options behind the flatbuffer
  and reference them by file offset. Repacking the object tree without them
  would silently corrupt the model.

  Args:
    model: The model object tree unpacked from `model_bytes`. It is changed in
      place.
    model_bytes: The `.tflite` file contents.
  """
  total = 0
  for buffer in model.buffers or []:
    offset, size = int(buffer.offset or 0), int(buffer.size or 0)
    if offset > 1 and size > 0:
      buffer.data = np.frombuffer(
          model_bytes, dtype=np.uint8, count=size, offset=offset
      )
    buffer.offset = 0
    buffer.size = 0
    if buffer.data is not None:
      total += len(buffer.data)
  for subgraph in model.subgraphs or []:
    for op in subgraph.operators or []:
      offset = int(op.largeCustomOptionsOffset or 0)
      size = int(op.largeCustomOptionsSize or 0)
      if offset > 1 and size > 0:
        op.customOptions = np.frombuffer(
            model_bytes, dtype=np.uint8, count=size, offset=offset
        )
      op.largeCustomOptionsOffset = 0
      op.largeCustomOptionsSize = 0
      if op.customOptions is not None:
        total += len(op.customOptions)
  if total > _MAX_INLINE_BYTES:
    raise ValueError(
        f"The model holds {total} bytes of in-graph data: dense weights were"
        " not externalized."
    )


def _group_index(model: Any, name: str) -> int:
  """Returns the index of the external buffer group `name`, adding it if new."""
  if model.externalBufferGroups is None:
    model.externalBufferGroups = []
  if not model.externalBufferGroups:
    # Index 0 is reserved: it means "no group".
    placeholder = schema.ExternalBufferGroupT()
    placeholder.name = ""
    model.externalBufferGroups.append(placeholder)
  for index, group in enumerate(model.externalBufferGroups):
    group_name = group.name
    if isinstance(group_name, bytes):
      group_name = group_name.decode("utf-8")
    if group_name == name:
      return index
  group = schema.ExternalBufferGroupT()
  group.name = name
  model.externalBufferGroups.append(group)
  return len(model.externalBufferGroups) - 1


def _custom_opcode_index(model: Any, custom_code: str) -> int:
  """Returns the operator-code index for `CUSTOM(custom_code)`, adding if new."""
  if model.operatorCodes is None:
    model.operatorCodes = []
  for index, code in enumerate(model.operatorCodes):
    if (
        max(int(code.builtinCode), int(code.deprecatedBuiltinCode))
        != schema.BuiltinOperator.CUSTOM
    ):
      continue
    name = code.customCode
    if isinstance(name, bytes):
      name = name.decode("utf-8")
    if name == custom_code:
      return index
  opcode = schema.OperatorCodeT()
  opcode.deprecatedBuiltinCode = schema.BuiltinOperator.CUSTOM
  opcode.builtinCode = schema.BuiltinOperator.CUSTOM
  opcode.customCode = custom_code
  model.operatorCodes.append(opcode)
  return len(model.operatorCodes) - 1


def patch_model_for_bank(
    model_bytes: bytes,
    cfg: config_lib.NemoChonkConfig,
    layers: Sequence[Mapping[str, int]],
    *,
    emit_odml_lut_moe: bool = False,
    streamed: bool = True,
) -> bytes:
  """Binds the `moe` ops of a prefill/decode model to the record bank.

  Adds one external buffer per MoE layer (`packing` is the records format
  name), replaces the records operand of every `lut_records` `moe` op with a
  `UINT8` tensor backed by its layer's external buffer, and adds a metadata
  entry describing the bank. When `emit_odml_lut_moe` is True, each op is
  rewritten to canonical `odml.lut_moe` with 4 inputs
  `[src, top_indices, top_weights, bank]`.

  Args:
    model_bytes: The `.tflite` file contents.
    cfg: The exported model config.
    layers: The bank layout from `write_expert_bank`.
    emit_odml_lut_moe: Whether to rewrite ops to `odml.lut_moe`.
    streamed: Whether the external buffers name the records format as their
      `packing`, which makes the runtime stream the records it needs. Without it
      the bank is an ordinary external buffer that the runtime maps whole.

  Returns:
    The patched `.tflite` file contents.

  Raises:
    ValueError: If a `moe` op refers to a MoE layer the bank does not hold, a
      layer has no `moe` op, or dense weights are still in the graph.
  """
  model = schema.ModelT.InitFromPackedBuf(model_bytes, 0)
  _inline_appended_payloads(model, model_bytes)
  layout = patch.record_layout(cfg.moe_hidden_dim, cfg.moe_latent_dim)
  group = _group_index(model, patch.WEIGHT_GROUP)
  if model.externalBuffers is None:
    model.externalBuffers = []
  buffer_ids = {}
  buffer_lengths = {}
  for layer in layers:
    external = schema.ExternalBufferT()
    # External buffer ids have the top bit set, so that they cannot be taken
    # for ordinary buffer indices.
    external.id = (1 << 31) | len(model.externalBuffers)
    external.group = group
    external.offset = int(layer["offset"])
    external.length = int(layer["length"])
    if streamed:
      external.packing = patch.RECORDS_FORMAT
    model.externalBuffers.append(external)
    bank_index = int(layer["bank_index"])
    buffer_ids[bank_index] = external.id
    buffer_lengths[bank_index] = external.length

  lut_moe_opcode = (
      _custom_opcode_index(model, patch.LUT_MOE_CUSTOM_CODE)
      if emit_odml_lut_moe
      else -1
  )
  if emit_odml_lut_moe:
    lut_moe_opts_bytes = np.frombuffer(
        patch.moe_custom_options(
            **patch.odml_lut_moe_options(
                num_experts=cfg.moe_num_experts,
                top_k=cfg.moe_top_k,
                model_dim=cfg.moe_latent_dim,
                hidden_dim=cfg.moe_hidden_dim,
                activation_limit=cfg.clamp_scale,
            )
        ),
        dtype=np.uint8,
    )
  else:
    lut_moe_opts_bytes = None

  bound: set[int] = set()
  for subgraph in model.subgraphs or []:
    # One records tensor per MoE layer per subgraph. Stub operands are never
    # reused: identical constants may have been merged across layers.
    records_tensors: dict[int, int] = {}
    for op in subgraph.operators or []:
      code = model.operatorCodes[op.opcodeIndex]
      if (
          max(int(code.builtinCode), int(code.deprecatedBuiltinCode))
          != schema.BuiltinOperator.CUSTOM
      ):
        continue
      custom_code = code.customCode
      if isinstance(custom_code, bytes):
        custom_code = custom_code.decode("utf-8")
      if custom_code != patch.MOE_CUSTOM_CODE:
        continue
      options = verify.moe_options(op)
      if options.get("weight_type") != patch.WEIGHT_TYPE_LUT_RECORDS:
        continue
      bank_index = int(options["bank_index"])
      if bank_index not in buffer_ids:
        raise ValueError(
            f"A moe op refers to MoE layer {bank_index}, which the bank does"
            " not hold."
        )
      if bank_index not in records_tensors:
        tensor = schema.TensorT()
        tensor.name = f"nemochonk.moe_records.{bank_index}"
        tensor.type = schema.TensorType.UINT8
        bank_len = buffer_lengths[bank_index]
        if emit_odml_lut_moe and bank_len <= (1 << 31) - 1:
          tensor.shape = [bank_len]
        else:
          tensor.shape = [cfg.moe_num_experts, layout.stride]
        tensor.buffer = 0
        tensor.externalBuffer = buffer_ids[bank_index]
        subgraph.tensors.append(tensor)
        records_tensors[bank_index] = len(subgraph.tensors) - 1
      inputs = [int(i) for i in op.inputs]
      if emit_odml_lut_moe:
        # Canonical `odml.lut_moe`: [x, top_indices, top_weights, bank].
        op.opcodeIndex = lut_moe_opcode
        op.inputs = [
            inputs[0],
            inputs[2],
            inputs[1],
            records_tensors[bank_index],
        ]
        op.customOptions = lut_moe_opts_bytes
        op.customOptionsFormat = schema.CustomOptionsFormat.FLEXBUFFERS
      else:
        inputs[patch.MOE_RECORDS_OPERAND] = records_tensors[bank_index]
        op.inputs = inputs
      bound.add(bank_index)
  missing = sorted(set(buffer_ids) - bound)
  if missing:
    raise ValueError(f"No moe op found for MoE layers {missing}.")

  metadata_buffer = schema.BufferT()
  metadata_buffer.data = np.frombuffer(
      json.dumps(_bank_metadata(cfg, layers)).encode("utf-8"), dtype=np.uint8
  )
  model.buffers.append(metadata_buffer)
  entry = schema.MetadataT()
  entry.name = patch.RECORDS_FORMAT
  entry.buffer = len(model.buffers) - 1
  if model.metadata is None:
    model.metadata = []
  model.metadata.append(entry)

  builder = flatbuffers.Builder(len(model_bytes) + (1 << 16))
  builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
  return bytes(builder.Output())


def _prefill_decode_sections(toml_path: str) -> tuple[str, str | None]:
  """Returns the data paths of the prefill/decode model and weights sections."""
  with open(toml_path, "rb") as f:
    sections = tomllib.load(f).get("section", [])
  parent = os.path.dirname(toml_path)

  def find(section_type: str) -> str | None:
    for section in sections:
      if section.get("section_type") == section_type and str(
          section.get("model_type", "")
      ).endswith(_PREFILL_DECODE_SUFFIX):
        path = section["data_path"]
        return path if os.path.isabs(path) else os.path.join(parent, path)
    return None

  model_path = find(_SECTION_MODEL)
  if model_path is None:
    raise ValueError("The bundle has no prefill/decode model section.")
  return model_path, find(_SECTION_WEIGHTS)


def attach_expert_bank(
    litertlm_in: str,
    litertlm_out: str,
    cfg: config_lib.NemoChonkConfig,
    record_source: RecordSource,
    work_dir: str,
    *,
    emit_odml_lut_moe: bool = False,
    extra_sections: Callable[[str], None] | None = None,
) -> dict[str, Any]:
  """Adds the routed expert bank to an exported bundle.

  Args:
    litertlm_in: The bundle from the graph export (stub records operands).
    litertlm_out: The bundle to write.
    cfg: The exported model config.
    record_source: `(bank_index, expert) -> record bytes`.
    work_dir: Scratch directory.
    emit_odml_lut_moe: Whether to emit canonical `odml.lut_moe` ops and
      `ODMLLUTM` bank headers.
    extra_sections: Called with the path of the unpacked `model.toml` before the
      bundle is packed again, to add sections in the same pass.

  Returns:
    The bank metadata (see `patch.bank_metadata`).
  """
  unpack_dir = os.path.join(work_dir, "unpacked")
  if os.path.exists(unpack_dir):
    shutil.rmtree(unpack_dir)
  toml_path = litertlm_builder.unpack(litertlm_in, unpack_dir)
  model_path, weights_path = _prefill_decode_sections(toml_path)
  if weights_path is None:
    # No dense weight was externalized: start a weights section for the bank.
    weights_path = os.path.join(unpack_dir, "nemochonk_expert_bank.bin")
    with open(weights_path, "wb"):
      pass
    with open(toml_path, "a") as f:
      f.write(
          "\n[[section]]\n"
          f'section_type = "{_SECTION_WEIGHTS}"\n'
          f'model_type = "{_PREFILL_DECODE_SUFFIX}"\n'
          f'data_path = "{os.path.basename(weights_path)}"\n'
      )
  layers = write_expert_bank(
      weights_path, cfg, record_source, emit_odml_lut_moe=emit_odml_lut_moe
  )
  with open(model_path, "rb") as f:
    model_bytes = f.read()
  patched = patch_model_for_bank(
      model_bytes, cfg, layers, emit_odml_lut_moe=emit_odml_lut_moe
  )
  del model_bytes
  with open(model_path, "wb") as f:
    f.write(patched)
  del patched
  if extra_sections is not None:
    extra_sections(toml_path)
  os.makedirs(os.path.dirname(os.path.abspath(litertlm_out)), exist_ok=True)
  # The sections are written as they are: the dense weights are already
  # external and the records must keep their offsets.
  litertlm_builder.pack(toml_path, litertlm_out, weights_in_model_graph=True)
  return _bank_metadata(cfg, layers)


# ------------------------------------------------------------------------------
# Driver.
# ------------------------------------------------------------------------------


def _plan_rows(plan: Any) -> list[dict[str, str]]:
  return [
      {"setting": setting, "value": value, "source": source}
      for setting, value, source in plan.summary_rows()
  ]


def resolve_max_num_tokens(
    cache_length: int,
    prefill_lengths: Sequence[int],
    max_num_tokens: int | None = None,
    extra_rows: Sequence[int] = (),
) -> int:
  """Returns the `max_num_tokens` to package for a cache and its prefills.

  A prefill writes every row of its signature, padding included, at the cache
  position, and a write that would run past the end of the cache is moved back
  over earlier positions instead. A context of `max_num_tokens` positions
  therefore needs the longest prefill length as spare cache rows. The same
  holds for the other multi-row signatures (`extra_rows`), e.g. verify passes.

  Args:
    cache_length: Number of positions the DSA caches hold.
    prefill_lengths: Prefill signature lengths.
    max_num_tokens: The requested value, or `None` for the largest valid one.
    extra_rows: Rows of the other multi-row signatures.

  Returns:
    `max_num_tokens`, or `cache_length` minus the rows of the widest signature
    if it is `None`.

  Raises:
    ValueError: If the cache cannot hold a prefill and one more position, or
      `max_num_tokens` is not positive or needs a longer cache.
  """
  lengths = [int(length) for length in prefill_lengths]
  if not lengths:
    raise ValueError("At least one prefill length is required.")
  widest, what = max(lengths), "longest prefill length"
  extra = max((int(rows) for rows in extra_rows), default=0)
  if extra > widest:
    widest, what = extra, "rows of the widest signature"
  limit = int(cache_length) - widest
  if limit <= 0:
    raise ValueError(
        f"cache_length ({cache_length}) must exceed the {what} ({widest})."
    )
  if max_num_tokens is None:
    return limit
  max_num_tokens = int(max_num_tokens)
  if max_num_tokens <= 0:
    raise ValueError(f"max_num_tokens must be positive, got {max_num_tokens}.")
  if max_num_tokens > limit:
    raise ValueError(
        f"max_num_tokens ({max_num_tokens}) plus the {what} ({widest})"
        f" exceeds cache_length ({cache_length}); it may be at most {limit}."
    )
  return max_num_tokens


def kv_cache_bytes(
    cfg: config_lib.NemoChonkConfig, cache_length: int
) -> dict[str, Any]:
  """Bytes the DSA caches of the exported blocks take.

  A DSA block keeps, per position, a key and a value row per key/value head
  (`Hkv * Dh` values each) and an index key row (`Di` values).

  Args:
    cfg: The exported model config.
    cache_length: Number of positions the DSA caches hold.

  Returns:
    `dsa_blocks`, and `bytes_per_token` and `bytes` (for `cache_length`
    positions) by storage: `fp32`, what this export emits; `fp16`, float states
    under float16 activations; `int8_rows`, a compact layout of INT8 rows that
    each end in a 4-byte scale, which this export does not emit yet.
  """
  dsa_blocks = sum(block.is_dsa for block in cfg.blocks)
  per_token = {"fp32": 0, "fp16": 0, "int8_rows": 0}
  if dsa_blocks:
    rows = 2 * cfg.n_kv_heads
    values = rows * cfg.head_dim + cfg.dsa_index_dim
    per_token = {
        "fp32": 4 * values * dsa_blocks,
        "fp16": 2 * values * dsa_blocks,
        "int8_rows": (values + 4 * (rows + 1)) * dsa_blocks,
    }
  return {
      "cache_length": int(cache_length),
      "dsa_blocks": dsa_blocks,
      "bytes_per_token": per_token,
      "bytes": {
          storage: size * int(cache_length)
          for storage, size in per_token.items()
      },
  }


def runtime_limit_warnings(
    cfg: config_lib.NemoChonkConfig, cache_length: int
) -> list[str]:
  """Settings beyond what the targeted runtime's kernels are known to take."""
  warnings = []
  if not any(block.is_dsa for block in cfg.blocks):
    return warnings
  if int(cache_length) > RUNTIME_MAX_CACHE_LENGTH:
    warnings.append(
        f"cache_length ({cache_length}) exceeds {RUNTIME_MAX_CACHE_LENGTH},"
        " the most positions the sparse-attention kernels index."
    )
  if cfg.dsa_topk > RUNTIME_MAX_DSA_TOPK:
    warnings.append(
        f"dsa.topk ({cfg.dsa_topk}) exceeds {RUNTIME_MAX_DSA_TOPK}, the most"
        " keys the sparse-attention kernels select; cap it with dsa_topk."
    )
  return warnings


def check_mtp_target(
    verification: dict[str, Any],
    litertlm_path: str,
    cfg: config_lib.NemoChonkConfig,
    *,
    verify_widths: Sequence[int],
    prefill_lengths: Sequence[int],
    moe_implementation: str,
    emit_odml_lut_moe: bool,
) -> None:
  """Finishes the verification of a bundle that has verify signatures.

  Drops the problems the structural checker reports for a verify signature
  only because it does not know such signatures, and adds those of the MTP
  target contract. The bundle must also let the runtime roll a verify pass back
  by rows, which depends on the executor metadata packed in it: the fallback,
  a checkpoint of the states before every pass and a replay of the kept rows,
  is far slower and only logged as a warning.

  Args:
    verification: The non-strict report of `verify.verify_litertlm`; its
      `problems` are replaced and `rollback` is added.
    litertlm_path: The bundle.
    cfg: The exported model config.
    verify_widths: Rows of the verify signatures.
    prefill_lengths: Rows of the prefill signatures.
    moe_implementation: `custom_op` or `decomposed`.
    emit_odml_lut_moe: Whether routed experts are `odml.lut_moe` ops.

  Raises:
    ValueError: If a problem remains.
  """
  problems = [
      problem
      for problem in verification["problems"]
      if not VERIFY_SIGNATURE_PROBLEM.match(problem)
  ]
  model = verify.load_model(verify.read_prefill_decode_model(litertlm_path))
  problems.extend(
      mtp_exportable.check_main_mtp_contract(
          model,
          cfg,
          verify_widths,
          prefill_lengths,
          moe_implementation=moe_implementation,
          emit_odml_lut_moe=emit_odml_lut_moe,
      )
  )
  executor_metadata = mtp_exportable.read_executor_metadata(litertlm_path)
  if executor_metadata is None:
    problems.append("the bundle has no executor metadata section.")
  problems.extend(
      mtp_exportable.check_rollback_by_rows(model, executor_metadata)
  )
  verification["rollback"] = mtp_exportable.rollback_report(
      model, executor_metadata
  )
  verification["problems"] = problems
  if problems:
    raise ValueError(
        f"{litertlm_path} failed verification:\n" + "\n".join(problems)
    )


@contextlib.contextmanager
def _open_record_source(
    input_dir: str,
    cfg: config_lib.NemoChonkConfig,
    record_source: RecordSource | None,
) -> Iterator[RecordSource]:
  """Yields `record_source`, or the checkpoint's records if it is `None`."""
  if record_source is not None:
    yield record_source
    return
  source = SafetensorsRecordSource(input_dir, cfg)
  try:
    yield source
  finally:
    source.close()


def run_export(
    *,
    input_dir: str,
    output_dir: str,
    work_dir: str | None = None,
    max_blocks: int | None = None,
    block_indices: str | Sequence[int] | None = None,
    expert_format: str = extension_lib.EXPERT_FORMAT_MXFP4,
    externalize_experts: bool = True,
    moe_implementation: str = extension_lib.MOE_IMPLEMENTATION_CUSTOM_OP,
    octav_iters: int = patch.DEFAULT_OCTAV_ITERS,
    dense_quant: str = patch.DENSE_QUANT_NONE,
    quantization_recipe: str | None = None,
    prefill_lengths: Sequence[int] = (128,),
    cache_length: int = 4096,
    max_num_tokens: int | None = None,
    llm_metadata_pbtext: str | None = None,
    dry_run: bool = False,
    verify_export: bool = True,
    emit_odml_lut_moe: bool = False,
    keep_work_dir: bool = False,
    record_source: RecordSource | None = None,
    embeddings_input: bool = False,
    export_vision: bool = False,
    vision_image_size: Any = vision_main.DEFAULT_VISION_IMAGE_SIZE,
    vision_quant: str = vision_main.DEFAULT_VISION_QUANT,
    export_mtp: bool = False,
    verify_widths: Sequence[int] | None = None,
    attention_mask_input: str = mtp_exportable.ATTENTION_MASK_AUTO,
    alias_padding_routes: bool | None = None,
    dsa_topk: int | None = None,
) -> dict[str, Any]:
  """Exports a NemoChonk checkpoint; returns the export report.

  Args:
    input_dir: Checkpoint directory.
    output_dir: Receives `model.litertlm` and `export_report.json`.
    work_dir: Scratch directory; defaults to `<output_dir>/work`.
    max_blocks: Export only the first `max_blocks` fused blocks.
    block_indices: Export only these fused-block ids.
    expert_format: Format of the routed experts in the bundle.
    externalize_experts: Whether the routed experts are an external record bank.
    moe_implementation: `custom_op` or `decomposed`.
    octav_iters: OCTAV refinement steps of the INT4 quantizer.
    dense_quant: `none`, `recipe` or `octav`.
    quantization_recipe: Post-conversion recipe, for `dense_quant='recipe'`.
    prefill_lengths: Prefill signature lengths.
    cache_length: Number of positions the DSA caches hold.
    max_num_tokens: `max_num_tokens` of the LLM metadata; defaults to, and may
      not exceed, `cache_length - max(prefill_lengths)`.
    llm_metadata_pbtext: LlmMetadata text proto to package.
    dry_run: Only resolve the plan and run the preflight.
    verify_export: Whether to verify the bundle.
    emit_odml_lut_moe: Whether the routed experts of an external record bank are
      written as canonical `odml.lut_moe` ops, with an `ODMLLUTM` header at the
      start of each layer bank.
    keep_work_dir: Whether to keep the scratch directory.
    record_source: Overrides where expert records are read from, for the bank
      and for its verification.
    embeddings_input: Whether the prefill/decode graph takes `embeddings`
      instead of token ids, with the embedding table as an embedder model.
    export_vision: Whether to also export the vision tower as a vision encoder
      model of the bundle. Implies `embeddings_input`.
    vision_image_size: Static image sizes of the vision encoder: one size (`S`,
      `'S'`, `'HxW'` or `(H, W)`), a comma-separated string of sizes, or a list
      of sizes.
    vision_quant: Weight recipe of the vision encoder.
    export_mtp: Whether the graph serves an MTP drafter: `mtp_hidden` on every
      signature and `verify_{W}` signatures with per-row states.
    verify_widths: Rows of the verify signatures, with `export_mtp`; defaults to
      4.
    attention_mask_input: `keep`, `omit` or `auto` (omit the `mask` input once
      the largest mask would exceed 64 MiB).
    alias_padding_routes: Whether padding rows take the routed experts of row 0;
      defaults to `export_mtp`.
    dsa_topk: Cap of the keys the sparse attention selects.

  Returns:
    The report, also written to `<output_dir>/export_report.json` unless
    `dry_run`. It has the keys `embeddings_input` and `vision` only if the
    options are on.

  Raises:
    ValueError: If the options are inconsistent, or the preflight or the
      verification finds problems.
  """
  if dense_quant not in patch.DENSE_QUANT_MODES:
    raise ValueError(f"Unknown dense_quant: {dense_quant!r}")
  if (dense_quant == patch.DENSE_QUANT_RECIPE) != bool(quantization_recipe):
    raise ValueError(
        "quantization_recipe must be given with, and only with,"
        " dense_quant='recipe'."
    )
  requested_max_num_tokens = max_num_tokens
  max_num_tokens = resolve_max_num_tokens(
      cache_length, prefill_lengths, max_num_tokens
  )
  if verify_widths is not None and not export_mtp:
    raise ValueError("verify_widths needs export_mtp.")
  if work_dir is None:
    work_dir = os.path.join(output_dir, "work")
  embeddings_input = bool(embeddings_input or export_vision)
  vision_plan = None
  vision_warnings: list[str] = []
  if export_vision:
    vision_plan = vision_main.plan_vision_export(
        input_dir,
        image_size=vision_image_size,
        quant=vision_quant,
        max_num_tokens=max_num_tokens,
    )
    vision_warnings = vision_main.check_llm_metadata_pbtext(llm_metadata_pbtext)
  options = {
      "max_blocks": max_blocks,
      "block_indices": block_indices,
      "moe_implementation": moe_implementation,
      "expert_format": expert_format,
      "externalize_experts": externalize_experts,
  }
  cfg = extension_lib.load_nemochonk_config(input_dir, options=options)
  if (
      emit_odml_lut_moe
      and cfg.expert_storage != config_lib.EXPERT_STORAGE_LUT_RECORDS
  ):
    raise ValueError(
        "emit_odml_lut_moe needs an external record bank:"
        " moe_implementation='custom_op', expert_format='mxfp4' and"
        " externalize_experts=True."
    )
  mtp_exportable.apply_dsa_topk(cfg, dsa_topk)
  prefill_lengths = [int(length) for length in prefill_lengths]
  verify_widths = (
      mtp_exportable.resolve_verify_widths(verify_widths, cfg)
      if export_mtp
      else []
  )
  if verify_widths:
    max_num_tokens = resolve_max_num_tokens(
        cache_length,
        prefill_lengths,
        requested_max_num_tokens,
        extra_rows=verify_widths,
    )
  if alias_padding_routes is None:
    alias_padding_routes = bool(export_mtp)
  max_rows = max([1, *prefill_lengths, *verify_widths])
  keep_attention_mask = mtp_exportable.keeps_attention_mask(
      attention_mask_input, max_rows, cache_length
  )
  # The options that change the graph, for the extension that honors them.
  # Without any, the export is the one of the registered extension.
  target_kwargs: dict[str, Any] = {}
  if export_mtp:
    target_kwargs[mtp_exportable.EXPORT_MTP] = True
    target_kwargs[mtp_exportable.VERIFY_WIDTHS] = list(verify_widths)
  if alias_padding_routes or export_mtp:
    target_kwargs[mtp_exportable.ALIAS_PADDING_ROUTES] = bool(
        alias_padding_routes
    )
  if not keep_attention_mask:
    target_kwargs[mtp_exportable.ATTENTION_MASK_INPUT] = (
        mtp_exportable.ATTENTION_MASK_OMIT
    )
  if dsa_topk is not None:
    target_kwargs[mtp_exportable.DSA_TOPK] = int(dsa_topk)
  extension = (
      mtp_exportable.NemoChonkMtpExtension()
      if target_kwargs
      else extension_lib.NemoChonkExtension()
  )
  os.makedirs(work_dir, exist_ok=True)
  view = stage_hf_view(input_dir, work_dir)
  export_dir = os.path.join(work_dir, "export")
  export_kwargs = dict(
      model=view,
      output_dir=export_dir,
      task="text_generation",
      target="cpu_gpu",
      model_extension=extension,
      weights_dir=input_dir,
      use_v2=True,
      delete_in_memory_params=True,
      bundle_litert_lm=True,
      externalize_weights=True,
      keep_temporary_files=True,
      tokenizer_path_override=os.path.join(view, "tokenizer.json"),
      litert_lm_llm_metadata_override=llm_metadata_pbtext or "none",
      prefill_lengths=[int(length) for length in prefill_lengths],
      cache_length=int(cache_length),
      quantization_recipe=quantization_recipe,
      moe_implementation=moe_implementation,
      expert_format=expert_format,
      externalize_experts=externalize_experts,
      octav_iters=int(octav_iters),
      dense_quant=dense_quant,
      llm_metadata_max_num_tokens_override=max_num_tokens,
      **target_kwargs,
  )
  if max_blocks is not None:
    export_kwargs["max_blocks"] = int(max_blocks)
  if block_indices is not None:
    export_kwargs["block_indices"] = block_indices
  if embeddings_input:
    export_kwargs["embeddings_input"] = True

  report: dict[str, Any] = {
      "input_dir": input_dir,
      "moe_implementation": moe_implementation,
      "expert_format": expert_format,
      "externalize_experts": bool(externalize_experts),
      "emit_odml_lut_moe": bool(emit_odml_lut_moe),
      "export_mtp": bool(export_mtp),
      "dense_quant": dense_quant,
      "max_num_tokens": max_num_tokens,
      "attention_mask_input": {
          "policy": attention_mask_input,
          "kept": keep_attention_mask,
          "bytes": mtp_exportable.attention_mask_bytes(max_rows, cache_length),
      },
      "kv_cache_bytes": kv_cache_bytes(cfg, cache_length),
      "runtime_limit_warnings": runtime_limit_warnings(cfg, cache_length),
      "peak_rss_bytes": {},
  }
  if embeddings_input:
    report["embeddings_input"] = True
  if export_mtp:
    litertlm = os.path.join(output_dir, LITERTLM_NAME)
    report["mtp"] = {
        "verify_widths": list(verify_widths),
        "mtp_hidden_width": 2 * cfg.dim,
        "alias_padding_routes": bool(alias_padding_routes),
        "vstep_outputs": {
            f"{mtp_exportable.VERIFY_PREFIX}{width}": len(
                mtp_exportable.vstep_output_names(cfg, width)
            )
            for width in verify_widths
        },
        # Step 2: the drafter, exported from the same checkpoint and added to
        # this bundle.
        "drafter_command": (
            "export_nemochonk_mtp_main"
            f" --input_dir={shlex.quote(input_dir)}"
            f" --litertlm={shlex.quote(litertlm)}"
            f" --output_litertlm={shlex.quote(litertlm)}"
        ),
    }
  report["preflight"] = preflight(input_dir, cfg)
  if vision_plan is not None:
    report["vision"] = vision_main.vision_report(vision_plan, input_dir)
    report["vision"]["warnings"] = vision_warnings
  report["peak_rss_bytes"]["preflight"] = _peak_rss_bytes()
  if dry_run:
    plan = export_pkg.export(dry_run=True, **export_kwargs)
    report["plan"] = _plan_rows(plan)
    if not keep_work_dir:
      shutil.rmtree(work_dir, ignore_errors=True)
    return report
  if report["preflight"]["problems"]:
    raise ValueError(
        "The checkpoint does not fit the model:\n"
        + "\n".join(report["preflight"]["problems"])
    )
  vision_tflite = None
  if vision_plan is not None:
    if report["vision"]["preflight"]["problems"]:
      raise ValueError(
          "The checkpoint does not fit the vision tower:\n"
          + "\n".join(report["vision"]["preflight"]["problems"])
      )
    # Before the text export, so that a vision failure does not cost it.
    vision_tflite = vision_main.export_vision_tflite(
        vision_plan, input_dir, work_dir, octav_iters=int(octav_iters)
    )
    report["peak_rss_bytes"]["vision_export"] = _peak_rss_bytes()

  def attach_vision_sections(toml_path: str) -> None:
    record_vision(
        vision_main.attach_vision_sections(
            toml_path, vision_tflite, vision_plan
        )
    )

  def record_vision(attached: dict[str, Any]) -> None:
    report["vision"]["warnings"] = sorted(
        set(vision_warnings) | set(attached.pop("warnings"))
    )
    report["vision"].update(attached)

  if os.path.exists(export_dir):
    shutil.rmtree(export_dir)
  plan = export_pkg.export(**export_kwargs)
  report["plan"] = _plan_rows(plan)
  report["peak_rss_bytes"]["graph_export"] = _peak_rss_bytes()
  exported = plan.artifacts.litert_lm_model_path

  os.makedirs(output_dir, exist_ok=True)
  litertlm_path = os.path.join(output_dir, LITERTLM_NAME)
  if (
      cfg.expert_storage == config_lib.EXPERT_STORAGE_LUT_RECORDS
      and _moe_blocks(cfg)
  ):
    with _open_record_source(input_dir, cfg, record_source) as source:
      report["expert_bank"] = attach_expert_bank(
          exported,
          litertlm_path,
          cfg,
          source,
          work_dir,
          emit_odml_lut_moe=emit_odml_lut_moe,
          # The bank and the vision encoder share one unpack and pack.
          extra_sections=(
              attach_vision_sections if vision_plan is not None else None
          ),
      )
    report["peak_rss_bytes"]["expert_bank"] = _peak_rss_bytes()
  elif vision_plan is not None:
    record_vision(
        vision_main.attach_vision_encoder(
            exported, litertlm_path, vision_tflite, vision_plan, work_dir
        )
    )
  else:
    shutil.copyfile(exported, litertlm_path)
  report["litertlm_path"] = litertlm_path
  report["litertlm_bytes"] = os.path.getsize(litertlm_path)

  if verify_export:
    verify_kwargs = dict(
        moe_implementation=moe_implementation,
        prefill_lengths=[int(length) for length in prefill_lengths],
        emit_odml_lut_moe=emit_odml_lut_moe,
        strict=True,
    )
    if embeddings_input:
      verify_kwargs["embeddings_input"] = True
    if export_mtp:
      # The structural checker knows prefill and decode signatures only; its
      # report is completed by `check_mtp_target` below.
      verify_kwargs.update(prefill_lengths=None, strict=False)
    if "expert_bank" in report:
      # The bank is compared with the records it was written from.
      with _open_record_source(input_dir, cfg, record_source) as source:
        report["verification"] = verify.verify_litertlm(
            litertlm_path, cfg, record_source=source, **verify_kwargs
        )
    else:
      report["verification"] = verify.verify_litertlm(
          litertlm_path, cfg, **verify_kwargs
      )
    if vision_plan is not None:
      report["vision"]["verification"] = vision_main.verify_vision_bundle(
          litertlm_path, vision_plan
      )
    if export_mtp:
      check_mtp_target(
          report["verification"],
          litertlm_path,
          cfg,
          verify_widths=verify_widths,
          prefill_lengths=prefill_lengths,
          moe_implementation=moe_implementation,
          emit_odml_lut_moe=emit_odml_lut_moe,
      )
    report["peak_rss_bytes"]["verification"] = _peak_rss_bytes()
  with open(os.path.join(output_dir, REPORT_NAME), "w") as f:
    json.dump(report, f, indent=2)
  if not keep_work_dir:
    shutil.rmtree(work_dir, ignore_errors=True)
  return report


def main(argv: Sequence[str]) -> None:
  if len(argv) > 1:
    raise app.UsageError(f"Unexpected positional arguments: {argv[1:]}")
  if not _INPUT_DIR.value:
    raise app.UsageError("--input_dir is required.")
  if not _OUTPUT_DIR.value and not _DRY_RUN.value:
    raise app.UsageError("--output_dir is required unless --dry_run.")
  output_dir = _OUTPUT_DIR.value or _WORK_DIR.value
  if not output_dir:
    raise app.UsageError("--dry_run needs --work_dir or --output_dir.")
  report = run_export(
      input_dir=_INPUT_DIR.value,
      output_dir=output_dir,
      work_dir=_WORK_DIR.value,
      max_blocks=_MAX_BLOCKS.value,
      block_indices=_BLOCK_INDICES.value,
      expert_format=_EXPERT_FORMAT.value,
      externalize_experts=_EXTERNALIZE_EXPERTS.value,
      moe_implementation=_MOE_IMPLEMENTATION.value,
      octav_iters=_OCTAV_ITERS.value,
      dense_quant=_DENSE_QUANT.value,
      quantization_recipe=_QUANTIZATION_RECIPE.value,
      prefill_lengths=[int(length) for length in _PREFILL_LENGTHS.value],
      cache_length=_CACHE_LENGTH.value,
      max_num_tokens=_MAX_NUM_TOKENS.value,
      llm_metadata_pbtext=_LLM_METADATA_PBTEXT.value,
      dry_run=_DRY_RUN.value,
      verify_export=_VERIFY.value,
      emit_odml_lut_moe=_EMIT_ODML_LUT_MOE.value,
      keep_work_dir=_KEEP_WORK_DIR.value,
      embeddings_input=_EMBEDDINGS_INPUT.value,
      export_vision=_EXPORT_VISION.value,
      vision_image_size=vision_main.VISION_IMAGE_SIZE.value,
      vision_quant=vision_main.VISION_QUANT.value,
      export_mtp=_EXPORT_MTP.value,
      verify_widths=(
          None
          if _VERIFY_WIDTHS.value is None
          else [int(width) for width in _VERIFY_WIDTHS.value]
      ),
      attention_mask_input=_ATTENTION_MASK_INPUT.value,
      alias_padding_routes=_ALIAS_PADDING_ROUTES.value,
      dsa_topk=_DSA_TOPK.value,
  )
  print(json.dumps(report, indent=2))
  problems = list(report["preflight"]["problems"])
  if "vision" in report:
    problems += report["vision"]["preflight"]["problems"]
  if problems:
    raise app.UsageError(
        "The checkpoint does not fit the model:\n" + "\n".join(problems)
    )


if __name__ == "__main__":
  app.run(main)
