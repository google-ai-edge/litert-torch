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
r"""Exports the MTP drafter of a NemoChonk checkpoint into a `.litertlm` bundle.

Step 2 of the MTP export. Step 1, `export_nemochonk_main --export_mtp`, exports
the target model once; it does not depend on how the MTP head is wired. This
step is quick and can be repeated for another variant (`--concat_order`,
`--h_tap`, `--recur_feed`, `--ring_size`, `--resident_mtp_experts`):

A. Convert the drafter (`mtp_step` and `mtp_prime`), streaming the MTP tensors
   and the LM head from the checkpoint.
B. Move its weights to a weights file, and point the LM head at the bytes the
   bundle's main model already stores: the drafter's own file does not hold
   the head.
C. Append the routed expert bank of the MTP layer, with its `ODMLLUTM` header,
   and bind the routed-expert ops to it.
D. Add an embedder model if the bundle has none: the drafter takes embeddings.
E. Write the bundle with the `mtp_drafter` model and weights sections, and
   `mtp_export_report.json`.

Example:

  export_nemochonk_mtp_main --input_dir=/path/to/checkpoint \
    --litertlm=/path/to/output/model.litertlm \
    --output_litertlm=/path/to/output/model_mtp.litertlm

`--check_mtp_parity` instead scores the wirings of the MTP head on a text,
without a target model, and exits 0 if the data supports `--concat_order`, 2
if it supports the other order and 3 if it does not tell.
"""

from collections.abc import Sequence
import dataclasses
import hashlib
import json
import os
import pathlib
import re
import shutil
import sys
import tempfile
import tomllib
from typing import Any

from absl import app
from absl import flags
from litert_torch.generative.export_hf.core import weights_loader as weights_loader_lib
from litert_torch.generative.export_hf.model_ext.nemochonk import config as config_lib
from litert_torch.generative.export_hf.model_ext.nemochonk import export_nemochonk_main as export_main
from litert_torch.generative.export_hf.model_ext.nemochonk import extension as extension_lib
from litert_torch.generative.export_hf.model_ext.nemochonk import modeling_nemochonk as modeling
from litert_torch.generative.export_hf.model_ext.nemochonk import mtp_exportable
from litert_torch.generative.export_hf.model_ext.nemochonk import mtp_modeling
from litert_torch.generative.export_hf.model_ext.nemochonk import patch
from litert_torch.generative.export_hf.model_ext.nemochonk import tekken_tokenizer
from litert_torch.generative.export_hf.model_ext.nemochonk import verify_nemochonk_export as verify
import numpy as np
import torch
import transformers

from litert_lm_builder import externalize_tflite_flatbuffer
import litert_lm_builder as litertlm_builder
from tensorflow.lite.python import schema_py_generated as schema  # pylint: disable=g-direct-tensorflow-import

DENSE_QUANT_AUTO = "auto"
EMBEDDER_AUTO = "auto"
EMBEDDER_BUILD = "build"
EMBEDDER_SKIP = "skip"
EMBEDDER_POLICIES = (EMBEDDER_AUTO, EMBEDDER_BUILD, EMBEDDER_SKIP)

# The flags of this binary. They are kept apart from the global flags because
# `export_nemochonk_main`, whose bank writer this module reuses, defines flags
# of the same names (`--input_dir`, `--dry_run`, ...) for its own binary.
FLAGS = flags.FlagValues()

_INPUT_DIR = flags.DEFINE_string(
    "input_dir",
    None,
    "Checkpoint directory (params.json, tekken.json, shards).",
    flag_values=FLAGS,
)
_LITERTLM = flags.DEFINE_string(
    "litertlm",
    None,
    "Bundle exported with `export_nemochonk_main --export_mtp`, to add the"
    " drafter to.",
    flag_values=FLAGS,
)
_OUTPUT_LITERTLM = flags.DEFINE_string(
    "output_litertlm",
    None,
    "Bundle to write; may be the same file as --litertlm.",
    flag_values=FLAGS,
)
_OUTPUT_TFLITE = flags.DEFINE_string(
    "output_tflite",
    None,
    "Also keep the converted drafter here, with its weights in the file and"
    " no expert bank attached.",
    flag_values=FLAGS,
)
_WORK_DIR = flags.DEFINE_string(
    "work_dir",
    None,
    "Scratch directory. Defaults to <output dir>/mtp_work.",
    flag_values=FLAGS,
)
_CONCAT_ORDER = flags.DEFINE_enum(
    "concat_order",
    mtp_modeling.CONCAT_ORDER_EH,
    list(mtp_modeling.CONCAT_ORDERS),
    "Input of the MTP projection: eh is [embedding, hidden], he is [hidden,"
    " embedding].",
    flag_values=FLAGS,
)
_H_TAP = flags.DEFINE_enum(
    "h_tap",
    mtp_modeling.H_TAP_POST_NORM,
    list(mtp_modeling.H_TAPS),
    "Hidden state the drafter reads from the target: the one the LM head"
    " reads (post_norm) or the readout before the final norm (pre_norm).",
    flag_values=FLAGS,
)
_RECUR_FEED = flags.DEFINE_enum(
    "recur_feed",
    mtp_modeling.RECUR_FEED_NORMED,
    list(mtp_modeling.RECUR_FEEDS),
    "Hidden state of a recursive draft step: the MTP layer output after the"
    " MTP norm (normed) or before it (raw).",
    flag_values=FLAGS,
)
_RING_SIZE = flags.DEFINE_integer(
    "ring_size",
    None,
    "Positions the drafter's key/value ring holds, at most the MTP layer's"
    " dsa.topk. Defaults to min(topk, 2048).",
    lower_bound=1,
    flag_values=FLAGS,
)
_PRIME_ROWS = flags.DEFINE_integer(
    "prime_rows",
    None,
    "Rows of the mtp_prime signature, in [2, 8]. Defaults to the widest"
    " verify signature of --litertlm, or 4.",
    flag_values=FLAGS,
)
_RESIDENT_MTP_EXPERTS = flags.DEFINE_bool(
    "resident_mtp_experts",
    False,
    "Make the expert bank an ordinary external buffer that the runtime maps"
    " whole, instead of one whose records it streams on demand.",
    flag_values=FLAGS,
)
_DENSE_QUANT = flags.DEFINE_enum(
    "dense_quant",
    DENSE_QUANT_AUTO,
    [DENSE_QUANT_AUTO, patch.DENSE_QUANT_NONE, patch.DENSE_QUANT_OCTAV],
    "Dense weights of the drafter: float32 (none) or quantized while streamed"
    " (octav). auto follows the main model of --litertlm, which the LM head"
    " must match to be shared with it.",
    flag_values=FLAGS,
)
_EMBEDDER = flags.DEFINE_enum(
    "embedder",
    EMBEDDER_AUTO,
    list(EMBEDDER_POLICIES),
    "Embedder model of the bundle, which the drafter's embeddings come from:"
    " auto adds one if the bundle has none, build replaces any, skip adds"
    " none.",
    flag_values=FLAGS,
)
_EMIT_LOGITS = flags.DEFINE_bool(
    "emit_logits",
    False,
    "Also return the logits of every row (debugging; costs the LM head on"
    " every row).",
    flag_values=FLAGS,
)
_MOE_IMPLEMENTATION = flags.DEFINE_enum(
    "moe_implementation",
    patch.MOE_IMPLEMENTATION_CUSTOM_OP,
    [patch.MOE_IMPLEMENTATION_CUSTOM_OP, patch.MOE_IMPLEMENTATION_DECOMPOSED],
    "custom_op: the routed experts are an op over the expert bank."
    " decomposed: an exact dense decomposition (CPU-runnable, tiny models).",
    flag_values=FLAGS,
)
_QSCALE_MODE = flags.DEFINE_enum(
    "qscale_mode",
    mtp_modeling.QSCALE_IGNORE,
    list(mtp_modeling.QSCALE_MODES),
    "Weights stored with block scales: ignore loads them as stored, like the"
    " main model; multiply applies the scales; auto fails if a weight holds"
    " quantization codes.",
    flag_values=FLAGS,
)
_CHECK_MTP_PARITY = flags.DEFINE_bool(
    "check_mtp_parity",
    False,
    "Score the wirings of the MTP head on a text and exit: 0 if the data"
    " supports --concat_order, 2 if the other order, 3 if neither.",
    flag_values=FLAGS,
)
_PARITY_TEXT_FILE = flags.DEFINE_string(
    "parity_text_file",
    None,
    "Text for --check_mtp_parity; a built-in passage by default.",
    flag_values=FLAGS,
)
_DRY_RUN = flags.DEFINE_bool(
    "dry_run",
    False,
    "Print the plan as JSON and exit, without reading tensor data.",
    flag_values=FLAGS,
)
_KEEP_WORK_DIR = flags.DEFINE_bool(
    "keep_work_dir",
    False,
    "Keep the scratch directory.",
    flag_values=FLAGS,
)

REPORT_NAME = "mtp_export_report.json"
DRAFTER_MODEL_TYPE = "mtp_drafter"
EMBEDDER_MODEL_TYPE = "embedder"
_MAIN_MODEL_TYPE = "prefill_decode"
_WIRE_PREFIX = "tf_lite_"
# Group a model uses for payloads stored in the main model's weights section.
MAIN_WEIGHT_GROUP = mtp_exportable.MAIN_WEIGHT_GROUP
BANK_STREAMED = "streamed"
BANK_RESIDENT = "resident"
_SECTION_MODEL = "TFLiteModel"
_SECTION_WEIGHTS = "TFLiteWeights"
# Tensors of at most this many elements stay in the model file, as in the
# bundles the export pipeline writes.
_EXTERNALIZE_THRESHOLD = 256
_SECTION_HEADER = re.compile(r"(?m)^\[\[section\]\][ \t]*$")

PARITY_EXIT_SUPPORTED = 0
PARITY_EXIT_OTHER_ORDER = 2
PARITY_EXIT_INCONCLUSIVE = 3
# Mean log-probability, in nats, by which one concat order must beat the other.
PARITY_MARGIN = 1.0
PARITY_MAX_TOKENS = 128
_PARITY_TEXT = (
    "The river rose slowly through the night, and by morning the lower fields"
    " lay under a sheet of grey water. Nobody in the village was surprised."
    " The old people had watched the clouds gather over the hills for three"
    " days, and they had moved the animals to the barn on the ridge before"
    " the first rain fell. When the sun came out again the children ran down"
    " to the edge of the flood to look for fish among the fence posts, while"
    " their parents counted sacks of grain and argued about how long the road"
    " to the market town would stay closed. It was not the worst flood anyone"
    " remembered, but it was the first one in many years, and everybody had a"
    " story to tell about it."
)


# ------------------------------------------------------------------------------
# The bundle.
# ------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class BundleSection:
  """A section of an unpacked bundle.

  Attributes:
    section_type: E.g. `TFLiteModel` or `TFLiteWeights`.
    model_type: The model type without its wire prefix, e.g. `prefill_decode`;
      empty for sections that have none.
    path: The unpacked file.
  """

  section_type: str
  model_type: str
  path: str


def read_bundle_sections(toml_path: str) -> list[BundleSection]:
  """Lists the sections of an unpacked bundle from its `model.toml`."""
  with open(toml_path, "rb") as f:
    sections = tomllib.load(f).get("section", [])
  parent = os.path.dirname(toml_path)
  result = []
  for section in sections:
    path = section.get("data_path", "")
    if path and not os.path.isabs(path):
      path = os.path.join(parent, path)
    result.append(
        BundleSection(
            section_type=str(section.get("section_type", "")),
            model_type=str(section.get("model_type", "")).removeprefix(
                _WIRE_PREFIX
            ),
            path=path,
        )
    )
  return result


def _find_section(
    sections: Sequence[BundleSection], section_type: str, model_type: str
) -> BundleSection | None:
  for section in sections:
    if section.section_type == section_type and (
        section.model_type == model_type
    ):
      return section
  return None


def replace_model_sections(
    toml_path: str, new_sections: Sequence[BundleSection]
) -> None:
  """Rewrites `model.toml` with new model and weights sections.

  The model and weights sections of the model types of `new_sections` are
  dropped, and `new_sections` are appended. Every other section is kept as it
  is.

  Args:
    toml_path: The `model.toml` of an unpacked bundle.
    new_sections: The sections to add; their files are referenced by path
      relative to the directory of `toml_path` if they are inside it.
  """
  with open(toml_path, "r") as f:
    text = f.read()
  replaced = {section.model_type for section in new_sections}
  head, *blocks = _SECTION_HEADER.split(text)
  kept = [head.rstrip("\n")] if head.strip() else []
  for block in blocks:
    fields = tomllib.loads(block)
    model_type = str(fields.get("model_type", "")).removeprefix(_WIRE_PREFIX)
    if (
        fields.get("section_type") in (_SECTION_MODEL, _SECTION_WEIGHTS)
        and model_type in replaced
    ):
      continue
    kept.append("[[section]]\n" + block.strip("\n"))
  parent = os.path.dirname(os.path.abspath(toml_path))
  for section in new_sections:
    path = os.path.abspath(section.path)
    if os.path.dirname(path) == parent:
      path = os.path.basename(path)
    kept.append(
        "[[section]]\n"
        f'section_type = "{section.section_type}"\n'
        f'model_type = "{section.model_type}"\n'
        f'data_path = "{path}"'
    )
  with open(toml_path, "w") as f:
    f.write("\n\n".join(kept) + "\n")


def inspect_main_model(
    model: Any, cfg: config_lib.NemoChonkConfig
) -> dict[str, Any]:
  """Checks that a main model serves a drafter, and describes it.

  Args:
    model: Path, bytes or unpacked `ModelT` of the prefill/decode `.tflite`.
    cfg: The config of the checkpoint.

  Returns:
    The `signatures`, the `verify_widths` and `prefill_lengths`, and
    `dense_quant`: `octav` if the LM head is quantized, else `none`.

  Raises:
    ValueError: If the model has no verify signature, or a signature lacks
      `mtp_hidden [1, rows, 2 * D]`: it was not exported with `export_mtp`.
  """
  model_t = verify.load_model(model)
  keys = verify.signature_keys(model_t)
  verify_widths = mtp_exportable.verify_signature_widths(model_t)
  prefill_lengths = sorted(
      mtp_exportable.signature_rows(key)
      for key in keys
      if key.startswith("prefill_")
      and mtp_exportable.signature_rows(key) is not None
  )
  problems = []
  if not verify_widths:
    problems.append("it has no verify signature.")
  for key in keys:
    rows = mtp_exportable.signature_rows(key)
    _, outputs = mtp_exportable.signature_tensors(model_t, key)
    hidden = outputs.get(mtp_exportable.MTP_HIDDEN)
    shape = None if hidden is None else [int(d) for d in hidden.shape]
    if (
        shape is None
        or shape[-1] != 2 * cfg.dim
        or (rows is not None and shape != [1, rows, 2 * cfg.dim])
    ):
      problems.append(
          f"signature '{key}' has '{mtp_exportable.MTP_HIDDEN}' {shape},"
          f" expected [1, rows, {2 * cfg.dim}]."
      )
  if problems:
    raise ValueError(
        "The bundle's main model does not serve an MTP drafter (export it"
        " with `export_nemochonk_main --export_mtp`): "
        + " ".join(problems)
    )
  heads = mtp_exportable.find_lm_head(model_t, cfg.vocab_size, cfg.dim)
  quantized = bool(heads) and heads[0].type != schema.TensorType.FLOAT32
  return {
      "signatures": sorted(keys),
      "verify_widths": verify_widths,
      "prefill_lengths": prefill_lengths,
      "dense_quant": (
          patch.DENSE_QUANT_OCTAV if quantized else patch.DENSE_QUANT_NONE
      ),
  }


# ------------------------------------------------------------------------------
# B. Weights: the drafter's own file, and the LM head shared with the main
# model.
# ------------------------------------------------------------------------------


def _head_placement(
    model: Any, cfg: config_lib.NemoChonkConfig
) -> tuple[str, int, int] | None:
  """`(group, offset, length)` of a model's externalized LM head, if any."""
  model_t = verify.load_model(model)
  heads = mtp_exportable.find_lm_head(model_t, cfg.vocab_size, cfg.dim)
  placements = set()
  for tensor in heads:
    entry = mtp_exportable.external_buffer(model_t, tensor)
    if entry is None:
      return None
    placements.add((
        mtp_exportable.external_group_name(model_t, entry),
        int(entry.offset),
        int(entry.length),
    ))
  if len(placements) != 1:
    return None
  return placements.pop()


def share_weights_with_main(
    drafter_model: str,
    drafter_weights: str,
    main_model: str,
    main_weights: str,
    output_dir: str,
    cfg: config_lib.NemoChonkConfig,
) -> dict[str, Any]:
  """Points drafter payloads the main model already stores at its copy.

  A payload of the drafter is redirected to the main model's weights section
  if a payload there has the same length and the same SHA-256, so a mismatch
  can never alias other bytes: it only leaves the drafter its own copy. Only
  main-model payloads as long as a drafter payload are read.

  Args:
    drafter_model: The externalized drafter `.tflite`.
    drafter_weights: Its weights file.
    main_model: The bundle's main `.tflite`.
    main_weights: The main model's weights file.
    output_dir: Receives `model.tflite` and the drafter's compacted weights
      file, named after the weights group.
    cfg: The config of the checkpoint.

  Returns:
    `redirected_buffers`, `shared_bytes`, and for the LM head
    `lm_head_shared` and `lm_head_shared_bytes`.
  """
  with open(drafter_model, "rb") as f:
    drafter_t = verify.load_model(f.read())
  with open(main_model, "rb") as f:
    main_t = verify.load_model(f.read())
  lengths = {
      int(entry.length)
      for entry in drafter_t.externalBuffers or []
      if mtp_exportable.external_group_name(drafter_t, entry)
      == patch.WEIGHT_GROUP
  }
  redirects = {}
  with open(main_weights, "rb") as f:
    for entry in main_t.externalBuffers or []:
      offset, length = int(entry.offset), int(entry.length)
      if (
          length not in lengths
          or mtp_exportable.external_group_name(main_t, entry)
          != patch.WEIGHT_GROUP
      ):
        continue
      f.seek(offset)
      digest = (length, hashlib.sha256(f.read(length)).digest())
      redirects.setdefault(digest, (MAIN_WEIGHT_GROUP, offset, length))
  result = externalize_tflite_flatbuffer.redirect_external_weights(
      input_model=pathlib.Path(drafter_model),
      input_weights=pathlib.Path(drafter_weights),
      output_dir=pathlib.Path(output_dir),
      group_name=patch.WEIGHT_GROUP,
      redirects=redirects,
  )
  shared_model = os.path.join(output_dir, "model.tflite")
  head = _head_placement(shared_model, cfg)
  main_head = _head_placement(main_t, cfg)
  shared = (
      head is not None
      and main_head is not None
      and head[0] == MAIN_WEIGHT_GROUP
      and head[1:] == main_head[1:]
  )
  return {
      "redirected_buffers": result.redirected_buffers,
      "shared_bytes": result.removed_bytes,
      "lm_head_shared": shared,
      "lm_head_shared_bytes": head[2] if shared else 0,
  }


def externalize_model(tflite_path: str, output_dir: str) -> tuple[str, str]:
  """Moves a model's large weights to a file; returns `(model, weights)`."""
  externalize_tflite_flatbuffer.externalize(
      input_model=pathlib.Path(tflite_path),
      output_dir=pathlib.Path(output_dir),
      group_name=patch.WEIGHT_GROUP,
      num_elements_threshold=_EXTERNALIZE_THRESHOLD,
  )
  return (
      os.path.join(output_dir, "model.tflite"),
      os.path.join(output_dir, patch.WEIGHT_GROUP),
  )


# ------------------------------------------------------------------------------
# C. The routed expert bank of the MTP layer.
# ------------------------------------------------------------------------------


def attach_drafter_bank(
    model_path: str,
    weights_path: str,
    mtp_config: config_lib.NemoChonkConfig,
    record_source: export_main.RecordSource,
    *,
    streamed: bool,
) -> list[dict[str, int]]:
  """Appends the MTP layer's expert bank and binds the drafter to it.

  The bank is the `ODMLLUTM` header followed by the packed records of the
  checkpoint's experts, appended to the drafter's weights at the record
  alignment. The `moe` ops of both signatures become `odml.lut_moe` ops over
  it.

  Args:
    model_path: The drafter `.tflite`, rewritten in place.
    weights_path: The drafter's weights file, appended to.
    mtp_config: The one-block config of the drafter.
    record_source: `(bank_index, expert) -> record bytes`.
    streamed: Whether the runtime streams the records it needs; otherwise the
      bank is an ordinary external buffer it maps whole.

  Returns:
    The `layers` of the bank metadata (see `patch.bank_metadata`): the offset
    and length of the bank in the weights file.
  """
  layers = export_main.write_expert_bank(
      weights_path, mtp_config, record_source, emit_odml_lut_moe=True
  )
  with open(model_path, "rb") as f:
    model_bytes = f.read()
  patched = export_main.patch_model_for_bank(
      model_bytes,
      mtp_config,
      layers,
      emit_odml_lut_moe=True,
      streamed=streamed,
  )
  with open(model_path, "wb") as f:
    f.write(patched)
  return patch.bank_metadata(
      num_experts=mtp_config.moe_num_experts,
      latent_dim=mtp_config.moe_latent_dim,
      hidden_dim=mtp_config.moe_hidden_dim,
      layers=layers,
  )["layers"]


def bank_plan(
    mtp_config: config_lib.NemoChonkConfig, *, streamed: bool, prime_rows: int
) -> dict[str, Any]:
  """The expert bank of the MTP layer, as the report's `mtp_bank`.

  What a runtime that streams expert records needs to budget the drafter: the
  bank is one layer of `records` records of `record_bytes` each after a header,
  and a call reads at most `top_k` of them per row.

  Args:
    mtp_config: The one-block config of the drafter.
    streamed: Whether the runtime streams the records it needs, or maps the bank
      whole.
    prime_rows: Rows of `mtp_prime`.

  Returns:
    `mode` (`streamed` or `resident`), the `group` and `packing` of the bank's
    external buffer, its `bytes` (header and records), `header_bytes`,
    `records`, `record_bytes` (the stride), `record_payload_bytes`, `top_k`
    and the `rows_per_call` of each signature.
  """
  layout = patch.record_layout(
      mtp_config.moe_hidden_dim, mtp_config.moe_latent_dim
  )
  header = patch.lut_moe_bank_header_bytes(mtp_config.moe_num_experts)
  return {
      "mode": BANK_STREAMED if streamed else BANK_RESIDENT,
      "group": patch.WEIGHT_GROUP,
      "packing": patch.RECORDS_FORMAT if streamed else "",
      "bytes": header + mtp_config.moe_num_experts * layout.stride,
      "header_bytes": header,
      "records": mtp_config.moe_num_experts,
      "record_bytes": layout.stride,
      "record_payload_bytes": layout.payload,
      "top_k": mtp_config.moe_top_k,
      "rows_per_call": {
          mtp_exportable.STEP_SIGNATURE: 1,
          mtp_exportable.PRIME_SIGNATURE: int(prime_rows),
      },
  }


# ------------------------------------------------------------------------------
# Parity: which wiring of the MTP head does the checkpoint support?
# ------------------------------------------------------------------------------


class _CheckpointExpertOps(modeling.NemoChonkOps):
  """Reference lowering points that decode only the experts a row routes to."""

  # Decoded experts kept; a decoded expert is far larger than its record.
  _MAX_DECODED = 64

  def __init__(self, try_load: mtp_modeling.TryLoad):
    self._try_load = try_load
    self._experts: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

  def _expert(self, expert: int) -> tuple[torch.Tensor, torch.Tensor]:
    if expert not in self._experts:
      if len(self._experts) >= self._MAX_DECODED:
        del self._experts[next(iter(self._experts))]
      prefix = f"{mtp_modeling.MTP_LAYER}.experts.{expert}"
      self._experts[expert] = (
          patch.load_expert_matrix(self._try_load, f"{prefix}.w1"),
          patch.load_expert_matrix(self._try_load, f"{prefix}.w2"),
      )
    return self._experts[expert]

  def routed_experts(self, experts, latent, top_weights, top_indices):
    ids = sorted({int(i) for i in top_indices.reshape(-1).tolist()})
    slot = {expert: index for index, expert in enumerate(ids)}
    matrices = [self._expert(expert) for expert in ids]
    up = torch.stack([up for up, _ in matrices])
    down = torch.stack([down for _, down in matrices])
    local = torch.tensor(
        [slot[int(i)] for i in top_indices.reshape(-1).tolist()],
        dtype=torch.int32,
    ).reshape(top_indices.shape)
    return modeling.routed_experts_gather(
        latent, top_weights, local, up, down, clamp_scale=experts.clamp_scale
    )


def load_tokenizer(input_dir: str) -> Any:
  """The tokenizer of a checkpoint, converted from its `tekken.json`."""
  with open(os.path.join(input_dir, "tekken.json"), "rb") as f:
    tekken = json.load(f)
  with tempfile.TemporaryDirectory() as directory:
    tokenizer_file = os.path.join(directory, "tokenizer.json")
    with open(tokenizer_file, "w", encoding="utf-8") as f:
      json.dump(
          tekken_tokenizer.convert_tekken_dict_to_hf(tekken),
          f,
          ensure_ascii=False,
      )
    return transformers.PreTrainedTokenizerFast(
        tokenizer_file=tokenizer_file,
        **tekken_tokenizer.build_tokenizer_config(tekken),
    )


def _token_scores(logits: np.ndarray, token: int) -> tuple[int, float]:
  """`(rank of the token, its log-probability)` under a row of logits."""
  logits = logits.astype(np.float64)
  shifted = logits - logits.max()
  log_prob = shifted[token] - np.log(np.exp(shifted).sum())
  return int((logits > logits[token]).sum()) + 1, float(log_prob)


def _summarize(scores: Sequence[tuple[int, float]]) -> dict[str, float]:
  ranks = np.array([rank for rank, _ in scores], dtype=np.float64)
  return {
      "count": len(scores),
      "mrr": float((1.0 / ranks).mean()),
      "top1": float((ranks <= 1).mean()),
      "top10": float((ranks <= 10).mean()),
      "mean_log_prob": float(np.mean([log_prob for _, log_prob in scores])),
  }


def check_mtp_parity(
    input_dir: str,
    *,
    concat_order: str = mtp_modeling.CONCAT_ORDER_EH,
    h_tap: str = mtp_modeling.H_TAP_POST_NORM,
    recur_feed: str = mtp_modeling.RECUR_FEED_NORMED,
    ring_size: int | None = None,
    qscale_mode: str = mtp_modeling.QSCALE_IGNORE,
    text: str | None = None,
    max_tokens: int = PARITY_MAX_TOKENS,
) -> dict[str, Any]:
  """Scores the wirings of the MTP head on a text, without a target model.

  For each position of the tokenized text, the hidden state of the target is
  replaced by a proxy: the LM head row of the token the position predicts,
  scaled like a final-normed hidden state (and divided by the final norm
  weight for the pre-norm half). The drafter is given that proxy and the
  embedding of the predicted token, and is scored on the token after it; a
  recursive step is scored on the next one. Each `concat_order` and
  `recur_feed` is scored; the wrong concat order feeds the embedding where the
  head expects a hidden state and scores far worse.

  The proxy is the same for both taps, so it does not tell `h_tap` values
  apart: that takes the hidden states of the exported target model.

  Args:
    input_dir: Checkpoint directory.
    concat_order: The configured order, which the verdict is compared with.
    h_tap: The tap the drafter reads.
    recur_feed: The configured recursion feed (reported; not part of the
      verdict).
    ring_size: Ring size of the drafter.
    qscale_mode: See `mtp_modeling.mtp_tensor_resolver`.
    text: The text; a built-in passage if `None`.
    max_tokens: Tokens of the text that are used.

  Returns:
    Per variant `{concat_order}/{recur_feed}` the scores at draft depth 1 and
    2 (`mrr`, `top1`, `top10`, `mean_log_prob`), the `qscale_probe`, the
    `verdict` (`eh`, `he` or `inconclusive`) and the `exit_code`.

  Raises:
    ValueError: If the text has fewer than four tokens.
  """
  cfg = extension_lib.load_nemochonk_config(input_dir)
  mtp_config = mtp_modeling.load_mtp_config(
      input_dir,
      config=cfg,
      expert_storage=config_lib.EXPERT_STORAGE_LUT_RECORDS,
  )
  tokens = load_tokenizer(input_dir).encode(
      _PARITY_TEXT if text is None else text, add_special_tokens=False
  )[: int(max_tokens)]
  if len(tokens) < 4:
    raise ValueError(
        f"The parity text has {len(tokens)} tokens; at least 4 are needed."
    )

  resolver = mtp_modeling.mtp_tensor_resolver(mtp_config, qscale_mode)
  with weights_loader_lib.HFCheckpointWeightsLoader(
      input_dir, tensor_resolver=resolver
  ) as loader:
    try_load = mtp_exportable.raw_reader(loader)
    drafter = mtp_modeling.NemoChonkMtpDrafter(
        mtp_config,
        mtp_modeling.MtpOptions(
            h_tap=h_tap, ring_size=ring_size, emit_logits=True
        ),
    ).eval()
    with torch.no_grad():
      for name, param in drafter.named_parameters():
        param.copy_(loader(name).to(param.dtype))
    drafter.ops = _CheckpointExpertOps(try_load)
    head = drafter.lm_head.weight.detach()
    ids = torch.tensor(tokens, dtype=torch.long)
    embeddings = try_load(mtp_exportable.EMBEDDING_KEY)[ids].to(torch.float32)
    norm_w = try_load("norm.weight").to(torch.float32)
    # The proxy of the hidden state that predicts a token: its LM head row,
    # with the RMS of a final-normed hidden state.
    rows = head[ids]
    post = (
        rows
        * torch.rsqrt(rows.pow(2).mean(-1, keepdim=True))
        * (norm_w.pow(2).mean().sqrt())
    )
    proxies = torch.cat([post / norm_w, post], dim=-1).numpy()
    embeddings = embeddings.numpy()
    weight_key, scale_key = mtp_modeling.qscale_probe_keys()
    scales = try_load(scale_key)
    probe = (
        None
        if scales is None
        else mtp_modeling.probe_qscale(try_load(weight_key), scales)
    )

    variants = {}
    for order in mtp_modeling.CONCAT_ORDERS:
      for feed in mtp_modeling.RECUR_FEEDS:
        drafter.options = dataclasses.replace(
            drafter.options, concat_order=order, recur_feed=feed
        )
        sim = mtp_modeling.StatefulDrafterSim(
            mtp_modeling.eager_run_fn(drafter),
            dim=mtp_config.dim,
            ring_shape=mtp_modeling.kv_ring_shape(
                mtp_config, drafter.options.ring_size
            ),
            prime_rows=None,
        )
        depth1, depth2 = [], []
        # Position `j` predicts token `j + 1`; the drafter sees that token and
        # drafts token `j + 2`, then token `j + 3` from its own output.
        for j in range(len(tokens) - 3):
          _, outputs = sim.run([j], embeddings[j + 1], proxies[j + 1])
          depth1.append(_token_scores(outputs["logits"][0, 0], tokens[j + 2]))
          _, outputs = sim.run(
              [j + 1], embeddings[j + 2], outputs["projected"][0, 0]
          )
          depth2.append(_token_scores(outputs["logits"][0, 0], tokens[j + 3]))
        variants[f"{order}/{feed}"] = {
            "depth1": _summarize(depth1),
            "depth2": _summarize(depth2),
        }

  def depth1_log_prob(order: str) -> float:
    return variants[f"{order}/{recur_feed}"]["depth1"]["mean_log_prob"]

  gap = depth1_log_prob(mtp_modeling.CONCAT_ORDER_EH) - depth1_log_prob(
      mtp_modeling.CONCAT_ORDER_HE
  )
  if gap > PARITY_MARGIN:
    verdict = mtp_modeling.CONCAT_ORDER_EH
  elif gap < -PARITY_MARGIN:
    verdict = mtp_modeling.CONCAT_ORDER_HE
  else:
    verdict = "inconclusive"
  if verdict == concat_order:
    exit_code = PARITY_EXIT_SUPPORTED
  elif verdict == "inconclusive":
    exit_code = PARITY_EXIT_INCONCLUSIVE
  else:
    exit_code = PARITY_EXIT_OTHER_ORDER
  return {
      "input_dir": input_dir,
      "tokens": len(tokens),
      "configured": {
          "concat_order": concat_order,
          "h_tap": h_tap,
          "recur_feed": recur_feed,
      },
      "variants": variants,
      "eh_minus_he_mean_log_prob": gap,
      "margin": PARITY_MARGIN,
      "verdict": verdict,
      "qscale_probe": probe,
      "note": (
          "The proxy hidden states do not tell h_tap values apart; compare"
          " them on the exported target model."
      ),
      "exit_code": exit_code,
  }


# ------------------------------------------------------------------------------
# Driver.
# ------------------------------------------------------------------------------


def run_mtp_export(
    *,
    input_dir: str,
    litertlm: str | None = None,
    output_litertlm: str | None = None,
    output_tflite: str | None = None,
    work_dir: str | None = None,
    concat_order: str = mtp_modeling.CONCAT_ORDER_EH,
    h_tap: str = mtp_modeling.H_TAP_POST_NORM,
    recur_feed: str = mtp_modeling.RECUR_FEED_NORMED,
    ring_size: int | None = None,
    prime_rows: int | None = None,
    resident_mtp_experts: bool = False,
    dense_quant: str = DENSE_QUANT_AUTO,
    embedder: str = EMBEDDER_AUTO,
    emit_logits: bool = False,
    moe_implementation: str = patch.MOE_IMPLEMENTATION_CUSTOM_OP,
    qscale_mode: str = mtp_modeling.QSCALE_IGNORE,
    octav_iters: int = patch.DEFAULT_OCTAV_ITERS,
    dry_run: bool = False,
    keep_work_dir: bool = False,
    record_source: export_main.RecordSource | None = None,
) -> dict[str, Any]:
  """Exports the MTP drafter of a checkpoint; returns the report.

  Args:
    input_dir: Checkpoint directory.
    litertlm: Bundle of the target model, exported with `export_mtp`.
    output_litertlm: Bundle to write: `litertlm` plus the drafter (and an
      embedder). Needs `litertlm`; may be the same file.
    output_tflite: Also keep the converted drafter here, with its weights in the
      file and no expert bank attached.
    work_dir: Scratch directory.
    concat_order: `eh` or `he`.
    h_tap: `post_norm` or `pre_norm`.
    recur_feed: `normed` or `raw`.
    ring_size: Positions of the key/value ring; defaults to the largest ring for
      which dense attention is exact.
    prime_rows: Rows of `mtp_prime`; defaults to the widest verify signature of
      the bundle, or 4.
    resident_mtp_experts: Whether the bank is an ordinary external buffer
      instead of a streamed one.
    dense_quant: `none`, `octav`, or `auto` to follow the bundle's main model.
    embedder: `auto`, `build` or `skip`.
    emit_logits: Whether the drafter returns the logits of every row.
    moe_implementation: `custom_op` or `decomposed`.
    qscale_mode: See `mtp_modeling.mtp_tensor_resolver`.
    octav_iters: OCTAV refinement steps of the INT4 quantizer.
    dry_run: Only resolve the plan; no tensor data is read.
    keep_work_dir: Whether to keep the scratch directory.
    record_source: Overrides where expert records are read from.

  Returns:
    The report, also written as `mtp_export_report.json` next to the output
    unless `dry_run`.

  Raises:
    ValueError: If the options are inconsistent, the bundle does not serve a
      drafter, or the exported drafter breaks its contract.
  """
  if output_litertlm and not litertlm:
    raise ValueError("output_litertlm needs litertlm, the bundle to add to.")
  if not dry_run and not output_litertlm and not output_tflite:
    raise ValueError("Nothing to write: give output_litertlm or output_tflite.")
  if embedder not in EMBEDDER_POLICIES:
    raise ValueError(
        f"embedder must be one of {EMBEDDER_POLICIES}, got {embedder!r}."
    )
  if embedder == EMBEDDER_BUILD and not output_litertlm:
    raise ValueError("embedder='build' needs output_litertlm.")
  if dense_quant not in (
      DENSE_QUANT_AUTO,
      patch.DENSE_QUANT_NONE,
      patch.DENSE_QUANT_OCTAV,
  ):
    raise ValueError(f"Unknown dense_quant: {dense_quant!r}")
  if moe_implementation not in (
      patch.MOE_IMPLEMENTATION_CUSTOM_OP,
      patch.MOE_IMPLEMENTATION_DECOMPOSED,
  ):
    raise ValueError(f"Unknown moe_implementation: {moe_implementation!r}")
  custom_op = moe_implementation == patch.MOE_IMPLEMENTATION_CUSTOM_OP
  cfg = extension_lib.load_nemochonk_config(input_dir)
  mtp_config = mtp_modeling.load_mtp_config(
      input_dir,
      config=cfg,
      expert_storage=(
          config_lib.EXPERT_STORAGE_LUT_RECORDS
          if custom_op
          else config_lib.EXPERT_STORAGE_FP32
      ),
  )
  mtp_modeling.mtp_tensor_resolver(mtp_config, qscale_mode)  # Validates.
  output_dir = os.path.dirname(
      os.path.abspath(output_litertlm or output_tflite or litertlm or input_dir)
  )
  if work_dir is None:
    work_dir = os.path.join(output_dir, "mtp_work")

  # The bundle's main model decides the defaults that must agree with it.
  main_info = None
  sections: list[BundleSection] = []
  toml_path = None
  if litertlm:
    if dry_run:
      main_info = inspect_main_model(
          verify.read_prefill_decode_model(litertlm), cfg
      )
      section_types = {
          (s.data_type, s.model_type.removeprefix(_WIRE_PREFIX))
          for s in verify.read_sections(litertlm)
      }
    else:
      unpack_dir = os.path.join(work_dir, "bundle")
      if os.path.exists(unpack_dir):
        shutil.rmtree(unpack_dir)
      os.makedirs(work_dir, exist_ok=True)
      toml_path = litertlm_builder.unpack(litertlm, unpack_dir)
      sections = read_bundle_sections(toml_path)
      main_model = _find_section(sections, _SECTION_MODEL, _MAIN_MODEL_TYPE)
      if main_model is None:
        raise ValueError(f"{litertlm} has no prefill/decode model section.")
      main_info = inspect_main_model(main_model.path, cfg)
      section_types = {(s.section_type, s.model_type) for s in sections}
    has_embedder = (_SECTION_MODEL, EMBEDDER_MODEL_TYPE) in section_types
  else:
    has_embedder = False
  if prime_rows is None:
    prime_rows = (
        max(main_info["verify_widths"])
        if main_info
        else mtp_modeling.DEFAULT_PRIME_ROWS
    )
  if dense_quant == DENSE_QUANT_AUTO:
    dense_quant = (
        main_info["dense_quant"] if main_info else patch.DENSE_QUANT_NONE
    )
  options = mtp_modeling.MtpOptions(
      concat_order=concat_order,
      h_tap=h_tap,
      recur_feed=recur_feed,
      ring_size=ring_size,
      prime_rows=prime_rows,
      emit_logits=emit_logits,
  ).resolve(mtp_config)
  add_embedder = bool(output_litertlm) and (
      embedder == EMBEDDER_BUILD
      or (embedder == EMBEDDER_AUTO and not has_embedder)
  )
  inventory = mtp_modeling.mtp_key_inventory(mtp_config.moe_num_experts)
  warnings = []
  if options.ring_size > export_main.RUNTIME_MAX_DSA_TOPK:
    warnings.append(
        f"ring_size ({options.ring_size}) exceeds"
        f" {export_main.RUNTIME_MAX_DSA_TOPK}, the most keys the targeted"
        " runtime's attention kernels take."
    )
  if main_info and dense_quant != main_info["dense_quant"]:
    warnings.append(
        f"dense_quant='{dense_quant}' differs from the main model's"
        f" ('{main_info['dense_quant']}'): the LM head cannot be shared."
    )
  if output_litertlm and not add_embedder and not has_embedder:
    warnings.append(
        "The bundle has no embedder model: the runtime cannot look up the"
        " embeddings the drafter takes."
    )
  if custom_op:
    mtp_bank = bank_plan(
        mtp_config,
        streamed=not resident_mtp_experts,
        prime_rows=options.prime_rows,
    )
  else:
    mtp_bank = None
  # The plan: the LM head is the main model's if both store it alike.
  planned_groups = {patch.WEIGHT_GROUP}
  if output_litertlm and main_info and dense_quant == main_info["dense_quant"]:
    planned_groups.add(MAIN_WEIGHT_GROUP)
  report: dict[str, Any] = {
      "input_dir": input_dir,
      "options": dataclasses.asdict(options),
      "moe_implementation": moe_implementation,
      "dense_quant": dense_quant,
      "qscale_mode": qscale_mode,
      "resident_mtp_experts": bool(resident_mtp_experts),
      "depth": mtp_modeling.mtp_depth(cfg),
      "checkpoint_tensors": {
          "dense": len(inventory.dense),
          "experts": len(inventory.experts),
          "ignored": len(inventory.ignored),
      },
      "mtp_bank": mtp_bank,
      # Known once the drafter is converted and its weights are shared.
      "drafter_dense_bytes": None,
      "external_buffer_groups": sorted(planned_groups),
      "main_model": main_info,
      "embedder": {
          "policy": embedder,
          "in_bundle": has_embedder,
          "added": add_embedder,
      },
      "warnings": warnings,
  }
  if dry_run:
    return report

  try:
    # A. Convert.
    converted = os.path.join(work_dir, "mtp_drafter.tflite")
    mtp_exportable.convert_mtp_drafter(
        input_dir,
        mtp_config,
        options,
        converted,
        work_dir=os.path.join(work_dir, "convert"),
        moe_implementation=moe_implementation,
        dense_quant=dense_quant,
        octav_iters=octav_iters,
        qscale_mode=qscale_mode,
    )
    with open(converted, "rb") as f:
      problems = mtp_exportable.check_stateful_mtp_drafter_contract(f.read())
    if problems:
      raise ValueError(
          "The drafter breaks the runtime's contract:\n" + "\n".join(problems)
      )
    report["drafter"] = {
        "signatures": mtp_exportable.drafter_signature_shapes(converted),
        "converted_bytes": os.path.getsize(converted),
    }
    if output_tflite:
      os.makedirs(
          os.path.dirname(os.path.abspath(output_tflite)), exist_ok=True
      )
      shutil.copyfile(converted, output_tflite)
      report["tflite_path"] = output_tflite
    if output_litertlm:
      report.update(
          _add_to_bundle(
              converted,
              input_dir,
              cfg,
              mtp_config,
              sections,
              toml_path,
              output_litertlm,
              work_dir,
              bank=report["mtp_bank"],
              add_embedder=add_embedder,
              record_source=record_source,
          )
      )
    else:
      report["external_buffer_groups"] = mtp_exportable.external_buffer_groups(
          converted
      )
    with open(os.path.join(output_dir, REPORT_NAME), "w") as f:
      json.dump(report, f, indent=2)
  finally:
    if not keep_work_dir:
      shutil.rmtree(work_dir, ignore_errors=True)
  return report


def _add_to_bundle(
    converted: str,
    input_dir: str,
    cfg: config_lib.NemoChonkConfig,
    mtp_config: config_lib.NemoChonkConfig,
    sections: Sequence[BundleSection],
    toml_path: str,
    output_litertlm: str,
    work_dir: str,
    *,
    bank: dict[str, Any] | None,
    add_embedder: bool,
    record_source: export_main.RecordSource | None,
) -> dict[str, Any]:
  """Steps B to E; returns the report fields of the bundle.

  Args:
    converted: The converted drafter `.tflite`, with its weights in the file.
    input_dir: Checkpoint directory.
    cfg: The config of the checkpoint.
    mtp_config: The one-block config of the drafter.
    sections: The sections of the unpacked bundle.
    toml_path: The `model.toml` of the unpacked bundle, rewritten in place.
    output_litertlm: Bundle to write.
    work_dir: Scratch directory.
    bank: The planned `mtp_bank` of the report, or `None` for a drafter without
      a bank.
    add_embedder: Whether to convert an embedder and add it to the bundle.
    record_source: Where expert records are read from. `None` reads them from
      the checkpoint in `input_dir`.

  Returns:
    The report fields of the bundle.
  """
  report: dict[str, Any] = {}
  bundle_dir = os.path.dirname(toml_path)
  # B. The drafter's weights file, without what the main model stores.
  model_path, weights_path = externalize_model(
      converted, os.path.join(work_dir, "externalized")
  )
  main_model = _find_section(sections, _SECTION_MODEL, _MAIN_MODEL_TYPE)
  main_weights = _find_section(sections, _SECTION_WEIGHTS, _MAIN_MODEL_TYPE)
  if main_weights is None:
    report.update(
        redirected_buffers=0,
        shared_bytes=0,
        lm_head_shared=False,
        lm_head_shared_bytes=0,
    )
  else:
    shared_dir = os.path.join(work_dir, "shared")
    report.update(
        share_weights_with_main(
            model_path,
            weights_path,
            main_model.path,
            main_weights.path,
            shared_dir,
            cfg,
        )
    )
    model_path = os.path.join(shared_dir, "model.tflite")
    weights_path = os.path.join(shared_dir, patch.WEIGHT_GROUP)
  # The dense weights the drafter stores itself: what is left of its weights
  # after sharing, before the bank.
  report["drafter_dense_bytes"] = mtp_exportable.external_buffer_bytes(
      model_path, patch.WEIGHT_GROUP
  )
  # C. The bank follows the dense weights, so that sharing does not move it.
  if bank is not None:
    streamed = bank["mode"] == BANK_STREAMED
    source = record_source
    opened = None
    if source is None:
      opened = source = export_main.SafetensorsRecordSource(
          input_dir, mtp_config, layer_prefix=mtp_modeling.MTP_LAYER_PREFIX
      )
    try:
      layers = attach_drafter_bank(
          model_path, weights_path, mtp_config, source, streamed=streamed
      )
      problems = mtp_exportable.check_drafter_bank(
          model_path,
          weights_path,
          mtp_config,
          streamed=streamed,
          record_source=source,
      )
    finally:
      if opened is not None:
        opened.close()
    # The bank as it is in the graph must be the planned one.
    found = mtp_exportable.drafter_bank_buffer(model_path) or {}
    for name in ("group", "packing", "bytes"):
      if found.get(name) != bank[name]:
        problems.append(
            f"the bank's {name} is {found.get(name)!r}, planned {bank[name]!r}."
        )
    if problems:
      raise ValueError(
          "The drafter's expert bank failed verification:\n"
          + "\n".join(problems)
      )
    report["mtp_bank"] = {**bank, "offset": found["offset"], "layers": layers}
  problems = mtp_exportable.check_stateful_mtp_drafter_contract(model_path)
  if problems:
    raise ValueError(
        "The bundled drafter breaks the runtime's contract:\n"
        + "\n".join(problems)
    )
  report["external_buffer_groups"] = mtp_exportable.external_buffer_groups(
      model_path
  )
  new_sections = []

  def add(section_type: str, model_type: str, source: str, name: str) -> None:
    path = os.path.join(bundle_dir, name)
    shutil.move(source, path)
    new_sections.append(BundleSection(section_type, model_type, path))

  add(_SECTION_MODEL, DRAFTER_MODEL_TYPE, model_path, "mtp_drafter.tflite")
  if os.path.getsize(weights_path):
    add(
        _SECTION_WEIGHTS,
        DRAFTER_MODEL_TYPE,
        weights_path,
        "mtp_drafter.weight",
    )
  # D. The embedder.
  if add_embedder:
    embedder = mtp_exportable.convert_embedder(
        input_dir,
        cfg,
        os.path.join(work_dir, "embedder.tflite"),
        work_dir=os.path.join(work_dir, "convert_embedder"),
    )
    embedder_model, embedder_weights = externalize_model(
        embedder, os.path.join(work_dir, "embedder_externalized")
    )
    add(_SECTION_MODEL, EMBEDDER_MODEL_TYPE, embedder_model, "embedder.tflite")
    if os.path.getsize(embedder_weights):
      add(
          _SECTION_WEIGHTS,
          EMBEDDER_MODEL_TYPE,
          embedder_weights,
          "embedder.weight",
      )
  # E. The bundle; the sections are written as they are.
  replace_model_sections(toml_path, new_sections)
  os.makedirs(os.path.dirname(os.path.abspath(output_litertlm)), exist_ok=True)
  packed = os.path.join(work_dir, "packed.litertlm")
  litertlm_builder.pack(toml_path, packed, weights_in_model_graph=True)
  shutil.move(packed, output_litertlm)
  report["litertlm_path"] = output_litertlm
  report["litertlm_bytes"] = os.path.getsize(output_litertlm)
  report["sections"] = [
      dataclasses.asdict(section)
      for section in verify.read_sections(output_litertlm)
  ]
  return report


def main(argv: Sequence[str]) -> None:
  if len(argv) > 1:
    raise app.UsageError(f"Unexpected positional arguments: {argv[1:]}")
  if not _INPUT_DIR.value:
    raise app.UsageError("--input_dir is required.")
  if _CHECK_MTP_PARITY.value:
    text = None
    if _PARITY_TEXT_FILE.value:
      with open(_PARITY_TEXT_FILE.value, "r", encoding="utf-8") as f:
        text = f.read()
    report = check_mtp_parity(
        _INPUT_DIR.value,
        concat_order=_CONCAT_ORDER.value,
        h_tap=_H_TAP.value,
        recur_feed=_RECUR_FEED.value,
        ring_size=_RING_SIZE.value,
        qscale_mode=_QSCALE_MODE.value,
        text=text,
    )
    print(json.dumps(report, indent=2))
    sys.exit(report["exit_code"])
  if _OUTPUT_LITERTLM.value and not _LITERTLM.value:
    raise app.UsageError("--output_litertlm needs --litertlm.")
  if (
      not _DRY_RUN.value
      and not _OUTPUT_LITERTLM.value
      and not _OUTPUT_TFLITE.value
  ):
    raise app.UsageError(
        "--output_litertlm or --output_tflite is required unless --dry_run."
    )
  report = run_mtp_export(
      input_dir=_INPUT_DIR.value,
      litertlm=_LITERTLM.value,
      output_litertlm=_OUTPUT_LITERTLM.value,
      output_tflite=_OUTPUT_TFLITE.value,
      work_dir=_WORK_DIR.value,
      concat_order=_CONCAT_ORDER.value,
      h_tap=_H_TAP.value,
      recur_feed=_RECUR_FEED.value,
      ring_size=_RING_SIZE.value,
      prime_rows=_PRIME_ROWS.value,
      resident_mtp_experts=_RESIDENT_MTP_EXPERTS.value,
      dense_quant=_DENSE_QUANT.value,
      embedder=_EMBEDDER.value,
      emit_logits=_EMIT_LOGITS.value,
      moe_implementation=_MOE_IMPLEMENTATION.value,
      qscale_mode=_QSCALE_MODE.value,
      dry_run=_DRY_RUN.value,
      keep_work_dir=_KEEP_WORK_DIR.value,
  )
  print(json.dumps(report, indent=2))


def parse_flags(argv: Sequence[str]) -> list[str]:
  """Parses this binary's flags, then absl's own; returns the other args."""
  if any(arg in ("-h", "--help", "--helpshort", "--helpfull") for arg in argv):
    print(__doc__)
    print(FLAGS.get_help())
    sys.exit(1)
  remaining = flags.FLAGS(FLAGS(list(argv), known_only=True))
  theirs = flags.FLAGS.flags_by_module_dict().get(export_main.__name__, [])
  misplaced = sorted(flag.name for flag in theirs if flag.present)
  if misplaced:
    raise app.UsageError(
        f"Flags of export_nemochonk_main, not of this binary: {misplaced}"
    )
  return remaining


if __name__ == "__main__":
  app.run(main, flags_parser=parse_flags)
