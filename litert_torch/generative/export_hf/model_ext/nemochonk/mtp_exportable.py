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
"""Export-facing pieces of NemoChonk MTP speculative decoding.

The target side (the main prefill/decode model). An MTP drafter drafts tokens
the target model then verifies in one pass, which takes three additions to the
exported graph:

* `mtp_hidden`, a `[1, T, 2 * D]` output of every signature: per row, the
  readout of the residual streams before the final norm, then the final-normed
  hidden state the LM head reads. A drafter picks the half it was trained on.
* `verify_{W}` signatures: decode with `W` rows and logits for every row.
* `kv_cache_vstep{t}_{c|r}_{j}` outputs of the verify signatures: the conv and
  recurrence states of GDP3 block `j` after rows `0..t`, for `t` in
  `[0, W - 2]`. When the runtime keeps only the first `t + 1` rows of a pass it
  restores those states. The DSA states are indexed by position and need no
  rollback: rows past the kept ones are rewritten before they become visible.

`NemoChonkMtpExtension` selects exportables that emit them. It is passed to the
export explicitly; the registered extension stays `NemoChonkExtension`.
`check_main_mtp_contract` checks an exported graph against this contract.

The runtime rolls a verify pass back by rows only if it can tell how to roll
back every state: by its per-row outputs, or as a cache indexed by position,
which the index key caches are only by the executor metadata of the bundle.
Otherwise it copies states before every pass and replays the kept rows.
`check_rollback_by_rows` checks a graph and the metadata packed with it.
"""

from collections.abc import Mapping, Sequence
import dataclasses
from typing import Any

from litert_torch.generative.export_hf.core import exportable_module
from litert_torch.generative.export_hf.model_ext.nemochonk import config as config_lib
from litert_torch.generative.export_hf.model_ext.nemochonk import extension as extension_lib
from litert_torch.generative.export_hf.model_ext.nemochonk import mtp_modeling
from litert_torch.generative.export_hf.model_ext.nemochonk import patch
from litert_torch.generative.export_hf.model_ext.nemochonk import verify_nemochonk_export as verify
import torch

from litert_lm_builder.runtime.proto import executor_metadata_pb2
from tensorflow.lite.python import schema_py_generated as schema  # pylint: disable=g-direct-tensorflow-import

# Export options of the target side (`extra_kwargs` of the export config).
EXPORT_MTP = "export_mtp"
VERIFY_WIDTHS = "verify_widths"
ATTENTION_MASK_INPUT = "attention_mask_input"
ALIAS_PADDING_ROUTES = "alias_padding_routes"
DSA_TOPK = "dsa_topk"

ATTENTION_MASK_AUTO = "auto"
ATTENTION_MASK_KEEP = "keep"
ATTENTION_MASK_OMIT = "omit"
ATTENTION_MASK_INPUTS = (
    ATTENTION_MASK_AUTO,
    ATTENTION_MASK_KEEP,
    ATTENTION_MASK_OMIT,
)
# `auto` drops the `mask` input once the largest one would exceed this size.
ATTENTION_MASK_AUTO_LIMIT_BYTES = 64 << 20

MIN_VERIFY_WIDTH = 2
MAX_VERIFY_WIDTH = 8
DEFAULT_VERIFY_WIDTHS = (4,)

MTP_HIDDEN = "mtp_hidden"
VERIFY_PREFIX = "verify_"
VSTEP_PREFIX = "kv_cache_vstep"
_STATE_PREFIX = "kv_cache_"
_MASK_INPUT = "mask"
# Inputs whose shape depends on the rows of a signature, and the row axis.
_ROW_AXES = {"tokens": 1, "input_pos": 0, _MASK_INPUT: 2}

_FLOAT32 = schema.TensorType.FLOAT32


# ------------------------------------------------------------------------------
# Options.
# ------------------------------------------------------------------------------


def resolve_verify_widths(
    verify_widths: Sequence[Any] | None,
    config: config_lib.NemoChonkConfig,
) -> list[int]:
  """Validates the widths of the verify signatures.

  A verify pass of `W` rows checks `W - 1` drafted tokens, and the MTP head
  drafts at most `depth` tokens per position.

  Args:
    verify_widths: The widths, or `None` for the default.
    config: The config of the checkpoint; it must have an MTP head.

  Returns:
    The widths, ascending and without duplicates.

  Raises:
    ValueError: If a width is out of range.
  """
  depth = mtp_modeling.mtp_depth(config)
  if verify_widths is None:
    verify_widths = [w for w in DEFAULT_VERIFY_WIDTHS if w <= depth + 1] or [
        min(depth + 1, MAX_VERIFY_WIDTH)
    ]
  if isinstance(verify_widths, (str, bytes, int)):
    raise ValueError(
        f"verify_widths must be a sequence of integers, got {verify_widths!r}."
    )
  widths = sorted({int(width) for width in verify_widths})
  if not widths:
    raise ValueError("verify_widths must not be empty.")
  for width in widths:
    if not MIN_VERIFY_WIDTH <= width <= MAX_VERIFY_WIDTH:
      raise ValueError(
          f"Verify widths must be in [{MIN_VERIFY_WIDTH}, {MAX_VERIFY_WIDTH}],"
          f" got {width}."
      )
    if width > depth + 1:
      raise ValueError(
          f"A verify width of {width} checks {width - 1} drafts, but the MTP"
          f" head drafts at most {depth} (params.mtp.depth): the width may be"
          f" at most {depth + 1}."
      )
  return widths


def attention_mask_bytes(max_rows: int, cache_length: int) -> int:
  """Bytes of the `mask` input `[1, 1, rows, cache_length]` (float32)."""
  return 4 * int(max_rows) * int(cache_length)


def keeps_attention_mask(
    attention_mask_input: str | None, max_rows: int, cache_length: int
) -> bool:
  """Whether the signatures keep their `mask` input.

  The model has no use for the mask: its attention is causal by construction.
  The input still costs `rows * cache_length` floats per signature, which the
  runtime fills on every call.

  Args:
    attention_mask_input: `keep`, `omit`, or `auto`, which omits the input only
      once the largest mask would exceed `ATTENTION_MASK_AUTO_LIMIT_BYTES`.
      `None` is `keep`.
    max_rows: Rows of the widest signature.
    cache_length: Number of positions the DSA caches hold.

  Returns:
    Whether to keep the input.

  Raises:
    ValueError: If the policy is unknown.
  """
  if attention_mask_input is None:
    return True
  if attention_mask_input not in ATTENTION_MASK_INPUTS:
    raise ValueError(
        f"attention_mask_input must be one of {ATTENTION_MASK_INPUTS}, got"
        f" {attention_mask_input!r}."
    )
  if attention_mask_input == ATTENTION_MASK_AUTO:
    return (
        attention_mask_bytes(max_rows, cache_length)
        <= ATTENTION_MASK_AUTO_LIMIT_BYTES
    )
  return attention_mask_input == ATTENTION_MASK_KEEP


def apply_dsa_topk(
    config: config_lib.NemoChonkConfig, dsa_topk: int | None
) -> config_lib.NemoChonkConfig:
  """Caps the keys the sparse attention selects, in place.

  Args:
    config: The config of the checkpoint.
    dsa_topk: The cap, in `[1, checkpoint topk]`, or `None` to keep the
      checkpoint's value.

  Returns:
    `config`.

  Raises:
    ValueError: If the cap is out of range or the checkpoint has no sparse
      attention.
  """
  if dsa_topk is None:
    return config
  if "topk" not in config.dsa:
    raise ValueError("dsa_topk needs a checkpoint with sparse attention.")
  limit = config.dsa_topk
  if (
      isinstance(dsa_topk, bool)
      or not isinstance(dsa_topk, int)
      or not 1 <= dsa_topk <= limit
  ):
    raise ValueError(
        f"dsa_topk must be in [1, {limit}] (the checkpoint's dsa.topk), got"
        f" {dsa_topk!r}."
    )
  config.dsa = {**config.dsa, "topk": int(dsa_topk)}
  return config


@dataclasses.dataclass(frozen=True)
class TargetOptions:
  """How the target side of an export is set up.

  Attributes:
    export_mtp: Whether the graph serves an MTP drafter: `mtp_hidden` on every
      signature, and verify signatures with per-row states.
    verify_widths: Rows of the verify signatures.
    attention_mask_input: `auto`, `keep` or `omit`; `None` is `keep`.
    alias_padding_routes: Whether padding rows take the routed experts of row 0
      with zero weights.
  """

  export_mtp: bool = False
  verify_widths: tuple[int, ...] = ()
  attention_mask_input: str | None = None
  alias_padding_routes: bool = False

  @classmethod
  def from_extra_kwargs(
      cls, extra_kwargs: Mapping[str, Any] | None
  ) -> "TargetOptions":
    """Reads the options from the `extra_kwargs` of an export config."""
    extra = dict(extra_kwargs or {})
    export_mtp = bool(extra.get(EXPORT_MTP))
    widths = extra.get(VERIFY_WIDTHS)
    if widths is None:
      widths = DEFAULT_VERIFY_WIDTHS if export_mtp else ()
    if isinstance(widths, (str, bytes, int)):
      raise ValueError(
          f"verify_widths must be a sequence of integers, got {widths!r}."
      )
    widths = tuple(sorted({int(width) for width in widths}))
    if widths and not export_mtp:
      raise ValueError("verify_widths needs export_mtp.")
    alias = extra.get(ALIAS_PADDING_ROUTES)
    return cls(
        export_mtp=export_mtp,
        verify_widths=widths,
        attention_mask_input=extra.get(ATTENTION_MASK_INPUT),
        alias_padding_routes=export_mtp if alias is None else bool(alias),
    )

  def max_rows(self, prefill_lengths: Sequence[int]) -> int:
    """Rows of the widest signature."""
    return max([1, *(int(n) for n in prefill_lengths), *self.verify_widths])

  def keeps_attention_mask(
      self, prefill_lengths: Sequence[int], cache_length: int
  ) -> bool:
    return keeps_attention_mask(
        self.attention_mask_input, self.max_rows(prefill_lengths), cache_length
    )

  @property
  def is_default(self) -> bool:
    """Whether the options leave the exported graph as it is without them."""
    return (
        not self.export_mtp
        and not self.alias_padding_routes
        and self.attention_mask_input in (None, ATTENTION_MASK_KEEP)
    )


def vstep_name(step: int, kind: str, index: int) -> str:
  """Name of the state `kv_cache_{kind}_{index}` after rows `0..step`."""
  return f"{VSTEP_PREFIX}{step}_{kind}_{index}"


def vstep_output_names(
    config: config_lib.NemoChonkConfig, width: int
) -> list[str]:
  """The per-row state outputs of a verify signature of `width` rows."""
  names = []
  for block in config.blocks:
    if not block.is_gdp:
      continue
    for kind in ("c", "r"):
      for step in range(width - 1):
        names.append(vstep_name(step, kind, block.index))
  return names


# ------------------------------------------------------------------------------
# Exportables of the prefill/decode model.
# ------------------------------------------------------------------------------


class _MtpTargetMixin:
  """Shared by the prefill and the decode/verify exportables."""

  export_config: Any
  model: Any

  def target_options(self) -> TargetOptions:
    return TargetOptions.from_extra_kwargs(self.export_config.extra_kwargs)

  def _keeps_attention_mask(self) -> bool:
    return self.target_options().keeps_attention_mask(
        self.export_config.prefill_lengths, self.export_config.cache_length
    )

  def _run_model(
      self,
      tokens: torch.Tensor,
      input_pos: torch.Tensor,
      kv_cache: Any,
      mask: torch.Tensor | None,
      local_mask: torch.Tensor | None,
      kwargs: dict[str, Any],
      **model_kwargs: Any,
  ) -> tuple[Any, torch.Tensor | None]:
    """Runs the model; returns `(output, mtp_hidden or None)`."""
    options = self.target_options()
    kwargs.update(self.composite_flags())
    inputs = self.adapt_inputs(
        tokens,
        None,
        input_pos,
        kv_cache,
        mask,
        local_mask=local_mask,
        use_bool_mask=self.export_config.extra_kwargs.get(
            "use_bool_mask", False
        ),
        **kwargs,
    )
    inputs |= self.attention_kwargs()
    inputs.update(model_kwargs)
    hidden = [] if options.export_mtp else None
    output = self.model(
        **inputs,
        mtp_hidden_out=hidden,
        alias_padding_routes=options.alias_padding_routes,
    )
    return output, hidden[0] if hidden else None


class NemoChonkMtpPrefill(
    _MtpTargetMixin,
    exportable_module.LiteRTExportableModuleForDecoderOnlyLMPrefill,
):
  """Prefill with the `mtp_hidden` of every row."""

  def forward(
      self,
      tokens,
      input_pos,
      kv_cache,
      mask=None,
      local_mask=None,
      **kwargs,
  ):
    """Runs a prefill pass and returns its outputs by name."""
    # As the base prefill: the logits of the last row only, and only when the
    # composite path needs a live consumer.
    emit_logits = bool(self.export_config.prefill_logits)
    model_kwargs = {"prefill_logits": emit_logits}
    if emit_logits:
      model_kwargs["logits_to_keep"] = 1
    output, hidden = self._run_model(
        tokens, input_pos, kv_cache, mask, local_mask, kwargs, **model_kwargs
    )
    outputs = {"kv_cache": output.past_key_values}
    if emit_logits:
      outputs["logits"] = output.logits.to(torch.float32)
    if hidden is not None:
      outputs[MTP_HIDDEN] = hidden
    return outputs

  def get_sample_inputs(self, model_config, **kwargs):
    samples = super().get_sample_inputs(model_config, **kwargs)
    if not self._keeps_attention_mask():
      for inputs, _ in samples.values():
        inputs.pop(_MASK_INPUT, None)
    return samples


class NemoChonkMtpGenerate(
    _MtpTargetMixin,
    exportable_module.LiteRTExportableModuleForDecoderOnlyLMGenerate,
):
  """Decode, and verify signatures with the states after each row."""

  def forward(
      self,
      tokens,
      input_pos,
      kv_cache,
      mask=None,
      local_mask=None,
      **kwargs,
  ):
    """Runs a decode or verify pass and returns its outputs by name."""
    options = self.target_options()
    sink = {} if options.export_mtp and tokens.shape[1] > 1 else None
    output, hidden = self._run_model(
        tokens,
        input_pos,
        kv_cache,
        mask,
        local_mask,
        kwargs,
        step_state_sink=sink,
    )
    outputs = {
        "kv_cache": output.past_key_values,
        "logits": output.logits.to(torch.float32),
    }
    if hidden is not None:
      outputs[MTP_HIDDEN] = hidden
    for key, states in (sink or {}).items():
      kind, _, index = key.partition("_")
      for step, state in enumerate(states):
        outputs[vstep_name(step, kind, int(index))] = state
    return outputs

  def get_sample_inputs(self, model_config):
    samples = super().get_sample_inputs(model_config)
    decode_inputs, _ = samples["decode"]
    for width in self.target_options().verify_widths:
      # Decode's inputs with `width` rows: the runtime feeds a verify pass
      # what it feeds decode.
      inputs = dict(decode_inputs)
      for name, axis in _ROW_AXES.items():
        if name in inputs:
          shape = list(inputs[name].shape)
          shape[axis] = width
          inputs[name] = torch.ones(
              shape, dtype=inputs[name].dtype, device=inputs[name].device
          )
      samples[f"{VERIFY_PREFIX}{width}"] = (inputs, {})
    if not self._keeps_attention_mask():
      for inputs, _ in samples.values():
        inputs.pop(_MASK_INPUT, None)
    return samples


class NemoChonkMtpExtension(extension_lib.NemoChonkExtension):
  """`NemoChonkExtension` whose graphs can serve an MTP drafter.

  Not registered: it is passed to the export as `model_extension`, so the
  registered extension of the model type stays `NemoChonkExtension`.
  """

  extra_kwargs_keys = (
      *extension_lib.NemoChonkExtension.extra_kwargs_keys,
      EXPORT_MTP,
      VERIFY_WIDTHS,
      ATTENTION_MASK_INPUT,
      ALIAS_PADDING_ROUTES,
      DSA_TOPK,
  )

  def load_config(
      self,
      model_path: str,
      export_config: Any,
      trust_remote_code: bool = False,
  ) -> config_lib.NemoChonkConfig | None:
    config = super().load_config(model_path, export_config, trust_remote_code)
    if config is None:
      return None
    extra = dict(getattr(export_config, "extra_kwargs", None) or {})
    apply_dsa_topk(config, extra.get(DSA_TOPK))
    options = TargetOptions.from_extra_kwargs(extra)
    if options.export_mtp:
      resolve_verify_widths(options.verify_widths, config)
    return config

  def get_prefill_decode_exportables(
      self, model_config: Any, export_config: Any
  ) -> tuple[Any, Any] | None:
    del model_config
    extra = getattr(export_config, "extra_kwargs", None)
    if TargetOptions.from_extra_kwargs(extra).is_default:
      return None
    return NemoChonkMtpPrefill, NemoChonkMtpGenerate


# ------------------------------------------------------------------------------
# Structural check of the target side.
# ------------------------------------------------------------------------------


def _shape(tensor: Any) -> list[int]:
  return [] if tensor.shape is None else [int(dim) for dim in tensor.shape]


def _signature_tensors(
    model_t: Any, signature_key: str
) -> tuple[dict[str, Any], dict[str, Any]]:
  """`(inputs, outputs)` of a signature, by name."""
  for sig in model_t.signatureDefs or []:
    key = sig.signatureKey
    if isinstance(key, bytes):
      key = key.decode("utf-8")
    if key != signature_key:
      continue
    tensors = model_t.subgraphs[sig.subgraphIndex].tensors

    def named(entries, tensors=tensors):
      result = {}
      for entry in entries or []:
        name = entry.name
        if isinstance(name, bytes):
          name = name.decode("utf-8")
        result[name] = tensors[entry.tensorIndex]
      return result

    return named(sig.inputs), named(sig.outputs)
  raise KeyError(f"No signature '{signature_key}'.")


def signature_rows(signature_key: str) -> int | None:
  """Rows of `decode`, `prefill_{P}` or `verify_{W}`; `None` for other keys."""
  if signature_key == "decode":
    return 1
  for prefix in ("prefill_", VERIFY_PREFIX):
    suffix = signature_key[len(prefix) :]
    if signature_key.startswith(prefix) and suffix.isdigit():
      return int(suffix)
  return None


def verify_signature_widths(model: Any) -> list[int]:
  """Widths of the verify signatures of an exported graph, ascending."""
  model_t = verify.load_model(model)
  return sorted(
      signature_rows(key)
      for key in verify.signature_keys(model_t)
      if key.startswith(VERIFY_PREFIX) and signature_rows(key) is not None
  )


def expected_verify_markers(
    config: config_lib.NemoChonkConfig,
    width: int,
    *,
    moe_implementation: str = patch.MOE_IMPLEMENTATION_CUSTOM_OP,
    emit_odml_lut_moe: bool = False,
) -> list[str]:
  """Marker ops of a verify signature: one GDP3 recurrence per row."""
  names = []
  for op in verify.expected_ops(
      config,
      moe_implementation=moe_implementation,
      emit_odml_lut_moe=emit_odml_lut_moe,
  ):
    names.extend([op.name] * (width if op.name == patch.GDP3_BLOCK else 1))
  return names


def check_main_mtp_contract(
    model: Any,
    config: config_lib.NemoChonkConfig,
    verify_widths: Sequence[int],
    prefill_lengths: Sequence[int],
    *,
    moe_implementation: str = patch.MOE_IMPLEMENTATION_CUSTOM_OP,
    emit_odml_lut_moe: bool = False,
) -> list[str]:
  """Checks the target side of an MTP export.

  The signatures must be exactly `decode`, the prefills and the verifies.
  Every signature has `mtp_hidden [1, rows, 2 * D]`. A verify signature takes
  decode's inputs with `W` rows, returns logits for every row and exactly the
  per-row states of `vstep_output_names`, each shaped like its state, and
  holds the marker ops of the model with one GDP3 recurrence per row. No
  other signature has per-row states.

  Args:
    model: Path, bytes or unpacked `ModelT` of the prefill/decode `.tflite`.
    config: The config of the exported model.
    verify_widths: Rows of the verify signatures.
    prefill_lengths: Rows of the prefill signatures.
    moe_implementation: `custom_op` or `decomposed`.
    emit_odml_lut_moe: Whether routed experts were rewritten to `odml.lut_moe`.

  Returns:
    The problems found; empty if the graph honors the contract.
  """
  model_t = verify.load_model(model)
  problems: list[str] = []
  keys = verify.signature_keys(model_t)
  want_keys = sorted(
      ["decode"]
      + [f"prefill_{int(n)}" for n in prefill_lengths]
      + [f"{VERIFY_PREFIX}{int(w)}" for w in verify_widths]
  )
  if sorted(keys) != want_keys:
    problems.append(f"signatures are {sorted(keys)}, expected {want_keys}.")
  if "decode" not in keys:
    return problems
  state_names = extension_lib.state_tensor_names(config)
  hidden_shape = lambda rows: [1, rows, 2 * config.dim]
  decode_inputs, _ = _signature_tensors(model_t, "decode")

  for key in keys:
    rows = signature_rows(key)
    if rows is None:
      continue
    is_verify = key.startswith(VERIFY_PREFIX)

    def problem(message: str, key: str = key) -> None:
      problems.append(f"[{key}] {message}")

    inputs, outputs = _signature_tensors(model_t, key)
    hidden = outputs.get(MTP_HIDDEN)
    if hidden is None:
      problem(f"no '{MTP_HIDDEN}' output.")
    elif _shape(hidden) != hidden_shape(rows) or hidden.type != _FLOAT32:
      problem(
          f"'{MTP_HIDDEN}' has shape {_shape(hidden)} and type {hidden.type},"
          f" expected FLOAT32 {hidden_shape(rows)}."
      )
    for name in inputs:
      # The runtime takes a state whose name has the token `ring` for a ring
      # buffer and stops drafting where it would wrap.
      if name.startswith(_STATE_PREFIX) and "ring" in name.split("_"):
        problem(f"state '{name}' is named like a ring buffer.")

    found_vstep = sorted(n for n in outputs if n.startswith(VSTEP_PREFIX))
    want_vstep = sorted(vstep_output_names(config, rows)) if is_verify else []
    if found_vstep != want_vstep:
      problem(f"per-row states are {found_vstep}, expected {want_vstep}.")
    for name in want_vstep:
      if name not in outputs:
        continue
      state = _STATE_PREFIX + name[len(VSTEP_PREFIX) :].split("_", 1)[1]
      if state not in inputs:
        problem(f"'{name}' has no state '{state}'.")
      elif (
          _shape(outputs[name]) != _shape(inputs[state])
          or outputs[name].type != inputs[state].type
          or outputs[name].type != _FLOAT32
      ):
        problem(
            f"'{name}' has shape {_shape(outputs[name])} and type"
            f" {outputs[name].type}; its state has shape"
            f" {_shape(inputs[state])} and type {inputs[state].type}."
        )
    if not is_verify:
      continue

    # A verify pass is a decode of `rows` rows.
    logits = outputs.get("logits")
    if logits is None or _shape(logits) != [1, rows, config.vocab_size]:
      problem(
          "'logits' has shape"
          f" {None if logits is None else _shape(logits)}, expected"
          f" {[1, rows, config.vocab_size]}."
      )
    if sorted(inputs) != sorted(decode_inputs):
      problem(
          f"inputs are {sorted(inputs)}, decode's are {sorted(decode_inputs)}."
      )
    for name, tensor in inputs.items():
      if name not in decode_inputs:
        continue
      want_shape = _shape(decode_inputs[name])
      if name in _ROW_AXES:
        want_shape[_ROW_AXES[name]] = rows
      want_type = decode_inputs[name].type
      if _shape(tensor) != want_shape or tensor.type != want_type:
        problem(
            f"input '{name}' has shape {_shape(tensor)} and type"
            f" {tensor.type}, expected {want_shape} and {want_type}."
        )
    for kind, found in (("input", inputs), ("output", outputs)):
      states = sorted(
          name
          for name in found
          if name.startswith(_STATE_PREFIX)
          and not name.startswith(VSTEP_PREFIX)
      )
      if states != sorted(state_names):
        problem(f"state {kind}s are {states}, expected {sorted(state_names)}.")
    got_markers = [m.name for m in verify.marker_ops(model_t, key)]
    want_markers = expected_verify_markers(
        config,
        rows,
        moe_implementation=moe_implementation,
        emit_odml_lut_moe=emit_odml_lut_moe,
    )
    if got_markers != want_markers:
      position = next(
          (
              i
              for i, (got, want) in enumerate(zip(got_markers, want_markers))
              if got != want
          ),
          min(len(got_markers), len(want_markers)),
      )
      problem(
          f"marker ops differ from the model's at {position}:"
          f" {len(got_markers)} markers, expected {len(want_markers)}."
      )
  return problems


# ------------------------------------------------------------------------------
# How the runtime rolls back the states of a verify pass.
# ------------------------------------------------------------------------------

# The state has an output after each row but the last: the runtime restores the
# one after the last kept row.
ROLLBACK_ROLLING = "rolling"
# The state has such outputs for some rows only: the runtime rejects the model.
ROLLBACK_INCOMPLETE = "incomplete"
# A cache indexed by position needs no rollback: a row past the kept ones is
# rewritten before it is read.
ROLLBACK_POSITION_INDEXED = "position_indexed"
# Anything else: the runtime copies the state before the pass and replays the
# kept rows, and then does so for every state of the model.
ROLLBACK_CHECKPOINT = "checkpoint"

ROLLBACK_BY_ROWS = "rows"
ROLLBACK_BY_REPLAY = "checkpoint_replay"
ROLLBACK_REJECTED = "rejected"

_EXECUTOR_METADATA_SECTION = "ExecutorMetadataProto"


def read_executor_metadata(litertlm_path: str) -> Any:
  """The executor metadata packed in a bundle; `None` if it has none."""
  for section in verify.read_sections(litertlm_path):
    if section.data_type != _EXECUTOR_METADATA_SECTION:
      continue
    with open(litertlm_path, "rb") as f:
      f.seek(section.begin)
      return executor_metadata_pb2.ExecutorMetadata.FromString(
          f.read(section.end - section.begin)
      )
  return None


def _position_indexed_states(executor_metadata: Any) -> set[str]:
  """Tensor names the metadata declares global key or value caches."""
  if executor_metadata is None:
    return set()
  state_buffer = executor_metadata_pb2.StateBuffer
  names = set()
  for buffer in executor_metadata.llm_executor_metadata.state_buffers:
    if buffer.type in (
        state_buffer.TYPE_GLOBAL_KEY_CACHE,
        state_buffer.TYPE_GLOBAL_VALUE_CACHE,
    ):
      names.update((
          buffer.prefill_input_name,
          buffer.prefill_output_name,
          buffer.decode_input_name,
          buffer.decode_output_name,
      ))
  names.discard("")
  return names


def rollback_state_classes(
    model: Any, executor_metadata: Any
) -> dict[str, dict[str, str]]:
  """How the runtime rolls back each state of each verify signature.

  Mirrors the runtime's rule, except that a cache counts as indexed by position
  only if the metadata declares it: the names the runtime also takes for such a
  cache are not relied on.

  Args:
    model: Path, bytes or unpacked model of the main prefill/decode graph.
    executor_metadata: The `ExecutorMetadata` packed with the model, or `None`.

  Returns:
    For each `verify_{W}` signature, the `ROLLBACK_*` class of every state, a
    tensor that is both an input and an output of the signature.
  """
  model_t = verify.load_model(model)
  declared = _position_indexed_states(executor_metadata)
  classes = {}
  for key in verify.signature_keys(model_t):
    rows = signature_rows(key)
    if not key.startswith(VERIFY_PREFIX) or rows is None:
      continue
    inputs, outputs = _signature_tensors(model_t, key)
    states = {}
    for name in inputs:
      if name not in outputs or name.startswith(VSTEP_PREFIX):
        continue
      per_row = 0
      if name.startswith(_STATE_PREFIX):
        suffix = name[len(_STATE_PREFIX) :]
        per_row = sum(
            f"{VSTEP_PREFIX}{step}_{suffix}" in outputs
            for step in range(rows - 1)
        )
      if per_row == rows - 1:
        states[name] = ROLLBACK_ROLLING
      elif per_row:
        states[name] = ROLLBACK_INCOMPLETE
      elif name in declared:
        states[name] = ROLLBACK_POSITION_INDEXED
      else:
        states[name] = ROLLBACK_CHECKPOINT
    classes[key] = states
  return classes


def check_rollback_by_rows(model: Any, executor_metadata: Any) -> list[str]:
  """Problems that keep the runtime from rolling a verify pass back by rows.

  Args:
    model: Path, bytes or unpacked model of the main prefill/decode graph.
    executor_metadata: The `ExecutorMetadata` packed with the model, or `None`.

  Returns:
    One problem per state that the runtime would have to checkpoint or that it
    rejects; empty if every verify signature rolls back by rows.
  """
  problems = []
  for key, states in rollback_state_classes(model, executor_metadata).items():
    for name, state_class in states.items():
      if state_class == ROLLBACK_CHECKPOINT:
        problems.append(
            f"[{key}] state '{name}' has no per-row outputs and is not"
            " declared a global key or value cache in the executor metadata:"
            " the runtime would roll back by checkpoint and replay."
        )
      elif state_class == ROLLBACK_INCOMPLETE:
        problems.append(
            f"[{key}] state '{name}' has per-row outputs for only some of the"
            " rows: the runtime would reject the model."
        )
  return problems


def rollback_report(model: Any, executor_metadata: Any) -> dict[str, Any]:
  """The rollback mode of a bundle and its states per class, for the report."""
  report = {"mode": ROLLBACK_BY_ROWS}
  for key, states in rollback_state_classes(model, executor_metadata).items():
    found = list(states.values())
    counts = {
        state_class: found.count(state_class)
        for state_class in (
            ROLLBACK_ROLLING,
            ROLLBACK_POSITION_INDEXED,
            ROLLBACK_CHECKPOINT,
        )
    }
    if ROLLBACK_INCOMPLETE in found:
      counts[ROLLBACK_INCOMPLETE] = found.count(ROLLBACK_INCOMPLETE)
      report["mode"] = ROLLBACK_REJECTED
    elif counts[ROLLBACK_CHECKPOINT] and report["mode"] == ROLLBACK_BY_ROWS:
      report["mode"] = ROLLBACK_BY_REPLAY
    report[key] = counts
  return report
