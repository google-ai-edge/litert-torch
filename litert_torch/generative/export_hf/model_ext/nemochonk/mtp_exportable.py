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

An MTP drafter drafts tokens that the target model then verifies in one pass.

The target side (the main prefill/decode model) takes three additions to the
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

The drafter side is a model of its own, `mtp_drafter`, with the signatures
`mtp_step` (one row) and `mtp_prime` (the rows of a verify pass) over the
drafter's key/value ring (`mtp_modeling.NemoChonkMtpDrafter`).
`convert_mtp_drafter` converts it the way the main model is converted, so that
its LM head is byte-identical to the main model's and can be stored once.
`check_stateful_mtp_drafter_contract` mirrors what the runtime requires of the
graph, and `check_drafter_bank` checks its routed expert bank.
"""

from collections.abc import Iterator, Mapping, Sequence
import contextlib
import dataclasses
import os
import shutil
from typing import Any

from litert_torch.generative.export_hf.core import export_lib
from litert_torch.generative.export_hf.core import exportable_module
from litert_torch.generative.export_hf.core import exportable_module_config
from litert_torch.generative.export_hf.core import weights_loader as weights_loader_lib
from litert_torch.generative.export_hf.core.external_emb import exportable_module as external_emb_module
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
_ROW_AXES = {"tokens": 1, "embeddings": 1, "input_pos": 0, _MASK_INPUT: 2}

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
      tokens: torch.Tensor | None,
      input_pos: torch.Tensor,
      kv_cache: Any,
      mask: torch.Tensor | None,
      local_mask: torch.Tensor | None,
      kwargs: dict[str, Any],
      *,
      embeddings: torch.Tensor | None = None,
      **model_kwargs: Any,
  ) -> tuple[Any, torch.Tensor | None]:
    """Runs the model; returns `(output, mtp_hidden or None)`."""
    options = self.target_options()
    kwargs.update(self.composite_flags())
    inputs = self.adapt_inputs(
        tokens,
        embeddings,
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

  def _prefill_forward(
      self,
      tokens,
      embeddings,
      input_pos,
      kv_cache,
      mask,
      local_mask,
      kwargs,
  ):
    """Runs a prefill pass and returns its outputs by name."""
    # As the base prefill: the logits of the last row only, and only when the
    # composite path needs a live consumer.
    emit_logits = bool(self.export_config.prefill_logits)
    model_kwargs = {"prefill_logits": emit_logits}
    if emit_logits:
      model_kwargs["logits_to_keep"] = 1
    output, hidden = self._run_model(
        tokens,
        input_pos,
        kv_cache,
        mask,
        local_mask,
        kwargs,
        embeddings=embeddings,
        **model_kwargs,
    )
    outputs = {"kv_cache": output.past_key_values}
    if emit_logits:
      outputs["logits"] = output.logits.to(torch.float32)
    if hidden is not None:
      outputs[MTP_HIDDEN] = hidden
    return outputs

  def _generate_forward(
      self,
      tokens,
      embeddings,
      input_pos,
      kv_cache,
      mask,
      local_mask,
      kwargs,
  ):
    """Runs a decode or verify pass and returns its outputs by name."""
    options = self.target_options()
    primary = embeddings if embeddings is not None else tokens
    sink = {} if options.export_mtp and primary.shape[1] > 1 else None
    output, hidden = self._run_model(
        tokens,
        input_pos,
        kv_cache,
        mask,
        local_mask,
        kwargs,
        embeddings=embeddings,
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

  def _finalize_prefill_samples(self, samples):
    if not self._keeps_attention_mask():
      for inputs, _ in samples.values():
        inputs.pop(_MASK_INPUT, None)
    return samples

  def _finalize_generate_samples(self, samples):
    """Adds the verify samples and drops the mask input if it is not kept."""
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
    return self._prefill_forward(
        tokens, None, input_pos, kv_cache, mask, local_mask, kwargs
    )

  def get_sample_inputs(self, model_config, **kwargs):
    return self._finalize_prefill_samples(
        super().get_sample_inputs(model_config, **kwargs)
    )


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
    return self._generate_forward(
        tokens, None, input_pos, kv_cache, mask, local_mask, kwargs
    )

  def get_sample_inputs(self, model_config):
    return self._finalize_generate_samples(
        super().get_sample_inputs(model_config)
    )


class NemoChonkMtpPrefillExternalEmbedder(
    _MtpTargetMixin,
    external_emb_module.LiteRTExportableModuleForDecoderOnlyLMPrefillExternalEmbedder,
):
  """Embedding-input prefill with the `mtp_hidden` of every row."""

  # pylint: disable=arguments-renamed
  def forward(
      self,
      embeddings,
      input_pos,
      kv_cache,
      mask=None,
      local_mask=None,
      **kwargs,
  ):
    return self._prefill_forward(
        None, embeddings, input_pos, kv_cache, mask, local_mask, kwargs
    )

  def get_sample_inputs(self, model_config, **kwargs):
    return self._finalize_prefill_samples(
        super().get_sample_inputs(model_config, **kwargs)
    )


class NemoChonkMtpGenerateExternalEmbedder(
    _MtpTargetMixin,
    external_emb_module.LiteRTExportableModuleForDecoderOnlyLMGenerateExternalEmbedder,
):
  """Embedding-input decode and verify signatures with per-row states."""

  # pylint: disable=arguments-renamed
  def forward(
      self,
      embeddings,
      input_pos,
      kv_cache,
      mask=None,
      local_mask=None,
      **kwargs,
  ):
    return self._generate_forward(
        None, embeddings, input_pos, kv_cache, mask, local_mask, kwargs
    )

  def get_sample_inputs(self, model_config):
    return self._finalize_generate_samples(
        super().get_sample_inputs(model_config)
    )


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
    if getattr(export_config, "externalize_embedder", False):
      return (
          NemoChonkMtpPrefillExternalEmbedder,
          NemoChonkMtpGenerateExternalEmbedder,
      )
    return NemoChonkMtpPrefill, NemoChonkMtpGenerate


# ------------------------------------------------------------------------------
# Structural check of the target side.
# ------------------------------------------------------------------------------


def _shape(tensor: Any) -> list[int]:
  return [] if tensor.shape is None else [int(dim) for dim in tensor.shape]


def signature_tensors(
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
  decode_inputs, _ = signature_tensors(model_t, "decode")

  for key in keys:
    rows = signature_rows(key)
    if rows is None:
      continue
    is_verify = key.startswith(VERIFY_PREFIX)

    def problem(message: str, key: str = key) -> None:
      problems.append(f"[{key}] {message}")

    inputs, outputs = signature_tensors(model_t, key)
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
    inputs, outputs = signature_tensors(model_t, key)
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


# ------------------------------------------------------------------------------
# The drafter (`mtp_drafter` model of the bundle).
# ------------------------------------------------------------------------------

STEP_SIGNATURE = "mtp_step"
PRIME_SIGNATURE = "mtp_prime"
DRAFTER_MODEL_NAME = "mtp_drafter"
EMBEDDER_MODEL_NAME = "embedder"
EMBEDDER_SIGNATURE = "embedder"
EMBEDDING_KEY = "tok_embeddings.weight"

# The runtime resolves the external buffers of a drafter by the name of their
# group: its own weights section, or the weights section of the main model.
# It skips a buffer of any other group, which then stays unresolved.
MAIN_WEIGHT_GROUP = f"{patch.WEIGHT_GROUP}:tf_lite_prefill_decode"
DRAFTER_WEIGHT_GROUPS = (patch.WEIGHT_GROUP, MAIN_WEIGHT_GROUP)

_DRAFTER_INPUTS = ("embeddings", "hidden", "input_pos", "cache_slot", "mask")
_DRAFTER_OUTPUTS = ("draft_ids", "projected")
_DRAFTER_STATE_PREFIX = "mtp_kv"
_INT32 = schema.TensorType.INT32
_UINT8 = schema.TensorType.UINT8


def drafter_sample_inputs(
    config: config_lib.NemoChonkConfig,
    options: mtp_modeling.MtpOptions,
    rows: int,
) -> dict[str, torch.Tensor]:
  """Sample inputs of a drafter signature of `rows` rows.

  Args:
    config: The one-block config from `mtp_modeling.make_mtp_config`.
    options: The resolved drafter options.
    rows: Rows of the signature.

  Returns:
    The inputs by name: `embeddings [1, R, D]`, `hidden [1, R, 2 * D]`,
    `input_pos [R]`, `cache_slot [R]`, `mask [1, 1, R, S]` and the two rings
    `[1, Hkv, S, Dh]`.
  """
  ring = options.ring_size
  kv_shape = mtp_modeling.kv_ring_shape(config, ring)
  return {
      "embeddings": torch.zeros((1, rows, config.dim), dtype=torch.float32),
      "hidden": torch.zeros((1, rows, 2 * config.dim), dtype=torch.float32),
      "input_pos": torch.arange(rows, dtype=torch.int32),
      "cache_slot": torch.arange(rows, dtype=torch.int32),
      "mask": torch.zeros((1, 1, rows, ring), dtype=torch.float32),
      mtp_modeling.MTP_KV_K: torch.zeros(kv_shape, dtype=torch.float32),
      mtp_modeling.MTP_KV_V: torch.zeros(kv_shape, dtype=torch.float32),
  }


class LiteRTExportableNemoChonkMtpDrafter(torch.nn.Module):
  """The drafter as the signatures `mtp_step` (1 row) and `mtp_prime`.

  Both share every weight. See `mtp_modeling.NemoChonkMtpDrafter.forward` for
  the tensors.
  """

  def __init__(self, drafter: mtp_modeling.NemoChonkMtpDrafter):
    super().__init__()
    self.drafter = drafter

  def forward(
      self,
      embeddings: torch.Tensor,
      hidden: torch.Tensor,
      input_pos: torch.Tensor,
      cache_slot: torch.Tensor,
      mask: torch.Tensor,
      mtp_kv_k: torch.Tensor,
      mtp_kv_v: torch.Tensor,
  ) -> dict[str, torch.Tensor]:
    return self.drafter(
        embeddings, hidden, input_pos, cache_slot, mask, mtp_kv_k, mtp_kv_v
    )

  def get_sample_inputs(
      self, model_config: Any = None, export_config: Any = None, **kwargs: Any
  ) -> dict[str, tuple[dict[str, torch.Tensor], dict[str, Any]]]:
    del model_config, export_config, kwargs
    config, options = self.drafter.config, self.drafter.options
    return {
        STEP_SIGNATURE: (drafter_sample_inputs(config, options, 1), {}),
        PRIME_SIGNATURE: (
            drafter_sample_inputs(config, options, options.prime_rows),
            {},
        ),
    }


def raw_reader(weights_loader: Any) -> mtp_modeling.TryLoad:
  """Returns `key -> checkpoint tensor or None` over a weights loader."""

  def try_load(key: str) -> torch.Tensor | None:
    try:
      return weights_loader(key)
    except KeyError:
      return None

  return try_load


def _set_submodule(root: Any, name: str, module: Any) -> None:
  parent_name, _, child = name.rpartition(".")
  parent = root.get_submodule(parent_name) if parent_name else root
  setattr(parent, child, module)


@contextlib.contextmanager
def patch_mtp_drafter(
    drafter: mtp_modeling.NemoChonkMtpDrafter,
    weights_loader: Any,
    *,
    moe_implementation: str = patch.MOE_IMPLEMENTATION_CUSTOM_OP,
    dense_quant: str = patch.DENSE_QUANT_NONE,
    octav_iters: int = patch.DEFAULT_OCTAV_ITERS,
    qscale_mode: str = mtp_modeling.QSCALE_IGNORE,
) -> Iterator[mtp_modeling.NemoChonkMtpDrafter]:
  """Prepares the drafter for tracing; everything is restored on exit.

  The drafter is lowered like the main model, so that a runtime that runs the
  one runs the other: the same lowering points (`patch.ExportOps`), and with
  `dense_quant='octav'` the same streamed quantization of the same layers
  (`patch.dense_quant_plan`). The LM head in particular is built from the same
  class and the same checkpoint tensor as the main model's, which makes its
  constant byte-identical to the main model's.

  Args:
    drafter: A drafter whose parameters are on the meta device.
    weights_loader: The checkpoint loader of the drafter's parameters.
    moe_implementation: `custom_op` or `decomposed`.
    dense_quant: `none` or `octav`.
    octav_iters: OCTAV refinement steps of the INT4 quantizer.
    qscale_mode: See `mtp_modeling.mtp_tensor_resolver`.

  Yields:
    The patched drafter.

  Raises:
    ValueError: If `dense_quant` is not `none` or `octav`.
  """
  if dense_quant not in (patch.DENSE_QUANT_NONE, patch.DENSE_QUANT_OCTAV):
    raise ValueError(
        f"The drafter's dense_quant must be '{patch.DENSE_QUANT_NONE}' or"
        f" '{patch.DENSE_QUANT_OCTAV}', got {dense_quant!r}."
    )
  resolver = mtp_modeling.mtp_tensor_resolver(drafter.config, qscale_mode)

  def float_weight(loader: Any, prefix: str) -> torch.Tensor:
    name = f"{prefix}.weight"
    value = resolver(name, raw_reader(loader))
    if value is None:
      raise ValueError(f"No checkpoint mapping for '{name}'.")
    return value

  original_ops = drafter.ops
  originals = {}
  try:
    drafter.ops = patch.ExportOps(
        composites=True, moe_implementation=moe_implementation
    )
    if dense_quant == patch.DENSE_QUANT_OCTAV:
      for name, kind in patch.dense_quant_plan(drafter).items():
        module = drafter.get_submodule(name)
        if kind == "fp32":
          continue
        if kind == "int4":
          replacement = patch.StreamedInt4Linear(
              module.out_features, module.in_features, float_weight, octav_iters
          )
        else:
          scales = patch.int8_row_scales(float_weight(weights_loader, name))
          replacement = patch.StreamedInt8Linear(
              module.out_features, module.in_features, float_weight, scales
          )
        originals[name] = module
        _set_submodule(drafter, name, replacement)
    yield drafter
  finally:
    for name, module in originals.items():
      _set_submodule(drafter, name, module)
    drafter.ops = original_ops


def _v2_export_config(
    checkpoint_dir: str, work_dir: str, weights_dir: str | None, **kwargs: Any
) -> exportable_module_config.ExportableModuleConfig:
  """Export config of a model converted on its own with Converter V2."""
  return exportable_module_config.ExportableModuleConfig(
      model=checkpoint_dir,
      weights_dir=weights_dir,
      output_dir=work_dir,
      work_dir=work_dir,
      use_v2=True,
      quantization_recipe=None,
      **kwargs,
  )


def _convert_additional_model(
    name: str,
    exportable_cls: Any,
    model: torch.nn.Module,
    config: config_lib.NemoChonkConfig,
    weights_loader: Any,
    export_config: Any,
    output_tflite: str,
) -> str:
  """Converts `exportable_cls(model)`, streaming weights; returns the path."""
  artifacts = export_lib.export_additional_models_impl(
      name,
      exportable_cls,
      export_lib.SourceModelArtifacts(
          model=model,
          model_config=config,
          text_model_config=config,
          tokenizer=None,
          weights_loader=weights_loader,
      ),
      export_config,
      export_lib.ExportedModelArtifacts(),
  )
  converted = artifacts.additional_model_paths[name]
  if os.path.abspath(converted) != os.path.abspath(output_tflite):
    os.makedirs(os.path.dirname(os.path.abspath(output_tflite)), exist_ok=True)
    shutil.move(converted, output_tflite)
  return output_tflite


def convert_mtp_drafter(
    checkpoint_dir: str,
    mtp_config: config_lib.NemoChonkConfig,
    options: mtp_modeling.MtpOptions,
    output_tflite: str,
    *,
    work_dir: str,
    weights_dir: str | None = None,
    moe_implementation: str = patch.MOE_IMPLEMENTATION_CUSTOM_OP,
    dense_quant: str = patch.DENSE_QUANT_NONE,
    octav_iters: int = patch.DEFAULT_OCTAV_ITERS,
    qscale_mode: str = mtp_modeling.QSCALE_IGNORE,
) -> str:
  """Converts the drafter the way the main model is converted.

  The drafter is traced on the meta device and its weights are streamed from
  the checkpoint one tensor at a time (Converter V2), through the same
  converter and the same quantizing layers as the main model.

  Args:
    checkpoint_dir: Directory with the checkpoint.
    mtp_config: The one-block config from `mtp_modeling.make_mtp_config`. With
      `lut_records` expert storage the graph holds `moe` ops over a placeholder
      bank that is attached afterwards.
    options: The drafter variant.
    output_tflite: The `.tflite` to write, with its weights in the file.
    work_dir: Scratch directory.
    weights_dir: Directory with the safetensors shards, if not `checkpoint_dir`.
    moe_implementation: `custom_op` or `decomposed`.
    dense_quant: `none` or `octav`.
    octav_iters: OCTAV refinement steps of the INT4 quantizer.
    qscale_mode: See `mtp_modeling.mtp_tensor_resolver`.

  Returns:
    `output_tflite`.
  """
  os.makedirs(work_dir, exist_ok=True)
  with weights_loader_lib.init_params_on_meta():
    drafter = mtp_modeling.NemoChonkMtpDrafter(mtp_config, options).eval()
  with weights_loader_lib.HFCheckpointWeightsLoader(
      checkpoint_dir,
      tensor_resolver=mtp_modeling.mtp_tensor_resolver(mtp_config, qscale_mode),
      weights_dir=weights_dir,
  ) as loader:
    with patch_mtp_drafter(
        drafter,
        loader,
        moe_implementation=moe_implementation,
        dense_quant=dense_quant,
        octav_iters=octav_iters,
        qscale_mode=qscale_mode,
    ):
      return _convert_additional_model(
          DRAFTER_MODEL_NAME,
          LiteRTExportableNemoChonkMtpDrafter,
          drafter,
          mtp_config,
          loader,
          _v2_export_config(checkpoint_dir, work_dir, weights_dir),
          output_tflite,
      )


def convert_embedder(
    checkpoint_dir: str,
    config: config_lib.NemoChonkConfig,
    output_tflite: str,
    *,
    work_dir: str,
    weights_dir: str | None = None,
) -> str:
  """Converts the token embedding table as a single-token embedder.

  The drafter takes embeddings, which the runtime looks up in the bundle's
  embedder model. A bundle whose main model embeds its tokens in the graph has
  none; this is the float table of the checkpoint, as the standard `embedder`
  signature (`token_ids [1, 1]` -> `embeddings [1, 1, D]`).

  Args:
    checkpoint_dir: Directory with the checkpoint.
    config: The config of the checkpoint.
    output_tflite: The `.tflite` to write.
    work_dir: Scratch directory.
    weights_dir: Directory with the safetensors shards, if not `checkpoint_dir`.

  Returns:
    `output_tflite`.
  """
  os.makedirs(work_dir, exist_ok=True)
  with weights_loader_lib.init_params_on_meta():
    embedding = torch.nn.Embedding(config.vocab_size, config.dim).eval()

  def resolve(name: str, try_load: mtp_modeling.TryLoad) -> torch.Tensor | None:
    # The exportable holds the table as `model`.
    if name != "model.weight":
      return None
    table = try_load(EMBEDDING_KEY)
    if table is None:
      raise ValueError(f"Checkpoint tensor '{EMBEDDING_KEY}' is missing.")
    return table.to(torch.float32)

  with weights_loader_lib.HFCheckpointWeightsLoader(
      checkpoint_dir, tensor_resolver=resolve, weights_dir=weights_dir
  ) as loader:
    return _convert_additional_model(
        EMBEDDER_MODEL_NAME,
        external_emb_module.LiteRTExportableModuleForEmbedder,
        embedding,
        config,
        loader,
        _v2_export_config(
            checkpoint_dir, work_dir, weights_dir, single_token_embedder=True
        ),
        output_tflite,
    )


def _text(value: Any) -> str:
  if value is None:
    return ""
  if isinstance(value, (bytes, bytearray)):
    return bytes(value).decode("utf-8")
  return str(value)


def check_stateful_mtp_drafter_contract(model: Any) -> list[str]:
  """Checks a drafter graph against what the runtime's stateful drafter takes.

  Mirrors the runtime's checks of an `mtp_drafter` model. Per signature:
  inputs `embeddings`, `hidden`, `input_pos`, `cache_slot` and `mask`, outputs
  `draft_ids` and `projected`, and at least one `mtp_kv*` input, each with an
  output of the same name; `embeddings [1, R, D]`, float32 `hidden [1, R, H]`,
  float32 `projected [1, R, H]` and `mask [1, 1, R, S]`. `mtp_step` exists and
  takes one row; `mtp_prime`, if present, agrees with it on `D`, `H`, `S` and
  the state names.

  On top of that, what this export promises: `H == 2 * D` (the width of the
  target's `mtp_hidden`), `mtp_prime` with 2 to 8 rows, int32 `draft_ids
  [1, R]`, `input_pos [R]` and `cache_slot [R]`, float32 states that keep
  their shape, and no tensor named `kv_cache_*`, which the runtime would take
  for a state shared with the target model. External buffers are in the groups
  the runtime resolves for a drafter (`DRAFTER_WEIGHT_GROUPS`) only.

  Args:
    model: Path, bytes or unpacked `ModelT` of the drafter `.tflite`.

  Returns:
    The problems found; empty if the graph honors the contract.
  """
  model_t = verify.load_model(model)
  problems: list[str] = []
  keys = verify.signature_keys(model_t)
  if STEP_SIGNATURE not in keys:
    return [f"no '{STEP_SIGNATURE}' signature."]
  unexpected = sorted(set(keys) - {STEP_SIGNATURE, PRIME_SIGNATURE})
  if unexpected:
    problems.append(f"unexpected signatures {unexpected}.")
  shapes = {}
  for key in (STEP_SIGNATURE, PRIME_SIGNATURE):
    if key not in keys:
      continue

    def problem(message: str, key: str = key) -> None:
      problems.append(f"[{key}] {message}")

    inputs, outputs = signature_tensors(model_t, key)
    missing = [name for name in _DRAFTER_INPUTS if name not in inputs]
    missing += [name for name in _DRAFTER_OUTPUTS if name not in outputs]
    for name in missing:
      kind = "input" if name in _DRAFTER_INPUTS else "output"
      problem(f"missing {kind} '{name}'.")
    kv_names = sorted(n for n in inputs if n.startswith(_DRAFTER_STATE_PREFIX))
    for name in kv_names:
      if name not in outputs:
        problem(f"state input '{name}' lacks an output.")
    if not kv_names:
      problem(f"no '{_DRAFTER_STATE_PREFIX}*' inputs.")
    for name in [*inputs, *outputs]:
      if name.startswith(_STATE_PREFIX):
        problem(f"tensor '{name}' is named like a state of the target model.")
    if missing:
      continue

    embeddings = _shape(inputs["embeddings"])
    if (
        len(embeddings) != 3
        or embeddings[0] != 1
        or embeddings[1] < 1
        or embeddings[2] < 1
    ):
      problem(f"'embeddings' has shape {embeddings}, expected [1, R, D].")
      continue
    rows, dim = embeddings[1], embeddings[2]
    hidden = _shape(inputs["hidden"])
    if (
        len(hidden) != 3
        or hidden[:2] != [1, rows]
        or hidden[2] < 1
        or inputs["hidden"].type != _FLOAT32
    ):
      problem(f"'hidden' has shape {hidden}, expected float32 [1, {rows}, H].")
      continue
    hidden_dim = hidden[2]
    projected = outputs["projected"]
    if _shape(projected) != [1, rows, hidden_dim] or projected.type != _FLOAT32:
      problem(
          f"'projected' has shape {_shape(projected)}, expected float32"
          f" {[1, rows, hidden_dim]} like 'hidden'."
      )
    mask = _shape(inputs["mask"])
    if len(mask) != 4 or mask[2] != rows or mask[3] < 1:
      problem(f"'mask' has shape {mask}, expected [1, 1, {rows}, S].")
      continue
    ring = mask[3]
    shapes[key] = (rows, dim, hidden_dim, ring, kv_names)

    # This export's own promises.
    if hidden_dim != 2 * dim:
      problem(
          f"'hidden' is {hidden_dim} wide, expected {2 * dim}: the target's"
          " mtp_hidden holds two hidden states per row."
      )
    if inputs["embeddings"].type != _FLOAT32:
      problem("'embeddings' is not FLOAT32.")
    if mask[:2] != [1, 1] or inputs["mask"].type != _FLOAT32:
      problem(f"'mask' has shape {mask}, expected float32 [1, 1, {rows}, S].")
    for name, tensor, shape in (
        ("input_pos", inputs["input_pos"], [rows]),
        ("cache_slot", inputs["cache_slot"], [rows]),
        ("draft_ids", outputs["draft_ids"], [1, rows]),
    ):
      if _shape(tensor) != shape or tensor.type != _INT32:
        problem(
            f"'{name}' has shape {_shape(tensor)} and type {tensor.type},"
            f" expected INT32 {shape}."
        )
    for name in kv_names:
      if name not in outputs:
        continue
      state = _shape(inputs[name])
      if (
          state != _shape(outputs[name])
          or inputs[name].type != _FLOAT32
          or outputs[name].type != _FLOAT32
          or len(state) != 4
          or state[2] != ring
      ):
        problem(
            f"state '{name}' has shape {state} -> {_shape(outputs[name])},"
            f" expected float32 [1, Hkv, {ring}, Dh] in and out."
        )

  step = shapes.get(STEP_SIGNATURE)
  prime = shapes.get(PRIME_SIGNATURE)
  if step is not None and step[0] != 1:
    problems.append(f"'{STEP_SIGNATURE}' must take 1 row, got {step[0]}.")
  if PRIME_SIGNATURE not in keys:
    problems.append(f"no '{PRIME_SIGNATURE}' signature.")
  elif prime is not None:
    if step is not None and prime[1:] != step[1:]:
      problems.append(
          f"'{PRIME_SIGNATURE}' does not match '{STEP_SIGNATURE}' in"
          " embedding width, hidden width, ring size or state names."
      )
    if not (
        mtp_modeling.MIN_PRIME_ROWS <= prime[0] <= mtp_modeling.MAX_PRIME_ROWS
    ):
      problems.append(
          f"'{PRIME_SIGNATURE}' takes {prime[0]} rows, expected"
          f" {mtp_modeling.MIN_PRIME_ROWS} to {mtp_modeling.MAX_PRIME_ROWS}."
      )
  for group in external_buffer_groups(model_t):
    if group not in DRAFTER_WEIGHT_GROUPS:
      problems.append(
          f"external buffer group '{group}' is not one the runtime resolves"
          f" for a drafter ({', '.join(DRAFTER_WEIGHT_GROUPS)}): its buffers"
          " would stay unresolved."
      )
  return problems


def drafter_signature_shapes(model: Any) -> dict[str, dict[str, int]]:
  """Rows, `D`, `H` and ring size of each drafter signature."""
  model_t = verify.load_model(model)
  result = {}
  for key in verify.signature_keys(model_t):
    inputs, _ = signature_tensors(model_t, key)
    if not all(name in inputs for name in ("embeddings", "hidden", "mask")):
      continue
    embeddings = _shape(inputs["embeddings"])
    result[key] = {
        "rows": embeddings[1],
        "dim": embeddings[2],
        "hidden_dim": _shape(inputs["hidden"])[2],
        "ring_size": _shape(inputs["mask"])[3],
    }
  return result


def external_buffer(model_t: Any, tensor: Any) -> Any | None:
  """The external buffer entry backing a tensor, or `None`."""
  buffer_id = int(tensor.externalBuffer or 0)
  if not buffer_id:
    return None
  for entry in model_t.externalBuffers or []:
    if int(entry.id) == buffer_id:
      return entry
  return None


def external_group_name(model_t: Any, entry: Any) -> str:
  """Name of the external buffer group of an entry."""
  groups = model_t.externalBufferGroups or []
  index = int(entry.group)
  return _text(groups[index].name) if 0 <= index < len(groups) else ""


def external_buffer_groups(model: Any) -> list[str]:
  """Names of the groups the external buffers of a model are in, sorted."""
  model_t = verify.load_model(model)
  return sorted({
      external_group_name(model_t, entry)
      for entry in model_t.externalBuffers or []
  })


def external_buffer_bytes(model: Any, group: str) -> int:
  """Bytes of the payloads a model keeps in an external buffer group."""
  model_t = verify.load_model(model)
  payloads = {
      (int(entry.offset), int(entry.length))
      for entry in model_t.externalBuffers or []
      if external_group_name(model_t, entry) == group
  }
  return sum(length for _, length in payloads)


def drafter_bank_buffer(model: Any) -> dict[str, Any] | None:
  """The external buffer of a drafter's expert bank; `None` if it has none.

  Args:
    model: Path, bytes or unpacked `ModelT` of the drafter `.tflite`.

  Returns:
    `group`, `packing` (empty for a resident bank), `offset` and `bytes` of
    the buffer behind the bank operand of the first `odml.lut_moe` op.
  """
  model_t = verify.load_model(model)
  for sig in model_t.signatureDefs or []:
    tensors = model_t.subgraphs[sig.subgraphIndex].tensors
    for marker in verify.marker_ops(model_t, _text(sig.signatureKey)):
      if marker.name != verify.LUT_MOE_MARKER or len(marker.op.inputs) != 4:
        continue
      entry = external_buffer(model_t, tensors[int(marker.op.inputs[3])])
      if entry is None:
        continue
      return {
          "group": external_group_name(model_t, entry),
          "packing": _text(entry.packing),
          "offset": int(entry.offset),
          "bytes": int(entry.length),
      }
  return None


def find_lm_head(model: Any, vocab_size: int, dim: int) -> list[Any]:
  """The weight tensors of the LM head: `[V, D]` fully connected weights.

  Args:
    model: Path, bytes or unpacked `ModelT`.
    vocab_size: `V`.
    dim: `D`.

  Returns:
    One tensor per signature that holds the head, in signature order.
  """
  model_t = verify.load_model(model)
  tensors = []
  for sig in model_t.signatureDefs or []:
    subgraph = model_t.subgraphs[sig.subgraphIndex]
    for op in subgraph.operators or []:
      code = model_t.operatorCodes[op.opcodeIndex]
      builtin = max(int(code.builtinCode), int(code.deprecatedBuiltinCode))
      if builtin != schema.BuiltinOperator.FULLY_CONNECTED:
        continue
      tensor = subgraph.tensors[int(op.inputs[1])]
      if _shape(tensor) == [vocab_size, dim]:
        tensors.append(tensor)
        break
  return tensors


def check_drafter_bank(
    model: Any,
    weights_path: str,
    config: config_lib.NemoChonkConfig,
    *,
    streamed: bool,
    record_source: Any = None,
    sample_experts: int = 4,
    weights_offset: int = 0,
) -> list[str]:
  """Checks the routed expert bank of a drafter.

  The routed experts of every signature are one `odml.lut_moe` op with the
  operands `[x, top_indices, top_weights, bank]`. The bank is a `UINT8
  [bank_bytes]` tensor backed by an external buffer of the drafter's own
  weights, aligned to the record alignment: the `ODMLLUTM` header, then one
  zero-padded record per expert. A streamed bank names the records format as
  the buffer's `packing`; a resident one has no `packing`.

  Args:
    model: Path, bytes or unpacked `ModelT` of the drafter `.tflite`.
    weights_path: File holding the drafter's weights.
    config: The one-block config of the drafter.
    streamed: Whether the bank must be streamed (else resident).
    record_source: Optional `(bank_index, expert) -> record bytes`; sampled
      records must equal its records byte for byte.
    sample_experts: Number of experts sampled.
    weights_offset: Offset of the drafter's weights in `weights_path`, e.g. of
      its weights section in a bundle.

  Returns:
    The problems found; empty if the bank is as expected.
  """
  model_t = verify.load_model(model)
  problems: list[str] = []
  layout = patch.record_layout(config.moe_hidden_dim, config.moe_latent_dim)
  num_experts = config.moe_num_experts
  header = patch.serialize_lut_moe_bank_header(
      num_experts=num_experts,
      model_dim=config.moe_latent_dim,
      hidden_dim=config.moe_hidden_dim,
      activation_limit=config.clamp_scale,
  )
  bank_bytes = len(header) + num_experts * layout.stride
  want_options = patch.odml_lut_moe_options(
      num_experts=num_experts,
      top_k=config.moe_top_k,
      model_dim=config.moe_latent_dim,
      hidden_dim=config.moe_hidden_dim,
      activation_limit=config.clamp_scale,
  )
  entries = {}
  for key in verify.signature_keys(model_t):
    markers = verify.marker_ops(model_t, key)
    names = [m.name for m in markers]
    if verify.MOE_MARKER in names:
      problems.append(f"[{key}] a 'moe' op is not bound to the bank.")
    ops = [m.op for m in markers if m.name == verify.LUT_MOE_MARKER]
    if len(ops) != 1:
      problems.append(f"[{key}] {len(ops)} odml.lut_moe ops, expected 1.")
      continue
    op = ops[0]
    if len(op.inputs) != 4:
      problems.append(f"[{key}] odml.lut_moe has {len(op.inputs)} operands.")
      continue
    if verify.moe_options(op) != want_options:
      problems.append(f"[{key}] odml.lut_moe options do not match the bank.")
    subgraph = model_t.subgraphs[
        next(
            sig.subgraphIndex
            for sig in model_t.signatureDefs
            if _text(sig.signatureKey) == key
        )
    ]
    tensor = subgraph.tensors[int(op.inputs[3])]
    if tensor.type != _UINT8 or _shape(tensor) != [bank_bytes]:
      problems.append(
          f"[{key}] the bank operand has shape {_shape(tensor)} and type"
          f" {tensor.type}, expected UINT8 {[bank_bytes]}."
      )
    if int(tensor.buffer) != 0:
      problems.append(f"[{key}] the bank operand has an in-graph buffer.")
    entry = external_buffer(model_t, tensor)
    if entry is None:
      problems.append(f"[{key}] the bank operand has no external buffer.")
      continue
    entries[int(entry.id)] = entry
  if len(entries) != 1:
    problems.append(f"{len(entries)} bank buffers, expected 1.")
    return problems
  (entry,) = iter(entries.values())
  if external_group_name(model_t, entry) != patch.WEIGHT_GROUP:
    problems.append(f"the bank is not in group '{patch.WEIGHT_GROUP}'.")
  offset, length = int(entry.offset), int(entry.length)
  if length != bank_bytes:
    problems.append(f"the bank has {length} bytes, expected {bank_bytes}.")
  if offset % patch.RECORD_ALIGNMENT:
    problems.append(f"the bank offset {offset} is not aligned.")
  if (weights_offset + offset) % patch.RECORD_ALIGNMENT:
    problems.append("the bank is not aligned in its container.")
  packing = _text(entry.packing)
  if streamed and packing != patch.RECORDS_FORMAT:
    problems.append(
        f"the bank's packing is '{packing}', expected '{patch.RECORDS_FORMAT}'"
        " for a streamed bank."
    )
  if not streamed and packing:
    problems.append(
        f"the bank's packing is '{packing}', expected none for a resident bank."
    )
  with open(weights_path, "rb") as f:
    f.seek(weights_offset + offset)
    if f.read(len(header)) != header:
      problems.append("the ODMLLUTM header does not match the experts.")
    if num_experts <= sample_experts:
      samples = range(num_experts)
    else:
      samples = sorted({
          round(i * (num_experts - 1) / (sample_experts - 1))
          for i in range(sample_experts)
      })
    for expert in samples:
      f.seek(weights_offset + offset + len(header) + expert * layout.stride)
      record = f.read(layout.stride)
      where = f"record of expert {expert}"
      if len(record) != layout.stride:
        problems.append(f"{where}: truncated.")
        continue
      if any(record[layout.payload :]):
        problems.append(f"{where}: padding is not zero.")
      if record_source is not None and record[
          : layout.payload
      ] != record_source(0, expert):
        problems.append(f"{where}: differs from the checkpoint.")
  return problems
