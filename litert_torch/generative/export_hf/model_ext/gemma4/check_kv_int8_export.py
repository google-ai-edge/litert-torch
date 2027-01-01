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
r"""Inspects an exported Gemma 4 INT8-KV `.tflite` or `.litertlm` model.

Reads only the FlatBuffer structure (and `LlmMetadataProto` when given a
`.litertlm` bundle) via zero-copy `mmap` without reading tensor weight buffers.
Verifies per-signature (`decode`, `prefill*`) main-subgraph invariants against
calibrated KV scales and an optional float-KV reference model:
  - Quantized global KV signature inputs/outputs (INT8, per-tensor, zp=0,
    float32 scale equality, `[1, H, S, D]` / `[1, H, D, S]` shapes, optional S).
  - Unquantized FLOAT32 on all other `kv_cache_*` signature tensors.
  - Per-global-layer `odml.cache_update` and `odml.sdpa_transposed` direct
    wiring, operand dtypes/shapes, and FlexBuffer composite attributes.
  - Zero `QUANTIZE` / `DEQUANTIZE` ops in main subgraphs.
  - Optional `LlmMetadata.max_num_tokens` check for `.litertlm` bundles.
  - Optional per-signature op-sequence and op-histogram comparison against a
    float-KV reference model.

A `prefill*` signature of an export without prefill logits
(`prefill_logits=False`) has no `logits` output, and nothing reads the attention
output of the last layer that owns a KV cache. Gemma 4 leaves that layer
unfused in the signature, and the converter removes its attention. The layer
then needs its `odml.cache_update` alone, in an equalized export with the
V-write `MUL` and without a V-output `MUL`. A `decode*` signature returns
logits and needs the attention of every checked layer.

A pass does not cover:
  - The Q and K norm gains that an equalized export folds with `m_k`
    (`w_q * m_k` and `w_k / m_k`). The checker reads `m_v` alone.
    `int8_kv_export_test` compares the folded gains of real exports with the
    gains of the float export.
  - An export made with `experimental_use_fp16=True`. The checker expects the
    FLOAT32 tensors of a default export and reports the FLOAT16 KV caches of
    such an export as problems.
  - The `verify` signature that an export with `assistant_model` adds. The
    checker inspects the `decode*` and `prefill*` signatures alone.
  - Where the new K and the new V of a layer come from. The checker rejects a
    layer whose `odml.cache_update` takes one tensor as both. For V it also
    verifies the V-write `MUL`: its constant, that it does not take the new K
    tensor, and, in a layer whose new K is an output of an
    `odml.qkv_norm_rope`, that it takes output 2 of that same op. It does not
    trace K, or the V of an unfused layer, back to the projections of that
    layer.
  - The tensors that the equalization `MUL`s scale. The checker verifies that
    each constant has one gain per channel of the cache head (`D` of the
    `[1, H, S, D]` K cache) and broadcasts along the last axis. It does not
    verify that the last axis of the other operand is the channel axis.

Usage:
  check_kv_int8_export \
    --model=/path/to/gemma4_int8_kv.litertlm \
    --kv_scales_json=/path/to/gemma4_kv_int8.json \
    --kv_percentile=p99_99 \
    --expected_cache_length=65537 \
    --expected_max_num_tokens=65536 \
    --reference_model=/path/to/gemma4_fp16_kv.litertlm
"""

from __future__ import annotations

import collections
from collections.abc import Iterator, Mapping, Sequence
import contextlib
import dataclasses
import io
import json
import math
import mmap
import os
import re
import struct
import sys
from typing import Any

from absl import app
from absl import flags
import flatbuffers.flexbuffers as flexbuffers
from litert_torch.generative.export_hf.core.quantization_layer import kv_cache_config

from litert_lm_builder import litertlm_core
from litert_lm_builder import litertlm_header_schema_py_generated as header_schema
from litert_lm_builder import litertlm_peek
from litert_lm_builder.runtime.proto import llm_metadata_pb2
from ai_edge_litert import schema_py_generated as schema_fb

_CACHE_UPDATE_COMPOSITE = "odml.cache_update"
_SDPA_TRANSPOSED_COMPOSITE = "odml.sdpa_transposed"
_QKV_NORM_ROPE_COMPOSITE = "odml.qkv_norm_rope"
_PREFILL_DECODE_TAGS = frozenset({"tf_lite_prefill_decode", "prefill_decode"})
_ATTR_REL_TOL = 1e-6
_EQUALIZED_INT8_SCALE = 1.0 / 127.0
_CHANNEL_SCALE_REL_TOL = 1e-5
_CHANNEL_SCALE_ABS_TOL = 1e-6
_UNIT_PRODUCT_TOL = 1e-5

_TENSOR_TYPE_NAMES: dict[int, str] = {
    v: k
    for k, v in schema_fb.TensorType.__dict__.items()
    if not k.startswith("_") and isinstance(v, int)
}
_BUILTIN_OP_NAMES: dict[int, str] = {
    v: k
    for k, v in schema_fb.BuiltinOperator.__dict__.items()
    if not k.startswith("_") and isinstance(v, int)
}

_CLI_FLAGS: dict[str, flags.FlagHolder[Any]] = {}


def _define_cli_flags(
    flag_values: flags.FlagValues = flags.FLAGS,
) -> dict[str, flags.FlagHolder[Any]]:
  """Registers CLI flags only when invoked as a standalone binary."""
  return {
      "model": flags.DEFINE_string(
          "model",
          None,
          "Path to the exported prefill/decode .tflite or .litertlm file.",
          required=True,
          flag_values=flag_values,
      ),
      "kv_scales_json": flags.DEFINE_string(
          "kv_scales_json",
          None,
          "Path to the KV scale calibration JSON (read via"
          " kv_cache_config.load_kv_cache_scales).",
          required=True,
          flag_values=flag_values,
      ),
      "kv_percentile": flags.DEFINE_enum(
          "kv_percentile",
          "p99_99",
          sorted(kv_cache_config.VALID_PERCENTILES),
          "Statistic key passed to kv_cache_config.load_kv_cache_scales.",
          flag_values=flag_values,
      ),
      "expected_cache_length": flags.DEFINE_integer(
          "expected_cache_length",
          0,
          "Optional expected exported KV cache length S (e.g. 65537; 0 skips"
          " the check).",
          lower_bound=0,
          flag_values=flag_values,
      ),
      "expected_max_num_tokens": flags.DEFINE_integer(
          "expected_max_num_tokens",
          0,
          "Optional expected LlmMetadata.max_num_tokens in a .litertlm bundle"
          " (e.g. 65536; 0 skips the check).",
          lower_bound=0,
          flag_values=flag_values,
      ),
      "reference_model": flags.DEFINE_string(
          "reference_model",
          "",
          "Optional float-KV reference .tflite or .litertlm file to compare"
          " per-signature main-subgraph op sequences against.",
          flag_values=flag_values,
      ),
  }


@dataclasses.dataclass
class SignatureReport:
  """Inspection counts and reference diff for one main subgraph signature."""

  signature_key: str
  subgraph_index: int
  int8_kv_tensor_count: int = 0
  float32_kv_tensor_count: int = 0
  cache_update_op_count: int = 0
  sdpa_transposed_op_count: int = 0
  equalization_mul_op_count: int = 0
  quantize_op_count: int = 0
  dequantize_op_count: int = 0
  total_op_count: int = 0
  reference_total_op_count: int | None = None
  reference_op_sequence_identical: bool | None = None
  # op_label -> (model_count, reference_count, delta)
  reference_op_histogram_diff: dict[str, tuple[int, int, int]] = (
      dataclasses.field(default_factory=dict)
  )
  global_cache_lengths: set[int] = dataclasses.field(default_factory=set)
  # Checked layers whose cache is written and read by no attention: the last KV
  # layer of a prefill signature without logits. See `_inspect_signature`.
  cache_only_layers: list[int] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class ExportInspectionReport:
  """Result of inspecting an exported INT8-KV Gemma 4 model."""

  model_path: str
  is_litertlm: bool
  file_size_bytes: int | None = None
  llm_metadata_max_num_tokens: int | None = None
  equalized: bool = False
  checked_layers: list[int] = dataclasses.field(default_factory=list)
  signatures: dict[str, SignatureReport] = dataclasses.field(
      default_factory=dict
  )
  problems: list[str] = dataclasses.field(default_factory=list)

  @property
  def ok(self) -> bool:
    return not self.problems

  def format_report(self) -> str:
    """Formats a human-readable summary of counts, reference diffs, problems."""
    lines = [
        f"Model: {self.model_path}"
        f" ({'litertlm' if self.is_litertlm else 'tflite'})",
    ]
    if self.file_size_bytes is not None:
      lines.append(f"File size: {self.file_size_bytes:,} bytes")
    if self.llm_metadata_max_num_tokens is not None:
      lines.append(
          f"LlmMetadata.max_num_tokens: {self.llm_metadata_max_num_tokens}"
      )
    lines.append(
        f"Expected INT8 KV layers ({len(self.checked_layers)}):"
        f" {self.checked_layers}"
        + (" (per-channel equalized)" if self.equalized else "")
    )
    for sig_key, sig in sorted(self.signatures.items()):
      eq_str = (
          f" eq_muls={sig.equalization_mul_op_count},"
          if self.equalized
          else ""
      )
      lines.append(
          f"Signature {sig_key!r} (subgraph {sig.subgraph_index}):"
          f" int8_kv_tensors={sig.int8_kv_tensor_count},"
          f" float32_kv_tensors={sig.float32_kv_tensor_count},"
          f" odml.cache_update={sig.cache_update_op_count},"
          f" odml.sdpa_transposed={sig.sdpa_transposed_op_count},"
          f"{eq_str}"
          f" quantize={sig.quantize_op_count},"
          f" dequantize={sig.dequantize_op_count},"
          f" total_ops={sig.total_op_count}"
      )
      if sig.cache_only_layers:
        lines.append(
            "  Cache write without attention (prefill without logits):"
            f" layers {sig.cache_only_layers}"
        )
      if sig.reference_op_sequence_identical is not None:
        if sig.reference_op_sequence_identical:
          status = (
              f"IDENTICAL (+{sig.equalization_mul_op_count} eq MULs)"
              if self.equalized
              else "IDENTICAL"
          )
        else:
          status = "DIFFERS"
        lines.append(
            f"  Reference op sequence: {status} (model={sig.total_op_count},"
            f" ref={sig.reference_total_op_count})"
        )
        for op_label, (m_cnt, r_cnt, delta) in sorted(
            sig.reference_op_histogram_diff.items()
        ):
          lines.append(
              f"    {op_label}: model={m_cnt}, ref={r_cnt}, delta={delta:+d}"
          )
    if self.problems:
      lines.append(f"PROBLEMS ({len(self.problems)}):")
      for problem in self.problems:
        lines.append(f"  - {problem}")
    else:
      lines.append("STATUS: OK (0 problems)")
    return "\n".join(lines)


@dataclasses.dataclass(frozen=True)
class _ParsedCompositeOp:
  op_index: int
  name: str
  inputs: tuple[int, ...]
  outputs: tuple[int, ...]
  attrs: Mapping[str, Any]


@dataclasses.dataclass(frozen=True)
class _ParsedOp:
  op_index: int
  builtin_code: int
  composite_name: str
  inputs: tuple[int, ...]
  outputs: tuple[int, ...]


@dataclasses.dataclass
class _LoadedModelSource:
  fb_model: schema_fb.Model
  is_litertlm: bool
  file_size_bytes: int | None
  llm_metadata_max_num_tokens: int | None
  raw_buffer: bytes | memoryview | None = None


def _decode_bytes(raw: bytes | bytearray | memoryview[int] | None) -> str:
  if raw is None:
    return ""
  return bytes(raw).decode("utf-8", errors="replace")


def _to_float32(val: float) -> float:
  return float(struct.unpack("<f", struct.pack("<f", float(val)))[0])


def _tensor_type_name(tensor_type: int) -> str:
  return _TENSOR_TYPE_NAMES.get(int(tensor_type), f"UNKNOWN({tensor_type})")


def _builtin_op_name(builtin_code: int) -> str:
  return _BUILTIN_OP_NAMES.get(int(builtin_code), f"BUILTIN({builtin_code})")


def _format_op_label(builtin_code: int, composite_name: str) -> str:
  op_name = _builtin_op_name(builtin_code)
  if composite_name:
    return f"{op_name}({composite_name})"
  return op_name


def _tensor_shape(tensor: schema_fb.Tensor) -> tuple[int, ...]:
  return tuple(int(tensor.Shape(d)) for d in range(tensor.ShapeLength()))


def _is_unquantized(tensor: schema_fb.Tensor) -> bool:
  q = tensor.Quantization()
  if q is None:
    return True
  return int(q.ScaleLength()) == 0 and int(q.ZeroPointLength()) == 0


_DECODE_CACHE_BUCKET_RE = re.compile(r"^decode_cache_(\d+)$")
_PREFILL_CACHE_BUCKET_RE = re.compile(r"^prefill(?:_.*)?_cache_(\d+)$")
_KV_CACHE_K_NAME_RE = re.compile(r"^kv_cache_k_(\d+)$")
_LOGITS_OUTPUT_NAME = "logits"


def _parse_target_signature(sig_key: str) -> tuple[str, int | None] | None:
  """Parses decode/prefill signature names into `(kind, cache_bucket)`."""
  if sig_key == "decode":
    return ("decode", None)
  m = _DECODE_CACHE_BUCKET_RE.fullmatch(sig_key)
  if m is not None:
    return ("decode", int(m.group(1)))
  m = _PREFILL_CACHE_BUCKET_RE.fullmatch(sig_key)
  if m is not None:
    return ("prefill", int(m.group(1)))
  if sig_key == "prefill" or sig_key.startswith("prefill_"):
    return ("prefill", None)
  return None


def _is_target_signature(sig_key: str) -> bool:
  return _parse_target_signature(sig_key) is not None


def _resolve_opcodes(fb_model: schema_fb.Model) -> list[int]:
  opcodes: list[int] = []
  for idx in range(fb_model.OperatorCodesLength()):
    oc = fb_model.OperatorCodes(idx)
    if oc is None:
      opcodes.append(-1)
    else:
      code = int(oc.BuiltinCode())
      if code == 0:
        code = int(oc.DeprecatedBuiltinCode())
      opcodes.append(code)
  return opcodes


def _extract_composite_name_and_attrs(
    op: schema_fb.Operator,
    builtin_code: int,
    *,
    parse_attrs: bool,
) -> tuple[str, dict[str, Any]]:
  """Extracts composite name and optional FlexBuffer attributes."""
  if builtin_code != schema_fb.BuiltinOperator.STABLEHLO_COMPOSITE:
    return "", {}
  if (
      op.BuiltinOptions2Type()
      != schema_fb.BuiltinOptions2.StableHLOCompositeOptions
  ):
    return "", {}
  opt_table = op.BuiltinOptions2()
  if opt_table is None:
    return "", {}
  opts = schema_fb.StableHLOCompositeOptions()
  opts.Init(opt_table.Bytes, opt_table.Pos)
  cname = _decode_bytes(opts.Name())
  if not parse_attrs:
    return cname, {}
  attrs_len = int(opts.CompositeAttributesLength())
  if attrs_len <= 0:
    return cname, {}
  raw_bytes = bytes(int(opts.CompositeAttributes(j)) for j in range(attrs_len))
  decoded = flexbuffers.Loads(raw_bytes)
  if not isinstance(decoded, Mapping):
    return cname, {}
  return cname, dict(decoded)


def _model_has_target_signatures(fb_model: schema_fb.Model) -> bool:
  for i in range(fb_model.SignatureDefsLength()):
    sig = fb_model.SignatureDefs(i)
    if sig is not None and _is_target_signature(
        _decode_bytes(sig.SignatureKey())
    ):
      return True
  return False


@contextlib.contextmanager
def _open_model_source(model_path: str) -> Iterator[_LoadedModelSource]:
  """Opens a `.tflite` or `.litertlm` file using zero-copy `mmap`."""
  file_size: int | None = None
  if os.path.isfile(model_path):
    file_size = int(os.path.getsize(model_path))

  with litertlm_core.open_file(model_path, "rb") as stream:
    magic = stream.read(8)
    is_litertlm = magic == litertlm_core.HEADER_MAGIC_BYTES

    if not is_litertlm:
      if hasattr(stream, "fileno"):
        with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as mm:
          with memoryview(mm) as view:
            fb_model = schema_fb.Model.GetRootAs(view, 0)
            yield _LoadedModelSource(
                fb_model=fb_model,
                is_litertlm=False,
                file_size_bytes=file_size,
                llm_metadata_max_num_tokens=None,
                raw_buffer=view,
            )
            return
      stream.seek(0)
      raw_buf = stream.read()
      fb_model = schema_fb.Model.GetRootAs(raw_buf, 0)
      yield _LoadedModelSource(
          fb_model=fb_model,
          is_litertlm=False,
          file_size_bytes=file_size,
          llm_metadata_max_num_tokens=None,
          raw_buffer=raw_buf,
      )
      return

    header = litertlm_peek.read_litertlm_header(model_path, io.StringIO())
    section_meta = header.SectionMetadata()
    num_sections = section_meta.ObjectsLength() if section_meta else 0

    max_num_tokens: int | None = None
    tflite_sections: list[tuple[str, int, int]] = []
    for idx in range(num_sections):
      sec = section_meta.Objects(idx) if section_meta is not None else None
      if sec is None:
        continue
      begin = int(sec.BeginOffset())
      end = int(sec.EndOffset())
      dtype = sec.DataType()
      if dtype == header_schema.AnySectionDataType.LlmMetadataProto:
        stream.seek(begin)
        llm_meta = llm_metadata_pb2.LlmMetadata()
        llm_meta.ParseFromString(stream.read(end - begin))
        max_num_tokens = int(llm_meta.max_num_tokens)
      elif dtype == header_schema.AnySectionDataType.TFLiteModel:
        tag = (litertlm_peek.get_model_type(sec) or "").strip().lower()
        tflite_sections.append((tag, begin, end))

    if not tflite_sections:
      raise ValueError(
          f"No TFLiteModel section found in .litertlm bundle: {model_path!r}."
      )

    # Prefer explicit prefill_decode tag, then untagged, then any section
    # containing decode/prefill* signatures.
    selected: tuple[str, int, int] | None = None
    for sec_info in tflite_sections:
      if sec_info[0] in _PREFILL_DECODE_TAGS:
        selected = sec_info
        break
    if selected is None:
      for sec_info in tflite_sections:
        if not sec_info[0]:
          selected = sec_info
          break
    if selected is None:
      for sec_info in tflite_sections:
        _, b, e = sec_info
        stream.seek(b)
        probe_model = schema_fb.Model.GetRootAs(stream.read(e - b), 0)
        if _model_has_target_signatures(probe_model):
          selected = sec_info
          break
    if selected is None:
      selected = tflite_sections[0]

    _, begin, end = selected
    sec_len = end - begin
    if sec_len <= 0:
      raise ValueError(
          f"Empty TFLiteModel section [{begin}, {end}) in {model_path!r}."
      )

    if hasattr(stream, "fileno"):
      page = mmap.ALLOCATIONGRANULARITY
      aligned = (begin // page) * page
      delta = begin - aligned
      with mmap.mmap(
          stream.fileno(),
          length=delta + sec_len,
          access=mmap.ACCESS_READ,
          offset=aligned,
      ) as mm:
        with memoryview(mm)[delta : delta + sec_len] as view:
          fb_model = schema_fb.Model.GetRootAs(view, 0)
          yield _LoadedModelSource(
              fb_model=fb_model,
              is_litertlm=True,
              file_size_bytes=file_size,
              llm_metadata_max_num_tokens=max_num_tokens,
              raw_buffer=view,
          )
          return

    stream.seek(begin)
    raw_sec = stream.read(sec_len)
    fb_model = schema_fb.Model.GetRootAs(raw_sec, 0)
    yield _LoadedModelSource(
        fb_model=fb_model,
        is_litertlm=True,
        file_size_bytes=file_size,
        llm_metadata_max_num_tokens=max_num_tokens,
        raw_buffer=raw_sec,
    )


def _extract_signature_op_sequences(
    fb_model: schema_fb.Model,
) -> dict[str, list[tuple[int, str]]]:
  """Extracts `{sig_key: [(builtin_code, composite_name), ...]}`."""
  opcodes = _resolve_opcodes(fb_model)
  sequences: dict[str, list[tuple[int, str]]] = {}
  for sig_idx in range(fb_model.SignatureDefsLength()):
    sig = fb_model.SignatureDefs(sig_idx)
    if sig is None:
      continue
    sig_key = _decode_bytes(sig.SignatureKey())
    if not _is_target_signature(sig_key):
      continue
    sg = fb_model.Subgraphs(int(sig.SubgraphIndex()))
    if sg is None:
      continue
    seq: list[tuple[int, str]] = []
    for op_idx in range(sg.OperatorsLength()):
      op = sg.Operators(op_idx)
      if op is None:
        continue
      bc = opcodes[int(op.OpcodeIndex())]
      cname, _ = _extract_composite_name_and_attrs(op, bc, parse_attrs=False)
      seq.append((bc, cname))
    sequences[sig_key] = seq
  return sequences


def _check_int8_kv_tensor(
    tensor: schema_fb.Tensor,
    *,
    expected_scale: float,
    opposite_scale: float,
    label: str,
    problems: list[str],
) -> None:
  """Verifies INT8, per-tensor, zp=0, and exact float32 scale on a KV tensor."""
  t_type = int(tensor.Type())
  if t_type != schema_fb.TensorType.INT8:
    problems.append(
        f"{label}: expected INT8 tensor, got {_tensor_type_name(t_type)}."
    )
    return
  q = tensor.Quantization()
  if q is None or int(q.ScaleLength()) == 0:
    problems.append(f"{label}: missing quantization parameters.")
    return
  if int(q.ScaleLength()) != 1:
    problems.append(
        f"{label}: expected per-tensor quantization (scale len 1), got"
        f" scale len {q.ScaleLength()}."
    )
    return
  if int(q.ZeroPointLength()) != 1 or int(q.ZeroPoint(0)) != 0:
    zps = [int(q.ZeroPoint(i)) for i in range(int(q.ZeroPointLength()))]
    problems.append(f"{label}: expected zero_point [0], got {zps}.")

  got_f32 = _to_float32(float(q.Scale(0)))
  exp_f32 = _to_float32(expected_scale)
  if got_f32 != exp_f32:
    opp_f32 = _to_float32(opposite_scale)
    swap_hint = (
        " (matches opposite K/V scale; possible K/V scale swap)"
        if got_f32 == opp_f32 and opp_f32 != exp_f32
        else ""
    )
    problems.append(
        f"{label}: scale mismatch got float32({got_f32!r}) != expected"
        f" float32({exp_f32!r}){swap_hint}."
    )


def _check_float32_unquantized(
    tensor: schema_fb.Tensor,
    *,
    label: str,
    problems: list[str],
) -> None:
  t_type = int(tensor.Type())
  if t_type != schema_fb.TensorType.FLOAT32:
    problems.append(
        f"{label}: expected FLOAT32, got {_tensor_type_name(t_type)}."
    )
  if not _is_unquantized(tensor):
    problems.append(f"{label}: expected unquantized tensor, found quantization.")


def _check_numeric_attr_rel(
    attrs: Mapping[str, Any],
    key: str,
    expected: float,
    *,
    opposite_expected: float | None = None,
    label: str,
    problems: list[str],
) -> None:
  """Verifies a FlexBuffer float attribute matches `expected` within 1e-6 rel."""
  if key not in attrs:
    problems.append(f"{label}: missing required attribute {key!r}.")
    return
  raw_val = attrs[key]
  if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
    problems.append(
        f"{label}: attribute {key!r} must be numeric, got {raw_val!r}."
    )
    return
  got = float(raw_val)
  if not math.isfinite(got):
    problems.append(f"{label}: attribute {key!r} is non-finite ({got!r}).")
    return
  tol = _ATTR_REL_TOL * max(abs(expected), 1e-12)
  if abs(got - expected) > tol:
    swap_hint = ""
    if opposite_expected is not None:
      opp_tol = _ATTR_REL_TOL * max(abs(opposite_expected), 1e-12)
      if (
          abs(got - opposite_expected) <= opp_tol
          and abs(expected - opposite_expected) > tol
      ):
        swap_hint = " (matches opposite K/V scale; possible K/V scale swap)"
    problems.append(
        f"{label}: attribute {key!r}={got!r} differs from expected"
        f" {expected!r} beyond relative tol {_ATTR_REL_TOL:g}{swap_hint}."
    )


def _load_optional_channel_scales(
    kv_scales_json: str,
) -> dict[int, tuple[tuple[float, ...], tuple[float, ...]]] | None:
  """Reads optional `channel_scales` from a calibration JSON file."""
  with open(kv_scales_json, "r", encoding="utf-8") as f:
    payload = json.load(f)
  if not isinstance(payload, Mapping):
    return None
  raw_cs = payload.get("channel_scales")
  if raw_cs is None:
    return None
  if not isinstance(raw_cs, Mapping) or not raw_cs:
    raise ValueError(
        f"'channel_scales' in {kv_scales_json!r} must be a non-empty object."
    )
  parsed: dict[int, tuple[tuple[float, ...], tuple[float, ...]]] = {}
  for layer_key, entry in raw_cs.items():
    layer_idx = int(layer_key)
    if not isinstance(entry, Mapping) or "k" not in entry or "v" not in entry:
      raise ValueError(
          f"'channel_scales[{layer_idx}]' in {kv_scales_json!r} must have 'k'"
          " and 'v' vectors."
      )
    k_raw = entry["k"]
    v_raw = entry["v"]
    if (
        not isinstance(k_raw, Sequence)
        or isinstance(k_raw, (str, bytes))
        or not isinstance(v_raw, Sequence)
        or isinstance(v_raw, (str, bytes))
        or not k_raw
        or len(k_raw) != len(v_raw)
    ):
      raise ValueError(
          f"'channel_scales[{layer_idx}]' in {kv_scales_json!r} must have"
          " non-empty equal-length 'k' and 'v' sequences."
      )
    k_vals = tuple(float(x) for x in k_raw)
    v_vals = tuple(float(x) for x in v_raw)
    for name, vec in (("k", k_vals), ("v", v_vals)):
      if any(not math.isfinite(x) or x <= 0.0 for x in vec):
        raise ValueError(
            f"'channel_scales[{layer_idx}].{name}' in {kv_scales_json!r} must"
            " contain only positive finite floats."
        )
    parsed[layer_idx] = (k_vals, v_vals)
  return parsed


def _inspect_float32_const_vector(
    fb_model: schema_fb.Model,
    tensor: schema_fb.Tensor,
    *,
    expected_values: Sequence[float],
    head_dim: int,
    label: str,
    problems: list[str],
    raw_buffer: bytes | memoryview | None = None,
) -> list[float] | None:
  """Verifies a FLOAT32 unquantized per-channel constant tensor and its values.

  The constant scales a tensor whose last axis is the `head_dim` channels of a
  cache head. It must hold one gain per channel and broadcast along that axis:
  its trailing dimension is `head_dim` and every leading dimension is 1. A
  `[head_dim, 1]` constant has as many elements, and scales along another axis.

  Args:
    fb_model: The model that owns `tensor` and its buffer.
    tensor: The constant operand of an equalization `MUL`.
    expected_values: The gains from the calibration JSON.
    head_dim: The number of channels `D` of the cache head.
    label: Prefix of the problems reported for this constant.
    problems: Receives the problems found.
    raw_buffer: The model bytes, to read a constant stored after the
      FlatBuffer.

  Returns:
    The values of the constant, or `None` if they were not read.
  """
  _check_float32_unquantized(tensor, label=label, problems=problems)
  expected_len = len(expected_values)
  shape = _tensor_shape(tensor)
  if not shape or shape[-1] != head_dim or any(dim != 1 for dim in shape[:-1]):
    problems.append(
        f"{label}: expected a per-channel vector with trailing dimension"
        f" D={head_dim} and only singleton leading dimensions, got shape"
        f" {shape}."
    )
    return None
  if expected_len != head_dim:
    # The caller reports a JSON vector that has no `head_dim` gains. Its values
    # cannot be compared with the constant.
    return None

  buf_idx = int(tensor.Buffer())
  if buf_idx <= 0 or buf_idx >= int(fb_model.BuffersLength()):
    problems.append(
        f"{label}: expected a constant tensor with buffer index > 0, got"
        f" buffer {buf_idx}."
    )
    return None
  buf = fb_model.Buffers(buf_idx)
  if buf is None:
    problems.append(f"{label}: missing buffer {buf_idx}.")
    return None

  data_len = int(buf.DataLength())
  expected_bytes = expected_len * 4
  raw: bytes | None = None
  storage_kind = "inline"
  if data_len > 0:
    if data_len != expected_bytes:
      problems.append(
          f"{label}: inline buffer has {data_len} bytes, expected"
          f" {expected_bytes} ({expected_len} float32 values)."
      )
      return None
    raw = bytes(int(buf.Data(j)) for j in range(data_len))
  else:
    ext_size = int(buf.Size())
    ext_offset = int(buf.Offset())
    if ext_size == 0 and ext_offset == 0:
      problems.append(
          f"{label}: constant buffer {buf_idx} is empty (neither inline data"
          " nor external offset/size)."
      )
      return None
    if ext_size > 0 and ext_size != expected_bytes:
      problems.append(
          f"{label}: external constant buffer {buf_idx} has size {ext_size},"
          f" expected {expected_bytes} bytes."
      )
      return None
    if raw_buffer is None:
      return None
    if (
        ext_offset <= 1
        or ext_size != expected_bytes
        or ext_offset + ext_size > len(raw_buffer)
    ):
      problems.append(
          f"{label}: constant buffer [{ext_offset},"
          f" {ext_offset + ext_size}) lies outside the model"
          f" ({len(raw_buffer)} bytes)."
      )
      return None
    raw = bytes(raw_buffer[ext_offset : ext_offset + ext_size])
    storage_kind = "appended"

  vals = list(struct.unpack(f"<{expected_len}f", raw))
  first_bad: tuple[int, float, float] | None = None
  max_abs_err = 0.0
  for idx, (got, exp) in enumerate(zip(vals, expected_values)):
    if not math.isfinite(got):
      first_bad = (idx, got, exp)
      break
    err = abs(got - exp)
    tol = max(_CHANNEL_SCALE_ABS_TOL, _CHANNEL_SCALE_REL_TOL * abs(exp))
    if err > tol:
      if first_bad is None:
        first_bad = (idx, got, exp)
      max_abs_err = max(max_abs_err, err)
  if first_bad is not None:
    idx, got, exp = first_bad
    problems.append(
        f"{label}: {storage_kind} constant differs from JSON at index {idx}:"
        f" got {got!r}, expected {exp!r} (max_abs_err={max_abs_err:.3e})."
    )
  return vals


def _inspect_signature(
    fb_model: schema_fb.Model,
    opcodes: Sequence[int],
    sig: schema_fb.SignatureDef,
    scales: Mapping[int, tuple[float, float]],
    *,
    channel_scales: Mapping[int, tuple[tuple[float, ...], tuple[float, ...]]]
    | None = None,
    expected_cache_length: int,
    ref_op_seq: Sequence[tuple[int, str]] | None,
    problems: list[str],
    raw_buffer: bytes | memoryview | None = None,
) -> SignatureReport:
  """Runs all AC-C3 / §2.1 checks on one signature's main subgraph."""
  sig_key = _decode_bytes(sig.SignatureKey())
  sg_idx = int(sig.SubgraphIndex())
  sg = fb_model.Subgraphs(sg_idx)
  if sg is None:
    problems.append(f"{sig_key}: missing subgraph index {sg_idx}.")
    return SignatureReport(signature_key=sig_key, subgraph_index=sg_idx)

  sig_inputs: dict[str, int] = {}
  for i in range(sig.InputsLength()):
    tm = sig.Inputs(i)
    if tm is not None:
      sig_inputs[_decode_bytes(tm.Name())] = int(tm.TensorIndex())

  sig_outputs: dict[str, int] = {}
  for i in range(sig.OutputsLength()):
    tm = sig.Outputs(i)
    if tm is not None:
      sig_outputs[_decode_bytes(tm.Name())] = int(tm.TensorIndex())

  sig_report = SignatureReport(
      signature_key=sig_key,
      subgraph_index=sg_idx,
      total_op_count=int(sg.OperatorsLength()),
  )

  # Without prefill logits (`prefill_logits=False`) a prefill signature has no
  # `logits` output, and nothing reads the attention output of the last layer
  # that owns a KV cache. Gemma 4 leaves that layer unfused there
  # (`is_q_dead_in_prefill` in `gemma4/patch.py`), and the converter removes
  # its attention. The cache write stays. A decode signature returns logits,
  # so it keeps every check.
  parsed_sig = _parse_target_signature(sig_key)
  unfused_last_layer: int | None = None
  if (
      parsed_sig is not None
      and parsed_sig[0] == "prefill"
      and _LOGITS_OUTPUT_NAME not in sig_outputs
  ):
    kv_layers = [
        int(match.group(1))
        for match in map(
            _KV_CACHE_K_NAME_RE.fullmatch, set(sig_inputs) | set(sig_outputs)
        )
        if match is not None
    ]
    if kv_layers:
      unfused_last_layer = max(kv_layers)

  # Count unique kv_cache_* signature tensors by dtype.
  all_kv_names = sorted(
      name
      for name in (set(sig_inputs) | set(sig_outputs))
      if name.startswith("kv_cache_")
  )
  for kv_name in all_kv_names:
    t_idx = (
        sig_inputs[kv_name] if kv_name in sig_inputs else sig_outputs[kv_name]
    )
    tensor = sg.Tensors(t_idx)
    if tensor is None:
      continue
    t_type = int(tensor.Type())
    if t_type == schema_fb.TensorType.INT8:
      sig_report.int8_kv_tensor_count += 1
    elif t_type == schema_fb.TensorType.FLOAT32:
      sig_report.float32_kv_tensor_count += 1

  expected_quant_names: set[str] = set()
  layer_cache_info: dict[
      int, tuple[int, int, int, int, int | None, int | None]
  ] = {}

  # Check 1: Every layer in `scales` has conforming INT8 K/V inputs & outputs.
  for layer_idx, (exp_scale_k, exp_scale_v) in sorted(scales.items()):
    k_name = f"kv_cache_k_{layer_idx}"
    v_name = f"kv_cache_v_{layer_idx}"
    expected_quant_names.add(k_name)
    expected_quant_names.add(v_name)

    k_in = sig_inputs.get(k_name)
    v_in = sig_inputs.get(v_name)
    k_out = sig_outputs.get(k_name)
    v_out = sig_outputs.get(v_name)
    missing = [
        desc
        for desc, idx in (
            (f"input {k_name}", k_in),
            (f"input {v_name}", v_in),
            (f"output {k_name}", k_out),
            (f"output {v_name}", v_out),
        )
        if idx is None
    ]
    if missing:
      problems.append(
          f"{sig_key} layer {layer_idx}: missing quantized KV signature"
          f" tensor(s): {', '.join(missing)}."
      )
      continue

    assert (
        k_in is not None
        and v_in is not None
        and k_out is not None
        and v_out is not None
    )
    t_k_in = sg.Tensors(k_in)
    t_v_in = sg.Tensors(v_in)
    t_k_out = sg.Tensors(k_out)
    t_v_out = sg.Tensors(v_out)
    assert (
        t_k_in is not None
        and t_v_in is not None
        and t_k_out is not None
        and t_v_out is not None
    )

    for desc, tensor, exp_s, opp_s in (
        (f"{sig_key} input {k_name}", t_k_in, exp_scale_k, exp_scale_v),
        (f"{sig_key} output {k_name}", t_k_out, exp_scale_k, exp_scale_v),
        (f"{sig_key} input {v_name}", t_v_in, exp_scale_v, exp_scale_k),
        (f"{sig_key} output {v_name}", t_v_out, exp_scale_v, exp_scale_k),
    ):
      _check_int8_kv_tensor(
          tensor,
          expected_scale=exp_s,
          opposite_scale=opp_s,
          label=desc,
          problems=problems,
      )

    k_in_shape = _tensor_shape(t_k_in)
    k_out_shape = _tensor_shape(t_k_out)
    v_in_shape = _tensor_shape(t_v_in)
    v_out_shape = _tensor_shape(t_v_out)
    layer_s: int | None = None
    # The channels `D` of the cache head, if K and V agree on it.
    layer_d: int | None = None
    if k_in_shape != k_out_shape:
      problems.append(
          f"{sig_key} layer {layer_idx}: {k_name} input shape {k_in_shape} !="
          f" output shape {k_out_shape}."
      )
    if v_in_shape != v_out_shape:
      problems.append(
          f"{sig_key} layer {layer_idx}: {v_name} input shape {v_in_shape} !="
          f" output shape {v_out_shape}."
      )
    if len(k_in_shape) != 4 or k_in_shape[0] != 1:
      problems.append(
          f"{sig_key} layer {layer_idx}: {k_name} expected shape [1,H,S,D], got"
          f" {k_in_shape}."
      )
    if len(v_in_shape) != 4 or v_in_shape[0] != 1:
      problems.append(
          f"{sig_key} layer {layer_idx}: {v_name} expected shape [1,H,D,S], got"
          f" {v_in_shape}."
      )
    if len(k_in_shape) == 4 and len(v_in_shape) == 4:
      _, h_k, s_k, d_k = k_in_shape
      _, h_v, d_v, s_v = v_in_shape
      if (h_k, d_k, s_k) != (h_v, d_v, s_v):
        problems.append(
            f"{sig_key} layer {layer_idx}: K shape {k_in_shape} ([1,H,S,D]) and"
            f" V shape {v_in_shape} ([1,H,D,S]) disagree on (H,D,S):"
            f" ({h_k},{d_k},{s_k}) != ({h_v},{d_v},{s_v})."
        )
      layer_s = s_k
      if d_k == d_v:
        layer_d = d_k
      sig_report.global_cache_lengths.add(s_k)
      if s_v != s_k:
        sig_report.global_cache_lengths.add(s_v)
      if expected_cache_length > 0:
        if s_k != expected_cache_length:
          problems.append(
              f"{sig_key} layer {layer_idx}: {k_name} cache length S={s_k} !="
              f" expected {expected_cache_length}."
          )
        if s_v != expected_cache_length:
          problems.append(
              f"{sig_key} layer {layer_idx}: {v_name} cache length S={s_v} !="
              f" expected {expected_cache_length}."
          )

    layer_cache_info[layer_idx] = (k_in, v_in, k_out, v_out, layer_s, layer_d)

  # Check 2: Every other kv_cache_* signature tensor is FLOAT32 unquantized.
  for direction, mapping in (("input", sig_inputs), ("output", sig_outputs)):
    for name, t_idx in sorted(mapping.items()):
      if not name.startswith("kv_cache_") or name in expected_quant_names:
        continue
      tensor = sg.Tensors(t_idx)
      if tensor is None:
        problems.append(
            f"{sig_key} {direction} {name}: invalid tensor index {t_idx}."
        )
        continue
      _check_float32_unquantized(
          tensor,
          label=f"{sig_key} non-quantized {direction} {name}",
          problems=problems,
      )

  # Scan main subgraph ops: collect composites, op sequence, and Check 4.
  cache_update_ops: list[_ParsedCompositeOp] = []
  sdpa_ops: list[_ParsedCompositeOp] = []
  op_sequence: list[tuple[int, str]] = []
  producer_of: dict[int, _ParsedOp] = {}
  consumers_of: dict[int, list[_ParsedOp]] = collections.defaultdict(list)

  for op_idx in range(sg.OperatorsLength()):
    op = sg.Operators(op_idx)
    if op is None:
      continue
    bc = opcodes[int(op.OpcodeIndex())]
    cname, attrs = _extract_composite_name_and_attrs(op, bc, parse_attrs=True)
    op_sequence.append((bc, cname))
    op_inputs = tuple(int(op.Inputs(j)) for j in range(op.InputsLength()))
    op_outputs = tuple(int(op.Outputs(j)) for j in range(op.OutputsLength()))
    parsed_op = _ParsedOp(
        op_index=op_idx,
        builtin_code=bc,
        composite_name=cname,
        inputs=op_inputs,
        outputs=op_outputs,
    )
    for out_idx in op_outputs:
      if out_idx >= 0:
        producer_of[out_idx] = parsed_op
    for in_idx in op_inputs:
      if in_idx >= 0:
        consumers_of[in_idx].append(parsed_op)

    if bc == schema_fb.BuiltinOperator.QUANTIZE:
      sig_report.quantize_op_count += 1
      problems.append(
          f"{sig_key}: unexpected QUANTIZE op at main subgraph op index"
          f" {op_idx}."
      )
    elif bc == schema_fb.BuiltinOperator.DEQUANTIZE:
      sig_report.dequantize_op_count += 1
      problems.append(
          f"{sig_key}: unexpected DEQUANTIZE op at main subgraph op index"
          f" {op_idx}."
      )

    if cname in (_CACHE_UPDATE_COMPOSITE, _SDPA_TRANSPOSED_COMPOSITE):
      parsed = _ParsedCompositeOp(
          op_index=op_idx,
          name=cname,
          inputs=op_inputs,
          outputs=op_outputs,
          attrs=attrs,
      )
      if cname == _CACHE_UPDATE_COMPOSITE:
        cache_update_ops.append(parsed)
      else:
        sdpa_ops.append(parsed)

  sig_report.cache_update_op_count = len(cache_update_ops)
  sig_report.sdpa_transposed_op_count = len(sdpa_ops)
  eq_mul_op_indices: set[int] = set()

  # Check 3: Per-global-layer odml.cache_update & odml.sdpa_transposed wiring.
  for layer_idx, (k_in, v_in, k_out, v_out, layer_s, layer_d) in sorted(
      layer_cache_info.items()
  ):
    exp_scale_k, exp_scale_v = scales[layer_idx]
    layer_label = f"{sig_key} layer {layer_idx}"

    # 3a. Exactly one odml.cache_update with inputs[3:5] == (k_in, v_in) and
    # outputs == (k_out, v_out).
    matching_updates = [
        op
        for op in cache_update_ops
        if len(op.inputs) >= 5 and op.inputs[3:5] == (k_in, v_in)
    ]
    if len(matching_updates) != 1:
      problems.append(
          f"{layer_label}: expected exactly 1 {_CACHE_UPDATE_COMPOSITE} with"
          f" inputs[3:5]=({k_in}, {v_in}), found {len(matching_updates)}."
      )
    else:
      upd = matching_updates[0]
      if upd.outputs != (k_out, v_out):
        problems.append(
            f"{layer_label}: {_CACHE_UPDATE_COMPOSITE} (op {upd.op_index})"
            f" outputs={upd.outputs} != expected ({k_out}, {v_out})."
        )
      if upd.inputs[0] == upd.inputs[1]:
        problems.append(
            f"{layer_label}: {_CACHE_UPDATE_COMPOSITE} (op {upd.op_index})"
            " takes one tensor as input[0] (new K) and as input[1] (new V)."
        )
      for slot_name, t_idx in (
          ("input[0] (new K)", upd.inputs[0]),
          ("input[1] (new V)", upd.inputs[1]),
      ):
        t = sg.Tensors(t_idx) if t_idx >= 0 else None
        if t is None:
          problems.append(
              f"{layer_label}: {_CACHE_UPDATE_COMPOSITE} {slot_name} invalid"
              f" tensor index {t_idx}."
          )
        else:
          _check_float32_unquantized(
              t,
              label=f"{layer_label} {_CACHE_UPDATE_COMPOSITE} {slot_name}",
              problems=problems,
          )
      if "scale_k" in upd.attrs:
        _check_numeric_attr_rel(
            upd.attrs,
            "scale_k",
            exp_scale_k,
            opposite_expected=exp_scale_v,
            label=f"{layer_label} {_CACHE_UPDATE_COMPOSITE}",
            problems=problems,
        )
      if "scale_v" in upd.attrs:
        _check_numeric_attr_rel(
            upd.attrs,
            "scale_v",
            exp_scale_v,
            opposite_expected=exp_scale_k,
            label=f"{layer_label} {_CACHE_UPDATE_COMPOSITE}",
            problems=problems,
        )

    # 3b. Exactly one odml.sdpa_transposed reading those same (k_out, v_out)
    # tensor indices as inputs[1:3].
    matching_sdpas = [
        op
        for op in sdpa_ops
        if len(op.inputs) >= 3 and op.inputs[1:3] == (k_out, v_out)
    ]
    # Cache-only: no attention reads any cache tensor of the layer. An
    # attention that reads one of them is checked like every other.
    is_cache_only = layer_idx == unfused_last_layer and not any(
        cache_idx in op.inputs
        for op in sdpa_ops
        for cache_idx in (k_in, v_in, k_out, v_out)
    )
    if is_cache_only:
      sig_report.cache_only_layers.append(layer_idx)
    elif len(matching_sdpas) != 1:
      problems.append(
          f"{layer_label}: expected exactly 1 {_SDPA_TRANSPOSED_COMPOSITE} with"
          f" inputs[1:3]=({k_out}, {v_out}) (same tensors as cache_update"
          f" outputs), found {len(matching_sdpas)}."
      )
    else:
      sdpa = matching_sdpas[0]
      sdpa_label = f"{layer_label} {_SDPA_TRANSPOSED_COMPOSITE}"
      if len(sdpa.inputs) < 4:
        problems.append(
            f"{sdpa_label}: expected >= 4 inputs, got {len(sdpa.inputs)}."
        )
      else:
        q_idx = sdpa.inputs[0]
        q_tensor = sg.Tensors(q_idx) if q_idx >= 0 else None
        if q_tensor is None:
          problems.append(
              f"{sdpa_label}: invalid query tensor index {q_idx}."
          )
        else:
          _check_float32_unquantized(
              q_tensor,
              label=f"{sdpa_label} input[0] (query)",
              problems=problems,
          )

        mask_idx = sdpa.inputs[3]
        mask_tensor = sg.Tensors(mask_idx) if mask_idx >= 0 else None
        if mask_tensor is None:
          problems.append(
              f"{sdpa_label}: invalid mask tensor index {mask_idx}."
          )
        else:
          mask_type = int(mask_tensor.Type())
          if mask_type != schema_fb.TensorType.BOOL:
            problems.append(
                f"{sdpa_label} input[3] (mask): expected BOOL, got"
                f" {_tensor_type_name(mask_type)}."
            )
          mask_shape = _tensor_shape(mask_tensor)
          target_s = (
              expected_cache_length if expected_cache_length > 0 else layer_s
          )
          if not mask_shape:
            problems.append(
                f"{sdpa_label} input[3] (mask): expected non-scalar shape with"
                f" last dim S={target_s}, got {mask_shape}."
            )
          elif target_s is not None and mask_shape[-1] != target_s:
            problems.append(
                f"{sdpa_label} input[3] (mask): last dim {mask_shape[-1]} !="
                f" cache length S={target_s} (shape={mask_shape})."
            )

      # FlexBuffer composite attributes on odml.sdpa_transposed.
      attrs = sdpa.attrs
      for attr_key, expected_idx in (("k_ts_idx", 2), ("v_ts_idx", 3)):
        val = attrs.get(attr_key)
        if isinstance(val, bool) or val != expected_idx:
          problems.append(
              f"{sdpa_label}: expected {attr_key}=={expected_idx}, got {val!r}."
          )
      _check_numeric_attr_rel(
          attrs,
          "scale_k",
          exp_scale_k,
          opposite_expected=exp_scale_v,
          label=sdpa_label,
          problems=problems,
      )
      _check_numeric_attr_rel(
          attrs,
          "scale_v",
          exp_scale_v,
          opposite_expected=exp_scale_k,
          label=sdpa_label,
          problems=problems,
      )
      if "softcap" in attrs:
        problems.append(
            f"{sdpa_label}: unexpected 'softcap' attribute"
            f" ({attrs['softcap']!r})."
        )
      if "scale" in attrs:
        scale_val = attrs["scale"]
        if (
            isinstance(scale_val, bool)
            or not isinstance(scale_val, (int, float))
            or abs(float(scale_val) - 1.0) > _ATTR_REL_TOL
        ):
          problems.append(
              f"{sdpa_label}: expected 'scale' absent or 1.0, got"
              f" {scale_val!r}."
          )

    # 3c. Equalized mode: verify V-write MUL (odml.qkv_norm_rope output 2 ->
    # MUL -> odml.cache_update input 1) and V-output MUL (odml.sdpa_transposed
    # output -> MUL), FLOAT32 constants with one gain per channel of the cache
    # head on the last axis, inline value match, and reciprocal product == 1.
    if channel_scales is not None and layer_idx in channel_scales:
      m_k, m_v = channel_scales[layer_idx]
      # The JSON has one gain per channel of the cache head. A shorter vector
      # can match a constant of its own length that scales along another axis,
      # or one value that scales every channel.
      if layer_d is not None:
        for gain_name, gains in (("k", m_k), ("v", m_v)):
          if len(gains) != layer_d:
            problems.append(
                f"{layer_label}: channel_scales '{gain_name}' has"
                f" {len(gains)} elements, expected the cache head dimension"
                f" D={layer_d}."
            )
      # Without valid cache shapes, reported above, the JSON length stands in.
      const_dim = layer_d if layer_d is not None else len(m_v)
      inv_m_v = [1.0 / val for val in m_v]
      inv_const_vals: list[float] | None = None
      out_const_vals: list[float] | None = None

      if len(matching_updates) == 1:
        upd = matching_updates[0]
        v_new_idx = upd.inputs[1]
        v_prod = producer_of.get(v_new_idx)
        if (
            v_prod is None
            or v_prod.builtin_code != schema_fb.BuiltinOperator.MUL
            or len(v_prod.inputs) != 2
        ):
          got_desc = (
              _format_op_label(v_prod.builtin_code, v_prod.composite_name)
              if v_prod is not None
              else "graph input/constant"
          )
          problems.append(
              f"{layer_label}: expected MUL feeding"
              f" {_CACHE_UPDATE_COMPOSITE} input[1] (new V), got {got_desc}."
          )
        else:
          # The new V must not be the new K, the tensor of input 0. In an
          # unfused layer K is no output of `odml.qkv_norm_rope`, so the check
          # of those outputs below does not see it.
          if upd.inputs[0] in v_prod.inputs:
            problems.append(
                f"{layer_label}: MUL (op {v_prod.op_index}) feeding"
                f" {_CACHE_UPDATE_COMPOSITE} input[1] (new V) takes the tensor"
                " of input[0] (new K)."
            )
          has_qkv_norm_rope = any(
              p.composite_name == _QKV_NORM_ROPE_COMPOSITE
              for p in producer_of.values()
          )
          # A fused layer takes its V from `odml.qkv_norm_rope` output 2.
          qnr_act_idx: int | None = None
          k_qnr = producer_of.get(upd.inputs[0])
          if (
              k_qnr is not None
              and k_qnr.composite_name != _QKV_NORM_ROPE_COMPOSITE
          ):
            k_qnr = None
          if k_qnr is not None:
            # The new K is an output of an `odml.qkv_norm_rope`, so the new V
            # is output 2 of that same op. Output 2 of the op of another layer
            # holds the values of that layer.
            if len(k_qnr.outputs) >= 3 and k_qnr.outputs[2] in v_prod.inputs:
              qnr_act_idx = k_qnr.outputs[2]
          else:
            for in_idx in v_prod.inputs:
              in_prod = producer_of.get(in_idx)
              if (
                  in_prod is not None
                  and in_prod.composite_name == _QKV_NORM_ROPE_COMPOSITE
                  and len(in_prod.outputs) >= 3
                  and in_prod.outputs[2] == in_idx
              ):
                qnr_act_idx = in_idx
                break
          c_inv_idx: int | None = None
          # Whether the constant of the V-write MUL is its operand with a
          # buffer, and not the one next to an `odml.qkv_norm_rope` output.
          find_constant_operand = False
          if qnr_act_idx is not None:
            c_inv_idx = v_prod.inputs[1 - v_prod.inputs.index(qnr_act_idx)]
            qnr_v_muls = [
                c
                for c in consumers_of.get(qnr_act_idx, ())
                if c.builtin_code == schema_fb.BuiltinOperator.MUL
            ]
            if len(qnr_v_muls) != 1:
              problems.append(
                  f"{layer_label}: expected exactly 1 MUL consuming"
                  f" {_QKV_NORM_ROPE_COMPOSITE} output[2], found"
                  f" {len(qnr_v_muls)}."
              )
          elif k_qnr is not None:
            # A fused layer whose V-write MUL takes something else, such as the
            # V that another layer writes. That holds for the last KV layer of
            # a prefill signature without logits too, if it is fused. The
            # constant is still checked, and the MUL still counts as an
            # equalization MUL in the comparison with the reference.
            problems.append(
                f"{layer_label}: MUL (op {v_prod.op_index}) feeding"
                f" {_CACHE_UPDATE_COMPOSITE} input[1] does not take"
                f" {_QKV_NORM_ROPE_COMPOSITE} output[2] of the op (op"
                f" {k_qnr.op_index}) that produces input[0] (new K)."
            )
            find_constant_operand = True
          elif has_qkv_norm_rope and (
              layer_idx != unfused_last_layer
              or any(
                  in_prod is not None
                  and in_prod.composite_name == _QKV_NORM_ROPE_COMPOSITE
                  for in_prod in map(producer_of.get, v_prod.inputs)
              )
          ):
            # A layer of a fused export whose V-write MUL takes no output 2 of
            # an `odml.qkv_norm_rope`. Only the last KV layer of a prefill
            # signature without logits can be unfused in such an export, and
            # its V-write MUL then takes no output of such an op.
            problems.append(
                f"{layer_label}: MUL (op {v_prod.op_index}) feeding"
                f" {_CACHE_UPDATE_COMPOSITE} input[1] does not take"
                f" {_QKV_NORM_ROPE_COMPOSITE} output[2] as an input."
            )
          else:
            # An unfused layer: every layer of an export with
            # `use_qkv_norm_rope_composite=False`, and the last KV layer of a
            # prefill signature without logits in every export. Neither its K
            # nor its V is an output of `odml.qkv_norm_rope`.
            find_constant_operand = True
          if find_constant_operand:
            for in_idx in v_prod.inputs:
              cand_t = sg.Tensors(in_idx) if in_idx >= 0 else None
              if cand_t is not None and int(cand_t.Buffer()) > 0:
                c_inv_idx = in_idx
                break
            if c_inv_idx is None:
              problems.append(
                  f"{layer_label}: MUL (op {v_prod.op_index}) feeding"
                  f" {_CACHE_UPDATE_COMPOSITE} input[1] has no constant"
                  " tensor operand."
              )
          if c_inv_idx is not None:
            eq_mul_op_indices.add(v_prod.op_index)
            c_inv_tensor = sg.Tensors(c_inv_idx) if c_inv_idx >= 0 else None
            if c_inv_tensor is None:
              problems.append(
                  f"{layer_label}: V-write MUL constant tensor index"
                  f" {c_inv_idx} is invalid."
              )
            else:
              inv_const_vals = _inspect_float32_const_vector(
                  fb_model,
                  c_inv_tensor,
                  expected_values=inv_m_v,
                  head_dim=const_dim,
                  label=f"{layer_label} V-write MUL constant (1/m_v)",
                  problems=problems,
                  raw_buffer=raw_buffer,
              )

      if len(matching_sdpas) == 1:
        sdpa = matching_sdpas[0]
        if not sdpa.outputs:
          problems.append(
              f"{layer_label}: {_SDPA_TRANSPOSED_COMPOSITE} has no outputs."
          )
        else:
          sdpa_out_idx = sdpa.outputs[0]
          sdpa_consumers = consumers_of.get(sdpa_out_idx, [])
          sdpa_mul_consumers = [
              c
              for c in sdpa_consumers
              if c.builtin_code == schema_fb.BuiltinOperator.MUL
              and len(c.inputs) == 2
          ]
          if len(sdpa_mul_consumers) != 1:
            problems.append(
                f"{layer_label}: expected exactly 1 MUL on"
                f" {_SDPA_TRANSPOSED_COMPOSITE} output, found"
                f" {len(sdpa_mul_consumers)}."
            )
          else:
            v_out_mul = sdpa_mul_consumers[0]
            eq_mul_op_indices.add(v_out_mul.op_index)
            c_out_idx = (
                v_out_mul.inputs[1]
                if v_out_mul.inputs[0] == sdpa_out_idx
                else v_out_mul.inputs[0]
            )
            c_out_tensor = sg.Tensors(c_out_idx) if c_out_idx >= 0 else None
            if c_out_tensor is None:
              problems.append(
                  f"{layer_label}: V-output MUL constant tensor index"
                  f" {c_out_idx} is invalid."
              )
            else:
              out_const_vals = _inspect_float32_const_vector(
                  fb_model,
                  c_out_tensor,
                  expected_values=m_v,
                  head_dim=const_dim,
                  label=f"{layer_label} V-output MUL constant (m_v)",
                  problems=problems,
                  raw_buffer=raw_buffer,
              )

      if inv_const_vals is not None and out_const_vals is not None:
        max_prod_err = 0.0
        first_prod_bad: tuple[int, float] | None = None
        for idx, (inv_v, out_v) in enumerate(
            zip(inv_const_vals, out_const_vals)
        ):
          prod = inv_v * out_v
          err = abs(prod - 1.0)
          if err > _UNIT_PRODUCT_TOL:
            if first_prod_bad is None:
              first_prod_bad = (idx, prod)
            max_prod_err = max(max_prod_err, err)
        if first_prod_bad is not None:
          idx, prod = first_prod_bad
          problems.append(
              f"{layer_label}: inline V equalization constants do not multiply"
              f" to 1 at index {idx}: got {prod!r}"
              f" (max_err={max_prod_err:.3e})."
          )

  sig_report.equalization_mul_op_count = len(eq_mul_op_indices)
  # An equalized layer has a V-write MUL and a V-output MUL. A cache-only layer
  # has no attention output to scale, so it has the V-write MUL alone.
  expected_eq_muls = 2 * len(scales) - len(sig_report.cache_only_layers)

  # Check 5: Optional reference model op-sequence comparison.
  if ref_op_seq is not None:
    sig_report.reference_total_op_count = len(ref_op_seq)
    if channel_scales is not None:
      compared_op_seq = [
          entry
          for idx, entry in enumerate(op_sequence)
          if idx not in eq_mul_op_indices
      ]
      identical = (
          compared_op_seq == list(ref_op_seq)
          and len(eq_mul_op_indices) == expected_eq_muls
      )
    else:
      compared_op_seq = op_sequence
      identical = compared_op_seq == list(ref_op_seq)
    sig_report.reference_op_sequence_identical = identical
    if not identical:
      model_hist = collections.Counter(
          _format_op_label(bc, cname) for bc, cname in compared_op_seq
      )
      ref_hist = collections.Counter(
          _format_op_label(bc, cname) for bc, cname in ref_op_seq
      )
      all_labels = sorted(set(model_hist) | set(ref_hist))
      diff_parts: list[str] = []
      for label in all_labels:
        m_cnt = model_hist[label]
        r_cnt = ref_hist[label]
        if m_cnt != r_cnt:
          delta = m_cnt - r_cnt
          sig_report.reference_op_histogram_diff[label] = (m_cnt, r_cnt, delta)
          diff_parts.append(f"{label}: {m_cnt} vs ref {r_cnt} ({delta:+d})")
      eq_note = (
          f" after removing {len(eq_mul_op_indices)} equalization MULs"
          if channel_scales is not None
          else ""
      )
      if diff_parts:
        problems.append(
            f"{sig_key}: main-subgraph op sequence{eq_note} differs from"
            f" reference (model={len(op_sequence)}, ref={len(ref_op_seq)});"
            f" histogram diff: {'; '.join(diff_parts)}."
        )
      elif (
          channel_scales is not None
          and len(eq_mul_op_indices) != expected_eq_muls
      ):
        problems.append(
            f"{sig_key}: expected {expected_eq_muls} equalization MUL ops,"
            f" verified {len(eq_mul_op_indices)}."
        )
      else:
        first_diff = next(
            (
                i
                for i, (a, b) in enumerate(zip(compared_op_seq, ref_op_seq))
                if a != b
            ),
            min(len(compared_op_seq), len(ref_op_seq)),
        )
        m_lbl = _format_op_label(*compared_op_seq[first_diff])
        r_lbl = _format_op_label(*ref_op_seq[first_diff])
        problems.append(
            f"{sig_key}: main-subgraph op sequence order{eq_note} differs from"
            f" reference (identical histogram of {len(compared_op_seq)} ops;"
            f" first diff at op {first_diff}: model={m_lbl} vs ref={r_lbl})."
        )

  return sig_report


def inspect_kv_int8_export(
    model_path: str,
    *,
    kv_scales_json: str | None = None,
    kv_percentile: str = "p99_99",
    scales: Mapping[int, tuple[float, float]] | None = None,
    channel_scales: Mapping[int, tuple[Sequence[float], Sequence[float]]]
    | None = None,
    expected_cache_length: int = 0,
    expected_max_num_tokens: int = 0,
    reference_model_path: str = "",
) -> ExportInspectionReport:
  """Inspects an exported INT8-KV `.tflite` or `.litertlm` model."""
  if (kv_scales_json is None) == (scales is None):
    raise ValueError(
        "Provide exactly one of `kv_scales_json` or `scales`."
    )
  resolved_channel_scales: (
      dict[int, tuple[tuple[float, ...], tuple[float, ...]]] | None
  ) = None
  if kv_scales_json is not None:
    resolved_scales = kv_cache_config.load_kv_cache_scales(
        kv_scales_json, percentile=kv_percentile
    )
    resolved_channel_scales = _load_optional_channel_scales(kv_scales_json)
  else:
    assert scales is not None
    resolved_scales = {
        int(k): (
            kv_cache_config.validate_kv_scale(sk, f"layer {k} k_scale"),
            kv_cache_config.validate_kv_scale(sv, f"layer {k} v_scale"),
        )
        for k, (sk, sv) in scales.items()
    }
    if not resolved_scales:
      raise ValueError("`scales` mapping must be non-empty.")
    if channel_scales is not None:
      resolved_channel_scales = {
          int(k): (tuple(float(x) for x in mk), tuple(float(x) for x in mv))
          for k, (mk, mv) in channel_scales.items()
      }

  pre_problems: list[str] = []
  if resolved_channel_scales is not None:
    if set(resolved_channel_scales) != set(resolved_scales):
      raise ValueError(
          f"`channel_scales` layer set {sorted(resolved_channel_scales)}"
          f" differs from `scales` layer set {sorted(resolved_scales)}."
      )
    exp_eq_f32 = _to_float32(_EQUALIZED_INT8_SCALE)
    for layer_idx, (sk, sv) in sorted(resolved_scales.items()):
      if _to_float32(sk) != exp_eq_f32 or _to_float32(sv) != exp_eq_f32:
        pre_problems.append(
            f"Equalized JSON layer {layer_idx}: expected INT8 scales"
            f" float32(1/127)={exp_eq_f32!r}, got"
            f" ({_to_float32(sk)!r}, {_to_float32(sv)!r})."
        )
    resolved_scales = {
        layer_idx: (_EQUALIZED_INT8_SCALE, _EQUALIZED_INT8_SCALE)
        for layer_idx in resolved_scales
    }

  ref_sequences: dict[str, list[tuple[int, str]]] | None = None
  if reference_model_path:
    with _open_model_source(reference_model_path) as ref_src:
      ref_sequences = _extract_signature_op_sequences(ref_src.fb_model)

  with _open_model_source(model_path) as src:
    report = ExportInspectionReport(
        model_path=model_path,
        is_litertlm=src.is_litertlm,
        file_size_bytes=src.file_size_bytes,
        llm_metadata_max_num_tokens=src.llm_metadata_max_num_tokens,
        equalized=resolved_channel_scales is not None,
        checked_layers=sorted(resolved_scales.keys()),
        problems=list(pre_problems),
    )

    if expected_max_num_tokens > 0:
      if not src.is_litertlm:
        report.problems.append(
            "--expected_max_num_tokens was requested, but input is a standalone"
            " .tflite file without LlmMetadata."
        )
      elif src.llm_metadata_max_num_tokens is None:
        report.problems.append(
            "Missing LlmMetadataProto section in .litertlm bundle."
        )
      elif src.llm_metadata_max_num_tokens != expected_max_num_tokens:
        report.problems.append(
            f"LlmMetadata.max_num_tokens={src.llm_metadata_max_num_tokens} !="
            f" expected {expected_max_num_tokens}."
        )

    fb_model = src.fb_model
    opcodes = _resolve_opcodes(fb_model)

    target_sigs: list[tuple[str, str, int | None, Any]] = []
    bucket_kinds: dict[int | None, dict[str, list[str]]] = {}
    for sig_idx in range(fb_model.SignatureDefsLength()):
      sig = fb_model.SignatureDefs(sig_idx)
      if sig is None:
        continue
      sig_key = _decode_bytes(sig.SignatureKey())
      parsed_sig = _parse_target_signature(sig_key)
      if parsed_sig is None:
        continue
      sig_kind, bucket_len = parsed_sig
      target_sigs.append((sig_key, sig_kind, bucket_len, sig))
      if bucket_len not in bucket_kinds:
        bucket_kinds[bucket_len] = {"decode": [], "prefill": []}
      bucket_kinds[bucket_len][sig_kind].append(sig_key)

    numeric_buckets = [b for b in bucket_kinds if b is not None]
    max_numeric_bucket = max(numeric_buckets) if numeric_buckets else None
    has_multiple_buckets = len(bucket_kinds) > 1
    bucket_observed_s: dict[int | None, dict[str, set[int]]] = {
        b: {} for b in bucket_kinds
    }

    for sig_key, _, bucket_len, sig in target_sigs:
      ref_seq: list[tuple[int, str]] | None = None
      if ref_sequences is not None:
        if sig_key in ref_sequences:
          ref_seq = ref_sequences[sig_key]
        else:
          report.problems.append(
              f"Signature {sig_key!r} is missing from reference model"
              f" {reference_model_path!r}."
          )

      if expected_cache_length > 0:
        if (
            not has_multiple_buckets
            or bucket_len is None
            or bucket_len == max_numeric_bucket
        ):
          sig_expected_cache_length = expected_cache_length
        else:
          sig_expected_cache_length = 0
      else:
        sig_expected_cache_length = 0

      sig_rep = _inspect_signature(
          fb_model,
          opcodes,
          sig,
          resolved_scales,
          channel_scales=resolved_channel_scales,
          expected_cache_length=sig_expected_cache_length,
          ref_op_seq=ref_seq,
          problems=report.problems,
          raw_buffer=src.raw_buffer,
      )
      report.signatures[sig_key] = sig_rep
      bucket_observed_s[bucket_len][sig_key] = set(sig_rep.global_cache_lengths)
      if bucket_len is not None:
        for s_val in sorted(sig_rep.global_cache_lengths):
          if s_val < bucket_len:
            report.problems.append(
                f"{sig_key}: global cache length S={s_val} is smaller than"
                f" bucket cache length {bucket_len}."
            )

    if not report.signatures:
      report.problems.append(
          "No 'decode', 'decode_cache_*', or 'prefill*' signatures found in"
          " model."
      )
    else:
      for bucket_len, kinds in sorted(
          bucket_kinds.items(), key=lambda kv: (-1 if kv[0] is None else kv[0])
      ):
        if not kinds["decode"]:
          if bucket_len is None:
            report.problems.append(
                "Missing 'decode' signature counterpart for prefill"
                f" signature(s): {sorted(kinds['prefill'])}."
            )
          else:
            report.problems.append(
                f"Missing 'decode_cache_{bucket_len}' signature counterpart"
                f" for cache bucket {bucket_len} prefill signature(s):"
                f" {sorted(kinds['prefill'])}."
            )
        if not kinds["prefill"]:
          if bucket_len is None:
            report.problems.append(
                "Missing 'prefill*' signature counterpart for 'decode'"
                " signature."
            )
          else:
            report.problems.append(
                f"Missing 'prefill*_cache_{bucket_len}' signature counterpart"
                f" for 'decode_cache_{bucket_len}'."
            )
        distinct_s: set[int] = set()
        for s_vals in bucket_observed_s[bucket_len].values():
          distinct_s.update(s_vals)
        if len(distinct_s) > 1:
          bucket_desc = (
              "default bucket"
              if bucket_len is None
              else f"cache bucket {bucket_len}"
          )
          per_sig = ", ".join(
              f"{k}={sorted(v)}"
              for k, v in sorted(bucket_observed_s[bucket_len].items())
          )
          report.problems.append(
              f"Inconsistent global cache lengths within {bucket_desc}:"
              f" {per_sig}."
          )

    if ref_sequences is not None:
      for ref_sig_key in sorted(ref_sequences):
        if ref_sig_key not in report.signatures:
          report.problems.append(
              f"Reference signature {ref_sig_key!r} is missing from model"
              f" {model_path!r}."
          )

  return report


def main(argv: Sequence[str]) -> None:
  if len(argv) > 1:
    raise app.UsageError(f"Unexpected positional arguments: {argv[1:]}")
  report = inspect_kv_int8_export(
      model_path=_CLI_FLAGS["model"].value,
      kv_scales_json=_CLI_FLAGS["kv_scales_json"].value,
      kv_percentile=_CLI_FLAGS["kv_percentile"].value,
      expected_cache_length=_CLI_FLAGS["expected_cache_length"].value,
      expected_max_num_tokens=_CLI_FLAGS["expected_max_num_tokens"].value,
      reference_model_path=_CLI_FLAGS["reference_model"].value,
  )
  print(report.format_report())
  if report.problems:
    sys.exit(1)


if __name__ == "__main__":
  _CLI_FLAGS.update(_define_cli_flags())
  app.run(main)
