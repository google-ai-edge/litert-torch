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
"""Structural checks of an exported NemoChonk prefill/decode graph.

Every signature of the exported `.tflite` must hold, in order, the marker ops
of the model: the NemoChonk composites, the reused `odml.short_conv_step`,
`odml.cache_update` and `odml.rms_norm`, the router `TOPK_V2`, and the `moe`
custom op. `check_graph` compares that sequence, the composite attributes and
the operand shapes with what the config implies, and proves by dataflow that
each MoE router runs on the streams as they were before the block's mixer.
`check_bank` checks the routed expert bank of a bundle: the external buffers,
their alignment in the container, the tensors the `moe` ops read, the metadata
entry, and the record bytes against the checkpoint.

The checks return a list of problems (empty when the graph is as expected).
"""

from collections.abc import Mapping, Sequence
import dataclasses
import io
import json
import math
from typing import Any

from flatbuffers import flexbuffers
from litert_torch.generative.export_hf.model_ext.nemochonk import config as config_lib
from litert_torch.generative.export_hf.model_ext.nemochonk import extension as extension_lib
from litert_torch.generative.export_hf.model_ext.nemochonk import patch

from litert_lm_builder import litertlm_core
from litert_lm_builder import litertlm_peek
from tensorflow.lite.python import schema_py_generated as schema  # pylint: disable=g-direct-tensorflow-import

MOE_MARKER = "CUSTOM:moe"
LUT_MOE_MARKER = "CUSTOM:odml.lut_moe"
TOPK_MARKER = "TOPK_V2"
SHORT_CONV_STEP = "odml.short_conv_step"
CACHE_UPDATE = "odml.cache_update"
RMS_NORM = "odml.rms_norm"

_FLOAT32 = schema.TensorType.FLOAT32
_INT32 = schema.TensorType.INT32
_UINT8 = schema.TensorType.UINT8

# Roles of the marker ops inside a block.
SHORTCUT_READ = "shortcut_read"
ROUTER_TOPK = "router_topk"
MIXER_READ = "mixer_read"
CONV = "conv"
GDP = "gdp"
INDEXER = "indexer"
KV_UPDATE = "kv_update"
ATTENTION = "attention"
MIXER_WRITE = "mixer_write"
FFN_READ = "ffn_read"
DENSE_ACTIVATION = "dense_activation"
ROUTED_EXPERTS = "routed_experts"
ROUTED_NORM = "routed_norm"
SHARED_ACTIVATION = "shared_activation"
FFN_WRITE = "ffn_write"
FINAL_READ = "final_read"

_MIXER_ROLES = (CONV, GDP, INDEXER, KV_UPDATE, ATTENTION)


@dataclasses.dataclass(frozen=True)
class ExpectedOp:
  """A marker op the graph must hold.

  Attributes:
    name: Composite name, `CUSTOM:moe` or `TOPK_V2`.
    role: What the op does in its block.
    block: Index of the exported block, or -1 for the final readout.
  """

  name: str
  role: str
  block: int


@dataclasses.dataclass(frozen=True)
class MarkerOp:
  """A marker op found in a signature's subgraph."""

  name: str
  op_index: int
  op: Any


def _text(value: Any) -> str:
  if value is None:
    return ""
  if isinstance(value, (bytes, bytearray)):
    return bytes(value).decode("utf-8")
  return str(value)


def load_model(model: Any) -> Any:
  """Returns a `schema.ModelT` from a path, bytes, or an unpacked model."""
  if isinstance(model, schema.ModelT):
    return model
  if isinstance(model, (bytes, bytearray)):
    return schema.ModelT.InitFromPackedBuf(bytes(model), 0)
  with open(model, "rb") as f:
    return schema.ModelT.InitFromPackedBuf(f.read(), 0)


def signature_keys(model_t: Any) -> list[str]:
  return [_text(sig.signatureKey) for sig in model_t.signatureDefs or []]


def _signature(model_t: Any, signature_key: str) -> Any:
  for sig in model_t.signatureDefs or []:
    if _text(sig.signatureKey) == signature_key:
      return sig
  raise KeyError(
      f"No signature '{signature_key}' in {signature_keys(model_t)}."
  )


def _builtin_code(model_t: Any, op: Any) -> int:
  code = model_t.operatorCodes[op.opcodeIndex]
  return max(int(code.builtinCode), int(code.deprecatedBuiltinCode))


def _marker_name(model_t: Any, op: Any) -> str | None:
  """Returns the marker name of `op`, or None if it is not a marker op."""
  builtin = _builtin_code(model_t, op)
  if builtin == schema.BuiltinOperator.STABLEHLO_COMPOSITE:
    return _text(getattr(op.builtinOptions2, "name", None))
  if builtin == schema.BuiltinOperator.TOPK_V2:
    return TOPK_MARKER
  if builtin == schema.BuiltinOperator.CUSTOM:
    custom_code = _text(model_t.operatorCodes[op.opcodeIndex].customCode)
    if custom_code == "moe":
      return MOE_MARKER
    if custom_code == patch.LUT_MOE_CUSTOM_CODE:
      return LUT_MOE_MARKER
  return None


def marker_ops(model_t: Any, signature_key: str) -> list[MarkerOp]:
  """Returns the marker ops of a signature's top-level subgraph, in op order.

  Ops inside composite decompositions are other subgraphs and are not listed.

  Args:
    model_t: The unpacked model.
    signature_key: Key of the signature whose subgraph is read.
  """
  subgraph = model_t.subgraphs[_signature(model_t, signature_key).subgraphIndex]
  markers = []
  for op_index, op in enumerate(subgraph.operators or []):
    name = _marker_name(model_t, op)
    if name is not None:
      markers.append(MarkerOp(name=name, op_index=op_index, op=op))
  return markers


def expected_ops(
    cfg: config_lib.NemoChonkConfig,
    *,
    moe_implementation: str = patch.MOE_IMPLEMENTATION_CUSTOM_OP,
    composites: bool = True,
    emit_odml_lut_moe: bool = False,
) -> list[ExpectedOp]:
  """Returns the marker ops the model emits, in trace order."""
  ops: list[ExpectedOp] = []
  routed_marker = LUT_MOE_MARKER if emit_odml_lut_moe else MOE_MARKER

  def add(name: str, role: str, block: int, is_composite: bool = True) -> None:
    if composites or not is_composite:
      ops.append(ExpectedOp(name=name, role=role, block=block))

  for spec in cfg.blocks:
    j = spec.index
    if spec.has_moe:
      add(patch.WIDE_RESIDUAL_READ, SHORTCUT_READ, j)
      add(TOPK_MARKER, ROUTER_TOPK, j, is_composite=False)
    add(patch.WIDE_RESIDUAL_READ, MIXER_READ, j)
    if spec.is_gdp:
      add(SHORT_CONV_STEP, CONV, j)
      add(patch.GDP3_BLOCK, GDP, j)
    else:
      add(patch.DSA_INDEXER, INDEXER, j)
      if not composites:
        # Without composites the indexer body is inlined into the graph.
        add(TOPK_MARKER, INDEXER, j, is_composite=False)
      add(CACHE_UPDATE, KV_UPDATE, j)
      add(patch.DSA_SPARSE_ATTENTION, ATTENTION, j)
    add(patch.WIDE_RESIDUAL_WRITE, MIXER_WRITE, j)
    if spec.has_dense_ffn:
      add(patch.WIDE_RESIDUAL_READ, FFN_READ, j)
      add(patch.CLAMPED_RELU_SQUARE, DENSE_ACTIVATION, j)
      add(patch.WIDE_RESIDUAL_WRITE, FFN_WRITE, j)
    if spec.has_moe:
      add(patch.WIDE_RESIDUAL_READ, FFN_READ, j)
      if moe_implementation == patch.MOE_IMPLEMENTATION_CUSTOM_OP:
        add(routed_marker, ROUTED_EXPERTS, j, is_composite=False)
      add(RMS_NORM, ROUTED_NORM, j)
      add(patch.CLAMPED_RELU_SQUARE, SHARED_ACTIVATION, j)
      add(patch.WIDE_RESIDUAL_WRITE, FFN_WRITE, j)
  add(patch.WIDE_RESIDUAL_READ, FINAL_READ, -1)
  return ops


def expected_skeleton(
    cfg: config_lib.NemoChonkConfig,
    *,
    moe_implementation: str = patch.MOE_IMPLEMENTATION_CUSTOM_OP,
    composites: bool = True,
) -> list[str]:
  """Returns the names of `expected_ops`."""
  return [
      op.name
      for op in expected_ops(
          cfg, moe_implementation=moe_implementation, composites=composites
      )
  ]


def composite_attrs(op: Any) -> dict[str, Any]:
  """Decodes the attributes of a `STABLEHLO_COMPOSITE` op."""
  raw = getattr(op.builtinOptions2, "compositeAttributes", None)
  if raw is None or len(raw) == 0:
    return {}
  return dict(flexbuffers.Loads(bytes(bytearray(raw))))


def moe_options(op: Any) -> dict[str, Any]:
  """Decodes the options of a `moe` custom op."""
  raw = op.customOptions
  if raw is None or len(raw) == 0:
    return {}
  return dict(flexbuffers.Loads(bytes(bytearray(raw))))


def _expected_attrs(
    cfg: config_lib.NemoChonkConfig, expected: ExpectedOp, cache_length: int
) -> dict[str, Any] | None:
  """The attributes a composite must carry, or `None` if unchecked."""
  name = expected.name
  if name == patch.WIDE_RESIDUAL_READ:
    return {"epsilon": float(cfg.norm_eps), "num_streams": cfg.num_streams}
  if name == patch.WIDE_RESIDUAL_WRITE:
    return {"num_streams": cfg.num_streams}
  if name == patch.CLAMPED_RELU_SQUARE:
    return {"clamp_scale": cfg.clamp_scale}
  if name == patch.GDP3_BLOCK:
    return {
        "num_heads": cfg.gdp_heads,
        "head_k_dim": cfg.gdp_k_dim,
        "head_v_dim": cfg.gdp_v_dim,
        "num_householder": cfg.gdp_householder,
        "l2_eps": cfg.gdp_l2_eps,
        "rms_eps": float(cfg.norm_eps),
        "decay_min": cfg.gdp_decay_min,
    }
  if name == SHORT_CONV_STEP:
    return {"conv_L_cache": cfg.gdp_kernel, "is_gated": False, "use_silu": True}
  if name == patch.DSA_INDEXER:
    return {
        "index_n_heads": cfg.dsa_index_heads,
        "index_head_dim": cfg.dsa_index_dim,
        "topk": cfg.dsa_topk,
        "norm_eps": cfg.dsa_norm_eps,
        "weight_scale": cfg.dsa_weight_scale,
    }
  if name == patch.DSA_SPARSE_ATTENTION:
    return {
        "n_heads": cfg.n_heads,
        "n_kv_heads": cfg.n_kv_heads,
        "head_dim": cfg.head_dim,
        "scale": cfg.head_dim**-0.5,
        "topk": cfg.dsa_topk,
    }
  if name == CACHE_UPDATE:
    return {
        "kv_cache_batch_size": cfg.n_kv_heads,
        "cache_size": cache_length,
        "head_size": cfg.head_dim,
        # Caches and updates are all token-major; the op must say so, since
        # without these a backend assumes a depth-major value cache.
        "k_cache_ts_idx": 2,
        "v_cache_ts_idx": 2,
        "k_update_ts_idx": 2,
        "v_update_ts_idx": 2,
    }
  if name == RMS_NORM:
    return {"epsilon": float(cfg.norm_eps)}
  return None


def _expected_tensors(
    cfg: config_lib.NemoChonkConfig,
    expected: ExpectedOp,
    tokens: int,
    cache_length: int,
) -> tuple[list[Any], list[Any]] | None:
  """Operand and result `(shape, type)` lists, or `None` if unchecked."""
  t, s, d, c = tokens, cache_length, cfg.dim, cfg.num_streams
  f32 = lambda *shape: (list(shape), _FLOAT32)
  i32 = lambda *shape: (list(shape), _INT32)
  name = expected.name
  if name == patch.WIDE_RESIDUAL_READ:
    return [f32(1, t, c, d), f32(c), f32(d)], [f32(1, t, d)]
  if name == patch.WIDE_RESIDUAL_WRITE:
    return (
        [f32(1, t, c, d), f32(1, t, d), f32(c), f32(c)],
        [f32(1, t, c, d)],
    )
  if name == patch.CLAMPED_RELU_SQUARE:
    width = (
        cfg.hidden_dim
        if expected.role == DENSE_ACTIVATION
        else cfg.moe_shared_hidden_dim
    )
    return [f32(1, t, width)], [f32(1, t, width)]
  if name == patch.GDP3_BLOCK:
    h, dk, dv = cfg.gdp_heads, cfg.gdp_k_dim, cfg.gdp_v_dim
    steps = cfg.gdp_householder
    return (
        [
            f32(1, t, cfg.gdp_conv_channels),
            f32(1, t, h),
            f32(1, t, steps * h),
            f32(1, t, h * dv),
            f32(h),
            f32(h),
            f32(h * dv),
            f32(1, h, dv, dk),
        ],
        [f32(1, t, h * dv), f32(1, h, dv, dk)],
    )
  if name == patch.DSA_INDEXER:
    hi, di = cfg.dsa_index_heads, cfg.dsa_index_dim
    return (
        [
            f32(1, t, d),
            f32(1, t, hi, di),
            f32(1, t, di),
            f32(hi, d),
            f32(di),
            f32(di),
            f32(1, s, di),
            i32(1),
        ],
        [i32(1, t, cfg.dsa_topk), f32(1, s, di)],
    )
  if name == patch.DSA_SPARSE_ATTENTION:
    hq, hkv, dh = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
    return (
        [
            f32(1, t, hq, dh),
            f32(1, s, hkv, dh),
            f32(1, s, hkv, dh),
            i32(1, t, cfg.dsa_topk),
            i32(1),
        ],
        [f32(1, t, hq, dh)],
    )
  if name == CACHE_UPDATE:
    hkv, dh = cfg.n_kv_heads, cfg.head_dim
    return (
        [
            f32(1, hkv, t, dh),
            f32(1, hkv, t, dh),
            i32(1, 1, 1, 7),
            f32(1, hkv, s, dh),
            f32(1, hkv, s, dh),
            i32(4),
            i32(4),
        ],
        [f32(1, hkv, s, dh), f32(1, hkv, s, dh)],
    )
  return None


def _tensor_shape(tensor: Any) -> list[int]:
  return [] if tensor.shape is None else [int(dim) for dim in tensor.shape]


def _close(got: Any, want: Any) -> bool:
  if isinstance(want, bool) or isinstance(got, bool):
    return bool(got) == bool(want)
  if isinstance(want, float) or isinstance(got, float):
    return math.isclose(float(got), float(want), rel_tol=1e-5, abs_tol=1e-12)
  return got == want


def _producers(subgraph: Any) -> dict[int, int]:
  """Maps each tensor index to the index of the op that produces it."""
  producers = {}
  for op_index, op in enumerate(subgraph.operators or []):
    for tensor_index in op.outputs if op.outputs is not None else []:
      producers[int(tensor_index)] = op_index
  return producers


def _ancestors(
    subgraph: Any, producers: Mapping[int, int], op_index: int
) -> set[int]:
  """Returns the indices of every op `op_index` depends on."""
  seen: set[int] = set()
  stack = [op_index]
  while stack:
    op = subgraph.operators[stack.pop()]
    for tensor_index in op.inputs if op.inputs is not None else []:
      producer = producers.get(int(tensor_index))
      if producer is not None and producer not in seen:
        seen.add(producer)
        stack.append(producer)
  return seen


def _signature_tokens(signature_key: str) -> int | None:
  if signature_key == "decode":
    return 1
  if signature_key.startswith("prefill_"):
    suffix = signature_key[len("prefill_") :]
    if suffix.isdigit():
      return int(suffix)
  return None


def _check_text_input(
    inputs: Mapping[str, Any],
    tokens: int | None,
    dim: int,
    embeddings_input: bool,
) -> list[str]:
  """Checks how a signature takes its text: as embeddings or as token ids.

  Args:
    inputs: The signature's input tensors by name.
    tokens: Tokens per call of the signature, if known.
    dim: The model width.
    embeddings_input: Whether the signature must take `embeddings` (`[1, tokens,
      dim]`, float32) and no `tokens`, or the reverse.

  Returns:
    The problems found.
  """
  problems = []
  if not embeddings_input:
    if "tokens" not in inputs:
      problems.append("no 'tokens' input.")
    if "embeddings" in inputs:
      problems.append("unexpected 'embeddings' input.")
    return problems
  if "tokens" in inputs:
    problems.append("unexpected 'tokens' input; expected 'embeddings'.")
  tensor = inputs.get("embeddings")
  if tensor is None:
    problems.append("no 'embeddings' input.")
    return problems
  shape = _tensor_shape(tensor)
  shape_ok = len(shape) == 3 and shape[0] == 1 and shape[2] == dim
  if tokens is not None:
    shape_ok = shape_ok and shape[1] == tokens
  if tensor.type != _FLOAT32 or not shape_ok:
    problems.append(
        f"'embeddings' has type {tensor.type} and shape {shape}, expected"
        f" FLOAT32 [1, {'T' if tokens is None else tokens}, {dim}]."
    )
  return problems


def check_embeddings_input(model: Any, dim: int) -> list[str]:
  """Checks that every signature of a prefill/decode graph takes embeddings.

  Args:
    model: Path, bytes or unpacked `ModelT` of the `.tflite`.
    dim: The model width.

  Returns:
    The problems found, each prefixed with the signature key.
  """
  model_t = load_model(model)
  problems = []
  for sig in model_t.signatureDefs or []:
    key = _text(sig.signatureKey)
    tensors = model_t.subgraphs[sig.subgraphIndex].tensors
    inputs = {_text(m.name): tensors[m.tensorIndex] for m in sig.inputs or []}
    problems.extend(
        f"[{key}] {message}"
        for message in _check_text_input(
            inputs, _signature_tokens(key), dim, True
        )
    )
  return problems


def check_embedder(model: Any, dim: int) -> list[str]:
  """Checks a single-token embedder model.

  It must have one signature `embedder` mapping `token_ids` (`[1, 1]`, int32)
  to `embeddings` (`[1, 1, dim]`, float32).

  Args:
    model: Path, bytes or unpacked `ModelT` of the `.tflite`.
    dim: The model width.

  Returns:
    The problems found.
  """
  model_t = load_model(model)
  keys = signature_keys(model_t)
  if keys != ["embedder"]:
    return [f"embedder signatures are {keys}, expected ['embedder']."]
  sig = model_t.signatureDefs[0]
  tensors = model_t.subgraphs[sig.subgraphIndex].tensors
  problems = []
  for kind, entries, name, dtype, shape in (
      ("input", sig.inputs, "token_ids", _INT32, [1, 1]),
      ("output", sig.outputs, "embeddings", _FLOAT32, [1, 1, dim]),
  ):
    found = {_text(m.name): tensors[m.tensorIndex] for m in entries or []}
    if sorted(found) != [name]:
      problems.append(
          f"embedder {kind}s are {sorted(found)}, expected ['{name}']."
      )
    elif found[name].type != dtype or _tensor_shape(found[name]) != shape:
      problems.append(
          f"embedder {kind} '{name}' has type {found[name].type} and shape"
          f" {_tensor_shape(found[name])}, expected type {dtype} and {shape}."
      )
  return problems


def _check_moe_op(
    op: Any,
    tensors: Sequence[Any],
    cfg: config_lib.NemoChonkConfig,
    block: config_lib.BlockSpec,
    bank_index: int,
    tokens: int | None,
    bank_attached: bool | None,
) -> list[str]:
  """Checks the options and operands of one `moe` custom op."""
  problems = []
  num_experts, top_k = cfg.moe_num_experts, cfg.moe_top_k
  latent, hidden = cfg.moe_latent_dim, cfg.moe_hidden_dim
  common = dict(
      num_experts=num_experts,
      num_active_experts=top_k,
      model_dim=latent,
      hidden_dim=hidden,
      clamp_scale=cfg.clamp_scale,
  )
  f32 = lambda *shape: (list(shape), _FLOAT32)
  if cfg.expert_storage == config_lib.EXPERT_STORAGE_LUT_RECORDS:
    want_options = patch.lut_records_moe_options(
        bank_index=bank_index, block_index=block.block_index, **common
    )
    stride = patch.record_layout(hidden, latent).stride
    widths = {None: None, False: 1, True: stride}
    weight_operands = [
        ([num_experts, widths[bank_attached]], _UINT8),
        f32(2, num_experts),
    ]
  elif cfg.expert_storage == config_lib.EXPERT_STORAGE_INT4:
    want_options = patch.int4_moe_options(**common)
    block = patch.INT4_BLOCK
    int4 = schema.TensorType.INT4
    # The block scales hold float16 values; the converter may store them as
    # FLOAT16 or widen them to FLOAT32, and the op accepts both.
    scale = (schema.TensorType.FLOAT16, _FLOAT32)
    weight_operands = [
        ([hidden, num_experts, 1, latent], int4),
        ([hidden, num_experts, 1, latent // block], scale),
        ([latent, num_experts, 1, hidden], int4),
        ([latent, num_experts, 1, hidden // block], scale),
        f32(num_experts),
    ]
  elif cfg.expert_storage == config_lib.EXPERT_STORAGE_FP32:
    want_options = patch.fp32_moe_options(**common)
    weight_operands = [
        f32(hidden, num_experts, 1, latent),
        f32(latent, num_experts, 1, hidden),
        f32(num_experts),
    ]
  else:
    return [f"no moe op is expected for storage '{cfg.expert_storage}'."]
  got_options = moe_options(op)
  for key in sorted(set(want_options) | set(got_options)):
    if key not in got_options:
      problems.append(f"option '{key}' is missing.")
    elif key not in want_options:
      problems.append(f"unexpected option '{key}'.")
    elif not _close(got_options[key], want_options[key]):
      problems.append(
          f"option '{key}' is {got_options[key]!r}, expected"
          f" {want_options[key]!r}."
      )
  inputs = [int(i) for i in op.inputs]
  if len(inputs) != 3 + len(weight_operands):
    problems.append(
        f"{len(inputs)} operands, expected {3 + len(weight_operands)}."
    )
    return problems
  if tokens is not None:
    activations = [
        f32(1, tokens, latent),
        f32(1, tokens, top_k),
        ([1, tokens, top_k], _INT32),
    ]
    wanted = activations + weight_operands
    for position, (tensor_index, (shape, dtype)) in enumerate(
        zip(inputs, wanted)
    ):
      tensor = tensors[tensor_index]
      got_shape = _tensor_shape(tensor)
      if None in shape:
        shape_ok = len(got_shape) == len(shape) and all(
            w is None or g == w for g, w in zip(got_shape, shape)
        )
      else:
        shape_ok = got_shape == shape
      dtypes = dtype if isinstance(dtype, tuple) else (dtype,)
      if not shape_ok or tensor.type not in dtypes:
        problems.append(
            f"operand {position} has shape {got_shape} and type {tensor.type},"
            f" expected {shape} and {dtype}."
        )
    result = tensors[int(op.outputs[0])]
    if _tensor_shape(result) != [1, tokens, latent] or result.type != _FLOAT32:
      problems.append(f"result has shape {_tensor_shape(result)}.")
  return problems


def _check_odml_lut_moe_op(
    op: Any,
    tensors: Sequence[Any],
    cfg: config_lib.NemoChonkConfig,
    tokens: int | None,
) -> list[str]:
  """Checks the options and 4 operands of one canonical `odml.lut_moe` op."""
  problems = []
  num_experts, top_k = cfg.moe_num_experts, cfg.moe_top_k
  latent, hidden = cfg.moe_latent_dim, cfg.moe_hidden_dim
  want_options = patch.odml_lut_moe_options(
      num_experts=num_experts,
      top_k=top_k,
      model_dim=latent,
      hidden_dim=hidden,
      activation_limit=cfg.clamp_scale,
  )
  got_options = moe_options(op)
  for key in sorted(set(want_options) | set(got_options)):
    if key not in got_options:
      problems.append(f"option '{key}' is missing.")
    elif key not in want_options:
      problems.append(f"unexpected option '{key}'.")
    elif not _close(got_options[key], want_options[key]):
      problems.append(
          f"option '{key}' is {got_options[key]!r}, expected"
          f" {want_options[key]!r}."
      )
  inputs = [int(i) for i in op.inputs]
  if len(inputs) != 4:
    problems.append(f"{len(inputs)} operands, expected 4.")
    return problems
  layout = patch.record_layout(hidden, latent)
  header_bytes = patch.lut_moe_bank_header_bytes(num_experts)
  bank_len = header_bytes + num_experts * layout.stride
  bank_shape = (
      [bank_len] if bank_len <= (1 << 31) - 1 else [num_experts, layout.stride]
  )
  if tokens is not None:
    wanted = [
        ([1, tokens, latent], _FLOAT32),
        ([1, tokens, top_k], _INT32),
        ([1, tokens, top_k], _FLOAT32),
        (bank_shape, _UINT8),
    ]
    for position, (tensor_index, (shape, dtype)) in enumerate(
        zip(inputs, wanted)
    ):
      tensor = tensors[tensor_index]
      got_shape = _tensor_shape(tensor)
      if got_shape != shape or tensor.type != dtype:
        problems.append(
            f"operand {position} has shape {got_shape} and type {tensor.type},"
            f" expected {shape} and {dtype}."
        )
    result = tensors[int(op.outputs[0])]
    if _tensor_shape(result) != [1, tokens, latent] or result.type != _FLOAT32:
      problems.append(f"result has shape {_tensor_shape(result)}.")
  return problems


def check_signature(
    model_t: Any,
    signature_key: str,
    cfg: config_lib.NemoChonkConfig,
    *,
    moe_implementation: str = patch.MOE_IMPLEMENTATION_CUSTOM_OP,
    composites: bool = True,
    bank_attached: bool | None = None,
    emit_odml_lut_moe: bool = False,
    embeddings_input: bool | None = None,
) -> list[str]:
  """Checks one signature of an exported graph.

  Args:
    model_t: The unpacked model.
    signature_key: `decode` or `prefill_{length}`.
    cfg: The config of the exported model.
    moe_implementation: `custom_op` or `decomposed`.
    composites: Whether the graph was exported with composites.
    bank_attached: For `lut_records` experts, whether the records operand of the
      `moe` ops must be the attached bank tensor (`True`) or the conversion-time
      placeholder (`False`); `None` accepts either.
    emit_odml_lut_moe: Whether routed experts were rewritten to `odml.lut_moe`.
    embeddings_input: Whether the signature must take `embeddings` (`True`) or
      `tokens` (`False`); `None` does not check the text input.

  Returns:
    The problems found, each prefixed with the signature key.
  """
  problems: list[str] = []

  def problem(message: str) -> None:
    problems.append(f"[{signature_key}] {message}")

  sig = _signature(model_t, signature_key)
  subgraph = model_t.subgraphs[sig.subgraphIndex]
  tensors = subgraph.tensors

  # Signature tensors: float32 logits and one input and output per state.
  inputs = {_text(m.name): tensors[m.tensorIndex] for m in sig.inputs or []}
  outputs = {_text(m.name): tensors[m.tensorIndex] for m in sig.outputs or []}
  if "logits" not in outputs:
    problem("no 'logits' output.")
  elif outputs["logits"].type != _FLOAT32:
    problem("'logits' is not FLOAT32.")
  elif _tensor_shape(outputs["logits"])[-1] != cfg.vocab_size:
    problem(f"'logits' has shape {_tensor_shape(outputs['logits'])}.")
  state_names = extension_lib.state_tensor_names(cfg)
  for kind, found in (("input", inputs), ("output", outputs)):
    found_states = sorted(
        name for name in found if name.startswith("kv_cache_")
    )
    if found_states != sorted(state_names):
      problem(
          f"state {kind}s are {found_states}, expected {sorted(state_names)}."
      )
  for name in state_names:
    if name in inputs and name in outputs:
      if _tensor_shape(inputs[name]) != _tensor_shape(outputs[name]):
        problem(f"state '{name}' changes shape.")
      if inputs[name].type != _FLOAT32 or outputs[name].type != _FLOAT32:
        problem(f"state '{name}' is not FLOAT32.")

  cache_length = 0
  for block in cfg.blocks:
    key = f"kv_cache_k_{block.index}"
    if block.is_dsa and key in inputs:
      cache_length = _tensor_shape(inputs[key])[2]
      break
  tokens = _signature_tokens(signature_key)
  if embeddings_input is not None:
    for message in _check_text_input(inputs, tokens, cfg.dim, embeddings_input):
      problem(message)

  # Marker sequence.
  expected = expected_ops(
      cfg,
      moe_implementation=moe_implementation,
      composites=composites,
      emit_odml_lut_moe=emit_odml_lut_moe,
  )
  markers = marker_ops(model_t, signature_key)
  got_names = [m.name for m in markers]
  want_names = [e.name for e in expected]
  if got_names != want_names:
    for position, (got, want) in enumerate(zip(got_names, want_names)):
      if got != want:
        problem(
            f"marker {position} is '{got}', expected '{want}' ({len(got_names)}"
            f" markers, expected {len(want_names)})."
        )
        break
    else:
      problem(f"{len(got_names)} markers, expected {len(want_names)}.")
    return problems

  # Attributes and operand shapes.
  moe_ordinals = {
      block.index: ordinal
      for ordinal, block in enumerate(b for b in cfg.blocks if b.has_moe)
  }
  for marker, want in zip(markers, expected):
    where = f"{want.name} (block {want.block}, {want.role})"
    if want.name == MOE_MARKER:
      for message in _check_moe_op(
          marker.op,
          tensors,
          cfg,
          cfg.blocks[want.block],
          moe_ordinals[want.block],
          tokens,
          bank_attached,
      ):
        problem(f"{where}: {message}")
      continue
    if want.name == LUT_MOE_MARKER:
      for message in _check_odml_lut_moe_op(marker.op, tensors, cfg, tokens):
        problem(f"{where}: {message}")
      continue
    want_attrs = _expected_attrs(cfg, want, cache_length)
    if want_attrs is not None:
      got_attrs = composite_attrs(marker.op)
      for key, value in want_attrs.items():
        if key not in got_attrs:
          problem(f"{where}: attribute '{key}' is missing.")
        elif not _close(got_attrs[key], value):
          problem(
              f"{where}: attribute '{key}' is {got_attrs[key]!r}, expected"
              f" {value!r}."
          )
    if tokens is None:
      continue
    want_tensors = _expected_tensors(cfg, want, tokens, cache_length)
    if want_tensors is None:
      continue
    for kind, indices, wanted in (
        ("operand", marker.op.inputs, want_tensors[0]),
        ("result", marker.op.outputs, want_tensors[1]),
    ):
      indices = [int(i) for i in indices]
      if len(indices) != len(wanted):
        problem(f"{where}: {len(indices)} {kind}s, expected {len(wanted)}.")
        continue
      for position, (tensor_index, (shape, dtype)) in enumerate(
          zip(indices, wanted)
      ):
        tensor = tensors[tensor_index]
        if _tensor_shape(tensor) != shape or tensor.type != dtype:
          problem(
              f"{where}: {kind} {position} has shape {_tensor_shape(tensor)}"
              f" and type {tensor.type}, expected {shape} and {dtype}."
          )

  # Router placement: before the mixer, and independent of it.
  producers = _producers(subgraph)
  by_block: dict[int, dict[str, list[MarkerOp]]] = {}
  for marker, want in zip(markers, expected):
    by_block.setdefault(want.block, {}).setdefault(want.role, []).append(marker)
  for block in cfg.blocks:
    if not block.has_moe:
      continue
    roles = by_block[block.index]
    router = roles[ROUTER_TOPK][0]
    mixer_ops: list[MarkerOp] = []
    for role in _MIXER_ROLES:
      mixer_ops.extend(roles.get(role, []))
    if not mixer_ops:
      # Without composites a GDP3 mixer leaves no marker to anchor on.
      continue
    first_mixer_index = min(
        [m.op_index for m in mixer_ops]
        + [m.op_index for m in roles.get(MIXER_READ, [])]
    )
    if router.op_index > first_mixer_index:
      problem(f"block {block.index}: the router TOPK_V2 is after the mixer.")
    router_ancestors = _ancestors(subgraph, producers, router.op_index)
    for mixer_op in mixer_ops + roles.get(MIXER_WRITE, []):
      if mixer_op.op_index in router_ancestors:
        problem(
            f"block {block.index}: the router depends on the block's"
            f" {mixer_op.name}."
        )
    if composites and roles[SHORTCUT_READ][0].op_index not in router_ancestors:
      problem(f"block {block.index}: the router does not read the shortcut.")
    last_mixer_index = max(m.op_index for m in mixer_ops)
    for role in (ROUTED_EXPERTS, ROUTED_NORM):
      for marker in roles.get(role, []):
        if marker.op_index < last_mixer_index:
          problem(f"block {block.index}: {marker.name} is before the mixer.")
        if router.op_index not in _ancestors(
            subgraph, producers, marker.op_index
        ):
          problem(
              f"block {block.index}: {marker.name} does not use the router."
          )
  return problems


def check_graph(
    model: Any,
    cfg: config_lib.NemoChonkConfig,
    *,
    moe_implementation: str = patch.MOE_IMPLEMENTATION_CUSTOM_OP,
    composites: bool = True,
    prefill_lengths: Sequence[int] | None = None,
    bank_attached: bool | None = None,
    emit_odml_lut_moe: bool = False,
    embeddings_input: bool | None = None,
) -> list[str]:
  """Checks every signature of an exported prefill/decode graph.

  Args:
    model: Path, bytes or unpacked `ModelT` of the `.tflite`.
    cfg: The config of the exported model.
    moe_implementation: `custom_op` or `decomposed`.
    composites: Whether the graph was exported with composites.
    prefill_lengths: If given, the exact prefill signatures expected.
    bank_attached: See `check_signature`.
    emit_odml_lut_moe: Whether routed experts were rewritten to `odml.lut_moe`.
    embeddings_input: See `check_signature`.

  Returns:
    The problems found; empty if the graph is as expected.
  """
  model_t = load_model(model)
  keys = signature_keys(model_t)
  problems: list[str] = []
  if "decode" not in keys:
    problems.append("no 'decode' signature.")
  if prefill_lengths is not None:
    want = sorted(["decode"] + [f"prefill_{n}" for n in prefill_lengths])
    if sorted(keys) != want:
      problems.append(f"signatures are {sorted(keys)}, expected {want}.")
  for key in keys:
    problems.extend(
        check_signature(
            model_t,
            key,
            cfg,
            moe_implementation=moe_implementation,
            composites=composites,
            bank_attached=bank_attached,
            emit_odml_lut_moe=emit_odml_lut_moe,
            embeddings_input=embeddings_input,
        )
    )
  return problems


# ------------------------------------------------------------------------------
# The bundle: sections and the routed expert bank.
# ------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Section:
  """A section of a `.litertlm` container."""

  data_type: str
  model_type: str
  begin: int
  end: int


def read_sections(litertlm_path: str) -> list[Section]:
  """Lists the sections of a `.litertlm` file from its header."""
  header = litertlm_peek.read_litertlm_header(litertlm_path, io.StringIO())
  section_metadata = header.SectionMetadata()
  sections = []
  for i in range(section_metadata.ObjectsLength() if section_metadata else 0):
    section = section_metadata.Objects(i)
    sections.append(
        Section(
            data_type=litertlm_core.any_section_data_type_to_string(
                section.DataType()
            ),
            model_type=_text(litertlm_peek.get_model_type(section)),
            begin=int(section.BeginOffset()),
            end=int(section.EndOffset()),
        )
    )
  return sections


def _prefill_decode_section(
    sections: Sequence[Section], data_type: str
) -> Section | None:
  for section in sections:
    if section.data_type == data_type and section.model_type.endswith(
        "prefill_decode"
    ):
      return section
  return None


def read_model_section(litertlm_path: str, model_type_suffix: str) -> bytes:
  """Returns the bytes of a `.tflite` section of a bundle.

  Args:
    litertlm_path: The `.litertlm` file.
    model_type_suffix: The model type of the section, e.g. `embedder`, with or
      without its `tf_lite_` prefix.

  Raises:
    ValueError: If the bundle has no such model section.
  """
  suffix = model_type_suffix.lower()
  for section in read_sections(litertlm_path):
    if section.data_type != "TFLiteModel":
      continue
    if section.model_type.lower().endswith(suffix):
      with open(litertlm_path, "rb") as f:
        f.seek(section.begin)
        return f.read(section.end - section.begin)
  raise ValueError(
      f"{litertlm_path} has no '{model_type_suffix}' model section."
  )


def read_prefill_decode_model(litertlm_path: str) -> bytes:
  """Returns the bytes of the prefill/decode `.tflite` of a bundle."""
  section = _prefill_decode_section(read_sections(litertlm_path), "TFLiteModel")
  if section is None:
    raise ValueError(f"{litertlm_path} has no prefill/decode model section.")
  with open(litertlm_path, "rb") as f:
    f.seek(section.begin)
    return f.read(section.end - section.begin)


def _sample(count: int, samples: int) -> list[int]:
  if count <= samples:
    return list(range(count))
  return sorted(
      {round(i * (count - 1) / (samples - 1)) for i in range(samples)}
  )


def check_bank(
    litertlm_path: str,
    cfg: config_lib.NemoChonkConfig,
    *,
    record_source: Any = None,
    sample_experts: int = 4,
    emit_odml_lut_moe: bool = False,
) -> list[str]:
  """Checks the routed expert bank of a bundle.

  Args:
    litertlm_path: The `.litertlm` file.
    cfg: The config of the exported model.
    record_source: Optional `(bank_index, expert) -> record bytes`; sampled
      records of the bundle must equal its records byte for byte.
    sample_experts: Number of experts sampled per MoE layer.
    emit_odml_lut_moe: Whether banks carry `ODMLLUTM` headers and ops are
      `odml.lut_moe`.

  Returns:
    The problems found; empty if the bank is as expected.
  """
  problems: list[str] = []
  sections = read_sections(litertlm_path)
  model_section = _prefill_decode_section(sections, "TFLiteModel")
  weights_section = _prefill_decode_section(sections, "TFLiteWeights")
  if model_section is None or weights_section is None:
    return ["the bundle has no prefill/decode model and weights sections."]
  model_t = load_model(read_prefill_decode_model(litertlm_path))
  layout = patch.record_layout(cfg.moe_hidden_dim, cfg.moe_latent_dim)
  num_experts = cfg.moe_num_experts
  moe_blocks = [block for block in cfg.blocks if block.has_moe]
  alignment = patch.RECORD_ALIGNMENT
  header_bytes = (
      patch.lut_moe_bank_header_bytes(num_experts) if emit_odml_lut_moe else 0
  )
  expected_bank_length = header_bytes + num_experts * layout.stride
  if emit_odml_lut_moe:
    expected_region0 = patch.serialize_lut_moe_bank_header(
        num_experts=num_experts,
        model_dim=cfg.moe_latent_dim,
        hidden_dim=cfg.moe_hidden_dim,
        activation_limit=cfg.clamp_scale,
    )
  else:
    expected_region0 = b""
  if layout.stride % alignment:
    problems.append(f"record stride {layout.stride} is not aligned.")

  groups = [_text(g.name) for g in model_t.externalBufferGroups or []]
  externals = [
      e
      for e in model_t.externalBuffers or []
      if _text(e.packing) == patch.RECORDS_FORMAT
  ]
  if len(externals) != len(moe_blocks):
    problems.append(
        f"{len(externals)} record buffers, expected {len(moe_blocks)}."
    )
    return problems
  layers = []
  weights_size = weights_section.end - weights_section.begin
  for bank_index, (external, block) in enumerate(zip(externals, moe_blocks)):
    where = f"record buffer {bank_index}"
    group = int(external.group)
    if group >= len(groups) or groups[group] != patch.WEIGHT_GROUP:
      problems.append(f"{where}: not in group '{patch.WEIGHT_GROUP}'.")
    offset, length = int(external.offset), int(external.length)
    if length != expected_bank_length:
      problems.append(
          f"{where}: length {length}, expected {expected_bank_length}."
      )
    if offset % alignment:
      problems.append(f"{where}: offset {offset} is not aligned.")
    if (weights_section.begin + offset) % alignment:
      problems.append(f"{where}: not aligned in the container.")
    if offset + length > weights_size:
      problems.append(f"{where}: exceeds the weights section.")
    if layers and offset != layers[-1]["offset"] + layers[-1]["length"]:
      problems.append(f"{where}: does not follow the previous layer.")
    if not int(external.id) >> 31:
      problems.append(f"{where}: id {external.id} lacks the top bit.")
    layers.append({
        "bank_index": bank_index,
        "block_index": block.block_index,
        "offset": offset,
        "length": length,
    })

  # Every routed-expert op reads its layer's records through a tensor backed by
  # the layer's external buffer.
  bound: dict[str, set[int]] = {}
  want_shape = (
      [expected_bank_length]
      if emit_odml_lut_moe and expected_bank_length <= (1 << 31) - 1
      else [num_experts, layout.stride]
  )
  for sig in model_t.signatureDefs or []:
    key = _text(sig.signatureKey)
    subgraph = model_t.subgraphs[sig.subgraphIndex]
    lut_ordinal = 0
    for marker in marker_ops(model_t, key):
      if emit_odml_lut_moe:
        if marker.name != LUT_MOE_MARKER:
          continue
        bank_index = lut_ordinal
        lut_ordinal += 1
      else:
        if marker.name != MOE_MARKER:
          continue
        options = moe_options(marker.op)
        if options.get("weight_type") != patch.WEIGHT_TYPE_LUT_RECORDS:
          continue
        bank_index = int(options.get("bank_index", -1))
      where = f"[{key}] moe op of MoE layer {bank_index}"
      if not 0 <= bank_index < len(externals):
        problems.append(f"{where}: unknown bank_index.")
        continue
      tensor = subgraph.tensors[
          int(marker.op.inputs[patch.MOE_RECORDS_OPERAND])
      ]
      if tensor.type != schema.TensorType.UINT8:
        problems.append(f"{where}: records operand is not UINT8.")
      if _tensor_shape(tensor) != want_shape:
        problems.append(
            f"{where}: records operand has shape {_tensor_shape(tensor)},"
            f" expected {want_shape}."
        )
      if int(tensor.buffer) != 0:
        problems.append(f"{where}: records operand has an in-graph buffer.")
      if int(tensor.externalBuffer) != int(externals[bank_index].id):
        problems.append(f"{where}: records operand uses the wrong buffer.")
      bound.setdefault(key, set()).add(bank_index)
  for key in signature_keys(model_t):
    if bound.get(key, set()) != set(range(len(moe_blocks))):
      problems.append(
          f"[{key}] moe ops cover MoE layers {sorted(bound.get(key, set()))}."
      )

  # Metadata entry.
  want_metadata = patch.bank_metadata(
      num_experts=num_experts,
      latent_dim=cfg.moe_latent_dim,
      hidden_dim=cfg.moe_hidden_dim,
      layers=layers,
  )
  entries = [
      m for m in model_t.metadata or [] if _text(m.name) == patch.RECORDS_FORMAT
  ]
  if len(entries) != 1:
    problems.append(
        f"{len(entries)} '{patch.RECORDS_FORMAT}' metadata entries."
    )
  else:
    data = model_t.buffers[entries[0].buffer].data
    try:
      got_metadata = json.loads(bytes(bytearray(data)).decode("utf-8"))
    except (TypeError, ValueError):
      got_metadata = None
    if got_metadata != want_metadata:
      problems.append("the bank metadata entry does not match the bank.")

  # Header + record bytes: padding is zero and sampled records equal the source.
  with open(litertlm_path, "rb") as f:
    for layer in layers:
      if expected_region0:
        f.seek(weights_section.begin + layer["offset"])
        got_region0 = f.read(len(expected_region0))
        if got_region0 != expected_region0:
          problems.append(
              f"MoE layer {layer['bank_index']}: ODMLLUTM header mismatch."
          )
      for expert in _sample(num_experts, sample_experts):
        f.seek(
            weights_section.begin
            + layer["offset"]
            + header_bytes
            + expert * layout.stride
        )
        record = f.read(layout.stride)
        where = f"record of expert {expert} in MoE layer {layer['bank_index']}"
        if len(record) != layout.stride:
          problems.append(f"{where}: truncated.")
          continue
        if any(record[layout.payload :]):
          problems.append(f"{where}: padding is not zero.")
        if record_source is not None and record[
            : layout.payload
        ] != record_source(layer["bank_index"], expert):
          problems.append(f"{where}: differs from the checkpoint.")
  return problems


def verify_litertlm(
    litertlm_path: str,
    cfg: config_lib.NemoChonkConfig,
    *,
    moe_implementation: str = patch.MOE_IMPLEMENTATION_CUSTOM_OP,
    composites: bool = True,
    prefill_lengths: Sequence[int] | None = None,
    record_source: Any = None,
    sample_experts: int = 4,
    emit_odml_lut_moe: bool = False,
    strict: bool = True,
    embeddings_input: bool | None = None,
) -> dict[str, Any]:
  """Verifies an exported bundle: the graph and, if present, the expert bank.

  Args:
    litertlm_path: The `.litertlm` file.
    cfg: The config of the exported model.
    moe_implementation: `custom_op` or `decomposed`.
    composites: Whether the graph was exported with composites.
    prefill_lengths: If given, the exact prefill signatures expected.
    record_source: Optional `(bank_index, expert) -> record bytes` to compare
      sampled bank records with.
    sample_experts: Number of experts sampled per MoE layer.
    emit_odml_lut_moe: Whether routed experts were emitted as `odml.lut_moe`
      with `ODMLLUTM` bank headers.
    strict: Whether to raise if a problem is found.
    embeddings_input: If `True`, the graph must take `embeddings` and the bundle
      must hold a single-token embedder model; if `False`, the graph must take
      `tokens`; `None` does not check the text input.

  Returns:
    A report with the `problems`, the `signatures` and per-signature
    `marker_counts`.

  Raises:
    ValueError: If `strict` and a problem is found.
  """
  model_t = load_model(read_prefill_decode_model(litertlm_path))
  has_bank = (
      moe_implementation == patch.MOE_IMPLEMENTATION_CUSTOM_OP
      and cfg.expert_storage == config_lib.EXPERT_STORAGE_LUT_RECORDS
      and any(block.has_moe for block in cfg.blocks)
  )
  problems = check_graph(
      model_t,
      cfg,
      moe_implementation=moe_implementation,
      composites=composites,
      prefill_lengths=prefill_lengths,
      bank_attached=has_bank,
      emit_odml_lut_moe=emit_odml_lut_moe,
      embeddings_input=embeddings_input,
  )
  if embeddings_input:
    try:
      embedder = read_model_section(litertlm_path, "embedder")
    except ValueError as error:
      problems.append(str(error))
    else:
      problems.extend(check_embedder(embedder, cfg.dim))
  if has_bank:
    problems.extend(
        check_bank(
            litertlm_path,
            cfg,
            record_source=record_source,
            sample_experts=sample_experts,
            emit_odml_lut_moe=emit_odml_lut_moe,
        )
    )
  counts = {}
  for key in signature_keys(model_t):
    counts[key] = {}
    for marker in marker_ops(model_t, key):
      counts[key][marker.name] = counts[key].get(marker.name, 0) + 1
  report = {
      "problems": problems,
      "signatures": sorted(signature_keys(model_t)),
      "marker_counts": counts,
      "sections": [dataclasses.asdict(s) for s in read_sections(litertlm_path)],
  }
  if strict and problems:
    raise ValueError(
        f"{litertlm_path} failed verification:\n" + "\n".join(problems)
    )
  return report
