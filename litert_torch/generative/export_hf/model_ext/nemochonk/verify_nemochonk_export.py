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

The checks return a list of problems (empty when the graph is as expected).
"""

from collections.abc import Mapping, Sequence
import dataclasses
import math
from typing import Any

from flatbuffers import flexbuffers
from litert_torch.generative.export_hf.model_ext.nemochonk import config as config_lib
from litert_torch.generative.export_hf.model_ext.nemochonk import extension as extension_lib
from litert_torch.generative.export_hf.model_ext.nemochonk import patch

from tensorflow.lite.python import schema_py_generated as schema  # pylint: disable=g-direct-tensorflow-import

MOE_MARKER = "CUSTOM:moe"
TOPK_MARKER = "TOPK_V2"
SHORT_CONV_STEP = "odml.short_conv_step"
CACHE_UPDATE = "odml.cache_update"
RMS_NORM = "odml.rms_norm"

_FLOAT32 = schema.TensorType.FLOAT32
_INT32 = schema.TensorType.INT32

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
) -> list[ExpectedOp]:
  """Returns the marker ops the model emits, in trace order."""
  ops: list[ExpectedOp] = []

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
        add(MOE_MARKER, ROUTED_EXPERTS, j, is_composite=False)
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
  # A `None` shape entry leaves that operand unchecked.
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


def check_signature(
    model_t: Any,
    signature_key: str,
    cfg: config_lib.NemoChonkConfig,
    *,
    moe_implementation: str = patch.MOE_IMPLEMENTATION_CUSTOM_OP,
    composites: bool = True,
) -> list[str]:
  """Checks one signature of an exported graph.

  Args:
    model_t: The unpacked model.
    signature_key: `decode` or `prefill_{length}`.
    cfg: The config of the exported model.
    moe_implementation: `custom_op` or `decomposed`.
    composites: Whether the graph was exported with composites.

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

  # Marker sequence.
  expected = expected_ops(
      cfg, moe_implementation=moe_implementation, composites=composites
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
  for marker, want in zip(markers, expected):
    where = f"{want.name} (block {want.block}, {want.role})"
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
) -> list[str]:
  """Checks every signature of an exported prefill/decode graph.

  Args:
    model: Path, bytes or unpacked `ModelT` of the `.tflite`.
    cfg: The config of the exported model.
    moe_implementation: `custom_op` or `decomposed`.
    composites: Whether the graph was exported with composites.
    prefill_lengths: If given, the exact prefill signatures expected.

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
        )
    )
  return problems
