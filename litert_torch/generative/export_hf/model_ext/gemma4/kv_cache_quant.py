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
"""Static INT8 KV cache quantization of Gemma 4 global attention layers.

`--kv_scales_json=<path>` (with `--kv_percentile`, default `p99_99`) stores the
KV caches of the listed `full_attention` layers as symmetric per-tensor INT8:
`odml.cache_update` quantizes the new K/V on write and `odml.sdpa_transposed`
reads the integer caches with `scale_k` / `scale_v`. This halves the memory of
the caches that grow with the context length. Sliding-window layers keep their
float ring buffers.

When `--kv_scales_json` contains a `channel_scales` table (e.g. written by
`calibrate_kv_int8 --equalize`), export-time per-channel equalization is enabled
for those global layers: Q/K norm gains are folded by `* m_k` / `/ m_k`, V is
scaled by `1 / m_v` before `odml.cache_update`, and `odml.sdpa_transposed`
output is scaled by `m_v`.

The JSON is anything `kv_cache_config.load_kv_cache_scales` reads, e.g. the
output of `calibrate_kv_int8`.
"""

from collections.abc import Mapping, Sequence
import json
import math
import struct
from typing import Any

from litert_torch.generative.export_hf.core.quantization_layer import kv_cache_config

KV_SCALES_JSON = "kv_scales_json"
KV_PERCENTILE = "kv_percentile"
EXTRA_KWARGS_KEYS = (KV_SCALES_JSON, KV_PERCENTILE)

CHANNEL_SCALES_KEY = "channel_scales"
EQUALIZATION_KEY = "equalization"

_DEFAULT_PERCENTILE = "p99_99"
_GLOBAL_LAYER_TYPE = "full_attention"
_ROTATED_PAIR_REL_TOL = 1e-6


def get_global_head_dim(text_config: Any, layer_idx: int | None = None) -> int:
  """Returns the head dimension of a global (`full_attention`) Gemma 4 layer."""
  per_layer_config = getattr(text_config, "per_layer_config", None)
  if layer_idx is not None and per_layer_config is not None:
    layer_cfg = None
    if isinstance(per_layer_config, Mapping):
      layer_cfg = per_layer_config.get(layer_idx)
      if layer_cfg is None:
        layer_cfg = per_layer_config.get(str(layer_idx))
    elif isinstance(per_layer_config, Sequence) and not isinstance(
        per_layer_config, (str, bytes)
    ):
      if 0 <= layer_idx < len(per_layer_config):
        layer_cfg = per_layer_config[layer_idx]
    if layer_cfg is not None:
      hd = (
          layer_cfg.get("head_dim")
          if isinstance(layer_cfg, Mapping)
          else getattr(layer_cfg, "head_dim", None)
      )
      if hd:
        return int(hd)
  global_hd = getattr(text_config, "global_head_dim", None)
  if global_hd:
    return int(global_hd)
  try:
    head_dim = getattr(text_config, "head_dim", None)
  except AttributeError:
    head_dim = None
  if head_dim:
    return int(head_dim)
  raise ValueError(
      "Cannot determine global head_dim from Gemma 4 text config."
  )


_SUPPORTED_FULL_ATTENTION_ROPE_TYPES = frozenset({"default", "proportional"})


def _to_float32(val: float) -> float:
  return float(struct.unpack("<f", struct.pack("<f", float(val)))[0])


def get_full_attention_rope_angles(text_config: Any, head_dim: int) -> int:
  """Returns the number of rotated RoPE channel pairs for global layers."""
  rope_params = getattr(text_config, "rope_parameters", None)
  layer_params: Mapping[str, Any] | None = None
  if isinstance(rope_params, Mapping):
    full_params = rope_params.get(_GLOBAL_LAYER_TYPE)
    layer_params = (
        full_params if isinstance(full_params, Mapping) else rope_params
    )
  raw_rope_type = (
      layer_params.get("rope_type", "default")
      if layer_params is not None
      else "default"
  )
  rope_type = "default" if raw_rope_type is None else str(raw_rope_type)
  if rope_type not in _SUPPORTED_FULL_ATTENTION_ROPE_TYPES:
    raise ValueError(
        f"Unsupported full_attention rope_type {rope_type!r}; supported"
        f" types are {sorted(_SUPPORTED_FULL_ATTENTION_ROPE_TYPES)}."
    )
  if rope_type == "proportional":
    raw_factor = (
        layer_params.get("partial_rotary_factor", 1.0)
        if layer_params is not None
        else 1.0
    )
    partial_rotary_factor = 1.0 if raw_factor is None else float(raw_factor)
    if not math.isfinite(partial_rotary_factor) or not (
        0.0 <= partial_rotary_factor <= 1.0
    ):
      raise ValueError(
          f"Invalid full_attention partial_rotary_factor"
          f" {partial_rotary_factor!r}; expected a finite value in [0, 1]."
      )
    return int(partial_rotary_factor * head_dim // 2)
  # Matches HF Gemma4TextRotaryEmbedding.compute_default_rope_parameters and
  # patch.py:_get_rope_proportion: when rope_type == "default", all
  # head_dim // 2 pairs rotate regardless of partial_rotary_factor.
  return head_dim // 2


def _validate_float32_positive_with_reciprocal(val: Any, label: str) -> float:
  """Checks that `val` is finite & positive in float32 with finite 1/val."""
  if isinstance(val, bool) or not isinstance(val, (int, float)):
    raise ValueError(
        f"{label} must be a positive finite number, got {val!r}."
    )
  f64 = float(val)
  if not math.isfinite(f64) or f64 <= 0.0:
    raise ValueError(
        f"{label} must be finite and strictly positive, got {f64!r}."
    )
  try:
    f32 = float(struct.unpack("<f", struct.pack("<f", f64))[0])
  except OverflowError as exc:
    raise ValueError(
        f"{label} overflows float32: {f64!r}."
    ) from exc
  if not math.isfinite(f32) or f32 <= 0.0:
    raise ValueError(
        f"{label} underflows or is non-finite in float32: {f64!r}."
    )
  try:
    inv_f32 = float(struct.unpack("<f", struct.pack("<f", 1.0 / f32))[0])
  except (OverflowError, ZeroDivisionError) as exc:
    raise ValueError(
        f"{label} has non-finite float32 reciprocal (1 / {f32!r})."
    ) from exc
  if not math.isfinite(inv_f32) or inv_f32 <= 0.0:
    raise ValueError(
        f"{label} has non-finite float32 reciprocal (1 / {f32!r})."
    )
  return f64


def _validate_channel_scale_vector(
    raw: Any,
    *,
    expected_len: int,
    label: str,
) -> tuple[float, ...]:
  """Validates a per-channel equalization scale vector."""
  if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
    raise ValueError(
        f"{label} must be a sequence of floats, got {type(raw).__name__}."
    )
  if len(raw) != expected_len:
    raise ValueError(
        f"{label} must have length {expected_len}, got {len(raw)}."
    )
  return tuple(
      _validate_float32_positive_with_reciprocal(item, f"{label}[{idx}]")
      for idx, item in enumerate(raw)
  )


def validate_kv_cache_quant(
    text_config: Any,
    scales: Mapping[int, Sequence[float]] | None,
    channel_scales: Mapping[int, tuple[Sequence[float], Sequence[float]]]
    | None = None,
    *,
    source: str = "kv_cache_scales",
) -> tuple[
    dict[int, tuple[float, float]] | None,
    dict[int, tuple[tuple[float, ...], tuple[float, ...]]] | None,
]:
  """Validates per-layer INT8 KV scales and optional channel equalization maps.

  Used by both the `--kv_scales_json` path and direct `ExportableModuleConfig`
  keyword maps so neither can bypass Gemma 4 invariants.

  Args:
    text_config: The Gemma 4 text config.
    scales: `{layer_idx: (k_scale, v_scale)}` or `None`.
    channel_scales: `{layer_idx: (m_k, m_v)}` or `None`.
    source: Human-readable origin for error messages.

  Returns:
    Normalized `(scales, channel_scales)` dicts, or `(None, None)`.

  Raises:
    ValueError: On any invalid layer index, non-global or KV-shared layer,
      float32/reciprocal range failure, dimension mismatch, unequal rotated
      pair, or non-1/127 scale under equalization.
  """
  if scales is None and channel_scales is None:
    return None, None
  if not isinstance(scales, Mapping) or not scales:
    raise ValueError(f"{source} must be a non-empty mapping of layer scales.")

  normalized_scales: dict[int, tuple[float, float]] = {}
  for raw_layer, pair in scales.items():
    if isinstance(raw_layer, bool) or not isinstance(raw_layer, int):
      raise ValueError(
          f"{source} layer key must be an int, got {raw_layer!r}."
      )
    if (
        not isinstance(pair, Sequence)
        or isinstance(pair, (str, bytes))
        or len(pair) != 2
    ):
      raise ValueError(
          f"{source}[{raw_layer}] must be a (k_scale, v_scale) pair, got"
          f" {pair!r}."
      )
    sk = _validate_float32_positive_with_reciprocal(
        pair[0], f"{source}[{raw_layer}] k_scale"
    )
    sv = _validate_float32_positive_with_reciprocal(
        pair[1], f"{source}[{raw_layer}] v_scale"
    )
    normalized_scales[raw_layer] = (sk, sv)

  layer_types = getattr(text_config, "layer_types", None)
  if not layer_types:
    raise ValueError(
        f"{source} needs `layer_types` in the model config to tell"
        " global attention layers from sliding-window layers."
    )
  out_of_range = sorted(
      i for i in normalized_scales if not 0 <= i < len(layer_types)
  )
  if out_of_range:
    raise ValueError(
        f"{source} has scales for layers {out_of_range}, but the"
        f" model has layers 0..{len(layer_types) - 1}."
    )
  not_global = sorted(
      i for i in normalized_scales if layer_types[i] != _GLOBAL_LAYER_TYPE
  )
  if not_global:
    raise ValueError(
        f"{source} has scales for layers {not_global}, which are not"
        f" `{_GLOBAL_LAYER_TYPE}` layers. Only the KV caches of global"
        " attention layers can be stored as INT8; sliding-window layers keep"
        " float ring buffers."
    )
  if getattr(text_config, "num_kv_shared_layers", 0):
    # A KV-shared layer attends over its donor's cache, but would look up the
    # scales on its own (dummy) cache layer.
    raise ValueError(
        f"{source} is not supported for models with KV-shared layers"
        " (`num_kv_shared_layers > 0`)."
    )

  if channel_scales is None:
    return normalized_scales, None

  if not isinstance(channel_scales, Mapping) or not channel_scales:
    raise ValueError(
        f"'{CHANNEL_SCALES_KEY}' in {source} must be a non-empty mapping."
    )

  normalized_cs: dict[int, tuple[tuple[float, ...], tuple[float, ...]]] = {}
  for raw_layer, pair in channel_scales.items():
    if isinstance(raw_layer, bool) or not isinstance(raw_layer, int):
      raise ValueError(
          f"Invalid layer key {raw_layer!r} in '{CHANNEL_SCALES_KEY}' of"
          f" {source}."
      )
    if (
        not isinstance(pair, Sequence)
        or isinstance(pair, (str, bytes))
        or len(pair) != 2
    ):
      raise ValueError(
          f"'{CHANNEL_SCALES_KEY}[{raw_layer}]' in {source} must be a"
          " (m_k, m_v) pair."
      )
    if raw_layer not in normalized_scales:
      # Check layer-set mismatch cleanly after parsing keys, or reject unknown
      # layer indices before head_dim lookup.
      if not 0 <= raw_layer < len(layer_types):
        raise ValueError(
            f"'{CHANNEL_SCALES_KEY}' layer set"
            f" {sorted(channel_scales)} in {source} differs from 'scales'"
            f" layer set {sorted(normalized_scales)}."
        )
    head_dim = get_global_head_dim(text_config, raw_layer)
    k_vec = _validate_channel_scale_vector(
        pair[0],
        expected_len=head_dim,
        label=f"{source} {CHANNEL_SCALES_KEY}[{raw_layer}].k",
    )
    v_vec = _validate_channel_scale_vector(
        pair[1],
        expected_len=head_dim,
        label=f"{source} {CHANNEL_SCALES_KEY}[{raw_layer}].v",
    )
    rope_angles = get_full_attention_rope_angles(text_config, head_dim)
    half = head_dim // 2
    for d in range(rope_angles):
      partner = d + half
      if not math.isclose(
          k_vec[d], k_vec[partner], rel_tol=_ROTATED_PAIR_REL_TOL, abs_tol=0.0
      ):
        raise ValueError(
            f"{source} {CHANNEL_SCALES_KEY}[{raw_layer}].k has unequal"
            f" rotated pair ({d}, {partner}): {k_vec[d]!r} != {k_vec[partner]!r}."
        )
    normalized_cs[raw_layer] = (k_vec, v_vec)

  if set(normalized_cs) != set(normalized_scales):
    raise ValueError(
        f"'{CHANNEL_SCALES_KEY}' layer set {sorted(normalized_cs)} in"
        f" {source} differs from 'scales' layer set {sorted(normalized_scales)}."
    )

  expected_eq_scale_f32 = _to_float32(1.0 / 127.0)
  for layer_idx, (sk, sv) in sorted(normalized_scales.items()):
    sk_f32 = _to_float32(sk)
    sv_f32 = _to_float32(sv)
    if sk_f32 != expected_eq_scale_f32 or sv_f32 != expected_eq_scale_f32:
      raise ValueError(
          f"{source} has '{CHANNEL_SCALES_KEY}' with layer {layer_idx}"
          f" INT8 scales float32=({sk_f32!r}, {sv_f32!r}) != 1/127"
          f" (float32={expected_eq_scale_f32!r})."
      )

  return normalized_scales, normalized_cs


def load_kv_cache_channel_scales(
    scales_json: str,
    text_config: Any,
    scales: Mapping[int, tuple[float, float]],
) -> dict[int, tuple[tuple[float, ...], tuple[float, ...]]] | None:
  """Loads and validates per-channel equalization scales if present in JSON.

  Args:
    scales_json: Path to `--kv_scales_json`.
    text_config: The Gemma 4 text config.
    scales: Already-validated per-layer INT8 KV scales from the same JSON.

  Returns:
    `{layer_index: (m_k, m_v)}` when `channel_scales` is present, or `None`
    otherwise.

  Raises:
    ValueError: If `channel_scales` violates any equalization invariant.
  """
  with open(scales_json, "r", encoding="utf-8") as f:
    payload = json.load(f)
  if not isinstance(payload, Mapping):
    raise ValueError(
        f"Expected JSON object in {scales_json!r}, got"
        f" {type(payload).__name__}."
    )
  if CHANNEL_SCALES_KEY not in payload or payload[CHANNEL_SCALES_KEY] is None:
    return None

  if "activation_stats" in payload:
    raise ValueError(
        f"{scales_json!r} contains both '{CHANNEL_SCALES_KEY}' and"
        " 'activation_stats'; equalized calibration files must omit"
        " 'activation_stats' (use 'raw_activation_stats') so 'scales' are used."
    )
  raw_scales = payload.get("scales")
  if not isinstance(raw_scales, Mapping) or not raw_scales:
    raise ValueError(
        f"{scales_json!r} has '{CHANNEL_SCALES_KEY}' without a non-empty"
        " 'scales' table."
    )

  raw_cs = payload[CHANNEL_SCALES_KEY]
  if not isinstance(raw_cs, Mapping) or not raw_cs:
    raise ValueError(
        f"'{CHANNEL_SCALES_KEY}' in {scales_json!r} must be a non-empty"
        " JSON object."
    )

  parsed_cs: dict[int, tuple[Any, Any]] = {}
  for layer_key, entry in raw_cs.items():
    try:
      layer_idx = int(layer_key)
    except (TypeError, ValueError) as exc:
      raise ValueError(
          f"Invalid layer key {layer_key!r} in '{CHANNEL_SCALES_KEY}' of"
          f" {scales_json!r}."
      ) from exc
    if layer_idx in parsed_cs:
      raise ValueError(
          f"Duplicate layer {layer_idx} in '{CHANNEL_SCALES_KEY}' of"
          f" {scales_json!r}."
      )
    if not isinstance(entry, Mapping) or "k" not in entry or "v" not in entry:
      raise ValueError(
          f"'{CHANNEL_SCALES_KEY}[{layer_idx}]' in {scales_json!r} must be an"
          " object with 'k' and 'v' vectors."
      )
    parsed_cs[layer_idx] = (entry["k"], entry["v"])

  _, channel_scales = validate_kv_cache_quant(
      text_config, scales, parsed_cs, source=repr(scales_json)
  )
  assert channel_scales is not None

  eq_meta = payload.get(EQUALIZATION_KEY)
  if eq_meta is not None:
    if not isinstance(eq_meta, Mapping):
      raise ValueError(
          f"'{EQUALIZATION_KEY}' in {scales_json!r} must be a JSON object."
      )
    first_layer = next(iter(sorted(channel_scales)))
    expected_hd = get_global_head_dim(text_config, first_layer)
    expected_rot = get_full_attention_rope_angles(text_config, expected_hd)
    expected_half = expected_hd // 2
    if (
        "rotated_channels" in eq_meta
        and int(eq_meta["rotated_channels"]) != expected_rot
    ):
      raise ValueError(
          f"'{EQUALIZATION_KEY}.rotated_channels'={eq_meta['rotated_channels']}"
          f" in {scales_json!r} does not match model config ({expected_rot})."
      )
    if (
        "pair_offset" in eq_meta
        and int(eq_meta["pair_offset"]) != expected_half
    ):
      raise ValueError(
          f"'{EQUALIZATION_KEY}.pair_offset'={eq_meta['pair_offset']} in"
          f" {scales_json!r} does not match model config ({expected_half})."
      )

  return channel_scales


def resolve_kv_cache_scales(
    export_config: Any, text_config: Any
) -> dict[int, tuple[float, float]] | None:
  """Resolves and validates the per-layer INT8 KV scales of an export.

  Args:
    export_config: The `ExportableModuleConfig` of the export.
    text_config: The Gemma 4 text config.

  Returns:
    `{layer_index: (k_scale, v_scale)}` for the layers to quantize, or `None`
    when `--kv_scales_json` is not set.

  Raises:
    ValueError: If the flags are inconsistent or a scale is given for a layer
      that is not a global attention layer of the model.
  """
  extra_kwargs = getattr(export_config, "extra_kwargs", None) or {}
  scales_json = str(extra_kwargs.get(KV_SCALES_JSON) or "").strip()
  percentile = extra_kwargs.get(KV_PERCENTILE)
  if not scales_json:
    if percentile:
      raise ValueError(
          f"--{KV_PERCENTILE} has no effect without --{KV_SCALES_JSON}."
      )
    return None

  raw_scales = kv_cache_config.load_kv_cache_scales(
      scales_json,
      percentile=str(percentile or _DEFAULT_PERCENTILE).strip(),
  )
  validated_scales, _ = validate_kv_cache_quant(
      text_config, raw_scales, None, source=f"--{KV_SCALES_JSON}"
  )
  return validated_scales


def resolve_kv_cache_quant(
    export_config: Any, text_config: Any
) -> tuple[
    dict[int, tuple[float, float]] | None,
    dict[int, tuple[tuple[float, ...], tuple[float, ...]]] | None,
]:
  """Resolves and validates both JSON and direct static KV cache scale maps."""
  extra_kwargs = getattr(export_config, "extra_kwargs", None) or {}
  scales_json = str(extra_kwargs.get(KV_SCALES_JSON) or "").strip()
  if scales_json:
    scales = resolve_kv_cache_scales(export_config, text_config)
    assert scales is not None
    channel_scales = load_kv_cache_channel_scales(
        scales_json, text_config, scales
    )
    return scales, channel_scales

  if extra_kwargs.get(KV_PERCENTILE):
    raise ValueError(
        f"--{KV_PERCENTILE} has no effect without --{KV_SCALES_JSON}."
    )

  direct_scales = getattr(export_config, "kv_cache_scales", None)
  direct_channel_scales = getattr(
      export_config, "kv_cache_channel_scales", None
  )
  if direct_scales is not None or direct_channel_scales is not None:
    return validate_kv_cache_quant(
        text_config,
        direct_scales,
        direct_channel_scales,
        source="kv_cache_scales",
    )
  return None, None
