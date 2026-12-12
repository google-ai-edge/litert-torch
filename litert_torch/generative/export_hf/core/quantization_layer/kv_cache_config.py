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
"""Torch-free KV cache quantization config parsing and scale loading.

Aligns with the v1 `"kv_cache"` manifest schema (`schema_version == 1`) so
static per-tensor INT8 KV cache quantization (`mode == "static"`) and future
dynamic rotated KV cache quantization (`mode == "dynamic"`, per-head Hadamard
rotation) share one forward-compatible `quantization_config["kv_cache"]` block.
"""

from collections.abc import Mapping
import json
import math
import struct
from typing import Any

KV_CACHE_SCHEMA_VERSION = 1
MIN_KV_SCALE = 1e-6
VALID_PERCENTILES = frozenset({"p99_99", "p99_9", "mse", "max"})
_SUPPORTED_STATIC_SCALE_SCHEMES = frozenset(
    {"symmetric", "symmetric_absmax", "per_tensor_symmetric"}
)


def _to_float32(val: float) -> float:
  """Round-trips a Python float through IEEE-754 float32."""
  try:
    return struct.unpack("<f", struct.pack("<f", val))[0]
  except OverflowError:
    return math.copysign(math.inf, val)


def validate_kv_scale(scale: Any, label: str) -> float:
  """Validates that `scale` is a finite positive float32 with finite 1/scale."""
  if isinstance(scale, bool):
    raise ValueError(f"KV scale for {label} must be a float, got bool.")
  val = float(scale)
  if not math.isfinite(val) or val <= 0.0:
    raise ValueError(
        f"KV scale for {label} must be finite and positive; got {val!r}."
    )
  f32 = _to_float32(val)
  if not math.isfinite(f32) or f32 <= 0.0:
    raise ValueError(
        f"KV scale for {label} underflows/overflows float32; got {val!r}."
    )
  inv_f32 = _to_float32(1.0 / f32)
  if not math.isfinite(inv_f32) or inv_f32 <= 0.0:
    raise ValueError(
        f"Reciprocal 1.0 / float32({val!r}) for {label} is non-finite."
    )
  return val


def _validate_non_bool_int(val: Any, label: str) -> int:
  if isinstance(val, bool) or not isinstance(val, int):
    raise ValueError(f"{label} must be an integer, got {val!r}.")
  return val


def _stat_value(stats: Mapping[str, Any], percentile: str) -> float:
  """Extracts the requested percentile, mse_opt, or max magnitude."""
  if percentile == "max":
    if "max_abs" in stats:
      val = float(stats["max_abs"])
    elif "max" in stats:
      val = float(stats["max"])
    else:
      raise KeyError("Expected 'max_abs' or 'max' in activation stats entry.")
  elif percentile == "mse":
    if "mse_opt" in stats:
      val = float(stats["mse_opt"])
    else:
      raise KeyError("Expected 'mse_opt' in activation stats entry.")
  elif percentile in stats:
    val = float(stats[percentile])
  else:
    raise KeyError(f"Percentile {percentile!r} missing from activation stats.")
  if not math.isfinite(val) or val < 0.0:
    raise ValueError(
        f"Activation stat {percentile!r} must be finite and non-negative; got"
        f" {val!r}."
    )
  return val


def parse_kv_cache_quant_config(
    kv_cfg: Mapping[str, Any] | None,
) -> dict[int, tuple[float, float]] | None:
  """Parses a `quantization_config["kv_cache"]` block for Converter V2 export.

  Supports v1 static symmetric per-tensor INT8 KV cache (`mode == "static"`).
  Fails closed with `NotImplementedError` for dynamic, rotated, sub-8-bit, or
  groupwise KV cache configs rather than silently exporting float KV caches.

  Args:
    kv_cfg: The `quantization_config["kv_cache"]` mapping, or `None`.

  Returns:
    Mapping of `{layer_idx: (k_scale, v_scale)}` for static INT8 KV, or `None`
    if KV cache quantization is disabled (`kv_cfg is None` or `mode == "none"`).

  Raises:
    NotImplementedError: If `kv_cfg` requests dynamic, rotated, groupwise,
      asymmetric, or non-8-bit KV cache quantization not yet supported by LiteRT
      runtime lowering.
    ValueError: If `kv_cfg` has an invalid schema version, mode, layer_idx, or
      invalid/missing layer scales.
  """
  if not kv_cfg:
    return None
  if not isinstance(kv_cfg, Mapping):
    raise ValueError(
        f"kv_cache config must be a mapping, got {type(kv_cfg).__name__}."
    )

  schema_version = kv_cfg.get("schema_version", KV_CACHE_SCHEMA_VERSION)
  if (
      isinstance(schema_version, bool)
      or schema_version != KV_CACHE_SCHEMA_VERSION
  ):
    raise ValueError(
        f"Unsupported kv_cache schema_version {schema_version!r}; expected"
        f" {KV_CACHE_SCHEMA_VERSION}."
    )

  raw_mode = kv_cfg.get("mode")
  if not isinstance(raw_mode, str) or not raw_mode.strip():
    raise ValueError(
        "Non-empty kv_cache config must specify an explicit string 'mode'"
        f" ('none', 'static', or 'dynamic'); got {raw_mode!r}."
    )
  mode = raw_mode.strip().lower()
  if mode == "none":
    return None

  rotation = kv_cfg.get("rotation")
  if rotation is not None:
    if not isinstance(rotation, Mapping):
      raise ValueError(
          f"kv_cache.rotation must be a mapping or None, got {rotation!r}."
      )
    k_rot = str(rotation.get("k_type", "none")).strip().lower()
    v_rot = str(rotation.get("v_type", "none")).strip().lower()
    if k_rot != "none" or v_rot != "none":
      raise NotImplementedError(
          f"Rotated KV cache quantization (k_type={k_rot!r}, v_type={v_rot!r})"
          " is not yet supported by export_hf runtime lowering."
      )
    if bool(rotation.get("fold_v_inverse_into_o_proj", False)):
      raise NotImplementedError(
          "kv_cache.rotation.fold_v_inverse_into_o_proj=True is not yet"
          " supported by export_hf runtime lowering."
      )

  if mode == "dynamic":
    raise NotImplementedError(
        "Dynamic KV cache quantization (mode='dynamic') is not yet supported"
        " by export_hf runtime lowering."
    )
  if mode != "static":
    raise ValueError(
        f"Unsupported kv_cache mode {mode!r}; expected 'none', 'static', or"
        " 'dynamic'."
    )

  group_size = kv_cfg.get("group_size")
  if group_size is not None:
    raise NotImplementedError(
        "Static KV cache quantization only supports per-tensor scales"
        f" (group_size=None); got group_size={group_size!r}."
    )

  scale_scheme_raw = kv_cfg.get("scale_scheme")
  if scale_scheme_raw is not None:
    scale_scheme = str(scale_scheme_raw).strip().lower()
    if scale_scheme not in _SUPPORTED_STATIC_SCALE_SCHEMES:
      raise NotImplementedError(
          f"Unsupported kv_cache scale_scheme {scale_scheme_raw!r}; expected"
          f" one of {sorted(_SUPPORTED_STATIC_SCALE_SCHEMES)}."
      )

  k_bits = _validate_non_bool_int(kv_cfg.get("k_bits", 8), "kv_cache.k_bits")
  v_bits = _validate_non_bool_int(kv_cfg.get("v_bits", 8), "kv_cache.v_bits")
  if k_bits != 8 or v_bits != 8:
    raise NotImplementedError(
        "Static KV cache quantization currently supports 8-bit K/V only; got"
        f" k_bits={k_bits}, v_bits={v_bits}."
    )

  layers = kv_cfg.get("layers")
  if not isinstance(layers, list) or not layers:
    raise ValueError(
        "Static kv_cache config must include a non-empty 'layers' list with"
        " 'layer_idx', 'k_scale', and 'v_scale'."
    )

  scales: dict[int, tuple[float, float]] = {}
  for entry in layers:
    if not isinstance(entry, Mapping):
      raise ValueError(f"Invalid kv_cache.layers entry: {entry!r}")
    if "layer_idx" not in entry:
      raise ValueError(f"kv_cache.layers entry is missing 'layer_idx': {entry}")
    layer_idx = _validate_non_bool_int(
        entry["layer_idx"], "kv_cache.layers[].layer_idx"
    )
    if layer_idx < 0:
      raise ValueError(f"layer_idx must be non-negative, got {layer_idx}.")
    if layer_idx in scales:
      raise ValueError(f"Duplicate layer_idx {layer_idx} in kv_cache.layers.")

    # Fail closed on unsupported per-layer v1 overrides.
    for rot_key in ("k_rotation_type", "v_rotation_type"):
      if rot_key in entry and entry[rot_key] is not None:
        rot_val = str(entry[rot_key]).strip().lower()
        if rot_val != "none":
          raise NotImplementedError(
              f"Per-layer rotation {rot_key}={entry[rot_key]!r} on layer"
              f" {layer_idx} is not yet supported."
          )
    for bits_key in ("k_bits", "v_bits"):
      if bits_key in entry and entry[bits_key] is not None:
        bits_val = _validate_non_bool_int(
            entry[bits_key], f"kv_cache.layers[{layer_idx}].{bits_key}"
        )
        if bits_val != 8:
          raise NotImplementedError(
              f"Per-layer {bits_key}={bits_val} on layer {layer_idx} is not"
              " supported; expected 8."
          )
    if entry.get("group_size") is not None:
      raise NotImplementedError(
          f"Per-layer group_size={entry['group_size']!r} on layer {layer_idx}"
          " is not supported; expected None."
      )

    if "k_scale" not in entry or "v_scale" not in entry:
      raise ValueError(
          f"Static kv_cache.layers[{layer_idx}] is missing 'k_scale' or"
          " 'v_scale'."
      )
    k_scale = validate_kv_scale(entry["k_scale"], f"layer {layer_idx} k_scale")
    v_scale = validate_kv_scale(entry["v_scale"], f"layer {layer_idx} v_scale")
    scales[layer_idx] = (k_scale, v_scale)
  return scales


def load_kv_cache_scales(
    scales_json: str,
    percentile: str = "p99_99",
) -> dict[int, tuple[float, float]]:
  """Loads per-layer symmetric INT8 KV scales from a JSON file.

  Supports:
    - `calibrate_qsa_kv_int8` calibration JSON (`activation_stats` or `scales`),
      matching `patch_int8_kv_cache.load_scales`.
    - v1 `kv_cache` manifest/config JSON (`mode` / `schema_version`).

  Args:
    scales_json: Path to the calibration or v1 `kv_cache` JSON file.
    percentile: Statistic key to convert from `activation_stats` into an INT8
      scale (`val / 127.0`). Must be one of `p99_99`, `p99_9`, `mse`, or `max`.

  Returns:
    Non-empty mapping of `{layer_index: (scale_k, scale_v)}`.

  Raises:
    NotImplementedError: If `scales_json` contains an unsupported v1 KV cache
      mode/rotation/bit-width.
    ValueError: If `percentile` is unsupported, the JSON schema is invalid,
      scales are invalid, or the resulting scale map is empty.
  """
  if percentile not in VALID_PERCENTILES:
    raise ValueError(
        f"Unsupported percentile {percentile!r}; expected one of"
        f" {sorted(VALID_PERCENTILES)}."
    )

  with open(scales_json, "r", encoding="utf-8") as f:
    payload = json.load(f)

  if not isinstance(payload, Mapping):
    raise ValueError(
        f"Expected JSON object in {scales_json!r}, got"
        f" {type(payload).__name__}."
    )

  if (
      "activation_stats" not in payload
      and "scales" not in payload
      and ("mode" in payload or "schema_version" in payload)
  ):
    parsed = parse_kv_cache_quant_config(payload)
    if parsed is None:
      raise ValueError(f"kv_cache config in {scales_json!r} is disabled.")
    return parsed

  scales: dict[int, tuple[float, float]] = {}
  if "activation_stats" in payload:
    for layer_key, layer_stats in payload["activation_stats"].items():
      layer_idx = int(layer_key)
      k_mag = _stat_value(layer_stats["k_post"], percentile)
      v_mag = _stat_value(layer_stats["v"], percentile)
      k_scale = validate_kv_scale(
          max(k_mag / 127.0, MIN_KV_SCALE), f"layer {layer_idx} k_scale"
      )
      v_scale = validate_kv_scale(
          max(v_mag / 127.0, MIN_KV_SCALE), f"layer {layer_idx} v_scale"
      )
      scales[layer_idx] = (k_scale, v_scale)
  elif "scales" in payload:
    for layer_key, pair in payload["scales"].items():
      layer_idx = int(layer_key)
      if not isinstance(pair, (list, tuple)) or len(pair) != 2:
        raise ValueError(
            f"Expected [k_scale, v_scale] pair for layer {layer_idx}; got"
            f" {pair!r}."
        )
      k_scale = validate_kv_scale(pair[0], f"layer {layer_idx} k_scale")
      v_scale = validate_kv_scale(pair[1], f"layer {layer_idx} v_scale")
      scales[layer_idx] = (k_scale, v_scale)
  else:
    raise ValueError(
        f"Unrecognized scales JSON format in {scales_json!r}; expected"
        " 'activation_stats', 'scales', or a v1 'kv_cache' config."
    )
  if not scales:
    raise ValueError(f"No KV cache layer scales found in {scales_json!r}.")
  return scales


def build_static_kv_cache_config(
    scales: Mapping[int, tuple[float, float]],
    *,
    percentile: str | None = None,
) -> dict[str, Any]:
  """Builds a v1-aligned static INT8 `kv_cache` config block from scales."""
  block: dict[str, Any] = {
      "schema_version": KV_CACHE_SCHEMA_VERSION,
      "mode": "static",
      "scale_scheme": "symmetric_absmax",
      "k_bits": 8,
      "v_bits": 8,
      "group_size": None,
      "rotation": {
          "placement": "orthogonal_pair",
          "k_type": "none",
          "v_type": "none",
          "sign_generator": "none",
          "seed": 0,
          "fold_v_inverse_into_o_proj": False,
      },
      "layers": [
          {
              "layer_idx": int(layer_idx),
              "k_scale": float(k_scale),
              "v_scale": float(v_scale),
          }
          for layer_idx, (k_scale, v_scale) in sorted(scales.items())
      ],
  }
  if percentile is not None:
    block["percentile"] = percentile
  return block
