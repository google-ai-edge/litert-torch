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
"""Predefined Qwen4 / Qwen4-Exp export presets for reproducible runs."""

from collections.abc import Mapping
import dataclasses
from typing import Any

# Prime block count P=65537 (2^16 + 1) with compress_ratio=4 yields a 262,148
# token QSA cache, which LiteRT-LM resizes at load time to 262,144 (exact 256K)
# or any smaller --max_num_tokens (default 4096).
QSA_256K_DYNAMIC_BLOCKS = 65537

# Prime block count P=262147 (2^18 + 3) with compress_ratio=4 yields a
# 1,048,588 token QSA cache, which LiteRT-LM resizes at load time to 1,048,576
# (exact 1M) or any smaller --max_num_tokens.
QSA_1M_DYNAMIC_BLOCKS = 262147

# Default square vision resolution (768x768 = 2304 patches = 576 visual tokens
# with patch_size=16, spatial_merge_size=2), matching HF Qwen4's
# `num_position_embeddings = 2304` and canonical `LlmMetadataProto.pbtext`.
DEFAULT_VISION_IMAGE_SIZE = 768


@dataclasses.dataclass(frozen=True)
class ExportPreset:
  """Named collection of CLI flag defaults for `export_main`."""

  name: str
  description: str
  flag_overrides: Mapping[str, Any]


def _moe_flags(
    *,
    recipe: str = "m48h4_moe",
    qsa_dynamic_blocks: int | None = None,
    max_num_tokens: int | None = None,
    experimental_use_fp16: bool = True,
    export_vision_encoder: bool = False,
    ple_lookup_on_cpu: bool = False,
    fuse_hc_down_inject: bool = False,
    pre_flatten_moe_experts: bool = False,
) -> dict[str, Any]:
  """MoE flags; `qsa_dynamic_blocks=None` keeps the fixed 4096 QSA cache."""
  flags_dict: dict[str, Any] = {
      "recipe": recipe,
      "use_qsa_composites": True,
      "use_v2": True,
      "delete_in_memory_params": True,
      "externalize_weights": True,
      "externalize_moe_weights": False,
      "experimental_use_fp16": experimental_use_fp16,
      "default_reasoning_effort": "high",
  }
  if qsa_dynamic_blocks is not None:
    flags_dict["enable_qsa_indexer"] = True
    flags_dict["qsa_dynamic_blocks"] = qsa_dynamic_blocks
  if max_num_tokens is not None:
    flags_dict["max_num_tokens"] = max_num_tokens
  if export_vision_encoder:
    flags_dict["export_vision_encoder"] = True
    flags_dict["vision_image_size"] = DEFAULT_VISION_IMAGE_SIZE
  if ple_lookup_on_cpu:
    flags_dict["ple_lookup_on_cpu"] = True
  if fuse_hc_down_inject:
    flags_dict["fuse_hc_down_inject"] = True
  if pre_flatten_moe_experts:
    flags_dict["pre_flatten_moe_experts"] = True
  return flags_dict


EXPORT_PRESETS: dict[str, ExportPreset] = {
    "35b_moe_ple_qsa256k_m48h4": ExportPreset(
        name="35b_moe_ple_qsa256k_m48h4",
        description=(
            "35B MoE + PLE text, m48h4_moe, 256K dynamic QSA (P=65537)."
        ),
        flag_overrides=_moe_flags(
            qsa_dynamic_blocks=QSA_256K_DYNAMIC_BLOCKS,
        ),
    ),
    "35b_moe_ple_qsa256k_m48h8": ExportPreset(
        name="35b_moe_ple_qsa256k_m48h8",
        description=(
            "35B MoE + PLE text, m48h8_moe (INT8 lm_head/embeddings), 256K"
            " dynamic QSA (P=65537)."
        ),
        flag_overrides=_moe_flags(
            recipe="m48h8_moe",
            qsa_dynamic_blocks=QSA_256K_DYNAMIC_BLOCKS,
        ),
    ),
    "35b_moe_ple_qsa256k_cw_b32": ExportPreset(
        name="35b_moe_ple_qsa256k_cw_b32",
        description=(
            "35B MoE + PLE text, recommended default cw_b32_moe (~17.1 GiB,"
            " single-pass fast-decode OCTAV CW MoE + OCTAV b32 backbone, no"
            " rotation / no extra WebGPU kernel patches), 256K dynamic QSA"
            " (P=65537)."
        ),
        flag_overrides=_moe_flags(
            recipe="cw_b32_moe",
            qsa_dynamic_blocks=QSA_256K_DYNAMIC_BLOCKS,
        ),
    ),
    "35b_moe_vl_ple_qsa1m_rc": ExportPreset(
        name="35b_moe_vl_ple_qsa1m_rc",
        description=(
            "35B MoE + PLE VLM (768px vision, 576 tokens), flagship Day-0 RC"
            " (256K default context / 1M dynamic QSA P=262147, CPU PLE offload,"
            " fused HC down/inject FC, pre-flattened MoE experts). Pair with a"
            " pre-quantized `quantize_safetensor --recipe_mode=rc_b32`"
            " checkpoint (`--model_dir=$PREQUANT_DIR --recipe=none`) and native"
            " INT8 QSA KV calibration (see README)."
        ),
        flag_overrides=_moe_flags(
            recipe="cw_b32_moe",
            qsa_dynamic_blocks=QSA_1M_DYNAMIC_BLOCKS,
            max_num_tokens=262144,
            export_vision_encoder=True,
            ple_lookup_on_cpu=True,
            fuse_hc_down_inject=True,
            pre_flatten_moe_experts=True,
        ),
    ),
    "35b_moe_vl_ple_qsa256k_cw_b32": ExportPreset(
        name="35b_moe_vl_ple_qsa256k_cw_b32",
        description=(
            "35B MoE + PLE VLM (768px vision), recommended default cw_b32_moe"
            " (single-pass fast-decode OCTAV CW MoE + OCTAV b32 backbone, no"
            " rotation), 256K dynamic QSA (P=65537)."
        ),
        flag_overrides=_moe_flags(
            recipe="cw_b32_moe",
            qsa_dynamic_blocks=QSA_256K_DYNAMIC_BLOCKS,
            export_vision_encoder=True,
        ),
    ),
    "35b_moe_vl_ple_qsa256k_m48h8": ExportPreset(
        name="35b_moe_vl_ple_qsa256k_m48h8",
        description=(
            "35B MoE + PLE VLM (768px vision), high-precision m48h8_moe (INT8"
            " backbone/lm_head/embeddings), 256K dynamic QSA (P=65537)."
        ),
        flag_overrides=_moe_flags(
            recipe="m48h8_moe",
            qsa_dynamic_blocks=QSA_256K_DYNAMIC_BLOCKS,
            export_vision_encoder=True,
        ),
    ),
    "35b_moe_ple_qsa4k_m48h4": ExportPreset(
        name="35b_moe_ple_qsa4k_m48h4",
        description="35B MoE + PLE text, m48h4_moe, fixed 4096 QSA composites.",
        flag_overrides=_moe_flags(),
    ),
    "35b_moe_ple_qsa4k_m48h8": ExportPreset(
        name="35b_moe_ple_qsa4k_m48h8",
        description=(
            "35B MoE + PLE text, m48h8_moe (INT8 lm_head/embeddings), fixed"
            " 4096 QSA composites."
        ),
        flag_overrides=_moe_flags(recipe="m48h8_moe"),
    ),
}


def resolve_preset(name: str) -> ExportPreset:
  """Returns the `ExportPreset` for `name` (case-insensitive)."""
  key = name.strip().lower()
  if key not in EXPORT_PRESETS:
    available = ", ".join(sorted(EXPORT_PRESETS))
    raise ValueError(f"Unknown --preset={name!r}. Available: {available}")
  return EXPORT_PRESETS[key]


def format_presets_table() -> str:
  """Formats all built-in presets and their descriptions."""
  width = max(len(name) for name in EXPORT_PRESETS)
  lines = ["Available Qwen4 export presets:"]
  for name in sorted(EXPORT_PRESETS):
    preset = EXPORT_PRESETS[name]
    lines.append(f"  {name:<{width}}  {preset.description}")
  return "\n".join(lines)
