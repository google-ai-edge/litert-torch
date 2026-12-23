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
r"""Offline OCTAV/MinMax pre-quantizer for Qwen4 safetensors checkpoints.

Reads a float/BF16 HuggingFace Qwen4 checkpoint shard-by-shard in parallel and
writes a pre-quantized, TFLite-packed safetensors checkpoint (`quant_method =
"litert_quant"`) ready for zero-copy Converter V2 meta-device export.

Default `--recipe_mode=rc_b32` (matching `recipe_35b_moe_rc.json`):
  - MoE experts (`mlp.experts.{gate_up_proj,down_proj}`): pre-flattened to
    `[out, E, 1, in]`, OCTAV INT4 BLOCKWISE_128 on `--outlier_moe_layers` and
    CHANNELWISE on all other layers, packed LSB-first `uint8` + `float16`
    scales.
  - PLE n-gram table (`ple_embedding.ngram_embedding.shard_<i>.weight`):
    OCTAV INT4 BLOCKWISE_128 (`rc_*`) or BLOCKWISE_32 (`cw_b32`), packed
    `uint8` + `float16` scales (sharded, avoiding `--ple_export_rows` and
    `splice_ple`).
  - Backbone FCs (`in_proj_qkv`, `in_proj_z/b/a`, `out_proj`, `q/k/v/o_proj`,
    and dense `.mlp.{gate,up,down}_proj`): OCTAV INT4 BLOCKWISE_32 (`rc_b32`/
    `cw_b32`) or Hadamard-256 CW INT4 (`rc_h256`).
  - Hyper-connection mixers (`input_mix_weight_down`, `block_inject_weight`,
    `input_mix_weight_up`): symmetric per-channel INT8 (`rc_b32`) or OCTAV INT4
    BLOCKWISE_32 (`cw_b32`/`rc_h256`).
  - `embed_tokens`: OCTAV INT4 BLOCKWISE_32, packed `uint8` + `float16` scales.
  - All other 2-D FCs (`lm_head`, router, shared experts, PLE key/value,
    indexer, vision): symmetric per-channel INT8 (`int8` + `float32` scales).
  - Non-quantized tensors (`shared_expert_gate.weight`, norms, biases, conv1d,
    A_log, dt_bias, etc.): copied untouched.
"""

from collections.abc import Sequence
import concurrent.futures as cf
import json
import os
import re
import shutil
import threading
import time
from typing import Any

from absl import app
from absl import flags
from absl import logging
from litert_torch.generative.export_hf.core import path_utils
import numpy as np
import safetensors
import safetensors.torch
import torch

try:
  from litert_torch.generative.export_hf.model_ext.qwen4 import fast_octav_quant  # pylint: disable=g-import-not-at-top
except ImportError as exc:
  logging.warning(
      "Failed to import native fast_octav_quant extension (%s); falling back to"
      " pure-Python OCTAV quantization.",
      exc,
  )
  fast_octav_quant = None

QUANT_METHOD = "litert_quant"
_EMBED_TOKENS_BLOCK_SIZE = 32
_HC_BLOCK_SIZE = 32
_BACKBONE_BLOCK_SIZE = 32
_MAX_HADAMARD_SIZE = 256
_OUTLIER_MOE_LAYERS: frozenset[int] = frozenset({0, 14, 18, 34, 35, 37, 38, 39})

_LAYER_IDX_RE = re.compile(r"\.layers\.(\d+)\.")
_PLE_SHARD_RE = re.compile(
    r"^(?P<base>.*\.ple_embedding\.ngram_embedding)\.shard_(?P<idx>\d+)\.weight$"
)
_BACKBONE_INT4_SUFFIXES = (
    ".linear_attn.in_proj_qkv.weight",
    ".linear_attn.in_proj_z.weight",
    ".linear_attn.in_proj_b.weight",
    ".linear_attn.in_proj_a.weight",
    ".linear_attn.out_proj.weight",
    ".self_attn.q_proj.weight",
    ".self_attn.k_proj.weight",
    ".self_attn.v_proj.weight",
    ".self_attn.o_proj.weight",
    ".mlp.gate_proj.weight",
    ".mlp.up_proj.weight",
    ".mlp.down_proj.weight",
)
_HC_INT4_SUFFIXES = (
    ".input_mix_weight_down.weight",
    ".input_mix_weight_up.weight",
    ".block_inject_weight.weight",
)
_INT8_LINEAR_SUFFIXES = (
    "lm_head.weight",
    ".mlp.gate.weight",
    ".mlp.shared_expert.gate_proj.weight",
    ".mlp.shared_expert.up_proj.weight",
    ".mlp.shared_expert.down_proj.weight",
    ".ple.key_proj.weight",
    ".ple.value_proj.weight",
    ".self_attn.indexer.index_qk_proj.weight",
    ".attn.qkv.weight",
    ".attn.proj.weight",
    ".mlp.linear_fc1.weight",
    ".mlp.linear_fc2.weight",
    ".merger.linear_fc1.weight",
    ".merger.linear_fc2.weight",
)

_DEFAULT_JOBS = min(64, max(16, (os.cpu_count() or 32) // 2))

_CLI_FLAGS: dict[str, flags.FlagHolder[Any]] = {}


def _define_cli_flags() -> dict[str, flags.FlagHolder[Any]]:
  """Registers CLI flags only when invoked as a standalone binary."""
  return {
      "source_dir": flags.DEFINE_string(
          "source_dir", None, "Source float/BF16 HF checkpoint dir."
      ),
      "output_dir": flags.DEFINE_string(
          "output_dir", None, "Output pre-quantized checkpoint dir."
      ),
      "jobs": flags.DEFINE_integer(
          "jobs",
          _DEFAULT_JOBS,
          "Total CPU worker threads for in-process parallel quantization.",
      ),
      "skip_mtp": flags.DEFINE_bool(
          "skip_mtp",
          True,
          "Skip unused `mtp.*` weights when exporting non-MTP RC.",
      ),
      "worker_shard_idx": flags.DEFINE_integer(
          "worker_shard_idx",
          0,
          "Internal: 1-based source shard index when invoked as a spawned"
          " worker.",
      ),
      "verify_parity": flags.DEFINE_bool(
          "verify_parity",
          False,
          "Verify dequantized tensors in --output_dir against --source_dir and"
          " exit.",
      ),
      "recipe_mode": flags.DEFINE_enum(
          "recipe_mode",
          "rc_b32",
          ["rc_b32", "rc_h256", "cw_b32"],
          "Pre-quantization recipe: `rc_b32` (recipe_35b_moe_rc.json: b32"
          " backbone, ple_b128, embed_tokens b32, 8 outlier MoE layers b128,"
          " HC INT8), `rc_h256` (Hadamard-256 CW backbone, ple_b128, HC b32),"
          " or `cw_b32` (recipe_35b_moe_cw_b32.json: all-CW MoE, b32"
          " backbone/emb/HC).",
      ),
      "outlier_moe_layers": flags.DEFINE_list(
          "outlier_moe_layers",
          [str(i) for i in sorted(_OUTLIER_MOE_LAYERS)],
          "Comma-separated decoder layer indices whose MoE experts use OCTAV"
          " INT4 BLOCKWISE_128 in `rc_*` recipes (default matches 1118 RC).",
      ),
  }


def _hadamard_int4_channelwise(
    w_f32: np.ndarray, max_hadamard_size: int = _MAX_HADAMARD_SIZE
) -> tuple[torch.Tensor, torch.Tensor, int]:
  """Rotates & quantizes 2-D float32 `[out, in]` via DECOMPOSED_HADAMARD_ROTATION."""
  from litert_torch.generative.export_hf.core.quantization_layer import prequant_layers  # pylint: disable=g-import-not-at-top
  from litert_quantizer import qtyping  # pylint: disable=g-import-not-at-top
  from litert_quantizer.algorithms.uniform_quantize import hadamard_rotation  # pylint: disable=g-import-not-at-top

  cfg = qtyping.TensorQuantizationConfig(
      num_bits=4,
      symmetric=True,
      granularity=qtyping.QuantGranularity.CHANNELWISE,
      dtype=qtyping.TensorDataType.INT,
      algorithm_params={
          "q_init_mode": "none",
          "sizing_mode": "max_power_of_two",
          "max_hadamard_size": max_hadamard_size,
          "randomize": False,
      },
  )
  op_info = qtyping.OpInfo(
      op=qtyping.OperatorT(),
      op_name=qtyping.TFLOperationName.FULLY_CONNECTED,
      subgraph_op_index=0,
      op_quant_config=qtyping.OpQuantizationConfig(weight_tensor_config=cfg),
  )
  params = hadamard_rotation.get_tensor_quant_params(
      op_info, cfg, tensor_content=np.ascontiguousarray(w_f32, dtype=np.float32)
  )
  codes = torch.from_numpy(np.asarray(params.quantized_data, dtype=np.int8))
  packed = prequant_layers.pack_tflite_int4(codes)
  scales = torch.from_numpy(
      np.asarray(params.scale, dtype=np.float32).reshape(-1).copy()
  )
  if params.hadamard is None:
    raise ValueError("Hadamard quantization did not produce rotation metadata.")
  hs = int(params.hadamard.hadamard_size)
  return packed, scales, hs


def _octav_int4_blockwise_tensor(
    tensor: torch.Tensor, block_size: int, *, num_threads: int = 1
) -> tuple[torch.Tensor, torch.Tensor]:
  """Quantizes 2-D tensor `[rows, cols]` with OCTAV INT4 blockwise -> (u8, fp16)."""
  if fast_octav_quant is not None and tensor.ndim == 2:
    rows, cols = int(tensor.shape[0]), int(tensor.shape[1])
    if cols % block_size == 0 and block_size % 2 == 0:
      packed = torch.empty((rows, cols // 2), dtype=torch.uint8)
      scales = torch.empty((rows, cols // block_size), dtype=torch.float16)
      if tensor.dtype == torch.bfloat16:
        src = tensor.contiguous().view(torch.int16).numpy()
        fast_octav_quant.octav_int4_blockwise_bf16(
            src_bf16=src,
            dst_packed=packed.numpy(),
            dst_scale=scales.view(torch.int16).numpy(),
            rows=rows,
            cols=cols,
            block_size=block_size,
            num_threads=num_threads,
        )
      else:
        src = tensor.to(torch.float32).contiguous().numpy()
        fast_octav_quant.octav_int4_blockwise_f32(
            src_f32=src,
            dst_packed=packed.numpy(),
            dst_scale=scales.view(torch.int16).numpy(),
            rows=rows,
            cols=cols,
            block_size=block_size,
            num_threads=num_threads,
        )
      return packed, scales
  return _octav_int4_blockwise(tensor.float().numpy(), block_size)


def _octav_int4_moe_from_raw(
    raw_3d: torch.Tensor,
    *,
    out_c: int,
    src_out_offset: int,
    block_size: int | None,
    num_threads: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Fuses MoE flatten `[E, out_total, in] -> [out, E, 1, in]` + OCTAV INT4."""
  num_e, src_out_stride, in_c = (
      int(raw_3d.shape[0]),
      int(raw_3d.shape[1]),
      int(raw_3d.shape[2]),
  )
  eff_bs = 0 if block_size is None else int(block_size)
  blocks = 1 if block_size is None else (in_c // block_size)
  if fast_octav_quant is not None and in_c % 2 == 0:
    packed = torch.empty((out_c, num_e, 1, in_c // 2), dtype=torch.uint8)
    scales = torch.empty((out_c, num_e, 1, blocks), dtype=torch.float16)
    if raw_3d.dtype == torch.bfloat16:
      src = raw_3d.contiguous().view(torch.int16).numpy()
      fast_octav_quant.octav_int4_moe_bf16(
          src_bf16=src,
          dst_packed=packed.numpy(),
          dst_scale=scales.view(torch.int16).numpy(),
          num_experts=num_e,
          out_c=out_c,
          in_c=in_c,
          src_out_stride=src_out_stride,
          src_out_offset=src_out_offset,
          block_size=eff_bs,
          num_threads=num_threads,
      )
    else:
      src = raw_3d.to(torch.float32).contiguous().numpy()
      fast_octav_quant.octav_int4_moe_f32(
          src_f32=src,
          dst_packed=packed.numpy(),
          dst_scale=scales.view(torch.int16).numpy(),
          num_experts=num_e,
          out_c=out_c,
          in_c=in_c,
          src_out_stride=src_out_stride,
          src_out_offset=src_out_offset,
          block_size=eff_bs,
          num_threads=num_threads,
      )
    return packed, scales
  from litert_torch.generative.layers import moe  # pylint: disable=g-import-not-at-top

  sub = raw_3d[:, src_out_offset : src_out_offset + out_c, :]
  return _octav_int4_moe_4d(
      moe.flatten_expert_weight(sub), block_size=block_size
  )


def _octav_int4_blockwise(
    w_f32: np.ndarray, block_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
  """Quantizes 2-D float32 `[rows, cols]` with OCTAV INT4 blockwise -> (packed u8, fp16 scales)."""
  if fast_octav_quant is not None and w_f32.ndim == 2:
    rows, cols = int(w_f32.shape[0]), int(w_f32.shape[1])
    if cols % block_size == 0 and block_size % 2 == 0:
      src = np.ascontiguousarray(w_f32, dtype=np.float32)
      packed = torch.empty((rows, cols // 2), dtype=torch.uint8)
      scales = torch.empty((rows, cols // block_size), dtype=torch.float16)
      fast_octav_quant.octav_int4_blockwise_f32(
          src_f32=src,
          dst_packed=packed.numpy(),
          dst_scale=scales.view(torch.int16).numpy(),
          rows=rows,
          cols=cols,
          block_size=block_size,
          num_threads=1,
      )
      return packed, scales
  from litert_torch.generative.export_hf.core.quantization_layer import prequant_layers  # pylint: disable=g-import-not-at-top
  import ml_dtypes  # pylint: disable=g-import-not-at-top
  from litert_quantizer import qtyping  # pylint: disable=g-import-not-at-top
  from litert_quantizer.algorithms.uniform_quantize import octav  # pylint: disable=g-import-not-at-top

  gran = getattr(qtyping.QuantGranularity, f"BLOCKWISE_{block_size}")
  cfg = qtyping.TensorQuantizationConfig(
      num_bits=4,
      symmetric=True,
      granularity=gran,
      dtype=qtyping.TensorDataType.INT,
  )
  op_info = qtyping.OpInfo(
      op=qtyping.OperatorT(),
      op_name=qtyping.TFLOperationName.FULLY_CONNECTED,
      subgraph_op_index=0,
      op_quant_config=qtyping.OpQuantizationConfig(weight_tensor_config=cfg),
  )
  params = octav.get_tensor_quant_params(
      op_info, cfg, tensor_content=np.ascontiguousarray(w_f32, dtype=np.float32)
  )
  codes = torch.from_numpy(np.asarray(params.quantized_data, dtype=np.int8))
  packed = prequant_layers.pack_tflite_int4(codes)
  # Match `litert_quantizer`'s blockwise scale rounding (`octav.py` /
  # `uniform_quantize_tensor.py` already round scales via bf16 -> fp16 -> f32
  # before computing `params.quantized_data`).
  scales_np = (
      np.asarray(params.scale).astype(ml_dtypes.bfloat16).astype(np.float16)
  )
  return packed, torch.from_numpy(scales_np.copy())


def _octav_int4_moe_4d(
    w_4d: torch.Tensor, block_size: int | None
) -> tuple[torch.Tensor, torch.Tensor]:
  """Quantizes pre-flattened 4-D MoE weight `[out, E, 1, in]` -> (packed u8, fp16 scales)."""
  out_c, num_e, _, in_c = w_4d.shape
  if fast_octav_quant is not None and in_c % 2 == 0:
    blocks = 1 if block_size is None else (in_c // block_size)
    if block_size is None or (in_c % block_size == 0 and block_size % 2 == 0):
      # Reuse the 3-D MoE fused helper by treating `[out, E, 1, in]` as
      # `[1, out * E, in]` -> `[out * E, 1, 1, in]` -> reshape `[out, E, 1, ...]`.
      packed = torch.empty((out_c * num_e, 1, 1, in_c // 2), dtype=torch.uint8)
      scales = torch.empty((out_c * num_e, 1, 1, blocks), dtype=torch.float16)
      eff_bs = 0 if block_size is None else int(block_size)
      if w_4d.dtype == torch.bfloat16:
        src = w_4d.contiguous().view(torch.int16).numpy()
        fast_octav_quant.octav_int4_moe_bf16(
            src_bf16=src,
            dst_packed=packed.numpy(),
            dst_scale=scales.view(torch.int16).numpy(),
            num_experts=1,
            out_c=out_c * num_e,
            in_c=in_c,
            src_out_stride=out_c * num_e,
            src_out_offset=0,
            block_size=eff_bs,
            num_threads=1,
        )
      else:
        src = w_4d.to(torch.float32).contiguous().numpy()
        fast_octav_quant.octav_int4_moe_f32(
            src_f32=src,
            dst_packed=packed.numpy(),
            dst_scale=scales.view(torch.int16).numpy(),
            num_experts=1,
            out_c=out_c * num_e,
            in_c=in_c,
            src_out_stride=out_c * num_e,
            src_out_offset=0,
            block_size=eff_bs,
            num_threads=1,
        )
      return (
          packed.reshape(out_c, num_e, 1, in_c // 2),
          scales.reshape(out_c, num_e, 1, blocks),
      )
  from litert_torch.generative.export_hf.core.quantization_layer import prequant_layers  # pylint: disable=g-import-not-at-top
  from litert_quantizer import qtyping  # pylint: disable=g-import-not-at-top
  from litert_quantizer.algorithms.uniform_quantize import octav  # pylint: disable=g-import-not-at-top

  granularity = (
      qtyping.QuantGranularity.CHANNELWISE
      if block_size is None
      else getattr(qtyping.QuantGranularity, f"BLOCKWISE_{block_size}")
  )
  cfg = qtyping.TensorQuantizationConfig(
      num_bits=4,
      symmetric=True,
      granularity=granularity,
      dtype=qtyping.TensorDataType.INT,
      quantized_dimensions=(0, 1),
  )
  op_info = qtyping.OpInfo(
      op=qtyping.OperatorT(),
      op_name=qtyping.TFLOperationName.CUSTOM_OP,
      subgraph_op_index=0,
      op_quant_config=qtyping.OpQuantizationConfig(weight_tensor_config=cfg),
  )
  w_f32_t = w_4d.float()
  w_f32_np = np.ascontiguousarray(w_f32_t.numpy(), dtype=np.float32)
  fp16_info = np.finfo(np.float16)
  if block_size is None:
    # Channelwise fallback: compute OCTAV clipping & fp16 scales directly
    # without running and discarding `uniform_quantize`.
    clip = octav._guess_clipping_with_octav(  # pylint: disable=protected-access
        w_f32_np,
        4,
        (2, 3),  # pyrefly: ignore[bad-argument-type]
        max_iterations=10,
        exponent_divisor=3.0,
    )
    min_v = np.nan_to_num(
        np.nanmin(w_f32_np, axis=(2, 3), keepdims=True), nan=0.0
    )
    max_v = np.nan_to_num(
        np.nanmax(w_f32_np, axis=(2, 3), keepdims=True), nan=0.0
    )
    bound = np.maximum(np.maximum(np.abs(min_v), np.abs(max_v)), 1e-9)
    bound = np.minimum(bound, np.nan_to_num(clip, nan=np.inf))
    scales_f32 = (bound / 7.0).astype(np.float32)
    scales_np = np.where(
        scales_f32 > 0,
        np.clip(scales_f32, fp16_info.tiny, fp16_info.max),
        scales_f32,
    ).astype(np.float16)
    scales_t = torch.from_numpy(scales_np.copy()).reshape(out_c, num_e, 1, 1)
    # Re-quantize channelwise MoE weights against the stored fp16 scales so
    # rounding boundaries match the runtime fp16 dequantization scales exactly.
    q = torch.round(w_f32_t / scales_t.float().clamp(min=1e-12))
    codes = torch.nan_to_num(
        torch.clamp(q, -8, 7), nan=0.0, posinf=7.0, neginf=-8.0
    ).to(torch.int8)
  else:
    params = octav.get_tensor_quant_params(
        op_info, cfg, tensor_content=w_f32_np
    )
    scales_f32 = np.asarray(params.scale, dtype=np.float32)
    scales_np = np.where(
        scales_f32 > 0,
        np.clip(scales_f32, fp16_info.tiny, fp16_info.max),
        scales_f32,
    ).astype(np.float16)
    scales_t = torch.from_numpy(scales_np.copy()).reshape(
        out_c, num_e, 1, in_c // block_size
    )
    codes = torch.from_numpy(np.asarray(params.quantized_data, dtype=np.int8))
  packed = prequant_layers.pack_tflite_int4(codes)
  return packed, scales_t


def _minmax_int8_per_channel(
    w_f32: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Symmetric per-channel INT8 min-max quantization -> (int8, float32 scales)."""
  scale = (w_f32.abs().amax(dim=1) / 127.0).clamp(min=1e-12)
  codes = torch.clamp(torch.round(w_f32 / scale[:, None]), -127, 127).to(
      torch.int8
  )
  return codes.contiguous(), scale.to(torch.float32).contiguous()


def _layer_idx(key: str) -> int | None:
  m = _LAYER_IDX_RE.search(key)
  return int(m.group(1)) if m else None


def _process_tensor(
    tensor: torch.Tensor,
    key: str,
    recipe_mode: str,
    outlier_moe_layers: frozenset[int],
    *,
    num_threads: int = 1,
) -> tuple[dict[str, torch.Tensor], dict[str, dict[str, Any]]]:
  """Quantizes or copies a single already-loaded checkpoint tensor."""
  is_rc = recipe_mode in ("rc_b32", "rc_h256")
  is_rc_h256 = recipe_mode == "rc_h256"
  ple_block_size = 128 if is_rc else 32

  # 1. PLE n-gram shards: OCTAV INT4 BLOCKWISE_128 (`rc_*`) or 32 (`cw_b32`).
  if _PLE_SHARD_RE.match(key):
    packed, scales = _octav_int4_blockwise_tensor(
        tensor, ple_block_size, num_threads=num_threads
    )
    scale_key = key[: -len(".weight")] + ".weight_scale"
    return (
        {key: packed, scale_key: scales},
        {
            key[: -len(".weight")]: {
                "kind": "blockwise_embedding_shard",
                "num_bits": 4,
                "block_size": ple_block_size,
                "rows": int(tensor.shape[0]),
                "dim": int(tensor.shape[1]),
            }
        },
    )

  # 2. MoE experts: pre-flattened OCTAV INT4 CW (plus outlier layers b128 in rc).
  if key.endswith(".mlp.experts.gate_up_proj"):
    prefix = key[: -len(".gate_up_proj")]
    idx = _layer_idx(key)
    block_size = 128 if (is_rc and idx in outlier_moe_layers) else None
    inter_dim = int(tensor.shape[1]) // 2
    g_packed, g_scales = _octav_int4_moe_from_raw(
        tensor,
        out_c=inter_dim,
        src_out_offset=0,
        block_size=block_size,
        num_threads=num_threads,
    )
    u_packed, u_scales = _octav_int4_moe_from_raw(
        tensor,
        out_c=inter_dim,
        src_out_offset=inter_dim,
        block_size=block_size,
        num_threads=num_threads,
    )
    return (
        {
            f"{prefix}.flattened_gate_weight": g_packed,
            f"{prefix}.flattened_gate_scale": g_scales,
            f"{prefix}.flattened_ff1_weight": u_packed,
            f"{prefix}.flattened_ff1_scale": u_scales,
        },
        {
            prefix: {
                "kind": "moe_int4",
                "num_experts": int(tensor.shape[0]),
                "intermediate_dim": inter_dim,
                "hidden_dim": int(tensor.shape[2]),
                "gate_blocks_per_row": int(g_scales.shape[-1]),
            }
        },
    )

  if key.endswith(".mlp.experts.down_proj"):
    prefix = key[: -len(".down_proj")]
    idx = _layer_idx(key)
    block_size = 128 if (is_rc and idx in outlier_moe_layers) else None
    d_packed, d_scales = _octav_int4_moe_from_raw(
        tensor,
        out_c=int(tensor.shape[1]),
        src_out_offset=0,
        block_size=block_size,
        num_threads=num_threads,
    )
    return (
        {
            f"{prefix}.flattened_linear_weight": d_packed,
            f"{prefix}.flattened_linear_scale": d_scales,
        },
        {
            f"{prefix}#down": {
                "down_blocks_per_row": int(d_scales.shape[-1]),
            }
        },
    )

  # 3. `embed_tokens`: OCTAV INT4 BLOCKWISE_32.
  if key.endswith("embed_tokens.weight") and tensor.ndim == 2:
    mod_name = key[: -len(".weight")]
    packed, scales = _octav_int4_blockwise_tensor(
        tensor, _EMBED_TOKENS_BLOCK_SIZE, num_threads=num_threads
    )
    return (
        {key: packed, f"{mod_name}.weight_scale": scales},
        {
            mod_name: {
                "kind": "blockwise_embedding",
                "num_bits": 4,
                "block_size": _EMBED_TOKENS_BLOCK_SIZE,
                "rows": int(tensor.shape[0]),
                "dim": int(tensor.shape[1]),
            }
        },
    )

  # 4a. Backbone FCs: Hadamard-256 CW INT4 (`rc_h256`) or OCTAV b32 (`cw_b32`).
  if key.endswith(_BACKBONE_INT4_SUFFIXES) and tensor.ndim == 2:
    mod_name = key[: -len(".weight")]
    if is_rc_h256 and tensor.shape[1] % 2 == 0:
      packed, scales, hs = _hadamard_int4_channelwise(tensor.float().numpy())
      return (
          {key: packed, f"{mod_name}.weight_scale": scales},
          {
              mod_name: {
                  "kind": "hadamard_int4_linear",
                  "num_bits": 4,
                  "hadamard_size": hs,
                  "out_features": int(tensor.shape[0]),
                  "in_features": int(tensor.shape[1]),
              }
          },
      )
    if tensor.shape[1] % _BACKBONE_BLOCK_SIZE != 0:
      logging.warning(
          "Backbone weight %s has in_features=%d not divisible by"
          " block_size=%d; copying unquantized.",
          key,
          tensor.shape[1],
          _BACKBONE_BLOCK_SIZE,
      )
    else:
      packed, scales = _octav_int4_blockwise_tensor(
          tensor, _BACKBONE_BLOCK_SIZE, num_threads=num_threads
      )
      return (
          {key: packed, f"{mod_name}.weight_scale": scales},
          {
              mod_name: {
                  "kind": "blockwise_linear",
                  "num_bits": 4,
                  "block_size": _BACKBONE_BLOCK_SIZE,
                  "out_features": int(tensor.shape[0]),
                  "in_features": int(tensor.shape[1]),
              }
          },
      )

  # 4.2. Hyper-connection mixers: INT8 per-channel in `rc_b32` (matching
  # `recipe_35b_moe_rc.json`), OCTAV INT4 BLOCKWISE_32 in `cw_b32`/`rc_h256`.
  if (
      recipe_mode != "rc_b32"
      and key.endswith(_HC_INT4_SUFFIXES)
      and tensor.ndim == 2
      and tensor.shape[1] % _HC_BLOCK_SIZE == 0
  ):
    mod_name = key[: -len(".weight")]
    packed, scales = _octav_int4_blockwise_tensor(
        tensor, _HC_BLOCK_SIZE, num_threads=num_threads
    )
    return (
        {key: packed, f"{mod_name}.weight_scale": scales},
        {
            mod_name: {
                "kind": "blockwise_linear",
                "num_bits": 4,
                "block_size": _HC_BLOCK_SIZE,
                "out_features": int(tensor.shape[0]),
                "in_features": int(tensor.shape[1]),
            }
        },
    )

  # 5. INT8 per-channel FCs (lm_head, router, shared experts, PLE proj, VL,
  # plus HC mixers in `rc_b32`).
  if (
      key.endswith(_INT8_LINEAR_SUFFIXES)
      or (recipe_mode == "rc_b32" and key.endswith(_HC_INT4_SUFFIXES))
  ) and tensor.ndim == 2:
    mod_name = key[: -len(".weight")]
    codes, scales = _minmax_int8_per_channel(tensor.float())
    return (
        {key: codes, f"{mod_name}.weight_scale": scales},
        {
            mod_name: {
                "kind": "per_channel_linear",
                "num_bits": 8,
                "out_features": int(tensor.shape[0]),
                "in_features": int(tensor.shape[1]),
            }
        },
    )

  # 6. Pass-through float/int buffers (norms, biases, conv1d, etc.).
  return ({key: tensor}, {})


def _process_key(
    args: tuple[str, str, str, frozenset[int]],
) -> tuple[dict[str, torch.Tensor], dict[str, dict[str, Any]]]:
  """Quantizes or copies a single checkpoint tensor key."""
  path, key, recipe_mode, outlier_moe_layers = args
  with safetensors.safe_open(path, framework="pt") as f:
    tensor = f.get_tensor(key)
  return _process_tensor(tensor, key, recipe_mode, outlier_moe_layers)


def _resolve_shard_path(base_dir: str, fname: str) -> str:
  """Resolves a shard filename inside `base_dir`, rejecting traversal/symlinks."""
  return path_utils.validate_contained_path(
      base_dir, fname, require_exists=True
  )


_validate_non_overlapping_dirs = path_utils.validate_non_overlapping_dirs


def _copy_auxiliary_files(source_dir: str, output_dir: str) -> None:
  """Copies non-safetensors metadata/tokenizer files with containment checks."""
  for root, dirs, files in os.walk(source_dir, followlinks=False):
    rel_root = os.path.relpath(root, source_dir)
    is_top = rel_root == "."
    # Prune symlinked directories so os.walk never traverses outside source_dir.
    kept_dirs = []
    for d in dirs:
      full_d = os.path.join(root, d)
      if os.path.islink(full_d):
        raise ValueError(
            f"Symlinked directory {os.path.join(rel_root, d)!r} is not allowed"
            f" in source_dir ({source_dir!r})."
        )
      kept_dirs.append(d)
    dirs[:] = kept_dirs

    dst_root = output_dir if is_top else os.path.join(output_dir, rel_root)
    if not is_top:
      os.makedirs(dst_root, exist_ok=True)

    for fname in files:
      if is_top and (
          fname.endswith(".safetensors")
          or fname in ("model.safetensors.index.json", "config.json")
      ):
        continue
      rel_file = fname if is_top else os.path.join(rel_root, fname)
      resolved_src = path_utils.validate_contained_path(
          source_dir, rel_file, require_exists=True
      )
      shutil.copy2(resolved_src, os.path.join(dst_root, fname))


def _get_shard_tasks(
    source_dir: str, output_dir: str, skip_mtp: bool
) -> list[tuple[int, str, list[str], str]]:
  index_path = path_utils.validate_contained_path(
      source_dir, "model.safetensors.index.json", require_exists=False
  )
  if os.path.isfile(index_path):
    with open(index_path, "r", encoding="utf-8") as f:
      src_weight_map: dict[str, str] = json.load(f)["weight_map"]
  else:
    single = _resolve_shard_path(source_dir, "model.safetensors")
    with safetensors.safe_open(single, framework="pt") as f:
      src_weight_map = {k: "model.safetensors" for k in f.keys()}

  by_shard: dict[str, list[str]] = {}
  for key in sorted(src_weight_map):
    if skip_mtp and key.startswith("mtp."):
      continue
    by_shard.setdefault(src_weight_map[key], []).append(key)

  return [
      (idx, _resolve_shard_path(source_dir, fname), keys, output_dir)
      for idx, (fname, keys) in enumerate(sorted(by_shard.items()), 1)
  ]


def _save_shard_with_semaphore(
    out_tensors: dict[str, torch.Tensor],
    dst_path: str,
    write_sem: threading.BoundedSemaphore | None,
) -> None:
  try:
    safetensors.torch.save_file(out_tensors, dst_path)
  finally:
    if write_sem is not None:
      write_sem.release()


def _process_shard_in_memory(
    shard_idx: int,
    src_path: str,
    keys: list[str],
    output_dir: str,
    recipe_mode: str,
    outlier_moe_layers: frozenset[int],
    *,
    cpp_threads: int = 1,
    write_executor: cf.ThreadPoolExecutor | None = None,
    write_sem: threading.BoundedSemaphore | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[dict[str, Any], cf.Future[None] | None]:
  """Quantizes one source shard in-process, reusing a single file handle."""
  t0 = time.time()
  out_tensors: dict[str, torch.Tensor] = {}
  modules_meta: dict[str, dict[str, Any]] = {}
  total_bytes = 0
  with safetensors.safe_open(src_path, framework="pt") as sf:
    for key in keys:
      if cancel_event is not None and cancel_event.is_set():
        return (
            {
                "shard_idx": shard_idx,
                "tmp_name": "",
                "out_keys": [],
                "modules_meta": {},
                "total_bytes": 0,
                "elapsed_s": time.time() - t0,
            },
            None,
        )
      tensor = sf.get_tensor(key)
      kt, km = _process_tensor(
          tensor,
          key,
          recipe_mode,
          outlier_moe_layers,
          num_threads=cpp_threads,
      )
      for k, v in km.items():
        modules_meta.setdefault(k, {}).update(v)
      for k, t in kt.items():
        t_contig = t.contiguous()
        out_tensors[k] = t_contig
        total_bytes += t_contig.numel() * t_contig.element_size()

  tmp_name = f"shard_{shard_idx:05d}.safetensors"
  out_keys = list(out_tensors.keys())
  write_fut: cf.Future[None] | None = None
  if out_tensors:
    dst_path = os.path.join(output_dir, tmp_name)
    if write_executor is not None:
      if write_sem is not None:
        while not write_sem.acquire(timeout=0.1):
          if cancel_event is not None and cancel_event.is_set():
            return (
                {
                    "shard_idx": shard_idx,
                    "tmp_name": tmp_name,
                    "out_keys": [],
                    "modules_meta": {},
                    "total_bytes": 0,
                    "elapsed_s": time.time() - t0,
                },
                None,
            )
      try:
        write_fut = write_executor.submit(
            _save_shard_with_semaphore, out_tensors, dst_path, write_sem
        )
      except BaseException:
        if write_sem is not None:
          write_sem.release()
        raise
    else:
      safetensors.torch.save_file(out_tensors, dst_path)
  meta = {
      "shard_idx": shard_idx,
      "tmp_name": tmp_name,
      "out_keys": out_keys,
      "modules_meta": modules_meta,
      "total_bytes": total_bytes,
      "elapsed_s": time.time() - t0,
  }
  return meta, write_fut


def _run_worker_shard(
    shard_idx: int,
    src_path: str,
    keys: list[str],
    output_dir: str,
    recipe_mode: str,
    outlier_moe_layers: frozenset[int],
) -> None:
  """Processes one source shard in a standalone worker and writes shard + meta."""
  torch.set_num_threads(1)
  meta, _ = _process_shard_in_memory(
      shard_idx,
      src_path,
      keys,
      output_dir,
      recipe_mode,
      outlier_moe_layers,
      cpp_threads=1,
  )
  meta_path = os.path.join(output_dir, f"shard_{shard_idx:05d}.meta.json")
  with open(meta_path, "w", encoding="utf-8") as f:
    json.dump(meta, f)


def export_octav_checkpoint(
    source_dir: str,
    output_dir: str,
    *,
    jobs: int = _DEFAULT_JOBS,
    skip_mtp: bool = True,
    recipe_mode: str = "rc_b32",
    outlier_moe_layers: frozenset[int] = _OUTLIER_MOE_LAYERS,
) -> None:
  """Exports a pre-quantized Qwen4 OCTAV safetensors checkpoint."""
  t0 = time.time()
  _validate_non_overlapping_dirs(source_dir, output_dir)
  os.makedirs(output_dir, exist_ok=True)
  shard_tasks = _get_shard_tasks(source_dir, output_dir, skip_mtp)
  total_keys = sum(len(t[2]) for t in shard_tasks)
  jobs = max(1, int(jobs))
  use_fast_cpp = fast_octav_quant is not None
  if not shard_tasks:
    shard_workers = 1
    cpp_threads = 1
  elif use_fast_cpp:
    # Run a bounded number of shards concurrently (capping peak RSS) and give
    # each shard internal C++ threads (GIL-released) to saturate all cores.
    shard_workers = max(1, min(len(shard_tasks), min(jobs, 4)))
    cpp_threads = max(1, jobs // shard_workers)
  else:
    # Pure-Python fallback: cap concurrent shards to preserve the RSS bound.
    shard_workers = max(1, min(len(shard_tasks), min(jobs, 4)))
    cpp_threads = 1

  # Avoid PyTorch OpenMP thread-team contention across concurrent shard threads.
  prev_num_threads: int | None = None
  if shard_workers > 1 and torch.get_num_threads() > 1:
    prev_num_threads = torch.get_num_threads()
    torch.set_num_threads(1)

  # Schedule largest source shards first (LPT) to minimize tail latency.
  ordered_tasks = sorted(
      shard_tasks,
      key=lambda t: os.path.getsize(t[1]),
      reverse=True,
  )
  print(
      f"Pre-quantizing {total_keys} tensors ({recipe_mode},"
      f" outlier_moe_layers={sorted(outlier_moe_layers)}) across"
      f" {len(shard_tasks)} source shards in-process"
      f" (shard_workers={shard_workers}, cpp_threads={cpp_threads},"
      f" fast_cpp={use_fast_cpp})...",
      flush=True,
  )

  shard_modules_meta: list[tuple[int, dict[str, dict[str, Any]]]] = []
  weight_map: dict[str, str] = {}
  written_shards: list[tuple[int, str]] = []
  total_size = 0
  done = 0
  write_futures: list[cf.Future[None]] = []
  write_workers = max(1, min(4, shard_workers))
  write_sem = threading.BoundedSemaphore(write_workers)
  cancel_event = threading.Event()

  try:
    if ordered_tasks:
      ex = cf.ThreadPoolExecutor(max_workers=shard_workers)
      wex = cf.ThreadPoolExecutor(max_workers=write_workers)
      failed = False
      futures: list[
          cf.Future[tuple[dict[str, Any], cf.Future[None] | None]]
      ] = []
      try:
        futures = [
            ex.submit(
                _process_shard_in_memory,
                task[0],
                task[1],
                task[2],
                task[3],
                recipe_mode,
                outlier_moe_layers,
                cpp_threads=cpp_threads,
                write_executor=wex,
                write_sem=write_sem,
                cancel_event=cancel_event,
            )
            for task in ordered_tasks
        ]
        for fut in cf.as_completed(futures):
          res, wfut = fut.result()
          if wfut is not None:
            write_futures.append(wfut)
          # Drain completed writes incrementally so disk errors fail fast.
          still_pending: list[cf.Future[None]] = []
          for wf in write_futures:
            if wf.done():
              wf.result()
            else:
              still_pending.append(wf)
          write_futures = still_pending

          done += 1
          shard_idx = int(res["shard_idx"])
          tmp_name = str(res["tmp_name"])
          out_keys = list(res["out_keys"])
          shard_bytes = int(res["total_bytes"])
          dt = float(res["elapsed_s"])
          shard_modules_meta.append((shard_idx, res["modules_meta"]))
          if out_keys:
            written_shards.append((shard_idx, tmp_name))
            for k in out_keys:
              weight_map[k] = tmp_name
          total_size += shard_bytes
          print(
              f"  [{done}/{len(shard_tasks)}] shard {shard_idx:02d}:"
              f" {len(out_keys)} tensors, {shard_bytes / 2**30:.2f} GiB in"
              f" {dt:.1f}s (total {total_size / 2**30:.2f} GiB, wall"
              f" {time.time() - t0:.1f}s)",
              flush=True,
          )
        for wfut in write_futures:
          wfut.result()
      except BaseException:
        failed = True
        cancel_event.set()
        for f in futures:
          f.cancel()
        for wf in write_futures:
          wf.cancel()
        raise
      finally:
        ex.shutdown(wait=True, cancel_futures=failed)
        wex.shutdown(wait=True, cancel_futures=failed)
  finally:
    if prev_num_threads is not None:
      torch.set_num_threads(prev_num_threads)

  modules_meta: dict[str, dict[str, Any]] = {}
  for _, shard_meta in sorted(shard_modules_meta, key=lambda x: x[0]):
    for k, v in shard_meta.items():
      if k.endswith("#down"):
        base = k[: -len("#down")]
        modules_meta.setdefault(base, {}).update(v)
      else:
        modules_meta.setdefault(k, {}).update(v)

  written_shards.sort(key=lambda x: x[0])
  num_shards = len(written_shards)
  rename_map: dict[str, str] = {}
  for i, (_, tmp_name) in enumerate(written_shards, 1):
    final_name = f"model-{i:05d}-of-{num_shards:05d}.safetensors"
    os.rename(
        os.path.join(output_dir, tmp_name),
        os.path.join(output_dir, final_name),
    )
    rename_map[tmp_name] = final_name
  final_weight_map = {k: rename_map[v] for k, v in sorted(weight_map.items())}
  with open(
      os.path.join(output_dir, "model.safetensors.index.json"),
      "w",
      encoding="utf-8",
  ) as f:
    json.dump(
        {
            "metadata": {"total_size": total_size},
            "weight_map": final_weight_map,
        },
        f,
        indent=2,
    )

  # Copy non-safetensors metadata / tokenizer files and attach quantization_config.
  _copy_auxiliary_files(source_dir, output_dir)

  config_path = path_utils.validate_contained_path(
      source_dir, "config.json", require_exists=True
  )
  with open(config_path, "r", encoding="utf-8") as f:
    cfg_dict = json.load(f)
  cfg_dict["quantization_config"] = {
      "quant_method": QUANT_METHOD,
      "format_version": 1,
      "weight_layout": "tflite_packed_lsb_twos_complement",
      "modules": {k: modules_meta[k] for k in sorted(modules_meta)},
  }
  with open(
      os.path.join(output_dir, "config.json"), "w", encoding="utf-8"
  ) as f:
    json.dump(cfg_dict, f, indent=2)

  print(
      f"PREQUANT_DONE {output_dir}: {total_size / 2**30:.2f} GiB across"
      f" {num_shards} shards in {time.time() - t0:.1f}s",
      flush=True,
  )


def _verify_checkpoint_parity(source_dir: str, output_dir: str) -> None:
  """Spot-checks cosine similarity between raw and dequantized ckpt tensors."""
  from litert_torch.generative.export_hf.core.quantization_layer import prequant_layers  # pylint: disable=g-import-not-at-top
  from litert_torch.generative.layers import moe  # pylint: disable=g-import-not-at-top

  with open(
      _resolve_shard_path(source_dir, "model.safetensors.index.json"),
      encoding="utf-8",
  ) as f:
    src_wm = json.load(f)["weight_map"]
  with open(
      _resolve_shard_path(output_dir, "model.safetensors.index.json"),
      encoding="utf-8",
  ) as f:
    dst_wm = json.load(f)["weight_map"]
  with open(
      _resolve_shard_path(output_dir, "config.json"), encoding="utf-8"
  ) as f:
    mods = json.load(f)["quantization_config"]["modules"]

  def load(d: str, wm: dict[str, str], k: str) -> torch.Tensor:
    with safetensors.safe_open(
        _resolve_shard_path(d, wm[k]), framework="pt"
    ) as sf:
      return sf.get_tensor(k)

  def report(label: str, raw: torch.Tensor, dq: torch.Tensor) -> None:
    r, d = raw.float().reshape(-1), dq.float().reshape(-1)
    cos = torch.nn.functional.cosine_similarity(r, d, dim=0).item()
    rel = (r - d).norm().item() / (r.norm().item() + 1e-12)
    print(
        f"PARITY {label:50s} cos={cos:.6f} rel_err={rel:.4f}"
        f" raw_std={r.std():.5f} dq_std={d.std():.5f}",
        flush=True,
    )

  # 1. embed_tokens
  k = "model.language_model.embed_tokens.weight"
  r = load(source_dir, src_wm, k)[:64]
  q = load(output_dir, dst_wm, k)[:64]
  s = load(output_dir, dst_wm, k[:-7] + ".weight_scale")[:64]
  bs = r.shape[-1] // s.shape[-1]
  report(
      f"embed_tokens(bs={bs})",
      r,
      prequant_layers.unpack_tflite_int4(q).float()
      * s.float().repeat_interleave(bs, dim=-1),
  )

  # 2. Backbone & HC mixer FCs (Hadamard-256 CW INT4 or blockwise 32)
  for k in (
      "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
      "model.language_model.layers.3.self_attn.q_proj.weight",
      "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
      "model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight",
  ):
    mod_meta = mods[k[:-7]]
    r = load(source_dir, src_wm, k)
    q = load(output_dir, dst_wm, k)
    s = load(output_dir, dst_wm, k[:-7] + ".weight_scale")
    if mod_meta["kind"] == "hadamard_int4_linear":
      hs = int(mod_meta["hadamard_size"])
      h_codes, h_scale = prequant_layers.make_sylvester_hadamard_int8(hs)
      h_mat = h_codes.float() * h_scale
      dq_rot = (
          prequant_layers.unpack_tflite_int4(q).float() * s.float()[:, None]
      )
      dq = (dq_rot.reshape(r.shape[0], -1, hs) @ h_mat).reshape_as(r)
      report(f"{k}(h{hs})", r, dq)
    elif mod_meta["kind"] == "per_channel_linear":
      report(f"{k}(int8)", r, q.float() * s.float()[:, None])
    else:
      bs = r.shape[-1] // s.shape[-1]
      report(
          f"{k}(bs={bs})",
          r,
          prequant_layers.unpack_tflite_int4(q).float()
          * s.float().repeat_interleave(bs, dim=-1),
      )

  # 3. per_channel_linear
  for k in (
      "lm_head.weight",
      "model.language_model.layers.0.mlp.gate.weight",
  ):
    r = load(source_dir, src_wm, k)[:128]
    q = load(output_dir, dst_wm, k)[:128]
    s = load(output_dir, dst_wm, k[:-7] + ".weight_scale")[:128]
    report(k, r, q.float() * s.float()[:, None])

  # 4. MoE experts
  for layer in (0, 1):
    pref = f"model.language_model.layers.{layer}.mlp.experts"
    r_gu = load(source_dir, src_wm, f"{pref}.gate_up_proj")
    r_g, r_u = r_gu.chunk(2, dim=1)
    r_g_flat = moe.flatten_expert_weight(r_g)
    r_d_flat = moe.flatten_expert_weight(
        load(source_dir, src_wm, f"{pref}.down_proj")
    )
    for name, r_f, wk, sk in (
        (
            f"L{layer}.moe.gate",
            r_g_flat,
            f"{pref}.flattened_gate_weight",
            f"{pref}.flattened_gate_scale",
        ),
        (
            f"L{layer}.moe.down",
            r_d_flat,
            f"{pref}.flattened_linear_weight",
            f"{pref}.flattened_linear_scale",
        ),
    ):
      q = load(output_dir, dst_wm, wk)
      s = load(output_dir, dst_wm, sk)
      bs = r_f.shape[-1] // s.shape[-1]
      dq = prequant_layers.unpack_tflite_int4(
          q
      ).float() * s.float().repeat_interleave(bs, dim=-1)
      report(
          f"{name}(bs={bs},meta={mods[pref]['kind']})", r_f[:, :8], dq[:, :8]
      )

  # 5. PLE shard 0
  k = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
  r = load(source_dir, src_wm, k)[:64]
  q = load(output_dir, dst_wm, k)[:64]
  s = load(output_dir, dst_wm, k[:-7] + ".weight_scale")[:64]
  bs = r.shape[-1] // s.shape[-1]
  report(
      f"ple.shard_0(bs={bs})",
      r,
      prequant_layers.unpack_tflite_int4(q).float()
      * s.float().repeat_interleave(bs, dim=-1),
  )


def main(argv: Sequence[str]) -> None:
  del argv
  source_dir = _CLI_FLAGS["source_dir"].value
  output_dir = _CLI_FLAGS["output_dir"].value
  if not source_dir or not output_dir:
    raise app.UsageError("--source_dir and --output_dir are required.")
  if _CLI_FLAGS["verify_parity"].value:
    _verify_checkpoint_parity(source_dir, output_dir)
    return
  outlier_moe_layers = frozenset(
      int(x) for x in _CLI_FLAGS["outlier_moe_layers"].value if x.strip()
  )
  if _CLI_FLAGS["worker_shard_idx"].value > 0:
    tasks = _get_shard_tasks(
        source_dir, output_dir, _CLI_FLAGS["skip_mtp"].value
    )
    shard_idx, src_path, keys, shard_output_dir = tasks[
        _CLI_FLAGS["worker_shard_idx"].value - 1
    ]
    _run_worker_shard(
        shard_idx,
        src_path,
        keys,
        shard_output_dir,
        _CLI_FLAGS["recipe_mode"].value,
        outlier_moe_layers,
    )
    return
  export_octav_checkpoint(
      source_dir,
      output_dir,
      jobs=_CLI_FLAGS["jobs"].value,
      skip_mtp=_CLI_FLAGS["skip_mtp"].value,
      recipe_mode=_CLI_FLAGS["recipe_mode"].value,
      outlier_moe_layers=outlier_moe_layers,
  )


if __name__ == "__main__":
  _CLI_FLAGS.update(_define_cli_flags())
  flags.mark_flags_as_required(["source_dir", "output_dir"])
  app.run(main)
