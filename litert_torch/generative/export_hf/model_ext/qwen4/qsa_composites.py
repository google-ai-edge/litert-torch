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
"""StableHLO composites for true-sparse Qwen Sparse Attention (QSA).

Separates QSA into two composable StableHLO composites so both CPU CustomOps and
ML Drift GPU kernels can execute true block-sparse attention without
materializing
an O(S^2) dense attention matrix:

1. `odml.qsa_indexer_update`:
   Incrementally maintains a small `ring_k` buffer (`[B, R, D_idx]`) for the
   current incomplete micro-block and a persistent compressed `block_k_pool`
   (`[B, max_blocks, D_idx]`), scores `q_idx` against complete blocks, and
   returns `topk_block_indices` (`int32 [B, S, block_topk]`).

2. `odml.sparse_sdpa_transposed`:
   Computes GQA attention over only the KV blocks selected by
   `topk_block_indices` plus the trailing incomplete block tokens.

Each composite wraps a strictly rank <= 4 PyTorch decomposition as fallback so
models remain numerically verifiable on standard TFLite / CPU / GPU delegates.
"""

import math
from typing import Any

from litert_torch.backend import composite
# Registers torch.ops.tfl.* custom ops.
from litert_torch.backend.torch_tfl import _ops as _
from litert_torch.generative.export_hf.experimental.composites import direct_cache_update
import torch
import torch.nn.functional as F

QSA_INDEXER_UPDATE = "odml.qsa_indexer_update"
SPARSE_SDPA_TRANSPOSED = "odml.sparse_sdpa_transposed"

_MASK_FILL_VALUE = -10000.0
_RANK_SELECT_MAX_ELEMENTS = 131072
_RANK_SELECT_MAX_BLOCKS = 64


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
  x1 = x[..., : x.shape[-1] // 2]
  x2 = x[..., x.shape[-1] // 2 :]
  return torch.cat((-x2, x1), dim=-1)


def _apply_rope_single(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
  """Applies partial rotary embedding in FP32 and restores `x.dtype`."""
  rotary_dim = cos.shape[-1]
  x_rot = x[..., :rotary_dim]
  x_pass = x[..., rotary_dim:]
  x_rot_f32 = x_rot.to(torch.float32)
  cos_f32 = cos.to(torch.float32)
  sin_f32 = sin.to(torch.float32)
  x_rot = ((x_rot_f32 * cos_f32) + (_rotate_half(x_rot_f32) * sin_f32)).to(
      x.dtype
  )
  if x_pass.shape[-1] > 0:
    return torch.cat((x_rot, x_pass), dim=-1)
  return x_rot


def _rms_norm(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
  x_fp32 = x.to(torch.float32)
  inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + eps)
  out = (x_fp32 * inv_rms).to(x.dtype)
  return out * weight.to(x.dtype)


def _select_topk_blocks(
    masked_scores: torch.Tensor,
    block_complete: torch.Tensor,
    block_topk: int,
) -> torch.Tensor:
  """Returns `int32 [B, S, block_topk]` indices of selected complete blocks.

  Invalid / incomplete positions are filled with `-1`.
  """
  batch_size, seq_len, max_blocks = masked_scores.shape
  k_blocks = min(block_topk, max_blocks)
  if (
      seq_len * max_blocks * max_blocks <= _RANK_SELECT_MAX_ELEMENTS
      and max_blocks <= _RANK_SELECT_MAX_BLOCKS
  ):
    # Pure comparison-based top-k avoids TOPK_V2 on small graphs.
    higher = masked_scores.unsqueeze(-2) > masked_scores.unsqueeze(-1)
    rank = higher.to(torch.float32).sum(dim=-1)
    block_selected = (rank < float(k_blocks)) & block_complete
    block_ids = torch.arange(
        max_blocks, device=masked_scores.device, dtype=torch.int32
    ).view(1, 1, max_blocks)
    # Sort selected indices to the front via descending key.
    # For small graphs, use topk on selection mask * (max_blocks - id) or
    # standard topk directly on scores.
    del block_ids
    del block_selected

  _, topk_indices = masked_scores.topk(k_blocks, dim=-1)
  topk_i32 = topk_indices.to(torch.int32)
  # Mask out any index whose corresponding block is not actually complete.
  selected_complete = torch.gather(block_complete, -1, topk_i32.to(torch.int64))
  topk_i32 = torch.where(
      selected_complete, topk_i32, torch.full_like(topk_i32, -1)
  )
  if k_blocks < block_topk:
    topk_i32 = F.pad(topk_i32, (0, block_topk - k_blocks), value=-1)
  return topk_i32


def apply_qsa_indexer_update(
    q_idx: torch.Tensor,
    k_idx_new: torch.Tensor,
    ring_k: torch.Tensor,
    block_k_pool: torch.Tensor,
    k_norm_weight: torch.Tensor,
    block_cos: torch.Tensor,
    block_sin: torch.Tensor,
    start_pos: torch.Tensor,
    attention_mask: torch.Tensor,
    compress_ratio: int,
    block_topk: int,
    rms_norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Updates QSA ring/block caches and selects top-K complete block indices.

  Args:
    q_idx: `[B, S, H_idx, D_idx]` normalized & RoPE-rotated indexer queries.
    k_idx_new: `[B, S, D_idx]` raw indexer keys for the `S` new tokens.
    ring_k: `[B, R, D_idx]` circular buffer for the current incomplete block.
    block_k_pool: `[B, max_blocks, D_idx]` compressed/normed/rotated block keys.
    k_norm_weight: `[D_idx]` RMSNorm weight for pooled block keys.
    block_cos: `[1, max_blocks, rotary_dim]` RoPE cos at block-start positions.
    block_sin: `[1, max_blocks, rotary_dim]` RoPE sin at block-start positions.
    start_pos: `[1]` or scalar int32 starting cache position for this step.
    attention_mask: `[B_m, 1, S, total_kv_len]` causal/padding mask.
    compress_ratio: Micro-block size `R` (typically 4).
    block_topk: Number of complete blocks to select (`indexer_budget // R`).
    rms_norm_eps: RMSNorm epsilon.

  Returns:
    Tuple `(topk_block_indices, new_ring_k, new_block_k_pool)` where
    `topk_block_indices` has shape `int32 [B, S, block_topk]`.
  """
  batch_size, seq_len, index_n_heads, index_head_dim = q_idx.shape
  max_blocks = block_k_pool.shape[1]
  scale = 1.0 / math.sqrt(float(index_head_dim))

  builder = composite.StableHLOCompositeBuilder(
      name=QSA_INDEXER_UPDATE,
      attr={
          "compress_ratio": int(compress_ratio),
          "block_topk": int(block_topk),
          "rms_norm_eps": float(rms_norm_eps),
          "scale": float(scale),
      },
  )
  (
      q_idx,
      k_idx_new,
      ring_k,
      block_k_pool,
      k_norm_weight,
      block_cos,
      block_sin,
      start_pos,
      attention_mask,
  ) = builder.mark_inputs(
      q_idx,
      k_idx_new,
      ring_k,
      block_k_pool,
      k_norm_weight,
      block_cos,
      block_sin,
      start_pos,
      attention_mask,
  )

  pos0 = start_pos.reshape(())
  k_new_cast = k_idx_new.to(ring_k.dtype)
  r_range = torch.arange(
      compress_ratio, device=ring_k.device, dtype=torch.int32
  )
  b_range = torch.arange(max_blocks, device=ring_k.device, dtype=torch.int32)
  vis_full = (
      attention_mask
      if attention_mask.dtype == torch.bool
      else torch.gt(attention_mask, -1.0)
  )
  if vis_full.shape[0] != batch_size:
    vis_full = vis_full.expand(batch_size, -1, -1, -1)
  all_kv = torch.arange(
      attention_mask.shape[3], device=ring_k.device, dtype=torch.int32
  )

  if seq_len == 1:
    # Decode fast path: O(1) ring slot update + at most 1 block compression.
    diag_match = torch.eq(all_kv, pos0)
    tok0_vis = (
        (vis_full[:1, 0, 0, :] & diag_match.unsqueeze(0))
        .any(dim=-1)
        .reshape(())
    )
    slot = torch.remainder(pos0, compress_ratio)
    slot_mask = torch.eq(r_range, slot).view(1, compress_ratio, 1) & (
        tok0_vis.view(1, 1, 1)
    )
    new_ring_k = torch.where(slot_mask, k_new_cast, ring_k)

    # Keep composite outputs (`new_ring_k`, `new_block_k_pool`) as pure leaf
    # tensors: TFLite's `Subgraph::ReplaceNodeWithSubgraph` remaps composite
    # output producers via `output_map` without remapping internal consumers in
    # `input_map`, so reading a composite output tensor inside the composite
    # body leaves an unproduced intermediate tensor during CPU inlining.
    slot_f = slot_mask.to(torch.float32)
    ring_for_pool = (
        ring_k.to(torch.float32) * (1.0 - slot_f)
        + k_new_cast.to(torch.float32) * slot_f
    )
    pooled = ring_for_pool.mean(dim=1, keepdim=True)
    pooled = _rms_norm(pooled.to(k_new_cast.dtype), k_norm_weight, rms_norm_eps)
    block_idx = torch.div(pos0, compress_ratio, rounding_mode="floor")
    b_mask_1d = torch.eq(b_range, block_idx)
    b_mask_rope = b_mask_1d.to(block_cos.dtype).view(1, max_blocks, 1)
    cos_b = (block_cos * b_mask_rope).sum(dim=1, keepdim=True)
    sin_b = (block_sin * b_mask_rope).sum(dim=1, keepdim=True)
    rot_pooled = _apply_rope_single(pooled, cos_b, sin_b).to(block_k_pool.dtype)

    is_block_end = (
        torch.eq(torch.remainder(pos0 + 1, compress_ratio), 0) & tok0_vis
    )
    write_mask = b_mask_1d.view(1, max_blocks, 1) & is_block_end.view(1, 1, 1)
    new_block_k_pool = torch.where(write_mask, rot_pooled, block_k_pool)
    write_f = write_mask.to(torch.float32)
    pool_for_score = (
        block_k_pool.to(torch.float32) * (1.0 - write_f)
        + rot_pooled.to(torch.float32) * write_f
    )
  else:
    # Prefill path: derive `valid_len` from the causal diagonal of
    # `attention_mask` so right-padded chunks never pollute `block_k_pool` or
    # `ring_k` (matching `QsaRingAndPoolUpdateOp` on GPU).
    total_slots = max_blocks * compress_ratio
    step_range = torch.arange(seq_len, device=ring_k.device, dtype=torch.int32)
    # Compare context offsets (`all_kv - pos0`) against the step range rather
    # than token positions against `arange(total_kv_len)`: the converter lowers
    # the latter to `ONE_HOT` with `depth = total_kv_len`, which a magic-number
    # context rewrite does not resize. Here the depth is `seq_len`.
    kv_offset = all_kv - pos0
    diag_mask = torch.eq(kv_offset.unsqueeze(0), step_range.unsqueeze(1))
    tok_valid = (vis_full[:1, 0, :, :] & diag_mask.unsqueeze(0)).any(dim=-1)
    step_idx = torch.arange(
        1, seq_len + 1, device=ring_k.device, dtype=torch.int32
    )
    valid_len = (step_idx * tok_valid[0].to(torch.int32)).amax()
    all_slots = torch.arange(
        total_slots, device=ring_k.device, dtype=torch.int32
    )
    # Match matrix [total_slots, seq_len] -> gather valid new keys into grid.
    match = torch.eq(
        (all_slots - pos0).unsqueeze(1), step_range.unsqueeze(0)
    ) & tok_valid.reshape(1, seq_len)
    match_f = match.to(torch.float32)
    # [B, total_slots, D] — compute dynamic matmul in FP32 so CPU composite
    # inlining works when `experimental_use_fp16=True` (TFLite's non-XNNPACK
    # dynamic `FULLY_CONNECTED` kernel requires float32 operands).
    scattered_new = torch.matmul(
        match_f.unsqueeze(0).expand(batch_size, total_slots, seq_len),
        k_new_cast.to(torch.float32),
    ).to(k_new_cast.dtype)
    has_new = match.any(dim=1).view(1, total_slots, 1)

    # Preserve any pre-existing partial block in `ring_k` at `pos0 // R`.
    start_block = torch.div(pos0, compress_ratio, rounding_mode="floor")
    ring_grid_mask = torch.eq(
        b_range.view(max_blocks, 1), start_block
    ) & torch.lt(
        r_range.view(1, compress_ratio), torch.remainder(pos0, compress_ratio)
    )
    ring_grid_mask = ring_grid_mask.view(1, max_blocks, compress_ratio, 1)
    # Broadcast ring_k [B, 1, R, D] against the [B, max_blocks, R, D] grid
    # instead of materializing it with `expand`, which lowers to a tree of
    # `CONCATENATION` ops that a magic-number context rewrite cannot resize.
    ring_b = ring_k.unsqueeze(1)
    has_new_grid = has_new.view(1, max_blocks, compress_ratio, 1)
    combined_raw = torch.where(
        has_new_grid,
        scattered_new.reshape(
            batch_size, max_blocks, compress_ratio, index_head_dim
        ),
        ring_b,
    )
    combined_raw = torch.where(
        has_new_grid | ring_grid_mask,
        combined_raw,
        torch.zeros_like(combined_raw),
    ).reshape(batch_size, total_slots, index_head_dim)

    # Pool every block and overwrite only blocks that completed in this step.
    end_pos = pos0 + valid_len
    num_complete_total = torch.div(
        end_pos, compress_ratio, rounding_mode="floor"
    )
    block_completed_now = torch.ge(b_range, start_block) & torch.lt(
        b_range, num_complete_total
    )
    pooled_all = (
        combined_raw.reshape(
            batch_size, max_blocks, compress_ratio, index_head_dim
        )
        .to(torch.float32)
        .mean(dim=2)
    )
    pooled_all = _rms_norm(
        pooled_all.to(k_new_cast.dtype), k_norm_weight, rms_norm_eps
    )
    rot_pooled_all = _apply_rope_single(pooled_all, block_cos, block_sin).to(
        block_k_pool.dtype
    )
    write_mask = block_completed_now.view(1, max_blocks, 1)
    new_block_k_pool = torch.where(
        write_mask,
        rot_pooled_all,
        block_k_pool,
    )
    write_f = write_mask.to(torch.float32)
    pool_for_score = (
        block_k_pool.to(torch.float32) * (1.0 - write_f)
        + rot_pooled_all.to(torch.float32) * write_f
    )

    # Update `ring_k` with the trailing incomplete block at `end_pos // R`.
    tail_block = torch.div(end_pos, compress_ratio, rounding_mode="floor")
    tail_block_mask = (
        torch.eq(b_range, tail_block)
        .to(combined_raw.dtype)
        .view(1, max_blocks, 1, 1)
    )
    new_ring_k = (
        (
            combined_raw.reshape(
                batch_size, max_blocks, compress_ratio, index_head_dim
            )
            * tail_block_mask
        )
        .sum(dim=1)
        .to(ring_k.dtype)
    )

  # Score `q_idx` against `pool_for_score`: [B, S*H_idx, D] @ [B, D, max_blocks]
  q_flat = q_idx.to(torch.float32).reshape(
      batch_size, seq_len * index_n_heads, index_head_dim
  )
  raw_scores = torch.bmm(q_flat, pool_for_score.transpose(1, 2))
  raw_scores = raw_scores.reshape(
      batch_size, seq_len, index_n_heads, max_blocks
  )
  scores = torch.relu(raw_scores).sum(dim=2) * scale

  # Determine complete visible blocks from `attention_mask`.
  block_tokens = max_blocks * compress_ratio
  vis_blocks = vis_full[:, 0, :, :block_tokens].reshape(
      batch_size, seq_len, max_blocks, compress_ratio
  )
  block_complete = vis_blocks.all(dim=-1)
  masked_scores = torch.where(
      block_complete, scores, torch.full_like(scores, _MASK_FILL_VALUE)
  )
  topk_block_indices = _select_topk_blocks(
      masked_scores, block_complete, block_topk
  )

  topk_block_indices, new_ring_k, new_block_k_pool = builder.mark_outputs(
      topk_block_indices, new_ring_k, new_block_k_pool
  )
  return topk_block_indices, new_ring_k, new_block_k_pool


def _block_membership_mask(
    topk_block_indices: torch.Tensor, max_blocks: int
) -> torch.Tensor:
  """Returns `bool [B, S, max_blocks]`: block `j` is in `topk_block_indices`.

  A direct `[B, S, block_topk, max_blocks]` comparison + `any` has
  `1 * 1024 * 512 * 8192 = 4.3e9` elements for `prefill_1024` at a 32K cache,
  which overflows TFLite's `REDUCE_ANY` (int32 sizes) during CPU composite
  inlining. Factorize block ids as `hi * lo_n + lo` instead and count matches
  with a `[hi_n, K] @ [K, lo_n]` FP32 matmul of one-hot tensors (exact: counts
  are small integers). `-1` padding maps to `hi = -1` and never matches.

  Args:
    topk_block_indices: `int32 [B, S, K]` selected block IDs (`-1` pad).
    max_blocks: Number of KV micro-blocks.

  Returns:
    `bool [B, S, max_blocks]` membership mask.
  """
  batch_size, seq_len, _ = topk_block_indices.shape
  lo_n = 1
  while lo_n * lo_n < max_blocks:
    lo_n *= 2
  hi_n = -(-max_blocks // lo_n)
  idx = topk_block_indices.to(torch.int32)
  hi = torch.div(idx, lo_n, rounding_mode="floor")
  lo = idx - hi * lo_n
  hi_ids = torch.arange(hi_n, device=idx.device, dtype=torch.int32).view(
      1, 1, 1, hi_n
  )
  lo_ids = torch.arange(lo_n, device=idx.device, dtype=torch.int32).view(
      1, 1, 1, lo_n
  )
  one_hot_hi = torch.eq(hi.unsqueeze(-1), hi_ids).to(torch.float32)
  one_hot_lo = torch.eq(lo.unsqueeze(-1), lo_ids).to(torch.float32)
  counts = torch.matmul(one_hot_hi.transpose(-1, -2), one_hot_lo)
  keep = torch.gt(counts, 0.5).reshape(batch_size, seq_len, hi_n * lo_n)
  if hi_n * lo_n != max_blocks:
    # Use `tfl.slice` (not `strided_slice`) so the `size` parameter is
    # rewritten together with `max_blocks` when it is a context magic number
    # (prime block count): the padded `hi_n * lo_n` axis is not.
    keep = torch.ops.tfl.slice(
        keep, [0, 0, 0], [batch_size, seq_len, max_blocks]
    )
  return keep


def _use_decode_gather(
    batch_size: int,
    seq_len: int,
    mask_batch_size: int,
    total_kv_len: int,
    compress_ratio: int,
    block_topk: int,
) -> bool:
  """Returns whether `_sparse_sdpa_decode_gather` reads fewer KV tokens."""
  if batch_size != 1 or seq_len != 1 or mask_batch_size != 1:
    return False
  trailing_tokens = total_kv_len % compress_ratio
  gathered_tokens = (block_topk + 1) * compress_ratio + trailing_tokens
  return gathered_tokens < total_kv_len


def _sparse_sdpa_decode_gather(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    topk_block_indices: torch.Tensor,
    vis_full: torch.Tensor,
    compress_ratio: int,
    scale: float,
    k_ts_idx: int,
    v_ts_idx: int,
) -> torch.Tensor:
  """Single-token decode attention over gathered selected + tail KV tokens.

  The dense fallback in `apply_sparse_sdpa_transposed` reads and casts the whole
  `cache_len` KV cache every step. For one decode query this instead GATHERs
  only the `block_topk` selected blocks plus the partially visible block, so
  CPU (composite-inlined) decode cost scales with the QSA budget instead of the
  cache length.

  The kept token set equals the dense fallback's for a decode mask row whose
  visible tokens form a prefix (the causal LiteRT-LM layout): the only
  incomplete visible block is the one holding the current token, and
  `topk_block_indices` only names complete blocks, so the two sets are
  disjoint.

  Args:
    query: `[1, H_q, 1, D]` query tensor.
    key_cache: `[1, H_kv, cache_len, D]` (`k_ts_idx=2`) or
      `[1, H_kv, D, cache_len]` (`k_ts_idx=3`) key cache.
    value_cache: `[1, H_kv, D, cache_len]` (`v_ts_idx=3`) or
      `[1, H_kv, cache_len, D]` (`v_ts_idx=2`) value cache.
    topk_block_indices: `int32 [1, 1, block_topk]` selected block IDs (`-1`
      pad).
    vis_full: `bool [1, 1, 1, cache_len]` visibility mask.
    compress_ratio: Micro-block size `R`.
    scale: Attention scaling factor.
    k_ts_idx: Sequence axis index of `key_cache`.
    v_ts_idx: Sequence axis index of `value_cache`.

  Returns:
    `[1, 1, H_q, D]` attention output in `query.dtype`.
  """
  _, num_q_heads, _, head_dim = query.shape
  num_kv_heads = key_cache.shape[1]
  num_groups = num_q_heads // num_kv_heads
  total_kv_len = key_cache.shape[k_ts_idx]
  max_blocks = total_kv_len // compress_ratio
  block_tokens = max_blocks * compress_ratio
  block_topk = topk_block_indices.shape[-1]
  device = query.device

  # Locate the (at most one) partially visible block from the mask row.
  vis_row = vis_full.reshape(total_kv_len)
  vis_blocks = vis_row[:block_tokens].reshape(max_blocks, compress_ratio)
  block_complete = vis_blocks.all(dim=-1)
  block_partial = vis_blocks.any(dim=-1) & torch.logical_not(block_complete)
  tail_block = torch.argmax(
      block_partial.to(torch.float32), dim=0, keepdim=True
  ).to(torch.int32)
  tail_valid = block_partial.any(dim=0, keepdim=True)

  # Token ids of the selected blocks, the tail block and any trailing tokens
  # past the last full block; invalid (`-1`) slots are clamped and masked.
  idx = topk_block_indices.reshape(block_topk).to(torch.int32)
  sel_valid = torch.ge(idx, 0)
  sel_blocks = torch.where(sel_valid, idx, torch.zeros_like(idx))
  blocks = torch.cat([sel_blocks, tail_block], dim=0)
  block_valid = torch.cat([sel_valid, tail_valid], dim=0)
  r_range = torch.arange(compress_ratio, device=device, dtype=torch.int32)
  token_ids = (
      blocks.view(block_topk + 1, 1) * compress_ratio
      + r_range.view(1, compress_ratio)
  ).reshape((block_topk + 1) * compress_ratio)
  token_valid = (
      block_valid.view(block_topk + 1, 1)
      .expand(block_topk + 1, compress_ratio)
      .reshape((block_topk + 1) * compress_ratio)
  )
  if total_kv_len > block_tokens:
    trailing_ids = torch.arange(
        block_tokens, total_kv_len, device=device, dtype=torch.int32
    )
    token_ids = torch.cat([token_ids, trailing_ids], dim=0)
    token_valid = torch.cat(
        [token_valid, torch.ones_like(trailing_ids, dtype=torch.bool)], dim=0
    )
  num_tokens = token_ids.shape[0]
  keep = token_valid & torch.index_select(vis_row, 0, token_ids)

  # GATHER only the kept tokens, then cast the small gathered tiles to FP32.
  k_sel = torch.index_select(key_cache, k_ts_idx, token_ids)
  v_sel = torch.index_select(value_cache, v_ts_idx, token_ids)
  k_sel = (k_sel if k_ts_idx == 2 else k_sel.transpose(2, 3)).to(torch.float32)
  v_sel = (v_sel.transpose(2, 3) if v_ts_idx == 3 else v_sel).to(torch.float32)
  q_grouped = query.to(torch.float32).reshape(
      1, num_kv_heads, num_groups, head_dim
  )

  attn_logits = torch.matmul(q_grouped, k_sel.transpose(-2, -1)) * scale
  keep_4d = keep.view(1, 1, 1, num_tokens)
  attn_logits = torch.where(
      keep_4d, attn_logits, torch.full_like(attn_logits, _MASK_FILL_VALUE)
  )
  attn_weights = F.softmax(attn_logits, dim=-1, dtype=torch.float32)
  row_has_any = keep.any(dim=0, keepdim=True).view(1, 1, 1, 1)
  attn_weights = torch.where(
      row_has_any, attn_weights, torch.zeros_like(attn_weights)
  )
  attn_out = torch.matmul(attn_weights, v_sel)
  return (
      attn_out.reshape(1, num_q_heads, 1, head_dim)
      .transpose(1, 2)
      .contiguous()
      .to(query.dtype)
  )


def apply_sparse_sdpa_transposed(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    topk_block_indices: torch.Tensor,
    attention_mask: torch.Tensor,
    compress_ratio: int,
    block_topk: int,
    scale: float,
    k_ts_idx: int = 2,
    v_ts_idx: int = 3,
    scale_k: float | None = None,
    scale_v: float | None = None,
    k_bits: int = 8,
    v_bits: int = 8,
) -> torch.Tensor:
  """Computes GQA attention restricted to `topk_block_indices` + tail tokens.

  Args:
    query: `[B, H_q, S, D]` query tensor.
    key_cache: `[B, H_kv, cache_len, D]` key cache (transposed or seq-major).
    value_cache: `[B, H_kv, D, cache_len]` value cache (transposed).
    topk_block_indices: `int32 [B, S, block_topk]` selected block IDs (`-1`
      pad).
    attention_mask: `[B_m, 1, S, cache_len]` causal/padding mask.
    compress_ratio: Micro-block size `R`.
    block_topk: Number of selected complete blocks per query.
    scale: Attention scaling factor (`1 / sqrt(D)`).
    k_ts_idx: Sequence axis index of `key_cache`.
    v_ts_idx: Sequence axis index of `value_cache`.

  Returns:
    `[B, H_q, S, D]` attention output tensor.
  """
  batch_size, num_q_heads, seq_len, head_dim = query.shape
  num_kv_heads = key_cache.shape[1]
  total_kv_len = key_cache.shape[k_ts_idx]
  num_groups = num_q_heads // num_kv_heads

  attrs: dict[str, Any] = {
      "compress_ratio": int(compress_ratio),
      "block_topk": int(block_topk),
      "scale": float(scale),
      "k_ts_idx": int(k_ts_idx),
      "v_ts_idx": int(v_ts_idx),
  }
  if (scale_k is None) != (scale_v is None):
    raise ValueError("Both scale_k and scale_v must be provided together.")
  if scale_k is not None and scale_v is not None:
    if not (math.isfinite(scale_k) and scale_k > 0.0):
      raise ValueError(f"scale_k must be finite and > 0, got {scale_k!r}.")
    if not (math.isfinite(scale_v) and scale_v > 0.0):
      raise ValueError(f"scale_v must be finite and > 0, got {scale_v!r}.")
    attrs["scale_k"] = float(scale_k)
    attrs["scale_v"] = float(scale_v)
    key_cache = direct_cache_update.annotate_kv(key_cache, scale_k, k_bits)
    value_cache = direct_cache_update.annotate_kv(value_cache, scale_v, v_bits)
  builder = composite.StableHLOCompositeBuilder(
      name=SPARSE_SDPA_TRANSPOSED,
      attr=attrs,
  )
  query, key_cache, value_cache, topk_block_indices, attention_mask = (
      builder.mark_inputs(
          query, key_cache, value_cache, topk_block_indices, attention_mask
      )
  )
  if scale_k is not None and scale_v is not None:
    key_cache = direct_cache_update.dequantize_kv(key_cache, scale_k, k_bits)
    value_cache = direct_cache_update.dequantize_kv(
        value_cache, scale_v, v_bits
    )

  max_blocks = total_kv_len // compress_ratio
  block_tokens = max_blocks * compress_ratio

  vis_full = (
      attention_mask
      if attention_mask.dtype == torch.bool
      else torch.gt(attention_mask, -1.0)
  )
  if _use_decode_gather(
      batch_size,
      seq_len,
      vis_full.shape[0],
      total_kv_len,
      compress_ratio,
      topk_block_indices.shape[-1],
  ):
    attn_out = _sparse_sdpa_decode_gather(
        query,
        key_cache,
        value_cache,
        topk_block_indices,
        vis_full,
        compress_ratio,
        scale,
        k_ts_idx,
        v_ts_idx,
    )
    return builder.mark_outputs(attn_out)

  # Reconstruct boolean sparse token mask in decomposition for exact fallback.
  block_keep = _block_membership_mask(topk_block_indices, max_blocks)
  if vis_full.shape[0] != batch_size:
    vis_full = vis_full.expand(batch_size, -1, -1, -1)
  vis_blocks = vis_full[:, 0, :, :block_tokens].reshape(
      batch_size, seq_len, max_blocks, compress_ratio
  )
  block_complete = vis_blocks.all(dim=-1)
  block_keep = block_keep | (~block_complete)

  token_keep = torch.cat(
      [block_keep.unsqueeze(-1)] * compress_ratio, dim=-1
  ).reshape(batch_size, seq_len, block_tokens)
  if total_kv_len > block_tokens:
    token_keep = F.pad(token_keep, (0, total_kv_len - block_tokens), value=True)
  effective_vis = vis_full & token_keep.unsqueeze(1)

  # Grouped Q @ K^T -> masked softmax -> @ V (all rank <= 4). Compute dynamic
  # matmuls in FP32 inside the fallback body so CPU composite inlining supports
  # FP16-activation bundles, then cast `attn_out` back to `query.dtype`.
  q_grouped = query.to(torch.float32).reshape(
      batch_size, num_kv_heads, num_groups * seq_len, head_dim
  )
  k_for_bmm = (key_cache if k_ts_idx == 2 else key_cache.transpose(2, 3)).to(
      torch.float32
  )
  v_for_bmm = (
      value_cache.transpose(2, 3) if v_ts_idx == 3 else value_cache
  ).to(torch.float32)

  attn_logits = torch.matmul(q_grouped, k_for_bmm.transpose(-2, -1)) * scale
  attn_logits = attn_logits.reshape(
      batch_size, num_q_heads, seq_len, total_kv_len
  )
  attn_logits = torch.where(
      effective_vis,
      attn_logits,
      torch.full_like(attn_logits, _MASK_FILL_VALUE),
  )
  row_has_any = effective_vis.any(dim=-1, keepdim=True)
  attn_weights = F.softmax(attn_logits, dim=-1, dtype=torch.float32)
  attn_weights = torch.where(
      row_has_any, attn_weights, torch.zeros_like(attn_weights)
  )
  attn_weights = attn_weights.reshape(
      batch_size, num_kv_heads, num_groups * seq_len, total_kv_len
  )
  attn_out = torch.matmul(attn_weights, v_for_bmm)
  attn_out = (
      attn_out.reshape(batch_size, num_q_heads, seq_len, head_dim)
      .transpose(1, 2)
      .contiguous()
      .to(query.dtype)
  )
  return builder.mark_outputs(attn_out)
