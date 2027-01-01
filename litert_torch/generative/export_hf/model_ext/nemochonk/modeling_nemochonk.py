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
"""Reference NemoChonk model: eager, static-shape and traceable.

The model keeps `C` residual streams `[B, T, C, D]`. Every sublayer reads a
weighted, RMS-normalized mix of the streams and writes its output back to all of
them. A fused block holds one mixer (GDP3 linear attention or DSA sparse
attention) and at most one feed-forward sublayer (dense or shortcut latent MoE).

Parameters hold checkpoint values after folding (see the checkpoint resolver in
`extension.py`), so this file knows nothing about the checkpoint layout. The
module-level functions are the reference math of every exported composite; the
export wraps the same functions (`patch.py`), so there is one implementation of
each.

Shape symbols: `B` batch, `T` tokens per call, `S` cache length, `D` model
dimension, `C` residual streams, `H`/`Dk`/`Dv`/`R` GDP3 heads, key dimension,
value dimension and Householder steps, `Hq`/`Hkv`/`Dh` attention query heads,
key/value heads and head dimension, `Hi`/`Di` indexer heads and head dimension,
`E`/`L`/`Hd` experts, latent dimension and expert hidden dimension.
"""

from collections.abc import Iterable
from typing import Any

# Registers torch.ops.tfl.*
from litert_torch.backend.torch_tfl import _ops as _
from litert_torch.generative.export_hf.core import cache as cache_lib
from litert_torch.generative.export_hf.core import cache_base as cache_base_lib
from litert_torch.generative.export_hf.core import utils as core_utils
from litert_torch.generative.export_hf.experimental.composites import cache_update as gpu_cache_update
from litert_torch.generative.export_hf.experimental.composites import short_conv
from litert_torch.generative.export_hf.model_ext.nemochonk import config as config_lib
import torch
from torch import nn
from torch.utils import _pytree as pytree
from transformers import modeling_outputs

# Value written to the GDP3 decay and update gates of padding rows: it makes the
# decay exactly 1 and the update gate exactly 0, so the row leaves the state
# unchanged.
_GDP_PAD_LOGIT = -1e4

# Input elements per scale of the INT4 expert constants.
_INT4_BLOCK = 32


# ------------------------------------------------------------------------------
# Reference math.
# ------------------------------------------------------------------------------


def wide_residual_read(
    streams: torch.Tensor,
    read_w: torch.Tensor,
    norm_w: torch.Tensor,
    *,
    epsilon: float,
    num_streams: int,
) -> torch.Tensor:
  """Weighted sum of the streams, then RMSNorm.

  Args:
    streams: `[B, T, C, D]`.
    read_w: `[C]` read weights.
    norm_w: `[D]` RMSNorm weight.
    epsilon: RMSNorm epsilon.
    num_streams: `C`.

  Returns:
    `[B, T, D]`.
  """
  x = (streams * read_w.view(1, 1, num_streams, 1)).sum(dim=2)
  return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + epsilon) * norm_w


def wide_residual_write(
    streams: torch.Tensor,
    update: torch.Tensor,
    ret_w: torch.Tensor,
    write_w: torch.Tensor,
    *,
    num_streams: int,
) -> torch.Tensor:
  """Scales each stream by its retention and adds the scaled update.

  Args:
    streams: `[B, T, C, D]`.
    update: `[B, T, D]`.
    ret_w: `[C]` retention weights.
    write_w: `[C]` write weights.
    num_streams: `C`.

  Returns:
    `[B, T, C, D]`.
  """
  return streams * ret_w.view(1, 1, num_streams, 1) + update.unsqueeze(
      2
  ) * write_w.view(1, 1, num_streams, 1)


def clamped_relu_square(x: torch.Tensor, *, clamp_scale: float) -> torch.Tensor:
  """`relu(clamp_scale * tanh(clamp(x / clamp_scale, -20, 20))) ** 2`.

  Args:
    x: Any shape.
    clamp_scale: Soft clamp of the pre-activation; no clamp if not positive.

  Returns:
    Same shape as `x`.
  """
  if clamp_scale > 0.0:
    x = clamp_scale * torch.tanh(torch.clamp(x / clamp_scale, -20.0, 20.0))
  r = torch.relu(x)
  return r * r


def rms_norm(
    x: torch.Tensor, weight: torch.Tensor, *, eps: float
) -> torch.Tensor:
  """RMSNorm over the last axis."""
  return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight


def layer_norm(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, *, eps: float
) -> torch.Tensor:
  """Mean-centered LayerNorm over the last axis (population variance)."""
  centered = x - x.mean(-1, keepdim=True)
  var = centered.pow(2).mean(-1, keepdim=True)
  return centered * torch.rsqrt(var + eps) * weight + bias


def _softplus(x: torch.Tensor) -> torch.Tensor:
  return torch.relu(x) + torch.log1p(torch.exp(-torch.abs(x)))


def _silu(x: torch.Tensor) -> torch.Tensor:
  return x * torch.sigmoid(x)


def gdp3_block(
    conv_out: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    z_gate: torch.Tensor,
    a_neg_exp: torch.Tensor,
    dt_bias: torch.Tensor,
    o_norm: torch.Tensor,
    state_in: torch.Tensor,
    *,
    num_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    num_householder: int,
    l2_eps: float,
    rms_eps: float,
    decay_min: float,
) -> tuple[torch.Tensor, torch.Tensor]:
  """GDP3 recurrence: `R` gated rank-1 state updates per token, then a read.

  Per token and head, with state `S` of shape `[Dv, Dk]`:

  ```
  q      = conv_q / sqrt(sum(conv_q^2) + l2_eps) / sqrt(Dk)
  decay  = exp(a_neg_exp * softplus(alpha + dt_bias))
  for r in range(R):
    k_r   = conv_k[r] / sqrt(sum(conv_k[r]^2) + l2_eps)
    d     = decay if r == 0 else 1
    delta = (conv_v[r] - d * (S @ k_r)) * sigmoid(beta[r])
    S     = d * S + outer(delta, k_r)
  y   = (S @ q) * silu(z_gate)
  out = y * rsqrt(mean(y^2) + rms_eps) * o_norm
  ```

  The decay applies on the first step only and the gate comes before the norm.
  The loop is unrolled over tokens; nothing in it exceeds rank 4.

  Args:
    conv_out: `[B, T, H * (Dk + R * (Dk + Dv))]`, the convolved and activated
      projection laid out as `[q | k_0 .. k_{R-1} | v_0 .. v_{R-1}]`, each piece
      head-major inside.
    alpha: `[B, T, H]` raw decay logits.
    beta: `[B, T, R * H]` raw update-gate logits, index `r * H + h`.
    z_gate: `[B, T, H * Dv]` raw output-gate values.
    a_neg_exp: `[H]`, `-exp(A_log)`.
    dt_bias: `[H]`.
    o_norm: `[H * Dv]` output norm weight.
    state_in: `[B, H, Dv, Dk]`.
    num_heads: `H`.
    head_k_dim: `Dk`.
    head_v_dim: `Dv`.
    num_householder: `R`.
    l2_eps: Added to the sum of squares in the L2 normalizations.
    rms_eps: Output RMSNorm epsilon.
    decay_min: Lower bound of the decay (positive), of its log (negative), or 0
      for none.

  Returns:
    `(out [B, T, H * Dv], state_out [B, H, Dv, Dk])`.
  """
  b, t, _ = conv_out.shape
  h, dk, dv, steps = num_heads, head_k_dim, head_v_dim, num_householder
  q_end = h * dk
  k_end = q_end + steps * h * dk

  q = conv_out[:, :, :q_end].reshape(b, t, h, dk)
  q = q * torch.rsqrt(q.pow(2).sum(-1, keepdim=True) + l2_eps) * (dk**-0.5)
  q_rows = q.permute(0, 2, 1, 3)  # [B, H, T, Dk]

  g = a_neg_exp.view(1, 1, h) * _softplus(alpha + dt_bias.view(1, 1, h))
  if decay_min < 0.0:
    g = torch.clamp(g, min=decay_min, max=0.0)
  decay = torch.exp(g)
  if decay_min > 0.0:
    decay = torch.clamp(decay, min=decay_min, max=1.0)
  d_cols = decay.permute(0, 2, 1).reshape(b, h, 1, t)

  # One tensor per Householder step, laid out so that a single slice along the
  # token axis already has the shape the update broadcasts with.
  k_rows, v_cols, b_cols = [], [], []
  for r in range(steps):
    k_r = conv_out[:, :, q_end + r * h * dk : q_end + (r + 1) * h * dk]
    k_r = k_r.reshape(b, t, h, dk)
    k_r = k_r * torch.rsqrt(k_r.pow(2).sum(-1, keepdim=True) + l2_eps)
    k_rows.append(k_r.permute(0, 2, 1, 3))  # [B, H, T, Dk]
    v_r = conv_out[:, :, k_end + r * h * dv : k_end + (r + 1) * h * dv]
    v_cols.append(v_r.reshape(b, t, h, dv).permute(0, 2, 3, 1))  # [B, H, Dv, T]
    b_r = torch.sigmoid(beta[:, :, r * h : (r + 1) * h])
    b_cols.append(b_r.permute(0, 2, 1).reshape(b, h, 1, t))

  state = state_in
  ys = []
  for i in range(t):
    for r in range(steps):
      k_i = k_rows[r][:, :, i : i + 1, :]  # [B, H, 1, Dk]
      sk = (state * k_i).sum(-1, keepdim=True)  # [B, H, Dv, 1]
      v_i = v_cols[r][:, :, :, i : i + 1]  # [B, H, Dv, 1]
      b_i = b_cols[r][:, :, :, i : i + 1]  # [B, H, 1, 1]
      if r == 0:
        d_i = d_cols[:, :, :, i : i + 1]  # [B, H, 1, 1]
        state = d_i * state + ((v_i - d_i * sk) * b_i) * k_i
      else:
        state = state + ((v_i - sk) * b_i) * k_i
    ys.append((state * q_rows[:, :, i : i + 1, :]).sum(-1, keepdim=True))
  y = torch.cat(ys, dim=3) if t > 1 else ys[0]  # [B, H, Dv, T]
  y = y.permute(0, 3, 1, 2)  # [B, T, H, Dv]
  y = y * _silu(z_gate.reshape(b, t, h, dv))
  out = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + rms_eps)
  out = out * o_norm.view(1, 1, h, dv)
  return out.reshape(b, t, h * dv), state


def stable_topk(scores: torch.Tensor, k: int) -> torch.Tensor:
  """Indices of the `k` largest scores, ties to the lower index, as int32."""
  order = torch.sort(scores, dim=-1, descending=True, stable=True).indices
  return order[..., :k].to(torch.int32)


def dsa_indexer(
    x: torch.Tensor,
    q_idx: torch.Tensor,
    k_idx_new: torch.Tensor,
    weights_proj_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    k_norm_b: torch.Tensor,
    k_cache_in: torch.Tensor,
    start_pos: torch.Tensor,
    *,
    index_n_heads: int,
    index_head_dim: int,
    topk: int,
    norm_eps: float,
    weight_scale: float,
    topk_fn: Any = stable_topk,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Writes the new index keys, then selects the keys each token attends to.

  Row `t` of the chunk is at absolute position `start_pos + t`. Its key is
  written before scoring, so a token can select itself. Writes at or past `S`
  are dropped. Token `t` scores every key at positions `<= start_pos + t` with
  `sum_h relu(q[t, h] . key) * w[t, h]` and keeps the `topk` best.

  The result is a set: when fewer than `topk` keys are available the remaining
  slots hold `-1`, always at the end, and consumers must not rely on the order
  of the valid entries.

  Args:
    x: `[B, T, D]`, the un-normalized mixer input (importance weights).
    q_idx: `[B, T, Hi, Di]` index queries.
    k_idx_new: `[B, T, Di]` new index keys, before their LayerNorm.
    weights_proj_w: `[Hi, D]` importance projection.
    k_norm_w: `[Di]` key LayerNorm weight.
    k_norm_b: `[Di]` key LayerNorm bias.
    k_cache_in: `[B, S, Di]` index key cache.
    start_pos: int32 `[1]`, position of the first row of the chunk.
    index_n_heads: `Hi`.
    index_head_dim: `Di`.
    topk: Number of selected keys.
    norm_eps: Key LayerNorm epsilon.
    weight_scale: Scale of the importance weights.
    topk_fn: `(scores, k) -> int32 indices`, descending, ties to lower index.

  Returns:
    `(topk_indices int32 [B, T, topk], k_cache_out [B, S, Di])`.
  """
  b, t, _ = x.shape
  s = k_cache_in.shape[1]
  hi, di = index_n_heads, index_head_dim
  device = x.device

  w = torch.matmul(x, weights_proj_w.t()) * weight_scale  # [B, T, Hi]
  k_n = layer_norm(k_idx_new, k_norm_w, k_norm_b, eps=norm_eps)

  pos = start_pos.reshape(1) + torch.arange(t, dtype=torch.int32, device=device)
  slots = torch.arange(s, dtype=torch.int32, device=device)
  hit = (pos.unsqueeze(1) == slots.unsqueeze(0)).to(k_n.dtype)  # [T, S]
  if t == 1:
    new = k_n * hit.view(1, s, 1)
  else:
    new = torch.matmul(hit.t().unsqueeze(0), k_n)  # [B, S, Di]
  written = hit.sum(dim=0) > 0  # [S]
  k_cache_out = torch.where(written.view(1, s, 1), new, k_cache_in)

  qk = torch.matmul(q_idx.reshape(b, t * hi, di), k_cache_out.transpose(1, 2))
  scores = (torch.relu(qk.reshape(b, t, hi, s)) * w.unsqueeze(-1)).sum(dim=2)
  # Causal bound: a token sees keys up to and including its own position.
  last = torch.clamp(pos, max=s - 1)  # [T]
  causal = slots.view(1, 1, s) <= last.view(1, t, 1)
  scores = torch.where(
      causal, scores, torch.full_like(scores, torch.finfo(torch.float32).min)
  )
  k_sel = min(topk, s)
  indices = topk_fn(scores, k_sel)  # [B, T, k_sel]
  rank = torch.arange(k_sel, dtype=torch.int32, device=device)
  available = rank.view(1, 1, k_sel) < (last + 1).view(1, t, 1)
  indices = torch.where(available, indices, torch.full_like(indices, -1))
  if k_sel < topk:
    pad = torch.full((b, t, topk - k_sel), -1, dtype=torch.int32, device=device)
    indices = torch.cat([indices, pad], dim=-1)
  return indices, k_cache_out


def dsa_sparse_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    topk_indices: torch.Tensor,
    start_pos: torch.Tensor,
    *,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    scale: float,
    topk: int,
) -> torch.Tensor:
  """Multi-query attention over the keys selected by the indexer.

  The softmax runs over the selected keys only. Query head `h` uses key/value
  head `h // (Hq // Hkv)`. Entries of `topk_indices` that are negative or past
  the token's own position are ignored.

  Args:
    q: `[B, T, Hq, Dh]`.
    k_cache: `[B, S, Hkv, Dh]`, already holding the keys of this chunk.
    v_cache: `[B, S, Hkv, Dh]`, already holding the values of this chunk.
    topk_indices: int32 `[B, T, topk]`, distinct per row, `-1` for unused.
    start_pos: int32 `[1]`, position of the first row of the chunk.
    n_heads: `Hq`.
    n_kv_heads: `Hkv`.
    head_dim: `Dh`.
    scale: Score scale.
    topk: Number of selected keys.

  Returns:
    `[B, T, Hq, Dh]`.
  """
  b, t, _, _ = q.shape
  s = k_cache.shape[1]
  hkv, dh = n_kv_heads, head_dim
  group = n_heads // hkv
  device = q.device

  pos = start_pos.reshape(1) + torch.arange(t, dtype=torch.int32, device=device)
  last = torch.clamp(pos, max=s - 1).view(1, t, 1)
  ok = (topk_indices >= 0) & (topk_indices <= last)  # [B, T, topk]
  safe = torch.where(ok, topk_indices, torch.zeros_like(topk_indices))
  batch_offset = torch.arange(b, dtype=torch.int32, device=device) * s
  flat = (safe + batch_offset.view(b, 1, 1)).reshape(b * t * topk)
  k_sel = torch.ops.tfl.gather(k_cache.reshape(b * s, hkv * dh), flat, 0)
  v_sel = torch.ops.tfl.gather(v_cache.reshape(b * s, hkv * dh), flat, 0)
  k_sel = k_sel.reshape(b * t, topk, hkv, dh).permute(0, 2, 3, 1)
  v_sel = v_sel.reshape(b * t, topk, hkv, dh).permute(0, 2, 1, 3)
  scores = torch.matmul(q.reshape(b * t, hkv, group, dh), k_sel) * scale
  scores = torch.where(
      ok.reshape(b * t, 1, 1, topk),
      scores,
      torch.full_like(scores, torch.finfo(torch.float32).min),
  )
  out = torch.matmul(torch.softmax(scores, dim=-1), v_sel)
  return out.reshape(b, t, n_heads, dh)


def route(
    logits: torch.Tensor,
    router_bias: torch.Tensor,
    *,
    top_k: int,
    routed_scale: float,
    renorm_eps: float,
    topk_fn: Any = stable_topk,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Selects `top_k` experts and their mixing weights.

  The bias is added to the sigmoid probability and only affects the selection.
  The mixing weights are the unbiased probabilities of the selected experts,
  normalized to sum to one and scaled by `routed_scale`.

  Args:
    logits: `[B, T, E]` router logits.
    router_bias: `[E]` score-space bias.
    top_k: Experts per token.
    routed_scale: Scale of the mixing weights.
    renorm_eps: Added to the sum of the selected probabilities.
    topk_fn: `(scores, k) -> int32 indices`, descending, ties to lower index.

  Returns:
    `(top_indices int32 [B, T, top_k], top_weights [B, T, top_k])`.
  """
  num_experts = logits.shape[-1]
  probs = torch.sigmoid(logits)
  top_indices = topk_fn(probs + router_bias, top_k)
  experts = torch.arange(num_experts, dtype=torch.int32, device=logits.device)
  one_hot = (
      top_indices.unsqueeze(-1) == experts.view(1, 1, 1, num_experts)
  ).to(torch.float32)
  top_probs = (one_hot * probs.unsqueeze(2)).sum(dim=-1)  # [B, T, top_k]
  top_weights = (
      top_probs / (top_probs.sum(-1, keepdim=True) + renorm_eps) * routed_scale
  )
  return top_indices, top_weights


def route_padding_rows_to_first(
    top_indices: torch.Tensor, top_weights: torch.Tensor, valid: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
  """Gives padding rows the experts of row 0 with zero weights.

  A padding row holds stale data, which would route to arbitrary experts and
  make a runtime that fetches expert weights on demand fetch them for nothing.
  Its result is not used, so it can take the experts row 0 already needs.
  Valid rows are unchanged.

  Args:
    top_indices: int32 `[B, T, k]` expert ids.
    top_weights: `[B, T, k]` mixing weights.
    valid: bool `[B, T]`; row 0 must be valid.

  Returns:
    The `(top_indices, top_weights)` to use.
  """
  valid = valid.unsqueeze(-1)
  top_indices = torch.where(valid, top_indices, top_indices[:, :1, :])
  top_weights = torch.where(valid, top_weights, torch.zeros_like(top_weights))
  return top_indices, top_weights


def routed_experts_gather(
    latent: torch.Tensor,
    top_weights: torch.Tensor,
    top_indices: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
    *,
    clamp_scale: float,
) -> torch.Tensor:
  """Routed experts by gathering the selected expert matrices (eager only).

  `y = sum_i w_i * down[e_i] @ clamped_relu_square(up[e_i] @ x)`.

  Args:
    latent: `[B, T, L]`.
    top_weights: `[B, T, k]`.
    top_indices: int `[B, T, k]`.
    up: `[E, Hd, L]`.
    down: `[E, L, Hd]`.
    clamp_scale: Clamp scale of the activation.

  Returns:
    `[B, T, L]`.
  """
  indices = top_indices.to(torch.long)
  hidden = torch.einsum("btkhl,btl->btkh", up[indices], latent)
  hidden = clamped_relu_square(hidden, clamp_scale=clamp_scale)
  out = torch.einsum("btklh,btkh->btkl", down[indices], hidden)
  return (out * top_weights.unsqueeze(-1)).sum(dim=2)


def routed_experts_dense(
    latent: torch.Tensor,
    top_weights: torch.Tensor,
    top_indices: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
    *,
    clamp_scale: float,
) -> torch.Tensor:
  """Routed experts as an exact dense decomposition with standard ops.

  Evaluates every expert, scales each expert's hidden activation by its mixing
  weight (zero if not selected) and applies all down projections in one matrix
  product. Same arguments and result as `routed_experts_gather`.

  Args:
    latent: `[B, T, L]`.
    top_weights: `[B, T, k]`.
    top_indices: int `[B, T, k]`.
    up: `[E, Hd, L]`.
    down: `[E, L, Hd]`.
    clamp_scale: Clamp scale of the activation.

  Returns:
    `[B, T, L]`.
  """
  b, t, _ = latent.shape
  num_experts, hidden_dim, latent_dim = up.shape
  hidden = torch.matmul(
      latent, up.reshape(num_experts * hidden_dim, latent_dim).t()
  )
  hidden = clamped_relu_square(hidden, clamp_scale=clamp_scale)
  experts = torch.arange(num_experts, dtype=torch.int32, device=latent.device)
  one_hot = (
      top_indices.unsqueeze(-1) == experts.view(1, 1, 1, num_experts)
  ).to(torch.float32)
  gate = (one_hot * top_weights.unsqueeze(-1)).sum(dim=2)  # [B, T, E]
  hidden = hidden.reshape(b, t, num_experts, hidden_dim) * gate.unsqueeze(-1)
  down_flat = down.permute(1, 0, 2).reshape(
      latent_dim, num_experts * hidden_dim
  )
  return torch.matmul(
      hidden.reshape(b, t, num_experts * hidden_dim), down_flat.t()
  )


class NemoChonkOps:
  """Lowering points of the model. The defaults are the reference math.

  The export replaces the instance on the model with one that emits composites
  and custom ops (`patch.ExportOps`).
  """

  def wide_residual_read(
      self, streams, read_w, norm_w, *, epsilon, num_streams
  ):
    return wide_residual_read(
        streams, read_w, norm_w, epsilon=epsilon, num_streams=num_streams
    )

  def wide_residual_write(
      self, streams, update, ret_w, write_w, *, num_streams
  ):
    return wide_residual_write(
        streams, update, ret_w, write_w, num_streams=num_streams
    )

  def clamped_relu_square(self, x, *, clamp_scale):
    return clamped_relu_square(x, clamp_scale=clamp_scale)

  def conv_silu(
      self, qkv, conv_state, conv_weight, num_valid_tokens, *, kernel
  ):
    """Causal depthwise conv over `[conv_state ; qkv]`, then SiLU."""
    del kernel
    return short_conv.short_conv(
        qkv,
        conv_state,
        conv_weight,
        None,
        num_valid_tokens,
        is_gated=False,
        use_silu=True,
    )

  def gdp3_block(self, *operands, **attrs):
    return gdp3_block(*operands, **attrs)

  def dsa_indexer(self, *operands, **attrs):
    return dsa_indexer(*operands, topk_fn=self.topk, **attrs)

  def dsa_sparse_attention(self, *operands, **attrs):
    return dsa_sparse_attention(*operands, **attrs)

  def rms_norm(self, x, weight, *, eps):
    return rms_norm(x, weight, eps=eps)

  def topk(self, scores, k):
    return stable_topk(scores, k)

  def route(self, logits, router_bias, *, top_k, routed_scale, renorm_eps):
    return route(
        logits,
        router_bias,
        top_k=top_k,
        routed_scale=routed_scale,
        renorm_eps=renorm_eps,
        topk_fn=self.topk,
    )

  def routed_experts(self, experts, latent, top_weights, top_indices):
    if experts.storage != config_lib.EXPERT_STORAGE_FP32:
      raise RuntimeError(
          f"Expert storage '{experts.storage}' holds no float weights; the"
          " reference math needs expert_storage='fp32'."
      )
    return routed_experts_gather(
        latent,
        top_weights,
        top_indices,
        experts.up,
        experts.down,
        clamp_scale=experts.clamp_scale,
    )


# ------------------------------------------------------------------------------
# Modules.
# ------------------------------------------------------------------------------


def _linear(in_features: int, out_features: int) -> nn.Linear:
  return nn.Linear(in_features, out_features, bias=False)


def _param(*shape: int, value: float = 1.0) -> nn.Parameter:
  return nn.Parameter(torch.full(shape, value, dtype=torch.float32))


class NemoChonkRoutedExperts(nn.Module):
  """The routed experts of one MoE layer.

  The storage follows `config.expert_storage`:

  * `fp32`: float parameters `up [E, Hd, L]` and `down [E, L, Hd]`.
  * `lut_records`: the experts stay packed in an external record bank. The
    module only holds `records`, a `uint8 [E, 1]` placeholder for the bank
    operand, and `tensor_scales [2, E]` (ones).
  * `int4`: export-only storage-less buffers for INT4 block-32 constants:
    codes `up_weight [Hd, E, 1, L]` and `down_weight [L, E, 1, Hd]` with
    float16 scales `up_scale [Hd, E, 1, L / 32]` and
    `down_scale [L, E, 1, Hd / 32]`, plus `per_expert_scale [E]` (ones). The
    export fills them while converting.

  Attributes:
    bank_index: Ordinal of this MoE layer among the exported MoE layers.
    block_index: Fused-block id of this layer in the full model.
    layer_index: Checkpoint layer that holds this layer's experts.
  """

  def __init__(
      self,
      config: config_lib.NemoChonkConfig,
      bank_index: int = 0,
      block_index: int = 0,
      layer_index: int = 0,
  ):
    super().__init__()
    self.storage = config.expert_storage
    self.num_experts = config.moe_num_experts
    self.top_k = config.moe_top_k
    self.latent_dim = config.moe_latent_dim
    self.hidden_dim = config.moe_hidden_dim
    self.clamp_scale = config.clamp_scale
    self.bank_index = bank_index
    self.block_index = block_index
    self.layer_index = layer_index
    if self.storage == config_lib.EXPERT_STORAGE_FP32:
      shape_up = (self.num_experts, self.hidden_dim, self.latent_dim)
      shape_down = (self.num_experts, self.latent_dim, self.hidden_dim)
      self.up = nn.Parameter(torch.empty(shape_up).normal_(std=0.02))
      self.down = nn.Parameter(torch.empty(shape_down).normal_(std=0.02))
    elif self.storage == config_lib.EXPERT_STORAGE_LUT_RECORDS:
      self.register_buffer(
          "records",
          torch.zeros((self.num_experts, 1), dtype=torch.uint8),
          persistent=False,
      )
      self.register_buffer(
          "tensor_scales",
          torch.ones((2, self.num_experts), dtype=torch.float32),
          persistent=False,
      )
    elif self.storage == config_lib.EXPERT_STORAGE_INT4:
      experts, hidden, latent = (
          self.num_experts,
          self.hidden_dim,
          self.latent_dim,
      )
      block = _INT4_BLOCK
      for name, shape, dtype in (
          ("up_weight", (hidden, experts, 1, latent), torch.int8),
          ("up_scale", (hidden, experts, 1, latent // block), torch.float16),
          ("down_weight", (latent, experts, 1, hidden), torch.int8),
          ("down_scale", (latent, experts, 1, hidden // block), torch.float16),
      ):
        self.register_buffer(
            name,
            torch.empty(shape, dtype=dtype, device="meta"),
            persistent=False,
        )
      self.register_buffer(
          "per_expert_scale",
          torch.ones((experts,), dtype=torch.float32),
          persistent=False,
      )
    else:
      raise NotImplementedError(
          f"Expert storage '{self.storage}' is not implemented."
      )


class NemoChonkMoE(nn.Module):
  """Shortcut latent MoE: a routed latent path plus a shared expert."""

  def __init__(
      self,
      config: config_lib.NemoChonkConfig,
      bank_index: int = 0,
      block_index: int = 0,
      layer_index: int = 0,
  ):
    super().__init__()
    dim, latent = config.dim, config.moe_latent_dim
    self.num_streams = config.num_streams
    self.norm_eps = float(config.norm_eps)
    self.clamp_scale = config.clamp_scale
    self.top_k = config.moe_top_k
    self.routed_scale = config.moe_routed_scale
    self.renorm_eps = config.moe_renorm_eps
    self.shortcut_read_w = _param(config.num_streams)
    self.shortcut_norm_w = _param(dim)
    self.router = _linear(dim, config.moe_num_experts)
    self.router_bias = _param(config.moe_num_experts, value=0.0)
    self.latent_down = _linear(dim, latent)
    self.routed_norm_w = _param(latent)
    self.latent_up = _linear(latent, dim)
    self.shared_up = _linear(dim, config.moe_shared_hidden_dim)
    self.shared_down = _linear(config.moe_shared_hidden_dim, dim)
    self.experts = NemoChonkRoutedExperts(
        config, bank_index, block_index, layer_index
    )

  def route(
      self, ops: NemoChonkOps, streams: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reads the shortcut and routes it. Depends only on `streams`."""
    shortcut = ops.wide_residual_read(
        streams,
        self.shortcut_read_w,
        self.shortcut_norm_w,
        epsilon=self.norm_eps,
        num_streams=self.num_streams,
    )
    top_indices, top_weights = ops.route(
        self.router(shortcut),
        self.router_bias,
        top_k=self.top_k,
        routed_scale=self.routed_scale,
        renorm_eps=self.renorm_eps,
    )
    return shortcut, top_indices, top_weights

  def forward(
      self,
      ops: NemoChonkOps,
      shortcut: torch.Tensor,
      top_indices: torch.Tensor,
      top_weights: torch.Tensor,
      x: torch.Tensor,
  ) -> torch.Tensor:
    """Returns the MoE update.

    Args:
      ops: Lowering points.
      shortcut: `[B, T, D]`, the pre-mixer shortcut read. The routed path uses
        only this.
      top_indices: int32 `[B, T, k]` from `route`.
      top_weights: `[B, T, k]` from `route`.
      x: `[B, T, D]`, the post-mixer read, used by the shared expert.

    Returns:
      `[B, T, D]`.
    """
    latent = self.latent_down(shortcut)
    routed = ops.routed_experts(self.experts, latent, top_weights, top_indices)
    routed = ops.rms_norm(routed, self.routed_norm_w, eps=self.norm_eps)
    routed = self.latent_up(routed)
    shared = self.shared_down(
        ops.clamped_relu_square(self.shared_up(x), clamp_scale=self.clamp_scale)
    )
    return shared + routed


class NemoChonkDenseFfn(nn.Module):
  """Dense feed-forward: `down(clamped_relu_square(up(x)))`."""

  def __init__(self, config: config_lib.NemoChonkConfig):
    super().__init__()
    self.clamp_scale = config.clamp_scale
    self.up = _linear(config.dim, config.hidden_dim)
    self.down = _linear(config.hidden_dim, config.dim)

  def forward(self, ops: NemoChonkOps, x: torch.Tensor) -> torch.Tensor:
    return self.down(
        ops.clamped_relu_square(self.up(x), clamp_scale=self.clamp_scale)
    )


class NemoChonkGdp3Mixer(nn.Module):
  """GDP3 linear attention with a conv state and a recurrence state."""

  def __init__(self, config: config_lib.NemoChonkConfig):
    super().__init__()
    dim = config.dim
    self.heads = config.gdp_heads
    self.k_dim = config.gdp_k_dim
    self.v_dim = config.gdp_v_dim
    self.householder = config.gdp_householder
    self.kernel = config.gdp_kernel
    self.l2_eps = config.gdp_l2_eps
    self.rms_eps = float(config.norm_eps)
    self.decay_min = config.gdp_decay_min
    self.qkv_proj = _linear(dim, config.gdp_conv_channels)
    self.alpha_proj = _linear(dim, self.heads)
    self.beta_proj = _linear(dim, self.householder * self.heads)
    self.z_proj = _linear(dim, config.gdp_inner_dim)
    self.conv_weight = nn.Parameter(
        torch.empty(config.gdp_conv_channels, self.kernel).normal_(std=0.1)
    )
    self.a_neg_exp = _param(self.heads, value=-1.0)
    self.dt_bias = _param(self.heads, value=0.0)
    self.o_norm_w = _param(config.gdp_inner_dim)
    self.o_proj = _linear(config.gdp_inner_dim, dim)

  def forward(
      self,
      ops: NemoChonkOps,
      x: torch.Tensor,
      layer: "NemoChonkGdpCacheLayer",
      valid_mask: torch.Tensor | None,
      num_valid_tokens: torch.Tensor | None,
      step_states: tuple[dict[str, list[torch.Tensor]], int] | None = None,
  ) -> torch.Tensor:
    """Runs the mixer on a chunk and updates the cache layer.

    Args:
      ops: Lowering points.
      x: `[B, T, D]` mixer input.
      layer: The cache layer holding the conv and recurrence states.
      valid_mask: Optional bool `[B, T]`; padding rows leave the states as they
        are.
      num_valid_tokens: int32 `[1]`, the number of valid rows, with
        `valid_mask`.
      step_states: Optional `(sink, index)`. For `T > 1`, the states after each
        of the first `T - 1` rows are appended to `sink["c_{index}"]` (conv) and
        `sink["r_{index}"]` (recurrence), and the recurrence runs one row at a
        time, so that each of those states is a value of its own in the traced
        graph.

    Returns:
      `[B, T, D]`.
    """
    qkv = self.qkv_proj(x)
    alpha = self.alpha_proj(x)
    beta = self.beta_proj(x)
    z_gate = self.z_proj(x)
    conv_out, conv_state = ops.conv_silu(
        qkv,
        layer.conv_state,
        self.conv_weight,
        num_valid_tokens,
        kernel=self.kernel,
    )
    if valid_mask is not None:
      # The recurrence has no mask operand: padding rows get gate logits that
      # turn their update into the identity.
      valid = valid_mask.reshape(x.shape[0], x.shape[1], 1)
      alpha = torch.where(valid, alpha, torch.full_like(alpha, _GDP_PAD_LOGIT))
      beta = torch.where(valid, beta, torch.full_like(beta, _GDP_PAD_LOGIT))
    num_tokens = x.shape[1]
    if step_states is None or num_tokens == 1:
      out, state = self._recurrence(
          ops, conv_out, alpha, beta, z_gate, layer.gdp_state
      )
    else:
      sink, index = step_states
      # The conv state after row `t` is the last `K - 1` conv inputs up to it.
      padded = torch.cat([layer.conv_state, qkv], dim=1)
      sink[f"c_{index}"] = [
          padded[:, t + 1 : t + self.kernel, :] for t in range(num_tokens - 1)
      ]
      state = layer.gdp_state
      outs, states = [], []
      for t in range(num_tokens):
        out_t, state = self._recurrence(
            ops,
            conv_out[:, t : t + 1, :],
            alpha[:, t : t + 1, :],
            beta[:, t : t + 1, :],
            z_gate[:, t : t + 1, :],
            state,
        )
        outs.append(out_t)
        states.append(state)
      sink[f"r_{index}"] = states[:-1]
      out = torch.cat(outs, dim=1)
    layer.conv_state = conv_state
    layer.gdp_state = state
    return self.o_proj(out)

  def _recurrence(
      self,
      ops: NemoChonkOps,
      conv_out: torch.Tensor,
      alpha: torch.Tensor,
      beta: torch.Tensor,
      z_gate: torch.Tensor,
      state: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    return ops.gdp3_block(
        conv_out,
        alpha,
        beta,
        z_gate,
        self.a_neg_exp,
        self.dt_bias,
        self.o_norm_w,
        state,
        num_heads=self.heads,
        head_k_dim=self.k_dim,
        head_v_dim=self.v_dim,
        num_householder=self.householder,
        l2_eps=self.l2_eps,
        rms_eps=self.rms_eps,
        decay_min=self.decay_min,
    )


class NemoChonkDsaIndexer(nn.Module):
  """Parameters of the DSA indexer."""

  def __init__(self, config: config_lib.NemoChonkConfig):
    super().__init__()
    dim, hi, di = config.dim, config.dsa_index_heads, config.dsa_index_dim
    self.q_input_norm_w = _param(dim)
    self.q_input_norm_b = _param(dim, value=0.0)
    self.wq_b = _linear(dim, hi * di)
    self.wk = _linear(dim, di)
    self.k_norm_w = _param(di)
    self.k_norm_b = _param(di, value=0.0)
    self.weights_proj_w = nn.Parameter(torch.empty(hi, dim).normal_(std=0.02))


class NemoChonkDsaMixer(nn.Module):
  """Sparse multi-query attention over indexer-selected keys (no positions)."""

  def __init__(self, config: config_lib.NemoChonkConfig):
    super().__init__()
    dim = config.dim
    self.n_heads = config.n_heads
    self.n_kv_heads = config.n_kv_heads
    self.head_dim = config.head_dim
    self.index_heads = config.dsa_index_heads
    self.index_dim = config.dsa_index_dim
    self.topk = config.dsa_topk
    self.index_norm_eps = config.dsa_norm_eps
    self.weight_scale = config.dsa_weight_scale
    self.qkv_proj = _linear(
        dim, (self.n_heads + 2 * self.n_kv_heads) * self.head_dim
    )
    self.o_proj = _linear(self.n_heads * self.head_dim, dim)
    self.indexer = NemoChonkDsaIndexer(config)

  def _to_cache(self, states: torch.Tensor) -> torch.Tensor:
    """`[B, T, Hkv * Dh]` -> `[B, Hkv, T, Dh]`."""
    b, t, _ = states.shape
    if self.n_kv_heads == 1:
      return states.reshape(b, 1, t, self.head_dim)
    return states.reshape(b, t, self.n_kv_heads, self.head_dim).permute(
        0, 2, 1, 3
    )

  def _from_cache(self, cache: torch.Tensor, b: int) -> torch.Tensor:
    """`[1, B * Hkv, S, Dh]` -> `[B, S, Hkv, Dh]`."""
    s = cache.shape[2]
    if self.n_kv_heads == 1:
      return cache.reshape(b, s, 1, self.head_dim)
    if b != 1:
      cache = cache.reshape(b, self.n_kv_heads, s, self.head_dim)
    return cache.permute(0, 2, 1, 3)

  def forward(
      self,
      ops: NemoChonkOps,
      x: torch.Tensor,
      layer: "NemoChonkDsaCacheLayer",
      start_pos: torch.Tensor,
  ) -> torch.Tensor:
    b, t, _ = x.shape
    indexer = self.indexer
    # Only the index query sees the normalized input; index keys and importance
    # weights come from `x`.
    x_ln = layer_norm(
        x,
        indexer.q_input_norm_w,
        indexer.q_input_norm_b,
        eps=self.index_norm_eps,
    )
    q_idx = indexer.wq_b(x_ln).reshape(b, t, self.index_heads, self.index_dim)
    k_idx = indexer.wk(x)
    topk_indices, index_keys = ops.dsa_indexer(
        x,
        q_idx,
        k_idx,
        indexer.weights_proj_w,
        indexer.k_norm_w,
        indexer.k_norm_b,
        layer.index_keys,
        start_pos,
        index_n_heads=self.index_heads,
        index_head_dim=self.index_dim,
        topk=self.topk,
        norm_eps=self.index_norm_eps,
        weight_scale=self.weight_scale,
    )
    layer.index_keys = index_keys

    qkv = self.qkv_proj(x)
    q_end = self.n_heads * self.head_dim
    k_end = q_end + self.n_kv_heads * self.head_dim
    q = qkv[:, :, :q_end].reshape(b, t, self.n_heads, self.head_dim)
    keys, values = layer.update(
        self._to_cache(qkv[:, :, q_end:k_end]),
        self._to_cache(qkv[:, :, k_end:]),
    )
    out = ops.dsa_sparse_attention(
        q,
        self._from_cache(keys, b),
        self._from_cache(values, b),
        topk_indices,
        start_pos,
        n_heads=self.n_heads,
        n_kv_heads=self.n_kv_heads,
        head_dim=self.head_dim,
        scale=self.head_dim**-0.5,
        topk=self.topk,
    )
    return self.o_proj(out.reshape(b, t, self.n_heads * self.head_dim))


class NemoChonkBlock(nn.Module):
  """One fused block: a mixer and at most one feed-forward sublayer."""

  def __init__(
      self,
      config: config_lib.NemoChonkConfig,
      spec: config_lib.BlockSpec,
      bank_index: int = 0,
  ):
    super().__init__()
    streams, dim = config.num_streams, config.dim
    self.code = spec.code
    self.is_gdp = spec.is_gdp
    self.attn_read_w = _param(streams)
    self.attn_ret_w = _param(streams)
    self.attn_write_w = _param(streams)
    self.attn_norm_w = _param(dim)
    self.mixer = (
        NemoChonkGdp3Mixer(config) if spec.is_gdp else NemoChonkDsaMixer(config)
    )
    self.ffn = None
    self.moe = None
    if spec.ffn_layer is not None:
      self.ffn_read_w = _param(streams)
      self.ffn_ret_w = _param(streams)
      self.ffn_write_w = _param(streams)
      self.ffn_norm_w = _param(dim)
    if spec.has_dense_ffn:
      self.ffn = NemoChonkDenseFfn(config)
    if spec.has_moe:
      self.moe = NemoChonkMoE(
          config, bank_index, spec.block_index, spec.ffn_layer
      )


class NemoChonkModel(nn.Module):
  """Embedding, fused blocks and the readout parameters."""

  def __init__(self, config: config_lib.NemoChonkConfig):
    super().__init__()
    self.embed_tokens = nn.Embedding(config.vocab_size, config.dim)
    blocks = []
    bank_index = 0
    for spec in config.blocks:
      blocks.append(NemoChonkBlock(config, spec, bank_index))
      bank_index += int(spec.has_moe)
    self.blocks = nn.ModuleList(blocks)
    self.readout_read_w = _param(config.num_streams)
    self.final_norm_w = _param(config.dim)


class NemoChonkForCausalLM(nn.Module):
  """NemoChonk causal language model over a static LiteRT-LM cache."""

  _can_compile_fullgraph = True
  _supports_attention_backend = True

  def __init__(self, config: config_lib.NemoChonkConfig):
    super().__init__()
    self.config = config
    self.model = NemoChonkModel(config)
    self.lm_head = _linear(config.dim, config.vocab_size)
    self.ops = NemoChonkOps()

  def get_input_embeddings(self) -> nn.Module:
    return self.model.embed_tokens

  def get_output_embeddings(self) -> nn.Module:
    return self.lm_head

  def set_attn_implementation(self, attn_implementation: Any) -> None:
    """Accepted for the export pipeline; the model has one attention path."""
    del attn_implementation

  def forward(
      self,
      input_ids: torch.Tensor | None = None,
      inputs_embeds: torch.Tensor | None = None,
      position_ids: torch.Tensor | None = None,
      past_key_values: Any = None,
      cache_position: torch.Tensor | None = None,
      attention_mask: Any = None,
      valid_mask: torch.Tensor | None = None,
      logits_to_keep: int = 0,
      mtp_hidden_out: list[torch.Tensor] | None = None,
      step_state_sink: dict[str, list[torch.Tensor]] | None = None,
      alias_padding_routes: bool = False,
      **kwargs: Any,
  ) -> Any:
    """Runs one chunk of `T` tokens and updates the cache.

    Args:
      input_ids: `[B, T]` token ids, unless `inputs_embeds` is given.
      inputs_embeds: `[B, T, D]` embeddings.
      position_ids: Unused (the model has no positional encoding).
      past_key_values: A `NemoChonkLiteRTLMCache`.
      cache_position: int32 `[T]`; element 0 is the absolute position of the
        first row of the chunk.
      attention_mask: Unused.
      valid_mask: Optional bool `[B, T]`: the valid rows form a prefix, the rest
        is padding that must not change any state.
      logits_to_keep: If positive, only the logits of the last `logits_to_keep`
        rows are computed.
      mtp_hidden_out: If a list, the `[B, T, 2 * D]` hidden states an MTP
        drafter reads are appended to it: for every row, the readout of the
        residual streams before the final norm, then the final-normed hidden
        state the LM head reads.
      step_state_sink: If a dictionary and `T > 1`, it receives, per GDP3 block
        `j`, the conv states `c_{j}` and the recurrence states `r_{j}` after
        each of the first `T - 1` rows, as lists of `T - 1` tensors. Restoring
        the states after row `t` rolls the block back to that row; the DSA
        states are indexed by position and need no rollback.
      alias_padding_routes: Whether padding rows take the routed experts of row
        0 with zero weights (see `route_padding_rows_to_first`).
      **kwargs: Ignored export-pipeline arguments.

    Returns:
      A `CausalLMOutputWithPast` with float32 logits and the updated cache.
    """
    del position_ids, attention_mask, kwargs
    if past_key_values is None or cache_position is None:
      raise ValueError("past_key_values and cache_position are required.")
    cfg = self.config
    ops = self.ops
    cache = past_key_values
    if inputs_embeds is None:
      inputs_embeds = self.model.embed_tokens(input_ids)
    hidden = inputs_embeds.to(torch.float32)
    num_tokens = hidden.shape[1]
    runtime_args = cache.layers[0].get_cache_runtime_args()
    if runtime_args.get("cache_position") is not cache_position:
      # Not called through the export wrapper, which sets the runtime arguments
      # of this call itself.
      cache.set_cache_runtime_args({"cache_position": cache_position})
    start_pos = cache_position.reshape(-1)[:1].to(torch.int32)
    num_valid_tokens = None
    if num_tokens > 1 and valid_mask is not None:
      num_valid_tokens = (
          valid_mask[0].to(torch.float32).sum().to(torch.int32).reshape(1)
      )
    else:
      valid_mask = None

    num_streams = cfg.num_streams
    eps = float(cfg.norm_eps)
    streams = torch.cat([hidden.unsqueeze(2)] * num_streams, dim=2)
    for index, block in enumerate(self.model.blocks):
      layer = cache.layers[index]
      routing = None
      if block.moe is not None:
        # The router runs before the mixer and reads only the streams.
        routing = block.moe.route(ops, streams)
        if alias_padding_routes and valid_mask is not None:
          shortcut, top_indices, top_weights = routing
          routing = (
              shortcut,
              *route_padding_rows_to_first(
                  top_indices, top_weights, valid_mask
              ),
          )

      x = ops.wide_residual_read(
          streams,
          block.attn_read_w,
          block.attn_norm_w,
          epsilon=eps,
          num_streams=num_streams,
      )
      if block.is_gdp:
        mixed = block.mixer(
            ops,
            x,
            layer,
            valid_mask,
            num_valid_tokens,
            step_states=(
                None if step_state_sink is None else (step_state_sink, index)
            ),
        )
      else:
        mixed = block.mixer(ops, x, layer, start_pos)
      streams = ops.wide_residual_write(
          streams,
          mixed,
          block.attn_ret_w,
          block.attn_write_w,
          num_streams=num_streams,
      )

      if block.ffn is None and block.moe is None:
        continue
      x = ops.wide_residual_read(
          streams,
          block.ffn_read_w,
          block.ffn_norm_w,
          epsilon=eps,
          num_streams=num_streams,
      )
      if block.ffn is not None:
        update = block.ffn(ops, x)
      else:
        shortcut, top_indices, top_weights = routing
        update = block.moe(ops, shortcut, top_indices, top_weights, x)
      streams = ops.wide_residual_write(
          streams,
          update,
          block.ffn_ret_w,
          block.ffn_write_w,
          num_streams=num_streams,
      )

    hidden = ops.wide_residual_read(
        streams,
        self.model.readout_read_w,
        self.model.final_norm_w,
        epsilon=eps,
        num_streams=num_streams,
    )
    if mtp_hidden_out is not None:
      readout = (
          streams * self.model.readout_read_w.view(1, 1, num_streams, 1)
      ).sum(dim=2)
      mtp_hidden_out.append(
          torch.cat([readout, hidden], dim=-1).to(torch.float32)
      )
    if logits_to_keep:
      hidden = hidden[:, -int(logits_to_keep) :, :]
    logits = self.lm_head(hidden).to(torch.float32)
    return modeling_outputs.CausalLMOutputWithPast(
        logits=logits,
        **core_utils.model_output_cache_kwargs(
            modeling_outputs.CausalLMOutputWithPast, cache
        ),
    )


# ------------------------------------------------------------------------------
# Cache: one layer per fused block.
# ------------------------------------------------------------------------------


def _target_device(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
  device = kwargs.get("device")
  if device is None and args and isinstance(args[0], (torch.device, str)):
    device = args[0]
  return device


class NemoChonkGdpCacheLayer(cache_base_lib.LiteRTLMCacheLayerMixin):
  """State of a GDP3 mixer.

  Attributes:
    conv_state: `[B, K - 1, Ctot]`, the last conv inputs, oldest first.
    gdp_state: `[B, H, Dv, Dk]`, the recurrence state.
  """

  is_compileable = True
  is_sliding = False

  def __init__(
      self,
      conv_state: torch.Tensor,
      gdp_state: torch.Tensor,
      batch_size: int = 1,
  ):
    super().__init__()
    self.conv_state = conv_state
    self.gdp_state = gdp_state
    self.batch_size = batch_size
    self.is_initialized = True

  def get_batch_size(self) -> int:
    return self.batch_size

  def get_k_ts_idx(self) -> int:
    return 2  # Not used: the layer has no sequence axis.

  def get_v_ts_idx(self) -> int:
    return 2  # Not used: the layer has no sequence axis.

  def get_max_length(self) -> int:
    return 0

  def lazy_initialization(self, *args: Any, **kwargs: Any) -> None:
    raise NotImplementedError("Lazy initialization is not supported.")

  def update(self, *args: Any, **kwargs: Any) -> Any:
    raise ValueError("A GDP3 cache layer holds no keys or values.")

  def get_mask_sizes(self, cache_position: torch.Tensor) -> tuple[int, int]:
    del cache_position
    return 0, 0

  def get_seq_length(self) -> int:
    return 0

  def get_max_cache_shape(self) -> int:
    return 0

  def to(self, *args: Any, **kwargs: Any) -> "NemoChonkGdpCacheLayer":
    device = _target_device(args, kwargs)
    if device is not None:
      self.conv_state = self.conv_state.to(device=device)
      self.gdp_state = self.gdp_state.to(device=device)
    return self

  @classmethod
  def create_from_config(
      cls,
      model_config: Any,
      layer_index: int,
      export_config: Any,
      **kwargs: Any,
  ) -> "NemoChonkGdpCacheLayer":
    del layer_index, export_config
    batch_size = int(kwargs.get("batch_size", 1))
    conv_state = torch.zeros(
        (
            batch_size,
            model_config.gdp_kernel - 1,
            model_config.gdp_conv_channels,
        ),
        dtype=torch.float32,
    )
    gdp_state = torch.zeros(
        (
            batch_size,
            model_config.gdp_heads,
            model_config.gdp_v_dim,
            model_config.gdp_k_dim,
        ),
        dtype=torch.float32,
    )
    return cls(conv_state, gdp_state, batch_size=batch_size)


def _token_major_start(start_pos: torch.Tensor) -> torch.Tensor:
  """`[0, 0, start_pos, 0]`: where a `[1, H, T, D]` update is written."""
  zero = torch.zeros((1,), dtype=start_pos.dtype, device=start_pos.device)
  return torch.cat([zero, zero, start_pos.clone().reshape(1), zero], dim=0)


class NemoChonkDsaCacheLayer(cache_lib.LiteRTLMCacheLayer):
  """State of a DSA mixer.

  The key and value caches and their updates are all token-major: the sequence
  axis is axis 2 and the head dimension is last.

  Attributes:
    keys: `[1, B * Hkv, S, Dh]` attention keys.
    values: `[1, B * Hkv, S, Dh]` attention values.
    index_keys: `[B, S, Di]` indexer keys, after their LayerNorm.
  """

  def __init__(
      self,
      key_cache: torch.Tensor,
      value_cache: torch.Tensor,
      index_keys: torch.Tensor,
      batch_size: int = 1,
  ):
    super().__init__(
        key_cache=key_cache,
        value_cache=value_cache,
        layer_type="full_attention",
        batch_size=batch_size,
        k_ts_idx=2,
        v_ts_idx=2,
    )
    self.index_keys = index_keys

  def update(
      self,
      key_states: torch.Tensor,
      value_states: torch.Tensor,
      *args: Any,
      **kwargs: Any,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Writes `[B, Hkv, T, Dh]` keys and values at the cache position.

    With composites the write is an `odml.cache_update` whose value update is
    token-major like the key update, so the op states all four layouts
    (`k_cache_ts_idx`, `v_cache_ts_idx`, `k_update_ts_idx` and
    `v_update_ts_idx`, all 2). The shared cache layer passes the value update
    transposed and without layout attributes, which cannot be told apart by
    shape when the number of tokens equals the head dimension.

    Args:
      key_states: `[B, Hkv, T, Dh]` new keys.
      value_states: `[B, Hkv, T, Dh]` new values.
      *args: Passed to the shared cache layer when composites are off.
      **kwargs: Passed to the shared cache layer when composites are off.

    Returns:
      The updated `(keys, values)` caches.
    """
    runtime_args = self.get_cache_runtime_args()
    param_tensor = runtime_args.get("param_tensor")
    if not runtime_args.get("apply_gpu_composites", False) or (
        param_tensor is None
    ):
      return super().update(key_states, value_states, *args, **kwargs)
    cache_position = runtime_args.get("cache_position")
    if cache_position is None:
      raise ValueError("The cache position is not set.")
    seq_len = key_states.shape[2]
    self.cumulative_length += seq_len
    update_shape = (1, -1, seq_len, self.head_dim)
    key_states = key_states.to(self.keys.dtype).reshape(update_shape)
    value_states = value_states.to(self.values.dtype).reshape(update_shape)
    start_pos = cache_position.reshape(-1)[0]
    self.keys, self.values = gpu_cache_update.cache_update(
        key_states,
        value_states,
        param_tensor,
        self.keys,
        self.values,
        indices_k=_token_major_start(start_pos),
        indices_v=_token_major_start(start_pos),
        kv_heads=self.keys.shape[1],
        kv_batch_size=1,
        cache_len=self.max_cache_len,
        head_size=self.head_dim,
        is_ring_buffer=False,
        k_ts_idx=2,
        v_ts_idx=2,
        k_update_ts_idx=2,
        v_update_ts_idx=2,
    )
    return self.keys, self.values

  def to(self, *args: Any, **kwargs: Any) -> "NemoChonkDsaCacheLayer":
    device = _target_device(args, kwargs)
    if device is not None:
      self.keys = self.keys.to(device=device)
      self.values = self.values.to(device=device)
      self.index_keys = self.index_keys.to(device=device)
    return self

  @classmethod
  def create_from_config(
      cls,
      model_config: Any,
      layer_index: int,
      export_config: Any,
      **kwargs: Any,
  ) -> "NemoChonkDsaCacheLayer":
    del layer_index
    batch_size = int(kwargs.get("batch_size", 1))
    cache_length = kwargs.get("cache_length")
    if cache_length is None:
      cache_length = export_config.cache_length
    cache_length = int(cache_length)
    kv_shape = (
        1,
        batch_size * model_config.n_kv_heads,
        cache_length,
        model_config.head_dim,
    )
    return cls(
        torch.zeros(kv_shape, dtype=torch.float32),
        torch.zeros(kv_shape, dtype=torch.float32),
        torch.zeros(
            (batch_size, cache_length, model_config.dsa_index_dim),
            dtype=torch.float32,
        ),
        batch_size=batch_size,
    )


@cache_base_lib.register_cache_implementation
class NemoChonkLiteRTLMCache(cache_lib.LiteRTLMCache):
  """Cache with one GDP3 or DSA layer per exported fused block."""

  @classmethod
  def create_from_config(
      cls, model_config: Any, export_config: Any, **kwargs: Any
  ) -> "NemoChonkLiteRTLMCache":
    layers = []
    for spec in model_config.blocks:
      layer_cls = (
          NemoChonkGdpCacheLayer if spec.is_gdp else NemoChonkDsaCacheLayer
      )
      layers.append(
          layer_cls.create_from_config(
              model_config, spec.index, export_config, **kwargs
          )
      )
    return cls(layers)

  def to(self, *args: Any, **kwargs: Any) -> "NemoChonkLiteRTLMCache":
    for layer in self.layers:
      layer.to(*args, **kwargs)
    return self


def create_cache(
    config: config_lib.NemoChonkConfig, cache_length: int, batch_size: int = 1
) -> NemoChonkLiteRTLMCache:
  """Returns a zero-initialized cache for eager runs."""
  return NemoChonkLiteRTLMCache.create_from_config(
      config, None, batch_size=batch_size, cache_length=cache_length
  )


_GDP = "gdp"
_DSA = "dsa"


def _flatten_cache(
    cache: NemoChonkLiteRTLMCache,
) -> tuple[list[torch.Tensor], tuple[list[str], tuple[Any, ...]]]:
  """Flattens to `c_{j}`, `r_{j}` (GDP3) and `k_{j}`, `v_{j}`, `ik_{j}` (DSA)."""
  tensors: list[torch.Tensor] = []
  names: list[str] = []
  kinds: list[tuple[str, int]] = []
  for index, layer in enumerate(cache.layers):
    if isinstance(layer, NemoChonkGdpCacheLayer):
      tensors.extend((layer.conv_state, layer.gdp_state))
      names.extend((f"c_{index}", f"r_{index}"))
      kinds.append((_GDP, layer.batch_size))
    else:
      tensors.extend((layer.keys, layer.values, layer.index_keys))
      names.extend((f"k_{index}", f"v_{index}", f"ik_{index}"))
      kinds.append((_DSA, layer.batch_size))
  return tensors, (names, tuple(kinds))


def _unflatten_cache(
    values: Iterable[Any], context: Any
) -> NemoChonkLiteRTLMCache:
  """Rebuilds the cache from the tensors and context of `_flatten_cache`."""
  names, kinds = context
  by_name = dict(zip(names, list(values), strict=True))
  layers = []
  for index, (kind, batch_size) in enumerate(kinds):
    if kind == _GDP:
      layers.append(
          NemoChonkGdpCacheLayer(
              by_name[f"c_{index}"],
              by_name[f"r_{index}"],
              batch_size=batch_size,
          )
      )
    else:
      layers.append(
          NemoChonkDsaCacheLayer(
              by_name[f"k_{index}"],
              by_name[f"v_{index}"],
              by_name[f"ik_{index}"],
              batch_size=batch_size,
          )
      )
  return NemoChonkLiteRTLMCache(layers)


def _flatten_cache_with_keys(cache: NemoChonkLiteRTLMCache) -> Any:
  tensors, context = _flatten_cache(cache)
  return [
      (pytree.MappingKey(name), tensor)
      for name, tensor in zip(context[0], tensors, strict=True)
  ], context


pytree.register_pytree_node(
    NemoChonkLiteRTLMCache,
    _flatten_cache,
    _unflatten_cache,
    flatten_with_keys_fn=_flatten_cache_with_keys,
    serialized_type_name="",
)
