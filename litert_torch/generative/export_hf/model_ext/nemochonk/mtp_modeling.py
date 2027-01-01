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
"""Reference NemoChonk multi-token-prediction (MTP) drafter.

A NemoChonk checkpoint may carry an MTP head: one extra decoder layer that,
from the target model's hidden state at a position and the embedding of the
token that follows it, predicts the token after that one. Applied recursively
it drafts several tokens, which the target model then verifies in one pass.

Per row, with `RMS(x; w) = x * rsqrt(mean(x^2) + norm_eps) * w`:

```
h   = hidden[s * D : (s + 1) * D]         s = 1 (post_norm) or 0 (pre_norm)
x0  = mtp_linear @ cat[RMS(e; mtp_norm_e), RMS(h; mtp_norm_h)]
s0  = RMS(x0; shortcut_moe_pre_norm)
idx, w = route(gate @ s0, router_biases)
u   = RMS(x0; attention_norm)
q, k_new, v_new = wq @ u, wk @ u, wv @ u
K, V = ring_write(mtp_kv_k / mtp_kv_v, k_new / v_new, cache_slot)
x1  = x0 + wo @ (softmax(q . K^T * Dh^-0.5 + mask) . V)
f   = RMS(x1; ffn_norm)
r   = routed_expert_up_proj @ RMS(
          experts(routed_expert_down_proj @ s0, idx, w); routed_expert_norm)
y   = x1 + shared_experts.w2 @ clamped_relu_square(shared_experts.w1 @ f) + r
n   = RMS(y; mtp_norm)
draft_id  = argmax(output @ n)
projected = cat[p, p]                    p = n (normed) or y (raw)
```

This is the sublayer order of a sparse-attention + MoE block of the main model
(`modeling_nemochonk.py`) with a single residual stream and unit read,
retention and write gates: the checkpoint stores no residual gates for the MTP
layer. The attention is dense over a ring of the last `ring_size` positions,
which equals the checkpoint's sparse attention as long as the ring holds at
most `dsa.topk` keys (the indexer then selects every key), so the indexer
tensors are not used.

The drafter is stateless but for its key/value ring; the caller supplies the
slot each row is written to and the additive mask over the ring. See
`StatefulDrafterSim` for the bookkeeping the runtime does.

Shape symbols: `R` rows per call, `D` model dimension, `H = 2 * D` width of the
target's `mtp_hidden`, `V` vocabulary, `Hq`/`Hkv`/`Dh` attention query heads,
key/value heads and head dimension, `S` ring size.
"""

from collections.abc import Callable, Iterable, Mapping, Sequence
import copy
import dataclasses
import re
from typing import Any

from litert_torch.generative.export_hf.core import weights_loader as weights_loader_lib
from litert_torch.generative.export_hf.model_ext.nemochonk import config as config_lib
from litert_torch.generative.export_hf.model_ext.nemochonk import extension as extension_lib
from litert_torch.generative.export_hf.model_ext.nemochonk import modeling_nemochonk as modeling
from litert_torch.generative.export_hf.model_ext.nemochonk import patch
import numpy as np
import torch
from torch import nn

CONCAT_ORDER_EH = "eh"
CONCAT_ORDER_HE = "he"
CONCAT_ORDERS = (CONCAT_ORDER_EH, CONCAT_ORDER_HE)

H_TAP_POST_NORM = "post_norm"
H_TAP_PRE_NORM = "pre_norm"
H_TAPS = (H_TAP_POST_NORM, H_TAP_PRE_NORM)

RECUR_FEED_NORMED = "normed"
RECUR_FEED_RAW = "raw"
RECUR_FEEDS = (RECUR_FEED_NORMED, RECUR_FEED_RAW)

QSCALE_IGNORE = "ignore"
QSCALE_MULTIPLY = "multiply"
QSCALE_AUTO = "auto"
QSCALE_MODES = (QSCALE_IGNORE, QSCALE_MULTIPLY, QSCALE_AUTO)

QSCALE_VERDICT_DEQUANTIZED = "dequantized"
QSCALE_VERDICT_CODES = "codes"
QSCALE_VERDICT_INCONCLUSIVE = "inconclusive"

# State tensors of the drafter: the key and value rings.
MTP_KV_K = "mtp_kv_k"
MTP_KV_V = "mtp_kv_v"

# Additive mask value of a ring slot a row must not attend; finite in float16.
RING_MASKED_VALUE = -45824.0

MIN_PRIME_ROWS = 2
MAX_PRIME_ROWS = 8
DEFAULT_PRIME_ROWS = 4

# Rings longer than this exceed what the sparse-attention kernels this export
# targets accept as `topk`.
MAX_DEFAULT_RING_SIZE = 2048

# Checkpoint key layout of the MTP head.
MTP_LAYER_PREFIX = "mtp_layers"
MTP_LAYER = f"{MTP_LAYER_PREFIX}.0"
_MTP_SCOPE_PREFIXES = (f"{MTP_LAYER_PREFIX}.", "mtp_linear.", "mtp_norm")
LM_HEAD_KEY = "output.weight"

# Parameter name -> checkpoint key, for the parameters stored as they are.
_DIRECT_KEYS = {
    "model.norm_e_w": "mtp_norm_e.weight",
    "model.norm_h_w": "mtp_norm_h.weight",
    "model.final_norm_w": "mtp_norm.weight",
    "model.input_proj.weight": "mtp_linear.weight",
    "model.blocks.0.attn_norm_w": f"{MTP_LAYER}.attention_norm.weight",
    "model.blocks.0.ffn_norm_w": f"{MTP_LAYER}.ffn_norm.weight",
    "model.blocks.0.mixer.o_proj.weight": f"{MTP_LAYER}.attention.wo.weight",
    "model.blocks.0.moe.shortcut_norm_w": (
        f"{MTP_LAYER}.shortcut_moe_pre_norm.weight"
    ),
    "model.blocks.0.moe.router.weight": f"{MTP_LAYER}.gate.weight",
    "model.blocks.0.moe.router_bias": f"{MTP_LAYER}.router_biases",
    "model.blocks.0.moe.latent_down.weight": (
        f"{MTP_LAYER}.routed_expert_down_proj.weight"
    ),
    "model.blocks.0.moe.routed_norm_w": (
        f"{MTP_LAYER}.routed_expert_norm.weight"
    ),
    "model.blocks.0.moe.latent_up.weight": (
        f"{MTP_LAYER}.routed_expert_up_proj.weight"
    ),
    "model.blocks.0.moe.shared_up.weight": (
        f"{MTP_LAYER}.shared_experts.w1.weight"
    ),
    "model.blocks.0.moe.shared_down.weight": (
        f"{MTP_LAYER}.shared_experts.w2.weight"
    ),
    "lm_head.weight": LM_HEAD_KEY,
}
# The fused query/key/value projection, in concatenation order.
_QKV_PARAM = "model.blocks.0.mixer.qkv_proj.weight"
_QKV_KEYS = tuple(
    f"{MTP_LAYER}.attention.{name}.weight" for name in ("wq", "wk", "wv")
)
_EXPERT_PARAMS = {
    "model.blocks.0.moe.experts.up": "w1",
    "model.blocks.0.moe.experts.down": "w2",
}
# Tensors of the sparse-attention indexer. The drafter attends the whole ring,
# so it does not load them.
_INDEXER_KEYS = tuple(
    f"{MTP_LAYER}.attention.indexer.{name}"
    for name in (
        "q_input_norm.weight",
        "q_input_norm.bias",
        "wq_b.weight",
        "wk.weight",
        "k_norm.weight",
        "k_norm.bias",
        "weights_proj.weight",
    )
)
# Block scales of the checkpoint's own weight quantization, next to the weight
# they describe (`<module>.qscale_weight` for `<module>.weight`).
_QSCALE_SUFFIX = "qscale_weight"
_QSCALE_MODULES = (
    f"{MTP_LAYER}.attention.indexer.wq_b",
    f"{MTP_LAYER}.attention.wq",
    f"{MTP_LAYER}.attention.wk",
    f"{MTP_LAYER}.attention.wv",
    f"{MTP_LAYER}.attention.wo",
    f"{MTP_LAYER}.shared_experts.w1",
    f"{MTP_LAYER}.shared_experts.w2",
    "mtp_linear",
)
_EXPERT_SUFFIXES = (
    "w1.weight",
    "w1.weight_scale",
    "w2.weight",
    "w2.weight_scale",
)

# Names relative to `NemoChonkMtpDrafter`, whatever wrapper prefix the caller
# uses.
_PARAM_RE = re.compile(
    r"(model\.(?:norm_e_w|norm_h_w|final_norm_w|input_proj|blocks)(?:\..*)?"
    r"|lm_head\.weight)$"
)

# Largest magnitude of the FP8 E4M3 format and the binade below it: a block
# scaled to use the format's range has its largest magnitude in between.
_E4M3_MAX = 448.0
_E4M3_TOP_BINADE = 224.0
_E4M3_MANTISSA_STEPS = 16.0  # 1 implicit + 3 explicit mantissa bits.

TryLoad = Callable[[str], torch.Tensor | None]
RunFn = Callable[[str, dict[str, np.ndarray]], Mapping[str, Any]]


# ------------------------------------------------------------------------------
# Configuration.
# ------------------------------------------------------------------------------


def validate_mtp_params(mtp: Mapping[str, Any] | None) -> dict[str, Any]:
  """Checks that the `mtp` section of `params.json` is a supported MTP head.

  Args:
    mtp: The `mtp` section.

  Returns:
    The section as a dictionary.

  Raises:
    ValueError: If the checkpoint has no MTP head or a field is malformed.
    NotImplementedError: If a field selects a variant the drafter does not
      implement; the message names the field.
  """
  if not mtp:
    raise ValueError("The checkpoint has no MTP head (params.mtp is empty).")
  if not isinstance(mtp, Mapping):
    raise ValueError("params field 'mtp' must be an object.")
  mtp = dict(mtp)

  def unsupported(name: str, value: Any, expected: str) -> NotImplementedError:
    return NotImplementedError(
        f"params.mtp.{name}={value!r} is not supported (expected {expected})."
    )

  if mtp.get("n_layers") != 1:
    raise unsupported("n_layers", mtp.get("n_layers"), "1")
  depth = mtp.get("depth")
  if isinstance(depth, bool) or not isinstance(depth, int) or depth < 1:
    raise ValueError(
        f"params.mtp.depth must be a positive integer, got {depth!r}."
    )
  if mtp.get("norm_strategy") != "megatron":
    raise unsupported("norm_strategy", mtp.get("norm_strategy"), "'megatron'")
  for name in ("is_moe", "shortcut_moe"):
    value = mtp.get(name)
    if not (isinstance(value, bool) and value):
      raise unsupported(name, value, "True")
  if mtp.get("nope", "nope") != "nope":
    raise unsupported("nope", mtp.get("nope"), "'nope'")
  for name in ("dspark", "ragged_attention"):
    if mtp.get(name) is not None:
      raise unsupported(name, mtp.get(name), "None")
  if str(mtp.get("target_activation_layers", "-1")) != "-1":
    raise unsupported(
        "target_activation_layers", mtp.get("target_activation_layers"), "'-1'"
    )
  dsa = mtp.get("dsa")
  if not isinstance(dsa, Mapping):
    raise ValueError("params field 'mtp.dsa' must be an object.")
  if dsa.get("rope_head_dim"):
    raise unsupported("dsa.rope_head_dim", dsa.get("rope_head_dim"), "0")
  if dsa.get("ssmax_scaling"):
    raise unsupported("dsa.ssmax_scaling", dsa.get("ssmax_scaling"), "False")
  topk = dsa.get("topk")
  if isinstance(topk, bool) or not isinstance(topk, int) or topk < 1:
    raise ValueError(
        f"params.mtp.dsa.topk must be a positive integer, got {topk!r}."
    )
  return mtp


def mtp_depth(config: config_lib.NemoChonkConfig) -> int:
  """Number of tokens the MTP head was trained to draft per position."""
  return int(validate_mtp_params(config.mtp)["depth"])


def make_mtp_config(
    config: config_lib.NemoChonkConfig,
    *,
    expert_storage: str = config_lib.EXPERT_STORAGE_FP32,
    shared_expert_hidden_dim: int | None = None,
) -> config_lib.NemoChonkConfig:
  """Returns the config of the MTP layer: one sparse-attention + MoE block.

  The MTP layer has the main model's attention and MoE dimensions, its own
  sparse-attention section, and a single residual stream. The returned config
  describes it as a one-block model, so that the modules, the lowering points
  and the routed expert bank of the main model apply to it unchanged.

  Args:
    config: The config of the checkpoint.
    expert_storage: Storage of the routed experts in the drafter.
    shared_expert_hidden_dim: Hidden size of the MTP layer's shared expert, if
      it differs from the expert hidden size.

  Returns:
    The validated one-block config.
  """
  mtp = validate_mtp_params(config.mtp)
  dsa = dict(mtp["dsa"])
  # One layer: there is nothing to share index keys with.
  dsa["sharing"] = None
  return config_lib.NemoChonkConfig.from_params(
      dict(
          dim=config.dim,
          n_layers=2,
          head_dim=config.head_dim,
          hidden_dim=config.hidden_dim,
          n_heads=config.n_heads,
          n_kv_heads=config.n_kv_heads,
          norm_eps=config.norm_eps,
          vocab_size=config.vocab_size,
          dsa=dsa,
          moe=copy.deepcopy(config.moe),
          hybrid_layer_pattern="*E",
          ffn_type=config.ffn_type,
          squared_relu_tanh_clamp_scale=config.squared_relu_tanh_clamp_scale,
          residual={"wide_residual": {"num_residuals": 1}},
          expert_storage=expert_storage,
          shared_expert_hidden_dim=shared_expert_hidden_dim,
      )
  )


@dataclasses.dataclass(frozen=True)
class MtpOptions:
  """Variant of the drafter.

  The checkpoint does not say how the MTP head is wired to the target model.
  The defaults follow the convention its `norm_strategy` names; each choice is
  an option so that the others can be tried without exporting the target model
  again.

  Attributes:
    concat_order: `eh` feeds `cat[norm_e(e), norm_h(h)]` to `mtp_linear` (its
      first `D` input columns multiply the embedding); `he` swaps the halves.
    h_tap: Which half of the target's `mtp_hidden` the drafter reads:
      `post_norm` is the hidden state the LM head reads, `pre_norm` the readout
      of the residual streams before the final norm.
    recur_feed: What a recursive step gets as its hidden state: `normed` is the
      MTP layer's output after `mtp_norm`, `raw` the output before it.
    ring_size: Positions the key/value ring holds. `None` is the largest ring
      for which dense attention is exact (see `default_ring_size`).
    prime_rows: Rows of the `mtp_prime` signature.
    emit_logits: Whether the drafter also returns the logits of every row.
  """

  concat_order: str = CONCAT_ORDER_EH
  h_tap: str = H_TAP_POST_NORM
  recur_feed: str = RECUR_FEED_NORMED
  ring_size: int | None = None
  prime_rows: int = DEFAULT_PRIME_ROWS
  emit_logits: bool = False

  def resolve(self, mtp_config: config_lib.NemoChonkConfig) -> "MtpOptions":
    """Returns the options with `ring_size` set, after validating them.

    Args:
      mtp_config: The config from `make_mtp_config`.

    Returns:
      The validated options.

    Raises:
      ValueError: If an option has an unknown or out-of-range value.
    """
    for name, value, allowed in (
        ("concat_order", self.concat_order, CONCAT_ORDERS),
        ("h_tap", self.h_tap, H_TAPS),
        ("recur_feed", self.recur_feed, RECUR_FEEDS),
    ):
      if value not in allowed:
        raise ValueError(f"{name} must be one of {allowed}, got {value!r}.")
    prime_rows = self.prime_rows
    if (
        isinstance(prime_rows, bool)
        or not isinstance(prime_rows, int)
        or not MIN_PRIME_ROWS <= prime_rows <= MAX_PRIME_ROWS
    ):
      raise ValueError(
          f"prime_rows must be in [{MIN_PRIME_ROWS}, {MAX_PRIME_ROWS}], got"
          f" {prime_rows!r}."
      )
    topk = mtp_config.dsa_topk
    ring_size = self.ring_size
    if ring_size is None:
      ring_size = default_ring_size(mtp_config)
    if isinstance(ring_size, bool) or not isinstance(ring_size, int):
      raise ValueError(f"ring_size must be an integer, got {ring_size!r}.")
    if not 1 <= ring_size <= topk:
      # Past `topk` keys the checkpoint's attention is sparse; dense attention
      # over the ring would attend keys the indexer drops.
      raise ValueError(
          f"ring_size must be in [1, {topk}] (the MTP layer's dsa.topk), got"
          f" {ring_size}."
      )
    return dataclasses.replace(self, ring_size=ring_size)


def default_ring_size(mtp_config: config_lib.NemoChonkConfig) -> int:
  """The largest ring for which dense attention equals the sparse attention."""
  return min(mtp_config.dsa_topk, MAX_DEFAULT_RING_SIZE)


# ------------------------------------------------------------------------------
# Reference math.
# ------------------------------------------------------------------------------


def megatron_input(
    embeddings: torch.Tensor,
    hidden: torch.Tensor,
    norm_e_w: torch.Tensor,
    norm_h_w: torch.Tensor,
    proj_w: torch.Tensor,
    *,
    eps: float,
    concat_order: str = CONCAT_ORDER_EH,
) -> torch.Tensor:
  """`proj_w @ cat[RMS(e; norm_e_w), RMS(h; norm_h_w)]` (halves swapped: `he`).

  Args:
    embeddings: `[B, R, D]`, the embedding of the token after each position.
    hidden: `[B, R, D]`, the hidden state of each position.
    norm_e_w: `[D]` RMSNorm weight of the embedding.
    norm_h_w: `[D]` RMSNorm weight of the hidden state.
    proj_w: `[D, 2 * D]` input projection.
    eps: RMSNorm epsilon.
    concat_order: `eh` or `he`.

  Returns:
    `[B, R, D]`, the input of the MTP layer.
  """
  e = modeling.rms_norm(embeddings, norm_e_w, eps=eps)
  h = modeling.rms_norm(hidden, norm_h_w, eps=eps)
  pair = (e, h) if concat_order == CONCAT_ORDER_EH else (h, e)
  return torch.matmul(torch.cat(pair, dim=-1), proj_w.t())


def slot_onehot(cache_slot: torch.Tensor, ring_size: int) -> torch.Tensor:
  """One-hot of the ring slot each row writes.

  Args:
    cache_slot: int32 `[R]`; a negative slot writes nothing.
    ring_size: `S`.

  Returns:
    float32 `[1, 1, S, R]`: element `[s, r]` is 1 if row `r` writes slot `s`.
  """
  rows = cache_slot.shape[-1]
  slots = torch.arange(ring_size, dtype=torch.int32, device=cache_slot.device)
  onehot = slots.view(ring_size, 1) == cache_slot.to(torch.int32).view(1, rows)
  return onehot.to(torch.float32).view(1, 1, ring_size, rows)


def ring_write(
    cache: torch.Tensor, rows: torch.Tensor, onehot: torch.Tensor
) -> torch.Tensor:
  """Writes rows into their ring slots; a blend, not a scatter.

  Args:
    cache: `[1, Hkv, S, Dh]`.
    rows: `[1, Hkv, R, Dh]` new rows.
    onehot: `[1, 1, S, R]` from `slot_onehot`. Two rows must not write the same
      slot.

  Returns:
    The updated `[1, Hkv, S, Dh]` cache.
  """
  rows = rows.to(cache.dtype)
  onehot = onehot.to(cache.dtype)
  keep = 1.0 - onehot.sum(dim=-1, keepdim=True)  # [1, 1, S, 1]
  if rows.shape[2] == 1:
    written = onehot * rows  # [1, 1, S, 1] * [1, Hkv, 1, Dh]
  else:
    written = torch.matmul(onehot, rows)  # [1, 1, S, R] @ [1, Hkv, R, Dh]
  return cache * keep + written


def ring_attention(
    q: torch.Tensor,
    k_ring: torch.Tensor,
    v_ring: torch.Tensor,
    mask: torch.Tensor,
    *,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
) -> torch.Tensor:
  """Dense multi-query attention over the ring.

  Query head `h` uses key/value head `h // (Hq // Hkv)`. Nothing here exceeds
  rank 4.

  Args:
    q: `[1, R, Hq, Dh]`.
    k_ring: `[1, Hkv, S, Dh]`, already holding the keys of this call.
    v_ring: `[1, Hkv, S, Dh]`, already holding the values of this call.
    mask: `[1, 1, R, S]` additive mask.
    n_heads: `Hq`.
    n_kv_heads: `Hkv`.
    head_dim: `Dh`.

  Returns:
    `[1, R, Hq, Dh]`.
  """
  rows = q.shape[1]
  ring = k_ring.shape[2]
  group = n_heads // n_kv_heads
  queries = q.reshape(rows, n_kv_heads, group, head_dim)
  keys = k_ring.permute(0, 1, 3, 2)  # [1, Hkv, Dh, S]
  scores = torch.matmul(queries, keys) * head_dim**-0.5  # [R, Hkv, G, S]
  scores = scores + mask.to(scores.dtype).reshape(rows, 1, 1, ring)
  out = torch.matmul(torch.softmax(scores, dim=-1), v_ring)  # [R, Hkv, G, Dh]
  return out.reshape(1, rows, n_heads, head_dim)


def alias_padding_routes(
    top_indices: torch.Tensor, top_weights: torch.Tensor, valid: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
  """Gives padding rows the experts of row 0 with zero weights.

  A padding row holds stale data, which would route to arbitrary experts and
  make the runtime fetch their weights for nothing. Its result is not used, so
  it can take the experts row 0 already needs. Valid rows are unchanged.

  Args:
    top_indices: int32 `[B, R, k]` expert ids.
    top_weights: `[B, R, k]` mixing weights.
    valid: bool `[B, R]`; row 0 must be valid.

  Returns:
    The `(top_indices, top_weights)` to use.
  """
  valid = valid.unsqueeze(-1)
  top_indices = torch.where(valid, top_indices, top_indices[:, :1, :])
  top_weights = torch.where(valid, top_weights, torch.zeros_like(top_weights))
  return top_indices, top_weights


def ring_attention_mask(
    slot_pos: Sequence[int],
    query_pos: Sequence[int],
    num_valid_rows: int,
    fallback_slot: int,
    masked_value: float = RING_MASKED_VALUE,
) -> np.ndarray:
  """The additive mask the runtime feeds one drafter call.

  `slot_pos[s]` is the position ring slot `s` holds after the call's writes,
  or -1 if it is empty. Valid row `r` attends slot `s` iff the slot holds a
  position in `(query_pos[r] - S, query_pos[r]]`. A padding row attends only
  `fallback_slot`, so that no row is fully masked.

  Args:
    slot_pos: `[S]` positions held by the ring.
    query_pos: `[R]` position of each row.
    num_valid_rows: The first `num_valid_rows` rows are valid.
    fallback_slot: Slot the padding rows attend, if it is a slot of the ring.
    masked_value: Value of a masked element.

  Returns:
    float32 `[R, S]`: 0 where a row attends a slot, else `masked_value`.

  Raises:
    ValueError: If an argument is empty or out of range.
  """
  ring, rows = len(slot_pos), len(query_pos)
  if not ring or not rows:
    raise ValueError("slot_pos and query_pos must not be empty.")
  if not 0 <= num_valid_rows <= rows:
    raise ValueError(f"num_valid_rows {num_valid_rows} is outside [0, {rows}].")
  mask = np.full((rows, ring), masked_value, dtype=np.float32)
  for r in range(rows):
    if r >= num_valid_rows:
      if 0 <= fallback_slot < ring:
        mask[r, fallback_slot] = 0.0
      continue
    q = int(query_pos[r])
    for s, p in enumerate(slot_pos):
      if 0 <= p <= q and p > q - ring:
        mask[r, s] = 0.0
  return mask


# ------------------------------------------------------------------------------
# Modules.
# ------------------------------------------------------------------------------


def _linear(in_features: int, out_features: int) -> nn.Linear:
  return nn.Linear(in_features, out_features, bias=False)


def _norm_weight(dim: int) -> nn.Parameter:
  return nn.Parameter(torch.ones((dim,), dtype=torch.float32))


class NemoChonkMtpMixer(nn.Module):
  """Multi-query attention of the MTP layer over the key/value ring."""

  def __init__(self, config: config_lib.NemoChonkConfig):
    super().__init__()
    self.n_heads = config.n_heads
    self.n_kv_heads = config.n_kv_heads
    self.head_dim = config.head_dim
    self.qkv_proj = _linear(
        config.dim, (self.n_heads + 2 * self.n_kv_heads) * self.head_dim
    )
    self.o_proj = _linear(self.n_heads * self.head_dim, config.dim)

  def _to_ring(self, states: torch.Tensor) -> torch.Tensor:
    """`[1, R, Hkv * Dh]` -> `[1, Hkv, R, Dh]`."""
    rows = states.shape[1]
    if self.n_kv_heads == 1:
      return states.reshape(1, 1, rows, self.head_dim)
    return states.reshape(1, rows, self.n_kv_heads, self.head_dim).permute(
        0, 2, 1, 3
    )

  def forward(
      self,
      x: torch.Tensor,
      k_ring: torch.Tensor,
      v_ring: torch.Tensor,
      onehot: torch.Tensor,
      mask: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Writes the rows' keys and values, then attends the ring.

    Args:
      x: `[1, R, D]`, the normalized block input.
      k_ring: `[1, Hkv, S, Dh]`.
      v_ring: `[1, Hkv, S, Dh]`.
      onehot: `[1, 1, S, R]` from `slot_onehot`.
      mask: `[1, 1, R, S]` additive mask over the ring after the writes.

    Returns:
      `(out [1, R, D], k_ring, v_ring)` with the updated rings.
    """
    rows = x.shape[1]
    qkv = self.qkv_proj(x)
    q_end = self.n_heads * self.head_dim
    k_end = q_end + self.n_kv_heads * self.head_dim
    q = qkv[:, :, :q_end].reshape(1, rows, self.n_heads, self.head_dim)
    k_ring = ring_write(k_ring, self._to_ring(qkv[:, :, q_end:k_end]), onehot)
    v_ring = ring_write(v_ring, self._to_ring(qkv[:, :, k_end:]), onehot)
    out = ring_attention(
        q,
        k_ring,
        v_ring,
        mask,
        n_heads=self.n_heads,
        n_kv_heads=self.n_kv_heads,
        head_dim=self.head_dim,
    )
    out = self.o_proj(out.reshape(1, rows, self.n_heads * self.head_dim))
    return out, k_ring, v_ring


class NemoChonkMtpBlock(nn.Module):
  """The MTP layer: a single-stream sparse-attention + MoE block."""

  # Read by `patch.dense_quant_plan`, which treats this as a block of the main
  # model.
  is_gdp = False

  def __init__(self, config: config_lib.NemoChonkConfig):
    super().__init__()
    self.norm_eps = float(config.norm_eps)
    self.attn_norm_w = _norm_weight(config.dim)
    self.ffn_norm_w = _norm_weight(config.dim)
    self.mixer = NemoChonkMtpMixer(config)
    self.moe = modeling.NemoChonkMoE(config)
    # With one stream the shortcut is the block input itself: there is no
    # read gate.
    del self.moe.shortcut_read_w

  def forward(
      self,
      ops: modeling.NemoChonkOps,
      x: torch.Tensor,
      k_ring: torch.Tensor,
      v_ring: torch.Tensor,
      onehot: torch.Tensor,
      mask: torch.Tensor,
      valid: torch.Tensor | None = None,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Runs the layer on `R` rows.

    Args:
      ops: Lowering points.
      x: `[1, R, D]` block input.
      k_ring: `[1, Hkv, S, Dh]`.
      v_ring: `[1, Hkv, S, Dh]`.
      onehot: `[1, 1, S, R]` from `slot_onehot`.
      mask: `[1, 1, R, S]` additive mask over the ring after the writes.
      valid: Optional bool `[1, R]`; padding rows then take the experts of row 0
        with zero weights.

    Returns:
      `(y [1, R, D], k_ring, v_ring)`.
    """
    eps = self.norm_eps
    moe = self.moe
    # The router runs before the mixer and reads only the block input.
    shortcut = ops.rms_norm(x, moe.shortcut_norm_w, eps=eps)
    top_indices, top_weights = ops.route(
        moe.router(shortcut),
        moe.router_bias,
        top_k=moe.top_k,
        routed_scale=moe.routed_scale,
        renorm_eps=moe.renorm_eps,
    )
    if valid is not None:
      top_indices, top_weights = alias_padding_routes(
          top_indices, top_weights, valid
      )
    mixed, k_ring, v_ring = self.mixer(
        ops.rms_norm(x, self.attn_norm_w, eps=eps),
        k_ring,
        v_ring,
        onehot,
        mask,
    )
    x = x + mixed
    update = moe(
        ops,
        shortcut,
        top_indices,
        top_weights,
        ops.rms_norm(x, self.ffn_norm_w, eps=eps),
    )
    return x + update, k_ring, v_ring


class NemoChonkMtpModel(nn.Module):
  """Input norms and projection, the MTP layer and the final norm."""

  def __init__(self, config: config_lib.NemoChonkConfig):
    super().__init__()
    self.norm_e_w = _norm_weight(config.dim)
    self.norm_h_w = _norm_weight(config.dim)
    self.input_proj = _linear(2 * config.dim, config.dim)
    self.blocks = nn.ModuleList([NemoChonkMtpBlock(config)])
    self.final_norm_w = _norm_weight(config.dim)


class NemoChonkMtpDrafter(nn.Module):
  """The MTP drafter over its key/value ring."""

  def __init__(
      self,
      config: config_lib.NemoChonkConfig,
      options: MtpOptions | None = None,
  ):
    """Builds the drafter.

    Args:
      config: The one-block config from `make_mtp_config`.
      options: The drafter variant; the defaults if `None`.
    """
    super().__init__()
    self.config = config
    self.options = (options or MtpOptions()).resolve(config)
    self.model = NemoChonkMtpModel(config)
    self.lm_head = _linear(config.dim, config.vocab_size)
    self.ops = modeling.NemoChonkOps()

  @property
  def hidden_dim(self) -> int:
    """`H`, the width of the `hidden` input and of `projected`."""
    return 2 * self.config.dim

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
    """Drafts the token after next for `R` rows.

    Row `r` holds position `input_pos[r]`: its `hidden` is the target's
    `mtp_hidden` of that position (or the `projected` row of the call that
    drafted the token at `input_pos[r] + 1`), and its `embeddings` is the
    embedding of the token at `input_pos[r] + 1`. The valid rows form a prefix;
    a padding row has `cache_slot < 0`.

    Args:
      embeddings: `[1, R, D]`.
      hidden: `[1, R, H]`.
      input_pos: int32 `[R]`. Unused: the model has no positional encoding.
      cache_slot: int32 `[R]`, the ring slot each row writes.
      mask: `[1, 1, R, S]` additive mask over the ring after the writes.
      mtp_kv_k: `[1, Hkv, S, Dh]` key ring.
      mtp_kv_v: `[1, Hkv, S, Dh]` value ring.

    Returns:
      `draft_ids` int32 `[1, R]`, `projected` `[1, R, H]` and the updated
      `mtp_kv_k` and `mtp_kv_v`; with `emit_logits` also `logits` `[1, R, V]`.
      Unless `emit_logits`, the LM head runs on the last valid row only and
      every element of `draft_ids` is its token.
    """
    del input_pos
    cfg, options, ops, model = self.config, self.options, self.ops, self.model
    dim = cfg.dim
    eps = float(cfg.norm_eps)
    rows = embeddings.shape[1]
    ring = mtp_kv_k.shape[2]
    device = embeddings.device

    tap = dim if options.h_tap == H_TAP_POST_NORM else 0
    e = ops.rms_norm(embeddings.to(torch.float32), model.norm_e_w, eps=eps)
    h = ops.rms_norm(
        hidden.to(torch.float32)[:, :, tap : tap + dim],
        model.norm_h_w,
        eps=eps,
    )
    pair = (e, h) if options.concat_order == CONCAT_ORDER_EH else (h, e)
    x = model.input_proj(torch.cat(pair, dim=-1))

    slots = cache_slot.to(torch.int32).reshape(1, rows)
    valid = (slots >= 0) if rows > 1 else None
    y, k_ring, v_ring = model.blocks[0](
        ops,
        x,
        mtp_kv_k,
        mtp_kv_v,
        slot_onehot(slots, ring),
        mask,
        valid,
    )
    normed = ops.rms_norm(y, model.final_norm_w, eps=eps)

    outputs = {}
    if options.emit_logits:
      logits = self.lm_head(normed).to(torch.float32)
      outputs["logits"] = logits
      draft_ids = torch.argmax(logits, dim=-1).to(torch.int32)
    elif valid is None:
      logits = self.lm_head(normed).to(torch.float32)
      draft_ids = torch.argmax(logits, dim=-1).to(torch.int32)
    else:
      # The caller reads the draft of the last valid row only.
      last = valid.to(torch.int32).sum() - 1
      row_ids = torch.arange(rows, dtype=torch.int32, device=device)
      select = (row_ids == last).to(normed.dtype).view(1, rows, 1)
      last_row = (normed * select).sum(dim=1, keepdim=True)  # [1, 1, D]
      logits = self.lm_head(last_row).to(torch.float32)
      draft_id = torch.argmax(logits, dim=-1).to(torch.int32)  # [1, 1]
      draft_ids = torch.cat([draft_id] * rows, dim=1)
    feed = normed if options.recur_feed == RECUR_FEED_NORMED else y
    outputs["draft_ids"] = draft_ids
    outputs["projected"] = torch.cat([feed, feed], dim=-1).to(torch.float32)
    outputs[MTP_KV_K] = k_ring
    outputs[MTP_KV_V] = v_ring
    return outputs


def kv_ring_shape(
    config: config_lib.NemoChonkConfig, ring_size: int
) -> tuple[int, int, int, int]:
  """Shape `[1, Hkv, S, Dh]` of the key and of the value ring."""
  return (1, config.n_kv_heads, int(ring_size), config.head_dim)


# ------------------------------------------------------------------------------
# Checkpoint tensors.
# ------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class MtpKeyInventory:
  """The checkpoint tensors of the MTP head, by use.

  Attributes:
    dense: Float tensors the drafter loads.
    experts: The packed tensors of the routed experts (four per expert).
    ignored: Tensors the drafter does not use: the sparse-attention indexer and
      the block scales of the checkpoint's own weight quantization.
  """

  dense: tuple[str, ...]
  experts: tuple[str, ...]
  ignored: tuple[str, ...]


def mtp_key_inventory(num_experts: int) -> MtpKeyInventory:
  """Returns every checkpoint key of an MTP head with `num_experts` experts."""
  dense = [key for key in _DIRECT_KEYS.values() if key != LM_HEAD_KEY]
  dense.extend(_QKV_KEYS)
  experts = []
  for expert in range(int(num_experts)):
    for suffix in _EXPERT_SUFFIXES:
      experts.append(f"{MTP_LAYER}.experts.{expert}.{suffix}")
  ignored = list(_INDEXER_KEYS)
  ignored.extend(f"{module}.{_QSCALE_SUFFIX}" for module in _QSCALE_MODULES)
  return MtpKeyInventory(
      dense=tuple(sorted(dense)),
      experts=tuple(experts),
      ignored=tuple(sorted(ignored)),
  )


def is_mtp_key(key: str) -> bool:
  """Whether a checkpoint key belongs to the MTP head."""
  return key.startswith(_MTP_SCOPE_PREFIXES)


def check_mtp_keys(keys: Iterable[str], num_experts: int) -> MtpKeyInventory:
  """Checks the MTP tensors of a checkpoint against the inventory.

  Only keys of the MTP head (`is_mtp_key`) are looked at. Every one of them
  must be a known tensor, and every tensor the drafter loads must be there; the
  ignored tensors may be absent.

  Args:
    keys: The keys of the checkpoint.
    num_experts: Experts of the MTP layer.

  Returns:
    The inventory.

  Raises:
    ValueError: If an MTP tensor is unknown or a needed one is missing.
  """
  inventory = mtp_key_inventory(num_experts)
  present = {key for key in keys if is_mtp_key(key)}
  needed = set(inventory.dense) | set(inventory.experts)
  unknown = sorted(present - needed - set(inventory.ignored))
  missing = sorted(needed - present)
  problems = []
  if unknown:
    problems.append(f"unknown MTP tensors: {_abbreviate(unknown)}")
  if missing:
    problems.append(f"missing MTP tensors: {_abbreviate(missing)}")
  if problems:
    raise ValueError(
        "The checkpoint's MTP head does not fit the drafter: "
        + "; ".join(problems)
        + "."
    )
  return inventory


def _abbreviate(names: Sequence[str], limit: int = 8) -> str:
  shown = ", ".join(names[:limit])
  if len(names) > limit:
    shown += f", ... ({len(names)} in total)"
  return shown


def is_e4m3_value(values: torch.Tensor) -> torch.Tensor:
  """Elementwise: whether a float is a value of the FP8 E4M3 format.

  E4M3 has a sign, 4 exponent and 3 mantissa bits: zero, the subnormals
  `m * 2^-9` and the normals `(1 + m / 8) * 2^e` for `e` in `[-6, 8]`, up to
  448 in magnitude.

  Args:
    values: Any shape.

  Returns:
    A bool tensor of the same shape.
  """
  magnitude = values.to(torch.float64).abs()
  mantissa, exponent = torch.frexp(magnitude)  # magnitude = mantissa * 2^exp.
  # A normal value has at most 4 significant bits.
  scaled = mantissa * _E4M3_MANTISSA_STEPS
  normal = (scaled == torch.round(scaled)) & (exponent >= -5)
  steps = magnitude * 2.0**9
  subnormal = (steps == torch.round(steps)) & (steps < 8)
  return (magnitude <= _E4M3_MAX) & (normal | subnormal | (magnitude == 0))


def _qscale_block(weight: torch.Tensor, qscale: torch.Tensor) -> int:
  """Returns the input columns per scale of the block scales of a weight.

  Args:
    weight: `[out, in]` float weight.
    qscale: `[out, in / block]` block scales.

  Returns:
    The block size.

  Raises:
    ValueError: If the shapes do not describe block scales of `weight`.
  """
  if (
      weight.dim() != 2
      or qscale.dim() != 2
      or qscale.shape[0] != weight.shape[0]
      or qscale.shape[1] == 0
      or weight.shape[1] % qscale.shape[1] != 0
  ):
    raise ValueError(
        f"Scales of shape {tuple(qscale.shape)} are not block scales of a"
        f" weight of shape {tuple(weight.shape)}."
    )
  return weight.shape[1] // qscale.shape[1]


def probe_qscale(weight: torch.Tensor, qscale: torch.Tensor) -> dict[str, Any]:
  """Tells whether a weight with block scales is stored dequantized.

  The checkpoint quantizes some weights to FP8 E4M3 with one power-of-two
  scale per row and block of input columns, and stores the scales next to the
  weight. The weight tensor either holds the dequantized values (`code *
  scale`), which are used as they are, or the codes, which must be multiplied
  by the scales. A block that uses the range of the format has its largest
  code magnitude in the top binade, `(224, 448]`: the probe counts the blocks
  for which that holds for `weight / scale` and for `weight`.

  Args:
    weight: `[out, in]` float weight.
    qscale: `[out, in / block]` block scales.

  Returns:
    `verdict` (`dequantized`, `codes` or `inconclusive`), the `block` size, the
    number of non-zero `blocks`, and the fractions `dequantized_blocks` and
    `codes_blocks` of them that look like each layout.

  Raises:
    ValueError: If the shapes do not describe block scales of `weight`.
  """
  block = _qscale_block(weight, qscale)
  values = weight.to(torch.float64).reshape(
      weight.shape[0], qscale.shape[1], block
  )
  scales = qscale.to(torch.float64).unsqueeze(-1)
  safe = torch.where(scales != 0, scales, torch.ones_like(scales))

  def top_binade(candidate: torch.Tensor) -> torch.Tensor:
    peak = candidate.abs().amax(dim=-1)
    on_grid = is_e4m3_value(candidate).all(dim=-1)
    return on_grid & (peak > _E4M3_TOP_BINADE) & (peak <= _E4M3_MAX)

  nonzero = values.abs().amax(dim=-1) > 0
  total = int(nonzero.sum())
  as_dequantized = int((top_binade(values / safe) & nonzero).sum())
  as_codes = int((top_binade(values) & nonzero).sum())
  if total == 0 or as_dequantized == as_codes:
    verdict = QSCALE_VERDICT_INCONCLUSIVE
    # With unit scales the two layouts are the same tensor.
    if total and bool((scales == 1).all()):
      verdict = QSCALE_VERDICT_DEQUANTIZED
  elif as_dequantized > as_codes:
    verdict = QSCALE_VERDICT_DEQUANTIZED
  else:
    verdict = QSCALE_VERDICT_CODES
  return {
      "verdict": verdict,
      "block": block,
      "blocks": total,
      "dequantized_blocks": as_dequantized / total if total else 0.0,
      "codes_blocks": as_codes / total if total else 0.0,
  }


def apply_qscale(weight: torch.Tensor, qscale: torch.Tensor) -> torch.Tensor:
  """`weight * scale`, each scale repeated over its block of input columns.

  Args:
    weight: `[out, in]` float weight.
    qscale: `[out, in / block]` block scales.

  Returns:
    The `[out, in]` product.

  Raises:
    ValueError: If the shapes do not describe block scales of `weight`.
  """
  block = _qscale_block(weight, qscale)
  return weight * torch.repeat_interleave(qscale.to(weight.dtype), block, dim=1)


def mtp_tensor_resolver(
    config: config_lib.NemoChonkConfig, qscale_mode: str = QSCALE_IGNORE
) -> Callable[[str, TryLoad], torch.Tensor | None]:
  """Returns the checkpoint resolver of the drafter's parameters.

  Args:
    config: The one-block config from `make_mtp_config`.
    qscale_mode: `ignore` loads every weight as stored, like the main model.
      `multiply` multiplies the weights that have block scales by them. `auto`
      probes each such weight and fails if it holds codes.

  Returns:
    `(parameter name, try_load) -> float32 tensor`, or `None` for a name that
    is not a parameter of `NemoChonkMtpDrafter` (with any wrapper prefix).

  Raises:
    ValueError: If `qscale_mode` is unknown.
  """
  if qscale_mode not in QSCALE_MODES:
    raise ValueError(
        f"qscale_mode must be one of {QSCALE_MODES}, got {qscale_mode!r}."
    )

  def resolve(name: str, try_load: TryLoad) -> torch.Tensor | None:
    match = _PARAM_RE.search(name)
    if match is None:
      return None
    name = match.group(1)

    def weight(key: str) -> torch.Tensor:
      tensor = try_load(key)
      if tensor is None:
        raise ValueError(
            f"Checkpoint tensor '{key}' (needed by '{name}') is missing."
        )
      tensor = tensor.to(torch.float32)
      if qscale_mode == QSCALE_IGNORE or key == LM_HEAD_KEY:
        return tensor
      module, _, attr = key.rpartition(".")
      if attr != "weight" or module not in _QSCALE_MODULES:
        return tensor
      qscale = try_load(f"{module}.{_QSCALE_SUFFIX}")
      if qscale is None:
        return tensor
      if qscale_mode == QSCALE_MULTIPLY:
        return apply_qscale(tensor, qscale)
      verdict = probe_qscale(tensor, qscale)["verdict"]
      if verdict == QSCALE_VERDICT_CODES:
        raise ValueError(
            f"Checkpoint tensor '{key}' holds quantization codes, not"
            " dequantized weights: it needs qscale_mode='multiply'. The main"
            " model loads its weights the same way and is affected too."
        )
      return tensor

    if name in _DIRECT_KEYS:
      return weight(_DIRECT_KEYS[name])
    if name == _QKV_PARAM:
      return torch.cat([weight(key) for key in _QKV_KEYS])
    if name in _EXPERT_PARAMS:
      return torch.stack([
          patch.load_expert_matrix(
              try_load,
              f"{MTP_LAYER}.experts.{expert}.{_EXPERT_PARAMS[name]}",
          )
          for expert in range(config.moe_num_experts)
      ])
    return None

  return resolve


def qscale_probe_keys() -> tuple[str, str]:
  """The `(weight, block scales)` keys a cheap probe of the layout reads."""
  return "mtp_linear.weight", f"mtp_linear.{_QSCALE_SUFFIX}"


def load_mtp_config(
    checkpoint_dir: str,
    *,
    weights_dir: str | None = None,
    expert_storage: str = config_lib.EXPERT_STORAGE_FP32,
    config: config_lib.NemoChonkConfig | None = None,
) -> config_lib.NemoChonkConfig:
  """Loads the one-block config of a checkpoint's MTP layer.

  Only the shard headers are read. The MTP tensors must match the inventory
  (`check_mtp_keys`).

  Args:
    checkpoint_dir: Directory with `config.json` or `params.json`.
    weights_dir: Directory with the safetensors shards, if not `checkpoint_dir`.
    expert_storage: Storage of the routed experts in the drafter.
    config: The config of the checkpoint, if already loaded.

  Returns:
    The validated config from `make_mtp_config`.
  """
  if config is None:
    config = extension_lib.load_nemochonk_config(
        checkpoint_dir, weights_dir=weights_dir
    )
  validate_mtp_params(config.mtp)
  index = extension_lib.read_safetensors_index(weights_dir or checkpoint_dir)
  check_mtp_keys(index, config.moe_num_experts)
  shared_up = index[_DIRECT_KEYS["model.blocks.0.moe.shared_up.weight"]]
  return make_mtp_config(
      config,
      expert_storage=expert_storage,
      shared_expert_hidden_dim=shared_up.shape[0],
  )


def load_mtp_drafter(
    checkpoint_dir: str,
    config: config_lib.NemoChonkConfig,
    options: MtpOptions | None = None,
    *,
    weights_dir: str | None = None,
    qscale_mode: str = QSCALE_IGNORE,
) -> NemoChonkMtpDrafter:
  """Builds the eager float32 drafter and loads its parameters.

  Routed experts are decoded to float, so this is meant for tiny checkpoints.

  Args:
    checkpoint_dir: Directory with the checkpoint.
    config: The one-block config from `make_mtp_config`; its expert storage is
      replaced by `fp32`.
    options: The drafter variant.
    weights_dir: Directory with the safetensors shards, if not `checkpoint_dir`.
    qscale_mode: See `mtp_tensor_resolver`.

  Returns:
    The drafter in eval mode with every parameter loaded.
  """
  config = copy.deepcopy(config)
  config.expert_storage = config_lib.EXPERT_STORAGE_FP32
  config.validate()
  drafter = NemoChonkMtpDrafter(config, options).eval()
  with weights_loader_lib.HFCheckpointWeightsLoader(
      checkpoint_dir,
      tensor_resolver=mtp_tensor_resolver(config, qscale_mode),
      weights_dir=weights_dir,
  ) as loader:
    with torch.no_grad():
      for name, param in drafter.named_parameters():
        value = loader(name)
        if tuple(value.shape) != tuple(param.shape):
          raise ValueError(
              f"Checkpoint value of '{name}' has shape {tuple(value.shape)},"
              f" expected {tuple(param.shape)}."
          )
        param.copy_(value.to(param.dtype))
  return drafter


# ------------------------------------------------------------------------------
# The runtime's bookkeeping.
# ------------------------------------------------------------------------------


class StatefulDrafterSim:
  """Drives a drafter the way the runtime's stateful MTP drafter does.

  The runtime keeps, per ring slot, the position it holds. A call writes
  position `p` to slot `p % S`, pads unused rows (`cache_slot = -1`, the last
  valid position, stale `hidden` and `embeddings`) and attends them to the
  first row's slot. Runs of more than one row go through `mtp_prime` in chunks
  of at most `min(prime_rows, S)` rows; single rows through `mtp_step`.
  """

  STEP = "mtp_step"
  PRIME = "mtp_prime"

  def __init__(
      self,
      run_fn: RunFn,
      *,
      dim: int,
      ring_shape: Sequence[int],
      prime_rows: int | None = DEFAULT_PRIME_ROWS,
      padding_fill: float = 0.0,
  ):
    """Initializes the simulator with an empty ring.

    Args:
      run_fn: `(signature key, inputs) -> outputs`, running one signature of the
        drafter on numpy inputs.
      dim: `D`.
      ring_shape: `[1, Hkv, S, Dh]`.
      prime_rows: Rows of `mtp_prime`, or `None` if the drafter has only
        `mtp_step`.
      padding_fill: Value of `hidden` and `embeddings` in padding rows, which
        the runtime leaves stale.
    """
    self._run_fn = run_fn
    self.dim = int(dim)
    self.ring_shape = tuple(int(d) for d in ring_shape)
    self.ring_size = self.ring_shape[2]
    self.prime_rows = prime_rows
    self.padding_fill = float(padding_fill)
    self.slot_pos = [-1] * self.ring_size
    self.kv = {
        name: np.zeros(self.ring_shape, dtype=np.float32)
        for name in (MTP_KV_K, MTP_KV_V)
    }
    self.calls: list[tuple[str, int]] = []

  def reset(self) -> None:
    """Forgets the positions the ring holds; its contents stay."""
    self.slot_pos = [-1] * self.ring_size

  def run(
      self,
      positions: Sequence[int],
      embeddings: np.ndarray,
      hidden: np.ndarray,
      *,
      use_prime: bool | None = None,
  ) -> tuple[int, dict[str, np.ndarray]]:
    """Runs one drafter call on `len(positions)` valid rows.

    Args:
      positions: Positions of the valid rows.
      embeddings: `[n, D]` embeddings of the tokens after those positions.
      hidden: `[n, H]` hidden rows of those positions.
      use_prime: Whether to run `mtp_prime`; by default if there is more than
        one row.

    Returns:
      `(draft token of the last valid row, outputs)`.
    """
    n = len(positions)
    if use_prime is None:
      use_prime = n > 1
    rows = self.prime_rows if use_prime else 1
    if rows is None or not 1 <= n <= rows:
      raise ValueError(f"{n} rows do not fit a call of {rows} rows.")
    embeddings = np.asarray(embeddings, dtype=np.float32).reshape(n, self.dim)
    hidden = np.asarray(hidden, dtype=np.float32).reshape(n, -1)
    feed_e = np.full((1, rows, self.dim), self.padding_fill, dtype=np.float32)
    feed_h = np.full(
        (1, rows, hidden.shape[1]), self.padding_fill, dtype=np.float32
    )
    feed_e[0, :n] = embeddings
    feed_h[0, :n] = hidden
    input_pos = np.full((rows,), positions[-1], dtype=np.int32)
    cache_slot = np.full((rows,), -1, dtype=np.int32)
    query_pos = [int(positions[-1])] * rows
    for r, position in enumerate(positions):
      if position < 0:
        raise ValueError(f"Positions must not be negative, got {position}.")
      slot = int(position) % self.ring_size
      input_pos[r] = position
      query_pos[r] = int(position)
      cache_slot[r] = slot
      self.slot_pos[slot] = int(position)
    mask = ring_attention_mask(
        self.slot_pos, query_pos, n, fallback_slot=int(cache_slot[0])
    )
    key = self.PRIME if use_prime else self.STEP
    outputs = self._run_fn(
        key,
        {
            "embeddings": feed_e,
            "hidden": feed_h,
            "input_pos": input_pos,
            "cache_slot": cache_slot,
            "mask": mask.reshape(1, 1, rows, self.ring_size),
            **self.kv,
        },
    )
    outputs = {name: np.asarray(value) for name, value in outputs.items()}
    for name in self.kv:
      self.kv[name] = np.array(outputs[name], dtype=np.float32)
    self.calls.append((key, n))
    return int(outputs["draft_ids"].reshape(-1)[n - 1]), outputs

  def run_chunks(
      self,
      positions: Sequence[int],
      embeddings: np.ndarray,
      hidden: np.ndarray,
  ) -> tuple[int, np.ndarray]:
    """Runs consecutive rows in chunks, as the runtime primes verified rows.

    Args:
      positions: Positions of the rows.
      embeddings: `[n, D]`.
      hidden: `[n, H]`.

    Returns:
      `(draft token of the last row, its projected row [H])`.
    """
    total = len(positions)
    embeddings = np.asarray(embeddings, dtype=np.float32).reshape(total, -1)
    hidden = np.asarray(hidden, dtype=np.float32).reshape(total, -1)
    max_chunk = min(self.prime_rows, self.ring_size) if self.prime_rows else 1
    offset = 0
    draft, projected = -1, None
    while offset < total:
      chunk = min(total - offset, max_chunk)
      draft, outputs = self.run(
          positions[offset : offset + chunk],
          embeddings[offset : offset + chunk],
          hidden[offset : offset + chunk],
          use_prime=chunk > 1,
      )
      projected = outputs["projected"][0, chunk - 1]
      offset += chunk
    return draft, projected

  def draft(
      self,
      position: int,
      first_draft: int,
      projected: np.ndarray,
      num_drafts: int,
      embed: Callable[[int], np.ndarray],
  ) -> list[int]:
    """Drafts recursively after a priming call.

    Args:
      position: Position of the token the first draft follows: the priming
        call's last row was position `position - 1`.
      first_draft: The priming call's draft, the token at `position + 1`.
      projected: `[H]`, the priming call's projected row.
      num_drafts: Tokens to draft in total, the first one included.
      embed: `token id -> [D]` embedding.

    Returns:
      The drafted tokens, for positions `position + 1` onwards.
    """
    drafts = [int(first_draft)] if num_drafts > 0 else []
    for k in range(1, num_drafts):
      draft, outputs = self.run(
          [position - 1 + k], embed(drafts[-1]), projected, use_prime=False
      )
      drafts.append(draft)
      projected = outputs["projected"][0, 0]
    return drafts


def eager_run_fn(drafter: NemoChonkMtpDrafter) -> RunFn:
  """Returns the `StatefulDrafterSim` run function of an eager drafter."""

  def run(key: str, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    del key  # Both signatures run the same module.
    with torch.no_grad():
      outputs = drafter(
          **{name: torch.from_numpy(value) for name, value in inputs.items()}
      )
    return {name: value.numpy() for name, value in outputs.items()}

  return run
