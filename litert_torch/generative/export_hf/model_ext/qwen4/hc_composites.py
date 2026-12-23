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
"""StableHLO composites for Qwen4 hyper-connection (HC) residual mixers.

The HC `GatedResidual` keeps `hc_count` residual streams per token in a flat
`[B, S, hc_count * D]` tensor. Its elementwise / reduction parts lower to ~16
TFLite ops per mixer when decomposed; these composites fuse them into four
ops while the low-rank projections stay standard `FULLY_CONNECTED` ops (so the
quantization recipe applies to them unchanged):

  normed   = odml.hc_norm(h, w)                      # grouped RMSNorm * w
  di       = FC_down_inject(normed)                  # [B, S, lowrank + hc]
  s        = odml.hc_scaled_swish_slice(di)          # silu(di[:lowrank] / hc)
  up       = FC_up(s)                                # [B, S, hc * D]
  mixed    = odml.hc_mix_mean(up, normed)            # mean_c sigmoid(up) * n
  sub      = sublayer(mixed)                         # attention / GDN / MLP
  h_next   = odml.hc_inject_add(h, sub, di)          # h + sub * 2 sig(di/hc)

Each composite carries a PyTorch decomposition, which is what CPU backends
(XNNPACK) execute; ML Drift GPU delegates execute the fused composites directly.
"""

from litert_torch.backend import composite
import torch

HC_NORM = "odml.hc_norm"
HC_SCALED_SWISH_SLICE = "odml.hc_scaled_swish_slice"
HC_MIX_MEAN = "odml.hc_mix_mean"
HC_INJECT_ADD = "odml.hc_inject_add"


def apply_hc_norm(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    hc_count: int,
    eps: float,
) -> torch.Tensor:
  """Grouped RMSNorm over each of `hc_count` streams, times `weight`.

  Args:
    hidden: `[B, S, hc_count * D]` residual streams.
    weight: `[hc_count * D]` effective (already unit-offset) norm scale.
    hc_count: Number of residual streams.
    eps: RMSNorm epsilon.

  Returns:
    `[B, S, hc_count * D]` normalized streams in `hidden.dtype`.
  """
  b, s, c = hidden.shape
  d = c // hc_count
  builder = composite.StableHLOCompositeBuilder(
      name=HC_NORM, attr={"hc_count": int(hc_count), "epsilon": float(eps)}
  )
  w3 = weight.to(torch.float32).reshape(1, 1, c)
  hidden, w3 = builder.mark_inputs(hidden, w3)
  x = hidden.to(torch.float32).reshape(b, s, hc_count, d)
  inv = torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + eps)
  out = (x * inv).reshape(b, s, c) * w3
  out = out.to(hidden.dtype)
  return builder.mark_outputs(out)


def apply_hc_scaled_swish_slice(
    x: torch.Tensor, size: int, scale: float
) -> torch.Tensor:
  """Returns `silu(x[..., :size] * scale)`."""
  builder = composite.StableHLOCompositeBuilder(
      name=HC_SCALED_SWISH_SLICE,
      attr={"size": int(size), "scale": float(scale)},
  )
  x = builder.mark_inputs(x)
  y = x if size == x.shape[-1] else x[..., :size]
  y = y * scale
  out = y * torch.sigmoid(y)
  return builder.mark_outputs(out)


def apply_hc_mix_mean(
    up_logits: torch.Tensor, normed: torch.Tensor, hc_count: int
) -> torch.Tensor:
  """Returns `mean_c(sigmoid(up_logits) * normed)` over the `hc_count` streams.

  Args:
    up_logits: `[B, S, hc_count * D]` output of the up projection.
    normed: `[B, S, hc_count * D]` output of `apply_hc_norm`.
    hc_count: Number of residual streams.

  Returns:
    `[B, S, D]` mixed sub-layer input.
  """
  b, s, c = normed.shape
  d = c // hc_count
  builder = composite.StableHLOCompositeBuilder(
      name=HC_MIX_MEAN, attr={"hc_count": int(hc_count)}
  )
  up_logits, normed = builder.mark_inputs(up_logits, normed)
  mixed = torch.sigmoid(up_logits) * normed
  out = mixed.reshape(b, s, hc_count, d).mean(dim=2)
  return builder.mark_outputs(out)


def apply_hc_inject_add(
    hidden: torch.Tensor,
    sub_out: torch.Tensor,
    inject_src: torch.Tensor,
    hc_count: int,
    inject_offset: int,
    scale: float,
) -> torch.Tensor:
  """Returns `hidden + sub_out * 2 * sigmoid(inject_src[off:off+hc] * scale)`.

  Args:
    hidden: `[B, S, hc_count * D]` residual streams.
    sub_out: `[B, S, D]` sub-layer output, broadcast to every stream.
    inject_src: `[B, S, K]` tensor whose channels `[inject_offset,
      inject_offset + hc_count)` hold the per-stream inject logits.
    hc_count: Number of residual streams.
    inject_offset: First inject logit channel in `inject_src`.
    scale: Logit scale (`1 / hc_count`).

  Returns:
    `[B, S, hc_count * D]` updated residual streams.
  """
  b, s, c = hidden.shape
  d = c // hc_count
  builder = composite.StableHLOCompositeBuilder(
      name=HC_INJECT_ADD,
      attr={
          "hc_count": int(hc_count),
          "inject_offset": int(inject_offset),
          "scale": float(scale),
      },
  )
  hidden, sub_out, inject_src = builder.mark_inputs(
      hidden, sub_out, inject_src
  )
  logits = inject_src
  if inject_offset != 0 or inject_src.shape[-1] != hc_count:
    logits = inject_src[..., inject_offset : inject_offset + hc_count]
  gate = torch.sigmoid(logits * scale) * 2.0
  injected = sub_out.reshape(b, s, 1, d) * gate.reshape(b, s, hc_count, 1)
  out = hidden + injected.reshape(b, s, c).to(hidden.dtype)
  return builder.mark_outputs(out)
