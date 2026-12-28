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
"""Tests for the NemoChonk MTP drafter, on tiny synthetic checkpoints."""

import functools
import math
import os
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
from litert_torch.generative.export_hf.model_ext.nemochonk import config as config_lib
from litert_torch.generative.export_hf.model_ext.nemochonk import extension as extension_lib
from litert_torch.generative.export_hf.model_ext.nemochonk import modeling_nemochonk as modeling
from litert_torch.generative.export_hf.model_ext.nemochonk import mtp_modeling
from litert_torch.generative.export_hf.model_ext.nemochonk import nemochonk_test as base
import numpy as np
import torch

# ------------------------------------------------------------------------------
# Tiny synthetic checkpoint with an MTP head.
# ------------------------------------------------------------------------------

_MTP_SHARED_HIDDEN = 96
_MTP_TOPK = 16
_QUANT_BLOCK = 32

# Bound of float32 graphs and modules against each other.
_FP32_TOLERANCE = 1e-4
# Bound of two float32 implementations of the same math on the same inputs.
_SAME_MATH_TOLERANCE = 1e-5


def report_metric(
    test: absltest.TestCase, name: str, value: float, threshold: float
) -> None:
  """Logs a numeric result in a greppable form and asserts its bound."""
  value = float(value)
  passed = value < threshold
  print(
      f"MTP_METRIC name={name} value={value:.3e} threshold={threshold:.1e}"
      f" pass={int(passed)}",
      flush=True,
  )
  test.assertLess(value, threshold, name)


def max_abs_diff(a, b) -> float:
  a = np.asarray(a, dtype=np.float64)
  b = np.asarray(b, dtype=np.float64)
  assert a.shape == b.shape, (a.shape, b.shape)
  return float(np.max(np.abs(a - b))) if a.size else 0.0


def mtp_params() -> dict[str, Any]:
  """`base.tiny_params()` with a complete `mtp` section."""
  params = base.tiny_params()
  params["mtp"] = {
      "n_layers": 1,
      "depth": 3,
      "ragged_attention": None,
      "target_activation_layers": "-1",
      "norm_strategy": "megatron",
      "dspark": None,
      "is_moe": True,
      "nope": "nope",
      "shortcut_moe": True,
      "dsa": {
          "topk": _MTP_TOPK,
          "n_heads": 2,
          "head_dim": 16,
          "rope_head_dim": 0,
          "match_nope": True,
          "ssmax_scaling": False,
          "norm_eps": 1e-6,
          "sharing": None,
          "fp8_indexer": True,
          "fp8_kv_cache": False,
      },
  }
  return params


def e4m3_magnitudes() -> np.ndarray:
  """Every non-negative value of the FP8 E4M3 format, ascending."""
  values = [m * 2.0**-9 for m in range(8)]
  for exponent in range(-6, 9):
    for mantissa in range(8):
      if exponent == 8 and mantissa == 7:
        continue  # NaN.
      values.append((1 + mantissa / 8) * 2.0**exponent)
  return np.array(values)


def fp8_block_weight(rng, shape, exponent: int = -11):
  """A weight as the checkpoint stores block-quantized FP8 weights.

  Args:
    rng: The NumPy random generator that the codes, the signs and the scales are
      drawn from.
    shape: `(out, in)` of the weight. `in` must be a multiple of 32.
    exponent: The middle of the three binary exponents that the scales are drawn
      from.

  Returns:
    `(codes, scales)`: E4M3 codes `[out, in]` whose blocks of 32 input columns
    each use the top binade of the format, and one power-of-two scale per row
    and block, `[out, in / 32]`. The stored weight is `codes * scales`.
  """
  out_dim, in_dim = shape
  blocks = in_dim // _QUANT_BLOCK
  table = e4m3_magnitudes()
  codes = rng.choice(table, size=shape) * rng.choice([-1.0, 1.0], size=shape)
  peaks = rng.choice(table[table > 224.0], size=(out_dim, blocks))
  codes.reshape(out_dim, blocks, _QUANT_BLOCK)[:, :, 0] = peaks * rng.choice(
      [-1.0, 1.0], size=(out_dim, blocks)
  )
  scales = 2.0 ** rng.integers(
      exponent - 1, exponent + 2, size=(out_dim, blocks)
  ).astype(np.float64)
  return codes, scales


def to_bf16(array: np.ndarray) -> np.ndarray:
  """Truncates float32 values to the ones BF16 can hold."""
  bits = np.ascontiguousarray(array, dtype=np.float32).view(np.uint32)
  return ((bits >> np.uint32(16)) << np.uint32(16)).view(np.float32)


def mtp_checkpoint_tensors(
    params: dict[str, Any], seed: int = 0
) -> dict[str, np.ndarray]:
  """Random MTP tensors in the upstream layout, the unused ones included."""
  rng = np.random.default_rng(seed)
  dim = params["dim"]
  hq, hkv, dh = params["n_heads"], params["n_kv_heads"], params["head_dim"]
  moe = params["moe"]
  latent, hidden = moe["expert_latent_dim"], moe["expert_hidden_dim"]
  dsa = params["mtp"]["dsa"]
  hi, di = dsa["n_heads"], dsa["head_dim"]
  layer = "mtp_layers.0"
  attn = f"{layer}.attention"
  out = {}

  def dense(name, shape, scale=0.05, mean=0.0):
    out[name] = to_bf16(rng.standard_normal(shape) * scale + mean)

  def quantized(module, shape):
    codes, scales = fp8_block_weight(rng, shape)
    weight = codes * np.repeat(scales, _QUANT_BLOCK, axis=1)
    out[f"{module}.weight"] = weight.astype(np.float32)
    out[f"{module}.qscale_weight"] = scales.astype(np.float32)

  def packed(name, rows, cols):
    out[name] = rng.integers(0, 256, size=(rows, cols // 2), dtype=np.uint8)
    out[f"{name}_scale"] = rng.integers(
        120, 127, size=(rows, cols // 32), dtype=np.uint8
    )

  dense("mtp_norm_e.weight", (dim,), 0.1, 1.0)
  dense("mtp_norm_h.weight", (dim,), 0.1, 1.0)
  dense("mtp_norm.weight", (dim,), 0.1, 1.0)
  quantized("mtp_linear", (dim, 2 * dim))
  dense(f"{layer}.attention_norm.weight", (dim,), 0.1, 1.0)
  dense(f"{layer}.ffn_norm.weight", (dim,), 0.1, 1.0)
  dense(f"{layer}.shortcut_moe_pre_norm.weight", (dim,), 0.1, 1.0)
  quantized(f"{attn}.wq", (hq * dh, dim))
  quantized(f"{attn}.wk", (hkv * dh, dim))
  quantized(f"{attn}.wv", (hkv * dh, dim))
  quantized(f"{attn}.wo", (dim, hq * dh))
  dense(f"{attn}.indexer.q_input_norm.weight", (dim,), 0.1, 1.0)
  dense(f"{attn}.indexer.q_input_norm.bias", (dim,))
  quantized(f"{attn}.indexer.wq_b", (hi * di, dim))
  dense(f"{attn}.indexer.wk.weight", (di, dim))
  dense(f"{attn}.indexer.k_norm.weight", (di,), 0.1, 1.0)
  dense(f"{attn}.indexer.k_norm.bias", (di,))
  dense(f"{attn}.indexer.weights_proj.weight", (hi, dim))
  dense(f"{layer}.gate.weight", (moe["num_experts"], dim))
  dense(f"{layer}.router_biases", (moe["num_experts"],))
  dense(f"{layer}.routed_expert_down_proj.weight", (latent, dim))
  dense(f"{layer}.routed_expert_norm.weight", (latent,), 0.1, 1.0)
  dense(f"{layer}.routed_expert_up_proj.weight", (dim, latent))
  quantized(f"{layer}.shared_experts.w1", (_MTP_SHARED_HIDDEN, dim))
  quantized(f"{layer}.shared_experts.w2", (dim, _MTP_SHARED_HIDDEN))
  for expert in range(moe["num_experts"]):
    packed(f"{layer}.experts.{expert}.w1.weight", hidden, latent)
    packed(f"{layer}.experts.{expert}.w2.weight", latent, hidden)
  return out


class MtpFixture:
  """A tiny checkpoint with an MTP head on disk, plus its raw tensors."""

  def __init__(self, params: dict[str, Any] | None = None, seed: int = 0):
    self.params = params if params is not None else mtp_params()
    self.mtp_tensors = mtp_checkpoint_tensors(self.params, seed + 100)
    self.tensors = {
        **base.tiny_checkpoint_tensors(self.params, seed),
        **self.mtp_tensors,
    }
    self.directory = os.path.join(base.new_tmpdir(), "checkpoint")
    base.write_checkpoint(self.directory, self.params, self.tensors)
    self.config = extension_lib.load_nemochonk_config(self.directory)
    self.mtp_config = mtp_modeling.load_mtp_config(
        self.directory, config=self.config
    )

  def drafter(self, **options) -> mtp_modeling.NemoChonkMtpDrafter:
    """The eager drafter of the checkpoint."""
    return mtp_modeling.load_mtp_drafter(
        self.directory, self.mtp_config, mtp_modeling.MtpOptions(**options)
    )


@functools.cache
def fixture() -> MtpFixture:
  return MtpFixture()


# ------------------------------------------------------------------------------
# Independent NumPy reference: one row at a time, on the raw checkpoint in its
# native layout, in float64.
# ------------------------------------------------------------------------------


def _np_sigmoid(x):
  return 1.0 / (1.0 + np.exp(-x))


class NumpyMtpReference:
  """Row-by-row MTP drafter over a raw checkpoint."""

  def __init__(
      self,
      params: dict[str, Any],
      tensors: dict[str, np.ndarray],
      *,
      window: int,
      concat_order: str = "eh",
      h_tap: str = "post_norm",
      recur_feed: str = "normed",
  ):
    self.params = params
    self.t = {
        name: array if array.dtype == np.uint8 else array.astype(np.float64)
        for name, array in tensors.items()
    }
    self.window = window
    self.concat_order = concat_order
    self.h_tap = h_tap
    self.recur_feed = recur_feed
    self.eps = params["norm_eps"]
    self.clamp = params["squared_relu_tanh_clamp_scale"]
    # Position -> (keys [Hkv, Dh], values [Hkv, Dh]). A position written twice
    # keeps its last row, like a ring slot.
    self.history = {}
    self._experts = {}

  def _rms(self, x, weight_name):
    return x / np.sqrt((x**2).mean() + self.eps) * self.t[weight_name]

  def _crs(self, x):
    if self.clamp > 0:
      x = self.clamp * np.tanh(np.clip(x / self.clamp, -20.0, 20.0))
    return np.maximum(x, 0.0) ** 2

  def _expert(self, expert, which):
    key = (expert, which)
    if key not in self._experts:
      name = f"mtp_layers.0.experts.{expert}.{which}.weight"
      self._experts[key] = base.decode_mxfp4_np(
          self.t[name], self.t[f"{name}_scale"]
      )
    return self._experts[key]

  def block_input(self, embedding, hidden):
    dim = self.params["dim"]
    start = dim if self.h_tap == "post_norm" else 0
    e = self._rms(np.asarray(embedding, dtype=np.float64), "mtp_norm_e.weight")
    h = self._rms(
        np.asarray(hidden, dtype=np.float64)[start : start + dim],
        "mtp_norm_h.weight",
    )
    weight = self.t["mtp_linear.weight"]
    if self.concat_order == "eh":
      return weight[:, :dim] @ e + weight[:, dim:] @ h
    return weight[:, :dim] @ h + weight[:, dim:] @ e

  def route(self, shortcut):
    moe = self.params["moe"]
    probs = _np_sigmoid(self.t["mtp_layers.0.gate.weight"] @ shortcut)
    order = np.argsort(
        -(probs + self.t["mtp_layers.0.router_biases"]), kind="stable"
    )
    selected = [int(i) for i in order[: moe["num_experts_per_tok"]]]
    top = probs[selected]
    return selected, top / (top.sum() + 1e-6) * moe["routed_scale"]

  def step(self, position: int, embedding, hidden):
    """Runs the row of `position`; returns `(logits [V], projected [2 * D])`."""
    params, t = self.params, self.t
    hq, hkv, dh = params["n_heads"], params["n_kv_heads"], params["head_dim"]
    layer = "mtp_layers.0"
    attn = f"{layer}.attention"
    x0 = self.block_input(embedding, hidden)
    shortcut = self._rms(x0, f"{layer}.shortcut_moe_pre_norm.weight")
    selected, weights = self.route(shortcut)

    u = self._rms(x0, f"{layer}.attention_norm.weight")
    q = (t[f"{attn}.wq.weight"] @ u).reshape(hq, dh)
    self.history[position] = (
        (t[f"{attn}.wk.weight"] @ u).reshape(hkv, dh),
        (t[f"{attn}.wv.weight"] @ u).reshape(hkv, dh),
    )
    visible = sorted(
        p for p in self.history if position - self.window < p <= position
    )
    out = np.zeros((hq, dh))
    for head in range(hq):
      kv_head = head // (hq // hkv)
      scores = np.array(
          [q[head] @ self.history[p][0][kv_head] for p in visible]
      ) / math.sqrt(dh)
      attention = np.exp(scores - scores.max())
      attention /= attention.sum()
      out[head] = sum(
          a * self.history[p][1][kv_head] for a, p in zip(attention, visible)
      )
    x1 = x0 + t[f"{attn}.wo.weight"] @ out.reshape(-1)

    f = self._rms(x1, f"{layer}.ffn_norm.weight")
    latent = t[f"{layer}.routed_expert_down_proj.weight"] @ shortcut
    routed = sum(
        w * (self._expert(e, "w2") @ self._crs(self._expert(e, "w1") @ latent))
        for e, w in zip(selected, weights)
    )
    routed = t[f"{layer}.routed_expert_up_proj.weight"] @ self._rms(
        routed, f"{layer}.routed_expert_norm.weight"
    )
    shared = t[f"{layer}.shared_experts.w2.weight"] @ self._crs(
        t[f"{layer}.shared_experts.w1.weight"] @ f
    )
    y = x1 + shared + routed
    normed = self._rms(y, "mtp_norm.weight")
    feed = normed if self.recur_feed == "normed" else y
    return t["output.weight"] @ normed, np.concatenate([feed, feed])


def new_sim(
    drafter: mtp_modeling.NemoChonkMtpDrafter, **kwargs
) -> mtp_modeling.StatefulDrafterSim:
  """A runtime simulator over an eager drafter."""
  options = drafter.options
  return mtp_modeling.StatefulDrafterSim(
      mtp_modeling.eager_run_fn(drafter),
      dim=drafter.config.dim,
      ring_shape=mtp_modeling.kv_ring_shape(drafter.config, options.ring_size),
      prime_rows=options.prime_rows,
      **kwargs,
  )


# ------------------------------------------------------------------------------
# Reference math.
# ------------------------------------------------------------------------------


class MtpMathTest(parameterized.TestCase):

  def _rows(self, num_rows: int, seed: int = 3):
    """Random `(embeddings [n, D], hidden [n, 2 * D])` rows."""
    rng = np.random.default_rng(seed)
    dim = fixture().config.dim
    return (
        rng.standard_normal((num_rows, dim)).astype(np.float32) * 0.5,
        rng.standard_normal((num_rows, 2 * dim)).astype(np.float32),
    )

  def _run_rows(self, drafter, reference, positions, embeddings, hidden):
    """Feeds rows one call each; returns the worst logit and feed error."""
    sim = new_sim(drafter)
    worst_logits, worst_feed = 0.0, 0.0
    for position, e, h in zip(positions, embeddings, hidden):
      _, outputs = sim.run([position], e, h)
      logits, projected = reference.step(position, e, h)
      worst_logits = max(
          worst_logits, max_abs_diff(outputs["logits"][0, 0], logits)
      )
      worst_feed = max(
          worst_feed, max_abs_diff(outputs["projected"][0, 0], projected)
      )
    return worst_logits, worst_feed

  def test_megatron_input_concat_is_eh(self):
    fx = fixture()
    dim = fx.config.dim
    embeddings, hidden = self._rows(5)
    t = {
        name: array.astype(np.float64)
        for name, array in fx.mtp_tensors.items()
        if array.dtype != np.uint8
    }
    weight = t["mtp_linear.weight"]
    eps = fx.params["norm_eps"]

    def rms(x, w):
      return x / np.sqrt((x**2).mean(-1, keepdims=True) + eps) * w

    # The first D input columns of the projection multiply the embedding.
    e = rms(embeddings.astype(np.float64), t["mtp_norm_e.weight"])
    h = rms(hidden[:, dim:].astype(np.float64), t["mtp_norm_h.weight"])
    expected = e @ weight[:, :dim].T + h @ weight[:, dim:].T
    got = mtp_modeling.megatron_input(
        torch.from_numpy(embeddings)[None],
        torch.from_numpy(hidden[:, dim:])[None],
        torch.from_numpy(fx.mtp_tensors["mtp_norm_e.weight"]),
        torch.from_numpy(fx.mtp_tensors["mtp_norm_h.weight"]),
        torch.from_numpy(fx.mtp_tensors["mtp_linear.weight"]),
        eps=eps,
    )
    report_metric(
        self,
        "megatron_input_eh",
        max_abs_diff(got[0].numpy(), expected),
        _SAME_MATH_TOLERANCE,
    )

    # The whole drafter, loaded from the checkpoint with its defaults, is the
    # independent reference wired `eh`, and not the one wired `he`.
    drafter = fx.drafter(emit_logits=True)
    self.assertEqual(drafter.options.concat_order, "eh")
    positions = [4, 5, 6, 7, 8]
    ring = drafter.options.ring_size
    logits_error, feed_error = self._run_rows(
        drafter,
        NumpyMtpReference(fx.params, fx.tensors, window=ring),
        positions,
        embeddings,
        hidden,
    )
    report_metric(
        self, "drafter_vs_numpy_logits", logits_error, _FP32_TOLERANCE
    )
    report_metric(self, "drafter_vs_numpy_feed", feed_error, _FP32_TOLERANCE)
    swapped_error, _ = self._run_rows(
        drafter,
        NumpyMtpReference(
            fx.params, fx.tensors, window=ring, concat_order="he"
        ),
        positions,
        embeddings,
        hidden,
    )
    self.assertGreater(swapped_error, 100 * _FP32_TOLERANCE)

  def test_concat_order_knob_swaps_halves(self):
    fx = fixture()
    dim = fx.config.dim
    embeddings, hidden = self._rows(4)
    eh = fx.drafter(emit_logits=True)
    he = fx.drafter(emit_logits=True, concat_order="he")
    self.assertEqual(he.options.concat_order, "he")
    positions = [0, 1, 2, 3]

    def logits(drafter):
      sim = new_sim(drafter)
      return np.stack([
          sim.run([p], e, h)[1]["logits"][0, 0]
          for p, e, h in zip(positions, embeddings, hidden)
      ])

    # `he` on the checkpoint is the independent reference wired `he`.
    logits_error, _ = self._run_rows(
        he,
        NumpyMtpReference(
            fx.params,
            fx.tensors,
            window=he.options.ring_size,
            concat_order="he",
        ),
        positions,
        embeddings,
        hidden,
    )
    report_metric(self, "drafter_he_vs_numpy", logits_error, _FP32_TOLERANCE)
    self.assertGreater(
        max_abs_diff(logits(eh), logits(he)), 100 * _FP32_TOLERANCE
    )
    # Swapping the halves of the projection undoes the knob exactly.
    with torch.no_grad():
      weight = he.model.input_proj.weight
      weight.copy_(torch.cat([weight[:, dim:], weight[:, :dim]], dim=1))
    report_metric(
        self,
        "concat_order_swap",
        max_abs_diff(logits(eh), logits(he)),
        _SAME_MATH_TOLERANCE,
    )
    with self.assertRaisesRegex(ValueError, "concat_order"):
      fx.drafter(concat_order="hh")

  def test_block_matches_single_stream_main_block(self):
    fx = fixture()
    cfg = fx.mtp_config
    self.assertEqual([b.code for b in cfg.blocks], ["*E"])
    self.assertEqual(cfg.num_streams, 1)
    drafter = fx.drafter(ring_size=8)
    block = drafter.model.blocks[0]
    # The main model of the one-block config, with unit residual gates and
    # the drafter's weights. Its indexer keeps every key while the cache is
    # no longer than `topk`, whatever its weights.
    main = modeling.NemoChonkForCausalLM(cfg).eval()
    main_block = main.model.blocks[0]
    torch.manual_seed(0)
    with torch.no_grad():
      for name in (
          "attn_read_w",
          "attn_ret_w",
          "attn_write_w",
          "ffn_read_w",
          "ffn_ret_w",
          "ffn_write_w",
      ):
        getattr(main_block, name).fill_(1.0)
      main_block.attn_norm_w.copy_(block.attn_norm_w)
      main_block.ffn_norm_w.copy_(block.ffn_norm_w)
      main_block.mixer.qkv_proj.weight.copy_(block.mixer.qkv_proj.weight)
      main_block.mixer.o_proj.weight.copy_(block.mixer.o_proj.weight)
      for param in main_block.mixer.indexer.parameters():
        param.normal_(std=0.3)
      main_block.moe.shortcut_read_w.fill_(1.0)
      for name, param in block.moe.named_parameters():
        main_block.moe.get_parameter(name).copy_(param)
      main.model.readout_read_w.fill_(1.0)
      main.model.final_norm_w.copy_(drafter.model.final_norm_w)
      main.lm_head.weight.copy_(drafter.lm_head.weight)
    self.assertFalse(hasattr(block.moe, "shortcut_read_w"))

    cache_length, ring = 12, 8
    self.assertLessEqual(cache_length, cfg.dsa_topk)
    cache = modeling.create_cache(cfg, cache_length)
    k_ring = torch.zeros(mtp_modeling.kv_ring_shape(cfg, ring))
    v_ring = torch.zeros(mtp_modeling.kv_ring_shape(cfg, ring))
    slot_pos = [-1] * ring
    rng = np.random.default_rng(5)
    worst = 0.0
    start = 0
    # A chunk of rows, then single rows, as prime and step calls do.
    for num_rows in (5, 1, 1):
      x = torch.from_numpy(
          rng.standard_normal((1, num_rows, cfg.dim)).astype(np.float32)
      )
      positions = list(range(start, start + num_rows))
      for position in positions:
        slot_pos[position % ring] = position
      mask = mtp_modeling.ring_attention_mask(
          slot_pos, positions, num_rows, fallback_slot=positions[0] % ring
      )
      with torch.no_grad():
        want = main(
            inputs_embeds=x,
            cache_position=torch.tensor(positions, dtype=torch.int32),
            past_key_values=cache,
        ).logits
        y, k_ring, v_ring = block(
            drafter.ops,
            x,
            k_ring,
            v_ring,
            mtp_modeling.slot_onehot(
                torch.tensor([p % ring for p in positions], dtype=torch.int32),
                ring,
            ),
            torch.from_numpy(mask).reshape(1, 1, num_rows, ring),
        )
        got = drafter.lm_head(
            modeling.rms_norm(
                y, drafter.model.final_norm_w, eps=float(cfg.norm_eps)
            )
        )
      worst = max(worst, max_abs_diff(got.numpy(), want.numpy()))
      start += num_rows
    self.assertGreater(float(want.abs().max()), 0.01)
    report_metric(self, "mtp_block_vs_main_block", worst, _SAME_MATH_TOLERANCE)
    # The ring holds the rows the main cache holds, slot = position.
    layer = cache.layers[0]
    report_metric(
        self,
        "mtp_ring_vs_main_cache",
        max(
            max_abs_diff(k_ring[:, :, :start], layer.keys[:, :, :start]),
            max_abs_diff(v_ring[:, :, :start], layer.values[:, :, :start]),
        ),
        _SAME_MATH_TOLERANCE,
    )

  def test_ring_attention_matches_dsa_within_topk(self):
    # Multi-query, grouped-query and multi-head attention.
    for n_heads, n_kv_heads in ((4, 1), (4, 2), (2, 2)):
      with self.subTest(n_heads=n_heads, n_kv_heads=n_kv_heads):
        self._check_ring_attention_matches_dsa(n_heads, n_kv_heads)

  def _check_ring_attention_matches_dsa(self, n_heads, n_kv_heads):
    head_dim, ring, rows, earlier, origin = 8, 12, 3, 6, 7
    total = earlier + rows
    self.assertLessEqual(total, ring)
    rng = np.random.default_rng(11)
    q = torch.from_numpy(
        rng.standard_normal((1, rows, n_heads, head_dim)).astype(np.float32)
    )
    keys = rng.standard_normal((total, n_kv_heads, head_dim)).astype(np.float32)
    values = rng.standard_normal((total, n_kv_heads, head_dim)).astype(
        np.float32
    )
    # The sparse attention of the main model over a cache that holds every
    # position, with every causal key selected.
    k_cache = np.zeros((1, ring, n_kv_heads, head_dim), dtype=np.float32)
    v_cache = np.zeros_like(k_cache)
    k_cache[0, :total] = keys
    v_cache[0, :total] = values
    indices = np.full((1, rows, ring), -1, dtype=np.int32)
    for row in range(rows):
      visible = earlier + row + 1
      # A set: the order of the selected keys must not matter.
      indices[0, row, :visible] = rng.permutation(visible)
    want = modeling.dsa_sparse_attention(
        q,
        torch.from_numpy(k_cache),
        torch.from_numpy(v_cache),
        torch.from_numpy(indices),
        torch.tensor([earlier], dtype=torch.int32),
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        scale=head_dim**-0.5,
        topk=ring,
    )
    # The ring holds the same rows at slot = position % ring, with positions
    # that start at `origin`, so the ring wraps.
    k_ring = np.zeros((1, n_kv_heads, ring, head_dim), dtype=np.float32)
    v_ring = np.zeros_like(k_ring)
    slot_pos = [-1] * ring
    for index in range(earlier):
      slot = (origin + index) % ring
      k_ring[0, :, slot] = keys[index]
      v_ring[0, :, slot] = values[index]
      slot_pos[slot] = origin + index
    positions = [origin + earlier + row for row in range(rows)]
    slots = [p % ring for p in positions]
    for position, slot in zip(positions, slots):
      slot_pos[slot] = position
    onehot = mtp_modeling.slot_onehot(
        torch.tensor(slots, dtype=torch.int32), ring
    )
    new_keys = torch.from_numpy(keys[earlier:]).permute(1, 0, 2)[None]
    new_values = torch.from_numpy(values[earlier:]).permute(1, 0, 2)[None]
    k_ring = mtp_modeling.ring_write(torch.from_numpy(k_ring), new_keys, onehot)
    v_ring = mtp_modeling.ring_write(
        torch.from_numpy(v_ring), new_values, onehot
    )
    mask = mtp_modeling.ring_attention_mask(
        slot_pos, positions, rows, fallback_slot=slots[0]
    )
    got = mtp_modeling.ring_attention(
        q,
        k_ring,
        v_ring,
        torch.from_numpy(mask).reshape(1, 1, rows, ring),
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
    )
    self.assertEqual(tuple(got.shape), (1, rows, n_heads, head_dim))
    report_metric(
        self,
        f"ring_attention_vs_dsa_hq{n_heads}_hkv{n_kv_heads}",
        max_abs_diff(got.numpy(), want.numpy()),
        _SAME_MATH_TOLERANCE,
    )
    # The written slots hold the new rows; the other slots are untouched.
    for row, slot in enumerate(slots):
      np.testing.assert_array_equal(
          k_ring[0, :, slot].numpy(), keys[earlier + row]
      )
    # A row with a negative slot writes nothing.
    unchanged = mtp_modeling.ring_write(
        k_ring,
        new_keys,
        mtp_modeling.slot_onehot(
            torch.full((rows,), -1, dtype=torch.int32), ring
        ),
    )
    np.testing.assert_array_equal(unchanged.numpy(), k_ring.numpy())

  def test_ring_mask_mirrors_runtime_rule(self):
    masked = mtp_modeling.RING_MASKED_VALUE
    self.assertEqual(masked, -45824.0)
    fill = mtp_modeling.ring_attention_mask
    m = masked
    # The cases of the runtime's own tests of its mask.
    np.testing.assert_array_equal(
        fill([0, 1, 2, -1], [0, 1, 2], 3, 0),
        [[0, m, m, m], [0, 0, m, m], [0, 0, 0, m]],
    )
    # Positions at or before `query - ring` are evicted.
    np.testing.assert_array_equal(fill([4, 1, 2, 3], [5], 1, 0), [[0, m, 0, 0]])
    # Stale future positions left by rejected drafts are masked.
    np.testing.assert_array_equal(fill([4, 1, 6, 3], [4], 1, 0), [[0, 0, m, 0]])
    # Padding rows attend only the fallback slot.
    np.testing.assert_array_equal(
        fill([0, 1, -1, -1], [0, 1, 1, 1], 2, 1),
        [[0, m, m, m], [0, 0, m, m], [m, 0, m, m], [m, 0, m, m]],
    )
    np.testing.assert_array_equal(
        fill([0, -1], [0, 0], 1, -1), [[0, m], [m, m]]
    )
    self.assertEqual(fill([0, 1], [1], 1, 0).dtype, np.float32)
    for bad in (
        ([], [0, 1], 1, 0),
        ([0, 1], [], 0, 0),
        ([0, 1], [0, 1], -1, 0),
        ([0, 1], [0, 1], 3, 0),
    ):
      with self.assertRaises(ValueError, msg=str(bad)):
        fill(*bad)
    # The rule itself, over random rings.
    rng = np.random.default_rng(13)
    for _ in range(50):
      ring, rows = int(rng.integers(1, 9)), int(rng.integers(1, 6))
      slot_pos = [int(p) for p in rng.integers(-1, 20, size=ring)]
      query_pos = [int(p) for p in rng.integers(0, 20, size=rows)]
      num_valid = int(rng.integers(0, rows + 1))
      fallback = int(rng.integers(-1, ring + 1))
      got = fill(slot_pos, query_pos, num_valid, fallback)
      for row in range(rows):
        for slot in range(ring):
          if row < num_valid:
            attends = (
                slot_pos[slot] >= 0
                and query_pos[row] - ring < slot_pos[slot] <= query_pos[row]
            )
          else:
            attends = slot == fallback
          self.assertEqual(got[row, slot], 0.0 if attends else masked)

    # The simulator feeds the runtime's inputs: slot = position % ring, the
    # padding rows with slot -1 and the last valid position.
    seen = {}

    def run(key, inputs):
      seen.update(key=key, **inputs)
      rows = inputs["embeddings"].shape[1]
      return {
          "draft_ids": np.arange(rows, dtype=np.int32)[None] + 40,
          "projected": np.zeros((1, rows, 8), dtype=np.float32),
          mtp_modeling.MTP_KV_K: inputs[mtp_modeling.MTP_KV_K] + 1.0,
          mtp_modeling.MTP_KV_V: inputs[mtp_modeling.MTP_KV_V],
      }

    sim = mtp_modeling.StatefulDrafterSim(
        run, dim=4, ring_shape=(1, 1, 4, 2), prime_rows=4, padding_fill=9.0
    )
    draft, _ = sim.run(
        [6, 7], np.ones((2, 4), np.float32), np.ones((2, 8), np.float32)
    )
    self.assertEqual(seen["key"], "mtp_prime")
    self.assertEqual(draft, 41)  # The last valid row's.
    np.testing.assert_array_equal(seen["input_pos"], [6, 7, 7, 7])
    np.testing.assert_array_equal(seen["cache_slot"], [2, 3, -1, -1])
    self.assertEqual(sim.slot_pos, [-1, -1, 6, 7])
    np.testing.assert_array_equal(
        seen["mask"][0, 0],
        [[m, m, 0, m], [m, m, 0, 0], [m, m, 0, m], [m, m, 0, m]],
    )
    np.testing.assert_array_equal(seen["embeddings"][0, 2:], 9.0)
    np.testing.assert_array_equal(seen["hidden"][0, :2], 1.0)
    np.testing.assert_array_equal(sim.kv[mtp_modeling.MTP_KV_K], 1.0)
    draft, _ = sim.run([8], np.ones((1, 4)), np.ones((1, 8)))
    self.assertEqual(seen["key"], "mtp_step")
    self.assertEqual(sim.slot_pos, [8, -1, 6, 7])
    np.testing.assert_array_equal(seen["mask"][0, 0], [[0, m, 0, 0]])
    # Runs longer than a prime call are chunked; a trailing single row steps.
    sim = mtp_modeling.StatefulDrafterSim(
        run, dim=4, ring_shape=(1, 1, 4, 2), prime_rows=2
    )
    sim.run_chunks(
        [0, 1, 2, 3, 4], np.ones((5, 4)), np.ones((5, 8), np.float32)
    )
    self.assertEqual(
        sim.calls, [("mtp_prime", 2), ("mtp_prime", 2), ("mtp_step", 1)]
    )
    self.assertEqual(sim.slot_pos, [4, 1, 2, 3])

  def test_h_tap_and_recur_feed_knobs(self):
    fx = fixture()
    dim = fx.config.dim
    embeddings, hidden = self._rows(3)
    positions = [2, 3, 4]

    def run(drafter, rows_hidden):
      sim = new_sim(drafter)
      outputs = [
          sim.run([p], e, h)[1]
          for p, e, h in zip(positions, embeddings, rows_hidden)
      ]
      return (
          np.stack([o["logits"][0, 0] for o in outputs]),
          np.stack([o["projected"][0, 0] for o in outputs]),
      )

    post = fx.drafter(emit_logits=True)
    pre = fx.drafter(emit_logits=True, h_tap="pre_norm")
    raw = fx.drafter(emit_logits=True, recur_feed="raw")
    self.assertEqual(
        (post.options.h_tap, post.options.recur_feed), ("post_norm", "normed")
    )
    self.assertEqual(post.hidden_dim, 2 * dim)

    # `post_norm` reads the second half of the hidden rows, `pre_norm` the
    # first; neither reads the other half.
    post_logits, post_feed = run(post, hidden)
    pre_logits, _ = run(pre, hidden)
    self.assertGreater(
        max_abs_diff(post_logits, pre_logits), 100 * _FP32_TOLERANCE
    )
    swapped = np.concatenate([hidden[:, dim:], hidden[:, :dim]], axis=1)
    np.testing.assert_array_equal(run(pre, swapped)[0], post_logits)
    garbled = hidden.copy()
    garbled[:, :dim] = 123.0
    np.testing.assert_array_equal(run(post, garbled)[0], post_logits)
    for tap, drafter in (("post_norm", post), ("pre_norm", pre)):
      reference = NumpyMtpReference(
          fx.params, fx.tensors, window=drafter.options.ring_size, h_tap=tap
      )
      error = max(
          max_abs_diff(got, reference.step(p, e, h)[0])
          for got, p, e, h in zip(
              run(drafter, hidden)[0], positions, embeddings, hidden
          )
      )
      report_metric(self, f"h_tap_{tap}_vs_numpy", error, _FP32_TOLERANCE)

    # Both halves of `projected` hold the recursion feed, so a recursive step
    # reads it whatever the tap. `normed` is what the head reads; `raw` is the
    # layer output before the final norm.
    np.testing.assert_array_equal(post_feed[:, :dim], post_feed[:, dim:])
    head = post.lm_head.weight.detach().numpy()
    norm_w = post.model.final_norm_w.detach().numpy()
    report_metric(
        self,
        "recur_feed_normed",
        max_abs_diff(post_feed[:, :dim] @ head.T, post_logits),
        _SAME_MATH_TOLERANCE,
    )
    raw_logits, raw_feed = run(raw, hidden)
    np.testing.assert_array_equal(raw_logits, post_logits)
    np.testing.assert_array_equal(raw_feed[:, :dim], raw_feed[:, dim:])
    y = raw_feed[:, :dim].astype(np.float64)
    normed = (
        y
        / np.sqrt((y**2).mean(-1, keepdims=True) + fx.params["norm_eps"])
        * norm_w
    )
    report_metric(
        self,
        "recur_feed_raw",
        max_abs_diff(normed, post_feed[:, :dim]),
        _SAME_MATH_TOLERANCE,
    )
    self.assertGreater(max_abs_diff(raw_feed, post_feed), 100 * _FP32_TOLERANCE)
    for bad in ({"h_tap": "mid"}, {"recur_feed": "both"}):
      with self.assertRaises(ValueError, msg=str(bad)):
        fx.drafter(**bad)


# ------------------------------------------------------------------------------
# Checkpoint tensors.
# ------------------------------------------------------------------------------


class MtpCheckpointTest(parameterized.TestCase):

  def test_key_inventory_is_exact(self):
    fx = fixture()
    num_experts = fx.config.moe_num_experts
    inventory = mtp_modeling.mtp_key_inventory(num_experts)
    self.assertLen(inventory.dense, 18)
    self.assertLen(inventory.ignored, 15)
    self.assertLen(inventory.experts, 4 * num_experts)
    everything = [*inventory.dense, *inventory.experts, *inventory.ignored]
    self.assertLen(set(everything), len(everything))
    # The fixture holds exactly the inventory, and nothing else is in scope:
    # the stray tensor of the base fixture has another layout.
    index = extension_lib.read_safetensors_index(fx.directory)
    in_scope = sorted(key for key in index if mtp_modeling.is_mtp_key(key))
    self.assertEqual(in_scope, sorted(everything))
    self.assertCountEqual(in_scope, fx.mtp_tensors)
    self.assertIn("mtp.layers.0.attention_norm.weight", index)
    self.assertFalse(
        mtp_modeling.is_mtp_key("mtp.layers.0.attention_norm.weight")
    )
    for key in ("output.weight", "norm.weight", "layers.0.attention.wq.weight"):
      self.assertFalse(mtp_modeling.is_mtp_key(key), key)
    self.assertEqual(mtp_modeling.check_mtp_keys(index, num_experts), inventory)
    self.assertEqual(
        sum(key.endswith("qscale_weight") for key in inventory.ignored), 8
    )
    self.assertEqual(sum(".indexer." in key for key in inventory.ignored), 8)

    # The drafter reads every dense and expert tensor and the LM head, and
    # none of the ignored ones.
    cfg = fx.mtp_config
    self.assertEqual(cfg.moe_shared_hidden_dim, _MTP_SHARED_HIDDEN)
    self.assertEqual(cfg.dsa_topk, _MTP_TOPK)
    read = set()

    def try_load(key):
      if key not in fx.tensors:
        return None
      read.add(key)
      return torch.from_numpy(fx.tensors[key])

    resolve = mtp_modeling.mtp_tensor_resolver(cfg)
    drafter = mtp_modeling.NemoChonkMtpDrafter(cfg)
    # The 18 dense tensors (three of them fused into one projection), the two
    # stacked expert matrices and the LM head.
    self.assertLen(list(drafter.named_parameters()), 19)
    for name, param in drafter.named_parameters():
      for prefix in ("", "drafter.", "module.model."):
        value = resolve(prefix + name, try_load)
        self.assertIsNotNone(value, name)
        self.assertEqual(tuple(value.shape), tuple(param.shape), name)
        self.assertEqual(value.dtype, torch.float32, name)
    self.assertEqual(
        read, {*inventory.dense, *inventory.experts, "output.weight"}
    )
    for name in ("output.weight", "model.embed_tokens.weight", "lm_head.bias"):
      self.assertIsNone(resolve(name, try_load), name)
    # The loaded drafter holds the checkpoint values.
    loaded = fx.drafter()
    block = loaded.model.blocks[0]
    np.testing.assert_array_equal(
        loaded.model.input_proj.weight.detach().numpy(),
        fx.tensors["mtp_linear.weight"],
    )
    np.testing.assert_array_equal(
        block.mixer.qkv_proj.weight.detach().numpy(),
        np.concatenate([
            fx.tensors[f"mtp_layers.0.attention.{name}.weight"]
            for name in ("wq", "wk", "wv")
        ]),
    )
    np.testing.assert_array_equal(
        loaded.lm_head.weight.detach().numpy(), fx.tensors["output.weight"]
    )
    np.testing.assert_array_equal(
        block.moe.experts.up[3].detach().numpy(),
        base.decode_mxfp4_np(
            fx.tensors["mtp_layers.0.experts.3.w1.weight"],
            fx.tensors["mtp_layers.0.experts.3.w1.weight_scale"],
        ).astype(np.float32),
    )

  def test_missing_or_unknown_key_fails(self):
    fx = fixture()
    num_experts = fx.config.moe_num_experts
    keys = set(extension_lib.read_safetensors_index(fx.directory))
    check = mtp_modeling.check_mtp_keys
    for missing in (
        "mtp_norm_h.weight",
        "mtp_linear.weight",
        "mtp_layers.0.attention.wv.weight",
        "mtp_layers.0.router_biases",
        "mtp_layers.0.experts.5.w2.weight_scale",
    ):
      with self.assertRaisesRegex(
          ValueError, "missing MTP tensors", msg=missing
      ):
        check(keys - {missing}, num_experts)
    for unknown in (
        "mtp_layers.0.attention.wx.weight",
        "mtp_layers.1.attention_norm.weight",
        "mtp_linear.bias",
        "mtp_norm_x.weight",
        f"mtp_layers.0.experts.{num_experts}.w1.weight",
    ):
      with self.assertRaisesRegex(
          ValueError, "unknown MTP tensors", msg=unknown
      ):
        check(keys | {unknown}, num_experts)
    # The tensors the drafter does not use may be absent.
    inventory = mtp_modeling.mtp_key_inventory(num_experts)
    check(keys - set(inventory.ignored), num_experts)
    # Tensors outside the MTP head are not looked at.
    check(keys | {"layers.99.bogus", "mtp.other"}, num_experts)

    # A checkpoint that does not fit is rejected before anything is loaded.
    broken = dict(fx.tensors)
    del broken["mtp_layers.0.ffn_norm.weight"]
    directory = os.path.join(base.new_tmpdir(), "broken")
    base.write_checkpoint(directory, fx.params, broken)
    with self.assertRaisesRegex(ValueError, "ffn_norm"):
      mtp_modeling.load_mtp_config(directory)
    with self.assertRaisesRegex(ValueError, "ffn_norm"):
      mtp_modeling.load_mtp_drafter(directory, fx.mtp_config)
    # A parameter whose checkpoint shape is wrong is rejected too.
    misshaped = dict(fx.tensors)
    misshaped["mtp_norm.weight"] = np.ones(
        (fx.config.dim + 1,), dtype=np.float32
    )
    directory = os.path.join(base.new_tmpdir(), "misshaped")
    base.write_checkpoint(directory, fx.params, misshaped)
    with self.assertRaisesRegex(ValueError, "final_norm_w"):
      mtp_modeling.load_mtp_drafter(directory, fx.mtp_config)

  def test_unsupported_mtp_params_rejected(self):
    not_implemented, malformed = NotImplementedError, ValueError
    for path, value, error in (
        (("n_layers",), 2, not_implemented),
        (("depth",), 0, malformed),
        (("depth",), True, malformed),
        (("norm_strategy",), "eagle", not_implemented),
        (("is_moe",), False, not_implemented),
        (("shortcut_moe",), False, not_implemented),
        (("nope",), "rope", not_implemented),
        (("dspark",), {"k": 1}, not_implemented),
        (("ragged_attention",), "1,2", not_implemented),
        (("target_activation_layers",), "-2", not_implemented),
        (("dsa", "rope_head_dim"), 8, not_implemented),
        (("dsa", "ssmax_scaling"), True, not_implemented),
        (("dsa", "topk"), 0, malformed),
        (("dsa",), None, malformed),
    ):
      with self.subTest(path=path, value=value):
        mtp = mtp_params()["mtp"]
        self.assertEqual(mtp_modeling.validate_mtp_params(mtp), mtp)
        section = mtp
        for name in path[:-1]:
          section = section[name]
        section[path[-1]] = value
        # The message names the field.
        with self.assertRaisesRegex(error, path[-1]):
          mtp_modeling.validate_mtp_params(mtp)
        # The config of the MTP layer cannot be built from it either.
        params = mtp_params()
        params["mtp"] = mtp
        with self.assertRaisesRegex(error, path[-1]):
          mtp_modeling.make_mtp_config(
              config_lib.NemoChonkConfig.from_params(params)
          )
    for mtp in (None, {}, {"n_layers": 1, "depth": 1}):
      with self.assertRaises((ValueError, NotImplementedError), msg=str(mtp)):
        mtp_modeling.validate_mtp_params(mtp)

  def test_defaults_and_options(self):
    # Fields with a supported default may be left out.
    mtp = mtp_params()["mtp"]
    for name in (
        "nope",
        "dspark",
        "ragged_attention",
        "target_activation_layers",
    ):
      del mtp[name]
    mtp_modeling.validate_mtp_params(mtp)
    self.assertEqual(
        mtp_modeling.mtp_depth(fixture().config), mtp_params()["mtp"]["depth"]
    )
    # Options are checked against the MTP layer's sparse attention.
    cfg = fixture().mtp_config
    options = mtp_modeling.MtpOptions().resolve(cfg)
    self.assertEqual(options.ring_size, _MTP_TOPK)
    self.assertEqual(mtp_modeling.default_ring_size(cfg), _MTP_TOPK)
    self.assertEqual(options.prime_rows, 4)
    for bad in (
        {"ring_size": _MTP_TOPK + 1},
        {"ring_size": 0},
        {"ring_size": True},
        {"prime_rows": 1},
        {"prime_rows": 9},
        {"prime_rows": 2.0},
    ):
      with self.assertRaises(ValueError, msg=str(bad)):
        mtp_modeling.MtpOptions(**bad).resolve(cfg)

  def test_qscale_probe_and_modes(self):
    table = e4m3_magnitudes()
    self.assertLen(table, 127)
    self.assertEqual(table.max(), 448.0)
    is_value = lambda values: mtp_modeling.is_e4m3_value(
        torch.tensor(values, dtype=torch.float64)
    ).tolist()
    self.assertTrue(all(is_value(np.concatenate([table, -table]))))
    self.assertEqual(
        is_value([480.0, 1.0625, 2.0**-10, 3 * 2.0**-10, 449.0, 0.3, 1e-3]),
        [False] * 7,
    )

    rng = np.random.default_rng(17)
    codes, scales = fp8_block_weight(rng, (24, 96))
    weight = codes * np.repeat(scales, _QUANT_BLOCK, axis=1)
    as_tensor = lambda array: torch.from_numpy(array.astype(np.float32))
    probe = mtp_modeling.probe_qscale
    dequantized = probe(as_tensor(weight), as_tensor(scales))
    self.assertEqual(dequantized["verdict"], "dequantized")
    self.assertEqual(dequantized["block"], 32)
    self.assertEqual(dequantized["blocks"], 24 * 3)
    self.assertEqual(dequantized["dequantized_blocks"], 1.0)
    self.assertEqual(dequantized["codes_blocks"], 0.0)
    as_codes = probe(as_tensor(codes), as_tensor(scales))
    self.assertEqual(as_codes["verdict"], "codes")
    self.assertEqual(as_codes["codes_blocks"], 1.0)
    # Unquantized weights fit neither layout; with unit scales the layouts
    # are the same tensor.
    noise = rng.standard_normal((24, 96))
    self.assertEqual(
        probe(as_tensor(noise), as_tensor(scales))["verdict"], "inconclusive"
    )
    self.assertEqual(
        probe(as_tensor(codes), torch.ones((24, 3)))["verdict"], "dequantized"
    )
    self.assertEqual(
        probe(torch.zeros((24, 96)), as_tensor(scales))["verdict"],
        "inconclusive",
    )
    with self.assertRaises(ValueError):
      probe(as_tensor(codes), torch.ones((24, 5)))
    with self.assertRaises(ValueError):
      probe(as_tensor(codes), torch.ones((23, 3)))
    # `multiply` rejects the same shapes, also the one row that broadcasts.
    for bad in (
        torch.ones((24, 5)),
        torch.ones((23, 3)),
        torch.ones((1, 3)),
        torch.ones((24, 0)),
        torch.ones((3,)),
    ):
      with self.assertRaisesRegex(ValueError, "not block scales"):
        mtp_modeling.apply_qscale(as_tensor(codes), bad)
    np.testing.assert_array_equal(
        mtp_modeling.apply_qscale(as_tensor(codes), as_tensor(scales)).numpy(),
        weight.astype(np.float32),
    )

    # The fixture stores dequantized weights with their scales, like the
    # checkpoint: every mode but `multiply` loads them as they are.
    fx = fixture()
    cfg = fx.mtp_config
    weight_key, scale_key = mtp_modeling.qscale_probe_keys()
    self.assertEqual(
        probe(
            torch.from_numpy(fx.tensors[weight_key]),
            torch.from_numpy(fx.tensors[scale_key]),
        )["verdict"],
        "dequantized",
    )
    name = "model.input_proj.weight"

    def resolve(mode, tensors):
      try_load = lambda key: (
          torch.from_numpy(tensors[key]) if key in tensors else None
      )
      return mtp_modeling.mtp_tensor_resolver(cfg, mode)(name, try_load)

    stored = fx.tensors[weight_key]
    np.testing.assert_array_equal(resolve("ignore", fx.tensors).numpy(), stored)
    np.testing.assert_array_equal(resolve("auto", fx.tensors).numpy(), stored)
    np.testing.assert_array_equal(
        resolve("multiply", fx.tensors).numpy(),
        stored * np.repeat(fx.tensors[scale_key], _QUANT_BLOCK, axis=1),
    )
    # A checkpoint that stores the codes is caught by `auto` and decoded by
    # `multiply`; `ignore` trusts the caller.
    coded = dict(fx.tensors)
    coded[weight_key] = (
        stored / np.repeat(fx.tensors[scale_key], _QUANT_BLOCK, axis=1)
    ).astype(np.float32)
    with self.assertRaisesRegex(ValueError, "multiply"):
      resolve("auto", coded)
    np.testing.assert_array_equal(resolve("multiply", coded).numpy(), stored)
    np.testing.assert_array_equal(
        resolve("ignore", coded).numpy(), coded[weight_key]
    )
    # Without scales there is nothing to apply, and tensors that have none are
    # loaded as stored in every mode.
    unscaled = {k: v for k, v in fx.tensors.items() if k != scale_key}
    np.testing.assert_array_equal(resolve("multiply", unscaled).numpy(), stored)
    for mode in ("auto", "multiply"):
      drafter = mtp_modeling.load_mtp_drafter(
          fx.directory, cfg, qscale_mode=mode
      )
      with torch.no_grad():
        np.testing.assert_array_equal(
            drafter.lm_head.weight.numpy(), fx.tensors["output.weight"]
        )
        np.testing.assert_array_equal(
            drafter.model.norm_e_w.numpy(), fx.tensors["mtp_norm_e.weight"]
        )
    with self.assertRaisesRegex(ValueError, "qscale_mode"):
      mtp_modeling.mtp_tensor_resolver(cfg, "divide")


if __name__ == "__main__":
  absltest.main()
