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

import contextlib
import dataclasses
import functools
import hashlib
import inspect
import io
import json
import math
import os
import shutil
import struct
from typing import Any
from unittest import mock

from absl import app
from absl import flags
from absl.testing import absltest
from absl.testing import flagsaver
from absl.testing import parameterized
from litert_torch.generative.export_hf.model_ext.nemochonk import config as config_lib
from litert_torch.generative.export_hf.model_ext.nemochonk import export_nemochonk_main as export_main
from litert_torch.generative.export_hf.model_ext.nemochonk import export_nemochonk_mtp_main as mtp_main
from litert_torch.generative.export_hf.model_ext.nemochonk import extension as extension_lib
from litert_torch.generative.export_hf.model_ext.nemochonk import modeling_nemochonk as modeling
from litert_torch.generative.export_hf.model_ext.nemochonk import mtp_exportable
from litert_torch.generative.export_hf.model_ext.nemochonk import mtp_modeling
from litert_torch.generative.export_hf.model_ext.nemochonk import nemochonk_test as base
from litert_torch.generative.export_hf.model_ext.nemochonk import patch
from litert_torch.generative.export_hf.model_ext.nemochonk import verify_nemochonk_export as verify
import numpy as np
import torch

from litert_lm_builder.runtime.proto import executor_metadata_pb2
from ai_edge_litert import interpreter as tfl_interpreter  # pylint: disable=g-direct-tensorflow-import
from tensorflow.lite.python import schema_py_generated as schema  # pylint: disable=g-direct-tensorflow-import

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
    # Ring slot -> (position, keys [Hkv, Dh], values [Hkv, Dh]). A row takes
    # the slot of its position modulo the window, as in the runtime's ring: a
    # rejected draft evicts the row `window` positions before it.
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
    self.history[position % self.window] = (
        position,
        (t[f"{attn}.wk.weight"] @ u).reshape(hkv, dh),
        (t[f"{attn}.wv.weight"] @ u).reshape(hkv, dh),
    )
    visible = sorted(
        (
            row
            for row in self.history.values()
            if position - self.window < row[0] <= position
        ),
        key=lambda row: row[0],
    )
    out = np.zeros((hq, dh))
    for head in range(hq):
      kv_head = head // (hq // hkv)
      scores = np.array(
          [q[head] @ keys[kv_head] for _, keys, _ in visible]
      ) / math.sqrt(dh)
      attention = np.exp(scores - scores.max())
      attention /= attention.sum()
      out[head] = sum(
          a * values[kv_head] for a, (_, _, values) in zip(attention, visible)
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


# ------------------------------------------------------------------------------
# Target side: the main model's hooks.
# ------------------------------------------------------------------------------

_PAD_TOKEN = 11
_PREFIX = 8  # Tokens fed before the passes under test.
_WIDTH = 4  # Rows of the verify pass.


@functools.cache
def main_model() -> modeling.NemoChonkForCausalLM:
  """The eager main model of the fixture."""
  return extension_lib.load_reference_model(fixture().directory)


def fixture_tokens(count: int, seed: int = 23) -> list[int]:
  rng = np.random.default_rng(seed)
  vocab_size = fixture().config.vocab_size
  return [int(v) for v in rng.integers(40, vocab_size, size=count)]


def run_main(model, cache, tokens, start, num_valid=None, sink=None, **kwargs):
  """Runs one chunk of the eager main model the way the runtime feeds it.

  Args:
    model: The eager main model to run.
    cache: The cache of the model, passed as `past_key_values`.
    tokens: The token ids of the chunk, one per row.
    start: The position of the first row.
    num_valid: The number of leading rows that are valid. The rows after them
      are padding rows, at position 0 and false in `valid_mask`. Every row is
      valid if `None`.
    sink: Passed to the model as `step_state_sink`.
    **kwargs: Further keyword arguments of the model's forward call.

  Returns:
    `(logits [T, V], mtp_hidden [T, 2 * D])`. The states after each row are
    put in `sink`, if given.
  """
  length = len(tokens)
  if num_valid is None:
    num_valid = length
  positions = [start + i if i < num_valid else 0 for i in range(length)]
  hidden = []
  with torch.no_grad():
    out = model(
        input_ids=torch.tensor([list(tokens)], dtype=torch.int32),
        cache_position=torch.tensor(positions, dtype=torch.int32),
        past_key_values=cache,
        valid_mask=torch.tensor([[i < num_valid for i in range(length)]]),
        mtp_hidden_out=hidden,
        step_state_sink=sink,
        **kwargs,
    )
  return out.logits[0].numpy(), hidden[0][0].numpy()


def main_states(cache) -> dict[str, np.ndarray]:
  """The states of an eager cache, by signature tensor name."""
  states = {}
  for index, layer in enumerate(cache.layers):
    if isinstance(layer, modeling.NemoChonkGdpCacheLayer):
      values = {"c": layer.conv_state, "r": layer.gdp_state}
    else:
      values = {"k": layer.keys, "v": layer.values, "ik": layer.index_keys}
    for kind, value in values.items():
      states[f"kv_cache_{kind}_{index}"] = value.numpy().copy()
  return states


def roll_back(cache, sink, kept: int) -> None:
  """Restores the GDP3 states after the first `kept` rows of a pass."""
  for index, layer in enumerate(cache.layers):
    if isinstance(layer, modeling.NemoChonkGdpCacheLayer):
      layer.conv_state = sink[f"c_{index}"][kept - 1].clone()
      layer.gdp_state = sink[f"r_{index}"][kept - 1].clone()


def worst_state_diff(
    got: dict[str, np.ndarray], want: dict[str, np.ndarray], kinds=None
) -> float:
  """Largest difference over the states `want` holds."""
  worst = 0.0
  for name, value in want.items():
    if kinds is None or name.split("_")[2] in kinds:
      worst = max(worst, max_abs_diff(got[name], value))
  return worst


def dsa_slots(
    states: dict[str, np.ndarray], begin: int, end: int
) -> dict[str, np.ndarray]:
  """Slots `[begin, end)` of every DSA cache among `states`, by tensor name."""
  slots = {}
  for name, value in states.items():
    kind = name.split("_")[2]
    if kind in ("k", "v"):
      slots[name] = value[:, :, begin:end]
    elif kind == "ik":
      slots[name] = value[:, begin:end]
  return slots


class _ReadoutProbe(base.NumpyReference):
  """The independent reference, recording the readout before the final norm."""

  readout = None

  def _read(self, streams, read_logit, norm_weight):
    if read_logit == "wide_residual_readout.read_logit":
      self.readout = sum(
          _np_sigmoid(self.t[read_logit][s]) * streams[s]
          for s in range(self.streams)
      )
    return super()._read(streams, read_logit, norm_weight)


class _RecordingOps(modeling.NemoChonkOps):
  """Reference lowering points that record the routes of every MoE call."""

  def __init__(self):
    self.routes = []

  def routed_experts(self, experts, latent, top_weights, top_indices):
    self.routes.append((top_indices.numpy().copy(), top_weights.numpy().copy()))
    return super().routed_experts(experts, latent, top_weights, top_indices)


class MtpTargetHooksTest(parameterized.TestCase):

  def _new_cache(self, cache_length: int = 32):
    return modeling.create_cache(fixture().config, cache_length)

  def test_default_forward_is_unchanged(self):
    model = main_model()
    defaults = {
        name: parameter.default
        for name, parameter in inspect.signature(
            model.forward
        ).parameters.items()
    }
    self.assertIsNone(defaults["mtp_hidden_out"])
    self.assertIsNone(defaults["step_state_sink"])
    self.assertIs(defaults["alias_padding_routes"], False)
    tokens = fixture_tokens(12)

    def run(**kwargs):
      cache = self._new_cache()
      logits = [base.run_chunk(model, cache, tokens[:8], start=0, num_valid=6)]
      with torch.no_grad():
        for i in range(6, 12):
          out = model(
              input_ids=torch.tensor([[tokens[i]]], dtype=torch.int32),
              cache_position=torch.tensor([i], dtype=torch.int32),
              past_key_values=cache,
              **kwargs,
          )
          logits.append(out.logits[0].numpy())
      return np.concatenate(logits), main_states(cache)

    want_logits, want_states = run()
    # Asking for the hidden states computes nothing else differently, and a
    # single row has no per-row states and no padding.
    hidden = []
    for kwargs in (
        {
            "mtp_hidden_out": None,
            "step_state_sink": None,
            "alias_padding_routes": False,
        },
        {"mtp_hidden_out": hidden},
        {"step_state_sink": {}, "alias_padding_routes": True},
    ):
      got_logits, got_states = run(**kwargs)
      np.testing.assert_array_equal(got_logits, want_logits)
      self.assertCountEqual(got_states, want_states)
      for name, value in want_states.items():
        np.testing.assert_array_equal(got_states[name], value, err_msg=name)
    self.assertLen(hidden, 6)

    # Without MTP options the export is the registered extension's, with the
    # core exportables and no new export arguments.
    options = mtp_exportable.TargetOptions.from_extra_kwargs({})
    self.assertTrue(options.is_default)
    self.assertEqual(options, mtp_exportable.TargetOptions())
    self.assertTrue(
        mtp_exportable.TargetOptions.from_extra_kwargs(
            {"attention_mask_input": "keep", "dsa_topk": 4}
        ).is_default
    )
    extension = mtp_exportable.NemoChonkMtpExtension()
    self.assertIsNone(
        extension.get_prefill_decode_exportables(fixture().config, None)
    )
    fx = fixture()
    report = export_main.run_export(
        input_dir=fx.directory,
        output_dir=os.path.join(base.new_tmpdir(), "out"),
        prefill_lengths=[8],
        cache_length=32,
        dry_run=True,
    )
    settings = {row["setting"] for row in report["plan"]}
    self.assertEmpty(
        settings
        & {
            "export_mtp",
            "verify_widths",
            "attention_mask_input",
            "alias_padding_routes",
            "dsa_topk",
        }
    )
    self.assertNotIn("mtp", report)
    self.assertEqual(report["max_num_tokens"], 24)
    self.assertEqual(
        report["attention_mask_input"],
        {"policy": "auto", "kept": True, "bytes": 4 * 8 * 32},
    )

  def test_mtp_hidden_layout(self):
    fx = fixture()
    model = main_model()
    dim = fx.config.dim
    tokens = fixture_tokens(10)
    cache = self._new_cache()
    logits, hidden = run_main(model, cache, tokens[:6], start=0)
    more = [
        run_main(model, cache, tokens[i : i + 1], start=i) for i in range(6, 10)
    ]
    logits = np.concatenate([logits] + [m[0] for m in more])
    hidden = np.concatenate([hidden] + [m[1] for m in more])
    self.assertEqual(hidden.shape, (10, 2 * dim))
    self.assertEqual(hidden.dtype, np.float32)

    # The second half is the hidden state the LM head reads; the first half
    # is the readout it is the final norm of.
    head = model.lm_head.weight.detach().numpy()
    report_metric(
        self,
        "mtp_hidden_post_feeds_lm_head",
        max_abs_diff(hidden[:, dim:] @ head.T, logits),
        _SAME_MATH_TOLERANCE,
    )
    pre = hidden[:, :dim].astype(np.float64)
    norm_w = model.model.final_norm_w.detach().numpy()
    normed = (
        pre
        / np.sqrt((pre**2).mean(-1, keepdims=True) + fx.params["norm_eps"])
        * norm_w
    )
    report_metric(
        self,
        "mtp_hidden_post_is_norm_of_pre",
        max_abs_diff(normed, hidden[:, dim:]),
        _SAME_MATH_TOLERANCE,
    )
    self.assertGreater(
        max_abs_diff(hidden[:, :dim], hidden[:, dim:]), 100 * _FP32_TOLERANCE
    )
    # Both halves against the independent reference on the raw checkpoint.
    reference = _ReadoutProbe(fx.params, fx.tensors)
    want_pre, want_logits = [], []
    for token in tokens:
      want_logits.append(reference.step(token))
      want_pre.append(reference.readout)
    want_pre = np.stack(want_pre)
    want_post = (
        want_pre
        / np.sqrt((want_pre**2).mean(-1, keepdims=True) + fx.params["norm_eps"])
        * fx.tensors["norm.weight"].astype(np.float64)
    )
    report_metric(
        self,
        "mtp_hidden_pre_vs_numpy",
        max_abs_diff(hidden[:, :dim], want_pre),
        _FP32_TOLERANCE,
    )
    report_metric(
        self,
        "mtp_hidden_post_vs_numpy",
        max_abs_diff(hidden[:, dim:], want_post),
        _FP32_TOLERANCE,
    )
    report_metric(
        self,
        "mtp_target_logits_vs_numpy",
        max_abs_diff(logits, np.stack(want_logits)),
        _FP32_TOLERANCE,
    )
    # A prefill computes the logits of its last row only, but the hidden
    # states of every row.
    cache = self._new_cache()
    out_hidden = []
    with torch.no_grad():
      out = model(
          input_ids=torch.tensor([tokens[:6]], dtype=torch.int32),
          cache_position=torch.arange(6, dtype=torch.int32),
          past_key_values=cache,
          logits_to_keep=1,
          mtp_hidden_out=out_hidden,
      )
    self.assertEqual(tuple(out.logits.shape), (1, 1, fx.config.vocab_size))
    self.assertEqual(tuple(out_hidden[0].shape), (1, 6, 2 * dim))
    self.assertLess(
        max_abs_diff(out_hidden[0][0].numpy(), hidden[:6]),
        _SAME_MATH_TOLERANCE,
    )

  def _verify_and_decodes(self, tokens, num_valid=_WIDTH):
    """A verify pass and the same rows as decodes, after a common prefix."""
    model = main_model()
    verify_cache, decode_cache = self._new_cache(), self._new_cache()
    for cache in (verify_cache, decode_cache):
      run_main(model, cache, tokens[:_PREFIX], start=0)
    rows = tokens[_PREFIX : _PREFIX + num_valid] + [_PAD_TOKEN] * (
        _WIDTH - num_valid
    )
    sink = {}
    logits, hidden = run_main(
        model,
        verify_cache,
        rows,
        start=_PREFIX,
        num_valid=num_valid,
        sink=sink,
        alias_padding_routes=True,
    )
    decodes = []
    for i in range(num_valid):
      row = run_main(model, decode_cache, rows[i : i + 1], start=_PREFIX + i)
      decodes.append((*row, main_states(decode_cache)))
    return (logits, hidden, sink, verify_cache), decodes

  def test_verify_matches_decodes_eager(self):
    tokens = fixture_tokens(_PREFIX + _WIDTH)
    (logits, hidden, sink, cache), decodes = self._verify_and_decodes(tokens)
    self.assertEqual(logits.shape[0], _WIDTH)
    report_metric(
        self,
        "verify4_vs_decode_eager_logits",
        max_abs_diff(logits, np.concatenate([d[0] for d in decodes])),
        _FP32_TOLERANCE,
    )
    report_metric(
        self,
        "verify4_vs_decode_eager_mtp_hidden",
        max_abs_diff(hidden, np.concatenate([d[1] for d in decodes])),
        _FP32_TOLERANCE,
    )
    final = decodes[-1][2]
    self.assertCountEqual(
        final,
        [
            f"kv_cache_{name}"
            for name in "c_0 r_0 c_1 r_1 k_2 v_2 ik_2 c_3 r_3".split()
        ],
    )
    report_metric(
        self,
        "verify4_vs_decode_eager_states",
        worst_state_diff(main_states(cache), final),
        _FP32_TOLERANCE,
    )
    # The states after each row but the last, for every GDP3 block and for
    # nothing else.
    self.assertCountEqual(sink, ["c_0", "r_0", "c_1", "r_1", "c_3", "r_3"])
    worst = 0.0
    for key, states in sink.items():
      self.assertLen(states, _WIDTH - 1)
      for step, state in enumerate(states):
        want = decodes[step][2][f"kv_cache_{key}"]
        self.assertEqual(tuple(state.shape), want.shape)
        worst = max(worst, max_abs_diff(state.numpy(), want))
    report_metric(self, "verify4_vs_decode_eager_vstep", worst, _FP32_TOLERANCE)
    # The states do change from row to row.
    self.assertGreater(
        max_abs_diff(sink["r_0"][0].numpy(), sink["r_0"][1].numpy()), 1e-3
    )
    self.assertGreater(
        max_abs_diff(sink["c_0"][0].numpy(), sink["c_0"][1].numpy()), 1e-3
    )
    # Running the recurrence one row at a time does not change the pass.
    plain_cache = self._new_cache()
    model = main_model()
    run_main(model, plain_cache, tokens[:_PREFIX], start=0)
    plain_logits, plain_hidden = run_main(
        model, plain_cache, tokens[_PREFIX:], start=_PREFIX
    )
    report_metric(
        self,
        "verify4_stepwise_vs_chunk",
        max(
            max_abs_diff(logits, plain_logits),
            max_abs_diff(hidden, plain_hidden),
            worst_state_diff(main_states(cache), main_states(plain_cache)),
        ),
        _SAME_MATH_TOLERANCE,
    )

  def test_rollback_after_partial_acceptance(self):
    model = main_model()
    tail = 5
    tokens = fixture_tokens(_PREFIX + _WIDTH + tail)
    # The rows of the pass after the kept ones are rejected drafts: other
    # tokens than the ones that follow.
    drafts = fixture_tokens(_WIDTH, seed=29)
    for num_valid, kept in ((4, 1), (4, 2), (4, 3), (2, 1), (2, 2)):
      with self.subTest(num_valid=num_valid, kept=kept):
        truth = tokens[: _PREFIX + kept] + tokens[_PREFIX + _WIDTH :]
        self.assertLen(truth, _PREFIX + kept + tail)
        # Pure decode of the kept rows and what follows them.
        cache = self._new_cache()
        run_main(model, cache, truth[:_PREFIX], start=0)
        want = [
            run_main(model, cache, truth[i : i + 1], start=i)
            for i in range(_PREFIX, len(truth))
        ]
        want_states = main_states(cache)

        # A pass whose first `kept` rows are kept: restore the states after
        # them, then go on. The DSA states are left as the pass wrote them.
        cache = self._new_cache()
        run_main(model, cache, truth[:_PREFIX], start=0)
        before = dsa_slots(main_states(cache), 0, _PREFIX)
        self.assertCountEqual(
            before, ["kv_cache_k_2", "kv_cache_v_2", "kv_cache_ik_2"]
        )
        self.assertGreater(
            float(np.abs(before["kv_cache_k_2"][:, :, 0]).max()), 1e-3
        )
        rows = (
            truth[_PREFIX : _PREFIX + kept]
            + drafts[kept:num_valid]
            + [_PAD_TOKEN] * (_WIDTH - num_valid)
        )
        sink = {}
        logits, hidden = run_main(
            model,
            cache,
            rows,
            start=_PREFIX,
            num_valid=num_valid,
            sink=sink,
            alias_padding_routes=True,
        )
        # No row of the pass, valid, rejected or padding (position 0), writes
        # a slot of the context before the pass: not even slot 0.
        after = dsa_slots(main_states(cache), 0, _PREFIX)
        for name, value in before.items():
          self.assertTrue(np.array_equal(after[name], value), name)
        kept_rows = want[:kept]
        errors = [
            max_abs_diff(
                logits[:kept], np.concatenate([w[0] for w in kept_rows])
            ),
            max_abs_diff(
                hidden[:kept], np.concatenate([w[1] for w in kept_rows])
            ),
        ]
        if kept < _WIDTH:
          roll_back(cache, sink, kept)
        position = _PREFIX + kept
        # First another pass of drafts that are all rejected but the first row,
        # then decodes.
        next_rows = [truth[position]] + drafts[1:]
        sink = {}
        logits, hidden = run_main(
            model, cache, next_rows, start=position, sink=sink
        )
        errors.append(max_abs_diff(logits[:1], want[kept][0]))
        errors.append(max_abs_diff(hidden[:1], want[kept][1]))
        roll_back(cache, sink, 1)
        for i in range(position + 1, len(truth)):
          got = run_main(model, cache, truth[i : i + 1], start=i)
          errors.append(max_abs_diff(got[0], want[i - _PREFIX][0]))
          errors.append(max_abs_diff(got[1], want[i - _PREFIX][1]))
        errors.append(
            worst_state_diff(main_states(cache), want_states, kinds=("c", "r"))
        )
        # The DSA rows of the kept context are those of the pure decode; the
        # rows past it are stale and never read.
        got_states = main_states(cache)
        end = len(truth)
        errors.append(
            max(
                max_abs_diff(
                    got_states["kv_cache_k_2"][:, :, :end],
                    want_states["kv_cache_k_2"][:, :, :end],
                ),
                max_abs_diff(
                    got_states["kv_cache_ik_2"][:, :end],
                    want_states["kv_cache_ik_2"][:, :end],
                ),
            )
        )
        name = f"rollback_valid{num_valid}_kept{kept}"
        report_metric(self, name, max(errors), _FP32_TOLERANCE)

    # Without the rollback the rejected rows stay in the GDP3 states.
    cache = self._new_cache()
    run_main(model, cache, tokens[:_PREFIX], start=0)
    run_main(model, cache, [tokens[_PREFIX]] + drafts[1:], start=_PREFIX)
    following = tokens[_PREFIX + _WIDTH : _PREFIX + _WIDTH + 1]
    got = run_main(model, cache, following, start=_PREFIX + 1)
    cache = self._new_cache()
    run_main(model, cache, tokens[: _PREFIX + 1], start=0)
    want = run_main(model, cache, following, start=_PREFIX + 1)
    self.assertGreater(max_abs_diff(got[0], want[0]), 100 * _FP32_TOLERANCE)

  def test_padding_rows_alias_routes(self):
    fx = fixture()
    model = main_model()
    tokens = fixture_tokens(_PREFIX + 2)
    rows = tokens[_PREFIX:] + [_PAD_TOKEN, _PAD_TOKEN]
    results = {}
    original = model.ops
    try:
      for alias in (False, True):
        model.ops = _RecordingOps()
        cache = self._new_cache()
        run_main(model, cache, tokens[:_PREFIX], start=0)
        del model.ops.routes[:]
        logits, hidden = run_main(
            model,
            cache,
            rows,
            start=_PREFIX,
            num_valid=2,
            sink={},
            alias_padding_routes=alias,
        )
        results[alias] = (
            logits,
            hidden,
            main_states(cache),
            list(model.ops.routes),
        )
        # One row has no padding: the option changes nothing.
        del model.ops.routes[:]
        single = run_main(
            model,
            cache,
            tokens[:1],
            start=_PREFIX + 2,
            alias_padding_routes=alias,
        )
        results[alias] += (single, list(model.ops.routes))
    finally:
      model.ops = original
    plain, aliased = results[False], results[True]
    # Valid rows are bit-identical, and so are the GDP3 states, which padding
    # rows leave alone.
    np.testing.assert_array_equal(aliased[0][:2], plain[0][:2])
    np.testing.assert_array_equal(aliased[1][:2], plain[1][:2])
    for name, value in plain[2].items():
      if name.split("_")[2] in ("c", "r"):
        np.testing.assert_array_equal(aliased[2][name], value, err_msg=name)
    np.testing.assert_array_equal(aliased[4][0], plain[4][0])
    self.assertLen(plain[3], 2)  # One MoE call per MoE block.
    self.assertLen(aliased[3], 2)
    top_k = fx.config.moe_top_k
    for (plain_indices, plain_weights), (indices, weights) in zip(
        plain[3], aliased[3]
    ):
      self.assertEqual(indices.shape, (1, 4, top_k))
      np.testing.assert_array_equal(indices[0, :2], plain_indices[0, :2])
      np.testing.assert_array_equal(weights[0, :2], plain_weights[0, :2])
      # Padding rows take the experts of row 0, with zero weights.
      for row in (2, 3):
        np.testing.assert_array_equal(indices[0, row], indices[0, 0])
        np.testing.assert_array_equal(weights[0, row], 0.0)
        self.assertGreater(plain_weights[0, row].min(), 0.0)
      # Unaliased, the stale rows route on their own.
      self.assertFalse(
          np.array_equal(plain_indices[0, 2], plain_indices[0, 0])
          and np.array_equal(plain_indices[0, 3], plain_indices[0, 0])
      )
    for (plain_indices, plain_weights), (indices, weights) in zip(
        plain[5], aliased[5]
    ):
      np.testing.assert_array_equal(indices, plain_indices)
      np.testing.assert_array_equal(weights, plain_weights)
    # The function itself.
    indices = torch.tensor([[[1, 2], [3, 4], [5, 6]]], dtype=torch.int32)
    weights = torch.tensor([[[0.5, 0.5], [0.25, 0.75], [0.1, 0.9]]])
    valid = torch.tensor([[True, True, False]])
    got_indices, got_weights = modeling.route_padding_rows_to_first(
        indices, weights, valid
    )
    self.assertEqual(got_indices.tolist(), [[[1, 2], [3, 4], [1, 2]]])
    self.assertEqual(
        got_weights.tolist(), [[[0.5, 0.5], [0.25, 0.75], [0.0, 0.0]]]
    )
    self.assertIs(
        mtp_modeling.alias_padding_routes, modeling.route_padding_rows_to_first
    )


# ------------------------------------------------------------------------------
# Target side: long contexts and the export options.
# ------------------------------------------------------------------------------


def fixture_config_copy() -> config_lib.NemoChonkConfig:
  return extension_lib.load_nemochonk_config(fixture().directory)


class MtpContextTest(parameterized.TestCase):

  def _dry_run(self, **kwargs) -> dict[str, Any]:
    return export_main.run_export(
        input_dir=fixture().directory,
        output_dir=os.path.join(base.new_tmpdir(), "out"),
        dry_run=True,
        **kwargs,
    )

  def test_resolve_max_num_tokens_with_verify_rows(self):
    resolve = export_main.resolve_max_num_tokens
    # A context needs the rows of the widest signature as spare cache rows.
    self.assertEqual(resolve(32, [2], None, extra_rows=[4]), 28)
    self.assertEqual(resolve(32, [8], None, extra_rows=[2, 4]), 24)
    self.assertEqual(resolve(32, [2], 28, extra_rows=[4]), 28)
    self.assertEqual(resolve(32, [2], 5, extra_rows=[4]), 5)
    self.assertEqual(resolve(32, [8], None, extra_rows=()), 24)
    self.assertEqual(resolve(32, [8], None), 24)
    with self.assertRaisesRegex(ValueError, "may be at most 28"):
      resolve(32, [2], 29, extra_rows=[4])
    with self.assertRaisesRegex(ValueError, "rows of the widest signature"):
      resolve(32, [2], 30, extra_rows=[4])
    with self.assertRaisesRegex(ValueError, "must exceed the rows"):
      resolve(4, [2], None, extra_rows=[4])
    with self.assertRaisesRegex(ValueError, "longest prefill length"):
      resolve(8, [8], None, extra_rows=[4])
    with self.assertRaisesRegex(ValueError, "must be positive"):
      resolve(32, [2], 0, extra_rows=[4])
    # The export honors them.
    report = self._dry_run(
        prefill_lengths=[2], cache_length=32, export_mtp=True
    )
    self.assertEqual(report["max_num_tokens"], 28)
    self.assertEqual(report["mtp"]["verify_widths"], [4])
    plan = {row["setting"]: row["value"] for row in report["plan"]}
    self.assertEqual(plan["llm_metadata_max_num_tokens_override"], "28")
    with self.assertRaisesRegex(ValueError, "may be at most 28"):
      self._dry_run(
          prefill_lengths=[2],
          cache_length=32,
          export_mtp=True,
          max_num_tokens=29,
      )
    # A verify pass checks at most `depth` drafts.
    for bad in ([5], [1], [9], [4, 6], []):
      with self.assertRaises(ValueError, msg=str(bad)):
        self._dry_run(
            prefill_lengths=[8],
            cache_length=32,
            export_mtp=True,
            verify_widths=bad,
        )
    with self.assertRaisesRegex(ValueError, "export_mtp"):
      self._dry_run(prefill_lengths=[8], cache_length=32, verify_widths=[4])
    cfg = fixture().config
    resolve_widths = mtp_exportable.resolve_verify_widths
    self.assertEqual(resolve_widths(None, cfg), [4])
    self.assertEqual(resolve_widths([4, 2, 2], cfg), [2, 4])
    with self.assertRaisesRegex(ValueError, "depth"):
      resolve_widths([5], cfg)
    shallow = mtp_params()
    shallow["mtp"]["depth"] = 1
    self.assertEqual(
        resolve_widths(None, config_lib.NemoChonkConfig.from_params(shallow)),
        [2],
    )
    # A checkpoint without a supported MTP head has no target side.
    params = mtp_params()
    params["mtp"]["norm_strategy"] = "eagle"
    with self.assertRaisesRegex(NotImplementedError, "norm_strategy"):
      resolve_widths(None, config_lib.NemoChonkConfig.from_params(params))

  def test_long_context_plan(self):
    cfg = fixture().config
    self.assertEqual(sum(b.is_dsa for b in cfg.blocks), 1)
    # Per position and DSA block: a key and a value row per key/value head
    # and an index key row.
    values = 2 * cfg.n_kv_heads * cfg.head_dim + cfg.dsa_index_dim
    per_token = {
        "fp32": 4 * values,
        "fp16": 2 * values,
        "int8_rows": values + 4 * (2 * cfg.n_kv_heads + 1),
    }
    self.assertEqual(per_token, {"fp32": 192, "fp16": 96, "int8_rows": 60})
    limit = mtp_exportable.ATTENTION_MASK_AUTO_LIMIT_BYTES
    self.assertEqual(limit, 64 << 20)
    for cache_length in (32768, 131072, 1048576):
      with self.subTest(cache_length=cache_length):
        report = self._dry_run(
            prefill_lengths=[128, 512],
            cache_length=cache_length,
            export_mtp=True,
        )
        self.assertNotIn("litertlm_path", report)
        self.assertEmpty(report["preflight"]["problems"])
        self.assertEqual(report["max_num_tokens"], cache_length - 512)
        self.assertEqual(
            report["kv_cache_bytes"],
            {
                "cache_length": cache_length,
                "dsa_blocks": 1,
                "bytes_per_token": per_token,
                "bytes": {k: v * cache_length for k, v in per_token.items()},
            },
        )
        # The widest signature is the 512-row prefill.
        mask_bytes = 4 * 512 * cache_length
        self.assertEqual(
            report["attention_mask_input"],
            {
                "policy": "auto",
                "kept": mask_bytes <= limit,
                "bytes": mask_bytes,
            },
        )
        self.assertEqual(report["runtime_limit_warnings"], [])
        plan = {row["setting"]: row["value"] for row in report["plan"]}
        self.assertEqual(plan["cache_length"], str(cache_length))
        self.assertEqual(plan["prefill_lengths"], "[128, 512]")
        self.assertEqual(plan["export_mtp"], "True")
        self.assertEqual(plan["verify_widths"], "[4]")
        self.assertEqual(plan["alias_padding_routes"], "True")
        self.assertEqual(
            plan.get("attention_mask_input"),
            None if mask_bytes <= limit else "'omit'",
        )
        self.assertEqual(
            report["mtp"],
            {
                "verify_widths": [4],
                "mtp_hidden_width": 2 * cfg.dim,
                "alias_padding_routes": True,
                "vstep_outputs": {"verify_4": 18},
                "drafter_command": report["mtp"]["drafter_command"],
            },
        )
        self.assertRegex(
            report["mtp"]["drafter_command"],
            r"^export_nemochonk_mtp_main --input_dir=\S+ --litertlm=\S+"
            r"model\.litertlm --output_litertlm=\S+model\.litertlm$",
        )
    # The policy can be forced either way.
    kept = self._dry_run(
        prefill_lengths=[128, 512],
        cache_length=1048576,
        attention_mask_input="keep",
    )
    self.assertTrue(kept["attention_mask_input"]["kept"])
    self.assertNotIn(
        "attention_mask_input", {row["setting"] for row in kept["plan"]}
    )
    omitted = self._dry_run(
        prefill_lengths=[8], cache_length=32, attention_mask_input="omit"
    )
    self.assertEqual(
        omitted["attention_mask_input"],
        {"policy": "omit", "kept": False, "bytes": 4 * 8 * 32},
    )
    with self.assertRaisesRegex(ValueError, "attention_mask_input"):
      self._dry_run(
          prefill_lengths=[8], cache_length=32, attention_mask_input="drop"
      )

  def test_dsa_topk_limits(self):
    cfg = fixture().config
    checkpoint_topk = cfg.dsa_topk
    self.assertEqual(checkpoint_topk, 16)
    for bad in (0, checkpoint_topk + 1, -1, True, 2.0):
      with self.assertRaisesRegex(ValueError, "dsa_topk", msg=str(bad)):
        self._dry_run(prefill_lengths=[8], cache_length=32, dsa_topk=bad)
    for topk in (1, 8, checkpoint_topk):
      report = self._dry_run(
          prefill_lengths=[8], cache_length=32, dsa_topk=topk
      )
      plan = {row["setting"]: row["value"] for row in report["plan"]}
      self.assertEqual(plan["dsa_topk"], str(topk))
      self.assertEmpty(report["preflight"]["problems"])
    capped = fixture_config_copy()
    self.assertIs(mtp_exportable.apply_dsa_topk(capped, 8), capped)
    self.assertEqual(capped.dsa_topk, 8)
    self.assertEqual(fixture().config.dsa_topk, checkpoint_topk)
    self.assertEqual(mtp_exportable.apply_dsa_topk(capped, None).dsa_topk, 8)
    # The extension applies the cap to the config the graph is built from.
    extension = mtp_exportable.NemoChonkMtpExtension()
    view = base.stage_view(fixture().params)

    class _ExportConfig:
      weights_dir = fixture().directory
      extra_kwargs = {"dsa_topk": 4}

    self.assertEqual(extension.load_config(view, _ExportConfig()).dsa_topk, 4)
    _ExportConfig.extra_kwargs = {"dsa_topk": 99}
    with self.assertRaisesRegex(ValueError, "dsa_topk"):
      extension.load_config(view, _ExportConfig())
    # The cap is checked against the checkpoint whatever blocks are exported.
    self._dry_run(
        prefill_lengths=[8], cache_length=32, max_blocks=2, dsa_topk=4
    )
    with self.assertRaisesRegex(ValueError, "dsa_topk"):
      self._dry_run(
          prefill_lengths=[8], cache_length=32, max_blocks=2, dsa_topk=17
      )

    # Settings beyond the limits of the runtime's kernels are reported, not
    # rejected.
    self.assertEqual(export_main.RUNTIME_MAX_DSA_TOPK, 2048)
    self.assertEqual(export_main.RUNTIME_MAX_CACHE_LENGTH, 1 << 24)
    self.assertEqual(export_main.runtime_limit_warnings(cfg, 1 << 24), [])
    params = mtp_params()
    params["dsa"]["topk"] = 2049
    wide = config_lib.NemoChonkConfig.from_params(params)
    warnings = export_main.runtime_limit_warnings(wide, (1 << 24) + 1)
    self.assertLen(warnings, 2)
    self.assertRegex(warnings[0], r"cache_length \(16777217\)")
    self.assertRegex(warnings[1], r"dsa\.topk \(2049\)")
    params["dsa"]["topk"] = 2048
    self.assertEqual(
        export_main.runtime_limit_warnings(
            config_lib.NemoChonkConfig.from_params(params), 1 << 24
        ),
        [],
    )
    report = self._dry_run(prefill_lengths=[8], cache_length=(1 << 24) + 8)
    self.assertLen(report["runtime_limit_warnings"], 1)
    self.assertEqual(report["max_num_tokens"], 1 << 24)
    # Without DSA blocks there are no limits to exceed.
    self.assertEqual(
        self._dry_run(
            prefill_lengths=[8], cache_length=(1 << 24) + 8, max_blocks=2
        )["runtime_limit_warnings"],
        [],
    )


# ------------------------------------------------------------------------------
# Target side: the exported graph.
# ------------------------------------------------------------------------------

_PREFILLS = (8, 24)
_VERIFY_WIDTHS = (2, 4)
_CACHE_LENGTH = 64


@functools.cache
def target_export() -> dict[str, Any]:
  """The fixture's main model with the MTP target side, runnable on CPU."""
  fx = fixture()
  plan, output_dir = base.export_fixture(
      fx,
      model_extension=mtp_exportable.NemoChonkMtpExtension(),
      prefill_lengths=list(_PREFILLS),
      cache_length=_CACHE_LENGTH,
      moe_implementation="decomposed",
      bundle_litert_lm=False,
      export_mtp=True,
      verify_widths=list(_VERIFY_WIDTHS),
  )
  tflite_path = plan.artifacts.prefill_decode_model_path
  return {
      "plan": plan,
      "output_dir": output_dir,
      "tflite_path": tflite_path,
      "model_t": verify.load_model(tflite_path),
      "cfg": extension_lib.load_nemochonk_config(fx.directory),
  }


@functools.cache
def target_bundle() -> dict[str, Any]:
  """The deploy export of the fixture with the MTP target side."""
  fx = fixture()
  output_dir = os.path.join(base.new_tmpdir(), "out")
  report = export_main.run_export(
      input_dir=fx.directory,
      output_dir=output_dir,
      prefill_lengths=[8],
      cache_length=_CACHE_LENGTH,
      export_mtp=True,
      attention_mask_input="omit",
  )
  litertlm = os.path.join(output_dir, "model.litertlm")
  return {
      "report": report,
      "litertlm": litertlm,
      "cfg": extension_lib.load_nemochonk_config(
          fx.directory, options={"moe_implementation": "custom_op"}
      ),
      "model_t": verify.load_model(verify.read_prefill_decode_model(litertlm)),
  }


def signature_io(model_t, key: str):
  """`(inputs, outputs)` of a signature: name -> (shape, tensor type)."""
  sig = next(s for s in model_t.signatureDefs if s.signatureKey == key.encode())
  tensors = model_t.subgraphs[sig.subgraphIndex].tensors
  describe = lambda entries: {
      e.name.decode(): (
          [int(d) for d in tensors[e.tensorIndex].shape],
          tensors[e.tensorIndex].type,
      )
      for e in entries
  }
  return describe(sig.inputs), describe(sig.outputs)


def marker_counts(model_t, key: str) -> dict[str, int]:
  counts = {}
  for marker in verify.marker_ops(model_t, key):
    counts[marker.name] = counts.get(marker.name, 0) + 1
  return counts


def new_target_runner() -> base.TfliteRunner:
  return base.TfliteRunner(target_export()["tflite_path"])


def runner_states(
    runner, kinds=("c", "r", "k", "v", "ik")
) -> dict[str, np.ndarray]:
  """The model states a runner holds (not the per-row ones)."""
  return {
      name: value
      for name, value in runner.states.items()
      if name.startswith("kv_cache_")
      and not name.startswith("kv_cache_vstep")
      and name.split("_")[2] in kinds
  }


def run_as_runtime(runner, signature: str, tokens, start: int) -> np.ndarray:
  """Feeds a pass of `len(tokens)` valid rows exactly as the runtime does.

  The rows the signature has past the tokens are padding rows: the pad token
  at position 0 under a fully masked mask row. The param tensor holds the
  start, the end and the number of valid slots after the pass; `mask` is the
  causal mask of the valid rows. (`TfliteRunner.run` leaves the mask and the
  third element of the param tensor zero.)

  Args:
    runner: A `TfliteRunner`; its states are fed and updated.
    signature: `decode`, `prefill_{P}` or `verify_{W}`.
    tokens: The valid rows, at most the rows of the signature.
    start: Position of the first row.

  Returns:
    The logits.
  """
  rows = mtp_exportable.signature_rows(signature)
  num_valid = len(tokens)
  assert 1 <= num_valid <= rows, (signature, num_valid)
  end = start + num_valid
  signature_runner = runner.interpreter.get_signature_runner(signature)
  feed = {}
  for name, detail in signature_runner.get_input_details().items():
    shape, dtype = tuple(detail["shape"]), detail["dtype"]
    if name == "tokens":
      padding = [_PAD_TOKEN] * (rows - num_valid)
      value = np.array([list(tokens) + padding], dtype=dtype)
    elif name == "input_pos":
      positions = list(range(start, end)) + [0] * (rows - num_valid)
      value = np.array(positions, dtype=dtype)
    elif name == "param_tensor":
      value = np.zeros(shape, dtype=dtype)
      value.reshape(-1)[:3] = (start, end, end)
    elif name == "mask":
      value = np.full(shape, np.finfo(np.float32).min, dtype=dtype)
      for row in range(num_valid):
        value[0, 0, row, : start + row + 1] = 0
    else:
      assert name.startswith("kv_cache_"), name
      value = runner.states.get(name, np.zeros(shape, dtype=dtype))
    assert value.shape == shape, (name, value.shape, shape)
    feed[name] = value
  outputs = signature_runner(**feed)
  for name, value in outputs.items():
    if name != "logits":
      runner.states[name] = np.array(value)
  return np.array(outputs["logits"])


class MtpTargetExportTest(parameterized.TestCase):

  def test_signatures_and_tensor_contract(self):
    export = target_export()
    model_t, cfg = export["model_t"], export["cfg"]
    dim, vocab = cfg.dim, cfg.vocab_size
    f32, i32 = schema.TensorType.FLOAT32, schema.TensorType.INT32
    self.assertEqual(
        sorted(verify.signature_keys(model_t)),
        ["decode", "prefill_24", "prefill_8", "verify_2", "verify_4"],
    )
    self.assertEqual(mtp_exportable.verify_signature_widths(model_t), [2, 4])
    self.assertEqual(
        mtp_exportable.check_main_mtp_contract(
            model_t,
            cfg,
            _VERIFY_WIDTHS,
            _PREFILLS,
            moe_implementation="decomposed",
        ),
        [],
    )
    kwargs = export["plan"].export_kwargs
    self.assertTrue(kwargs["export_mtp"])
    self.assertEqual(kwargs["verify_widths"], [2, 4])
    self.assertTrue(kwargs["apply_gpu_composites"])

    states = extension_lib.state_tensor_names(cfg)
    decode_inputs, decode_outputs = signature_io(model_t, "decode")
    self.assertCountEqual(
        decode_inputs, ["tokens", "input_pos", "param_tensor", "mask", *states]
    )
    self.assertCountEqual(decode_outputs, ["logits", "mtp_hidden", *states])
    for key, rows in (
        ("decode", 1),
        ("prefill_8", 8),
        ("prefill_24", 24),
        ("verify_2", 2),
        ("verify_4", 4),
    ):
      inputs, outputs = signature_io(model_t, key)
      # Every row's hidden states, in every signature.
      self.assertEqual(outputs["mtp_hidden"], ([1, rows, 2 * dim], f32), key)
      self.assertEqual(inputs["tokens"], ([1, rows], i32), key)
      self.assertEqual(inputs["input_pos"], ([rows], i32), key)
      self.assertEqual(inputs["mask"], ([1, 1, rows, _CACHE_LENGTH], f32), key)
      self.assertEqual(inputs["param_tensor"], ([1, 1, 1, 7], i32), key)
      vstep = sorted(n for n in outputs if n.startswith("kv_cache_vstep"))
      if not key.startswith("verify_"):
        self.assertEmpty(vstep, key)
        continue
      # A verify pass takes what decode takes and returns every row's logits.
      self.assertCountEqual(inputs, decode_inputs, key)
      self.assertEqual(outputs["logits"], ([1, rows, vocab], f32), key)
      # The states after each row but the last of the three GDP3 blocks.
      want_vstep = []
      for t in range(rows - 1):
        for kind in ("c", "r"):
          for j in (0, 1, 3):
            want_vstep.append(f"kv_cache_vstep{t}_{kind}_{j}")
      self.assertEqual(vstep, sorted(want_vstep))
      self.assertLen(vstep, 6 * (rows - 1))
      for name in vstep:
        state = "kv_cache_" + name.split("_", 3)[3]
        self.assertEqual(outputs[name], inputs[state], name)
        self.assertEqual(outputs[name], outputs[state], name)
      self.assertCountEqual(mtp_exportable.vstep_output_names(cfg, rows), vstep)
    self.assertLen(
        [n for n in signature_io(model_t, "verify_4")[1] if "vstep" in n], 18
    )
    # One GDP3 recurrence per row in a verify pass; the other marker ops are
    # the model's.
    for key, recurrences in (
        ("decode", 3),
        ("prefill_8", 3),
        ("verify_2", 6),
        ("verify_4", 12),
    ):
      counts = marker_counts(model_t, key)
      self.assertEqual(counts["odml.gdp3_block"], recurrences, key)
      self.assertEqual(counts["odml.short_conv_step"], 3, key)
      self.assertEqual(counts["odml.dsa_indexer"], 1, key)
      self.assertEqual(counts["odml.cache_update"], 1, key)
      self.assertEqual(counts["TOPK_V2"], 2, key)
    # The structural checker of the plain export accepts the prefill and
    # decode signatures as they are, and reports the verify signatures only
    # for what it does not know about them.
    problems = verify.check_graph(model_t, cfg, moe_implementation="decomposed")
    self.assertNotEmpty(problems)
    pattern = export_main.VERIFY_SIGNATURE_PROBLEM
    for problem in problems:
      self.assertRegex(problem, r"^\[verify_[24]\] ")
      self.assertRegex(problem, pattern)
    for kept in (
        "[decode] marker 3 is 'a', expected 'b' (5 markers, expected 5).",
        "[verify_4] state inputs are [], expected ['kv_cache_c_0'].",
        "[verify_4] state 'kv_cache_c_0' changes shape.",
        "[verify_4] 'logits' is not FLOAT32.",
        "[prefill_8] 3 markers, expected 4.",
        "signatures are ['decode'], expected ['decode', 'prefill_8'].",
    ):
      self.assertIsNone(pattern.match(kept), kept)

    # The contract check reports a graph that breaks it.
    check = lambda model, widths=_VERIFY_WIDTHS, prefills=_PREFILLS: (
        mtp_exportable.check_main_mtp_contract(
            model, cfg, widths, prefills, moe_implementation="decomposed"
        )
    )
    self.assertNotEmpty(check(model_t, widths=(4,)))
    self.assertNotEmpty(check(model_t, prefills=(8,)))
    self.assertNotEmpty(
        mtp_exportable.check_main_mtp_contract(
            model_t, cfg, _VERIFY_WIDTHS, _PREFILLS
        )
    )
    with open(export["tflite_path"], "rb") as f:
      model_bytes = f.read()

    def mutated(mutate):
      model = schema.ModelT.InitFromPackedBuf(model_bytes, 0)
      sigs = {s.signatureKey.decode(): s for s in model.signatureDefs}
      mutate(model, sigs)
      return check(model)

    def find(entries, name):
      return next(e for e in entries if e.name == name.encode())

    def drop_output(key, name):
      def mutate(model, sigs):
        del model
        sigs[key].outputs.remove(find(sigs[key].outputs, name))

      return mutate

    def rename_output(key, name, new_name):
      def mutate(model, sigs):
        del model
        find(sigs[key].outputs, name).name = new_name.encode()

      return mutate

    def reshape_output(key, name, shape):
      def mutate(model, sigs):
        subgraph = model.subgraphs[sigs[key].subgraphIndex]
        index = find(sigs[key].outputs, name).tensorIndex
        subgraph.tensors[index].shape = shape

      return mutate

    def drop_input(key, name):
      def mutate(model, sigs):
        del model
        sigs[key].inputs.remove(find(sigs[key].inputs, name))

      return mutate

    for message, mutate in (
        ("no 'mtp_hidden'", drop_output("decode", "mtp_hidden")),
        ("no 'mtp_hidden'", drop_output("prefill_24", "mtp_hidden")),
        ("'mtp_hidden' has shape",
         reshape_output("verify_4", "mtp_hidden", [1, 4, dim])),
        ("per-row states",
         drop_output("verify_4", "kv_cache_vstep1_r_3")),
        ("per-row states",
         rename_output("verify_4", "kv_cache_vstep2_c_0",
                       "kv_cache_vstep3_c_0")),
        ("per-row states",
         rename_output("prefill_8", "mtp_hidden", "kv_cache_vstep0_c_0")),
        ("its state has shape",
         reshape_output("verify_2", "kv_cache_vstep0_r_0", [1, 2, 8, 8])),
        ("'logits' has shape",
         reshape_output("verify_4", "logits", [1, 1, vocab])),
        ("inputs are", drop_input("verify_4", "param_tensor")),
        ("state outputs are", drop_output("verify_2", "kv_cache_ik_2")),
        ("named like a ring buffer",
         lambda model, sigs: setattr(
             find(sigs["decode"].inputs, "kv_cache_c_0"),
             "name",
             b"kv_cache_ring_0",
         )),
    ):  # pyformat: disable
      problems = mutated(mutate)
      self.assertTrue(
          any(message in problem for problem in problems), (message, problems)
      )

  def _prefix_tokens(self):
    return fixture_tokens(_PREFIX + _WIDTH + 4, seed=31)

  def test_verify4_matches_four_decodes_tflite(self):
    tokens = self._prefix_tokens()
    verifier, decoder = new_target_runner(), new_target_runner()
    for runner in (verifier, decoder):
      runner.run("prefill_8", tokens[:_PREFIX], start=0)
    logits = verifier.run(
        "verify_4", tokens[_PREFIX : _PREFIX + _WIDTH], start=_PREFIX
    )
    self.assertEqual(logits.shape, (1, _WIDTH, fixture().config.vocab_size))
    hidden = verifier.states["mtp_hidden"]
    want_logits, want_hidden = [], []
    for i in range(_PREFIX, _PREFIX + _WIDTH):
      want_logits.append(decoder.run("decode", tokens[i : i + 1], start=i))
      want_hidden.append(decoder.states["mtp_hidden"])
    want_logits = np.concatenate(want_logits, axis=1)
    self.assertGreater(float(np.abs(want_logits).max()), 0.05)
    report_metric(
        self,
        "verify4_vs_decode_logits",
        max_abs_diff(logits, want_logits),
        _FP32_TOLERANCE,
    )
    report_metric(
        self,
        "verify4_vs_decode_mtp_hidden",
        max_abs_diff(hidden, np.concatenate(want_hidden, axis=1)),
        _FP32_TOLERANCE,
    )
    want_states = runner_states(decoder)
    self.assertLen(want_states, 9)
    for kind in ("c", "r", "k", "v", "ik"):
      report_metric(
          self,
          f"verify4_vs_decode_states_{kind}",
          worst_state_diff(verifier.states, want_states, kinds=(kind,)),
          _FP32_TOLERANCE,
      )
    # The graph is the eager model.
    model = main_model()
    cache = modeling.create_cache(fixture().config, _CACHE_LENGTH)
    run_main(model, cache, tokens[:_PREFIX], start=0)
    eager_logits, eager_hidden = run_main(
        model, cache, tokens[_PREFIX : _PREFIX + _WIDTH], start=_PREFIX
    )
    report_metric(
        self,
        "verify4_vs_eager_logits",
        max_abs_diff(logits[0], eager_logits),
        _FP32_TOLERANCE,
    )
    report_metric(
        self,
        "verify4_vs_eager_mtp_hidden",
        max_abs_diff(hidden[0], eager_hidden),
        _FP32_TOLERANCE,
    )
    # A pass with padding rows: the valid rows are the decodes' rows, and the
    # GDP3 states are those after the valid rows.
    padded, decoder = new_target_runner(), new_target_runner()
    for runner in (padded, decoder):
      runner.run("prefill_8", tokens[:_PREFIX], start=0)
    rows = tokens[_PREFIX : _PREFIX + 2] + [_PAD_TOKEN, _PAD_TOKEN]
    logits = padded.run("verify_4", rows, start=_PREFIX, num_valid=2)
    want = [
        decoder.run("decode", tokens[i : i + 1], start=i)
        for i in (_PREFIX, _PREFIX + 1)
    ]
    report_metric(
        self,
        "verify4_padded_vs_decode",
        max(
            max_abs_diff(logits[:, :2], np.concatenate(want, axis=1)),
            worst_state_diff(
                padded.states, runner_states(decoder, kinds=("c", "r"))
            ),
        ),
        _FP32_TOLERANCE,
    )
    # The narrower verify signature does the same.
    narrow = new_target_runner()
    narrow.run("prefill_8", tokens[:_PREFIX], start=0)
    report_metric(
        self,
        "verify2_vs_decode",
        max_abs_diff(
            narrow.run(
                "verify_2", tokens[_PREFIX : _PREFIX + 2], start=_PREFIX
            ),
            np.concatenate(want, axis=1),
        ),
        _FP32_TOLERANCE,
    )

  def test_vstep_states_match_decode_states_tflite(self):
    tokens = self._prefix_tokens()
    drafts = fixture_tokens(_WIDTH, seed=37)
    verifier, decoder = new_target_runner(), new_target_runner()
    for runner in (verifier, decoder):
      runner.run("prefill_8", tokens[:_PREFIX], start=0)
    verifier.run("verify_4", tokens[_PREFIX : _PREFIX + _WIDTH], start=_PREFIX)
    worst = {"c": 0.0, "r": 0.0}
    changes = 0.0
    previous = None
    for step in range(_WIDTH - 1):
      position = _PREFIX + step
      decoder.run("decode", tokens[position : position + 1], start=position)
      want = runner_states(decoder, kinds=("c", "r"))
      self.assertLen(want, 6)
      for name, value in want.items():
        kind = name.split("_")[2]
        vstep = verifier.states[
            name.replace("kv_cache_", f"kv_cache_vstep{step}_")
        ]
        self.assertEqual(vstep.shape, value.shape)
        worst[kind] = max(worst[kind], max_abs_diff(vstep, value))
      if previous is not None:
        changes = max(changes, worst_state_diff(previous, want))
      previous = {name: value.copy() for name, value in want.items()}
    report_metric(self, "vstep_vs_decode_states_c", worst["c"], _FP32_TOLERANCE)
    report_metric(self, "vstep_vs_decode_states_r", worst["r"], _FP32_TOLERANCE)
    self.assertGreater(changes, 1e-3)

    # Rolling back through the graph: keep `kept` rows of a pass of drafts,
    # restore the states after them, and go on as if only they had run.
    for kept in (1, 2, 3):
      truth = tokens[: _PREFIX + kept] + tokens[_PREFIX + _WIDTH :]
      reference = new_target_runner()
      reference.run("prefill_8", truth[:_PREFIX], start=0)
      want = [
          reference.run("decode", truth[i : i + 1], start=i)
          for i in range(_PREFIX, len(truth))
      ]
      runner = new_target_runner()
      runner.run("prefill_8", truth[:_PREFIX], start=0)
      rows = truth[_PREFIX : _PREFIX + kept] + drafts[kept:]
      logits = runner.run("verify_4", rows, start=_PREFIX)
      errors = [
          max_abs_diff(logits[:, :kept], np.concatenate(want[:kept], axis=1))
      ]
      for name in list(runner_states(runner, kinds=("c", "r"))):
        runner.states[name] = runner.states[
            name.replace("kv_cache_", f"kv_cache_vstep{kept - 1}_")
        ]
      for i in range(_PREFIX + kept, len(truth)):
        got = runner.run("decode", truth[i : i + 1], start=i)
        errors.append(max_abs_diff(got, want[i - _PREFIX]))
      report_metric(
          self, f"rollback_tflite_kept{kept}", max(errors), _FP32_TOLERANCE
      )

  def test_padded_verify_rows_keep_dsa_slots_tflite(self):
    tokens = fixture_tokens(_PREFIX + _WIDTH + 3, seed=41)
    dsa = ("k", "v", "ik")
    self.assertIn("mask", signature_io(target_export()["model_t"], "decode")[0])
    for start in (0, _PREFIX):
      for width, num_valid in ((4, 1), (4, 2), (4, 3), (2, 1)):
        with self.subTest(start=start, width=width, num_valid=num_valid):
          case = f"w{width}_n{num_valid}_p{start}"
          end = start + num_valid
          padded, decoder = new_target_runner(), new_target_runner()
          for runner in (padded, decoder):
            if start:
              run_as_runtime(runner, f"prefill_{start}", tokens[:start], 0)
            else:
              # A pass that starts a context: all states are zero.
              signature_runner = runner.interpreter.get_signature_runner(
                  "decode"
              )
              for name, detail in signature_runner.get_input_details().items():
                if name.startswith("kv_cache_"):
                  runner.states[name] = np.zeros(
                      tuple(detail["shape"]), dtype=detail["dtype"]
                  )
          before = {
              name: value.copy()
              for name, value in runner_states(padded, kinds=dsa).items()
          }
          self.assertCountEqual(
              before, ["kv_cache_k_2", "kv_cache_v_2", "kv_cache_ik_2"]
          )
          self.assertEqual(before["kv_cache_k_2"].shape[2], _CACHE_LENGTH)
          self.assertEqual(before["kv_cache_ik_2"].shape[1], _CACHE_LENGTH)
          if start:
            # Slot 0 holds a row: a write to it would show.
            self.assertGreater(
                float(np.abs(before["kv_cache_k_2"][:, :, 0]).max()), 1e-3
            )
          logits = run_as_runtime(
              padded, f"verify_{width}", tokens[start:end], start
          )
          # The padding rows are finite, if meaningless.
          self.assertTrue(np.isfinite(logits).all())
          self.assertTrue(np.isfinite(padded.states["mtp_hidden"]).all())
          after = {
              name: value.copy()
              for name, value in runner_states(padded, kinds=dsa).items()
          }
          # 1. The pass writes the slots `[start, start + width)` only: every
          # other slot keeps its bits. Slot 0 is written by a pass that starts
          # at 0 alone, never by a padding row at position 0.
          for begin, stop in ((0, start), (start + width, _CACHE_LENGTH)):
            kept = dsa_slots(after, begin, stop)
            for name, value in dsa_slots(before, begin, stop).items():
              self.assertTrue(
                  np.array_equal(kept[name], value), (name, begin, stop)
              )
          # 2. The slots of the valid rows are those of decoding them.
          want_logits = [
              run_as_runtime(decoder, "decode", tokens[i : i + 1], i)
              for i in range(start, end)
          ]
          want = dsa_slots(runner_states(decoder, kinds=dsa), start, end)
          self.assertGreater(
              float(np.abs(want["kv_cache_k_2"][:, :, 0]).max()), 1e-3
          )
          got = dsa_slots(after, start, end)
          report_metric(
              self,
              f"padded_verify_window_{case}",
              max(
                  max_abs_diff(
                      logits[:, :num_valid], np.concatenate(want_logits, axis=1)
                  ),
                  *(max_abs_diff(got[name], want[name]) for name in want),
              ),
              _FP32_TOLERANCE,
          )
          # The padding rows did write the slots after the valid ones.
          stale = dsa_slots(after, end, start + width)
          for name in ("kv_cache_k_2", "kv_cache_ik_2"):
            self.assertGreater(float(np.abs(stale[name]).max()), 0.0, name)
          # 3. Those stale slots are harmless: keep the valid rows, restore
          # the states after the last of them, and go on decoding.
          for name in list(runner_states(padded, kinds=("c", "r"))):
            padded.states[name] = padded.states[
                name.replace("kv_cache_", f"kv_cache_vstep{num_valid - 1}_")
            ]
          errors = []
          for i in range(end, end + 3):
            want_row = run_as_runtime(decoder, "decode", tokens[i : i + 1], i)
            got_row = run_as_runtime(padded, "decode", tokens[i : i + 1], i)
            self.assertGreater(float(np.abs(want_row).max()), 0.05)
            errors.append(max_abs_diff(got_row, want_row))
          want = dsa_slots(runner_states(decoder, kinds=dsa), 0, end + 3)
          got = dsa_slots(runner_states(padded, kinds=dsa), 0, end + 3)
          errors.extend(max_abs_diff(got[name], want[name]) for name in want)
          errors.append(
              worst_state_diff(
                  padded.states, runner_states(decoder, kinds=("c", "r"))
              )
          )
          report_metric(
              self,
              f"padded_verify_continue_{case}",
              max(errors),
              _FP32_TOLERANCE,
          )

  def test_rollback_classes_from_bundle_metadata(self):
    bundle = target_bundle()
    cfg, model_t = bundle["cfg"], bundle["model_t"]
    litertlm = bundle["litertlm"]
    state_buffer = executor_metadata_pb2.StateBuffer
    # The bundle was packed again to attach the expert bank: the metadata
    # section is still there.
    self.assertEqual(
        [s.data_type for s in verify.read_sections(litertlm)].count(
            "ExecutorMetadataProto"
        ),
        1,
    )
    metadata = mtp_exportable.read_executor_metadata(litertlm)
    self.assertIsNotNone(metadata)
    buffers = {
        buffer.decode_input_name: buffer
        for buffer in metadata.llm_executor_metadata.state_buffers
    }
    states = extension_lib.state_tensor_names(cfg)
    self.assertCountEqual(buffers, states)
    self.assertEqual([b.index for b in cfg.blocks if not b.is_gdp], [2])
    for kind, buffer_type, axis in (
        ("k", state_buffer.TYPE_GLOBAL_KEY_CACHE, 2),
        ("v", state_buffer.TYPE_GLOBAL_VALUE_CACHE, 2),
        ("ik", state_buffer.TYPE_GLOBAL_KEY_CACHE, 1),
    ):
      name = f"kv_cache_{kind}_2"
      buffer = buffers[name]
      self.assertEqual(buffer.type, buffer_type, name)
      self.assertEqual(buffer.sequence_axis, axis, name)
      self.assertEqual(buffer.maximum_sequence_length, _CACHE_LENGTH, name)
      self.assertEqual(
          [
              buffer.prefill_input_name,
              buffer.prefill_output_name,
              buffer.decode_input_name,
              buffer.decode_output_name,
          ],
          [name] * 4,
      )

    # Every state of the verify signature rolls back by rows: the GDP3 states
    # by their per-row outputs, the DSA caches as declared by the metadata.
    want = {name: "position_indexed" for name in states}
    want.update(
        (name, "rolling") for name in states if name.split("_")[2] in "cr"
    )
    self.assertEqual(list(want.values()).count("rolling"), 6)
    self.assertEqual(
        mtp_exportable.rollback_state_classes(model_t, metadata),
        {"verify_4": want},
    )
    self.assertEqual(
        mtp_exportable.check_rollback_by_rows(model_t, metadata), []
    )
    by_rows = {
        "mode": "rows",
        "verify_4": {"rolling": 6, "position_indexed": 3, "checkpoint": 0},
    }
    self.assertEqual(mtp_exportable.rollback_report(model_t, metadata), by_rows)
    self.assertEqual(bundle["report"]["verification"]["rollback"], by_rows)

    # Without the metadata every DSA cache would be checkpointed.
    not_declared = (
        "[verify_4] state '{}' has no per-row outputs and is not declared a"
        " global key or value cache in the executor metadata: the runtime"
        " would roll back by checkpoint and replay."
    )
    dsa_states = ["kv_cache_k_2", "kv_cache_v_2", "kv_cache_ik_2"]
    for empty in (None, executor_metadata_pb2.ExecutorMetadata()):
      self.assertCountEqual(
          mtp_exportable.check_rollback_by_rows(model_t, empty),
          [not_declared.format(name) for name in dsa_states],
      )
      self.assertEqual(
          mtp_exportable.rollback_report(model_t, empty),
          {
              "mode": "checkpoint_replay",
              "verify_4": {
                  "rolling": 6,
                  "position_indexed": 0,
                  "checkpoint": 3,
              },
          },
      )

    def with_index_keys(change):
      result = executor_metadata_pb2.ExecutorMetadata()
      result.CopyFrom(metadata)
      (buffer,) = [
          b
          for b in result.llm_executor_metadata.state_buffers
          if b.decode_input_name == "kv_cache_ik_2"
      ]
      change(buffer)
      return result

    # The index key cache is one by its declared type alone.
    retyped = with_index_keys(
        lambda b: setattr(b, "type", state_buffer.TYPE_LINEAR_ATTENTION)
    )
    self.assertEqual(
        mtp_exportable.check_rollback_by_rows(model_t, retyped),
        [not_declared.format("kv_cache_ik_2")],
    )
    self.assertEqual(
        mtp_exportable.rollback_state_classes(model_t, retyped)["verify_4"],
        {**want, "kv_cache_ik_2": "checkpoint"},
    )

    # Any one of the four names of an entry declares the tensor.
    def keep_one_name(buffer):
      buffer.prefill_input_name = ""
      buffer.prefill_output_name = ""
      buffer.decode_input_name = ""

    self.assertEqual(
        mtp_exportable.check_rollback_by_rows(
            model_t, with_index_keys(keep_one_name)
        ),
        [],
    )

    # A state with per-row outputs for some rows only is rejected.
    def without_outputs(names):
      model = verify.load_model(verify.read_prefill_decode_model(litertlm))
      (sig,) = [s for s in model.signatureDefs if s.signatureKey == b"verify_4"]
      sig.outputs = [o for o in sig.outputs if o.name.decode() not in names]
      return model

    incomplete = without_outputs(["kv_cache_vstep1_c_0"])
    self.assertEqual(
        mtp_exportable.rollback_state_classes(incomplete, metadata)["verify_4"],
        {**want, "kv_cache_c_0": "incomplete"},
    )
    self.assertEqual(
        mtp_exportable.check_rollback_by_rows(incomplete, metadata),
        [
            "[verify_4] state 'kv_cache_c_0' has per-row outputs for only some"
            " of the rows: the runtime would reject the model."
        ],
    )
    self.assertEqual(
        mtp_exportable.rollback_report(incomplete, metadata),
        {
            "mode": "rejected",
            "verify_4": {
                "rolling": 5,
                "position_indexed": 3,
                "checkpoint": 0,
                "incomplete": 1,
            },
        },
    )
    # And one without any is a checkpoint state: its declared type is not that
    # of a cache indexed by position.
    no_rows = without_outputs([f"kv_cache_vstep{t}_r_3" for t in range(3)])
    self.assertEqual(
        mtp_exportable.rollback_state_classes(no_rows, metadata)["verify_4"],
        {**want, "kv_cache_r_3": "checkpoint"},
    )

    # The export fails for a bundle the runtime would not roll back by rows.
    def check_target(verification):
      export_main.check_mtp_target(
          verification,
          litertlm,
          cfg,
          verify_widths=[4],
          prefill_lengths=[8],
          moe_implementation="custom_op",
          emit_odml_lut_moe=False,
      )

    verification = {"problems": []}
    check_target(verification)
    self.assertEqual(verification, {"problems": [], "rollback": by_rows})
    with mock.patch.object(
        mtp_exportable, "read_executor_metadata", return_value=None
    ):
      with self.assertRaisesRegex(ValueError, "no executor metadata section"):
        check_target({"problems": []})
    verification = {"problems": []}
    with mock.patch.object(
        mtp_exportable, "read_executor_metadata", return_value=retyped
    ):
      with self.assertRaisesRegex(
          ValueError, r"\[verify_4\] state 'kv_cache_ik_2' has no per-row"
      ):
        check_target(verification)
    self.assertEqual(
        verification["problems"], [not_declared.format("kv_cache_ik_2")]
    )
    self.assertEqual(verification["rollback"]["mode"], "checkpoint_replay")

  def test_two_prefill_lengths_and_mtp_hidden_tail(self):
    export = target_export()
    dim = fixture().config.dim
    for length in _PREFILLS:
      _, outputs = signature_io(export["model_t"], f"prefill_{length}")
      self.assertEqual(outputs["mtp_hidden"][0], [1, length, 2 * dim])
      self.assertEqual(
          outputs["logits"][0], [1, 1, fixture().config.vocab_size]
      )
    count = 20
    tokens = fixture_tokens(count, seed=41)
    # One padded 24-row prefill against 8-row prefills and decodes.
    wide = new_target_runner()
    wide.run(
        "prefill_24",
        tokens + [_PAD_TOKEN] * (24 - count),
        start=0,
        num_valid=count,
    )
    wide_hidden = wide.states["mtp_hidden"][0, :count]
    narrow = new_target_runner()
    narrow_hidden = []
    for start in (0, 8):
      narrow.run("prefill_8", tokens[start : start + 8], start=start)
      narrow_hidden.append(narrow.states["mtp_hidden"][0])
    for i in range(16, count):
      narrow.run("decode", tokens[i : i + 1], start=i)
      narrow_hidden.append(narrow.states["mtp_hidden"][0])
    narrow_hidden = np.concatenate(narrow_hidden)
    self.assertEqual(narrow_hidden.shape, (count, 2 * dim))
    report_metric(
        self,
        "prefill24_vs_prefill8_decode_mtp_hidden",
        max_abs_diff(wide_hidden, narrow_hidden),
        _FP32_TOLERANCE,
    )
    report_metric(
        self,
        "prefill24_vs_prefill8_decode_states",
        worst_state_diff(wide.states, runner_states(narrow, kinds=("c", "r"))),
        _FP32_TOLERANCE,
    )
    # Every valid row is the eager model's row, the last one included: it is
    # the row a drafter is primed with after a prompt.
    model = main_model()
    cache = modeling.create_cache(fixture().config, _CACHE_LENGTH)
    _, eager_hidden = run_main(model, cache, tokens, start=0)
    report_metric(
        self,
        "prefill24_vs_eager_mtp_hidden",
        max_abs_diff(wide_hidden, eager_hidden),
        _FP32_TOLERANCE,
    )
    report_metric(
        self,
        "prefill24_tail_row_vs_eager",
        max_abs_diff(wide_hidden[-1], eager_hidden[-1]),
        _FP32_TOLERANCE,
    )
    self.assertGreater(float(np.abs(eager_hidden).max()), 0.1)
    # The decode that follows continues from either prefill.
    next_token = fixture_tokens(1, seed=43)
    report_metric(
        self,
        "decode_after_prefill24_vs_prefill8",
        max_abs_diff(
            wide.run("decode", next_token, start=count),
            narrow.run("decode", next_token, start=count),
        ),
        _FP32_TOLERANCE,
    )

  def test_run_export_with_mtp_verifies_bundle(self):
    bundle = target_bundle()
    report, cfg, model_t = bundle["report"], bundle["cfg"], bundle["model_t"]
    self.assertEqual(report["litertlm_path"], bundle["litertlm"])
    self.assertEmpty(report["preflight"]["problems"])
    self.assertEmpty(report["verification"]["problems"])
    self.assertEqual(
        report["verification"]["signatures"],
        ["decode", "prefill_8", "verify_4"],
    )
    self.assertTrue(report["export_mtp"])
    self.assertEqual(report["mtp"]["verify_widths"], [4])
    self.assertEqual(report["mtp"]["vstep_outputs"], {"verify_4": 18})
    self.assertEqual(report["mtp"]["mtp_hidden_width"], 2 * cfg.dim)
    self.assertIn(
        f"--litertlm={bundle['litertlm']}", report["mtp"]["drafter_command"]
    )
    # The prefill is the widest signature.
    self.assertEqual(report["max_num_tokens"], _CACHE_LENGTH - 8)
    self.assertEqual(
        base.read_llm_metadata(bundle["litertlm"]).max_num_tokens,
        _CACHE_LENGTH - 8,
    )
    # The checks of the plain export hold for prefill and decode, the MTP
    # contract for all signatures, and the expert bank is bound in every
    # signature, the verify one included.
    self.assertEqual(
        mtp_exportable.check_main_mtp_contract(model_t, cfg, [4], [8]), []
    )
    self.assertEqual(
        verify.check_bank(
            bundle["litertlm"],
            cfg,
            record_source=lambda bank, expert: base.fixture_record(
                fixture().tensors, (3, 5)[bank], expert
            ),
            sample_experts=16,
        ),
        [],
    )
    for key in ("decode", "prefill_8"):
      self.assertEqual(
          verify.check_signature(model_t, key, cfg, bank_attached=True), []
      )
    counts = report["verification"]["marker_counts"]
    self.assertEqual(counts["verify_4"]["CUSTOM:moe"], 2)
    self.assertEqual(counts["verify_4"]["odml.gdp3_block"], 12)
    self.assertEqual(counts["decode"]["odml.gdp3_block"], 3)
    self.assertEqual(
        [m.name for m in verify.marker_ops(model_t, "verify_4")],
        mtp_exportable.expected_verify_markers(cfg, 4),
    )
    for marker in verify.marker_ops(model_t, "verify_4"):
      if marker.name == "CUSTOM:moe":
        self.assertEqual(
            verify.moe_options(marker.op)["weight_type"], "lut_records"
        )
    # The strict check of the plain export would reject the bundle for its
    # verify signature alone.
    with self.assertRaisesRegex(ValueError, r"\[verify_4\]"):
      verify.verify_litertlm(bundle["litertlm"], cfg)
    plain = verify.verify_litertlm(bundle["litertlm"], cfg, strict=False)
    self.assertNotEmpty(plain["problems"])
    export_main.check_mtp_target(
        plain,
        bundle["litertlm"],
        cfg,
        verify_widths=[4],
        prefill_lengths=[8],
        moe_implementation="custom_op",
        emit_odml_lut_moe=False,
    )
    self.assertEmpty(plain["problems"])
    # A bundle that does not honor the contract fails the export.
    for kwargs in (
        {"verify_widths": [2, 4], "prefill_lengths": [8]},
        {"verify_widths": [4], "prefill_lengths": [8, 24]},
    ):
      with self.assertRaisesRegex(ValueError, "failed verification"):
        export_main.check_mtp_target(
            verify.verify_litertlm(bundle["litertlm"], cfg, strict=False),
            bundle["litertlm"],
            cfg,
            moe_implementation="custom_op",
            emit_odml_lut_moe=False,
            **kwargs,
        )
    # Problems of the other signatures are kept.
    with self.assertRaisesRegex(ValueError, r"\[decode\] made up"):
      export_main.check_mtp_target(
          {
              "problems": [
                  "[decode] made up.",
                  "[verify_4] 9 markers, expected 8.",
              ]
          },
          bundle["litertlm"],
          cfg,
          verify_widths=[4],
          prefill_lengths=[8],
          moe_implementation="custom_op",
          emit_odml_lut_moe=False,
      )

  def test_attention_mask_policy(self):
    keeps = mtp_exportable.keeps_attention_mask
    limit = mtp_exportable.ATTENTION_MASK_AUTO_LIMIT_BYTES
    self.assertEqual(mtp_exportable.attention_mask_bytes(512, 32768), limit)
    # `auto` keeps a mask of up to 64 MiB.
    self.assertTrue(keeps("auto", 512, 32768))
    self.assertFalse(keeps("auto", 512, 32769))
    self.assertFalse(keeps("auto", 128, 1048576))
    self.assertTrue(keeps("auto", 1, 1048576))
    self.assertTrue(keeps("keep", 512, 1048576))
    self.assertFalse(keeps("omit", 1, 16))
    self.assertTrue(keeps(None, 512, 1048576))
    with self.assertRaisesRegex(ValueError, "attention_mask_input"):
      keeps("maybe", 1, 16)
    options = mtp_exportable.TargetOptions.from_extra_kwargs(
        {"export_mtp": True, "attention_mask_input": "auto"}
    )
    self.assertEqual(options.verify_widths, (4,))
    self.assertTrue(options.alias_padding_routes)
    self.assertFalse(options.is_default)
    self.assertEqual(options.max_rows([128, 512]), 512)
    self.assertEqual(options.max_rows([2]), 4)
    self.assertTrue(options.keeps_attention_mask([128, 512], 32768))
    self.assertFalse(options.keeps_attention_mask([128, 512], 131072))
    self.assertFalse(
        mtp_exportable.TargetOptions.from_extra_kwargs(
            {"attention_mask_input": "omit"}
        ).is_default
    )
    with self.assertRaisesRegex(ValueError, "export_mtp"):
      mtp_exportable.TargetOptions.from_extra_kwargs({"verify_widths": [4]})

    # Omitted: no signature has the mask, and nothing else changes. (A kept
    # mask, rows x cache_length floats in every signature, is checked by
    # `test_signatures_and_tensor_contract`.)
    bundle = target_bundle()
    self.assertEqual(
        bundle["report"]["attention_mask_input"],
        {"policy": "omit", "kept": False, "bytes": 4 * 8 * _CACHE_LENGTH},
    )
    omitted, cfg = bundle["model_t"], bundle["cfg"]
    f32, i32 = schema.TensorType.FLOAT32, schema.TensorType.INT32
    states = extension_lib.state_tensor_names(cfg)
    for key, rows in (("decode", 1), ("prefill_8", 8), ("verify_4", 4)):
      inputs, outputs = signature_io(omitted, key)
      self.assertCountEqual(
          inputs, ["tokens", "input_pos", "param_tensor", *states], key
      )
      self.assertEqual(inputs["tokens"], ([1, rows], i32), key)
      self.assertEqual(inputs["input_pos"], ([rows], i32), key)
      self.assertEqual(inputs["param_tensor"], ([1, 1, 1, 7], i32), key)
      self.assertEqual(
          outputs["mtp_hidden"], ([1, rows, 2 * cfg.dim], f32), key
      )
      for name in states:
        self.assertEqual(outputs[name], inputs[name], (key, name))
        self.assertEqual(inputs[name][1], f32, (key, name))
      per_row = (
          mtp_exportable.vstep_output_names(cfg, rows)
          if key.startswith("verify_")
          else []
      )
      # A prefill has logits only if the conversion needs them.
      self.assertCountEqual(
          [name for name in outputs if name != "logits"],
          ["mtp_hidden", *states, *per_row],
          key,
      )
      if key != "prefill_8":
        self.assertEqual(
            outputs["logits"], ([1, rows, cfg.vocab_size], f32), key
        )


# ------------------------------------------------------------------------------
# The drafter: the exported graph.
# ------------------------------------------------------------------------------

_RING = 8
_PRIME_ROWS = 4


class DrafterRunner:
  """Runs an exported drafter; a `StatefulDrafterSim` run function."""

  def __init__(self, tflite_path: str):
    self.interpreter = tfl_interpreter.Interpreter(
        model_path=tflite_path,
        experimental_op_resolver_type=(
            tfl_interpreter.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
        ),
    )

  def signatures(self) -> list[str]:
    return sorted(self.interpreter.get_signature_list())

  def details(
      self, key: str
  ) -> tuple[
      dict[str, tuple[list[int], str]], dict[str, tuple[list[int], str]]
  ]:
    """`(inputs, outputs)` of a signature: name -> (shape, dtype name)."""
    runner = self.interpreter.get_signature_runner(key)
    describe = lambda details: {
        name: ([int(d) for d in detail["shape"]], detail["dtype"].__name__)
        for name, detail in details.items()
    }
    return (
        describe(runner.get_input_details()),
        describe(runner.get_output_details()),
    )

  def __call__(
      self, key: str, inputs: dict[str, np.ndarray]
  ) -> dict[str, np.ndarray]:
    runner = self.interpreter.get_signature_runner(key)
    feed = {}
    for name, detail in runner.get_input_details().items():
      value = np.asarray(inputs[name], dtype=detail["dtype"])
      assert value.shape == tuple(detail["shape"]), (name, value.shape)
      feed[name] = value
    return {name: np.array(value) for name, value in runner(**feed).items()}


@functools.cache
def drafter_export(emit_logits: bool = False) -> dict[str, Any]:
  """The fixture's drafter as a CPU-runnable `.tflite`."""
  fx = fixture()
  output_dir = base.new_tmpdir()
  path = os.path.join(output_dir, "mtp_drafter.tflite")
  report = mtp_main.run_mtp_export(
      input_dir=fx.directory,
      output_tflite=path,
      ring_size=_RING,
      prime_rows=_PRIME_ROWS,
      moe_implementation="decomposed",
      emit_logits=emit_logits,
  )
  return {"path": path, "report": report, "output_dir": output_dir}


@functools.cache
def target_rows(count: int = 40) -> dict[str, Any]:
  """What a target model hands a drafter for a run of tokens.

  Returns:
    `tokens`, the target's `mtp_hidden [count, 2 * D]` of every position and
    the embedding table.
  """
  fx = fixture()
  tokens = fixture_tokens(count, seed=47)
  model = main_model()
  cache = modeling.create_cache(fx.config, _CACHE_LENGTH)
  hidden = np.concatenate([
      run_main(model, cache, tokens[i : i + 1], start=i)[1]
      for i in range(count)
  ])
  return {
      "tokens": tokens,
      "hidden": hidden,
      "embeddings": fx.tensors["tok_embeddings.weight"],
  }


def drafter_sims(emit_logits: bool = False, padding_fill: float = 0.0):
  """`(graph, eager)` simulators of the exported drafter and its reference."""
  fx = fixture()
  eager = fx.drafter(
      ring_size=_RING, prime_rows=_PRIME_ROWS, emit_logits=emit_logits
  )
  shape = mtp_modeling.kv_ring_shape(fx.mtp_config, _RING)
  graph = mtp_modeling.StatefulDrafterSim(
      DrafterRunner(drafter_export(emit_logits)["path"]),
      dim=fx.config.dim,
      ring_shape=shape,
      prime_rows=_PRIME_ROWS,
      padding_fill=padding_fill,
  )
  return graph, new_sim(eager, padding_fill=padding_fill)


def prime_rows_of(start: int, count: int):
  """Positions, next-token embeddings and hidden rows of `count` target rows."""
  rows = target_rows()
  positions = list(range(start, start + count))
  next_tokens = [rows["tokens"][p + 1] for p in positions]
  return positions, rows["embeddings"][next_tokens], rows["hidden"][positions]


class MtpDrafterExportTest(parameterized.TestCase):

  def test_drafter_contract(self):
    fx = fixture()
    export = drafter_export()
    dim, vocab = fx.config.dim, fx.config.vocab_size
    self.assertEqual(
        mtp_exportable.check_stateful_mtp_drafter_contract(export["path"]), []
    )
    runner = DrafterRunner(export["path"])
    self.assertEqual(runner.signatures(), ["mtp_prime", "mtp_step"])
    kv = list(mtp_modeling.kv_ring_shape(fx.mtp_config, _RING))
    self.assertEqual(kv, [1, 1, _RING, fx.config.head_dim])
    for key, rows in (("mtp_step", 1), ("mtp_prime", _PRIME_ROWS)):
      inputs, outputs = runner.details(key)
      # `input_pos` is not read by the model, which has no positional
      # encoding, but the runtime writes it: it must stay an input.
      self.assertEqual(
          inputs,
          {
              "embeddings": ([1, rows, dim], "float32"),
              "hidden": ([1, rows, 2 * dim], "float32"),
              "input_pos": ([rows], "int32"),
              "cache_slot": ([rows], "int32"),
              "mask": ([1, 1, rows, _RING], "float32"),
              "mtp_kv_k": (kv, "float32"),
              "mtp_kv_v": (kv, "float32"),
          },
          key,
      )
      self.assertEqual(
          outputs,
          {
              "draft_ids": ([1, rows], "int32"),
              "projected": ([1, rows, 2 * dim], "float32"),
              "mtp_kv_k": (kv, "float32"),
              "mtp_kv_v": (kv, "float32"),
          },
          key,
      )
    self.assertEqual(
        mtp_exportable.drafter_signature_shapes(export["path"]),
        {
            key: {
                "rows": rows,
                "dim": dim,
                "hidden_dim": 2 * dim,
                "ring_size": _RING,
            }
            for key, rows in (("mtp_step", 1), ("mtp_prime", _PRIME_ROWS))
        },
    )
    report = export["report"]
    self.assertEqual(report["tflite_path"], export["path"])
    self.assertEqual(
        report["drafter"]["signatures"],
        mtp_exportable.drafter_signature_shapes(export["path"]),
    )
    self.assertEqual(
        report["options"],
        {
            "concat_order": "eh",
            "h_tap": "post_norm",
            "recur_feed": "normed",
            "ring_size": _RING,
            "prime_rows": _PRIME_ROWS,
            "emit_logits": False,
        },
    )
    self.assertEqual(report["dense_quant"], "none")
    self.assertIsNone(report["main_model"])
    self.assertEqual(
        report["checkpoint_tensors"],
        {"dense": 18, "experts": 64, "ignored": 15},
    )
    # A drafter on its own keeps its weights in the file, and a decomposed one
    # has no bank.
    self.assertIsNone(report["mtp_bank"])
    self.assertIsNone(report["drafter_dense_bytes"])
    self.assertEqual(report["external_buffer_groups"], [])
    self.assertEqual(mtp_exportable.external_buffer_groups(export["path"]), [])
    report_path = os.path.join(export["output_dir"], "mtp_export_report.json")
    with open(report_path) as f:
      self.assertEqual(json.load(f), json.loads(json.dumps(report)))
    self.assertFalse(
        os.path.exists(os.path.join(export["output_dir"], "mtp_work"))
    )
    # Lowered like the main model: its norms and activation composites and
    # the router's top-k; decomposed experts leave no `moe` op.
    model_t = verify.load_model(export["path"])
    for key in ("mtp_step", "mtp_prime"):
      self.assertEqual(
          marker_counts(model_t, key),
          {"odml.rms_norm": 7, "odml.clamped_relu_square": 1, "TOPK_V2": 1},
          key,
      )
    # The LM head is one constant, shared by the two signatures.
    heads = mtp_exportable.find_lm_head(model_t, vocab, dim)
    self.assertLen(heads, 2)
    self.assertLen({head.buffer for head in heads}, 1)
    # A zero ring is a valid state: an empty context.
    outputs = runner(
        "mtp_step",
        {
            name: np.zeros(shape, dtype=dtype)
            for name, (shape, dtype) in runner.details("mtp_step")[0].items()
        },
    )
    for name, value in outputs.items():
      self.assertTrue(np.isfinite(value).all(), name)
    # With `emit_logits` the graph also returns every row's logits.
    logits_export = drafter_export(emit_logits=True)
    self.assertEqual(
        mtp_exportable.check_stateful_mtp_drafter_contract(
            logits_export["path"]
        ),
        [],
    )
    for key, rows in (("mtp_step", 1), ("mtp_prime", _PRIME_ROWS)):
      _, outputs = DrafterRunner(logits_export["path"]).details(key)
      self.assertEqual(outputs["logits"], ([1, rows, vocab], "float32"))

  def test_contract_checker_rejects_mutations(self):
    fx = fixture()
    dim = fx.config.dim
    with open(drafter_export()["path"], "rb") as f:
      model_bytes = f.read()
    check = mtp_exportable.check_stateful_mtp_drafter_contract
    self.assertEqual(check(model_bytes), [])

    def find(entries, name):
      return next(e for e in entries if e.name == name.encode())

    def mutated(mutate):
      model = schema.ModelT.InitFromPackedBuf(model_bytes, 0)
      sigs = {s.signatureKey.decode(): s for s in model.signatureDefs}

      def tensor(key, name, outputs=False):
        entries = sigs[key].outputs if outputs else sigs[key].inputs
        subgraph = model.subgraphs[sigs[key].subgraphIndex]
        return subgraph.tensors[find(entries, name).tensorIndex]

      mutate(model, sigs, tensor)
      return check(model)

    def drop_input(key, name):
      return lambda model, sigs, tensor: sigs[key].inputs.remove(
          find(sigs[key].inputs, name)
      )

    def drop_output(key, name):
      return lambda model, sigs, tensor: sigs[key].outputs.remove(
          find(sigs[key].outputs, name)
      )

    def two_step_rows(model, sigs, tensor):
      del model, sigs
      tensor("mtp_step", "embeddings").shape = [1, 2, dim]
      tensor("mtp_step", "hidden").shape = [1, 2, 2 * dim]
      tensor("mtp_step", "mask").shape = [1, 1, 2, _RING]
      tensor("mtp_step", "projected", outputs=True).shape = [1, 2, 2 * dim]

    def narrow_projected(model, sigs, tensor):
      del model, sigs
      tensor("mtp_prime", "projected", outputs=True).shape = [
          1,
          _PRIME_ROWS,
          dim,
      ]

    def target_state_name(model, sigs, tensor):
      del model, tensor
      for key in sigs:
        find(sigs[key].inputs, "mtp_kv_k").name = b"kv_cache_k_0"
        find(sigs[key].outputs, "mtp_kv_k").name = b"kv_cache_k_0"

    def wide_hidden(model, sigs, tensor):
      del model, sigs
      for key, rows in (("mtp_step", 1), ("mtp_prime", _PRIME_ROWS)):
        tensor(key, "hidden").shape = [1, rows, 3 * dim]
        tensor(key, "projected", outputs=True).shape = [1, rows, 3 * dim]

    def nine_prime_rows(model, sigs, tensor):
      del model, sigs
      tensor("mtp_prime", "embeddings").shape = [1, 9, dim]
      tensor("mtp_prime", "hidden").shape = [1, 9, 2 * dim]
      tensor("mtp_prime", "mask").shape = [1, 1, 9, _RING]
      tensor("mtp_prime", "projected", outputs=True).shape = [1, 9, 2 * dim]

    def other_ring(model, sigs, tensor):
      del model, sigs
      tensor("mtp_prime", "mask").shape = [1, 1, _PRIME_ROWS, _RING + 1]

    def rename_step(model, sigs, tensor):
      del model, tensor
      sigs["mtp_step"].signatureKey = b"step"

    def float_draft_ids(model, sigs, tensor):
      del model, sigs
      tensor("mtp_step", "draft_ids", outputs=True).type = (
          schema.TensorType.FLOAT32
      )

    def external_group(name):
      def mutate(model, sigs, tensor):
        del sigs, tensor
        group = schema.ExternalBufferGroupT()
        group.name = name
        entry = schema.ExternalBufferT()
        entry.id, entry.group, entry.offset, entry.length = 1, 0, 0, 4
        model.externalBufferGroups = [group]
        model.externalBuffers = [entry]

      return mutate

    # The runtime resolves a drafter's buffers in its own weights and in the
    # main model's, and skips those of any other group.
    for name in mtp_exportable.DRAFTER_WEIGHT_GROUPS:
      self.assertEqual(mutated(external_group(name)), [], name)
    self.assertEqual(
        mtp_exportable.DRAFTER_WEIGHT_GROUPS,
        ("tflite_weights", "tflite_weights:tf_lite_prefill_decode"),
    )

    for message, mutate in (
        (
            "group 'tflite_weights:tf_lite_embedder' is not one",
            external_group("tflite_weights:tf_lite_embedder"),
        ),
        ("group 'weights' is not one", external_group("weights")),
        ("missing input 'cache_slot'", drop_input("mtp_step", "cache_slot")),
        ("missing input 'input_pos'", drop_input("mtp_prime", "input_pos")),
        ("missing input 'mask'", drop_input("mtp_step", "mask")),
        ("missing output 'draft_ids'", drop_output("mtp_prime", "draft_ids")),
        ("'mtp_kv_v' lacks an output", drop_output("mtp_step", "mtp_kv_v")),
        ("'mtp_step' must take 1 row", two_step_rows),
        ("'projected' has shape", narrow_projected),
        ("named like a state of the target model", target_state_name),
        ("wide, expected", wide_hidden),
        ("takes 9 rows", nine_prime_rows),
        ("does not match 'mtp_step'", other_ring),
        ("no 'mtp_step' signature", rename_step),
        ("'draft_ids' has shape", float_draft_ids),
        (
            "no 'mtp_prime' signature",
            lambda model, sigs, tensor: model.signatureDefs.remove(
                sigs["mtp_prime"]
            ),
        ),
    ):
      problems = mutated(mutate)
      self.assertTrue(
          any(message in problem for problem in problems), (message, problems)
      )

  def _compare(self, name, graph_out, eager_out, rows=None):
    """Reports the worst difference of the float outputs of one call."""
    worst = 0.0
    for key in ("projected", "mtp_kv_k", "mtp_kv_v", "logits"):
      if key not in eager_out:
        continue
      got, want = graph_out[key], eager_out[key]
      if rows is not None and key in ("projected", "logits"):
        got, want = got[:, :rows], want[:, :rows]
      worst = max(worst, max_abs_diff(got, want))
    report_metric(self, name, worst, _FP32_TOLERANCE)

  def test_depth3_recursive_draft_parity_tflite(self):
    fx = fixture()
    rows = target_rows()
    graph, eager = drafter_sims()
    logits_sim = new_sim(
        fx.drafter(ring_size=_RING, prime_rows=_PRIME_ROWS, emit_logits=True)
    )
    reference = NumpyMtpReference(fx.params, fx.tensors, window=_RING)
    embed = lambda token: rows["embeddings"][token]
    # A round as the runtime runs it: prime with the rows the target verified
    # (their hidden states, and the tokens that follow them), then draft
    # recursively from the drafter's own output. The rounds keep a different
    # number of rows each, so the ring also holds rows of rejected drafts.
    start = 2
    all_drafts = []
    for round_index, verified in enumerate((4, 1, 3, 2)):
      position = start + verified
      positions, embeddings, hidden = prime_rows_of(start, verified)
      results = []
      for sim in (graph, eager, logits_sim):
        first, projected = sim.run_chunks(positions, embeddings, hidden)
        drafts = sim.draft(position, first, projected, 3, embed)
        results.append((drafts, projected, dict(sim.kv)))
      (drafts, projected, kv), (want_drafts, want_projected, want_kv) = (
          results[0],
          results[1],
      )
      self.assertLen(drafts, 3)
      self.assertEqual(drafts, want_drafts, round_index)
      self.assertEqual(drafts, results[2][0], round_index)
      report_metric(
          self,
          f"depth3_draft_round{round_index}_projected",
          max_abs_diff(projected, want_projected),
          _FP32_TOLERANCE,
      )
      report_metric(
          self,
          f"depth3_draft_round{round_index}_kv",
          max(max_abs_diff(kv[name], want_kv[name]) for name in kv),
          _FP32_TOLERANCE,
      )
      # The independent reference drafts the same tokens.
      for p, e, h in zip(positions, embeddings, hidden):
        logits, feed = reference.step(p, e, h)
      numpy_drafts = [int(np.argmax(logits))]
      for k in range(1, 3):
        logits, feed = reference.step(
            position - 1 + k, embed(numpy_drafts[-1]), feed
        )
        numpy_drafts.append(int(np.argmax(logits)))
      self.assertEqual(drafts, numpy_drafts, round_index)
      all_drafts.extend(drafts)
      start = position
    self.assertEqual(
        graph.calls,
        [
            ("mtp_prime", 4), ("mtp_step", 1), ("mtp_step", 1),
            ("mtp_step", 1), ("mtp_step", 1), ("mtp_step", 1),
            ("mtp_prime", 3), ("mtp_step", 1), ("mtp_step", 1),
            ("mtp_prime", 2), ("mtp_step", 1), ("mtp_step", 1),
        ],
    )  # pyformat: disable
    # The drafts depend on the inputs: they are not all one token.
    self.assertGreater(len(set(all_drafts)), 2)

  def test_ring_wraparound_and_padding_rows(self):
    rows = target_rows()
    embed = lambda token: rows["embeddings"][token]
    # Stale values in the padding rows, as the runtime leaves them.
    graph, eager = drafter_sims(padding_fill=7.5)
    # 26 positions through a ring of 8: every slot is overwritten three times.
    start = 1
    step = 0
    for count in (3, 1, 4, 2, 4, 3, 1, 4, 2, 2):
      positions, embeddings, hidden = prime_rows_of(start, count)
      before = {name: value.copy() for name, value in graph.kv.items()}
      graph_draft, graph_out = graph.run(positions, embeddings, hidden)
      eager_draft, eager_out = eager.run(positions, embeddings, hidden)
      self.assertEqual(graph_draft, eager_draft, step)
      self._compare(f"ring_wrap_call{step}", graph_out, eager_out, rows=count)
      # Only the slots of the valid rows are written; padding rows
      # (`cache_slot = -1`) leave the ring alone.
      written = {p % _RING for p in positions}
      for name, value in graph.kv.items():
        for slot in range(_RING):
          changed = not np.array_equal(
              value[:, :, slot], before[name][:, :, slot]
          )
          self.assertEqual(changed, slot in written, (step, name, slot))
      # A recursive step from the call's own output.
      position = start + count
      graph_drafts = graph.draft(
          position, graph_draft, graph_out["projected"][0, count - 1], 2, embed
      )
      eager_drafts = eager.draft(
          position, eager_draft, eager_out["projected"][0, count - 1], 2, embed
      )
      self.assertEqual(graph_drafts, eager_drafts, step)
      start = position
      step += 1
    self.assertGreater(start, 3 * _RING)
    self.assertEqual(graph.slot_pos, eager.slot_pos)
    self.assertEqual(sorted(graph.slot_pos), list(range(start - 7, start + 1)))
    report_metric(
        self,
        "ring_wrap_final_kv",
        max(max_abs_diff(graph.kv[name], eager.kv[name]) for name in graph.kv),
        _FP32_TOLERANCE,
    )

    # What the padding rows hold does not matter.
    outputs = []
    for fill in (0.0, -3.0, 1e3):
      sim, _ = drafter_sims(padding_fill=fill)
      positions, embeddings, hidden = prime_rows_of(9, 4)
      sim.run(positions, embeddings, hidden)
      positions, embeddings, hidden = prime_rows_of(13, 2)
      outputs.append(sim.run(positions, embeddings, hidden))
    for draft, out in outputs[1:]:
      self.assertEqual(draft, outputs[0][0])
      np.testing.assert_array_equal(
          out["projected"][:, :2], outputs[0][1]["projected"][:, :2]
      )
      for name in ("mtp_kv_k", "mtp_kv_v"):
        np.testing.assert_array_equal(out[name], outputs[0][1][name])
    # A call of padding rows only writes nothing at all.
    runner = DrafterRunner(drafter_export()["path"])
    rng = np.random.default_rng(53)
    inputs, _ = runner.details("mtp_prime")
    feed = {
        name: rng.standard_normal(shape).astype(dtype)
        for name, (shape, dtype) in inputs.items()
    }
    feed["cache_slot"] = np.full((_PRIME_ROWS,), -1, dtype=np.int32)
    feed["mask"] = np.zeros(inputs["mask"][0], dtype=np.float32)
    out = runner("mtp_prime", feed)
    np.testing.assert_array_equal(out["mtp_kv_k"], feed["mtp_kv_k"])
    np.testing.assert_array_equal(out["mtp_kv_v"], feed["mtp_kv_v"])

  def test_prime_head_last_valid_row(self):
    fx = fixture()
    vocab = fx.config.vocab_size
    graph, _ = drafter_sims()
    graph_logits, eager_logits = drafter_sims(emit_logits=True)
    start = 3
    for count in (1, 2, 3, 4):
      positions, embeddings, hidden = prime_rows_of(start, count)
      # Without `emit_logits` the head runs on the last valid row only, and
      # every element of `draft_ids` is its token.
      draft, out = graph.run(positions, embeddings, hidden, use_prime=True)
      self.assertNotIn("logits", out)
      self.assertEqual(out["draft_ids"].shape, (1, _PRIME_ROWS))
      self.assertEqual(out["draft_ids"].tolist(), [[draft] * _PRIME_ROWS])
      want_draft, want = eager_logits.run(
          positions, embeddings, hidden, use_prime=True
      )
      self.assertEqual(want["logits"].shape, (1, _PRIME_ROWS, vocab))
      self.assertEqual(draft, int(np.argmax(want["logits"][0, count - 1])))
      self.assertEqual(draft, want_draft)
      # With it, every valid row has its own logits and token.
      logits_draft, logits_out = graph_logits.run(
          positions, embeddings, hidden, use_prime=True
      )
      self.assertEqual(logits_draft, draft)
      self.assertEqual(
          logits_out["draft_ids"][0, :count].tolist(),
          np.argmax(want["logits"][0, :count], axis=-1).tolist(),
      )
      self._compare(f"prime_head_rows{count}", logits_out, want, rows=count)
      report_metric(
          self,
          f"prime_head_rows{count}_projected",
          max_abs_diff(
              out["projected"][:, :count], want["projected"][:, :count]
          ),
          _FP32_TOLERANCE,
      )
      start += count
    # The step signature drafts its one row.
    positions, embeddings, hidden = prime_rows_of(start, 1)
    draft, out = graph.run(positions, embeddings, hidden)
    want_draft, want = eager_logits.run(positions, embeddings, hidden)
    self.assertEqual(out["draft_ids"].tolist(), [[want_draft]])
    self.assertEqual(draft, int(np.argmax(want["logits"][0, 0])))


# ------------------------------------------------------------------------------
# The drafter in the bundle.
# ------------------------------------------------------------------------------

_MAIN_GROUP = "tflite_weights:tf_lite_prefill_decode"
_DRAFTER = "tf_lite_mtp_drafter"
_EMBEDDER = "tf_lite_embedder"
_MAIN = "tf_lite_prefill_decode"


def mtp_record(bank_index: int, expert: int) -> bytes:
  """The record of an expert of the fixture's MTP layer."""
  del bank_index
  tensors = fixture().tensors
  prefix = f"mtp_layers.0.experts.{expert}"
  return b"".join(
      tensors[f"{prefix}.{name}"].tobytes()
      for name in (
          "w1.weight",
          "w1.weight_scale",
          "w2.weight",
          "w2.weight_scale",
      )
  )


def bundle_sections(litertlm: str) -> dict[tuple[str, str], verify.Section]:
  """The sections of a bundle by `(data type, model type)`."""
  return {
      (s.data_type, s.model_type): s for s in verify.read_sections(litertlm)
  }


def section_bytes(litertlm: str, section) -> bytes:
  with open(litertlm, "rb") as f:
    f.seek(section.begin)
    return f.read(section.end - section.begin)


def drafter_config() -> config_lib.NemoChonkConfig:
  """The one-block config of the fixture's drafter, experts in the bank."""
  fx = fixture()
  return mtp_modeling.load_mtp_config(
      fx.directory, config=fx.config, expert_storage="lut_records"
  )


def add_drafter(litertlm: str, **kwargs) -> dict[str, Any]:
  """Runs step 2 on a bundle; returns the output bundle and the report."""
  output = os.path.join(base.new_tmpdir(), "model_mtp.litertlm")
  report = mtp_main.run_mtp_export(
      input_dir=fixture().directory,
      litertlm=litertlm,
      output_litertlm=output,
      ring_size=_RING,
      **kwargs,
  )
  return {"litertlm": output, "report": report, "source": litertlm}


@functools.cache
def drafter_bundle() -> dict[str, Any]:
  """The target bundle with a streamed drafter and an embedder added."""
  return add_drafter(target_bundle()["litertlm"])


@functools.cache
def resident_bundle() -> dict[str, Any]:
  """`drafter_bundle` with its drafter replaced by a resident one."""
  return add_drafter(drafter_bundle()["litertlm"], resident_mtp_experts=True)


@functools.cache
def octav_bundle() -> dict[str, Any]:
  """A target bundle with quantized dense weights, and its drafter.

  The target model is cut to its first block: the LM head is what matters.
  """
  fx = fixture()
  output_dir = os.path.join(base.new_tmpdir(), "out")
  export_main.run_export(
      input_dir=fx.directory,
      output_dir=output_dir,
      prefill_lengths=[8],
      cache_length=_CACHE_LENGTH,
      max_blocks=1,
      export_mtp=True,
      dense_quant="octav",
  )
  return add_drafter(os.path.join(output_dir, "model.litertlm"))


def bundled_drafter(bundle: dict[str, Any]):
  """`(model_t, model section, weights section)` of a bundle's drafter."""
  sections = bundle_sections(bundle["litertlm"])
  model = sections[("TFLiteModel", _DRAFTER)]
  return (
      verify.load_model(section_bytes(bundle["litertlm"], model)),
      model,
      sections[("TFLiteWeights", _DRAFTER)],
  )


class MtpBundleTest(parameterized.TestCase):

  def _check_bank(self, bundle: dict[str, Any], streamed: bool) -> bytes:
    """Checks the bank of a bundled drafter; returns its bytes."""
    cfg = drafter_config()
    model_t, _, weights = bundled_drafter(bundle)
    check = functools.partial(
        mtp_exportable.check_drafter_bank,
        model_t,
        bundle["litertlm"],
        cfg,
        record_source=mtp_record,
        sample_experts=16,
        weights_offset=weights.begin,
    )
    self.assertEqual(check(streamed=streamed), [])
    self.assertNotEmpty(check(streamed=not streamed))

    layout = patch.record_layout(cfg.moe_hidden_dim, cfg.moe_latent_dim)
    num_experts = cfg.moe_num_experts
    self.assertEqual(
        (num_experts, layout.stride, layout.payload), (16, 3 * 4096, 8704)
    )
    header_bytes = 4096
    bank_bytes = header_bytes + num_experts * layout.stride
    # `odml.lut_moe` over the bank, in both signatures.
    externals = set()
    for key in ("mtp_step", "mtp_prime"):
      markers = verify.marker_ops(model_t, key)
      self.assertEqual(
          marker_counts(model_t, key),
          {
              "odml.rms_norm": 7,
              "odml.clamped_relu_square": 1,
              "TOPK_V2": 1,
              "CUSTOM:odml.lut_moe": 1,
          },
          key,
      )
      (op,) = [m.op for m in markers if m.name == "CUSTOM:odml.lut_moe"]
      self.assertLen(op.inputs, 4)
      self.assertEqual(
          verify.moe_options(op),
          patch.odml_lut_moe_options(
              num_experts=num_experts,
              top_k=cfg.moe_top_k,
              model_dim=cfg.moe_latent_dim,
              hidden_dim=cfg.moe_hidden_dim,
              activation_limit=cfg.clamp_scale,
          ),
      )
      sig = next(
          s for s in model_t.signatureDefs if s.signatureKey == key.encode()
      )
      tensors = model_t.subgraphs[sig.subgraphIndex].tensors
      rows = 1 if key == "mtp_step" else _PRIME_ROWS
      shapes = [[int(d) for d in tensors[i].shape] for i in op.inputs]
      self.assertEqual(
          shapes,
          [
              [1, rows, cfg.moe_latent_dim],
              [1, rows, cfg.moe_top_k],
              [1, rows, cfg.moe_top_k],
              [bank_bytes],
          ],
      )
      self.assertEqual(
          [tensors[i].type for i in op.inputs],
          [
              schema.TensorType.FLOAT32,
              schema.TensorType.INT32,
              schema.TensorType.FLOAT32,
              schema.TensorType.UINT8,
          ],
      )
      bank = tensors[op.inputs[3]]
      self.assertEqual(bank.buffer, 0)
      externals.add(bank.externalBuffer)
    self.assertLen(externals, 1)
    external_id = externals.pop()
    (external,) = [e for e in model_t.externalBuffers if e.id == external_id]
    groups = [g.name for g in model_t.externalBufferGroups]
    self.assertEqual(groups[external.group], b"tflite_weights")
    self.assertEqual(external.length, bank_bytes)
    # 4 KiB alignment in the drafter's weights and in the container.
    self.assertEqual(external.offset % 4096, 0)
    self.assertEqual((weights.begin + external.offset) % 4096, 0)
    if streamed:
      self.assertEqual(external.packing, b"odml.lut_moe_records.v1")
    else:
      self.assertFalse(external.packing)

    blob = section_bytes(bundle["litertlm"], weights)
    self.assertLen(blob, external.offset + external.length)
    bank = blob[external.offset :]
    # The header, field by field.
    self.assertEqual(bank[:8], b"ODMLLUTM")
    fields = struct.unpack_from("<17IfI", bank, 8)
    self.assertEqual(
        fields[:17],
        (
            1,  # Version.
            header_bytes,
            num_experts,
            cfg.moe_latent_dim,
            cfg.moe_hidden_dim,
            1,  # E2M1 codes.
            2,  # UE8M0 scales.
            32,  # Block.
            layout.stride,
            4096,  # Record alignment.
            layout.payload,
            layout.up_codes_offset,
            layout.up_scales_offset,
            layout.down_codes_offset,
            layout.down_scales_offset,
            0,
            2,  # Squared ReLU.
        ),
    )
    self.assertEqual(fields[17], cfg.clamp_scale)
    self.assertEqual(fields[18], 0)
    (crc,) = struct.unpack_from("<I", bank, 124)
    self.assertEqual(crc, patch.crc32c(bank[:124]))
    self.assertEqual(crc, reference_crc32c(bank[:124]))
    self.assertEqual(bank[128:header_bytes], bytes(header_bytes - 128))
    # Every record is the checkpoint's bytes, zero-padded.
    for expert in range(num_experts):
      begin = header_bytes + expert * layout.stride
      record = bank[begin : begin + layout.stride]
      self.assertEqual(record[: layout.payload], mtp_record(0, expert), expert)
      self.assertEqual(
          record[layout.payload :], bytes(layout.stride - layout.payload)
      )
    # The metadata entry of the bank.
    (entry,) = [
        m for m in model_t.metadata if m.name == b"odml.lut_moe_records.v1"
    ]
    metadata = json.loads(bytes(model_t.buffers[entry.buffer].data))
    self.assertEqual(
        metadata["layers"],
        [{
            "bank_index": 0,
            "block_index": 0,
            "offset": external.offset,
            "length": bank_bytes,
        }],
    )
    # The report describes the bank to a runtime that budgets its streaming:
    # one layer of records, `top_k` of them per row.
    report = bundle["report"]
    plan = {
        "mode": "streamed" if streamed else "resident",
        "group": "tflite_weights",
        "packing": "odml.lut_moe_records.v1" if streamed else "",
        "bytes": bank_bytes,
        "header_bytes": header_bytes,
        "records": num_experts,
        "record_bytes": layout.stride,
        "record_payload_bytes": layout.payload,
        "top_k": cfg.moe_top_k,
        "rows_per_call": {"mtp_step": 1, "mtp_prime": _PRIME_ROWS},
    }
    self.assertEqual(
        mtp_main.bank_plan(cfg, streamed=streamed, prime_rows=_PRIME_ROWS), plan
    )
    self.assertEqual(
        report["mtp_bank"],
        {**plan, "offset": external.offset, "layers": metadata["layers"]},
    )
    self.assertEqual(report["resident_mtp_experts"], not streamed)
    # The drafter's own dense weights precede the bank; the LM head is not
    # among them.
    own = {
        (e.offset, e.length)
        for e in model_t.externalBuffers
        if groups[e.group] == b"tflite_weights" and e.id != external.id
    }
    dense_bytes = sum(length for _, length in own)
    self.assertEqual(report["drafter_dense_bytes"], dense_bytes)
    self.assertBetween(dense_bytes, 1, external.offset)
    matrices = {
        name: 4 * param.numel()
        for name, param in fixture().drafter(ring_size=_RING).named_parameters()
        if param.dim() == 2
    }
    head_bytes = matrices.pop("lm_head.weight")
    self.assertEqual(
        head_bytes, 4 * fixture().config.vocab_size * fixture().config.dim
    )
    self.assertLen(matrices, 8)
    self.assertEqual(dense_bytes, sum(matrices.values()))
    self.assertEqual(
        report["external_buffer_groups"], ["tflite_weights", _MAIN_GROUP]
    )
    self.assertEqual(
        mtp_exportable.external_buffer_groups(model_t),
        ["tflite_weights", _MAIN_GROUP],
    )
    self.assertEqual(
        mtp_exportable.drafter_bank_buffer(model_t),
        {
            "group": "tflite_weights",
            "packing": plan["packing"],
            "offset": external.offset,
            "bytes": bank_bytes,
        },
    )
    # A damaged bank is reported.
    damaged = os.path.join(base.new_tmpdir(), "damaged.litertlm")
    bank_begin = weights.begin + external.offset
    for position, expected in (
        (bank_begin + 9, "header"),
        (bank_begin + header_bytes + layout.stride + 17, "differs"),
        (bank_begin + header_bytes + layout.payload + 3, "padding"),
    ):
      shutil.copyfile(bundle["litertlm"], damaged)
      with open(damaged, "r+b") as f:
        f.seek(position)
        byte = f.read(1)
        f.seek(position)
        f.write(bytes([byte[0] ^ 0x40]))
      problems = mtp_exportable.check_drafter_bank(
          model_t,
          damaged,
          cfg,
          streamed=streamed,
          record_source=mtp_record,
          sample_experts=16,
          weights_offset=weights.begin,
      )
      self.assertTrue(
          any(expected in p for p in problems), (expected, problems)
      )
    return bank

  def test_odmllutm_bank_streamed(self):
    bank = self._check_bank(drafter_bundle(), streamed=True)
    self.assertLen(bank, 4096 + 16 * 3 * 4096)
    # The drafter in the bundle honors the runtime's contract; one whose
    # buffers are in a group the runtime does not resolve does not.
    model_t, _, _ = bundled_drafter(drafter_bundle())
    check = mtp_exportable.check_stateful_mtp_drafter_contract
    self.assertEqual(check(model_t), [])
    (main_group,) = [
        group
        for group in model_t.externalBufferGroups
        if group.name == _MAIN_GROUP.encode()
    ]
    main_group.name = b"tflite_weights:tf_lite_embedder"
    problems = check(model_t)
    self.assertLen(problems, 1)
    self.assertIn("'tflite_weights:tf_lite_embedder' is not one", problems[0])

  def test_odmllutm_bank_resident(self):
    resident = resident_bundle()
    bank = self._check_bank(resident, streamed=False)
    # The same bytes as the streamed bank: only the buffer's packing differs.
    _, _, weights = bundled_drafter(drafter_bundle())
    streamed_blob = section_bytes(drafter_bundle()["litertlm"], weights)
    self.assertEqual(bank, streamed_blob[len(streamed_blob) - len(bank) :])
    # The resident drafter replaced the streamed one.
    data_types = [
        (s.data_type, s.model_type)
        for s in verify.read_sections(resident["litertlm"])
    ]
    self.assertEqual(data_types.count(("TFLiteModel", _DRAFTER)), 1)
    self.assertEqual(data_types.count(("TFLiteWeights", _DRAFTER)), 1)
    self.assertCountEqual(
        data_types,
        [
            (s.data_type, s.model_type)
            for s in verify.read_sections(drafter_bundle()["litertlm"])
        ],
    )
    # The embedder the bundle had is kept as it is, not added again.
    self.assertEqual(
        resident["report"]["embedder"],
        {"policy": "auto", "in_bundle": True, "added": False},
    )
    old = bundle_sections(drafter_bundle()["litertlm"])
    new = bundle_sections(resident["litertlm"])
    for key in (("TFLiteModel", _EMBEDDER), ("TFLiteWeights", _EMBEDDER)):
      self.assertEqual(data_types.count(key), 1)
      self.assertEqual(
          section_bytes(resident["litertlm"], new[key]),
          section_bytes(drafter_bundle()["litertlm"], old[key]),
      )

  def _check_shared_head(
      self, bundle: dict[str, Any], tensor_type, element_bytes: int
  ):
    fx = fixture()
    vocab, dim = fx.config.vocab_size, fx.config.dim
    litertlm = bundle["litertlm"]
    sections = bundle_sections(litertlm)
    model_t, _, weights = bundled_drafter(bundle)
    main_t = verify.load_model(
        section_bytes(litertlm, sections[("TFLiteModel", _MAIN)])
    )
    main_weights = sections[("TFLiteWeights", _MAIN)]
    # The main model's head: one payload of its own weights.
    main_heads = mtp_exportable.find_lm_head(main_t, vocab, dim)
    self.assertLen(main_heads, 3)
    main_entries = {
        (e.group, e.offset, e.length)
        for e in (
            mtp_exportable.external_buffer(main_t, head) for head in main_heads
        )
    }
    self.assertLen(main_entries, 1)
    main_group, offset, length = main_entries.pop()
    self.assertEqual(
        main_t.externalBufferGroups[main_group].name, b"tflite_weights"
    )
    self.assertEqual(length, vocab * dim * element_bytes)
    self.assertEqual(main_heads[0].type, tensor_type)
    # The drafter's head points at that payload, in the main model's weights.
    heads = mtp_exportable.find_lm_head(model_t, vocab, dim)
    self.assertLen(heads, 2)
    for head in heads:
      self.assertEqual(head.type, tensor_type)
      self.assertEqual(head.buffer, 0)
      entry = mtp_exportable.external_buffer(model_t, head)
      self.assertEqual(
          mtp_exportable.external_group_name(model_t, entry), _MAIN_GROUP
      )
      self.assertEqual((entry.offset, entry.length), (offset, length))
    if tensor_type == schema.TensorType.INT8:
      # The same per-row scales as the main model's head.
      self.assertEqual(
          list(heads[0].quantization.scale),
          list(main_heads[0].quantization.scale),
      )
      self.assertLen(heads[0].quantization.scale, vocab)
    # The payload is the head, and the drafter's own weights do not hold it.
    main_blob = section_bytes(litertlm, main_weights)
    payload = main_blob[offset : offset + length]
    digest = hashlib.sha256(payload).digest()
    if tensor_type == schema.TensorType.FLOAT32:
      self.assertEqual(payload, fx.tensors["output.weight"].tobytes())
    own_blob = section_bytes(litertlm, weights)
    own = [
        e
        for e in model_t.externalBuffers
        if mtp_exportable.external_group_name(model_t, e) == "tflite_weights"
    ]
    self.assertNotEmpty(own)
    for entry in own:
      own_payload = own_blob[entry.offset : entry.offset + entry.length]
      self.assertLen(own_payload, entry.length)
      self.assertNotEqual(hashlib.sha256(own_payload).digest(), digest)
    self.assertNotIn(payload[:4096], own_blob)
    report = bundle["report"]
    self.assertIs(report["lm_head_shared"], True)
    self.assertEqual(report["lm_head_shared_bytes"], length)
    self.assertEqual(report["redirected_buffers"], 2)
    self.assertEqual(report["warnings"], [])

  def test_lm_head_shared_with_main(self):
    with self.subTest(dense_quant="none"):
      bundle = drafter_bundle()
      self.assertEqual(bundle["report"]["dense_quant"], "none")
      self.assertEqual(bundle["report"]["main_model"]["dense_quant"], "none")
      self._check_shared_head(bundle, schema.TensorType.FLOAT32, 4)
    with self.subTest(dense_quant="octav"):
      bundle = octav_bundle()
      # `auto` follows the main model.
      self.assertEqual(bundle["report"]["dense_quant"], "octav")
      self.assertEqual(bundle["report"]["main_model"]["dense_quant"], "octav")
      self._check_shared_head(bundle, schema.TensorType.INT8, 1)
    with self.subTest(dense_quant="mismatch"):
      # A float head cannot alias the main model's quantized one: the drafter
      # keeps its own copy, and the report says so.
      bundle = add_drafter(
          octav_bundle()["source"], dense_quant="none", embedder="skip"
      )
      report = bundle["report"]
      self.assertIs(report["lm_head_shared"], False)
      self.assertEqual(report["lm_head_shared_bytes"], 0)
      self.assertEqual(report["redirected_buffers"], 0)
      self.assertTrue(
          any("cannot be shared" in warning for warning in report["warnings"])
      )
      fx = fixture()
      model_t, _, weights = bundled_drafter(bundle)
      heads = mtp_exportable.find_lm_head(
          model_t, fx.config.vocab_size, fx.config.dim
      )
      entry = mtp_exportable.external_buffer(model_t, heads[0])
      self.assertEqual(
          mtp_exportable.external_group_name(model_t, entry), "tflite_weights"
      )
      blob = section_bytes(bundle["litertlm"], weights)
      self.assertEqual(
          blob[entry.offset : entry.offset + entry.length],
          fx.tensors["output.weight"].tobytes(),
      )

  def test_embedder_section_policy(self):
    fx = fixture()
    dim, vocab = fx.config.dim, fx.config.vocab_size
    source = bundle_sections(target_bundle()["litertlm"])
    self.assertNotIn(("TFLiteModel", _EMBEDDER), source)
    # `auto` adds an embedder to a bundle that has none: the drafter takes
    # embeddings, and the main model embeds its tokens in the graph.
    bundle = drafter_bundle()
    self.assertEqual(
        bundle["report"]["embedder"],
        {"policy": "auto", "in_bundle": False, "added": True},
    )
    sections = bundle_sections(bundle["litertlm"])
    embedder_bytes = section_bytes(
        bundle["litertlm"], sections[("TFLiteModel", _EMBEDDER)]
    )
    model_t = verify.load_model(embedder_bytes)
    self.assertEqual(verify.signature_keys(model_t), ["embedder"])
    inputs, outputs = signature_io(model_t, "embedder")
    self.assertEqual(inputs, {"token_ids": ([1, 1], schema.TensorType.INT32)})
    self.assertEqual(
        outputs, {"embeddings": ([1, 1, dim], schema.TensorType.FLOAT32)}
    )
    # Its table is the checkpoint's, as float32, in its own weights section.
    tables = [
        t
        for t in model_t.subgraphs[0].tensors
        if [int(d) for d in t.shape] == [vocab, dim]
    ]
    self.assertLen(tables, 1)
    entry = mtp_exportable.external_buffer(model_t, tables[0])
    self.assertEqual(
        mtp_exportable.external_group_name(model_t, entry), "tflite_weights"
    )
    blob = section_bytes(
        bundle["litertlm"], sections[("TFLiteWeights", _EMBEDDER)]
    )
    self.assertEqual(
        blob[entry.offset : entry.offset + entry.length],
        fx.tensors["tok_embeddings.weight"].tobytes(),
    )
    # `auto` keeps the embedder a bundle already has.
    plan = mtp_main.run_mtp_export(
        input_dir=fx.directory,
        litertlm=bundle["litertlm"],
        output_litertlm=os.path.join(base.new_tmpdir(), "again.litertlm"),
        dry_run=True,
    )
    self.assertEqual(
        plan["embedder"], {"policy": "auto", "in_bundle": True, "added": False}
    )
    # `skip` adds none, and the report warns that the drafter has no source
    # of embeddings.
    skipped = add_drafter(target_bundle()["litertlm"], embedder="skip")
    self.assertNotIn(
        _EMBEDDER,
        [s.model_type for s in verify.read_sections(skipped["litertlm"])],
    )
    self.assertEqual(
        skipped["report"]["embedder"],
        {"policy": "skip", "in_bundle": False, "added": False},
    )
    self.assertTrue(
        any("no embedder" in w for w in skipped["report"]["warnings"])
    )
    self.assertEqual(bundle["report"]["warnings"], [])
    for kwargs, message in (
        ({"embedder": "always", "output_tflite": "x.tflite"}, "embedder"),
        ({"embedder": "build", "output_tflite": "x.tflite"}, "output_litertlm"),
    ):
      with self.assertRaisesRegex(ValueError, message):
        mtp_main.run_mtp_export(input_dir=fx.directory, **kwargs)

  def test_injected_bundle_sections(self):
    bundle = drafter_bundle()
    source, litertlm = bundle["source"], bundle["litertlm"]
    before = verify.read_sections(source)
    after = verify.read_sections(litertlm)
    # Every section of the target bundle is kept, in order and byte for byte;
    # the drafter and the embedder follow, each with its weights.
    key = lambda s: (s.data_type, s.model_type)
    self.assertEqual(
        [key(s) for s in after[: len(before)]], [key(s) for s in before]
    )
    self.assertEqual(
        [key(s) for s in after[len(before) :]],
        [
            ("TFLiteModel", _DRAFTER),
            ("TFLiteWeights", _DRAFTER),
            ("TFLiteModel", _EMBEDDER),
            ("TFLiteWeights", _EMBEDDER),
        ],
    )
    self.assertIn(("TFLiteModel", _MAIN), [key(s) for s in before])
    self.assertIn(("TFLiteWeights", _MAIN), [key(s) for s in before])
    for old, new in zip(before, after):
      self.assertEqual(
          section_bytes(litertlm, new), section_bytes(source, old), key(old)
      )
    self.assertEqual(
        base.read_llm_metadata(litertlm), base.read_llm_metadata(source)
    )
    # The metadata the runtime rolls a verify pass back by, in particular: the
    # bundle with the drafter still rolls back by rows.
    for data_type in ("ExecutorMetadataProto", "LlmMetadataProto"):
      (old,) = [s for s in before if s.data_type == data_type]
      (new,) = [s for s in after if s.data_type == data_type]
      self.assertNotEmpty(section_bytes(source, old))
      self.assertEqual(section_bytes(litertlm, new), section_bytes(source, old))
    metadata = mtp_exportable.read_executor_metadata(litertlm)
    self.assertEqual(metadata, mtp_exportable.read_executor_metadata(source))
    prefill_decode = verify.read_prefill_decode_model(litertlm)
    self.assertEqual(
        mtp_exportable.check_rollback_by_rows(prefill_decode, metadata), []
    )
    self.assertLen(
        mtp_exportable.check_rollback_by_rows(prefill_decode, None), 3
    )
    # The target side still verifies, and the drafter honors its contract.
    cfg = target_bundle()["cfg"]
    verification = verify.verify_litertlm(litertlm, cfg, strict=False)
    export_main.check_mtp_target(
        verification,
        litertlm,
        cfg,
        verify_widths=[4],
        prefill_lengths=[8],
        moe_implementation="custom_op",
        emit_odml_lut_moe=False,
    )
    self.assertEqual(
        verification["rollback"],
        {
            "mode": "rows",
            "verify_4": {"rolling": 6, "position_indexed": 3, "checkpoint": 0},
        },
    )
    model_t, _, _ = bundled_drafter(bundle)
    self.assertEqual(
        mtp_exportable.check_stateful_mtp_drafter_contract(model_t), []
    )
    self.assertEqual(
        mtp_exportable.drafter_signature_shapes(model_t)["mtp_prime"],
        {
            "rows": 4,  # The width of the bundle's verify signature.
            "dim": cfg.dim,
            "hidden_dim": 2 * cfg.dim,
            "ring_size": _RING,
        },
    )
    report = bundle["report"]
    self.assertEqual(report["litertlm_path"], litertlm)
    self.assertEqual(report["litertlm_bytes"], os.path.getsize(litertlm))
    self.assertEqual(report["sections"], [dataclasses.asdict(s) for s in after])
    self.assertEqual(
        report["main_model"],
        {
            "signatures": ["decode", "prefill_8", "verify_4"],
            "verify_widths": [4],
            "prefill_lengths": [8],
            "dense_quant": "none",
        },
    )
    self.assertEqual(report["options"]["prime_rows"], 4)
    self.assertEqual(report["drafter"]["signatures"]["mtp_step"]["rows"], 1)
    directory = os.path.dirname(litertlm)
    with open(os.path.join(directory, "mtp_export_report.json")) as f:
      self.assertEqual(json.load(f), json.loads(json.dumps(report)))
    self.assertEqual(
        sorted(os.listdir(directory)),
        ["model_mtp.litertlm", "mtp_export_report.json"],
    )
    # The bundle can be rewritten in place, and the drafter's variant changed
    # without touching the target model.
    in_place = os.path.join(base.new_tmpdir(), "model.litertlm")
    shutil.copyfile(litertlm, in_place)
    report = mtp_main.run_mtp_export(
        input_dir=fixture().directory,
        litertlm=in_place,
        output_litertlm=in_place,
        ring_size=4,
        prime_rows=2,
        concat_order="he",
        h_tap="pre_norm",
        recur_feed="raw",
    )
    rewritten = verify.read_sections(in_place)
    self.assertCountEqual([key(s) for s in rewritten], [key(s) for s in after])
    for old in before:
      new = next(s for s in rewritten if key(s) == key(old))
      self.assertEqual(
          section_bytes(in_place, new), section_bytes(source, old), key(old)
      )
    self.assertEqual(
        mtp_exportable.check_rollback_by_rows(
            verify.read_prefill_decode_model(in_place),
            mtp_exportable.read_executor_metadata(in_place),
        ),
        [],
    )
    model_t, _, _ = bundled_drafter({"litertlm": in_place})
    self.assertEqual(
        mtp_exportable.drafter_signature_shapes(model_t),
        {
            "mtp_step": {
                "rows": 1,
                "dim": cfg.dim,
                "hidden_dim": 2 * cfg.dim,
                "ring_size": 4,
            },
            "mtp_prime": {
                "rows": 2,
                "dim": cfg.dim,
                "hidden_dim": 2 * cfg.dim,
                "ring_size": 4,
            },
        },
    )
    self.assertEqual(report["options"]["concat_order"], "he")
    self.assertIs(report["lm_head_shared"], True)
    # A bundle without the MTP target side is refused.
    main_bytes = verify.read_prefill_decode_model(source)
    self.assertEqual(
        mtp_main.inspect_main_model(main_bytes, cfg)["verify_widths"], [4]
    )

    def stripped(mutate):
      model = schema.ModelT.InitFromPackedBuf(main_bytes, 0)
      mutate(model)
      return model

    def drop_verify(model):
      model.signatureDefs = [
          s for s in model.signatureDefs if s.signatureKey != b"verify_4"
      ]

    def drop_hidden(model):
      sig = next(s for s in model.signatureDefs if s.signatureKey == b"decode")
      sig.outputs = [o for o in sig.outputs if o.name != b"mtp_hidden"]

    for mutate, message in (
        (drop_verify, "no verify signature"),
        (drop_hidden, "signature 'decode' has 'mtp_hidden' None"),
    ):
      with self.assertRaisesRegex(ValueError, message):
        mtp_main.inspect_main_model(stripped(mutate), cfg)


def reference_crc32c(data: bytes) -> int:
  """CRC-32C (Castagnoli) from its table, independent of the exporter's."""
  table = []
  for byte in range(256):
    crc = byte
    for _ in range(8):
      crc = (crc >> 1) ^ 0x82F63B78 if crc & 1 else crc >> 1
    table.append(crc)
  crc = 0xFFFFFFFF
  for byte in data:
    crc = table[(crc ^ byte) & 0xFF] ^ (crc >> 8)
  return crc ^ 0xFFFFFFFF


# ------------------------------------------------------------------------------
# The command line of the drafter export.
# ------------------------------------------------------------------------------

# A text whose tokens are all different, so that each has one successor.
_PARITY_TEXT = "qwertyuiopasdfghjklzxcvbnmQWERTYUIOPASDFGHJKLZXCVBNM0123456789"


def encode_text(text: str) -> list[int]:
  """Token ids of a text under the fixture's tokenizer."""
  tokenizer = mtp_main.load_tokenizer(fixture().directory)
  return tokenizer.encode(text, add_special_tokens=False)


def planted_checkpoint(concat_order: str) -> str:
  """A checkpoint whose MTP head predicts the next token of `_PARITY_TEXT`.

  The attention and MoE paths are zeroed, and the half of `mtp_linear` that
  multiplies the embedding under `concat_order` maps the embedding of each
  token of the text to the LM head row of its successor. The other half is
  zero, so the head works under that order only.

  Args:
    concat_order: The order of the two inputs of `mtp_linear`. With "eh" the
      embedding is the first half of the input, otherwise the second half.

  Returns:
    The directory of the checkpoint.
  """
  fx = fixture()
  dim = fx.config.dim
  tokens = encode_text(_PARITY_TEXT)
  assert len(set(tokens)) == len(tokens) > 40, tokens
  tensors = dict(fx.tensors)
  table = tensors["tok_embeddings.weight"].astype(np.float64)
  head = tensors["output.weight"].astype(np.float64)
  e = table[tokens[:-1]]
  e = e / np.sqrt((e**2).mean(-1, keepdims=True) + fx.params["norm_eps"])
  e = e * tensors["mtp_norm_e.weight"].astype(np.float64)
  mapping = (np.linalg.pinv(e) @ head[tokens[1:]]).T
  zeros = np.zeros_like(mapping)
  halves = [mapping, zeros] if concat_order == "eh" else [zeros, mapping]
  tensors["mtp_linear.weight"] = to_bf16(np.concatenate(halves, axis=1))
  tensors["mtp_linear.qscale_weight"] = np.ones(
      (dim, 2 * dim // _QUANT_BLOCK), dtype=np.float32
  )
  for name in (
      "mtp_layers.0.attention.wo.weight",
      "mtp_layers.0.shared_experts.w2.weight",
      "mtp_layers.0.routed_expert_up_proj.weight",
  ):
    tensors[name] = np.zeros_like(tensors[name])
  directory = os.path.join(base.new_tmpdir(), f"planted_{concat_order}")
  base.write_checkpoint(directory, fx.params, tensors)
  return directory


def header_only_copy(directory: str) -> str:
  """A copy of a checkpoint whose shards hold no tensor data."""
  copy_dir = os.path.join(base.new_tmpdir(), "headers_only")
  shutil.copytree(directory, copy_dir)
  for name in os.listdir(copy_dir):
    if name.endswith(".safetensors"):
      path = os.path.join(copy_dir, name)
      with open(path, "rb") as f:
        (header_size,) = struct.unpack("<Q", f.read(8))
      with open(path, "r+b") as f:
        f.truncate(8 + header_size)
  return copy_dir


class MtpCliTest(parameterized.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    # The binary has its own flags; a test does not parse a command line.
    mtp_main.FLAGS.mark_as_parsed()

  @contextlib.contextmanager
  def _flags(self, **overrides):
    """Sets flags of the binary as its command line would; restores them."""
    saved = flagsaver.save_flag_values(mtp_main.FLAGS)
    try:
      for name, value in overrides.items():
        if value is None:
          mtp_main.FLAGS[name].value = None
        else:
          mtp_main.FLAGS[name].parse(value)
      yield
    finally:
      flagsaver.restore_flag_values(saved, mtp_main.FLAGS)

  def _main(self, **flag_values):
    """Runs the CLI; returns `(exit code or None, stdout)`."""
    stdout = io.StringIO()
    code = None
    with self._flags(**flag_values), contextlib.redirect_stdout(stdout):
      try:
        mtp_main.main(["export_nemochonk_mtp_main"])
      except SystemExit as exit_info:
        code = exit_info.code
    return code, stdout.getvalue()

  def test_check_mtp_parity_verdicts(self):
    text_file = os.path.join(base.new_tmpdir(), "parity.txt")
    with open(text_file, "w") as f:
      f.write(_PARITY_TEXT)
    num_tokens = len(encode_text(_PARITY_TEXT))
    planted = {order: planted_checkpoint(order) for order in ("eh", "he")}
    for order, other in (("eh", "he"), ("he", "eh")):
      with self.subTest(planted=order):
        # Configured as planted: supported, exit 0.
        code, stdout = self._main(
            input_dir=planted[order],
            check_mtp_parity=True,
            parity_text_file=text_file,
            concat_order=order,
        )
        self.assertEqual(code, 0)
        report = json.loads(stdout)
        self.assertEqual(report["verdict"], order)
        self.assertEqual(report["exit_code"], 0)
        self.assertEqual(report["tokens"], num_tokens)
        self.assertEqual(report["configured"]["concat_order"], order)
        self.assertCountEqual(
            report["variants"],
            ["eh/normed", "eh/raw", "he/normed", "he/raw"],
        )
        gap = report["eh_minus_he_mean_log_prob"]
        self.assertGreater(gap if order == "eh" else -gap, 2.0)
        for feed in ("normed", "raw"):
          good = report["variants"][f"{order}/{feed}"]
          bad = report["variants"][f"{other}/{feed}"]
          for depth in ("depth1", "depth2"):
            self.assertEqual(good[depth]["count"], num_tokens - 3)
            # The planted wiring drafts the text; the other one does not.
            self.assertGreater(good[depth]["top1"], 0.9, (feed, depth))
            self.assertGreater(good[depth]["mrr"], 0.9)
            self.assertEqual(good[depth]["top10"], 1.0)
            self.assertLess(bad[depth]["top1"], 0.2, (feed, depth))
            self.assertLess(
                bad[depth]["mean_log_prob"], good[depth]["mean_log_prob"] - 2.0
            )
        self.assertEqual(report["qscale_probe"]["verdict"], "dequantized")
        # Configured the other way: the data supports the other order, exit 2.
        code, stdout = self._main(
            input_dir=planted[order],
            check_mtp_parity=True,
            parity_text_file=text_file,
            concat_order=other,
        )
        self.assertEqual(code, 2)
        report = json.loads(stdout)
        self.assertEqual(report["verdict"], order)
        self.assertEqual(report["exit_code"], 2)
    # The default order is `eh`.
    report = mtp_main.check_mtp_parity(planted["he"], text=_PARITY_TEXT)
    self.assertEqual(report["configured"]["concat_order"], "eh")
    self.assertEqual((report["verdict"], report["exit_code"]), ("he", 2))
    # A head that predicts under neither order: inconclusive, exit 3.
    report = mtp_main.check_mtp_parity(fixture().directory, text=_PARITY_TEXT)
    self.assertEqual(report["verdict"], "inconclusive")
    self.assertEqual(report["exit_code"], 3)
    self.assertLess(abs(report["eh_minus_he_mean_log_prob"]), 1.0)
    self.assertEqual(report["qscale_probe"]["verdict"], "dequantized")
    # The built-in passage is used without a text file.
    report = mtp_main.check_mtp_parity(planted["eh"], max_tokens=24)
    self.assertEqual(report["tokens"], 24)
    with self.assertRaisesRegex(ValueError, "at least 4"):
      mtp_main.check_mtp_parity(planted["eh"], text="ab")

  def test_invalid_flags(self):
    fx = fixture()
    run = functools.partial(
        mtp_main.run_mtp_export, input_dir=fx.directory, dry_run=True
    )
    self.assertEqual(run()["options"]["ring_size"], _MTP_TOPK)
    for kwargs, message in (
        ({"ring_size": _MTP_TOPK + 1}, "ring_size"),
        ({"ring_size": 0}, "ring_size"),
        ({"prime_rows": 1}, "prime_rows"),
        ({"prime_rows": 9}, "prime_rows"),
        ({"concat_order": "ee"}, "concat_order"),
        ({"h_tap": "mid"}, "h_tap"),
        ({"recur_feed": "both"}, "recur_feed"),
        ({"dense_quant": "recipe"}, "dense_quant"),
        ({"moe_implementation": "fused"}, "moe_implementation"),
        ({"embedder": "maybe"}, "embedder"),
        ({"qscale_mode": "divide"}, "qscale_mode"),
        ({"output_litertlm": "out.litertlm"}, "needs litertlm"),
        ({"dry_run": False}, "Nothing to write"),
    ):
      with self.assertRaisesRegex(ValueError, message, msg=str(kwargs)):
        run(**kwargs)
    # The flags reject unknown values before anything runs.
    for name, value in (
        ("concat_order", "ee"),
        ("h_tap", "mid"),
        ("recur_feed", "both"),
        ("dense_quant", "recipe"),
        ("embedder", "maybe"),
        ("qscale_mode", "divide"),
        ("moe_implementation", "fused"),
        ("ring_size", 0),
    ):
      with self.assertRaises(flags.IllegalFlagValueError, msg=name):
        with self._flags(**{name: value}):
          pass
    with self._flags(input_dir=None):
      with self.assertRaisesRegex(app.UsageError, "input_dir"):
        mtp_main.main(["export_nemochonk_mtp_main"])
    with self._flags(input_dir=fx.directory):
      with self.assertRaisesRegex(app.UsageError, "output_litertlm or"):
        mtp_main.main(["export_nemochonk_mtp_main"])
    with self._flags(input_dir=fx.directory, output_litertlm="x"):
      with self.assertRaisesRegex(app.UsageError, "needs --litertlm"):
        mtp_main.main(["export_nemochonk_mtp_main"])
    with self.assertRaisesRegex(app.UsageError, "positional"):
      mtp_main.main(["export_nemochonk_mtp_main", "extra"])
    # The binary's flags are its own: the same names are flags of the target
    # export, with other values.
    self.assertIsNot(mtp_main.FLAGS, flags.FLAGS)
    self.assertIn("dense_quant", mtp_main.FLAGS)
    self.assertEqual(mtp_main.FLAGS["dense_quant"].default, "auto")
    self.assertEqual(flags.FLAGS["dense_quant"].default, "none")
    self.assertNotIn("litertlm", flags.FLAGS)
    self.assertNotIn("max_blocks", mtp_main.FLAGS)
    # The command line of the binary: its own flags, then absl's; a flag of
    # the target export is a usage error.
    saved = flagsaver.save_flag_values(mtp_main.FLAGS)
    saved_global = flagsaver.save_flag_values()
    try:
      remaining = mtp_main.parse_flags([
          "export_nemochonk_mtp_main",
          f"--input_dir={fx.directory}",
          "--ring_size=4",
          "--concat_order=he",
          "--resident_mtp_experts",
          "--dry_run",
          "--verbosity=0",
      ])
      self.assertEqual(remaining, ["export_nemochonk_mtp_main"])
      self.assertEqual(mtp_main.FLAGS.input_dir, fx.directory)
      self.assertEqual(mtp_main.FLAGS.ring_size, 4)
      self.assertEqual(mtp_main.FLAGS.concat_order, "he")
      self.assertTrue(mtp_main.FLAGS.resident_mtp_experts)
      self.assertTrue(mtp_main.FLAGS.dry_run)
      self.assertIsNone(flags.FLAGS.input_dir)
      self.assertFalse(flags.FLAGS.dry_run)
      with self.assertRaisesRegex(app.UsageError, "max_blocks"):
        mtp_main.parse_flags(["export_nemochonk_mtp_main", "--max_blocks=1"])
      with self.assertRaises(flags.UnrecognizedFlagError):
        mtp_main.parse_flags(["export_nemochonk_mtp_main", "--no_such_flag"])
      with self.assertRaises(flags.IllegalFlagValueError):
        mtp_main.parse_flags(["export_nemochonk_mtp_main", "--h_tap=mid"])
    finally:
      flagsaver.restore_flag_values(saved, mtp_main.FLAGS)
      flagsaver.restore_flag_values(saved_global)
    # Step 1: a verify pass checks at most `depth` drafts.
    depth = mtp_modeling.mtp_depth(fx.config)
    with self.assertRaisesRegex(ValueError, "depth"):
      export_main.run_export(
          input_dir=fx.directory,
          output_dir=base.new_tmpdir(),
          prefill_lengths=[8],
          cache_length=32,
          export_mtp=True,
          verify_widths=[depth + 2],
          dry_run=True,
      )
    with flagsaver.flagsaver(
        input_dir=fx.directory,
        work_dir=os.path.join(base.new_tmpdir(), "work"),
        dry_run=True,
        prefill_lengths=["8"],
        cache_length=32,
        export_mtp=True,
        verify_widths=[str(depth + 2)],
    ):
      with self.assertRaisesRegex(ValueError, "depth"):
        export_main.main(["export_nemochonk_main"])
    for name, value in (("attention_mask_input", "drop"), ("dsa_topk", "0")):
      with self.assertRaises(flags.IllegalFlagValueError, msg=name):
        with flagsaver.as_parsed(**{name: value}):
          pass
    # A checkpoint without a supported MTP head has no drafter.
    params = mtp_params()
    params["mtp"]["norm_strategy"] = "eagle"
    directory = os.path.join(base.new_tmpdir(), "eagle")
    base.write_checkpoint(directory, params, fx.tensors)
    with self.assertRaisesRegex(NotImplementedError, "norm_strategy"):
      mtp_main.run_mtp_export(input_dir=directory, dry_run=True)

  def test_dry_run_report(self):
    fx = fixture()
    # No tensor data is read: the shards hold their headers only.
    checkpoint = header_only_copy(fx.directory)
    before = sorted(os.listdir(checkpoint))
    code, stdout = self._main(input_dir=checkpoint, dry_run=True)
    self.assertIsNone(code)
    report = json.loads(stdout)
    self.assertEqual(sorted(os.listdir(checkpoint)), before)
    self.assertEqual(
        report,
        {
            "input_dir": checkpoint,
            "options": {
                "concat_order": "eh",
                "h_tap": "post_norm",
                "recur_feed": "normed",
                "ring_size": _MTP_TOPK,
                "prime_rows": 4,
                "emit_logits": False,
            },
            "moe_implementation": "custom_op",
            "dense_quant": "none",
            "qscale_mode": "ignore",
            "resident_mtp_experts": False,
            "depth": 3,
            "checkpoint_tensors": {"dense": 18, "experts": 64, "ignored": 15},
            "mtp_bank": {
                "mode": "streamed",
                "group": "tflite_weights",
                "packing": "odml.lut_moe_records.v1",
                "bytes": 4096 + 16 * 3 * 4096,
                "header_bytes": 4096,
                "records": 16,
                "record_bytes": 3 * 4096,
                "record_payload_bytes": 8704,
                "top_k": 4,
                "rows_per_call": {"mtp_step": 1, "mtp_prime": 4},
            },
            "drafter_dense_bytes": None,
            "external_buffer_groups": ["tflite_weights"],
            "main_model": None,
            "embedder": {"policy": "auto", "in_bundle": False, "added": False},
            "warnings": [],
        },
    )
    # With a bundle, the plan follows its main model.
    target = target_bundle()["litertlm"]
    size = os.path.getsize(target)
    output = os.path.join(base.new_tmpdir(), "out", "model.litertlm")
    code, stdout = self._main(
        input_dir=checkpoint,
        litertlm=target,
        output_litertlm=output,
        dry_run=True,
        ring_size=_RING,
        resident_mtp_experts=True,
        concat_order="he",
    )
    self.assertIsNone(code)
    report = json.loads(stdout)
    self.assertEqual(
        report["main_model"],
        {
            "signatures": ["decode", "prefill_8", "verify_4"],
            "verify_widths": [4],
            "prefill_lengths": [8],
            "dense_quant": "none",
        },
    )
    self.assertEqual(report["options"]["prime_rows"], 4)
    self.assertEqual(report["options"]["ring_size"], _RING)
    self.assertEqual(report["options"]["concat_order"], "he")
    self.assertTrue(report["resident_mtp_experts"])
    self.assertEqual(
        report["embedder"],
        {"policy": "auto", "in_bundle": False, "added": True},
    )
    # A resident bank is the same bytes without the records packing, and the
    # LM head is planned to be the main model's.
    self.assertEqual(report["mtp_bank"]["mode"], "resident")
    self.assertEqual(report["mtp_bank"]["packing"], "")
    self.assertEqual(report["mtp_bank"]["bytes"], 4096 + 16 * 3 * 4096)
    self.assertEqual(
        report["mtp_bank"]["rows_per_call"], {"mtp_step": 1, "mtp_prime": 4}
    )
    self.assertEqual(
        report["external_buffer_groups"],
        ["tflite_weights", "tflite_weights:tf_lite_prefill_decode"],
    )
    # Nothing is written.
    self.assertFalse(os.path.exists(os.path.dirname(output)))
    self.assertEqual(os.path.getsize(target), size)
    # A bundle that has an embedder keeps it; a decomposed drafter has no
    # bank.
    report = mtp_main.run_mtp_export(
        input_dir=checkpoint,
        litertlm=drafter_bundle()["litertlm"],
        output_litertlm=output,
        dry_run=True,
        moe_implementation="decomposed",
        prime_rows=2,
    )
    self.assertEqual(
        report["embedder"],
        {"policy": "auto", "in_bundle": True, "added": False},
    )
    self.assertIsNone(report["mtp_bank"])
    self.assertEqual(report["options"]["prime_rows"], 2)


if __name__ == "__main__":
  absltest.main()
