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
"""Tests for the NemoChonk vision export, on tiny synthetic checkpoints."""

import functools
import hashlib
import json
import math
import os
import struct
import tempfile
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
import litert_torch
from litert_torch.generative.export_hf.model_ext.nemochonk import verify_nemochonk_export as verify
from litert_torch.generative.export_hf.model_ext.nemochonk import vision_exportable
from litert_torch.generative.export_hf.model_ext.nemochonk import vision_modeling
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from ai_edge_litert import interpreter as tfl_interpreter  # pylint: disable=g-direct-tensorflow-import

_OSS_BLOCKWISE_DEQUANT_SKIP_REASON = (
    "Requires Converter V2 quant.blockwise_dequantize lowering "
    "(standalone litert-converter or tf-nightly >= 2026-12-04)."
)

# ------------------------------------------------------------------------------
# Fixtures.
# ------------------------------------------------------------------------------

# The `vision_encoder` section of the full-size checkpoint's `params.json`.
_REAL_VISION = {
    "image_token_id": 10,
    "image_break_token_id": 12,
    "image_end_token_id": 13,
    "intermediate_size": 6144,
    "num_hidden_layers": 30,
    "num_attention_heads": 16,
    "mm_projector_id": "patch_merge",
    "spatial_merge_size": 2,
    "hidden_size": 2048,
    "num_channels": 3,
    "image_size": 1540,
    "max_image_size": 1540,
    "patch_size": 14,
    "rope_theta": 10000.0,
    "add_pre_mm_projector_layer_norm": True,
    "adapter_bias": False,
    "projector_gelu_tanh_approximate": True,
}
_REAL_TEXT_DIM = 3072
_GOLDEN_TENSORS = 276
_GOLDEN_BYTES = 3_339_231_232
_GOLDEN_MANIFEST_SHA256 = (
    "aeda97dcd20b97d336af05e65d884639f1b73ebe94c80d10fcb6b1df3837142c"
)

_TINY_TEXT_DIM = 128
_TINY_VOCAB = 512
_TINY_VISION = {
    "image_token_id": 10,
    "image_break_token_id": 12,
    "image_end_token_id": 13,
    "intermediate_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "mm_projector_id": "patch_merge",
    "spatial_merge_size": 2,
    "hidden_size": 32,
    "num_channels": 3,
    "image_size": 64,
    "max_image_size": 64,
    "patch_size": 4,
    "rope_theta": 10000.0,
    "add_pre_mm_projector_layer_norm": True,
    "adapter_bias": False,
    "projector_gelu_tanh_approximate": True,
}

# Bound on the CPU error of a graph with INT8 or INT4 weights against the eager
# tower on the same dequantized weights, relative to the output range. The
# difference is the dynamic-range quantization of the activations.
_QUANT_TOLERANCE = 0.05


def tiny_vision_params(**vision_overrides) -> dict[str, Any]:
  """The fields of a tiny `params.json` the vision export reads."""
  return {
      "dim": _TINY_TEXT_DIM,
      "vocab_size": _TINY_VOCAB,
      "vision_encoder": {**_TINY_VISION, **vision_overrides},
  }


def tiny_special_tokens() -> list[dict[str, Any]]:
  return [
      {"rank": 0, "token_str": "<unk>", "is_control": True},
      {"rank": 1, "token_str": "<s>", "is_control": True},
      {"rank": 2, "token_str": "</s>", "is_control": True},
      {"rank": 3, "token_str": "[INST]", "is_control": True},
      {"rank": 4, "token_str": "[/INST]", "is_control": True},
      {"rank": 10, "token_str": "[IMG]", "is_control": True},
      {"rank": 11, "token_str": "<pad>", "is_control": True},
      {"rank": 12, "token_str": "[IMG_BREAK]", "is_control": True},
      {"rank": 13, "token_str": "[IMG_END]", "is_control": True},
  ]


def _to_bf16_values(array: np.ndarray) -> np.ndarray:
  """Truncates float32 values to the ones BF16 can hold."""
  bits = np.ascontiguousarray(array, dtype=np.float32).view(np.uint32)
  return ((bits >> np.uint32(16)) << np.uint32(16)).view(np.float32)


def tiny_vision_tensors(
    params: dict[str, Any], seed: int = 0
) -> dict[str, np.ndarray]:
  """Random BF16-exact tensors of the vision tower, in the upstream layout."""
  rng = np.random.default_rng(seed)
  vision = params["vision_encoder"]
  d, f = vision["hidden_size"], vision["intermediate_size"]
  p, c, s = vision["patch_size"], vision["num_channels"], 2
  t = params["dim"]
  out = {}

  def weight(name, shape):
    fan_in = int(np.prod(shape[1:]))
    out[name] = _to_bf16_values(
        rng.standard_normal(shape) * (1.5 / math.sqrt(fan_in))
    )

  def norm(name, size):
    out[name] = _to_bf16_values(rng.standard_normal((size,)) * 0.1 + 1.0)

  weight("vision_encoder.patch_conv.weight", (d, c, p, p))
  norm("vision_encoder.ln_pre.weight", d)
  for layer in range(vision["num_hidden_layers"]):
    prefix = f"vision_encoder.transformer.layers.{layer}"
    for name in ("wq", "wk", "wv", "wo"):
      weight(f"{prefix}.attention.{name}.weight", (d, d))
    norm(f"{prefix}.attention_norm.weight", d)
    weight(f"{prefix}.feed_forward.w1.weight", (f, d))
    weight(f"{prefix}.feed_forward.w2.weight", (d, f))
    weight(f"{prefix}.feed_forward.w3.weight", (f, d))
    norm(f"{prefix}.ffn_norm.weight", d)
  norm("pre_mm_projector_norm.weight", d)
  weight("patch_merger.merging_layer.weight", (d, d * s * s))
  weight("vision_language_adapter.w_in.weight", (t, d))
  weight("vision_language_adapter.w_out.weight", (t, t))
  return out


def write_safetensors(path: str, tensors: dict[str, np.ndarray]) -> None:
  """Writes `tensors` as one safetensors file (float as BF16, uint8 as U8)."""
  header = {}
  chunks = []
  offset = 0
  for name, array in tensors.items():
    if array.dtype == np.uint8:
      dtype, raw = "U8", array.tobytes()
    else:
      bits = np.ascontiguousarray(array, dtype=np.float32).view(np.uint32)
      dtype, raw = "BF16", (bits >> np.uint32(16)).astype(np.uint16).tobytes()
    header[name] = {
        "dtype": dtype,
        "shape": list(array.shape),
        "data_offsets": [offset, offset + len(raw)],
    }
    chunks.append(raw)
    offset += len(raw)
  header_bytes = json.dumps(header).encode("utf-8")
  header_bytes += b" " * (-len(header_bytes) % 8)
  with open(path, "wb") as f:
    f.write(struct.pack("<Q", len(header_bytes)))
    f.write(header_bytes)
    for chunk in chunks:
      f.write(chunk)


def new_tmpdir() -> str:
  return tempfile.mkdtemp(dir=absltest.get_default_test_tmpdir())


def write_vision_checkpoint(
    params: dict[str, Any],
    tensors: dict[str, np.ndarray],
    special_tokens: list[dict[str, Any]] | None = None,
) -> str:
  """Writes a checkpoint directory holding only what the vision export reads."""
  directory = new_tmpdir()
  with open(os.path.join(directory, "params.json"), "w") as f:
    json.dump(params, f)
  if special_tokens is None:
    special_tokens = tiny_special_tokens()
  with open(os.path.join(directory, "tekken.json"), "w") as f:
    json.dump({"special_tokens": special_tokens}, f)
  names = list(tensors)
  half = len(names) // 2
  for shard, part in enumerate((names[:half], names[half:])):
    write_safetensors(
        os.path.join(
            directory, f"consolidated-{shard + 1:05d}-of-00002.safetensors"
        ),
        {name: tensors[name] for name in part},
    )
  return directory


class VisionFixture:
  """A tiny vision checkpoint on disk."""

  def __init__(self, seed: int = 0, **vision_overrides):
    self.params = tiny_vision_params(**vision_overrides)
    self.tensors = tiny_vision_tensors(self.params, seed)
    self.directory = write_vision_checkpoint(self.params, self.tensors)
    self.config = vision_modeling.VisionConfig.from_params(self.params)


@functools.cache
def shared_fixture() -> VisionFixture:
  return VisionFixture()


def random_image(grid: vision_modeling.Grid, seed: int = 0) -> np.ndarray:
  rng = np.random.default_rng(seed)
  return rng.standard_normal(
      (1, grid.image_height, grid.image_width, 3)
  ).astype(np.float32)


# ------------------------------------------------------------------------------
# Independent NumPy reference, in float64, on the raw checkpoint tensors in
# their native layout: an NCHW convolution, complex rotations and a
# channel-major patch merger.
# ------------------------------------------------------------------------------


def _np_rms_norm(x, weight, eps=1e-5):
  return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * weight


def _np_gelu(x, tanh_approximate):
  if tanh_approximate:
    return (
        0.5
        * x
        * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x**3)))
    )
  return 0.5 * x * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))


def reference_features(
    params: dict[str, Any], tensors: dict[str, np.ndarray], image: np.ndarray
):
  """Returns `[T, E]` for an NHWC image `[H, W, C]`."""
  vision = params["vision_encoder"]
  w = {name: np.asarray(value, np.float64) for name, value in tensors.items()}
  d, heads = vision["hidden_size"], vision["num_attention_heads"]
  p, s = vision["patch_size"], vision["spatial_merge_size"]
  dh = d // heads
  height, width, channels = image.shape
  gh, gw = height // p, width // p
  n = gh * gw

  # Stride-P convolution over the NCHW image, tokens in raster order.
  nchw = np.asarray(image, np.float64).transpose(2, 0, 1)
  conv = w["vision_encoder.patch_conv.weight"]
  x = np.zeros((n, d))
  for gy in range(gh):
    for gx in range(gw):
      window = nchw[:, gy * p : (gy + 1) * p, gx * p : (gx + 1) * p]
      x[gy * gw + gx] = np.tensordot(conv, window, axes=3)
  assert conv.shape[1] == channels
  x = _np_rms_norm(x, w["vision_encoder.ln_pre.weight"])

  # 2D rotary factors: rows use the even frequencies, columns the odd ones.
  freqs = 1.0 / vision["rope_theta"] ** (np.arange(0, dh, 2) / dh)
  row_angles = np.outer(np.arange(gh), freqs[0::2])
  col_angles = np.outer(np.arange(gw), freqs[1::2])
  cis = np.zeros((gh, gw, dh // 2), dtype=np.complex128)
  for gy in range(gh):
    for gx in range(gw):
      cis[gy, gx] = np.exp(
          1j * np.concatenate([row_angles[gy], col_angles[gx]])
      )
  cis = cis.reshape(n, 1, dh // 2)

  def rotate(v):
    pairs = v.reshape(n, heads, dh // 2, 2)
    rotated = (pairs[..., 0] + 1j * pairs[..., 1]) * cis
    return np.stack([rotated.real, rotated.imag], axis=-1).reshape(n, heads, dh)

  for layer in range(vision["num_hidden_layers"]):
    prefix = f"vision_encoder.transformer.layers.{layer}"
    normed = _np_rms_norm(x, w[f"{prefix}.attention_norm.weight"])
    q = rotate(normed @ w[f"{prefix}.attention.wq.weight"].T)
    k = rotate(normed @ w[f"{prefix}.attention.wk.weight"].T)
    v = (normed @ w[f"{prefix}.attention.wv.weight"].T).reshape(n, heads, dh)
    scores = np.einsum("nhd,mhd->hnm", q, k) / math.sqrt(dh)
    scores -= scores.max(axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs /= probs.sum(axis=-1, keepdims=True)
    mixed = np.einsum("hnm,mhd->nhd", probs, v).reshape(n, d)
    x = x + mixed @ w[f"{prefix}.attention.wo.weight"].T
    normed = _np_rms_norm(x, w[f"{prefix}.ffn_norm.weight"])
    gate = normed @ w[f"{prefix}.feed_forward.w1.weight"].T
    gate = gate / (1.0 + np.exp(-gate))
    up = normed @ w[f"{prefix}.feed_forward.w3.weight"].T
    x = x + (gate * up) @ w[f"{prefix}.feed_forward.w2.weight"].T

  # Patch merger over s x s groups, flattened channel-major like `F.unfold`.
  x = _np_rms_norm(x, w["pre_mm_projector_norm.weight"]).reshape(gh, gw, d)
  th, tw = gh // s, gw // s
  merged = np.zeros((th, tw, d * s * s))
  for i in range(th):
    for j in range(tw):
      group = x[i * s : (i + 1) * s, j * s : (j + 1) * s]  # [ki, kj, c]
      merged[i, j] = group.transpose(2, 0, 1).reshape(-1)
  y = merged @ w["patch_merger.merging_layer.weight"].T
  y = y @ w["vision_language_adapter.w_in.weight"].T
  y = _np_gelu(y, vision.get("projector_gelu_tanh_approximate", True))
  y = y @ w["vision_language_adapter.w_out.weight"].T
  # One row per image token, row by row.
  return y.reshape(th * tw, -1)


# ------------------------------------------------------------------------------
# Config, grid and checkpoint manifest.
# ------------------------------------------------------------------------------


class ConfigTest(parameterized.TestCase):

  def test_real_config_manifest_matches_golden(self):
    config = vision_modeling.VisionConfig.from_params(
        {"dim": _REAL_TEXT_DIM, "vision_encoder": _REAL_VISION}
    )
    self.assertEqual(config.head_dim, 128)
    tensors = vision_modeling.expected_checkpoint_tensors(config)
    self.assertLen(tensors, _GOLDEN_TENSORS)
    self.assertEqual(list(tensors), sorted(tensors))
    self.assertEqual(
        sum(2 * math.prod(shape) for shape in tensors.values()), _GOLDEN_BYTES
    )
    manifest = vision_modeling.manifest_tsv(config)
    self.assertEqual(
        manifest.splitlines()[0],
        "patch_merger.merging_layer.weight\tBF16\t[2048, 8192]\t33554432",
    )
    self.assertEqual(
        hashlib.sha256(manifest.encode("utf-8")).hexdigest(),
        _GOLDEN_MANIFEST_SHA256,
    )
    self.assertEqual(
        vision_modeling.manifest_sha256(manifest), _GOLDEN_MANIFEST_SHA256
    )

  @parameterized.named_parameters(
      ("default", 896, (896, 896), (64, 64), (32, 32), 4096, 1056),
      ("small", "448", (448, 448), (32, 32), (16, 16), 1024, 272),
      ("large", "1344x1344", (1344, 1344), (96, 96), (48, 48), 9216, 2352),
      ("maximum", 1540, (1540, 1540), (110, 110), (55, 55), 12100, 3080),
      ("wide", "448x896", (448, 896), (32, 64), (16, 32), 2048, 528),
      ("tall", (896, 448), (896, 448), (64, 32), (32, 16), 2048, 544),
  )
  def test_real_grids(
      self, size, image, patches, tokens, num_patches, positions
  ):
    config = vision_modeling.VisionConfig.from_params(
        {"dim": _REAL_TEXT_DIM, "vision_encoder": _REAL_VISION}
    )
    grid = vision_modeling.resolve_grid(config, size)
    self.assertEqual((grid.image_height, grid.image_width), image)
    self.assertEqual((grid.patches_height, grid.patches_width), patches)
    self.assertEqual((grid.tokens_height, grid.tokens_width), tokens)
    self.assertEqual(grid.num_patches, num_patches)
    # The encoder returns one row per image token; in a prompt the image also
    # takes one separator per row of tokens.
    self.assertEqual(grid.num_image_tokens, tokens[0] * tokens[1])
    self.assertEqual(grid.num_positions, positions)
    self.assertEqual(grid.num_positions, grid.num_image_tokens + tokens[0])
    self.assertEqual(grid.name, f"{image[0]}x{image[1]}")

  def test_resolve_grids(self):
    config = vision_modeling.VisionConfig.from_params(
        {"dim": _REAL_TEXT_DIM, "vision_encoder": _REAL_VISION}
    )
    grids = vision_modeling.resolve_grids(config, "896,672x1120, 1120x672")
    self.assertEqual(
        [grid.name for grid in grids], ["896x896", "672x1120", "1120x672"]
    )
    self.assertEqual(
        [grid.num_image_tokens for grid in grids], [1024, 960, 960]
    )
    self.assertEqual([grid.num_positions for grid in grids], [1056, 984, 1000])
    self.assertEqual(
        vision_modeling.resolve_grids(config, 896),
        [vision_modeling.resolve_grid(config, 896)],
    )
    self.assertEqual(
        [g.name for g in vision_modeling.resolve_grids(config, [448, "28x56"])],
        ["448x448", "28x56"],
    )
    self.assertEqual(
        [g.name for g in vision_modeling.resolve_grids(config, (896, 448))],
        ["896x448"],
    )
    for sizes, message in (
        ("896,896x896", "896x896 is given twice"),
        ([448, (448, 448)], "448x448 is given twice"),
        ("", "Invalid image size"),
        ("896,", "Invalid image size"),
        ("896,900", "multiple of 28"),
        ([], "At least one image size"),
    ):
      with self.assertRaisesRegex(ValueError, message):
        vision_modeling.resolve_grids(config, sizes)

  @parameterized.named_parameters(
      ("not_a_multiple_of_the_patch", 900, "multiple of 28"),
      ("odd_patch_count", 14 * 63, "multiple of 28"),
      ("zero", 0, "multiple of 28"),
      ("too_large", 1568, "exceeds"),
      ("wide_too_large", "896x1568", "exceeds"),
      ("bad_width", "896x900", "multiple of 28"),
      ("not_a_number", "big", "Invalid image size"),
      ("three_sides", "1x2x3", "Invalid image size"),
      ("negative", "-896", "Invalid image size"),
      ("a_float", 896.0, "Invalid image size"),
      ("a_bool", True, "Invalid image size"),
  )
  def test_rejects_bad_image_size(self, size, message):
    config = vision_modeling.VisionConfig.from_params(
        {"dim": _REAL_TEXT_DIM, "vision_encoder": _REAL_VISION}
    )
    with self.assertRaisesRegex(ValueError, message):
      vision_modeling.resolve_grid(config, size)

  def test_token_layout(self):
    config = shared_fixture().config
    grid = vision_modeling.resolve_grid(config, "16x24")
    self.assertEqual((grid.tokens_height, grid.tokens_width), (2, 3))
    self.assertEqual(
        vision_modeling.image_token_ids(config, grid),
        [10, 10, 10, 12, 10, 10, 10, 13],
    )
    self.assertLen(
        vision_modeling.image_token_ids(config, grid), grid.num_positions
    )
    self.assertEqual(
        vision_modeling.image_token_ids(config, grid).count(10),
        grid.num_image_tokens,
    )
    one_row = vision_modeling.resolve_grid(config, "8x16")
    self.assertEqual(
        vision_modeling.image_token_ids(config, one_row), [10, 10, 13]
    )

  def test_from_params_reads_the_vision_section(self):
    config = vision_modeling.VisionConfig.from_params(tiny_vision_params())
    self.assertEqual(config.hidden_size, 32)
    self.assertEqual(config.text_dim, _TINY_TEXT_DIM)
    self.assertEqual(config.token_stride, 8)
    self.assertEqual(config.patch_dim, 4 * 4 * 3)
    self.assertEqual(config.merge_dim, 4 * 32)
    self.assertTrue(config.gelu_tanh_approximate)
    exact = vision_modeling.VisionConfig.from_params(
        tiny_vision_params(projector_gelu_tanh_approximate=False)
    )
    self.assertFalse(exact.gelu_tanh_approximate)

  @parameterized.named_parameters(
      ("no_section", {"vision_encoder": None}, ValueError, "no 'vision_enc"),
      (
          "partial_section",
          {"vision_encoder": {"hidden_size": 32, "num_hidden_layers": 1}},
          ValueError,
          "lacks: .*patch_size",
      ),
  )
  def test_from_params_rejects_params(self, override, error, message):
    params = {**tiny_vision_params(), **override}
    with self.assertRaisesRegex(error, message):
      vision_modeling.VisionConfig.from_params(params)

  @parameterized.named_parameters(
      ("projector", {"mm_projector_id": "mlp"}, NotImplementedError, "mm_proj"),
      (
          "no_projector_norm",
          {"add_pre_mm_projector_layer_norm": False},
          NotImplementedError,
          "add_pre_mm_projector_layer_norm",
      ),
      ("adapter_bias", {"adapter_bias": True}, NotImplementedError, "adapter_"),
      ("heads", {"num_attention_heads": 3}, ValueError, "multiple of"),
      ("head_dim", {"num_attention_heads": 16}, ValueError, "multiple of 4"),
      ("layers", {"num_hidden_layers": 0}, ValueError, "num_hidden_layers"),
  )
  def test_from_params_rejects_vision_fields(self, override, error, message):
    with self.assertRaisesRegex(error, message):
      vision_modeling.VisionConfig.from_params(tiny_vision_params(**override))


# ------------------------------------------------------------------------------
# Layout folds and tables.
# ------------------------------------------------------------------------------


class LayoutTest(parameterized.TestCase):

  def test_patch_conv_fold_matches_conv2d(self):
    torch.manual_seed(0)
    d, c, p, gh, gw = 5, 3, 4, 2, 3
    weight = torch.randn(d, c, p, p, dtype=torch.float64)
    nhwc = torch.randn(1, gh * p, gw * p, c, dtype=torch.float64)
    want = F.conv2d(nhwc.permute(0, 3, 1, 2), weight, stride=p)
    want = want.flatten(2).transpose(1, 2)  # [1, N, D], raster order.
    patches = nhwc.reshape(gh, p, gw, p * c).permute(0, 2, 1, 3)
    got = patches.reshape(1, gh * gw, p * p * c) @ (
        vision_modeling.fold_patch_conv(weight).T
    )
    self.assertEqual(tuple(got.shape), (1, gh * gw, d))
    np.testing.assert_allclose(got.numpy(), want.numpy(), rtol=0, atol=1e-12)
    with self.assertRaisesRegex(ValueError, "patch convolution"):
      vision_modeling.fold_patch_conv(torch.zeros(5, 3, 4))

  def test_patch_merger_fold_matches_unfold(self):
    torch.manual_seed(0)
    d, s, th, tw, out = 6, 2, 3, 2, 5
    weight = torch.randn(out, d * s * s, dtype=torch.float64)
    x = torch.randn(th * s * tw * s, d, dtype=torch.float64)
    # The checkpoint merger: tokens to an image, then `unfold`.
    image = x.reshape(th * s, tw * s, d).permute(2, 0, 1)[None]
    unfolded = F.unfold(image, kernel_size=s, stride=s)  # [1, D*s*s, h'w']
    want = unfolded.transpose(1, 2) @ weight.T
    groups = x.reshape(th, s, tw, s * d).permute(0, 2, 1, 3)
    got = groups.reshape(1, th * tw, s * s * d) @ (
        vision_modeling.fold_patch_merger(weight, s).T
    )
    np.testing.assert_allclose(got.numpy(), want.numpy(), rtol=0, atol=1e-12)
    with self.assertRaisesRegex(ValueError, "patch merger"):
      vision_modeling.fold_patch_merger(torch.zeros(5, 7), 2)

  def test_folds_keep_dtype_and_values(self):
    weight = torch.randn(4, 3, 2, 2).to(torch.bfloat16)
    folded = vision_modeling.fold_patch_conv(weight)
    self.assertEqual(folded.dtype, torch.bfloat16)
    self.assertCountEqual(folded.flatten().tolist(), weight.flatten().tolist())

  @parameterized.named_parameters(("square", "32"), ("wide", "16x40"))
  def test_rope_tables_match_complex_reference(self, size):
    config = shared_fixture().config
    grid = vision_modeling.resolve_grid(config, size)
    cos, sin = vision_modeling.rope_tables(config, grid)
    n, heads, dh = grid.num_patches, config.num_attention_heads, config.head_dim
    self.assertEqual(tuple(cos.shape), (1, n, 1, dh))
    self.assertEqual(cos.dtype, torch.float32)
    # Complex reference: element pairs times `exp(i * angle)`.
    freqs = 1.0 / config.rope_theta ** (
        torch.arange(0, dh, 2, dtype=torch.float64) / dh
    )
    rows = torch.outer(
        torch.arange(grid.patches_height, dtype=torch.float64), freqs[0::2]
    )
    cols = torch.outer(
        torch.arange(grid.patches_width, dtype=torch.float64), freqs[1::2]
    )
    angles = torch.cat(
        [
            rows[:, None, :].repeat(1, grid.patches_width, 1),
            cols[None, :, :].repeat(grid.patches_height, 1, 1),
        ],
        dim=-1,
    ).reshape(n, 1, dh // 2)
    cis = torch.polar(torch.ones_like(angles), angles)
    torch.manual_seed(0)
    x = torch.randn(1, n, heads, dh, dtype=torch.float64)
    want = torch.view_as_real(
        torch.view_as_complex(x.reshape(1, n, heads, dh // 2, 2)) * cis
    ).reshape(1, n, heads, dh)
    got = vision_modeling.apply_rope(x, cos.double(), sin.double())
    np.testing.assert_allclose(got.numpy(), want.numpy(), rtol=0, atol=1e-6)
    # The first patch is not rotated, and rotations keep the norm.
    np.testing.assert_array_equal(got[0, 0].numpy(), x[0, 0].numpy())
    np.testing.assert_allclose(
        got.norm(dim=-1).numpy(), x.norm(dim=-1).numpy(), rtol=1e-6
    )


# ------------------------------------------------------------------------------
# Eager tower.
# ------------------------------------------------------------------------------


class TowerTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("square", "32", {}),
      ("wide", "16x40", {}),
      ("tall", "48x8", {}),
      ("exact_gelu", "24", {"projector_gelu_tanh_approximate": False}),
  )
  def test_tower_matches_float64_reference(self, size, overrides):
    fixture = (
        VisionFixture(seed=1, **overrides) if overrides else shared_fixture()
    )
    grid = vision_modeling.resolve_grid(fixture.config, size)
    tower = vision_exportable.load_eager_tower(
        fixture.directory, fixture.config, [grid]
    )
    image = random_image(grid)
    with torch.no_grad():
      got = tower(torch.from_numpy(image)).numpy()
    want = reference_features(fixture.params, fixture.tensors, image[0])
    # One row per image token: no separator rows.
    self.assertEqual(got.shape, (1, grid.num_image_tokens, _TINY_TEXT_DIM))
    np.testing.assert_allclose(got[0], want, rtol=0, atol=1e-4)

  def test_tower_shares_parameters_across_image_sizes(self):
    fixture = shared_fixture()
    grids = vision_modeling.resolve_grids(fixture.config, "16x24,32,24x16")
    tower = vision_exportable.load_eager_tower(
        fixture.directory, fixture.config, grids
    )
    self.assertEqual(tower.grids, tuple(grids))
    num_parameters = sum(p.numel() for p in tower.parameters())
    for index, grid in enumerate(grids):
      alone = vision_exportable.load_eager_tower(
          fixture.directory, fixture.config, [grid]
      )
      self.assertEqual(
          sum(p.numel() for p in alone.parameters()), num_parameters
      )
      image = random_image(grid, seed=2)
      with torch.no_grad():
        got = tower(torch.from_numpy(image)).numpy()
        want = alone(torch.from_numpy(image)).numpy()
      np.testing.assert_array_equal(got, want)
      np.testing.assert_allclose(
          got[0],
          reference_features(fixture.params, fixture.tensors, image[0]),
          rtol=0,
          atol=1e-4,
      )
      # Each size has its own RoPE tables.
      self.assertEqual(
          tuple(getattr(tower, f"rope_cos_{index}").shape),
          (1, grid.num_patches, 1, fixture.config.head_dim),
      )
    # Two sizes with as many patches differ only in their RoPE tables.
    self.assertEqual(grids[0].num_patches, grids[2].num_patches)
    self.assertFalse(torch.equal(tower.rope_cos_0, tower.rope_cos_2))

  def test_gelu_variants_differ(self):
    grid = vision_modeling.resolve_grid(shared_fixture().config, "16")
    image = random_image(grid)[0]
    tensors = shared_fixture().tensors
    tanh = reference_features(tiny_vision_params(), tensors, image)
    exact = reference_features(
        tiny_vision_params(projector_gelu_tanh_approximate=False),
        tensors,
        image,
    )
    self.assertGreater(np.abs(tanh - exact).max(), 1e-6)

  def test_tower_rejects_other_image_sizes(self):
    config = shared_fixture().config
    grids = vision_modeling.resolve_grids(config, "16,32")
    tower = vision_modeling.VisionTower(config, grids)
    with self.assertRaisesRegex(ValueError, "must have one of the shapes"):
      tower(torch.zeros(1, 24, 16, 3))
    with self.assertRaisesRegex(ValueError, "at least one image size"):
      vision_modeling.VisionTower(config, [])
    with self.assertRaisesRegex(ValueError, "each given once"):
      vision_modeling.VisionTower(config, [grids[0], grids[0]])


# ------------------------------------------------------------------------------
# Checkpoint reader and preflight.
# ------------------------------------------------------------------------------


def header_only_copy(directory: str) -> str:
  """Copies a checkpoint directory, keeping only the shard headers."""
  out = new_tmpdir()
  for name in os.listdir(directory):
    with open(os.path.join(directory, name), "rb") as f:
      data = f.read()
    if name.endswith(".safetensors"):
      (header_size,) = struct.unpack("<Q", data[:8])
      data = data[: 8 + header_size]
    with open(os.path.join(out, name), "wb") as f:
      f.write(data)
  return out


class PreflightTest(parameterized.TestCase):

  def test_preflight_accepts_the_fixture(self):
    fixture = shared_fixture()
    report = vision_exportable.preflight(fixture.directory, fixture.config)
    self.assertEqual(report["problems"], [])
    self.assertEqual(report["num_tensors"], 4 + 9 * 2 + 2)
    self.assertEqual(report["num_expected_tensors"], report["num_tensors"])
    vision_tensors = fixture.tensors
    self.assertEqual(
        report["checkpoint_bytes"],
        sum(2 * value.size for value in vision_tensors.values()),
    )
    self.assertEqual(
        report["num_parameters"],
        sum(value.size for value in vision_tensors.values()),
    )
    self.assertEqual(
        report["manifest_sha256"],
        vision_modeling.manifest_sha256(
            vision_modeling.manifest_tsv(fixture.config)
        ),
    )
    self.assertEqual(
        report["image_tokens"],
        {
            "image_token": "[IMG]",
            "image_break_token": "[IMG_BREAK]",
            "image_end_token": "[IMG_END]",
        },
    )

  def test_preflight_reads_headers_only(self):
    fixture = shared_fixture()
    want = vision_exportable.preflight(fixture.directory, fixture.config)
    got = vision_exportable.preflight(
        header_only_copy(fixture.directory), fixture.config
    )
    self.assertEqual(got, want)
    self.assertEqual(got["problems"], [])

  def test_preflight_reports_missing_and_misshaped(self):
    fixture = shared_fixture()
    tensors = dict(fixture.tensors)
    del tensors["vision_encoder.transformer.layers.1.attention.wq.weight"]
    tensors["vision_encoder.ln_pre.weight"] = np.zeros((31,), np.float32)
    tensors["patch_merger.merging_layer.weight"] = np.zeros(
        (32, 4 * 32), np.uint8
    )
    tensors["vision_language_adapter.w_in.bias"] = np.zeros((8,), np.float32)
    tensors["vision_encoder.transformer.layers.2.ffn_norm.weight"] = np.zeros(
        (32,), np.float32
    )
    specials = [token for token in tiny_special_tokens() if token["rank"] != 12]
    specials[5]["token_str"] = "[IMAGE]"
    directory = write_vision_checkpoint(fixture.params, tensors, specials)
    report = vision_exportable.preflight(directory, fixture.config)
    problems = "\n".join(report["problems"])
    for message in (
        "layers.1.attention.wq.weight' is missing",
        r"ln_pre.weight' has shape \(31,\), expected \(32,\)",
        "merging_layer.weight' has dtype U8",
        "w_in.bias' is not part of the supported vision tower",
        "layers.2.ffn_norm.weight' is not part of the supported vision tower",
        r"special token 10 is '\[IMAGE\]'; the image_token must be '\[IMG\]'",
        r"special token 12 is None; the image_break_token must be",
    ):
      self.assertRegex(problems, message)
    self.assertLen(report["problems"], 7)
    self.assertEqual(report["num_tensors"], report["num_expected_tensors"] - 1)
    self.assertNotEqual(
        report["manifest_sha256"],
        vision_modeling.manifest_sha256(
            vision_modeling.manifest_tsv(fixture.config)
        ),
    )

  def test_preflight_reports_a_missing_tokenizer(self):
    fixture = shared_fixture()
    # The fixture has no text embedding table: the vision export reads none.
    self.assertNotIn("tok_embeddings.weight", fixture.tensors)
    directory = write_vision_checkpoint(fixture.params, fixture.tensors)
    os.remove(os.path.join(directory, "tekken.json"))
    report = vision_exportable.preflight(directory, fixture.config)
    self.assertLen(report["problems"], 1)
    self.assertRegex(report["problems"][0], "tekken.json is missing")

  def test_checkpoint_reads_tensors(self):
    fixture = shared_fixture()
    with vision_exportable.VisionCheckpoint(fixture.directory) as checkpoint:
      key = "vision_encoder.patch_conv.weight"
      value = checkpoint.read(key)
      self.assertEqual(value.dtype, torch.bfloat16)
      np.testing.assert_array_equal(value.float().numpy(), fixture.tensors[key])
      with self.assertRaises(KeyError):
        checkpoint.read("vision_encoder.missing")

  def test_checkpoint_reports_truncated_and_non_float_tensors(self):
    fixture = shared_fixture()
    tensors = dict(fixture.tensors)
    tensors["pre_mm_projector_norm.weight"] = np.zeros((32,), np.uint8)
    directory = write_vision_checkpoint(fixture.params, tensors)
    with vision_exportable.VisionCheckpoint(directory) as checkpoint:
      with self.assertRaisesRegex(ValueError, "has dtype U8"):
        checkpoint.read("pre_mm_projector_norm.weight")
    with vision_exportable.VisionCheckpoint(
        header_only_copy(fixture.directory)
    ) as checkpoint:
      with self.assertRaisesRegex(ValueError, "is truncated"):
        checkpoint.read("vision_encoder.ln_pre.weight")

  def test_int4_requires_gemm_aligned_grid(self):
    fixture = shared_fixture()
    aligned = vision_modeling.resolve_grids(fixture.config, "64,32x64")
    self.assertEqual([grid.num_patches for grid in aligned], [256, 128])
    vision_exportable.validate_quant("int4", aligned)
    misaligned = vision_modeling.resolve_grid(fixture.config, "32")
    self.assertEqual(misaligned.num_patches, 64)
    for quant in ("int8", "fp32", "fp16"):
      vision_exportable.validate_quant(quant, [misaligned])
    with self.assertRaisesRegex(ValueError, "multiple of 128.*32x32 has 64"):
      vision_exportable.validate_quant("int4", [misaligned])
    # Every bucket must be aligned.
    with self.assertRaisesRegex(ValueError, "multiple of 128.*32x32 has 64"):
      vision_exportable.validate_quant("int4", aligned + [misaligned])
    with self.assertRaisesRegex(ValueError, "multiple of 128"):
      vision_exportable.export_vision_tflite(
          fixture.directory,
          fixture.config,
          [misaligned],
          quant="int4",
          work_dir=new_tmpdir(),
      )
    with self.assertRaisesRegex(ValueError, "Unknown vision_quant"):
      vision_exportable.validate_quant("int2", aligned)
    # The full-size tower: the largest grid cannot be INT4.
    real = vision_modeling.VisionConfig.from_params(
        {"dim": _REAL_TEXT_DIM, "vision_encoder": _REAL_VISION}
    )
    vision_exportable.validate_quant(
        "int4", vision_modeling.resolve_grids(real, "448,896,1344,672x1120")
    )
    with self.assertRaisesRegex(ValueError, "1540x1540 has 12100 patches"):
      vision_exportable.validate_quant(
          "int4", vision_modeling.resolve_grids(real, "896,1540")
      )


# ------------------------------------------------------------------------------
# Exported graph.
# ------------------------------------------------------------------------------

# The buckets exported per recipe: a non-square and a square one. The INT4
# kernel needs a multiple of 128 patches.
_EXPORT_SIZES = {
    "fp32": "16x24,32",
    "int8": "16x24,32",
    "int4": "64,32x64",
    "fp16": "16x24,32",
}
_QUANTS = tuple((quant, quant) for quant in _EXPORT_SIZES)


def skip_unless_lowered(test: absltest.TestCase, quant: str) -> None:
  """Skips an INT4 case when the converter cannot lower its weights."""
  if quant == "int4" and litert_torch.config.in_oss:
    test.skipTest(_OSS_BLOCKWISE_DEQUANT_SKIP_REASON)


@functools.cache
def exported(
    quant: str, sizes: str | None = None
) -> tuple[str, tuple[vision_modeling.Grid, ...]]:
  """Exports the shared fixture with a recipe; returns `(path, grids)`."""
  fixture = shared_fixture()
  grids = vision_modeling.resolve_grids(
      fixture.config, sizes or _EXPORT_SIZES[quant]
  )
  path = vision_exportable.export_vision_tflite(
      fixture.directory,
      fixture.config,
      grids,
      quant=quant,
      work_dir=os.path.join(new_tmpdir(), "vision"),
  )
  return path, tuple(grids)


def run_tflite(path: str, key: str, image: np.ndarray) -> np.ndarray:
  interpreter = tfl_interpreter.Interpreter(
      model_path=path,
      experimental_op_resolver_type=(
          tfl_interpreter.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
      ),
  )
  runner = interpreter.get_signature_runner(key)
  return np.array(runner(images=image)["features"])


def signature_def(model_t, key: str):
  (sig,) = [s for s in model_t.signatureDefs if s.signatureKey.decode() == key]
  return sig


def tensor_bytes(model_t, tensor, model_bytes: bytes) -> bytes | None:
  """The constant payload of a tensor, inline or behind the flatbuffer."""
  buffer = model_t.buffers[tensor.buffer]
  if buffer.data is not None and len(buffer.data):
    return bytes(bytearray(buffer.data))
  offset, size = int(buffer.offset or 0), int(buffer.size or 0)
  if offset > 1 and size > 0:
    return model_bytes[offset : offset + size]
  return None


def buffer_bytes(model_bytes: bytes) -> int:
  """The bytes of all constants of a model, inline or behind the flatbuffer."""
  total = 0
  for buffer in verify.load_model(model_bytes).buffers:
    if buffer.data is not None and len(buffer.data):
      total += len(buffer.data)
    elif int(buffer.offset or 0) > 1:
      total += int(buffer.size or 0)
  return total


def weight_payloads(
    model_bytes: bytes, key: str
) -> list[tuple[str, tuple[int, ...], bytes | None]]:
  """`(tensor type name, shape, payload)` of every FC weight, in op order."""
  model_t = verify.load_model(model_bytes)
  subgraph = model_t.subgraphs[signature_def(model_t, key).subgraphIndex]
  dequantized = {}
  for op in subgraph.operators:
    if vision_exportable.builtin_name(model_t, op) == "DEQUANTIZE":
      dequantized[op.outputs[0]] = op.inputs[0]
  out = []
  for op in subgraph.operators:
    if vision_exportable.builtin_name(model_t, op) != "FULLY_CONNECTED":
      continue
    index = op.inputs[1]
    tensor = subgraph.tensors[dequantized.get(index, index)]
    out.append((
        vision_exportable.tensor_type_name(tensor),
        tuple(tensor.shape),
        tensor_bytes(model_t, tensor, model_bytes),
    ))
  return out


def eager_tower_for(quant: str, grids):
  """The eager tower holding the weights an export of `quant` stands for."""
  fixture = shared_fixture()
  tower = vision_exportable.load_eager_tower(
      fixture.directory, fixture.config, grids
  )
  plan = vision_exportable.linear_quant_plan(tower, quant)
  with torch.no_grad():
    for name, kind in plan.items():
      weight = tower.get_submodule(name).weight
      weight.copy_(vision_exportable.dequantized_weight(weight, kind))
  return tower, plan


class GraphTest(parameterized.TestCase):

  @parameterized.named_parameters(*_QUANTS)
  def test_signature_contract(self, quant):
    skip_unless_lowered(self, quant)
    path, grids = exported(quant)
    config = shared_fixture().config
    model_t = verify.load_model(path)
    self.assertLen(grids, 2)
    # One signature per bucket, named after its image size.
    self.assertCountEqual(
        verify.signature_keys(model_t),
        [f"vision_{g.image_height}x{g.image_width}" for g in grids],
    )
    float32 = vision_exportable.schema.TensorType.FLOAT32
    for grid in grids:
      key = vision_exportable.signature_key(grid)
      self.assertEqual(key, f"vision_{grid.image_height}x{grid.image_width}")
      sig = signature_def(model_t, key)
      tensors = model_t.subgraphs[sig.subgraphIndex].tensors
      # Exactly one input: there is no `patch_attention_mask`.
      self.assertEqual([m.name.decode() for m in sig.inputs], ["images"])
      self.assertEqual([m.name.decode() for m in sig.outputs], ["features"])
      images = tensors[sig.inputs[0].tensorIndex]
      features = tensors[sig.outputs[0].tensorIndex]
      self.assertEqual(
          list(images.shape), [1, grid.image_height, grid.image_width, 3]
      )
      # One row per image token; the row separators are not in the output.
      self.assertEqual(
          list(features.shape),
          [1, grid.tokens_height * grid.tokens_width, config.text_dim],
      )
      self.assertEqual(images.type, float32)
      self.assertEqual(features.type, float32)
      for tensor in (images, features):
        if tensor.shapeSignature is not None:
          self.assertEqual(list(tensor.shapeSignature), list(tensor.shape))
    self.assertEqual(
        vision_exportable.check_vision_graph(path, config, grids, quant=quant),
        [],
    )
    self.assertEqual(
        vision_exportable.check_vision_graph(path, config, grids), []
    )

  @parameterized.named_parameters(*_QUANTS)
  def test_ops_are_allow_listed(self, quant):
    skip_unless_lowered(self, quant)
    path, grids = exported(quant)
    extra = {"DEQUANTIZE"} if quant == "fp16" else set()
    self.assertEqual(
        vision_exportable.TRT_ALLOWED_OPS,
        {
            "RESHAPE",
            "TRANSPOSE",
            "FULLY_CONNECTED",
            "STABLEHLO_COMPOSITE",
            "MUL",
            "ADD",
            "LOGISTIC",
            "SLICE",
            "CONCATENATION",
            "GELU",
        },
    )
    for grid in grids:
      counts = vision_exportable.op_counts(
          path, vision_exportable.signature_key(grid)
      )
      self.assertEqual(
          set(counts) - vision_exportable.TRT_ALLOWED_OPS, extra, msg=counts
      )
      for name in (
          "STRIDED_SLICE",
          "NEG",
          "EXPAND_DIMS",
          "SQUEEZE",
          "BROADCAST_TO",
          "GATHER",
          "POW",
          "CONV_2D",
          "BATCH_MATMUL",
          "SOFTMAX",
          "CAST",
      ):
        self.assertNotIn(name, counts)
    with self.assertRaisesRegex(ValueError, "has 2 signatures; name one"):
      vision_exportable.op_counts(path)

  @parameterized.named_parameters(*_QUANTS)
  def test_composite_counts_and_attributes(self, quant):
    path, grids = exported(quant)
    config = shared_fixture().config
    layers = config.num_hidden_layers
    model_t = verify.load_model(path)
    for grid in grids:
      key = vision_exportable.signature_key(grid)
      counts = vision_exportable.op_counts(model_t, key)
      self.assertEqual(counts["FULLY_CONNECTED"], 7 * layers + 4)
      self.assertEqual(counts["GELU"], 1)
      self.assertEqual(counts["STABLEHLO_COMPOSITE"], 3 * layers + 2)
      subgraph = model_t.subgraphs[signature_def(model_t, key).subgraphIndex]
      composites = {
          "odml.rms_norm": [],
          "odml.scaled_dot_product_attention": [],
      }
      for marker in verify.marker_ops(model_t, key):
        composites[marker.name].append(marker.op)
      self.assertLen(composites["odml.rms_norm"], 2 * layers + 2)
      self.assertLen(composites["odml.scaled_dot_product_attention"], layers)
      for op in composites["odml.rms_norm"]:
        attrs = verify.composite_attrs(op)
        self.assertEqual(sorted(attrs), ["epsilon"])
        self.assertAlmostEqual(attrs["epsilon"], 1e-5, delta=1e-10)
        self.assertLen(op.inputs, 2)
      heads = [1, grid.num_patches, config.num_attention_heads, config.head_dim]
      for op in composites["odml.scaled_dot_product_attention"]:
        attrs = verify.composite_attrs(op)
        self.assertEqual(sorted(attrs), ["scale"])
        self.assertAlmostEqual(
            attrs["scale"], 1.0 / math.sqrt(config.head_dim), delta=1e-6
        )
        # Three operands: there is no mask.
        self.assertLen(op.inputs, 3)
        for index in op.inputs:
          self.assertEqual(list(subgraph.tensors[index].shape), heads)

  @parameterized.named_parameters(*_QUANTS)
  def test_rank_at_most_four(self, quant):
    path, _ = exported(quant)
    model_t = verify.load_model(path)
    for subgraph in model_t.subgraphs:
      for tensor in subgraph.tensors:
        shape = [] if tensor.shape is None else list(tensor.shape)
        self.assertLessEqual(len(shape), 4, msg=tensor.name)
        if tensor.shapeSignature is not None:
          self.assertNotIn(-1, list(tensor.shapeSignature), msg=tensor.name)

  @parameterized.named_parameters(
      ("fp32", "fp32", {"FLOAT32": 18}),
      ("int8", "int8", {"INT8": 17, "FLOAT32": 1}),
      ("int4", "int4", {"INT4": 14, "INT8": 3, "FLOAT32": 1}),
      ("fp16", "fp16", {"FLOAT16": 18}),
  )
  def test_quant_storage_types(self, quant, want):
    skip_unless_lowered(self, quant)
    path, grids = exported(quant)
    fixture = shared_fixture()
    config = fixture.config
    for grid in grids:
      self.assertEqual(
          vision_exportable.weight_types(
              path, vision_exportable.signature_key(grid)
          ),
          want,
      )
    self.assertEqual(
        vision_exportable.expected_weight_types(config, quant), want
    )
    self.assertEqual(sum(want.values()), 7 * config.num_hidden_layers + 4)
    # The patch embedding reads the pixels: in the INT8 and INT4 recipes it is
    # the one float weight, and it holds the checkpoint values exactly.
    with open(path, "rb") as f:
      payloads = weight_payloads(
          f.read(), vision_exportable.signature_key(grids[0])
      )
    patch_shape = (config.hidden_size, config.patch_dim)
    (patch_embed,) = [p for p in payloads if p[1] == patch_shape]
    others = {p[0] for p in payloads if p[1] != patch_shape}
    if quant in ("int8", "int4"):
      self.assertEqual(patch_embed[0], "FLOAT32")
      self.assertNotIn("FLOAT32", others)
      with vision_exportable.VisionCheckpoint(fixture.directory) as checkpoint:
        folded = vision_modeling.fold_patch_conv(
            checkpoint.read("vision_encoder.patch_conv.weight")
        )
      np.testing.assert_array_equal(
          np.frombuffer(patch_embed[2], np.float32).reshape(patch_shape),
          folded.float().numpy(),
      )
      plan = vision_exportable.linear_quant_plan(
          vision_modeling.VisionTower(config, grids), quant
      )
      self.assertEqual(plan["patch_embed"], "float")
      self.assertEqual(
          {name for name, kind in plan.items() if kind == "float"},
          {"patch_embed"},
      )
    else:
      self.assertEqual(others, {patch_embed[0]})
    # The graph check tells the recipes apart.
    other = "fp32" if quant != "fp32" else "int8"
    if _EXPORT_SIZES[other] == _EXPORT_SIZES[quant]:
      path_other, grids_other = exported(other)
      problems = vision_exportable.check_vision_graph(
          path_other, config, grids_other, quant=quant
      )
      self.assertNotEmpty(problems)
      self.assertRegex("\n".join(problems), "weights are stored as")

  @parameterized.named_parameters(*_QUANTS)
  def test_multi_bucket_shares_weights(self, quant):
    skip_unless_lowered(self, quant)
    path, grids = exported(quant)
    keys = [vision_exportable.signature_key(grid) for grid in grids]
    self.assertLen(keys, 2)
    first = vision_exportable.fully_connected_weights(path, keys[0])
    second = vision_exportable.fully_connected_weights(path, keys[1])
    # Both signatures read the same 18 constants: the weights are stored once.
    self.assertLen(first, 18)
    self.assertEqual(second, first)
    self.assertLen({storage for _, storage in first}, 18)
    with open(path, "rb") as f:
      model_bytes = f.read()
    payloads = weight_payloads(model_bytes, keys[0])
    self.assertEqual(weight_payloads(model_bytes, keys[1]), payloads)
    # Next to a one-bucket export, the constants of the file grow by the
    # second bucket's RoPE tables and shapes: by less than a copy of the
    # weights.
    first_size = _EXPORT_SIZES[quant].split(",")[0]
    single_path, single_grids = exported(quant, first_size)
    self.assertEqual(single_grids, grids[:1])
    with open(single_path, "rb") as f:
      single_bytes = f.read()
    self.assertEqual(weight_payloads(single_bytes, keys[0]), payloads)
    weight_bytes = sum(len(payload) for _, _, payload in payloads)
    self.assertGreater(weight_bytes, 0)
    growth = buffer_bytes(model_bytes) - buffer_bytes(single_bytes)
    self.assertGreater(growth, 0)
    self.assertLess(growth, weight_bytes)

  @parameterized.named_parameters(
      ("fp32", "fp32", 1e-4),
      ("fp16", "fp16", 1e-3),
      ("int8", "int8", None),
      ("int4", "int4", None),
  )
  def test_tflite_matches_eager(self, quant, atol):
    skip_unless_lowered(self, quant)
    path, grids = exported(quant)
    tower, plan = eager_tower_for(quant, grids)
    if atol is None:
      self.assertIn(quant, set(plan.values()))
    else:
      self.assertEqual(set(plan.values()), {"float"})
    # A square and a non-square bucket.
    self.assertLen({grid.image_height == grid.image_width for grid in grids}, 2)
    for grid in grids:
      image = random_image(grid, seed=3)
      with torch.no_grad():
        want = tower(torch.from_numpy(image)).numpy()
      got = run_tflite(path, vision_exportable.signature_key(grid), image)
      self.assertEqual(got.shape, want.shape)
      self.assertEqual(got.shape, (1, grid.num_image_tokens, _TINY_TEXT_DIM))
      tolerance = atol
      if tolerance is None:
        tolerance = _QUANT_TOLERANCE * float(want.max() - want.min())
      np.testing.assert_allclose(got, want, rtol=0, atol=tolerance)

  def test_bf16_is_refused(self):
    fixture = shared_fixture()
    grids = vision_modeling.resolve_grids(fixture.config, "16")
    self.assertEqual(
        vision_exportable.VISION_QUANTS, ("int8", "int4", "fp32", "fp16")
    )
    self.assertEqual(vision_exportable.DEFAULT_VISION_QUANT, "int8")
    message = r"'bf16' is not supported(.|\n)*FLOAT32(.|\n)*'fp16'(.|\n)*'fp32'"
    with self.assertRaisesRegex(ValueError, message):
      vision_exportable.validate_quant("bf16", grids)
    work_dir = os.path.join(new_tmpdir(), "vision")
    with self.assertRaisesRegex(ValueError, message):
      vision_exportable.export_vision_tflite(
          fixture.directory,
          fixture.config,
          grids,
          quant="bf16",
          work_dir=work_dir,
      )
    self.assertFalse(os.path.exists(work_dir))

  def test_fp16_stores_bf16_values_exactly(self):
    path, grids = exported("fp16")
    fixture = shared_fixture()
    with open(path, "rb") as f:
      weights = weight_payloads(
          f.read(), vision_exportable.signature_key(grids[0])
      )
    self.assertLen(weights, 18)
    stored = {}
    for type_name, shape, payload in weights:
      self.assertEqual(type_name, "FLOAT16")
      stored.setdefault(shape, []).append(
          np.frombuffer(payload, np.float16).reshape(shape).astype(np.float32)
      )
    tower = vision_modeling.VisionTower(fixture.config, grids)
    linears = [
        name
        for name, module in tower.named_modules()
        if isinstance(module, nn.Linear)
    ]
    self.assertLen(linears, 18)
    num_exact = num_values = 0
    with vision_exportable.VisionCheckpoint(fixture.directory) as checkpoint:
      for name in linears:
        value = vision_modeling.resolve_parameter(
            f"{name}.weight", checkpoint.read, fixture.config
        )
        self.assertEqual(value.dtype, torch.bfloat16)
        want = value.float().numpy()
        # FLOAT16 holds a BF16 value exactly from 2**-17 up; below, it rounds
        # to a multiple of 2**-24.
        exact = np.abs(want) >= 2.0**-17
        matches = [
            got
            for got in stored[want.shape]
            if np.array_equal(
                got[exact].view(np.uint32), want[exact].view(np.uint32)
            )
            and np.all(np.abs(got - want)[~exact] <= 2.0**-25)
        ]
        self.assertLen(matches, 1, msg=name)
        num_exact += int(exact.sum())
        num_values += want.size
    self.assertGreater(num_exact, 0.999 * num_values)

  def test_check_vision_graph_reports_a_wrong_graph(self):
    path, grids = exported("fp32")
    config = shared_fixture().config
    # Another set of buckets: fewer, more, or other sizes.
    for other in ("16x24", "16x24,32,64", "16,32"):
      problems = vision_exportable.check_vision_graph(
          path, config, vision_modeling.resolve_grids(config, other)
      )
      self.assertLen(problems, 1)
      self.assertRegex(
          problems[0],
          r"signatures are \['vision_16x24', 'vision_32x32'\], expected",
      )
    exact = vision_modeling.VisionConfig.from_params(
        tiny_vision_params(projector_gelu_tanh_approximate=False)
    )
    self.assertEqual(
        vision_exportable.check_vision_graph(path, exact, grids),
        [
            "[vision_16x24] GELU has approximate=True, expected False.",
            "[vision_32x32] GELU has approximate=True, expected False.",
        ],
    )
    deeper = vision_modeling.VisionConfig.from_params(
        tiny_vision_params(num_hidden_layers=3)
    )
    problems = "\n".join(
        vision_exportable.check_vision_graph(path, deeper, grids)
    )
    self.assertRegex(
        problems, r"\[vision_16x24\] 18 FULLY_CONNECTED ops, expected 25"
    )
    self.assertRegex(problems, r"\[vision_32x32\] composites are")


if __name__ == "__main__":
  absltest.main()
