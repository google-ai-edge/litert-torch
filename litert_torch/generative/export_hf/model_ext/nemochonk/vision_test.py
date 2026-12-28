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

import base64
import contextlib
import functools
import hashlib
import io
import json
import math
import os
import struct
import tempfile
from typing import Any

from absl import flags
from absl.testing import absltest
from absl.testing import flagsaver
from absl.testing import parameterized
from google.protobuf import descriptor_pb2
from google.protobuf import descriptor_pool
from google.protobuf import message_factory
from google.protobuf import text_format
import litert_torch
from litert_torch.generative.export_hf.core import exportable_module_config
from litert_torch.generative.export_hf.model_ext.nemochonk import config as config_lib
from litert_torch.generative.export_hf.model_ext.nemochonk import export_nemochonk_main as export_main
from litert_torch.generative.export_hf.model_ext.nemochonk import export_nemochonk_vision_main as vision_main
from litert_torch.generative.export_hf.model_ext.nemochonk import extension as extension_lib
from litert_torch.generative.export_hf.model_ext.nemochonk import verify_nemochonk_export as verify
from litert_torch.generative.export_hf.model_ext.nemochonk import vision_exportable
from litert_torch.generative.export_hf.model_ext.nemochonk import vision_modeling
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

import litert_lm_builder as litertlm_builder
from litert_lm_builder.runtime.proto import llm_metadata_pb2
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


# ------------------------------------------------------------------------------
# Bundle: a tiny text and vision checkpoint exported together.
# ------------------------------------------------------------------------------

_TEXT_PATTERN = "M-M*EME"
_NUM_SPECIAL = 40
_SHARED_HIDDEN = 96
_BUNDLE_IMAGE_SIZES = "16x24,32"

# The Tekken pre-tokenization regex.
_TEKKEN_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*"
    r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?"
    r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|"
    r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def tiny_text_params() -> dict[str, Any]:
  """A tiny `params.json` in the upstream layout, with the tiny vision tower."""
  return {
      "dim": _TINY_TEXT_DIM,
      "n_layers": len(_TEXT_PATTERN),
      "head_dim": 16,
      "hidden_dim": 256,
      "n_heads": 4,
      "n_kv_heads": 1,
      "rope_theta": 10000.0,
      "norm_eps": 1e-5,
      "vocab_size": _TINY_VOCAB,
      "tied_embeddings": False,
      "max_position_embeddings": 4096,
      "ragged_attention": None,
      "nope": "nope",
      "ssmax_scaling": False,
      "lerope": False,
      "dsa": {
          "topk": 16,
          "n_heads": 2,
          "head_dim": 16,
          "rope_head_dim": 0,
          "match_nope": True,
          "ssmax_scaling": False,
          "norm_eps": 1e-6,
          "sharing": "off,off,off,full,off,off,off",
          "fp8_indexer": True,
          "fp8_kv_cache": True,
      },
      "moe": {
          "route_every_n": 1,
          "first_k_dense_replace": 0,
          "num_experts": 16,
          "num_experts_per_tok": 4,
          "num_expert_groups": 1,
          "num_expert_groups_per_tok": 1,
          "routed_scale": 2.5,
          "expert_hidden_dim": 128,
          "num_shared_experts": 1,
          "expert_latent_dim": 64,
          "expert_latent_rms_norm": True,
          "shortcut_moe_pos1": True,
          "experts_fake_quant": "mxfp4",
          "renorm_strategy": "NORMALIZED_SIGMOID",
          "use_load_balancing_bias": True,
          "router_bias_space": "score",
      },
      "vision_encoder": dict(_TINY_VISION),
      "mtp": {"n_layers": 1, "depth": 1},
      "hybrid_layer_pattern": _TEXT_PATTERN,
      "layer_naming_convention": "megatron",
      "ffn_type": "squared_relu",
      "squared_relu_tanh_clamp_scale": 2.0,
      "unemb_logits_in_fp32": True,
      "gdp": {
          "n_qk_heads": 2,
          "n_v_heads": 2,
          "qk_head_dim": 16,
          "v_head_dim": 8,
          "conv_kernel_size": 4,
          "output_gate": "mamba2",
          "decay": {"activation": "softplus", "lower_bound": None},
          "num_householder": 3,
      },
      "residual": {
          "residual_discount": None,
          "wide_residual": {
              "num_residuals": 3,
              "wide_embedding": False,
              "write_init_scale": 0.01,
              "retention": {"init": 0.999, "max_forget": 0.1},
          },
      },
      "quantization": {"qformat_weight": "fp8_e4m3", "block_size_in": 32},
      "converted": {"PackMxfp4RoutedExperts": True},
  }


def tiny_tekken(vocab_size: int = _TINY_VOCAB) -> dict[str, Any]:
  """A small Tekken tokenizer with the image tokens among its specials."""
  tokens = [bytes([b]) for b in range(256)] + [b"th", b"he", b"the", b" t"]
  filler = 0
  while len(tokens) < vocab_size - _NUM_SPECIAL:
    tokens.append(bytes([1, filler]))
    filler += 1
  return {
      "config": {
          "pattern": _TEKKEN_PATTERN,
          "num_vocab_tokens": vocab_size,
          "default_vocab_size": vocab_size,
          "default_num_special_tokens": _NUM_SPECIAL,
          "version": "v15",
      },
      "special_tokens": tiny_special_tokens(),
      "vocab": [
          {
              "rank": rank,
              "token_bytes": base64.b64encode(raw).decode("ascii"),
              "token_str": None,
          }
          for rank, raw in enumerate(tokens)
      ],
  }


def tiny_text_tensors(
    params: dict[str, Any], seed: int = 0
) -> dict[str, np.ndarray]:
  """Random text tensors: float (BF16-exact) dense, uint8 MXFP4 experts."""
  rng = np.random.default_rng(seed)
  dim = params["dim"]
  streams = params["residual"]["wide_residual"]["num_residuals"]
  gdp = params["gdp"]
  heads, kd, vd = gdp["n_qk_heads"], gdp["qk_head_dim"], gdp["v_head_dim"]
  steps, kernel = gdp["num_householder"], gdp["conv_kernel_size"]
  hq, hkv, dh = params["n_heads"], params["n_kv_heads"], params["head_dim"]
  dsa, moe = params["dsa"], params["moe"]
  out = {}

  def dense(name, shape, scale=0.05, mean=0.0):
    out[name] = _to_bf16_values(rng.standard_normal(shape) * scale + mean)

  def packed(name, rows, cols):
    out[name] = rng.integers(0, 256, size=(rows, cols // 2), dtype=np.uint8)
    out[f"{name}_scale"] = rng.integers(
        120, 127, size=(rows, cols // 32), dtype=np.uint8
    )

  def connection(prefix):
    dense(f"{prefix}.reader.read_logit", (streams,), 0.5)
    dense(f"{prefix}.writer.discount.retention_logit", (streams,), 0.5)
    dense(f"{prefix}.writer.write_logit", (streams,), 0.5)

  dense("tok_embeddings.weight", (params["vocab_size"], dim), 0.5)
  dense("output.weight", (params["vocab_size"], dim))
  dense("norm.weight", (dim,), 0.1, 1.0)
  dense("wide_residual_readout.read_logit", (streams,), 0.5)
  for block in config_lib.parse_block_schedule(params["hybrid_layer_pattern"]):
    mp = f"layers.{block.mixer_layer}"
    ap = f"{mp}.attention"
    connection(f"{mp}.attention_connection")
    dense(f"{mp}.attention_norm.weight", (dim,), 0.1, 1.0)
    if block.is_gdp:
      dense(f"{ap}.wq.weight", (heads * kd, dim))
      dense(f"{ap}.wk.weight", (heads * steps * kd, dim))
      dense(f"{ap}.wv.weight", (heads * steps * vd, dim))
      dense(f"{ap}.w_decay.weight", (heads, dim))
      dense(f"{ap}.w_beta.weight", (heads * steps, dim))
      dense(f"{ap}.wo_gate.weight", (heads * vd, dim))
      dense(f"{ap}.q_conv1d.weight", (heads * kd, 1, kernel), 0.3)
      dense(f"{ap}.k_conv1d.weight", (heads * steps * kd, 1, kernel), 0.3)
      dense(f"{ap}.v_conv1d.weight", (heads * steps * vd, 1, kernel), 0.3)
      dense(f"{ap}.decay.A_log", (heads,), 0.5)
      dense(f"{ap}.decay.dt_bias", (heads,), 0.5)
      dense(f"{ap}.o_norm.weight", (heads * vd,), 0.1, 1.0)
      dense(f"{ap}.wo.weight", (dim, heads * vd))
    else:
      hi, di = dsa["n_heads"], dsa["head_dim"]
      dense(f"{ap}.wq.weight", (hq * dh, dim))
      dense(f"{ap}.wk.weight", (hkv * dh, dim))
      dense(f"{ap}.wv.weight", (hkv * dh, dim))
      dense(f"{ap}.wo.weight", (dim, hq * dh))
      dense(f"{ap}.indexer.q_input_norm.weight", (dim,), 0.1, 1.0)
      dense(f"{ap}.indexer.q_input_norm.bias", (dim,))
      dense(f"{ap}.indexer.wq_b.weight", (hi * di, dim))
      dense(f"{ap}.indexer.wk.weight", (di, dim))
      dense(f"{ap}.indexer.k_norm.weight", (di,), 0.1, 1.0)
      dense(f"{ap}.indexer.k_norm.bias", (di,))
      dense(f"{ap}.indexer.weights_proj.weight", (hi, dim))
    if block.ffn_layer is None:
      continue
    fp = f"layers.{block.ffn_layer}"
    connection(f"{fp}.ffn_connection")
    dense(f"{fp}.ffn_norm.weight", (dim,), 0.1, 1.0)
    if block.has_dense_ffn:
      dense(f"{fp}.ffn.ffn.w1.weight", (params["hidden_dim"], dim))
      dense(f"{fp}.ffn.ffn.w2.weight", (dim, params["hidden_dim"]))
    else:
      latent, hidden = moe["expert_latent_dim"], moe["expert_hidden_dim"]
      dense(f"{fp}.shortcut_moe_reader.read_logit", (streams,), 0.5)
      dense(f"{fp}.shortcut_moe_pre_norm.weight", (dim,), 0.1, 1.0)
      dense(f"{fp}.gate.weight", (moe["num_experts"], dim))
      dense(f"{fp}.router_biases", (moe["num_experts"],))
      dense(f"{fp}.routed_expert_down_proj.weight", (latent, dim))
      for expert in range(moe["num_experts"]):
        packed(f"{fp}.experts.{expert}.w1.weight", hidden, latent)
        packed(f"{fp}.experts.{expert}.w2.weight", latent, hidden)
      dense(f"{fp}.routed_expert_norm.weight", (latent,), 0.1, 1.0)
      dense(f"{fp}.routed_expert_up_proj.weight", (dim, latent))
      dense(f"{fp}.shared_experts.w1.weight", (_SHARED_HIDDEN, dim))
      dense(f"{fp}.shared_experts.w2.weight", (dim, _SHARED_HIDDEN))
  dense("mtp.layers.0.attention_norm.weight", (dim,))
  return out


class BundleFixture:
  """A tiny checkpoint with a text model and a vision tower."""

  def __init__(self):
    self.params = tiny_text_params()
    self.tensors = tiny_text_tensors(self.params)
    self.tensors.update(tiny_vision_tensors(self.params, seed=7))
    self.directory = os.path.join(new_tmpdir(), "checkpoint")
    os.makedirs(self.directory)
    with open(os.path.join(self.directory, "params.json"), "w") as f:
      json.dump(self.params, f)
    with open(os.path.join(self.directory, "tekken.json"), "w") as f:
      json.dump(tiny_tekken(), f)
    names = list(self.tensors)
    half = len(names) // 2
    for shard, part in enumerate((names[:half], names[half:])):
      write_safetensors(
          os.path.join(
              self.directory,
              f"consolidated-{shard + 1:05d}-of-00002.safetensors",
          ),
          {name: self.tensors[name] for name in part},
      )
    self.vision_config = vision_modeling.VisionConfig.from_params(self.params)
    self.grids = tuple(
        vision_modeling.resolve_grids(self.vision_config, _BUNDLE_IMAGE_SIZES)
    )


@functools.cache
def bundle_fixture() -> BundleFixture:
  return BundleFixture()


class Export:
  """The outputs of one `run_export` of the bundle fixture."""

  def __init__(self, **kwargs):
    self.fixture = bundle_fixture()
    self.output_dir = os.path.join(new_tmpdir(), "out")
    self.work_dir = os.path.join(new_tmpdir(), "work")
    options = dict(
        input_dir=self.fixture.directory,
        output_dir=self.output_dir,
        work_dir=self.work_dir,
        prefill_lengths=[32],
        cache_length=128,
        keep_work_dir=True,
    )
    options.update(kwargs)
    self.report = export_main.run_export(**options)
    self.litertlm = os.path.join(self.output_dir, "model.litertlm")
    self.cfg = extension_lib.load_nemochonk_config(
        self.fixture.directory,
        options={
            key: kwargs.get(key)
            for key in ("max_blocks", "block_indices")
            if kwargs.get(key) is not None
        }
        | {"moe_implementation": "custom_op"},
    )


@functools.cache
def vision_export() -> Export:
  """Text (a GDP3 block and a DSA block with a bank) plus two vision buckets."""
  return Export(
      block_indices="0,2",
      export_vision=True,
      vision_image_size=_BUNDLE_IMAGE_SIZES,
  )


@functools.cache
def token_export() -> Export:
  """The default export of one block: the graph takes token ids."""
  return Export(max_blocks=1)


@functools.cache
def embeddings_export() -> Export:
  """One block exported with `embeddings_input`, without vision."""
  return Export(max_blocks=1, embeddings_input=True)


def section_list(path: str) -> list[tuple[str, str]]:
  return [(s.data_type, s.model_type) for s in verify.read_sections(path)]


def section_bytes(path: str) -> list[bytes]:
  out = []
  with open(path, "rb") as f:
    for section in verify.read_sections(path):
      f.seek(section.begin)
      out.append(f.read(section.end - section.begin))
  return out


_BASE_REPORT_KEYS = {
    "input_dir",
    "moe_implementation",
    "expert_format",
    "externalize_experts",
    "emit_odml_lut_moe",
    "export_mtp",
    "dense_quant",
    "max_num_tokens",
    "attention_mask_input",
    "kv_cache_bytes",
    "runtime_limit_warnings",
    "peak_rss_bytes",
    "preflight",
    "plan",
    "litertlm_path",
    "litertlm_bytes",
    "verification",
}
_VISION_ENCODER_SECTIONS = [
    ("TFLiteModel", "tf_lite_vision_encoder"),
    ("TFLiteWeights", "tf_lite_vision_encoder"),
]


class BundleTest(parameterized.TestCase):

  def test_run_export_with_vision(self):
    export = vision_export()
    report, fixture = export.report, export.fixture
    grids, config = fixture.grids, fixture.vision_config
    plan = vision_main.VisionPlan(config=config, grids=grids, quant="int8")
    signatures = ["vision_16x24", "vision_32x32"]

    # Report: the new keys, next to the text ones.
    self.assertEqual(
        set(report),
        _BASE_REPORT_KEYS | {"expert_bank", "embeddings_input", "vision"},
    )
    self.assertIs(report["embeddings_input"], True)
    vision = report["vision"]
    self.assertEqual(
        set(vision),
        {
            "contract",
            "preflight",
            "warnings",
            "tflite_bytes",
            "weights_bytes",
            "verification",
        },
    )
    self.assertEqual(vision["preflight"]["problems"], [])
    self.assertEqual(vision["verification"]["problems"], [])
    self.assertEqual(report["verification"]["problems"], [])
    self.assertCountEqual(vision["verification"]["signatures"], signatures)
    self.assertCountEqual(vision["verification"]["op_counts"], signatures)
    pixtral = {
        "buckets": [[16, 24], [32, 32]],
        "pad_to_bucket": False,
        "longest_edge": 64,
        "patch_size": 4,
        "spatial_merge_size": 2,
        "image_token_id": 10,
        "image_break_token_id": 12,
        "image_end_token_id": 13,
    }
    self.assertEqual(
        vision["contract"],
        {
            "nemochonk_vision_contract": "nemochonk.vision.static_buckets.v2",
            "vision_buckets": "16x24,32x32",
            "max_image_tokens": 20,
            "patch_size": 4,
            "spatial_merge_size": 2,
            "image_token_id": 10,
            "image_break_token_id": 12,
            "image_end_token_id": 13,
            "vision_quant": "int8",
            "buckets": [
                {
                    "signature": "vision_16x24",
                    "image_height": 16,
                    "image_width": 24,
                    "tokens_height": 2,
                    "tokens_width": 3,
                    "num_patches": 24,
                    "num_image_tokens": 6,
                    "num_positions": 8,
                },
                {
                    "signature": "vision_32x32",
                    "image_height": 32,
                    "image_width": 32,
                    "tokens_height": 4,
                    "tokens_width": 4,
                    "num_patches": 64,
                    "num_image_tokens": 16,
                    "num_positions": 20,
                },
            ],
            "pixtral": pixtral,
            "image_token_regex": r"(\[IMG\])",
            "image_mean": [0.48145466, 0.4578275, 0.40821073],
            "image_std": [0.26862954, 0.26130258, 0.27577711],
            "rescale_factor": float(np.float32(1.0 / 255.0)),
        },
    )
    self.assertLen(vision["warnings"], 1)
    self.assertRegex(vision["warnings"][0], "no Jinja prompt template")
    self.assertIn("vision_export", report["peak_rss_bytes"])
    with open(os.path.join(export.output_dir, "export_report.json")) as f:
      self.assertEqual(json.load(f)["vision"], vision)

    # Sections: the vision encoder and its weights follow the text sections.
    sections = section_list(export.litertlm)
    self.assertEqual(sections[-2:], _VISION_ENCODER_SECTIONS)
    for wanted in (
        ("TFLiteModel", "tf_lite_prefill_decode"),
        ("TFLiteWeights", "tf_lite_prefill_decode"),
        ("TFLiteModel", "tf_lite_embedder"),
    ):
      self.assertIn(wanted, sections)
    for _, model_type in sections:
      self.assertNotIn("vision_adapter", model_type)
      self.assertNotIn("end_of_vision", model_type)
    metadata = vision_main.read_section_metadata(export.litertlm)
    self.assertEqual(
        {
            key: value
            for key, value in metadata[-2].items()
            if key not in ("model_type", "sha256")
        },
        {
            "nemochonk_vision_contract": "nemochonk.vision.static_buckets.v2",
            "vision_buckets": "16x24,32x32",
            "max_image_tokens": 20,
            "patch_size": 4,
            "spatial_merge_size": 2,
            "image_token_id": 10,
            "image_break_token_id": 12,
            "image_end_token_id": 13,
            "vision_quant": "int8",
        },
    )
    self.assertEqual(metadata[-2]["model_type"], "tf_lite_vision_encoder")
    self.assertEqual(metadata[-1]["model_type"], "tf_lite_vision_encoder")
    self.assertLen(section_bytes(export.litertlm)[-2], vision["tflite_bytes"])
    self.assertLen(section_bytes(export.litertlm)[-1], vision["weights_bytes"])

    # LLM metadata, read back from the final file: the image frontend (field
    # 45 of the generic model) and the fields next to it.
    llm_metadata = vision_main.read_llm_metadata(export.litertlm)
    self.assertEqual(
        llm_metadata.llm_model_type.WhichOneof("model_type"), "generic_model"
    )
    generic = llm_metadata.llm_model_type.generic_model
    self.assertEqual(vision_main.read_pixtral(generic), pixtral)
    self.assertIn(
        vision_main.pixtral_field_bytes(pixtral), generic.SerializeToString()
    )
    self.assertTrue(generic.image_enabled)
    self.assertEqual(generic.delimiter_regex, r"(\[IMG\])")
    self.assertEqual(generic.image_token_regex, r"(\[IMG\])")
    self.assertEqual(
        list(generic.normalization_config.mean),
        [float(np.float32(v)) for v in (0.48145466, 0.4578275, 0.40821073)],
    )
    self.assertEqual(
        list(generic.normalization_config.std),
        [float(np.float32(v)) for v in (0.26862954, 0.26130258, 0.27577711)],
    )
    self.assertEqual(
        generic.normalization_config.rescale_factor,
        float(np.float32(1.0 / 255.0)),
    )
    self.assertTrue(generic.HasField("add_image_end"))
    self.assertFalse(generic.add_image_end)
    for field in (
        "image_tensor_height",
        "image_tensor_width",
        "patch_width",
        "patch_height",
        "max_num_patches",
        "pooling_kernel_size",
        "emit_positions",
        "merge_patches",
        "start_of_image_token",
        "end_of_image_token",
        "image_prefix",
        "image_suffix",
        "audio_enabled",
    ):
      self.assertFalse(generic.HasField(field), msg=field)
    self.assertEqual(llm_metadata.max_num_tokens, report["max_num_tokens"])
    self.assertGreater(llm_metadata.max_num_tokens, plan.max_image_positions)
    self.assertEqual(vision_main.check_llm_metadata(llm_metadata, plan), [])

    # Text side: embeddings in, from a single-token embedder, which the
    # runtime also uses for the row separators of an image.
    text_model = verify.read_prefill_decode_model(export.litertlm)
    self.assertEqual(
        verify.check_embeddings_input(text_model, _TINY_TEXT_DIM), []
    )
    self.assertEqual(
        verify.check_embedder(
            verify.read_model_section(export.litertlm, "embedder"),
            _TINY_TEXT_DIM,
        ),
        [],
    )
    self.assertEqual(
        sorted(verify.signature_keys(verify.load_model(text_model))),
        ["decode", "prefill_32"],
    )

    # Vision graph and weights: the section is the exported encoder with its
    # weights moved, unchanged, to the weights section.
    vision_model = verify.read_model_section(export.litertlm, "vision_encoder")
    self.assertEqual(
        vision_exportable.check_vision_graph(
            vision_model, config, grids, quant="int8"
        ),
        [],
    )
    work_tflite = [
        os.path.join(export.work_dir, "vision", name)
        for name in os.listdir(os.path.join(export.work_dir, "vision"))
        if name.endswith(".tflite")
    ]
    self.assertLen(work_tflite, 1)
    with open(work_tflite[0], "rb") as f:
      work_bytes = f.read()
    model_t = verify.load_model(vision_model)
    weights_section = section_bytes(export.litertlm)[-1]
    externals = {int(e.id): e for e in model_t.externalBuffers}
    for key in signatures:
      subgraph = model_t.subgraphs[signature_def(model_t, key).subgraphIndex]
      got_weights = []
      for op in subgraph.operators:
        if vision_exportable.builtin_name(model_t, op) != "FULLY_CONNECTED":
          continue
        tensor = subgraph.tensors[op.inputs[1]]
        external = externals[int(tensor.externalBuffer)]
        got_weights.append((
            vision_exportable.tensor_type_name(tensor),
            tuple(tensor.shape),
            weights_section[
                external.offset : external.offset + external.length
            ],
        ))
      self.assertLen(got_weights, 18)
      self.assertEqual(got_weights, weight_payloads(work_bytes, key))
    # Both signatures read the same external buffers.
    self.assertEqual(
        vision_exportable.fully_connected_weights(model_t, signatures[0]),
        vision_exportable.fully_connected_weights(model_t, signatures[1]),
    )

    # The verifier reports a bundle that does not fit the plan.
    other = vision_main.VisionPlan(
        config=config,
        grids=tuple(vision_modeling.resolve_grids(config, "16")),
        quant="int4",
    )
    problems = "\n".join(
        vision_main.verify_vision_bundle(export.litertlm, other, strict=False)[
            "problems"
        ]
    )
    for message in (
        "metadata 'vision_buckets' is '16x24,32x32', expected '16x16'",
        "metadata 'max_image_tokens' is 20, expected 6",
        "metadata 'vision_quant' is 'int8', expected 'int4'",
        "signatures are",
        r"generic_model.pixtral is \{'buckets': \[\[16, 24\], \[32, 32\]\]",
    ):
      self.assertRegex(problems, message)
    with self.assertRaisesRegex(ValueError, "failed vision verification"):
      vision_main.verify_vision_bundle(export.litertlm, other)

  def test_text_repack_drops_field_45_and_verification_fails(self):
    export = vision_export()
    fixture = export.fixture
    plan = vision_main.VisionPlan(
        config=fixture.vision_config, grids=fixture.grids, quant="int8"
    )
    self.assertEqual(
        vision_main.verify_vision_bundle(export.litertlm, plan)["problems"], []
    )
    generic = vision_main.read_llm_metadata(
        export.litertlm
    ).llm_model_type.generic_model
    if "pixtral" in generic.DESCRIPTOR.fields_by_name:
      self.skipTest("The metadata schema has the field: text keeps it.")
    # Unpacking dumps the metadata as text, which cannot carry a field the
    # schema does not know, so a plain unpack and pack loses the frontend.
    toml_path = litertlm_builder.unpack(
        export.litertlm, os.path.join(new_tmpdir(), "unpacked")
    )
    repacked = os.path.join(new_tmpdir(), "repacked.litertlm")
    litertlm_builder.pack(toml_path, repacked, weights_in_model_graph=True)
    self.assertEqual(section_list(repacked), section_list(export.litertlm))
    generic = vision_main.read_llm_metadata(
        repacked
    ).llm_model_type.generic_model
    self.assertIsNone(vision_main.read_pixtral(generic))
    self.assertTrue(generic.image_enabled)
    problems = vision_main.verify_vision_bundle(repacked, plan, strict=False)[
        "problems"
    ]
    self.assertLen(problems, 1)
    self.assertRegex(problems[0], r"pixtral \(field 45\) is not set")
    with self.assertRaisesRegex(ValueError, "failed vision verification"):
      vision_main.verify_vision_bundle(repacked, plan)

  @absltest.skipIf(
      litert_torch.config.in_oss,
      _OSS_BLOCKWISE_DEQUANT_SKIP_REASON,
  )
  def test_run_export_with_vision_without_bank(self):
    # One GDP3 block has no routed experts, so no bank is attached and the
    # vision encoder is added in its own pass. INT4 needs 256 patches here.
    export = Export(
        max_blocks=1,
        export_vision=True,
        vision_image_size="64",
        vision_quant="int4",
    )
    report = export.report
    self.assertEqual(
        set(report), _BASE_REPORT_KEYS | {"embeddings_input", "vision"}
    )
    self.assertEqual(report["verification"]["problems"], [])
    vision = report["vision"]
    self.assertEqual(vision["verification"]["problems"], [])
    self.assertEqual(vision["verification"]["signatures"], ["vision_64x64"])
    self.assertEqual(vision["contract"]["vision_quant"], "int4")
    self.assertEqual(vision["contract"]["vision_buckets"], "64x64")
    self.assertEqual(vision["contract"]["max_image_tokens"], 72)
    self.assertEqual(
        vision["verification"]["op_counts"]["vision_64x64"]["FULLY_CONNECTED"],
        18,
    )
    self.assertEqual(
        section_list(export.litertlm)[-2:], _VISION_ENCODER_SECTIONS
    )
    self.assertEqual(
        vision_exportable.weight_types(
            verify.read_model_section(export.litertlm, "vision_encoder")
        ),
        {"INT4": 14, "INT8": 3, "FLOAT32": 1},
    )
    generic = vision_main.read_llm_metadata(
        export.litertlm
    ).llm_model_type.generic_model
    self.assertEqual(vision_main.read_pixtral(generic)["buckets"], [[64, 64]])
    self.assertFalse(generic.HasField("image_tensor_height"))

  def test_attach_preserves_other_sections(self):
    export = embeddings_export()
    fixture = export.fixture
    output_dir = os.path.join(new_tmpdir(), "vision_out")
    report = vision_main.run_vision_export(
        input_dir=fixture.directory,
        output_dir=output_dir,
        image_size=_BUNDLE_IMAGE_SIZES,
        quant="fp32",
        litertlm_in=export.litertlm,
    )
    litertlm = os.path.join(output_dir, "model.litertlm")
    self.assertEqual(report["litertlm_path"], litertlm)
    self.assertEqual(report["vision"]["verification"]["problems"], [])
    self.assertFalse(os.path.exists(os.path.join(output_dir, "vision_work")))
    with open(os.path.join(output_dir, "vision_export_report.json")) as f:
      self.assertEqual(json.load(f), report)
    before, after = section_list(export.litertlm), section_list(litertlm)
    self.assertEqual(after, before + _VISION_ENCODER_SECTIONS)
    old_bytes, new_bytes = section_bytes(export.litertlm), section_bytes(
        litertlm
    )
    changed = []
    for index, key in enumerate(before):
      if old_bytes[index] != new_bytes[index]:
        changed.append(key[0])
    # Every other section is byte-identical; the LLM metadata gains the image
    # fields of the generic model and nothing else.
    self.assertEqual(changed, ["LlmMetadataProto"])
    old_metadata = vision_main.read_llm_metadata(export.litertlm)
    new_metadata = vision_main.read_llm_metadata(litertlm)
    self.assertFalse(
        old_metadata.llm_model_type.generic_model.HasField("image_enabled")
    )
    self.assertTrue(new_metadata.llm_model_type.generic_model.image_enabled)
    old_metadata.ClearField("llm_model_type")
    new_metadata.ClearField("llm_model_type")
    self.assertEqual(new_metadata, old_metadata)
    # So does the section metadata, which holds a hash of each section.
    old_items = vision_main.read_section_metadata(export.litertlm)
    new_items = vision_main.read_section_metadata(litertlm)
    for index, key in enumerate(before):
      if key[0] == "LlmMetadataProto":
        self.assertNotEqual(new_items[index], old_items[index])
      else:
        self.assertEqual(new_items[index], old_items[index], msg=key)
    # The text verification still passes on the new bundle.
    self.assertEqual(
        verify.verify_litertlm(
            litertlm, export.cfg, prefill_lengths=[32], embeddings_input=True
        )["problems"],
        [],
    )
    # With `fp16` the weights are constants behind `DEQUANTIZE` ops, which
    # stay in the model section: there is no vision weights section.
    fp16_dir = os.path.join(new_tmpdir(), "fp16_out")
    fp16_report = vision_main.run_vision_export(
        input_dir=fixture.directory,
        output_dir=fp16_dir,
        image_size=_BUNDLE_IMAGE_SIZES,
        quant="fp16",
        litertlm_in=export.litertlm,
    )
    self.assertEqual(fp16_report["vision"]["verification"]["problems"], [])
    self.assertEqual(fp16_report["vision"]["weights_bytes"], 0)
    self.assertEqual(
        fp16_report["vision"]["verification"]["external_buffers"], 0
    )
    self.assertEqual(
        section_list(os.path.join(fp16_dir, "model.litertlm")),
        before + _VISION_ENCODER_SECTIONS[:1],
    )
    # A bundle that has a vision encoder cannot get a second one.
    with self.assertRaisesRegex(ValueError, "already has a vision model"):
      vision_main.run_vision_export(
          input_dir=fixture.directory,
          output_dir=os.path.join(new_tmpdir(), "again"),
          image_size=_BUNDLE_IMAGE_SIZES,
          quant="fp32",
          litertlm_in=litertlm,
      )

  def test_attach_rejects_token_input_bundle(self):
    export = token_export()
    output_dir = os.path.join(new_tmpdir(), "vision_out")
    with self.assertRaisesRegex(
        ValueError, r"does not take embeddings(.|\n)*unexpected 'tokens' input"
    ):
      vision_main.run_vision_export(
          input_dir=export.fixture.directory,
          output_dir=output_dir,
          image_size=_BUNDLE_IMAGE_SIZES,
          quant="fp32",
          litertlm_in=export.litertlm,
      )
    self.assertFalse(os.path.exists(os.path.join(output_dir, "model.litertlm")))

  def test_default_export_is_unchanged(self):
    export = token_export()
    self.assertEqual(set(export.report), _BASE_REPORT_KEYS)
    self.assertEqual(
        set(export.report["peak_rss_bytes"]),
        {"preflight", "graph_export", "verification"},
    )
    sections = section_list(export.litertlm)
    for _, model_type in sections:
      self.assertNotIn("embedder", model_type)
      self.assertNotIn("vision", model_type)
    self.assertEqual(
        [section for section in sections if section[0].startswith("TFLite")],
        [
            ("TFLiteModel", "tf_lite_prefill_decode"),
            ("TFLiteWeights", "tf_lite_prefill_decode"),
        ],
    )
    model_t = verify.load_model(
        verify.read_prefill_decode_model(export.litertlm)
    )
    for sig in model_t.signatureDefs:
      names = sorted(m.name.decode() for m in sig.inputs)
      self.assertIn("tokens", names)
      self.assertNotIn("embeddings", names)
    self.assertEqual(
        verify.verify_litertlm(
            export.litertlm,
            export.cfg,
            prefill_lengths=[32],
            embeddings_input=False,
        )["problems"],
        [],
    )
    problems = verify.verify_litertlm(
        export.litertlm,
        export.cfg,
        prefill_lengths=[32],
        embeddings_input=True,
        strict=False,
    )["problems"]
    self.assertIn("[decode] no 'embeddings' input.", problems)
    self.assertIn(
        "[decode] unexpected 'tokens' input; expected 'embeddings'.", problems
    )
    self.assertRegex(problems[-1], "has no 'embedder' model section")
    generic = vision_main.read_llm_metadata(
        export.litertlm
    ).llm_model_type.generic_model
    self.assertFalse(generic.HasField("image_enabled"))
    self.assertFalse(generic.HasField("image_token_regex"))
    # The preflight still reports the vision tower as unused by the text model.
    self.assertIn(
        "vision_encoder", export.report["preflight"]["ignored_key_groups"]
    )

  def test_embeddings_input_is_opt_in(self):
    ext = extension_lib.NemoChonkExtension()
    self.assertIn("embeddings_input", ext.extra_kwargs_keys)
    cfg = token_export().cfg

    def export_config(**kwargs):
      return exportable_module_config.ExportableModuleConfig(
          model="unused",
          task="text_generation",
          use_v2=True,
          model_extension=ext,
          **kwargs,
      )

    plain = ext.update_export_config(export_config(), cfg)
    self.assertFalse(plain.externalize_embedder)
    self.assertFalse(plain.single_token_embedder)
    off = ext.update_export_config(
        export_config(extra_kwargs={"embeddings_input": False}), cfg
    )
    self.assertFalse(off.externalize_embedder)
    # Without the opt-in, an external embedder is still refused.
    for extra_kwargs in ({}, {"embeddings_input": False}):
      with self.assertRaisesRegex(ValueError, "externalize_embedder"):
        ext.update_export_config(
            export_config(externalize_embedder=True, extra_kwargs=extra_kwargs),
            cfg,
        )
    opted = ext.update_export_config(
        export_config(extra_kwargs={"embeddings_input": True}), cfg
    )
    self.assertTrue(opted.externalize_embedder)
    self.assertTrue(opted.single_token_embedder)
    # The other unsupported options stay refused with the opt-in.
    with self.assertRaisesRegex(ValueError, "split_cache"):
      ext.update_export_config(
          export_config(
              split_cache=True, extra_kwargs={"embeddings_input": True}
          ),
          cfg,
      )

    export = embeddings_export()
    self.assertEqual(
        set(export.report), _BASE_REPORT_KEYS | {"embeddings_input"}
    )
    self.assertNotIn("vision", export.report)
    sections = section_list(export.litertlm)
    self.assertIn(("TFLiteModel", "tf_lite_embedder"), sections)
    for _, model_type in sections:
      self.assertNotIn("vision", model_type)
    self.assertEqual(export.report["verification"]["problems"], [])
    text_model = verify.read_prefill_decode_model(export.litertlm)
    self.assertEqual(
        verify.check_embeddings_input(text_model, _TINY_TEXT_DIM), []
    )
    self.assertNotEmpty(verify.check_embeddings_input(text_model, 96))
    embedder = verify.read_model_section(export.litertlm, "embedder")
    self.assertEqual(verify.check_embedder(embedder, _TINY_TEXT_DIM), [])
    self.assertRegex(
        verify.check_embedder(embedder, 96)[0], "embedder output 'embeddings'"
    )
    self.assertRegex(
        verify.check_embedder(text_model, _TINY_TEXT_DIM)[0],
        "embedder signatures are",
    )
    self.assertCountEqual(
        verify.verify_litertlm(
            export.litertlm,
            export.cfg,
            prefill_lengths=[32],
            embeddings_input=False,
            strict=False,
        )["problems"],
        [
            "[decode] no 'tokens' input.",
            "[decode] unexpected 'embeddings' input.",
            "[prefill_32] no 'tokens' input.",
            "[prefill_32] unexpected 'embeddings' input.",
        ],
    )
    with self.assertRaisesRegex(ValueError, "no 'vision_encoder' model"):
      verify.read_model_section(export.litertlm, "vision_encoder")

    # Apart from the text input, the signatures are those of the token export.
    def signature_inputs(litertlm):
      model_t = verify.load_model(verify.read_prefill_decode_model(litertlm))
      return {
          sig.signatureKey.decode(): {m.name.decode() for m in sig.inputs}
          for sig in model_t.signatureDefs
      }

    with_tokens = signature_inputs(token_export().litertlm)
    with_embeddings = signature_inputs(export.litertlm)
    self.assertEqual(sorted(with_embeddings), ["decode", "prefill_32"])
    for key, names in with_embeddings.items():
      self.assertEqual(names - {"embeddings"}, with_tokens[key] - {"tokens"})
      self.assertIn("embeddings", names)
      self.assertIn("tokens", with_tokens[key])

  @absltest.skipIf(
      litert_torch.config.in_oss,
      _OSS_BLOCKWISE_DEQUANT_SKIP_REASON,
  )
  def test_octav_embedder_export(self):
    cfg = token_export().cfg
    export = Export(max_blocks=1, embeddings_input=True, dense_quant="octav")
    self.assertEqual(export.report["verification"]["problems"], [])
    self.assertEqual(export.report["dense_quant"], "octav")
    embedder = verify.read_model_section(export.litertlm, "embedder")
    self.assertEqual(verify.check_embedder(embedder, _TINY_TEXT_DIM), [])
    model_t = verify.load_model(embedder)
    subgraph = model_t.subgraphs[model_t.signatureDefs[0].subgraphIndex]
    types = {
        vision_exportable.tensor_type_name(tensor)
        for tensor in subgraph.tensors
        if tensor.shape is not None
        and tuple(tensor.shape) == (_TINY_VOCAB, _TINY_TEXT_DIM)
    }
    self.assertEqual(types, {"INT4"})
    self.assertEqual(
        verify.check_embeddings_input(
            verify.read_prefill_decode_model(export.litertlm), _TINY_TEXT_DIM
        ),
        [],
    )

    # A name relative to an export wrapper that is not a model parameter path
    # (the embedder wraps the embedding as `model`) is read as it is.
    served = torch.arange(6.0).reshape(2, 3).to(torch.bfloat16)
    value = extension_lib.resolve_parameter(
        "model.weight", {"model.weight": served}.get, cfg
    )
    self.assertEqual(value.dtype, torch.float32)
    np.testing.assert_array_equal(value.numpy(), served.float().numpy())
    self.assertIsNone(
        extension_lib.resolve_parameter("model.weight", {}.get, cfg)
    )
    # Model parameter paths still go through the checkpoint mapping.
    table = torch.ones(2, 3)
    np.testing.assert_array_equal(
        extension_lib.resolve_parameter(
            "wrapper.model.embed_tokens.weight",
            {"tok_embeddings.weight": table}.get,
            cfg,
        ).numpy(),
        table.numpy(),
    )

  def test_dry_run_with_vision_reads_no_tensor_data(self):
    fixture = bundle_fixture()
    checkpoint = header_only_copy(fixture.directory)
    work = os.path.join(new_tmpdir(), "work")
    stdout = io.StringIO()
    with flagsaver.flagsaver(
        input_dir=checkpoint,
        work_dir=work,
        dry_run=True,
        max_blocks=1,
        cache_length=128,
        prefill_lengths=["32"],
        export_vision=True,
        vision_image_size="16x24,64",
        vision_quant="fp16",
    ), contextlib.redirect_stdout(stdout):
      export_main.main(["export_nemochonk_main"])
    report = json.loads(stdout.getvalue())
    self.assertFalse(os.path.exists(work))
    self.assertNotIn("litertlm_path", report)
    self.assertIs(report["embeddings_input"], True)
    self.assertEqual(report["preflight"]["problems"], [])
    vision = report["vision"]
    self.assertEqual(set(vision), {"contract", "preflight", "warnings"})
    self.assertEqual(vision["preflight"]["problems"], [])
    self.assertEqual(vision["preflight"]["num_tensors"], 24)
    self.assertEqual(vision["contract"]["vision_quant"], "fp16")
    self.assertEqual(vision["contract"]["vision_buckets"], "16x24,64x64")
    self.assertEqual(vision["contract"]["max_image_tokens"], 72)
    self.assertEqual(
        [bucket["signature"] for bucket in vision["contract"]["buckets"]],
        ["vision_16x24", "vision_64x64"],
    )
    plan = {row["setting"]: row for row in report["plan"]}
    self.assertEqual(plan["embeddings_input"]["value"], "True")
    # The standalone driver: same plan and preflight, nothing written.
    output_dir = os.path.join(new_tmpdir(), "never_written")
    standalone = vision_main.run_vision_export(
        input_dir=checkpoint,
        output_dir=output_dir,
        image_size="16x24,64",
        quant="fp16",
        dry_run=True,
    )
    self.assertEqual(standalone["vision"]["contract"], vision["contract"])
    self.assertEqual(standalone["vision"]["preflight"], vision["preflight"])
    self.assertFalse(os.path.exists(output_dir))

  def test_export_with_vision_rejects_bad_options(self):
    fixture = bundle_fixture()

    def run(**kwargs):
      options = dict(
          input_dir=fixture.directory,
          output_dir=os.path.join(new_tmpdir(), "out"),
          prefill_lengths=[32],
          cache_length=128,
          max_blocks=1,
          export_vision=True,
          vision_image_size="16x24",
          dry_run=True,
      )
      options.update(kwargs)
      return export_main.run_export(**options)

    self.assertEqual(run()["vision"]["preflight"]["problems"], [])
    with self.assertRaisesRegex(ValueError, "multiple of 8"):
      run(vision_image_size="20")
    with self.assertRaisesRegex(ValueError, "exceeds the largest"):
      run(vision_image_size="72")
    with self.assertRaisesRegex(ValueError, "multiple of 128"):
      run(vision_quant="int4")
    with self.assertRaisesRegex(ValueError, "bf16.*not supported"):
      run(vision_quant="bf16")
    # An image must fit in the context: 64x64 takes 72 positions.
    with self.assertRaisesRegex(ValueError, "takes 72 positions"):
      run(vision_image_size="64", cache_length=96)
    self.assertEqual(
        run(vision_image_size="64")["vision"]["contract"]["max_image_tokens"],
        72,
    )
    # With several buckets, each must be valid and the largest must fit.
    self.assertEqual(
        run(vision_image_size="16x24,64,32")["vision"]["contract"][
            "vision_buckets"
        ],
        "16x24,64x64,32x32",
    )
    with self.assertRaisesRegex(ValueError, "64x64 takes 72 positions"):
      run(vision_image_size="16x24,64", cache_length=96)
    with self.assertRaisesRegex(ValueError, "16x24 is given twice"):
      run(vision_image_size="16x24,32,16x24")
    with self.assertRaisesRegex(ValueError, "multiple of 128.*16x24 has 24"):
      run(vision_image_size="64,16x24", vision_quant="int4")
    # A prompt template must be able to render an image.
    pbtext = os.path.join(new_tmpdir(), "llm_metadata.pbtext")
    with open(pbtext, "w") as f:
      f.write('jinja_prompt_template: "{{ messages }}"\n')
    with self.assertRaisesRegex(ValueError, r"never emits '\[IMG\]'"):
      run(llm_metadata_pbtext=pbtext)
    with open(pbtext, "w") as f:
      f.write('jinja_prompt_template: "{{ messages }}[IMG]"\n')
    self.assertEqual(run(llm_metadata_pbtext=pbtext)["vision"]["warnings"], [])
    # A checkpoint whose tower does not fit is reported, then refused.
    tensors = dict(fixture.tensors)
    del tensors["vision_encoder.ln_pre.weight"]
    broken = os.path.join(new_tmpdir(), "broken")
    os.makedirs(broken)
    for name in ("params.json", "tekken.json"):
      with open(os.path.join(fixture.directory, name), "rb") as src:
        with open(os.path.join(broken, name), "wb") as dst:
          dst.write(src.read())
    write_safetensors(os.path.join(broken, "all.safetensors"), tensors)
    report = run(input_dir=broken)
    self.assertEqual(report["preflight"]["problems"], [])
    self.assertLen(report["vision"]["preflight"]["problems"], 1)
    with self.assertRaisesRegex(ValueError, "does not fit the vision tower"):
      run(input_dir=broken, dry_run=False)


def frontend_message_class():
  """Builds a `GenericModel` class that has the image frontends.

  The schema mirrors the runtime's: `PixtralImage pixtral = 45` and
  `RadioImage radio = 46` in the oneof `image_frontend`.

  Returns:
    The message class of `vision_test.GenericModel`, built in a descriptor pool
    of its own.
  """
  proto = descriptor_pb2.FileDescriptorProto(
      name="vision_test_frontend.proto", package="vision_test", syntax="proto3"
  )
  field_type = descriptor_pb2.FieldDescriptorProto
  optional = field_type.LABEL_OPTIONAL

  def add_optional_int32(message, name, number):
    """`optional int32 name = number;` (proto3: a synthetic oneof)."""
    message.oneof_decl.add(name=f"_{name}")
    message.field.add(
        name=name,
        number=number,
        type=field_type.TYPE_INT32,
        label=optional,
        proto3_optional=True,
        oneof_index=len(message.oneof_decl) - 1,
    )

  generic = proto.message_type.add(name="GenericModel")
  pixtral = generic.nested_type.add(name="PixtralImage")
  bucket = pixtral.nested_type.add(name="Bucket")
  bucket.field.add(
      name="height", number=1, type=field_type.TYPE_INT32, label=optional
  )
  bucket.field.add(
      name="width", number=2, type=field_type.TYPE_INT32, label=optional
  )
  pixtral.field.add(
      name="buckets",
      number=1,
      type=field_type.TYPE_MESSAGE,
      type_name=".vision_test.GenericModel.PixtralImage.Bucket",
      label=field_type.LABEL_REPEATED,
  )
  pixtral.field.add(
      name="pad_to_bucket", number=2, type=field_type.TYPE_BOOL, label=optional
  )
  for number, name in enumerate(
      (
          "longest_edge",
          "patch_size",
          "spatial_merge_size",
          "image_token_id",
          "image_break_token_id",
          "image_end_token_id",
      ),
      start=3,
  ):
    add_optional_int32(pixtral, name, number)
  radio = generic.nested_type.add(name="RadioImage")
  add_optional_int32(radio, "tile_size", 1)
  generic.oneof_decl.add(name="image_frontend")
  for name, number, type_name in (
      ("pixtral", 45, "PixtralImage"),
      ("radio", 46, "RadioImage"),
  ):
    generic.field.add(
        name=name,
        number=number,
        type=field_type.TYPE_MESSAGE,
        type_name=f".vision_test.GenericModel.{type_name}",
        label=optional,
        oneof_index=0,
    )
  pool = descriptor_pool.DescriptorPool()
  pool.Add(proto)
  return message_factory.GetMessageClass(
      pool.FindMessageTypeByName("vision_test.GenericModel")
  )


class VisionMetadataTest(parameterized.TestCase):

  def _plan(self, sizes="16x24", quant="int8"):
    config = shared_fixture().config
    return vision_main.VisionPlan(
        config=config,
        grids=tuple(vision_modeling.resolve_grids(config, sizes)),
        quant=quant,
    )

  def test_check_prompt_template(self):
    self.assertLen(vision_main.check_prompt_template(None), 1)
    self.assertLen(vision_main.check_prompt_template(""), 1)
    self.assertEqual(
        vision_main.check_prompt_template(
            "{%- if part['type'] == 'image' -%}[IMG]{%- endif -%}"
        ),
        [],
    )
    with self.assertRaisesRegex(ValueError, r"never emits '\[IMG\]'"):
      vision_main.check_prompt_template("{{ text }}<image>")

  def test_pixtral_field_bytes(self):
    real = vision_modeling.VisionConfig.from_params(
        {"dim": _REAL_TEXT_DIM, "vision_encoder": _REAL_VISION}
    )

    def real_plan(sizes):
      return vision_main.VisionPlan(
          config=real,
          grids=tuple(vision_modeling.resolve_grids(real, sizes)),
          quant="int8",
      )

    # The default export: one 896 x 896 bucket.
    default = real_plan("896").pixtral()
    self.assertEqual(
        default,
        {
            "buckets": [[896, 896]],
            "pad_to_bucket": False,
            "longest_edge": 1540,
            "patch_size": 14,
            "spatial_merge_size": 2,
            "image_token_id": 10,
            "image_break_token_id": 12,
            "image_end_token_id": 13,
        },
    )
    self.assertEqual(
        vision_main.pixtral_field_bytes(default),
        bytes.fromhex("ea02150a0608800710800718840c200e2802300a380c400d"),
    )
    self.assertEqual(vision_main.PIXTRAL_FIELD, 45)

    # The same bytes as the protobuf runtime writes for the runtime's schema.
    generic_class = frontend_message_class()
    for sizes in ("896", "896,672x1120,1120x672", "28x1540", "140"):
      pixtral = real_plan(sizes).pixtral()
      message = generic_class()
      for height, width in pixtral["buckets"]:
        message.pixtral.buckets.add(height=height, width=width)
      message.pixtral.longest_edge = 1540
      message.pixtral.patch_size = 14
      message.pixtral.spatial_merge_size = 2
      message.pixtral.image_token_id = 10
      message.pixtral.image_break_token_id = 12
      message.pixtral.image_end_token_id = 13
      self.assertFalse(message.pixtral.pad_to_bucket)
      self.assertEqual(
          vision_main.pixtral_field_bytes(pixtral), message.SerializeToString()
      )
      self.assertEqual(
          vision_main.pixtral_image_bytes(pixtral),
          message.pixtral.SerializeToString(),
      )
      self.assertEqual(vision_main.read_pixtral(message), pixtral)
      # A message class that has the field gets it as a regular field.
      native = generic_class()
      vision_main.set_pixtral(native, pixtral)
      self.assertEqual(native.WhichOneof("image_frontend"), "pixtral")
      self.assertEqual(native, message)
      # The metadata class this test is built against gets the same bytes.
      generic = llm_metadata_pb2.LlmMetadata().llm_model_type.generic_model
      vision_main.set_pixtral(generic, pixtral)
      self.assertEqual(generic.SerializeToString(), message.SerializeToString())
      self.assertEqual(vision_main.read_pixtral(generic), pixtral)
      self.assertEqual(
          generic_class.FromString(generic.SerializeToString()), message
      )
      # Setting the same frontend again changes nothing.
      vision_main.set_pixtral(generic, pixtral)
      self.assertEqual(generic.SerializeToString(), message.SerializeToString())
      # Another frontend is refused, whatever the class knows.
      with self.assertRaisesRegex(ValueError, "already selects an image fr"):
        vision_main.set_pixtral(generic, default | {"longest_edge": 1024})

    self.assertIsNone(vision_main.read_pixtral(generic_class()))
    radio = generic_class()
    radio.radio.tile_size = 512
    self.assertIsNone(vision_main.read_pixtral(radio))
    with self.assertRaisesRegex(ValueError, r"fields \[46\] of generic_model"):
      vision_main.set_pixtral(radio, default)
    # `pad_to_bucket` is on the wire only when set.
    padded = generic_class()
    padded.pixtral.pad_to_bucket = True
    self.assertEqual(
        vision_main.pixtral_field_bytes({"buckets": [], "pad_to_bucket": True}),
        padded.SerializeToString(),
    )
    self.assertEqual(
        vision_main.read_pixtral(padded),
        {"buckets": [], "pad_to_bucket": True},
    )

  def test_metadata_fields(self):
    plan = self._plan("16x24,32")
    llm_metadata = llm_metadata_pb2.LlmMetadata()
    llm_metadata.max_num_tokens = 64
    generic = llm_metadata.llm_model_type.generic_model
    generic.image_tensor_height = 896
    generic.image_tensor_width = 896
    generic.patch_width = 14
    generic.max_num_patches = 100
    generic.image_prefix = "<img>"
    generic.start_of_image_token.token_str = "<soi>"
    generic.audio_enabled = True
    warnings = vision_main.describe_image_input(llm_metadata, plan)
    self.assertLen(warnings, 1)

    # Set.
    self.assertTrue(generic.image_enabled)
    self.assertEqual(generic.delimiter_regex, r"(\[IMG\])")
    self.assertEqual(generic.image_token_regex, r"(\[IMG\])")
    self.assertTrue(generic.HasField("add_image_end"))
    self.assertFalse(generic.add_image_end)
    self.assertEqual(
        list(generic.normalization_config.mean),
        [float(np.float32(v)) for v in (0.48145466, 0.4578275, 0.40821073)],
    )
    self.assertEqual(
        list(generic.normalization_config.std),
        [float(np.float32(v)) for v in (0.26862954, 0.26130258, 0.27577711)],
    )
    # The runtime compares the rescale factor with float32 1/255 exactly.
    self.assertEqual(
        generic.normalization_config.rescale_factor,
        float(np.float32(1.0 / 255.0)),
    )
    self.assertEqual(
        np.float32(generic.normalization_config.rescale_factor),
        np.float32(1.0) / np.float32(255.0),
    )
    self.assertEqual(
        vision_main.read_pixtral(generic),
        {
            "buckets": [[16, 24], [32, 32]],
            "pad_to_bucket": False,
            "longest_edge": 64,
            "patch_size": 4,
            "spatial_merge_size": 2,
            "image_token_id": 10,
            "image_break_token_id": 12,
            "image_end_token_id": 13,
        },
    )

    # Unset: a fixed size or a patchify field next to the frontend is
    # rejected by the runtime, and it inserts the image delimiters itself.
    unset = (
        "image_tensor_height",
        "image_tensor_width",
        "patch_width",
        "patch_height",
        "max_num_patches",
        "pooling_kernel_size",
        "emit_positions",
        "merge_patches",
        "start_of_image_token",
        "end_of_image_token",
        "image_prefix",
        "image_suffix",
    )
    self.assertEqual(vision_main.UNSET_GENERIC_MODEL_FIELDS, unset)
    for field in unset:
      self.assertFalse(generic.HasField(field), msg=field)
    # Fields of other modalities are kept.
    self.assertTrue(generic.audio_enabled)
    self.assertEqual(vision_main.check_llm_metadata(llm_metadata, plan), [])

    # Applying it again changes nothing.
    again = llm_metadata_pb2.LlmMetadata()
    again.CopyFrom(llm_metadata)
    vision_main.describe_image_input(again, plan)
    self.assertEqual(
        again.SerializeToString(), llm_metadata.SerializeToString()
    )

    # The binary form carries the frontend; the text form of a schema without
    # the field does not.
    binary = llm_metadata_pb2.LlmMetadata.FromString(
        llm_metadata.SerializeToString()
    )
    self.assertEqual(vision_main.check_llm_metadata(binary, plan), [])
    if "pixtral" not in generic.DESCRIPTOR.fields_by_name:
      as_text = text_format.Parse(
          text_format.MessageToString(llm_metadata),
          llm_metadata_pb2.LlmMetadata(),
      )
      problems = vision_main.check_llm_metadata(as_text, plan)
      self.assertLen(problems, 1)
      self.assertRegex(problems[0], r"pixtral \(field 45\) is not set")

    # The checker reports each field that is off.
    self.assertRegex(
        "\n".join(vision_main.check_llm_metadata(binary, self._plan("16"))),
        r"generic_model.pixtral is \{'buckets': \[\[16, 24\], \[32, 32\]\]",
    )
    generic.image_tensor_width = 32
    generic.patch_height = 14
    generic.normalization_config.std[0] = 1.0
    generic.ClearField("add_image_end")
    generic.ClearField("delimiter_regex")
    llm_metadata.max_num_tokens = 20
    problems = "\n".join(vision_main.check_llm_metadata(llm_metadata, plan))
    for message in (
        "image_tensor_width is set; it must stay unset",
        "patch_height is set; it must stay unset",
        "normalization_config is",
        "add_image_end is None, expected False",
        "delimiter_regex is None, expected",
        r"max_num_tokens \(20\) does not exceed",
    ):
      self.assertRegex(problems, message)
    self.assertLen(vision_main.check_llm_metadata(llm_metadata, plan), 6)

  def test_describe_image_input_rejects_metadata(self):
    plan = self._plan()
    other_type = llm_metadata_pb2.LlmMetadata()
    other_type.llm_model_type.qwen3.SetInParent()
    with self.assertRaisesRegex(ValueError, "model type 'qwen3'"):
      vision_main.describe_image_input(other_type, plan)
    self.assertEqual(
        vision_main.check_llm_metadata(other_type, plan),
        ["the LLM metadata has no generic_model."],
    )
    short = llm_metadata_pb2.LlmMetadata()
    short.max_num_tokens = 8
    with self.assertRaisesRegex(ValueError, "16x24 takes 8 positions"):
      vision_main.describe_image_input(short, plan)
    # The largest bucket must fit.
    short.max_num_tokens = 20
    with self.assertRaisesRegex(ValueError, "32x32 takes 20 positions"):
      vision_main.describe_image_input(short, self._plan("16x24,32"))
    template = llm_metadata_pb2.LlmMetadata()
    template.jinja_prompt_template = "{{ messages }}"
    with self.assertRaisesRegex(ValueError, "never emits"):
      vision_main.describe_image_input(template, plan)
    template.jinja_prompt_template = "{{ messages }}[IMG]"
    self.assertEqual(vision_main.describe_image_input(template, plan), [])
    # Metadata that already selects other buckets is not rewritten.
    with self.assertRaisesRegex(ValueError, "already selects an image fr"):
      vision_main.describe_image_input(template, self._plan("32"))

  def test_plan_vision_export(self):
    fixture = shared_fixture()
    plan = vision_main.plan_vision_export(
        fixture.directory, image_size="32x16", quant="fp32", max_num_tokens=13
    )
    self.assertEqual(plan.config, fixture.config)
    self.assertEqual([grid.name for grid in plan.grids], ["32x16"])
    self.assertEqual(plan.max_image_positions, 4 * 3)
    self.assertEqual(plan.quant, "fp32")
    self.assertEqual(plan.image_token_regex, r"(\[IMG\])")
    with self.assertRaisesRegex(ValueError, "32x16 takes 12 positions"):
      vision_main.plan_vision_export(
          fixture.directory, image_size="32x16", max_num_tokens=12
      )
    buckets = vision_main.plan_vision_export(
        fixture.directory, image_size="16,64,32x16", max_num_tokens=73
    )
    self.assertEqual(
        [grid.name for grid in buckets.grids], ["16x16", "64x64", "32x16"]
    )
    self.assertEqual(buckets.quant, "int8")
    self.assertEqual(buckets.max_image_positions, 72)
    with self.assertRaisesRegex(ValueError, "64x64 takes 72 positions"):
      vision_main.plan_vision_export(
          fixture.directory, image_size="16,64,32x16", max_num_tokens=72
      )

  def test_flags(self):
    self.assertEqual(flags.FLAGS["vision_image_size"].default, "896")
    self.assertEqual(flags.FLAGS["vision_quant"].default, "int8")
    # The flag takes `bf16`, so that the export refuses it with its reason.
    self.assertEqual(
        flags.FLAGS["vision_quant"].parser.enum_values,
        ["int8", "int4", "fp32", "fp16", "bf16"],
    )
    with self.assertRaisesRegex(ValueError, "'bf16' is not supported"):
      vision_main.plan_vision_export(
          shared_fixture().directory, image_size="16", quant="bf16"
      )
    self.assertFalse(flags.FLAGS["embeddings_input"].default)
    self.assertFalse(flags.FLAGS["export_vision"].default)

  def test_standalone_export_writes_the_encoder(self):
    fixture = shared_fixture()
    output_dir = os.path.join(new_tmpdir(), "out")
    report = vision_main.run_vision_export(
        input_dir=fixture.directory,
        output_dir=output_dir,
        image_size="16x24,32",
        quant="fp32",
    )
    tflite_path = os.path.join(output_dir, "vision_encoder.tflite")
    self.assertEqual(report["tflite_path"], tflite_path)
    self.assertEqual(
        report["vision"]["tflite_bytes"], os.path.getsize(tflite_path)
    )
    self.assertEqual(report["vision"]["verification"]["problems"], [])
    self.assertEqual(
        report["vision"]["verification"]["signatures"],
        ["vision_16x24", "vision_32x32"],
    )
    self.assertNotIn("litertlm_path", report)
    grids = vision_modeling.resolve_grids(fixture.config, "16x24,32")
    tower = vision_exportable.load_eager_tower(
        fixture.directory, fixture.config, grids
    )
    for grid in grids:
      image = random_image(grid, seed=5)
      with torch.no_grad():
        want = tower(torch.from_numpy(image)).numpy()
      np.testing.assert_allclose(
          run_tflite(tflite_path, f"vision_{grid.name}", image),
          want,
          rtol=0,
          atol=1e-4,
      )
    tensors = dict(fixture.tensors)
    del tensors["pre_mm_projector_norm.weight"]
    broken = write_vision_checkpoint(fixture.params, tensors)
    with self.assertRaisesRegex(ValueError, "does not fit the vision tower"):
      vision_main.run_vision_export(
          input_dir=broken,
          output_dir=os.path.join(new_tmpdir(), "out"),
          image_size="16x24",
      )


if __name__ == "__main__":
  absltest.main()
