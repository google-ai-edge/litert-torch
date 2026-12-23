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
"""Unit tests for `quantize_safetensor` and `fast_octav_quant` C++ parity."""

import json
import os
import subprocess
import sys
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from litert_torch.generative.export_hf.model_ext.qwen4 import quantize_safetensor
from litert_torch.generative.layers import moe
import numpy as np
import safetensors
import safetensors.torch
import torch

try:
  from litert_torch.generative.export_hf.model_ext.qwen4 import fast_octav_quant  # pylint: disable=g-import-not-at-top
except ImportError:
  fast_octav_quant = None


class ExportOctavSafetensorsTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("bf16_b32_1t", torch.bfloat16, 32, 1),
      ("bf16_b128_4t", torch.bfloat16, 128, 4),
      ("f32_b32_2t", torch.float32, 32, 2),
      ("f32_b128_4t", torch.float32, 128, 4),
  )
  def test_blockwise_cpp_matches_reference_bit_exact(
      self, dtype: torch.dtype, block_size: int, num_threads: int
  ):
    g = torch.Generator().manual_seed(42)
    w = (torch.randn(137, 256, generator=g) * 0.15).to(dtype)
    # Include edge-case rows: all zeros, tiny subnormals, large outliers.
    w[0] = 0.0
    w[1] = 1e-6
    w[2, 0] = 25.0
    w[2, 1] = -25.0

    cpp_packed, cpp_scales = quantize_safetensor._octav_int4_blockwise_tensor(
        w, block_size, num_threads=num_threads
    )
    with mock.patch.object(quantize_safetensor, "fast_octav_quant", None):
      ref_packed, ref_scales = quantize_safetensor._octav_int4_blockwise(
          w.float().numpy(), block_size
      )

    self.assertTrue(torch.equal(cpp_packed, ref_packed))
    self.assertTrue(torch.equal(cpp_scales, ref_scales))

  @parameterized.named_parameters(
      ("cw_bf16_down", torch.bfloat16, None, False, 4, 8, 24),
      ("b128_bf16_down", torch.bfloat16, 128, False, 4, 8, 24),
      ("cw_bf16_gate_up", torch.bfloat16, None, True, 4, 8, 24),
      ("b128_bf16_gate_up", torch.bfloat16, 128, True, 4, 8, 24),
      ("cw_f32_down", torch.float32, None, False, 2, 8, 24),
      ("b128_f32_down", torch.float32, 128, False, 2, 8, 24),
      # Non-multiple-of-8 total blocks (3 * 5 = 15) exercises scalar tail loop.
      ("cw_bf16_tail", torch.bfloat16, None, False, 1, 3, 5),
      ("b128_f32_tail", torch.float32, 128, True, 2, 3, 5),
  )
  def test_moe_cpp_matches_reference_bit_exact(
      self,
      dtype: torch.dtype,
      block_size: int | None,
      is_gate_up: bool,
      num_threads: int,
      num_e: int,
      out_c: int,
  ):
    g = torch.Generator().manual_seed(7)
    in_c = 256
    src_out = 2 * out_c if is_gate_up else out_c
    raw = (torch.randn(num_e, src_out, in_c, generator=g) * 0.08).to(dtype)
    raw[0, 0] = 0.0
    raw[1, 1, 0] = 15.0

    offset = out_c if is_gate_up else 0
    cpp_packed, cpp_scales = quantize_safetensor._octav_int4_moe_from_raw(
        raw,
        out_c=out_c,
        src_out_offset=offset,
        block_size=block_size,
        num_threads=num_threads,
    )
    sub = raw[:, offset : offset + out_c, :]
    flat = moe.flatten_expert_weight(sub)
    with mock.patch.object(quantize_safetensor, "fast_octav_quant", None):
      ref_packed, ref_scales = quantize_safetensor._octav_int4_moe_4d(
          flat, block_size=block_size
      )

    self.assertTrue(torch.equal(cpp_packed, ref_packed))
    self.assertTrue(torch.equal(cpp_scales, ref_scales))

  def test_end_to_end_export_bit_exact_cpp_vs_fallback_and_deterministic(self):
    g = torch.Generator().manual_seed(123)
    src_dir = self.create_tempdir("src").full_path
    shard1 = {
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": (
            torch.randn(64, 128, generator=g).to(torch.bfloat16)
        ),
        "model.language_model.layers.0.mlp.experts.gate_up_proj": (
            torch.randn(4, 32, 256, generator=g).to(torch.bfloat16)
        ),
        "model.language_model.layers.0.mlp.experts.down_proj": (
            torch.randn(4, 256, 128, generator=g).to(torch.bfloat16)
        ),
    }
    shard2 = {
        "model.language_model.layers.1.mlp.experts.gate_up_proj": (
            torch.randn(4, 32, 256, generator=g).to(torch.bfloat16)
        ),
        "model.language_model.layers.1.mlp.experts.down_proj": (
            torch.randn(4, 256, 128, generator=g).to(torch.bfloat16)
        ),
        "model.language_model.embed_tokens.weight": (
            torch.randn(64, 128, generator=g).to(torch.bfloat16)
        ),
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": (
            torch.randn(64, 128, generator=g).to(torch.bfloat16)
        ),
        "lm_head.weight": torch.randn(64, 128, generator=g).to(torch.bfloat16),
        "model.language_model.norm.weight": (
            torch.randn(128, generator=g).to(torch.bfloat16)
        ),
    }
    safetensors.torch.save_file(
        shard1, os.path.join(src_dir, "model-00001-of-00002.safetensors")
    )
    safetensors.torch.save_file(
        shard2, os.path.join(src_dir, "model-00002-of-00002.safetensors")
    )
    wm = {k: "model-00001-of-00002.safetensors" for k in shard1}
    wm.update({k: "model-00002-of-00002.safetensors" for k in shard2})
    with open(os.path.join(src_dir, "model.safetensors.index.json"), "w") as f:
      json.dump({"metadata": {}, "weight_map": wm}, f)
    with open(os.path.join(src_dir, "config.json"), "w") as f:
      json.dump({"model_type": "qwen4"}, f)

    out_cpp = self.create_tempdir("out_cpp").full_path
    out_py = self.create_tempdir("out_py").full_path
    quantize_safetensor.export_octav_checkpoint(
        src_dir, out_cpp, jobs=4, recipe_mode="rc_b32"
    )
    with mock.patch.object(quantize_safetensor, "fast_octav_quant", None):
      quantize_safetensor.export_octav_checkpoint(
          src_dir, out_py, jobs=2, recipe_mode="rc_b32"
      )

    # Compare config.json and model.safetensors.index.json identically!
    for fname in ("config.json", "model.safetensors.index.json"):
      with (
          open(os.path.join(out_cpp, fname)) as f1,
          open(os.path.join(out_py, fname)) as f2,
      ):
        self.assertEqual(f1.read(), f2.read())

    with open(os.path.join(out_cpp, "model.safetensors.index.json")) as f:
      out_wm = json.load(f)["weight_map"]
    for key, shard in out_wm.items():
      with (
          safetensors.safe_open(
              os.path.join(out_cpp, shard), framework="pt"
          ) as f1,
          safetensors.safe_open(
              os.path.join(out_py, shard), framework="pt"
          ) as f2,
      ):
        self.assertTrue(
            torch.equal(f1.get_tensor(key), f2.get_tensor(key)),
            msg=f"Mismatch on tensor {key}",
        )

  def test_blockwise_and_moe_edge_cases_ties_outliers_and_nan(self):
    # Half-to-even ties (0.5 -> 0, 1.5 -> 2, 2.5 -> 2, -1.5 -> -2, -2.5 -> -2).
    w = torch.zeros((1, 32), dtype=torch.float32)
    w[0, :8] = torch.tensor(
        [0.5, 1.5, 2.5, 3.5, -0.5, -1.5, -2.5, -3.5], dtype=torch.float32
    )
    cpp_packed, _ = quantize_safetensor._octav_int4_blockwise_tensor(
        w, 32, num_threads=1
    )
    with mock.patch.object(quantize_safetensor, "fast_octav_quant", None):
      ref_packed, _ = quantize_safetensor._octav_int4_blockwise(w.numpy(), 32)
    self.assertTrue(torch.equal(cpp_packed, ref_packed))

    # Channelwise MoE clamps scale to kFp16Max (65504.0), so 1e30 / scale
    # exceeds INT32_MAX; verify positive/negative outliers clamp to 7 / -8
    # (no signed-int wraparound) and NaN maps to 0.
    def _unpack_nibble(byte_val: int, high: bool) -> int:
      nib = (byte_val >> 4) & 0xF if high else byte_val & 0xF
      return nib - 16 if nib >= 8 else nib

    moe_raw = torch.ones((1, 2, 32), dtype=torch.float32)
    moe_raw[0, 0, 0] = 1e30  # > INT_MAX * 65504 -> 7
    moe_raw[0, 0, 1] = -1e30  # < -INT_MAX * 65504 -> -8
    moe_raw[0, 0, 2] = float("inf")  # +Inf -> 7
    moe_raw[0, 0, 3] = float("-inf")  # -Inf -> -8
    moe_raw[0, 0, 4] = float("nan")  # NaN -> 0
    moe_packed, _ = quantize_safetensor._octav_int4_moe_from_raw(
        moe_raw, out_c=2, src_out_offset=0, block_size=None, num_threads=1
    )
    with mock.patch.object(quantize_safetensor, "fast_octav_quant", None):
      moe_packed_py, _ = quantize_safetensor._octav_int4_moe_from_raw(
          moe_raw, out_c=2, src_out_offset=0, block_size=None, num_threads=1
      )
    for packed in (moe_packed, moe_packed_py):
      row0 = packed[0, 0, 0].tolist()
      self.assertEqual(_unpack_nibble(row0[0], False), 7)
      self.assertEqual(_unpack_nibble(row0[0], True), -8)
      self.assertEqual(_unpack_nibble(row0[1], False), 7)
      self.assertEqual(_unpack_nibble(row0[1], True), -8)
      self.assertEqual(_unpack_nibble(row0[2], False), 0)

  def test_fast_octav_quant_rejects_invalid_buffers_and_params(self):
    if fast_octav_quant is None:
      self.skipTest("fast_octav_quant C++ extension is unavailable.")
    src = np.zeros((4, 32), dtype=np.float32)
    dst_p = np.zeros((4, 16), dtype=np.uint8)
    dst_s = np.zeros((4, 1), dtype=np.int16)

    # Non-contiguous source buffer.
    non_contig = np.zeros((4, 64), dtype=np.float32)[:, ::2]
    with self.assertRaises(ValueError):
      fast_octav_quant.octav_int4_blockwise_f32(
          non_contig, dst_p, dst_s, 4, 32, 32, 1
      )

    # Wrong itemsize (float64 instead of float32).
    f64_src = np.zeros((4, 32), dtype=np.float64)
    with self.assertRaises(ValueError):
      fast_octav_quant.octav_int4_blockwise_f32(
          f64_src, dst_p, dst_s, 4, 32, 32, 1
      )

    # Negative block_size in MoE kernel.
    moe_src = np.zeros((2, 4, 32), dtype=np.float32)
    moe_p = np.zeros((8, 16), dtype=np.uint8)
    moe_s = np.zeros((8, 1), dtype=np.int16)
    with self.assertRaises(ValueError):
      fast_octav_quant.octav_int4_moe_f32(
          moe_src, moe_p, moe_s, 2, 4, 32, 4, 0, -32, 1
      )

    # Read-only destination buffer.
    ro_dst = dst_p.copy()
    ro_dst.flags.writeable = False
    with self.assertRaises(ValueError):
      fast_octav_quant.octav_int4_blockwise_f32(
          src, ro_dst, dst_s, 4, 32, 32, 1
      )

  def test_empty_shard_tasks_skips_mtp_cleanly(self):
    src_dir = self.create_tempdir("src_mtp_only").full_path
    out_dir = self.create_tempdir("out_mtp_only").full_path
    safetensors.torch.save_file(
        {"mtp.weight": torch.zeros((4, 4), dtype=torch.bfloat16)},
        os.path.join(src_dir, "model-00001-of-00001.safetensors"),
    )
    with open(os.path.join(src_dir, "model.safetensors.index.json"), "w") as f:
      json.dump(
          {
              "metadata": {},
              "weight_map": {"mtp.weight": "model-00001-of-00001.safetensors"},
          },
          f,
      )
    with open(os.path.join(src_dir, "config.json"), "w") as f:
      json.dump({"model_type": "qwen4"}, f)

    quantize_safetensor.export_octav_checkpoint(
        src_dir, out_dir, jobs=4, skip_mtp=True
    )
    with open(os.path.join(out_dir, "model.safetensors.index.json")) as f:
      idx = json.load(f)
    self.assertEqual(idx["weight_map"], {})

  def test_lazy_import_skips_heavy_modules(self):
    if sys.executable:
      script = (
          "import sys; from litert_torch.generative.export_hf.model_ext.qwen4"
          " import quantize_safetensor; assert"
          " 'litert_torch.converter_v2' not in sys.modules,"
          " 'litert_torch.converter_v2 was eagerly imported'; assert"
          " 'litert_torch.generative.export_hf.model_ext.builtin_extensions'"
          " not in sys.modules, 'builtin_extensions was eagerly imported'"
      )
      env = dict(os.environ)
      env["PYTHONPATH"] = os.pathsep.join(sys.path)
      proc = subprocess.run(
          [sys.executable, "-c", script],
          capture_output=True,
          text=True,
          env=env,
          check=False,
      )
      self.assertEqual(
          proc.returncode,
          0,
          msg=f"Subprocess failed:\nstdout={proc.stdout}\nstderr={proc.stderr}",
      )
    else:
      self.assertNotIn("litert_torch.converter_v2", sys.modules)
      self.assertNotIn(
          "litert_torch.generative.export_hf.model_ext.builtin_extensions",
          sys.modules,
      )


if __name__ == "__main__":
  absltest.main()
