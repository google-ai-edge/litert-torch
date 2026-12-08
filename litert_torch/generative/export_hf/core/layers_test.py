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
"""Unit tests for `export_hf.core.layers`."""

from __future__ import annotations

import inspect
import os
import tempfile

from absl.testing import absltest
import litert_torch
from litert_torch.generative.export_hf.core import layers
from litert_torch.generative.export_hf.model_ext import omni_testing
import torch
from torch import nn
import torch.nn.functional as F


class _Fp16SimMode(torch.overrides.TorchFunctionMode):
  """Simulates WebGPU FP16 intermediate arithmetic on matmul, mul, and add."""

  _FP16_OPS = frozenset({
      torch.matmul,
      torch.Tensor.matmul,
      torch.mul,
      torch.Tensor.mul,
      torch.Tensor.__mul__,
      torch.Tensor.__rmul__,
      torch.add,
      torch.Tensor.add,
      torch.Tensor.__add__,
      torch.Tensor.__radd__,
  })

  def __init__(self):
    super().__init__()
    self.intercepted_ops: list[object] = []

  @staticmethod
  def _to_fp16(arg):
    if isinstance(arg, torch.Tensor) and arg.is_floating_point():
      return arg.to(torch.float16)
    if isinstance(arg, float):
      return torch.tensor(arg, dtype=torch.float16)
    return arg

  def __torch_function__(self, func, types, args=(), kwargs=None):
    kwargs = kwargs or {}
    if func in self._FP16_OPS:
      self.intercepted_ops.append(func)
      orig_dtype = next(
          (
              a.dtype
              for a in args
              if isinstance(a, torch.Tensor) and a.is_floating_point()
          ),
          torch.float32,
      )
      fp16_args = tuple(self._to_fp16(a) for a in args)
      res = func(*fp16_args, **kwargs)
      if isinstance(res, torch.Tensor) and res.is_floating_point():
        return res.to(orig_dtype)
      return res
    return func(*args, **kwargs)


class _SdpaExportWrapper(nn.Module):

  def __init__(self, num_kv_groups: int):
    super().__init__()
    self.num_kv_groups = num_kv_groups

  def forward(
      self,
      q: torch.Tensor,
      k: torch.Tensor,
      v: torch.Tensor,
      mask: torch.Tensor,
  ) -> dict[str, torch.Tensor]:
    return {
        'out': layers.sdpa_rank4(
            q,
            k,
            v,
            attention_mask=mask,
            num_kv_groups=self.num_kv_groups,
        )
    }


class LayersTest(absltest.TestCase):

  def test_rotate_half_and_apply_rotary_pos_emb(self):
    torch.manual_seed(0)
    q = torch.randn(1, 4, 6, 8)
    k = torch.randn(1, 4, 6, 8)
    angles = torch.randn(1, 6, 4)
    cos = torch.cat([angles.cos(), angles.cos()], dim=-1)
    sin = torch.cat([angles.sin(), angles.sin()], dim=-1)

    q_rot, k_rot = layers.apply_rotary_pos_emb(q, k, cos, sin)
    self.assertEqual(q_rot.shape, q.shape)
    self.assertEqual(k_rot.shape, k.shape)
    # RoPE is an orthogonal rotation, preserving L2 norms.
    torch.testing.assert_close(
        q_rot.norm(dim=-1), q.norm(dim=-1), atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        k_rot.norm(dim=-1), k.norm(dim=-1), atol=1e-5, rtol=1e-5
    )

    # Pre-expanded 4D cos/sin should work identically.
    q_rot4, k_rot4 = layers.apply_rotary_pos_emb(
        q, k, cos.unsqueeze(1), sin.unsqueeze(1)
    )
    torch.testing.assert_close(q_rot4, q_rot)
    torch.testing.assert_close(k_rot4, k_rot)

  def test_apply_interleaved_rotary_pos_emb_matches_complex_rotation(self):
    torch.manual_seed(11)
    ids = torch.tensor(
        [[1.0, 0.0, 0.0], [2.0, 1.0, 2.0], [3.0, 2.0, 1.0]],
        dtype=torch.float32,
    )
    cos_4d, sin_4d = layers.build_axial_rope_3d(
        ids, axes_dims=(4, 4, 4), theta=256.0, expand_for_attention=True
    )
    # [B=2, S=3, H=2, D=12]
    q = torch.randn(2, 3, 2, 12)
    k = torch.randn(2, 3, 2, 12)
    q_rot, k_rot = layers.apply_interleaved_rotary_pos_emb(
        q, k, cos_4d, sin_4d, unsqueeze_dim=None
    )

    def _complex_ref(x: torch.Tensor) -> torch.Tensor:
      x_c = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
      c_c = torch.complex(cos_4d[..., 0::2], sin_4d[..., 0::2])
      return torch.view_as_real(x_c * c_c).reshape_as(x)

    torch.testing.assert_close(q_rot, _complex_ref(q), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(k_rot, _complex_ref(k), atol=1e-5, rtol=1e-5)

    # Also test unsqueeze_dim broadcasting for [B, H, S, D] with [1, S, D].
    cos_2d, sin_2d = layers.build_axial_rope_3d(
        ids, axes_dims=(4, 4, 4), theta=256.0
    )
    q_bhsd = q.transpose(1, 2)
    k_bhsd = k.transpose(1, 2)
    q_rot2, k_rot2 = layers.apply_interleaved_rotary_pos_emb(
        q_bhsd,
        k_bhsd,
        cos_2d.unsqueeze(0),
        sin_2d.unsqueeze(0),
        unsqueeze_dim=1,
    )
    torch.testing.assert_close(
        q_rot2, q_rot.transpose(1, 2), atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        k_rot2, k_rot.transpose(1, 2), atol=1e-5, rtol=1e-5
    )

    with self.assertRaises(ValueError):
      layers.rotate_interleaved(torch.zeros(1, 3))

  def test_repeat_kv_rank4_matches_repeat_interleave(self):
    torch.manual_seed(1)
    for batch in (1, 2):
      x = torch.randn(batch, 3, 5, 8)
      self.assertIs(layers.repeat_kv_rank4(x, 1), x)
      got = layers.repeat_kv_rank4(x, 4)
      ref = torch.repeat_interleave(x, repeats=4, dim=1)
      torch.testing.assert_close(got, ref)
    with self.assertRaises(ValueError):
      layers.repeat_kv_rank4(torch.zeros(2, 3, 4), 2)
    with self.assertRaises(ValueError):
      layers.repeat_kv_rank4(torch.zeros(1, 2, 3, 4), 0)

  def test_sdpa_rank4_parity_and_gpu_export(self):
    torch.manual_seed(2)
    q = torch.randn(1, 4, 5, 8)
    k = torch.randn(1, 2, 6, 8)
    v = torch.randn(1, 2, 6, 8)
    valid = torch.tensor(
        [[[[True, True, True, True, False, False]]]], dtype=torch.bool
    )
    additive = (1.0 - valid.float()) * -1e9

    out_add = layers.sdpa_rank4(
        q, k, v, attention_mask=additive, num_kv_groups=2
    )
    out_bool = layers.sdpa_rank4(q, k, v, attention_mask=valid, num_kv_groups=2)
    ref = F.scaled_dot_product_attention(
        q,
        torch.repeat_interleave(k, 2, dim=1),
        torch.repeat_interleave(v, 2, dim=1),
        attn_mask=additive,
    )
    torch.testing.assert_close(out_add, ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_bool, ref, atol=1e-5, rtol=1e-5)

    # Verify custom mask_value, attention_mask=None, and explicit scale.
    out_custom_mask = layers.sdpa_rank4(
        q, k, v, attention_mask=valid, num_kv_groups=2, mask_value=-2.0
    )
    ref_custom_mask = F.scaled_dot_product_attention(
        q,
        torch.repeat_interleave(k, 2, dim=1),
        torch.repeat_interleave(v, 2, dim=1),
        attn_mask=(1.0 - valid.float()) * -2.0,
    )
    torch.testing.assert_close(
        out_custom_mask, ref_custom_mask, atol=1e-5, rtol=1e-5
    )
    out_unmasked = layers.sdpa_rank4(
        q, k, v, attention_mask=None, num_kv_groups=2, scale=0.25
    )
    ref_unmasked = F.scaled_dot_product_attention(
        q,
        torch.repeat_interleave(k, 2, dim=1),
        torch.repeat_interleave(v, 2, dim=1),
        scale=0.25,
    )
    torch.testing.assert_close(out_unmasked, ref_unmasked, atol=1e-5, rtol=1e-5)

    # Export to TFLite and verify GPU compatibility (no >=5D tensors).
    with tempfile.TemporaryDirectory() as tmp:
      tflite_path = os.path.join(tmp, 'sdpa.tflite')
      mod = _SdpaExportWrapper(num_kv_groups=2).eval()
      litert_torch.convert(
          mod,
          sample_kwargs={'q': q, 'k': k, 'v': v, 'mask': additive},
      ).export(tflite_path)
      omni_testing.assert_gpu_compatible_tflite(tflite_path)
      omni_testing.assert_tflite_parity(
          tflite_path,
          mod,
          {'q': q, 'k': k, 'v': v, 'mask': additive},
          atol=1e-4,
      )

  def test_sdpa_rank4_fp16_safe_prescaling_and_mask(self):
    # Guard the FP16-safe default mask_value (-1e4, not -1e9 which overflows to
    # -inf in FP16 and causes 0.0 * (-inf) = NaN on valid positions).
    sig = inspect.signature(layers.sdpa_rank4)
    self.assertEqual(sig.parameters['mask_value'].default, -1e4)

    # Large-magnitude Q/K (`head_dim=64`, `|q|=|k|=56.0`):
    # - unscaled Q @ K^T = 64 * 56^2 = 200,704 (> FP16 max 65,504 -> inf),
    # - scaling ONLY q or ONLY k by half_scale = 64**-0.25 gives 70,959 (inf),
    # - symmetric pre-scaling on BOTH q and k gives 25,088 (finite).
    # Bool mask valid entries (`1.0 - True = 0.0`) multiplied by default
    # `mask_value=-1e4` must also stay finite under FP16 arithmetic.
    q = torch.full((1, 2, 2, 64), 56.0, dtype=torch.float32)
    k = torch.full((1, 1, 2, 64), 56.0, dtype=torch.float32)
    v = torch.tensor([[[[1.0] * 64, [3.0] * 64]]], dtype=torch.float32)
    valid = torch.tensor([[[[True, False]]]], dtype=torch.bool)
    ref = F.scaled_dot_product_attention(
        q,
        torch.repeat_interleave(k, 2, dim=1),
        torch.repeat_interleave(v, 2, dim=1),
        attn_mask=(1.0 - valid.float()) * -1e4,
    )
    with _Fp16SimMode() as fp16_mode:
      out = layers.sdpa_rank4(q, k, v, attention_mask=valid, num_kv_groups=2)
      # Confirm the FP16 simulator intercepted matmul, mul, and add, and
      # genuinely catches both a -1e9 mask regression (0.0 * -inf = NaN) and
      # unscaled / single-sided Q @ K^T overflow (> 65504 -> inf).
      self.assertIn(torch.matmul, fp16_mode.intercepted_ops)
      self.assertTrue(
          any(
              op in (torch.mul, torch.Tensor.mul, torch.Tensor.__mul__)
              for op in fp16_mode.intercepted_ops
          )
      )
      out_overflow_mask = layers.sdpa_rank4(
          q, k, v, attention_mask=valid, num_kv_groups=2, mask_value=-1e9
      )
      k_rep = layers.repeat_kv_rank4(k, 2)
      self.assertTrue(
          torch.isinf(torch.matmul(q, k_rep.transpose(-2, -1))).all()
      )
      half_scale = float(q.shape[-1]) ** -0.25
      self.assertTrue(
          torch.isinf(
              torch.matmul(q * half_scale, k_rep.transpose(-2, -1))
          ).all()
      )
      self.assertTrue(
          torch.isinf(
              torch.matmul(q, (k_rep * half_scale).transpose(-2, -1))
          ).all()
      )
    self.assertTrue(torch.isfinite(out).all())
    torch.testing.assert_close(out, ref, atol=1e-3, rtol=1e-3)
    self.assertTrue(torch.isnan(out_overflow_mask).all())

    # Moderate non-uniform Q/K with non-saturated softmax under FP16 simulation
    # also catches missing half_scale on either Q or K via parity against FP32.
    torch.manual_seed(7)
    q_mod = torch.randn(1, 2, 3, 64, dtype=torch.float32)
    k_mod = torch.randn(1, 1, 4, 64, dtype=torch.float32)
    v_mod = torch.randn(1, 1, 4, 64, dtype=torch.float32)
    valid_mod = torch.tensor([[[[True, True, True, False]]]], dtype=torch.bool)
    ref_mod = F.scaled_dot_product_attention(
        q_mod,
        torch.repeat_interleave(k_mod, 2, dim=1),
        torch.repeat_interleave(v_mod, 2, dim=1),
        attn_mask=(1.0 - valid_mod.float()) * -1e4,
    )
    with _Fp16SimMode():
      out_mod = layers.sdpa_rank4(
          q_mod, k_mod, v_mod, attention_mask=valid_mod, num_kv_groups=2
      )
    self.assertTrue(torch.isfinite(out_mod).all())
    torch.testing.assert_close(out_mod, ref_mod, atol=1e-2, rtol=1e-2)

  def test_sdpa_rank4_non_positive_scale(self):
    torch.manual_seed(13)
    q = torch.randn(1, 2, 3, 8, dtype=torch.float32)
    k = torch.randn(1, 1, 4, 8, dtype=torch.float32)
    v = torch.randn(1, 1, 4, 8, dtype=torch.float32)
    valid = torch.tensor([[[[True, True, False, False]]]], dtype=torch.bool)

    # scale=0.0 zeroes Q @ K^T scores -> uniform attention over valid keys.
    out_zero = layers.sdpa_rank4(
        q, k, v, attention_mask=valid, num_kv_groups=2, scale=0.0
    )
    expected_zero = torch.repeat_interleave(
        v[:, :, :2, :].mean(dim=2, keepdim=True), 2, dim=1
    ).expand_as(out_zero)
    torch.testing.assert_close(out_zero, expected_zero, atol=1e-5, rtol=1e-5)

    # Negative scale exercises the `resolved_scale <= 0.0` branch distinctly
    # from `math.sqrt(resolved_scale)`.
    out_neg = layers.sdpa_rank4(
        q, k, v, attention_mask=valid, num_kv_groups=2, scale=-0.25
    )
    k_rep = torch.repeat_interleave(k, 2, dim=1)
    v_rep = torch.repeat_interleave(v, 2, dim=1)
    scores_neg = (
        torch.matmul(q, k_rep.transpose(-2, -1)) * -0.25
        + (1.0 - valid.float()) * -1e4
    )
    ref_neg = torch.matmul(F.softmax(scores_neg, dim=-1), v_rep)
    torch.testing.assert_close(out_neg, ref_neg, atol=1e-5, rtol=1e-5)

  def test_swiglu_feed_forward_both_namings(self):
    torch.manual_seed(3)
    hf = layers.SwiGLUFeedForward(8, 16, bias=True, naming='hf')
    w123 = layers.SwiGLUFeedForward(8, 16, bias=True, naming='w123')
    with torch.no_grad():
      w123.w1.weight.copy_(hf.gate_proj.weight)
      w123.w1.bias.copy_(hf.gate_proj.bias)
      w123.w3.weight.copy_(hf.up_proj.weight)
      w123.w3.bias.copy_(hf.up_proj.bias)
      w123.w2.weight.copy_(hf.down_proj.weight)
      w123.w2.bias.copy_(hf.down_proj.bias)
    x = torch.randn(2, 4, 8)
    torch.testing.assert_close(hf(x), w123(x))
    with self.assertRaises(ValueError):
      layers.SwiGLUFeedForward(8, 16, naming='invalid')

  def test_token_embedder_wrapper(self):
    emb = layers.TokenEmbedderWrapper(16, 8, scale=2.0)
    ids = torch.tensor([[1, 3]], dtype=torch.int32)
    out = emb(ids)
    self.assertIsInstance(out, dict)
    self.assertIn('embeddings', out)
    torch.testing.assert_close(
        out['embeddings'], emb.embed_tokens(ids.long()) * 2.0
    )

    emb_raw = layers.TokenEmbedderWrapper(16, 8, output_key=None)
    raw = emb_raw(ids)
    self.assertIsInstance(raw, torch.Tensor)
    self.assertEqual(raw.shape, (1, 2, 8))

  def test_pack_and_unpack_patch_latents_2x2(self):
    torch.manual_seed(4)

    def _ref_pack_6d(latents: torch.Tensor, patch_size: int) -> torch.Tensor:
      b, c, h, w = latents.shape
      gh, gw = h // patch_size, w // patch_size
      return (
          latents.reshape(b, c, gh, patch_size, gw, patch_size)
          .permute(0, 2, 4, 3, 5, 1)
          .reshape(b, gh * gw, patch_size * patch_size * c)
      )

    def _ref_unpack_6d(
        packed: torch.Tensor, h: int, w: int, patch_size: int
    ) -> torch.Tensor:
      b = packed.shape[0]
      c = packed.shape[-1] // (patch_size * patch_size)
      gh, gw = h // patch_size, w // patch_size
      return (
          packed.reshape(b, gh, gw, patch_size, patch_size, c)
          .permute(0, 5, 1, 3, 2, 4)
          .reshape(b, c, h, w)
      )

    # Test both contiguous and non-contiguous (transposed/sliced) inputs.
    z_contig = torch.randn(2, 4, 8, 6)
    z_non_contig = torch.randn(2, 4, 6, 8).transpose(2, 3)
    self.assertFalse(z_non_contig.is_contiguous())
    for z in (z_contig, z_non_contig):
      packed = layers.pack_patch_latents_2x2(z, patch_size=2)
      self.assertEqual(packed.shape, (2, 12, 16))
      self.assertTrue(torch.equal(packed, _ref_pack_6d(z, 2)))

      # Also feed non-contiguous packed input to unpack_patch_latents_2x2.
      packed_non_contig = packed.transpose(1, 2).contiguous().transpose(1, 2)
      self.assertFalse(packed_non_contig.is_contiguous())
      for p in (packed, packed_non_contig):
        unpacked = layers.unpack_patch_latents_2x2(
            p, latent_h=8, latent_w=6, patch_size=2
        )
        self.assertTrue(torch.equal(unpacked, _ref_unpack_6d(p, 8, 6, 2)))
        self.assertTrue(torch.equal(unpacked, z))

    # Export pack + unpack to TFLite and verify GPU compatibility (rank <= 4).
    class _PatchRoundTrip(nn.Module):

      def forward(self, latents: torch.Tensor) -> dict[str, torch.Tensor]:
        p = layers.pack_patch_latents_2x2(latents, patch_size=2)
        u = layers.unpack_patch_latents_2x2(p, latent_h=8, latent_w=6)
        return {'packed': p, 'unpacked': u}

    with tempfile.TemporaryDirectory() as tmp:
      tflite_path = os.path.join(tmp, 'patch_roundtrip.tflite')
      litert_torch.convert(
          _PatchRoundTrip().eval(),
          sample_kwargs={'latents': z_contig},
      ).export(tflite_path)
      omni_testing.assert_gpu_compatible_tflite(tflite_path)

    with self.assertRaises(ValueError):
      layers.pack_patch_latents_2x2(torch.zeros(1, 4, 5, 6), patch_size=2)
    with self.assertRaises(ValueError):
      layers.pack_patch_latents_2x2(torch.zeros(4, 8, 6), patch_size=2)
    with self.assertRaises(ValueError):
      layers.unpack_patch_latents_2x2(
          packed, latent_h=8, latent_w=8, patch_size=2
      )
    with self.assertRaises(ValueError):
      layers.unpack_patch_latents_2x2(
          torch.zeros(2, 12), latent_h=8, latent_w=6, patch_size=2
      )

  def test_build_axial_rope_3d(self):
    ids = torch.tensor(
        [[1.0, 0.0, 0.0], [2.0, 1.0, 2.0], [3.0, 2.0, 1.0]],
        dtype=torch.float32,
    )
    cos, sin = layers.build_axial_rope_3d(ids, axes_dims=(4, 4, 4), theta=256.0)
    self.assertEqual(cos.shape, (3, 12))
    self.assertEqual(sin.shape, (3, 12))
    self.assertEqual(cos.dtype, torch.float32)
    # cos^2 + sin^2 == 1 everywhere, and pairwise-repeated layout [c0, c0, ...].
    torch.testing.assert_close(cos * cos + sin * sin, torch.ones_like(cos))
    self.assertTrue(torch.equal(cos[:, 0::2], cos[:, 1::2]))
    self.assertTrue(torch.equal(sin[:, 0::2], sin[:, 1::2]))
    # Verify exact numerical frequencies for dim=4, theta=256.0 -> [1.0, 1/16].
    expected_freqs = torch.tensor([1.0, 1.0 / 16.0], dtype=torch.float32)
    expected_angles = torch.cat(
        [
            torch.outer(ids[:, a], expected_freqs).repeat_interleave(2, dim=-1)
            for a in range(3)
        ],
        dim=-1,
    )
    torch.testing.assert_close(cos, expected_angles.cos(), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(sin, expected_angles.sin(), atol=1e-6, rtol=1e-6)

    cos_exp, sin_exp = layers.build_axial_rope_3d(
        ids,
        axes_dims=(4, 4, 4),
        theta=256.0,
        active_len=2,
        expand_for_attention=True,
    )
    self.assertEqual(cos_exp.shape, (1, 3, 1, 12))
    torch.testing.assert_close(cos_exp[:, 2], torch.zeros(1, 1, 12))
    torch.testing.assert_close(sin_exp[:, 2], torch.zeros(1, 1, 12))

    with self.assertRaises(ValueError):
      layers.build_axial_rope_3d(torch.zeros(3, 2), (4, 4, 4))
    with self.assertRaises(ValueError):
      layers.build_axial_rope_3d(ids, (4, 4))  # type: ignore[arg-type]
    with self.assertRaises(ValueError):
      layers.build_axial_rope_3d(ids, (3, 4, 4))


if __name__ == '__main__':
  absltest.main()
