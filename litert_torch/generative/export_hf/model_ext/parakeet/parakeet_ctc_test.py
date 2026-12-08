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
"""Tests for `ParakeetCTCEncoder` Layer-0 FP16 rescaling."""

from absl.testing import absltest
from litert_torch.generative.export_hf.model_ext.parakeet import parakeet_ctc
import torch
from transformers.models.parakeet import configuration_parakeet
from transformers.models.parakeet import modeling_parakeet


class ParakeetCtcTest(absltest.TestCase):

  def test_layer0_fp16_rescaling_preserves_parity_and_avoids_fp16_overflow(
      self,
  ):
    torch.manual_seed(0)
    encoder_cfg = configuration_parakeet.ParakeetEncoderConfig(
        hidden_size=1024,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=32,
        num_mel_bins=16,
        subsampling_conv_channels=8,
        subsampling_factor=4,
        conv_kernel_size=3,
        scale_input=True,
        dropout=0.0,
        dropout_positions=0.0,
        attention_dropout=0.0,
        activation_dropout=0.0,
        layerdrop=0.0,
    )
    ctc_cfg = configuration_parakeet.ParakeetCTCConfig(
        encoder_config=encoder_cfg,
        vocab_size=32,
    )
    ref_model = modeling_parakeet.ParakeetForCTC(ctc_cfg).eval()
    # Amplify subsampling output to mimic real Parakeet activations (~2500
    # before `input_scale=32.0`, overflowing FP16 `65504` to ~80,000).
    with torch.no_grad():
      ref_model.encoder.subsampling.linear.weight.mul_(4000.0)
      ref_model.encoder.subsampling.linear.bias.copy_(
          torch.randn_like(ref_model.encoder.subsampling.linear.bias) * 1000.0
      )

    orig_input_scale = float(ref_model.encoder.input_scale)
    orig_sub_weight = (
        ref_model.encoder.subsampling.linear.weight.detach().clone()
    )
    orig_sub_bias = ref_model.encoder.subsampling.linear.bias.detach().clone()
    orig_layer0 = ref_model.encoder.layers[0]
    orig_layer0_weights = (
        orig_layer0.feed_forward1.linear2.weight.detach().clone(),
        orig_layer0.self_attn.o_proj.weight.detach().clone(),
        orig_layer0.conv.pointwise_conv2.weight.detach().clone(),
        orig_layer0.feed_forward2.linear2.weight.detach().clone(),
    )

    input_features = torch.randn(1, 20, 16)
    with torch.no_grad():
      ref_out_before = ref_model(input_features=input_features).logits

    wrapper = parakeet_ctc.ParakeetCTCEncoder(ref_model).eval()
    self.assertEqual(wrapper._encoder.input_scale, 1.0)
    # Constructing `ParakeetCTCEncoder(ref_model)` must not mutate
    # `ref_model.encoder` in place (preserving `run_original_model()`), while
    # sharing Layers 1..N without duplicating them in memory.
    self.assertEqual(float(ref_model.encoder.input_scale), orig_input_scale)
    self.assertIsNot(wrapper._encoder.layers[0], ref_model.encoder.layers[0])
    self.assertIs(wrapper._encoder.layers[1], ref_model.encoder.layers[1])
    self.assertTrue(
        torch.equal(
            ref_model.encoder.subsampling.linear.weight, orig_sub_weight
        )
    )
    self.assertTrue(
        torch.equal(ref_model.encoder.subsampling.linear.bias, orig_sub_bias)
    )
    for got_w, orig_w in zip(
        (
            ref_model.encoder.layers[0].feed_forward1.linear2.weight,
            ref_model.encoder.layers[0].self_attn.o_proj.weight,
            ref_model.encoder.layers[0].conv.pointwise_conv2.weight,
            ref_model.encoder.layers[0].feed_forward2.linear2.weight,
        ),
        orig_layer0_weights,
        strict=True,
    ):
      self.assertTrue(torch.equal(got_w, orig_w))

    with torch.no_grad():
      ref_sub = ref_model.encoder.subsampling(input_features)
      ref_scaled_in = ref_sub * ref_model.encoder.input_scale
      self.assertGreater(ref_scaled_in.abs().max().item(), 65504.0)

      scaled_sub = wrapper._encoder.subsampling(input_features)
      self.assertLess(scaled_sub.abs().max().item(), 10000.0)
      pos_emb = wrapper._encoder.encode_positions(scaled_sub)
      layer0_out = wrapper._encoder.layers[0](
          scaled_sub, position_embeddings=pos_emb
      )
      self.assertLess(layer0_out.abs().max().item(), 10000.0)

      ref_out = ref_model(input_features=input_features).logits
      self.assertTrue(torch.equal(ref_out, ref_out_before))
      (got_out,) = wrapper(input_features)

    max_diff = (got_out - ref_out).abs().max().item()
    self.assertLess(max_diff, 1e-4)


if __name__ == '__main__':
  absltest.main()
