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
"""Tests for LFM2 model export patches."""

from absl.testing import parameterized
import litert_torch
import litert_torch.generative.export_hf  # pylint: disable=unused-import
from litert_torch.generative.export_hf.core import exportable_module_config
from litert_torch.generative.export_hf.model_ext.lfm2 import patch
import torch
from transformers.models.lfm2 import modeling_lfm2

from absl.testing import absltest as googletest


def _get_dummy_lfm2_config():
  config = modeling_lfm2.Lfm2Config(
      num_attention_heads=4,
      num_key_value_heads=2,
      hidden_size=64,
      intermediate_size=128,
      block_auto_adjust_ff_dim=False,
      num_hidden_layers=2,
      layer_types=["conv", "full_attention"],
      full_attn_idxs=[1],
      rope_parameters={"rope_type": "default", "rope_theta": 1000000.0},
  )
  config._attn_implementation = "eager"
  return config


def _get_dummy_position_embeddings(config, hidden_states, position_ids):
  rotary_emb = modeling_lfm2.Lfm2RotaryEmbedding(config)
  return rotary_emb(hidden_states, position_ids=position_ids)


class PatchTest(parameterized.TestCase):

  def test_fused_lfm2_attention_qkv(self):
    config = _get_dummy_lfm2_config()
    original_attn = modeling_lfm2.Lfm2Attention(config, layer_idx=1)
    fused_attn = patch.FusedLfm2Attention(original_attn, fuse_qkv=True)

    batch_size = 2
    seq_len = 4
    hidden_states = torch.randn(batch_size, seq_len, config.hidden_size)
    position_ids = torch.arange(seq_len).unsqueeze(0).expand(batch_size, -1)
    position_embeddings = _get_dummy_position_embeddings(
        config, hidden_states, position_ids
    )

    with torch.no_grad():
      expected_output, _ = original_attn(
          hidden_states=hidden_states,
          position_embeddings=position_embeddings,
          attention_mask=None,
      )
      actual_output, _ = fused_attn(
          hidden_states=hidden_states,
          position_embeddings=position_embeddings,
          attention_mask=None,
      )

    self.assertTrue(
        torch.allclose(expected_output, actual_output, rtol=1e-5, atol=1e-5),
        "Fused QKV Attention Output Mismatch.\n"
        f"Expected: {expected_output}\nActual: {actual_output}",
    )

  def test_fused_lfm2_attention_qkv_norm_rope(self):
    config = _get_dummy_lfm2_config()
    original_attn = modeling_lfm2.Lfm2Attention(config, layer_idx=1)
    fused_attn = patch.FusedLfm2Attention(
        original_attn,
        fuse_qkv=True,
        use_qkv_norm_rope_composite=True,
    )

    batch_size = 2
    seq_len = 4
    hidden_states = torch.randn(batch_size, seq_len, config.hidden_size)
    position_ids = torch.arange(seq_len).unsqueeze(0).expand(batch_size, -1)
    position_embeddings = _get_dummy_position_embeddings(
        config, hidden_states, position_ids
    )

    with torch.no_grad():
      expected_output, _ = original_attn(
          hidden_states=hidden_states,
          position_embeddings=position_embeddings,
          attention_mask=None,
      )
      actual_output, _ = fused_attn(
          hidden_states=hidden_states,
          position_embeddings=position_embeddings,
          attention_mask=None,
          position_ids=position_ids,
      )

    self.assertTrue(
        torch.allclose(expected_output, actual_output, rtol=1e-5, atol=1e-5),
        "Fused QKV Norm RoPE Composite Attention Output Mismatch.\n"
        f"Expected: {expected_output}\nActual: {actual_output}",
    )

  def test_fused_lfm2_mlp_gate_up(self):
    config = _get_dummy_lfm2_config()
    original_mlp = modeling_lfm2.Lfm2MLP(config)
    fused_mlp = patch.FusedLfm2MLP(original_mlp)

    batch_size = 2
    seq_len = 4
    x = torch.randn(batch_size, seq_len, config.hidden_size)

    with torch.no_grad():
      expected_output = original_mlp(x)
      actual_output = fused_mlp(x)

    self.assertTrue(
        torch.allclose(expected_output, actual_output, rtol=1e-5, atol=1e-5),
        "Fused Gate+Up MLP Output Mismatch.\n"
        f"Expected: {expected_output}\nActual: {actual_output}",
    )

  def test_fused_lfm2_mlp_swiglu_composite(self):
    config = _get_dummy_lfm2_config()
    original_mlp = modeling_lfm2.Lfm2MLP(config)
    fused_mlp = patch.FusedLfm2MLP(original_mlp, use_swiglu_composite=True)

    batch_size = 2
    seq_len = 4
    x = torch.randn(batch_size, seq_len, config.hidden_size)

    with torch.no_grad():
      expected_output = original_mlp(x)
      actual_output = fused_mlp(x)

    self.assertTrue(
        torch.allclose(expected_output, actual_output, rtol=1e-5, atol=1e-5),
        "Fused SwiGLU Composite MLP Output Mismatch.\n"
        f"Expected: {expected_output}\nActual: {actual_output}",
    )

  def test_lfm2_rms_norm(self):
    dim = 64
    original_norm = modeling_lfm2.Lfm2RMSNorm(dim)
    patched_norm = patch.Lfm2RMSNorm(dim)
    patched_norm.weight.data.copy_(original_norm.weight.data)

    x = torch.randn(2, 4, dim)
    with torch.no_grad():
      expected_output = original_norm(x)
      actual_output = patched_norm(x)

    self.assertTrue(
        torch.allclose(expected_output, actual_output, rtol=1e-5, atol=1e-5),
        "LFM2 RMSNorm Output Mismatch.\n"
        f"Expected: {expected_output}\nActual: {actual_output}",
    )

  def test_convert_full_model_layers(self):
    config = _get_dummy_lfm2_config()
    model = modeling_lfm2.Lfm2ForCausalLM(config).eval()

    export_config = exportable_module_config.ExportableModuleConfig(
        model="dummy",
        output_dir=None,
        fuse_gate_up=True,
        use_swiglu_composite=True,
        fuse_qkv=True,
        use_qkv_norm_rope_composite=True,
    )

    with patch.patch_lfm2_model(model, export_config):
      # Verify layers patched
      self.assertIsInstance(
          model.model.layers[0].feed_forward, patch.FusedLfm2MLP
      )
      self.assertIsInstance(
          model.model.layers[1].self_attn, patch.FusedLfm2Attention
      )

      # 1. Test MLP conversion
      mlp = model.model.layers[0].feed_forward
      x = torch.randn(1, 4, config.hidden_size)
      edge_mlp = litert_torch.convert(mlp, (x,))
      self.assertIsNotNone(edge_mlp)

      # 2. Test attention wrapper
      class AttnWrapper(torch.nn.Module):

        def __init__(self, attn):
          super().__init__()
          self.attn = attn

        def forward(self, h, pos):
          return self.attn(h, position_ids=pos)[0]

      attn_wrap = AttnWrapper(model.model.layers[1].self_attn).eval()
      pos = torch.arange(4, dtype=torch.int32).unsqueeze(0)
      edge_attn = litert_torch.convert(attn_wrap, (x, pos))
      self.assertIsNotNone(edge_attn)

  def test_short_conv_decode_and_prefill(self):
    config = _get_dummy_lfm2_config()
    conv = patch.short_conv_lib.Lfm2ShortConv(config, layer_idx=0)

    expected_shape = (1, config.conv_L_cache - 1, config.hidden_size)

    class DummyLayer:

      def __init__(self):
        self.conv_states = torch.zeros(expected_shape)

    class DummyCache:

      def __init__(self):
        self.layers = [DummyLayer()]

    cache = DummyCache()
    # Prefill
    x_prefill = torch.randn(1, 4, config.hidden_size)
    out_prefill = conv(x_prefill, past_key_values=cache)
    self.assertEqual(out_prefill.shape, (1, 4, config.hidden_size))
    self.assertEqual(cache.layers[0].conv_states.shape, expected_shape)

    # Decode
    x_decode = torch.randn(1, 1, config.hidden_size)
    out_decode = conv(x_decode, past_key_values=cache)
    self.assertEqual(out_decode.shape, (1, 1, config.hidden_size))
    self.assertEqual(cache.layers[0].conv_states.shape, expected_shape)

  def test_short_conv_decode_composite(self):
    config = _get_dummy_lfm2_config()
    conv_standard = patch.short_conv_lib.Lfm2ShortConv(
        config, layer_idx=0, use_short_conv_composite=False
    )
    conv_composite = patch.short_conv_lib.Lfm2ShortConv(
        config, layer_idx=0, use_short_conv_composite=True
    )
    conv_composite.load_state_dict(conv_standard.state_dict())

    expected_shape = (1, config.conv_L_cache - 1, config.hidden_size)

    class DummyLayer:

      def __init__(self, state):
        self.conv_states = state.clone()

    class DummyCache:

      def __init__(self, state):
        self.layers = [DummyLayer(state)]

    init_state = torch.randn(expected_shape)
    cache_std = DummyCache(init_state)
    cache_comp = DummyCache(init_state)

    x_decode = torch.randn(1, 1, config.hidden_size)

    with torch.no_grad():
      out_std = conv_standard(x_decode, past_key_values=cache_std)
      out_comp = conv_composite(x_decode, past_key_values=cache_comp)

    self.assertTrue(
        torch.allclose(out_std, out_comp, rtol=1e-5, atol=1e-5),
        "Output mismatch between standard and composite short conv",
    )
    self.assertTrue(
        torch.allclose(
            cache_std.layers[0].conv_states,
            cache_comp.layers[0].conv_states,
            rtol=1e-5,
            atol=1e-5,
        ),
        "Next state mismatch",
    )

  @parameterized.named_parameters(
      ("full", 4, False),
      ("padded", 2, False),
      ("shorter_than_state", 1, False),
      ("no_mask", None, False),
      ("full_with_bias", 4, True),
      ("padded_with_bias", 2, True),
  )
  def test_short_conv_prefill_composite(self, num_valid, conv_bias):
    config = _get_dummy_lfm2_config()
    config.conv_bias = conv_bias
    conv_standard = patch.short_conv_lib.Lfm2ShortConv(config, layer_idx=0)
    conv_composite = patch.short_conv_lib.Lfm2ShortConv(
        config, layer_idx=0, use_short_conv_composite=True
    )
    conv_composite.load_state_dict(conv_standard.state_dict())

    expected_shape = (1, config.conv_L_cache - 1, config.hidden_size)

    class DummyLayer:

      def __init__(self, state):
        self.conv_states = state.clone()

    class DummyCache:

      def __init__(self, state):
        self.layers = [DummyLayer(state)]

    init_state = torch.randn(expected_shape)
    cache_std = DummyCache(init_state)
    cache_comp = DummyCache(init_state)

    seq_len = 4
    x_prefill = torch.randn(1, seq_len, config.hidden_size)
    valid_mask: torch.Tensor | None = None
    if num_valid is not None:
      valid_mask = (torch.arange(seq_len) < num_valid).unsqueeze(0)

    with torch.no_grad():
      out_std = conv_standard(
          x_prefill, past_key_values=cache_std, valid_mask=valid_mask
      )
      out_comp = conv_composite(
          x_prefill, past_key_values=cache_comp, valid_mask=valid_mask
      )

    torch.testing.assert_close(out_comp, out_std, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(
        cache_comp.layers[0].conv_states, cache_std.layers[0].conv_states
    )

  @parameterized.named_parameters(
      ("composite_full", True, 4),
      ("composite_padded", True, 2),
      ("composite_one_token", True, 1),
      ("decomposed_full", False, 4),
      ("decomposed_padded", False, 2),
      ("decomposed_one_token", False, 1),
  )
  def test_short_conv_prefill_matches_sequential_decode(
      self, use_short_conv_composite, num_valid
  ):
    config = _get_dummy_lfm2_config()
    conv = patch.short_conv_lib.Lfm2ShortConv(
        config,
        layer_idx=0,
        use_short_conv_composite=use_short_conv_composite,
    )

    class DummyLayer:

      def __init__(self, state):
        self.conv_states = state.clone()

    class DummyCache:

      def __init__(self, state):
        self.layers = [DummyLayer(state)]

    init_state = torch.randn(1, config.conv_L_cache - 1, config.hidden_size)
    prefill_cache = DummyCache(init_state)
    decode_cache = DummyCache(init_state)

    seq_len = 4
    x = torch.randn(1, seq_len, config.hidden_size)
    valid_mask = (torch.arange(seq_len) < num_valid).unsqueeze(0)

    with torch.no_grad():
      prefill_out = conv(
          x, past_key_values=prefill_cache, valid_mask=valid_mask
      )
      decode_out = torch.cat(
          [
              conv(x[:, t : t + 1], past_key_values=decode_cache)
              for t in range(num_valid)
          ],
          dim=1,
      )

    torch.testing.assert_close(
        prefill_out[:, :num_valid], decode_out, rtol=1e-5, atol=1e-5
    )
    torch.testing.assert_close(
        prefill_cache.layers[0].conv_states, decode_cache.layers[0].conv_states
    )

  @parameterized.named_parameters(
      ("composite", True),
      ("decomposed", False),
  )
  def test_short_conv_prefill_composite_export(self, use_short_conv_composite):
    config = _get_dummy_lfm2_config()

    class DummyLayer:

      def __init__(self, state):
        self.conv_states = state

    class DummyCache:

      def __init__(self, state):
        self.layers = [DummyLayer(state)]

    class ConvWrapper(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.conv = patch.short_conv_lib.Lfm2ShortConv(
            config,
            layer_idx=0,
            use_short_conv_composite=use_short_conv_composite,
        )

      def forward(self, hidden_states, conv_state, valid_mask):
        cache = DummyCache(conv_state)
        y = self.conv(
            hidden_states, past_key_values=cache, valid_mask=valid_mask
        )
        return y, cache.layers[0].conv_states

    args = (
        torch.randn(1, 4, config.hidden_size),
        torch.randn(1, config.conv_L_cache - 1, config.hidden_size),
        torch.tensor([[True, True, True, False]]),
    )
    module = ConvWrapper().eval()
    graph_str = str(torch.export.export(module, args).graph)
    self.assertEqual(
        "odml.short_conv_step" in graph_str, use_short_conv_composite
    )

    # The composite survives conversion, and the LiteRT CPU runtime (which runs
    # the composite decomposition) matches PyTorch.
    edge_model = litert_torch.convert(module, args)
    self.assertEqual(
        b"odml.short_conv_step" in edge_model.model_content(),
        use_short_conv_composite,
    )
    outputs = edge_model(*(arg.numpy() for arg in args))
    if not isinstance(outputs, tuple):
      self.fail(f"Expected a tuple of outputs, got {type(outputs)}.")
    with torch.no_grad():
      expected_y, expected_state = module(*args)
    torch.testing.assert_close(
        torch.as_tensor(outputs[0]), expected_y, rtol=1e-4, atol=1e-4
    )
    torch.testing.assert_close(
        torch.as_tensor(outputs[1]), expected_state, rtol=1e-4, atol=1e-4
    )

  def test_patch_sets_short_conv_composite_flag(self):
    config = _get_dummy_lfm2_config()
    with patch.lfm2_litert_patch():
      model = modeling_lfm2.Lfm2ForCausalLM(config).eval()
    convs = [
        m
        for m in model.modules()
        if isinstance(m, patch.short_conv_lib.Lfm2ShortConv)
    ]
    self.assertLen(convs, 1)
    conv = convs[0]
    self.assertFalse(conv.use_short_conv_composite)

    export_config = exportable_module_config.ExportableModuleConfig(
        model="dummy",
        output_dir=None,
        use_short_conv_composite=True,
    )
    with patch.patch_lfm2_model(model, export_config):
      self.assertTrue(conv.use_short_conv_composite)

  def test_patch_lfm2_model_with_single_gpu_composites_flag(self):
    torch.manual_seed(0)
    config = _get_dummy_lfm2_config()
    config.vocab_size = 256
    model = modeling_lfm2.Lfm2ForCausalLM(config).eval()

    export_config = exportable_module_config.ExportableModuleConfig(
        model="dummy",
        apply_gpu_composites=True,
    )

    with patch.patch_lfm2_model(model, export_config):
      self.assertIsInstance(
          model.model.layers[0].feed_forward, patch.FusedLfm2MLP
      )
      self.assertTrue(model.model.layers[0].feed_forward.use_swiglu_composite)
      self.assertIsInstance(
          model.model.layers[1].self_attn, patch.FusedLfm2Attention
      )
      self.assertTrue(model.model.layers[1].self_attn.fuse_qkv)
      self.assertTrue(
          model.model.layers[1].self_attn.use_qkv_norm_rope_composite
      )

  def test_lfm2_patched_modules_accept_cache_kwarg(self):
    torch.manual_seed(0)
    config = _get_dummy_lfm2_config()
    hidden_states = torch.randn(1, 4, config.hidden_size)
    position_ids = torch.arange(4).unsqueeze(0)
    position_embeddings = _get_dummy_position_embeddings(
        config, hidden_states, position_ids
    )

    class _DummyLayerCache:

      def __init__(self, state):
        self.conv_states = state

    class _DummyCache:

      def __init__(self, state):
        self.layers = [_DummyLayerCache(state)]
        self.update_calls = 0

      def update(self, k, v, layer_idx, *args, **kwargs):
        del layer_idx, args, kwargs
        self.update_calls += 1
        return k + 0.5, v + 0.5

    init_state = torch.randn(1, config.conv_L_cache - 1, config.hidden_size)
    with patch.lfm2_litert_patch():
      conv_layer = modeling_lfm2.Lfm2DecoderLayer(config, layer_idx=0).eval()
      unfused_attn_layer = modeling_lfm2.Lfm2DecoderLayer(
          config, layer_idx=1
      ).eval()
      fused_attn_layer = modeling_lfm2.Lfm2DecoderLayer(
          config, layer_idx=1
      ).eval()

    setattr(
        fused_attn_layer,
        "self_attn",
        patch.FusedLfm2Attention(fused_attn_layer.self_attn, fuse_qkv=True),
    )

    cache_new = _DummyCache(init_state.clone())
    cache_legacy = _DummyCache(init_state.clone())
    cache_unfused = _DummyCache(init_state.clone())
    with torch.no_grad():
      conv_out_new = conv_layer(
          hidden_states=hidden_states,
          position_ids=position_ids,
          cache=cache_new,
      )
      conv_out_legacy = conv_layer(
          hidden_states=hidden_states,
          position_ids=position_ids,
          past_key_values=cache_legacy,
      )
      unfused_attn_out_new = unfused_attn_layer(
          hidden_states=hidden_states,
          position_embeddings=position_embeddings,
          position_ids=position_ids,
          cache=cache_unfused,
      )
      unfused_attn_out_uncached = unfused_attn_layer(
          hidden_states=hidden_states,
          position_embeddings=position_embeddings,
          position_ids=position_ids,
      )
      attn_out_new = fused_attn_layer(
          hidden_states=hidden_states,
          position_embeddings=position_embeddings,
          position_ids=position_ids,
          cache=cache_new,
      )
      attn_out_legacy = fused_attn_layer(
          hidden_states=hidden_states,
          position_embeddings=position_embeddings,
          position_ids=position_ids,
          past_key_values=cache_legacy,
      )
    torch.testing.assert_close(conv_out_new, conv_out_legacy)
    torch.testing.assert_close(
        cache_new.layers[0].conv_states, cache_legacy.layers[0].conv_states
    )
    self.assertEqual(cache_unfused.update_calls, 1)
    self.assertFalse(
        torch.allclose(unfused_attn_out_new, unfused_attn_out_uncached)
    )
    self.assertEqual(cache_new.update_calls, 1)
    self.assertEqual(cache_legacy.update_calls, 1)
    torch.testing.assert_close(attn_out_new, attn_out_legacy)

  def test_short_conv_exports_with_dynamic_seq_len(self):
    config = _get_dummy_lfm2_config()
    conv = patch.short_conv_lib.Lfm2ShortConv(config, layer_idx=0).eval()
    state_shape = (1, config.conv_L_cache - 1, config.hidden_size)

    class _DummyLayer:

      def __init__(self, conv_states):
        self.conv_states = conv_states

    class _DummyCache:

      def __init__(self, conv_states):
        self.layers = [_DummyLayer(conv_states)]

    class _Wrapper(torch.nn.Module):

      def __init__(self, module):
        super().__init__()
        self.module = module

      def forward(self, hidden_states, conv_state, cache_position):
        cache = _DummyCache(conv_state)
        out = self.module(
            hidden_states=hidden_states,
            past_key_values=cache,
            cache_position=cache_position,
        )
        return out, cache.layers[0].conv_states

    wrapper = _Wrapper(conv).eval()
    seq_dim = torch.export.Dim("seq_len", min=1, max=32)
    sample_x = torch.randn(1, 6, config.hidden_size)
    sample_state = torch.randn(state_shape)
    sample_pos = torch.arange(6, dtype=torch.int32)
    exported = torch.export.export(
        wrapper,
        (sample_x, sample_state, sample_pos),
        dynamic_shapes=({1: seq_dim}, None, {0: seq_dim}),
    )

    cases = (
        torch.arange(1, dtype=torch.int32),
        torch.arange(2, dtype=torch.int32),
        torch.arange(5, dtype=torch.int32),
        # Padding rows after the real tokens have position 0.
        torch.tensor([3, 4, 5, 0, 0], dtype=torch.int32),
        torch.tensor([7, 0, 0], dtype=torch.int32),
    )
    for pos in cases:
      with self.subTest(pos=pos.tolist()):
        x = torch.randn(1, pos.shape[0], config.hidden_size)
        state = torch.randn(state_shape)
        # The first row and every row whose position increases are valid.
        valid_mask = torch.cat((torch.tensor([True]), pos[1:] > pos[:-1]))
        masked_cache = _DummyCache(state)
        with torch.no_grad():
          expected_out, expected_state = wrapper(x, state, pos)
          actual_out, actual_state = exported.module()(x, state, pos)
          masked_out = conv(
              x, past_key_values=masked_cache, valid_mask=valid_mask
          )
        torch.testing.assert_close(
            actual_out, expected_out, rtol=1e-5, atol=1e-5
        )
        torch.testing.assert_close(
            actual_state, expected_state, rtol=1e-5, atol=1e-5
        )
        # Omitting valid_mask matches passing the mask of the real rows.
        torch.testing.assert_close(
            expected_out, masked_out, rtol=1e-5, atol=1e-5
        )
        torch.testing.assert_close(
            expected_state,
            masked_cache.layers[0].conv_states,
            rtol=1e-5,
            atol=1e-5,
        )


if __name__ == "__main__":

  googletest.main()
