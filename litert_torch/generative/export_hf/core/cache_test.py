# Copyright 2025 The LiteRT Torch Authors.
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
"""Tests for cache layers."""

from typing import List, Tuple

from litert_torch.generative.export_hf.core import cache as cache_lib
import torch

from absl.testing import absltest as googletest


def build_cache_data(
    batch_size: int,
    num_layers: int,
    context_len: int,
    head_dim: int,
    all_ones: bool = False,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
  cache_data = []
  for _ in range(num_layers):
    if all_ones:
      key_cache = torch.ones(
          1, batch_size, context_len, head_dim, dtype=torch.float32
      )
      value_cache = torch.ones(
          1, batch_size, head_dim, context_len, dtype=torch.float32
      )
    else:
      key_cache = torch.randn(
          1, batch_size, context_len, head_dim, dtype=torch.float32
      )
      value_cache = torch.randn(
          1, batch_size, head_dim, context_len, dtype=torch.float32
      )
    cache_data.append(
        cache_lib.LiteRTLMCacheLayer(
            key_cache, value_cache, layer_type="full_attention"
        )
    )
  return cache_data


def update_cache(slices, kv_cache):
  """Updates the cache with the given slices."""
  for i in range(len(slices)):
    kv_cache.update(slices[i][0], slices[i][1], i)
  return kv_cache


class CacheTest(googletest.TestCase):

  def assert_cache_equals(
      self,
      kv_cache: cache_lib.LiteRTLMCache,
      expected_kv_cache: cache_lib.LiteRTLMCache,
      num_layers,
  ):
    """Asserts that the cache is equal to the expected cache."""
    for i in range(num_layers):
      layer_cache = kv_cache.layers[i]
      expected_layer_cache = expected_kv_cache.layers[i]
      self.assertTrue(
          torch.allclose(layer_cache.keys, expected_layer_cache.keys)
      )
      self.assertTrue(
          torch.allclose(layer_cache.values, expected_layer_cache.values)
      )

  def assert_cache_slice_equals(
      self,
      slices: List[Tuple[torch.Tensor, torch.Tensor]],
      kv_cache: cache_lib.LiteRTLMCache,
      num_layers,
      time_step,
      input_seq,
  ):
    """Asserts that the cache slices are equal to the expected slices."""
    for i in range(num_layers):
      k_slice = kv_cache.layers[i].keys[
          :, :, time_step : time_step + input_seq, :
      ]
      v_slice = kv_cache.layers[i].values[
          :, :, :, time_step : time_step + input_seq
      ]
      expected_k_slice = slices[i][0]
      expected_v_slice = slices[i][1]
      self.assertTrue(torch.allclose(k_slice, expected_k_slice))
      self.assertTrue(torch.allclose(v_slice, expected_v_slice))

  def test_accessors(self):
    batch_head_size = 2
    num_layers = 5
    context_len = 1024
    head_dim = 64

    kv_cache = cache_lib.LiteRTLMCache(
        build_cache_data(batch_head_size, num_layers, context_len, head_dim)
    )

    # Cache entries shape.
    self.assertEqual(
        kv_cache.layers[0].keys.shape,
        (1, batch_head_size, context_len, head_dim),
    )
    self.assertEqual(
        kv_cache.layers[0].values.shape,
        (1, batch_head_size, head_dim, context_len),
    )
    self.assertLen(kv_cache.layers, num_layers)
    # Cache attributes
    self.assertTrue(kv_cache.is_compileable)
    self.assertTrue([not x for x in kv_cache.is_sliding])
    self.assertEqual(kv_cache.get_max_length(), context_len)
    self.assertEqual(kv_cache.max_cache_len, context_len)

  def test_update(self):
    batch_size = 2
    batch_head_size = 8
    kv_head_size = batch_head_size // batch_size
    num_layers = 5
    context_len = 1024
    head_dim = 64
    input_seq = 10
    time_step = 33

    kv_cache = cache_lib.LiteRTLMCache(
        build_cache_data(
            batch_head_size, num_layers, context_len, head_dim, all_ones=True
        )
    )
    cache_kwargs = {
        "cache_position": torch.tensor([time_step], dtype=torch.int32)
    }
    kv_cache.set_cache_runtime_args(cache_kwargs)
    k_slice = torch.zeros(batch_size, kv_head_size, input_seq, head_dim)
    v_slice = torch.zeros(batch_size, kv_head_size, input_seq, head_dim)
    slices = [(k_slice, v_slice)] * num_layers
    expected_k_slice = torch.zeros(
        1, batch_size * kv_head_size, input_seq, head_dim
    )
    expected_v_slice = torch.zeros(
        1, batch_size * kv_head_size, head_dim, input_seq
    )
    expected_slices = [(expected_k_slice, expected_v_slice)] * num_layers

    kv_cache = update_cache(slices, kv_cache)

    self.assert_cache_slice_equals(
        expected_slices, kv_cache, num_layers, time_step, input_seq
    )

  def test_flatten_round_trip(self):
    batch_head_size = 2
    num_layers = 5
    context_len = 1024
    head_dim = 64
    kv_cache = cache_lib.LiteRTLMCache(
        build_cache_data(batch_head_size, num_layers, context_len, head_dim)
    )

    flattened, context = cache_lib._flatten_kvc_t(kv_cache)
    unflattened = cache_lib._unflatten_kvc_t(flattened, context)

    self.assertLen(flattened, num_layers * 2)
    self.assertEqual(
        kv_cache.layers[0].keys.shape, unflattened.layers[0].keys.shape
    )
    self.assertEqual(
        kv_cache.layers[0].values.shape, unflattened.layers[0].values.shape
    )
    self.assert_cache_equals(kv_cache, unflattened, num_layers)

  def test_flatten_with_keys(self):
    batch_head_size = 2
    num_layers = 5
    context_len = 1024
    head_dim = 64
    kv_cache = cache_lib.LiteRTLMCache(
        build_cache_data(batch_head_size, num_layers, context_len, head_dim)
    )

    flattened_list, flattend_names = cache_lib._flatten_kvc_t_with_keys(
        kv_cache
    )
    self.assertLen(flattened_list, num_layers * 2)
    self.assertLen(flattend_names, num_layers * 2)

  def test_gemma4_cache(self):
    class MockGemma4Config:

      def __init__(self):
        self.num_hidden_layers = 4
        self.num_key_value_heads = 2
        self.num_global_key_value_heads = 4
        self.global_head_dim = 128
        self.head_dim = 64
        self.hidden_size = 256
        self.num_attention_heads = 8
        self.layer_types = [
            "sliding_attention",
            "full_attention",
            "sliding_attention",
            "full_attention",
        ]
        self.num_kv_shared_layers = 1

    model_config = MockGemma4Config()
    export_config = cache_lib.ExportableModuleConfig(
        model="dummy_model",
        cache_length=1024,
        batch_size=1,
        k_ts_idx=2,
        v_ts_idx=2,
    )

    # Create cache
    kv_cache = cache_lib.LiteRTLMCache.create_from_config(
        model_config, export_config
    )

    # Verify that only 3 layers are created (num_layers - num_shared_layers)
    self.assertLen(kv_cache.layers, 3)

    # Verify shapes of created layers
    # Layer 0: local_attention (uses default num_kv_heads=2, head_dim=64)
    self.assertEqual(kv_cache.layers[0].keys.shape, (1, 2, 1024, 64))
    self.assertEqual(kv_cache.layers[0].values.shape, (1, 2, 1024, 64))

    # Layer 1: full_attention (uses global_num_kv_heads=4, global_head_dim=128)
    self.assertEqual(kv_cache.layers[1].keys.shape, (1, 4, 1024, 128))
    self.assertEqual(kv_cache.layers[1].values.shape, (1, 4, 1024, 128))

    # Layer 2: local_attention (uses default num_kv_heads=2, head_dim=64)
    self.assertEqual(kv_cache.layers[2].keys.shape, (1, 2, 1024, 64))
    self.assertEqual(kv_cache.layers[2].values.shape, (1, 2, 1024, 64))

    # Test insert_dummy_cache_layers
    kv_cache.insert_dummy_cache_layers(model_config)
    self.assertLen(kv_cache.layers, 4)
    self.assertTrue(
        torch.allclose(kv_cache.layers[3].keys, kv_cache.layers[0].keys)
    )

    # Test remove_dummy_cache_layers
    kv_cache.remove_dummy_cache_layers(model_config)
    self.assertLen(kv_cache.layers, 3)

  def test_linear_attention_conv_cache(self):
    class MockQwenConfig:

      def __init__(self):
        self.num_hidden_layers = 2
        self.layer_types = ["full_attention", "linear_attention"]
        self.hidden_size = 64
        self.num_attention_heads = 4
        self.num_key_value_heads = 2
        self.head_dim = 16
        self.linear_conv_kernel_dim = 4
        self.linear_key_head_dim = 16
        self.linear_value_head_dim = 16
        self.linear_num_key_heads = 2
        self.linear_num_value_heads = 4

    class MockExportConfig:

      def __init__(self):
        self.batch_size = 1
        self.cache_length = 128
        self.k_ts_idx = 2
        self.v_ts_idx = 2
        self.experimental_use_fp16 = False

      def get_torch_dtype(self):
        return torch.float32

      def get_cache_dtype(self):
        if self.experimental_use_fp16:
          return torch.float16
        return self.get_torch_dtype()

    model_config = MockQwenConfig()
    export_config = MockExportConfig()

    kv_cache = cache_lib.LiteRTLMCache.create_from_config(
        model_config, export_config
    )
    self.assertLen(kv_cache.layers, 2)
    self.assertIsInstance(kv_cache.layers[0], cache_lib.LiteRTLMCacheLayer)
    self.assertIsInstance(kv_cache.layers[1], cache_lib.LiteRTLMConvCacheLayer)

    key_dim = (
        model_config.linear_key_head_dim * model_config.linear_num_key_heads
    )
    value_dim = (
        model_config.linear_value_head_dim * model_config.linear_num_value_heads
    )
    conv_dim = 2 * key_dim + value_dim
    state_len = model_config.linear_conv_kernel_dim - 1

    conv_layer = kv_cache.layers[1]
    self.assertIsNotNone(conv_layer.recurrent_states)
    self.assertEqual(conv_layer.conv_kernel_size, state_len)
    self.assertEqual(conv_layer.conv_states.shape, (1, state_len, conv_dim))
    self.assertEqual(
        conv_layer.recurrent_states.shape,
        (
            1,
            model_config.linear_num_value_heads,
            model_config.linear_key_head_dim,
            model_config.linear_value_head_dim,
        ),
    )
    self.assertEqual(conv_layer.conv_states.dtype, torch.float32)
    self.assertEqual(conv_layer.recurrent_states.dtype, torch.float32)

    # Test channels-last update_conv_state (padded prefill + decode)
    seq_len, num_valid = 6, 4
    prefill_x = torch.arange(seq_len * conv_dim, dtype=torch.float32).reshape(
        1, seq_len, conv_dim
    )
    valid_mask = torch.arange(seq_len).unsqueeze(0) < num_valid
    conv_layer.update_conv_state(prefill_x, valid_mask=valid_mask)
    # The state keeps the last `state_len` valid inputs.
    torch.testing.assert_close(
        conv_layer.conv_states,
        prefill_x[:, num_valid - state_len : num_valid, :],
    )

    decode_x = torch.full((1, 1, conv_dim), 7.0)
    conv_layer.update_conv_state(decode_x)
    torch.testing.assert_close(
        conv_layer.conv_states,
        torch.cat(
            [prefill_x[:, num_valid - state_len + 1 : num_valid, :], decode_x],
            dim=1,
        ),
    )

    # Test that .to(torch.float16) keeps recurrent_states as float32
    conv_layer.to(torch.float16)
    self.assertEqual(conv_layer.conv_states.dtype, torch.float16)
    self.assertEqual(conv_layer.recurrent_states.dtype, torch.float32)

    # Test update_recurrent_state
    new_r = torch.ones_like(conv_layer.recurrent_states)
    conv_layer.update_recurrent_state(new_r)
    self.assertTrue(torch.allclose(conv_layer.recurrent_states, new_r))

    # Test flatten / unflatten roundtrip
    flattened, context = cache_lib._flatten_kvc_t(kv_cache)
    self.assertLen(flattened, 4)  # k_0, v_0, c_1, r_1
    flat_names = context[0]
    self.assertEqual(flat_names, ["k_0", "v_0", "c_1", "r_1"])

    unflattened = cache_lib._unflatten_kvc_t(flattened, context)
    self.assertIsInstance(
        unflattened.layers[1], cache_lib.LiteRTLMConvCacheLayer
    )
    self.assertEqual(unflattened.layers[1].conv_kernel_size, state_len)
    self.assertTrue(
        torch.allclose(
            unflattened.layers[1].conv_states, conv_layer.conv_states
        )
    )
    self.assertTrue(
        torch.allclose(
            unflattened.layers[1].recurrent_states, conv_layer.recurrent_states
        )
    )

  def test_lfm2_conv_cache_is_channels_last(self):
    class MockLfm2Config:

      def __init__(self):
        self.num_hidden_layers = 2
        self.layer_types = ["conv", "full_attention"]
        self.hidden_size = 64
        self.num_attention_heads = 4
        self.num_key_value_heads = 2
        self.head_dim = 16
        self.conv_L_cache = 3

    export_config = cache_lib.ExportableModuleConfig(
        model="dummy_model",
        cache_length=128,
        batch_size=1,
        k_ts_idx=2,
        v_ts_idx=2,
    )
    model_config = MockLfm2Config()
    kv_cache = cache_lib.LiteRTLMCache.create_from_config(
        model_config, export_config
    )
    hidden_size = model_config.hidden_size
    state_len = model_config.conv_L_cache - 1

    conv_layer = kv_cache.layers[0]
    self.assertIsInstance(conv_layer, cache_lib.LiteRTLMConvCacheLayer)
    self.assertIsNone(conv_layer.recurrent_states)
    self.assertEqual(conv_layer.conv_kernel_size, state_len)
    self.assertEqual(conv_layer.conv_states.shape, (1, state_len, hidden_size))

    # Padded prefill keeps the last `state_len` valid inputs; decode appends
    # one.
    seq_len, num_valid = 5, 3
    prefill_x = torch.arange(
        seq_len * hidden_size, dtype=torch.float32
    ).reshape(1, seq_len, hidden_size)
    conv_layer.update_conv_state(
        prefill_x,
        valid_mask=torch.arange(seq_len).unsqueeze(0) < num_valid,
    )
    torch.testing.assert_close(
        conv_layer.conv_states,
        prefill_x[:, num_valid - state_len : num_valid, :],
    )
    decode_x = torch.full((1, 1, hidden_size), 7.0)
    conv_layer.update_conv_state(decode_x)
    torch.testing.assert_close(
        conv_layer.conv_states,
        torch.cat(
            [prefill_x[:, num_valid - state_len + 1 : num_valid, :], decode_x],
            dim=1,
        ),
    )

    # Channels-first inputs are rejected.
    with self.assertRaises(ValueError):
      conv_layer.update_conv_state(torch.zeros(1, hidden_size, 1))
    with self.assertRaises(ValueError):
      cache_lib.LiteRTLMConvCacheLayer(
          torch.zeros(1, hidden_size), layer_type="conv"
      )

  def test_mamba2_and_stateless_cache_layers(self):
    class MockGraniteMoeHybridConfig:

      def __init__(self):
        self.num_hidden_layers = 2
        self.layer_types = ["linear_attention", "full_attention"]
        self.hidden_size = 64
        self.num_attention_heads = 4
        self.num_key_value_heads = 2
        self.head_dim = 16
        self.mamba_n_heads = 8
        self.mamba_d_head = 16
        self.mamba_d_state = 32
        self.mamba_n_groups = 2
        self.mamba_d_conv = 4

    class MockNemotronHConfig:

      def __init__(self):
        self.num_hidden_layers = 4
        self.layer_types = [
            "linear_attention",
            "mlp",
            "full_attention",
            "moe",
        ]
        self.hidden_size = 64
        self.num_attention_heads = 4
        self.num_key_value_heads = 2
        self.head_dim = 16
        self.mamba_num_heads = 8
        self.mamba_head_dim = 16
        self.ssm_state_size = 32
        self.n_groups = 2
        self.conv_kernel = 4

    class MockExportConfig:

      def __init__(self):
        self.batch_size = 1
        self.cache_length = 128
        self.k_ts_idx = 2
        self.v_ts_idx = 3

      def get_cache_dtype(self):
        return torch.float32

    export_config = MockExportConfig()
    for model_config, expected_names in (
        (MockGraniteMoeHybridConfig(), ["c_0", "r_0", "k_1", "v_1"]),
        (MockNemotronHConfig(), ["c_0", "r_0", "k_2", "v_2"]),
    ):
      kv_cache = cache_lib.LiteRTLMCache.create_from_config(
          model_config, export_config
      )
      self.assertLen(kv_cache.layers, model_config.num_hidden_layers)
      conv_layer = kv_cache.layers[0]
      self.assertIsInstance(conv_layer, cache_lib.LiteRTLMConvCacheLayer)
      # Channels-last (B, kernel - 1, conv_dim), with
      # conv_dim = heads * head_dim + 2 * groups * state_size.
      self.assertEqual(
          conv_layer.conv_states.shape, (1, 3, 8 * 16 + 2 * 2 * 32)
      )
      self.assertEqual(conv_layer.recurrent_states.shape, (1, 8, 16, 32))
      self.assertEqual(conv_layer.recurrent_states.dtype, torch.float32)

      flattened, context = cache_lib._flatten_kvc_t(kv_cache)
      self.assertEqual(context[0], expected_names)
      self.assertLen(flattened, 4)
      unflattened = cache_lib._unflatten_kvc_t(flattened, context)
      self.assertEqual(
          [type(layer) for layer in unflattened.layers],
          [type(layer) for layer in kv_cache.layers],
      )

    stateless_layer = kv_cache.layers[1]
    self.assertIsInstance(
        stateless_layer, cache_lib.LiteRTLMStatelessCacheLayer
    )
    self.assertEqual(stateless_layer.layer_type, "mlp")
    self.assertEqual(unflattened.layers[3].layer_type, "moe")
    with self.assertRaises(ValueError):
      stateless_layer.update(torch.zeros(1), torch.zeros(1))
    self.assertEqual(kv_cache.max_cache_len, 128)

  def test_mamba2_state_shapes_need_mamba2_fields(self):
    class MockGatedDeltaNetConfig:

      def __init__(self):
        self.linear_key_head_dim = 16

    class MockGatedDeltaNetConfigWithMamba2Fields(MockGatedDeltaNetConfig):

      def __init__(self):
        super().__init__()
        self.mamba_num_heads = 8
        self.mamba_head_dim = 16
        self.ssm_state_size = 32
        self.n_groups = 2
        self.conv_kernel = 4

    class MockConfigWithoutStateFields:
      pass

    # Neither config has Mamba2 fields: the layer keeps the gated delta net
    # shapes, or fails on the missing fields.
    self.assertIsNone(
        cache_lib._mamba2_state_shapes(MockGatedDeltaNetConfig(), 1)
    )
    self.assertIsNone(
        cache_lib._mamba2_state_shapes(MockConfigWithoutStateFields(), 1)
    )
    # With the gated delta net fields, the layer keeps the gated delta net
    # shapes even when the config also has Mamba2 fields.
    self.assertIsNone(
        cache_lib._mamba2_state_shapes(
            MockGatedDeltaNetConfigWithMamba2Fields(), 1
        )
    )

  def test_stateless_layers_hold_no_keys_or_values(self):
    class MockNemotronHConfig:

      def __init__(self):
        self.num_hidden_layers = 3
        self.layer_types = ["linear_attention", "mlp", "moe"]
        self.mamba_num_heads = 8
        self.mamba_head_dim = 16
        self.ssm_state_size = 32
        self.n_groups = 2
        self.conv_kernel = 4

    export_config = cache_lib.ExportableModuleConfig(
        model="dummy_model", cache_length=128
    )
    kv_cache = cache_lib.LiteRTLMCache.create_from_config(
        MockNemotronHConfig(), export_config
    )
    for stateless_layer in kv_cache.layers[1:]:
      if not isinstance(stateless_layer, cache_lib.LiteRTLMStatelessCacheLayer):
        self.fail(f"The layer is a {type(stateless_layer).__name__}.")
      # The layer has no sequence, no mask positions and no length of its own.
      self.assertEqual(stateless_layer.get_seq_length(), 0)
      self.assertEqual(stateless_layer.get_mask_sizes(torch.arange(4)), (0, 0))
      self.assertEqual(stateless_layer.get_max_cache_shape(), 0)
      self.assertEqual(stateless_layer.get_max_length(), -1)
      with self.assertRaises(NotImplementedError):
        stateless_layer.lazy_initialization(torch.zeros(1, 2, 4, 16))
      self.assertIsNone(stateless_layer.keys)
      self.assertIsNone(stateless_layer.values)
      # The layer holds no tensor: moving it returns the layer itself.
      self.assertIs(stateless_layer.to(torch.float16), stateless_layer)
    # Only the layer types that keep no state get a stateless layer.
    with self.assertRaises(AssertionError):
      cache_lib.LiteRTLMStatelessCacheLayer("full_attention")
    # Made without a batch size, the layer holds one sequence.
    self.assertEqual(
        cache_lib.LiteRTLMStatelessCacheLayer("mlp").get_batch_size(), 1
    )

  def test_stateless_layers_keep_the_cache_compileable_and_initialized(self):
    class MockNemotronHConfig:

      def __init__(self):
        self.num_hidden_layers = 3
        self.layer_types = ["linear_attention", "mlp", "moe"]
        self.mamba_num_heads = 8
        self.mamba_head_dim = 16
        self.ssm_state_size = 32
        self.n_groups = 2
        self.conv_kernel = 4

    export_config = cache_lib.ExportableModuleConfig(
        model="dummy_model", cache_length=128
    )
    kv_cache = cache_lib.LiteRTLMCache.create_from_config(
        MockNemotronHConfig(), export_config
    )
    for stateless_layer in kv_cache.layers[1:]:
      self.assertIsInstance(
          stateless_layer, cache_lib.LiteRTLMStatelessCacheLayer
      )
      # Statically shaped, never a sliding window, and nothing to initialize
      # lazily, like the other LiteRT-LM cache layers.
      self.assertTrue(stateless_layer.is_compileable)
      self.assertFalse(stateless_layer.is_sliding)
      self.assertTrue(stateless_layer.is_initialized)
    self.assertTrue(kv_cache.is_compileable)
    self.assertEqual(kv_cache.is_sliding, [False, False, False])

  def test_flatten_without_attention_layers_reads_the_first_layer(self):
    class MockMamba2AndMlpConfig:

      def __init__(self):
        self.num_hidden_layers = 2
        self.layer_types = ["mlp", "linear_attention"]
        self.mamba_num_heads = 8
        self.mamba_head_dim = 16
        self.ssm_state_size = 32
        self.n_groups = 2
        self.conv_kernel = 4

    export_config = cache_lib.ExportableModuleConfig(
        model="dummy_model", cache_length=128, batch_size=2
    )
    kv_cache = cache_lib.LiteRTLMCache.create_from_config(
        MockMamba2AndMlpConfig(), export_config
    )
    flattened, context = cache_lib._flatten_kvc_t(kv_cache)
    # Without an attention layer, the batch size and the (unused) key and
    # value sequence axes come from layer 0, here the stateless layer.
    self.assertEqual(
        context,
        (["c_1", "r_1"], (2, 2, 2, 3, ["mlp", "linear_attention"])),
    )
    unflattened = cache_lib._unflatten_kvc_t(flattened, context)
    stateless_layer, conv_layer = unflattened.layers
    if not isinstance(stateless_layer, cache_lib.LiteRTLMStatelessCacheLayer):
      self.fail(f"Layer 0 is a {type(stateless_layer).__name__}.")
    if not isinstance(conv_layer, cache_lib.LiteRTLMConvCacheLayer):
      self.fail(f"Layer 1 is a {type(conv_layer).__name__}.")
    self.assertEqual(
        [stateless_layer.get_batch_size(), conv_layer.get_batch_size()], [2, 2]
    )

  def test_flatten_and_unflatten_reject_an_unknown_layer_type(self):
    layer = cache_lib.LiteRTLMStatelessCacheLayer("mlp")
    layer.layer_type = "unknown"
    with self.assertRaisesRegex(ValueError, "Unsupported layer type"):
      cache_lib._flatten_kvc_t(cache_lib.LiteRTLMCache([layer]))
    with self.assertRaisesRegex(ValueError, "Unsupported layer type"):
      cache_lib._unflatten_kvc_t([], ([], (1, 1, 2, 3, ["unknown"])))

  def test_hybrid_cache_layers(self):
    class MockFalconH1Config:

      def __init__(self):
        self.num_hidden_layers = 2
        self.layer_types = ["hybrid", "hybrid"]
        self.hidden_size = 64
        self.num_attention_heads = 4
        self.num_key_value_heads = 2
        self.head_dim = 8
        self.mamba_n_heads = 8
        self.mamba_d_head = 16
        self.mamba_d_state = 32
        self.mamba_n_groups = 1
        self.mamba_d_conv = 4

    class MockZamba2Config:

      def __init__(self):
        self.num_hidden_layers = 3
        self.layer_types = ["linear_attention", "hybrid", "linear_attention"]
        self.hidden_size = 64
        self.num_attention_heads = 4
        self.num_key_value_heads = 2
        self.head_dim = 8
        self.n_mamba_heads = 8
        self.mamba_headdim = 16
        self.mamba_d_state = 32
        self.mamba_ngroups = 1
        self.mamba_d_conv = 4

    class MockExportConfig:

      def __init__(self):
        self.batch_size = 1
        self.cache_length = 128
        self.k_ts_idx = 2
        self.v_ts_idx = 3

      def get_cache_dtype(self):
        return torch.float32

    export_config = MockExportConfig()
    for model_config, expected_names in (
        (
            MockFalconH1Config(),
            ["k_0", "v_0", "c_0", "r_0", "k_1", "v_1", "c_1", "r_1"],
        ),
        (
            MockZamba2Config(),
            ["c_0", "r_0", "k_1", "v_1", "c_1", "r_1", "c_2", "r_2"],
        ),
    ):
      kv_cache = cache_lib.LiteRTLMCache.create_from_config(
          model_config, export_config
      )
      for layer, layer_type in zip(kv_cache.layers, model_config.layer_types):
        self.assertEqual(layer.layer_type, layer_type)
        # Channels-last (B, kernel - 1, conv_dim), with
        # conv_dim = heads * head_dim + 2 * groups * state_size.
        self.assertEqual(layer.conv_states.shape, (1, 3, 8 * 16 + 2 * 32))
        self.assertEqual(layer.recurrent_states.shape, (1, 8, 16, 32))
        self.assertEqual(layer.recurrent_states.dtype, torch.float32)
      hybrid_layer = kv_cache.layers[1]
      self.assertIsInstance(hybrid_layer, cache_lib.LiteRTLMHybridCacheLayer)
      self.assertEqual(hybrid_layer.keys.shape, (1, 2, 128, 8))
      self.assertEqual(hybrid_layer.values.shape, (1, 2, 8, 128))
      self.assertEqual(kv_cache.max_cache_len, 128)

      flattened, context = cache_lib._flatten_kvc_t(kv_cache)
      self.assertEqual(context[0], expected_names)
      unflattened = cache_lib._unflatten_kvc_t(flattened, context)
      self.assertEqual(
          [type(layer) for layer in unflattened.layers],
          [type(layer) for layer in kv_cache.layers],
      )
      for name, tensor in zip(context[0], flattened):
        kind, index = name.split("_")
        attr = {
            "k": "keys",
            "v": "values",
            "c": "conv_states",
            "r": "recurrent_states",
        }[kind]
        self.assertIs(getattr(unflattened.layers[int(index)], attr), tensor)

    # The attention part writes the KV cache at the cache position.
    hybrid_layer.set_cache_runtime_args(
        {"cache_position": torch.tensor([5], dtype=torch.int32)}
    )
    key_states = torch.ones(1, 2, 1, 8)
    value_states = torch.full((1, 2, 1, 8), 2.0)
    keys, values = hybrid_layer.update(key_states, value_states)
    self.assertTrue(torch.equal(keys[:, :, 5, :], torch.ones(1, 2, 8)))
    self.assertTrue(torch.equal(values[:, :, :, 5], torch.full((1, 2, 8), 2.0)))
    self.assertEqual(float(keys.sum()), 16.0)

    # A dtype alone casts the KV cache and the conv state, not the recurrent
    # state, and `to()` returns the layer.
    self.assertIs(hybrid_layer.to(torch.float16), hybrid_layer)
    self.assertEqual(hybrid_layer.keys.dtype, torch.float16)
    self.assertEqual(hybrid_layer.values.dtype, torch.float16)
    self.assertEqual(hybrid_layer.conv_states.dtype, torch.float16)
    self.assertEqual(hybrid_layer.recurrent_states.dtype, torch.float32)

    # A move by device name, by position or by keyword, or by dtype alone moves
    # and casts the KV cache and the conv state; the recurrent state moves too
    # and is float32 after it, also when it was set with another dtype.
    moves = (
        (("meta",), {}, "meta", torch.float32),
        ((torch.device("meta"), torch.float16), {}, "meta", torch.float16),
        ((), {"device": "meta", "dtype": torch.float16}, "meta", torch.float16),
        ((torch.float16,), {}, "cpu", torch.float16),
    )
    for to_args, to_kwargs, device_type, dtype in moves:
      layer = cache_lib.LiteRTLMHybridCacheLayer(
          torch.zeros(1, 2, 128, 8),
          torch.zeros(1, 2, 8, 128),
          torch.zeros(1, 3, 8 * 16 + 2 * 32),
          torch.zeros(1, 8, 16, 32, dtype=torch.bfloat16),
      )
      self.assertIs(layer.to(*to_args, **to_kwargs), layer)
      keys, values = layer.keys, layer.values
      if keys is None or values is None:
        self.fail("The hybrid layer has no KV cache.")
      for state in (keys, values, layer.conv_states):
        self.assertEqual(state.device.type, device_type)
        self.assertEqual(state.dtype, dtype)
      self.assertEqual(layer.recurrent_states.device.type, device_type)
      self.assertEqual(layer.recurrent_states.dtype, torch.float32)

    # Only the "hybrid" layer type flattens as a hybrid layer: another type
    # that the cache does not support, e.g. "chunked_attention", is refused,
    # also with the four states of a hybrid layer.
    states = (
        torch.zeros(1, 2, 128, 8),
        torch.zeros(1, 2, 8, 128),
        torch.zeros(1, 3, 8 * 16 + 2 * 32),
        torch.zeros(1, 8, 16, 32),
    )
    other_layer = cache_lib.LiteRTLMHybridCacheLayer(*states)
    other_layer.layer_type = "chunked_attention"
    with self.assertRaisesRegex(ValueError, "Unsupported layer type"):
      cache_lib._flatten_kvc_t(cache_lib.LiteRTLMCache([other_layer]))
    with self.assertRaisesRegex(ValueError, "Unsupported layer type"):
      cache_lib._unflatten_kvc_t(
          list(states),
          (["k_0", "v_0", "c_0", "r_0"], (1, 1, 2, 3, ["chunked_attention"])),
      )

    # Built without the batch size and the sequence dims of its KV cache, a
    # hybrid layer takes those of a full attention layer.
    def layout(layer):
      return layer.get_batch_size(), layer.get_k_ts_idx(), layer.get_v_ts_idx()

    full_layer = cache_lib.LiteRTLMCacheLayer(
        states[0], states[1], layer_type="full_attention"
    )
    self.assertEqual(
        layout(cache_lib.LiteRTLMHybridCacheLayer(*states)), layout(full_layer)
    )

    class MockConfigWithoutMamba2Fields:

      def __init__(self):
        self.num_hidden_layers = 1
        self.layer_types = ["hybrid"]
        self.hidden_size = 64
        self.num_attention_heads = 4
        self.num_key_value_heads = 2
        self.head_dim = 8

    with self.assertRaisesRegex(ValueError, "needs the Mamba2 fields"):
      cache_lib.LiteRTLMCache.create_from_config(
          MockConfigWithoutMamba2Fields(), export_config
      )

  def test_per_layer_mixed_kv_quant_config(self):
    """Per-layer KV scales, mixed INT8/INT4 bit widths, and cache dtypes."""

    class MockMixedQuantConfig:

      def __init__(self):
        self.num_hidden_layers = 4
        self.num_key_value_heads = 2
        self.num_global_key_value_heads = 4
        self.global_head_dim = 64
        self.head_dim = 32
        self.hidden_size = 128
        self.num_attention_heads = 4
        self.layer_types = [
            "sliding_attention",
            "full_attention",
            "sliding_attention",
            "full_attention",
        ]

    model_config = MockMixedQuantConfig()
    export_config = cache_lib.ExportableModuleConfig(
        model="dummy_model",
        cache_length=64,
        batch_size=1,
        k_ts_idx=2,
        v_ts_idx=3,
    )

    # Mapping: layer 0 = INT8 local, layer 1 = INT4 global, layer 2 = INT8
    # local (2-tuple default 8-bit), layer 3 = unquantized float.
    quant_map = {
        0: (0.05, 0.06, 8, 8),
        1: (0.20, 0.25, 4, 4),
        2: (0.07, 0.08),
    }
    kv_cache = cache_lib.LiteRTLMCache.create_from_config(
        model_config, export_config, kv_cache_quant_config=quant_map
    )
    self.assertLen(kv_cache.layers, 4)

    self.assertEqual(kv_cache.layers[0].keys.dtype, torch.int8)
    self.assertEqual(kv_cache.layers[0].values.dtype, torch.int8)
    self.assertAlmostEqual(kv_cache.layers[0].kv_scale_k, 0.05)
    self.assertAlmostEqual(kv_cache.layers[0].kv_scale_v, 0.06)
    self.assertEqual(kv_cache.layers[0].kv_k_bits, 8)
    self.assertEqual(kv_cache.layers[0].kv_v_bits, 8)

    self.assertEqual(kv_cache.layers[1].keys.dtype, torch.int8)
    self.assertEqual(kv_cache.layers[1].values.dtype, torch.int8)
    self.assertAlmostEqual(kv_cache.layers[1].kv_scale_k, 0.20)
    self.assertAlmostEqual(kv_cache.layers[1].kv_scale_v, 0.25)
    self.assertEqual(kv_cache.layers[1].kv_k_bits, 4)
    self.assertEqual(kv_cache.layers[1].kv_v_bits, 4)

    self.assertEqual(kv_cache.layers[2].keys.dtype, torch.int8)
    self.assertAlmostEqual(kv_cache.layers[2].kv_scale_k, 0.07)
    self.assertEqual(kv_cache.layers[2].kv_k_bits, 8)

    self.assertEqual(kv_cache.layers[3].keys.dtype, torch.float32)
    self.assertIsNone(kv_cache.layers[3].kv_scale_k)
    self.assertIsNone(kv_cache.layers[3].kv_scale_v)

    # Pytree flatten/unflatten preserves per-layer scales and bit widths.
    flat, spec = torch.utils._pytree.tree_flatten(kv_cache)
    rebuilt = torch.utils._pytree.tree_unflatten(flat, spec)
    self.assertAlmostEqual(rebuilt.layers[0].kv_scale_k, 0.05)
    self.assertEqual(rebuilt.layers[0].kv_k_bits, 8)
    self.assertAlmostEqual(rebuilt.layers[1].kv_scale_v, 0.25)
    self.assertEqual(rebuilt.layers[1].kv_v_bits, 4)
    self.assertIsNone(rebuilt.layers[3].kv_scale_k)

    # Sequence form for individual kwargs + per-layer explicit cache dtype.
    kv_cache_seq = cache_lib.LiteRTLMCache.create_from_config(
        model_config,
        export_config,
        kv_scale_k=[0.05, 0.20, None, None],
        kv_scale_v=[0.06, 0.25, None, None],
        kv_k_bits=[8, 4, 8, 8],
        kv_v_bits=[8, 4, 8, 8],
        kv_cache_dtype=[torch.int8, torch.int8, torch.float16, torch.float32],
    )
    self.assertEqual(kv_cache_seq.layers[0].keys.dtype, torch.int8)
    self.assertEqual(kv_cache_seq.layers[1].kv_k_bits, 4)
    self.assertEqual(kv_cache_seq.layers[2].keys.dtype, torch.float16)
    self.assertEqual(kv_cache_seq.layers[3].keys.dtype, torch.float32)

    # `.to(torch.float16)` must preserve integer dtype on quantized layers
    # while still casting unquantized float layers.
    kv_cache.layers[0].to(torch.float16)
    kv_cache.layers[3].to(torch.float16)
    self.assertEqual(kv_cache.layers[0].keys.dtype, torch.int8)
    self.assertEqual(kv_cache.layers[0].values.dtype, torch.int8)
    self.assertEqual(kv_cache.layers[3].keys.dtype, torch.float16)
    self.assertEqual(kv_cache.layers[3].values.dtype, torch.float16)

    # Hybrid layers also resolve per-layer KV quantization while keeping
    # `conv_states` in the default float cache dtype.
    class MockHybridQuantConfig:

      def __init__(self):
        self.num_hidden_layers = 1
        self.layer_types = ["hybrid"]
        self.hidden_size = 64
        self.num_attention_heads = 4
        self.num_key_value_heads = 2
        self.head_dim = 8
        self.mamba_num_heads = 4
        self.mamba_head_dim = 8
        self.ssm_state_size = 16
        self.n_groups = 1
        self.conv_kernel = 4

    hybrid_cache = cache_lib.LiteRTLMCache.create_from_config(
        MockHybridQuantConfig(),
        export_config,
        kv_cache_quant_config={0: (0.05, 0.06, 8, 8)},
    )
    hybrid_layer = hybrid_cache.layers[0]
    self.assertEqual(hybrid_layer.keys.dtype, torch.int8)
    self.assertEqual(hybrid_layer.values.dtype, torch.int8)
    self.assertEqual(hybrid_layer.conv_states.dtype, torch.float32)
    self.assertAlmostEqual(hybrid_layer.kv_scale_k, 0.05)
    self.assertAlmostEqual(hybrid_layer.kv_scale_v, 0.06)


if __name__ == "__main__":
  googletest.main()
