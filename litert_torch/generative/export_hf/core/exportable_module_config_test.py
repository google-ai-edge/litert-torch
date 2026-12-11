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
"""Tests for SDPA composite normalization, GPU optimizations, and extra_kwargs validation."""

import dataclasses
from unittest import mock
import warnings

from absl.testing import parameterized
from litert_torch.generative.export_hf.core import exportable_module_config
import torch

from absl.testing import absltest as googletest

ExportableModuleConfig = exportable_module_config.ExportableModuleConfig


def _config(**kwargs):
  return ExportableModuleConfig(model="dummy", **kwargs)


class SdpaCompositeTest(parameterized.TestCase):

  def test_defaults_to_false(self):
    config = _config(cache_length=4096)
    self.assertFalse(config.apply_gpu_composites)
    self.assertFalse(config.externalize_weights)
    self.assertFalse(config.externalize_moe_weights)
    for flag_name in exportable_module_config._GPU_OPTIMIZATION_FLAGS:
      self.assertFalse(getattr(config, flag_name), msg=flag_name)
    self.assertTrue(config.use_rope_composite)
    self.assertFalse(config.prefill_logits)
    self.assertEqual(config.cache_length, 4096)

  def test_rope_composite_defaults_by_split_cache(self):
    self.assertTrue(_config().use_rope_composite)
    self.assertFalse(_config(use_rope_composite=False).use_rope_composite)
    self.assertFalse(_config(split_cache=True).use_rope_composite)
    self.assertFalse(_config(aot_backend="qualcomm").use_rope_composite)
    self.assertTrue(
        _config(split_cache=True, use_rope_composite=True).use_rope_composite
    )

  def test_composite_implies_apply_gpu_composites(self):
    config = _config(use_sdpa_composite=True)
    self.assertTrue(config.use_sdpa_composite)
    self.assertTrue(config.apply_gpu_composites)
    self.assertFalse(config.use_qkv_norm_rope_composite)
    self.assertFalse(config.prefill_logits)

  def test_apply_gpu_composites_enables_all_gpu_optimizations(self):
    config = _config(apply_gpu_composites=True, cache_length=4096)
    self.assertTrue(config.apply_gpu_composites)
    for flag_name in exportable_module_config._GPU_OPTIMIZATION_FLAGS:
      self.assertTrue(getattr(config, flag_name), msg=flag_name)
    self.assertTrue(config.use_rope_composite)
    self.assertTrue(config.prefill_logits)
    self.assertGreater(config.cache_length, 4096)
    self.assertEqual(config.cache_lengths, [4096])

  def test_apply_gpu_composites_respects_explicit_overrides(self):
    config = _config(
        apply_gpu_composites=True,
        use_rope_composite=False,
        use_short_conv_composite=False,
        use_sdpa_composite=False,
        use_bool_mask=False,
    )
    self.assertFalse(config.use_rope_composite)
    self.assertFalse(config.use_short_conv_composite)
    self.assertFalse(config.use_sdpa_composite)
    self.assertFalse(config.use_bool_mask)
    self.assertTrue(config.use_qkv_norm_rope_composite)
    self.assertTrue(config.use_swiglu_composite)

  def test_sdpa_composite_for_vision_follows_apply_gpu_composites(self):
    self.assertFalse(_config().use_sdpa_composite_for_vision)
    self.assertTrue(
        _config(apply_gpu_composites=True).use_sdpa_composite_for_vision
    )
    self.assertFalse(
        _config(
            apply_gpu_composites=True, use_sdpa_composite_for_vision=False
        ).use_sdpa_composite_for_vision
    )
    # Enabling it alone does not turn on the other GPU optimizations.
    config = _config(use_sdpa_composite_for_vision=True)
    self.assertTrue(config.use_sdpa_composite_for_vision)
    self.assertFalse(config.apply_gpu_composites)
    self.assertFalse(config.use_sdpa_composite)

  def test_apply_gpu_composites_respects_fusion_and_dynamic_shape_flags(self):
    config = _config(
        apply_gpu_composites=True,
        fuse_qkv=False,
        fuse_gate_up=False,
        enable_dynamic_shape=True,
        cache_length=4096,
    )
    self.assertFalse(config.fuse_qkv)
    self.assertFalse(config.use_qkv_norm_rope_composite)
    self.assertFalse(config.fuse_gate_up)
    self.assertFalse(config.use_swiglu_composite)
    self.assertFalse(config.enable_gpu_dynamic_cache)
    self.assertEqual(config.cache_length, 4096)

  @parameterized.named_parameters(
      ("defaults", {}),
      ("no_fuse_qkv", {"fuse_qkv": False}),
      ("no_fuse_gate_up", {"fuse_gate_up": False}),
      ("dynamic_shape", {"enable_dynamic_shape": True}),
  )
  def test_apply_gpu_composites_resolution_is_order_independent(self, kwargs):
    flags = exportable_module_config._GPU_OPTIMIZATION_FLAGS
    expected = _config(apply_gpu_composites=True, **kwargs)
    with mock.patch.object(
        exportable_module_config,
        "_GPU_OPTIMIZATION_FLAGS",
        tuple(reversed(flags)),
    ):
      actual = _config(apply_gpu_composites=True, **kwargs)
    for flag_name in (*flags, "prefill_logits", "cache_length"):
      self.assertEqual(
          getattr(actual, flag_name), getattr(expected, flag_name), flag_name
      )

  def test_non_bool_raises(self):
    with self.assertRaisesRegex(TypeError, "use_sdpa_composite must be bool"):
      _config(use_sdpa_composite="invalid")  # pyrefly: ignore[bad-argument-type]


class LegacyFlagTest(parameterized.TestCase):

  def test_legacy_prefill_flag_maps_to_true(self):
    with warnings.catch_warnings(record=True) as caught_warnings:
      warnings.simplefilter("always", DeprecationWarning)
      config = _config(
          use_sdpa_composite=True,
          extra_kwargs={"use_sdpa_composite_for_prefill": True},
      )
    self.assertTrue(
        any(issubclass(w.category, DeprecationWarning) for w in caught_warnings)
    )
    self.assertTrue(config.use_sdpa_composite)
    self.assertTrue(config.apply_gpu_composites)

  def test_legacy_prefill_flag_alone_maps_to_true(self):
    """The previously-broken combination is normalized rather than preserved.

    Setting only the prefill flag used to trace prefill with the composite while
    the sample inputs were built without `param_tensor`.
    """
    with warnings.catch_warnings(record=True) as caught_warnings:
      warnings.simplefilter("always", DeprecationWarning)
      config = _config(
          extra_kwargs={"use_sdpa_composite_for_prefill": True},
      )
    self.assertTrue(
        any(issubclass(w.category, DeprecationWarning) for w in caught_warnings)
    )
    self.assertTrue(config.use_sdpa_composite)
    self.assertTrue(config.apply_gpu_composites)

  def test_legacy_flags_are_consumed(self):
    with warnings.catch_warnings():
      warnings.simplefilter("ignore")
      config = _config(
          extra_kwargs={"use_sdpa_composite_for_prefill": True},
      )
    self.assertNotIn("use_sdpa_composite_for_prefill", config.extra_kwargs)


class ExtraKwargsValidationTest(parameterized.TestCase):

  def test_unknown_key_raises(self):
    with self.assertRaisesRegex(ValueError, "Unrecognized export flag"):
      _config(extra_kwargs={"definitely_not_a_flag": True})

  def test_typo_suggests_close_match(self):
    with self.assertRaisesRegex(ValueError, "did you mean.*use_sdpa_composite"):
      _config(extra_kwargs={"use_sdpa_composit": True})

  def test_known_passthrough_key_is_allowed(self):
    config = _config(extra_kwargs={"targets": ["a"]})
    self.assertEqual(config.extra_kwargs["targets"], ["a"])

  def test_promoted_flags_are_mirrored_for_legacy_readers(self):
    config = _config(use_bool_mask=True, use_sdpa_composite=True)
    self.assertTrue(config.extra_kwargs["use_bool_mask"])
    self.assertTrue(config.extra_kwargs["apply_gpu_composites"])

  def test_text_to_image_config_defaults_and_max_seq_len(self):
    config = _config(
        task="text_to_image",
        t2i_output_image_size=256,
        extra_kwargs={"max_seq_len": 128},
    )
    self.assertEqual(
        config.task, exportable_module_config.ExportTask.TEXT_TO_IMAGE
    )
    self.assertEqual(config.t2i_output_image_size, 256)
    self.assertEqual(config.extra_kwargs["max_seq_len"], 128)

  def test_inline_model_extension_declares_extra_kwargs_keys(self):
    class _InlineExt:
      extra_kwargs_keys = ("custom_ext_knob",)

    config = _config(
        model_extension=_InlineExt(),
        extra_kwargs={"custom_ext_knob": 42},
    )
    self.assertEqual(config.extra_kwargs["custom_ext_knob"], 42)
    with self.assertRaisesRegex(ValueError, "Unrecognized export flag"):
      _config(
          model_extension=_InlineExt(),
          extra_kwargs={"undeclared_ext_knob": 42},
      )

  def test_registered_extra_kwargs_keys_are_accepted(
      self,
  ):
    saved = exportable_module_config.get_registered_extra_kwargs()
    try:
      exportable_module_config.register_extra_kwargs_keys((
          "standalone_arch_flag",
      ))
      config = _config(
          extra_kwargs={"standalone_arch_flag": "enabled"},
      )
      self.assertEqual(config.extra_kwargs["standalone_arch_flag"], "enabled")
    finally:
      exportable_module_config.reset_registered_extra_kwargs(saved)


class ModelDtypeTest(parameterized.TestCase):

  def test_default_is_float32(self):
    config = _config()
    self.assertEqual(config.get_torch_dtype(), torch.float32)
    self.assertEqual(config.get_cache_dtype(), torch.float32)

  @parameterized.parameters("bfloat16", "bf16", "BF16")
  def test_bfloat16(self, model_dtype):
    config = _config(model_dtype=model_dtype)
    self.assertEqual(config.get_torch_dtype(), torch.bfloat16)
    self.assertEqual(config.get_cache_dtype(), torch.bfloat16)

  @parameterized.parameters("float16", "fp16", "int8")
  def test_unsupported_raises(self, model_dtype):
    with self.assertRaisesRegex(ValueError, "Unsupported dtype"):
      _config(model_dtype=model_dtype)

  def test_fp16_flag_keeps_model_float32(self):
    config = _config(experimental_use_fp16=True)
    self.assertEqual(config.get_torch_dtype(), torch.float32)
    self.assertEqual(config.get_cache_dtype(), torch.float16)

  def test_fp16_flag_allows_explicit_float32(self):
    config = _config(model_dtype="float32", experimental_use_fp16=True)
    self.assertEqual(config.get_cache_dtype(), torch.float16)

  def test_fp16_flag_rejects_bfloat16(self):
    with self.assertRaisesRegex(ValueError, "requires `model_dtype` float32"):
      _config(model_dtype="bfloat16", experimental_use_fp16=True)


class PrefillLogitsTest(parameterized.TestCase):

  def test_defaults_to_false(self):
    self.assertFalse(_config().prefill_logits)
    self.assertFalse(_config(use_sdpa_composite=True).prefill_logits)

  @parameterized.parameters(
      "use_qkv_norm_rope_composite",
      "use_short_conv_composite",
  )
  def test_multi_output_composite_enables_prefill_logits(self, flag):
    self.assertTrue(_config(**{flag: True}).prefill_logits)

  def test_explicit_value_is_respected(self):
    config = _config(use_short_conv_composite=True, prefill_logits=False)
    self.assertFalse(config.prefill_logits)


class ConverterV2OptionsTest(parameterized.TestCase):

  @parameterized.parameters(
      dict(split_cache=False),
      dict(split_cache=True),
      dict(split_cache=True, experimental_use_fp16=True),
      dict(task="image_text_to_text"),
      dict(task="multimodal_lm"),
      dict(task="text_to_speech"),
  )
  def test_supported(self, **kwargs):
    config = _config(use_v2=True, delete_in_memory_params=True, **kwargs)
    self.assertTrue(config.use_v2)

  def test_delete_in_memory_params_requires_v2(self):
    with self.assertRaisesRegex(ValueError, "requires `use_v2=True`"):
      _config(delete_in_memory_params=True)

  @parameterized.parameters("image_text_to_text", "multimodal_lm")
  def test_split_cache_disables_single_token_embedder_for_multimodal(
      self, task
  ):
    config = _config(task=task, split_cache=True)
    self.assertFalse(config.single_token_embedder)
    self.assertTrue(config.externalize_embedder)
    self.assertTrue(config.externalize_rope)

  @parameterized.named_parameters(
      ("task", dict(task="text_to_image"), "task="),
      (
          "moe",
          dict(moe_exports_implementation="litert_moe_sequential"),
          "moe_exports_implementation",
      ),
      (
          "mixed_precision",
          dict(experimental_use_mixed_precision=True),
          "experimental_use_mixed_precision",
      ),
  )
  def test_unsupported_raises(self, kwargs, expected_option):
    with self.assertRaisesRegex(
        ValueError, f"`use_v2=True` does not support: .*{expected_option}"
    ):
      _config(use_v2=True, **kwargs)


class AttentionKvBlockSizeTest(parameterized.TestCase):

  def test_unset_by_default(self):
    self.assertIsNone(_config(split_cache=True).attention_kv_block_size)

  @parameterized.named_parameters(
      ("single_bucket", dict(cache_length=4096)),
      # Buckets not larger than the block size use plain attention.
      (
          "small_bucket_plain",
          dict(cache_length=8192, cache_lengths=[1024, 8192]),
      ),
      (
          "dividing_buckets",
          dict(cache_length=32768, cache_lengths=[8192, 32768]),
      ),
  )
  def test_valid(self, kwargs):
    config = _config(split_cache=True, attention_kv_block_size=1024, **kwargs)
    self.assertEqual(config.attention_kv_block_size, 1024)

  @parameterized.named_parameters(
      ("no_split_cache", dict(), "requires split_cache"),
      (
          "zero",
          dict(split_cache=True, attention_kv_block_size=0),
          "positive int",
      ),
      (
          "negative",
          dict(split_cache=True, attention_kv_block_size=-8),
          "positive int",
      ),
      (
          "not_int",
          dict(split_cache=True, attention_kv_block_size=512.0),
          "positive int",
      ),
      (
          "bool",
          dict(split_cache=True, attention_kv_block_size=True),
          "positive int",
      ),
      (
          "not_dividing",
          dict(split_cache=True, attention_kv_block_size=1000),
          "must divide",
      ),
      (
          "not_dividing_bucket",
          dict(
              split_cache=True,
              attention_kv_block_size=3072,
              cache_length=6144,
              cache_lengths=[4096, 6144],
          ),
          "must divide",
      ),
      (
          "not_smaller",
          dict(split_cache=True, attention_kv_block_size=4096),
          "smaller than the cache length",
      ),
      (
          "dynamic_shape",
          dict(split_cache=True, enable_dynamic_shape=True),
          "static cache length",
      ),
      (
          "gpu_dynamic_cache",
          dict(split_cache=True, enable_gpu_dynamic_cache=True),
          "static cache length",
      ),
  )
  def test_invalid_raises(self, kwargs, message):
    kwargs = dict(attention_kv_block_size=1024, cache_length=4096) | kwargs
    with self.assertRaisesRegex(ValueError, message):
      _config(**kwargs)

  @parameterized.parameters(16, 32, 64)
  def test_per_bucket_config_validates(self, cache_length):
    # export_lib builds one config per bucket with dataclasses.replace, which
    # reruns the validation; buckets no larger than the block size are fine.
    config = _config(
        split_cache=True,
        attention_kv_block_size=16,
        cache_length=64,
        cache_lengths=[16, 32, 64],
    )
    bucket = dataclasses.replace(config, cache_length=cache_length)
    self.assertEqual(bucket.cache_length, cache_length)
    self.assertEqual(bucket.attention_kv_block_size, 16)

  def test_unsupported_task_names_task(self):
    with self.assertRaisesRegex(ValueError, "text_to_speech"):
      _config(
          split_cache=True,
          attention_kv_block_size=1024,
          task=exportable_module_config.ExportTask.TEXT_TO_SPEECH,
      )

  def test_attention_query_block_size_valid(self):
    config = _config(split_cache=True, attention_query_block_size=26)
    self.assertEqual(config.attention_query_block_size, 26)

  @parameterized.named_parameters(
      (
          "requires_split_cache",
          dict(split_cache=False, attention_query_block_size=26),
          "requires split_cache",
      ),
      (
          "requires_static_shape",
          dict(
              split_cache=True,
              enable_dynamic_shape=True,
              attention_query_block_size=26,
          ),
          "requires static shapes",
      ),
      (
          "zero_rejected",
          dict(split_cache=True, attention_query_block_size=0),
          "positive int",
      ),
      (
          "negative_rejected",
          dict(split_cache=True, attention_query_block_size=-4),
          "positive int",
      ),
      (
          "bool_rejected",
          dict(split_cache=True, attention_query_block_size=True),
          "positive int",
      ),
  )
  def test_attention_query_block_size_invalid(self, kwargs, message):
    with self.assertRaisesRegex(ValueError, message):
      _config(**kwargs)


if __name__ == "__main__":
  googletest.main()
