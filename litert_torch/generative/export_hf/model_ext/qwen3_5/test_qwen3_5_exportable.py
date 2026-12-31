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
import dataclasses
import importlib.metadata
from typing import Any
from unittest import mock

orig_version = importlib.metadata.version


def patched_version(distribution_name: str) -> str:
  if distribution_name == "torchao":
    return "0.4.0"
  return orig_version(distribution_name)


importlib.metadata.version = patched_version

from absl.testing import absltest
from litert_torch.generative.export_hf.core import cache as cache_lib
from litert_torch.generative.export_hf.core import exportable_module_config
from litert_torch.generative.export_hf.core.split_cache import cache as split_cache_lib
from litert_torch.generative.export_hf.model_ext.qwen3_5 import exportable_module as qwen3_5_exportable
from litert_torch.generative.export_hf.model_ext.qwen3_5 import modeling_qwen3_5_static
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3_5Config, Qwen3_5TextConfig
from transformers import DynamicCache


class Qwen35ExportableTest(absltest.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    torch.manual_seed(42)
    cls.config = Qwen3_5TextConfig(
        vocab_size=1000,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=2048,
        layer_types=[
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
        ],
        linear_conv_kernel_dim=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=4,
        linear_num_value_heads=4,
        head_dim=64,
        pad_token_id=0,
        rope_parameters={"rope_type": "default"},
    )
    cls.hf_model = AutoModelForCausalLM.from_config(cls.config)
    cls.hf_model.eval()

  def test_mrope_numerical_equivalence(self):
    hf_rope = self.hf_model.model.rotary_emb
    static_rope = modeling_qwen3_5_static.Qwen3_5StaticRotaryEmbedding(
        config=self.config
    )

    x = torch.randn(1, 128, self.config.hidden_size)
    position_ids_3d = torch.arange(128).view(1, 1, -1).expand(3, 1, -1)

    # 1. Hugging Face implementation (expects 3D [3, batch_size, seq_len])
    cos_hf, sin_hf = hf_rope(x, position_ids_3d)

    # 2. Qwen3_5StaticRotaryEmbedding implementation
    # Verify equivalence across 3D, 2D, and 1D position representations
    cos_static_3d, sin_static_3d = static_rope(x, position_ids_3d)
    torch.testing.assert_close(cos_static_3d, cos_hf)
    torch.testing.assert_close(sin_static_3d, sin_hf)

    position_ids_2d = torch.arange(128).unsqueeze(0)
    cos_static_2d, sin_static_2d = static_rope(x, position_ids_2d)
    torch.testing.assert_close(cos_static_2d, cos_hf)
    torch.testing.assert_close(sin_static_2d, sin_hf)

    position_ids_1d = torch.arange(128)
    cos_static_1d, sin_static_1d = static_rope(x, position_ids_1d)
    torch.testing.assert_close(cos_static_1d, cos_hf)
    torch.testing.assert_close(sin_static_1d, sin_hf)

  def test_a_prefill_and_decode_exportable_equivalence(self):
    export_config = exportable_module_config.ExportableModuleConfig(
        model="qwen3_5_dummy",
        task=exportable_module_config.ExportTask.TEXT_GENERATION,
        batch_size=1,
        cache_length=512,
        prefill_lengths=[128],
    )
    prefill_mod = qwen3_5_exportable.LiteRTExportableModuleForQwen3_5Prefill(
        self.hf_model, export_config
    )
    decode_mod = qwen3_5_exportable.LiteRTExportableModuleForQwen3_5Generate(
        self.hf_model, export_config
    )
    self.assertEqual(
        prefill_mod.model.config._attn_implementation,
        "lrt_transposed_attention",
    )
    self.assertEqual(
        decode_mod.model.config._attn_implementation, "lrt_transposed_attention"
    )

    # 1. Prefill Chunk (128 tokens)
    sample_prefill_inputs = prefill_mod.get_sample_inputs(self.config)[
        "prefill_128"
    ][0]
    tokens = sample_prefill_inputs["tokens"]
    input_pos = torch.arange(128, dtype=torch.int64)
    kv_cache = sample_prefill_inputs["kv_cache"]
    mask = sample_prefill_inputs["mask"]

    with torch.no_grad():
      # HF reference prefill
      hf_cache = DynamicCache(config=self.hf_model.config)
      hf_out = self.hf_model(
          input_ids=tokens, past_key_values=hf_cache, use_cache=True
      )

      # Exportable prefill
      prefill_out = prefill_mod(
          tokens=tokens, input_pos=input_pos, kv_cache=kv_cache, mask=mask
      )
      export_cache = prefill_out["kv_cache"]

    # Verify cache states match exactly after prefill
    assert self.config.layer_types is not None
    for i in range(self.config.num_hidden_layers):
      layer_type = self.config.layer_types[i]
      if layer_type == "linear_attention":
        conv_L = self.config.linear_conv_kernel_dim - 1
        hf_conv = getattr(hf_cache.layers[i], "conv_states")
        hf_conv = hf_conv[0] if isinstance(hf_conv, dict) else hf_conv
        hf_rec = getattr(hf_cache.layers[i], "recurrent_states")
        hf_rec = hf_rec[0] if isinstance(hf_rec, dict) else hf_rec
        torch.testing.assert_close(
            export_cache.layers[i].conv_states,
            hf_conv[:, :, -conv_L:].transpose(1, 2),
            rtol=1e-3,
            atol=1e-3,
        )
        torch.testing.assert_close(export_cache.layers[i].recurrent_states, hf_rec, rtol=1e-3, atol=1e-3)
      else:
        torch.testing.assert_close(export_cache.layers[i].keys[:, :, :128], hf_cache.layers[i].keys, rtol=5e-3, atol=5e-3)  # pyrefly: ignore[missing-attribute]
        torch.testing.assert_close(export_cache.layers[i].values[:, :, :, :128], hf_cache.layers[i].values.transpose(2, 3), rtol=5e-3, atol=5e-3)  # pyrefly: ignore[missing-attribute]

    # 2. Decode Step (1 token)
    next_token = torch.randint(
        0, self.config.vocab_size, (1, 1), dtype=torch.int64
    )
    next_pos = torch.tensor([128], dtype=torch.int64)

    with torch.no_grad():
      hf_decode_out = self.hf_model(
          input_ids=next_token,
          position_ids=next_pos.view(1, 1, -1).expand(3, 1, -1),
          past_key_values=hf_cache,
          use_cache=True,
      )
      decode_mask = qwen3_5_exportable.create_qwen3_5_attention_mask(
          1, 512, next_pos
      )
      decode_out = decode_mod(
          tokens=next_token,
          input_pos=next_pos,
          kv_cache=export_cache,
          mask=decode_mask,
      )

    torch.testing.assert_close(
        decode_out["logits"], hf_decode_out.logits, rtol=5e-3, atol=5e-3
    )

  def test_b_e2e_exportable_generation(self):
    export_config = exportable_module_config.ExportableModuleConfig(
        model="qwen3_5_dummy",
        task=exportable_module_config.ExportTask.TEXT_GENERATION,
        batch_size=1,
        cache_length=512,
        prefill_lengths=[9],
    )
    prefill_mod = qwen3_5_exportable.LiteRTExportableModuleForQwen3_5Prefill(
        self.hf_model, export_config
    )
    decode_mod = qwen3_5_exportable.LiteRTExportableModuleForQwen3_5Generate(
        self.hf_model, export_config
    )
    self.assertEqual(
        prefill_mod.model.config._attn_implementation,
        "lrt_transposed_attention",
    )
    self.assertEqual(
        decode_mod.model.config._attn_implementation, "lrt_transposed_attention"
    )

    prompt = torch.randint(
        0, self.config.vocab_size, (1, 10), dtype=torch.int64
    )

    # HF generation
    with torch.no_grad():
      hf_generated = self.hf_model.generate(
          prompt, max_new_tokens=8, do_sample=False
      )

    # Exportable generation loop
    sample_prefill = prefill_mod.get_sample_inputs(self.config)["prefill_9"][0]
    sample_prefill["tokens"] = prompt[:, :-1]
    sample_prefill["input_pos"] = torch.arange(9, dtype=torch.int64)

    with torch.no_grad():
      prefill_out = prefill_mod(**sample_prefill)
      kv_cache = prefill_out["kv_cache"]

      curr_token = prompt[:, -1:]
      generated_tokens = [prompt]
      for step in range(8):
        pos = torch.tensor([9 + step], dtype=torch.int64)
        mask = qwen3_5_exportable.create_qwen3_5_attention_mask(1, 512, pos)
        decode_out = decode_mod(
            tokens=curr_token, input_pos=pos, kv_cache=kv_cache, mask=mask
        )
        kv_cache = decode_out["kv_cache"]
        next_token = decode_out["logits"][:, -1:, :].argmax(dim=-1)
        generated_tokens.append(next_token)
        curr_token = next_token

    # Verify all generated tokens match exactly
    export_generated = torch.cat(generated_tokens, dim=-1)
    self.assertTrue(
        torch.equal(export_generated[:, : hf_generated.shape[1]], hf_generated)
    )

  def test_c_static_model_logits_to_keep(self):
    static_model = (
        modeling_qwen3_5_static.Qwen3_5StaticForCausalLM.from_hf_model(
            self.hf_model
        ).eval()
    )
    seq_len = 16
    tokens = torch.randint(
        1, self.config.vocab_size, (1, seq_len), dtype=torch.int32
    )
    positions = torch.arange(seq_len, dtype=torch.int32).unsqueeze(0)
    keep_indices = torch.tensor([0, 5, seq_len - 1])

    with torch.no_grad():
      all_logits, _ = static_model(tokens, positions)
      last_logits, _ = static_model(tokens, positions, logits_to_keep=1)
      selected_logits, _ = static_model(
          tokens, positions, logits_to_keep=keep_indices
      )

    self.assertEqual(all_logits.shape, (1, seq_len, self.config.vocab_size))
    self.assertEqual(last_logits.shape, (1, 1, self.config.vocab_size))
    torch.testing.assert_close(last_logits, all_logits[:, -1:, :])
    torch.testing.assert_close(selected_logits, all_logits[:, keep_indices, :])

  def test_d_prefill_logits_for_last_position_only(self):
    export_config = exportable_module_config.ExportableModuleConfig(
        model="qwen3_5_dummy",
        task=exportable_module_config.ExportTask.TEXT_GENERATION,
        batch_size=1,
        cache_length=512,
        prefill_lengths=[128],
        prefill_logits=True,
    )
    prefill_mod = qwen3_5_exportable.LiteRTExportableModuleForQwen3_5Prefill(
        self.hf_model, export_config
    )
    sample_prefill_inputs = prefill_mod.get_sample_inputs(self.config)[
        "prefill_128"
    ][0]
    # Token 0 is the pad token, so keep every prompt token valid.
    tokens = torch.randint(
        1, self.config.vocab_size, (1, 128), dtype=torch.int32
    )
    input_pos = torch.arange(128, dtype=torch.int64)
    # The sample mask is built for placeholder positions; use a causal mask for
    # the real ones.
    mask = qwen3_5_exportable.create_qwen3_5_attention_mask(128, 512, input_pos)

    with torch.no_grad():
      hf_out = self.hf_model(input_ids=tokens.long(), use_cache=False)
      prefill_out = prefill_mod(
          tokens=tokens,
          input_pos=input_pos,
          kv_cache=sample_prefill_inputs["kv_cache"],
          mask=mask,
      )

    # Only the final position's logits are computed and returned.
    self.assertEqual(
        prefill_out["logits"].shape, (1, 1, self.config.vocab_size)
    )
    torch.testing.assert_close(
        prefill_out["logits"], hf_out.logits[:, -1:, :], rtol=5e-3, atol=5e-3
    )

  def test_e_external_embedder_prefill_logits(self):
    """Verifies `prefill_logits` in the external-embedder prefill export."""
    embeddings = torch.randn(1, 9, self.config.hidden_size, dtype=torch.float32)
    input_pos = torch.arange(9, dtype=torch.int64)
    mask = qwen3_5_exportable.create_qwen3_5_attention_mask(9, 64, input_pos)

    with torch.no_grad():
      hf_logits = self.hf_model(
          inputs_embeds=embeddings, use_cache=False
      ).logits

    config_no_logits = exportable_module_config.ExportableModuleConfig(
        model="qwen3_5_dummy",
        task=exportable_module_config.ExportTask.TEXT_GENERATION,
        batch_size=1,
        cache_length=64,
        prefill_lengths=[9],
        externalize_embedder=True,
        prefill_logits=False,
    )
    prefill_no_logits = qwen3_5_exportable.LiteRTExportableModuleForQwen3_5PrefillExternalEmbedder(
        self.hf_model, config_no_logits
    )
    sample_no_logits = prefill_no_logits.get_sample_inputs(self.config)[
        "prefill_9"
    ][0]
    sample_no_logits["embeddings"] = embeddings
    sample_no_logits["input_pos"] = input_pos
    sample_no_logits["mask"] = mask
    with torch.no_grad():
      out_no_logits = prefill_no_logits(**sample_no_logits)
    self.assertNotIn("logits", out_no_logits)

    config_with_logits = exportable_module_config.ExportableModuleConfig(
        model="qwen3_5_dummy",
        task=exportable_module_config.ExportTask.TEXT_GENERATION,
        batch_size=1,
        cache_length=64,
        prefill_lengths=[9],
        externalize_embedder=True,
        prefill_logits=True,
    )
    prefill_with_logits = qwen3_5_exportable.LiteRTExportableModuleForQwen3_5PrefillExternalEmbedder(
        self.hf_model, config_with_logits
    )
    sample_with_logits = prefill_with_logits.get_sample_inputs(self.config)[
        "prefill_9"
    ][0]
    sample_with_logits["embeddings"] = embeddings
    sample_with_logits["input_pos"] = input_pos
    sample_with_logits["mask"] = mask

    sample_full = prefill_with_logits.get_sample_inputs(self.config)[
        "prefill_9"
    ][0]
    full_inputs = (
        prefill_with_logits.adapt_inputs(
            None,
            embeddings,
            input_pos,
            sample_full["kv_cache"],
            mask,
        )
        | prefill_with_logits.attention_kwargs()
    )
    with torch.no_grad():
      out_with_logits = prefill_with_logits(**sample_with_logits)
      full_out = prefill_with_logits.model(**full_inputs)
    self.assertIn("logits", out_with_logits)
    self.assertEqual(
        tuple(full_out.logits.shape), (1, 9, self.config.vocab_size)
    )
    self.assertEqual(
        tuple(out_with_logits["logits"].shape), (1, 1, self.config.vocab_size)
    )
    self.assertEqual(out_with_logits["logits"].dtype, torch.float32)
    torch.testing.assert_close(
        out_with_logits["logits"], full_out.logits[:, -1:, :].to(torch.float32)
    )
    torch.testing.assert_close(
        out_with_logits["logits"],
        hf_logits[:, -1:, :].to(torch.float32),
        rtol=5e-3,
        atol=5e-3,
    )

  def test_f_model_output_cache_kwargs_dual_transformers_compat(self):
    """Verifies dual cache/past_key_values output compatibility."""

    @dataclasses.dataclass
    class _NewCausalLMOutput:
      logits: Any = None
      cache: Any = None

    @dataclasses.dataclass
    class _LegacyCausalLMOutput:
      logits: Any = None
      past_key_values: Any = None

    class _PlainOutput:

      def __init__(self, **kwargs: Any):
        self.kwargs = kwargs

    export_config = exportable_module_config.ExportableModuleConfig(
        model="qwen3_5_dummy",
        task=exportable_module_config.ExportTask.TEXT_GENERATION,
        batch_size=1,
        cache_length=32,
        prefill_lengths=[2],
    )
    prefill_mod = qwen3_5_exportable.LiteRTExportableModuleForQwen3_5Prefill(
        self.hf_model, export_config
    )
    sample = prefill_mod.get_sample_inputs(self.config)["prefill_2"][0]
    tokens = sample["tokens"]
    input_pos = torch.arange(2, dtype=torch.int64)
    mask = qwen3_5_exportable.create_qwen3_5_attention_mask(2, 32, input_pos)

    legacy_inputs = (
        prefill_mod.adapt_inputs(
            tokens, None, input_pos, sample["kv_cache"], mask
        )
        | prefill_mod.attention_kwargs()
    )
    with (
        torch.no_grad(),
        mock.patch.object(
            qwen3_5_exportable, "CausalLMOutputWithPast", _LegacyCausalLMOutput
        ),
    ):
      legacy_out = prefill_mod.model(**legacy_inputs)
    self.assertIsInstance(legacy_out, _LegacyCausalLMOutput)
    self.assertEqual(
        tuple(legacy_out.logits.shape), (1, 2, self.config.vocab_size)
    )
    self.assertIsNotNone(legacy_out.past_key_values)

    sample_new = prefill_mod.get_sample_inputs(self.config)["prefill_2"][0]
    new_inputs = (
        prefill_mod.adapt_inputs(
            tokens, None, input_pos, sample_new["kv_cache"], mask
        )
        | prefill_mod.attention_kwargs()
    )
    with (
        torch.no_grad(),
        mock.patch.object(
            qwen3_5_exportable, "CausalLMOutputWithPast", _NewCausalLMOutput
        ),
    ):
      new_out = prefill_mod.model(**new_inputs)
    self.assertIsInstance(new_out, _NewCausalLMOutput)
    self.assertEqual(
        tuple(new_out.logits.shape), (1, 2, self.config.vocab_size)
    )
    self.assertIsNotNone(new_out.cache)

    sample_plain = prefill_mod.get_sample_inputs(self.config)["prefill_2"][0]
    plain_inputs = (
        prefill_mod.adapt_inputs(
            tokens, None, input_pos, sample_plain["kv_cache"], mask
        )
        | prefill_mod.attention_kwargs()
    )
    with (
        torch.no_grad(),
        mock.patch.object(
            qwen3_5_exportable, "CausalLMOutputWithPast", _PlainOutput
        ),
    ):
      plain_out = prefill_mod.model(**plain_inputs)
    self.assertIsInstance(plain_out, _PlainOutput)
    self.assertNotIn("cache", plain_out.kwargs)
    self.assertIsNotNone(plain_out.kwargs["past_key_values"])

  def test_g_dynamic_shape_prefill_export(self):
    """Exports prefill with a dynamic number of tokens and no valid mask."""
    export_config = exportable_module_config.ExportableModuleConfig(
        model="qwen3_5_dummy",
        task=exportable_module_config.ExportTask.TEXT_GENERATION,
        batch_size=1,
        cache_length=64,
        prefill_lengths=[16],
        enable_dynamic_shape=True,
    )
    prefill_mod = qwen3_5_exportable.LiteRTExportableModuleForQwen3_5Prefill(
        self.hf_model, export_config
    )
    inputs, dynamic_shapes = prefill_mod.get_sample_inputs(self.config)[
        "prefill"
    ]
    self.assertIsInstance(inputs["mask"], torch.Tensor)
    self.assertIsInstance(dynamic_shapes["mask"], dict)

    static_model = prefill_mod.model.static_model
    with mock.patch.object(
        static_model, "forward", wraps=static_model.forward
    ) as forward:
      torch.export.export(
          prefill_mod, args=(), kwargs=inputs, dynamic_shapes=dynamic_shapes
      )

    # A prefill with a dynamic number of tokens has no padding, so the model
    # gets no valid mask.
    self.assertNotEmpty(forward.call_args_list)
    for call in forward.call_args_list:
      self.assertIsNone(call.kwargs.get("valid_mask"))


if __name__ == "__main__":
  absltest.main()
