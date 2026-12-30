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
"""Hermetic unit tests for `litert_torch.generative.export_hf.model_ext.lfm3`."""

from collections.abc import Mapping
import copy
import json
import pathlib
import types
from typing import Any
from unittest import mock

import litert_torch.generative.export_hf  # pylint: disable=unused-import
from litert_torch.generative.export_hf.model_ext import extension
from litert_torch.generative.export_hf.model_ext import patches as model_ext_patches
from litert_torch.generative.export_hf.model_ext import testing as ext_testing
from litert_torch.generative.export_hf.model_ext.lfm3 import extension as lfm3_extension
import torch
from torch import nn
import transformers

from absl.testing import absltest as googletest
from absl.testing import parameterized
from litert_lm_builder.runtime.proto import llm_metadata_pb2


Lfm3RMSNorm = lfm3_extension.Lfm3RMSNorm
Lfm3RotaryEmbedding = lfm3_extension.Lfm3RotaryEmbedding
Lfm3Attention = lfm3_extension.Lfm3Attention
Lfm3ShortConv = lfm3_extension.Lfm3ShortConv


class TinyLfm3Config(lfm3_extension.Lfm3Config):
  """Tiny `Lfm3Config` defaults for fast hermetic CPU unit tests."""

  def __init__(
      self,
      vocab_size: int = 64,
      hidden_size: int = 32,
      intermediate_size: int = 96,
      num_hidden_layers: int = 6,
      num_attention_heads: int = 4,
      num_key_value_heads: int = 2,
      head_dim: int = 8,
      conv_L_cache: int = 7,  # pylint: disable=invalid-name
      conv_bias: bool = False,
      sliding_window: int = 8,
      norm_eps: float = 1e-5,
      use_sandwich_norm: bool = True,
      max_position_embeddings: int = 256,
      layer_types: list[str] | None = None,
      rope_parameters: dict[str, dict[str, Any]] | None = None,
      pad_token_id: int = 61,
      bos_token_id: int = 62,
      eos_token_id: int | list[int] = 63,
      tie_word_embeddings: bool = True,
      **kwargs: Any,
  ):
    super().__init__(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        conv_L_cache=conv_L_cache,
        conv_bias=conv_bias,
        sliding_window=sliding_window,
        norm_eps=norm_eps,
        use_sandwich_norm=use_sandwich_norm,
        max_position_embeddings=max_position_embeddings,
        layer_types=layer_types
        or [
            'conv',
            'conv',
            'full_attention',
            'conv',
            'sliding_attention',
            'full_attention',
        ],
        rope_parameters=rope_parameters,
        pad_token_id=pad_token_id,
        bos_token_id=bos_token_id,
        eos_token_id=eos_token_id,
        tie_word_embeddings=tie_word_embeddings,
        **kwargs,
    )


def _make_tiny_model(
    seed: int = 17, conv_bias: bool = False
) -> lfm3_extension.Lfm3ForCausalLM:
  torch.manual_seed(seed)
  cfg = TinyLfm3Config(conv_bias=conv_bias)
  model = lfm3_extension.Lfm3ForCausalLM(cfg).eval()
  # Randomize RMSNorm weights away from all-ones so `q_norm`, `k_norm`, and
  # sandwich norms are genuinely exercised.
  with torch.no_grad():
    for module in model.modules():
      if isinstance(module, Lfm3RMSNorm):
        module.weight.copy_(0.8 + 0.4 * torch.rand_like(module.weight))
  return model


def _build_causal_mask_slice(
    positions: torch.Tensor, cache_length: int, dtype: torch.dtype
) -> torch.Tensor:
  kv_idx = torch.arange(cache_length, device=positions.device)[None, :]
  q_idx = positions[:, None]
  neg_inf = torch.finfo(dtype).min
  return torch.where(
      kv_idx <= q_idx,
      torch.zeros((1, 1, positions.shape[0], cache_length), dtype=dtype),
      torch.full(
          (1, 1, positions.shape[0], cache_length), neg_inf, dtype=dtype
      ),
  )


class Lfm3ExtensionTest(
    ext_testing.ModelExtensionTestMixin,
    parameterized.TestCase,
    googletest.TestCase,
):
  extension_cls = lfm3_extension.Lfm3Extension

  def get_sample_model_config(self) -> Any:
    return TinyLfm3Config()

  def get_sample_export_config(self):
    return ext_testing.exportable_module_config.ExportableModuleConfig(
        model='dummy',
        externalize_embedder=False,
        apply_gpu_composites=False,
        fuse_gate_up=True,
        use_swiglu_composite=True,
        fuse_qkv=True,
        use_rope_composite=True,
    )

  def get_sample_model(self) -> torch.nn.Module:
    return _make_tiny_model()

  def test_registered_for_lfm3_model_type(self):
    cfg = TinyLfm3Config()
    export_cfg = self.get_sample_export_config()
    resolved = extension.resolve_model_extension(cfg, export_cfg)
    self.assertIsNotNone(resolved)
    self.assertIn('lfm3', lfm3_extension.Lfm3Extension.model_types)

  def test_patch_numerical_parity_and_restoration_with_all_fusions(self):
    for conv_bias in (False, True):
      with self.subTest(conv_bias=conv_bias):
        model = _make_tiny_model(conv_bias=conv_bias)
        input_ids = torch.tensor([[2, 5, 11, 19, 23, 61, 61]], dtype=torch.long)
        padding_mask = torch.tensor([[1, 1, 1, 1, 1, 0, 0]], dtype=torch.long)
        self.assert_patch_numerical_parity(
            model=model,
            sample_kwargs={
                'input_ids': input_ids,
                'attention_mask': padding_mask,
            },
            export_config=self.get_sample_export_config(),
            atol=1e-4,
            rtol=1e-4,
        )

    # Also verify uncached `Lfm3LiteRTShortConv` with `use_short_conv_composite`
    # (`conv_L_cache = 7`) matches eager `Lfm3ShortConv` with channels-last
    # `[batch, L - 1, hidden_size]` state.
    cfg7 = TinyLfm3Config(conv_L_cache=7, conv_bias=True)
    ref_conv7 = Lfm3ShortConv(cfg7, layer_idx=0).eval()
    lrt_conv7 = lfm3_extension.Lfm3LiteRTShortConv(
        copy.deepcopy(ref_conv7), use_short_conv_composite=True
    ).eval()
    x7 = torch.randn(1, 9, cfg7.hidden_size)
    with torch.no_grad():
      torch.testing.assert_close(
          lrt_conv7(x7), ref_conv7(x7), atol=1e-4, rtol=1e-4
      )

  @parameterized.named_parameters(
      dict(testcase_name='without_conv_bias', conv_bias=False),
      dict(testcase_name='with_conv_bias', conv_bias=True),
  )
  def test_patch_numerical_parity_with_apply_gpu_composites(
      self, conv_bias: bool
  ):
    cfg_cls = ext_testing.exportable_module_config.ExportableModuleConfig
    export_cfg = cfg_cls(
        model='dummy',
        externalize_embedder=False,
        apply_gpu_composites=True,
    )
    self.assertTrue(export_cfg.fuse_gate_up)
    self.assertTrue(export_cfg.fuse_qkv)
    self.assertTrue(export_cfg.use_swiglu_composite)
    self.assertTrue(export_cfg.use_qkv_norm_rope_composite)
    self.assertTrue(export_cfg.use_short_conv_composite)
    self.assertTrue(export_cfg.use_sdpa_composite)
    model = _make_tiny_model(conv_bias=conv_bias)
    input_ids = torch.tensor([[2, 5, 11, 19, 23, 61, 61]], dtype=torch.long)
    padding_mask = torch.tensor([[1, 1, 1, 1, 1, 0, 0]], dtype=torch.long)
    self.assert_patch_numerical_parity(
        model=model,
        sample_kwargs={
            'input_ids': input_ids,
            'attention_mask': padding_mask,
        },
        export_config=export_cfg,
        atol=1e-4,
        rtol=1e-4,
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='default_gpu_composites',
          ring_size=None,
          fused_cache=False,
      ),
      dict(
          testcase_name='ring_buffer_and_fused_sdpa_cache',
          ring_size=32,
          fused_cache=True,
      ),
  )
  def test_tiny_prefill_decode_torch_export_apply_gpu_composites(
      self, ring_size: int | None, fused_cache: bool
  ):
    cfg_cls = ext_testing.exportable_module_config.ExportableModuleConfig
    model = _make_tiny_model()
    export_cfg = cfg_cls(
        model='dummy',
        prefill_lengths=[8],
        cache_length=32,
        cache_lengths=[32],
        externalize_embedder=False,
        apply_gpu_composites=True,
        sliding_window_ring_buffer_size=ring_size,
        use_fused_sdpa_cache_update=fused_cache,
    )
    programs = self.assert_tiny_prefill_decode_torch_export(
        model=model,
        model_config=model.config,
        export_config=export_cfg,
    )
    self.assertIn('prefill_8', programs)
    self.assertIn('decode', programs)
    decode_graph = str(programs['decode'].graph)
    self.assertIn('odml.qkv_norm_rope', decode_graph)
    self.assertIn('odml.short_conv_step', decode_graph)
    self.assertIn('odml.swiglu', decode_graph)

  def test_v2_weights_resolvable_with_apply_gpu_composites(self):
    cfg_cls = ext_testing.exportable_module_config.ExportableModuleConfig
    v2_cfg = cfg_cls(
        model='dummy',
        externalize_embedder=False,
        apply_gpu_composites=True,
    )
    resolved = self.assert_v2_weights_resolvable(
        model=_make_tiny_model(),
        export_config=v2_cfg,
    )
    self.assertTrue(any('gate_up_proj.weight' in name for name in resolved))
    self.assertTrue(any('qkv_proj.weight' in name for name in resolved))
    self.assertTrue(any('q_norm.weight' in name for name in resolved))

  def test_tiny_prefill_decode_torch_export(self):
    cfg_cls = ext_testing.exportable_module_config.ExportableModuleConfig
    for externalize_embedder in (False, True):
      with self.subTest(externalize_embedder=externalize_embedder):
        model = _make_tiny_model()
        export_cfg = cfg_cls(
            model='dummy',
            prefill_lengths=[8],
            cache_length=16,
            cache_lengths=[16],
            externalize_embedder=externalize_embedder,
            apply_gpu_composites=False,
            fuse_gate_up=True,
            use_swiglu_composite=True,
            fuse_qkv=True,
            use_rope_composite=True,
        )
        programs = self.assert_tiny_prefill_decode_torch_export(
            model=model,
            model_config=model.config,
            export_config=export_cfg,
        )
        self.assertIn('prefill_8', programs)
        self.assertIn('decode', programs)

  def test_v2_weights_resolvable_with_fusions(self):
    model = _make_tiny_model()
    export_cfg = self.get_sample_export_config()
    resolved = self.assert_v2_weights_resolvable(
        model=model,
        export_config=export_cfg,
    )
    self.assertTrue(any('gate_up_proj.weight' in name for name in resolved))
    self.assertTrue(any('qkv_proj.weight' in name for name in resolved))
    self.assertTrue(any('q_norm.weight' in name for name in resolved))

  def test_prefill_decode_chunked_runtime_parity_41_tokens(self):
    """Verifies 41-token parity across prefill, decode, and padded chunks."""
    seq_len = 41
    cache_len = 64
    chunk_size = 8
    prompt_tokens = torch.randint(1, 55, (1, seq_len), dtype=torch.long)

    ref_model = _make_tiny_model(seed=31)
    with torch.no_grad():
      ref_logits = ref_model(input_ids=prompt_tokens).logits

    cfg_cls = ext_testing.exportable_module_config.ExportableModuleConfig
    for externalize_embedder in (False, True):
      with self.subTest(externalize_embedder=externalize_embedder):
        model = copy.deepcopy(ref_model).eval()
        export_cfg = cfg_cls(
            model='dummy',
            prefill_lengths=[seq_len, chunk_size],
            cache_length=cache_len,
            cache_lengths=[cache_len],
            externalize_embedder=externalize_embedder,
            prefill_logits=True,
            apply_gpu_composites=False,
            fuse_gate_up=True,
            use_swiglu_composite=True,
            fuse_qkv=True,
            use_rope_composite=True,
            model_extension=self.get_extension(),
        )
        fake_source: Any = types.SimpleNamespace(
            model=model,
            model_config=model.config,
            text_model_config=model.config,
            tokenizer=None,
        )
        prefill_cls, decode_cls = ext_testing._resolve_prefill_decode_cls(  # pylint: disable=protected-access
            self.get_extension(), model.config, export_cfg
        )
        with (
            torch.no_grad(),
            model_ext_patches.patch_model(model, 'lfm3', export_cfg),
        ):
          model.config._attn_implementation = 'lrt_transposed_attention'  # pylint: disable=protected-access
          prefill_mod = prefill_cls(model, export_cfg, fake_source).eval()
          decode_mod = decode_cls(model, export_cfg, fake_source).eval()

          def make_zero_kv(p_mod: Any = prefill_mod, m: Any = model) -> Any:
            kv_inputs, _ = p_mod.get_sample_kv_cache(m.config)
            return torch.utils._pytree.tree_map(  # pylint: disable=protected-access
                torch.zeros_like, kv_inputs['kv_cache']
            )

          def step_inputs(
              tok_slice: torch.Tensor,
              ext_emb: bool = externalize_embedder,
              m: Any = model,
          ) -> dict[str, torch.Tensor]:
            if ext_emb:
              return {'embeddings': m.model.embed_tokens(tok_slice)}
            return {'tokens': tok_slice}

          # 1. Single-shot 41-token prefill (`prefill_logits=True` keeps the
          #    final position via `logits_to_keep=1`).
          kv_one = make_zero_kv()
          pos_all = torch.arange(seq_len, dtype=torch.int32)
          out_one = prefill_mod(
              input_pos=pos_all,
              mask=_build_causal_mask_slice(pos_all, cache_len, torch.float32),
              kv_cache=kv_one,
              **step_inputs(prompt_tokens),
          )
          torch.testing.assert_close(
              out_one['logits'], ref_logits[:, -1:, :], atol=1e-4, rtol=1e-4
          )

          # 2. Token-by-token 41-step decode.
          kv_dec = make_zero_kv()
          dec_logits = []
          for t in range(seq_len):
            pos_t = torch.tensor([t], dtype=torch.int32)
            out_t = decode_mod(
                input_pos=pos_t,
                mask=_build_causal_mask_slice(pos_t, cache_len, torch.float32),
                kv_cache=kv_dec,
                **step_inputs(prompt_tokens[:, t : t + 1]),
            )
            dec_logits.append(out_t['logits'])
            kv_dec = out_t['kv_cache']
          torch.testing.assert_close(
              torch.cat(dec_logits, dim=1), ref_logits, atol=1e-4, rtol=1e-4
          )

          # 3. Padded chunked prefill (4 full 8-token chunks + 3-of-8 tail chunk
          #    padded with 5 trailing 0 token IDs and 0 positions) followed by
          #    decode!
          kv_chunk = make_zero_kv()
          prefill_part = 35  # 4 full chunks (32) + 3 valid tokens in 5th chunk
          for start in range(0, prefill_part, chunk_size):
            valid_n = min(chunk_size, prefill_part - start)
            tok_buf = torch.zeros((1, chunk_size), dtype=torch.long)
            tok_buf[:, :valid_n] = prompt_tokens[:, start : start + valid_n]
            pos_buf = torch.zeros((chunk_size,), dtype=torch.int32)
            pos_buf[:valid_n] = torch.arange(
                start, start + valid_n, dtype=torch.int32
            )
            chunk_mask = _build_causal_mask_slice(
                pos_buf, cache_len, torch.float32
            )
            out_c = prefill_mod(
                input_pos=pos_buf,
                mask=chunk_mask,
                kv_cache=kv_chunk,
                **step_inputs(tok_buf),
            )
            if valid_n == chunk_size:
              torch.testing.assert_close(
                  out_c['logits'],
                  ref_logits[:, start + chunk_size - 1 : start + chunk_size, :],
                  atol=1e-4,
                  rtol=1e-4,
              )
            kv_chunk = out_c['kv_cache']

          post_pad_decode_logits = []
          for t in range(prefill_part, seq_len):
            pos_t = torch.tensor([t], dtype=torch.int32)
            out_t = decode_mod(
                input_pos=pos_t,
                mask=_build_causal_mask_slice(pos_t, cache_len, torch.float32),
                kv_cache=kv_chunk,
                **step_inputs(prompt_tokens[:, t : t + 1]),
            )
            post_pad_decode_logits.append(out_t['logits'])
            kv_chunk = out_t['kv_cache']
          torch.testing.assert_close(
              torch.cat(post_pad_decode_logits, dim=1),
              ref_logits[:, prefill_part:, :],
              atol=1e-4,
              rtol=1e-4,
          )

  @parameterized.named_parameters(
      dict(
          testcase_name='split_cache',
          conv_l_cache=7,
          export_kwargs=dict(apply_gpu_composites=False, split_cache=True),
          expected_substr='split_cache',
      ),
      dict(
          testcase_name='short_conv_below_min_taps',
          conv_l_cache=1,
          export_kwargs=dict(
              apply_gpu_composites=False, use_short_conv_composite=True
          ),
          expected_substr='conv_L_cache',
      ),
  )
  def test_unsupported_flags_rejected_cleanly(
      self,
      conv_l_cache: int,
      export_kwargs: Mapping[str, Any],
      expected_substr: str,
  ):
    ext = self.get_extension()
    cfg_cls = ext_testing.exportable_module_config.ExportableModuleConfig
    export_cfg = cfg_cls(model='dummy', **export_kwargs)
    with self.assertRaisesRegex(ValueError, expected_substr):
      ext.update_export_config(
          export_cfg, TinyLfm3Config(conv_L_cache=conv_l_cache)
      )

  def test_update_export_config_accepts_apply_gpu_composites(self):
    ext = self.get_extension()
    cfg_cls = ext_testing.exportable_module_config.ExportableModuleConfig
    gpu_cfg = cfg_cls(model='dummy', apply_gpu_composites=True)
    updated = ext.update_export_config(gpu_cfg, TinyLfm3Config(conv_L_cache=7))
    self.assertIs(updated, gpu_cfg)

  def test_3d_sdpa_decode_gating_and_past_key_value_forwarding(self):
    """Verifies 3D `gpu_sdpa` decode gating and `past_key_value` forwarding."""
    cfg = TinyLfm3Config(conv_L_cache=4)
    ref_attn = Lfm3Attention(cfg, layer_idx=2).eval()
    fused_attn = lfm3_extension.FusedLfm3Attention(
        copy.deepcopy(ref_attn), fuse_qkv=True, use_rope_composite=True
    ).eval()

    x = torch.randn(1, 1, cfg.hidden_size)
    pos = torch.tensor([[0]], dtype=torch.long)
    rotary = Lfm3RotaryEmbedding(cfg)
    cos, sin = rotary(x, pos, 'full_attention')

    class DummyPastKV:

      def update(
          self, k: torch.Tensor, v: torch.Tensor, layer_idx: int
      ) -> tuple[torch.Tensor, torch.Tensor]:
        del layer_idx
        return k, v

    dummy_pkv = DummyPastKV()
    seen_pkv: list[Any] = []

    def fake_3d_gpu_sdpa(
        module: nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor | None,
        scaling: float,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, None]:
      seen_pkv.append(kwargs.get('past_key_value'))
      out_4d, _ = lfm3_extension._eager_attention_forward(  # pylint: disable=protected-access
          module, query, key, value, attention_mask, scaling=scaling
      )
      return out_4d.reshape(1, 1, -1), None

    attn_funcs = transformers.modeling_utils.ALL_ATTENTION_FUNCTIONS
    with (
        torch.no_grad(),
        mock.patch.object(
            attn_funcs, 'get_interface', return_value=fake_3d_gpu_sdpa
        ),
    ):
      ref_out, _ = ref_attn(x, (cos, sin), None)
      got_out, _ = fused_attn(
          x,
          (cos, sin),
          None,
          position_ids=pos,
          past_key_values=dummy_pkv,
      )

    self.assertEqual(seen_pkv, [dummy_pkv])
    torch.testing.assert_close(got_out, ref_out, atol=1e-5, rtol=1e-5)

  def test_rmsnorm_mixed_bfloat16_dtype_parity(self):
    ref_norm = Lfm3RMSNorm(16, eps=1e-5).to(torch.bfloat16)
    with torch.no_grad():
      ref_norm.weight.copy_(torch.linspace(0.5, 1.5, 16, dtype=torch.bfloat16))
    lrt_norm = lfm3_extension.LiteRTLfm3RMSNorm(ref_norm)
    for dt in (torch.bfloat16, torch.float16, torch.float32):
      x = torch.randn(1, 4, 16, dtype=dt)
      with torch.no_grad():
        got = lrt_norm(x)
      self.assertEqual(got.dtype, dt)
      self.assertFalse(torch.isnan(got).any())

  def test_history_stable_template_and_eos_only_stop_tokens(self):
    ext = self.get_extension()
    cfg = TinyLfm3Config(eos_token_id=124900)
    raw_jinja = (
        '{{- bos_token -}}\n'
        '{%- set preserve_thinking = preserve_thinking | default(false) -%}\n'
        '{%- set enable_thinking = enable_thinking | default(true) -%}\n'
        '{%- if enable_thinking -%}<think>\n{%- endif -%}\n'
        '<tool_call><function=foo></function></tool_call>\n'
    )
    meta = llm_metadata_pb2.LlmMetadata()
    meta.jinja_prompt_template = raw_jinja
    s1 = meta.stop_tokens.add()
    s1.token_ids.ids.append(124900)
    s2 = meta.stop_tokens.add()
    s2.token_str = '<|im_end|>\n'
    s3 = meta.stop_tokens.add()
    s3.token_str = '.<|im_end|>\n'

    source = types.SimpleNamespace(model_config=cfg, text_model_config=cfg)
    updated = ext.build_llm_metadata(
        source, self.get_sample_export_config(), None, meta
    )
    self.assertIn(
        'preserve_thinking = preserve_thinking | default(true)',
        updated.jinja_prompt_template,
    )
    self.assertTrue(updated.supports_thinking)
    self.assertTrue(updated.supports_function_calling)
    self.assertEqual(updated.tool_call_config.fence_start, '<tool_call>')
    self.assertEqual(updated.tool_call_config.fence_end, '</tool_call>')
    self.assertLen(updated.stop_tokens, 1)
    self.assertEqual(list(updated.stop_tokens[0].token_ids.ids), [124900])

  def test_unwrap_tool_response_template_and_non_thinking_audio(self):
    ext = self.get_extension()
    cfg = TinyLfm3Config(eos_token_id=[124900, 125014])
    # Audio-style template strips `<think>` in history without `enable_thinking`
    # and passes `role="tool"` through `parse_content`.
    raw_jinja = (
        '{%- macro parse_content(content) -%}\n'
        '    {%- if content is string -%}\n'
        '        {{- content -}}\n'
        '    {%- elif content is mapping and content["type"] == "text" -%}\n'
        '        {{- content["text"] -}}\n'
        '    {%- elif content is iterable -%}\n'
        '        {%- set _ns = namespace(result="") -%}\n'
        '        {%- for item in content -%}\n'
        '            {%- if item is string -%}\n'
        '                {%- set _ns.result = _ns.result + item -%}\n'
        '            {%- elif item is mapping and item["type"] == "text"'
        ' -%}\n'
        '                {%- set _ns.result = _ns.result + item["text"] -%}\n'
        '            {%- else -%}\n'
        '                {%- set _ns.result = _ns.result + (item | tojson)'
        ' -%}\n'
        '            {%- endif -%}\n'
        '        {%- endfor -%}\n'
        '        {{- _ns.result -}}\n'
        '    {%- endif -%}\n'
        '{%- endmacro -%}\n'
        '{%- for message in messages -%}\n'
        '{{- parse_content(message["content"]) -}}\n'
        '{%- endfor -%}\n'
        '{# <think> history strip only #}\n'
        '<tool_call><function=foo></function></tool_call>\n'
    )
    meta = llm_metadata_pb2.LlmMetadata()
    meta.jinja_prompt_template = raw_jinja
    source = types.SimpleNamespace(model_config=cfg, text_model_config=cfg)
    updated = ext.build_llm_metadata(
        source, self.get_sample_export_config(), None, meta
    )
    self.assertFalse(updated.supports_thinking)
    self.assertTrue(updated.supports_function_calling)
    self.assertIn(
        'item["type"] == "tool_response"', updated.jinja_prompt_template
    )
    # Idempotency: running a second time must not duplicate branches.
    self.assertEqual(
        lfm3_extension.unwrap_tool_response_template(
            updated.jinja_prompt_template
        ),
        updated.jinja_prompt_template,
    )
    # Verify actual Jinja rendering unwraps LiteRT-LM tool_response objects.
    import jinja2  # pylint: disable=g-import-not-at-top

    rendered = jinja2.Environment().from_string(
        updated.jinja_prompt_template
    ).render(
        messages=[
            {
                'role': 'tool',
                'content': [
                    {
                        'type': 'tool_response',
                        'response': {'city': 'Seattle', 'temp_c': 11},
                    }
                ],
            }
        ]
    )
    self.assertNotIn('"type": "tool_response"', rendered)
    self.assertIn('"city": "Seattle"', rendered)
    self.assertIn('"temp_c": 11', rendered)

  def test_unwrap_tool_response_audio_render_tool_response(self):
    audio_jinja = (
        '{%- macro parse_content(content) -%}\n'
        '    {%- if content is string -%}\n'
        '        {{- content -}}\n'
        '    {%- elif content is mapping -%}\n'
        '        {{- content | tojson -}}\n'
        '    {%- endif -%}\n'
        '{%- endmacro -%}\n'
        '{%- macro render_tool_response(content) -%}\n'
        '    {%- for item in content -%}\n'
        '        {%- if item is string -%}\n'
        '            {{- item -}}\n'
        '        {%- else -%}\n'
        '            {{- item | tojson -}}\n'
        '        {%- endif -%}\n'
        '    {%- endfor -%}\n'
        '{%- endmacro -%}\n'
        '{{- render_tool_response(messages[0]["content"]) -}}\n'
    )
    patched = lfm3_extension.unwrap_tool_response_template(audio_jinja)
    import jinja2  # pylint: disable=g-import-not-at-top

    rendered = jinja2.Environment().from_string(patched).render(
        messages=[
            {
                'role': 'tool',
                'content': [{'type': 'tool_response', 'response': 'sunny 22C'}],
            }
        ]
    )
    self.assertEqual(rendered, 'sunny 22C')

  @parameterized.named_parameters(
      dict(
          testcase_name='cpu_gpu',
          target='cpu_gpu',
          expected_recipe='dynamic_wi4b32_afp32',
      ),
      dict(
          testcase_name='npu',
          target='npu:qualcomm',
          expected_recipe='dynamic_wi8_afp32',
      ),
  )
  def test_get_export_defaults(self, target: str, expected_recipe: str):
    ext = self.get_extension()
    defaults = ext.get_export_defaults(
        TinyLfm3Config().to_dict(), target=target
    )
    if defaults is None:
      self.fail('Expected non-None ExportDefaults for Lfm3Extension.')
    self.assertEqual(defaults.task, extension.ExportTask.TEXT_GENERATION)
    self.assertEqual(
        defaults.export_kwargs['quantization_recipe'], expected_recipe
    )
    self.assertNotIn('apply_gpu_composites', defaults.export_kwargs)
    self.assertTrue(defaults.export_kwargs['use_jinja_template'])
    self.assertFalse(defaults.export_kwargs['externalize_embedder'])
    self.assertFalse(defaults.export_kwargs['single_token_embedder'])

  def test_config_stays_clean_and_from_pretrained_overrides_generation_config(
      self,
  ):
    cfg = TinyLfm3Config()
    cfg_dict = cfg.to_dict()
    for gen_key in ('top_k', 'top_p', 'temperature'):
      self.assertNotIn(gen_key, cfg_dict)

    model = _make_tiny_model()
    self.assertTrue(model.generation_config.do_sample)
    self.assertEqual(model.generation_config.top_k, 50)
    self.assertAlmostEqual(model.generation_config.top_p, 1.0)
    self.assertAlmostEqual(model.generation_config.temperature, 0.1)

    ckpt_dir = pathlib.Path(self.create_tempdir().full_path)
    model.save_pretrained(str(ckpt_dir), safe_serialization=True)
    (ckpt_dir / 'generation_config.json').write_text(
        json.dumps({
            'do_sample': True,
            'top_k': 25,
            'top_p': 0.85,
            'temperature': 0.4,
        }),
        encoding='utf-8',
    )
    reloaded = lfm3_extension.Lfm3ForCausalLM.from_pretrained(str(ckpt_dir))
    self.assertEqual(reloaded.generation_config.top_k, 25)
    self.assertAlmostEqual(reloaded.generation_config.top_p, 0.85)
    self.assertAlmostEqual(reloaded.generation_config.temperature, 0.4)

  def test_patch_context_and_update_config_preserve_conv_layer_types(self):
    ext = self.get_extension()

    tf_any: Any = transformers

    class UnrestoredCustomLfm3Config(tf_any.PretrainedConfig):
      model_type = 'lfm3'

      def __init__(self):
        self.num_hidden_layers = 3
        self.conv_L_cache = 7  # pylint: disable=invalid-name
        self.layer_types = ['conv', 'sliding_attention', 'full_attention']
        super().__init__()

    with ext.patch_context():
      inside_cfg = UnrestoredCustomLfm3Config()
    self.assertEqual(
        inside_cfg.layer_types,
        ['conv', 'sliding_attention', 'full_attention'],
    )

    outside_cfg = UnrestoredCustomLfm3Config()
    outside_cfg.layer_types = [
        'linear_attention',
        'sliding_attention',
        'full_attention',
    ]
    ext.update_export_config(self.get_sample_export_config(), outside_cfg)
    self.assertEqual(
        outside_cfg.layer_types,
        ['conv', 'sliding_attention', 'full_attention'],
    )

  def test_load_model_without_trust_remote_code_ignores_remote_py_files(self):
    """Loads `Lfm3Config` + `Lfm3ForCausalLM` with `trust_remote_code=False`."""
    ext = self.get_extension()
    ref_model = _make_tiny_model(seed=43)
    ckpt = pathlib.Path(self.create_tempdir().full_path)

    # Save safetensors weights with `lm_head.weight` omitted (tied to
    # `model.embed_tokens.weight`), matching `LiquidAI/LFM3-1.7B`.
    tensors = {
        k: v.detach().clone()
        for k, v in ref_model.state_dict().items()
        if k != 'lm_head.weight'
    }
    ext_testing.safetensors.torch.save_file(
        tensors, str(ckpt / 'model.safetensors')
    )
    cfg_dict = ref_model.config.to_dict()
    cfg_dict['auto_map'] = {
        'AutoConfig': 'configuration_lfm3.Lfm3Config',
        'AutoModel': 'modeling_lfm3.Lfm3Model',
        'AutoModelForCausalLM': 'modeling_lfm3.Lfm3ForCausalLM',
    }
    (ckpt / 'config.json').write_text(
        json.dumps(cfg_dict, indent=2), encoding='utf-8'
    )
    (ckpt / 'generation_config.json').write_text(
        json.dumps({'eos_token_id': [63], 'bos_token_id': 62}),
        encoding='utf-8',
    )
    ext_testing._write_minimal_tokenizer(  # pylint: disable=protected-access
        str(ckpt), vocab_size=ref_model.config.vocab_size
    )
    (ckpt / 'chat_template.jinja').write_text(
        '{{- bos_token -}}{% for m in messages %}{{ m.content }}{% endfor %}',
        encoding='utf-8',
    )
    # Poison remote `.py` files prove `trust_remote_code=False` never imports
    # or executes external checkpoint code.
    for py_name in ('configuration_lfm3.py', 'modeling_lfm3.py'):
      (ckpt / py_name).write_text(
          'raise RuntimeError("remote code executed!")\n', encoding='utf-8'
      )

    other_dir = pathlib.Path(self.create_tempdir().full_path)
    (other_dir / 'config.json').write_text(
        json.dumps({'model_type': 'qwen3'}), encoding='utf-8'
    )
    self.assertIsNone(
        ext.load_config(str(other_dir), self.get_sample_export_config())
    )
    self.assertIsNone(
        ext.get_hf_model_cls(
            'speech', ref_model.config, self.get_sample_export_config()
        )
    )

    cfg_cls = ext_testing.exportable_module_config.ExportableModuleConfig
    load_model = ext_testing.export_pkg.export_lib.load_model
    tokens = torch.tensor([[2, 7, 13, 19]], dtype=torch.long)
    with torch.no_grad():
      expected_logits = ref_model(input_ids=tokens).logits

    for use_v2 in (True, False):
      with self.subTest(use_v2=use_v2):
        export_cfg = cfg_cls(
            model=str(ckpt),
            use_v2=use_v2,
            apply_gpu_composites=False,
            model_extension=ext,
        )
        artifacts = load_model(
            str(ckpt), export_cfg, trust_remote_code=False
        )
        self.assertIsInstance(artifacts.model_config, lfm3_extension.Lfm3Config)
        self.assertIsInstance(artifacts.model, lfm3_extension.Lfm3ForCausalLM)
        self.assertIn('conv', artifacts.model_config.layer_types)
        self.assertIs(
            artifacts.model.get_input_embeddings().weight,
            artifacts.model.get_output_embeddings().weight,
        )
        self.assertTrue(getattr(artifacts.tokenizer, 'chat_template', ''))
        if use_v2:
          self.assertIsNotNone(artifacts.weights_loader)
          assert artifacts.weights_loader is not None
          emb_w = artifacts.weights_loader('model.embed_tokens.weight')
          torch.testing.assert_close(
              emb_w, ref_model.model.embed_tokens.weight
          )
        else:
          with torch.no_grad():
            got_logits = artifacts.model.eval()(input_ids=tokens).logits
          torch.testing.assert_close(
              got_logits, expected_logits, atol=1e-5, rtol=1e-5
          )


if __name__ == '__main__':
  googletest.main()
