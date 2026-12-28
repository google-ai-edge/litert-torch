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
"""Tests for the NemoChonk ModelExtension, on tiny synthetic checkpoints."""

import base64
import contextlib
import copy
import io
import json
import math
import os
import shutil
import struct
import tempfile
from typing import Any
from unittest import mock

from absl import logging
from absl.testing import absltest
from absl.testing import flagsaver
from absl.testing import parameterized
import flatbuffers
from flatbuffers import flexbuffers
import litert_torch
from litert_torch.generative.export_hf import export as export_pkg
from litert_torch.generative.export_hf.core import exportable_module_config
from litert_torch.generative.export_hf.core import weights_loader as weights_loader_lib
from litert_torch.generative.export_hf.model_ext.nemochonk import config as config_lib
from litert_torch.generative.export_hf.model_ext.nemochonk import export_nemochonk_main as export_main
from litert_torch.generative.export_hf.model_ext.nemochonk import extension as extension_lib
from litert_torch.generative.export_hf.model_ext.nemochonk import modeling_nemochonk as modeling
from litert_torch.generative.export_hf.model_ext.nemochonk import patch
from litert_torch.generative.export_hf.model_ext.nemochonk import tekken_tokenizer
from litert_torch.generative.export_hf.model_ext.nemochonk import verify_nemochonk_export as verify
import numpy as np
import regex
import torch
from torch.utils import _pytree as pytree
import transformers

from litert_lm_builder.runtime.proto import executor_metadata_pb2
from litert_lm_builder.runtime.proto import llm_metadata_pb2
from ai_edge_litert import interpreter as tfl_interpreter  # pylint: disable=g-direct-tensorflow-import
from tensorflow.lite.python import schema_py_generated as schema  # pylint: disable=g-direct-tensorflow-import

_OSS_BLOCKWISE_DEQUANT_SKIP_REASON = (
    "Requires Converter V2 quant.blockwise_dequantize lowering "
    "(standalone litert-converter or tf-nightly >= 2026-12-04)."
)

# ------------------------------------------------------------------------------
# Tiny synthetic fixture.
# ------------------------------------------------------------------------------

_TINY_PATTERN = "M-M*EME"
_TINY_VOCAB = 512
_NUM_SPECIAL = 40

# The Tekken pre-tokenization regex (letters, digit groups, punctuation and
# whitespace runs), which needs Unicode classes and lookahead.
_TEKKEN_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*"
    r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?"
    r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|"
    r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def tiny_params() -> dict[str, Any]:
  """A tiny `params.json` in the upstream layout, covering every block kind."""
  return {
      "dim": 128,
      "n_layers": len(_TINY_PATTERN),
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
      "vision_encoder": {"hidden_size": 32, "num_hidden_layers": 1},
      "mtp": {"n_layers": 1, "depth": 1},
      "hybrid_layer_pattern": _TINY_PATTERN,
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
  """A small Tekken tokenizer: sparse special ranks, byte tokens and merges."""
  specials = [
      {"rank": 0, "token_str": "<unk>", "is_control": True},
      {"rank": 1, "token_str": "<s>", "is_control": True},
      {"rank": 2, "token_str": "</s>", "is_control": True},
      {"rank": 3, "token_str": "[INST]", "is_control": True},
      {"rank": 4, "token_str": "[/INST]", "is_control": True},
      {"rank": 11, "token_str": "<pad>", "is_control": True},
      {"rank": 34, "token_str": "[THINK]", "is_control": False},
      {"rank": 35, "token_str": "[/THINK]", "is_control": False},
  ]
  multi_byte = [
      b"th",
      b"he",
      b"the",
      b" t",
      b" the",
      b"in",
      b"ing",
      b"ll",
      b"llo",
      b"He",
      b"Hello",
      b"12",
      b"123",
      b"\n\n",
      b"  ",
      "é".encode(),
      "東".encode()[:2],
      "東".encode(),
      "京".encode()[:2],
      "京".encode(),
      "東京".encode(),
      b"ab",
      b"bc",
      b"abc",
      b"wor",
      b"or",
      b"ld",
      b"world",
  ]
  # `wor` is listed before `or`, so it cannot be built: reorder to keep every
  # merge reconstructible from lower ranks.
  multi_byte.remove(b"wor")
  multi_byte.insert(multi_byte.index(b"ld"), b"wo")
  multi_byte.insert(multi_byte.index(b"world"), b"wor")
  tokens = [bytes([b]) for b in range(256)] + multi_byte
  filler = 0
  while len(tokens) < vocab_size - _NUM_SPECIAL:
    tokens.append(bytes([1, filler]))
    filler += 1
  assert len(set(tokens)) == len(tokens)
  return {
      "config": {
          "pattern": _TEKKEN_PATTERN,
          "num_vocab_tokens": vocab_size,
          "default_vocab_size": vocab_size,
          "default_num_special_tokens": _NUM_SPECIAL,
          "version": "v15",
      },
      "special_tokens": specials,
      "vocab": [
          {
              "rank": rank,
              "token_bytes": base64.b64encode(raw).decode("ascii"),
              "token_str": None,
          }
          for rank, raw in enumerate(tokens)
      ],
  }


def reference_tekken_encode(tekken: dict[str, Any], text: str) -> list[int]:
  """Rank-priority byte-pair encoding, written independently of the port."""
  num_special = tekken["config"]["default_num_special_tokens"]
  ranks = {
      base64.b64decode(entry["token_bytes"]): entry["rank"]
      for entry in tekken["vocab"]
  }
  ids = []
  for piece in regex.findall(tekken["config"]["pattern"], text):
    parts = [bytes([b]) for b in piece.encode("utf-8")]
    while len(parts) > 1:
      candidates = [
          (ranks[parts[i] + parts[i + 1]], i)
          for i in range(len(parts) - 1)
          if parts[i] + parts[i + 1] in ranks
      ]
      if not candidates:
        break
      _, i = min(candidates)
      parts[i : i + 2] = [parts[i] + parts[i + 1]]
    ids.extend(num_special + ranks[part] for part in parts)
  return ids


# ------------------------------------------------------------------------------
# Config and schedule.
# ------------------------------------------------------------------------------


def _reference_schedule(pattern: str) -> list[tuple[str, int, int | None]]:
  """Walks the pattern one character at a time."""
  blocks = []
  layer = 0
  while layer < len(pattern):
    mixer = pattern[layer]
    nxt = pattern[layer + 1] if layer + 1 < len(pattern) else ""
    if nxt == "-":
      blocks.append((mixer + nxt, layer, layer + 1))
      layer += 2
    elif nxt == "E":
      blocks.append((mixer + nxt, layer, layer))
      layer += 2
    else:
      blocks.append((mixer, layer, None))
      layer += 1
  return blocks


class ConfigTest(parameterized.TestCase):

  def test_schedule_matches_character_walk(self):
    pattern = "M-M-M*EMEMEM*EMEM-M-"
    schedule = config_lib.parse_block_schedule(pattern)
    self.assertEqual(
        [(b.code, b.mixer_layer, b.ffn_layer) for b in schedule],
        _reference_schedule(pattern),
    )
    self.assertEqual([b.index for b in schedule], list(range(len(schedule))))
    self.assertEqual(
        [b.block_index for b in schedule], [b.index for b in schedule]
    )
    # A dense block uses two layers, a MoE block keeps its tensors on the mixer
    # layer, and a mixer-only block uses one layer.
    self.assertEqual(
        [(b.code, b.mixer_layer, b.ffn_layer) for b in schedule[:5]],
        [
            ("M-", 0, 1),
            ("M-", 2, 3),
            ("M", 4, None),
            ("*E", 5, 5),
            ("ME", 7, 7),
        ],
    )
    self.assertEqual(
        (schedule[-1].code, schedule[-1].mixer_layer, schedule[-1].ffn_layer),
        ("M-", len(pattern) - 2, len(pattern) - 1),
    )
    counts = {
        code: sum(b.code == code for b in schedule)
        for code in ("M-", "M", "*E", "ME")
    }
    self.assertEqual(counts, {"M-": 4, "M": 2, "*E": 2, "ME": 3})
    self.assertEqual(sum(b.is_gdp for b in schedule), 9)
    self.assertEqual(sum(b.is_dsa for b in schedule), 2)
    self.assertEqual(sum(b.has_moe for b in schedule), 5)
    self.assertEqual(sum(b.has_dense_ffn for b in schedule), 4)

  @parameterized.parameters("", "E", "-M", "MM-E", "MEE", "MX", "M--")
  def test_invalid_pattern(self, pattern):
    with self.assertRaises(ValueError):
      config_lib.parse_block_schedule(pattern)

  def test_tiny_config_dimensions(self):
    cfg = config_lib.NemoChonkConfig.from_params(tiny_params())
    self.assertEqual(cfg.model_type, "nemochonk")
    self.assertEqual([b.code for b in cfg.blocks], ["M-", "M", "*E", "ME"])
    self.assertEqual(cfg.num_hidden_layers, 4)
    self.assertEqual(cfg.hidden_size, 128)
    self.assertEqual(cfg.num_attention_heads, 4)
    self.assertEqual(cfg.num_key_value_heads, 1)
    self.assertEqual(cfg.num_streams, 3)
    self.assertAlmostEqual(cfg.max_forget, 0.1)
    self.assertAlmostEqual(cfg.clamp_scale, 2.0)
    self.assertEqual(cfg.gdp_conv_channels, 2 * (16 + 3 * (16 + 8)))
    self.assertEqual(cfg.gdp_inner_dim, 16)
    self.assertEqual(cfg.gdp_decay_min, 0.0)
    self.assertAlmostEqual(cfg.dsa_weight_scale, (2 * 16) ** -0.5)
    self.assertEqual(cfg.moe_shared_hidden_dim, cfg.moe_hidden_dim)
    self.assertTrue(cfg.has_vision)
    self.assertTrue(cfg.has_mtp)
    # The upstream `quantization` section is kept, under a name that generic
    # export code does not interpret.
    self.assertEqual(cfg.mistral_quantization["qformat_weight"], "fp8_e4m3")
    self.assertFalse(hasattr(cfg, "quantization_config"))
    self.assertNotIn("quantization_config", cfg.to_dict())

  def test_config_round_trips_through_json(self):
    cfg = config_lib.NemoChonkConfig.from_params(
        tiny_params(), block_indices=[0, 2], shared_expert_hidden_dim=96
    )
    restored = config_lib.NemoChonkConfig.from_params(
        json.loads(cfg.to_json_string())
    )
    self.assertEqual(restored.block_indices, [0, 2])
    self.assertEqual(restored.moe_shared_hidden_dim, 96)
    self.assertEqual(restored.moe, cfg.moe)
    self.assertEqual(restored.mistral_quantization, cfg.mistral_quantization)

  def test_minimal_params_use_supported_defaults(self):
    params = tiny_params()
    for key in ("ragged_attention", "ssmax_scaling", "lerope", "ffn_type"):
      params.pop(key)
    params["dsa"].pop("sharing")
    params["gdp"].pop("output_gate")
    params["gdp"]["decay"] = {"lower_bound": 0.001}
    params["moe"]["router_bias_space"] = "SCORE"
    params["moe"].pop("use_load_balancing_bias")
    cfg = config_lib.NemoChonkConfig.from_params(params)
    self.assertAlmostEqual(cfg.gdp_decay_min, 0.001)

  def test_truncation(self):
    params = tiny_params()
    schedule = config_lib.parse_block_schedule(_TINY_PATTERN)
    first_two = config_lib.select_blocks(schedule, max_blocks=2)
    self.assertEqual([b.code for b in first_two], ["M-", "M"])
    picked = config_lib.select_blocks(schedule, block_indices=[1, 3])
    self.assertEqual(
        [
            (b.index, b.block_index, b.code, b.mixer_layer, b.ffn_layer)
            for b in picked
        ],
        [(0, 1, "M", 2, None), (1, 3, "ME", 5, 5)],
    )
    cfg = config_lib.NemoChonkConfig.from_params(params, block_indices=[2, 3])
    self.assertEqual(cfg.num_hidden_layers, 2)
    self.assertEqual([b.block_index for b in cfg.blocks], [2, 3])
    self.assertLen(cfg.full_schedule, 4)
    for bad in (
        {"max_blocks": 0},
        {"max_blocks": 5},
        {"block_indices": []},
        {"block_indices": [2, 1]},
        {"block_indices": [1, 1]},
        {"block_indices": [4]},
        {"block_indices": [-1]},
        {"max_blocks": 1, "block_indices": [0]},
    ):
      with self.assertRaises(ValueError, msg=str(bad)):
        config_lib.select_blocks(schedule, **bad)
    with self.assertRaises(ValueError):
      config_lib.NemoChonkConfig.from_params(params, block_indices=[7])
    self.assertEqual(config_lib.parse_block_indices("0, 2,3"), [0, 2, 3])
    self.assertIsNone(config_lib.parse_block_indices(None))
    self.assertEqual(config_lib.parse_block_indices((1, 2)), [1, 2])

  def test_dsa_sharing(self):
    cfg = config_lib.NemoChonkConfig.from_params(tiny_params())
    self.assertEqual(
        cfg.expected_dsa_sharing(),
        ["off", "off", "off", "full", "off", "off", "off"],
    )
    params = tiny_params()
    params["dsa"]["sharing"] = "off,off,off,off,full,off,off"
    with self.assertRaises(NotImplementedError):
      config_lib.NemoChonkConfig.from_params(params)
    params["dsa"]["sharing"] = "off,full"
    with self.assertRaises(ValueError):
      config_lib.NemoChonkConfig.from_params(params)

  @parameterized.parameters(
      (("n_layers",), 6, ValueError),
      (("dim",), 0, ValueError),
      (("vocab_size",), -1, ValueError),
      (("hidden_dim",), 0, ValueError),
      (("n_kv_heads",), 3, ValueError),
      (("moe", "expert_latent_dim"), 48, ValueError),
      (("moe", "expert_hidden_dim"), 100, ValueError),
      (("moe", "num_experts_per_tok"), 17, ValueError),
      (("dsa", "topk"), 0, ValueError),
      (("gdp", "qk_head_dim"), None, ValueError),
      (("expert_storage",), "fp8", ValueError),
      (("gdp", "n_v_heads"), 4, NotImplementedError),
      (("gdp", "output_gate"), "sigmoid", NotImplementedError),
      (("gdp", "decay"), {"activation": "exp"}, NotImplementedError),
      (("ffn_type",), "swiglu", NotImplementedError),
      (("nope",), "rope", NotImplementedError),
      (("tied_embeddings",), True, NotImplementedError),
      (
          ("residual", "wide_residual", "wide_embedding"),
          True,
          NotImplementedError,
      ),
      (("residual", "residual_discount"), 0.5, NotImplementedError),
      (("moe", "num_expert_groups"), 2, NotImplementedError),
      (("moe", "num_shared_experts"), 2, NotImplementedError),
      (("moe", "route_every_n"), 2, NotImplementedError),
      (("moe", "first_k_dense_replace"), 1, NotImplementedError),
      (("moe", "shortcut_moe_pos1"), False, NotImplementedError),
      (("moe", "expert_latent_rms_norm"), False, NotImplementedError),
      (("moe", "renorm_strategy"), "SOFTMAX", NotImplementedError),
      (("moe", "router_bias_space"), "logit", NotImplementedError),
      (("moe", "use_load_balancing_bias"), False, NotImplementedError),
      (("moe", "experts_fake_quant"), "nvfp4", NotImplementedError),
      (("dsa", "rope_head_dim"), 8, NotImplementedError),
      (("dsa", "ssmax_scaling"), True, NotImplementedError),
      (("ragged_attention",), True, NotImplementedError),
      (("softmax_tanh_gating",), True, NotImplementedError),
      (("llama_4_scaling",), {"beta": 1.0}, NotImplementedError),
      (("q_lora_rank",), 8, NotImplementedError),
      (("qk_rope_head_dim",), 8, NotImplementedError),
      (("qk_nope_head_dim",), 8, NotImplementedError),
      (("kv_lora_rank",), 8, NotImplementedError),
      (("v_head_dim",), 8, NotImplementedError),
      (("ssmax_scaling",), True, NotImplementedError),
      (("lerope",), True, NotImplementedError),
      (("yarn",), {"scale": 2}, NotImplementedError),
      (("kv_sharing",), "pairs", NotImplementedError),
  )
  def test_unsupported_variant(self, path, value, error):
    params = tiny_params()
    target = params
    for key in path[:-1]:
      target = target[key]
    target[path[-1]] = value
    with self.assertRaises(error):
      config_lib.NemoChonkConfig.from_params(params)

  def test_sections_are_only_required_for_their_blocks(self):
    params = tiny_params()
    params["hybrid_layer_pattern"] = "M-M"
    params["n_layers"] = 3
    for key in ("dsa", "moe"):
      params.pop(key)
    cfg = config_lib.NemoChonkConfig.from_params(params)
    self.assertEqual([b.code for b in cfg.blocks], ["M-", "M"])


# ------------------------------------------------------------------------------
# Tekken tokenizer conversion.
# ------------------------------------------------------------------------------


class TekkenTokenizerTest(parameterized.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.tekken = tiny_tekken()
    cls.hf = tekken_tokenizer.convert_tekken_dict_to_hf(cls.tekken)
    tokenizer_file = os.path.join(
        tempfile.mkdtemp(dir=absltest.get_default_test_tmpdir()),
        "tokenizer.json",
    )
    with open(tokenizer_file, "w", encoding="utf-8") as f:
      json.dump(cls.hf, f, ensure_ascii=False)
    cls.tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_file=tokenizer_file,
        **tekken_tokenizer.build_tokenizer_config(cls.tekken),
    )

  def _encode(self, text):
    return self.tokenizer.encode(text, add_special_tokens=False)

  def _decode(self, ids, skip_special_tokens=False):
    return self.tokenizer.decode(
        ids,
        skip_special_tokens=skip_special_tokens,
        clean_up_tokenization_spaces=False,
    )

  def test_id_layout(self):
    vocab = self.hf["model"]["vocab"]
    self.assertLen(vocab, _TINY_VOCAB)
    self.assertCountEqual(vocab.values(), range(_TINY_VOCAB))
    self.assertEqual(vocab["<s>"], 1)
    self.assertEqual(vocab["<pad>"], 11)
    self.assertEqual(vocab["[THINK]"], 34)
    self.assertEqual(vocab["<SPECIAL_5>"], 5)
    self.assertEqual(vocab["<SPECIAL_39>"], 39)
    byte_encoder = tekken_tokenizer.bytes_to_unicode()
    self.assertLen(set(byte_encoder.values()), 256)
    for entry in self.tekken["vocab"]:
      raw = base64.b64decode(entry["token_bytes"])
      text = "".join(byte_encoder[b] for b in raw)
      self.assertEqual(vocab[text], _NUM_SPECIAL + entry["rank"])
    added = {t["id"]: t for t in self.hf["added_tokens"]}
    self.assertCountEqual(added, range(_NUM_SPECIAL))
    self.assertEqual(
        [t["id"] for t in self.hf["added_tokens"]], list(range(_NUM_SPECIAL))
    )
    # Control tokens and placeholders are special. The thinking markers are
    # not, so they survive decoding with `skip_special_tokens`.
    for token_id, token in added.items():
      self.assertEqual(token["special"], token_id not in (34, 35), token)
    self.assertLen(self.hf["model"]["merges"], _TINY_VOCAB - _NUM_SPECIAL - 256)
    self.assertIsNone(self.hf["normalizer"])
    self.assertIsNone(self.hf["post_processor"])
    split, byte_level = self.hf["pre_tokenizer"]["pretokenizers"]
    self.assertEqual(split["pattern"], {"Regex": _TEKKEN_PATTERN})
    self.assertEqual(split["behavior"], "Isolated")
    self.assertFalse(byte_level["add_prefix_space"])
    self.assertFalse(byte_level["use_regex"])

  def test_merges_rebuild_every_token(self):
    byte_encoder = tekken_tokenizer.bytes_to_unicode()
    built = {byte_encoder[b] for b in range(256)}
    for (left, right), entry in zip(
        self.hf["model"]["merges"], self.tekken["vocab"][256:]
    ):
      self.assertIn(left, built)
      self.assertIn(right, built)
      raw = base64.b64decode(entry["token_bytes"])
      self.assertEqual(left + right, "".join(byte_encoder[b] for b in raw))
      built.add(left + right)

  @parameterized.parameters(
      "Hello world",
      "the thing in the world",
      " the  the\n\nabc abcabc",
      "1234567 12 123 1234",
      "caf\u00e9 \u6771\u4eac\u6771 \u4eac",
      "tabs\tand\r\nnewlines \n\n\n end  ",
      "emoji \U0001f30d ok?!",
      "",
  )
  def test_encode_matches_rank_priority_reference(self, text):
    ids = self._encode(text)
    self.assertEqual(ids, reference_tekken_encode(self.tekken, text))
    self.assertEqual(self._decode(ids), text)

  def test_merge_priority_is_exercised(self):
    # `abc` must come from `ab` + `c`: `ab` has a lower rank than `bc`.
    ranks = {
        base64.b64decode(e["token_bytes"]): e["rank"]
        for e in self.tekken["vocab"]
    }
    self.assertLess(ranks[b"ab"], ranks[b"bc"])
    self.assertEqual(
        self._encode("abc"),
        [_NUM_SPECIAL + ranks[b"abc"]],
    )
    self.assertEqual(
        self._encode("Hello"),
        [_NUM_SPECIAL + ranks[b"Hello"]],
    )
    self.assertEqual(
        self._encode("bcab"),
        [_NUM_SPECIAL + ranks[b"bc"], _NUM_SPECIAL + ranks[b"ab"]],
    )

  def test_special_tokens(self):
    ids = self._encode("<s>[INST]the[/INST][THINK]in[/THINK]</s>")
    self.assertEqual(ids[:2], [1, 3])
    self.assertEqual(ids[-1], 2)
    self.assertIn(34, ids)
    self.assertIn(35, ids)
    self.assertEqual(
        self._decode(ids, skip_special_tokens=True), "the[THINK]in[/THINK]"
    )
    self.assertEqual(self.tokenizer.bos_token_id, 1)
    self.assertEqual(self.tokenizer.eos_token_id, 2)
    self.assertEqual(self.tokenizer.pad_token_id, 11)
    self.assertEqual(
        tekken_tokenizer.special_token_ids(self.tekken),
        {
            "bos_token_id": 1,
            "eos_token_id": 2,
            "pad_token_id": 11,
            "unk_token_id": 0,
        },
    )
    self.assertEqual(
        tekken_tokenizer.build_tokenizer_config(self.tekken),
        {
            "tokenizer_class": "PreTrainedTokenizerFast",
            "clean_up_tokenization_spaces": False,
            "bos_token": "<s>",
            "eos_token": "</s>",
            "pad_token": "<pad>",
            "unk_token": "<unk>",
        },
    )

  def test_roles_follow_the_tokenizer(self):
    tekken = copy.deepcopy(self.tekken)
    tekken["special_tokens"] = [
        t for t in tekken["special_tokens"] if t["token_str"] != "<pad>"
    ]
    self.assertNotIn("pad_token_id", tekken_tokenizer.special_token_ids(tekken))
    self.assertNotIn(
        "pad_token", tekken_tokenizer.build_tokenizer_config(tekken)
    )

  def test_file_conversion(self):
    out_dir = self.create_tempdir().full_path
    src = os.path.join(out_dir, "tekken.json")
    dst = os.path.join(out_dir, "hf", "tokenizer.json")
    with open(src, "w") as f:
      json.dump(self.tekken, f)
    converted = tekken_tokenizer.convert_tekken_file_to_hf(src, dst)
    self.assertEqual(converted, self.hf)
    with open(dst, encoding="utf-8") as f:
      self.assertEqual(json.load(f), json.loads(json.dumps(self.hf)))

  def test_malformed_tekken(self):
    convert = tekken_tokenizer.convert_tekken_dict_to_hf
    with self.assertRaisesRegex(ValueError, "config"):
      convert({"special_tokens": [], "vocab": []})
    broken = copy.deepcopy(self.tekken)
    broken["config"]["pattern"] = ""
    with self.assertRaisesRegex(ValueError, "pattern"):
      convert(broken)
    broken = copy.deepcopy(self.tekken)
    broken["special_tokens"].append(
        {"rank": 1, "token_str": "<dup>", "is_control": True}
    )
    with self.assertRaisesRegex(ValueError, "Duplicate"):
      convert(broken)
    broken = copy.deepcopy(self.tekken)
    broken["vocab"][300]["rank"] = 299
    with self.assertRaisesRegex(ValueError, "contiguous"):
      convert(broken)
    broken = copy.deepcopy(self.tekken)
    broken["vocab"][256]["token_bytes"] = base64.b64encode(b"xyz").decode()
    with self.assertRaisesRegex(ValueError, "reconstruct"):
      convert(broken)
    broken = copy.deepcopy(self.tekken)
    broken["vocab"] = broken["vocab"][:100]
    broken["config"]["default_vocab_size"] = 0
    with self.assertRaisesRegex(ValueError, "256"):
      convert(broken)


# ------------------------------------------------------------------------------
# Tiny synthetic checkpoint in the upstream layout.
# ------------------------------------------------------------------------------

_SHARED_HIDDEN = 96

# Bound on the CPU logit error of a graph with streamed dense quantization
# against the eager model on the same dequantized weights, relative to the
# logit magnitude. The difference is the int8 dynamic-range quantization of the
# activations feeding each quantized layer.
_DENSE_QUANT_TOLERANCE = 0.05


def _to_bf16_values(array: np.ndarray) -> np.ndarray:
  """Truncates float32 values to the ones BF16 can hold."""
  bits = np.ascontiguousarray(array, dtype=np.float32).view(np.uint32)
  return ((bits >> np.uint32(16)) << np.uint32(16)).view(np.float32)


def tiny_checkpoint_tensors(
    params: dict[str, Any], seed: int = 0
) -> dict[str, np.ndarray]:
  """Random checkpoint tensors: float (BF16-exact) dense, uint8 MXFP4 experts."""
  rng = np.random.default_rng(seed)
  dim = params["dim"]
  streams = params["residual"]["wide_residual"]["num_residuals"]
  gdp = params["gdp"]
  heads, kd, vd = gdp["n_qk_heads"], gdp["qk_head_dim"], gdp["v_head_dim"]
  steps, kernel = gdp["num_householder"], gdp["conv_kernel_size"]
  hq, hkv, dh = params["n_heads"], params["n_kv_heads"], params["head_dim"]
  dsa = params.get("dsa", {})
  moe = params.get("moe", {})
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
  for code, mixer_layer, ffn_layer in _reference_schedule(
      params["hybrid_layer_pattern"]
  ):
    mp = f"layers.{mixer_layer}"
    ap = f"{mp}.attention"
    connection(f"{mp}.attention_connection")
    dense(f"{mp}.attention_norm.weight", (dim,), 0.1, 1.0)
    if code[0] == "M":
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
    if ffn_layer is None:
      continue
    fp = f"layers.{ffn_layer}"
    connection(f"{fp}.ffn_connection")
    dense(f"{fp}.ffn_norm.weight", (dim,), 0.1, 1.0)
    if "-" in code:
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
      # A block with the reserved exponent: it must decode to zeros.
      out[f"{fp}.experts.0.w1.weight_scale"][0, 0] = 255
      dense(f"{fp}.routed_expert_norm.weight", (latent,), 0.1, 1.0)
      dense(f"{fp}.routed_expert_up_proj.weight", (dim, latent))
      dense(f"{fp}.shared_experts.w1.weight", (_SHARED_HIDDEN, dim))
      dense(f"{fp}.shared_experts.w2.weight", (dim, _SHARED_HIDDEN))
  # Towers the text export ignores.
  dense("vision_encoder.patch_conv.weight", (4, 3))
  dense("mtp.layers.0.attention_norm.weight", (dim,))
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


def write_checkpoint(
    directory: str, params: dict[str, Any], tensors: dict[str, np.ndarray]
) -> None:
  """Writes an upstream-style checkpoint directory with two weight shards."""
  os.makedirs(directory, exist_ok=True)
  with open(os.path.join(directory, "params.json"), "w") as f:
    json.dump(params, f)
  with open(os.path.join(directory, "tekken.json"), "w") as f:
    json.dump(tiny_tekken(params["vocab_size"]), f)
  names = list(tensors)
  half = len(names) // 2
  for shard, part in enumerate((names[:half], names[half:])):
    write_safetensors(
        os.path.join(
            directory, f"consolidated-{shard + 1:05d}-of-00002.safetensors"
        ),
        {name: tensors[name] for name in part},
    )


def new_tmpdir() -> str:
  return tempfile.mkdtemp(dir=absltest.get_default_test_tmpdir())


# ------------------------------------------------------------------------------
# Independent NumPy reference: one token at a time, on the raw checkpoint in
# its native (head-major, unfused) layout, in float64.
# ------------------------------------------------------------------------------


def _sigmoid(x):
  return 1.0 / (1.0 + np.exp(-x))


def _np_silu(x):
  return x * _sigmoid(x)


def _np_layer_norm(x, weight, bias, eps):
  centered = x - x.mean()
  return centered / np.sqrt((centered**2).mean() + eps) * weight + bias


def _np_stable_topk(scores, k):
  return [int(i) for i in np.argsort(-np.asarray(scores), kind="stable")[:k]]


def decode_mxfp4_loop(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
  """Table-driven MXFP4 decode, one element at a time."""
  magnitudes = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
  rows, half = codes.shape
  out = np.zeros((rows, 2 * half), dtype=np.float64)
  for row in range(rows):
    for i in range(half):
      byte = int(codes[row, i])
      for j, nibble in enumerate((byte & 0xF, byte >> 4)):
        col = 2 * i + j
        exponent = int(scales[row, col // 32])
        if exponent == 255:
          continue
        sign = -1.0 if nibble & 8 else 1.0
        out[row, col] = sign * magnitudes[nibble & 7] * 2.0 ** (exponent - 127)
  return out


def decode_mxfp4_np(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
  nibbles = np.stack([codes & 0xF, codes >> 4], axis=-1).reshape(len(codes), -1)
  magnitudes = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])[nibbles & 7]
  values = np.where(nibbles & 8, -magnitudes, magnitudes)
  block_scales = np.where(
      scales == 255, 0.0, np.exp2(scales.astype(np.float64) - 127.0)
  )
  return values * np.repeat(block_scales, 32, axis=1)


class NumpyReference:
  """Token-by-token NemoChonk forward over a raw checkpoint."""

  def __init__(
      self,
      params: dict[str, Any],
      tensors: dict[str, np.ndarray],
      block_ids=None,
  ):
    self.params = params
    self.t = {
        name: array if array.dtype == np.uint8 else array.astype(np.float64)
        for name, array in tensors.items()
    }
    schedule = _reference_schedule(params["hybrid_layer_pattern"])
    if block_ids is None:
      block_ids = range(len(schedule))
    self.blocks = [schedule[i] for i in block_ids]
    self.eps = params["norm_eps"]
    wide = params["residual"]["wide_residual"]
    self.streams = wide["num_residuals"]
    self.max_forget = wide["retention"]["max_forget"]
    self.clamp = params["squared_relu_tanh_clamp_scale"]
    self.pos = 0
    self.expert_cache = {}
    self.states = []
    gdp = params["gdp"]
    for code, _, _ in self.blocks:
      if code[0] == "M":
        heads, steps = gdp["n_qk_heads"], gdp["num_householder"]
        kd, vd, kernel = (
            gdp["qk_head_dim"],
            gdp["v_head_dim"],
            gdp["conv_kernel_size"],
        )
        self.states.append({
            "q": np.zeros((kernel - 1, heads * kd)),
            "k": np.zeros((kernel - 1, heads * steps * kd)),
            "v": np.zeros((kernel - 1, heads * steps * vd)),
            "S": np.zeros((heads, vd, kd)),
        })
      else:
        self.states.append({"K": [], "V": [], "IK": []})

  # Wide residual and activation.

  def _read(self, streams, read_logit, norm_weight):
    x = sum(
        _sigmoid(self.t[read_logit][s]) * streams[s]
        for s in range(self.streams)
    )
    return x / np.sqrt((x**2).mean() + self.eps) * self.t[norm_weight]

  def _write(self, streams, update, writer):
    retention = self.t[f"{writer}.discount.retention_logit"]
    write = self.t[f"{writer}.write_logit"]
    return [
        (1.0 - self.max_forget * _sigmoid(-retention[s])) * streams[s]
        + 2.0 * _sigmoid(write[s]) * update
        for s in range(self.streams)
    ]

  def _crs(self, x):
    if self.clamp > 0:
      x = self.clamp * np.tanh(np.clip(x / self.clamp, -20.0, 20.0))
    return np.maximum(x, 0.0) ** 2

  # Mixers.

  def _conv(self, weight_name, history, new_input):
    taps = self.t[weight_name][:, 0, :]  # [channels, kernel]
    window = np.concatenate([history, new_input[None]], axis=0)
    out = sum(taps[:, j] * window[j] for j in range(window.shape[0]))
    history[:] = window[1:]
    return _np_silu(out)

  def _gdp(self, layer, state, x):
    gdp = self.params["gdp"]
    heads, steps = gdp["n_qk_heads"], gdp["num_householder"]
    kd, vd = gdp["qk_head_dim"], gdp["v_head_dim"]
    lower_bound = (gdp.get("decay") or {}).get("lower_bound") or 0.0
    p = f"layers.{layer}.attention"
    t = self.t
    cq = self._conv(f"{p}.q_conv1d.weight", state["q"], t[f"{p}.wq.weight"] @ x)
    ck = self._conv(f"{p}.k_conv1d.weight", state["k"], t[f"{p}.wk.weight"] @ x)
    cv = self._conv(f"{p}.v_conv1d.weight", state["v"], t[f"{p}.wv.weight"] @ x)
    cq = cq.reshape(heads, kd)
    ck = ck.reshape(heads, steps, kd)  # Head-major in the checkpoint.
    cv = cv.reshape(heads, steps, vd)
    alpha = t[f"{p}.w_decay.weight"] @ x
    beta = (t[f"{p}.w_beta.weight"] @ x).reshape(heads, steps)
    gate = (t[f"{p}.wo_gate.weight"] @ x).reshape(heads, vd)
    o_norm = t[f"{p}.o_norm.weight"].reshape(heads, vd)
    out = np.zeros((heads, vd))
    for h in range(heads):
      q = cq[h] / np.sqrt((cq[h] ** 2).sum() + 1e-6) / math.sqrt(kd)
      g = -np.exp(t[f"{p}.decay.A_log"][h]) * np.log1p(
          np.exp(alpha[h] + t[f"{p}.decay.dt_bias"][h])
      )
      if lower_bound < 0:
        g = min(max(g, lower_bound), 0.0)
      decay = np.exp(g)
      if lower_bound > 0:
        decay = max(decay, lower_bound)
      s = state["S"][h]
      for r in range(steps):
        k = ck[h, r] / np.sqrt((ck[h, r] ** 2).sum() + 1e-6)
        d = decay if r == 0 else 1.0
        delta = (cv[h, r] - d * (s @ k)) * _sigmoid(beta[h, r])
        s = d * s + np.outer(delta, k)
      state["S"][h] = s
      y = (s @ q) * _np_silu(gate[h])
      out[h] = y / np.sqrt((y**2).mean() + self.eps) * o_norm[h]
    return t[f"{p}.wo.weight"] @ out.reshape(-1)

  def _dsa(self, layer, state, x):
    params = self.params
    dsa = params["dsa"]
    hq, hkv, dh = params["n_heads"], params["n_kv_heads"], params["head_dim"]
    hi, di = dsa["n_heads"], dsa["head_dim"]
    p = f"layers.{layer}.attention"
    ip = f"{p}.indexer"
    t = self.t
    x_ln = _np_layer_norm(
        x,
        t[f"{ip}.q_input_norm.weight"],
        t[f"{ip}.q_input_norm.bias"],
        dsa["norm_eps"],
    )
    q_idx = (t[f"{ip}.wq_b.weight"] @ x_ln).reshape(hi, di)
    state["IK"].append(
        _np_layer_norm(
            t[f"{ip}.wk.weight"] @ x,
            t[f"{ip}.k_norm.weight"],
            t[f"{ip}.k_norm.bias"],
            dsa["norm_eps"],
        )
    )
    weights = (t[f"{ip}.weights_proj.weight"] @ x) / math.sqrt(hi * di)
    scores = [
        sum(max(q_idx[h] @ key, 0.0) * weights[h] for h in range(hi))
        for key in state["IK"]
    ]
    selected = _np_stable_topk(scores, min(dsa["topk"], len(scores)))
    q = (t[f"{p}.wq.weight"] @ x).reshape(hq, dh)
    state["K"].append((t[f"{p}.wk.weight"] @ x).reshape(hkv, dh))
    state["V"].append((t[f"{p}.wv.weight"] @ x).reshape(hkv, dh))
    out = np.zeros((hq, dh))
    for h in range(hq):
      kv_head = h // (hq // hkv)
      logits = np.array(
          [q[h] @ state["K"][j][kv_head] for j in selected]
      ) / math.sqrt(dh)
      attn = np.exp(logits - logits.max())
      attn /= attn.sum()
      out[h] = sum(a * state["V"][j][kv_head] for a, j in zip(attn, selected))
    return t[f"{p}.wo.weight"] @ out.reshape(-1)

  # Feed-forward.

  def _expert(self, layer, expert, which):
    key = (layer, expert, which)
    if key not in self.expert_cache:
      name = f"layers.{layer}.experts.{expert}.{which}.weight"
      self.expert_cache[key] = decode_mxfp4_np(
          self.t[name], self.t[f"{name}_scale"]
      )
    return self.expert_cache[key]

  def route(self, layer, shortcut):
    moe = self.params["moe"]
    probs = _sigmoid(self.t[f"layers.{layer}.gate.weight"] @ shortcut)
    selected = _np_stable_topk(
        probs + self.t[f"layers.{layer}.router_biases"],
        moe["num_experts_per_tok"],
    )
    top = probs[selected]
    return selected, top / (top.sum() + 1e-6) * moe["routed_scale"]

  def _moe(self, layer, shortcut, routing, x):
    selected, weights = routing
    t = self.t
    fp = f"layers.{layer}"
    latent = t[f"{fp}.routed_expert_down_proj.weight"] @ shortcut
    routed = sum(
        w
        * (
            self._expert(layer, e, "w2")
            @ self._crs(self._expert(layer, e, "w1") @ latent)
        )
        for e, w in zip(selected, weights)
    )
    routed = (
        routed
        / np.sqrt((routed**2).mean() + self.eps)
        * t[f"{fp}.routed_expert_norm.weight"]
    )
    routed = t[f"{fp}.routed_expert_up_proj.weight"] @ routed
    shared = t[f"{fp}.shared_experts.w2.weight"] @ self._crs(
        t[f"{fp}.shared_experts.w1.weight"] @ x
    )
    return shared + routed

  def step(self, token: int) -> np.ndarray:
    """Consumes one token and returns its logits."""
    t = self.t
    streams = [t["tok_embeddings.weight"][token]] * self.streams
    for (code, mixer_layer, ffn_layer), state in zip(self.blocks, self.states):
      mp = f"layers.{mixer_layer}"
      fp = f"layers.{ffn_layer}"
      routing = None
      if "E" in code:
        shortcut = self._read(
            streams,
            f"{fp}.shortcut_moe_reader.read_logit",
            f"{fp}.shortcut_moe_pre_norm.weight",
        )
        routing = self.route(ffn_layer, shortcut)
      x = self._read(
          streams,
          f"{mp}.attention_connection.reader.read_logit",
          f"{mp}.attention_norm.weight",
      )
      if code[0] == "M":
        mixed = self._gdp(mixer_layer, state, x)
      else:
        mixed = self._dsa(mixer_layer, state, x)
      streams = self._write(streams, mixed, f"{mp}.attention_connection.writer")
      if ffn_layer is None:
        continue
      x = self._read(
          streams,
          f"{fp}.ffn_connection.reader.read_logit",
          f"{fp}.ffn_norm.weight",
      )
      if "-" in code:
        update = t[f"{fp}.ffn.ffn.w2.weight"] @ self._crs(
            t[f"{fp}.ffn.ffn.w1.weight"] @ x
        )
      else:
        update = self._moe(ffn_layer, shortcut, routing, x)
      streams = self._write(streams, update, f"{fp}.ffn_connection.writer")
    hidden = self._read(
        streams, "wide_residual_readout.read_logit", "norm.weight"
    )
    self.pos += 1
    return t["output.weight"] @ hidden


def run_chunk(model, cache, tokens, start: int, num_valid: int | None = None):
  """Runs one chunk through the eager model the way the runtime feeds it.

  Valid rows get increasing positions from `start`; padding rows get position
  0 and the pad token.

  Args:
    model: The eager model. It is called with `input_ids`, `cache_position`,
      `past_key_values` and `valid_mask`.
    cache: The cache that the model receives as `past_key_values`.
    tokens: The token ids of the chunk, with the padding rows included.
    start: The position of the first row of the chunk.
    num_valid: The number of leading rows that are valid. All rows are valid
      when it is None.

  Returns:
    The logits of the chunk as a NumPy array, without the batch axis.
  """
  length = len(tokens)
  if num_valid is None:
    num_valid = length
  positions = [start + i if i < num_valid else 0 for i in range(length)]
  valid = torch.tensor([[i < num_valid for i in range(length)]])
  with torch.no_grad():
    out = model(
        input_ids=torch.tensor([list(tokens)], dtype=torch.int32),
        cache_position=torch.tensor(positions, dtype=torch.int32),
        past_key_values=cache,
        valid_mask=valid,
    )
  return out.logits[0].numpy()


# ------------------------------------------------------------------------------
# Codecs.
# ------------------------------------------------------------------------------


class CodecTest(parameterized.TestCase):

  def test_mxfp4_decode_matches_table_loop(self):
    rng = np.random.default_rng(1)
    codes = rng.integers(0, 256, size=(5, 48), dtype=np.uint8)
    scales = rng.integers(0, 256, size=(5, 3), dtype=np.uint8)
    scales[0, 0] = 255
    scales[1, 1] = 0
    scales[2, 2] = 254
    scales[3, 0] = 127
    codes[4, :16] = (
        np.arange(16, dtype=np.uint8) * 17
    )  # Every code, both nibbles.
    expected = decode_mxfp4_loop(codes, scales)
    decoded = patch.mxfp4_decode(
        torch.from_numpy(codes), torch.from_numpy(scales)
    )
    self.assertEqual(decoded.dtype, torch.float32)
    np.testing.assert_array_equal(decoded.numpy(), expected.astype(np.float32))
    np.testing.assert_array_equal(decode_mxfp4_np(codes, scales), expected)
    # The reserved exponent decodes to zeros, and a unit exponent to the codes.
    self.assertFalse(decoded[0, :32].any())
    unit_values = []
    for b in codes[3, :4]:
      for c in (b & 15, b >> 4):
        unit_values.append(patch.E2M1_VALUES[c])
    np.testing.assert_array_equal(decoded[3, :8].numpy(), unit_values)
    # Leading axes are kept.
    stacked = patch.mxfp4_decode(
        torch.from_numpy(codes).reshape(5, 1, 48).expand(5, 2, 48),
        torch.from_numpy(scales).reshape(5, 1, 3).expand(5, 2, 3),
    )
    np.testing.assert_array_equal(stacked[:, 1].numpy(), decoded.numpy())

  def test_mxfp4_decode_rejects_bad_input(self):
    codes = torch.zeros((2, 16), dtype=torch.uint8)
    scales = torch.zeros((2, 1), dtype=torch.uint8)
    with self.assertRaises(ValueError):
      patch.mxfp4_decode(codes.to(torch.int8), scales)
    with self.assertRaises(ValueError):
      patch.mxfp4_decode(codes[:, :12], scales)
    with self.assertRaises(ValueError):
      patch.mxfp4_decode(codes, torch.zeros((2, 2), dtype=torch.uint8))
    with self.assertRaises(NotImplementedError):
      patch.mxfp4_decode(codes.to("meta"), scales.to("meta"))


# ------------------------------------------------------------------------------
# Op-level references against naive per-token loops.
# ------------------------------------------------------------------------------


def naive_gdp3(
    conv,
    alpha,
    beta,
    gate,
    a_neg_exp,
    dt_bias,
    o_norm,
    state,
    *,
    heads,
    kd,
    vd,
    steps,
    l2_eps,
    rms_eps,
    decay_min,
):
  """`odml.gdp3_block` for one sequence, in the composite (update-major) layout."""
  state = state.copy()
  out = np.zeros((conv.shape[0], heads * vd))
  k_base = heads * kd
  v_base = heads * kd * (1 + steps)
  for t in range(conv.shape[0]):
    for h in range(heads):
      q = conv[t, h * kd : (h + 1) * kd]
      q = q / np.sqrt((q**2).sum() + l2_eps) / math.sqrt(kd)
      g = a_neg_exp[h] * np.log1p(np.exp(alpha[t, h] + dt_bias[h]))
      if decay_min < 0:
        g = min(max(g, decay_min), 0.0)
      decay = np.exp(g)
      if decay_min > 0:
        decay = min(max(decay, decay_min), 1.0)
      s = state[h]
      for r in range(steps):
        k = conv[t, k_base + (r * heads + h) * kd :][:kd]
        k = k / np.sqrt((k**2).sum() + l2_eps)
        v = conv[t, v_base + (r * heads + h) * vd :][:vd]
        d = decay if r == 0 else 1.0
        delta = (v - d * (s @ k)) * _sigmoid(beta[t, r * heads + h])
        s = d * s + np.outer(delta, k)
      state[h] = s
      y = (s @ q) * _np_silu(gate[t, h * vd : (h + 1) * vd])
      out[t, h * vd : (h + 1) * vd] = (
          y / np.sqrt((y**2).mean() + rms_eps) * o_norm[h * vd : (h + 1) * vd]
      )
  return out, state


def naive_dsa_indexer(
    x,
    q_idx,
    k_new,
    weights_proj,
    k_norm_w,
    k_norm_b,
    cache,
    start,
    *,
    topk,
    norm_eps,
    weight_scale,
):
  """`odml.dsa_indexer` for one sequence."""
  cache = cache.copy()
  size = cache.shape[0]
  rows = []
  for t in range(x.shape[0]):
    pos = start + t
    if pos < size:
      cache[pos] = _np_layer_norm(k_new[t], k_norm_w, k_norm_b, norm_eps)
    weights = (weights_proj @ x[t]) * weight_scale
    visible = min(pos, size - 1) + 1
    scores = [
        sum(
            max(q_idx[t, h] @ cache[j], 0.0) * weights[h]
            for h in range(len(weights))
        )
        for j in range(visible)
    ]
    selected = _np_stable_topk(scores, min(topk, visible))
    rows.append(selected + [-1] * (topk - len(selected)))
  return np.array(rows, dtype=np.int32), cache


def naive_sparse_attention(q, keys, values, indices, start, *, hq, hkv, scale):
  """`odml.dsa_sparse_attention` for one sequence.

  NaN rows have no valid key.

  Args:
    q: The queries, of shape `[tokens, hq, head_dim]`.
    keys: The cached keys, of shape `[cache_length, hkv, head_dim]`.
    values: The cached values, of shape `[cache_length, hkv, head_dim]`.
    indices: The selected cache rows of each token, of shape `[tokens, k]`. An
      index is skipped when it is below 0, above the position of its token or
      past the last cache row.
    start: The position of the first token.
    hq: The number of query heads.
    hkv: The number of key and value heads. Each one serves `hq // hkv` query
      heads.
    scale: The factor that multiplies the attention logits.

  Returns:
    The attention output, of the shape of `q`. The rows of a token with no
    valid key are NaN.
  """
  size = keys.shape[0]
  out = np.full(q.shape, np.nan)
  for t in range(q.shape[0]):
    limit = min(start + t, size - 1)
    selected = [int(j) for j in indices[t] if 0 <= j <= limit]
    if not selected:
      continue
    for h in range(hq):
      kv_head = h // (hq // hkv)
      logits = np.array([q[t, h] @ keys[j, kv_head] for j in selected]) * scale
      attn = np.exp(logits - logits.max())
      attn /= attn.sum()
      out[t, h] = sum(a * values[j, kv_head] for a, j in zip(attn, selected))
  return out


class OpReferenceTest(parameterized.TestCase):

  def test_wide_residual_read_and_write(self):
    rng = np.random.default_rng(2)
    streams = rng.standard_normal((2, 3, 4, 6))
    read_w, ret_w, write_w = rng.standard_normal((3, 4))
    norm_w = rng.standard_normal(6)
    update = rng.standard_normal((2, 3, 6))
    read = modeling.wide_residual_read(
        torch.tensor(streams),
        torch.tensor(read_w),
        torch.tensor(norm_w),
        epsilon=1e-3,
        num_streams=4,
    ).numpy()
    written = modeling.wide_residual_write(
        torch.tensor(streams),
        torch.tensor(update),
        torch.tensor(ret_w),
        torch.tensor(write_w),
        num_streams=4,
    ).numpy()
    for b in range(2):
      for t in range(3):
        x = sum(read_w[s] * streams[b, t, s] for s in range(4))
        np.testing.assert_allclose(
            read[b, t], x / np.sqrt((x**2).mean() + 1e-3) * norm_w, rtol=1e-12
        )
        for s in range(4):
          np.testing.assert_allclose(
              written[b, t, s],
              ret_w[s] * streams[b, t, s] + write_w[s] * update[b, t],
              rtol=1e-12,
          )

  @parameterized.parameters(2.0, 16.0, 0.0)
  def test_clamped_relu_square(self, clamp_scale):
    x = np.array([-100.0, -3.0, -0.5, 0.0, 0.25, 1.0, 3.0, 50.0, 1000.0])
    out = modeling.clamped_relu_square(torch.tensor(x), clamp_scale=clamp_scale)
    for value, got in zip(x, out.numpy()):
      if clamp_scale > 0:
        clipped = min(max(value / clamp_scale, -20.0), 20.0)
        value = clamp_scale * math.tanh(clipped)
      self.assertAlmostEqual(got, max(value, 0.0) ** 2, places=9)
    if clamp_scale > 0:
      self.assertLessEqual(out.max().item(), clamp_scale**2)

  @parameterized.parameters(0.0, 0.3, -0.2)
  def test_gdp3_block(self, decay_min):
    rng = np.random.default_rng(3)
    heads, kd, vd, steps, batch, tokens = 2, 4, 3, 3, 2, 5
    channels = heads * (kd + steps * (kd + vd))
    conv = rng.standard_normal((batch, tokens, channels))
    alpha = rng.standard_normal((batch, tokens, heads))
    beta = rng.standard_normal((batch, tokens, steps * heads))
    gate = rng.standard_normal((batch, tokens, heads * vd))
    a_neg_exp = -np.exp(rng.standard_normal(heads))
    dt_bias = rng.standard_normal(heads)
    o_norm = rng.standard_normal(heads * vd)
    state = rng.standard_normal((batch, heads, vd, kd))
    attrs = dict(l2_eps=1e-6, rms_eps=1e-5, decay_min=decay_min)

    def run(lo, hi, state_in):
      out, state_out = modeling.gdp3_block(
          torch.tensor(conv[:, lo:hi]),
          torch.tensor(alpha[:, lo:hi]),
          torch.tensor(beta[:, lo:hi]),
          torch.tensor(gate[:, lo:hi]),
          torch.tensor(a_neg_exp),
          torch.tensor(dt_bias),
          torch.tensor(o_norm),
          torch.tensor(state_in),
          num_heads=heads,
          head_k_dim=kd,
          head_v_dim=vd,
          num_householder=steps,
          **attrs,
      )
      return out.numpy(), state_out.numpy()

    out, state_out = run(0, tokens, state)
    for b in range(batch):
      want_out, want_state = naive_gdp3(
          conv[b],
          alpha[b],
          beta[b],
          gate[b],
          a_neg_exp,
          dt_bias,
          o_norm,
          state[b],
          heads=heads,
          kd=kd,
          vd=vd,
          steps=steps,
          **attrs,
      )
      np.testing.assert_allclose(out[b], want_out, rtol=1e-9, atol=1e-11)
      np.testing.assert_allclose(
          state_out[b], want_state, rtol=1e-9, atol=1e-11
      )
    # Chunking the sequence (including single-token chunks) changes nothing.
    first, mid_state = run(0, 2, state)
    second, mid_state = run(2, 3, mid_state)
    third, end_state = run(3, tokens, mid_state)
    np.testing.assert_allclose(
        np.concatenate([first, second, third], axis=1),
        out,
        rtol=1e-9,
        atol=1e-11,
    )
    np.testing.assert_allclose(end_state, state_out, rtol=1e-9, atol=1e-11)

  def test_gdp3_padding_logits_leave_the_state_unchanged(self):
    rng = np.random.default_rng(4)
    heads, kd, vd, steps = 2, 4, 3, 2
    channels = heads * (kd + steps * (kd + vd))
    state = torch.tensor(
        rng.standard_normal((1, heads, vd, kd)), dtype=torch.float32
    )
    pad = torch.full((1, 3, 1), modeling._GDP_PAD_LOGIT)
    for decay_min in (0.0, 0.3, -0.2):
      _, state_out = modeling.gdp3_block(
          torch.tensor(
              rng.standard_normal((1, 3, channels)), dtype=torch.float32
          ),
          pad.expand(1, 3, heads),
          pad.expand(1, 3, steps * heads),
          torch.zeros((1, 3, heads * vd)),
          -torch.ones(heads),
          torch.tensor(rng.standard_normal(heads), dtype=torch.float32),
          torch.ones(heads * vd),
          state,
          num_heads=heads,
          head_k_dim=kd,
          head_v_dim=vd,
          num_householder=steps,
          l2_eps=1e-6,
          rms_eps=1e-5,
          decay_min=decay_min,
      )
      np.testing.assert_array_equal(state_out.numpy(), state.numpy())

  @parameterized.named_parameters(
      ("fewer_keys_than_topk", 12, 5, 0, 4),
      ("more_keys_than_topk", 12, 5, 6, 4),
      ("writes_past_the_end_are_dropped", 8, 5, 5, 4),
      ("topk_larger_than_cache", 8, 5, 2, 16),
      ("single_token", 12, 1, 7, 4),
      ("single_token_at_start", 12, 1, 0, 4),
  )
  def test_dsa_indexer(self, size, tokens, start, topk):
    rng = np.random.default_rng(5)
    dim, hi, di, batch = 10, 2, 6, 2
    x = rng.standard_normal((batch, tokens, dim))
    q_idx = rng.standard_normal((batch, tokens, hi, di))
    k_new = rng.standard_normal((batch, tokens, di))
    weights_proj = rng.standard_normal((hi, dim))
    k_norm_w, k_norm_b = rng.standard_normal((2, di))
    cache = rng.standard_normal((batch, size, di))
    cache[:, start:] = 0.0
    attrs = dict(topk=topk, norm_eps=1e-6, weight_scale=(hi * di) ** -0.5)
    indices, cache_out = modeling.dsa_indexer(
        torch.tensor(x),
        torch.tensor(q_idx),
        torch.tensor(k_new),
        torch.tensor(weights_proj),
        torch.tensor(k_norm_w),
        torch.tensor(k_norm_b),
        torch.tensor(cache),
        torch.tensor([start], dtype=torch.int32),
        index_n_heads=hi,
        index_head_dim=di,
        **attrs,
    )
    self.assertEqual(indices.dtype, torch.int32)
    self.assertEqual(tuple(indices.shape), (batch, tokens, topk))
    for b in range(batch):
      want_indices, want_cache = naive_dsa_indexer(
          x[b],
          q_idx[b],
          k_new[b],
          weights_proj,
          k_norm_w,
          k_norm_b,
          cache[b],
          start,
          **attrs,
      )
      np.testing.assert_array_equal(indices[b].numpy(), want_indices)
      np.testing.assert_allclose(cache_out[b].numpy(), want_cache, rtol=1e-12)
      for t in range(tokens):
        row = [int(i) for i in indices[b, t]]
        valid = [i for i in row if i >= 0]
        # A set of distinct causal positions, padded with -1 at the end.
        self.assertEqual(row, valid + [-1] * (topk - len(valid)))
        self.assertLen(set(valid), len(valid))
        self.assertLessEqual(max(valid), min(start + t, size - 1))
        self.assertLen(valid, min(topk, min(start + t, size - 1) + 1))

  @parameterized.named_parameters(
      ("one_kv_head", 4, 1, 0),
      ("two_kv_heads", 4, 2, 3),
      ("past_the_end", 2, 1, 7),
  )
  def test_dsa_sparse_attention(self, hq, hkv, start):
    rng = np.random.default_rng(6)
    size, tokens, dh, topk, batch = 9, 4, 5, 6, 2
    q = rng.standard_normal((batch, tokens, hq, dh))
    keys = rng.standard_normal((batch, size, hkv, dh))
    values = rng.standard_normal((batch, size, hkv, dh))
    indices = np.full((batch, tokens, topk), -1, dtype=np.int32)
    for b in range(batch):
      for t in range(tokens):
        visible = min(start + t, size - 1) + 1
        count = min(topk, visible, 1 + (b + t) % topk)
        indices[b, t, :count] = rng.permutation(visible)[:count]
    # A stale entry past the token's own position must be ignored.
    if start + 0 + 1 < size:
      indices[0, 0, -1] = start + 1
    attrs = dict(
        n_heads=hq, n_kv_heads=hkv, head_dim=dh, scale=dh**-0.5, topk=topk
    )

    def run(index_array):
      return modeling.dsa_sparse_attention(
          torch.tensor(q),
          torch.tensor(keys),
          torch.tensor(values),
          torch.tensor(index_array),
          torch.tensor([start], dtype=torch.int32),
          **attrs,
      ).numpy()

    out = run(indices)
    for b in range(batch):
      want = naive_sparse_attention(
          q[b],
          keys[b],
          values[b],
          indices[b],
          start,
          hq=hq,
          hkv=hkv,
          scale=dh**-0.5,
      )
      self.assertFalse(np.isnan(want).any())
      np.testing.assert_allclose(out[b], want, rtol=1e-9, atol=1e-11)
    # The selection is a set: its order does not matter.
    shuffled = indices.copy()
    for b in range(batch):
      for t in range(tokens):
        shuffled[b, t] = rng.permutation(shuffled[b, t])
    np.testing.assert_allclose(run(shuffled), out, rtol=1e-9, atol=1e-11)

  def test_route(self):
    rng = np.random.default_rng(7)
    experts, top_k, scale = 9, 3, 2.5
    logits = rng.standard_normal((2, 4, experts))
    logits[0, 0, 2] = logits[0, 0, 5]  # A tie goes to the lower expert id.
    bias = rng.standard_normal(experts) * 0.3
    bias[2] = bias[5]
    indices, weights = modeling.route(
        torch.tensor(logits),
        torch.tensor(bias),
        top_k=top_k,
        routed_scale=scale,
        renorm_eps=1e-6,
    )
    self.assertEqual(indices.dtype, torch.int32)
    biased_changes_selection = False
    for b in range(2):
      for t in range(4):
        probs = _sigmoid(logits[b, t])
        selected = _np_stable_topk(probs + bias, top_k)
        self.assertEqual([int(i) for i in indices[b, t]], selected)
        top = probs[selected]
        np.testing.assert_allclose(
            weights[b, t].numpy(), top / (top.sum() + 1e-6) * scale, rtol=1e-12
        )
        biased_changes_selection |= set(selected) != set(
            _np_stable_topk(probs, top_k)
        )
    self.assertTrue(biased_changes_selection)

  def test_routed_experts_dense_matches_gather(self):
    rng = np.random.default_rng(8)
    experts, hidden, latent, top_k = 6, 8, 4, 3
    up = rng.standard_normal((experts, hidden, latent))
    down = rng.standard_normal((experts, latent, hidden))
    x = rng.standard_normal((2, 5, latent))
    weights = rng.random((2, 5, top_k))
    indices = np.stack([
        np.stack([rng.permutation(experts)[:top_k] for _ in range(5)])
        for _ in range(2)
    ]).astype(np.int32)
    args = (
        torch.tensor(x),
        torch.tensor(weights),
        torch.tensor(indices),
        torch.tensor(up),
        torch.tensor(down),
    )
    gathered = modeling.routed_experts_gather(*args, clamp_scale=2.0).numpy()
    dense = modeling.routed_experts_dense(*args, clamp_scale=2.0).numpy()
    np.testing.assert_allclose(dense, gathered, rtol=1e-9, atol=1e-11)
    for b in range(2):
      for t in range(5):
        want = np.zeros(latent)
        for i in range(top_k):
          e = indices[b, t, i]
          pre = 2.0 * np.tanh(np.clip(up[e] @ x[b, t] / 2.0, -20.0, 20.0))
          want += weights[b, t, i] * (down[e] @ np.maximum(pre, 0.0) ** 2)
        np.testing.assert_allclose(gathered[b, t], want, rtol=1e-9, atol=1e-11)

  def test_stable_topk_breaks_ties_by_index(self):
    scores = torch.tensor([[1.0, 3.0, 3.0, 0.0, 3.0, 1.0]])
    self.assertEqual(modeling.stable_topk(scores, 4).tolist(), [[1, 2, 4, 0]])

  @parameterized.parameters(1, 2)
  def test_dsa_cache_layout_round_trips_for_a_batch(self, n_kv_heads):
    params = tiny_params()
    params["n_kv_heads"] = n_kv_heads
    mixer = modeling.NemoChonkDsaMixer(
        config_lib.NemoChonkConfig.from_params(params)
    )
    b, s, dh = 2, 5, mixer.head_dim
    states = torch.arange(b * s * n_kv_heads * dh, dtype=torch.float32).reshape(
        b, s, n_kv_heads * dh
    )
    # The cache folds the batch into the head axis: `[1, B * Hkv, S, Dh]`.
    cache = mixer._to_cache(states).reshape(1, b * n_kv_heads, s, dh)
    np.testing.assert_array_equal(
        mixer._from_cache(cache, b).numpy(),
        states.reshape(b, s, n_kv_heads, dh).numpy(),
    )


# ------------------------------------------------------------------------------
# Checkpoint loading and forward parity.
# ------------------------------------------------------------------------------


class CheckpointFixture:
  """A tiny checkpoint on disk plus its raw tensors."""

  def __init__(self, params: dict[str, Any] | None = None, seed: int = 0):
    self.params = params if params is not None else tiny_params()
    self.tensors = tiny_checkpoint_tensors(self.params, seed)
    self.directory = os.path.join(new_tmpdir(), "checkpoint")
    write_checkpoint(self.directory, self.params, self.tensors)


class CheckpointLoadingTest(parameterized.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.fixture = CheckpointFixture()

  def test_safetensors_index_points_at_the_raw_bytes(self):
    index = extension_lib.read_safetensors_index(self.fixture.directory)
    self.assertCountEqual(index, self.fixture.tensors)
    self.assertLen({entry.path for entry in index.values()}, 2)
    for name in (
        "layers.3.experts.7.w2.weight",
        "layers.5.experts.0.w1.weight_scale",
    ):
      entry = index[name]
      self.assertEqual(entry.dtype, "U8")
      self.assertEqual(entry.shape, self.fixture.tensors[name].shape)
      with open(entry.path, "rb") as f:
        f.seek(entry.begin)
        raw = f.read(entry.end - entry.begin)
      self.assertEqual(raw, self.fixture.tensors[name].tobytes())
    self.assertEqual(index["norm.weight"].dtype, "BF16")

  def test_match_checkpoint(self):
    match = extension_lib.NemoChonkExtension.match_checkpoint
    self.assertTrue(match(self.fixture.directory))
    self.assertTrue(match(self.fixture.directory, task="text_generation"))
    self.assertFalse(match(self.fixture.directory, task="text_to_image"))
    self.assertFalse(match("not/a/local/dir"))
    empty = new_tmpdir()
    self.assertFalse(match(empty))
    with open(os.path.join(empty, "params.json"), "w") as f:
      json.dump({"dim": 8, "n_layers": 2}, f)
    self.assertFalse(match(empty))
    with open(os.path.join(empty, "params.json"), "w") as f:
      f.write("not json")
    self.assertFalse(match(empty))

  def test_load_config(self):
    cfg = extension_lib.load_nemochonk_config(self.fixture.directory)
    self.assertEqual(cfg.num_hidden_layers, 4)
    self.assertEqual(cfg.expert_storage, "fp32")
    # The shared expert width comes from the checkpoint tensor shape.
    self.assertEqual(cfg.moe_shared_hidden_dim, _SHARED_HIDDEN)
    self.assertNotEqual(cfg.moe_shared_hidden_dim, cfg.moe_hidden_dim)

    truncated = extension_lib.load_nemochonk_config(
        self.fixture.directory, options={"max_blocks": 3}
    )
    self.assertEqual(truncated.block_indices, [0, 1, 2])
    picked = extension_lib.load_nemochonk_config(
        self.fixture.directory, options={"block_indices": "1,3"}
    )
    self.assertEqual([b.code for b in picked.blocks], ["M", "ME"])
    with self.assertRaises(ValueError):
      extension_lib.load_nemochonk_config(
          self.fixture.directory,
          options={"max_blocks": 1, "block_indices": [0]},
      )

  def test_load_config_from_staged_view(self):
    view = new_tmpdir()
    staged = {"model_type": "nemochonk", **self.fixture.params}
    staged["mistral_quantization"] = staged.pop("quantization")
    with open(os.path.join(view, "config.json"), "w") as f:
      json.dump(staged, f)
    cfg = extension_lib.load_nemochonk_config(
        view, weights_dir=self.fixture.directory
    )
    self.assertEqual(cfg.moe_shared_hidden_dim, _SHARED_HIDDEN)
    self.assertEqual(cfg.mistral_quantization["block_size_in"], 32)
    with self.assertRaises(FileNotFoundError):
      extension_lib.load_nemochonk_config(new_tmpdir())

  def test_expert_storage_options(self):
    storage = extension_lib.expert_storage_from_options
    self.assertEqual(storage({}), "lut_records")
    self.assertEqual(storage({"moe_implementation": "decomposed"}), "fp32")
    self.assertEqual(storage({"expert_format": "int4"}), "int4")
    self.assertEqual(
        storage({"expert_format": "int4", "externalize_experts": False}), "int4"
    )
    # The Fire CLI passes `--externalize_experts=false` as a string.
    for value in (False, "false", "False", "0", 0):
      with self.assertRaisesRegex(
          NotImplementedError, "BlockwiseQuantization.aux"
      ):
        storage({"externalize_experts": value})
    self.assertEqual(storage({"externalize_experts": "true"}), "lut_records")
    with self.assertRaises(ValueError):
      storage({"externalize_experts": "maybe"})
    # The message follows the schema: without codebook support it says so.
    self.assertFalse(hasattr(schema, "QuantAuxT"))
    with absltest.mock.patch.object(
        extension_lib, "_schema_has_blockwise_aux", return_value=True
    ):
      with self.assertRaisesRegex(NotImplementedError, "not lowered"):
        storage({"externalize_experts": False})
    with self.assertRaises(ValueError):
      storage({"moe_implementation": "gather"})
    with self.assertRaises(ValueError):
      storage({"expert_format": "fp8"})

  def test_every_parameter_resolves_with_the_folded_value(self):
    model = extension_lib.load_reference_model(self.fixture.directory)
    t = self.fixture.tensors
    params = dict(model.named_parameters())
    cfg = model.config
    heads, steps = cfg.gdp_heads, cfg.gdp_householder
    kd, vd = cfg.gdp_k_dim, cfg.gdp_v_dim

    def value(name):
      return params[name].detach().numpy()

    np.testing.assert_array_equal(
        value("model.embed_tokens.weight"), t["tok_embeddings.weight"]
    )
    np.testing.assert_array_equal(value("lm_head.weight"), t["output.weight"])
    np.testing.assert_allclose(
        value("model.readout_read_w"),
        _sigmoid(t["wide_residual_readout.read_logit"].astype(np.float64)),
        rtol=1e-6,
    )
    # Block 0 is `M-`: mixer at layer 0, dense feed-forward at layer 1.
    writer = "layers.0.attention_connection.writer"
    np.testing.assert_allclose(
        value("model.blocks.0.attn_ret_w"),
        1.0
        - 0.1
        * _sigmoid(-t[f"{writer}.discount.retention_logit"].astype(np.float64)),
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        value("model.blocks.0.attn_write_w"),
        2.0 * _sigmoid(t[f"{writer}.write_logit"].astype(np.float64)),
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        value("model.blocks.0.ffn_read_w"),
        _sigmoid(
            t["layers.1.ffn_connection.reader.read_logit"].astype(np.float64)
        ),
        rtol=1e-6,
    )
    np.testing.assert_array_equal(
        value("model.blocks.0.ffn.up.weight"), t["layers.1.ffn.ffn.w1.weight"]
    )
    np.testing.assert_allclose(
        value("model.blocks.0.mixer.a_neg_exp"),
        -np.exp(t["layers.0.attention.decay.A_log"].astype(np.float64)),
        rtol=1e-6,
    )

    # Update-major layout: all heads of one Householder step are contiguous in
    # the export model, while the checkpoint is head-major.
    ap = "layers.0.attention"
    qkv = value("model.blocks.0.mixer.qkv_proj.weight")
    conv = value("model.blocks.0.mixer.conv_weight")
    beta = value("model.blocks.0.mixer.beta_proj.weight")
    np.testing.assert_array_equal(qkv[: heads * kd], t[f"{ap}.wq.weight"])
    np.testing.assert_array_equal(
        conv[: heads * kd], t[f"{ap}.q_conv1d.weight"][:, 0, :]
    )
    k_base, v_base = heads * kd, heads * kd * (1 + steps)
    for h in range(heads):
      for r in range(steps):
        np.testing.assert_array_equal(
            beta[r * heads + h], t[f"{ap}.w_beta.weight"][h * steps + r]
        )
        for dim, base, weight, taps in (
            (kd, k_base, "wk", "k_conv1d"),
            (vd, v_base, "wv", "v_conv1d"),
        ):
          dst = slice(
              base + (r * heads + h) * dim, base + (r * heads + h + 1) * dim
          )
          src = slice((h * steps + r) * dim, (h * steps + r + 1) * dim)
          np.testing.assert_array_equal(
              qkv[dst], t[f"{ap}.{weight}.weight"][src]
          )
          np.testing.assert_array_equal(
              conv[dst], t[f"{ap}.{taps}.weight"][src, 0, :]
          )

    # Block 2 is `*E` at layer 3: the MoE tensors live on the mixer layer.
    dp = "layers.3.attention"
    np.testing.assert_array_equal(
        value("model.blocks.2.mixer.qkv_proj.weight"),
        np.concatenate(
            [t[f"{dp}.wq.weight"], t[f"{dp}.wk.weight"], t[f"{dp}.wv.weight"]]
        ),
    )
    np.testing.assert_array_equal(
        value("model.blocks.2.mixer.indexer.weights_proj_w"),
        t[f"{dp}.indexer.weights_proj.weight"],
    )
    np.testing.assert_array_equal(
        value("model.blocks.2.moe.router.weight"), t["layers.3.gate.weight"]
    )
    np.testing.assert_array_equal(
        value("model.blocks.2.moe.shared_up.weight"),
        t["layers.3.shared_experts.w1.weight"],
    )
    up = value("model.blocks.2.moe.experts.up")
    down = value("model.blocks.3.moe.experts.down")
    self.assertEqual(up.shape, (16, 128, 64))
    self.assertEqual(down.shape, (16, 64, 128))
    for expert in (0, 9):
      name = f"layers.3.experts.{expert}.w1.weight"
      np.testing.assert_array_equal(
          up[expert],
          decode_mxfp4_np(t[name], t[f"{name}_scale"]).astype(np.float32),
      )
      name = f"layers.5.experts.{expert}.w2.weight"
      np.testing.assert_array_equal(
          down[expert],
          decode_mxfp4_np(t[name], t[f"{name}_scale"]).astype(np.float32),
      )

  def test_resolver_accepts_wrapper_prefixes_and_meta_stand_ins(self):
    cfg = extension_lib.load_nemochonk_config(self.fixture.directory)
    ext = extension_lib.NemoChonkExtension()
    with weights_loader_lib.HFCheckpointWeightsLoader(
        self.fixture.directory,
        tensor_resolver=ext.resolve_checkpoint_tensor,
        config=cfg,
    ) as loader:
      for name in ("lm_head.weight", "model.blocks.1.mixer.conv_weight"):
        np.testing.assert_array_equal(
            loader(f"model.{name}").numpy(), loader(name).numpy()
        )
      # Source discovery runs the resolver on meta tensors.
      for name in (
          "model.model.blocks.0.mixer.qkv_proj.weight",
          "model.model.blocks.2.attn_ret_w",
          "model.model.blocks.3.moe.experts.up",
          "model.lm_head.weight",
      ):
        source = loader.resolve_source(name)
        self.assertIsNotNone(source, name)
        self.assertNotEmpty(source.keys)
      with self.assertRaises(KeyError):
        loader("model.model.blocks.0.mixer.missing")
    self.assertIsNone(
        ext.resolve_checkpoint_tensor(
            "model.blocks.0.attn_read_w", lambda k: None
        )
    )
    with self.assertRaisesRegex(ValueError, "missing"):
      ext.resolve_checkpoint_tensor(
          "model.blocks.0.attn_read_w", lambda k: None, cfg
      )

  def test_depthwise_taps_accepts_2d_and_3d(self):
    taps_2d = torch.arange(24, dtype=torch.float32).reshape(6, 4)
    np.testing.assert_array_equal(
        extension_lib._depthwise_taps(taps_2d).numpy(), taps_2d.numpy()
    )
    np.testing.assert_array_equal(
        extension_lib._depthwise_taps(taps_2d.unsqueeze(1)).numpy(),
        taps_2d.numpy(),
    )
    with self.assertRaisesRegex(ValueError, "depthwise conv weight"):
      extension_lib._depthwise_taps(torch.zeros(6, 2, 4))

  def test_truncated_model_keeps_checkpoint_layer_indices(self):
    cfg = extension_lib.load_nemochonk_config(
        self.fixture.directory, options={"block_indices": [1, 3]}
    )
    model = extension_lib.load_reference_model(self.fixture.directory, cfg)
    self.assertLen(model.model.blocks, 2)
    t = self.fixture.tensors
    # Exported block 1 is fused block 3 (`ME`), whose tensors are at layer 5.
    np.testing.assert_array_equal(
        model.model.blocks[1].moe.router.weight.detach().numpy(),
        t["layers.5.gate.weight"],
    )
    np.testing.assert_array_equal(
        model.model.blocks[0].mixer.z_proj.weight.detach().numpy(),
        t["layers.2.attention.wo_gate.weight"],
    )


class ForwardParityTest(parameterized.TestCase):
  """The eager model against the NumPy reference on the same checkpoint."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.fixture = CheckpointFixture()
    cls.model = extension_lib.load_reference_model(cls.fixture.directory)
    rng = np.random.default_rng(11)
    cls.tokens = [int(v) for v in rng.integers(0, _TINY_VOCAB, size=173)]
    reference = NumpyReference(cls.fixture.params, cls.fixture.tensors)
    cls.reference_logits = np.stack([reference.step(v) for v in cls.tokens])

  def test_reference_is_not_degenerate(self):
    logits = self.reference_logits
    self.assertTrue(np.isfinite(logits).all())
    self.assertGreater(np.abs(logits).max(), 0.1)
    # The outputs depend on the history: repeating a token changes its logits.
    reference = NumpyReference(self.fixture.params, self.fixture.tensors)
    first = reference.step(self.tokens[0])
    again = reference.step(self.tokens[0])
    self.assertGreater(np.abs(first - again).max(), 1e-3)

  def test_full_sequence(self):
    cache = modeling.create_cache(self.model.config, cache_length=64)
    logits = run_chunk(self.model, cache, self.tokens[:48], start=0)
    self.assertEqual(logits.dtype, np.float32)
    np.testing.assert_allclose(logits, self.reference_logits[:48], atol=1e-3)

  def test_chunked_with_padding_and_decode(self):
    model = self.model
    cache = modeling.create_cache(model.config, cache_length=384)
    pad = model.config.pad_token_id or 0
    got = [run_chunk(model, cache, self.tokens[:128], start=0)]
    padded = self.tokens[128:165] + [pad] * (128 - 37)
    got.append(run_chunk(model, cache, padded, start=128, num_valid=37)[:37])
    for i in range(165, 173):
      got.append(run_chunk(model, cache, self.tokens[i : i + 1], start=i))
    logits = np.concatenate(got)
    self.assertEqual(logits.shape, self.reference_logits.shape)
    np.testing.assert_allclose(logits, self.reference_logits, atol=1e-3)
    np.testing.assert_array_equal(
        logits.argmax(-1), self.reference_logits.argmax(-1)
    )

  def test_padding_rows_do_not_change_any_state(self):
    model = self.model
    padded_cache = modeling.create_cache(model.config, cache_length=96)
    plain_cache = modeling.create_cache(model.config, cache_length=96)
    tokens = self.tokens[:9]
    run_chunk(model, padded_cache, tokens + [3] * 23, start=0, num_valid=9)
    run_chunk(model, plain_cache, tokens, start=0)
    for padded_layer, plain_layer in zip(
        padded_cache.layers, plain_cache.layers
    ):
      if isinstance(padded_layer, modeling.NemoChonkGdpCacheLayer):
        # The two runs project different numbers of rows at once, so values
        # agree up to float rounding.
        np.testing.assert_allclose(
            padded_layer.conv_state.numpy(),
            plain_layer.conv_state.numpy(),
            rtol=1e-5,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            padded_layer.gdp_state.numpy(),
            plain_layer.gdp_state.numpy(),
            rtol=1e-5,
            atol=1e-6,
        )
      else:
        # Rows of real tokens match; later rows are overwritten before use.
        for name in ("keys", "values"):
          np.testing.assert_allclose(
              getattr(padded_layer, name)[:, :, :9].numpy(),
              getattr(plain_layer, name)[:, :, :9].numpy(),
              rtol=1e-5,
              atol=1e-6,
          )
        np.testing.assert_allclose(
            padded_layer.index_keys[:, :9].numpy(),
            plain_layer.index_keys[:, :9].numpy(),
            rtol=1e-5,
            atol=1e-6,
        )

  def test_truncated_model(self):
    cfg = extension_lib.load_nemochonk_config(
        self.fixture.directory, options={"block_indices": [0, 2]}
    )
    model = extension_lib.load_reference_model(self.fixture.directory, cfg)
    reference = NumpyReference(
        self.fixture.params, self.fixture.tensors, block_ids=[0, 2]
    )
    want = np.stack([reference.step(v) for v in self.tokens[:20]])
    cache = modeling.create_cache(cfg, cache_length=32)
    got = np.concatenate([
        run_chunk(model, cache, self.tokens[:12], start=0),
        run_chunk(model, cache, self.tokens[12:20], start=12),
    ])
    np.testing.assert_allclose(got, want, atol=1e-3)

  def test_decay_lower_bound(self):
    params = tiny_params()
    params["hybrid_layer_pattern"] = "M-M"
    params["n_layers"] = 3
    params["gdp"]["decay"]["lower_bound"] = 0.9
    params["dsa"]["sharing"] = "off,off,off"
    fixture = CheckpointFixture(params, seed=5)
    model = extension_lib.load_reference_model(fixture.directory)
    self.assertAlmostEqual(model.config.gdp_decay_min, 0.9)
    reference = NumpyReference(params, fixture.tensors)
    want = np.stack([reference.step(v) for v in self.tokens[:16]])
    cache = modeling.create_cache(model.config, cache_length=8)
    got = run_chunk(model, cache, self.tokens[:16], start=0)
    np.testing.assert_allclose(got, want, atol=1e-3)
    # The bound matters for this checkpoint.
    params_unbounded = copy.deepcopy(params)
    params_unbounded["gdp"]["decay"]["lower_bound"] = None
    unbounded = NumpyReference(params_unbounded, fixture.tensors)
    other = np.stack([unbounded.step(v) for v in self.tokens[:16]])
    self.assertGreater(np.abs(other - want).max(), 1e-2)


# ------------------------------------------------------------------------------
# Export hooks.
# ------------------------------------------------------------------------------


class _Artifacts:
  """Stand-in for the pipeline's source model artifacts."""

  def __init__(self, model_config, tokenizer=None):
    self.model_config = model_config
    self.tokenizer = tokenizer


class ExportHooksTest(parameterized.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.fixture = CheckpointFixture()
    cls.model = extension_lib.load_reference_model(cls.fixture.directory)

  def _export_config(self, **kwargs):
    return exportable_module_config.ExportableModuleConfig(
        model="unused", task="text_generation", use_v2=True, **kwargs
    )

  def test_export_defaults(self):
    defaults = extension_lib.NemoChonkExtension().get_export_defaults({})
    self.assertEqual(defaults.task, "text_generation")
    kwargs = dict(defaults.export_kwargs)
    self.assertEqual(tuple(kwargs["prefill_lengths"]), (128,))
    self.assertTrue(kwargs["prefill_logits"])
    self.assertTrue(kwargs["use_v2"])
    self.assertTrue(kwargs["delete_in_memory_params"])
    self.assertIsNone(kwargs["quantization_recipe"])
    self.assertFalse(kwargs["enable_gpu_dynamic_cache"])

  def test_update_export_config(self):
    ext = extension_lib.NemoChonkExtension()
    cfg = self.model.config
    # The extension's export defaults turn the GPU dynamic cache length off;
    # with composites on it would otherwise be enabled automatically.
    updated = ext.update_export_config(
        self._export_config(
            apply_gpu_composites=True,
            enable_gpu_dynamic_cache=False,
            prefill_logits=False,
        ),
        cfg,
    )
    self.assertEqual(updated.cache_implementation, "NemoChonkLiteRTLMCache")
    self.assertTrue(updated.prefill_logits)
    for bad in (
        {"split_cache": True},
        {"enable_dynamic_shape": True},
        {"enable_gpu_dynamic_prefill": True},
        {"enable_gpu_dynamic_cache": True},
        {"externalize_embedder": True},
        {"experimental_use_fp16": True},
        {"model_dtype": "bfloat16"},
    ):
      with self.assertRaisesRegex(ValueError, next(iter(bad)), msg=str(bad)):
        ext.update_export_config(self._export_config(**bad), cfg)

  def test_pipeline_config_resolves_expert_storage_from_options(self):
    ext = extension_lib.NemoChonkExtension()
    for options, storage in (
        ({}, "lut_records"),
        ({"moe_implementation": "decomposed"}, "fp32"),
        ({"expert_format": "int4"}, "int4"),
    ):
      cfg = ext.load_config(
          self.fixture.directory, self._export_config(extra_kwargs=options)
      )
      self.assertEqual(cfg.expert_storage, storage)
    cfg = ext.load_config(
        self.fixture.directory,
        self._export_config(
            extra_kwargs={"max_blocks": 2, "moe_implementation": "decomposed"}
        ),
    )
    self.assertEqual(cfg.num_hidden_layers, 2)
    with self.assertRaisesRegex(NotImplementedError, "externalize_experts"):
      ext.load_config(
          self.fixture.directory,
          self._export_config(extra_kwargs={"externalize_experts": False}),
      )

  def test_executor_metadata(self):
    cfg = self.model.config
    metadata = extension_lib.build_nemochonk_executor_metadata(
        _Artifacts(cfg), self._export_config(cache_length=384), None
    )
    self.assertIs(
        extension_lib.NemoChonkExtension().get_executor_metadata_builder(cfg),
        extension_lib.build_nemochonk_executor_metadata,
    )
    llm = metadata.llm_executor_metadata
    buffers = {b.prefill_input_name: b for b in llm.state_buffers}
    self.assertEqual(
        [b.prefill_input_name for b in llm.state_buffers],
        extension_lib.state_tensor_names(cfg),
    )
    self.assertEqual(
        list(buffers),
        [
            "kv_cache_c_0",
            "kv_cache_r_0",
            "kv_cache_c_1",
            "kv_cache_r_1",
            "kv_cache_k_2",
            "kv_cache_v_2",
            "kv_cache_ik_2",
            "kv_cache_c_3",
            "kv_cache_r_3",
        ],
    )
    state_buffer = executor_metadata_pb2.StateBuffer
    for name, buffer in buffers.items():
      self.assertEqual(buffer.prefill_output_name, name)
      self.assertEqual(buffer.decode_input_name, name)
      self.assertEqual(buffer.decode_output_name, name)
    for name in ("kv_cache_c_0", "kv_cache_r_3"):
      self.assertEqual(buffers[name].type, state_buffer.TYPE_LINEAR_ATTENTION)
      self.assertFalse(buffers[name].HasField("sequence_axis"))
    for name, buffer_type, axis in (
        ("kv_cache_k_2", state_buffer.TYPE_GLOBAL_KEY_CACHE, 2),
        ("kv_cache_v_2", state_buffer.TYPE_GLOBAL_VALUE_CACHE, 2),
        ("kv_cache_ik_2", state_buffer.TYPE_GLOBAL_KEY_CACHE, 1),
    ):
      self.assertEqual(buffers[name].type, buffer_type)
      self.assertEqual(buffers[name].sequence_axis, axis)
      self.assertEqual(buffers[name].maximum_sequence_length, 384)
    self.assertEqual(
        llm.attention_mask_settings.attention_mask_type,
        executor_metadata_pb2.ATTENTION_MASK_TYPE_CAUSAL,
    )
    self.assertEqual(llm.max_history_size, 0)
    # The state tensors of the cache have the documented layouts.
    cache = modeling.create_cache(cfg, cache_length=384)
    flat, (names, _) = modeling._flatten_cache(cache)
    shapes = {f"kv_cache_{n}": tuple(t.shape) for n, t in zip(names, flat)}
    self.assertEqual(shapes["kv_cache_c_0"], (1, 3, cfg.gdp_conv_channels))
    self.assertEqual(shapes["kv_cache_r_0"], (1, 2, 8, 16))
    self.assertEqual(shapes["kv_cache_k_2"], (1, 1, 384, 16))
    self.assertEqual(shapes["kv_cache_v_2"], (1, 1, 384, 16))
    self.assertEqual(shapes["kv_cache_ik_2"], (1, 384, 16))
    self.assertCountEqual(shapes, buffers)

  def test_llm_metadata_tokens_come_from_the_tokenizer(self):
    ext = extension_lib.NemoChonkExtension()
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_file=_write_tokenizer_json(new_tmpdir()),
        **tekken_tokenizer.build_tokenizer_config(tiny_tekken()),
    )
    metadata = llm_metadata_pb2.LlmMetadata()
    metadata.stop_tokens.add().token_str = "stale"
    metadata.stop_tokens.add().token_str = ".stale"
    ext.build_llm_metadata(
        _Artifacts(self.model.config, tokenizer), None, None, metadata
    )
    self.assertEqual(metadata.start_token.token_str, "<s>")
    self.assertEqual([t.token_str for t in metadata.stop_tokens], ["</s>"])
    self.assertEqual(metadata.pad_token.token_str, "<pad>")
    model_type = ext.get_llm_model_type_proto(self.model.config, None)
    self.assertTrue(model_type.HasField("generic_model"))

  def test_patch_swaps_and_restores_the_lowering_points(self):
    model = self.model
    ext = extension_lib.NemoChonkExtension()
    original = model.ops
    config = self._export_config(
        apply_gpu_composites=True,
        extra_kwargs={"moe_implementation": "decomposed"},
    )
    with ext.patch_model(model, config):
      self.assertIsInstance(model.ops, patch.ExportOps)
      self.assertTrue(model.ops.composites)
      self.assertTrue(model.ops.short_conv_composite)
      self.assertEqual(model.ops.moe_implementation, "decomposed")
    self.assertIs(model.ops, original)
    with self.assertRaises(RuntimeError):
      with ext.patch_model(model, self._export_config()):
        composites = model.ops.composites
        short_conv_composite = model.ops.short_conv_composite
        raise RuntimeError("tracing failed")
    self.assertFalse(composites)
    self.assertFalse(short_conv_composite)
    self.assertIs(model.ops, original)
    with self.assertRaises(ValueError):
      patch.ExportOps(composites=True, moe_implementation="gather")

  @parameterized.parameters(1, 8, 16)
  def test_dsa_cache_layer_writes_token_major_updates(self, num_tokens):
    cfg = self.model.config
    hkv, dh, cache_length, start = cfg.n_kv_heads, cfg.head_dim, 40, 5
    rng = np.random.default_rng(num_tokens)
    random = lambda *shape: torch.from_numpy(
        rng.standard_normal(shape).astype(np.float32)
    )
    old_keys = random(1, hkv, cache_length, dh)
    old_values = random(1, hkv, cache_length, dh)
    new_keys = random(1, hkv, num_tokens, dh)
    new_values = random(1, hkv, num_tokens, dh)
    want_keys, want_values = old_keys.clone(), old_values.clone()
    want_keys[:, :, start : start + num_tokens] = new_keys
    want_values[:, :, start : start + num_tokens] = new_values

    emitted = []
    cache_update = modeling.gpu_cache_update.cache_update

    def recording_cache_update(*args, **kwargs):
      emitted.append((args, kwargs))
      return cache_update(*args, **kwargs)

    for composites in (False, True):
      layer = modeling.NemoChonkDsaCacheLayer(
          old_keys.clone(),
          old_values.clone(),
          torch.zeros((1, cache_length, cfg.dsa_index_dim)),
      )
      runtime_args = {
          "cache_position": torch.arange(
              start, start + num_tokens, dtype=torch.int32
          )
      }
      if composites:
        runtime_args["apply_gpu_composites"] = True
        runtime_args["param_tensor"] = torch.ones(
            (1, 1, 1, 7), dtype=torch.int32
        )
      layer.set_cache_runtime_args(runtime_args)
      with mock.patch.object(
          modeling.gpu_cache_update, "cache_update", recording_cache_update
      ):
        keys, values = layer.update(new_keys, new_values)
      self.assertIs(keys, layer.keys)
      self.assertIs(values, layer.values)
      np.testing.assert_array_equal(keys.numpy(), want_keys.numpy())
      np.testing.assert_array_equal(values.numpy(), want_values.numpy())

    # Only the composite write goes through the layer's own call, with both
    # updates token-major and every layout stated.
    self.assertLen(emitted, 1)
    args, kwargs = emitted[0]
    self.assertEqual(tuple(args[0].shape), (1, hkv, num_tokens, dh))
    self.assertEqual(tuple(args[1].shape), (1, hkv, num_tokens, dh))
    for name in ("k_ts_idx", "v_ts_idx", "k_update_ts_idx", "v_update_ts_idx"):
      self.assertEqual(kwargs[name], 2, name)
    for name in ("indices_k", "indices_v"):
      self.assertEqual(kwargs[name].tolist(), [0, 0, start, 0])
    self.assertEqual(
        (kwargs["kv_heads"], kwargs["cache_len"], kwargs["head_size"]),
        (hkv, cache_length, dh),
    )

  def test_cache_pytree_round_trips_with_keys(self):
    cache = modeling.create_cache(self.model.config, cache_length=12)
    # Both flatten functions return the same context.
    self.assertEqual(
        modeling._flatten_cache_with_keys(cache)[1],
        modeling._flatten_cache(cache)[1],
    )
    leaves, context = pytree.tree_flatten(cache)
    keyed, keyed_context = pytree.tree_flatten_with_path(cache)
    self.assertEqual(keyed_context, context)
    self.assertEqual(
        [path[0].key for path, _ in keyed],
        [
            name[len("kv_cache_") :]
            for name in extension_lib.state_tensor_names(self.model.config)
        ],
    )
    for (_, keyed_leaf), leaf in zip(keyed, leaves, strict=True):
      self.assertIs(keyed_leaf, leaf)
    rebuilt = pytree.tree_unflatten([leaf for _, leaf in keyed], keyed_context)
    self.assertIsInstance(rebuilt, modeling.NemoChonkLiteRTLMCache)
    self.assertEqual(
        [type(layer) for layer in rebuilt.layers],
        [type(layer) for layer in cache.layers],
    )

  @parameterized.parameters(True, False)
  def test_export_lowering_points_compute_the_reference_math(self, composites):
    model = self.model
    rng = np.random.default_rng(21)
    tokens = [int(v) for v in rng.integers(0, _TINY_VOCAB, size=21)]

    def run():
      cache = modeling.create_cache(model.config, cache_length=40)
      return np.concatenate([
          run_chunk(model, cache, tokens[:12] + [0] * 4, start=0, num_valid=12)[
              :12
          ],
          run_chunk(model, cache, tokens[12:20], start=12),
          run_chunk(model, cache, tokens[20:], start=20),
      ])

    want = run()
    original = model.ops
    model.ops = patch.ExportOps(
        composites=composites, moe_implementation="decomposed"
    )
    try:
      got = run()
    finally:
      model.ops = original
    np.testing.assert_allclose(got, want, atol=1e-4)


# ------------------------------------------------------------------------------
# Converter V2 export and CPU parity.
# ------------------------------------------------------------------------------


def _write_tokenizer_json(directory: str, vocab_size: int = _TINY_VOCAB) -> str:
  path = os.path.join(directory, "tokenizer.json")
  with open(path, "w", encoding="utf-8") as f:
    json.dump(
        tekken_tokenizer.convert_tekken_dict_to_hf(tiny_tekken(vocab_size)),
        f,
        ensure_ascii=False,
    )
  return path


def stage_view(params: dict[str, Any]) -> str:
  """Writes the HF-style view the export pipeline loads the config from."""
  view = os.path.join(new_tmpdir(), "hf_view")
  os.makedirs(view)
  tekken = tiny_tekken(params["vocab_size"])
  staged = {"model_type": "nemochonk", **params}
  staged["mistral_quantization"] = staged.pop("quantization")
  staged.update(tekken_tokenizer.special_token_ids(tekken))
  with open(os.path.join(view, "config.json"), "w") as f:
    json.dump(staged, f)
  _write_tokenizer_json(view, params["vocab_size"])
  with open(os.path.join(view, "tokenizer_config.json"), "w") as f:
    json.dump(tekken_tokenizer.build_tokenizer_config(tekken), f)
  return view


def export_fixture(fixture, **kwargs):
  """Exports a fixture checkpoint; returns `(plan, output_dir)`."""
  view = stage_view(fixture.params)
  output_dir = os.path.join(new_tmpdir(), "export")
  call = dict(
      model=view,
      output_dir=output_dir,
      task="text_generation",
      target="cpu_gpu",
      model_extension=extension_lib.NemoChonkExtension(),
      weights_dir=fixture.directory,
      keep_temporary_files=True,
      bundle_litert_lm=True,
      tokenizer_path_override=os.path.join(view, "tokenizer.json"),
      litert_lm_llm_metadata_override="none",
  )
  call.update(kwargs)
  return export_pkg.export(**call), output_dir


class TfliteRunner:
  """Runs the signatures of an exported graph the way the runtime does."""

  def __init__(self, tflite_path: str):
    self.interpreter = tfl_interpreter.Interpreter(
        model_path=tflite_path,
        experimental_op_resolver_type=(
            tfl_interpreter.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
        ),
    )
    self.states = {}

  def signatures(self) -> list[str]:
    return sorted(self.interpreter.get_signature_list())

  def run(
      self, signature: str, tokens, start: int, num_valid=None
  ) -> np.ndarray:
    """Feeds one chunk; states are carried between calls by tensor name."""
    runner = self.interpreter.get_signature_runner(signature)
    length = len(tokens)
    if num_valid is None:
      num_valid = length
    feed = {}
    for name, detail in runner.get_input_details().items():
      shape, dtype = tuple(detail["shape"]), detail["dtype"]
      if name == "tokens":
        value = np.array([list(tokens)], dtype=dtype)
      elif name == "input_pos":
        value = np.array(
            [start + i if i < num_valid else 0 for i in range(length)],
            dtype=dtype,
        )
      elif name == "param_tensor":
        value = np.zeros(shape, dtype=dtype)
        value.reshape(-1)[:2] = (start, start + num_valid)
      elif name == "mask":
        value = np.zeros(shape, dtype=dtype)
      else:
        assert name.startswith("kv_cache_"), name
        value = self.states.get(name, np.zeros(shape, dtype=dtype))
      assert value.shape == shape, (name, value.shape, shape)
      feed[name] = value
    outputs = runner(**feed)
    for name, value in outputs.items():
      if name != "logits":
        self.states[name] = np.array(value)
    return np.array(outputs["logits"])


_TOKEN_MAJOR_CACHE_UPDATE_LAYOUT = {
    "k_cache_ts_idx": 2,
    "v_cache_ts_idx": 2,
    "k_update_ts_idx": 2,
    "v_update_ts_idx": 2,
}


def _cache_update_ops(
    model_t, signature
) -> list[tuple[dict[str, Any], list[list[int]], list[list[int]]]]:
  """`(attributes, operand shapes, result shapes)` of each `odml.cache_update`."""
  sig = next(
      s for s in model_t.signatureDefs if s.signatureKey == signature.encode()
  )
  tensors = model_t.subgraphs[sig.subgraphIndex].tensors
  shapes = lambda indices: [[int(d) for d in tensors[i].shape] for i in indices]
  return [
      (
          verify.composite_attrs(marker.op),
          shapes(marker.op.inputs),
          shapes(marker.op.outputs),
      )
      for marker in verify.marker_ops(model_t, signature)
      if marker.name == "odml.cache_update"
  ]


def _marker_counts(model_t, signature) -> dict[str, int]:
  counts = {}
  for marker in verify.marker_ops(model_t, signature):
    counts[marker.name] = counts.get(marker.name, 0) + 1
  return counts


class ExportParityTest(parameterized.TestCase):
  """Composites on, routed experts as a dense decomposition: runs on CPU."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.fixture = CheckpointFixture()
    cls.plan, cls.output_dir = export_fixture(
        cls.fixture,
        prefill_lengths=[128],
        cache_length=384,
        moe_implementation="decomposed",
    )
    cls.tflite_path = cls.plan.artifacts.prefill_decode_model_path
    cls.model_t = verify.load_model(cls.tflite_path)
    cls.cfg = extension_lib.load_nemochonk_config(cls.fixture.directory)

  def _check_plan_and_bundle(self):
    kwargs = self.plan.export_kwargs
    self.assertEqual(self.plan.model_type, "nemochonk")
    self.assertEqual(self.plan.task, "text_generation")
    self.assertTrue(kwargs["apply_gpu_composites"])
    self.assertTrue(kwargs["use_v2"])
    self.assertIsNone(kwargs["quantization_recipe"])
    bundle = self.plan.artifacts.litert_lm_model_path
    self.assertEqual(bundle, os.path.join(self.output_dir, "model.litertlm"))
    self.assertGreater(os.path.getsize(bundle), 0)

  def _check_graph_structure(self):
    self.assertCountEqual(
        verify.signature_keys(self.model_t), ["decode", "prefill_128"]
    )
    self.assertEqual(
        verify.check_graph(
            self.model_t,
            self.cfg,
            moe_implementation="decomposed",
            prefill_lengths=[128],
        ),
        [],
    )
    for signature in ("decode", "prefill_128"):
      self.assertEqual(
          _marker_counts(self.model_t, signature),
          {
              "odml.wide_residual_read": 10,
              "odml.wide_residual_write": 7,
              "odml.gdp3_block": 3,
              "odml.short_conv_step": 3,
              "odml.dsa_indexer": 1,
              "odml.dsa_sparse_attention": 1,
              "odml.cache_update": 1,
              "odml.clamped_relu_square": 3,
              "odml.rms_norm": 2,
              "TOPK_V2": 2,
          },
      )
      tokens = 1 if signature == "decode" else 128
      self.assertEqual(
          _cache_update_ops(self.model_t, signature),
          [(
              {
                  "kv_cache_batch_size": 1,
                  "cache_size": 384,
                  "head_size": 16,
                  **_TOKEN_MAJOR_CACHE_UPDATE_LAYOUT,
              },
              [
                  [1, 1, tokens, 16],
                  [1, 1, tokens, 16],
                  [1, 1, 1, 7],
                  [1, 1, 384, 16],
                  [1, 1, 384, 16],
                  [4],
                  [4],
              ],
              [[1, 1, 384, 16], [1, 1, 384, 16]],
          )],
      )
      names = [m.name for m in verify.marker_ops(self.model_t, signature)]
      self.assertEqual(
          names,
          verify.expected_skeleton(self.cfg, moe_implementation="decomposed"),
      )
      # In both MoE blocks the router comes right after the shortcut read and
      # before the block's mixer.
      for topk_position in (i for i, n in enumerate(names) if n == "TOPK_V2"):
        self.assertEqual(names[topk_position - 1], "odml.wide_residual_read")
        self.assertEqual(names[topk_position + 1], "odml.wide_residual_read")
        self.assertIn(
            names[topk_position + 2],
            ("odml.short_conv_step", "odml.dsa_indexer"),
        )

  def _check_verifier_reports_a_wrong_graph(self):
    check = lambda cfg, **kw: verify.check_graph(
        self.model_t, cfg, moe_implementation="decomposed", **kw
    )
    self.assertNotEmpty(check(self.cfg, prefill_lengths=[64]))
    self.assertNotEmpty(
        verify.check_graph(
            self.model_t, self.cfg, moe_implementation="custom_op"
        )
    )
    params = tiny_params()
    params["squared_relu_tanh_clamp_scale"] = 3.0
    problems = check(config_lib.NemoChonkConfig.from_params(params))
    self.assertTrue(any("clamp_scale" in p for p in problems), problems)
    params = tiny_params()
    params["gdp"]["num_householder"] = 2
    problems = check(config_lib.NemoChonkConfig.from_params(params))
    self.assertTrue(any("num_householder" in p for p in problems), problems)
    truncated = extension_lib.load_nemochonk_config(
        self.fixture.directory, options={"max_blocks": 3}
    )
    self.assertTrue(any("marker" in p for p in check(truncated)))
    # A cache update that does not state its layouts, or whose value update is
    # depth-major, is reported.
    legacy = verify.load_model(self.tflite_path)
    sig = next(
        s for s in legacy.signatureDefs if s.signatureKey == b"prefill_128"
    )
    (update,) = [
        m
        for m in verify.marker_ops(legacy, "prefill_128")
        if m.name == "odml.cache_update"
    ]
    attrs = verify.composite_attrs(update.op)
    for name in _TOKEN_MAJOR_CACHE_UPDATE_LAYOUT:
      del attrs[name]
    update.op.builtinOptions2.compositeAttributes = list(
        flexbuffers.Dumps(attrs)
    )
    value_update = legacy.subgraphs[sig.subgraphIndex].tensors[
        update.op.inputs[1]
    ]
    self.assertEqual([int(d) for d in value_update.shape], [1, 1, 128, 16])
    value_update.shape = [1, 1, 16, 128]
    problems = verify.check_signature(
        legacy, "prefill_128", self.cfg, moe_implementation="decomposed"
    )
    for name in _TOKEN_MAJOR_CACHE_UPDATE_LAYOUT:
      self.assertTrue(
          any(f"attribute '{name}' is missing" in p for p in problems), problems
      )
    self.assertTrue(
        any(
            "odml.cache_update" in p
            and "operand 1 has shape [1, 1, 16, 128]" in p
            for p in problems
        ),
        problems,
    )
    # Moving the router of the last block behind its mixer is reported.
    moved = verify.load_model(self.tflite_path)
    sig = next(s for s in moved.signatureDefs if s.signatureKey == b"decode")
    operators = moved.subgraphs[sig.subgraphIndex].operators
    markers = verify.marker_ops(moved, "decode")
    router = [m for m in markers if m.name == "TOPK_V2"][-1]
    mixer = [m for m in markers if m.name == "odml.gdp3_block"][-1]
    self.assertLess(router.op_index, mixer.op_index)
    operators.insert(mixer.op_index, operators.pop(router.op_index))
    self.assertNotEmpty(
        verify.check_signature(
            moved, "decode", self.cfg, moe_implementation="decomposed"
        )
    )

  def _check_cpu_logits_match_the_reference_model(self):
    rng = np.random.default_rng(31)
    tokens = [int(v) for v in rng.integers(0, _TINY_VOCAB, size=173)]
    pad = self.cfg.pad_token_id or 0

    # Reference: the eager model, fed the same chunks.
    model = extension_lib.load_reference_model(self.fixture.directory)
    cache = modeling.create_cache(model.config, cache_length=384)
    reference = [run_chunk(model, cache, tokens[:128], start=0)]
    padded = tokens[128:165] + [pad] * (128 - 37)
    reference.append(
        run_chunk(model, cache, padded, start=128, num_valid=37)[:37]
    )
    for i in range(165, 173):
      reference.append(run_chunk(model, cache, tokens[i : i + 1], start=i))
    reference = np.concatenate(reference)

    runner = TfliteRunner(self.tflite_path)
    self.assertEqual(runner.signatures(), ["decode", "prefill_128"])
    compared = []
    logits = runner.run("prefill_128", tokens[:128], start=0)
    self.assertEqual(logits.dtype, np.float32)
    self.assertEqual(logits.shape, (1, 1, _TINY_VOCAB))
    compared.append((127, logits[0, 0]))
    # The logits of a padded chunk belong to a padding row and are not used.
    runner.run("prefill_128", padded, start=128, num_valid=37)
    for i in range(165, 173):
      logits = runner.run("decode", tokens[i : i + 1], start=i)
      self.assertEqual(logits.shape, (1, 1, _TINY_VOCAB))
      compared.append((i, logits[0, 0]))
    self.assertLen(compared, 9)
    logging.info(
        "CPU parity: max_abs_diff=%.3e over %d compared steps.",
        max(np.abs(got - reference[index]).max() for index, got in compared),
        len(compared),
    )
    for index, got in compared:
      want = reference[index]
      self.assertLess(np.abs(got - want).max(), 1e-2, f"token {index}")
      self.assertEqual(int(got.argmax()), int(want.argmax()), f"token {index}")
    # The states the runtime carries are the documented ones.
    self.assertCountEqual(
        runner.states, extension_lib.state_tensor_names(self.cfg)
    )

  def test_decomposed_export(self):
    # One test method, so that the export of this class runs in one shard.
    for check in (
        self._check_plan_and_bundle,
        self._check_graph_structure,
        self._check_verifier_reports_a_wrong_graph,
        self._check_cpu_logits_match_the_reference_model,
    ):
      with self.subTest(check=check.__name__):
        check()


class TruncatedExportTest(parameterized.TestCase):
  """A truncated model exported without composites still runs and matches."""

  def test_no_composites_truncated_export(self):
    fixture = CheckpointFixture()
    plan, _ = export_fixture(
        fixture,
        prefill_lengths=[8],
        cache_length=32,
        moe_implementation="decomposed",
        block_indices="0,2",
        apply_gpu_composites=False,
        bundle_litert_lm=False,
    )
    cfg = extension_lib.load_nemochonk_config(
        fixture.directory, options={"block_indices": [0, 2]}
    )
    tflite_path = plan.artifacts.prefill_decode_model_path
    self.assertEqual(
        verify.check_graph(
            tflite_path,
            cfg,
            moe_implementation="decomposed",
            composites=False,
            prefill_lengths=[8],
        ),
        [],
    )
    rng = np.random.default_rng(41)
    tokens = [int(v) for v in rng.integers(0, _TINY_VOCAB, size=18)]
    model = extension_lib.load_reference_model(fixture.directory, cfg)
    cache = modeling.create_cache(cfg, cache_length=32)
    reference = np.concatenate([
        run_chunk(model, cache, tokens[:8], start=0),
        run_chunk(model, cache, tokens[8:13] + [0] * 3, start=8, num_valid=5)[
            :5
        ],
        *[
            run_chunk(model, cache, tokens[i : i + 1], start=i)
            for i in range(13, 18)
        ],
    ])
    runner = TfliteRunner(tflite_path)
    got = runner.run("prefill_8", tokens[:8], start=0)[0, 0]
    self.assertLess(np.abs(got - reference[7]).max(), 1e-2)
    runner.run("prefill_8", tokens[8:13] + [0] * 3, start=8, num_valid=5)
    for i in range(13, 18):
      got = runner.run("decode", tokens[i : i + 1], start=i)[0, 0]
      self.assertLess(np.abs(got - reference[i]).max(), 1e-2, f"token {i}")
      self.assertEqual(int(got.argmax()), int(reference[i].argmax()))
    self.assertCountEqual(
        runner.states,
        [
            "kv_cache_c_0",
            "kv_cache_r_0",
            "kv_cache_k_1",
            "kv_cache_v_1",
            "kv_cache_ik_1",
        ],
    )

  def test_prefill_length_equal_to_the_head_dim(self):
    # With as many tokens as head dimensions the key and value updates are
    # square, so only the stated layouts say which axis is the sequence.
    fixture = CheckpointFixture()
    plan, _ = export_fixture(
        fixture,
        prefill_lengths=[16],
        cache_length=48,
        moe_implementation="decomposed",
        block_indices="2",
        bundle_litert_lm=False,
    )
    cfg = extension_lib.load_nemochonk_config(
        fixture.directory, options={"block_indices": [2]}
    )
    self.assertEqual(cfg.head_dim, 16)
    tflite_path = plan.artifacts.prefill_decode_model_path
    model_t = verify.load_model(tflite_path)
    self.assertEqual(
        verify.check_graph(
            model_t, cfg, moe_implementation="decomposed", prefill_lengths=[16]
        ),
        [],
    )
    for signature, tokens in (("decode", 1), ("prefill_16", 16)):
      ((attrs, operands, results),) = _cache_update_ops(model_t, signature)
      self.assertEqual(
          attrs,
          {
              "kv_cache_batch_size": 1,
              "cache_size": 48,
              "head_size": 16,
              **_TOKEN_MAJOR_CACHE_UPDATE_LAYOUT,
          },
      )
      self.assertEqual(operands[:2], [[1, 1, tokens, 16]] * 2)
      self.assertEqual(operands[3:5], [[1, 1, 48, 16]] * 2)
      self.assertEqual(results, [[1, 1, 48, 16]] * 2)

    rng = np.random.default_rng(43)
    tokens = [int(v) for v in rng.integers(0, _TINY_VOCAB, size=26)]
    model = extension_lib.load_reference_model(fixture.directory, cfg)
    cache = modeling.create_cache(cfg, cache_length=48)
    reference = np.concatenate([
        run_chunk(model, cache, tokens[:16], start=0),
        run_chunk(
            model, cache, tokens[16:21] + [0] * 11, start=16, num_valid=5
        )[:5],
        *[
            run_chunk(model, cache, tokens[i : i + 1], start=i)
            for i in range(21, 26)
        ],
    ])
    runner = TfliteRunner(tflite_path)
    got = runner.run("prefill_16", tokens[:16], start=0)[0, 0]
    self.assertLess(np.abs(got - reference[15]).max(), 1e-2)
    runner.run("prefill_16", tokens[16:21] + [0] * 11, start=16, num_valid=5)
    for i in range(21, 26):
      got = runner.run("decode", tokens[i : i + 1], start=i)[0, 0]
      self.assertLess(np.abs(got - reference[i]).max(), 1e-2, f"token {i}")
      self.assertEqual(int(got.argmax()), int(reference[i].argmax()))
    # The caches hold the eager model's rows, token-major.
    layer = cache.layers[0]
    for name, want in (
        ("kv_cache_k_0", layer.keys),
        ("kv_cache_v_0", layer.values),
    ):
      np.testing.assert_allclose(
          runner.states[name][:, :, :26], want.numpy()[:, :, :26], atol=1e-4
      )


# ------------------------------------------------------------------------------
# Routed-expert custom op and record bank.
# ------------------------------------------------------------------------------


def read_llm_metadata(litertlm_path: str) -> llm_metadata_pb2.LlmMetadata:
  """Parses the LlmMetadata section of a bundle."""
  (section,) = [
      s
      for s in verify.read_sections(litertlm_path)
      if s.data_type == "LlmMetadataProto"
  ]
  with open(litertlm_path, "rb") as f:
    f.seek(section.begin)
    return llm_metadata_pb2.LlmMetadata.FromString(
        f.read(section.end - section.begin)
    )


def fixture_record(
    tensors: dict[str, np.ndarray], layer: int, expert: int
) -> bytes:
  """The record of one expert: its four packed tensors, as stored."""
  prefix = f"layers.{layer}.experts.{expert}"
  return b"".join(
      tensors[f"{prefix}.{name}"].tobytes()
      for name in (
          "w1.weight",
          "w1.weight_scale",
          "w2.weight",
          "w2.weight_scale",
      )
  )


def fixture_records(
    tensors: dict[str, np.ndarray], layer: int, cfg
) -> torch.Tensor:
  """All records of a MoE layer as the `[E, stride]` bank operand."""
  layout = patch.record_layout(cfg.moe_hidden_dim, cfg.moe_latent_dim)
  rows = []
  for expert in range(cfg.moe_num_experts):
    record = fixture_record(tensors, layer, expert)
    rows.append(record + bytes(layout.stride - len(record)))
  return torch.frombuffer(bytearray(b"".join(rows)), dtype=torch.uint8).reshape(
      cfg.moe_num_experts, layout.stride
  )


class RoutedExpertOpTest(parameterized.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.fixture = CheckpointFixture()
    cls.cfg = extension_lib.load_nemochonk_config(cls.fixture.directory)

  def test_record_layout(self):
    layout = patch.record_layout(128, 64)
    self.assertEqual(layout.payload, 8704)
    self.assertEqual(layout.stride, 12288)
    self.assertEqual(
        (
            layout.up_codes_offset,
            layout.up_scales_offset,
            layout.down_codes_offset,
            layout.down_scales_offset,
        ),
        (0, 4096, 4352, 8448),
    )
    for hidden, latent in ((32, 32), (64, 96), (256, 128), (96, 480)):
      layout = patch.record_layout(hidden, latent)
      self.assertEqual(layout.payload, 17 * hidden * latent // 16)
      self.assertEqual(layout.stride % 4096, 0)
      self.assertGreaterEqual(layout.stride, layout.payload)
      self.assertLess(layout.stride - layout.payload, 4096)
      self.assertEqual(
          layout.down_scales_offset + latent * hidden // 32, layout.payload
      )
    # A payload that is already aligned gets no padding.
    self.assertEqual(patch.record_layout(256, 256).stride, 17 * 4096)
    for bad in ((100, 64), (128, 48), (0, 64), (64, -32)):
      with self.assertRaises(ValueError):
        patch.record_layout(*bad)

  def test_record_bytes_decode_to_the_checkpoint_experts(self):
    cfg, t = self.cfg, self.fixture.tensors
    layout = patch.record_layout(cfg.moe_hidden_dim, cfg.moe_latent_dim)
    records = fixture_records(t, 3, cfg)
    up, down = patch.decode_records(records, layout)
    self.assertEqual(tuple(up.shape), (16, 128, 64))
    self.assertEqual(tuple(down.shape), (16, 64, 128))
    for expert in (0, 5, 15):
      w1 = f"layers.3.experts.{expert}.w1.weight"
      w2 = f"layers.3.experts.{expert}.w2.weight"
      np.testing.assert_array_equal(
          up[expert].numpy(),
          decode_mxfp4_np(t[w1], t[f"{w1}_scale"]).astype(np.float32),
      )
      np.testing.assert_array_equal(
          down[expert].numpy(),
          decode_mxfp4_np(t[w2], t[f"{w2}_scale"]).astype(np.float32),
      )

  def test_eager_kernels_match_the_gather_reference(self):
    cfg, t = self.cfg, self.fixture.tensors
    rng = np.random.default_rng(51)
    tokens, top_k, experts = 7, cfg.moe_top_k, cfg.moe_num_experts
    src = torch.tensor(
        rng.standard_normal((1, tokens, 64)), dtype=torch.float32
    )
    weights = torch.tensor(rng.random((1, tokens, top_k)), dtype=torch.float32)
    indices = torch.tensor(
        np.stack([rng.permutation(experts)[:top_k] for _ in range(tokens)])[
            None
        ],
        dtype=torch.int32,
    )
    records = fixture_records(t, 3, cfg)
    up, down = patch.decode_records(
        records, patch.record_layout(cfg.moe_hidden_dim, cfg.moe_latent_dim)
    )
    want = modeling.routed_experts_gather(
        src, weights, indices, up, down, clamp_scale=cfg.clamp_scale
    )
    self.assertGreater(want.abs().max().item(), 0.1)
    from_records = patch.moe_lut_records(
        src,
        weights,
        indices,
        records,
        torch.ones((2, experts)),
        num_experts=experts,
        num_active_experts=top_k,
        model_dim=64,
        hidden_dim=128,
        clamp_scale=cfg.clamp_scale,
        bank_index=0,
        block_index=2,
    )
    np.testing.assert_allclose(from_records.numpy(), want.numpy(), rtol=1e-6)
    from_floats = patch.moe_fp32(
        src,
        weights,
        indices,
        up,
        down,
        num_active_experts=top_k,
        clamp_scale=cfg.clamp_scale,
    )
    np.testing.assert_allclose(from_floats.numpy(), want.numpy(), rtol=1e-6)
    dense = modeling.routed_experts_dense(
        src, weights, indices, up, down, clamp_scale=cfg.clamp_scale
    )
    np.testing.assert_allclose(
        dense.numpy(),
        want.numpy(),
        rtol=1e-4,
        atol=1e-4 * want.abs().max().item(),
    )
    # Per-expert tensor scales multiply the decoded matrices.
    scales = torch.ones((2, experts))
    scales[0] = 0.5
    scales[1] = 3.0
    scaled = patch.moe_lut_records(
        src,
        weights,
        indices,
        records,
        scales,
        num_experts=experts,
        num_active_experts=top_k,
        model_dim=64,
        hidden_dim=128,
        clamp_scale=cfg.clamp_scale,
        bank_index=0,
        block_index=2,
    )
    want_scaled = modeling.routed_experts_gather(
        src, weights, indices, up * 0.5, down * 3.0, clamp_scale=cfg.clamp_scale
    )
    np.testing.assert_allclose(scaled.numpy(), want_scaled.numpy(), rtol=1e-6)
    # The conversion-time placeholder cannot be evaluated.
    with self.assertRaisesRegex(RuntimeError, "placeholder"):
      patch.moe_lut_records(
          src,
          weights,
          indices,
          torch.zeros((experts, 1), dtype=torch.uint8),
          torch.ones((2, experts)),
          num_experts=experts,
          num_active_experts=top_k,
          model_dim=64,
          hidden_dim=128,
          clamp_scale=cfg.clamp_scale,
          bank_index=0,
          block_index=2,
      )

  def test_option_map(self):
    options = patch.lut_records_moe_options(
        num_experts=16,
        num_active_experts=4,
        model_dim=64,
        hidden_dim=128,
        clamp_scale=2.0,
        bank_index=1,
        block_index=3,
    )
    decoded = flexbuffers.Loads(patch.moe_custom_options(**options))
    self.assertEqual(
        decoded,
        {
            "num_experts": 16,
            "num_active_experts": 4,
            "model_dim": 64,
            "hidden_dim": 128,
            "weight_type": "lut_records",
            "activation": "relu_square",
            "is_gated": False,
            "clamp_scale": 2.0,
            "renormalized_top_weights": True,
            "records_format": "odml.lut_moe_records.v1",
            "code_bits": 4,
            "block_size": 32,
            "code_lut": "e2m1",
            "scale_lut": "ue8m0",
            "expert_stride": 12288,
            "record_payload_bytes": 8704,
            "up_codes_offset": 0,
            "up_scales_offset": 4096,
            "down_codes_offset": 4352,
            "down_scales_offset": 8448,
            "bank_index": 1,
            "block_index": 3,
        },
    )
    fp32 = patch.fp32_moe_options(
        num_experts=16,
        num_active_experts=4,
        model_dim=64,
        hidden_dim=128,
        clamp_scale=2.0,
    )
    self.assertEqual(fp32["weight_type"], "fp32")
    self.assertNotIn("records_format", fp32)

  def test_eager_model_on_real_records_matches_the_reference_model(self):
    cfg = extension_lib.load_nemochonk_config(
        self.fixture.directory, options={"moe_implementation": "custom_op"}
    )
    self.assertEqual(cfg.expert_storage, "lut_records")
    model = extension_lib.load_eager_model(self.fixture.directory, cfg)
    reference = extension_lib.load_reference_model(self.fixture.directory)
    self.assertEmpty(
        [n for n, _ in model.named_parameters() if ".experts." in n]
    )
    experts = [b.moe.experts for b in model.model.blocks if b.moe is not None]
    self.assertEqual([e.bank_index for e in experts], [0, 1])
    self.assertEqual([e.block_index for e in experts], [2, 3])
    for module in experts:
      self.assertEqual(tuple(module.records.shape), (16, 1))
      self.assertEqual(tuple(module.tensor_scales.shape), (2, 16))
    model.ops = patch.ExportOps(
        composites=False, moe_implementation="custom_op"
    )
    rng = np.random.default_rng(52)
    tokens = [int(v) for v in rng.integers(0, _TINY_VOCAB, size=14)]
    with self.assertRaisesRegex(RuntimeError, "placeholder"):
      run_chunk(model, modeling.create_cache(cfg, 20), tokens[:2], start=0)
    # Attach the real records of each MoE layer (checkpoint layers 3 and 5).
    for module, layer in zip(experts, (3, 5)):
      module.records = fixture_records(self.fixture.tensors, layer, cfg)

    def run(m):
      cache = modeling.create_cache(m.config, cache_length=20)
      return np.concatenate([
          run_chunk(m, cache, tokens[:9], start=0),
          run_chunk(m, cache, tokens[9:], start=9),
      ])

    np.testing.assert_allclose(run(model), run(reference), atol=1e-4)


class DeployExportTest(parameterized.TestCase):
  """The deploy graph: `moe` custom ops over the external record bank."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.fixture = CheckpointFixture()
    cls.output_dir = os.path.join(new_tmpdir(), "out")
    cls.work_dir = os.path.join(new_tmpdir(), "work")
    cls.report = export_main.run_export(
        input_dir=cls.fixture.directory,
        output_dir=cls.output_dir,
        work_dir=cls.work_dir,
        prefill_lengths=[128],
        cache_length=384,
        externalize_experts=True,
        keep_work_dir=True,
    )
    cls.litertlm = os.path.join(cls.output_dir, "model.litertlm")
    cls.cfg = extension_lib.load_nemochonk_config(
        cls.fixture.directory, options={"moe_implementation": "custom_op"}
    )
    cls.model_bytes = verify.read_prefill_decode_model(cls.litertlm)
    cls.model_t = verify.load_model(cls.model_bytes)

  def _source(self, bank_index, expert):
    return fixture_record(self.fixture.tensors, (3, 5)[bank_index], expert)

  def _sections(self, path):
    return {(s.data_type, s.model_type): s for s in verify.read_sections(path)}

  def _section_bytes(self, path, section):
    with open(path, "rb") as f:
      f.seek(section.begin)
      return f.read(section.end - section.begin)

  def _check_report(self):
    report = self.report
    self.assertEqual(report["litertlm_path"], self.litertlm)
    self.assertEqual(report["litertlm_bytes"], os.path.getsize(self.litertlm))
    # Unset, max_num_tokens leaves room for a whole padded prefill.
    self.assertEqual(report["max_num_tokens"], 384 - 128)
    self.assertEqual(read_llm_metadata(self.litertlm).max_num_tokens, 256)
    self.assertEmpty(report["preflight"]["problems"])
    self.assertEmpty(report["verification"]["problems"])
    self.assertEqual(
        report["verification"]["signatures"], ["decode", "prefill_128"]
    )
    self.assertEqual(report["preflight"]["bank_bytes"], 2 * 16 * 12288)
    self.assertEqual(
        report["preflight"]["ignored_key_groups"],
        {"mtp": 1, "vision_encoder": 1},
    )
    self.assertEqual(
        [layer["block_index"] for layer in report["expert_bank"]["layers"]],
        [2, 3],
    )
    with open(os.path.join(self.output_dir, "export_report.json")) as f:
      self.assertEqual(json.load(f), json.loads(json.dumps(report)))
    for stage in ("preflight", "graph_export", "expert_bank", "verification"):
      self.assertGreater(report["peak_rss_bytes"][stage], 0)

  def _check_graph_structure(self):
    self.assertEqual(
        verify.check_graph(
            self.model_t, self.cfg, prefill_lengths=[128], bank_attached=True
        ),
        [],
    )
    for signature in ("decode", "prefill_128"):
      self.assertEqual(
          _marker_counts(self.model_t, signature),
          {
              "odml.wide_residual_read": 10,
              "odml.wide_residual_write": 7,
              "odml.gdp3_block": 3,
              "odml.short_conv_step": 3,
              "odml.dsa_indexer": 1,
              "odml.dsa_sparse_attention": 1,
              "odml.cache_update": 1,
              "odml.clamped_relu_square": 3,
              "odml.rms_norm": 2,
              "TOPK_V2": 2,
              "CUSTOM:moe": 2,
          },
      )
      markers = verify.marker_ops(self.model_t, signature)
      self.assertEqual(
          [m.name for m in markers], verify.expected_skeleton(self.cfg)
      )
      moe_ops = [m for m in markers if m.name == "CUSTOM:moe"]
      for bank_index, (marker, block_index) in enumerate(zip(moe_ops, (2, 3))):
        options = verify.moe_options(marker.op)
        self.assertEqual(
            options,
            patch.lut_records_moe_options(
                num_experts=16,
                num_active_experts=4,
                model_dim=64,
                hidden_dim=128,
                clamp_scale=2.0,
                bank_index=bank_index,
                block_index=block_index,
            ),
        )
        self.assertLen(marker.op.inputs, 5)
    # The same graph is rejected as a decomposed export, and with a
    # placeholder records operand expected.
    self.assertNotEmpty(
        verify.check_graph(
            self.model_t, self.cfg, moe_implementation="decomposed"
        )
    )
    self.assertNotEmpty(
        verify.check_graph(self.model_t, self.cfg, bank_attached=False)
    )

  def _check_bank_is_bound_aligned_and_byte_identical_to_the_checkpoint(self):
    self.assertEqual(
        verify.check_bank(
            self.litertlm,
            self.cfg,
            record_source=self._source,
            sample_experts=16,
        ),
        [],
    )
    sections = self._sections(self.litertlm)
    weights = sections[("TFLiteWeights", "tf_lite_prefill_decode")]
    model_t = self.model_t
    groups = [g.name for g in model_t.externalBufferGroups]
    records = [
        b
        for b in model_t.externalBuffers
        if b.packing == b"odml.lut_moe_records.v1"
    ]
    self.assertLen(records, 2)
    blob = self._section_bytes(self.litertlm, weights)
    layout = patch.record_layout(128, 64)
    for bank_index, external in enumerate(records):
      self.assertEqual(groups[external.group], b"tflite_weights")
      self.assertEqual(external.length, 16 * layout.stride)
      self.assertEqual(external.offset % 4096, 0)
      # 4 KiB alignment in the final container, for every record.
      self.assertEqual((weights.begin + external.offset) % 4096, 0)
      for expert in range(16):
        start = external.offset + expert * layout.stride
        record = blob[start : start + layout.stride]
        self.assertEqual(
            record[: layout.payload], self._source(bank_index, expert)
        )
        self.assertEqual(
            record[layout.payload :], bytes(layout.stride - layout.payload)
        )
    self.assertEqual(records[1].offset, records[0].offset + records[0].length)
    self.assertLen(blob, records[1].offset + records[1].length)

    metadata = [
        m for m in model_t.metadata if m.name == b"odml.lut_moe_records.v1"
    ]
    self.assertLen(metadata, 1)
    entry = json.loads(bytes(model_t.buffers[metadata[0].buffer].data))
    self.assertEqual(entry, json.loads(json.dumps(self.report["expert_bank"])))
    self.assertEqual(entry["version"], 1)
    self.assertEqual(entry["alignment"], 4096)
    self.assertEqual(entry["expert_stride"], 12288)
    self.assertEqual(entry["record_payload_bytes"], 8704)
    self.assertEqual(
        entry["layers"],
        [
            {
                "bank_index": 0,
                "block_index": 2,
                "offset": records[0].offset,
                "length": 196608,
            },
            {
                "bank_index": 1,
                "block_index": 3,
                "offset": records[1].offset,
                "length": 196608,
            },
        ],
    )

  def _check_attaching_the_bank_keeps_every_other_section(self):
    exported = os.path.join(self.work_dir, "export", "model.litertlm")
    before, after = self._sections(exported), self._sections(self.litertlm)
    self.assertEqual(list(before), list(after))
    model_key = ("TFLiteModel", "tf_lite_prefill_decode")
    weights_key = ("TFLiteWeights", "tf_lite_prefill_decode")
    self.assertIn(model_key, before)
    self.assertIn(weights_key, before)
    for key in before:
      old = self._section_bytes(exported, before[key])
      new = self._section_bytes(self.litertlm, after[key])
      if key == weights_key:
        # The dense weights keep their bytes and offsets; the bank follows.
        self.assertNotEmpty(old)
        self.assertEqual(new[: len(old)], old)
        bank_base = -(-len(old) // 4096) * 4096
        self.assertEqual(new[len(old) : bank_base], bytes(bank_base - len(old)))
        self.assertLen(new, bank_base + 2 * 16 * 12288)
      elif key != model_key:
        self.assertEqual(new, old, key)
    # The dense weights' external buffers are untouched by the patch.
    old_model = verify.load_model(
        self._section_bytes(exported, before[model_key])
    )
    dense = lambda m: [
        (b.id, b.group, b.offset, b.length)
        for b in m.externalBuffers
        if b.packing != b"odml.lut_moe_records.v1"
    ]
    self.assertNotEmpty(dense(old_model))
    self.assertEqual(dense(self.model_t), dense(old_model))
    self.assertEqual(
        verify.check_graph(old_model, self.cfg, bank_attached=False), []
    )

  def _check_verifier_reports_a_damaged_bank(self):
    damaged = os.path.join(new_tmpdir(), "damaged.litertlm")
    weights = self._sections(self.litertlm)[
        ("TFLiteWeights", "tf_lite_prefill_decode")
    ]
    external = [
        b
        for b in self.model_t.externalBuffers
        if b.packing == b"odml.lut_moe_records.v1"
    ][0]
    record_start = weights.begin + external.offset
    for position, expected in (
        (record_start + 17, "differs from the checkpoint"),
        (record_start + 8704 + 5, "padding is not zero"),
    ):
      shutil.copyfile(self.litertlm, damaged)
      with open(damaged, "r+b") as f:
        f.seek(position)
        byte = f.read(1)
        f.seek(position)
        f.write(bytes([byte[0] ^ 0x40]))
      problems = verify.check_bank(
          damaged, self.cfg, record_source=self._source, sample_experts=16
      )
      self.assertTrue(any(expected in p for p in problems), problems)
      with self.assertRaisesRegex(ValueError, "failed verification"):
        verify.verify_litertlm(damaged, self.cfg, record_source=self._source)
    # A bank for another model shape is reported too.
    other = extension_lib.load_nemochonk_config(
        self.fixture.directory,
        options={"max_blocks": 3, "moe_implementation": "custom_op"},
    )
    self.assertNotEmpty(verify.check_bank(self.litertlm, other))

  def _check_patch_keeps_payloads_stored_behind_the_flatbuffer(self):
    exported = os.path.join(self.work_dir, "export", "model.litertlm")
    model_bytes = verify.read_prefill_decode_model(exported)
    model = schema.ModelT.InitFromPackedBuf(model_bytes, 0)
    sizes = [0 if b.data is None else len(b.data) for b in model.buffers]
    index = int(np.argmax(sizes))
    payload = bytes(bytearray(model.buffers[index].data))
    self.assertGreater(len(payload), 16)
    # Re-pack with that buffer's payload appended after the flatbuffer, the
    # way large buffers are stored.
    model.buffers[index].data = None
    model.buffers[index].offset = 2
    model.buffers[index].size = len(payload)
    builder = flatbuffers.Builder(1 << 20)
    builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
    head = bytes(builder.Output())
    # The object API cannot know the final offset before packing: pack once
    # more with the real offset (the size of the flatbuffer itself).
    model.buffers[index].offset = len(head)
    builder = flatbuffers.Builder(1 << 20)
    builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
    head = bytes(builder.Output())
    self.assertLen(head, model.buffers[index].offset)
    appended = head + payload
    layers = self.report["expert_bank"]["layers"]
    patched = schema.ModelT.InitFromPackedBuf(
        export_main.patch_model_for_bank(appended, self.cfg, layers), 0
    )
    self.assertEqual(bytes(bytearray(patched.buffers[index].data)), payload)
    self.assertEqual(patched.buffers[index].offset, 0)
    self.assertEqual(
        verify.check_graph(patched, self.cfg, bank_attached=True), []
    )
    with self.assertRaisesRegex(ValueError, "does not hold"):
      export_main.patch_model_for_bank(model_bytes, self.cfg, layers[:1])

  def test_deploy_export(self):
    # One test method, so that the export of this class runs in one shard.
    for check in (
        self._check_report,
        self._check_graph_structure,
        self._check_bank_is_bound_aligned_and_byte_identical_to_the_checkpoint,
        self._check_attaching_the_bank_keeps_every_other_section,
        self._check_verifier_reports_a_damaged_bank,
        self._check_patch_keeps_payloads_stored_behind_the_flatbuffer,
    ):
      with self.subTest(check=check.__name__):
        check()


class CliTest(parameterized.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.fixture = CheckpointFixture()

  def test_stage_hf_view(self):
    work = new_tmpdir()
    view = export_main.stage_hf_view(self.fixture.directory, work)
    self.assertEqual(view, os.path.join(work, "hf_view"))
    with open(os.path.join(view, "config.json")) as f:
      staged = json.load(f)
    self.assertEqual(staged["model_type"], "nemochonk")
    self.assertNotIn("quantization", staged)
    self.assertNotIn("quantization_config", staged)
    self.assertEqual(
        staged["mistral_quantization"], tiny_params()["quantization"]
    )
    self.assertEqual(
        (
            staged["bos_token_id"],
            staged["eos_token_id"],
            staged["pad_token_id"],
        ),
        (1, 2, 11),
    )
    self.assertEqual(staged["moe"], tiny_params()["moe"])
    tokenizer = transformers.AutoTokenizer.from_pretrained(view)
    self.assertEqual(
        tokenizer.encode("the world", add_special_tokens=False),
        reference_tekken_encode(tiny_tekken(), "the world"),
    )
    self.assertEqual(tokenizer.pad_token_id, 11)
    cfg = extension_lib.load_nemochonk_config(
        view, weights_dir=self.fixture.directory
    )
    self.assertEqual(cfg.pad_token_id, 11)

  def _header_only_copy(self) -> str:
    """A copy of the checkpoint whose shards hold no tensor data."""
    copy_dir = os.path.join(new_tmpdir(), "headers_only")
    shutil.copytree(self.fixture.directory, copy_dir)
    for name in os.listdir(copy_dir):
      if name.endswith(".safetensors"):
        path = os.path.join(copy_dir, name)
        with open(path, "rb") as f:
          (header_size,) = struct.unpack("<Q", f.read(8))
        with open(path, "r+b") as f:
          f.truncate(8 + header_size)
    return copy_dir

  def test_dry_run_reads_no_tensor_data(self):
    checkpoint = self._header_only_copy()
    work = os.path.join(new_tmpdir(), "work")
    stdout = io.StringIO()
    with flagsaver.flagsaver(
        input_dir=checkpoint,
        work_dir=work,
        dry_run=True,
        max_blocks=3,
        cache_length=96,
        prefill_lengths=["16", "32"],
    ), contextlib.redirect_stdout(stdout):
      export_main.main(["export_nemochonk_main"])
    report = json.loads(stdout.getvalue())
    self.assertFalse(os.path.exists(work))
    self.assertNotIn("litertlm_path", report)
    preflight = report["preflight"]
    self.assertEmpty(preflight["problems"])
    self.assertEqual(
        [b["code"] for b in preflight["blocks"]], ["M-", "M", "*E"]
    )
    self.assertEqual([b["block_index"] for b in preflight["blocks"]], [0, 1, 2])
    self.assertEqual(preflight["expert_storage"], "lut_records")
    self.assertEqual(preflight["bank_bytes"], 16 * 12288)
    self.assertEqual(preflight["expert_checkpoint_bytes"], 16 * 8704)
    self.assertGreater(preflight["dense_bytes_fp32"], 0)
    # The last block's layers and the ignored towers are reported as unused.
    self.assertCountEqual(
        preflight["ignored_key_groups"], ["layers", "mtp", "vision_encoder"]
    )
    plan = {row["setting"]: row for row in report["plan"]}
    self.assertEqual(plan["model_type"]["value"], "nemochonk")
    self.assertEqual(plan["prefill_lengths"]["value"], "[16, 32]")
    self.assertEqual(plan["cache_length"]["value"], "96")
    self.assertEqual(plan["max_blocks"]["value"], "3")
    self.assertEqual(plan["externalize_experts"]["value"], "True")
    self.assertEqual(plan["apply_gpu_composites"]["value"], "True")
    self.assertEqual(plan["quantization_recipe"]["value"], "None")
    self.assertEqual(report["max_num_tokens"], 96 - 32)
    self.assertEqual(
        plan["llm_metadata_max_num_tokens_override"]["value"], "64"
    )

  @parameterized.parameters(
      (4096, [128], None, 3968),
      (96, [16, 32], None, 64),
      (32, [8], 24, 24),
      (32, [8], 1, 1),
      (9, ["8"], None, 1),
  )
  def test_resolve_max_num_tokens(
      self, cache_length, prefill_lengths, max_num_tokens, want
  ):
    self.assertEqual(
        export_main.resolve_max_num_tokens(
            cache_length, prefill_lengths, max_num_tokens
        ),
        want,
    )

  @parameterized.parameters(
      (32, [8], 25, "may be at most 24"),
      (96, [16, 32], 65, "may be at most 64"),
      (4096, [128], 4096, "may be at most 3968"),
      (16, [16], None, "must exceed the longest prefill length"),
      (16, [8, 32], 4, "must exceed the longest prefill length"),
      (32, [8], 0, "must be positive"),
      (32, [8], -3, "must be positive"),
      (32, [], None, "At least one prefill length"),
  )
  def test_resolve_max_num_tokens_rejects(
      self, cache_length, prefill_lengths, max_num_tokens, message
  ):
    with self.assertRaisesRegex(ValueError, message):
      export_main.resolve_max_num_tokens(
          cache_length, prefill_lengths, max_num_tokens
      )

  def test_max_num_tokens_beyond_the_cache_margin_stops_the_export(self):
    output_dir = os.path.join(new_tmpdir(), "out")
    with self.assertRaisesRegex(ValueError, "may be at most 24"):
      export_main.run_export(
          input_dir=self.fixture.directory,
          output_dir=output_dir,
          prefill_lengths=[8],
          cache_length=32,
          max_num_tokens=25,
      )
    self.assertFalse(os.path.exists(output_dir))

  def test_record_source_override_feeds_the_bank_and_its_verification(self):
    # Records that differ from the checkpoint's in one byte of expert 0.
    def source(bank_index, expert):
      self.assertEqual(bank_index, 0)
      record = bytearray(fixture_record(self.fixture.tensors, 3, expert))
      if expert == 0:
        record[0] ^= 0x01
      return bytes(record)

    output_dir = os.path.join(new_tmpdir(), "out")
    report = export_main.run_export(
        input_dir=self.fixture.directory,
        output_dir=output_dir,
        block_indices="2",
        prefill_lengths=[8],
        cache_length=32,
        record_source=source,
    )
    self.assertEmpty(report["verification"]["problems"])
    self.assertEqual(report["max_num_tokens"], 24)
    litertlm = os.path.join(output_dir, "model.litertlm")
    self.assertEqual(read_llm_metadata(litertlm).max_num_tokens, 24)
    cfg = extension_lib.load_nemochonk_config(
        self.fixture.directory,
        options={"block_indices": [2], "moe_implementation": "custom_op"},
    )
    verify_bank = lambda record_source: verify.verify_litertlm(
        litertlm,
        cfg,
        prefill_lengths=[8],
        record_source=record_source,
        sample_experts=16,
        strict=False,
    )["problems"]
    self.assertEqual(verify_bank(source), [])
    # The bank holds the override's records, not the checkpoint's.
    problems = verify_bank(
        lambda bank_index, expert: fixture_record(
            self.fixture.tensors, 3, expert
        )
    )
    self.assertLen(problems, 1)
    self.assertIn("expert 0", problems[0])
    self.assertIn("differs from the checkpoint", problems[0])

  def test_preflight_reports_missing_and_misshaped_tensors(self):
    cfg = extension_lib.load_nemochonk_config(
        self.fixture.directory, options={"moe_implementation": "custom_op"}
    )
    self.assertEmpty(
        export_main.preflight(self.fixture.directory, cfg)["problems"]
    )
    tensors = dict(self.fixture.tensors)
    del tensors["layers.0.attention.wq.weight"]
    del tensors["layers.3.experts.4.w2.weight_scale"]
    tensors["layers.2.attention.w_decay.weight"] = tensors[
        "layers.2.attention.w_decay.weight"
    ][:, :64]
    tensors["layers.5.experts.1.w1.weight"] = tensors[
        "layers.5.experts.1.w1.weight"
    ][:, :16]
    broken = os.path.join(new_tmpdir(), "broken")
    write_checkpoint(broken, self.fixture.params, tensors)
    problems = export_main.preflight(broken, cfg)["problems"]
    self.assertLen(problems, 4)
    for fragment in (
        "layers.0.attention.wq.weight",
        "layers.3.experts.4.w2.weight_scale",
        "model.blocks.1.mixer.alpha_proj.weight",
        "layers.5.experts.1.w1.weight",
    ):
      self.assertTrue(
          any(fragment in p for p in problems), (fragment, problems)
      )
    with self.assertRaisesRegex(ValueError, "does not fit"):
      export_main.run_export(input_dir=broken, output_dir=new_tmpdir())

  def test_preflight_rejects_float_experts_for_the_record_bank(self):
    key = "layers.3.experts.4.w1.weight"
    tensors = dict(self.fixture.tensors)
    tensors[key] = decode_mxfp4_np(
        tensors[key], tensors.pop(f"{key}_scale")
    ).astype(np.float32)
    checkpoint = os.path.join(new_tmpdir(), "float_expert")
    write_checkpoint(checkpoint, self.fixture.params, tensors)

    def problems(moe_implementation):
      cfg = extension_lib.load_nemochonk_config(
          checkpoint, options={"moe_implementation": moe_implementation}
      )
      return export_main.preflight(checkpoint, cfg)["problems"]

    # The decomposed export reads a float expert matrix as it is.
    self.assertEmpty(problems("decomposed"))
    # The record bank copies packed bytes only.
    bank_problems = problems("custom_op")
    self.assertLen(bank_problems, 1)
    self.assertIn(key, bank_problems[0])
    self.assertIn("needs U8", bank_problems[0])

  def test_in_graph_mxfp4_is_rejected(self):
    with self.assertRaisesRegex(
        NotImplementedError,
        "in-graph MXFP4 needs BlockwiseQuantization.aux in the TFLite schema,"
        " which is not available; use --externalize_experts=True or"
        " --expert_format=int4",
    ):
      export_main.run_export(
          input_dir=self.fixture.directory,
          output_dir=new_tmpdir(),
          externalize_experts=False,
      )

  @parameterized.named_parameters(
      ("int4", {"expert_format": "int4"}),
      ("decomposed", {"moe_implementation": "decomposed"}),
  )
  def test_emit_odml_lut_moe_needs_an_external_record_bank(self, options):
    output_dir = os.path.join(new_tmpdir(), "out")
    with self.assertRaisesRegex(ValueError, "emit_odml_lut_moe needs"):
      export_main.run_export(
          input_dir=self.fixture.directory,
          output_dir=output_dir,
          emit_odml_lut_moe=True,
          **options,
      )
    self.assertFalse(os.path.exists(output_dir))

  def test_truncated_export_holds_only_the_kept_moe_layers(self):
    output_dir = os.path.join(new_tmpdir(), "out")
    report = export_main.run_export(
        input_dir=self.fixture.directory,
        output_dir=output_dir,
        block_indices="1,3",
        prefill_lengths=[8],
        cache_length=32,
        max_num_tokens=24,
    )
    self.assertFalse(os.path.exists(os.path.join(output_dir, "work")))
    litertlm = os.path.join(output_dir, "model.litertlm")
    self.assertEqual(report["max_num_tokens"], 24)
    self.assertEqual(read_llm_metadata(litertlm).max_num_tokens, 24)
    cfg = extension_lib.load_nemochonk_config(
        self.fixture.directory,
        options={"block_indices": [1, 3], "moe_implementation": "custom_op"},
    )
    self.assertEqual([b.code for b in cfg.blocks], ["M", "ME"])
    source = lambda bank_index, expert: fixture_record(
        self.fixture.tensors, 5, expert
    )
    self.assertEqual(
        verify.verify_litertlm(
            litertlm,
            cfg,
            prefill_lengths=[8],
            record_source=source,
            sample_experts=16,
        )["problems"],
        [],
    )
    # One MoE layer: bank index 0 holds fused block 3 (checkpoint layer 5).
    self.assertEqual(
        [
            (layer["bank_index"], layer["block_index"], layer["length"])
            for layer in report["expert_bank"]["layers"]
        ],
        [(0, 3, 16 * 12288)],
    )
    model_t = verify.load_model(verify.read_prefill_decode_model(litertlm))
    self.assertEqual(
        _marker_counts(model_t, "decode"),
        {
            "odml.wide_residual_read": 5,
            "odml.wide_residual_write": 3,
            "odml.gdp3_block": 2,
            "odml.short_conv_step": 2,
            "odml.clamped_relu_square": 1,
            "odml.rms_norm": 1,
            "TOPK_V2": 1,
            "CUSTOM:moe": 1,
        },
    )
    moe_op = [
        m
        for m in verify.marker_ops(model_t, "decode")
        if m.name == "CUSTOM:moe"
    ]
    options = verify.moe_options(moe_op[0].op)
    self.assertEqual((options["bank_index"], options["block_index"]), (0, 3))
    sections = [s.data_type for s in verify.read_sections(litertlm)]
    for wanted in ("LlmMetadataProto", "TFLiteModel", "TFLiteWeights"):
      self.assertIn(wanted, sections)

  def test_decomposed_export_has_no_bank(self):
    output_dir = os.path.join(new_tmpdir(), "out")
    report = export_main.run_export(
        input_dir=self.fixture.directory,
        output_dir=output_dir,
        max_blocks=3,
        moe_implementation="decomposed",
        prefill_lengths=[8],
        cache_length=32,
    )
    self.assertNotIn("expert_bank", report)
    self.assertEqual(report["preflight"]["bank_bytes"], 0)
    self.assertEmpty(report["verification"]["problems"])
    self.assertNotIn(
        "CUSTOM:moe", report["verification"]["marker_counts"]["decode"]
    )
    model_t = verify.load_model(
        verify.read_prefill_decode_model(
            os.path.join(output_dir, "model.litertlm")
        )
    )
    self.assertEmpty([
        m
        for m in model_t.metadata or []
        if m.name == b"odml.lut_moe_records.v1"
    ])


# ------------------------------------------------------------------------------
# INT4 fallback and streaming dense quantization.
# ------------------------------------------------------------------------------


def np_octav_int4(weight: np.ndarray, iters: int = 8):
  """NumPy OCTAV INT4 block-32 quantizer, written independently in float32."""
  blocks = weight.astype(np.float32).reshape(-1, 32)
  abs_w = np.abs(blocks)
  max_abs = abs_w.max(axis=1)
  if iters > 0:
    clip = np.minimum(
        np.maximum(abs_w.mean(axis=1) * np.float32(2.5), 1e-12), max_abs
    )
    for _ in range(iters):
      outside = abs_w > clip[:, None]
      count = outside.sum(axis=1).astype(np.float32)
      total = (abs_w * outside).sum(axis=1, dtype=np.float32)
      denom = count + (np.float32(32.0) - count) * np.float32(1.0 / 588.0)
      updated = np.where(
          total > 0, total / np.maximum(denom, np.float32(1e-12)), clip
      )
      clip = np.minimum(updated, max_abs).astype(np.float32)
  else:
    clip = max_abs
  scale16 = (clip / np.float32(7.0)).astype(np.float16)
  scale = scale16.astype(np.float32)
  safe = np.where(scale > 0, scale, np.float32(1.0))
  codes = np.clip(np.round(blocks / safe[:, None]), -7, 7).astype(np.int8)
  codes = np.where(scale[:, None] > 0, codes, 0).astype(np.int8)
  return codes.reshape(weight.shape), scale16.reshape(*weight.shape[:-1], -1)


def _dequantize_int4(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
  return codes.to(torch.float32) * scales.to(torch.float32).repeat_interleave(
      32, dim=-1
  )


def _tensor_bytes(model_t, tensor, model_bytes: bytes) -> bytes | None:
  """The constant payload of a tensor, inline or stored behind the flatbuffer."""
  buffer = model_t.buffers[tensor.buffer]
  if buffer.data is not None and len(buffer.data):
    return bytes(bytearray(buffer.data))
  offset, size = int(buffer.offset or 0), int(buffer.size or 0)
  if offset > 1 and size > 0:
    return model_bytes[offset : offset + size]
  return None


class QuantizerTest(parameterized.TestCase):

  @parameterized.parameters(8, 3, 0)
  def test_octav_matches_the_numpy_reference(self, iters):
    rng = np.random.default_rng(61)
    weight = rng.standard_normal((37, 96)).astype(np.float32)
    weight *= rng.lognormal(0.0, 1.0, size=(37, 96)).astype(np.float32)
    weight[3, :32] = 0.0
    weight[4, 32:64] = 2.0
    codes, scales = patch.octav_int4_block32(
        torch.from_numpy(weight), iters=iters, chunk_rows=5
    )
    want_codes, want_scales = np_octav_int4(weight, iters)
    self.assertEqual(codes.dtype, torch.int8)
    self.assertEqual(scales.dtype, torch.float16)
    self.assertEqual(tuple(codes.shape), (37, 96))
    self.assertEqual(tuple(scales.shape), (37, 3))
    # The two differ at most by float rounding of the block sums.
    np.testing.assert_allclose(
        scales.numpy().astype(np.float32),
        want_scales.astype(np.float32),
        rtol=2e-3,
    )
    same_scale = np.repeat(scales.numpy() == want_scales, 32, axis=1)
    np.testing.assert_array_equal(
        codes.numpy()[same_scale], want_codes[same_scale]
    )
    self.assertGreater(same_scale.mean(), 0.95)
    self.assertLessEqual(int(codes.abs().max()), 7)
    # An all-zero block gets a zero scale and zero codes; a constant block is
    # exact.
    self.assertEqual(float(scales[3, 0]), 0.0)
    self.assertFalse(codes[3, :32].any())
    np.testing.assert_allclose(
        _dequantize_int4(codes, scales)[4, 32:64].numpy(), 2.0, rtol=1e-3
    )
    if iters == 0:
      np.testing.assert_allclose(
          scales.numpy().astype(np.float32),
          (np.abs(weight).reshape(37, 3, 32).max(-1) / 7)
          .astype(np.float16)
          .astype(np.float32),
      )
    # Chunking does not change the result.
    whole_codes, whole_scales = patch.octav_int4_block32(
        torch.from_numpy(weight), iters=iters, chunk_rows=1000
    )
    np.testing.assert_array_equal(whole_codes.numpy(), codes.numpy())
    np.testing.assert_array_equal(whole_scales.numpy(), scales.numpy())
    with self.assertRaises(ValueError):
      patch.octav_int4_block32(torch.zeros((2, 48)))

  def test_octav_beats_abs_max_on_outliers(self):
    rng = np.random.default_rng(62)
    weight = rng.standard_normal((64, 128)).astype(np.float32)
    weight[:, ::32] *= 12.0  # One outlier per block.
    weight = torch.from_numpy(weight)

    def error(iters):
      codes, scales = patch.octav_int4_block32(weight, iters=iters)
      return float(((_dequantize_int4(codes, scales) - weight) ** 2).mean())

    self.assertLess(error(8), error(0))

  def test_int4_packing(self):
    rng = np.random.default_rng(63)
    codes = torch.from_numpy(rng.integers(-7, 8, size=(6, 64), dtype=np.int8))
    packed = patch._pack_int4(codes)
    self.assertEqual(packed.dtype, torch.uint8)
    self.assertEqual(tuple(packed.shape), (6, 32))
    low = packed.numpy() & 0xF
    high = packed.numpy() >> 4
    signed = lambda n: np.where(n >= 8, n.astype(np.int16) - 16, n).astype(
        np.int8
    )
    np.testing.assert_array_equal(signed(low), codes.numpy()[:, 0::2])
    np.testing.assert_array_equal(signed(high), codes.numpy()[:, 1::2])
    # Tiny constants are not stored sub-byte, so they stay int8.
    tiny = codes[:1, :32]
    self.assertIs(patch._pack_int4(tiny), tiny)

  def test_int8_per_channel(self):
    rng = np.random.default_rng(64)
    weight = rng.standard_normal((5, 40)).astype(np.float32)
    weight[2] = 0.0
    scales = patch.int8_row_scales(torch.from_numpy(weight))
    np.testing.assert_allclose(
        scales.numpy()[[0, 1, 3, 4]],
        np.abs(weight).max(axis=1)[[0, 1, 3, 4]] / 127.0,
        rtol=1e-6,
    )
    self.assertEqual(float(scales[2]), 1.0)
    codes = patch.int8_per_channel(torch.from_numpy(weight), scales)
    self.assertEqual(codes.dtype, torch.int8)
    np.testing.assert_array_equal(
        codes.numpy(),
        np.clip(np.round(weight / scales.numpy()[:, None]), -127, 127),
    )
    self.assertEqual(int(codes.abs().max()), 127)
    np.testing.assert_allclose(
        codes.numpy() * scales.numpy()[:, None],
        weight,
        atol=float(scales.max()) / 2,
    )

  def test_eager_int4_kernel(self):
    fixture = CheckpointFixture()
    cfg = extension_lib.load_nemochonk_config(fixture.directory)
    experts, top_k = cfg.moe_num_experts, cfg.moe_top_k
    up, down = patch.decode_records(
        fixture_records(fixture.tensors, 3, cfg), patch.record_layout(128, 64)
    )
    up_codes, up_scales = patch.octav_int4_block32(up)
    down_codes, down_scales = patch.octav_int4_block32(down)
    rng = np.random.default_rng(65)
    src = torch.tensor(rng.standard_normal((1, 6, 64)), dtype=torch.float32)
    weights = torch.tensor(rng.random((1, 6, top_k)), dtype=torch.float32)
    indices = torch.tensor(
        np.stack([rng.permutation(experts)[:top_k] for _ in range(6)])[None],
        dtype=torch.int32,
    )
    flat = patch.flatten_expert_weight
    got = patch.moe_int4(
        src,
        weights,
        indices,
        flat(up_codes),
        flat(up_scales),
        flat(down_codes),
        flat(down_scales),
        torch.ones(experts),
        num_experts=experts,
        num_active_experts=top_k,
        model_dim=64,
        hidden_dim=128,
        clamp_scale=cfg.clamp_scale,
    )
    # Exactly the float reference on the dequantized weights...
    want = modeling.routed_experts_gather(
        src,
        weights,
        indices,
        _dequantize_int4(up_codes, up_scales),
        _dequantize_int4(down_codes, down_scales),
        clamp_scale=cfg.clamp_scale,
    )
    np.testing.assert_allclose(got.numpy(), want.numpy(), rtol=1e-5, atol=1e-5)
    # ... and within quantization error of the float experts.
    exact = modeling.routed_experts_gather(
        src, weights, indices, up, down, clamp_scale=cfg.clamp_scale
    )
    relative = float((got - exact).norm() / exact.norm())
    logging.info("INT4 expert relative error: %.3f", relative)
    self.assertLess(relative, 0.5)
    self.assertGreater(relative, 0.0)
    self.assertEqual(
        patch.int4_moe_options(
            num_experts=16,
            num_active_experts=4,
            model_dim=64,
            hidden_dim=128,
            clamp_scale=2.0,
        ),
        {
            "num_experts": 16,
            "num_active_experts": 4,
            "model_dim": 64,
            "hidden_dim": 128,
            "weight_type": "int4",
            "activation": "relu_square",
            "is_gated": False,
            "clamp_scale": 2.0,
            "renormalized_top_weights": True,
            "block_size": 32,
        },
    )


class QuantizedExportTest(parameterized.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.fixture = CheckpointFixture()

  def test_dense_quant_plan(self):
    model = extension_lib.load_reference_model(self.fixture.directory)
    plan = patch.dense_quant_plan(model)
    self.assertEqual(
        plan,
        {
            "model.embed_tokens": "int4",
            "lm_head": "int8",
            # GDP3 block with a dense feed-forward.
            "model.blocks.0.mixer.qkv_proj": "int4",
            "model.blocks.0.mixer.alpha_proj": "int8",
            "model.blocks.0.mixer.beta_proj": "int8",
            "model.blocks.0.mixer.z_proj": "int4",
            # Its input width (16) is not a multiple of the INT4 block.
            "model.blocks.0.mixer.o_proj": "int8",
            "model.blocks.0.ffn.up": "int4",
            "model.blocks.0.ffn.down": "int4",
            "model.blocks.1.mixer.qkv_proj": "int4",
            "model.blocks.1.mixer.alpha_proj": "int8",
            "model.blocks.1.mixer.beta_proj": "int8",
            "model.blocks.1.mixer.z_proj": "int4",
            "model.blocks.1.mixer.o_proj": "int8",
            # DSA block with a MoE.
            "model.blocks.2.mixer.qkv_proj": "int8",
            "model.blocks.2.mixer.o_proj": "int8",
            "model.blocks.2.mixer.indexer.wq_b": "int8",
            "model.blocks.2.mixer.indexer.wk": "int8",
            "model.blocks.2.moe.router": "fp32",
            "model.blocks.2.moe.latent_down": "int8",
            "model.blocks.2.moe.latent_up": "int8",
            "model.blocks.2.moe.shared_up": "int4",
            "model.blocks.2.moe.shared_down": "int4",
            "model.blocks.3.mixer.qkv_proj": "int4",
            "model.blocks.3.mixer.alpha_proj": "int8",
            "model.blocks.3.mixer.beta_proj": "int8",
            "model.blocks.3.mixer.z_proj": "int4",
            "model.blocks.3.mixer.o_proj": "int8",
            "model.blocks.3.moe.router": "fp32",
            "model.blocks.3.moe.latent_down": "int8",
            "model.blocks.3.moe.latent_up": "int8",
            "model.blocks.3.moe.shared_up": "int4",
            "model.blocks.3.moe.shared_down": "int4",
        },
    )

  def test_streamed_layers_are_swapped_in_and_restored(self):
    cfg = extension_lib.load_nemochonk_config(self.fixture.directory)
    model = extension_lib.load_reference_model(self.fixture.directory)
    ext = extension_lib.NemoChonkExtension()
    config = exportable_module_config.ExportableModuleConfig(
        model="unused",
        task="text_generation",
        use_v2=True,
        extra_kwargs={
            "dense_quant": "octav",
            "moe_implementation": "decomposed",
        },
    )
    with self.assertRaisesRegex(ValueError, "use_v2=True"):
      with ext.patch_model(model, config):
        pass
    before = dict(model.named_modules())
    with weights_loader_lib.HFCheckpointWeightsLoader(
        self.fixture.directory,
        tensor_resolver=ext.resolve_checkpoint_tensor,
        config=cfg,
    ) as loader:
      model._weights_loader = loader
      with ext.patch_model(model, config):
        up = model.model.blocks[0].ffn.up
        head = model.lm_head
        self.assertIsInstance(up, patch.StreamedInt4Linear)
        self.assertIsInstance(
            model.model.embed_tokens, patch.StreamedInt4Embedding
        )
        self.assertIsInstance(head, patch.StreamedInt8Linear)
        self.assertIsInstance(model.model.blocks[2].moe.router, torch.nn.Linear)
        # The layers serve the quantized checkpoint weight on request, under
        # the name the export wrapper uses.
        float_up = torch.from_numpy(
            self.fixture.tensors["layers.1.ffn.ffn.w1.weight"]
        )
        codes, scales = patch.octav_int4_block32(float_up)
        prefix = "model.model.blocks.0.ffn.up"
        served_scale = up.load_export_weight(loader, prefix, "weight_scale")
        served_codes = up.load_export_weight(loader, prefix, "weight")
        np.testing.assert_array_equal(served_scale.numpy(), scales.numpy())
        np.testing.assert_array_equal(
            served_codes.numpy(), patch._pack_int4(codes).numpy()
        )
        self.assertIsNone(up.load_export_weight(loader, prefix, "bias"))
        float_head = torch.from_numpy(self.fixture.tensors["output.weight"])
        np.testing.assert_array_equal(
            head.load_export_weight(loader, "model.lm_head", "weight").numpy(),
            patch.int8_per_channel(
                float_head, patch.int8_row_scales(float_head)
            ).numpy(),
        )
        table = model.model.embed_tokens
        float_table = torch.from_numpy(
            self.fixture.tensors["tok_embeddings.weight"]
        )
        table_codes, table_scales = patch.octav_int4_block32(float_table)
        np.testing.assert_array_equal(
            table.load_export_weight(
                loader, "model.model.embed_tokens", "qweight"
            ).numpy(),
            patch._pack_int4(table_codes).numpy(),
        )
        np.testing.assert_array_equal(
            table.load_export_weight(
                loader, "model.model.embed_tokens", "weight_scale"
            ).numpy(),
            table_scales.numpy(),
        )
    self.assertEqual(dict(model.named_modules()), before)

  def test_int4_experts_and_streamed_dense_quantization_export(self):
    output_dir = os.path.join(new_tmpdir(), "out")
    report = export_main.run_export(
        input_dir=self.fixture.directory,
        output_dir=output_dir,
        max_blocks=3,
        expert_format="int4",
        dense_quant="octav",
        octav_iters=4,
        prefill_lengths=[8],
        cache_length=32,
    )
    self.assertNotIn("expert_bank", report)
    self.assertEmpty(report["verification"]["problems"])
    self.assertEqual(report["preflight"]["expert_storage"], "int4")
    cfg = extension_lib.load_nemochonk_config(
        self.fixture.directory,
        options={"max_blocks": 3, "expert_format": "int4"},
    )
    model_bytes = verify.read_prefill_decode_model(
        os.path.join(output_dir, "model.litertlm")
    )
    model_t = verify.load_model(model_bytes)
    self.assertEqual(verify.check_graph(model_t, cfg, prefill_lengths=[8]), [])
    sig = next(s for s in model_t.signatureDefs if s.signatureKey == b"decode")
    tensors = model_t.subgraphs[sig.subgraphIndex].tensors
    (moe_op,) = [
        m
        for m in verify.marker_ops(model_t, "decode")
        if m.name == "CUSTOM:moe"
    ]
    self.assertEqual(
        verify.moe_options(moe_op.op),
        patch.int4_moe_options(
            num_experts=16,
            num_active_experts=4,
            model_dim=64,
            hidden_dim=128,
            clamp_scale=2.0,
        ),
    )
    operands = [tensors[i] for i in moe_op.op.inputs]
    self.assertLen(operands, 8)
    self.assertEqual(
        [list(t.shape) for t in operands[3:]],
        [
            [128, 16, 1, 64],
            [128, 16, 1, 2],
            [64, 16, 1, 128],
            [64, 16, 1, 4],
            [16],
        ],
    )
    self.assertEqual(operands[3].type, schema.TensorType.INT4)
    self.assertEqual(operands[5].type, schema.TensorType.INT4)
    self.assertEqual(operands[7].type, schema.TensorType.FLOAT32)
    # The block scales are float16 values, stored as FLOAT16 or widened to
    # FLOAT32 by the converter.
    scale_dtypes = {
        schema.TensorType.FLOAT16: np.float16,
        schema.TensorType.FLOAT32: np.float32,
    }
    self.assertIn(operands[4].type, scale_dtypes)
    self.assertIn(operands[6].type, scale_dtypes)
    # The constants hold the OCTAV quantization of the checkpoint experts
    # (layer 3 is the only MoE layer kept), one expert per slice.
    up, down = patch.decode_records(
        fixture_records(self.fixture.tensors, 3, cfg),
        patch.record_layout(128, 64),
    )
    for float_weight, weight_tensor, scale_tensor in (
        (up, operands[3], operands[4]),
        (down, operands[5], operands[6]),
    ):
      codes, scales = patch.octav_int4_block32(float_weight, iters=4)
      self.assertEqual(
          _tensor_bytes(model_t, weight_tensor, model_bytes),
          patch._pack_int4(patch.flatten_expert_weight(codes))
          .numpy()
          .tobytes(),
      )
      np.testing.assert_array_equal(
          np.frombuffer(
              _tensor_bytes(model_t, scale_tensor, model_bytes),
              dtype=scale_dtypes[scale_tensor.type],
          ).astype(np.float32),
          patch.flatten_expert_weight(scales)
          .numpy()
          .astype(np.float32)
          .reshape(-1),
      )
    np.testing.assert_array_equal(
        np.frombuffer(
            _tensor_bytes(model_t, operands[7], model_bytes), dtype=np.float32
        ),
        1.0,
    )
    # Dense weights are quantized too: INT4 tables and weights exist in every
    # signature's graph.
    types = [t.type for t in tensors]
    self.assertIn(schema.TensorType.INT4, types)
    self.assertIn(schema.TensorType.INT8, types)

  @absltest.skipIf(
      litert_torch.config.in_oss,
      _OSS_BLOCKWISE_DEQUANT_SKIP_REASON,
  )
  def test_streamed_dense_quantization_runs_on_cpu(self):
    plan, _ = export_fixture(
        self.fixture,
        prefill_lengths=[8],
        cache_length=32,
        max_blocks=3,
        moe_implementation="decomposed",
        dense_quant="octav",
        bundle_litert_lm=False,
    )
    cfg = extension_lib.load_nemochonk_config(
        self.fixture.directory, options={"max_blocks": 3}
    )
    tflite_path = plan.artifacts.prefill_decode_model_path
    with open(tflite_path, "rb") as f:
      model_bytes = f.read()
    model_t = verify.load_model(model_bytes)
    self.assertEqual(
        verify.check_graph(
            model_t, cfg, moe_implementation="decomposed", prefill_lengths=[8]
        ),
        [],
    )
    # The dense feed-forward up projection is stored as the packed OCTAV INT4
    # codes of the checkpoint tensor.
    float_up = torch.from_numpy(
        self.fixture.tensors["layers.1.ffn.ffn.w1.weight"]
    )
    codes, _ = patch.octav_int4_block32(float_up)
    want = patch._pack_int4(codes).numpy().tobytes()
    int4_payloads = []
    for subgraph in model_t.subgraphs:
      for t in subgraph.tensors:
        if t.type == schema.TensorType.INT4 and list(t.shape) == [256, 128]:
          int4_payloads.append(_tensor_bytes(model_t, t, model_bytes))
    self.assertNotEmpty(int4_payloads)
    self.assertIn(want, int4_payloads)

    # Reference: the eager model with every planned layer's weight replaced by
    # its dequantized value. What remains is the dynamic-range quantization of
    # the activations feeding those layers.
    reference = extension_lib.load_reference_model(self.fixture.directory, cfg)
    float_reference = extension_lib.load_reference_model(
        self.fixture.directory, cfg
    )
    with torch.no_grad():
      for name, kind in patch.dense_quant_plan(reference).items():
        weight = reference.get_submodule(name).weight
        if kind == "int4":
          weight.copy_(_dequantize_int4(*patch.octav_int4_block32(weight)))
        elif kind == "int8":
          scales = patch.int8_row_scales(weight)
          weight.copy_(patch.int8_per_channel(weight, scales) * scales[:, None])
    rng = np.random.default_rng(71)
    tokens = [int(v) for v in rng.integers(0, _TINY_VOCAB, size=14)]

    def eager(model):
      cache = modeling.create_cache(cfg, cache_length=32)
      return np.concatenate([
          run_chunk(model, cache, tokens[:8], start=0),
          *[
              run_chunk(model, cache, tokens[i : i + 1], start=i)
              for i in range(8, 14)
          ],
      ])

    want_logits = eager(reference)
    float_logits = eager(float_reference)
    runner = TfliteRunner(tflite_path)
    got = [(7, runner.run("prefill_8", tokens[:8], start=0)[0, 0])]
    for i in range(8, 14):
      got.append((i, runner.run("decode", tokens[i : i + 1], start=i)[0, 0]))
    errors = [float(np.abs(g - want_logits[i]).max()) for i, g in got]
    float_errors = [float(np.abs(g - float_logits[i]).max()) for i, g in got]
    spread = float(np.abs(want_logits).max())
    logging.info(
        "Dense quant: max error vs quantized reference %.4f, vs float %.4f,"
        " logit magnitude %.3f.",
        max(errors),
        max(float_errors),
        spread,
    )
    for _, logits in got:
      self.assertTrue(np.isfinite(logits).all())
    self.assertLess(max(errors), _DENSE_QUANT_TOLERANCE * spread)
    # The graph holds the quantized weights: it is closer to the quantized
    # reference than to the float model.
    self.assertLess(max(errors), max(float_errors))

  def test_emit_odml_lut_moe_header_and_export(self):
    # Standard Castagnoli CRC-32C check value.
    self.assertEqual(patch.crc32c(b"123456789"), 0xE3069283)
    region0 = patch.serialize_lut_moe_bank_header(
        num_experts=512,
        model_dim=2048,
        hidden_dim=1024,
        activation_limit=16.0,
    )
    self.assertLen(region0, 8192)
    self.assertEqual(region0[:8], b"ODMLLUTM")
    self.assertEqual(
        int.from_bytes(region0[124:128], "little"),
        patch.crc32c(region0[:124]),
    )
    self.assertTrue(all(b == 0 for b in region0[128:]))

    out_dir = self.create_tempdir().full_path
    report = export_main.run_export(
        input_dir=self.fixture.directory,
        output_dir=out_dir,
        max_blocks=3,
        prefill_lengths=[8],
        cache_length=32,
        externalize_experts=True,
        emit_odml_lut_moe=True,
        verify_export=True,
    )
    self.assertEqual(report["verification"]["problems"], [])
    self.assertEqual(
        report["verification"]["marker_counts"]["decode"][
            verify.LUT_MOE_MARKER
        ],
        1,
    )
    self.assertNotIn(
        verify.MOE_MARKER, report["verification"]["marker_counts"]["decode"]
    )


if __name__ == "__main__":
  absltest.main()
