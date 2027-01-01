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
import copy
import json
import os
import tempfile
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
from litert_torch.generative.export_hf.model_ext.nemochonk import config as config_lib
from litert_torch.generative.export_hf.model_ext.nemochonk import tekken_tokenizer
import regex
import transformers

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


if __name__ == "__main__":
  absltest.main()
