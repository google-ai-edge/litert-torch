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
"""Converts a Tekken (Tiktoken-style) `tekken.json` to a HF `tokenizer.json`.

Token ids are preserved: special and control tokens keep ids
`0 .. num_special - 1`, and the byte-level BPE token of rank `r` gets id
`num_special + r`. The Tekken pre-tokenization regex is kept as is, and the BPE
merges are rebuilt in rank order so that the HF tokenizer reproduces the
rank-priority merges of the original tokenizer.
"""

import base64
from collections.abc import Mapping, Sequence
import json
import os
from typing import Any

_DEFAULT_NUM_SPECIAL_TOKENS = 1000

# Token strings that fill the standard special-token roles when present.
_ROLE_TOKENS = (
    ("bos_token", "<s>"),
    ("eos_token", "</s>"),
    ("pad_token", "<pad>"),
    ("unk_token", "<unk>"),
)


def bytes_to_unicode() -> dict[int, str]:
  """Returns the GPT-2 / HF ByteLevel byte-to-Unicode bijection."""
  bs = (
      list(range(ord("!"), ord("~") + 1))
      + list(range(ord("¡"), ord("¬") + 1))
      + list(range(ord("®"), ord("ÿ") + 1))
  )
  cs = list(bs)
  n = 0
  for b in range(256):
    if b not in bs:
      bs.append(b)
      cs.append(256 + n)
      n += 1
  return {b: chr(c) for b, c in zip(bs, cs)}


def _bytes_to_bpe_str(raw: bytes, byte_encoder: Mapping[int, str]) -> str:
  return "".join(byte_encoder[b] for b in raw)


def _bpe_split_to_pair(
    raw: bytes,
    max_rank: int,
    bytes_to_rank: Mapping[bytes, int],
) -> tuple[bytes, bytes]:
  """Splits `raw` into the two BPE pieces whose merge produces it.

  Repeatedly merges the adjacent pair whose concatenation has the smallest rank
  below `max_rank` until two pieces remain, which is the rank-priority merge
  order of the original tokenizer.

  Args:
    raw: Bytes of the vocabulary entry (at least two bytes).
    max_rank: The rank of `raw`; only merges of lower rank are allowed.
    bytes_to_rank: Maps token bytes to rank.

  Returns:
    The `(left, right)` pair whose merge produces `raw`.

  Raises:
    ValueError: If `raw` cannot be built from lower-rank tokens.
  """
  if len(raw) < 2:
    raise ValueError(f"Expected multi-byte token for BPE merge, got {raw!r}")
  parts = [raw[i : i + 1] for i in range(len(raw))]
  while len(parts) > 2:
    best_rank = max_rank
    best_idx = -1
    for i in range(len(parts) - 1):
      rank = bytes_to_rank.get(parts[i] + parts[i + 1])
      if rank is not None and rank < best_rank:
        best_rank = rank
        best_idx = i
    if best_idx < 0:
      raise ValueError(
          f"Unable to reconstruct BPE merge for rank {max_rank} ({raw!r});"
          f" remaining parts: {parts!r}"
      )
    parts[best_idx : best_idx + 2] = [parts[best_idx] + parts[best_idx + 1]]
  return parts[0], parts[1]


def _tekken_layout(
    tekken: Mapping[str, Any],
) -> tuple[Mapping[str, Any], Sequence[Any], Sequence[Any], int, int]:
  """Returns `(config, special_tokens, vocab, num_special, num_bpe_tokens)`."""
  config = tekken.get("config")
  if not isinstance(config, Mapping):
    raise ValueError("tekken.json missing 'config' object.")
  special_tokens = tekken.get("special_tokens")
  vocab = tekken.get("vocab")
  if (
      not isinstance(special_tokens, Sequence)
      or isinstance(special_tokens, (str, bytes))
      or not isinstance(vocab, Sequence)
      or isinstance(vocab, (str, bytes))
  ):
    raise ValueError("tekken.json missing 'special_tokens' or 'vocab' arrays.")
  num_special = int(
      config.get("default_num_special_tokens", _DEFAULT_NUM_SPECIAL_TOKENS)
  )
  default_vocab_size = int(config.get("default_vocab_size", 0))
  if default_vocab_size <= 0:
    default_vocab_size = num_special + len(vocab)
  num_bpe_tokens = default_vocab_size - num_special
  if num_bpe_tokens < 256:
    raise ValueError(
        f"Expected at least 256 BPE byte tokens, got {num_bpe_tokens}."
    )
  if len(vocab) < num_bpe_tokens:
    raise ValueError(
        f"tekken.json vocab has {len(vocab)} entries, fewer than required"
        f" {num_bpe_tokens}."
    )
  return config, special_tokens, vocab, num_special, num_bpe_tokens


def convert_tekken_dict_to_hf(tekken: Mapping[str, Any]) -> dict[str, Any]:
  """Converts a parsed `tekken.json` into a HF `tokenizer.json` dictionary.

  Args:
    tekken: The parsed `tekken.json`.

  Returns:
    A dictionary in the HuggingFace `tokenizers` JSON schema.

  Raises:
    ValueError: If required fields are missing or ranks are invalid.
  """
  config, special_tokens, vocab_raw, num_special, num_bpe_tokens = (
      _tekken_layout(tekken)
  )
  pattern = config.get("pattern")
  if not isinstance(pattern, str) or not pattern:
    raise ValueError("tekken.json config missing regex 'pattern'.")

  byte_encoder = bytes_to_unicode()
  vocab: dict[str, int] = {}
  added_tokens: list[dict[str, Any]] = []
  seen_special_ranks: set[int] = set()

  # 1. Special and control tokens keep ids `0 .. num_special - 1`. Only control
  # tokens are marked special, so non-control markers survive decoding with
  # `skip_special_tokens`.
  for entry in special_tokens:
    rank = int(entry["rank"])
    if rank < 0 or rank >= num_special:
      continue
    if rank in seen_special_ranks:
      raise ValueError(f"Duplicate special token rank: {rank}")
    seen_special_ranks.add(rank)
    token_str = str(entry["token_str"])
    vocab[token_str] = rank
    added_tokens.append({
        "id": rank,
        "content": token_str,
        "single_word": False,
        "lstrip": False,
        "rstrip": False,
        "normalized": False,
        "special": bool(entry.get("is_control", True)),
    })

  # Unused ranks get placeholders so that ids stay dense.
  for rank in range(num_special):
    if rank not in seen_special_ranks:
      placeholder = f"<SPECIAL_{rank}>"
      vocab[placeholder] = rank
      added_tokens.append({
          "id": rank,
          "content": placeholder,
          "single_word": False,
          "lstrip": False,
          "rstrip": False,
          "normalized": False,
          "special": True,
      })
  added_tokens.sort(key=lambda item: item["id"])

  # 2. Byte-level BPE tokens: id `num_special + rank`.
  rank_to_bytes: list[bytes] = [b""] * num_bpe_tokens
  bytes_to_rank: dict[bytes, int] = {}
  for idx in range(num_bpe_tokens):
    entry = vocab_raw[idx]
    rank = int(entry["rank"])
    if rank != idx:
      raise ValueError(f"Expected contiguous BPE rank {idx}, found {rank}.")
    raw = base64.b64decode(entry["token_bytes"])
    rank_to_bytes[rank] = raw
    bytes_to_rank[raw] = rank
    bpe_str = _bytes_to_bpe_str(raw, byte_encoder)
    token_id = num_special + rank
    if bpe_str in vocab:
      raise ValueError(
          "Vocabulary collision between special token and BPE token"
          f" {bpe_str!r} (id {token_id})."
      )
    vocab[bpe_str] = token_id

  # 3. Merges for ranks >= 256, in rank order.
  merges: list[tuple[str, str]] = []
  for rank in range(256, num_bpe_tokens):
    left, right = _bpe_split_to_pair(rank_to_bytes[rank], rank, bytes_to_rank)
    merges.append((
        _bytes_to_bpe_str(left, byte_encoder),
        _bytes_to_bpe_str(right, byte_encoder),
    ))

  return {
      "version": "1.0",
      "truncation": None,
      "padding": None,
      "added_tokens": added_tokens,
      "normalizer": None,
      "pre_tokenizer": {
          "type": "Sequence",
          "pretokenizers": [
              {
                  "type": "Split",
                  "pattern": {"Regex": pattern},
                  "behavior": "Isolated",
                  "invert": False,
              },
              {
                  "type": "ByteLevel",
                  "add_prefix_space": False,
                  "trim_offsets": False,
                  "use_regex": False,
              },
          ],
      },
      "post_processor": None,
      "decoder": {
          "type": "ByteLevel",
          "add_prefix_space": False,
          "trim_offsets": False,
          "use_regex": False,
      },
      "model": {
          "type": "BPE",
          "dropout": None,
          "unk_token": None,
          "continuing_subword_prefix": None,
          "end_of_word_suffix": None,
          "fuse_unk": False,
          "byte_fallback": False,
          "ignore_merges": False,
          "vocab": vocab,
          "merges": merges,
      },
  }


def _role_tokens(tekken: Mapping[str, Any]) -> dict[str, tuple[str, int]]:
  """Maps `bos_token` etc. to `(token_str, id)` for the roles that exist."""
  _, special_tokens, _, num_special, _ = _tekken_layout(tekken)
  ids = {
      str(entry["token_str"]): int(entry["rank"])
      for entry in special_tokens
      if 0 <= int(entry["rank"]) < num_special
  }
  return {
      role: (token, ids[token]) for role, token in _ROLE_TOKENS if token in ids
  }


def special_token_ids(tekken: Mapping[str, Any]) -> dict[str, int]:
  """Returns `{'bos_token_id': ..., 'eos_token_id': ..., ...}` from Tekken.

  Args:
    tekken: The parsed `tekken.json`.

  Returns:
    The ids of the beginning-of-sequence, end-of-sequence, padding and unknown
    tokens that the tokenizer defines.
  """
  return {
      f"{role}_id": token_id
      for role, (_, token_id) in _role_tokens(tekken).items()
  }


def build_tokenizer_config(tekken: Mapping[str, Any]) -> dict[str, Any]:
  """Returns a `tokenizer_config.json` for the converted tokenizer.

  Args:
    tekken: The parsed `tekken.json`.

  Returns:
    A config that loads the converted `tokenizer.json` as a
    `PreTrainedTokenizerFast` with its special tokens assigned.
  """
  config: dict[str, Any] = {
      "tokenizer_class": "PreTrainedTokenizerFast",
      "clean_up_tokenization_spaces": False,
  }
  for role, (token, _) in _role_tokens(tekken).items():
    config[role] = token
  return config


def convert_tekken_file_to_hf(
    tekken_path: str | os.PathLike[str],
    output_path: str | os.PathLike[str],
) -> dict[str, Any]:
  """Converts `tekken_path` and writes the HF `tokenizer.json`.

  Args:
    tekken_path: Path of the `tekken.json` to read.
    output_path: Path of the `tokenizer.json` to write.

  Returns:
    The converted tokenizer dictionary.
  """
  with open(tekken_path, "rb") as f:
    tekken = json.load(f)
  hf_tokenizer = convert_tekken_dict_to_hf(tekken)
  output_dir = os.path.dirname(os.fspath(output_path))
  if output_dir:
    os.makedirs(output_dir, exist_ok=True)
  with open(output_path, "w", encoding="utf-8") as f:
    json.dump(hf_tokenizer, f, ensure_ascii=False)
  return hf_tokenizer
