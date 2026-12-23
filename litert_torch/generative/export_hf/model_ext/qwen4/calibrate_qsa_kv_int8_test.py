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
"""Unit tests for calibrate_qsa_kv_int8 tokenizer loading."""

import json
import os

from absl.testing import absltest
from litert_torch.generative.export_hf.model_ext.qwen4 import calibrate_qsa_kv_int8 as calib


def _write_tokenizer_dir(
    path: str,
    tokenizer_config: dict[str, object],
    vocab: dict[str, int] | None = None,
) -> None:
  os.makedirs(path, exist_ok=True)
  if vocab is None:
    vocab = {"hello": 0, "world": 1, "[UNK]": 2}
  # Minimal WordLevel `tokenizers` JSON (no custom code).
  tokenizer_json = {
      "version": "1.0",
      "truncation": None,
      "padding": None,
      "added_tokens": [],
      "normalizer": None,
      "pre_tokenizer": {"type": "Whitespace"},
      "post_processor": None,
      "decoder": None,
      "model": {
          "type": "WordLevel",
          "vocab": vocab,
          "unk_token": "[UNK]",
      },
  }
  with open(os.path.join(path, "tokenizer.json"), "w") as f:
    json.dump(tokenizer_json, f)
  with open(os.path.join(path, "tokenizer_config.json"), "w") as f:
    json.dump(tokenizer_config, f)


class LoadTokenizerTest(absltest.TestCase):

  def test_remote_code_tokenizer_falls_back_to_tokenizer_json(self):
    model_dir = self.create_tempdir().full_path
    _write_tokenizer_dir(
        model_dir,
        {
            "tokenizer_class": "FakeQwenTokenizer",
            "auto_map": {
                "AutoTokenizer": ["tokenization_fake.FakeQwenTokenizer", None]
            },
        },
    )
    tokenizer = calib.load_tokenizer(model_dir)
    self.assertEqual(
        tokenizer.encode("hello world", add_special_tokens=False), [0, 1]
    )

  def test_prefers_tokenizer_compat_dir(self):
    model_dir = self.create_tempdir().full_path
    _write_tokenizer_dir(
        model_dir,
        {"tokenizer_class": "DefinitelyNotATokenizerClass"},
        vocab={"[UNK]": 0, "hello": 10, "world": 20},
    )
    _write_tokenizer_dir(
        os.path.join(model_dir, "tokenizer-compat"),
        {"tokenizer_class": "PreTrainedTokenizerFast"},
        vocab={"hello": 0, "world": 1, "[UNK]": 2},
    )
    tokenizer = calib.load_tokenizer(model_dir)
    self.assertEqual(
        tokenizer.encode("world hello", add_special_tokens=False), [1, 0]
    )


if __name__ == "__main__":
  absltest.main()
