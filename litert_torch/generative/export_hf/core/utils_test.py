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
"""Unit tests for `export_hf.core.utils`."""

import dataclasses
from typing import Any

from absl.testing import absltest
from litert_torch.generative.export_hf.core import utils


@dataclasses.dataclass
class _NewStyleOutput:
  logits: Any = None
  cache: Any = None


@dataclasses.dataclass
class _LegacyStyleOutput:
  logits: Any = None
  past_key_values: Any = None


@dataclasses.dataclass
class _CachelessOutput:
  logits: Any = None


class _PlainOutput:
  pass


class UtilsTest(absltest.TestCase):

  def test_model_output_cache_kwargs_uses_cache_when_declared(self):
    sentinel = object()
    self.assertEqual(
        utils.model_output_cache_kwargs(_NewStyleOutput, sentinel),
        {"cache": sentinel},
    )
    self.assertEqual(
        utils.model_output_cache_kwargs(_NewStyleOutput, None),
        {"cache": None},
    )

  def test_model_output_cache_kwargs_uses_past_key_values_when_legacy(self):
    sentinel = object()
    self.assertEqual(
        utils.model_output_cache_kwargs(_LegacyStyleOutput, sentinel),
        {"past_key_values": sentinel},
    )
    self.assertEqual(
        utils.model_output_cache_kwargs(_LegacyStyleOutput, None),
        {"past_key_values": None},
    )

  def test_model_output_cache_kwargs_falls_back_when_field_missing(self):
    sentinel = object()
    self.assertEqual(
        utils.model_output_cache_kwargs(_CachelessOutput, sentinel),
        {"past_key_values": sentinel},
    )
    self.assertEqual(
        utils.model_output_cache_kwargs(_PlainOutput, sentinel),
        {"past_key_values": sentinel},
    )


if __name__ == "__main__":
  absltest.main()
