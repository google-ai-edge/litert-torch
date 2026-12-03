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
"""Unit tests for `export_hf.core.export_utils`."""

from __future__ import annotations

import os
import tempfile

from absl.testing import absltest
from litert_torch import converter_v2
from litert_torch.generative.export_hf.core import checkpoint_utils
from litert_torch.generative.export_hf.core import export_utils
from litert_torch.generative.export_hf.core import exportable_module_config
from litert_torch.generative.export_hf.core import weights_loader as weights_loader_lib
import safetensors.torch
import torch
from torch import nn


class _TinyLinear(nn.Module):

  def __init__(self):
    super().__init__()
    self.proj = nn.Linear(4, 4)

  def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
    return {'y': self.proj(x)}

  def forward_alt(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
    return {'y': self.proj(x) + 1.0}


class ExportUtilsTest(absltest.TestCase):

  def test_method_signature(self):
    class _Dual(nn.Module):

      def forward_a(self, x: torch.Tensor) -> torch.Tensor:
        return x * 2.0

    sig = export_utils.MethodSignature(_Dual(), 'forward_a')
    torch.testing.assert_close(sig(torch.ones(2)), torch.full((2,), 2.0))
    with self.assertRaises(AttributeError):
      export_utils.MethodSignature(_Dual(), 'missing')

  def test_parse_bool_flag(self):
    for truthy in (True, 1, 'true', 'TRUE', ' 1 ', 'yes', 'y', 'on'):
      self.assertTrue(export_utils.parse_bool_flag(truthy))
    for falsy in (False, 0, 'false', 'FALSE', '0', 'no', 'n', 'off'):
      self.assertFalse(export_utils.parse_bool_flag(falsy))
    self.assertTrue(export_utils.parse_bool_flag(None, default=True))
    self.assertFalse(export_utils.parse_bool_flag(None, default=False))
    for invalid in ('maybe', '', 2, -1, 0.0, 1.0, [True]):
      with self.assertRaises(ValueError):
        export_utils.parse_bool_flag(invalid, flag_name='my_flag')

  def test_parse_int_flag(self):
    self.assertEqual(export_utils.parse_int_flag(42), 42)
    self.assertEqual(export_utils.parse_int_flag(' 16 '), 16)
    self.assertEqual(export_utils.parse_int_flag(None, default=7), 7)
    self.assertEqual(
        export_utils.parse_int_flag('10', min_value=1, max_value=10), 10
    )
    with self.assertRaises(ValueError):
      export_utils.parse_int_flag(None)
    with self.assertRaises(ValueError):
      export_utils.parse_int_flag(True)
    with self.assertRaises(ValueError):
      export_utils.parse_int_flag('3.14')
    with self.assertRaises(ValueError):
      export_utils.parse_int_flag('   ')
    with self.assertRaises(ValueError):
      export_utils.parse_int_flag(3.14)
    with self.assertRaises(ValueError):
      export_utils.parse_int_flag(0, min_value=1)
    with self.assertRaises(ValueError):
      export_utils.parse_int_flag(11, max_value=10)

  def test_resolve_targets(self):
    self.assertEqual(
        export_utils.resolve_targets('a, b ,c'),
        frozenset({'a', 'b', 'c'}),
    )
    self.assertEqual(
        export_utils.resolve_targets(['x', ' y ']),
        frozenset({'x', 'y'}),
    )
    self.assertEqual(export_utils.resolve_targets(None), frozenset({'all'}))
    self.assertEqual(export_utils.resolve_targets('  ,  '), frozenset({'all'}))
    self.assertEqual(export_utils.resolve_targets([]), frozenset({'all'}))
    cfg = exportable_module_config.ExportableModuleConfig(
        model='dummy',
        extra_kwargs={'targets': 'text_embedder, vae'},
    )
    self.assertEqual(
        export_utils.resolve_targets(cfg),
        frozenset({'text_embedder', 'vae'}),
    )

  def test_export_and_quantize_subgraph_v1_single_and_multi_signature(self):
    with tempfile.TemporaryDirectory() as tmp:
      mod = _TinyLinear().eval()
      sample_x = torch.zeros(1, 4, dtype=torch.float32)

      # Single serving_default signature into a nested non-existent parent dir
      # + move to .bin.
      fp32_path = os.path.join(tmp, 'nested_out', 'single_fp32.tflite')
      bin_path = os.path.join(tmp, 'single.bin')
      out = export_utils.export_and_quantize_subgraph(
          [('serving_default', mod, {'x': sample_x})],
          fp32_path,
          quantization_recipe='none',
          use_v2=False,
          final_output_path=bin_path,
      )
      self.assertEqual(out, bin_path)
      self.assertTrue(os.path.isfile(bin_path))
      self.assertFalse(os.path.exists(fp32_path))

      # Multi-signature V1 conversion.
      dual_path = os.path.join(tmp, 'dual_fp32.tflite')
      out_dual = export_utils.export_and_quantize_subgraph(
          [
              ('primary', mod, {'x': sample_x}),
              (
                  'alt',
                  export_utils.MethodSignature(mod, 'forward_alt'),
                  {'x': sample_x},
              ),
          ],
          dual_path,
          quantization_recipe=None,
          use_v2=False,
      )
      self.assertEqual(out_dual, dual_path)
      self.assertTrue(os.path.isfile(dual_path))

      with self.assertRaises(ValueError):
        export_utils.export_and_quantize_subgraph([], dual_path)

      with self.assertRaisesRegex(RuntimeError, 'Converter V2 is required'):
        export_utils.export_and_quantize_subgraph(
            [('serving_default', mod, {'x': sample_x})],
            dual_path,
            use_v2=False,
            weights_loader=lambda name: torch.zeros(1),
        )

  def test_export_and_quantize_subgraph_v2_meta_streaming_new_intermediates_dir(
      self,
  ):
    if not converter_v2.is_supported():
      self.skipTest('Converter V2 not supported in this build.')
    with tempfile.TemporaryDirectory() as tmp:
      ckpt_dir = os.path.join(tmp, 'ckpt')
      os.makedirs(ckpt_dir)
      safetensors.torch.save_file(
          {
              'proj.weight': torch.eye(4, dtype=torch.float16),
              'proj.bias': torch.zeros(4, dtype=torch.float16),
          },
          os.path.join(ckpt_dir, 'model.safetensors'),
      )
      with weights_loader_lib.init_params_on_meta():
        mod = _TinyLinear().eval()
      sample_x = torch.zeros(1, 4, dtype=torch.float32, device='meta')
      out_path = os.path.join(tmp, 'v2_fp32.tflite')
      inter_dir = os.path.join(tmp, 'v2_inter')
      with weights_loader_lib.HFCheckpointWeightsLoader(ckpt_dir) as base_wl:
        wl = checkpoint_utils.float32_weights_loader(base_wl)
        result = export_utils.export_and_quantize_subgraph(
            [('serving_default', mod, {'x': sample_x})],
            out_path,
            quantization_recipe='none',
            use_v2=True,
            weights_loader=wl,
            intermediates_dir=inter_dir,
        )
      self.assertEqual(result, out_path)
      self.assertTrue(os.path.isfile(out_path))
      self.assertFalse(os.path.exists(inter_dir))

  def test_export_and_quantize_subgraph_v2_preserves_existing_intermediates_dir(
      self,
  ):
    if not converter_v2.is_supported():
      self.skipTest('Converter V2 not supported in this build.')
    with tempfile.TemporaryDirectory() as tmp:
      shared_dir = os.path.join(tmp, 'shared')
      os.makedirs(shared_dir)
      sentinel_path = os.path.join(shared_dir, 'keep_me.txt')
      with open(sentinel_path, 'w') as f:
        f.write('do not delete')

      mod = _TinyLinear().eval()
      sample_x = torch.zeros(1, 4, dtype=torch.float32)
      # Place output_path inside the pre-existing intermediates_dir as well.
      out_path = os.path.join(shared_dir, 'exported.tflite')
      result = export_utils.export_and_quantize_subgraph(
          [('serving_default', mod, {'x': sample_x})],
          out_path,
          quantization_recipe='none',
          use_v2=True,
          intermediates_dir=shared_dir,
      )
      self.assertEqual(result, out_path)
      self.assertTrue(os.path.isdir(shared_dir))
      self.assertTrue(os.path.isfile(sentinel_path))
      self.assertTrue(os.path.isfile(out_path))
      # Only the sentinel and exported model remain (scratch subdir deleted).
      self.assertEqual(
          sorted(os.listdir(shared_dir)),
          ['exported.tflite', 'keep_me.txt'],
      )


if __name__ == '__main__':
  absltest.main()
