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
"""Unit tests for `export_hf.core.checkpoint_utils`."""

from __future__ import annotations

import json
import os
import sys
import tempfile
from unittest import mock

from absl.testing import absltest
from litert_torch.generative.export_hf.core import checkpoint_utils
import safetensors.torch
import torch
from torch import nn


class CheckpointUtilsTest(absltest.TestCase):

  def test_read_json_if_exists(self):
    with tempfile.TemporaryDirectory() as tmp:
      missing = os.path.join(tmp, 'missing.json')
      self.assertEqual(checkpoint_utils.read_json_if_exists(missing), {})

      valid = os.path.join(tmp, 'config.json')
      with open(valid, 'w', encoding='utf-8') as f:
        json.dump({'model_type': 'omni', 'hidden_size': 32}, f)
      self.assertEqual(
          checkpoint_utils.read_json_if_exists(valid),
          {'model_type': 'omni', 'hidden_size': 32},
      )

      bad = os.path.join(tmp, 'list.json')
      with open(bad, 'w', encoding='utf-8') as f:
        json.dump([1, 2, 3], f)
      with self.assertRaises(ValueError):
        checkpoint_utils.read_json_if_exists(bad)

  def test_list_safetensors_shards_single_and_sharded(self):
    with tempfile.TemporaryDirectory() as tmp:
      # Single model.safetensors.
      single_dir = os.path.join(tmp, 'single')
      os.makedirs(single_dir)
      single_path = os.path.join(single_dir, 'model.safetensors')
      safetensors.torch.save_file({'a': torch.zeros(2)}, single_path)
      self.assertEqual(
          checkpoint_utils.list_safetensors_shards(single_dir),
          [os.path.realpath(single_path)],
      )

      # Indexed diffusion_pytorch_model shards.
      sharded_dir = os.path.join(tmp, 'sharded')
      os.makedirs(sharded_dir)
      s1 = os.path.join(sharded_dir, 'part-00001.safetensors')
      s2 = os.path.join(sharded_dir, 'part-00002.safetensors')
      safetensors.torch.save_file({'w1': torch.ones(2)}, s1)
      safetensors.torch.save_file({'w2': torch.ones(3)}, s2)
      with open(
          os.path.join(
              sharded_dir, 'diffusion_pytorch_model.safetensors.index.json'
          ),
          'w',
          encoding='utf-8',
      ) as f:
        json.dump(
            {
                'weight_map': {
                    'w1': 'part-00001.safetensors',
                    'w2': 'part-00002.safetensors',
                }
            },
            f,
        )
      self.assertEqual(
          checkpoint_utils.list_safetensors_shards(sharded_dir),
          [os.path.realpath(s1), os.path.realpath(s2)],
      )

  def test_list_safetensors_shards_exclude_prefixes_and_fallback(self):
    with tempfile.TemporaryDirectory() as tmp:
      hf_shard = os.path.join(tmp, 'model-00001.safetensors')
      cons_shard = os.path.join(tmp, 'consolidated.safetensors')
      safetensors.torch.save_file({'a': torch.zeros(1)}, hf_shard)
      safetensors.torch.save_file({'b': torch.zeros(1)}, cons_shard)

      selected = checkpoint_utils.list_safetensors_shards(
          tmp, exclude_prefixes=('consolidated',)
      )
      self.assertEqual(selected, [os.path.realpath(hf_shard)])

      # Fallback when every file matches exclude_prefixes.
      only_cons_dir = os.path.join(tmp, 'only_cons')
      os.makedirs(only_cons_dir)
      only_cons = os.path.join(only_cons_dir, 'consolidated.safetensors')
      safetensors.torch.save_file({'b': torch.zeros(1)}, only_cons)
      self.assertEqual(
          checkpoint_utils.list_safetensors_shards(
              only_cons_dir, exclude_prefixes=('consolidated',)
          ),
          [os.path.realpath(only_cons)],
      )

  def test_list_safetensors_shards_rejects_traversal_and_bad_entries(self):
    with tempfile.TemporaryDirectory() as tmp:
      outside = os.path.join(tmp, 'outside.safetensors')
      safetensors.torch.save_file({'secret': torch.ones(1)}, outside)

      ckpt_dir = os.path.join(tmp, 'ckpt')
      os.makedirs(ckpt_dir)
      index_path = os.path.join(ckpt_dir, 'model.safetensors.index.json')

      # 1. Parent traversal `../`.
      with open(index_path, 'w', encoding='utf-8') as f:
        json.dump({'weight_map': {'k': '../outside.safetensors'}}, f)
      with self.assertRaisesRegex(ValueError, 'escapes'):
        checkpoint_utils.list_safetensors_shards(ckpt_dir)

      # 2. Absolute path.
      with open(index_path, 'w', encoding='utf-8') as f:
        json.dump({'weight_map': {'k': outside}}, f)
      with self.assertRaisesRegex(ValueError, 'Absolute'):
        checkpoint_utils.list_safetensors_shards(ckpt_dir)

      # 3. Escaping symlink inside checkpoint_dir.
      escape_link = os.path.join(ckpt_dir, 'link.safetensors')
      os.symlink(outside, escape_link)
      with open(index_path, 'w', encoding='utf-8') as f:
        json.dump({'weight_map': {'k': 'link.safetensors'}}, f)
      with self.assertRaisesRegex(ValueError, 'escapes'):
        checkpoint_utils.list_safetensors_shards(ckpt_dir)

      # 4. Empty string, whitespace, non-string, and current dir `.`.
      for bad_value in ('', '   ', 123, None, ['a.safetensors'], '.'):
        with open(index_path, 'w', encoding='utf-8') as f:
          json.dump({'weight_map': {'k': bad_value}}, f)
        with self.assertRaises(ValueError):
          checkpoint_utils.list_safetensors_shards(ckpt_dir)

      # 5. Missing referenced shard raises FileNotFoundError.
      with open(index_path, 'w', encoding='utf-8') as f:
        json.dump({'weight_map': {'k': 'does_not_exist.safetensors'}}, f)
      with self.assertRaises(FileNotFoundError):
        checkpoint_utils.list_safetensors_shards(ckpt_dir)

      # 6. Empty or non-Mapping weight_map raises ValueError.
      for bad_map in ({}, 123, ['a.safetensors'], None):
        with open(index_path, 'w', encoding='utf-8') as f:
          json.dump({'weight_map': bad_map}, f)
        with self.assertRaises(ValueError):
          checkpoint_utils.list_safetensors_shards(ckpt_dir)

  def test_list_safetensors_shards_rejects_unindexed_escaping_symlink(self):
    with tempfile.TemporaryDirectory() as tmp:
      outside = os.path.join(tmp, 'outside.safetensors')
      safetensors.torch.save_file({'x': torch.ones(1)}, outside)
      ckpt_dir = os.path.join(tmp, 'ckpt')
      os.makedirs(ckpt_dir)
      os.symlink(outside, os.path.join(ckpt_dir, 'model.safetensors'))
      with self.assertRaisesRegex(ValueError, 'escapes'):
        checkpoint_utils.list_safetensors_shards(ckpt_dir)

  def test_list_safetensors_shards_rejects_escaping_index_symlink_and_traversal(
      self,
  ):
    with tempfile.TemporaryDirectory() as tmp:
      outside_index = os.path.join(tmp, 'outside.index.json')
      with open(outside_index, 'w', encoding='utf-8') as f:
        json.dump({'weight_map': {'k': 'part.safetensors'}}, f)

      ckpt_dir = os.path.join(tmp, 'ckpt')
      os.makedirs(ckpt_dir)
      safetensors.torch.save_file(
          {'k': torch.ones(1)}, os.path.join(ckpt_dir, 'part.safetensors')
      )

      # 1. Symlinked index file pointing outside checkpoint_dir.
      index_link = os.path.join(ckpt_dir, 'model.safetensors.index.json')
      os.symlink(outside_index, index_link)
      with self.assertRaisesRegex(ValueError, 'escapes'):
        checkpoint_utils.list_safetensors_shards(ckpt_dir)
      os.unlink(index_link)

      # 2. Parent traversal `../` in index_filenames.
      with self.assertRaisesRegex(ValueError, 'escapes'):
        checkpoint_utils.list_safetensors_shards(
            ckpt_dir, index_filenames=('../outside.index.json',)
        )

      # 3. Absolute path in index_filenames.
      with self.assertRaisesRegex(ValueError, 'Absolute'):
        checkpoint_utils.list_safetensors_shards(
            ckpt_dir, index_filenames=(outside_index,)
        )

  def test_resolve_checkpoint_dir_local_and_hub_lazy(self):
    with tempfile.TemporaryDirectory() as tmp:
      # Local dir returns immediately without invoking huggingface_hub.
      self.assertEqual(checkpoint_utils.resolve_checkpoint_dir(tmp), tmp)

      # Remote repo ID uses lazy huggingface_hub.snapshot_download.
      cached_dir = os.path.join(tmp, 'cached')
      os.makedirs(cached_dir)
      safetensors.torch.save_file(
          {'w': torch.zeros(1)}, os.path.join(cached_dir, 'model.safetensors')
      )
      fake_errors = mock.MagicMock()
      fake_errors.LocalEntryNotFoundError = KeyError
      fake_hub = mock.MagicMock()
      fake_hub.errors = fake_errors
      fake_hub.snapshot_download.return_value = cached_dir

      with mock.patch.dict(
          sys.modules,
          {'huggingface_hub': fake_hub, 'huggingface_hub.errors': fake_errors},
      ):
        resolved = checkpoint_utils.resolve_checkpoint_dir('org/repo')
      self.assertEqual(resolved, cached_dir)
      fake_hub.snapshot_download.assert_called_once_with(
          'org/repo',
          allow_patterns=['*.safetensors', '*.json'],
          local_files_only=True,
      )

  def test_keys_verification_and_state_dict_loading(self):
    with tempfile.TemporaryDirectory() as tmp:
      tensors = {
          'enc.weight': torch.ones(2, 3, dtype=torch.float16),
          'enc.bias': torch.zeros(2, dtype=torch.float16),
          'dec.ids': torch.tensor([1, 2, 3], dtype=torch.int32),
          'optional.scale': torch.tensor([1.0], dtype=torch.float32),
      }
      safetensors.torch.save_file(
          tensors, os.path.join(tmp, 'model.safetensors')
      )

      keys = checkpoint_utils.list_checkpoint_keys(tmp)
      self.assertEqual(keys, set(tensors.keys()))

      found = checkpoint_utils.verify_checkpoint_keys(
          tmp,
          expected_keys={'enc.weight', 'enc.bias', 'dec.ids'},
          optional_keys={'optional.scale'},
      )
      self.assertEqual(found, set(tensors.keys()))

      with self.assertRaisesRegex(ValueError, 'missing'):
        checkpoint_utils.verify_checkpoint_keys(
            tmp, expected_keys={'enc.weight', 'not.here'}
        )

      with self.assertRaisesRegex(ValueError, 'unexpected'):
        checkpoint_utils.verify_checkpoint_keys(
            tmp, expected_keys={'enc.weight'}
        )

      # allow_extra=True permits additional keys.
      checkpoint_utils.verify_checkpoint_keys(
          tmp, expected_keys={'enc.weight'}, allow_extra=True
      )

      # Filtered load with strip_prefix and dtype casting.
      sd = checkpoint_utils.load_safetensors_state_dict(
          tmp, prefixes=('enc.',), strip_prefix=True, dtype=torch.float32
      )
      self.assertEqual(set(sd.keys()), {'weight', 'bias'})
      self.assertEqual(sd['weight'].dtype, torch.float32)

      # Non-floating dtypes are preserved.
      full_sd = checkpoint_utils.load_safetensors_state_dict(
          tmp, dtype=torch.float32
      )
      self.assertEqual(full_sd['dec.ids'].dtype, torch.int32)

  def test_float32_loader_copy_and_cpu_loading(self):
    raw = {
        'proj.weight': torch.full((2, 3), 0.5, dtype=torch.float16),
        'proj.bias': torch.full((2,), -0.25, dtype=torch.float16),
        'flags': torch.tensor([True, False], dtype=torch.bool),
    }

    class _DummyLoader:

      def __init__(self):
        self.closed = False

      def __call__(self, name: str) -> torch.Tensor:
        return raw[name]

      def close(self) -> None:
        self.closed = True

    base = _DummyLoader()
    fp32_loader = checkpoint_utils.float32_weights_loader(base)
    self.assertEqual(fp32_loader('proj.weight').dtype, torch.float32)
    self.assertEqual(fp32_loader('flags').dtype, torch.bool)
    getattr(fp32_loader, 'close')()
    self.assertTrue(base.closed)

    mod = nn.Linear(3, 2)
    checkpoint_utils.load_module_weights_on_cpu(
        mod, fp32_loader, prefix='proj.'
    )
    torch.testing.assert_close(mod.weight, torch.full((2, 3), 0.5))
    torch.testing.assert_close(mod.bias, torch.full((2,), -0.25))

    with self.assertRaisesRegex(ValueError, 'shape mismatch'):
      checkpoint_utils.copy_tensor_checked(
          torch.zeros(2, 2), torch.ones(2, 3), 'bad.weight'
      )

  def test_open_filtered_hf_weights_loader_skips_consolidated(self):
    with tempfile.TemporaryDirectory() as tmp:
      safetensors.torch.save_file(
          {'layer.weight': torch.full((2, 2), 3.0)},
          os.path.join(tmp, 'model-00001.safetensors'),
      )
      safetensors.torch.save_file(
          {'layer.weight': torch.full((2, 2), -9.0)},
          os.path.join(tmp, 'consolidated.safetensors'),
      )
      with checkpoint_utils.open_filtered_hf_weights_loader(
          tmp, exclude_prefixes=('consolidated',)
      ) as loader:
        t = loader('layer.weight')
        torch.testing.assert_close(t, torch.full((2, 2), 3.0))

  def test_open_filtered_hf_weights_loader_subdir_diffusion_index(self):
    with tempfile.TemporaryDirectory() as tmp:
      sub = os.path.join(tmp, 'shards')
      os.makedirs(sub)
      safetensors.torch.save_file(
          {'w': torch.full((2, 2), 5.0)},
          os.path.join(sub, 'part.safetensors'),
      )
      with open(
          os.path.join(tmp, 'diffusion_pytorch_model.safetensors.index.json'),
          'w',
          encoding='utf-8',
      ) as f:
        json.dump({'weight_map': {'w': 'shards/part.safetensors'}}, f)
      with checkpoint_utils.open_filtered_hf_weights_loader(tmp) as loader:
        torch.testing.assert_close(loader('w'), torch.full((2, 2), 5.0))

  def test_open_filtered_hf_weights_loader_rejects_unvalidated_default_index(
      self,
  ):
    with tempfile.TemporaryDirectory() as tmp:
      outside_shard = os.path.join(tmp, 'outside.safetensors')
      safetensors.torch.save_file({'secret': torch.ones(1)}, outside_shard)
      outside_index = os.path.join(tmp, 'outside.index.json')
      with open(outside_index, 'w', encoding='utf-8') as f:
        json.dump({'weight_map': {'secret': 'outside.safetensors'}}, f)

      ckpt_dir = os.path.join(tmp, 'ckpt')
      os.makedirs(ckpt_dir)
      safetensors.torch.save_file(
          {'w': torch.ones(1)}, os.path.join(ckpt_dir, 'custom.safetensors')
      )
      with open(
          os.path.join(ckpt_dir, 'custom.safetensors.index.json'),
          'w',
          encoding='utf-8',
      ) as f:
        json.dump({'weight_map': {'w': 'custom.safetensors'}}, f)

      default_index = os.path.join(ckpt_dir, 'model.safetensors.index.json')

      # 1. Symlinked model.safetensors.index.json pointing outside ckpt_dir.
      os.symlink(outside_index, default_index)
      with self.assertRaisesRegex(ValueError, 'escapes'):
        with checkpoint_utils.open_filtered_hf_weights_loader(
            ckpt_dir, index_filenames=('custom.safetensors.index.json',)
        ):
          pass
      os.unlink(default_index)

      # 2. model.safetensors.index.json with a `../` traversal weight_map entry.
      with open(default_index, 'w', encoding='utf-8') as f:
        json.dump({'weight_map': {'secret': '../outside.safetensors'}}, f)
      with self.assertRaisesRegex(ValueError, 'escapes'):
        with checkpoint_utils.open_filtered_hf_weights_loader(
            ckpt_dir, index_filenames=('custom.safetensors.index.json',)
        ):
          pass

  def test_hf_hub_snapshot_blob_symlinks_end_to_end(self):
    with tempfile.TemporaryDirectory() as tmp:
      repo_cache = os.path.join(tmp, 'models--org--omni')
      blobs_dir = os.path.join(repo_cache, 'blobs')
      snapshot_dir = os.path.join(repo_cache, 'snapshots', 'rev12345')
      transformer_dir = os.path.join(snapshot_dir, 'transformer')
      os.makedirs(blobs_dir)
      os.makedirs(transformer_dir)

      blob_s1 = os.path.join(blobs_dir, 'aaa111')
      blob_s2 = os.path.join(blobs_dir, 'bbb222')
      blob_idx = os.path.join(blobs_dir, 'ccc333')
      blob_tx = os.path.join(blobs_dir, 'ddd444')
      safetensors.torch.save_file({'a': torch.full((2,), 1.5)}, blob_s1)
      safetensors.torch.save_file({'b': torch.full((3,), -2.0)}, blob_s2)
      safetensors.torch.save_file({'tx': torch.full((2,), 4.0)}, blob_tx)
      with open(blob_idx, 'w', encoding='utf-8') as f:
        json.dump(
            {
                'weight_map': {
                    'a': 'model-00001.safetensors',
                    'b': 'model-00002.safetensors',
                }
            },
            f,
        )

      os.symlink(
          '../../blobs/aaa111',
          os.path.join(snapshot_dir, 'model-00001.safetensors'),
      )
      os.symlink(
          '../../blobs/bbb222',
          os.path.join(snapshot_dir, 'model-00002.safetensors'),
      )
      os.symlink(
          '../../blobs/ccc333',
          os.path.join(snapshot_dir, 'model.safetensors.index.json'),
      )
      os.symlink(
          '../../../blobs/ddd444',
          os.path.join(transformer_dir, 'diffusion_pytorch_model.safetensors'),
      )

      # Offline cache hit succeeds without falling back to network download.
      fake_errors = mock.MagicMock()
      fake_errors.LocalEntryNotFoundError = KeyError
      fake_hub = mock.MagicMock()
      fake_hub.errors = fake_errors
      fake_hub.snapshot_download.return_value = snapshot_dir
      with mock.patch.dict(
          sys.modules,
          {'huggingface_hub': fake_hub, 'huggingface_hub.errors': fake_errors},
      ):
        resolved = checkpoint_utils.resolve_checkpoint_dir('org/omni')
      self.assertEqual(resolved, snapshot_dir)
      fake_hub.snapshot_download.assert_called_once_with(
          'org/omni',
          allow_patterns=['*.safetensors', '*.json'],
          local_files_only=True,
      )

      # Shard listing, state_dict loading, and weights loader all succeed.
      self.assertEqual(
          checkpoint_utils.list_safetensors_shards(snapshot_dir),
          sorted([os.path.realpath(blob_s1), os.path.realpath(blob_s2)]),
      )
      self.assertEqual(
          checkpoint_utils.list_safetensors_shards(transformer_dir),
          [os.path.realpath(blob_tx)],
      )
      sd = checkpoint_utils.load_safetensors_state_dict(snapshot_dir)
      torch.testing.assert_close(sd['a'], torch.full((2,), 1.5))
      torch.testing.assert_close(sd['b'], torch.full((3,), -2.0))

      with checkpoint_utils.open_filtered_hf_weights_loader(
          snapshot_dir
      ) as loader:
        torch.testing.assert_close(loader('a'), torch.full((2,), 1.5))
        torch.testing.assert_close(loader('b'), torch.full((3,), -2.0))

  def test_hf_hub_snapshot_rejects_escaping_symlinks_and_lexical_traversal(
      self,
  ):
    with tempfile.TemporaryDirectory() as tmp:
      repo_cache = os.path.join(tmp, 'models--org--omni')
      blobs_dir = os.path.join(repo_cache, 'blobs')
      other_dir = os.path.join(repo_cache, 'other')
      snapshot_dir = os.path.join(repo_cache, 'snapshots', 'rev12345')
      os.makedirs(blobs_dir)
      os.makedirs(other_dir)
      os.makedirs(snapshot_dir)

      blob_shard = os.path.join(blobs_dir, 'validhash')
      secret_shard = os.path.join(other_dir, 'secret.safetensors')
      outside_shard = os.path.join(tmp, 'outside.safetensors')
      safetensors.torch.save_file({'ok': torch.ones(1)}, blob_shard)
      safetensors.torch.save_file({'s': torch.ones(1)}, secret_shard)
      safetensors.torch.save_file({'o': torch.ones(1)}, outside_shard)

      index_path = os.path.join(snapshot_dir, 'model.safetensors.index.json')

      # 1. Symlink pointing to sibling `../../other/secret.safetensors`.
      sibling_link = os.path.join(snapshot_dir, 'sibling.safetensors')
      os.symlink('../../other/secret.safetensors', sibling_link)
      with open(index_path, 'w', encoding='utf-8') as f:
        json.dump({'weight_map': {'s': 'sibling.safetensors'}}, f)
      with self.assertRaisesRegex(ValueError, 'escapes'):
        checkpoint_utils.list_safetensors_shards(snapshot_dir)
      os.unlink(sibling_link)

      # 2. Symlink pointing outside `<repo_cache>`.
      abs_link = os.path.join(snapshot_dir, 'abs.safetensors')
      os.symlink(outside_shard, abs_link)
      with open(index_path, 'w', encoding='utf-8') as f:
        json.dump({'weight_map': {'o': 'abs.safetensors'}}, f)
      with self.assertRaisesRegex(ValueError, 'escapes'):
        checkpoint_utils.list_safetensors_shards(snapshot_dir)
      os.unlink(abs_link)

      # 3. Symlink pointing to `../../blobs` directory itself (not strictly in).
      blobs_self_link = os.path.join(snapshot_dir, 'blobs_dir.safetensors')
      os.symlink('../../blobs', blobs_self_link)
      with open(index_path, 'w', encoding='utf-8') as f:
        json.dump({'weight_map': {'b': 'blobs_dir.safetensors'}}, f)
      with self.assertRaisesRegex(ValueError, 'escapes'):
        checkpoint_utils.list_safetensors_shards(snapshot_dir)
      os.unlink(blobs_self_link)

      # 4. Lexical `../../blobs/<hash>` passed directly as rel_name is rejected.
      with open(index_path, 'w', encoding='utf-8') as f:
        json.dump({'weight_map': {'ok': '../../blobs/validhash'}}, f)
      with self.assertRaisesRegex(ValueError, 'escapes'):
        checkpoint_utils.list_safetensors_shards(snapshot_dir)
      os.unlink(index_path)

      with self.assertRaisesRegex(ValueError, 'escapes'):
        checkpoint_utils.list_safetensors_shards(
            snapshot_dir, single_filenames=('../../blobs/validhash',)
        )

      # 5. Symlinked `blobs` dir pointing outside `<repo_cache>` is rejected.
      evil_cache = os.path.join(tmp, 'evil_cache')
      evil_snap = os.path.join(evil_cache, 'snapshots', 'rev1')
      os.makedirs(evil_snap)
      os.symlink(other_dir, os.path.join(evil_cache, 'blobs'))
      os.symlink(
          '../../blobs/secret.safetensors',
          os.path.join(evil_snap, 'model.safetensors'),
      )
      with self.assertRaisesRegex(ValueError, 'escapes'):
        checkpoint_utils.list_safetensors_shards(evil_snap)

      # 6. Non-snapshot dir cannot follow symlinks to a sibling `blobs` dir.
      non_snap = os.path.join(repo_cache, 'not_snapshots', 'rev1')
      os.makedirs(non_snap)
      os.symlink(
          '../../blobs/validhash',
          os.path.join(non_snap, 'model.safetensors'),
      )
      with self.assertRaisesRegex(ValueError, 'escapes'):
        checkpoint_utils.list_safetensors_shards(non_snap)

  def test_copy_tensor_checked_rejects_meta_destination(self):
    meta_dst = torch.empty((2, 3), device='meta')
    with self.assertRaisesRegex(ValueError, 'meta'):
      checkpoint_utils.copy_tensor_checked(
          meta_dst, torch.ones((2, 3)), 'proj.weight'
      )

    meta_mod = nn.Linear(3, 2, device='meta')
    raw = {
        'weight': torch.ones((2, 3)),
        'bias': torch.zeros((2,)),
    }
    with self.assertRaisesRegex(ValueError, 'meta'):
      checkpoint_utils.load_module_weights_on_cpu(meta_mod, raw.__getitem__)

  def test_load_module_weights_on_cpu_persistent_buffers_and_transform(self):
    class _SubMod(nn.Module):

      def __init__(self):
        super().__init__()
        self.register_buffer('scale', torch.ones(2), persistent=True)
        self.register_buffer(
            'inv_freq', torch.arange(4, dtype=torch.float32), persistent=False
        )
        self.register_buffer('optional_buf', None)

    class _Mod(nn.Module):

      def __init__(self):
        super().__init__()
        self.linear = nn.Linear(3, 2)
        self.sub = _SubMod()
        self.register_buffer('missing_persistent', torch.full((2,), 7.0))
        self.register_buffer('causal_mask', torch.eye(2), persistent=False)

    raw = {
        'pfx.linear.weight': torch.full((2, 3), 2.0),
        'pfx.linear.bias': torch.full((2,), 1.0),
        'pfx.sub.scale': torch.tensor([3.0, 4.0]),
        # Deliberately wrong shape & values for non-persistent buffers:
        'pfx.sub.inv_freq': torch.full((99,), -999.0),
        'pfx.causal_mask': torch.full((5, 5), -1.0),
    }

    # Test float32_weights_loader on a callable without `.close`.
    plain_fp32 = checkpoint_utils.float32_weights_loader(raw.__getitem__)
    self.assertFalse(hasattr(plain_fp32, 'close'))

    mod = _Mod()
    seen_names: list[str] = []

    def _transform(name: str, tensor: torch.Tensor) -> torch.Tensor:
      seen_names.append(name)
      return tensor * 2.0

    checkpoint_utils.load_module_weights_on_cpu(
        mod,
        plain_fp32,
        prefix='pfx.',
        transform_fn=_transform,
        include_buffers=True,
    )
    torch.testing.assert_close(mod.linear.weight, torch.full((2, 3), 4.0))
    torch.testing.assert_close(mod.linear.bias, torch.full((2,), 2.0))
    torch.testing.assert_close(mod.sub.scale, torch.tensor([6.0, 8.0]))
    torch.testing.assert_close(mod.missing_persistent, torch.full((2,), 7.0))
    # Non-persistent buffers must remain untouched.
    torch.testing.assert_close(
        mod.sub.inv_freq, torch.arange(4, dtype=torch.float32)
    )
    torch.testing.assert_close(mod.causal_mask, torch.eye(2))
    self.assertIsNone(mod.sub.optional_buf)
    self.assertIn('linear.weight', seen_names)
    self.assertIn('sub.scale', seen_names)
    self.assertNotIn('sub.inv_freq', seen_names)
    self.assertNotIn('causal_mask', seen_names)

  def test_open_filtered_hf_weights_loader_honors_custom_index_and_single(self):
    with tempfile.TemporaryDirectory() as tmp:
      # 1. Regular-file layout with BOTH model.safetensors.index.json and
      #    custom index / custom single shard.
      ckpt_dir = os.path.join(tmp, 'regular')
      sub1 = os.path.join(ckpt_dir, 'sub1')
      sub2 = os.path.join(ckpt_dir, 'sub2')
      os.makedirs(sub1)
      os.makedirs(sub2)
      safetensors.torch.save_file(
          {'w': torch.full((2,), 1.0), 'only_default': torch.ones(1)},
          os.path.join(ckpt_dir, 'default.safetensors'),
      )
      safetensors.torch.save_file(
          {'w': torch.full((2,), 9.0), 'only_custom1': torch.ones(1)},
          os.path.join(sub1, 'part.safetensors'),
      )
      safetensors.torch.save_file(
          {'only_custom2': torch.full((2,), 8.0)},
          os.path.join(sub2, 'part.safetensors'),
      )
      safetensors.torch.save_file(
          {'w': torch.full((2,), -4.0), 'only_alt': torch.ones(1)},
          os.path.join(ckpt_dir, 'alt.safetensors'),
      )
      with open(
          os.path.join(ckpt_dir, 'model.safetensors.index.json'),
          'w',
          encoding='utf-8',
      ) as f:
        json.dump(
            {
                'weight_map': {
                    'w': 'default.safetensors',
                    'only_default': 'default.safetensors',
                }
            },
            f,
        )
      with open(
          os.path.join(ckpt_dir, 'custom.safetensors.index.json'),
          'w',
          encoding='utf-8',
      ) as f:
        json.dump(
            {
                'weight_map': {
                    'w': 'sub1/part.safetensors',
                    'only_custom1': 'sub1/part.safetensors',
                    'only_custom2': 'sub2/part.safetensors',
                }
            },
            f,
        )

      with checkpoint_utils.open_filtered_hf_weights_loader(
          ckpt_dir, index_filenames=('custom.safetensors.index.json',)
      ) as loader:
        torch.testing.assert_close(loader('w'), torch.full((2,), 9.0))
        torch.testing.assert_close(
            loader('only_custom2'), torch.full((2,), 8.0)
        )
        with self.assertRaises(KeyError):
          loader('only_default')

      with checkpoint_utils.open_filtered_hf_weights_loader(
          ckpt_dir, index_filenames=(), single_filenames=('alt.safetensors',)
      ) as loader:
        torch.testing.assert_close(loader('w'), torch.full((2,), -4.0))
        torch.testing.assert_close(loader('only_alt'), torch.ones(1))
        with self.assertRaises(KeyError):
          loader('only_default')

      # Custom index listed before default index takes precedence when present,
      # and falls back to default index when absent.
      with checkpoint_utils.open_filtered_hf_weights_loader(
          ckpt_dir,
          index_filenames=(
              'custom.safetensors.index.json',
              'model.safetensors.index.json',
          ),
      ) as loader:
        torch.testing.assert_close(loader('w'), torch.full((2,), 9.0))
        with self.assertRaises(KeyError):
          loader('only_default')

      with checkpoint_utils.open_filtered_hf_weights_loader(
          ckpt_dir,
          index_filenames=(
              'absent.safetensors.index.json',
              'model.safetensors.index.json',
          ),
      ) as loader:
        torch.testing.assert_close(loader('w'), torch.full((2,), 1.0))
        torch.testing.assert_close(loader('only_default'), torch.ones(1))

      # Default index still loads default weights directly.
      with checkpoint_utils.open_filtered_hf_weights_loader(ckpt_dir) as loader:
        torch.testing.assert_close(loader('w'), torch.full((2,), 1.0))
        torch.testing.assert_close(loader('only_default'), torch.ones(1))

      # 2. HF Hub snapshots/<rev> -> ../../blobs/<hash> layout (no .safetensors
      #    suffix on blob targets) with custom index alongside default index.
      repo_cache = os.path.join(tmp, 'models--org--custom')
      blobs_dir = os.path.join(repo_cache, 'blobs')
      snap_dir = os.path.join(repo_cache, 'snapshots', 'abc999')
      os.makedirs(blobs_dir)
      os.makedirs(snap_dir)
      safetensors.torch.save_file(
          {'w': torch.full((2,), 1.0), 'only_default': torch.ones(1)},
          os.path.join(blobs_dir, 'hash_default_shard'),
      )
      safetensors.torch.save_file(
          {'w': torch.full((2,), 6.0), 'only_custom': torch.ones(1)},
          os.path.join(blobs_dir, 'hash_custom_shard'),
      )
      with open(
          os.path.join(blobs_dir, 'hash_default_index'), 'w', encoding='utf-8'
      ) as f:
        json.dump(
            {
                'weight_map': {
                    'w': 'default.safetensors',
                    'only_default': 'default.safetensors',
                }
            },
            f,
        )
      with open(
          os.path.join(blobs_dir, 'hash_custom_index'), 'w', encoding='utf-8'
      ) as f:
        json.dump(
            {
                'weight_map': {
                    'w': 'custom.safetensors',
                    'only_custom': 'custom.safetensors',
                }
            },
            f,
        )
      os.symlink(
          '../../blobs/hash_default_shard',
          os.path.join(snap_dir, 'default.safetensors'),
      )
      os.symlink(
          '../../blobs/hash_custom_shard',
          os.path.join(snap_dir, 'custom.safetensors'),
      )
      os.symlink(
          '../../blobs/hash_default_index',
          os.path.join(snap_dir, 'model.safetensors.index.json'),
      )
      os.symlink(
          '../../blobs/hash_custom_index',
          os.path.join(snap_dir, 'custom.safetensors.index.json'),
      )

      with checkpoint_utils.open_filtered_hf_weights_loader(
          snap_dir, index_filenames=('custom.safetensors.index.json',)
      ) as loader:
        torch.testing.assert_close(loader('w'), torch.full((2,), 6.0))
        torch.testing.assert_close(loader('only_custom'), torch.ones(1))
        with self.assertRaises(KeyError):
          loader('only_default')

  def test_list_safetensors_shards_single_precedence_and_error_cases(self):
    with tempfile.TemporaryDirectory() as tmp:
      # Single filename takes precedence over extra unindexed shards.
      single_dir = os.path.join(tmp, 'single_prec')
      os.makedirs(single_dir)
      primary = os.path.join(single_dir, 'model.safetensors')
      extra = os.path.join(single_dir, 'extra.safetensors')
      safetensors.torch.save_file({'a': torch.zeros(1)}, primary)
      safetensors.torch.save_file({'b': torch.zeros(1)}, extra)
      self.assertEqual(
          checkpoint_utils.list_safetensors_shards(single_dir),
          [os.path.realpath(primary)],
      )

      # Broken single-file symlink inside checkpoint_dir.
      broken_dir = os.path.join(tmp, 'broken_single')
      os.makedirs(broken_dir)
      os.symlink(
          'missing_target.safetensors',
          os.path.join(broken_dir, 'model.safetensors'),
      )
      with self.assertRaisesRegex(
          FileNotFoundError, 'Missing safetensors shard'
      ):
        checkpoint_utils.list_safetensors_shards(
            broken_dir, require_exists=True
        )
      self.assertEqual(
          checkpoint_utils.list_safetensors_shards(
              broken_dir, require_exists=False
          ),
          [
              os.path.realpath(
                  os.path.join(broken_dir, 'missing_target.safetensors')
              )
          ],
      )

      # Non-existent dir, empty dir, and non-mapping index JSON.
      with self.assertRaises(FileNotFoundError):
        checkpoint_utils.list_safetensors_shards(os.path.join(tmp, 'missing'))
      empty_dir = os.path.join(tmp, 'empty')
      os.makedirs(empty_dir)
      with self.assertRaises(FileNotFoundError):
        checkpoint_utils.list_safetensors_shards(empty_dir)
      with open(
          os.path.join(empty_dir, 'model.safetensors.index.json'),
          'w',
          encoding='utf-8',
      ) as f:
        json.dump(['not', 'a', 'mapping'], f)
      with self.assertRaises(ValueError):
        checkpoint_utils.list_safetensors_shards(empty_dir)

  def test_resolve_checkpoint_dir_network_fallback(self):
    with tempfile.TemporaryDirectory() as tmp:
      incomplete_dir = os.path.join(tmp, 'incomplete')
      os.makedirs(incomplete_dir)
      with open(
          os.path.join(incomplete_dir, 'config.json'), 'w', encoding='utf-8'
      ) as f:
        json.dump({'model_type': 'omni'}, f)
      downloaded_dir = os.path.join(tmp, 'downloaded')
      os.makedirs(downloaded_dir)

      class _FakeLocalEntryNotFoundError(Exception):
        pass

      fake_errors = mock.MagicMock()
      fake_errors.LocalEntryNotFoundError = _FakeLocalEntryNotFoundError
      fake_hub = mock.MagicMock()
      fake_hub.errors = fake_errors

      # 1. Incomplete local cache (no safetensors) falls back to network.
      fake_hub.snapshot_download.side_effect = [incomplete_dir, downloaded_dir]
      with mock.patch.dict(
          sys.modules,
          {'huggingface_hub': fake_hub, 'huggingface_hub.errors': fake_errors},
      ):
        self.assertEqual(
            checkpoint_utils.resolve_checkpoint_dir('org/repo'),
            downloaded_dir,
        )
      self.assertEqual(fake_hub.snapshot_download.call_count, 2)

      # 2. LocalEntryNotFoundError falls back to network download.
      fake_hub.snapshot_download.reset_mock()
      fake_hub.snapshot_download.side_effect = [
          _FakeLocalEntryNotFoundError('not cached'),
          downloaded_dir,
      ]
      with mock.patch.dict(
          sys.modules,
          {'huggingface_hub': fake_hub, 'huggingface_hub.errors': fake_errors},
      ):
        self.assertEqual(
            checkpoint_utils.resolve_checkpoint_dir('org/repo'),
            downloaded_dir,
        )
      self.assertEqual(fake_hub.snapshot_download.call_count, 2)

  def test_keys_and_state_dict_missing_shard_and_preserve_dtype(self):
    with tempfile.TemporaryDirectory() as tmp:
      # Missing indexed shard must fail in shard validation before safe_open.
      missing_dir = os.path.join(tmp, 'missing_shard')
      os.makedirs(missing_dir)
      with open(
          os.path.join(missing_dir, 'model.safetensors.index.json'),
          'w',
          encoding='utf-8',
      ) as f:
        json.dump({'weight_map': {'w': 'absent.safetensors'}}, f)
      with self.assertRaisesRegex(
          FileNotFoundError, 'Missing safetensors shard'
      ):
        checkpoint_utils.list_checkpoint_keys(missing_dir)
      with self.assertRaisesRegex(
          FileNotFoundError, 'Missing safetensors shard'
      ):
        checkpoint_utils.load_safetensors_state_dict(missing_dir)

      # dtype=None preserves original float16 dtype.
      fp16_dir = os.path.join(tmp, 'fp16')
      os.makedirs(fp16_dir)
      safetensors.torch.save_file(
          {'w': torch.ones((2,), dtype=torch.float16)},
          os.path.join(fp16_dir, 'model.safetensors'),
      )
      sd = checkpoint_utils.load_safetensors_state_dict(fp16_dir, dtype=None)
      self.assertEqual(sd['w'].dtype, torch.float16)


if __name__ == '__main__':
  absltest.main()
