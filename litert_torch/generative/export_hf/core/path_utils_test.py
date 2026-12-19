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
"""Unit tests for `export_hf.core.path_utils` and lazy `litert_torch` init."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from unittest import mock

from absl.testing import absltest
import litert_torch
from litert_torch.generative.export_hf.core import path_utils


class PathUtilsTest(absltest.TestCase):

  def test_importing_path_utils_does_not_import_torch(self):
    if sys.executable:
      script = (
          "import sys; "
          "from litert_torch.generative.export_hf.core import path_utils; "
          "assert 'torch' not in sys.modules, 'torch was imported'; "
          "assert 'litert_torch.converter_v2' not in sys.modules, "
          "'converter_v2 was imported'; "
          "assert 'litert_torch.model' not in sys.modules, "
          "'litert_torch.model was imported'"
      )
      env = dict(os.environ)
      env["PYTHONPATH"] = os.pathsep.join(sys.path)
      proc = subprocess.run(
          [sys.executable, "-c", script],
          capture_output=True,
          text=True,
          env=env,
          check=False,
      )
      self.assertEqual(
          proc.returncode,
          0,
          msg=f"Subprocess failed:\nstdout={proc.stdout}\nstderr={proc.stderr}",
      )
    else:
      self.assertNotIn("torch", sys.modules)
      self.assertNotIn("litert_torch.converter_v2", sys.modules)
      self.assertNotIn("litert_torch.model", sys.modules)

  def test_importing_model_ext_leaf_does_not_import_torch(self):
    if not sys.executable:
      return
    script = (
        "import sys; from litert_torch.generative.export_hf.model_ext.gemma4"
        " import vision_budgets; assert 'torch' not in sys.modules, 'torch was"
        " imported'; assert 'transformers' not in sys.modules, 'transformers"
        " was imported'; assert"
        " 'litert_torch.generative.export_hf.model_ext.builtin_extensions' not"
        " in sys.modules, 'builtin_extensions was imported'"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(sys.path)
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    self.assertEqual(
        proc.returncode,
        0,
        msg=f"Subprocess failed:\nstdout={proc.stdout}\nstderr={proc.stderr}",
    )

  def test_litert_torch_lazy_submodule_attribute_access(self):
    self.assertIs(litert_torch.generative.export_hf.core.path_utils, path_utils)
    self.assertTrue(hasattr(litert_torch.version, "__version__"))
    self.assertIsNone(getattr(litert_torch, "a.b", None))
    with self.assertRaises(AttributeError):
      _ = litert_torch.nonexistent_submodule_xyz

  def test_litert_torch_load_respects_patched_model(self):
    fake_model = mock.MagicMock()
    with mock.patch.object(litert_torch, "Model", fake_model, create=True):
      result = litert_torch.load("/tmp/fake.tflite")
    fake_model.load.assert_called_once_with("/tmp/fake.tflite")
    self.assertIs(result, fake_model.load.return_value)

  def test_is_strictly_within(self):
    self.assertTrue(path_utils.is_strictly_within("/a/b", "/a/b/c"))
    self.assertTrue(path_utils.is_strictly_within("/a/b/", "/a/b/c"))
    self.assertTrue(path_utils.is_strictly_within("/a/b", "/a/b/c/d.txt"))
    self.assertFalse(path_utils.is_strictly_within("/a/b", "/a/b"))
    self.assertFalse(path_utils.is_strictly_within("/a/b", "/a/b/"))
    self.assertFalse(path_utils.is_strictly_within("/a/b", "/a/b/."))
    self.assertFalse(path_utils.is_strictly_within("/a/b", "/a/bc"))
    self.assertFalse(path_utils.is_strictly_within("/a/b", "/a"))

  def test_validate_contained_path_accepts_regular_and_nested_files(self):
    with tempfile.TemporaryDirectory() as tmp:
      nested_dir = os.path.join(tmp, "sub")
      os.makedirs(nested_dir)
      target = os.path.join(nested_dir, "model.safetensors")
      with open(target, "wb") as f:
        f.write(b"ok")

      resolved = path_utils.validate_contained_path(
          tmp, "sub/model.safetensors", require_exists=True
      )
      self.assertEqual(resolved, os.path.realpath(target))

      missing_allowed = path_utils.validate_contained_path(
          tmp, "sub/missing.safetensors", require_exists=False
      )
      self.assertEqual(
          missing_allowed,
          os.path.realpath(os.path.join(nested_dir, "missing.safetensors")),
      )

      with self.assertRaises(FileNotFoundError):
        path_utils.validate_contained_path(
            tmp, "sub/missing.safetensors", require_exists=True
        )

  def test_validate_contained_path_rejects_invalid_and_escaping_paths(self):
    with tempfile.TemporaryDirectory() as tmp:
      base_dir = os.path.join(tmp, "ckpt")
      os.makedirs(base_dir)
      outside = os.path.join(tmp, "outside.safetensors")
      with open(outside, "wb") as f:
        f.write(b"secret")

      for bad in ("", "   ", None, 123, ".", "./", "../outside.safetensors"):
        with self.assertRaises(ValueError):
          path_utils.validate_contained_path(
              base_dir, bad, require_exists=False
          )

      with self.assertRaises(ValueError):
        path_utils.validate_contained_path(
            base_dir, outside, require_exists=True
        )

      escape_link = os.path.join(base_dir, "escape.safetensors")
      os.symlink(outside, escape_link)
      with self.assertRaises(ValueError):
        path_utils.validate_contained_path(
            base_dir, "escape.safetensors", require_exists=True
        )

  def test_validate_contained_path_allows_hf_hub_snapshot_blobs_symlink(self):
    with tempfile.TemporaryDirectory() as tmp:
      repo_cache = os.path.join(tmp, "models--org--demo")
      blobs_dir = os.path.join(repo_cache, "blobs")
      snap_dir = os.path.join(repo_cache, "snapshots", "rev123")
      os.makedirs(blobs_dir)
      os.makedirs(snap_dir)

      blob_file = os.path.join(blobs_dir, "sha256_blob")
      with open(blob_file, "wb") as f:
        f.write(b"weights")

      link_path = os.path.join(snap_dir, "model.safetensors")
      os.symlink(
          os.path.relpath(blob_file, snap_dir),
          link_path,
      )

      self.assertEqual(
          path_utils.hf_hub_blobs_dir(os.path.realpath(snap_dir)),
          os.path.realpath(blobs_dir),
      )
      self.assertEqual(
          path_utils.hf_hub_blobs_dir(os.path.realpath(snap_dir) + os.sep),
          os.path.realpath(blobs_dir),
      )
      self.assertIsNone(
          path_utils.hf_hub_blobs_dir(
              os.path.realpath(os.path.join(repo_cache, "snapshots")) + os.sep
          )
      )
      resolved = path_utils.validate_contained_path(
          snap_dir, "model.safetensors", require_exists=True
      )
      self.assertEqual(resolved, os.path.realpath(blob_file))

  def test_validate_non_overlapping_dirs(self):
    with tempfile.TemporaryDirectory() as tmp:
      src = os.path.join(tmp, "src")
      dst = os.path.join(tmp, "dst")
      nested = os.path.join(src, "nested")
      os.makedirs(nested)
      os.makedirs(dst)

      path_utils.validate_non_overlapping_dirs(src, dst)

      with self.assertRaises(ValueError):
        path_utils.validate_non_overlapping_dirs(src, src)
      with self.assertRaises(ValueError):
        path_utils.validate_non_overlapping_dirs(src, nested)
      with self.assertRaises(ValueError):
        path_utils.validate_non_overlapping_dirs(nested, src)


if __name__ == "__main__":
  absltest.main()
