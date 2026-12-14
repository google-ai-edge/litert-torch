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
"""Lightweight, zero-torch path containment utilities for checkpoint tooling."""

from __future__ import annotations

import os
from typing import Any


def is_strictly_within(root_dir: str, path: str) -> bool:
  """Returns whether `path` is strictly inside `root_dir`."""
  norm_root = os.path.normpath(root_dir)
  norm_path = os.path.normpath(path)
  try:
    common = os.path.commonpath([norm_root, norm_path])
  except ValueError:
    return False
  return common == norm_root and norm_path != norm_root


def hf_hub_blobs_dir(real_base: str) -> str | None:
  """Returns `<repo_cache>/blobs` when `real_base` is a HF Hub snapshot path."""
  curr = os.path.normpath(real_base)
  for _ in range(3):
    parent = os.path.dirname(curr)
    if parent == curr:
      return None
    if os.path.basename(parent) == "snapshots":
      blobs_dir = os.path.join(os.path.dirname(parent), "blobs")
      if os.path.isdir(blobs_dir) and not os.path.islink(blobs_dir):
        return os.path.realpath(blobs_dir)
      return None
    curr = parent
  return None


def validate_contained_path(
    base_dir: str,
    rel_name: Any,
    *,
    require_exists: bool = True,
) -> str:
  """Resolves `rel_name` inside `base_dir`, rejecting traversal or escapes.

  Enforces strict lexical containment on `rel_name` before resolving symlinks,
  then allows resolved targets strictly inside `base_dir` (or strictly inside
  the sibling `<repo_cache>/blobs/` directory when `base_dir` is a HuggingFace
  Hub `snapshots/<rev>` checkpoint directory).

  Args:
    base_dir: Checkpoint base directory path.
    rel_name: Relative filename or subpath inside `base_dir`.
    require_exists: Whether the resolved target must exist as a regular file.

  Returns:
    Validated resolved absolute path to the target file.

  Raises:
    ValueError: If `rel_name` is invalid, absolute, or escapes containment.
    FileNotFoundError: If `require_exists` is True and the file does not exist.
  """
  if not isinstance(rel_name, str) or not rel_name.strip():
    raise ValueError(f"Invalid shard name in checkpoint index: {rel_name!r}")
  if os.path.isabs(rel_name):
    raise ValueError(
        f"Absolute shard path is not allowed in checkpoint index: {rel_name!r}"
    )
  norm_base = os.path.normpath(os.path.abspath(base_dir))
  lexical_candidate = os.path.normpath(os.path.join(norm_base, rel_name))
  if not is_strictly_within(norm_base, lexical_candidate):
    raise ValueError(f"Shard path escapes checkpoint directory: {rel_name!r}")

  real_base = os.path.realpath(base_dir)
  candidate = os.path.realpath(os.path.join(real_base, rel_name))
  contained = is_strictly_within(real_base, candidate)
  if not contained:
    blobs_dir = hf_hub_blobs_dir(real_base)
    if blobs_dir is not None:
      contained = is_strictly_within(blobs_dir, candidate)
  if not contained:
    raise ValueError(f"Shard path escapes checkpoint directory: {rel_name!r}")
  if require_exists and not os.path.isfile(candidate):
    raise FileNotFoundError(
        f"Missing safetensors shard referenced by checkpoint: {candidate}"
    )
  return candidate


def validate_non_overlapping_dirs(source_dir: str, output_dir: str) -> None:
  """Rejects `output_dir` equal to or nested with `source_dir`."""
  src_real = os.path.realpath(source_dir)
  dst_real = os.path.realpath(output_dir)
  try:
    common = os.path.commonpath([src_real, dst_real])
  except ValueError:
    common = None
  if common in (src_real, dst_real):
    raise ValueError(
        f"output_dir ({output_dir!r}) must not overlap source_dir"
        f" ({source_dir!r})."
    )
