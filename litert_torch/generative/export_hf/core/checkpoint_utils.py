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
"""Hardened HuggingFace / safetensors checkpoint utilities for Omni exports."""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
import contextlib
import json
import os
import tempfile
from typing import Any

from litert_torch.generative.export_hf.core import weights_loader as weights_loader_lib
import safetensors
import torch
from torch import nn

WeightsLoader = weights_loader_lib.WeightsLoader

DEFAULT_SNAPSHOT_PATTERNS: tuple[str, ...] = ('*.safetensors', '*.json')
DEFAULT_INDEX_FILENAMES: tuple[str, ...] = (
    'model.safetensors.index.json',
    'diffusion_pytorch_model.safetensors.index.json',
)
DEFAULT_SINGLE_FILENAMES: tuple[str, ...] = (
    'model.safetensors',
    'diffusion_pytorch_model.safetensors',
)


def _is_strictly_within(root_dir: str, path: str) -> bool:
  """Returns whether `path` is strictly inside `root_dir`."""
  try:
    common = os.path.commonpath([root_dir, path])
  except ValueError:
    return False
  return common == root_dir and path != root_dir


def _hf_hub_blobs_dir(real_base: str) -> str | None:
  """Returns `<repo_cache>/blobs` when `real_base` is a HF Hub snapshot path."""
  curr = real_base
  for _ in range(3):
    parent = os.path.dirname(curr)
    if parent == curr:
      return None
    if os.path.basename(parent) == 'snapshots':
      blobs_dir = os.path.join(os.path.dirname(parent), 'blobs')
      if os.path.isdir(blobs_dir) and not os.path.islink(blobs_dir):
        return os.path.realpath(blobs_dir)
      return None
    curr = parent
  return None


def _validate_contained_path(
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
    raise ValueError(f'Invalid shard name in checkpoint index: {rel_name!r}')
  if os.path.isabs(rel_name):
    raise ValueError(
        f'Absolute shard path is not allowed in checkpoint index: {rel_name!r}'
    )
  norm_base = os.path.normpath(os.path.abspath(base_dir))
  lexical_candidate = os.path.normpath(os.path.join(norm_base, rel_name))
  if not _is_strictly_within(norm_base, lexical_candidate):
    raise ValueError(f'Shard path escapes checkpoint directory: {rel_name!r}')

  real_base = os.path.realpath(base_dir)
  candidate = os.path.realpath(os.path.join(real_base, rel_name))
  contained = _is_strictly_within(real_base, candidate)
  if not contained:
    blobs_dir = _hf_hub_blobs_dir(real_base)
    if blobs_dir is not None:
      contained = _is_strictly_within(blobs_dir, candidate)
  if not contained:
    raise ValueError(f'Shard path escapes checkpoint directory: {rel_name!r}')
  if require_exists and not os.path.isfile(candidate):
    raise FileNotFoundError(
        f'Missing safetensors shard referenced by checkpoint: {candidate}'
    )
  return candidate


def read_json_if_exists(path: str) -> dict[str, Any]:
  """Reads a JSON mapping from `path`, returning `{}` if the file is absent.

  Args:
    path: Filesystem path to a JSON file.

  Returns:
    Parsed JSON dictionary, or `{}` if `path` does not exist.

  Raises:
    ValueError: If the file exists but does not contain a JSON object.
  """
  if not os.path.isfile(path):
    return {}
  with open(path, 'r', encoding='utf-8') as f:
    data = json.load(f)
  if not isinstance(data, dict):
    raise ValueError(f'Expected JSON object in {path!r}, got {type(data)!r}.')
  return data


def list_safetensors_shards(
    checkpoint_dir: str,
    *,
    index_filenames: Sequence[str] = DEFAULT_INDEX_FILENAMES,
    single_filenames: Sequence[str] = DEFAULT_SINGLE_FILENAMES,
    exclude_prefixes: Sequence[str] = (),
    require_exists: bool = True,
) -> list[str]:
  """Returns validated, sorted `.safetensors` shard paths in `checkpoint_dir`.

  Supports indexed sharded checkpoints, standard single-file checkpoints, and
  unindexed directories containing `*.safetensors` files. Every shard path is
  strictly validated for lexical containment before symlink resolution and then
  verified via `os.path.realpath` and `os.path.commonpath` to reject `../`
  traversal, absolute paths, escaping symlinks (while permitting HuggingFace Hub
  `snapshots/<rev>` symlinks into sibling `blobs/`), and empty or non-string
  entries.

  Args:
    checkpoint_dir: Local checkpoint directory path.
    index_filenames: Ordered candidate index JSON filenames to check first.
    single_filenames: Ordered candidate single-file `.safetensors` names.
    exclude_prefixes: Optional filename prefixes to skip when scanning an
      unindexed directory (e.g. `('consolidated',)`). If all files match an
      excluded prefix, all `.safetensors` files are returned as fallback.
    require_exists: Whether indexed shard files must exist on disk.

  Returns:
    Sorted list of validated absolute shard file paths.

  Raises:
    FileNotFoundError: If no safetensors files exist or a referenced shard is
      missing.
    ValueError: If an index has an invalid/empty `weight_map` or any shard path
      escapes `checkpoint_dir`.
  """
  if not os.path.isdir(checkpoint_dir):
    raise FileNotFoundError(
        f'Checkpoint directory does not exist: {checkpoint_dir!r}'
    )

  for index_name in index_filenames:
    index_path = _validate_contained_path(
        checkpoint_dir, index_name, require_exists=False
    )
    if os.path.isfile(index_path):
      with open(index_path, 'r', encoding='utf-8') as f:
        index_data = json.load(f)
      if not isinstance(index_data, Mapping):
        raise ValueError(
            f'Invalid checkpoint index JSON in {index_path!r}: expected object.'
        )
      weight_map = index_data.get('weight_map')
      if not isinstance(weight_map, Mapping) or not weight_map:
        raise ValueError(
            f'Empty or invalid weight_map in checkpoint index: {index_path}'
        )
      validated_names: set[str] = set()
      for shard_name in weight_map.values():
        if not isinstance(shard_name, str) or not shard_name.strip():
          raise ValueError(
              f'Invalid shard name in checkpoint index: {shard_name!r}'
          )
        validated_names.add(shard_name)
      resolved: list[str] = []
      for shard_name in sorted(validated_names):
        resolved.append(
            _validate_contained_path(
                checkpoint_dir, shard_name, require_exists=require_exists
            )
        )
      return sorted(dict.fromkeys(resolved))

  for single_name in single_filenames:
    validated_single = _validate_contained_path(
        checkpoint_dir, single_name, require_exists=False
    )
    single_path = os.path.join(checkpoint_dir, single_name)
    if os.path.exists(single_path) or os.path.islink(single_path):
      if require_exists and not os.path.isfile(validated_single):
        raise FileNotFoundError(
            'Missing safetensors shard referenced by checkpoint:'
            f' {validated_single}'
        )
      return [validated_single]

  entries = sorted(
      name
      for name in os.listdir(checkpoint_dir)
      if name.endswith('.safetensors')
  )
  if exclude_prefixes:
    filtered = [
        name
        for name in entries
        if not any(name.startswith(prefix) for prefix in exclude_prefixes)
    ]
    if filtered:
      entries = filtered

  if not entries:
    raise FileNotFoundError(
        f'No .safetensors files found in checkpoint directory: {checkpoint_dir}'
    )
  return [
      _validate_contained_path(
          checkpoint_dir, name, require_exists=require_exists
      )
      for name in entries
  ]


def resolve_checkpoint_dir(
    model_path: str,
    *,
    allow_patterns: Sequence[str] = DEFAULT_SNAPSHOT_PATTERNS,
    local_files_only_first: bool = True,
    index_filenames: Sequence[str] = DEFAULT_INDEX_FILENAMES,
    single_filenames: Sequence[str] = DEFAULT_SINGLE_FILENAMES,
    exclude_prefixes: Sequence[str] = (),
) -> str:
  """Resolves a local checkpoint directory or downloads from HuggingFace Hub.

  `huggingface_hub` is imported lazily so local-checkpoint callers do not pay
  import cost or require Hub network access.

  Args:
    model_path: Local directory path or HuggingFace repo ID.
    allow_patterns: Glob patterns passed to `snapshot_download`.
    local_files_only_first: Whether to check the local HF cache first before
      downloading from the network.
    index_filenames: Candidate index filenames used to verify cached weights.
    single_filenames: Candidate single-file safetensors names for cache checks.
    exclude_prefixes: Optional filename prefixes skipped during cache checks.

  Returns:
    Path to a local directory holding the checkpoint files.
  """
  if os.path.isdir(model_path):
    return model_path

  import huggingface_hub  # pylint: disable=g-import-not-at-top
  from huggingface_hub import errors as hf_errors  # pylint: disable=g-import-not-at-top

  patterns = list(allow_patterns)
  if local_files_only_first:
    try:
      local_dir = huggingface_hub.snapshot_download(
          model_path,
          allow_patterns=patterns,
          local_files_only=True,
      )
      try:
        shards = list_safetensors_shards(
            local_dir,
            index_filenames=index_filenames,
            single_filenames=single_filenames,
            exclude_prefixes=exclude_prefixes,
            require_exists=True,
        )
        if shards:
          return local_dir
      except (FileNotFoundError, ValueError):
        pass
    except hf_errors.LocalEntryNotFoundError:
      pass

  return huggingface_hub.snapshot_download(model_path, allow_patterns=patterns)


def list_checkpoint_keys(
    checkpoint_dir: str,
    *,
    index_filenames: Sequence[str] = DEFAULT_INDEX_FILENAMES,
    single_filenames: Sequence[str] = DEFAULT_SINGLE_FILENAMES,
    exclude_prefixes: Sequence[str] = (),
) -> set[str]:
  """Lists all tensor key names from safetensors headers in `checkpoint_dir`.

  Args:
    checkpoint_dir: Local checkpoint directory path.
    index_filenames: Ordered candidate index JSON filenames.
    single_filenames: Ordered candidate single-file safetensors names.
    exclude_prefixes: Optional filename prefixes skipped in unindexed dirs.

  Returns:
    Set of all tensor keys across validated shards in `checkpoint_dir`.
  """
  shard_paths = list_safetensors_shards(
      checkpoint_dir,
      index_filenames=index_filenames,
      single_filenames=single_filenames,
      exclude_prefixes=exclude_prefixes,
      require_exists=True,
  )
  keys: set[str] = set()
  for shard_path in shard_paths:
    with safetensors.safe_open(shard_path, framework='pt', device='cpu') as f:
      keys.update(f.keys())
  return keys


def verify_checkpoint_keys(
    checkpoint_dir: str,
    expected_keys: Collection[str],
    *,
    optional_keys: Collection[str] = (),
    allow_extra: bool = False,
    index_filenames: Sequence[str] = DEFAULT_INDEX_FILENAMES,
    single_filenames: Sequence[str] = DEFAULT_SINGLE_FILENAMES,
    exclude_prefixes: Sequence[str] = (),
) -> set[str]:
  """Verifies checkpoint tensor keys against `expected_keys` without loading.

  Args:
    checkpoint_dir: Local checkpoint directory path.
    expected_keys: Required tensor key names.
    optional_keys: Additional allowed tensor key names that are not required.
    allow_extra: If True, unexpected extra keys in the checkpoint are allowed.
    index_filenames: Ordered candidate index JSON filenames.
    single_filenames: Ordered candidate single-file safetensors names.
    exclude_prefixes: Optional filename prefixes skipped in unindexed dirs.

  Returns:
    The full set of tensor keys found in `checkpoint_dir`.

  Raises:
    ValueError: If any expected key is missing or (when `allow_extra=False`)
      any unexpected key is present.
  """
  expected = set(expected_keys)
  optional = set(optional_keys)
  actual = list_checkpoint_keys(
      checkpoint_dir,
      index_filenames=index_filenames,
      single_filenames=single_filenames,
      exclude_prefixes=exclude_prefixes,
  )
  missing = sorted(expected - actual)
  unexpected = [] if allow_extra else sorted(actual - expected - optional)
  if missing or unexpected:
    parts: list[str] = []
    if missing:
      parts.append(f'{len(missing)} missing keys (first 10): {missing[:10]}')
    if unexpected:
      parts.append(
          f'{len(unexpected)} unexpected keys (first 10): {unexpected[:10]}'
      )
    raise ValueError(
        f'Checkpoint key verification failed for {checkpoint_dir!r}: '
        + '; '.join(parts)
    )
  return actual


def load_safetensors_state_dict(
    checkpoint_dir: str,
    *,
    prefixes: Sequence[str] | None = None,
    strip_prefix: bool = False,
    dtype: torch.dtype | None = torch.float32,
    index_filenames: Sequence[str] = DEFAULT_INDEX_FILENAMES,
    single_filenames: Sequence[str] = DEFAULT_SINGLE_FILENAMES,
    exclude_prefixes: Sequence[str] = (),
) -> dict[str, torch.Tensor]:
  """Loads matching safetensors weights from `checkpoint_dir` onto CPU.

  Args:
    checkpoint_dir: Local checkpoint directory path.
    prefixes: Optional sequence of key prefixes to include (matches when `key ==
      prefix` or `key.startswith(prefix)`). `None` loads all keys.
    strip_prefix: If True and `prefixes` is provided, strips the matched prefix
      from each returned key.
    dtype: Target floating-point dtype (default `torch.float32`). Integer and
      boolean tensors are preserved unchanged. Pass `None` to preserve original
      dtypes.
    index_filenames: Ordered candidate index JSON filenames.
    single_filenames: Ordered candidate single-file safetensors names.
    exclude_prefixes: Optional filename prefixes skipped in unindexed dirs.

  Returns:
    Mapping from tensor name to CPU `torch.Tensor`.
  """
  shard_paths = list_safetensors_shards(
      checkpoint_dir,
      index_filenames=index_filenames,
      single_filenames=single_filenames,
      exclude_prefixes=exclude_prefixes,
      require_exists=True,
  )
  state_dict: dict[str, torch.Tensor] = {}
  for shard_path in shard_paths:
    with safetensors.safe_open(shard_path, framework='pt', device='cpu') as f:
      for key in f.keys():
        matched_prefix: str | None = None
        if prefixes is None:
          matched_prefix = ''
        else:
          for prefix in prefixes:
            if key == prefix or key.startswith(prefix):
              matched_prefix = prefix
              break
        if matched_prefix is None:
          continue
        target_key = key[len(matched_prefix) :] if strip_prefix else key
        tensor = f.get_tensor(key)
        if dtype is not None and tensor.is_floating_point():
          tensor = tensor.to(dtype)
        state_dict[target_key] = tensor
  return state_dict


def float32_weights_loader(base_loader: WeightsLoader) -> WeightsLoader:
  """Wraps `base_loader` to cast floating-point tensors to `torch.float32`."""

  def _load(name: str) -> torch.Tensor:
    tensor = base_loader(name)
    return tensor.float() if tensor.is_floating_point() else tensor

  if hasattr(base_loader, 'close'):
    setattr(_load, 'close', getattr(base_loader, 'close'))
  return _load


def copy_tensor_checked(dst: torch.Tensor, src: torch.Tensor, key: str) -> None:
  """Validates device and shape equality, then copies `src` into `dst`."""
  if dst.is_meta:
    raise ValueError(
        f'Cannot copy weight {key!r} into a meta-device tensor '
        '(materialize parameters initialized with init_params_on_meta() '
        'before CPU loading).'
    )
  if tuple(dst.shape) != tuple(src.shape):
    raise ValueError(
        f'Weight shape mismatch for {key!r}: expected {tuple(dst.shape)}, '
        f'got {tuple(src.shape)}.'
    )
  with torch.no_grad():
    dst.copy_(src.to(dtype=dst.dtype, device=dst.device))


def load_module_weights_on_cpu(
    module: nn.Module,
    loader: WeightsLoader,
    *,
    transform_fn: Callable[[str, torch.Tensor], torch.Tensor] | None = None,
    prefix: str = '',
    include_buffers: bool = False,
) -> None:
  """Eagerly loads all parameters of `module` in place on CPU via `loader`.

  Args:
    module: Target module whose parameters will be populated in place.
    loader: Callable mapping parameter FQN to a CPU `torch.Tensor`.
    transform_fn: Optional `(name, tensor) -> tensor` hook applied before shape
      checking and copying.
    prefix: Optional prefix prepended to parameter names when querying `loader`.
    include_buffers: If True, also loads persistent buffers present in `loader`
      (skipping non-persistent buffers and buffers that raise `KeyError`).
  """
  with torch.no_grad():
    for name, param in module.named_parameters():
      query_key = f'{prefix}{name}' if prefix else name
      tensor = loader(query_key)
      if transform_fn is not None:
        tensor = transform_fn(name, tensor)
      copy_tensor_checked(param, tensor, query_key)
    if include_buffers:
      for submod_prefix, submod in module.named_modules():
        for buf_name, buf in submod._buffers.items():  # pylint: disable=protected-access
          if (
              buf is None
              or buf_name in submod._non_persistent_buffers_set  # pylint: disable=protected-access
          ):
            continue
          name = f'{submod_prefix}.{buf_name}' if submod_prefix else buf_name
          query_key = f'{prefix}{name}' if prefix else name
          try:
            tensor = loader(query_key)
          except KeyError:
            continue
          if transform_fn is not None:
            tensor = transform_fn(name, tensor)
          copy_tensor_checked(buf, tensor, query_key)


@contextlib.contextmanager
def open_filtered_hf_weights_loader(
    checkpoint_dir: str,
    *,
    tie_word_embeddings: bool = False,
    extra_prefixes: Sequence[str] = (),
    tensor_resolver: Callable[..., torch.Tensor | None] | None = None,
    exclude_prefixes: Sequence[str] = (),
    index_filenames: Sequence[str] = DEFAULT_INDEX_FILENAMES,
    single_filenames: Sequence[str] = DEFAULT_SINGLE_FILENAMES,
) -> Iterator[weights_loader_lib.HFCheckpointWeightsLoader]:
  """Opens a validated `HFCheckpointWeightsLoader`, optionally filtering shards.

  Validates shard paths via `list_safetensors_shards` first. When selected
  shards differ from what `HFCheckpointWeightsLoader(checkpoint_dir)` would load
  (for example, custom `index_filenames` or `single_filenames` alongside a valid
  `model.safetensors.index.json`, or unindexed directories excluding prefixes
  such as `consolidated.safetensors`), a temporary symlink directory containing
  only the selected shards is passed as both `model_path` and `weights_dir`.

  Args:
    checkpoint_dir: Local checkpoint directory path.
    tie_word_embeddings: Forwarded to `HFCheckpointWeightsLoader`.
    extra_prefixes: Forwarded to `HFCheckpointWeightsLoader`.
    tensor_resolver: Forwarded to `HFCheckpointWeightsLoader`.
    exclude_prefixes: Filename prefixes excluded when scanning unindexed dirs.
    index_filenames: Candidate index JSON filenames.
    single_filenames: Candidate single-file safetensors names.

  Yields:
    An open `HFCheckpointWeightsLoader` closed automatically on context exit.
  """
  selected_shards = list_safetensors_shards(
      checkpoint_dir,
      index_filenames=index_filenames,
      single_filenames=single_filenames,
      exclude_prefixes=exclude_prefixes,
      require_exists=True,
  )
  default_index_name = 'model.safetensors.index.json'
  default_index_path = os.path.join(checkpoint_dir, default_index_name)
  default_shards: list[str] | None = None
  if os.path.exists(default_index_path) or os.path.islink(default_index_path):
    validated_default_index = _validate_contained_path(
        checkpoint_dir, default_index_name, require_exists=False
    )
    if os.path.isfile(validated_default_index):
      # Validate `model.safetensors.index.json` containment and shard entries
      # whenever present, and compare its shard set against `selected_shards`.
      default_shards = list_safetensors_shards(
          checkpoint_dir,
          index_filenames=(default_index_name,),
          single_filenames=(),
          require_exists=True,
      )

  if default_shards is not None:
    used_default_index = False
    if default_index_name in index_filenames:
      for candidate_index in index_filenames:
        if candidate_index == default_index_name:
          used_default_index = True
          break
        candidate_path = _validate_contained_path(
            checkpoint_dir, candidate_index, require_exists=False
        )
        if os.path.isfile(candidate_path):
          break
    needs_filtered_dir = (not used_default_index) or (
        set(selected_shards) != set(default_shards)
    )
  else:
    root_safetensors = {
        os.path.realpath(os.path.join(checkpoint_dir, name))
        for name in os.listdir(checkpoint_dir)
        if name.endswith('.safetensors')
    }
    needs_filtered_dir = set(selected_shards) != root_safetensors

  with contextlib.ExitStack() as stack:
    loader_model_path = checkpoint_dir
    weights_dir = checkpoint_dir
    if needs_filtered_dir:
      filtered_dir = stack.enter_context(
          tempfile.TemporaryDirectory(prefix='litert_hf_shards_')
      )
      used_names: set[str] = set()
      for idx, shard_path in enumerate(selected_shards):
        base_name = os.path.basename(shard_path)
        if not base_name.endswith('.safetensors'):
          base_name = f'{base_name}.safetensors'
        if base_name in used_names:
          link_name = f'{idx:04d}_{base_name}'
        else:
          link_name = base_name
        used_names.add(link_name)
        os.symlink(
            os.path.abspath(shard_path),
            os.path.join(filtered_dir, link_name),
        )
      loader_model_path = filtered_dir
      weights_dir = filtered_dir
    loader = weights_loader_lib.HFCheckpointWeightsLoader(
        loader_model_path,
        tie_word_embeddings=tie_word_embeddings,
        extra_prefixes=extra_prefixes,
        tensor_resolver=tensor_resolver,
        weights_dir=weights_dir,
    )
    stack.callback(loader.close)
    yield loader
