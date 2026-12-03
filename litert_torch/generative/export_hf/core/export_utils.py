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
"""Shared flag parsing and subgraph conversion helpers for `export_hf`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import gc
import os
import shutil
import tempfile
from typing import Any

import litert_torch
from litert_torch import converter_v2
from litert_torch.generative.export_hf.core import exportable_module_config
from litert_torch.generative.export_hf.core import quantization
from litert_torch.generative.export_hf.core import weights_loader as weights_loader_lib
from torch import nn

_TRUE_STRINGS: frozenset[str] = frozenset({'true', '1', 'yes', 'y', 'on'})
_FALSE_STRINGS: frozenset[str] = frozenset({'false', '0', 'no', 'n', 'off'})


class MethodSignature(nn.Module):
  """Wraps a named method on `module` as `forward` for signature export."""

  def __init__(self, module: nn.Module, method_name: str):
    super().__init__()
    if not callable(getattr(module, method_name, None)):
      raise AttributeError(
          f'{type(module).__name__!r} has no callable method {method_name!r}.'
      )
    self.module = module
    self._method_name = method_name

  def forward(self, *args: Any, **kwargs: Any) -> Any:
    return getattr(self.module, self._method_name)(*args, **kwargs)


def parse_bool_flag(
    value: Any,
    default: bool = False,
    *,
    flag_name: str = 'flag',
) -> bool:
  """Parses a CLI / `extra_kwargs` boolean flag safely.

  Handles Python `bool`, `0`/`1` integers, and string tokens such as `'true'`,
  `'1'`, `'yes'` vs `'false'`, `'0'`, `'no'`, avoiding Fire's `bool('false') ==
  True` pitfall.

  Args:
    value: Raw flag value (`None` returns `default`).
    default: Default boolean returned when `value is None`.
    flag_name: Flag name included in error messages.

  Returns:
    Parsed boolean value.

  Raises:
    ValueError: If `value` cannot be parsed as a boolean.
  """
  if value is None:
    return default
  if isinstance(value, int) and value in (0, 1):
    return bool(value)
  if isinstance(value, str):
    lowered = value.strip().lower()
    if lowered in _TRUE_STRINGS:
      return True
    if lowered in _FALSE_STRINGS:
      return False
  raise ValueError(f'Invalid boolean value for {flag_name}: {value!r}')


def parse_int_flag(
    value: Any,
    default: int | None = None,
    *,
    flag_name: str = 'flag',
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
  """Parses an integer CLI / `extra_kwargs` flag with optional range checks.

  Rejects booleans (which are subclasses of `int` in Python) and non-integer
  values.

  Args:
    value: Raw flag value (`None` returns `default` if provided).
    default: Default integer returned when `value is None`.
    flag_name: Flag name included in error messages.
    min_value: Optional inclusive lower bound.
    max_value: Optional inclusive upper bound.

  Returns:
    Parsed integer value.

  Raises:
    ValueError: If `value` is `None` without a default, is a `bool`, cannot be
      parsed as an `int`, or falls outside `[min_value, max_value]`.
  """
  if value is None:
    if default is None:
      raise ValueError(f'Missing required integer flag: {flag_name}')
    parsed = default
  elif isinstance(value, bool):
    raise ValueError(f'Expected integer for {flag_name}, got bool: {value!r}')
  elif isinstance(value, int):
    parsed = value
  elif isinstance(value, str):
    stripped = value.strip()
    if not stripped:
      raise ValueError(f'Expected integer for {flag_name}, got empty string.')
    try:
      parsed = int(stripped)
    except ValueError as exc:
      raise ValueError(
          f'Invalid integer value for {flag_name}: {value!r}'
      ) from exc
  else:
    raise ValueError(f'Invalid integer value for {flag_name}: {value!r}')

  if min_value is not None and parsed < min_value:
    raise ValueError(f'{flag_name} must be >= {min_value}, got {parsed}.')
  if max_value is not None and parsed > max_value:
    raise ValueError(f'{flag_name} must be <= {max_value}, got {parsed}.')
  return parsed


def resolve_targets(
    raw_targets: Any,
    *,
    default: Sequence[str] = ('all',),
) -> frozenset[str]:
  """Resolves comma-separated or sequence export targets into a `frozenset`.

  Accepts an `ExportableModuleConfig` (reading `extra_kwargs.get('targets')`),
  a comma-separated string, an iterable of target names, or `None`.

  Args:
    raw_targets: `ExportableModuleConfig`, string, sequence of strings, or None.
    default: Default target names when `raw_targets` is `None` or empty.

  Returns:
    Immutable `frozenset` of normalized target names.
  """
  if isinstance(raw_targets, exportable_module_config.ExportableModuleConfig):
    raw_targets = raw_targets.extra_kwargs.get('targets')
  if raw_targets is None:
    return frozenset(default)
  if isinstance(raw_targets, str):
    parsed = frozenset(
        part.strip() for part in raw_targets.split(',') if part.strip()
    )
    return parsed if parsed else frozenset(default)
  parsed = frozenset(
      str(item).strip() for item in raw_targets if str(item).strip()
  )
  return parsed if parsed else frozenset(default)


def export_and_quantize_subgraph(
    signatures: Sequence[tuple[str, nn.Module, Mapping[str, Any]]],
    output_path: str,
    *,
    quantization_recipe: Any = None,
    use_v2: bool = False,
    weights_loader: weights_loader_lib.WeightsLoader | None = None,
    intermediates_dir: str | None = None,
    strict_export: bool = False,
    final_output_path: str | None = None,
) -> str:
  """Converts one or more named signatures to LiteRT and optionally quantizes.

  Uses public `litert_torch.converter_v2.Converter` when `use_v2=True` and
  Converter V2 is supported (with automatic `prepare_for_export` meta-buffer
  handling when `weights_loader` is supplied), falling back to public V1
  `litert_torch.convert` / `litert_torch.signature(...)` otherwise.

  Args:
    signatures: Non-empty sequence of `(signature_name, module, sample_kwargs)`
      tuples.
    output_path: Destination path for the exported FP32 `.tflite` model before
      quantization.
    quantization_recipe: Optional quantization recipe (supports comma-separated
      passes or `'none'`/`None` to skip quantization).
    use_v2: Whether to prefer Converter V2 (requires
      `converter_v2.is_supported()`).
    weights_loader: Optional streaming `WeightsLoader` for Converter V2
      meta-device export.
    intermediates_dir: Optional directory for Converter V2 intermediates. If
      `intermediates_dir` does not exist prior to the call, it is removed after
      conversion; if it already exists, a private scratch subdirectory is
      created inside it and only that subdirectory is removed.
    strict_export: Passed as `strict_export` to `litert_torch` conversion.
    final_output_path: Optional final path to move the resulting artifact to
      after quantization (e.g. a `.bin` section path).

  Returns:
    Path to the final exported (and optionally quantized / moved) artifact.

  Raises:
    ValueError: If `signatures` is empty.
    RuntimeError: If `weights_loader` is provided when Converter V2 is disabled
      or unsupported.
  """
  if not signatures:
    raise ValueError('signatures must contain at least one signature entry.')

  if out_dir := os.path.dirname(output_path):
    os.makedirs(out_dir, exist_ok=True)

  run_v2 = bool(use_v2) and converter_v2.is_supported()
  if weights_loader is not None and not run_v2:
    raise RuntimeError(
        'Converter V2 is required when streaming weights via `weights_loader`, '
        'but `use_v2=False` or `converter_v2.is_supported()` is False.'
    )
  if run_v2:
    modules = tuple(mod.eval() for _, mod, _ in signatures)
    owned_intermediates_dir: str | None = None
    effective_intermediates_dir = intermediates_dir
    if intermediates_dir:
      if os.path.exists(intermediates_dir):
        owned_intermediates_dir = tempfile.mkdtemp(
            prefix='export_subgraph_', dir=intermediates_dir
        )
        effective_intermediates_dir = owned_intermediates_dir
      else:
        owned_intermediates_dir = intermediates_dir
    try:
      with weights_loader_lib.prepare_for_export(
          weights_loader, *modules
      ) as prepared_loader:
        conv = converter_v2.Converter()
        for (sig_name, _, sample_kwargs), mod in zip(signatures, modules):
          conv.add_signature(sig_name, mod, sample_kwargs=dict(sample_kwargs))
        conv.convert(
            strict_export=strict_export,
            export_dir=effective_intermediates_dir,
            output_file_path=output_path,
            delete_in_memory_params=prepared_loader is not None,
            allow_reuse_intermediates=False,
            weights_loader=prepared_loader,
        )
    finally:
      if owned_intermediates_dir and os.path.exists(owned_intermediates_dir):
        shutil.rmtree(owned_intermediates_dir, ignore_errors=True)
  else:
    if len(signatures) == 1 and signatures[0][0] == 'serving_default':
      _, mod, sample_kwargs = signatures[0]
      edge_model = litert_torch.convert(
          mod.eval(),
          sample_kwargs=dict(sample_kwargs),
          strict_export=strict_export,
      )
    else:
      sig_name0, mod0, kwargs0 = signatures[0]
      builder = litert_torch.signature(
          sig_name0, mod0.eval(), sample_kwargs=dict(kwargs0)
      )
      for sig_name, mod, sample_kwargs in signatures[1:]:
        builder = builder.signature(
            sig_name, mod.eval(), sample_kwargs=dict(sample_kwargs)
        )
      edge_model = builder.convert(strict_export=strict_export)
    edge_model.export(output_path)
    del edge_model

  gc.collect()
  return quantization.quantize_and_cleanup(
      output_path,
      quantization_recipe,
      output_path=final_output_path,
      run_gc=True,
  )
