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
"""Public entry point for `export_hf` pluggable model extensions.

Uses PEP 562 lazy module attributes so importing a leaf subpackage under
`model_ext` (for example, a standalone helper module) does not eagerly
import all built-in extensions, `transformers`, or `layers.moe`. Built-in
extensions and MoE forward registrations load on the first registry lookup in
`model_ext.extension`.

See `model_ext/extension.py` for full hook documentation and
`model_ext/<arch>/extension.py` (e.g. `gemma3`, `gemma4`, `qwen3_5`, `whisper`,
`kokoro_tts`, `bonsai_flux2`, `minicpm_o`) for built-in implementations.
"""

from __future__ import annotations

import importlib
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
  from litert_torch.generative.export_hf.model_ext import extension

  AudioExportablesSpec = extension.AudioExportablesSpec
  CompositeModelExtension = extension.CompositeModelExtension
  ExportDefaults = extension.ExportDefaults
  FusedWeightSpec = extension.FusedWeightSpec
  ModelExtension = extension.ModelExtension
  VisionExportablesSpec = extension.VisionExportablesSpec
  compose_extensions = extension.compose_extensions
  get_model_extension = extension.get_model_extension
  load_extension_modules = extension.load_extension_modules
  register_model_extension = extension.register_model_extension
  registered_model_types = extension.registered_model_types
  resolve_model_extension = extension.resolve_model_extension
  unregister_model_extension = extension.unregister_model_extension

_EXTENSION_MODULE = "litert_torch.generative.export_hf.model_ext.extension"

_LAZY_EXPORTS: tuple[str, ...] = (
    "AudioExportablesSpec",
    "CompositeModelExtension",
    "ExportDefaults",
    "FusedWeightSpec",
    "ModelExtension",
    "VisionExportablesSpec",
    "compose_extensions",
    "get_model_extension",
    "load_extension_modules",
    "register_model_extension",
    "registered_model_types",
    "resolve_model_extension",
    "unregister_model_extension",
)

__all__ = list(_LAZY_EXPORTS)


def __getattr__(name: str) -> Any:
  if name in _LAZY_EXPORTS:
    ext_mod = importlib.import_module(_EXTENSION_MODULE)
    value = getattr(ext_mod, name)
    globals()[name] = value
    return value
  if not (name.startswith("__") and name.endswith("__")):
    full_name = f"{__name__}.{name}"
    try:
      module = importlib.import_module(full_name)
    except ModuleNotFoundError as exc:
      if exc.name == full_name:
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}"
        ) from exc
      raise
    globals()[name] = module
    return module
  raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
  return sorted(set(globals()) | set(_LAZY_EXPORTS))
