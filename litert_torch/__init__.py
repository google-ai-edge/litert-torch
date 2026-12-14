# Copyright 2024 The LiteRT Torch Authors.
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

from __future__ import annotations

import importlib
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
  from litert_torch import converter_v2
  from litert_torch._config import config
  from litert_torch._convert.interface import convert
  from litert_torch._convert.interface import Converter
  from litert_torch._convert.interface import experimental_add_compilation_backend
  from litert_torch._convert.interface import signature
  from litert_torch._convert.to_channel_last_io import to_channel_last_io
  from litert_torch.model import Model
  from litert_torch.version import __version__

_LAZY_IMPORTS: dict[str, tuple[str, str | None]] = {
    "converter_v2": ("litert_torch.converter_v2", None),
    "config": ("litert_torch._config", "config"),
    "convert": ("litert_torch._convert.interface", "convert"),
    "Converter": ("litert_torch._convert.interface", "Converter"),
    "experimental_add_compilation_backend": (
        "litert_torch._convert.interface",
        "experimental_add_compilation_backend",
    ),
    "signature": ("litert_torch._convert.interface", "signature"),
    "to_channel_last_io": (
        "litert_torch._convert.to_channel_last_io",
        "to_channel_last_io",
    ),
    "Model": ("litert_torch.model", "Model"),
    "__version__": ("litert_torch.version", "__version__"),
}

__all__ = [
    "Converter",
    "Model",
    "__version__",
    "config",
    "convert",
    "converter_v2",
    "experimental_add_compilation_backend",
    "load",
    "signature",
    "to_channel_last_io",
]


def __getattr__(name: str) -> Any:
  if name in _LAZY_IMPORTS:
    module_name, attr_name = _LAZY_IMPORTS[name]
    module = importlib.import_module(module_name)
    value = module if attr_name is None else getattr(module, attr_name)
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
  return sorted(set(globals()) | set(_LAZY_IMPORTS))


def load(path: str) -> Model:
  """Imports an litert_torch model from disk.

  Args:
    path: The path to the serialized litert_torch model.

  Returns:
    An litert_torch.model.Model object.
  """
  model_cls = __getattr__("Model")
  return model_cls.load(path)
