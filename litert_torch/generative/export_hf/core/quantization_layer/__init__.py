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
"""Quantization layer wrappers and checkpoint helpers for HuggingFace export."""

from collections.abc import Callable, Iterator, Mapping
import contextlib
import inspect
from typing import Any

from litert_torch.generative.export_hf.core.quantization_layer import gemma_quant
import torch

WeightsLoader = gemma_quant.WeightsLoader
QuantMethodPredicate = Callable[[Mapping[str, Any]], bool]

_QUANT_PARAM_SUFFIXES: dict[str, tuple[str, ...]] = {
    "gemma": gemma_quant.QUANT_PARAM_SUFFIXES,
}
_EXPORT_QUANT_METHODS: dict[
    str, list[tuple[QuantMethodPredicate | None, Callable[..., WeightsLoader]]]
] = {}


def register_export_quant_method(
    quant_method: str,
    prepare_for_export: Callable[..., WeightsLoader],
    param_suffixes: tuple[str, ...] = (),
    *,
    predicate: QuantMethodPredicate | None = None,
) -> None:
  """Registers a pre-quantized checkpoint `quant_method` for Converter V2 export.

  Multiple handlers may share the same `quant_method` when disambiguated by
  `predicate(quantization_config_dict)`. Specific predicate handlers are checked
  before fallback (`predicate=None`) handlers.

  Args:
    quant_method: The `quantization_config["quant_method"]` string.
    prepare_for_export: Callback `(model, cfg, weights_loader)` (optionally
      accepting `export_config=...`) returning a `WeightsLoader`.
    param_suffixes: Checkpoint parameter suffixes consumed by this handler.
    predicate: Optional matcher on the plain `quantization_config` dict.
  """
  entries = _EXPORT_QUANT_METHODS.setdefault(quant_method, [])
  for i, (existing_pred, existing_fn) in enumerate(entries):
    if existing_pred is predicate and existing_fn is prepare_for_export:
      entries[i] = (predicate, prepare_for_export)
      break
    if predicate is None and existing_pred is None:
      entries[i] = (None, prepare_for_export)
      break
  else:
    entries.append((predicate, prepare_for_export))
  if param_suffixes:
    existing = _QUANT_PARAM_SUFFIXES.get(quant_method, ())
    _QUANT_PARAM_SUFFIXES[quant_method] = tuple(
        dict.fromkeys((*existing, *param_suffixes))
    )


def _resolve_export_quant_method(
    cfg: Mapping[str, Any],
) -> Callable[..., WeightsLoader] | None:
  """Returns the registered handler matching `cfg`, or `None`."""
  quant_method = cfg.get("quant_method")
  if not isinstance(quant_method, str):
    return None
  entries = _EXPORT_QUANT_METHODS.get(quant_method)
  if not entries:
    return None
  fallback: Callable[..., WeightsLoader] | None = None
  for predicate, prepare_fn in entries:
    if predicate is None:
      fallback = prepare_fn
    elif predicate(cfg):
      return prepare_fn
  return fallback


def _accepts_export_config(fn: Callable[..., Any]) -> bool:
  """Returns whether `fn` accepts an `export_config` keyword argument."""
  try:
    params = inspect.signature(fn).parameters
  except (TypeError, ValueError):
    return False
  return "export_config" in params or any(
      p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
  )


def _quant_config_to_dict(quantization_config: Any) -> dict[str, Any] | None:
  """Converts a `PretrainedConfig.quantization_config` to a plain dict."""
  if not quantization_config:
    return None
  if isinstance(quantization_config, Mapping):
    return dict(quantization_config)
  to_dict = getattr(quantization_config, "to_dict", None)
  if callable(to_dict):
    return dict(to_dict())
  return None


def get_quantization_config(model_config: Any) -> Any:
  """Extracts `quantization_config` from `model_config` or its `text_config`."""
  if model_config is None:
    return None
  if isinstance(model_config, Mapping):
    qcfg = model_config.get("quantization_config")
    if qcfg:
      return qcfg
    text_cfg = model_config.get("text_config")
    if isinstance(text_cfg, Mapping):
      return text_cfg.get("quantization_config")
    return None
  qcfg = getattr(model_config, "quantization_config", None)
  if qcfg:
    return qcfg
  text_cfg = getattr(model_config, "text_config", None)
  if text_cfg is not None:
    qcfg = getattr(text_cfg, "quantization_config", None)
    if qcfg:
      return qcfg
  get_text_config = getattr(model_config, "get_text_config", None)
  if callable(get_text_config):
    try:
      text_cfg = get_text_config(decoder=True)
    except TypeError:
      text_cfg = get_text_config()
    return getattr(text_cfg, "quantization_config", None)
  return None


def is_supported_quantization_config(quantization_config: Any) -> bool:
  """Returns whether `quantization_config` is supported by `export_hf`."""
  cfg = _quant_config_to_dict(quantization_config)
  if not cfg:
    return False
  return _resolve_export_quant_method(cfg) is not None


def prepare_quantized_model_for_export(
    model: torch.nn.Module,
    quantization_config: Any,
    weights_loader: WeightsLoader,
    *,
    export_config: Any = None,
) -> WeightsLoader:
  """Prepares a meta-device model with `quantization_config` for V2 export."""
  cfg = _quant_config_to_dict(quantization_config)
  if not cfg:
    raise ValueError("Missing quantization_config.")
  prepare_fn = _resolve_export_quant_method(cfg)
  if prepare_fn is None:
    quant_method = cfg.get("quant_method")
    raise NotImplementedError(
        f"Quantization method {quant_method!r} is not supported yet."
    )
  if _accepts_export_config(prepare_fn):
    return prepare_fn(model, cfg, weights_loader, export_config=export_config)
  return prepare_fn(model, cfg, weights_loader)


@contextlib.contextmanager
def prepare_quantized_export_modules(
    weights_loader: WeightsLoader | None, *roots: torch.nn.Module
) -> Iterator[None]:
  """Applies pre-quantized checkpoint layers to the modules to be exported.

  Model extensions can reauthor and fuse the source model's layers after
  `prepare_quantized_model_for_export`. If `weights_loader` defines
  `prepare_export_modules(*roots, weights_loader=...)`, this calls it before
  tracing `roots`. If it returns a context manager, the context manager is
  entered so any mutations to shared source modules are restored on exit.

  Args:
    weights_loader: The loader returned by `prepare_quantized_model_for_export`,
      or any other loader (then a no-op).
    *roots: The modules to be exported.

  Yields:
    None.
  """
  prepare = getattr(weights_loader, "prepare_export_modules", None)
  if not callable(prepare):
    yield
    return
  cm = prepare(*roots)
  if cm is not None and hasattr(cm, "__enter__"):
    with cm:
      yield
  else:
    yield


def get_quant_param_suffixes(
    quant_method: str | None = None,
) -> tuple[str, ...]:
  """Returns parameter name suffixes holding quantization scales/zero-points."""
  if quant_method is None:
    return ()
  return _QUANT_PARAM_SUFFIXES.get(quant_method, ())


def load_quant_scales_(
    model: torch.nn.Module,
    weights_loader: WeightsLoader,
    quant_method: str | None = "gemma",
) -> torch.nn.Module:
  """Loads quantization scale/metadata parameters for `quant_method` onto CPU."""
  if quant_method == "gemma":
    return gemma_quant.load_gemma_quant_scales_(model, weights_loader)
  return model
