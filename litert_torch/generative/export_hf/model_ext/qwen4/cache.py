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
"""KV, QSA indexer, GDN, and PLE cache classes for Qwen4-Exp.

Covers `qwen_sparse_attention` / `indexed_attention`, `linear_attention`, and
optional Per-Layer Embeddings on top of `export_hf.core.cache`.
"""

from collections.abc import Iterable
from typing import Any, cast

# Registers torch.ops.tfl.* custom ops.
from litert_torch.backend.torch_tfl import _ops as _
from litert_torch.generative.custom_ops import dynamic_update_slice as tfl_dus
from litert_torch.generative.export_hf.core import cache as cache_lib
from litert_torch.generative.export_hf.core import cache_base as cache_base_lib
from litert_torch.generative.export_hf.core import exportable_module_config
from litert_torch.generative.export_hf.core.split_cache import cache as split_cache_lib
import torch
from torch.utils import _pytree as pytree

SPARSE_ATTENTION_LAYER_TYPES = frozenset({
    "qwen_sparse_attention",
    "indexed_attention",
})
ATTENTION_LAYER_TYPES = frozenset({
    "full_attention",
    "sliding_attention",
    "qwen_sparse_attention",
    "indexed_attention",
})


def _extract_target_device(
    args: tuple[Any, ...], kwargs: dict[str, Any]
) -> torch.device | str | None:
  """Extracts target device from `nn.Module.to` / `Tensor.to` arguments."""
  device = kwargs.get("device")
  if device is None and args and isinstance(args[0], (torch.device, str)):
    device = args[0]
  return device


def uses_native_kv_cache(export_config: Any) -> bool:
  """Returns whether native Converter V2 INT8/INT4 KV cache emission is active.

  `quant.quantize`/`quant.dequantize` custom calls are only lowered before HLO
  legalization in Converter V2 (`use_v2=True`), and direct `odml.cache_update`
  emission requires `apply_gpu_composites=True`.
  """
  return bool(
      getattr(export_config, "use_v2", False)
      and getattr(export_config, "apply_gpu_composites", False)
  )


def _resolve_runtime_cache_dtype(
    export_config: exportable_module_config.ExportableModuleConfig,
) -> torch.dtype:
  """Resolves TFLite-compatible state cache dtype (`bfloat16` -> `float32`)."""
  cache_dtype = export_config.get_cache_dtype()
  if cache_dtype == torch.bfloat16:
    return torch.float32
  return cache_dtype


def should_emit_qsa_indexer_cache(
    model_config: Any,
    export_config: Any,
    cache_length: int | None = None,
) -> bool:
  """Returns whether QSA `indexer_keys` state buffers should be emitted."""
  if hasattr(model_config, "text_config") and (
      model_config.text_config is not None
  ):
    model_config = model_config.text_config
  layer_types = getattr(model_config, "layer_types", None)
  if layer_types is not None and not any(
      lt in SPARSE_ATTENTION_LAYER_TYPES for lt in layer_types
  ):
    return False
  indexer_budget = int(getattr(model_config, "indexer_budget", 0) or 0)
  indexer_head_dim = int(getattr(model_config, "indexer_head_dim", 0) or 0)
  if indexer_budget <= 0 or indexer_head_dim <= 0:
    return False

  extra_kwargs = getattr(export_config, "extra_kwargs", None) or {}
  explicit_qsa = extra_kwargs.get("enable_qsa_indexer")
  if explicit_qsa is not None and not explicit_qsa:
    return False
  if explicit_qsa is None and bool(
      getattr(export_config, "enable_gpu_dynamic_cache", False)
  ):
    # Dynamic magic-number KV cache (`cache_length=32771`, default 4096) scales
    # dimensions divisible by prime `32771`; QSA block pooling (`S // 4`) uses
    # non-prime block counts and out-of-place `dynamic_update_slice` buffers, so
    # dynamic-cache exports use exact dense GQA across all attention layers.
    return False

  if cache_length is None:
    cache_lengths = getattr(export_config, "cache_lengths", None) or [
        getattr(export_config, "cache_length", 0)
    ]
    resolved_len = max((int(c or 0) for c in cache_lengths), default=0)
  else:
    resolved_len = int(cache_length)
  return resolved_len > indexer_budget


def ple_conv_num_stages(conv_kernel_size: int, conv_dilation: int) -> int:
  """Returns the number of chained `odml.short_conv_step` stages for PLE conv.

  ML Drift's `odml.short_conv_step` supports `conv_L_cache` in `[2, 4]`. When
  `(conv_kernel_size - 1) * conv_dilation + 1 <= 4`, a single composite stage
  suffices (`kv_cache_ple_c_{i}`). Larger dilated kernels (e.g. `K=4, D=3`,
  effective length 10) chain `conv_kernel_size - 1` delay-by-`D` stages
  (`kv_cache_ple_c_{i}_0`, ...), each with `conv_L_cache = D + 1 <= 4`.

  Args:
    conv_kernel_size: PLE depthwise conv kernel size.
    conv_dilation: PLE depthwise conv dilation factor (`ngram_size`).

  Returns:
    Number of chained `odml.short_conv_step` stages (`>= 1`).
  """
  num_taps = (conv_kernel_size - 1) * conv_dilation + 1
  if num_taps > 4 and 1 <= conv_dilation <= 3:
    return conv_kernel_size - 1
  return 1


def is_ple_lookup_on_cpu(export_config: Any) -> bool:
  """Returns whether the PLE n-gram hash + table gather run in the CPU embedder."""
  extra_kwargs = getattr(export_config, "extra_kwargs", None) or {}
  return bool(extra_kwargs.get("ple_lookup_on_cpu", False))


def _build_ple_states(
    model_config: Any,
    layer_index: int,
    batch_size: int,
    cache_dtype: torch.dtype,
    externalize_ple: bool = False,
    ple_lookup_on_cpu: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor | list[torch.Tensor] | None]:
  """Allocates channels-last PLE n-gram and short-conv state tensors."""
  del cache_dtype, externalize_ple
  ple_layer_ids = getattr(model_config, "ple_layer_ids", None) or []
  if (layer_index + 1) not in ple_layer_ids:
    return None, None
  ngram_size = int(getattr(model_config, "ngram_size", 3))
  hc_count = int(getattr(model_config, "hc_count", 4))
  hidden_size = int(model_config.hidden_size)
  conv_kernel = int(getattr(model_config, "ple_conv_kernel_size", 4))
  short_conv_len = (conv_kernel - 1) * ngram_size
  # Both PLE states are updated in-place via `odml.short_conv_step` in float32
  # (matching GDN `conv_states`); zero-initialized `ple_ngram` limb deltas map
  # directly to `eos_token_id`. With `ple_lookup_on_cpu`, the n-gram history
  # lives in the LiteRT-LM runtime, so no `kv_cache_ple_ng_*` state is created.
  if ple_lookup_on_cpu:
    ple_ngram = None
  else:
    ple_ngram = torch.zeros(
        (batch_size, ngram_size - 1, 4 * ngram_size),
        dtype=torch.float32,
    )
  num_stages = ple_conv_num_stages(conv_kernel, ngram_size)
  if num_stages > 1:
    ple_conv: torch.Tensor | list[torch.Tensor] = [
        torch.zeros(
            (batch_size, ngram_size, hc_count * hidden_size),
            dtype=torch.float32,
        )
        for _ in range(num_stages)
    ]
  else:
    ple_conv = torch.zeros(
        (batch_size, short_conv_len, hc_count * hidden_size),
        dtype=torch.float32,
    )
  return ple_ngram, ple_conv


def _move_ple_states(
    layer: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> None:
  """Moves optional PLE state tensors to the target device in float32."""
  device = _extract_target_device(args, kwargs)
  if getattr(layer, "ple_ngram_states", None) is not None:
    if device is not None:
      layer.ple_ngram_states = layer.ple_ngram_states.to(
          device=device, dtype=torch.float32
      )
    else:
      layer.ple_ngram_states = layer.ple_ngram_states.to(dtype=torch.float32)
  ple_c = getattr(layer, "ple_conv_states", None)
  if ple_c is not None:
    if isinstance(ple_c, (list, tuple)):
      layer.ple_conv_states = [
          (
              t.to(device=device, dtype=torch.float32)
              if device is not None
              else t.to(dtype=torch.float32)
          )
          for t in ple_c
      ]
    elif device is not None:
      layer.ple_conv_states = ple_c.to(device=device, dtype=torch.float32)
    else:
      layer.ple_conv_states = ple_c.to(dtype=torch.float32)


class Qwen4ExpConvCacheLayer(cache_lib.LiteRTLMConvCacheLayer):
  """GDN linear-attention cache layer with optional PLE state buffers."""

  def __init__(
      self,
      conv_states: torch.Tensor,
      recurrent_states: torch.Tensor | None = None,
      layer_type: str | None = None,
      batch_size: int = 1,
      ple_ngram_states: torch.Tensor | None = None,
      ple_conv_states: torch.Tensor | list[torch.Tensor] | None = None,
      **kwargs: Any,
  ):
    """Initializes the GDN cache layer."""
    super().__init__(
        conv_states=conv_states,
        recurrent_states=recurrent_states,
        layer_type=layer_type,
        batch_size=batch_size,
        **kwargs,
    )
    self.ple_ngram_states = ple_ngram_states
    self.ple_conv_states = ple_conv_states

  @classmethod
  def create_from_config(
      cls,
      model_config: Any,
      layer_index: int,
      export_config: exportable_module_config.ExportableModuleConfig,
      **kwargs: Any,
  ) -> "Qwen4ExpConvCacheLayer":
    """Creates a GDN cache layer from model and export configs."""
    base_layer = cast(
        Qwen4ExpConvCacheLayer,
        super().create_from_config(
            model_config, layer_index, export_config, **kwargs
        ),
    )
    # Keep GDN `conv_states` in float32 (matching `recurrent_states`):
    # `short_conv.py` updates padded prefill state via `torch.ops.tfl.gather`,
    # which TFLite legalizes on float32/int but marks illegal on float16.
    if isinstance(getattr(base_layer, "conv_states", None), torch.Tensor):
      base_layer.conv_states = base_layer.conv_states.to(torch.float32)
    if isinstance(getattr(base_layer, "recurrent_states", None), torch.Tensor):
      base_layer.recurrent_states = base_layer.recurrent_states.to(
          torch.float32
      )
    cache_dtype = _resolve_runtime_cache_dtype(export_config)
    ple_ng, ple_c = _build_ple_states(
        model_config,
        layer_index,
        base_layer.batch_size,
        cache_dtype,
        externalize_ple=bool(
            getattr(export_config, "externalize_embedder", False)
        ),
        ple_lookup_on_cpu=is_ple_lookup_on_cpu(export_config),
    )
    base_layer.ple_ngram_states = ple_ng
    base_layer.ple_conv_states = ple_c
    return base_layer

  def to(self, *args: Any, **kwargs: Any) -> "Qwen4ExpConvCacheLayer":
    """See base class."""
    super().to(*args, **kwargs)
    device = _extract_target_device(args, kwargs)
    if isinstance(getattr(self, "conv_states", None), torch.Tensor):
      if device is not None:
        self.conv_states = self.conv_states.to(
            device=device, dtype=torch.float32
        )
      else:
        self.conv_states = self.conv_states.to(dtype=torch.float32)
    _move_ple_states(self, args, kwargs)
    return self


class Qwen4ExpSparseCacheLayer(cache_lib.LiteRTLMCacheLayer):
  """KV cache layer supporting Qwen Sparse Attention (`indexer_keys`) & PLE."""

  def __init__(
      self,
      key_cache: torch.Tensor,
      value_cache: torch.Tensor,
      layer_type: str,
      batch_size: int = 1,
      k_ts_idx: int = 2,
      v_ts_idx: int = 3,
      indexer_keys: torch.Tensor | None = None,
      indexer_ring_k: torch.Tensor | None = None,
      indexer_block_k: torch.Tensor | None = None,
      ple_ngram_states: torch.Tensor | None = None,
      ple_conv_states: torch.Tensor | list[torch.Tensor] | None = None,
      **kwargs: Any,
  ):
    """Initializes the attention + optional QSA indexer cache layer."""
    base_layer_type = (
        "full_attention"
        if layer_type in SPARSE_ATTENTION_LAYER_TYPES
        else layer_type
    )
    super().__init__(
        key_cache=key_cache,
        value_cache=value_cache,
        layer_type=base_layer_type,
        batch_size=batch_size,
        k_ts_idx=k_ts_idx,
        v_ts_idx=v_ts_idx,
        **kwargs,
    )
    self.layer_type = layer_type
    self.indexer_keys = indexer_keys
    self.indexer_ring_k = indexer_ring_k
    self.indexer_block_k = indexer_block_k
    self.ple_ngram_states = ple_ngram_states
    self.ple_conv_states = ple_conv_states

  def update_indexer(self, raw_keys: torch.Tensor) -> torch.Tensor | None:
    """Updates the QSA raw-key cache `[B, S, D_idx]` along sequence axis 1."""
    if self.indexer_keys is None:
      return None
    cache_kwargs = self.get_cache_runtime_args()
    cache_position = cache_kwargs.get("cache_position")
    if cache_position is None:
      raise ValueError("cache_position must be set for QSA indexer update.")
    pos0 = (
        cache_position.clone()
        if cache_position.dim() == 0
        else cache_position[0].clone()
    )
    zero = torch.zeros((), dtype=pos0.dtype, device=pos0.device)
    raw_keys_cast = raw_keys.to(self.indexer_keys.dtype)
    self.indexer_keys = tfl_dus.dynamic_update_slice(
        self.indexer_keys, raw_keys_cast, [zero, pos0, zero]
    )
    return self.indexer_keys

  @classmethod
  def create_from_config(
      cls,
      model_config: Any,
      layer_index: int,
      export_config: exportable_module_config.ExportableModuleConfig,
      **kwargs: Any,
  ) -> "Qwen4ExpSparseCacheLayer":
    """Creates a QSA / full-attention cache layer from model config."""
    k_shape, v_shape, raw_layer_type = cls._infer_cache_shape_from_config(
        model_config, layer_index, export_config
    )
    cache_dtype = _resolve_runtime_cache_dtype(export_config)
    batch_size = kwargs.pop("batch_size", export_config.batch_size)
    cache_length = kwargs.pop("cache_length", export_config.cache_length)
    del kwargs
    kv_cache_scales = getattr(model_config, "kv_cache_scales", None) or {}
    use_native_kv = layer_index in kv_cache_scales and uses_native_kv_cache(
        export_config
    )
    kv_scale_k = None
    kv_scale_v = None
    kv_k_bits = 8
    kv_v_bits = 8
    kv_tensor_dtype = cache_dtype
    if use_native_kv:
      kv_scale_k, kv_scale_v = kv_cache_scales[layer_index]
      kv_bits_map = getattr(model_config, "kv_cache_bits", None) or {}
      if layer_index in kv_bits_map:
        kv_k_bits, kv_v_bits = kv_bits_map[layer_index]
      kv_tensor_dtype = torch.int8
    keys = torch.zeros(k_shape, dtype=kv_tensor_dtype)
    values = torch.zeros(v_shape, dtype=kv_tensor_dtype)

    indexer_keys = None
    indexer_ring_k = None
    indexer_block_k = None
    if raw_layer_type in SPARSE_ATTENTION_LAYER_TYPES and (
        should_emit_qsa_indexer_cache(model_config, export_config, cache_length)
    ):
      indexer_head_dim = int(getattr(model_config, "indexer_head_dim", 0) or 0)
      extra_kwargs = getattr(export_config, "extra_kwargs", None) or {}
      if bool(extra_kwargs.get("use_qsa_composites", False)):
        compress_ratio = int(
            getattr(model_config, "indexer_compress_ratio", 4) or 4
        )
        max_blocks = cache_length // compress_ratio
        indexer_ring_k = torch.zeros(
            (batch_size, compress_ratio, indexer_head_dim),
            dtype=cache_dtype,
        )
        indexer_block_k = torch.zeros(
            (batch_size, max_blocks, indexer_head_dim),
            dtype=cache_dtype,
        )
      else:
        indexer_keys = torch.zeros(
            (batch_size, cache_length, indexer_head_dim),
            dtype=cache_dtype,
        )

    ple_ng, ple_c = _build_ple_states(
        model_config,
        layer_index,
        batch_size,
        cache_dtype,
        externalize_ple=bool(
            getattr(export_config, "externalize_embedder", False)
        ),
        ple_lookup_on_cpu=is_ple_lookup_on_cpu(export_config),
    )
    k_ts = export_config.k_ts_idx if export_config.k_ts_idx is not None else 2
    v_ts = export_config.v_ts_idx if export_config.v_ts_idx is not None else 3
    return cls(
        key_cache=keys,
        value_cache=values,
        layer_type=raw_layer_type,
        batch_size=batch_size,
        k_ts_idx=k_ts,
        v_ts_idx=v_ts,
        indexer_keys=indexer_keys,
        indexer_ring_k=indexer_ring_k,
        indexer_block_k=indexer_block_k,
        ple_ngram_states=ple_ng,
        ple_conv_states=ple_c,
        kv_scale_k=kv_scale_k,
        kv_scale_v=kv_scale_v,
        kv_k_bits=kv_k_bits,
        kv_v_bits=kv_v_bits,
    )

  def to(self, *args: Any, **kwargs: Any) -> "Qwen4ExpSparseCacheLayer":
    """See base class."""
    super().to(*args, **kwargs)
    if self.indexer_keys is not None:
      self.indexer_keys = self.indexer_keys.to(*args, **kwargs)
    if self.indexer_ring_k is not None:
      self.indexer_ring_k = self.indexer_ring_k.to(*args, **kwargs)
    if self.indexer_block_k is not None:
      self.indexer_block_k = self.indexer_block_k.to(*args, **kwargs)
    _move_ple_states(self, args, kwargs)
    return self


@cache_base_lib.register_cache_implementation
class Qwen4ExpLiteRTLMCache(cache_lib.LiteRTLMCache):
  """Hybrid LiteRT-LM cache supporting GDN, QSA (`indexer_keys`), and PLE."""

  def update_indexer(
      self, raw_keys: torch.Tensor, layer_idx: int
  ) -> torch.Tensor | None:
    """Updates QSA indexer keys on `self.layers[layer_idx]`."""
    layer: Any = self.layers[layer_idx]
    if hasattr(layer, "update_indexer"):
      return layer.update_indexer(raw_keys)
    return None

  @classmethod
  def create_from_config(
      cls,
      model_config: Any,
      export_config: exportable_module_config.ExportableModuleConfig,
      **kwargs: Any,
  ) -> "Qwen4ExpLiteRTLMCache":
    """Creates a Qwen4-Exp hybrid cache from `model_config`."""
    if hasattr(model_config, "text_config") and (
        model_config.text_config is not None
    ):
      model_config = model_config.text_config
    num_layers = model_config.num_hidden_layers
    num_shared = getattr(model_config, "num_kv_shared_layers", 0)
    layers = []
    for idx in range(num_layers - num_shared):
      layer_type = "full_attention"
      if getattr(model_config, "layer_types", None) is not None:
        layer_type = model_config.layer_types[idx]
      if layer_type in ("conv", "linear_attention"):
        layers.append(
            Qwen4ExpConvCacheLayer.create_from_config(
                model_config, idx, export_config, **kwargs
            )
        )
      elif layer_type in ATTENTION_LAYER_TYPES:
        layers.append(
            Qwen4ExpSparseCacheLayer.create_from_config(
                model_config, idx, export_config, **kwargs
            )
        )
      else:
        raise ValueError(f"Unsupported Qwen4-Exp layer type: {layer_type}")
    return cls(layers)


def _flatten_qwen4_kvc(
    kvc: Qwen4ExpLiteRTLMCache,
) -> tuple[list[torch.Tensor], tuple[list[str], tuple[Any, ...]]]:
  """Flattens `Qwen4ExpLiteRTLMCache` into deterministic state tensors."""
  flattened: list[torch.Tensor] = []
  flat_names: list[str] = []
  num_layers = len(kvc.layers)
  batch_size = 1
  k_ts_idx = 2
  v_ts_idx = 3
  for layer in kvc.layers:
    if isinstance(layer, cache_lib.LiteRTLMCacheLayer):
      batch_size = layer.get_batch_size()
      k_ts_idx = layer.get_k_ts_idx()
      v_ts_idx = layer.get_v_ts_idx()
      break
  else:
    if kvc.layers:
      batch_size = int(getattr(kvc.layers[0], "batch_size", 1))

  layer_types: list[str] = []
  has_idx_flags: list[bool] = []
  has_idx_comp_flags: list[bool] = []
  has_ple_flags: list[tuple[bool, int]] = []
  kv_quant_meta: list[tuple[float, float, int, int] | None] = []
  for i, raw_layer in enumerate(kvc.layers):
    layer: Any = raw_layer
    ltype = getattr(layer, "layer_type", "full_attention")
    layer_types.append(ltype)
    sk = getattr(layer, "kv_scale_k", None)
    sv = getattr(layer, "kv_scale_v", None)
    if sk is not None and sv is not None:
      kv_quant_meta.append((
          float(sk),
          float(sv),
          int(getattr(layer, "kv_k_bits", 8)),
          int(getattr(layer, "kv_v_bits", 8)),
      ))
    else:
      kv_quant_meta.append(None)
    if ltype == "conv":
      flattened.append(layer.conv_states)
      flat_names.append(f"c_{i}")
      has_idx_flags.append(False)
      has_idx_comp_flags.append(False)
    elif ltype == "linear_attention":
      flattened.append(layer.conv_states)
      flat_names.append(f"c_{i}")
      flattened.append(layer.recurrent_states)
      flat_names.append(f"r_{i}")
      has_idx_flags.append(False)
      has_idx_comp_flags.append(False)
    elif ltype in ATTENTION_LAYER_TYPES:
      flattened.append(layer.keys)
      flat_names.append(f"k_{i}")
      flattened.append(layer.values)
      flat_names.append(f"v_{i}")
      idx_keys = getattr(layer, "indexer_keys", None)
      if idx_keys is not None:
        flattened.append(idx_keys)
        flat_names.append(f"idx_k_{i}")
        has_idx_flags.append(True)
      else:
        has_idx_flags.append(False)
      idx_ring_k = getattr(layer, "indexer_ring_k", None)
      idx_block_k = getattr(layer, "indexer_block_k", None)
      if idx_ring_k is not None and idx_block_k is not None:
        flattened.append(idx_ring_k)
        flat_names.append(f"idx_ring_k_{i}")
        flattened.append(idx_block_k)
        flat_names.append(f"idx_block_k_{i}")
        has_idx_comp_flags.append(True)
      else:
        has_idx_comp_flags.append(False)
    else:
      raise ValueError(f"Unsupported layer type in flatten: {ltype}")

    ple_ng = getattr(layer, "ple_ngram_states", None)
    ple_c = getattr(layer, "ple_conv_states", None)
    has_ng = ple_ng is not None
    if has_ng:
      flattened.append(ple_ng)
      flat_names.append(f"ple_ng_{i}")
    if isinstance(ple_c, (list, tuple)):
      for stage_idx, stage_t in enumerate(ple_c):
        flattened.append(stage_t)
        flat_names.append(f"ple_c_{i}_{stage_idx}")
      has_ple_flags.append((has_ng, len(ple_c)))
    elif ple_c is not None:
      flattened.append(ple_c)
      flat_names.append(f"ple_c_{i}")
      has_ple_flags.append((has_ng, 1))
    else:
      has_ple_flags.append((has_ng, 0))

  meta = (
      batch_size,
      num_layers,
      k_ts_idx,
      v_ts_idx,
      layer_types,
      has_idx_flags,
      has_idx_comp_flags,
      has_ple_flags,
      kv_quant_meta,
  )
  return flattened, (flat_names, meta)


def _unflatten_qwen4_kvc(
    values: Iterable[Any],
    context: Any,
) -> Qwen4ExpLiteRTLMCache:
  """Unflattens `Qwen4ExpLiteRTLMCache` from PyTree leaf tensors."""
  flat_names, meta = context
  (
      batch_size,
      num_layers,
      k_ts_idx,
      v_ts_idx,
      layer_types,
      has_idx_flags,
      has_idx_comp_flags,
      has_ple_flags,
      kv_quant_meta,
  ) = meta
  name_to_val = dict(zip(flat_names, list(values), strict=True))
  layers = []
  for i in range(num_layers):
    ltype = layer_types[i]
    has_ng, num_ple_c = has_ple_flags[i]
    ple_ng = name_to_val.get(f"ple_ng_{i}") if has_ng else None
    if num_ple_c > 1:
      ple_c: torch.Tensor | list[torch.Tensor] | None = [
          name_to_val[f"ple_c_{i}_{stage_idx}"]
          for stage_idx in range(num_ple_c)
      ]
    elif num_ple_c == 1:
      ple_c = name_to_val.get(f"ple_c_{i}")
    else:
      ple_c = None
    if ltype == "conv":
      layers.append(
          Qwen4ExpConvCacheLayer(
              conv_states=name_to_val[f"c_{i}"],
              batch_size=batch_size,
              layer_type=ltype,
              ple_ngram_states=ple_ng,
              ple_conv_states=ple_c,
          )
      )
    elif ltype == "linear_attention":
      layers.append(
          Qwen4ExpConvCacheLayer(
              conv_states=name_to_val[f"c_{i}"],
              recurrent_states=name_to_val[f"r_{i}"],
              batch_size=batch_size,
              layer_type=ltype,
              ple_ngram_states=ple_ng,
              ple_conv_states=ple_c,
          )
      )
    elif ltype in ATTENTION_LAYER_TYPES:
      idx_k = name_to_val.get(f"idx_k_{i}") if has_idx_flags[i] else None
      idx_ring_k = (
          name_to_val.get(f"idx_ring_k_{i}") if has_idx_comp_flags[i] else None
      )
      idx_block_k = (
          name_to_val.get(f"idx_block_k_{i}") if has_idx_comp_flags[i] else None
      )
      qmeta = kv_quant_meta[i]
      layers.append(
          Qwen4ExpSparseCacheLayer(
              key_cache=name_to_val[f"k_{i}"],
              value_cache=name_to_val[f"v_{i}"],
              layer_type=ltype,
              batch_size=batch_size,
              k_ts_idx=k_ts_idx,
              v_ts_idx=v_ts_idx,
              indexer_keys=idx_k,
              indexer_ring_k=idx_ring_k,
              indexer_block_k=idx_block_k,
              ple_ngram_states=ple_ng,
              ple_conv_states=ple_c,
              kv_scale_k=qmeta[0] if qmeta is not None else None,
              kv_scale_v=qmeta[1] if qmeta is not None else None,
              kv_k_bits=qmeta[2] if qmeta is not None else 8,
              kv_v_bits=qmeta[3] if qmeta is not None else 8,
          )
      )
    else:
      raise ValueError(f"Unsupported layer type in unflatten: {ltype}")
  return Qwen4ExpLiteRTLMCache(layers)


def _flatten_qwen4_kvc_with_keys(kvc: Qwen4ExpLiteRTLMCache) -> Any:
  flattened, (flat_names, _) = _flatten_qwen4_kvc(kvc)
  return [
      (pytree.MappingKey(k), v)
      for k, v in zip(flat_names, flattened, strict=True)
  ], flat_names


pytree.register_pytree_node(
    Qwen4ExpLiteRTLMCache,
    _flatten_qwen4_kvc,
    _unflatten_qwen4_kvc,
    flatten_with_keys_fn=_flatten_qwen4_kvc_with_keys,
    serialized_type_name="",
)


class Qwen4ExpSplitCacheLayer(split_cache_lib.LiteRTLMSplitCacheLayer):
  """Split-cache layer supporting Qwen Sparse Attention."""

  def __init__(
      self,
      key_cache: Any,
      value_cache: Any,
      batch_size: int = 1,
      k_ts_idx: int = 2,
      v_ts_idx: int = 3,
      layer_type: str = "full_attention",
      indexer_keys: torch.Tensor | None = None,
      **kwargs: Any,
  ):
    """Initializes split-cache layer."""
    super().__init__(
        key_cache=key_cache,
        value_cache=value_cache,
        batch_size=batch_size,
        k_ts_idx=k_ts_idx,
        v_ts_idx=v_ts_idx,
        layer_type=layer_type,
        **kwargs,
    )
    self.indexer_keys = indexer_keys
    self.indexer_slice: torch.Tensor | None = None

  def update_indexer(self, raw_keys: torch.Tensor) -> torch.Tensor | None:
    """Records current step's raw keys slice and returns past || current."""
    if self.indexer_keys is None:
      return None
    raw_cast = raw_keys.to(self.indexer_keys.dtype)
    self.indexer_slice = raw_cast
    return torch.cat([self.indexer_keys, raw_cast], dim=1)

  @classmethod
  def create_from_config(
      cls,
      model_config: Any,
      layer_index: int,
      export_config: exportable_module_config.ExportableModuleConfig,
      **kwargs: Any,
  ) -> "Qwen4ExpSplitCacheLayer":
    """Creates a split-cache layer from model config."""
    k_shape, v_shape = cls._infer_cache_shape_from_config(
        model_config, layer_index, export_config, **kwargs
    )
    cache_dtype = _resolve_runtime_cache_dtype(export_config)
    keys = torch.zeros(k_shape, dtype=cache_dtype)
    values = torch.zeros(v_shape, dtype=cache_dtype)
    layer_type = kwargs.pop("layer_type", "full_attention")
    batch_size = kwargs.pop("batch_size", export_config.batch_size)
    cache_length = kwargs.pop("cache_length", export_config.cache_length)
    indexer_keys = None
    if layer_type in SPARSE_ATTENTION_LAYER_TYPES and (
        should_emit_qsa_indexer_cache(model_config, export_config, cache_length)
    ):
      indexer_head_dim = int(getattr(model_config, "indexer_head_dim", 0) or 0)
      indexer_keys = torch.zeros(
          (batch_size, cache_length, indexer_head_dim), dtype=cache_dtype
      )
    k_ts = export_config.k_ts_idx if export_config.k_ts_idx is not None else 2
    v_ts = export_config.v_ts_idx if export_config.v_ts_idx is not None else 3
    return cls(
        (keys, None),
        (values, None),
        batch_size=batch_size,
        k_ts_idx=k_ts,
        v_ts_idx=v_ts,
        layer_type=layer_type,
        indexer_keys=indexer_keys,
        **kwargs,
    )

  def to(self, *args: Any, **kwargs: Any) -> "Qwen4ExpSplitCacheLayer":
    """See base class."""
    super().to(*args, **kwargs)
    if self.indexer_keys is not None:
      self.indexer_keys = self.indexer_keys.to(*args, **kwargs)
    if self.indexer_slice is not None:
      self.indexer_slice = self.indexer_slice.to(*args, **kwargs)
    return self


@cache_base_lib.register_cache_implementation
class Qwen4ExpSplitCache(split_cache_lib.LiteRTLMSplitCache):
  """Split-cache container for hybrid GDN + QSA NPU export."""

  def update_indexer(
      self, raw_keys: torch.Tensor, layer_idx: int
  ) -> torch.Tensor | None:
    """Updates QSA indexer slice on `self.layers[layer_idx]`."""
    layer: Any = self.layers[layer_idx]
    if hasattr(layer, "update_indexer"):
      return layer.update_indexer(raw_keys)
    return None

  @classmethod
  def create_from_config(
      cls,
      model_config: Any,
      export_config: exportable_module_config.ExportableModuleConfig,
      **kwargs: Any,
  ) -> "Qwen4ExpSplitCache":
    """Creates a hybrid split-cache from `model_config`."""
    if hasattr(model_config, "text_config") and (
        model_config.text_config is not None
    ):
      model_config = model_config.text_config
    num_layers = model_config.num_hidden_layers
    num_shared = getattr(model_config, "num_kv_shared_layers", 0)
    layers = []
    for idx in range(num_layers - num_shared):
      layer_type = "full_attention"
      if getattr(model_config, "layer_types", None) is not None:
        layer_type = model_config.layer_types[idx]
      if layer_type in ("conv", "linear_attention"):
        layers.append(
            Qwen4ExpConvCacheLayer.create_from_config(
                model_config, idx, export_config, **kwargs
            )
        )
      else:
        layers.append(
            Qwen4ExpSplitCacheLayer.create_from_config(
                model_config,
                idx,
                export_config,
                layer_type=layer_type,
                **kwargs,
            )
        )
    return cls(layers)


def _flatten_qwen4_split_kvc(
    kvc: Qwen4ExpSplitCache,
) -> tuple[list[torch.Tensor], tuple[list[str], tuple[Any, ...]]]:
  """Flattens `Qwen4ExpSplitCache` into leaf tensors."""
  flattened: list[torch.Tensor] = []
  flat_names: list[str] = []
  num_layers = len(kvc.layers)
  batch_size = 1
  k_ts_idx = 2
  v_ts_idx = 3
  for layer in kvc.layers:
    if isinstance(layer, Qwen4ExpSplitCacheLayer):
      batch_size = layer.get_batch_size()
      k_ts_idx = layer.get_k_ts_idx()
      v_ts_idx = layer.get_v_ts_idx()
      break
  layer_types: list[str] = []
  has_idx_flags: list[bool] = []
  for i, raw_layer in enumerate(kvc.layers):
    layer: Any = raw_layer
    ltype = getattr(layer, "layer_type", "full_attention")
    layer_types.append(ltype)
    if ltype == "conv":
      flattened.append(layer.conv_states)
      flat_names.append(f"c_{i}")
      has_idx_flags.append(False)
    elif ltype == "linear_attention":
      flattened.append(layer.conv_states)
      flat_names.append(f"c_{i}")
      flattened.append(layer.recurrent_states)
      flat_names.append(f"r_{i}")
      has_idx_flags.append(False)
    else:
      flattened.append(layer.keys[0])
      flat_names.append(f"k_{i}")
      flattened.append(layer.values[0])
      flat_names.append(f"v_{i}")
      if layer.keys[1] is not None and layer.values[1] is not None:
        flattened.append(layer.keys[1])
        flat_names.append(f"k_{i}_slice")
        flattened.append(layer.values[1])
        flat_names.append(f"v_{i}_slice")
      idx_k = getattr(layer, "indexer_keys", None)
      if idx_k is not None:
        flattened.append(idx_k)
        flat_names.append(f"idx_k_{i}")
        idx_slice = getattr(layer, "indexer_slice", None)
        if idx_slice is not None:
          flattened.append(idx_slice)
          flat_names.append(f"idx_k_{i}_slice")
        has_idx_flags.append(True)
      else:
        has_idx_flags.append(False)
  meta = (
      batch_size,
      num_layers,
      k_ts_idx,
      v_ts_idx,
      layer_types,
      has_idx_flags,
  )
  return flattened, (flat_names, meta)


def _unflatten_qwen4_split_kvc(
    values: Iterable[Any],
    context: Any,
) -> Qwen4ExpSplitCache:
  """Unflattens `Qwen4ExpSplitCache` from PyTree leaf tensors."""
  flat_names, meta = context
  batch_size, num_layers, k_ts_idx, v_ts_idx, layer_types, has_idx_flags = meta
  name_to_val = dict(zip(flat_names, list(values), strict=True))
  layers = []
  for i in range(num_layers):
    ltype = layer_types[i]
    if ltype == "conv":
      layers.append(
          Qwen4ExpConvCacheLayer(
              conv_states=name_to_val[f"c_{i}"],
              batch_size=batch_size,
              layer_type=ltype,
          )
      )
    elif ltype == "linear_attention":
      layers.append(
          Qwen4ExpConvCacheLayer(
              conv_states=name_to_val[f"c_{i}"],
              recurrent_states=name_to_val[f"r_{i}"],
              batch_size=batch_size,
              layer_type=ltype,
          )
      )
    else:
      k_cache = name_to_val[f"k_{i}"]
      v_cache = name_to_val[f"v_{i}"]
      k_slice = name_to_val.get(f"k_{i}_slice")
      v_slice = name_to_val.get(f"v_{i}_slice")
      idx_k = name_to_val.get(f"idx_k_{i}") if has_idx_flags[i] else None
      layer = Qwen4ExpSplitCacheLayer(
          key_cache=(k_cache, k_slice),
          value_cache=(v_cache, v_slice),
          batch_size=batch_size,
          k_ts_idx=k_ts_idx,
          v_ts_idx=v_ts_idx,
          layer_type=ltype,
          indexer_keys=idx_k,
      )
      layer.indexer_slice = name_to_val.get(f"idx_k_{i}_slice")
      layers.append(layer)
  return Qwen4ExpSplitCache(layers)


def _flatten_qwen4_split_kvc_with_keys(kvc: Qwen4ExpSplitCache) -> Any:
  flattened, (flat_names, _) = _flatten_qwen4_split_kvc(kvc)
  return [
      (pytree.MappingKey(k), v)
      for k, v in zip(flat_names, flattened, strict=True)
  ], flat_names


pytree.register_pytree_node(
    Qwen4ExpSplitCache,
    _flatten_qwen4_split_kvc,
    _unflatten_qwen4_split_kvc,
    flatten_with_keys_fn=_flatten_qwen4_split_kvc_with_keys,
    serialized_type_name="",
)
