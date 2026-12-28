# Copyright 2025 The LiteRT Torch Authors.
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
"""Optimized Cache class for HuggingFace integration.

Shape annotations used here:
  B: batch size
  K: num_key_value_heads
  G: number of KV groups
  N: number of attention heads. N // K = G
  T: target / input length
  S: sequence / context length
  H: head dimension
"""

from collections.abc import Mapping, Sequence
import copy
from typing import Any, List, Tuple

import jaxtyping as jt
from litert_torch.backend.torch_tfl import _ops as _  # Registers torch.ops.tfl.*
import litert_torch.generative.custom_ops.dynamic_update_slice as tfl_dus
from litert_torch.generative.export_hf.core import exportable_module_config
import litert_torch.generative.export_hf.core.cache_base as cache_base_lib
from litert_torch.generative.export_hf.experimental.composites import cache_update as gpu_cache_update
import torch
import torch.utils._pytree as pytree
from transformers import cache_utils

ExportableModuleConfig = exportable_module_config.ExportableModuleConfig


# Shape annotations for the cache entries.
KeyCache = (
    jt.Shaped[torch.Tensor, "1 BK S H"] | jt.Shaped[torch.Tensor, "1 BK H S"]
)
KeySlice = (
    jt.Shaped[torch.Tensor, "1 BK T H"] | jt.Shaped[torch.Tensor, "1 BK H T"]
)
ValueCache = (
    jt.Shaped[torch.Tensor, "1 BK H S"] | jt.Shaped[torch.Tensor, "1 BK S H"]
)
ValueSlice = (
    jt.Shaped[torch.Tensor, "1 BK H T"] | jt.Shaped[torch.Tensor, "1 BK T H"]
)


def _get_slice_indices(
    positions: jt.Int32[torch.Tensor, "1"], cache_dim: int, ts_idx: int
) -> jt.Int32[torch.Tensor, "cache_dim"]:
  """Returns the slice indices.

  Args:
    positions: The positions tensor.
    cache_dim: Rank of the cache tensor..
    ts_idx: The index of the sequence dimension in cache.

  Returns:
    The indices tensor for tfl.dynamic_update_slice.
  """

  assert ts_idx < cache_dim, "ts_idx must be less than cache_dim."
  assert ts_idx >= 0, "ts_idx must be greater than or equal to 0."

  zeros = torch.zeros((1,), dtype=positions.dtype, device=positions.device)
  indices = []
  for i in range(cache_dim):
    if i == ts_idx:
      indices.append(
          positions.reshape(
              1,
          )
      )
    else:
      indices.append(zeros)
  slice_indices = torch.cat(indices, dim=0)
  return slice_indices


def _check_float_cache_write(kwargs: Mapping[str, Any]) -> None:
  """Rejects an unquantized write into a statically quantized KV cache.

  Only `odml.cache_update` quantizes the new K/V with the layer's scales. The
  plain `dynamic_update_slice` and ring buffer blend paths store the float
  values as they are, which would silently corrupt an integer cache.

  Args:
    kwargs: The cache update kwargs of the layer.

  Raises:
    ValueError: If the layer has static KV scales.
  """
  has_static_scales = (
      kwargs.get("kv_scale_k") is not None
      or kwargs.get("kv_scale_v") is not None
  )
  if has_static_scales:
    raise ValueError(
        "A statically quantized KV cache layer must be written by"
        " `odml.cache_update` (`apply_gpu_composites=True` with a runtime"
        " `param_tensor`); this update path would store unquantized K/V in the"
        " integer cache."
    )


def _update_kv_impl(
    key_state: KeyCache,
    value_state: ValueCache,
    k_slice: KeySlice,
    v_slice: ValueSlice,
    cache_position: jt.Int32[torch.Tensor, "T"],
    k_ts_idx: int,
    v_ts_idx: int,
    **kwargs,
):
  """Updates the cache buffer using tfl.dynamic_update_slice."""
  cache_dim = 4

  apply_gpu_composites = kwargs.get("apply_gpu_composites", False)
  if apply_gpu_composites:
    param_tensor = kwargs.get("param_tensor", None)
    if param_tensor is not None:
      positions = cache_position[0]
      k_slice_indices = _get_slice_indices(
          positions.clone(), cache_dim, k_ts_idx
      )
      v_slice_indices = _get_slice_indices(
          positions.clone(), cache_dim, v_ts_idx
      )
      # Extract values to pass into cache_update_composite
      _, bk_size, v_dim2, v_dim3 = value_state.shape
      head_size = v_dim2 if v_ts_idx == 3 else v_dim3
      cache_size = v_dim3 if v_ts_idx == 3 else v_dim2
      k, v = gpu_cache_update.cache_update(
          k_slice,
          v_slice.transpose(-2, -1),
          param_tensor,
          key_state,
          value_state,
          indices_k=k_slice_indices,
          indices_v=v_slice_indices,
          kv_heads=bk_size,
          kv_batch_size=1,
          cache_len=cache_size,
          head_size=head_size,
          is_ring_buffer=False,
          k_ts_idx=k_ts_idx,
          v_ts_idx=v_ts_idx,
          scale_k=kwargs.get("kv_scale_k", None),
          scale_v=kwargs.get("kv_scale_v", None),
          k_bits=int(kwargs.get("kv_k_bits", 8)),
          v_bits=int(kwargs.get("kv_v_bits", 8)),
      )
      return k, v

  _check_float_cache_write(kwargs)
  positions = cache_position[0]  # The position of the first input token.
  k_slice_indices = _get_slice_indices(positions.clone(), cache_dim, k_ts_idx)
  v_slice_indices = _get_slice_indices(positions.clone(), cache_dim, v_ts_idx)
  k = tfl_dus.dynamic_update_slice(
      key_state, k_slice, [x for x in k_slice_indices]
  )
  v = tfl_dus.dynamic_update_slice(
      value_state, v_slice, [x for x in v_slice_indices]
  )
  return k, v


int32_one_hot = gpu_cache_update.int32_one_hot
update_kv_cache_with_sliding = gpu_cache_update.update_kv_cache_with_sliding


def _update_kv_sliding_impl(
    key_state: KeyCache,
    value_state: ValueCache,
    k_slice: KeySlice,
    v_slice: ValueSlice,
    cache_position: jt.Int32[torch.Tensor, "T"],
    valid_mask: jt.Bool[torch.Tensor, "T"],
    k_ts_idx: int,
    v_ts_idx: int,
    **kwargs,
):
  """Updates the cache buffer using tfl.dynamic_update_slice."""
  _check_float_cache_write(kwargs)
  new_k = update_kv_cache_with_sliding(
      key_state, k_slice, cache_position, valid_mask, k_ts_idx
  )
  new_v = update_kv_cache_with_sliding(
      value_state, v_slice, cache_position, valid_mask, v_ts_idx
  )
  # (Updated cache, (cache_past, cache_slice))
  # Former stores in the cache layer (to be gathered after transformer stack),
  # latter are used for the current transformer stack dot product attention.
  return (new_k, (key_state, k_slice)), (new_v, (value_state, v_slice))


_KV_QUANT_KWARG_KEYS = frozenset({
    "kv_cache_quant_config",
    "kv_cache_dtype",
    "kv_scale_k",
    "kv_scale_v",
    "kv_k_bits",
    "kv_v_bits",
})


def _lookup_per_layer(
    value: Any, layer_index: int | None, default: Any = None
) -> Any:
  """Resolves a scalar, `Mapping[int, T]`, or `Sequence[T]` for `layer_index`."""
  if value is None:
    return default
  if isinstance(value, Mapping):
    if layer_index is None:
      return default
    return value.get(layer_index, default)
  if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
    if layer_index is None or layer_index >= len(value):
      return default
    return value[layer_index]
  return value


def _resolve_layer_kv_quant(
    layer_index: int | None,
    kwargs: Mapping[str, Any],
    default_cache_dtype: torch.dtype,
) -> tuple[
    float | None, float | None, int, int, torch.dtype, dict[str, Any]
]:
  """Resolves per-layer KV scales, bit widths, and cache dtype.

  Supports either:
    - `kv_cache_quant_config`: a `Mapping[int, entry]` or `Sequence[entry]`
      where each non-`None` entry is `(scale_k, scale_v)`,
      `(scale_k, scale_v, k_bits, v_bits)`, or
      `(scale_k, scale_v, k_bits, v_bits, cache_dtype)`.
    - Per-layer `Mapping`/`Sequence` (or scalar) values for `kv_scale_k`,
      `kv_scale_v`, `kv_k_bits`, `kv_v_bits`, and `kv_cache_dtype`.

  When a layer has static KV scales and no explicit `kv_cache_dtype` override,
  its cache storage dtype defaults to `torch.int8` (for both 8-bit and 4-bit
  quantized caches); unquantized layers keep `default_cache_dtype`.
  """
  layer_kwargs = dict(kwargs)
  quant_cfg = layer_kwargs.pop("kv_cache_quant_config", None)
  explicit_dtype_arg = layer_kwargs.pop("kv_cache_dtype", None)
  raw_scale_k = layer_kwargs.pop("kv_scale_k", None)
  raw_scale_v = layer_kwargs.pop("kv_scale_v", None)
  raw_k_bits = layer_kwargs.pop("kv_k_bits", None)
  raw_v_bits = layer_kwargs.pop("kv_v_bits", None)

  scale_k: float | None = None
  scale_v: float | None = None
  k_bits = 8
  v_bits = 8
  entry_dtype: torch.dtype | None = None

  entry = _lookup_per_layer(quant_cfg, layer_index, default=None)
  if entry is not None:
    if len(entry) == 2:
      scale_k, scale_v = float(entry[0]), float(entry[1])
    elif len(entry) == 4:
      scale_k, scale_v = float(entry[0]), float(entry[1])
      k_bits, v_bits = int(entry[2]), int(entry[3])
    elif len(entry) == 5:
      scale_k, scale_v = float(entry[0]), float(entry[1])
      k_bits, v_bits = int(entry[2]), int(entry[3])
      entry_dtype = entry[4]
    else:
      raise ValueError(
          "kv_cache_quant_config entries must be 2-, 4-, or 5-tuples"
          f" (scale_k, scale_v[, k_bits, v_bits[, dtype]]), got {entry!r}."
      )
  else:
    sk = _lookup_per_layer(raw_scale_k, layer_index, default=None)
    sv = _lookup_per_layer(raw_scale_v, layer_index, default=None)
    if sk is not None:
      scale_k = float(sk)
    if sv is not None:
      scale_v = float(sv)
    kb = _lookup_per_layer(raw_k_bits, layer_index, default=8)
    vb = _lookup_per_layer(raw_v_bits, layer_index, default=8)
    k_bits = int(kb) if kb is not None else 8
    v_bits = int(vb) if vb is not None else 8

  layer_dtype = _lookup_per_layer(
      explicit_dtype_arg, layer_index, default=entry_dtype
  )
  if layer_dtype is None:
    layer_dtype = (
        torch.int8
        if (scale_k is not None and scale_v is not None)
        else default_cache_dtype
    )

  if scale_k is not None and scale_v is not None:
    layer_kwargs["kv_scale_k"] = scale_k
    layer_kwargs["kv_scale_v"] = scale_v
    layer_kwargs["kv_k_bits"] = k_bits
    layer_kwargs["kv_v_bits"] = v_bits
  return scale_k, scale_v, k_bits, v_bits, layer_dtype, layer_kwargs


class LiteRTLMCacheLayer(cache_base_lib.LiteRTLMCacheLayerMixin):
  """Optimized Cache layer class for HuggingFace integration."""

  is_compileable = True
  is_sliding = False

  def __init__(
      self,
      key_cache: KeyCache,
      value_cache: ValueCache,
      layer_type: str,
      batch_size: int = 1,
      k_ts_idx: int = 2,
      v_ts_idx: int = 3,
      **kwargs,
  ):
    super().__init__()
    self.keys = key_cache
    self.values = value_cache
    self.k_ts_idx = k_ts_idx  # The index of the sequence dimension in K cache.
    self.v_ts_idx = v_ts_idx  # The index of the sequence dimension in V cache.
    assert k_ts_idx in [2, 3]
    assert v_ts_idx in [2, 3]
    self.is_initialized = True
    self.layer_type = layer_type
    assert self.layer_type in ["full_attention", "sliding_attention"]

    self.k_cache_shape = self.keys.shape
    self.v_cache_shape = self.values.shape
    self.max_cache_len = self.v_cache_shape[self.v_ts_idx]
    self.batch_size = batch_size
    v_head_dim_idx = 3 if self.v_ts_idx == 2 else 2
    self.head_dim = self.v_cache_shape[v_head_dim_idx]

    self.additional_states = kwargs.get("additional_states", None)
    self.kv_scale_k = kwargs.get("kv_scale_k", None)
    self.kv_scale_v = kwargs.get("kv_scale_v", None)
    self.kv_k_bits = int(kwargs.get("kv_k_bits", 8))
    self.kv_v_bits = int(kwargs.get("kv_v_bits", 8))

    self.cumulative_length = 0

    self.layer_type = layer_type
    if layer_type == "sliding_attention":
      self.is_sliding = True

  def get_batch_size(self) -> int:
    return self.batch_size

  def get_k_ts_idx(self) -> int:
    return self.k_ts_idx

  def get_v_ts_idx(self) -> int:
    return self.v_ts_idx

  def lazy_initialization(self, key_states: torch.Tensor):  # pyrefly: ignore[bad-override]
    # Since we don't support real lazy initialization, this function could only
    # be called by Cache.early_initialization, where uses a standard cache
    # layout [batch_size, num_heads, ?, head_dim].
    # TODO(weiyiw): Implement this function.
    raise NotImplementedError(
        "Lazy initialization is not supported in LiteRTLMCacheLayer."
    )

  def update(
      self,
      key_states: torch.Tensor,
      value_states: torch.Tensor,
      *args,
      **kwargs,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    cache_kwargs = self.get_cache_runtime_args()
    seq_len = key_states.shape[2]
    self.cumulative_length += seq_len
    if self.keys.is_floating_point():  # pyrefly: ignore[missing-attribute]
      key_states = key_states.to(self.keys.dtype)  # pyrefly: ignore[missing-attribute]

    if self.values.is_floating_point():  # pyrefly: ignore[missing-attribute]
      value_states = value_states.to(self.values.dtype)  # pyrefly: ignore[missing-attribute]

    if not cache_kwargs.get("kv_slice_preprocessed", False):
      if self.k_ts_idx == 3:
        key_target_shape = (1, -1, self.head_dim, seq_len)
        key_states = key_states.permute(0, 1, 3, 2).reshape(*key_target_shape)
      elif self.k_ts_idx == 2:
        key_target_shape = (1, -1, seq_len, self.head_dim)
        key_states = key_states.reshape(*key_target_shape)
      else:
        raise ValueError(f"Unsupported k_ts_idx: {self.k_ts_idx}")
      if self.v_ts_idx == 3:
        value_target_shape = (1, -1, self.head_dim, seq_len)
        value_states = value_states.permute(0, 1, 3, 2).reshape(
            *value_target_shape
        )
      elif self.v_ts_idx == 2:
        value_target_shape = (1, -1, seq_len, self.head_dim)
        value_states = value_states.reshape(*value_target_shape)
      else:
        raise ValueError(f"Unsupported v_ts_idx: {self.v_ts_idx}")

    cache_position: jt.Int32[torch.Tensor, "T"] = cache_kwargs.get(
        "cache_position"
    )
    assert (
        cache_position is not None
    ), "For export, cache position should always be set."
    if cache_position.dim() == 0:
      cache_position = cache_position.unsqueeze(0)
    merged_kwargs = {**kwargs, **cache_kwargs}
    merged_kwargs.pop("cache_position", None)
    if self.kv_scale_k is not None and self.kv_scale_v is not None:
      merged_kwargs.setdefault("kv_scale_k", self.kv_scale_k)
      merged_kwargs.setdefault("kv_scale_v", self.kv_scale_v)
      merged_kwargs.setdefault("kv_k_bits", self.kv_k_bits)
      merged_kwargs.setdefault("kv_v_bits", self.kv_v_bits)
    apply_gpu_composites = merged_kwargs.get("apply_gpu_composites", False)
    enable_ring_buffer = merged_kwargs.get("enable_ring_buffer", False)
    if apply_gpu_composites and enable_ring_buffer and self.is_sliding:
      # In the case where we use actual ring buffer for local layers and
      # gpu composite op, we pass key and value as tuples so attention
      # can handle the cache update before or after BMM as needed.
      param_tensor = merged_kwargs.get("param_tensor", None)
      return (
          (self.keys, key_states, self, cache_position, param_tensor),
          (self.values, value_states, self),
      )
    valid_mask = merged_kwargs.pop("valid_mask", None)
    if valid_mask is None or not self.is_sliding:
      # Sliding window with full context or Full attention.
      self.keys, self.values = _update_kv_impl(
          self.keys,
          self.values,
          key_states,
          value_states,
          cache_position,
          self.k_ts_idx,
          self.v_ts_idx,
          **merged_kwargs,
      )
      return self.keys, self.values
    else:
      assert valid_mask is not None, (
          "valid_mask should not be None for sliding window ring buffer."
      )
      valid_mask = valid_mask.squeeze(0)
      kk, vv = _update_kv_sliding_impl(
          self.keys,
          self.values,
          key_states,
          value_states,
          cache_position,
          valid_mask,
          self.k_ts_idx,
          self.v_ts_idx,
          **merged_kwargs,
      )
      self.keys = kk[0]
      self.values = vv[0]
    return kk[1], vv[1]

  def get_mask_sizes(self, cache_position: torch.Tensor):
    """Return a tuple (kv_length, kv_offset) corresponding to the length and offset that will be returned for."""
    kv_offset = 0
    kv_length = self.max_cache_len
    return kv_length, kv_offset

  def get_seq_length(self) -> int:
    return (self.keys[0, 0].any(dim=-1)).sum() if self.is_initialized else 0  # pyrefly: ignore[unsupported-operation]

  def get_max_cache_shape(self) -> int:
    return self.max_cache_len

  def get_max_length(self) -> int:
    return self.max_cache_len

  @classmethod
  def _infer_cache_shape_from_config(
      cls,
      model_config,
      layer_index,
      export_config: ExportableModuleConfig,
  ):
    """Infers the KV cache shape from the model config."""
    cache_length = export_config.cache_length
    batch_size = export_config.batch_size
    k_ts_idx = export_config.k_ts_idx
    v_ts_idx = export_config.v_ts_idx
    num_kv_heads = model_config.num_key_value_heads
    layer_type = "full_attention"
    if getattr(model_config, "layer_types", None) is not None:
      layer_type = model_config.layer_types[layer_index]
    elif getattr(model_config, "sliding_window", None):
      from litert_torch.generative.export_hf.model_ext import extension as model_ext_extension  # pylint: disable=g-import-not-at-top

      ext = model_ext_extension.resolve_model_extension(
          model_config, export_config
      )
      if ext is not None and ext.sliding_window_layers == "all":
        layer_type = "sliding_attention"
    if layer_type == "sliding_attention":
      cache_length = (
          export_config.sliding_window_ring_buffer_size or cache_length
      )
    if hasattr(model_config, "num_global_key_value_heads"):
      if layer_type == "full_attention":
        num_kv_heads = model_config.num_global_key_value_heads or num_kv_heads

    # --- HETEROGENEOUS BACKEND PATCH ---
    head_dim = None
    per_layer_config = getattr(model_config, "per_layer_config", None)
    if (
        per_layer_config is not None
        and layer_index is not None
        and layer_index < len(per_layer_config)
    ):
      layer_cfg = per_layer_config[layer_index]
      if isinstance(layer_cfg, dict):
        head_dim = layer_cfg.get("head_dim")
        per_layer_num_kv_heads = layer_cfg.get("num_key_value_heads")
      else:
        head_dim = getattr(layer_cfg, "head_dim", None)
        per_layer_num_kv_heads = getattr(layer_cfg, "num_key_value_heads", None)
      if per_layer_num_kv_heads is not None:
        num_kv_heads = per_layer_num_kv_heads

    if head_dim is None:
      # Try accessing globally, catching custom AmbiguousGlobalPerLayerAttributeError
      try:
        head_dim = getattr(model_config, "head_dim", None)
      except (AttributeError, RuntimeError):
        # Opt-in to global access for per-layer config attributes to avoid blocking heterogeneous pipelines
        if hasattr(model_config, "allow_global_per_layer_attribute_access"):
          setattr(model_config, "allow_global_per_layer_attribute_access", True)
        try:
          head_dim = getattr(model_config, "head_dim", None)
        except (AttributeError, RuntimeError):
          head_dim = None

    embed_size_per_head = (
        head_dim or model_config.hidden_size // model_config.num_attention_heads
    )
    # -----------------------------------

    if hasattr(model_config, "global_head_dim"):
      if layer_type == "full_attention":
        embed_size_per_head = (
            model_config.global_head_dim or embed_size_per_head
        )

    if k_ts_idx == 2:
      k_cache_shape = (
          1,
          batch_size * num_kv_heads,
          cache_length,
          embed_size_per_head,
      )
    elif k_ts_idx == 3:
      k_cache_shape = (
          1,
          batch_size * num_kv_heads,
          embed_size_per_head,
          cache_length,
      )
    else:
      raise ValueError(f"Unsupported k_ts_idx: {k_ts_idx}")
    if v_ts_idx == 2:
      v_cache_shape = (
          1,
          batch_size * num_kv_heads,
          cache_length,
          embed_size_per_head,
      )
    elif v_ts_idx == 3:
      v_cache_shape = (
          1,
          batch_size * num_kv_heads,
          embed_size_per_head,
          cache_length,
      )
    else:
      raise ValueError(f"Unsupported v_ts_idx: {v_ts_idx}")
    return k_cache_shape, v_cache_shape, layer_type

  @classmethod
  def create_from_config(
      cls,
      model_config,
      layer_index,
      export_config: ExportableModuleConfig,
      **kwargs,
  ) -> "LiteRTLMCacheLayer":
    """Creates a KV cache from the model config."""
    k_cache_shape, v_cache_shape, layer_type = (
        cls._infer_cache_shape_from_config(
            model_config, layer_index, export_config
        )
    )
    default_cache_dtype = export_config.get_cache_dtype()
    _, _, _, _, cache_dtype, layer_kwargs = _resolve_layer_kv_quant(
        layer_index, kwargs, default_cache_dtype
    )
    keys = torch.zeros(k_cache_shape, dtype=cache_dtype)
    values = torch.zeros(v_cache_shape, dtype=cache_dtype)
    return cls(
        keys,
        values,
        k_ts_idx=export_config.k_ts_idx,  # pyrefly: ignore[bad-argument-type]
        v_ts_idx=export_config.v_ts_idx,  # pyrefly: ignore[bad-argument-type]
        layer_type=layer_type,
        **layer_kwargs,
    )

  def to(self, *args, **kwargs) -> "LiteRTLMCacheLayer":
    """Moves the key/value tensors, e.g. to the model's device.

    Preserves integer storage dtype on quantized caches (`kv_scale_k` /
    `kv_scale_v` set or non-floating tensors) so calling `.to(torch.float16)` or
    `.to(device, dtype)` never casts quantized INT8/INT4 caches to float.
    """
    assert self.keys is not None and self.values is not None
    is_quantized = (
        self.kv_scale_k is not None and self.kv_scale_v is not None
    ) or (
        not self.keys.is_floating_point()
        or not self.values.is_floating_point()
    )
    if is_quantized:
      device = kwargs.get("device", None)
      if device is None and args:
        if isinstance(args[0], (torch.device, str)):
          device = args[0]
        elif isinstance(args[0], torch.Tensor):
          device = args[0].device
      if device is not None:
        self.keys = self.keys.to(device=device)
        self.values = self.values.to(device=device)
      return self
    self.keys = self.keys.to(*args, **kwargs)
    self.values = self.values.to(*args, **kwargs)
    return self


def _mamba2_state_shapes(
    model_config, batch_size: int
) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
  """Returns the (conv, recurrent) state shapes of a Mamba2 mixer layer.

  transformers types Mamba2 mixer layers as "linear_attention", like the Qwen3.5
  gated delta net, but sizes them from the Mamba2 config fields.
  GraniteMoeHybrid and FalconH1 spell them `mamba_n_heads` / `mamba_d_head` /
  `mamba_d_state` / `mamba_n_groups` / `mamba_d_conv`, NemotronH
  `mamba_num_heads` / `mamba_head_dim` / `ssm_state_size` / `n_groups` /
  `conv_kernel`, Zamba2 `n_mamba_heads` / `mamba_headdim` / `mamba_d_state` /
  `mamba_ngroups` / `mamba_d_conv`.

  Args:
    model_config: The (text) model config.
    batch_size: The batch size of the cache.

  Returns:
    The channels-last conv state shape `(B, conv_kernel - 1, conv_dim)` and the
    recurrent state shape `(B, num_heads, head_dim, state_size)`, or None if
    the config has no Mamba2 fields.
  """
  if getattr(model_config, "linear_key_head_dim", None) is not None:
    return None
  if hasattr(model_config, "mamba_n_heads"):
    num_heads = model_config.mamba_n_heads
    head_dim = model_config.mamba_d_head
    state_size = model_config.mamba_d_state
    n_groups = model_config.mamba_n_groups
    conv_kernel = model_config.mamba_d_conv
  elif hasattr(model_config, "mamba_num_heads"):
    num_heads = model_config.mamba_num_heads
    head_dim = model_config.mamba_head_dim
    state_size = model_config.ssm_state_size
    n_groups = model_config.n_groups
    conv_kernel = model_config.conv_kernel
  elif hasattr(model_config, "n_mamba_heads"):
    num_heads = model_config.n_mamba_heads
    head_dim = model_config.mamba_headdim
    state_size = model_config.mamba_d_state
    n_groups = model_config.mamba_ngroups
    conv_kernel = model_config.mamba_d_conv
  else:
    return None
  conv_dim = num_heads * head_dim + 2 * n_groups * state_size
  return (
      (batch_size, conv_kernel - 1, conv_dim),
      (batch_size, num_heads, head_dim, state_size),
  )


class LiteRTLMConvCacheLayer(
    cache_base_lib.LiteRTLMCacheLayerMixin,
    cache_utils.LinearAttentionCacheLayerMixin,
):
  """Optimized Conv Cache layer class for HuggingFace integration.

  `conv_states` is always channels-last, [batch, L - 1, channels], where `L` is
  the conv kernel size.
  """

  is_compileable = True
  is_sliding = False

  def __init__(
      self,
      conv_states: torch.Tensor,
      recurrent_states: torch.Tensor | None = None,
      layer_type: str | None = None,
      batch_size: int = 1,
      **kwargs,
  ):
    cache_utils.LinearAttentionCacheLayerMixin.__init__(self)
    if conv_states.dim() != 3:
      raise ValueError(
          "conv_states must be channels-last [batch, L - 1, channels], got"
          f" {tuple(conv_states.shape)}"
      )
    self.conv_states: Any = conv_states
    self.recurrent_states: Any = recurrent_states
    self.is_conv_states_initialized: Any = True
    self.is_recurrent_states_initialized: Any = recurrent_states is not None
    self.batch_size = batch_size
    self.is_initialized = True
    self.conv_kernel_size: int = conv_states.shape[1]
    self.keys = torch.zeros((1, 1, 1, 1))
    self.values = torch.zeros((1, 1, 1, 1))
    self.layer_type = layer_type
    assert self.layer_type in ("conv", "linear_attention")

  def get_batch_size(self) -> int:
    return self.batch_size

  def get_k_ts_idx(self) -> int:
    # Not used.
    return 2

  def get_v_ts_idx(self) -> int:
    # Not used.
    return 3

  def lazy_initialization(self, *args, **kwargs):
    raise NotImplementedError("Lazy initialization is not supported.")

  def update(self, key_states, value_states, *args, **kwargs):
    raise ValueError("Cannot call update on ConvCacheLayer.")

  def update_conv_state(
      self,
      conv_states: torch.Tensor,
      state_idx: int = 0,
      **kwargs) -> torch.Tensor:
    """Appends channels-last inputs [batch, seq_len, channels] to the state."""
    if (
        conv_states.dim() != 3
        or conv_states.shape[-1] != self.conv_states.shape[-1]
    ):
      raise ValueError(
          "conv_states must be channels-last [batch, seq_len,"
          f" {self.conv_states.shape[-1]}], got {tuple(conv_states.shape)}"
      )
    seq_len = conv_states.shape[1]
    cache_kwargs = self.get_cache_runtime_args()
    cache_position = cache_kwargs.get("cache_position", None)
    valid_mask = kwargs.get("valid_mask", None)

    if valid_mask is None and cache_position is not None:
      if seq_len > 1:
        valid_mask = torch.ones_like(cache_position, dtype=torch.bool)
        valid_mask[1:] = cache_position[1:] > cache_position[:-1]

    if valid_mask is not None:
      mask = (
          valid_mask.view(1, -1, 1)
          if valid_mask.dim() == 1
          else valid_mask.unsqueeze(-1)
      )
      conv_states = conv_states * mask

    padded_input = torch.cat([self.conv_states, conv_states], dim=1)
    if seq_len > 1 and valid_mask is not None:
      l_state = self.conv_kernel_size
      mask_1d = valid_mask if valid_mask.dim() == 1 else valid_mask[0]
      num_real = mask_1d.to(torch.float32).sum().to(torch.int32)
      indices = num_real + torch.arange(
          l_state, device=padded_input.device, dtype=torch.int32
      )
      next_state = torch.ops.tfl.gather(padded_input, indices, 1)
    else:
      next_state = padded_input[:, -self.conv_kernel_size :, :]

    self.conv_states.copy_(next_state)
    return self.conv_states

  def update_recurrent_state(
      self, recurrent_states: torch.Tensor, state_idx: int = 0, **kwargs
  ) -> torch.Tensor:
    if self.recurrent_states is None:
      raise ValueError(
          "recurrent_states is not initialized in LiteRTLMConvCacheLayer."
      )
    self.recurrent_states.copy_(recurrent_states)
    return self.recurrent_states

  def get_mask_sizes(self, cache_position: torch.Tensor):
    return self.conv_kernel_size, 0

  def get_seq_length(self) -> int:
    return 0

  def get_max_cache_shape(self) -> int:
    return self.conv_kernel_size

  def get_max_length(self) -> int:
    return self.conv_kernel_size

  @classmethod
  def create_from_config(
      cls,
      model_config,
      layer_index,
      export_config: ExportableModuleConfig,
      **kwargs,
  ) -> "LiteRTLMConvCacheLayer":
    assert hasattr(model_config, "layer_types"), (
        "model_config must have layer_types attribute for ConvCacheLayer."
    )
    layer_type = model_config.layer_types[layer_index]
    kwargs.pop("layer_type", None)
    assert layer_type in (
        "conv",
        "linear_attention",
    ), f"Unsupported layer type: {layer_type}"
    batch_size = kwargs.pop("batch_size", export_config.batch_size)
    # Conv state follows the KV cache dtype (float16 with
    # `experimental_use_fp16`, else the model dtype).
    cache_dtype = export_config.get_cache_dtype()
    if layer_type == "conv":
      c_state_shape = (
          batch_size,
          model_config.conv_L_cache - 1,
          model_config.hidden_size,
      )
      c_state = torch.zeros(c_state_shape, dtype=cache_dtype)
      return cls(
          c_state,
          batch_size=batch_size,
          layer_type=layer_type,
          **kwargs,
      )
    else:
      mamba2_shapes = _mamba2_state_shapes(model_config, batch_size)
      if mamba2_shapes is not None:
        c_state_shape, r_state_shape = mamba2_shapes
      else:
        key_dim = (
            model_config.linear_key_head_dim
            * model_config.linear_num_key_heads
        )
        value_dim = (
            model_config.linear_value_head_dim
            * model_config.linear_num_value_heads
        )
        conv_dim = key_dim * 2 + value_dim
        conv_cache_len = model_config.linear_conv_kernel_dim - 1
        c_state_shape = (batch_size, conv_cache_len, conv_dim)
        r_state_shape = (
            batch_size,
            model_config.linear_num_value_heads,
            model_config.linear_key_head_dim,
            model_config.linear_value_head_dim,
        )
      c_state = torch.zeros(c_state_shape, dtype=cache_dtype)
      # The recurrent state is always float32: the gated delta update and the
      # Mamba2 selective scan accumulate across the whole sequence and are
      # computed in float32.
      r_state = torch.zeros(r_state_shape, dtype=torch.float32)
      return cls(
          conv_states=c_state,
          recurrent_states=r_state,
          batch_size=batch_size,
          layer_type=layer_type,
          **kwargs,
      )

  def to(self, *args, **kwargs) -> "LiteRTLMConvCacheLayer":
    if hasattr(self, "c_state") and isinstance(self.c_state, torch.Tensor):
      self.c_state = self.c_state.to(*args, **kwargs)
    if hasattr(self, "conv_states") and isinstance(
        self.conv_states, torch.Tensor
    ):
      self.conv_states = self.conv_states.to(*args, **kwargs)
    if hasattr(self, "recurrent_states") and isinstance(
        self.recurrent_states, torch.Tensor
    ):
      device = kwargs.get("device", None)
      if not device and args and isinstance(args[0], (torch.device, str)):
        device = args[0]
      if device is not None:
        self.recurrent_states = self.recurrent_states.to(
            device=device, dtype=torch.float32
        )
      else:
        self.recurrent_states = self.recurrent_states.to(dtype=torch.float32)
    return self


# Layer types that keep no state across steps (NemotronH MLP and MoE blocks).
STATELESS_LAYER_TYPES = ("mlp", "moe")


class LiteRTLMStatelessCacheLayer(cache_base_lib.LiteRTLMCacheLayerMixin):
  """Cache layer for a layer type that keeps no state, e.g. NemotronH `mlp`.

  It keeps `LiteRTLMCache.layers` indexed by absolute layer index, which the
  attention and Mamba2 layers use to address their own cache entries, and it
  flattens to no tensors: no signature inputs or outputs, no state buffers.
  """

  is_compileable = True
  is_sliding = False

  def __init__(self, layer_type: str, batch_size: int = 1, **kwargs):
    super().__init__()
    assert layer_type in STATELESS_LAYER_TYPES
    self.layer_type = layer_type
    self.batch_size = batch_size
    self.is_initialized = True

  def get_batch_size(self) -> int:
    return self.batch_size

  def get_k_ts_idx(self) -> int:
    # Not used.
    return 2

  def get_v_ts_idx(self) -> int:
    # Not used.
    return 3

  def lazy_initialization(self, *args, **kwargs):
    raise NotImplementedError("Lazy initialization is not supported.")

  def update(self, key_states, value_states, *args, **kwargs):
    raise ValueError(
        f"Cannot call update on a stateless `{self.layer_type}` cache layer."
    )

  def get_mask_sizes(self, cache_position: torch.Tensor):
    return 0, 0

  def get_seq_length(self) -> int:
    return 0

  def get_max_cache_shape(self) -> int:
    return 0

  def get_max_length(self) -> int:
    return -1

  @classmethod
  def create_from_config(
      cls,
      model_config,
      layer_index,
      export_config: ExportableModuleConfig,
      **kwargs,
  ) -> "LiteRTLMStatelessCacheLayer":
    batch_size = kwargs.pop("batch_size", export_config.batch_size)
    return cls(
        layer_type=model_config.layer_types[layer_index],
        batch_size=batch_size,
    )

  def to(self, *args, **kwargs) -> "LiteRTLMStatelessCacheLayer":
    return self


class LiteRTLMHybridCacheLayer(LiteRTLMCacheLayer):
  """Cache layer of a "hybrid" layer: attention and a Mamba2 mixer.

  FalconH1 runs attention and a Mamba2 mixer side by side in every layer, and a
  Zamba2 "hybrid" layer runs a shared attention block before its Mamba2 mixer.
  Both address their states with the layer index, so the layer holds the KV
  cache of `LiteRTLMCacheLayer` and the conv and recurrent states of a Mamba2
  `LiteRTLMConvCacheLayer`, and flattens to `k_{i}`, `v_{i}`, `c_{i}` and
  `r_{i}`.
  """

  def __init__(
      self,
      key_cache: KeyCache,
      value_cache: ValueCache,
      conv_states: torch.Tensor,
      recurrent_states: torch.Tensor,
      batch_size: int = 1,
      k_ts_idx: int = 2,
      v_ts_idx: int = 3,
      **kwargs,
  ):
    # The attention part is a full attention KV cache.
    super().__init__(
        key_cache,
        value_cache,
        layer_type="full_attention",
        batch_size=batch_size,
        k_ts_idx=k_ts_idx,
        v_ts_idx=v_ts_idx,
        **kwargs,
    )
    self.layer_type = "hybrid"
    self.conv_states = conv_states
    self.recurrent_states = recurrent_states

  @classmethod
  def create_from_config(
      cls,
      model_config,
      layer_index,
      export_config: ExportableModuleConfig,
      **kwargs,
  ) -> "LiteRTLMHybridCacheLayer":
    k_cache_shape, v_cache_shape, _ = cls._infer_cache_shape_from_config(
        model_config, layer_index, export_config
    )
    batch_size = kwargs.pop("batch_size", export_config.batch_size)
    mamba2_shapes = _mamba2_state_shapes(model_config, batch_size)
    if mamba2_shapes is None:
      raise ValueError(
          "A hybrid layer needs the Mamba2 fields of the model config."
      )
    c_state_shape, r_state_shape = mamba2_shapes
    default_cache_dtype = export_config.get_cache_dtype()
    _, _, _, _, kv_cache_dtype, layer_kwargs = _resolve_layer_kv_quant(
        layer_index, kwargs, default_cache_dtype
    )
    return cls(
        torch.zeros(k_cache_shape, dtype=kv_cache_dtype),
        torch.zeros(v_cache_shape, dtype=kv_cache_dtype),
        torch.zeros(c_state_shape, dtype=default_cache_dtype),
        # Float32, as in a Mamba2 `LiteRTLMConvCacheLayer`.
        torch.zeros(r_state_shape, dtype=torch.float32),
        batch_size=batch_size,
        k_ts_idx=export_config.k_ts_idx,  # pyrefly: ignore[bad-argument-type]
        v_ts_idx=export_config.v_ts_idx,  # pyrefly: ignore[bad-argument-type]
        **layer_kwargs,
    )

  def to(self, *args, **kwargs) -> "LiteRTLMHybridCacheLayer":
    super().to(*args, **kwargs)
    self.conv_states = self.conv_states.to(*args, **kwargs)
    # The recurrent state moves to the device, if one is given (`device=None`
    # keeps its device), and stays float32.
    device = kwargs.get("device", None)
    if args and isinstance(args[0], (torch.device, str)):
      device = args[0]
    self.recurrent_states = self.recurrent_states.to(
        device=device, dtype=torch.float32
    )
    return self


LAYER_TYPE_TO_CLASS = {
    "full_attention": LiteRTLMCacheLayer,
    "sliding_attention": LiteRTLMCacheLayer,
    "conv": LiteRTLMConvCacheLayer,
    "linear_attention": LiteRTLMConvCacheLayer,
    "mlp": LiteRTLMStatelessCacheLayer,
    "moe": LiteRTLMStatelessCacheLayer,
    "hybrid": LiteRTLMHybridCacheLayer,
}


@cache_base_lib.register_cache_implementation
class LiteRTLMCache(cache_base_lib.LiteRTLMCacheMixin):
  """Optimized Cache class for HuggingFace integration."""

  @classmethod
  def create_from_config(
      cls,
      model_config,
      export_config: ExportableModuleConfig,
      **kwargs,
  ) -> "LiteRTLMCache":
    """Creates a KV cache from the model config."""
    num_layers = model_config.num_hidden_layers
    num_shared_layers = getattr(model_config, "num_kv_shared_layers", 0)
    layers = []
    for layer_index in range(num_layers - num_shared_layers):
      layer_type = "full_attention"
      if hasattr(model_config, "layer_types"):
        layer_type = model_config.layer_types[layer_index]
      layer_class = LAYER_TYPE_TO_CLASS.get(layer_type, LiteRTLMCacheLayer)
      layer_kwargs = (
          kwargs
          if issubclass(layer_class, LiteRTLMCacheLayer)
          else {
              k: v for k, v in kwargs.items() if k not in _KV_QUANT_KWARG_KEYS
          }
      )
      layers.append(
          layer_class.create_from_config(
              model_config,
              layer_index,
              export_config,
              **layer_kwargs,
          )
      )
    return cls(layers)

  def insert_dummy_cache_layers(self, model_config):
    num_layers = model_config.num_hidden_layers
    num_shared_layers = getattr(model_config, "num_kv_shared_layers", 0)
    num_unshared_layers = num_layers - num_shared_layers
    assert len(self.layers) == num_unshared_layers
    for i in range(num_shared_layers):
      self.layers.append(copy.copy(self.layers[i % num_unshared_layers]))
    return self

  def remove_dummy_cache_layers(self, model_config):
    num_layers = model_config.num_hidden_layers
    num_shared_layers = getattr(model_config, "num_kv_shared_layers", 0)
    num_unshared_layers = num_layers - num_shared_layers
    assert len(self.layers) == num_layers
    self.layers = self.layers[:num_unshared_layers]
    return self


def _flatten_kvc_t(
    kvc: LiteRTLMCache,
) -> Tuple[
    List[torch.Tensor],
    Tuple[
        List[str],
        Tuple[
            int,
            int,
            int,
            int,
            List[str],
            List[tuple[float, float, int, int] | None],
        ],
    ],
]:
  """Flattens the cache into a list of tensors."""
  flattened = []
  flat_names = []
  num_layers = len(kvc.layers)
  attention_layer = None
  for layer in kvc.layers:
    if isinstance(layer, LiteRTLMCacheLayer):
      attention_layer = layer
      break

  if attention_layer is not None:
    batch_size = attention_layer.get_batch_size()
    k_ts_idx = attention_layer.get_k_ts_idx()
    v_ts_idx = attention_layer.get_v_ts_idx()
  else:
    layer_0 = kvc.layers[0]
    assert isinstance(layer_0, cache_base_lib.LiteRTLMCacheLayerMixin)
    batch_size = layer_0.get_batch_size()
    k_ts_idx = layer_0.get_k_ts_idx()
    v_ts_idx = layer_0.get_v_ts_idx()
  layer_types = [
      getattr(layer, "layer_type", "full_attention") for layer in kvc.layers
  ]
  kv_quant_meta: List[tuple[float, float, int, int] | None] = []
  for i, layer in enumerate(kvc.layers):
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
    if layer_types[i] == "conv":
      assert hasattr(layer, "conv_states")
      flattened.append(layer.conv_states)
      flat_names.append(f"c_{i}")
    elif layer_types[i] == "linear_attention":
      assert hasattr(layer, "conv_states")
      assert hasattr(layer, "recurrent_states")
      flattened.append(layer.conv_states)
      flat_names.append(f"c_{i}")
      flattened.append(layer.recurrent_states)
      flat_names.append(f"r_{i}")
    elif layer_types[i] in ["full_attention", "sliding_attention"]:
      assert hasattr(layer, "keys")
      assert hasattr(layer, "values")
      flattened.append(layer.keys)
      flat_names.append(f"k_{i}")
      flattened.append(layer.values)
      flat_names.append(f"v_{i}")
    elif layer_types[i] == "hybrid":
      assert hasattr(layer, "keys")
      assert hasattr(layer, "values")
      assert hasattr(layer, "conv_states")
      assert hasattr(layer, "recurrent_states")
      flattened.append(layer.keys)
      flat_names.append(f"k_{i}")
      flattened.append(layer.values)
      flat_names.append(f"v_{i}")
      flattened.append(layer.conv_states)
      flat_names.append(f"c_{i}")
      flattened.append(layer.recurrent_states)
      flat_names.append(f"r_{i}")
    elif layer_types[i] in STATELESS_LAYER_TYPES:
      # Keeps the layer index; owns no tensors.
      pass
    else:
      raise ValueError(f"Unsupported layer type: {type(layer)}")
  meta: Tuple[Any, ...] = (
      batch_size,
      num_layers,
      k_ts_idx,
      v_ts_idx,
      layer_types,
  )
  if any(m is not None for m in kv_quant_meta):
    meta = (*meta, kv_quant_meta)
  return flattened, (flat_names, meta)


def _unflatten_kvc_t(
    values: List[torch.Tensor],
    context: Tuple[List[str], Tuple[Any, ...]],
) -> LiteRTLMCache:
  """Unflattens the cache from a list of tensors."""
  flat_names = context[0]
  ctx_meta = context[1]
  batch_size, num_layers, k_ts_idx, v_ts_idx, layer_types = ctx_meta[:5]
  kv_quant_meta = ctx_meta[5] if len(ctx_meta) > 5 else [None] * num_layers
  layers = []
  for i in range(num_layers):
    layer_type = layer_types[i]
    qmeta = kv_quant_meta[i]
    if layer_type == "conv":
      c_cache_idx = flat_names.index(f"c_{i}")
      layers.append(
          LiteRTLMConvCacheLayer(
              conv_states=values[c_cache_idx],
              batch_size=batch_size,
              layer_type=layer_types[i],
          )
      )
    elif layer_type == "linear_attention":
      c_cache_idx = flat_names.index(f"c_{i}")
      r_cache_idx = flat_names.index(f"r_{i}")
      layers.append(
          LiteRTLMConvCacheLayer(
              conv_states=values[c_cache_idx],
              recurrent_states=values[r_cache_idx],
              batch_size=batch_size,
              layer_type=layer_types[i],
          )
      )
    elif layer_type in ["full_attention", "sliding_attention"]:
      k_cache_idx = flat_names.index(f"k_{i}")
      v_cache_idx = flat_names.index(f"v_{i}")
      layers.append(
          LiteRTLMCacheLayer(
              key_cache=values[k_cache_idx],
              value_cache=values[v_cache_idx],
              batch_size=batch_size,
              k_ts_idx=k_ts_idx,
              v_ts_idx=v_ts_idx,
              layer_type=layer_types[i],
              kv_scale_k=qmeta[0] if qmeta is not None else None,
              kv_scale_v=qmeta[1] if qmeta is not None else None,
              kv_k_bits=qmeta[2] if qmeta is not None else 8,
              kv_v_bits=qmeta[3] if qmeta is not None else 8,
          )
      )
    elif layer_type == "hybrid":
      k_cache_idx = flat_names.index(f"k_{i}")
      v_cache_idx = flat_names.index(f"v_{i}")
      c_cache_idx = flat_names.index(f"c_{i}")
      r_cache_idx = flat_names.index(f"r_{i}")
      layers.append(
          LiteRTLMHybridCacheLayer(
              key_cache=values[k_cache_idx],
              value_cache=values[v_cache_idx],
              conv_states=values[c_cache_idx],
              recurrent_states=values[r_cache_idx],
              batch_size=batch_size,
              k_ts_idx=k_ts_idx,
              v_ts_idx=v_ts_idx,
              kv_scale_k=qmeta[0] if qmeta is not None else None,
              kv_scale_v=qmeta[1] if qmeta is not None else None,
              kv_k_bits=qmeta[2] if qmeta is not None else 8,
              kv_v_bits=qmeta[3] if qmeta is not None else 8,
          )
      )
    elif layer_type in STATELESS_LAYER_TYPES:
      layers.append(
          LiteRTLMStatelessCacheLayer(
              layer_type=layer_type, batch_size=batch_size
          )
      )
    else:
      raise ValueError(f"Unsupported layer type: {layer_type}")
  obj = LiteRTLMCache(layers)
  return obj


def _flatten_kvc_t_with_keys(
    kvc: LiteRTLMCache,
):
  flattened, (flat_names, _) = _flatten_kvc_t(kvc)
  return [
      (pytree.MappingKey(k), v) for k, v in zip(flat_names, flattened)
  ], flat_names


pytree.register_pytree_node(
    LiteRTLMCache,
    _flatten_kvc_t,
    _unflatten_kvc_t,  # pyrefly: ignore[bad-argument-type]
    flatten_with_keys_fn=_flatten_kvc_t_with_keys,
    serialized_type_name="",
)
