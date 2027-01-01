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
"""Patches for Gemma4 model for on-device deployment."""

import contextlib
import copy
from litert_torch.backend import optimization_barrier as optimization_barrier_lib
from litert_torch.backend.torch_tfl import _ops as _  # Registers torch.ops.tfl.*
from litert_torch.generative.export_hf.core import fused_linear
from litert_torch.generative.export_hf.experimental.composites import bidirectional_sdpa as bidirectional_sdpa_lib
from litert_torch.generative.export_hf.experimental.composites import qkv_norm_rope
from litert_torch.generative.export_hf.experimental.composites import rope as rope_composite
from litert_torch.generative.export_hf.experimental.composites import swiglu as swiglu_composite
from litert_torch.generative.export_hf.model_ext import patches as patches_lib
from litert_torch.generative.layers import normalization
import torch
import transformers


class Gemma4RMSNorm(torch.nn.Module):
  """RMSNorm Layer."""

  def __init__(self, dim: int, eps: float = 1e-6, with_scale: bool = True):
    """RMSNorm Layer."""
    super().__init__()
    self.with_scale = with_scale

    if self.with_scale:
      self.weight = torch.nn.Parameter(torch.ones(dim), requires_grad=True)
    else:
      self.register_buffer("weight", torch.tensor(1.0), persistent=False)

    self.variance_epsilon = eps
    self.hidden_size = dim

  def forward(self, hidden_states):
    # Compute RMSNorm in fp32 for mixed precision (fp16) exports. These casts
    # are no-ops when the model computes in fp32.
    original_dtype = hidden_states.dtype
    hidden_states = hidden_states.to(torch.float32)
    return normalization.rms_norm_with_hlfb(
        hidden_states,
        self.weight
        if self.with_scale
        else torch.ones(
            (self.hidden_size,),
            dtype=torch.float32,
            device=hidden_states.device,
        ),
        self.variance_epsilon,
        torch.ones(
            (self.hidden_size,),
            dtype=torch.float32,
            device=hidden_states.device,
        ),
    ).to(original_dtype)

  def extra_repr(self):
    return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


def _has_static_kv_scales(past_key_values, layer_idx: int) -> bool:
  """Returns whether the KV cache of `layer_idx` is statically quantized."""
  layers = getattr(past_key_values, "layers", None)
  if layers is None or layer_idx >= len(layers):
    return False
  layer = layers[layer_idx]
  return (
      getattr(layer, "kv_scale_k", None) is not None
      and getattr(layer, "kv_scale_v", None) is not None
  )


def get_prefill_skip_cache_update_override(
    config, layer_idx: int
) -> bool | None:
  """Returns who writes a shared ring buffer during prefill.

  With KV sharing, layers >= first_kv_shared_layer_idx reuse the cache of the
  last non-shared layer of the same type (the donor). In the prefill split
  path every reader attends over the *old* ring buffer, and the runtimes alias
  the cache input and output, so the single write must come after the last
  read: the donor skips its write and the last reader of the same type writes
  the donor's new tokens instead.

  Args:
    config: The Gemma4 text config.
    layer_idx: Index of the attention layer.

  Returns:
    True for the donor (defers its write), False for the last reader (writes
    the donor's cache), None for every other layer (no override).
  """
  layer_types = list(getattr(config, "layer_types", None) or [])
  num_layers = config.num_hidden_layers
  first_shared = num_layers - (getattr(config, "num_kv_shared_layers", 0) or 0)
  if not layer_types or first_shared >= num_layers:
    return None
  layer_type = layer_types[layer_idx]
  readers = [
      i for i in range(first_shared, num_layers) if layer_types[i] == layer_type
  ]
  donors = [i for i in range(first_shared) if layer_types[i] == layer_type]
  if not readers or not donors:
    return None
  if layer_idx == donors[-1]:
    return True
  if layer_idx == readers[-1]:
    return False
  return None


def is_sliding_prefill(
    is_sliding: bool, seq_len: int, key_states, attention_mask
) -> bool:
  """Returns whether a sliding-window layer is traced as a prefill chunk.

  Several tokens in one call are either a prefill chunk or an MTP verify step.
  A prefill chunk attends over the old ring buffer plus the chunk itself, so
  its mask is wider than the ring. A verify step writes its tokens first and
  then attends over the ring like decode, with a mask as wide as the ring.
  This is the rule `ring_buffer_sdpa` picks its split path by.

  Args:
    is_sliding: Whether the layer is a sliding-window layer.
    seq_len: Number of tokens in the call.
    key_states: The layer's key states. With a ring buffer and GPU composites
      this is the tuple from `LiteRTLMCacheLayer.update`, whose third item is
      the cache layer. The split-cache attention passes a pair of tensors.
    attention_mask: The layer's attention mask.

  Returns:
    Whether the layer attends over the old ring buffer before the write.
  """
  if not is_sliding or seq_len <= 1:
    return False
  layer = (
      key_states[2]
      if isinstance(key_states, tuple) and len(key_states) > 2
      else None
  )
  ring_size = getattr(layer, "max_cache_len", None)
  if ring_size is not None and attention_mask is not None:
    return attention_mask.shape[-1] > ring_size
  return True


def resolve_skip_cache_update(
    is_kv_shared_layer: bool,
    prefill_override: bool | None,
    *,
    is_sliding_prefill: bool,
    shared_kv_readers_live: bool,
) -> bool:
  """Returns the `skip_cache_update` to trace a layer with.

  By default KV-shared layers skip the write and the donor writes first. The
  prefill override applies only where it matters and is affordable:
    * Sliding-window prefill: its split path reads the old ring buffer. Decode
      and MTP verify keep write-then-attend, since the evicted slots lie
      outside every reader's window.
    * Live readers: moving the write to the last reader makes it depend on
      that reader's attention output, which keeps every KV-shared layer alive.
      When their outputs are unused the donor writes directly and the readers
      stay dead code.

  Args:
    is_kv_shared_layer: Whether the layer reuses a donor's KV cache.
    prefill_override: From `get_prefill_skip_cache_update_override`.
    is_sliding_prefill: Whether this is a sliding-window layer traced as a
      prefill chunk, see `is_sliding_prefill`.
    shared_kv_readers_live: Whether the KV-shared layers' outputs are used by
      the traced signature.

  Returns:
    Whether the layer skips its KV cache write.
  """
  if (
      prefill_override is not None
      and is_sliding_prefill
      and shared_kv_readers_live
  ):
    return prefill_override
  return is_kv_shared_layer


try:
  from transformers.models.gemma4 import modeling_gemma4  # pylint: disable=g-import-not-at-top

  Gemma4TextModel = modeling_gemma4.Gemma4TextModel
  Gemma4VisionEncoder = modeling_gemma4.Gemma4VisionEncoder
  Gemma4VisionPatchEmbedder = modeling_gemma4.Gemma4VisionPatchEmbedder
  Gemma4VisionPooler = modeling_gemma4.Gemma4VisionPooler
  Gemma4AudioAttention = modeling_gemma4.Gemma4AudioAttention
  Gemma4AudioModel = modeling_gemma4.Gemma4AudioModel

  def _glu_activation_name(act_fn) -> str | None:
    """Maps a HF activation module to an odml.swiglu activation name."""
    name = type(act_fn).__name__
    if name in ("PytorchGELUTanh", "GELUTanh", "NewGELUActivation",
                "GELUPytorchTanh"):
      return "gelu_tanh"
    if isinstance(act_fn, torch.nn.GELU) and act_fn.approximate == "tanh":
      return "gelu_tanh"
    if isinstance(act_fn, torch.nn.SiLU) or name == "SiLUActivation":
      return "silu"
    return None

  class FusedGemma4TextMLP(torch.nn.Module):
    """Fused Gate + Up MLP layer for Gemma4."""

    def __init__(
        self,
        original_mlp: modeling_gemma4.Gemma4TextMLP,
        use_swiglu_composite: bool = False,
    ):
      super().__init__()
      self.gate_proj = original_mlp.gate_proj
      self.up_proj = original_mlp.up_proj
      self.down_proj = original_mlp.down_proj
      self.act_fn = original_mlp.act_fn

      # Gemma uses GeGLU (gelu_pytorch_tanh); only use the composite when the
      # activation maps to one the GPU kernel implements.
      self.glu_activation = (
          _glu_activation_name(self.act_fn) if use_swiglu_composite else None
      )

      # Fuse gate and up projections
      self.gate_up_proj = fused_linear.fuse_linear_modules(
          {"gate_proj": self.gate_proj, "up_proj": self.up_proj},
          fused_name="gate_up_proj",
          disable_flags=fused_linear.FUSE_GATE_UP_FLAGS,
      )
      self.gate_size = self.gate_proj.out_features

    def forward(self, x):
      gate_up = self.gate_up_proj(x)
      if self.glu_activation is not None:
        return self.down_proj(
            swiglu_composite.apply_swiglu(
                gate_up,
                gate_size=self.gate_size,
                activation=self.glu_activation,
            )
        )
      gate, up = gate_up.split(
          [self.gate_size, gate_up.shape[-1] - self.gate_size], dim=-1
      )
      return self.down_proj(self.act_fn(gate) * up)

  class FusedGemma4TextAttention(torch.nn.Module):
    """Fused Attention layer for Gemma4 (Q + K + V)."""

    def __init__(
        self,
        original_attn: modeling_gemma4.Gemma4TextAttention,
        fuse_qkv: bool = False,
        use_rope_composite: bool = False,
        use_qkv_norm_rope_composite: bool = False,
        kv_channel_scales: tuple[tuple[float, ...], tuple[float, ...]] | None = None,
    ):
      super().__init__()
      self.o_proj = original_attn.o_proj
      self.q_norm = original_attn.q_norm

      self.config = original_attn.config
      self.layer_idx = original_attn.layer_idx
      self.head_dim = original_attn.head_dim
      self.num_key_value_groups = original_attn.num_key_value_groups
      self.scaling = original_attn.scaling
      self.attention_dropout = original_attn.attention_dropout
      self.is_causal = original_attn.is_causal
      self.sliding_window = original_attn.sliding_window
      self.is_sliding = original_attn.is_sliding
      self.use_alternative_attention = original_attn.use_alternative_attention
      self.is_kv_shared_layer = original_attn.is_kv_shared_layer
      self.store_full_length_kv = original_attn.store_full_length_kv
      self.layer_type = original_attn.layer_type
      self.prefill_skip_cache_update_override = (
          get_prefill_skip_cache_update_override(self.config, self.layer_idx)
      )

      self.use_qkv_norm_rope_composite = use_qkv_norm_rope_composite
      self.fuse_qkv = (
          fuse_qkv or use_qkv_norm_rope_composite
      ) and not self.is_kv_shared_layer
      self.use_rope_composite = use_rope_composite

      self.q_proj = original_attn.q_proj
      self.num_heads = self.q_proj.out_features // self.head_dim
      self.num_key_value_heads = (
          0
          if self.is_kv_shared_layer
          else original_attn.k_proj.out_features // self.head_dim
      )

      if not self.is_kv_shared_layer:
        self.k_norm = original_attn.k_norm
        self.v_norm = original_attn.v_norm
        self.k_proj = original_attn.k_proj
        self.v_proj = original_attn.v_proj
        # `attention_k_eq_v` layers have no `v_proj`: their values are the
        # projected keys before `k_norm`, normalized by the scale-free `v_norm`.
        # With the `odml.qkv_norm_rope` composite, `qkv_proj` repeats the
        # `k_proj` rows in the value slot, so these layers take the composite
        # too instead of a split, two RMSNorms, RoPE and the value norm.
        self.value_from_key = (
            self.v_proj is None and use_qkv_norm_rope_composite
        )

        if self.fuse_qkv:
          parts = {"q_proj": self.q_proj, "k_proj": self.k_proj}
          if self.v_proj is not None:
            parts["v_proj"] = self.v_proj
          elif self.value_from_key:
            parts["v_proj"] = self.k_proj
          self.qkv_proj = fused_linear.fuse_linear_modules(
              parts,
              fused_name="qkv_proj",
              disable_flags=fused_linear.FUSE_QKV_FLAGS,
          )

          self.q_size = self.q_proj.out_features
          self.k_size = self.k_proj.out_features
          if self.v_proj is not None:
            self.v_size = self.v_proj.out_features
          elif self.value_from_key:
            self.v_size = self.k_size
          else:
            self.v_size = 0

      if kv_channel_scales is not None and not self.is_kv_shared_layer:
        m_k_vals, m_v_vals = kv_channel_scales
        if len(m_k_vals) != self.head_dim or len(m_v_vals) != self.head_dim:
          raise ValueError(
              f"Layer {self.layer_idx} kv_channel_scales lengths"
              f" ({len(m_k_vals)}, {len(m_v_vals)}) must equal head_dim"
              f" ({self.head_dim})."
          )
        m_v_tensor = torch.tensor(m_v_vals, dtype=torch.float32)
        if self.q_norm.weight.is_meta:
          # Converter V2 checkpoint-streamed path: Q/K norm gains are rescaled
          # in `Gemma4Extension.resolve_checkpoint_tensor`, while these CPU
          # buffers are moved to meta and served by `buffers_on_meta`.
          self.register_buffer(
              "kv_v_inv_scale", 1.0 / m_v_tensor, persistent=False
          )
          self.register_buffer("kv_v_scale", m_v_tensor, persistent=False)
        else:
          device = self.q_norm.weight.device
          self.register_buffer(
              "kv_v_inv_scale",
              (1.0 / m_v_tensor).to(device=device),
              persistent=False,
          )
          self.register_buffer(
              "kv_v_scale",
              m_v_tensor.to(device=device),
              persistent=False,
          )
          m_k_tensor = torch.tensor(
              m_k_vals, dtype=torch.float32, device=device
          )
          self.q_norm = copy.deepcopy(original_attn.q_norm)
          self.k_norm = copy.deepcopy(original_attn.k_norm)
          with torch.no_grad():
            self.q_norm.weight.copy_(
                (self.q_norm.weight.float() * m_k_tensor).to(
                    dtype=self.q_norm.weight.dtype
                )
            )
            self.k_norm.weight.copy_(
                (self.k_norm.weight.float() / m_k_tensor).to(
                    dtype=self.k_norm.weight.dtype
                )
            )
      else:
        self.register_buffer("kv_v_inv_scale", None, persistent=False)
        self.register_buffer("kv_v_scale", None, persistent=False)

    def _get_rope_base(self) -> float:
      rope_base = 500000.0
      if hasattr(self.config, "rope_parameters") and self.config.rope_parameters:
        if isinstance(self.config.rope_parameters, dict):
          if (
              hasattr(self, "layer_type")
              and self.layer_type in self.config.rope_parameters
              and isinstance(self.config.rope_parameters[self.layer_type], dict)
          ):
            return float(
                self.config.rope_parameters[self.layer_type].get(
                    "rope_theta", rope_base
                )
            )
          rope_base = float(
              self.config.rope_parameters.get("rope_theta", rope_base)
          )
        elif hasattr(self.config.rope_parameters, "rope_theta"):
          rope_base = float(
              getattr(self.config.rope_parameters, "rope_theta", rope_base)
          )
      elif hasattr(self.config, "rope_theta"):
        rope_base = float(getattr(self.config, "rope_theta", rope_base))

      is_local = getattr(self, "is_sliding", False)
      num_local = getattr(self.config, "num_local_layers_per_global", 0)
      if num_local > 0 and (self.layer_idx + 1) % (num_local + 1) != 0:
        is_local = True
      elif hasattr(self.config, "layer_types") and self.config.layer_types:
        if (
            self.layer_idx < len(self.config.layer_types)
            and self.config.layer_types[self.layer_idx] == "sliding_attention"
        ):
          is_local = True

      if is_local:
        rope_base = float(
            getattr(
                self.config,
                "rope_local_base_freq",
                getattr(self.config, "local_rope_theta", 10000.0),
            )
        )
      return rope_base

    def _get_rope_proportion(self) -> float:
      if hasattr(self.config, "rope_parameters") and isinstance(
          self.config.rope_parameters, dict
      ):
        layer_params = self.config.rope_parameters.get(
            getattr(self, "layer_type", ""), self.config.rope_parameters
        )
        if isinstance(layer_params, dict):
          if layer_params.get("rope_type") == "proportional":
            return float(layer_params.get("partial_rotary_factor", 1.0))
      return 1.0

    @staticmethod
    def _resolve_position_ids(
        kwargs: dict[str, object], seq_len: int, device: torch.device
    ) -> torch.Tensor:
      position_ids = kwargs.get("position_ids", None)
      if position_ids is None:
        return torch.arange(seq_len, device=device).unsqueeze(0)
      assert isinstance(position_ids, torch.Tensor)
      if position_ids.ndim == 1:
        return position_ids.unsqueeze(0)
      return position_ids

    @staticmethod
    def _move_kv_to_device(state, device: torch.device):
      if isinstance(state, tuple):
        return tuple(
            item.to(device) if hasattr(item, "to") else item for item in state
        )
      return state.to(device)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: torch.Tensor,
        attention_mask: torch.Tensor | None,
        shared_kv_states: dict[str, tuple[torch.Tensor, torch.Tensor]],
        past_key_values=None,
        **kwargs,
    ):
      past_key_values = patches_lib.resolve_cache(past_key_values, kwargs)
      input_shape = hidden_states.shape[:-1]
      hidden_shape = (*input_shape, -1, self.head_dim)
      cos, sin = position_embeddings
      rope_base = self._get_rope_base()
      rope_proportion = self._get_rope_proportion()
      norm_eps = float(
          getattr(
              self.q_norm,
              "variance_epsilon",
              getattr(
                  self.q_norm,
                  "eps",
                  getattr(self.config, "rms_norm_eps", 1e-6),
              ),
          )
      )

      if self.is_kv_shared_layer:
        if getattr(self, "use_qkv_norm_rope_composite", False):
          position_ids = self._resolve_position_ids(
              kwargs, hidden_states.shape[1], hidden_states.device
          )
          q = self.q_proj(hidden_states)
          query_states = qkv_norm_rope.apply_q_norm_rope(
              q,
              position_ids,
              self.q_norm.weight,
              num_heads=self.num_heads,
              head_dim=self.head_dim,
              base=rope_base,
              eps=norm_eps,
              proportion=rope_proportion,
          )
        else:
          query_states = self.q_proj(hidden_states).view(hidden_shape)
          query_states = self.q_norm(query_states)
          if kwargs.get("apply_gpu_composites", False) or getattr(
              self, "use_rope_composite", False
          ):
            position_ids = self._resolve_position_ids(
                kwargs, query_states.shape[1], query_states.device
            )

            query_states = query_states.transpose(1, 2)
            query_states = rope_composite.apply_mldrift_compatible_rope(
                query_states,
                position_ids,
                base=rope_base,
                head_dim=self.head_dim,
                proportion=rope_proportion,
            )
          else:
            query_states = modeling_gemma4.apply_rotary_pos_emb(
                query_states, cos, sin, unsqueeze_dim=2
            )
            query_states = query_states.transpose(1, 2)

        key_states, value_states = shared_kv_states[self.layer_type]
        key_states = self._move_kv_to_device(key_states, query_states.device)
        value_states = self._move_kv_to_device(
            value_states, query_states.device
        )
      else:
        num_kv_shared = getattr(self.config, "num_kv_shared_layers", 0) or 0
        # When prefill omits logits (`prefill_logits=False`), the final
        # KV-owning layer's query_states only feed into KV-shared layers (or
        # `last_hidden_state` when `num_kv_shared == 0`), neither of which
        # writes to `kv_cache`, so MLIR DCE removes `query_states`. Keep that
        # single layer unfused in prefill when `prefill_logits` is False so DCE
        # can eliminate its Q path and any trailing KV-shared layers without
        # leaving a partially live 3-output `odml.qkv_norm_rope` composite.
        is_q_dead_in_prefill = (
            hidden_states.shape[1] > 1
            and not kwargs.get("prefill_logits", True)
            and self.layer_idx
            == self.config.num_hidden_layers - num_kv_shared - 1
        )
        if (
            getattr(self, "use_qkv_norm_rope_composite", False)
            and self.fuse_qkv
            and (
                self.v_proj is not None
                or getattr(self, "value_from_key", False)
            )
            and not is_q_dead_in_prefill
        ):
          position_ids = self._resolve_position_ids(
              kwargs, hidden_states.shape[1], hidden_states.device
          )
          qkv = self.qkv_proj(hidden_states)
          query_states, key_states, value_states = (
              qkv_norm_rope.apply_qkv_norm_rope(
                  qkv,
                  position_ids,
                  self.q_norm.weight,
                  self.k_norm.weight,
                  num_heads=self.num_heads,
                  num_kv_heads=self.num_key_value_heads,
                  head_dim=self.head_dim,
                  base=rope_base,
                  eps=norm_eps,
                  has_v_norm=True,
                  proportion=rope_proportion,
              )
          )
        else:
          if self.fuse_qkv:
            qkv = self.qkv_proj(hidden_states)
            if self.v_proj is not None or getattr(
                self, "value_from_key", False
            ):
              q, k, v = qkv.split(
                  [self.q_size, self.k_size, self.v_size], dim=-1
              )
            else:
              q, k = qkv.split([self.q_size, self.k_size], dim=-1)
              v = k
          else:
            q = self.q_proj(hidden_states)
            k = self.k_proj(hidden_states)
            v = self.v_proj(hidden_states) if self.v_proj is not None else k

          query_states = q.view(hidden_shape)
          query_states = self.q_norm(query_states)

          key_states = k.view(hidden_shape)
          key_states = self.k_norm(key_states)

          if getattr(self, "use_rope_composite", False):
            position_ids = self._resolve_position_ids(
                kwargs, query_states.shape[1], query_states.device
            )

            query_states = query_states.transpose(1, 2)
            key_states = key_states.transpose(1, 2)
            query_states = rope_composite.apply_mldrift_compatible_rope(
                query_states,
                position_ids,
                base=rope_base,
                head_dim=self.head_dim,
                proportion=rope_proportion,
            )
            key_states = rope_composite.apply_mldrift_compatible_rope(
                key_states,
                position_ids,
                base=rope_base,
                head_dim=self.head_dim,
                proportion=rope_proportion,
            )
          else:
            query_states = modeling_gemma4.apply_rotary_pos_emb(
                query_states, cos, sin, unsqueeze_dim=2
            )
            query_states = query_states.transpose(1, 2)
            key_states = modeling_gemma4.apply_rotary_pos_emb(
                key_states, cos, sin, unsqueeze_dim=2
            )
            key_states = key_states.transpose(1, 2)

          value_states = self.v_norm(v.view(hidden_shape))
          value_states = value_states.transpose(1, 2)

      if self.kv_v_inv_scale is not None and not self.is_kv_shared_layer:
        value_states = value_states * self.kv_v_inv_scale.to(
            dtype=value_states.dtype
        )

      if past_key_values is not None and not self.is_kv_shared_layer:
        key_states, value_states = past_key_values.update(
            key_states, value_states, self.layer_idx
        )
        if _has_static_kv_scales(past_key_values, self.layer_idx):
          # A statically quantized (INT8) cache: `odml.sdpa_transposed` needs
          # the cache layer to read `scale_k` / `scale_v`. Float caches keep
          # tracing exactly as before.
          kwargs["past_key_value"] = past_key_values
      if self.store_full_length_kv:
        shared_kv_states[self.layer_type] = key_states, value_states

      attention_interface = (
          modeling_gemma4.ALL_ATTENTION_FUNCTIONS.get_interface(
              self.config._attn_implementation,
              modeling_gemma4.eager_attention_forward,
          )
      )
      # Signal SDPA to skip cache update when this layer shares KV cache with a
      # donor layer to avoid redundant or duplicate cache updates. With the
      # fused op the donor's shared ring buffer prefill write moves to the last
      # reader, so no reader sees partially overwritten history.
      kwargs["skip_cache_update"] = resolve_skip_cache_update(
          self.is_kv_shared_layer,
          self.prefill_skip_cache_update_override
          if kwargs.get("use_fused_sdpa_cache_update", False)
          else None,
          is_sliding_prefill=is_sliding_prefill(
              bool(self.is_sliding),
              input_shape[-1],
              key_states,
              attention_mask,
          ),
          # The readers' outputs only reach the signature through the logits.
          shared_kv_readers_live=kwargs.get("prefill_logits", True),
      )
      use_sdpa_v_scale = (
          self.kv_v_scale is not None
          and self.config._attn_implementation == "lrt_transposed_attention"
          and (
              bool(kwargs.get("apply_gpu_composites", False))
              or bool(kwargs.get("use_sdpa_composite", False))
              or bool(kwargs.get("sdpa_use_composite", False))
          )
      )
      if use_sdpa_v_scale:
        kwargs["v_output_scale"] = self.kv_v_scale
      attn_output, attn_weights = attention_interface(
          self,
          query_states,
          key_states,
          value_states,
          attention_mask,
          dropout=self.attention_dropout if self.training else 0.0,
          scaling=self.scaling,
          sliding_window=self.sliding_window,
          **kwargs,
      )
      if self.kv_v_scale is not None and not use_sdpa_v_scale:
        attn_output = attn_output * self.kv_v_scale.to(dtype=attn_output.dtype)

      attn_output = attn_output.reshape(*input_shape, -1).contiguous()
      attn_output = self.o_proj(attn_output)
      return attn_output, attn_weights

  class LiteRTGemma4TextRouter(torch.nn.Module):
    """LiteRT compatible Gemma4 Text Router."""

    def __init__(self, config):
      super().__init__()
      self.config = config
      self.hidden_size = config.hidden_size
      self.scalar_root_size = self.hidden_size**-0.5
      self.eps = config.rms_norm_eps

      self.norm = Gemma4RMSNorm(self.hidden_size, eps=self.eps, with_scale=False)
      self.proj = torch.nn.Linear(
          config.hidden_size, config.num_experts, bias=False
      )
      self.scale = torch.nn.Parameter(torch.ones(self.hidden_size))
      self.per_expert_scale = torch.nn.Parameter(torch.ones(config.num_experts))
      # Cleared by `moe.bind_per_expert_scale` when the experts are lowered to
      # the `moe` custom op, which applies `per_expert_scale` in the delegate.
      self.fold_per_expert_scale = True
      # Set by `moe.bind_per_expert_scale` when the experts are lowered to the
      # `moe` custom op, which consumes int32 indices. `torch.topk` returns
      # int64 indices, which the converter lowers to `tfl.topk_v2` (int32)
      # followed by a CAST to int64, leaving int64 tensors in the graph that
      # GPU delegates cannot represent. Emitting `tfl.topk_v2` directly keeps
      # the routing indices in int32 end to end.
      self.use_int32_indices = False

    def forward(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
      hidden_states = self.norm(hidden_states)
      hidden_states = hidden_states * self.scale * self.scalar_root_size

      expert_scores = self.proj(hidden_states)  # [B*S, E]
      router_probabilities = torch.nn.functional.softmax(expert_scores, dim=-1)

      # topk returns both values (probabilities) and indices directly
      if self.use_int32_indices:
        top_k_weights, top_k_index = torch.ops.tfl.topk_v2(
            router_probabilities, self.config.top_k_experts
        )  # both [B*S, K], indices in int32
      else:
        top_k_weights, top_k_index = torch.topk(
            router_probabilities,
            k=self.config.top_k_experts,
            dim=-1,
        )  # both [B*S, K]

      # Normalize the top-k weights so they sum to 1 per token
      top_k_weights /= top_k_weights.sum(dim=-1, keepdim=True)

      if self.fold_per_expert_scale:
        # Dynamic indexing (`per_expert_scale[top_k_index]`) is not exportable,
        # so gather the scales with a one-hot matmul instead.
        expert_ids = torch.arange(
            self.config.num_experts,
            dtype=top_k_index.dtype,
            device=top_k_index.device,
        )

        match_mask = top_k_index.unsqueeze(-1) == expert_ids
        float_mask = match_mask.to(self.per_expert_scale.dtype)
        scales = torch.matmul(float_mask, self.per_expert_scale)
        top_k_weights = top_k_weights * scales

      return router_probabilities, top_k_weights, top_k_index

  @patches_lib.register_model_patch(["gemma4", "gemma4_text"])
  @contextlib.contextmanager
  def patch_gemma4_model(model, export_config):
    """Dynamic model patch for Gemma4 export."""
    fuse_gate_up = export_config.fuse_gate_up
    fuse_qkv = export_config.fuse_qkv
    use_rope = export_config.use_rope_composite
    use_qkv_norm_rope = export_config.use_qkv_norm_rope_composite
    use_swiglu = getattr(export_config, "use_swiglu_composite", False)
    kv_scales_map = getattr(export_config, "kv_cache_scales", None) or {}
    kv_channel_scales_map = (
        getattr(export_config, "kv_cache_channel_scales", None) or {}
    )
    print(
        "Gemma4 model patch applied. "
        f"fuse_gate_up={fuse_gate_up}, fuse_qkv={fuse_qkv}, "
        f"use_rope_composite={use_rope}, "
        f"use_qkv_norm_rope_composite={use_qkv_norm_rope}, "
        f"use_swiglu_composite={use_swiglu}"
    )

    replaced_modules = []

    def replace_modules(module):
      for child_name, child in module.named_children():
        if (fuse_gate_up or use_swiglu) and isinstance(
            child, modeling_gemma4.Gemma4TextMLP
        ):
          print(f"Fusing MLP: {child_name} (use_swiglu={use_swiglu})")
          fused = FusedGemma4TextMLP(child, use_swiglu_composite=use_swiglu)
          setattr(module, child_name, fused)
          replaced_modules.append((module, child_name, child))
        elif isinstance(child, modeling_gemma4.Gemma4TextAttention):
          if (
              fuse_qkv
              or use_rope
              or use_qkv_norm_rope
              or getattr(export_config, "split_cache", False)
              or bool(kv_scales_map)
              or bool(kv_channel_scales_map)
          ):
            print(
                f"Replacing Attention: {child_name} "
                f"(fuse_qkv={fuse_qkv}, use_rope={use_rope}, "
                f"use_qkv_norm_rope={use_qkv_norm_rope})"
            )
            fused = FusedGemma4TextAttention(
                child,
                fuse_qkv=fuse_qkv or use_qkv_norm_rope,
                use_rope_composite=use_rope,
                use_qkv_norm_rope_composite=use_qkv_norm_rope,
                kv_channel_scales=kv_channel_scales_map.get(child.layer_idx),
            )
            setattr(module, child_name, fused)
            replaced_modules.append((module, child_name, child))
        else:
          replace_modules(child)

    try:
      # Inside the `try`: a module that cannot be built, such as an attention
      # layer whose `kv_channel_scales` do not fit its head, raises after the
      # modules before it are replaced. Those must be put back too.
      replace_modules(model)
      yield
    finally:
      for module, name, original in reversed(replaced_modules):
        setattr(module, name, original)


except ImportError:
  Gemma4VisionEncoder = torch.nn.Module
  Gemma4VisionPatchEmbedder = torch.nn.Module
  Gemma4VisionPooler = torch.nn.Module
  Gemma4TextModel = torch.nn.Module
  Gemma4AudioAttention = torch.nn.Module
  Gemma4AudioModel = torch.nn.Module

  class FusedGemma4TextMLP(torch.nn.Module):
    pass

  class FusedGemma4TextAttention(torch.nn.Module):
    pass

  @patches_lib.register_model_patch(["gemma4", "gemma4_text"])
  @contextlib.contextmanager
  def patch_gemma4_model(model, export_config):
    yield


class LiteRTGemma4VisionPatchEmbedder(Gemma4VisionPatchEmbedder):
  """LiteRT Gemma4 Vision Patch Embedder."""

  def _position_embeddings(
      self, pixel_position_ids: torch.Tensor, padding_positions: torch.Tensor
  ) -> torch.Tensor:
    clamped_positions = pixel_position_ids.clamp(min=0)

    classes = torch.arange(
        self.position_embedding_size,
        device=clamped_positions.device,
        dtype=torch.int32,
    )
    clamped_positions_x = clamped_positions[..., 0]
    clamped_positions_y = clamped_positions[..., 1]
    one_hot_x = clamped_positions_x.unsqueeze(-1) == classes
    one_hot_y = clamped_positions_y.unsqueeze(-1) == classes

    # AI Edge Quantizer crashes on BMM weight quant.
    table_x = self.position_embedding_table[0]
    table_y = self.position_embedding_table[1]
    one_hot_x = one_hot_x.to(table_x.dtype)
    one_hot_y = one_hot_y.to(table_y.dtype)
    x_embeddings = one_hot_x @ table_x
    y_embeddings = one_hot_y @ table_y
    position_embeddings = x_embeddings + y_embeddings
    position_embeddings = torch.where(
        padding_positions.unsqueeze(-1), 0.0, position_embeddings
    )
    return position_embeddings


class LiteRTGemma4TextModel(Gemma4TextModel):
  """Gemma4 text model."""

  _can_set_attn_implementation_cached_value = True
  _can_set_experts_implementation_cached_value = True

  def project_per_layer_inputs(
      self,
      inputs_embeds: torch.Tensor,
      per_layer_inputs: torch.Tensor | None = None,
  ) -> torch.Tensor:
    if not self.hidden_size_per_layer_input:
      raise RuntimeError(
          "Attempting to call project_per_layer_inputs() from a model"
          " initialized with a config that does not support per-layer"
          f" embeddings. {self.config}"
      )

    per_layer_projection = self.per_layer_model_projection(inputs_embeds)
    per_layer_projection, _ = optimization_barrier_lib.optimization_barrier(
        (per_layer_projection, inputs_embeds)
    )
    per_layer_projection *=  self.per_layer_model_projection_scale

    per_layer_projection = per_layer_projection.reshape(
        *inputs_embeds.shape[:-1],
        self.config.num_hidden_layers,
        self.hidden_size_per_layer_input,
    )
    per_layer_projection = self.per_layer_projection_norm(per_layer_projection)

    if per_layer_inputs is None:
      return per_layer_projection

    return (
        per_layer_projection + per_layer_inputs
    ) * self.per_layer_input_scale


class LiteRTGemma4VisionPooler(Gemma4VisionPooler):
  """LiteRT Gemma4 Vision Pooler."""

  def _avg_pool_by_positions(
      self,
      hidden_states: torch.Tensor,
      pixel_position_ids: torch.Tensor,
      length: int,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """2D spatial pooling according to patch positions.

    Pools the input tokens by averaging patches within a `k^2` grid, where `k`
    is determined by the ratio between input and output lengths

    Args:
      hidden_states: The input hidden states.
      pixel_position_ids: The pixel position ids.
      length: The output length.

    Returns:
      The pooled hidden states and the mask.
    """
    input_seq_len = hidden_states.shape[1]
    k = int((input_seq_len // length) ** 0.5)
    k_squared = k**2
    if k_squared * length != input_seq_len:
      raise ValueError(
          f"Cannot pool {hidden_states.shape} to {length}: {k=}^2 times"
          f" {length=} must be {input_seq_len}."
      )

    clamped_positions = pixel_position_ids.clamp(min=0)
    max_x = clamped_positions[..., 0].max(dim=-1, keepdim=True)[0] + 1
    kernel_idxs = torch.div(clamped_positions, k, rounding_mode="floor")
    kernel_idxs = kernel_idxs[..., 0] + (max_x // k) * kernel_idxs[..., 1]

    classes = torch.arange(length, device=kernel_idxs.device, dtype=torch.int32)
    weights = (kernel_idxs.int().unsqueeze(-1) == classes).float() / k_squared

    output = weights.transpose(1, 2) @ hidden_states.float()
    mask = torch.logical_not((weights == 0).all(dim=1))
    return output.to(hidden_states.dtype), mask


class LiteRTGemma4VisionEncoder(Gemma4VisionEncoder):
  """LiteRT Gemma4 Vision Encoder.

  Masks padded patches (position (-1, -1), which LiteRT-LM writes into the patch
  slots an image does not fill) out of the attention with an additive float key
  mask, as `transformers` and the gemax ViT do.
  """

  def forward(
      self,
      inputs_embeds: torch.Tensor,
      attention_mask: torch.Tensor,
      pixel_position_ids: torch.LongTensor | None = None,
      **kwargs,
  ) -> transformers.modeling_outputs.BaseModelOutputWithPast:
    # `attention_mask` is the bool `[B, L]` mask of real (non-padded) patches.
    # Build one additive float key mask `[B, 1, 1, L]` (finite in float16; also
    # the bidirectional SDPA composite's mask input) for every layer.
    attention_mask = torch.where(
        attention_mask[:, None, None, :],
        0.0,
        bidirectional_sdpa_lib.PADDING_MASK_VALUE,
    ).to(torch.float32)

    # embed positions
    hidden_states = inputs_embeds
    position_embeddings = self.rotary_emb(hidden_states, pixel_position_ids)

    # decoder layers
    for decoder_layer in self.layers[: self.config.num_hidden_layers]:
      hidden_states = decoder_layer(
          hidden_states,
          attention_mask=attention_mask,
          position_embeddings=position_embeddings,
          position_ids=pixel_position_ids,
          **kwargs,
      )

    return transformers.modeling_outputs.BaseModelOutputWithPast(
        last_hidden_state=hidden_states
    )


class LiteRTGemma4AudioSubSampleConvProjectionLayer(
    modeling_gemma4.Gemma4AudioSubSampleConvProjectionLayer
):
  """LiteRT Gemma4 Audio SubSample Conv Projection Layer for GPU export."""

  def __init__(self, in_channels: int, out_channels: int, norm_eps: float):
    super().__init__(in_channels, out_channels, norm_eps)
    self.norm = normalization.LayerNorm(
        out_channels, eps=norm_eps, use_bias=False, enable_hlfb=True
    )

  def forward(
      self, hidden_states: torch.Tensor, mask: torch.Tensor | None = None
  ):
    if mask is not None:
      mask_f = mask.to(device=hidden_states.device, dtype=hidden_states.dtype)
      hidden_states = hidden_states * mask_f[:, None, :, None]

    hidden_states = self.conv(hidden_states.to(self.conv.weight.dtype))
    hidden_states = self.act(
        self.norm(hidden_states.permute(0, 2, 3, 1))
        .permute(0, 3, 1, 2)
        .contiguous()
    )

    if mask is not None:
      mask_f = mask.to(device=hidden_states.device, dtype=hidden_states.dtype)
      batch_size, seq_len = mask_f.shape
      if seq_len % 2 != 0:
        pad_one = torch.zeros(
            (batch_size, 1), dtype=mask_f.dtype, device=mask_f.device
        )
        mask_f = torch.cat([mask_f, pad_one], dim=1)
      half_len = (seq_len + 1) // 2
      mask = mask_f.reshape(batch_size, half_len, 2)[:, :, :1].reshape(
          batch_size, half_len
      )

    return hidden_states, mask


class LiteRTGemma4AudioAttention(Gemma4AudioAttention):
  """LiteRT Gemma4 Audio Attention using <=4D tensors for GPU compatibility."""

  def _convert_to_block_4d(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """Converts `(B, L, H, D)` to 4D `(B, H * num_blocks, chunk_size, D)`."""
    batch_size, seq_len, num_heads, head_dim = hidden_states.shape
    num_blocks = (seq_len + self.chunk_size - 1) // self.chunk_size
    pad = num_blocks * self.chunk_size - seq_len
    if pad > 0:
      pad_states = torch.zeros(
          (batch_size, pad, num_heads, head_dim),
          dtype=hidden_states.dtype,
          device=hidden_states.device,
      )
      hidden_states = torch.cat([hidden_states, pad_states], dim=1)
    # 4D transpose: (B, num_blocks * chunk_size, H, D) ->
    # (B, H, num_blocks * chunk_size, D)
    hidden_states = hidden_states.transpose(1, 2).contiguous()
    return hidden_states.reshape(
        batch_size, num_heads * num_blocks, self.chunk_size, head_dim
    )

  def _extract_block_context_4d(
      self, hidden_states: torch.Tensor
  ) -> torch.Tensor:
    """Extracts context windows into 4D `(B, H*num_blocks, context_size, D)`."""
    batch_size, seq_len, num_heads, head_dim = hidden_states.shape
    device = hidden_states.device
    dtype = hidden_states.dtype

    num_chunks = (seq_len + self.chunk_size - 1) // self.chunk_size
    num_strips = (self.context_size + self.chunk_size - 1) // self.chunk_size
    required_len = (num_chunks + num_strips - 1) * self.chunk_size
    future_len = max(
        self.max_future_horizon + self.chunk_size - 1,
        required_len - seq_len - self.max_past_horizon,
    )

    past_pad = torch.zeros(
        (batch_size, self.max_past_horizon, num_heads, head_dim),
        dtype=dtype,
        device=device,
    )
    future_pad = torch.zeros(
        (batch_size, future_len, num_heads, head_dim),
        dtype=dtype,
        device=device,
    )
    # 4D transpose first: (B, L_pad, H, D) -> (B, H, L_pad, D)
    padded_4d = (
        torch.cat([past_pad, hidden_states, future_pad], dim=1)
        .transpose(1, 2)
        .contiguous()
    )

    strips = []
    for k in range(num_strips):
      start = k * self.chunk_size
      end = (k + num_chunks) * self.chunk_size
      strip = padded_4d[:, :, start:end, :].reshape(
          batch_size * num_heads, num_chunks, self.chunk_size, head_dim
      )
      strips.append(strip)

    windows = torch.cat(strips, dim=2)[:, :, : self.context_size, :]
    return windows.reshape(
        batch_size, num_heads * num_chunks, self.context_size, head_dim
    )

  def _rel_shift_4d(
      self, x: torch.Tensor, num_blocks: int, block_size: int
  ) -> torch.Tensor:
    """Relative position shift in 4D `(B, H*num_blocks, block_size, pos_len)`."""
    batch_size, heads_times_blocks, _, position_length = x.shape
    context_size = self.context_size
    pad_len = context_size + 1 - position_length
    pad_tensor = torch.zeros(
        (batch_size, heads_times_blocks, block_size, pad_len),
        dtype=x.dtype,
        device=x.device,
    )
    x = torch.cat([x, pad_tensor], dim=-1)
    x = x.view(
        batch_size, heads_times_blocks, block_size * (context_size + 1)
    )
    x = x[:, :, : block_size * context_size]
    return x.view(
        batch_size, heads_times_blocks, block_size, context_size
    )

  def forward(
      self,
      hidden_states: torch.Tensor,
      position_embeddings: torch.Tensor,
      attention_mask: torch.Tensor | None = None,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    batch_size, seq_length, _ = hidden_states.shape
    hidden_shape = (batch_size, seq_length, self.num_heads, self.head_dim)

    query_states = self.q_proj(hidden_states).float().view(hidden_shape)
    key_states = self.k_proj(hidden_states).float().view(hidden_shape)
    value_states = self.v_proj(hidden_states).float().view(hidden_shape)

    query_states = (
        query_states
        * self.q_scale
        * torch.nn.functional.softplus(self.per_dim_scale)
    )
    key_states = key_states * self.k_scale

    num_blocks = (seq_length + self.chunk_size - 1) // self.chunk_size
    queries_4d = self._convert_to_block_4d(query_states)
    keys_4d = self._extract_block_context_4d(key_states)
    values_4d = self._extract_block_context_4d(value_states)

    relative_key_states = self.relative_k_proj(position_embeddings)
    relative_key_states = relative_key_states.view(
        -1, self.num_heads, self.head_dim
    ).to(dtype=queries_4d.dtype)
    # (1, H, head_dim, pos_len)
    rel_k_4d = relative_key_states.permute(1, 2, 0).unsqueeze(0)

    # queries_flat: (B, H, num_blocks * chunk_size, head_dim)
    queries_flat = queries_4d.view(
        batch_size, self.num_heads, num_blocks * self.chunk_size, self.head_dim
    )
    matrix_bd = queries_flat @ rel_k_4d
    matrix_bd = matrix_bd.reshape(
        batch_size, self.num_heads * num_blocks, self.chunk_size, -1
    )
    matrix_bd = self._rel_shift_4d(matrix_bd, num_blocks, self.chunk_size)

    matrix_ac = queries_4d @ keys_4d.transpose(-1, -2)

    attn_weights = matrix_ac + matrix_bd
    attn_weights = attn_weights / self.softcap
    attn_weights = torch.tanh(attn_weights)
    attn_weights = attn_weights * self.softcap

    if attention_mask is not None:
      attn_weights = attn_weights + attention_mask

    attn_weights = torch.nn.functional.softmax(
        attn_weights, dim=-1, dtype=torch.float32
    ).to(values_4d.dtype)
    attn_output = attn_weights @ values_4d
    # (B, H * num_blocks, chunk_size, D) -> (B, H, num_blocks * chunk_size, D)
    attn_output = attn_output.view(
        batch_size, self.num_heads, num_blocks * self.chunk_size, self.head_dim
    )
    # 4D transpose -> (B, num_blocks * chunk_size, H, D)
    attn_output = attn_output.transpose(1, 2).contiguous()
    attn_output = attn_output.reshape(
        batch_size, num_blocks * self.chunk_size, -1
    )
    attn_output = attn_output[:, :seq_length].contiguous()
    attn_output = self.post(attn_output.to(hidden_states.dtype))

    return attn_output, attn_weights


class LiteRTGemma4AudioModel(Gemma4AudioModel):
  """LiteRT Gemma4 Audio Model with 4D additive attention mask for GPU/CPU."""

  def _build_blocked_4d_attention_mask(
      self, output_mask: torch.Tensor, dtype: torch.dtype
  ) -> torch.Tensor:
    batch_size, seq_len = output_mask.shape
    device = output_mask.device

    chunk_size = self.config.attention_chunk_size
    max_past_horizon = self.config.attention_context_left - 1
    max_future_horizon = self.config.attention_context_right
    context_size = chunk_size + max_past_horizon + max_future_horizon

    num_blocks = (seq_len + chunk_size - 1) // chunk_size
    num_strips = (context_size + chunk_size - 1) // chunk_size
    required_len = (num_blocks + num_strips - 1) * chunk_size
    future_len = max(
        (num_blocks * chunk_size - seq_len)
        + max_future_horizon
        + chunk_size
        - 1,
        required_len - seq_len - max_past_horizon,
    )

    past_pad = torch.zeros(
        (batch_size, max_past_horizon), dtype=dtype, device=device
    )
    future_pad = torch.zeros(
        (batch_size, future_len), dtype=dtype, device=device
    )
    padded_key_mask = torch.cat(
        [past_pad, output_mask.to(dtype=dtype), future_pad], dim=1
    )

    mask_strips = []
    for k in range(num_strips):
      start = k * chunk_size
      end = (k + num_blocks) * chunk_size
      mask_strips.append(
          padded_key_mask[:, start:end].reshape(
              batch_size, num_blocks, 1, chunk_size
          )
      )
    key_mask_4d = torch.cat(mask_strips, dim=3)[:, :, :, :context_size]

    block_starts = torch.arange(num_blocks, device=device) * chunk_size
    q_idx = torch.arange(chunk_size, device=device)[:, None]
    c_idx = torch.arange(context_size, device=device)[None, :]
    dist = max_past_horizon + q_idx - c_idx
    left_mask = (dist >= 0) & (dist < max_past_horizon)
    right_mask = (dist < 0) & (-dist < max_future_horizon)
    window_mask = (left_mask | right_mask).to(dtype=dtype)[None, None, :, :]

    q_global_idx = (
        block_starts[:, None]
        + torch.arange(chunk_size, device=device)[None, :]
    )
    q_valid_4d = (q_global_idx < seq_len).to(dtype=dtype)[None, :, :, None]

    static_mask_4d = window_mask * q_valid_4d
    valid_mask_4d = key_mask_4d * static_mask_4d
    valid_mask_4d = torch.cat(
        [valid_mask_4d] * self.config.num_attention_heads, dim=1
    )
    return (1.0 - valid_mask_4d) * self.config.attention_invalid_logits_value

  def forward(
      self,
      input_features: torch.Tensor,
      attention_mask: torch.Tensor | None = None,
      **kwargs,
  ):
    hidden_states, output_mask = self.subsample_conv_projection(
        input_features, attention_mask
    )
    position_embeddings = self.rel_pos_enc(hidden_states)

    if output_mask is None:
      output_mask = torch.ones(
          hidden_states.shape[:2],
          dtype=hidden_states.dtype,
          device=hidden_states.device,
      )
    attention_mask_4d = self._build_blocked_4d_attention_mask(
        output_mask, dtype=hidden_states.dtype
    )

    for encoder_layer in self.layers[: self.config.num_hidden_layers]:
      hidden_states = encoder_layer(
          hidden_states,
          attention_mask=attention_mask_4d,
          position_embeddings=position_embeddings,
          **kwargs,
      )

    hidden_states = self.output_proj(hidden_states)
    return modeling_gemma4.Gemma4AudioModelOutput(
        last_hidden_state=hidden_states,
        attention_mask=output_mask > 0.5,
    )


# pytype: disable=import-error
@patches_lib.register_patch(["gemma4", "gemma4_text"])
@contextlib.contextmanager
def gemma4_litert_patch():
  """Gemma4 patch."""
  print("Gemma4 patch applied.")
  from transformers.models import gemma4 as gemma4_pkg  # pylint: disable=g-import-not-at-top
  from transformers.models.gemma4 import modeling_gemma4  # pylint: disable=g-import-not-at-top

  replacements = {
      "Gemma4RMSNorm": Gemma4RMSNorm,
      "Gemma4VisionEncoder": LiteRTGemma4VisionEncoder,
      "Gemma4VisionPatchEmbedder": LiteRTGemma4VisionPatchEmbedder,
      "Gemma4VisionPooler": LiteRTGemma4VisionPooler,
      "Gemma4TextModel": LiteRTGemma4TextModel,
      "Gemma4TextRouter": LiteRTGemma4TextRouter,
      "Gemma4AudioSubSampleConvProjectionLayer": (
          LiteRTGemma4AudioSubSampleConvProjectionLayer
      ),
      "Gemma4AudioAttention": LiteRTGemma4AudioAttention,
      "Gemma4AudioModel": LiteRTGemma4AudioModel,
  }
  originals = {name: getattr(modeling_gemma4, name) for name in replacements}
  for name, cls in replacements.items():
    setattr(modeling_gemma4, name, cls)
    if name in gemma4_pkg.__dict__:
      setattr(gemma4_pkg, name, cls)
    if name in transformers.__dict__:
      setattr(transformers, name, cls)

  try:
    yield
  finally:
    for name, cls in originals.items():
      setattr(modeling_gemma4, name, cls)
      if name in gemma4_pkg.__dict__:
        setattr(gemma4_pkg, name, cls)
      if name in transformers.__dict__:
        setattr(transformers, name, cls)


# pytype: enable=import-error
