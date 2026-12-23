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
"""Patches for OLMo 3 (`olmo3`).

OLMo 3 differs from Llama-style decoders in three ways handled here:
- QK-norm (`q_norm` / `k_norm`) runs over the full projection
  (`num_heads * head_dim`) before the head split, so the per-head
  `odml.qkv_norm_rope` composite does not apply.
- Attention layers carry `attention_type` (`sliding_attention` /
  `full_attention`); `FusedOlmo3Attention` exposes it as `layer_type` so
  `core/attention.py` routes sliding layers to the ring-buffer cache.
- RoPE is configured per layer type (`default` on sliding layers, `yarn` on
  full layers). `odml.rope` carries a single theta, so only `default` layers
  use the composite while scaled layers keep the exact Hugging Face cos/sin
  rotation.
"""

from __future__ import annotations

import contextlib
from typing import Any, TYPE_CHECKING

from litert_torch.generative.export_hf.core import fused_linear
from litert_torch.generative.export_hf.experimental.composites import rope as rope_composite
from litert_torch.generative.export_hf.experimental.composites import swiglu as swiglu_composite
from litert_torch.generative.export_hf.model_ext import patches as patches_lib
from litert_torch.generative.layers import normalization
import torch
from torch import nn

if TYPE_CHECKING:
  from transformers.models.olmo3 import modeling_olmo3  # pylint: disable=g-import-not-at-top

MODEL_TYPES = ("olmo3",)


def layer_rope_params(config: Any, layer_type: str) -> dict[str, Any]:
  """Returns the RoPE parameters of `layer_type` (`rope_parameters` dict)."""
  params = getattr(config, "rope_parameters", None) or {}
  if layer_type in params and isinstance(params[layer_type], dict):
    return dict(params[layer_type])
  if isinstance(params, dict) and "rope_type" in params:
    return dict(params)
  return {
      "rope_type": "default",
      "rope_theta": float(getattr(config, "rope_theta", 10000.0)),
  }


def uses_rope_composite_for(config: Any, layer_type: str) -> bool:
  """Whether `odml.rope` (single theta, no scaling) is exact for the layer."""
  params = layer_rope_params(config, layer_type)
  return params.get("rope_type", "default") == "default" and params.get(
      "factor"
  ) in (None, 1.0)


class Olmo3RMSNorm(nn.Module):
  """RMSNorm with the HLFB `odml.rms_norm` composite."""

  def __init__(self, hidden_size: int, eps: float = 1e-6):
    super().__init__()
    self.weight = nn.Parameter(torch.ones(hidden_size))
    self.variance_epsilon = eps
    self.hidden_size = hidden_size

  def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    original_dtype = hidden_states.dtype
    hidden_states = hidden_states.to(torch.float32)
    return normalization.rms_norm_with_hlfb(
        hidden_states,
        self.weight,
        self.variance_epsilon,
        torch.ones(
            (self.hidden_size,),
            dtype=torch.float32,
            device=hidden_states.device,
        ),
    ).to(original_dtype)

  def extra_repr(self) -> str:
    return f"{self.hidden_size}, eps={self.variance_epsilon}"


class FusedOlmo3MLP(nn.Module):
  """Fused Gate-Up MLP layer for OLMo 3."""

  def __init__(
      self,
      original_mlp: modeling_olmo3.Olmo3MLP,
      use_swiglu_composite: bool = False,
  ):
    super().__init__()
    self.act_fn = original_mlp.act_fn
    self.down_proj = original_mlp.down_proj
    self.use_swiglu_composite = use_swiglu_composite
    self.gate_size = original_mlp.gate_proj.out_features
    self.gate_up_proj = fused_linear.fuse_linear_modules(
        {
            "gate_proj": original_mlp.gate_proj,
            "up_proj": original_mlp.up_proj,
        },
        fused_name="gate_up_proj",
        disable_flags=fused_linear.FUSE_GATE_UP_FLAGS,
    )

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    gate_up = self.gate_up_proj(x)
    if self.use_swiglu_composite:
      return self.down_proj(
          swiglu_composite.apply_swiglu(gate_up, gate_size=self.gate_size)
      )
    gate, up = gate_up.split(
        [self.gate_size, gate_up.shape[-1] - self.gate_size], dim=-1
    )
    return self.down_proj(self.act_fn(gate) * up)


class FusedOlmo3Attention(nn.Module):
  """Fused QKV attention layer for OLMo 3."""

  def __init__(
      self,
      original_attn: modeling_olmo3.Olmo3Attention,
      fuse_qkv: bool = True,
      use_rope_composite: bool = False,
  ):
    super().__init__()
    cfg = original_attn.config
    self.config = cfg
    self.layer_idx = original_attn.layer_idx
    self.head_dim = original_attn.head_dim
    self.num_heads = int(cfg.num_attention_heads)
    self.num_key_value_heads = int(
        cfg.num_key_value_heads
        if cfg.num_key_value_heads is not None
        else cfg.num_attention_heads
    )
    self.num_key_value_groups = original_attn.num_key_value_groups
    self.attention_dropout = original_attn.attention_dropout
    self.scaling = original_attn.scaling
    self.is_causal = True
    # `core/attention.py` routes sliding layers via `layer_type` / `is_sliding`.
    self.layer_type = original_attn.attention_type
    self.attention_type = original_attn.attention_type
    self.is_sliding = self.layer_type == "sliding_attention"
    self.sliding_window = original_attn.sliding_window
    self.rope_theta = float(
        layer_rope_params(cfg, self.layer_type).get("rope_theta", 10000.0)
    )
    self.fuse_qkv = fuse_qkv
    self.use_rope_composite = bool(
        use_rope_composite and uses_rope_composite_for(cfg, self.layer_type)
    )
    self.q_size = self.num_heads * self.head_dim
    self.kv_size = self.num_key_value_heads * self.head_dim
    self.o_proj = original_attn.o_proj
    self.q_norm = original_attn.q_norm
    self.k_norm = original_attn.k_norm

    if fuse_qkv:
      self.qkv_proj = fused_linear.fuse_linear_modules(
          {
              "q_proj": original_attn.q_proj,
              "k_proj": original_attn.k_proj,
              "v_proj": original_attn.v_proj,
          },
          fused_name="qkv_proj",
          disable_flags=fused_linear.FUSE_QKV_FLAGS,
      )
    else:
      self.q_proj = original_attn.q_proj
      self.k_proj = original_attn.k_proj
      self.v_proj = original_attn.v_proj

  def forward(
      self,
      hidden_states: torch.Tensor,
      position_embeddings: Any = None,
      attention_mask: Any = None,
      past_key_values: Any = None,
      **kwargs,
  ):
    from transformers.models.olmo3 import modeling_olmo3  # pylint: disable=g-import-not-at-top

    past_key_values = patches_lib.resolve_cache(past_key_values, kwargs)
    input_shape = hidden_states.shape[:-1]
    if self.fuse_qkv:
      qkv = self.qkv_proj(hidden_states)
      q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
    else:
      q = self.q_proj(hidden_states)
      k = self.k_proj(hidden_states)
      v = self.v_proj(hidden_states)

    # Full-width QK-norm over all heads before the head split.
    q = self.q_norm(q)
    k = self.k_norm(k)
    query_states = q.view(
        *input_shape, self.num_heads, self.head_dim
    ).transpose(1, 2)
    key_states = k.view(
        *input_shape, self.num_key_value_heads, self.head_dim
    ).transpose(1, 2)
    value_states = v.view(
        *input_shape, self.num_key_value_heads, self.head_dim
    ).transpose(1, 2)

    if self.use_rope_composite:
      position_ids = kwargs.get("position_ids")
      if position_ids is None:
        position_ids = torch.arange(
            input_shape[-1], device=hidden_states.device
        ).unsqueeze(0)
      query_states = rope_composite.apply_mldrift_compatible_rope(
          query_states,
          position_ids,
          base=self.rope_theta,
          head_dim=self.head_dim,
      )
      key_states = rope_composite.apply_mldrift_compatible_rope(
          key_states,
          position_ids,
          base=self.rope_theta,
          head_dim=self.head_dim,
      )
    else:
      cos, sin = position_embeddings
      query_states, key_states = modeling_olmo3.apply_rotary_pos_emb(
          query_states, key_states, cos, sin
      )

    if past_key_values is not None:
      key_states, value_states = past_key_values.update(
          key_states, value_states, self.layer_idx
      )

    attention_interface = modeling_olmo3.ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation,  # pylint: disable=protected-access
        modeling_olmo3.eager_attention_forward,
    )
    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=self.attention_dropout if self.training else 0.0,
        scaling=self.scaling,
        sliding_window=self.sliding_window,
        past_key_value=past_key_values,
        **kwargs,
    )
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    return self.o_proj(attn_output), attn_weights


@patches_lib.register_patch(list(MODEL_TYPES))
@contextlib.contextmanager
def olmo3_litert_patch():
  """Swaps `Olmo3RMSNorm` for the HLFB composite version at load time."""
  from transformers.models.olmo3 import modeling_olmo3  # pylint: disable=g-import-not-at-top

  original_norm = modeling_olmo3.Olmo3RMSNorm
  modeling_olmo3.Olmo3RMSNorm = Olmo3RMSNorm  # pyrefly: ignore[bad-assignment]
  try:
    yield
  finally:
    modeling_olmo3.Olmo3RMSNorm = original_norm


@patches_lib.register_model_patch(list(MODEL_TYPES))
@contextlib.contextmanager
def patch_olmo3_model(model: nn.Module, export_config: Any):
  """Trace-time model patch for OLMo 3 export."""
  from transformers.models.olmo3 import modeling_olmo3  # pylint: disable=g-import-not-at-top

  fuse_gate_up = bool(getattr(export_config, "fuse_gate_up", False))
  fuse_qkv = bool(getattr(export_config, "fuse_qkv", False))
  use_rope = bool(getattr(export_config, "use_rope_composite", False))
  use_swiglu = bool(getattr(export_config, "use_swiglu_composite", False))

  replaced: list[tuple[nn.Module, str, nn.Module]] = []

  def _replace(module: nn.Module) -> None:
    for child_name, child in module.named_children():
      if (fuse_gate_up or use_swiglu) and isinstance(
          child, modeling_olmo3.Olmo3MLP
      ):
        setattr(
            module,
            child_name,
            FusedOlmo3MLP(child, use_swiglu_composite=use_swiglu),
        )
        replaced.append((module, child_name, child))
      elif isinstance(child, modeling_olmo3.Olmo3Attention) and (
          fuse_qkv
          or use_rope
          or getattr(export_config, "apply_gpu_composites", False)
          or getattr(export_config, "use_sdpa_composite", False)
      ):
        setattr(
            module,
            child_name,
            FusedOlmo3Attention(
                child, fuse_qkv=fuse_qkv, use_rope_composite=use_rope
            ),
        )
        replaced.append((module, child_name, child))
      else:
        _replace(child)

  try:
    _replace(model)
    yield
  finally:
    for module, name, original in reversed(replaced):
      setattr(module, name, original)
