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
"""Patches for MiniCPM5 MoE (`minicpm5_moe`)."""

from __future__ import annotations

import contextlib
import types
from typing import Any, TYPE_CHECKING

from litert_torch.generative.export_hf.core import fused_linear
from litert_torch.generative.export_hf.experimental.composites import rope as rope_composite
from litert_torch.generative.export_hf.experimental.composites import swiglu as swiglu_composite
from litert_torch.generative.export_hf.model_ext import patches as patches_lib
from litert_torch.generative.export_hf.model_ext.nemotron_h import patch as nemotron_h_patch
from litert_torch.generative.layers import moe
from litert_torch.generative.layers import normalization
import torch
from torch import nn

if TYPE_CHECKING:
  from transformers.models.minicpm5_moe import modeling_minicpm5_moe  # pylint: disable=g-import-not-at-top

MODEL_TYPES = ("minicpm5_moe",)


def deinterleave_q_gate(
    weight: torch.Tensor, num_heads: int, head_dim: int
) -> tuple[torch.Tensor, torch.Tensor]:
  """Splits per-head interleaved `[q | gate]` rows into `(q, gate)`."""
  q_size = num_heads * head_dim
  raw = weight.view(num_heads, 2, head_dim, -1)
  return (
      raw[:, 0, :, :].reshape(q_size, -1).contiguous(),
      raw[:, 1, :, :].reshape(q_size, -1).contiguous(),
  )


def build_qkvg(
    q_gate: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    num_heads: int,
    head_dim: int,
) -> torch.Tensor:
  """Builds the fused `[Q, K, V, Gate]` rows from checkpoint tensors."""
  q, gate = deinterleave_q_gate(q_gate, num_heads, head_dim)
  return torch.cat([q, k, v, gate], dim=0).contiguous()


class MiniCPM5MoeRMSNorm(nn.Module):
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


class FusedMiniCPM5MoeMLP(nn.Module):
  """Fused Gate-Up MLP layer for MiniCPM5 MoE."""

  def __init__(
      self,
      original_mlp: modeling_minicpm5_moe.MiniCPM5MoeMLP,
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


class FusedMiniCPM5MoeAttention(nn.Module):
  """Fused `[Q, K, V, Gate]` attention layer for MiniCPM5 MoE."""

  def __init__(
      self,
      original_attn: modeling_minicpm5_moe.MiniCPM5MoeAttention,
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
    self.rope_theta = float(
        (getattr(cfg, "rope_parameters", None) or {}).get(
            "rope_theta", getattr(cfg, "rope_theta", 10000.0)
        )
    )
    self.fuse_qkv = fuse_qkv
    self.use_rope_composite = use_rope_composite
    self.q_size = self.num_heads * self.head_dim
    self.kv_size = self.num_key_value_heads * self.head_dim
    self.o_proj = original_attn.o_proj

    if fuse_qkv:
      if original_attn.q_gate_proj.bias is not None:
        raise NotImplementedError("MiniCPM5 MoE attention bias is unsupported.")
      fused_linear.check_float_linears(
          {
              "q_gate_proj": original_attn.q_gate_proj,
              "k_proj": original_attn.k_proj,
              "v_proj": original_attn.v_proj,
          },
          fused_name="qkvg_proj",
          disable_flags=fused_linear.FUSE_QKV_FLAGS,
      )
      q_gate_w = original_attn.q_gate_proj.weight
      self.qkvg_proj = nn.Linear(
          q_gate_w.shape[1],
          2 * self.q_size + 2 * self.kv_size,
          bias=False,
          device=q_gate_w.device,
          dtype=q_gate_w.dtype,
      )
      if not q_gate_w.is_meta:
        with torch.no_grad():
          self.qkvg_proj.weight.copy_(
              build_qkvg(
                  q_gate_w,
                  original_attn.k_proj.weight,
                  original_attn.v_proj.weight,
                  self.num_heads,
                  self.head_dim,
              )
          )
    else:
      self.q_gate_proj = original_attn.q_gate_proj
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
    from transformers.models.minicpm5_moe import modeling_minicpm5_moe  # pylint: disable=g-import-not-at-top

    past_key_values = patches_lib.resolve_cache(past_key_values, kwargs)
    input_shape = hidden_states.shape[:-1]
    if self.fuse_qkv:
      qkvg = self.qkvg_proj(hidden_states)
      q, k, v, gate = qkvg.split(
          [self.q_size, self.kv_size, self.kv_size, self.q_size], dim=-1
      )
      query_states = q.view(*input_shape, self.num_heads, self.head_dim)
    else:
      q_gate = self.q_gate_proj(hidden_states).view(
          *input_shape, self.num_heads, 2 * self.head_dim
      )
      query_states, gate = q_gate.chunk(2, dim=-1)
      gate = gate.reshape(*input_shape, self.q_size)
      k = self.k_proj(hidden_states)
      v = self.v_proj(hidden_states)

    query_states = query_states.transpose(1, 2)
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
      query_states, key_states = modeling_minicpm5_moe.apply_rotary_pos_emb(
          query_states, key_states, cos, sin
      )

    if past_key_values is not None:
      key_states, value_states = past_key_values.update(
          key_states, value_states, self.layer_idx
      )

    attention_interface = modeling_minicpm5_moe.ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation,  # pylint: disable=protected-access
        modeling_minicpm5_moe.eager_attention_forward,
    )
    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=self.attention_dropout if self.training else 0.0,
        scaling=self.scaling,
        past_key_value=past_key_values,
        **kwargs,
    )
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = attn_output * torch.sigmoid(gate)
    return self.o_proj(attn_output), attn_weights


@patches_lib.register_patch(list(MODEL_TYPES))
@contextlib.contextmanager
def minicpm5_moe_litert_patch():
  """Swaps `MiniCPM5MoeRMSNorm` for the HLFB composite version at load time."""
  from transformers.models.minicpm5_moe import modeling_minicpm5_moe  # pylint: disable=g-import-not-at-top

  original_norm = modeling_minicpm5_moe.MiniCPM5MoeRMSNorm
  modeling_minicpm5_moe.MiniCPM5MoeRMSNorm = MiniCPM5MoeRMSNorm  # pyrefly: ignore[bad-assignment]
  try:
    yield
  finally:
    modeling_minicpm5_moe.MiniCPM5MoeRMSNorm = original_norm


@patches_lib.register_model_patch(list(MODEL_TYPES))
@contextlib.contextmanager
def patch_minicpm5_moe_model(model: nn.Module, export_config: Any):
  """Trace-time model patch for MiniCPM5 MoE export."""
  from transformers.models.minicpm5_moe import modeling_minicpm5_moe  # pylint: disable=g-import-not-at-top

  fuse_gate_up = bool(getattr(export_config, "fuse_gate_up", False))
  fuse_qkv = bool(getattr(export_config, "fuse_qkv", False))
  use_rope = bool(getattr(export_config, "use_rope_composite", False))
  use_swiglu = bool(getattr(export_config, "use_swiglu_composite", False))

  routers = [
      m
      for m in model.modules()
      if isinstance(m, modeling_minicpm5_moe.MiniCPM5MoeTopkRouter)
  ]
  if any(
      getattr(r, "num_group", getattr(r, "n_group", 1)) != 1 for r in routers
  ):
    raise NotImplementedError(
        "MiniCPM5 MoE routers with n_group > 1 are not supported."
    )

  replaced: list[tuple[nn.Module, str, nn.Module]] = []
  patched_routers: list[nn.Module] = []
  patched_experts: list[nn.Module] = []

  def _replace(module: nn.Module) -> None:
    for child_name, child in module.named_children():
      if (fuse_gate_up or use_swiglu) and isinstance(
          child, modeling_minicpm5_moe.MiniCPM5MoeMLP
      ):
        setattr(
            module,
            child_name,
            FusedMiniCPM5MoeMLP(child, use_swiglu_composite=use_swiglu),
        )
        replaced.append((module, child_name, child))
      elif (fuse_qkv or use_rope) and isinstance(
          child, modeling_minicpm5_moe.MiniCPM5MoeAttention
      ):
        setattr(
            module,
            child_name,
            FusedMiniCPM5MoeAttention(
                child, fuse_qkv=fuse_qkv, use_rope_composite=use_rope
            ),
        )
        replaced.append((module, child_name, child))
      else:
        _replace(child)

  use_sequential_moe = bool(
      getattr(export_config, "split_cache", False)
      or getattr(export_config, "moe_exports_implementation", None)
      == "litert_moe_sequential"
  )
  if use_sequential_moe:
    experts = []
  else:
    experts = [
        m
        for m in model.modules()
        if isinstance(m, modeling_minicpm5_moe.MiniCPM5MoeExperts)
    ]

  try:
    _replace(model)
    for router in routers:
      router.forward = types.MethodType(
          nemotron_h_patch.topk_router_forward, router
      )
      patched_routers.append(router)
    for expert in experts:
      expert.forward = types.MethodType(moe.litert_moe_experts_forward, expert)
      patched_experts.append(expert)
    yield
  finally:
    for expert in reversed(patched_experts):
      del expert.forward
    for router in reversed(patched_routers):
      del router.forward
    for module, name, original in reversed(replaced):
      setattr(module, name, original)
