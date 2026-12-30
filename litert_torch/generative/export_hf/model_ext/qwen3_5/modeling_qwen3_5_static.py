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

"""Reauthored Qwen3.5 PyTorch model with static shapes aligned to LiteRT-LM inference schema.

Features:
- Stateless functional design (`use_cache=True` equivalent).
- Explicit state passing: both `prefill` and `decode` static shape graphs take
identical state tensors in shape and order.
- Supports chunked prefill (e.g. 2 x 128 tokens) with right padding cleanly
handled so `conv_state`, `recurrent_state`, and `kv_cache` reflect only valid
tokens.
"""

import copy
import inspect
from typing import Any, Dict, List, Optional, Tuple, Union
from litert_torch.generative.export_hf.experimental.composites import short_conv as short_conv_composite
from litert_torch.generative.export_hf.model_ext import patches as patches_lib
from litert_torch.generative.export_hf.model_ext.qwen3_5 import gated_delta_rule
from litert_torch.generative.layers import normalization
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Qwen3_5Config
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Attention
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextRotaryEmbedding
from transformers.models.qwen3_5.modular_qwen3_5 import Qwen3_5MLP
from transformers.models.qwen3_5.modular_qwen3_5 import Qwen3_5RMSNorm
from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe

_QWEN3_5_ATTN_CACHE_KWARG = (
    "cache"
    if "cache" in inspect.signature(Qwen3_5Attention.forward).parameters
    else "past_key_values"
)


def _unwrap_config(config: Any) -> Any:
  if (
      hasattr(config, "text_config")
      and config.text_config is not None
      and not isinstance(config.text_config, dict)
  ):
    return config.text_config
  return config


def l2norm(
    x: torch.Tensor,
    dim: int = -1,
    eps: float = 1e-6,
    scale: float = 1.0,
) -> torch.Tensor:
  """Aligns with l2norm in FLA / Qwen3.5 linear attention using fused odml.rms_norm."""
  if dim != -1 and dim != x.ndim - 1:
    inv_norm = torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
    return x * (inv_norm * scale)
  head_dim = x.shape[-1]
  weight = torch.full(
      (head_dim,),
      scale / (head_dim**0.5),
      dtype=x.dtype,
      device=x.device,
  )
  ones = torch.ones((head_dim,), dtype=x.dtype, device=x.device)
  return normalization.rms_norm_with_hlfb(
      x,
      weight,
      eps / head_dim,
      ones,
  )


def stable_softplus(x: torch.Tensor) -> torch.Tensor:
  """Computes softplus(x) = log(1 + exp(x)) without overflow.

  log1p(exp(x)) overflows to inf in fp16 once x exceeds ~11.09, and GPU
  delegates run the exported graph in fp16. relu(x) + log1p(exp(-|x|)) is the
  same function and stays finite for every input.

  Args:
    x: Input tensor.

  Returns:
    softplus(x), with the same dtype as `x`.
  """
  return torch.relu(x) + torch.log1p(torch.exp(-x.abs()))


class Qwen3_5RMSNormGated(nn.Module):  # pylint: disable=invalid-name
  """Fused gated RMSNorm Layer for Qwen3.5 GatedDeltaNet."""

  def __init__(self, hidden_size: int, eps: float = 1e-6):
    super().__init__()
    self.weight = nn.Parameter(torch.ones(hidden_size))
    self.variance_epsilon = eps
    self.hidden_size = hidden_size

  def forward(
      self, hidden_states: torch.Tensor, gate: torch.Tensor
  ) -> torch.Tensor:
    normed = normalization.rms_norm_with_hlfb(
        hidden_states,
        self.weight,
        self.variance_epsilon,
        torch.ones(
            (self.hidden_size,),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        ),
    )
    return normed * F.silu(gate)

  def extra_repr(self) -> str:
    return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


def apply_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
  """Applies RoPE."""
  cos = cos.unsqueeze(1)
  sin = sin.unsqueeze(1)
  rotary_dim = cos.shape[-1]
  q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
  k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]

  def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)

  q_rot = (q_rot * cos) + (rotate_half(q_rot) * sin)
  k_rot = (k_rot * cos) + (rotate_half(k_rot) * sin)
  return torch.cat([q_rot, q_pass], dim=-1), torch.cat([k_rot, k_pass], dim=-1)


class Qwen3_5StaticGatedDeltaNet(nn.Module):
  """Static shape functional linear attention (`GatedDeltaNet`) module."""

  def __init__(
      self,
      hidden_size: int,
      num_v_heads: int,
      num_k_heads: int,
      head_k_dim: int,
      head_v_dim: int,
      conv_kernel_size: int = 4,
      rms_norm_eps: float = 1e-6,
      layer_idx: int = 0,
      use_fused_gdn: bool = True,
      gdn_mode: int = 0,
      use_fp32: bool = True,
      use_short_conv_composite: bool = True,
      use_fused_gdn_block: bool = True,
  ):
    super().__init__()
    self.layer_idx = layer_idx
    self.hidden_size = hidden_size
    self.num_v_heads = num_v_heads
    self.num_k_heads = num_k_heads
    self.head_k_dim = head_k_dim
    self.head_v_dim = head_v_dim
    self.key_dim = head_k_dim * num_k_heads
    self.value_dim = head_v_dim * num_v_heads
    self.conv_kernel_size = conv_kernel_size
    self.conv_dim = self.key_dim * 2 + self.value_dim

    self.conv1d = nn.Conv1d(
        in_channels=self.conv_dim,
        out_channels=self.conv_dim,
        bias=False,
        kernel_size=conv_kernel_size,
        groups=self.conv_dim,
        padding=conv_kernel_size - 1,
    )
    self.dt_bias = nn.Parameter(torch.ones(num_v_heads))
    A = torch.empty(num_v_heads).uniform_(0, 16)
    self.A_log = nn.Parameter(torch.log(A))
    self.norm = Qwen3_5RMSNormGated(head_v_dim, eps=rms_norm_eps)
    self.rms_norm_eps = float(rms_norm_eps)
    self.use_fused_gdn = use_fused_gdn
    self.gdn_mode = gdn_mode
    self.use_fp32 = use_fp32
    self.use_short_conv_composite = use_short_conv_composite
    # Prefill and decode emit the post-conv GatedDeltaNet block as one
    # `odml.gated_delta_block` composite, see `_forward_fused_block`.
    self.use_fused_gdn_block = use_fused_gdn_block
    self.out_proj = nn.Linear(self.value_dim, hidden_size, bias=False)

    self.in_proj_qkv = nn.Linear(hidden_size, self.conv_dim, bias=False)
    self.in_proj_z = nn.Linear(hidden_size, self.value_dim, bias=False)
    self.in_proj_b = nn.Linear(hidden_size, num_v_heads, bias=False)
    self.in_proj_a = nn.Linear(hidden_size, num_v_heads, bias=False)
    # Optional fused [z | b | a] projection, see `fuse_zba_projections`.
    self.in_proj_zba: Optional[nn.Linear] = None

  def fuse_zba_projections(self) -> None:
    """Fuses `in_proj_z`, `in_proj_b` and `in_proj_a` into `in_proj_zba`.

    On GPU, one matmul over the stacked weights followed by a split decodes
    faster than three separate matmuls, two of which have only `num_v_heads`
    rows. `in_proj_qkv` stays separate: splitting its rows off a fused output
    copies the largest activation, which slows down prefill. Call after the
    weights are loaded.
    """
    weight = torch.cat(
        [self.in_proj_z.weight, self.in_proj_b.weight, self.in_proj_a.weight],
        dim=0,
    )
    fused = nn.Linear(
        self.hidden_size,
        weight.shape[0],
        bias=False,
        device=weight.device,
        dtype=weight.dtype,
    )
    fused.weight = nn.Parameter(weight)
    self.in_proj_zba = fused

  def _forward_from_projections(
      self,
      mixed_qkv: torch.Tensor,
      z: torch.Tensor,
      b: torch.Tensor,
      a: torch.Tensor,
      conv_state: torch.Tensor,
      recurrent_state: torch.Tensor,
      valid_mask: Optional[torch.Tensor] = None,
  ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Applies causal short conv, L2 norm, GDN recurrence, and gated RMSNorm."""
    batch_size, seq_len, _ = mixed_qkv.shape
    has_valid_mask = valid_mask is not None and valid_mask.numel() > 0

    valid_len: Optional[torch.Tensor] = None
    num_valid_tokens: Optional[torch.Tensor] = None
    if seq_len > 1 and has_valid_mask:
      assert valid_mask is not None
      num_real = valid_mask[0].to(torch.float32).sum().to(torch.int32)
      num_valid_tokens = num_real.reshape(1)
      valid_len = (
          num_valid_tokens
          if batch_size == 1
          else valid_mask.to(torch.float32).sum(dim=-1).to(torch.int32)
      )

    # Right padding is excluded by `num_valid_tokens` (the conv state is taken
    # at the last valid token) and by `valid_len` (the recurrence stops there
    # and zeroes the padded outputs), and nothing reads the padded outputs. So
    # the padded inputs only need to be zeroed without `valid_len`, or for the
    # chunked decomposition (`gdn_mode=1` without the fused op), which takes
    # neither.
    zero_padded_inputs = has_valid_mask and (
        valid_len is None
        or (not getattr(self, "use_fused_gdn", True) and self.gdn_mode == 1)
    )

    # 1. Causal 1D Conv with static conv_state
    if zero_padded_inputs:
      assert valid_mask is not None
      mixed_qkv = mixed_qkv * valid_mask.view(batch_size, seq_len, 1).to(
          mixed_qkv.dtype
      )

    if batch_size == 1 and getattr(self, "use_short_conv_composite", True):
      conv_out, new_conv_state = short_conv_composite.apply_short_conv_step(
          in_proj_out=mixed_qkv,
          conv_state=conv_state,
          conv_weight=self.conv1d.weight,
          conv_bias=self.conv1d.bias,
          num_valid_tokens=num_valid_tokens,
          conv_L_cache=self.conv_kernel_size,
          is_gated=False,
          use_silu=True,
      )
    else:
      conv_out, new_conv_state = short_conv_composite.short_conv(
          in_proj_out=mixed_qkv,
          conv_state=conv_state,
          conv_weight=self.conv1d.weight,
          conv_bias=self.conv1d.bias,
          num_valid_tokens=num_valid_tokens,
          is_gated=False,
          use_silu=True,
      )

    query, key, value = torch.split(
        conv_out, [self.key_dim, self.key_dim, self.value_dim], dim=-1
    )
    query = query.reshape(batch_size, seq_len, -1, self.head_k_dim)
    key = key.reshape(batch_size, seq_len, -1, self.head_k_dim)
    value = value.reshape(batch_size, seq_len, -1, self.head_v_dim)

    beta = b.sigmoid()
    act_dtype = torch.float32 if self.use_fp32 else mixed_qkv.dtype
    a_val = a.to(act_dtype) + self.dt_bias.to(act_dtype)
    # Qwen3.5-2B/4B reach a_val ~30 in layer 0; log1p(exp(a_val)) would
    # overflow when a GPU delegate runs this in fp16 and turn g into -inf/NaN.
    g = -self.A_log.to(act_dtype).exp() * stable_softplus(a_val)

    if zero_padded_inputs:
      assert valid_mask is not None
      vm_4d = valid_mask.view(batch_size, seq_len, 1, 1).to(query.dtype)
      vm_3d = valid_mask.view(batch_size, seq_len, 1).to(query.dtype)
      query = query * vm_4d
      key = key * vm_4d
      value = value * vm_4d
      beta = beta * vm_3d
      g = g * vm_3d

    # 2. L2 normalize query (with folded 1/sqrt(head_k_dim) scale) and key
    query = l2norm(
        query,
        dim=-1,
        eps=self.rms_norm_eps,
        scale=1.0 / (self.head_k_dim**0.5),
    )
    key = l2norm(key, dim=-1, eps=self.rms_norm_eps)

    # 3. Core Gated Delta Rule update
    core_attn_out, new_recurrent_state = (
        gated_delta_rule.apply_gated_delta_rule(
            query,
            key,
            value,
            beta,
            g,
            recurrent_state,
            valid_mask=valid_mask,
            valid_len=valid_len,
            use_fused_gdn=getattr(self, "use_fused_gdn", True),
            gdn_mode=self.gdn_mode,
            use_fp32=self.use_fp32,
        )
    )

    core_attn_out = (
        core_attn_out.transpose(1, 2).contiguous().to(mixed_qkv.dtype)
    )
    new_recurrent_state = new_recurrent_state.to(torch.float32)

    z_reshaped = z.reshape(
        batch_size, seq_len, self.num_v_heads, self.head_v_dim
    )
    core_attn_out = self.norm(core_attn_out, z_reshaped).reshape(
        batch_size, seq_len, -1
    )
    return core_attn_out, new_conv_state, new_recurrent_state

  def _use_fused_gdn_block(self, mixed_qkv: torch.Tensor) -> bool:
    """Whether to emit the post-conv block as one `odml.gated_delta_block`."""
    return (
        mixed_qkv.shape[0] == 1
        and self.in_proj_zba is not None
        and getattr(self, "use_fused_gdn_block", False)
        and getattr(self, "use_fused_gdn", True)
        and getattr(self, "use_short_conv_composite", True)
    )

  def _forward_fused_block(
      self,
      mixed_qkv: torch.Tensor,
      zba: torch.Tensor,
      conv_state: torch.Tensor,
      recurrent_state: torch.Tensor,
      valid_mask: Optional[torch.Tensor] = None,
  ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prefill or decode with `odml.short_conv_step` + `odml.gated_delta_block`.

    Same math as `_forward_from_projections`. Everything between the short conv
    and `out_proj` (q/k/v and z/b/a splits, gates, masks, L2 norms, recurrence,
    and gated RMSNorm) is emitted as a single `odml.gated_delta_block`
    composite.

    Args:
      mixed_qkv: `in_proj_qkv` output [1, seq_len, conv_dim].
      zba: `in_proj_zba` output [1, seq_len, value_dim + 2 * num_v_heads].
      conv_state: [1, conv_kernel_size - 1, conv_dim].
      recurrent_state: [1, num_v_heads, head_k_dim, head_v_dim], float32.
      valid_mask: Optional [1, seq_len] mask; prefill pads on the right.

    Returns:
      The gated, normalized output [1, seq_len, value_dim], the new conv state,
      and the new recurrent state.
    """
    batch_size, seq_len, _ = mixed_qkv.shape
    token_mask: Optional[torch.Tensor] = None
    num_valid_tokens: Optional[torch.Tensor] = None
    if valid_mask is not None and valid_mask.numel() > 0:
      mask = valid_mask.view(batch_size, seq_len).to(mixed_qkv.dtype)
      token_mask = mask
      if seq_len > 1:
        # The short conv takes its new state at the last valid token, and
        # `odml.gated_delta_block` masks the padded tokens out.
        num_valid_tokens = (
            valid_mask[0].to(torch.float32).sum().to(torch.int32).reshape(1)
        )
      else:
        mixed_qkv = mixed_qkv * mask.unsqueeze(-1)
    conv_out, new_conv_state = short_conv_composite.apply_short_conv_step(
        in_proj_out=mixed_qkv,
        conv_state=conv_state,
        conv_weight=self.conv1d.weight,
        conv_bias=self.conv1d.bias,
        num_valid_tokens=num_valid_tokens,
        conv_L_cache=self.conv_kernel_size,
        is_gated=False,
        use_silu=True,
    )
    core_attn_out, new_recurrent_state = (
        gated_delta_rule.apply_gated_delta_block(
            conv_out,
            zba,
            recurrent_state,
            self.A_log,
            self.dt_bias,
            self.norm.weight,
            token_mask,
            eps=self.rms_norm_eps,
            norm_eps=self.norm.variance_epsilon,
            use_fp32=self.use_fp32,
            gdn_mode=self.gdn_mode,
            # Subclasses may swap in a gated norm with a `sigmoid` gate.
            output_gate_type=getattr(self.norm, "gate_activation", "silu"),
        )
    )
    return core_attn_out, new_conv_state, new_recurrent_state

  def forward(
      self,
      hidden_states: torch.Tensor,
      positions: Optional[torch.Tensor] = None,
      past_key_values: Optional[Any] = None,
      valid_mask: Optional[torch.Tensor] = None,
      position_ids: Optional[torch.Tensor] = None,
      **kwargs,
  ) -> torch.Tensor:
    if positions is None:
      positions = position_ids
    batch_size, _, _ = hidden_states.shape
    state_len = self.conv_kernel_size - 1

    if past_key_values is not None and hasattr(past_key_values, "layers"):
      layer_cache = past_key_values.layers[self.layer_idx]
      conv_state = layer_cache.conv_states
      recurrent_state = layer_cache.recurrent_states
    else:
      conv_state = torch.zeros(
          batch_size,
          state_len,
          self.conv_dim,
          dtype=hidden_states.dtype,
          device=hidden_states.device,
      )
      recurrent_state = torch.zeros(
          batch_size,
          self.num_v_heads,
          self.head_k_dim,
          self.head_v_dim,
          dtype=torch.float32,
          device=hidden_states.device,
      )

    mixed_qkv = self.in_proj_qkv(hidden_states)
    if self._use_fused_gdn_block(mixed_qkv):
      assert self.in_proj_zba is not None
      core_attn_out, new_conv_state, new_recurrent_state = (
          self._forward_fused_block(
              mixed_qkv,
              self.in_proj_zba(hidden_states),
              conv_state,
              recurrent_state,
              valid_mask=valid_mask,
          )
      )
    else:
      if self.in_proj_zba is not None:
        z, b, a = torch.split(
            self.in_proj_zba(hidden_states),
            [self.value_dim, self.num_v_heads, self.num_v_heads],
            dim=-1,
        )
      else:
        z = self.in_proj_z(hidden_states)
        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)

      core_attn_out, new_conv_state, new_recurrent_state = (
          self._forward_from_projections(
              mixed_qkv,
              z,
              b,
              a,
              conv_state,
              recurrent_state,
              valid_mask=valid_mask,
          )
      )

    if past_key_values is not None:
      layer_cache = past_key_values.layers[self.layer_idx]
      layer_cache.conv_states = new_conv_state
      layer_cache.recurrent_states = new_recurrent_state

    return self.out_proj(core_attn_out)


def get_head_dim(config: Qwen3_5Config) -> int:
  hd = getattr(config, "head_dim", None)
  if hd is not None:
    return int(hd)
  return int(config.hidden_size // config.num_attention_heads)


class Qwen3_5StaticDecoderLayer(nn.Module):

  def __init__(self, config: Qwen3_5Config, layer_idx: int):
    super().__init__()
    config = _unwrap_config(config)
    self.layer_idx = layer_idx
    self.hidden_size = config.hidden_size
    self.block_type = config.layer_types[layer_idx]

    if self.block_type == "linear_attention":
      self.linear_attn = Qwen3_5StaticGatedDeltaNet(
          hidden_size=config.hidden_size,
          num_v_heads=config.linear_num_value_heads,
          num_k_heads=config.linear_num_key_heads,
          head_k_dim=config.linear_key_head_dim,
          head_v_dim=config.linear_value_head_dim,
          conv_kernel_size=config.linear_conv_kernel_dim,
          rms_norm_eps=config.rms_norm_eps,
          layer_idx=layer_idx,
          use_fused_gdn=getattr(config, "use_fused_gdn", True),
          gdn_mode=getattr(config, "gdn_mode", 0),
          use_fp32=getattr(config, "gdn_use_fp32", True),
          use_short_conv_composite=getattr(
              config, "use_short_conv_composite", True
          ),
          use_fused_gdn_block=getattr(config, "use_fused_gdn_block", True),
      )
    elif self.block_type == "full_attention":
      self.self_attn = Qwen3_5Attention(config, layer_idx)  # pyrefly: ignore[bad-argument-type]
    if getattr(config, "num_experts", None):
      self.mlp = modeling_qwen3_5_moe.Qwen3_5MoeSparseMoeBlock(config)  # pyrefly: ignore[bad-argument-type]
    else:
      self.mlp = Qwen3_5MLP(
          config,  # pyrefly: ignore[bad-argument-type]
          config.intermediate_size,
      )
    self.input_layernorm = Qwen3_5RMSNorm(
        config.hidden_size, eps=config.rms_norm_eps
    )
    self.post_attention_layernorm = Qwen3_5RMSNorm(
        config.hidden_size, eps=config.rms_norm_eps
    )

  def forward(
      self,
      hidden_states: torch.Tensor,
      position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
      positions: Optional[torch.Tensor] = None,
      past_key_values: Optional[Any] = None,
      valid_mask: Optional[torch.Tensor] = None,
      position_ids: Optional[torch.Tensor] = None,
      **kwargs,
  ) -> torch.Tensor:
    past_key_values = patches_lib.resolve_cache(past_key_values, kwargs)
    if positions is None:
      positions = position_ids
    residual = hidden_states
    hidden_states = self.input_layernorm(hidden_states)

    if self.block_type == "linear_attention":
      hidden_states = self.linear_attn(
          hidden_states,
          positions,
          past_key_values=past_key_values,
          valid_mask=valid_mask,
          **kwargs,
      )
    elif self.block_type == "full_attention":
      attn_kwargs = dict(kwargs)
      attn_mask = attn_kwargs.pop("attention_mask", None)
      if valid_mask is not None and "valid_mask" not in attn_kwargs:
        attn_kwargs["valid_mask"] = valid_mask
      if positions is not None and "position_ids" not in attn_kwargs:
        attn_kwargs["position_ids"] = (
            positions.unsqueeze(0) if positions.ndim == 1 else positions
        )

      hidden_states, _ = self.self_attn(
          hidden_states,
          position_embeddings,
          attn_mask,
          **{_QWEN3_5_ATTN_CACHE_KWARG: past_key_values},
          **attn_kwargs,
      )

    hidden_states = residual + hidden_states
    residual = hidden_states
    hidden_states = self.post_attention_layernorm(hidden_states)
    hidden_states = self.mlp(hidden_states)
    hidden_states = residual + hidden_states
    return hidden_states


class Qwen3_5StaticRotaryEmbedding(nn.Module):
  """Optimized Rotary Embedding for Qwen3.5 text-only models.

  Eliminates dynamic slice assignments, broadcast, and padding ops from 3D
  MRoPE,
  lowering cleanly to GPU as a standard 1D RoPE outer product.
  """

  def __init__(self, config: Any, device: Optional[torch.device] = None):
    super().__init__()
    config = _unwrap_config(config)
    self.config = config
    if getattr(config, "model_type", None) == "qwen3_5_vision":
      raise ValueError(
          "Qwen3_5StaticRotaryEmbedding is optimized for text-only models and"
          " cannot be used with multimodal vision model type"
          f" '{config.model_type}'."
      )
    rope_params = getattr(config, "rope_parameters", None) or {}
    base = rope_params.get("rope_theta", 1000000.0)
    partial_rotary_factor = rope_params.get("partial_rotary_factor", 1.0)
    head_dim = getattr(config, "head_dim", None) or (
        config.hidden_size // config.num_attention_heads
    )
    dim = int(head_dim * partial_rotary_factor)
    self.attention_scaling = 1.0

    inv_freq = 1.0 / (
        base
        ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim)
    )
    self.register_buffer("inv_freq", inv_freq, persistent=False)

  def forward(
      self, x: torch.Tensor, position_ids: torch.Tensor
  ) -> Tuple[torch.Tensor, torch.Tensor]:
    # Extract 2D grid from 3D/4D multimodal position_ids if passed
    if position_ids.ndim == 4:
      position_ids = position_ids[0, 0]
    elif position_ids.ndim == 3:
      position_ids = position_ids[0]
    elif position_ids.ndim == 1:
      position_ids = position_ids.unsqueeze(0)

    freqs = position_ids.float().unsqueeze(-1) * self.inv_freq.unsqueeze(
        0
    ).unsqueeze(0)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos() * self.attention_scaling
    sin = emb.sin() * self.attention_scaling
    return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


class Qwen3_5StaticModel(nn.Module):

  def __init__(self, config: Qwen3_5Config):
    super().__init__()
    config = _unwrap_config(config)
    self.config = config
    self.embed_tokens = nn.Embedding(
        config.vocab_size,
        config.hidden_size,
        getattr(config, "pad_token_id", None),
    )
    self.layers = nn.ModuleList([
        Qwen3_5StaticDecoderLayer(config, layer_idx)
        for layer_idx in range(config.num_hidden_layers)
    ])
    self.norm = Qwen3_5RMSNorm(
        config.hidden_size, eps=config.rms_norm_eps
    )
    self.rotary_emb = Qwen3_5StaticRotaryEmbedding(config=config)

  def forward(
      self,
      input_ids: Optional[torch.Tensor] = None,
      positions: Optional[torch.Tensor] = None,
      past_key_values: Optional[Any] = None,
      valid_mask: Optional[torch.Tensor] = None,
      inputs_embeds: Optional[torch.Tensor] = None,
      **kwargs,
  ) -> Tuple[torch.Tensor, Optional[Any]]:
    if inputs_embeds is not None:
      hidden_states = inputs_embeds
    else:
      hidden_states = self.embed_tokens(input_ids)
    if isinstance(self.rotary_emb, Qwen3_5StaticRotaryEmbedding):
      pos_for_rope = positions
    elif positions is not None and positions.ndim == 1:
      pos_for_rope = positions.view(1, 1, -1).expand(
          3, hidden_states.shape[0], -1
      )
    elif positions is not None and positions.ndim == 2:
      pos_for_rope = positions.unsqueeze(0).expand(3, -1, -1)
    else:
      pos_for_rope = positions
    position_embeddings = self.rotary_emb(hidden_states, pos_for_rope)

    for layer in self.layers:
      hidden_states = layer(
          hidden_states,
          position_embeddings,
          positions,
          past_key_values=past_key_values,
          valid_mask=valid_mask,
          **kwargs,
      )

    hidden_states = self.norm(hidden_states)
    return hidden_states, past_key_values


class Qwen3_5StaticForCausalLM(nn.Module):
  _can_compile_fullgraph = True
  _supports_attention_backend = True

  def __init__(self, config: Qwen3_5Config):
    super().__init__()
    config = _unwrap_config(config)
    self.config = config
    self.model = Qwen3_5StaticModel(config)
    self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

  @classmethod
  def from_hf_model(cls, hf_model: Any) -> "Qwen3_5StaticForCausalLM":
    config = copy.deepcopy(_unwrap_config(hf_model.config))
    rotary_emb_device = next(
        (p.device for p in hf_model.parameters() if not p.is_meta),
        torch.device("cpu"),
    )
    with torch.device("meta"):
      static_model = cls(config)
    static_model.model.rotary_emb = Qwen3_5StaticRotaryEmbedding(
        config=config, device=rotary_emb_device
    )

    src_inner = getattr(hf_model, "model", None)
    src_text_model = getattr(src_inner, "language_model", None) or src_inner
    src_layers = getattr(src_text_model, "layers", None)
    is_bare_text_model = False
    if src_layers is None:
      src_layers = getattr(hf_model, "layers", None)
      is_bare_text_model = src_layers is not None
    reused_expert_prefixes: tuple[str, ...] = ()
    if src_layers is not None and len(src_layers) == len(
        static_model.model.layers
    ):
      prefixes: list[str] = []
      for idx, (dst_layer, src_layer) in enumerate(
          zip(static_model.model.layers, src_layers)
      ):
        src_experts = getattr(getattr(src_layer, "mlp", None), "experts", None)
        dst_mlp = getattr(dst_layer, "mlp", None)
        if (
            dst_mlp is not None
            and hasattr(dst_mlp, "experts")
            and src_experts is not None
        ):
          setattr(dst_mlp, "experts", src_experts)
          prefixes.append(f"model.layers.{idx}.mlp.experts.")
      reused_expert_prefixes = tuple(prefixes)

    hf_sd = {}
    for k, v in hf_model.state_dict().items():
      if k.startswith("model.language_model."):
        norm_k = "model." + k[len("model.language_model.") :]
      elif is_bare_text_model and not k.startswith(("model.", "lm_head.")):
        norm_k = "model." + k
      else:
        norm_k = k
      if reused_expert_prefixes and norm_k.startswith(reused_expert_prefixes):
        continue
      hf_sd[norm_k] = v

    static_model.load_state_dict(hf_sd, strict=False, assign=True)
    if getattr(config, "tie_word_embeddings", False) or getattr(
        hf_model.config, "tie_word_embeddings", False
    ):
      static_model.lm_head.weight = static_model.model.embed_tokens.weight
    return static_model

  def get_input_embeddings(self) -> nn.Module:
    return self.model.embed_tokens

  def set_input_embeddings(self, value: nn.Module) -> None:
    self.model.embed_tokens = value  # pyrefly: ignore[bad-assignment]

  def get_output_embeddings(self) -> nn.Module:
    return self.lm_head

  def set_output_embeddings(self, new_embeddings: nn.Module) -> None:
    self.lm_head = new_embeddings  # pyrefly: ignore[bad-assignment]

  def set_attn_implementation(self, implementation: str) -> None:
    self.config._attn_implementation = implementation
    if hasattr(self.model, "config"):
      self.model.config._attn_implementation = implementation
    for layer in getattr(self.model, "layers", []):
      if hasattr(layer, "self_attn"):
        layer.self_attn.config._attn_implementation = implementation

  def forward(
      self,
      input_ids: Optional[torch.Tensor] = None,
      positions: Optional[torch.Tensor] = None,
      past_key_values: Optional[Any] = None,
      valid_mask: Optional[torch.Tensor] = None,
      inputs_embeds: Optional[torch.Tensor] = None,
      logits_to_keep: Union[int, torch.Tensor] = 0,
      **kwargs,
  ) -> Tuple[torch.Tensor, Optional[Any]]:
    hidden_states, past_key_values = self.model(
        input_ids,
        positions,
        past_key_values=past_key_values,
        valid_mask=valid_mask,
        inputs_embeds=inputs_embeds,
        **kwargs,
    )
    # Same semantics as `logits_to_keep` in HF `*ForCausalLM`: 0 keeps every
    # position, an int N keeps the last N positions and a 1D tensor selects
    # positions. Prefill exports pass 1, so the vocabulary-sized `lm_head` runs
    # on the final position only instead of on every prefill position.
    if isinstance(logits_to_keep, torch.Tensor):
      hidden_states = hidden_states[:, logits_to_keep, :]
    elif logits_to_keep > 0:
      hidden_states = hidden_states[:, -logits_to_keep:, :]
    logits = self.lm_head(hidden_states)
    return logits, past_key_values


class Qwen3_5PrefillGraph(nn.Module):
  """Static shape graph for prefill (`seq_len = prefill_length`)."""

  def __init__(self, model: Qwen3_5StaticForCausalLM):
    super().__init__()
    self.model = model

  def forward(
      self,
      input_ids: torch.Tensor,
      positions: torch.Tensor,
      past_key_values: Optional[Any] = None,
      valid_mask: Optional[torch.Tensor] = None,
      **kwargs,
  ) -> Optional[Any]:
    _, past_key_values = self.model(
        input_ids, positions, past_key_values=past_key_values, valid_mask=valid_mask, **kwargs
    )
    return past_key_values


class Qwen3_5DecodeGraph(nn.Module):
  """Static shape graph for decode (`seq_len = 1`)."""

  def __init__(self, model: Qwen3_5StaticForCausalLM):
    super().__init__()
    self.model = model

  def forward(
      self,
      input_ids: torch.Tensor,
      positions: torch.Tensor,
      past_key_values: Optional[Any] = None,
      **kwargs,
  ) -> Tuple[torch.Tensor, Optional[Any]]:
    logits, past_key_values = self.model(
        input_ids, positions, past_key_values=past_key_values, valid_mask=None, **kwargs
    )
    return logits, past_key_values
