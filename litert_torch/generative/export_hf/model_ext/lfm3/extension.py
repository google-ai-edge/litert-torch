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
"""Built-in `ModelExtension` for LiquidAI LFM3 causal language models (`lfm3`).

LFM3 (`model_type = "lfm3"`) is a hybrid gated-short-convolution + grouped-query
attention architecture combining:
- Gated short-convolution layers (`layer_types[i] == "conv"`) with rolling
  `conv_L_cache` state (`conv_L_cache = 7` on `LFM3-1.7B`),
- Sliding-window attention layers (`layer_types[i] == "sliding_attention"`,
  `sliding_window = 256`, full RoPE `rope_theta = 10_000`),
- Full causal attention layers (`layer_types[i] == "full_attention"`, zero-tail
  partial RoPE `partial_rotary_factor = 0.5`, `rope_theta = 1_000_000`),
- Sandwich RMSNorm (`operator_norm`, `post_operator_norm`, `ffn_norm`,
  `post_ffn_norm`), Q/K head RMSNorm (`q_norm`, `k_norm`), a per-head sigmoid
  attention output gate (`gate_proj`), and SwiGLU MLPs (`w1`, `w3`, `w2`).

GPU composite support (`--apply_gpu_composites=True`):
  Setting `--apply_gpu_composites=True` automatically enables the full GPU
  composite stack without specifying individual fusion/composite flags:
  - `fuse_gate_up=True` + `use_swiglu_composite=True` (`gate_up_proj` +
    `odml.swiglu`),
  - `fuse_qkv=True` + `use_qkv_norm_rope_composite=True` (`qkv_proj` +
    `odml.qkv_norm_rope`, which natively supports both full RoPE on
    `sliding_attention` and zero-tail `proportion=0.5` RoPE on
    `full_attention` without weight permutation),
  - `use_short_conv_composite=True` (channels-last `odml.short_conv_step`),
  - `use_sdpa_composite=True` + `use_bool_mask=True` +
    `enable_gpu_dynamic_cache=True` (`odml.sdpa_transposed` +
    `odml.cache_update`, plus optional `--sliding_window_ring_buffer_size` /
    `--use_fused_sdpa_cache_update`),
  - `odml.rms_norm` HLFB composites across all layer and Q/K RMSNorms.

  Note on runtime compatibility: on CPU, `odml.short_conv_step` runs its
  embedded decomposition for any `conv_L_cache >= 2`. On GPU, ML Drift's
  `ShortConvStep` kernel supports `conv_L_cache` in `[2, 8]` (covering
  `LFM3-1.7B`'s `conv_L_cache = 7`). For ping-pong GPU execution without
  in-place state composites, pass `--apply_gpu_composites=False` with
  `--fuse_gate_up=True --use_swiglu_composite=True --fuse_qkv=True
  --use_rope_composite=True`.
"""

from collections.abc import Callable, Mapping
import contextlib
import importlib
import re
from typing import Any

from litert_torch.generative.export_hf.experimental.composites import qkv_norm_rope as qkv_norm_rope_composite
from litert_torch.generative.export_hf.experimental.composites import rope as rope_composite
from litert_torch.generative.export_hf.experimental.composites import short_conv as short_conv_composite
from litert_torch.generative.export_hf.experimental.composites import swiglu as swiglu_composite
from litert_torch.generative.export_hf.model_ext import extension
from litert_torch.generative.layers import normalization
import torch
from torch import nn
import torch.nn.functional as F

_transformers: Any = importlib.import_module('transformers')

# Canonical sampling defaults from `LiquidAI/LFM3-1.7B` `generation_config.json`
# (`0dc4268b561499c648c7ba7c9466bf3d8d01517a`).
_DEFAULT_LFM3_SAMPLER_TOP_K = 50
_DEFAULT_LFM3_SAMPLER_TOP_P = 1.0
_DEFAULT_LFM3_SAMPLER_TEMPERATURE = 0.1

_PRESERVE_THINKING_RE = re.compile(
    r'(\bpreserve_thinking\s*\|\s*default\(\s*)false(\s*\))'
)

_CONTENT_MAP_TEXT_RE = re.compile(
    r'([ \t]*)\{%-\s*elif\s+content\s+is\s+mapping\s+and\s+'
    r'content(?:\["type"\]|\.get\("type"\))\s*==\s*"text"\s*-%\}'
)

_CONTENT_MAP_FALLBACK_RE = re.compile(
    r'([ \t]*)\{%-\s*elif\s+content\s+is\s+mapping\s*-%\}\n'
    r'([ \t]*)\{\{-\s*content\s*\|\s*tojson\s*-\}\}'
)

_ITEM_TEXT_RE = re.compile(
    r'([ \t]*)\{%-\s*elif\s+item\s+is\s+mapping\s+and\s+'
    r'item(?:\["type"\]|\.get\("type"\))\s*==\s*"text"\s*-%\}'
)

_AUDIO_TOOL_RESPONSE_ELSE_RE = re.compile(
    r'([ \t]*)\{%-\s*else\s*-%\}\n'
    r'([ \t]*)\{\{-\s*item\s*\|\s*tojson\s*-\}\}\n'
    r'([ \t]*)\{%-\s*endif\s*-%\}'
)


def history_stable_template(template: str) -> str:
  """Keeps `<think>...</think>` blocks in multi-turn history for KV-cache reuse.

  LFM3's stock `chat_template.jinja` defaults `preserve_thinking` to `false`,
  which strips prior assistant `<think>...</think>` blocks on subsequent turns
  and invalidates the stateful KV/conv cache prefix held by the runtime session.
  Defaulting `preserve_thinking` to `true` keeps rendered history append-only.

  Args:
    template: Raw Jinja chat template text from `chat_template.jinja`.

  Returns:
    Jinja template string with `preserve_thinking` defaulted to `true`.
  """
  return _PRESERVE_THINKING_RE.sub(r'\g<1>true\g<2>', template, count=1)


def unwrap_tool_response_template(template: str) -> str:
  """Unwraps LiteRT-LM `{"type": "tool_response", "response": ...}` items.

  LiteRT-LM's Conversation API passes `role="tool"` payloads as content objects
  shaped `{"type": "tool_response", "response": <value>}`. Stock LFM3 Jinja
  templates only check `type == "text"` and fall back to `tojson`, serializing
  the wrapper object verbatim instead of its `response` payload.

  Args:
    template: Sanitized or raw LFM3 Jinja chat template string.

  Returns:
    Jinja template string with idempotent `tool_response` unwrapping branches.
  """
  if '"tool_response"' in template or "'tool_response'" in template:
    return template

  def _content_branch(indent: str) -> str:
    body = indent + '    '
    inner = indent + '        '
    return (
        f'{indent}{{%- elif content is mapping and content["type"] =='
        ' "tool_response" -%}\n'
        f'{body}{{%- if content["response"] is string -%}}\n'
        f'{inner}{{{{- content["response"] -}}}}\n'
        f'{body}{{%- else -%}}\n'
        f'{inner}{{{{- content["response"] | tojson -}}}}\n'
        f'{body}{{%- endif -%}}\n'
    )

  if _CONTENT_MAP_TEXT_RE.search(template):
    template = _CONTENT_MAP_TEXT_RE.sub(
        lambda m: _content_branch(m.group(1)) + m.group(0),
        template,
        count=1,
    )
  elif _CONTENT_MAP_FALLBACK_RE.search(template):
    template = _CONTENT_MAP_FALLBACK_RE.sub(
        lambda m: _content_branch(m.group(1)) + m.group(0),
        template,
        count=1,
    )

  def _item_branch(m: re.Match[str]) -> str:
    indent = m.group(1)
    body = indent + '    '
    inner = indent + '        '
    return (
        f'{indent}{{%- elif item is mapping and item["type"] =='
        ' "tool_response" -%}\n'
        f'{body}{{%- if item["response"] is string -%}}\n'
        f'{inner}{{%- set _ns.result = _ns.result + item["response"] -%}}\n'
        f'{body}{{%- else -%}}\n'
        f'{inner}{{%- set _ns.result = _ns.result + (item["response"] |'
        ' tojson) -%}}\n'
        f'{body}{{%- endif -%}}\n'
        + m.group(0)
    )

  template = _ITEM_TEXT_RE.sub(_item_branch, template, count=1)

  if 'render_tool_response' in template:
    def _audio_rtr_branch(m: re.Match[str]) -> str:
      indent = m.group(1)
      body = m.group(2)
      inner = body + '    '
      return (
          f'{indent}{{%- elif item is mapping and item["type"] =='
          ' "tool_response" -%}\n'
          f'{body}{{%- if item["response"] is string -%}}\n'
          f'{inner}{{{{- item["response"] -}}}}\n'
          f'{body}{{%- else -%}}\n'
          f'{inner}{{{{- item["response"] | tojson -}}}}\n'
          f'{body}{{%- endif -%}}\n'
          f'{indent}{{%- elif item is mapping and item["type"] == "text"'
          ' -%}\n'
          f'{body}{{{{- (item["text"] or "") | string -}}}}\n'
          + m.group(0)
      )

    template = _AUDIO_TOOL_RESPONSE_ELSE_RE.sub(
        _audio_rtr_branch, template, count=1
    )

  return template


def valid_mask_from_positions(position_ids: torch.Tensor) -> torch.Tensor:
  """Derives a boolean `[batch, seq_len]` prefix-validity mask from positions.

  In LiteRT-LM prefill signatures, valid prompt tokens occupy a contiguous
  prefix with strictly increasing `position_ids`, and unused tail slots are
  padded with position `0` (`position_ids[..., t] <= position_ids[..., t - 1]`).

  Args:
    position_ids: 1D `[seq_len]` or 2D `[batch, seq_len]` token position IDs.

  Returns:
    Boolean validity tensor of shape `[batch, seq_len]`.
  """
  pos = position_ids.unsqueeze(0) if position_ids.ndim == 1 else position_ids
  first = torch.ones_like(pos[..., :1], dtype=torch.bool)
  if pos.shape[-1] <= 1:
    return first
  rest = pos[..., 1:] > pos[..., :-1]
  return torch.cat([first, rest], dim=-1)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
  x1 = x[..., : x.shape[-1] // 2]
  x2 = x[..., x.shape[-1] // 2 :]
  return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Applies rotary position embeddings in float32 and casts back."""
  cos_f = cos.unsqueeze(1).float()
  sin_f = sin.unsqueeze(1).float()
  q_f = q.float()
  k_f = k.float()
  q_embed = (q_f * cos_f) + (_rotate_half(q_f) * sin_f)
  k_embed = (k_f * cos_f) + (_rotate_half(k_f) * sin_f)
  return q_embed.to(q.dtype), k_embed.to(k.dtype)


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
  batch, num_key_value_heads, slen, head_dim = hidden_states.shape
  if n_rep == 1:
    return hidden_states
  hidden_states = hidden_states[:, :, None, :, :].expand(
      batch, num_key_value_heads, n_rep, slen, head_dim
  )
  return hidden_states.reshape(
      batch, num_key_value_heads * n_rep, slen, head_dim
  )


def _eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **unused_kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Computes eager scaled dot-product grouped-query attention."""
  del dropout, unused_kwargs
  num_kv_groups = getattr(module, 'num_key_value_groups', 1)
  key_states = _repeat_kv(key, num_kv_groups)
  value_states = _repeat_kv(value, num_kv_groups)
  attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
  if attention_mask is not None:
    attn_weights = attn_weights + attention_mask
  attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(
      query.dtype
  )
  attn_output = torch.matmul(attn_weights, value_states)
  attn_output = attn_output.transpose(1, 2).contiguous()
  return attn_output, attn_weights


class LiteRTLfm3RMSNorm(nn.Module):
  """RMSNorm wrapper emitting the `odml.rms_norm` HLFB composite."""

  def __init__(self, original_norm: Any):
    super().__init__()
    self.weight: torch.Tensor = original_norm.weight
    self.variance_epsilon = float(
        getattr(original_norm, 'variance_epsilon', 1e-5)
    )
    self.hidden_size = int(self.weight.shape[0])

  def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    in_dtype = hidden_states.dtype
    x = hidden_states.to(torch.float32)
    w = self.weight.to(torch.float32)
    scale = torch.ones(
        (self.hidden_size,),
        dtype=torch.float32,
        device=hidden_states.device,
    )
    return normalization.rms_norm_with_hlfb(
        x,
        w,
        self.variance_epsilon,
        scale,
    ).to(in_dtype)

  def extra_repr(self) -> str:
    return f'{self.hidden_size}, eps={self.variance_epsilon}'


class FusedLfm3MLP(nn.Module):
  """SwiGLU MLP fusing `w1` (gate) and `w3` (up) into `gate_up_proj`."""

  def __init__(
      self,
      original_mlp: Any,
      use_swiglu_composite: bool = False,
  ):
    super().__init__()
    self.w2: nn.Module = original_mlp.w2
    self.use_swiglu_composite = use_swiglu_composite

    w1_w: torch.Tensor = original_mlp.w1.weight
    w3_w: torch.Tensor = original_mlp.w3.weight
    fused_weight = torch.cat([w1_w.detach(), w3_w.detach()], dim=0)
    self.gate_up_proj = nn.Linear(
        w1_w.shape[1],
        fused_weight.shape[0],
        bias=False,
        device=w1_w.device,
        dtype=w1_w.dtype,
    )
    self.gate_up_proj.weight = nn.Parameter(fused_weight, requires_grad=False)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    gate_up = self.gate_up_proj(x)
    if self.use_swiglu_composite:
      return self.w2(swiglu_composite.apply_swiglu(gate_up))
    gate, up = gate_up.chunk(2, dim=-1)
    return self.w2(F.silu(gate) * up)


class Lfm3LiteRTShortConv(nn.Module):
  """Export-friendly gated short convolution for LFM3 (`conv_L_cache >= 2`)."""

  def __init__(
      self,
      original_conv: Any,
      use_short_conv_composite: bool = False,
  ):
    super().__init__()
    self.config: Any = original_conv.config
    self.layer_idx = int(original_conv.layer_idx)
    self.conv_l_cache_size = int(
        getattr(
            original_conv,
            'conv_kernel_size',
            getattr(self.config, 'conv_L_cache', 7),
        )
    )
    self.bias = bool(getattr(original_conv, 'bias', False))
    self.use_short_conv_composite = use_short_conv_composite
    self.layer_type = getattr(original_conv, 'layer_type', 'conv')

    self.conv = original_conv.conv
    self.in_proj = original_conv.in_proj
    self.out_proj = original_conv.out_proj

  def forward(
      self,
      hidden_states: torch.Tensor,
      past_key_values: Any = None,
      attention_mask: torch.Tensor | None = None,
      position_ids: torch.Tensor | None = None,
      valid_mask: torch.Tensor | None = None,
      seq_idx: torch.Tensor | None = None,
      **unused_kwargs: Any,
  ) -> torch.Tensor:
    del seq_idx, unused_kwargs
    batch_size, seq_len, hidden_size = hidden_states.shape

    cache_layer = None
    has_litert_conv_cache = False
    if past_key_values is not None and hasattr(past_key_values, 'layers'):
      cache_layer = past_key_values.layers[self.layer_idx]
      has_litert_conv_cache = isinstance(
          getattr(cache_layer, 'conv_states', None), torch.Tensor
      )

    resolved_mask: torch.Tensor | None = None
    if seq_len > 1:
      if has_litert_conv_cache and position_ids is not None:
        resolved_mask = valid_mask_from_positions(position_ids)
      elif valid_mask is not None:
        resolved_mask = (
            valid_mask.unsqueeze(0) if valid_mask.ndim == 1 else valid_mask
        ).to(torch.bool)
      elif attention_mask is not None and attention_mask.ndim == 2:
        resolved_mask = attention_mask.to(torch.bool)
      elif position_ids is not None:
        resolved_mask = valid_mask_from_positions(position_ids)

    if resolved_mask is not None:
      hidden_states = hidden_states * resolved_mask.unsqueeze(-1).to(
          hidden_states.dtype
      )

    if has_litert_conv_cache:
      assert cache_layer is not None
      state = cache_layer.conv_states
    else:
      state = hidden_states.new_zeros(
          (batch_size, self.conv_l_cache_size - 1, hidden_size)
      )

    in_proj_out = self.in_proj(hidden_states)
    if resolved_mask is not None and self.bias:
      # With `conv_bias=True`, `in_proj` adds a bias at padded positions; zero
      # the `B` and `x` slices on padded tokens to match `modeling_lfm3`.
      mask_f = resolved_mask.unsqueeze(-1).to(in_proj_out.dtype)
      b_part, c_part, x_part = in_proj_out.chunk(3, dim=-1)
      in_proj_out = torch.cat(
          [b_part * mask_f, c_part, x_part * mask_f], dim=-1
      )

    num_valid_tokens = None
    if seq_len > 1 and resolved_mask is not None and batch_size == 1:
      num_valid_tokens = (
          resolved_mask[0].to(torch.float32).sum().to(torch.int32).reshape(1)
      )

    if self.use_short_conv_composite:
      y, next_state = short_conv_composite.apply_short_conv_step(
          in_proj_out=in_proj_out,
          conv_state=state,
          conv_weight=self.conv.weight,
          conv_bias=self.conv.bias,
          num_valid_tokens=num_valid_tokens,
          conv_L_cache=self.conv_l_cache_size,
      )
    else:
      y, next_state = short_conv_composite.short_conv(
          in_proj_out=in_proj_out,
          conv_state=state,
          conv_weight=self.conv.weight,
          conv_bias=self.conv.bias,
          num_valid_tokens=num_valid_tokens,
      )

    if has_litert_conv_cache:
      assert cache_layer is not None
      cache_layer.conv_states = next_state
    return self.out_proj(y)


def _resolve_position_ids(
    position_ids: torch.Tensor | None,
    kwargs: Mapping[str, Any],
    seq_len: int,
    device: torch.device,
) -> torch.Tensor:
  """Resolves token position IDs for RoPE composites.

  Args:
    position_ids: Explicit position ID tensor, or None to fall back to
      `kwargs['position_ids']` or sequential positions `0..seq_len - 1`.
    kwargs: Additional forward keyword arguments that may contain
      `'position_ids'`.
    seq_len: Sequence length used when synthesizing sequential positions.
    device: Device on which to allocate fallback position IDs.

  Returns:
    Position ID tensor matching the active sequence length.
  """
  if position_ids is not None:
    return position_ids
  kw_position_ids = kwargs.get('position_ids')
  if kw_position_ids is not None:
    return kw_position_ids
  return torch.arange(seq_len, device=device).unsqueeze(0)


class FusedLfm3Attention(nn.Module):
  """LFM3 grouped-query attention with QKV fusion and RoPE/QK-norm composites."""

  def __init__(
      self,
      original_attn: Any,
      fuse_qkv: bool = False,
      use_rope_composite: bool = False,
      use_qkv_norm_rope_composite: bool = False,
  ):
    """Initializes the instance.

    Args:
      original_attn: Source `Lfm3Attention` module whose weights and config are
        wrapped or fused.
      fuse_qkv: Whether to concatenate `q_proj`, `k_proj`, and `v_proj` into a
        single `qkv_proj` linear layer. Always enabled when
        `use_qkv_norm_rope_composite` is True.
      use_rope_composite: Whether to emit standalone `odml.rope` HLFB composites
        when `use_qkv_norm_rope_composite` is False.
      use_qkv_norm_rope_composite: Whether to emit the fused
        `odml.qkv_norm_rope` HLFB composite covering QKV split, Q/K RMSNorm, and
        full or partial RoPE.
    """
    super().__init__()
    self.config: Any = original_attn.config
    self.layer_idx = int(original_attn.layer_idx)
    self.hidden_size = int(self.config.hidden_size)
    self.num_heads = int(self.config.num_attention_heads)
    self.head_dim = int(
        getattr(
            original_attn,
            'head_dim',
            getattr(
                self.config,
                'head_dim',
                self.hidden_size // self.num_heads,
            ),
        )
    )
    self.num_key_value_heads = int(self.config.num_key_value_heads)
    self.num_key_value_groups = int(
        getattr(
            original_attn,
            'num_key_value_groups',
            self.num_heads // self.num_key_value_heads,
        )
    )
    self.scaling = float(getattr(original_attn, 'scaling', self.head_dim**-0.5))
    self.is_causal = bool(getattr(original_attn, 'is_causal', True))
    self.layer_type = str(self.config.layer_types[self.layer_idx])
    self.is_sliding = self.layer_type == 'sliding_attention'
    self.sliding_window = getattr(original_attn, 'sliding_window', None)

    rope_params = self.config.rope_parameters[self.layer_type]
    if rope_params.get('rope_type', 'default') != 'default' and (
        use_rope_composite or use_qkv_norm_rope_composite
    ):
      raise ValueError(
          'odml.rope / odml.qkv_norm_rope composites support only default '
          f"RoPE, got {rope_params.get('rope_type')!r} on layer "
          f'{self.layer_idx}.'
      )
    self.rope_theta = float(rope_params['rope_theta'])
    self.partial_rotary_factor = float(
        rope_params.get('partial_rotary_factor', 1.0)
    )

    self.use_qkv_norm_rope_composite = bool(use_qkv_norm_rope_composite)
    self.fuse_qkv = bool(fuse_qkv or use_qkv_norm_rope_composite)
    self.use_rope_composite = bool(use_rope_composite)
    self.q_size = self.num_heads * self.head_dim
    self.k_size = self.num_key_value_heads * self.head_dim
    self.v_size = self.num_key_value_heads * self.head_dim

    if self.fuse_qkv:
      q_w: torch.Tensor = original_attn.q_proj.weight
      k_w: torch.Tensor = original_attn.k_proj.weight
      v_w: torch.Tensor = original_attn.v_proj.weight
      fused_weight = torch.cat(
          [q_w.detach(), k_w.detach(), v_w.detach()], dim=0
      )
      self.qkv_proj = nn.Linear(
          self.hidden_size,
          self.q_size + self.k_size + self.v_size,
          bias=False,
          device=q_w.device,
          dtype=q_w.dtype,
      )
      self.qkv_proj.weight = nn.Parameter(fused_weight, requires_grad=False)
    else:
      self.q_proj = original_attn.q_proj
      self.k_proj = original_attn.k_proj
      self.v_proj = original_attn.v_proj

    self.o_proj = original_attn.o_proj
    self.q_norm = LiteRTLfm3RMSNorm(original_attn.q_norm)
    self.k_norm = LiteRTLfm3RMSNorm(original_attn.k_norm)
    self.gate_proj = original_attn.gate_proj

  def forward(
      self,
      hidden_states: torch.Tensor,
      position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
      attention_mask: torch.Tensor | None = None,
      past_key_values: Any = None,
      position_ids: torch.Tensor | None = None,
      **kwargs: Any,
  ) -> tuple[torch.Tensor, torch.Tensor | None]:
    input_shape = hidden_states.shape[:-1]
    hidden_shape_q = (*input_shape, self.num_heads, self.head_dim)
    hidden_shape_kv = (*input_shape, self.num_key_value_heads, self.head_dim)

    if self.use_qkv_norm_rope_composite:
      pos_ids = _resolve_position_ids(
          position_ids, kwargs, hidden_states.shape[1], hidden_states.device
      )
      qkv = self.qkv_proj(hidden_states)
      query_states, key_states, value_states = (
          qkv_norm_rope_composite.apply_qkv_norm_rope(
              qkv,
              pos_ids,
              self.q_norm.weight,
              self.k_norm.weight,
              num_heads=self.num_heads,
              num_kv_heads=self.num_key_value_heads,
              head_dim=self.head_dim,
              base=self.rope_theta,
              eps=self.q_norm.variance_epsilon,
              proportion=self.partial_rotary_factor,
          )
      )
    else:
      if self.fuse_qkv:
        qkv = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.k_size, self.v_size], dim=-1)
      else:
        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)

      query_states = self.q_norm(q.view(*hidden_shape_q)).transpose(1, 2)
      key_states = self.k_norm(k.view(*hidden_shape_kv)).transpose(1, 2)
      value_states = v.view(*hidden_shape_kv).transpose(1, 2)

      if self.use_rope_composite:
        pos_ids = _resolve_position_ids(
            position_ids, kwargs, hidden_states.shape[1], hidden_states.device
        )
        query_states = rope_composite.apply_mldrift_compatible_rope(
            query_states,
            pos_ids,
            base=self.rope_theta,
            head_dim=self.head_dim,
            proportion=self.partial_rotary_factor,
        )
        key_states = rope_composite.apply_mldrift_compatible_rope(
            key_states,
            pos_ids,
            base=self.rope_theta,
            head_dim=self.head_dim,
            proportion=self.partial_rotary_factor,
        )
      elif position_embeddings is not None:
        cos, sin = position_embeddings
        query_states, key_states = _apply_rotary_pos_emb(
            query_states, key_states, cos, sin
        )

    if past_key_values is not None:
      key_states, value_states = past_key_values.update(
          key_states, value_states, self.layer_idx
      )

    attn_impl = getattr(self.config, '_attn_implementation', 'eager') or 'eager'
    attention_interface: Callable[..., Any] = (
        _transformers.modeling_utils.ALL_ATTENTION_FUNCTIONS.get_interface(
            attn_impl, _eager_attention_forward
        )
    )
    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=0.0,
        scaling=self.scaling,
        sliding_window=self.sliding_window,
        past_key_value=past_key_values,
        **kwargs,
    )
    attn_output = attn_output.reshape(
        *input_shape, self.num_heads, self.head_dim
    )
    gate = torch.sigmoid(self.gate_proj(hidden_states)).unsqueeze(-1)
    attn_output = (attn_output * gate).reshape(*input_shape, -1).contiguous()
    attn_output = self.o_proj(attn_output)
    return attn_output, attn_weights


def _make_patched_decoder_layer_forward() -> Callable[..., torch.Tensor]:
  """Builds an `Lfm3DecoderLayer.forward` forwarding `position_ids` to conv."""

  def forward(
      self: Any,
      hidden_states: torch.Tensor,
      position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
      attention_mask: torch.Tensor | None = None,
      position_ids: torch.LongTensor | None = None,
      past_key_values: Any = None,
      seq_idx: torch.IntTensor | None = None,
      **kwargs: Any,
  ) -> torch.Tensor:
    residual = hidden_states
    if self.is_attention_layer:
      hidden_states, _ = self.self_attn(
          hidden_states=self.operator_norm(hidden_states),
          position_embeddings=position_embeddings,
          attention_mask=attention_mask,
          position_ids=position_ids,
          past_key_values=past_key_values,
          **kwargs,
      )
    else:
      hidden_states = self.conv(
          hidden_states=self.operator_norm(hidden_states),
          past_key_values=past_key_values,
          attention_mask=attention_mask,
          position_ids=position_ids,
          valid_mask=kwargs.get('valid_mask'),
          seq_idx=seq_idx,
      )
    if self.use_sandwich_norm:
      hidden_states = self.post_operator_norm(hidden_states)
    hidden_states = hidden_states + residual

    ffn_out = self.feed_forward(self.ffn_norm(hidden_states))
    if self.use_sandwich_norm:
      ffn_out = self.post_ffn_norm(ffn_out)
    hidden_states = hidden_states + ffn_out
    return hidden_states

  return forward


def _make_patched_lfm3_model_forward(
    original_forward: Callable[..., Any],
    use_rope_composite: bool,
) -> Callable[..., Any]:
  """Wraps `Lfm3Model.forward` for `LiteRTLMCache` dict masks without `'conv'`."""

  def forward(
      self: Any,
      input_ids: torch.LongTensor | None = None,
      attention_mask: Any = None,
      position_ids: torch.LongTensor | None = None,
      past_key_values: Any = None,
      inputs_embeds: torch.FloatTensor | None = None,
      use_cache: bool | None = None,
      **kwargs: Any,
  ) -> Any:
    if not isinstance(attention_mask, dict):
      return original_forward(
          self,
          input_ids=input_ids,
          attention_mask=attention_mask,
          position_ids=position_ids,
          past_key_values=past_key_values,
          inputs_embeds=inputs_embeds,
          use_cache=use_cache,
          **kwargs,
      )

    if (input_ids is None) ^ (inputs_embeds is not None):
      raise ValueError('Specify exactly one of input_ids or inputs_embeds.')
    if inputs_embeds is None:
      inputs_embeds = self.embed_tokens(input_ids)
    if position_ids is None:
      past_seen = (
          past_key_values.get_seq_length() if past_key_values is not None else 0
      )
      position_ids = (
          torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device)
          + past_seen
      ).unsqueeze(0)

    hidden_states = inputs_embeds
    if use_rope_composite:
      position_embeddings = {}
    else:
      position_embeddings = {
          layer_type: self.rotary_emb(
              hidden_states, position_ids=position_ids, layer_type=layer_type
          )
          for layer_type in self.rotary_emb.layer_types
      }

    for i, decoder_layer in enumerate(
        self.layers[: self.config.num_hidden_layers]
    ):
      layer_type = self.config.layer_types[i]
      hidden_states = decoder_layer(
          hidden_states,
          attention_mask=attention_mask.get(layer_type),
          position_embeddings=position_embeddings.get(layer_type),
          position_ids=position_ids,
          past_key_values=past_key_values,
          **kwargs,
      )

    hidden_states = self.embedding_norm(hidden_states)
    return _transformers.modeling_outputs.BaseModelOutputWithPast(
        last_hidden_state=hidden_states,
        past_key_values=past_key_values,
    )

  return forward


def _is_lfm3_rms_norm(module: nn.Module) -> bool:
  return (
      type(module).__name__.endswith('RMSNorm')
      and not isinstance(module, LiteRTLfm3RMSNorm)
      and hasattr(module, 'weight')
      and hasattr(module, 'variance_epsilon')
  )


def _is_lfm3_mlp(module: nn.Module) -> bool:
  return (
      not isinstance(module, FusedLfm3MLP)
      and hasattr(module, 'w1')
      and hasattr(module, 'w2')
      and hasattr(module, 'w3')
  )


def _is_lfm3_short_conv(module: nn.Module) -> bool:
  return (
      not isinstance(module, Lfm3LiteRTShortConv)
      and hasattr(module, 'conv')
      and hasattr(module, 'in_proj')
      and hasattr(module, 'out_proj')
      and hasattr(module, 'layer_idx')
  )


def _is_lfm3_attention(module: nn.Module) -> bool:
  return (
      not isinstance(module, FusedLfm3Attention)
      and hasattr(module, 'q_proj')
      and hasattr(module, 'k_proj')
      and hasattr(module, 'v_proj')
      and hasattr(module, 'o_proj')
      and hasattr(module, 'q_norm')
      and hasattr(module, 'k_norm')
      and hasattr(module, 'gate_proj')
  )


def _is_lfm3_decoder_layer(module: nn.Module) -> bool:
  return (
      hasattr(module, 'is_attention_layer')
      and hasattr(module, 'operator_norm')
      and hasattr(module, 'ffn_norm')
      and hasattr(module, 'feed_forward')
  )


def _is_lfm3_backbone(module: nn.Module) -> bool:
  return (
      hasattr(module, 'embed_tokens')
      and hasattr(module, 'layers')
      and hasattr(module, 'rotary_emb')
      and hasattr(module, 'embedding_norm')
  )


def _restore_lfm3_conv_layer_types(model_config: Any) -> None:
  """Restores `'conv'` entries if `transformers` v5 remapped custom-code layers.

  `transformers` v5's `PreTrainedConfig.validate_layer_type` remaps `'conv'` to
  `'linear_attention'` when `is_custom_code()` is true (`trust_remote_code`),
  which otherwise makes `LiteRTLMConvCacheLayer` and `build_executor_metadata`
  treat LFM3's short-convolution layers as Gated DeltaNet
  (`linear_key_head_dim`) layers.

  Args:
    model_config: Loaded HF `PretrainedConfig` (or outer config with
      `text_config`) to normalize in place.
  """
  for cfg in (model_config, getattr(model_config, 'text_config', None)):
    if cfg is None or hasattr(cfg, 'linear_key_head_dim'):
      continue
    layer_types = getattr(cfg, 'layer_types', None)
    if isinstance(layer_types, list) and 'linear_attention' in layer_types:
      cfg.layer_types = [
          'conv' if lt == 'linear_attention' else lt for lt in layer_types
      ]


def _default_lfm3_layer_types(num_hidden_layers: int) -> list[str]:
  """Builds the default tri-hybrid LFM3 layer schedule for `num_hidden_layers`."""
  out: list[str] = []
  attn_idx = 0
  for i in range(num_hidden_layers):
    if i == 0 or i % 2 == 1:
      out.append('conv')
    else:
      out.append(
          'full_attention' if attn_idx % 2 == 0 else 'sliding_attention'
      )
      attn_idx += 1
  return out


class Lfm3Config(_transformers.PretrainedConfig):
  """In-tree `PretrainedConfig` for LFM3 (`model_type = "lfm3"`)."""

  model_type = 'lfm3'
  _attention_layer_types = ('full_attention', 'sliding_attention')

  def __init__(
      self,
      vocab_size: int = 128000,
      hidden_size: int = 2048,
      intermediate_size: int = 7680,
      num_hidden_layers: int = 24,
      num_attention_heads: int = 16,
      num_key_value_heads: int | None = 4,
      head_dim: int | None = 128,
      conv_L_cache: int = 7,  # pylint: disable=invalid-name
      conv_bias: bool = False,
      sliding_window: int = 256,
      norm_eps: float = 1e-5,
      use_sandwich_norm: bool = True,
      max_position_embeddings: int = 262144,
      use_cache: bool = True,
      layer_types: list[str] | None = None,
      rope_parameters: dict[str, dict[str, Any]] | None = None,
      pad_token_id: int = 124893,
      bos_token_id: int = 124894,
      eos_token_id: int | list[int] = 124900,
      tie_word_embeddings: bool = True,
      **kwargs: Any,
  ):
    self.vocab_size = int(vocab_size)
    self.hidden_size = int(hidden_size)
    self.intermediate_size = int(intermediate_size)
    self.num_hidden_layers = int(num_hidden_layers)
    self.num_attention_heads = int(num_attention_heads)
    self.num_key_value_heads = int(
        num_attention_heads
        if num_key_value_heads is None
        else num_key_value_heads
    )
    self.head_dim = int(
        (self.hidden_size // self.num_attention_heads)
        if head_dim is None
        else head_dim
    )
    self.conv_L_cache = int(conv_L_cache)  # pylint: disable=invalid-name
    self.conv_bias = bool(conv_bias)
    self.sliding_window = int(sliding_window)
    self.norm_eps = float(norm_eps)
    self.use_sandwich_norm = bool(use_sandwich_norm)
    self.max_position_embeddings = int(max_position_embeddings)
    self.use_cache = bool(use_cache)
    requested_layers = list(
        layer_types or _default_lfm3_layer_types(self.num_hidden_layers)
    )
    self.layer_types = list(requested_layers)
    self.rope_parameters = dict(
        rope_parameters
        or {
            'full_attention': {
                'partial_rotary_factor': 0.5,
                'rope_theta': 1000000.0,
                'rope_type': 'default',
            },
            'sliding_attention': {
                'rope_theta': 10000.0,
                'rope_type': 'default',
            },
        }
    )
    super().__init__(
        pad_token_id=pad_token_id,
        bos_token_id=bos_token_id,
        eos_token_id=eos_token_id,
        tie_word_embeddings=tie_word_embeddings,
        **kwargs,
    )
    # Keep `'conv'` intact if `transformers` v5 remapped custom-code layer types
    # during `super().__init__`.
    self.layer_types = list(requested_layers)


class Lfm3RMSNorm(nn.Module):
  """Eager LFM3 RMSNorm computing variance in float32."""

  def __init__(self, hidden_size: int, eps: float = 1e-5):
    super().__init__()
    self.weight = nn.Parameter(torch.ones(hidden_size))
    self.variance_epsilon = eps

  def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    in_dtype = hidden_states.dtype
    x = hidden_states.to(torch.float32)
    var = x.pow(2).mean(-1, keepdim=True)
    x = x * torch.rsqrt(var + self.variance_epsilon)
    return self.weight * x.to(in_dtype)


class Lfm3RotaryEmbedding(nn.Module):
  """Per-layer-type RoPE supporting zero-tail `partial_rotary_factor < 1.0`."""

  def __init__(self, config: Lfm3Config):
    super().__init__()
    self.config = config
    self.layer_types = sorted(
        set(config.layer_types) & set(config.rope_parameters)
    )
    self.reset_inv_freq()

  def reset_inv_freq(self, device: torch.device | str = 'cpu') -> None:
    """Computes deterministic float32 `inv_freq` buffers off the meta device."""
    dim = self.config.head_dim
    for layer_type in self.layer_types:
      params = self.config.rope_parameters[layer_type]
      base = float(params['rope_theta'])
      factor = float(params.get('partial_rotary_factor', 1.0))
      rope_angles = int(factor * dim) // 2
      arange = torch.arange(
          0, 2 * rope_angles, 2, dtype=torch.float32, device=device
      )
      inv_freq = 1.0 / (base ** (arange / dim))
      zeros = torch.zeros(
          dim // 2 - rope_angles, dtype=torch.float32, device=device
      )
      inv_freq = torch.cat([inv_freq, zeros])
      self.register_buffer(f'{layer_type}_inv_freq', inv_freq, persistent=False)

  @torch.no_grad()
  def forward(
      self,
      x: torch.Tensor,
      position_ids: torch.Tensor,
      layer_type: str,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = getattr(self, f'{layer_type}_inv_freq')
    if getattr(inv_freq, 'is_meta', False):
      self.reset_inv_freq(device=x.device)
      inv_freq = getattr(self, f'{layer_type}_inv_freq')
    inv_freq = inv_freq.to(device=x.device, dtype=torch.float32)
    freqs = position_ids[..., None].float() * inv_freq
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype=x.dtype), emb.sin().to(dtype=x.dtype)


class Lfm3MLP(nn.Module):
  """SwiGLU feed-forward network (`w1` gate, `w3` up, `w2` down)."""

  def __init__(self, config: Lfm3Config):
    super().__init__()
    self.w1 = nn.Linear(
        config.hidden_size, config.intermediate_size, bias=False
    )
    self.w3 = nn.Linear(
        config.hidden_size, config.intermediate_size, bias=False
    )
    self.w2 = nn.Linear(
        config.intermediate_size, config.hidden_size, bias=False
    )

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Lfm3Attention(nn.Module):
  """Grouped-query attention with Q/K RMSNorm and per-head sigmoid gating."""

  def __init__(self, config: Lfm3Config, layer_idx: int):
    super().__init__()
    self.config = config
    self.layer_idx = layer_idx
    self.num_heads = config.num_attention_heads
    self.num_key_value_heads = config.num_key_value_heads
    self.head_dim = config.head_dim
    self.num_key_value_groups = self.num_heads // self.num_key_value_heads
    self.scaling = self.head_dim**-0.5
    self.is_causal = True
    self.q_proj = nn.Linear(
        config.hidden_size, self.num_heads * self.head_dim, bias=False
    )
    self.k_proj = nn.Linear(
        config.hidden_size,
        self.num_key_value_heads * self.head_dim,
        bias=False,
    )
    self.v_proj = nn.Linear(
        config.hidden_size,
        self.num_key_value_heads * self.head_dim,
        bias=False,
    )
    self.o_proj = nn.Linear(
        self.num_heads * self.head_dim, config.hidden_size, bias=False
    )
    self.q_norm = Lfm3RMSNorm(self.head_dim, eps=config.norm_eps)
    self.k_norm = Lfm3RMSNorm(self.head_dim, eps=config.norm_eps)
    self.gate_proj = nn.Linear(
        config.hidden_size, self.num_heads, bias=False
    )
    self.sliding_window = (
        config.sliding_window
        if config.layer_types[layer_idx] == 'sliding_attention'
        else None
    )

  def forward(
      self,
      hidden_states: torch.Tensor,
      position_embeddings: tuple[torch.Tensor, torch.Tensor],
      attention_mask: torch.Tensor | None,
      past_key_values: Any = None,
      **kwargs: Any,
  ) -> tuple[torch.Tensor, torch.Tensor | None]:
    input_shape = hidden_states.shape[:-1]
    q_shape = (*input_shape, self.num_heads, self.head_dim)
    kv_shape = (*input_shape, self.num_key_value_heads, self.head_dim)
    query_states = self.q_norm(
        self.q_proj(hidden_states).view(*q_shape)
    ).transpose(1, 2)
    key_states = self.k_norm(
        self.k_proj(hidden_states).view(*kv_shape)
    ).transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(*kv_shape).transpose(1, 2)

    cos, sin = position_embeddings
    query_states, key_states = _apply_rotary_pos_emb(
        query_states, key_states, cos, sin
    )
    if past_key_values is not None:
      key_states, value_states = past_key_values.update(
          key_states, value_states, self.layer_idx
      )
    attn_output, attn_weights = _eager_attention_forward(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        scaling=self.scaling,
        **kwargs,
    )
    gate = torch.sigmoid(self.gate_proj(hidden_states)).unsqueeze(-1)
    attn_output = (attn_output * gate).reshape(*input_shape, -1).contiguous()
    return self.o_proj(attn_output), attn_weights


class Lfm3ShortConv(nn.Module):
  """Causal depthwise gated short convolution (`conv_L_cache = 7`)."""

  def __init__(self, config: Lfm3Config, layer_idx: int):
    super().__init__()
    self.config = config
    self.layer_idx = layer_idx
    self.conv_kernel_size = config.conv_L_cache
    self.bias = config.conv_bias
    self.conv = nn.Conv1d(
        in_channels=config.hidden_size,
        out_channels=config.hidden_size,
        kernel_size=self.conv_kernel_size,
        groups=config.hidden_size,
        bias=self.bias,
        padding=self.conv_kernel_size - 1,
    )
    self.in_proj = nn.Linear(
        config.hidden_size, 3 * config.hidden_size, bias=self.bias
    )
    self.out_proj = nn.Linear(
        config.hidden_size, config.hidden_size, bias=self.bias
    )
    self.layer_type = config.layer_types[layer_idx]

  def forward(
      self,
      hidden_states: torch.Tensor,
      past_key_values: Any = None,
      attention_mask: torch.Tensor | None = None,
      seq_idx: torch.Tensor | None = None,
  ) -> torch.Tensor:
    del past_key_values, seq_idx
    if attention_mask is not None:
      hidden_states = hidden_states * attention_mask[:, :, None].to(
          hidden_states.dtype
      )
    bcx = self.in_proj(hidden_states).transpose(-1, -2)
    b_part, c_part, x_part = bcx.chunk(3, dim=-2)
    conv_in = b_part * x_part
    if attention_mask is not None:
      conv_in = conv_in * attention_mask[:, None, :].to(conv_in.dtype)
    conv_out = self.conv(conv_in.to(self.conv.weight.dtype))[
        ..., : conv_in.shape[-1]
    ].to(hidden_states.dtype)
    y = (c_part * conv_out).transpose(-1, -2).contiguous()
    return self.out_proj(y)


class Lfm3DecoderLayer(nn.Module):
  """Hybrid LFM3 decoder block (short conv or GQA + SwiGLU + sandwich norms)."""

  def __init__(self, config: Lfm3Config, layer_idx: int):
    super().__init__()
    self.is_attention_layer = (
        config.layer_types[layer_idx] in config._attention_layer_types
    )
    self.use_sandwich_norm = config.use_sandwich_norm
    if self.is_attention_layer:
      self.self_attn = Lfm3Attention(config, layer_idx)
    else:
      self.conv = Lfm3ShortConv(config, layer_idx)
    self.feed_forward = Lfm3MLP(config)
    self.operator_norm = Lfm3RMSNorm(config.hidden_size, eps=config.norm_eps)
    self.ffn_norm = Lfm3RMSNorm(config.hidden_size, eps=config.norm_eps)
    if self.use_sandwich_norm:
      self.post_operator_norm = Lfm3RMSNorm(
          config.hidden_size, eps=config.norm_eps
      )
      self.post_ffn_norm = Lfm3RMSNorm(config.hidden_size, eps=config.norm_eps)

  def forward(
      self,
      hidden_states: torch.Tensor,
      position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
      attention_mask: torch.Tensor | None = None,
      position_ids: torch.Tensor | None = None,
      past_key_values: Any = None,
      seq_idx: torch.Tensor | None = None,
      **kwargs: Any,
  ) -> torch.Tensor:
    residual = hidden_states
    if self.is_attention_layer:
      assert position_embeddings is not None
      hidden_states, _ = self.self_attn(
          hidden_states=self.operator_norm(hidden_states),
          position_embeddings=position_embeddings,
          attention_mask=attention_mask,
          position_ids=position_ids,
          past_key_values=past_key_values,
          **kwargs,
      )
    else:
      hidden_states = self.conv(
          hidden_states=self.operator_norm(hidden_states),
          past_key_values=past_key_values,
          attention_mask=attention_mask,
          seq_idx=seq_idx,
      )
    if self.use_sandwich_norm:
      hidden_states = self.post_operator_norm(hidden_states)
    hidden_states = hidden_states + residual

    ffn_out = self.feed_forward(self.ffn_norm(hidden_states))
    if self.use_sandwich_norm:
      ffn_out = self.post_ffn_norm(ffn_out)
    return hidden_states + ffn_out


def _build_eager_masks(
    config: Lfm3Config,
    seq_len: int,
    device: torch.device,
    dtype: torch.dtype,
    padding_mask_2d: torch.Tensor | None = None,
) -> dict[str, torch.Tensor | None]:
  """Builds causal, sliding-window, and conv padding masks for eager forward."""
  idx = torch.arange(seq_len, device=device)
  q_idx = idx[:, None]
  kv_idx = idx[None, :]
  neg_inf = torch.finfo(dtype).min

  causal_allow = kv_idx <= q_idx
  sliding_allow = causal_allow & ((q_idx - kv_idx) < config.sliding_window)
  if padding_mask_2d is not None:
    valid_kv = padding_mask_2d[:, None, None, :].bool()
  else:
    valid_kv = torch.ones((1, 1, 1, seq_len), dtype=torch.bool, device=device)

  full_mask = torch.where(
      causal_allow[None, None, :, :] & valid_kv,
      torch.zeros((1, 1, seq_len, seq_len), dtype=dtype, device=device),
      torch.full((1, 1, seq_len, seq_len), neg_inf, dtype=dtype, device=device),
  )
  sliding_mask = torch.where(
      sliding_allow[None, None, :, :] & valid_kv,
      torch.zeros((1, 1, seq_len, seq_len), dtype=dtype, device=device),
      torch.full((1, 1, seq_len, seq_len), neg_inf, dtype=dtype, device=device),
  )
  return {
      'full_attention': full_mask,
      'sliding_attention': sliding_mask,
      'conv': padding_mask_2d,
  }


class Lfm3Model(nn.Module):
  """In-tree `Lfm3Model` decoder backbone matching `LiquidAI/LFM3-*` weights."""

  def __init__(self, config: Lfm3Config):
    super().__init__()
    self.config = config
    self.embed_tokens = nn.Embedding(
        config.vocab_size, config.hidden_size, config.pad_token_id
    )
    self.layers = nn.ModuleList(
        [Lfm3DecoderLayer(config, i) for i in range(config.num_hidden_layers)]
    )
    self.rotary_emb = Lfm3RotaryEmbedding(config)
    self.embedding_norm = Lfm3RMSNorm(config.hidden_size, eps=config.norm_eps)

  def forward(
      self,
      input_ids: torch.Tensor | None = None,
      attention_mask: Any = None,
      position_ids: torch.Tensor | None = None,
      past_key_values: Any = None,
      inputs_embeds: torch.Tensor | None = None,
      use_cache: bool | None = None,
      **kwargs: Any,
  ) -> Any:
    del use_cache
    if inputs_embeds is None:
      assert input_ids is not None
      inputs_embeds = self.embed_tokens(input_ids)
    seq_len = inputs_embeds.shape[1]
    if position_ids is None:
      position_ids = torch.arange(seq_len, device=inputs_embeds.device)[None, :]
    if isinstance(attention_mask, dict):
      causal_masks = attention_mask
    else:
      causal_masks = _build_eager_masks(
          self.config,
          seq_len=seq_len,
          device=inputs_embeds.device,
          dtype=inputs_embeds.dtype,
          padding_mask_2d=attention_mask,
      )
    pos_embs = {
        lt: self.rotary_emb(inputs_embeds, position_ids, lt)
        for lt in self.rotary_emb.layer_types
    }
    hidden_states = inputs_embeds
    for i, layer in enumerate(self.layers[: self.config.num_hidden_layers]):
      lt = self.config.layer_types[i]
      hidden_states = layer(
          hidden_states,
          attention_mask=causal_masks.get(lt),
          position_embeddings=pos_embs.get(lt),
          position_ids=position_ids,
          past_key_values=past_key_values,
          **kwargs,
      )
    hidden_states = self.embedding_norm(hidden_states)
    return _transformers.modeling_outputs.BaseModelOutputWithPast(
        last_hidden_state=hidden_states,
        past_key_values=past_key_values,
    )


class Lfm3PreTrainedModel(_transformers.PreTrainedModel):
  """Base `PreTrainedModel` for in-tree LFM3 safetensors loading."""

  config_class = Lfm3Config
  base_model_prefix = 'model'
  _can_compile_fullgraph = True
  _supports_attention_backend = True

  def _init_weights(self, module: nn.Module) -> None:
    super()._init_weights(module)
    if isinstance(module, Lfm3RotaryEmbedding):
      module.reset_inv_freq()


class Lfm3ForCausalLM(Lfm3PreTrainedModel, _transformers.GenerationMixin):
  """In-tree `Lfm3ForCausalLM` loaded directly from `safetensors` weights."""

  _tied_weights_keys = {'lm_head.weight': 'model.embed_tokens.weight'}

  def __init__(self, config: Lfm3Config):
    super().__init__(config)
    self.model = Lfm3Model(config)
    self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
    self.post_init()
    self.generation_config = _transformers.GenerationConfig(
        do_sample=True,
        top_k=_DEFAULT_LFM3_SAMPLER_TOP_K,
        top_p=_DEFAULT_LFM3_SAMPLER_TOP_P,
        temperature=_DEFAULT_LFM3_SAMPLER_TEMPERATURE,
        pad_token_id=config.pad_token_id,
        bos_token_id=config.bos_token_id,
        eos_token_id=config.eos_token_id,
    )
    if getattr(config, 'tie_word_embeddings', True):
      self.lm_head.weight = self.model.embed_tokens.weight

  def get_input_embeddings(self) -> nn.Module:
    return self.model.embed_tokens

  def set_input_embeddings(self, value: nn.Module) -> None:
    assert isinstance(value, nn.Embedding)
    self.model.embed_tokens = value

  def get_output_embeddings(self) -> nn.Module:
    return self.lm_head

  def set_output_embeddings(self, new_embeddings: nn.Module) -> None:
    assert isinstance(new_embeddings, nn.Linear)
    self.lm_head = new_embeddings

  def forward(
      self,
      input_ids: torch.Tensor | None = None,
      attention_mask: Any = None,
      position_ids: torch.Tensor | None = None,
      past_key_values: Any = None,
      inputs_embeds: torch.Tensor | None = None,
      use_cache: bool | None = None,
      logits_to_keep: int | torch.Tensor = 0,
      **kwargs: Any,
  ) -> Any:
    outputs = self.model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_values=past_key_values,
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        **kwargs,
    )
    hidden_states = outputs.last_hidden_state
    slice_indices = (
        slice(-logits_to_keep, None)
        if isinstance(logits_to_keep, int)
        else logits_to_keep
    )
    logits = self.lm_head(hidden_states[:, slice_indices, :])
    return _transformers.modeling_outputs.CausalLMOutputWithPast(
        logits=logits,
        past_key_values=outputs.past_key_values,
    )


@extension.register_model_extension(override=False)
class Lfm3Extension(extension.ModelExtension):
  """Built-in `export_hf` extension for LiquidAI LFM3 (`model_type = "lfm3"`)."""

  model_types = ('lfm3',)
  is_causal_text_model = True
  fused_weight_specs = (
      extension.FusedWeightSpec('gate_up_proj', ('w1', 'w3'), dim=0),
      extension.FusedWeightSpec(
          'qkv_proj', ('q_proj', 'k_proj', 'v_proj'), dim=0
      ),
  )

  def get_export_defaults(
      self,
      config_dict: Mapping[str, Any],
      task: str | None = None,
      target: str = 'cpu_gpu',
  ) -> extension.ExportDefaults:
    """Returns default `TEXT_GENERATION` export settings for LFM3."""
    del config_dict, task
    is_npu = str(target or '').startswith('npu')
    return extension.ExportDefaults(
        task=extension.ExportTask.TEXT_GENERATION,
        export_kwargs={
            'quantization_recipe': (
                'dynamic_wi8_afp32' if is_npu else 'dynamic_wi4b32_afp32'
            ),
            'use_jinja_template': True,
            'externalize_embedder': False,
            'single_token_embedder': False,
        },
    )

  @contextlib.contextmanager
  def patch_context(self):
    """Prevents `transformers` v5 from remapping `'conv'` -> `'linear_attention'`."""
    cfg_utils = getattr(_transformers, 'configuration_utils', None)
    remap = getattr(cfg_utils, '_LEGACY_LAYER_TYPE_REMAP', None)
    had_conv = isinstance(remap, dict) and 'conv' in remap
    saved_conv = (
        remap.pop('conv') if had_conv and isinstance(remap, dict) else None
    )
    try:
      yield
    finally:
      if had_conv and isinstance(remap, dict):
        remap['conv'] = saved_conv

  def load_config(
      self,
      model_path: str,
      export_config: Any,
      trust_remote_code: bool = False,
  ) -> Any:
    del export_config, trust_remote_code
    config_dict, kwargs = _transformers.PretrainedConfig.get_config_dict(
        model_path, trust_remote_code=False
    )
    if config_dict.get('model_type', 'lfm3') != 'lfm3':
      return None
    return Lfm3Config.from_dict(config_dict, **kwargs)

  def get_hf_model_cls(
      self,
      task: Any,
      model_config: Any,
      export_config: Any,
  ) -> Any | None:
    del model_config, export_config
    task_val = getattr(task, 'value', task)
    if task_val in ('text_generation', 'auto', None):
      return Lfm3ForCausalLM
    return None

  def update_export_config(
      self,
      export_config: Any,
      model_config: Any,
  ) -> Any:
    _restore_lfm3_conv_layer_types(model_config)
    text_cfg = getattr(model_config, 'text_config', model_config)
    conv_cache = int(getattr(text_cfg, 'conv_L_cache', 0))
    if getattr(export_config, 'split_cache', False):
      raise ValueError(
          'Lfm3Extension does not support split_cache=True (hybrid short-conv '
          'state buffers require unified LiteRTLMCache).'
      )
    if (
        getattr(export_config, 'use_short_conv_composite', False)
        and conv_cache < 2
    ):
      raise ValueError(
          'Lfm3Extension requires conv_L_cache >= 2 for '
          f'use_short_conv_composite=True, got conv_L_cache={conv_cache}.'
      )
    return export_config

  @contextlib.contextmanager
  def patch_model(self, model: Any, export_config: Any):
    model_cfg = getattr(model, 'config', None)
    if model_cfg is not None:
      self.update_export_config(export_config, model_cfg)

    fuse_gate_up = bool(getattr(export_config, 'fuse_gate_up', False))
    use_swiglu = bool(getattr(export_config, 'use_swiglu_composite', False))
    fuse_qkv = bool(getattr(export_config, 'fuse_qkv', False))
    use_rope = bool(getattr(export_config, 'use_rope_composite', False))
    use_qkv_norm_rope = bool(
        getattr(export_config, 'use_qkv_norm_rope_composite', False)
    )
    use_short_conv = bool(
        getattr(export_config, 'use_short_conv_composite', False)
    )

    replaced_children: list[tuple[nn.Module, str, nn.Module]] = []
    replaced_class_forwards: dict[type[Any], Any] = {}

    decoder_layer_forward = _make_patched_decoder_layer_forward()

    def patch_tree(parent: nn.Module) -> None:
      if _is_lfm3_backbone(parent):
        cls = type(parent)
        if cls not in replaced_class_forwards:
          replaced_class_forwards[cls] = cls.forward
          cls.forward = _make_patched_lfm3_model_forward(
              cls.forward,
              use_rope_composite=use_rope or use_qkv_norm_rope,
          )

      if _is_lfm3_decoder_layer(parent):
        cls = type(parent)
        if cls not in replaced_class_forwards:
          replaced_class_forwards[cls] = cls.forward
          cls.forward = decoder_layer_forward

      for child_name, child in list(parent.named_children()):
        if (fuse_gate_up or use_swiglu) and _is_lfm3_mlp(child):
          setattr(
              parent,
              child_name,
              FusedLfm3MLP(child, use_swiglu_composite=use_swiglu),
          )
          replaced_children.append((parent, child_name, child))
        elif _is_lfm3_attention(child):
          setattr(
              parent,
              child_name,
              FusedLfm3Attention(
                  child,
                  fuse_qkv=fuse_qkv or use_qkv_norm_rope,
                  use_rope_composite=use_rope,
                  use_qkv_norm_rope_composite=use_qkv_norm_rope,
              ),
          )
          replaced_children.append((parent, child_name, child))
        elif _is_lfm3_short_conv(child):
          setattr(
              parent,
              child_name,
              Lfm3LiteRTShortConv(
                  child,
                  use_short_conv_composite=use_short_conv,
              ),
          )
          replaced_children.append((parent, child_name, child))
        elif _is_lfm3_rms_norm(child):
          setattr(parent, child_name, LiteRTLfm3RMSNorm(child))
          replaced_children.append((parent, child_name, child))
        else:
          patch_tree(child)

    if isinstance(model, nn.Module):
      patch_tree(model)

    try:
      yield
    finally:
      for module, child_name, original in reversed(replaced_children):
        setattr(module, child_name, original)
      for cls, orig_fwd in replaced_class_forwards.items():
        cls.forward = orig_fwd

  def build_llm_metadata(
      self,
      source_model_artifacts: Any,
      export_config: Any,
      exported_model_artifacts: Any,
      llm_metadata: Any,
  ) -> Any:
    del export_config, exported_model_artifacts
    template = getattr(llm_metadata, 'jinja_prompt_template', '')
    if template:
      template = history_stable_template(template)
      if '<tool_call>' in template or '<tool_response>' in template:
        template = unwrap_tool_response_template(template)
      llm_metadata.jinja_prompt_template = template
      if (
          '<think>' in template
          and 'enable_thinking' in template
          and hasattr(llm_metadata, 'supports_thinking')
      ):
        llm_metadata.supports_thinking = True
      if '<tool_call>' in template:
        if hasattr(llm_metadata, 'supports_function_calling'):
          llm_metadata.supports_function_calling = True
        if hasattr(llm_metadata, 'tool_call_config') and not (
            llm_metadata.HasField('tool_call_config')
        ):
          llm_metadata.tool_call_config.fence_start = '<tool_call>'
          llm_metadata.tool_call_config.fence_end = '</tool_call>'
          llm_metadata.tool_call_config.regex_syntax.tool_call_regex = (
              r'(?s)<function=([^>]+)>(.*?)</function>'
          )
          llm_metadata.tool_call_config.regex_syntax.argument_regex = (
              r'(?s)<parameter=([^>]+)>\s*(.*?)\s*</parameter>'
          )

    # Keep only integer EOS token IDs in `stop_tokens` (`<|im_end|>` = 124900)
    # rather than punctuation-prefixed multi-token string suffixes derived from
    # `'<|im_end|>\n'`.
    model_cfg = getattr(source_model_artifacts, 'model_config', None)
    text_cfg = getattr(model_cfg, 'text_config', model_cfg)
    eos_id = getattr(text_cfg, 'eos_token_id', None)
    eos_ids: list[int] = []
    if isinstance(eos_id, int):
      eos_ids = [eos_id]
    elif isinstance(eos_id, (list, tuple)):
      eos_ids = [int(tok) for tok in eos_id if isinstance(tok, int)]

    if eos_ids and hasattr(llm_metadata, 'stop_tokens'):
      del llm_metadata.stop_tokens[:]
      for tok_id in eos_ids:
        tu = llm_metadata.stop_tokens.add()
        tu.token_ids.ids.append(tok_id)

    return llm_metadata
