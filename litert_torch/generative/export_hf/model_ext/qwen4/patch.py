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
"""Runtime model and HF compatibility patches for Qwen4-Exp LiteRT export."""

import contextlib
import json
import os
from typing import Any, cast

from litert_torch.generative.export_hf.experimental.composites import qkv_norm_rope as qkv_norm_rope_composite
from litert_torch.generative.export_hf.experimental.composites import rope as rope_composite
from litert_torch.generative.export_hf.experimental.composites import swiglu as swiglu_composite
from litert_torch.generative.export_hf.model_ext import patches as patches_lib
from litert_torch.generative.export_hf.model_ext.qwen4 import modeling_qwen4_exp_static
from litert_torch.generative.export_hf.model_ext.qwen4 import qsa_composites
from litert_torch.generative.layers import normalization
import torch
from torch import nn
import transformers
from transformers.models.qwen4_moe import configuration_qwen4_moe
from transformers.models.qwen4_moe import modeling_qwen4_moe

_HF_COMPAT_APPLIED = False
_PATCHED_ATTR = "_qwen4_exp_litert_patched"


def _register_hf_auto_aliases() -> None:
  """Registers official `qwen4*` config and processor aliases in HF Auto*."""
  composite_cls = modeling_qwen4_exp_static.Qwen4ExpConfig
  text_cls = modeling_qwen4_exp_static.Qwen4ExpTextConfig
  vision_cls = modeling_qwen4_exp_static.Qwen4ExpVisionConfig
  alias_map = {
      "qwen4_exp": composite_cls,
      "qwen4_exp_text": text_cls,
      "qwen4_exp_vision": vision_cls,
      "qwen4": composite_cls,
      "qwen4_text": text_cls,
      "qwen4_moe": composite_cls,
      "qwen4_moe_text": text_cls,
      "qwen4_moe_vision": vision_cls,
      "qwen4_vision": vision_cls,
  }
  auto_cfg = getattr(transformers, "AutoConfig", None)
  if auto_cfg is not None and hasattr(auto_cfg, "register"):
    for alias, cls in alias_map.items():
      with contextlib.suppress(ValueError, KeyError):
        auto_cfg.register(alias, cls, exist_ok=True)
  try:
    from transformers.models.auto import image_processing_auto  # pylint: disable=g-import-not-at-top
    mapping_names = getattr(
        image_processing_auto, "IMAGE_PROCESSOR_MAPPING_NAMES", None
    )
    if mapping_names is not None and "qwen2_vl" in mapping_names:
      ref_entry = mapping_names["qwen2_vl"]
      for alias in ("qwen4_exp", "qwen4", "qwen4_moe"):
        if alias not in mapping_names:
          mapping_names[alias] = ref_entry
  except ImportError:
    pass

  auto_img = getattr(transformers, "AutoImageProcessor", None)
  if auto_img is not None and not getattr(
      auto_img, "_qwen4_fallback_patched", False
  ):
    try:
      orig_img_from_pretrained = auto_img.from_pretrained
    except ImportError:
      # Placeholder class when torchvision is unavailable: nothing to patch.
      return

    def _qwen4_safe_image_processor(
        pretrained_model_name_or_path: Any, *args: Any, **kwargs: Any
    ) -> Any:
      try:
        return orig_img_from_pretrained(
            pretrained_model_name_or_path, *args, **kwargs
        )
      except (OSError, ValueError, KeyError, ImportError):
        cfg_path = os.path.join(
            str(pretrained_model_name_or_path), "config.json"
        )
        if os.path.isfile(cfg_path):
          with contextlib.suppress(OSError, ValueError):
            with open(cfg_path, "r", encoding="utf-8") as f:
              mtype = json.load(f).get("model_type", "")
            if mtype in modeling_qwen4_exp_static.SUPPORTED_MODEL_TYPES:
              return None
        raise

    auto_img.from_pretrained = _qwen4_safe_image_processor
    auto_img._qwen4_fallback_patched = True  # pylint: disable=protected-access


def ensure_hf_qwen4_exp_compat() -> None:
  """Idempotently bridges HF `qwen4_exp` for Dense (`num_experts=0`) & QSA."""
  global _HF_COMPAT_APPLIED
  if _HF_COMPAT_APPLIED:
    return

  _register_hf_auto_aliases()
  cfg_cls = configuration_qwen4_moe.Qwen4MoeTextConfig
  orig_init = cfg_cls.__init__
  orig_validate = cfg_cls.validate_architecture

  def _compat_init(self: Any, *args: Any, **kwargs: Any) -> None:
    intermediate_size = kwargs.pop("intermediate_size", None)
    number_of_conv_states = kwargs.pop("number_of_conv_states", None)
    orig_init(self, *args, **kwargs)
    if intermediate_size is not None:
      self.intermediate_size = int(intermediate_size)
    if number_of_conv_states is not None:
      self.number_of_conv_states = int(number_of_conv_states)

  def _rewrite_qsa_layer_types(
      layer_types: list[str], has_idx: bool, target_qsa_name: str
  ) -> list[str]:
    rewritten: list[str] = []
    for lt in layer_types:
      if lt in ("qwen_sparse_attention", "indexed_attention"):
        rewritten.append(target_qsa_name)
      elif has_idx and lt == "full_attention":
        rewritten.append(target_qsa_name)
      else:
        rewritten.append(lt)
    return rewritten

  def _run_orig_validate_compat(cfg: Any) -> None:
    has_idx = (
        getattr(cfg, "indexer_n_heads", None) is not None
        and int(cfg.indexer_n_heads) > 0
    )
    if cfg.layer_types is not None:
      cfg.layer_types = _rewrite_qsa_layer_types(
          cfg.layer_types, has_idx, modeling_qwen4_exp_static.QSA_LAYER_TYPE
      )
    try:
      orig_validate(cfg)
    except ValueError as exc:
      if "Unsupported Qwen4" not in str(exc):
        raise
      # Newer `transformers` expects `"indexed_attention"` during
      # `validate_architecture`, whereas earlier `v5` snapshots expect
      # `"qwen_sparse_attention"`.
      cfg.layer_types = _rewrite_qsa_layer_types(
          cfg.layer_types or [], has_idx, "indexed_attention"
      )
      orig_validate(cfg)
    finally:
      if cfg.layer_types is not None:
        cfg.layer_types = _rewrite_qsa_layer_types(
            cfg.layer_types, has_idx, modeling_qwen4_exp_static.QSA_LAYER_TYPE
        )

  def _compat_validate(self: Any) -> None:
    if self.layer_types is not None:
      has_idx = (
          getattr(self, "indexer_n_heads", None) is not None
          and int(self.indexer_n_heads) > 0
      )
      self.layer_types = _rewrite_qsa_layer_types(
          self.layer_types, has_idx, modeling_qwen4_exp_static.QSA_LAYER_TYPE
      )
    if getattr(self, "num_experts", 0) == 0:
      saved_experts = self.num_experts
      saved_per_tok = self.num_experts_per_tok
      saved_moe_inter = self.moe_intermediate_size
      saved_shared_inter = self.shared_expert_intermediate_size
      try:
        self.num_experts = 1
        self.num_experts_per_tok = 1
        self.moe_intermediate_size = max(1, int(saved_moe_inter or 1))
        self.shared_expert_intermediate_size = max(
            1, int(saved_shared_inter or 1)
        )
        _run_orig_validate_compat(self)
      finally:
        self.num_experts = saved_experts
        self.num_experts_per_tok = saved_per_tok
        self.moe_intermediate_size = saved_moe_inter
        self.shared_expert_intermediate_size = saved_shared_inter
      return
    _run_orig_validate_compat(self)

  cfg_cls.__init__ = _compat_init
  cfg_cls.validate_architecture = _compat_validate
  validators = getattr(cfg_cls, "__class_validators__", None)
  if isinstance(validators, list):
    cfg_cls.__class_validators__ = [
        _compat_validate if v is orig_validate else v for v in validators
    ]

  layer_cls = modeling_qwen4_moe.Qwen4MoeTextDecoderLayer
  orig_layer_init = layer_cls.__init__

  def _compat_layer_init(self: Any, config: Any, layer_idx: int) -> None:
    if getattr(config, "num_experts", 0) == 0:
      nn.Module.__init__(self)
      self.layer_type = config.layer_types[layer_idx]
      if self.layer_type == "linear_attention":
        self.linear_attn = modeling_qwen4_moe.Qwen4MoeTextGatedDeltaNet(
            config, layer_idx
        )
      else:
        self.self_attn = modeling_qwen4_moe.Qwen4MoeTextAttention(
            config, layer_idx
        )
      inter_size = (
          getattr(config, "intermediate_size", None)
          or getattr(config, "shared_expert_intermediate_size", None)
          or config.hidden_size * 4
      )
      self.mlp = modeling_qwen4_moe.Qwen4MoeTextMLP(
          config, intermediate_size=inter_size
      )
      ple_ids = config.ple_layer_ids or []
      ple_idx = (
          ple_ids.index(layer_idx + 1) if (layer_idx + 1) in ple_ids else None
      )
      self.ple = (
          modeling_qwen4_moe.Qwen4MoeTextPLELayer(config, layer_idx, ple_idx)
          if ple_idx is not None
          else None
      )
      self.attn_hyper_connection = modeling_qwen4_moe.Qwen4MoeTextGatedResidual(
          config
      )
      self.mlp_hyper_connection = modeling_qwen4_moe.Qwen4MoeTextGatedResidual(
          config
      )
      return
    orig_layer_init(self, config, layer_idx)

  layer_cls.__init__ = _compat_layer_init

  causal_cls = modeling_qwen4_moe.Qwen4MoeForCausalLM
  orig_causal_init = causal_cls.__init__

  def _compat_causal_init(self: Any, config: Any, *args: Any, **kwargs: Any):
    config = modeling_qwen4_exp_static.unwrap_config(config)
    return orig_causal_init(self, config, *args, **kwargs)

  causal_cls.__init__ = _compat_causal_init
  _HF_COMPAT_APPLIED = True


class Qwen4ExpRMSNorm(nn.Module):
  """HLFB-fused RMSNorm with pre-shifted `(1 + weight)` scaling for V2 & GPU."""

  def __init__(
      self,
      dim: int,
      group_size: int | None = None,
      eps: float = 1e-6,
      add_unit_offset: bool = False,
  ):
    """Initializes the HLFB RMSNorm wrapper."""
    super().__init__()
    self.eps = float(eps)
    self.hidden_size = int(dim)
    self.group_size = int(group_size) if group_size is not None else None
    self.add_unit_offset = bool(add_unit_offset)
    self.weight = nn.Parameter(
        torch.zeros(dim, dtype=torch.float32)
        if self.add_unit_offset
        else torch.ones(dim, dtype=torch.float32)
    )

  def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """Applies `rms_norm_with_hlfb` in fp32 without mutating `self.weight`."""
    orig_dtype = hidden_states.dtype
    scale = (
        self.weight.to(torch.float32)
        if self.weight.dtype != torch.float32
        else self.weight
    )
    if self.add_unit_offset:
      scale = scale + 1.0

    if self.group_size is None:
      ones = torch.ones(
          (self.hidden_size,),
          dtype=torch.float32,
          device=hidden_states.device,
      )
      return normalization.rms_norm_with_hlfb(
          hidden_states.to(torch.float32), scale, self.eps, ones
      ).to(orig_dtype)

    num_groups = self.hidden_size // self.group_size
    unit_scale = torch.ones(
        (self.group_size,),
        dtype=torch.float32,
        device=hidden_states.device,
    )
    if hidden_states.shape[-1] == self.group_size:
      normed = normalization.rms_norm_with_hlfb(
          hidden_states.to(torch.float32), unit_scale, self.eps, unit_scale
      )
      flat_normed = normed.reshape(*hidden_states.shape[:-2], self.hidden_size)
      return (flat_normed * scale).reshape(hidden_states.shape).to(orig_dtype)

    orig_shape = hidden_states.shape
    grouped = hidden_states.reshape(
        *orig_shape[:-1], num_groups, self.group_size
    )
    normed = normalization.rms_norm_with_hlfb(
        grouped.to(torch.float32), unit_scale, self.eps, unit_scale
    )
    return (normed.reshape(orig_shape) * scale).to(orig_dtype)

  def extra_repr(self) -> str:
    """Returns module summary string."""
    return (
        f"{tuple(self.weight.shape)}, group_size={self.group_size},"
        f" eps={self.eps}"
    )


class FusedQwen4ExpMLP(nn.Module):
  """Fused `gate_up_proj` SwiGLU MLP compatible with `weights_loader` V2."""

  def __init__(
      self,
      original_mlp: Any,
      use_swiglu_composite: bool = False,
  ):
    """Initializes fused `gate_up_proj` from `gate_proj` and `up_proj`."""
    super().__init__()
    self.config = getattr(original_mlp, "config", None)
    self.hidden_size = int(original_mlp.gate_proj.in_features)
    self.intermediate_size = int(original_mlp.gate_proj.out_features)
    self.act_fn = original_mlp.act_fn
    if not isinstance(
        self.act_fn,
        (nn.SiLU, transformers.activations.SiLUActivation),
    ):
      raise ValueError(
          f"Expected SiLU activation for Qwen4-Exp MLP, got {type(self.act_fn)}"
      )
    self.down_proj = original_mlp.down_proj
    self.use_swiglu_composite = bool(use_swiglu_composite)

    gate_w = original_mlp.gate_proj.weight
    up_w = original_mlp.up_proj.weight
    fused_weight = torch.cat([gate_w.detach(), up_w.detach()], dim=0)
    self.gate_up_proj = nn.Linear(
        self.hidden_size,
        2 * self.intermediate_size,
        bias=False,
        device=fused_weight.device,
        dtype=fused_weight.dtype,
    )
    self.gate_up_proj.weight = nn.Parameter(fused_weight)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    """Computes fused SwiGLU projection."""
    gate_up = self.gate_up_proj(x)
    if self.use_swiglu_composite:
      return self.down_proj(swiglu_composite.apply_swiglu(gate_up))
    gate, up = gate_up.chunk(2, dim=-1)
    return self.down_proj(self.act_fn(gate) * up)


def get_rope_params(config: Any) -> tuple[float, float]:
  """Extracts `(rope_theta, partial_rotary_factor)` from a Qwen4 config."""
  cfg = modeling_qwen4_exp_static.unwrap_config(config)
  rope_base = 1000000.0
  partial_factor = 1.0
  rope_params = getattr(cfg, "rope_parameters", None)
  if isinstance(rope_params, dict):
    rope_base = float(rope_params.get("rope_theta", rope_base))
    partial_factor = float(
        rope_params.get("partial_rotary_factor", partial_factor)
    )
  elif rope_params is not None:
    rope_base = float(getattr(rope_params, "rope_theta", rope_base))
    partial_factor = float(
        getattr(rope_params, "partial_rotary_factor", partial_factor)
    )
  else:
    rope_base = float(getattr(cfg, "rope_theta", rope_base))
    partial_factor = float(
        getattr(cfg, "partial_rotary_factor", partial_factor)
    )
  return rope_base, partial_factor


def get_partial_rope_perm(
    config: Any,
    head_dim: int | None = None,
    device: torch.device | str = "cpu",
) -> torch.Tensor | None:
  """Returns the partial-rotary channel permutation for `odml.qkv_norm_rope`.

  Args:
    config: Qwen4 text or composite config, or `None`.
    head_dim: Explicit per-head dimension; defaults to `config.head_dim`.
    device: Device on which to allocate the permutation index tensor.

  Returns:
    A 1D `torch.long` permutation tensor of length `head_dim` when
    `0 < rotary_dim < head_dim`, or `None` when full rotary or `config is None`.
  """
  if config is None:
    return None
  cfg = modeling_qwen4_exp_static.unwrap_config(config)
  resolved_head_dim = int(
      head_dim
      or getattr(cfg, "head_dim", None)
      or (cfg.hidden_size // cfg.num_attention_heads)
  )
  _, partial_factor = get_rope_params(cfg)
  rotary_dim = int(resolved_head_dim * partial_factor)
  if not (0 < rotary_dim < resolved_head_dim):
    return None
  half_rot = rotary_dim // 2
  half_dim = resolved_head_dim // 2
  first_pass_len = half_dim - half_rot
  pass_indices = torch.arange(rotary_dim, resolved_head_dim, device=device)
  perm = torch.empty(resolved_head_dim, dtype=torch.long, device=device)
  perm[:half_rot] = torch.arange(half_rot, device=device)
  perm[half_rot:half_dim] = pass_indices[:first_pass_len]
  perm[half_dim : half_dim + half_rot] = torch.arange(
      half_rot, rotary_dim, device=device
  )
  perm[half_dim + half_rot :] = pass_indices[first_pass_len:]
  return perm


class FusedQwen4ExpAttention(nn.Module):
  """Fused QKV attention supporting `odml.qkv_norm_rope` and QSA `indexer`."""

  def __init__(
      self,
      original_attn: modeling_qwen4_exp_static.Qwen4ExpStaticAttention,
      fuse_qkv: bool = True,
      use_rope_composite: bool = False,
      use_qkv_norm_rope_composite: bool = False,
  ):
    """Initializes fused `qkv_proj` over `Qwen4ExpStaticAttention`."""
    super().__init__()
    self.config = original_attn.config
    self.layer_idx = original_attn.layer_idx
    self.head_dim = original_attn.head_dim
    self.num_heads = original_attn.num_heads
    self.num_key_value_heads = original_attn.num_key_value_heads
    self.num_key_value_groups = original_attn.num_key_value_groups
    self.scaling = original_attn.scaling
    self.is_causal = original_attn.is_causal
    self.attention_dropout = original_attn.attention_dropout

    self.q_norm = original_attn.q_norm
    self.k_norm = original_attn.k_norm
    self.o_proj = original_attn.o_proj
    self.indexer = original_attn.indexer
    self.fuse_qkv = bool(fuse_qkv or use_qkv_norm_rope_composite)
    self.use_rope_composite = bool(use_rope_composite)
    self.use_qkv_norm_rope_composite = bool(use_qkv_norm_rope_composite)

    self.q_size = int(original_attn.q_proj.out_features)
    self.k_size = int(original_attn.k_proj.out_features)
    self.v_size = int(original_attn.v_proj.out_features)
    self.q_only_size = self.num_heads * self.head_dim
    self.gate_size = self.num_heads * self.head_dim
    self.qkv_only_size = self.q_only_size + self.k_size + self.v_size

    if self.fuse_qkv:
      has_bias = original_attn.q_proj.bias is not None
      total_out = self.q_size + self.k_size + self.v_size
      perm: torch.Tensor | None = None
      if self.use_qkv_norm_rope_composite:
        q_raw_w = original_attn.q_proj.weight.detach().view(
            self.num_heads, 2, self.head_dim, -1
        )
        q_only_w = q_raw_w[:, 0, :, :].clone()
        gate_w = q_raw_w[:, 1, :, :].reshape(self.gate_size, -1)
        k_w = (
            original_attn.k_proj.weight.detach()
            .view(self.num_key_value_heads, self.head_dim, -1)
            .clone()
        )
        v_w = original_attn.v_proj.weight.detach()
        if not q_only_w.is_meta:
          perm = get_partial_rope_perm(
              self.config, head_dim=self.head_dim, device=q_only_w.device
          )
          if perm is not None:
            q_only_w = q_only_w[:, perm, :]
            k_w = k_w[:, perm, :]
        self.q_norm = self._build_composite_rms_norm(self.q_norm, perm)
        self.k_norm = self._build_composite_rms_norm(self.k_norm, perm)
        fused_w = torch.cat(
            [
                q_only_w.reshape(self.q_only_size, -1),
                k_w.reshape(self.k_size, -1),
                v_w,
                gate_w,
            ],
            dim=0,
        )
      else:
        fused_w = torch.cat(
            [
                original_attn.q_proj.weight.detach(),
                original_attn.k_proj.weight.detach(),
                original_attn.v_proj.weight.detach(),
            ],
            dim=0,
        )
      self.qkv_proj = nn.Linear(
          self.config.hidden_size,
          total_out,
          bias=has_bias,
          device=fused_w.device,
          dtype=fused_w.dtype,
      )
      self.qkv_proj.weight = nn.Parameter(fused_w)
      if has_bias:
        assert original_attn.q_proj.bias is not None
        assert original_attn.k_proj.bias is not None
        assert original_attn.v_proj.bias is not None
        if self.use_qkv_norm_rope_composite:
          q_raw_b = original_attn.q_proj.bias.detach().view(
              self.num_heads, 2, self.head_dim
          )
          q_only_b = q_raw_b[:, 0, :].clone()
          gate_b = q_raw_b[:, 1, :].reshape(self.gate_size)
          k_b = (
              original_attn.k_proj.bias.detach()
              .view(self.num_key_value_heads, self.head_dim)
              .clone()
          )
          v_b = original_attn.v_proj.bias.detach()
          if perm is not None and not q_only_b.is_meta:
            q_only_b = q_only_b[:, perm]
            k_b = k_b[:, perm]
          fused_b = torch.cat(
              [
                  q_only_b.reshape(self.q_only_size),
                  k_b.reshape(self.k_size),
                  v_b,
                  gate_b,
              ],
              dim=0,
          )
        else:
          fused_b = torch.cat(
              [
                  original_attn.q_proj.bias.detach(),
                  original_attn.k_proj.bias.detach(),
                  original_attn.v_proj.bias.detach(),
              ],
              dim=0,
          )
        self.qkv_proj.bias = nn.Parameter(fused_b)
    else:
      self.q_proj = original_attn.q_proj
      self.k_proj = original_attn.k_proj
      self.v_proj = original_attn.v_proj

  def _build_composite_rms_norm(
      self, norm_module: nn.Module, perm: torch.Tensor | None
  ) -> Qwen4ExpRMSNorm:
    eps = float(
        getattr(norm_module, "eps", getattr(self.config, "rms_norm_eps", 1e-6))
    )
    raw_weight = cast(torch.Tensor, norm_module.weight)
    if raw_weight.is_meta:
      weight = torch.empty_like(raw_weight, dtype=torch.float32)
    else:
      weight = raw_weight.detach().to(torch.float32).clone()
      if getattr(norm_module, "add_unit_offset", True):
        weight = weight + 1.0
      if perm is not None:
        weight = weight[perm]
    composite_norm = Qwen4ExpRMSNorm(
        int(weight.shape[0]), eps=eps, add_unit_offset=False
    )
    composite_norm.weight = nn.Parameter(
        weight, requires_grad=bool(raw_weight.requires_grad)
    )
    return composite_norm

  def _get_rope_params(self) -> tuple[float, float]:
    return get_rope_params(self.config)

  def forward(
      self,
      hidden_states: torch.Tensor,
      position_embeddings: tuple[torch.Tensor, torch.Tensor],
      attention_mask: torch.Tensor | None = None,
      past_key_values: Any = None,
      block_position_embeddings: (
          tuple[torch.Tensor, torch.Tensor] | None
      ) = None,
      **kwargs: Any,
  ) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Runs QSA indexer, fused QKV projection, QK-Norm, RoPE, and SDPA."""
    past_key_values = patches_lib.resolve_cache(past_key_values, kwargs)
    use_qsa_composites = False
    layer_cache = None
    if past_key_values is not None and hasattr(past_key_values, "layers"):
      if self.layer_idx < len(past_key_values.layers):
        layer_cache = past_key_values.layers[self.layer_idx]
        if (
            getattr(layer_cache, "indexer_ring_k", None) is not None
            and getattr(layer_cache, "indexer_block_k", None) is not None
            and not getattr(self.indexer, "disable_indexer", False)
            and attention_mask is not None
        ):
          use_qsa_composites = True

    topk_block_indices = None
    if use_qsa_composites:
      topk_block_indices = self.indexer.forward_composites(
          hidden_states,
          position_embeddings,
          attention_mask,
          past_key_values,
          block_position_embeddings=block_position_embeddings,
      )
    else:
      selected_token_mask = self.indexer(
          hidden_states,
          position_embeddings,
          attention_mask,
          past_key_values,
          block_position_embeddings=block_position_embeddings,
      )
      if selected_token_mask is not None and attention_mask is not None:
        kwargs["sdpa_is_causal"] = False
        if attention_mask.is_floating_point():
          attention_mask = attention_mask + selected_token_mask
        else:
          attention_mask = attention_mask & selected_token_mask

    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)
    seq_len = hidden_states.shape[1]

    if self.use_qkv_norm_rope_composite and self.fuse_qkv:
      qkvg = self.qkv_proj(hidden_states)
      qkv, gate = qkvg.split([self.qkv_only_size, self.gate_size], dim=-1)
      position_ids = kwargs.get("position_ids")
      if position_ids is None:
        position_ids = torch.arange(
            seq_len, device=hidden_states.device
        ).unsqueeze(0)
      elif position_ids.ndim == 1:
        position_ids = position_ids.unsqueeze(0)
      rope_base, partial_factor = self._get_rope_params()
      effective_base = (
          rope_base ** (1.0 / partial_factor)
          if 0.0 < partial_factor < 1.0
          else rope_base
      )
      eps = float(
          getattr(
              self.q_norm, "eps", getattr(self.config, "rms_norm_eps", 1e-6)
          )
      )
      qkv_orig_dtype = qkv.dtype
      query_states, key_states, value_states = (
          qkv_norm_rope_composite.apply_qkv_norm_rope(
              qkv.float(),
              position_ids,
              self.q_norm.weight,
              self.k_norm.weight,
              num_heads=self.num_heads,
              num_kv_heads=self.num_key_value_heads,
              head_dim=self.head_dim,
              base=effective_base,
              eps=eps,
              proportion=partial_factor,
          )
      )
      query_states = query_states.to(qkv_orig_dtype)
      key_states = key_states.to(qkv_orig_dtype)
      value_states = value_states.to(qkv_orig_dtype)
    else:
      if self.fuse_qkv:
        qkv = self.qkv_proj(hidden_states)
        q_raw, k_raw, v_raw = qkv.split(
            [self.q_size, self.k_size, self.v_size], dim=-1
        )
      else:
        q_raw = self.q_proj(hidden_states)
        k_raw = self.k_proj(hidden_states)
        v_raw = self.v_proj(hidden_states)

      query_states, gate = torch.chunk(
          q_raw.view(*input_shape, -1, self.head_dim * 2), 2, dim=-1
      )
      gate = gate.reshape(*input_shape, -1)

      query_states = self.q_norm(query_states.view(hidden_shape)).transpose(
          1, 2
      )
      key_states = self.k_norm(k_raw.view(hidden_shape)).transpose(1, 2)
      value_states = v_raw.view(hidden_shape).transpose(1, 2)

      if self.use_rope_composite:
        position_ids = kwargs.get("position_ids")
        if position_ids is None:
          position_ids = torch.arange(
              seq_len, device=hidden_states.device
          ).unsqueeze(0)
        elif position_ids.ndim == 1:
          position_ids = position_ids.unsqueeze(0)
        rope_base, partial_factor = self._get_rope_params()
        rotary_dim = int(self.head_dim * partial_factor)
        if rotary_dim == self.head_dim:
          query_states = rope_composite.apply_mldrift_compatible_rope(
              query_states, position_ids, base=rope_base, head_dim=self.head_dim
          )
          key_states = rope_composite.apply_mldrift_compatible_rope(
              key_states, position_ids, base=rope_base, head_dim=self.head_dim
          )
        else:
          q_rot, q_pass = (
              query_states[..., :rotary_dim],
              query_states[..., rotary_dim:],
          )
          k_rot, k_pass = (
              key_states[..., :rotary_dim],
              key_states[..., rotary_dim:],
          )
          q_rot = rope_composite.apply_mldrift_compatible_rope(
              q_rot, position_ids, base=rope_base, head_dim=rotary_dim
          )
          k_rot = rope_composite.apply_mldrift_compatible_rope(
              k_rot, position_ids, base=rope_base, head_dim=rotary_dim
          )
          query_states = torch.cat([q_rot.to(q_pass.dtype), q_pass], dim=-1)
          key_states = torch.cat([k_rot.to(k_pass.dtype), k_pass], dim=-1)
      else:
        cos, sin = position_embeddings
        cos = cos[:, -seq_len:, :]
        sin = sin[:, -seq_len:, :]
        query_states, key_states = (
            modeling_qwen4_exp_static.apply_rotary_pos_emb(
                query_states, key_states, cos, sin
            )
        )

    if past_key_values is not None:
      key_states, value_states = past_key_values.update(
          key_states, value_states, self.layer_idx
      )
      uses_gpu_sdpa = bool(
          kwargs.get("apply_gpu_composites", False)
          or kwargs.get("use_sdpa_composite", False)
          or kwargs.get("sdpa_use_composite", False)
      )
      if (
          not uses_gpu_sdpa
          and isinstance(key_states, torch.Tensor)
          and key_states.dtype != query_states.dtype
      ):
        key_states = key_states.to(query_states.dtype)
        value_states = value_states.to(query_states.dtype)
      elif (
          uses_gpu_sdpa
          and kwargs.get("sdpa_query_in_cache_dtype", True)
          and isinstance(key_states, torch.Tensor)
          and key_states.is_floating_point()
          and key_states.dtype != query_states.dtype
      ):
        # Keep Q, K and V in one dtype at the `odml.sdpa_transposed` boundary
        # (e.g. an fp16 KV cache with fp32 activations). A mixed boundary makes
        # the ML Drift decomposed SDPA convert the cache to fp32 runtime
        # weights, which fails Metal shader compilation for head_dim > 128.
        query_states = query_states.to(key_states.dtype)

    if use_qsa_composites and topk_block_indices is not None:
      assert layer_cache is not None and attention_mask is not None
      attn_output = qsa_composites.apply_sparse_sdpa_transposed(
          query=query_states,
          key_cache=key_states,
          value_cache=value_states,
          topk_block_indices=topk_block_indices,
          attention_mask=attention_mask,
          compress_ratio=self.indexer.compress_ratio,
          block_topk=self.indexer.block_topk,
          scale=self.scaling,
          k_ts_idx=int(getattr(layer_cache, "k_ts_idx", 2)),
          v_ts_idx=int(getattr(layer_cache, "v_ts_idx", 3)),
          scale_k=getattr(layer_cache, "kv_scale_k", None),
          scale_v=getattr(layer_cache, "kv_scale_v", None),
          k_bits=int(getattr(layer_cache, "kv_k_bits", 8)),
          v_bits=int(getattr(layer_cache, "kv_v_bits", 8)),
      )
      attn_weights = None
    else:
      attn_impl = getattr(self.config, "_attn_implementation", "eager")
      attention_interface = modeling_qwen4_exp_static.get_attention_interface(
          attn_impl
      )
      attn_output, attn_weights = attention_interface(
          self,
          query_states,
          key_states,
          value_states,
          attention_mask,
          dropout=0.0 if not self.training else self.attention_dropout,
          scaling=self.scaling,
          **kwargs,
      )
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = attn_output * torch.sigmoid(gate)
    attn_output = self.o_proj(attn_output)
    return attn_output, attn_weights


def apply_qwen4_exp_model_patches(
    model: nn.Module, export_config: Any
) -> list[tuple[nn.Module, str, nn.Module | None]]:
  """Replaces Qwen4-Exp static submodules with fused / composite equivalents."""
  if getattr(model, _PATCHED_ATTR, False):
    return []

  fuse_gate_up = bool(getattr(export_config, "fuse_gate_up", False))
  fuse_qkv = bool(getattr(export_config, "fuse_qkv", False))
  use_rope = bool(getattr(export_config, "use_rope_composite", False))
  use_swiglu = bool(getattr(export_config, "use_swiglu_composite", False))
  use_qkv_norm_rope = bool(
      getattr(export_config, "use_qkv_norm_rope_composite", False)
  )
  extra_kwargs = getattr(export_config, "extra_kwargs", None) or {}
  use_fused_gdn = bool(
      extra_kwargs.get(
          "use_fused_gdn", getattr(export_config, "use_fused_gdn", True)
      )
  )
  gdn_mode = int(
      extra_kwargs.get("gdn_mode", getattr(export_config, "gdn_mode", 0))
  )
  gdn_use_fp32 = bool(
      extra_kwargs.get(
          "gdn_use_fp32", getattr(export_config, "gdn_use_fp32", True)
      )
  )
  use_short_conv = bool(
      extra_kwargs.get(
          "use_short_conv_composite",
          getattr(export_config, "use_short_conv_composite", True),
      )
  )
  fuse_gdn_zba = bool(
      extra_kwargs.get("fuse_gdn_zba", fuse_qkv and use_fused_gdn)
  )
  use_hc_composites = bool(extra_kwargs.get("use_hc_composites", False))
  fuse_hc_down_inject = bool(
      extra_kwargs.get("fuse_hc_down_inject", use_hc_composites)
  )

  replaced: list[tuple[nn.Module, str, nn.Module | None]] = []

  def _replace(module: nn.Module) -> None:
    if hasattr(module, "forward_hc_composite"):
      module.use_hc_composites = use_hc_composites
      if (
          fuse_hc_down_inject
          and getattr(module, "input_mix_down_inject", None) is None
          and getattr(module, "block_inject_weight", None) is not None
      ):
        module.fuse_down_inject()
        replaced.append((module, "input_mix_down_inject", None))
    if hasattr(module, "use_fused_gdn") and hasattr(module, "gdn_mode"):
      module.use_fused_gdn = use_fused_gdn
      module.gdn_mode = gdn_mode
      head_k_dim = int(getattr(module, "head_k_dim", 128))
      head_v_dim = int(getattr(module, "head_v_dim", 128))
      num_k_heads = int(getattr(module, "num_k_heads", 1))
      num_v_heads = int(getattr(module, "num_v_heads", 1))
      valid_block_dims = (
          head_k_dim == 128
          and 16 <= head_v_dim <= 128
          and head_v_dim % 16 == 0
          and num_k_heads > 0
          and num_v_heads >= num_k_heads
          and num_v_heads % num_k_heads == 0
      )
      if hasattr(module, "use_fused_gdn_block") and not valid_block_dims:
        module.use_fused_gdn_block = False
    if fuse_gdn_zba and hasattr(module, "fuse_zba_projections"):
      module.fuse_zba_projections()
      replaced.append((module, "in_proj_zba", None))
    if hasattr(module, "use_fp32"):
      module.use_fp32 = gdn_use_fp32
    if hasattr(module, "use_short_conv_composite"):
      module.use_short_conv_composite = use_short_conv

    rms_norm_types = (modeling_qwen4_exp_static.Qwen4ExpTextRMSNorm,)
    mlp_types = (modeling_qwen4_exp_static.Qwen4ExpTextMLP,)
    for child_name, child in module.named_children():
      if isinstance(child, rms_norm_types):
        dim = int(child.weight.shape[0])
        fused_norm = Qwen4ExpRMSNorm(
            dim,
            group_size=child.group_size,
            eps=child.eps,
            add_unit_offset=False,
        )
        if child.weight.is_meta:
          fused_norm.weight = nn.Parameter(
              torch.empty_like(child.weight, dtype=torch.float32),
              requires_grad=child.weight.requires_grad,
          )
        else:
          with torch.no_grad():
            fused_norm.weight = nn.Parameter(
                child.weight.detach().to(torch.float32) + 1.0,
                requires_grad=child.weight.requires_grad,
            )
        setattr(module, child_name, fused_norm)
        replaced.append((module, child_name, child))
      elif (fuse_gate_up or use_swiglu) and isinstance(child, mlp_types):
        fused_mlp = FusedQwen4ExpMLP(child, use_swiglu_composite=use_swiglu)
        setattr(module, child_name, fused_mlp)
        replaced.append((module, child_name, child))
      elif isinstance(child, modeling_qwen4_exp_static.Qwen4ExpStaticAttention):
        _replace(child)
        if fuse_qkv or use_rope or use_qkv_norm_rope:
          fused_attn = FusedQwen4ExpAttention(
              child,
              fuse_qkv=fuse_qkv or use_qkv_norm_rope,
              use_rope_composite=use_rope,
              use_qkv_norm_rope_composite=use_qkv_norm_rope,
          )
          setattr(module, child_name, fused_attn)
          replaced.append((module, child_name, child))
      else:
        _replace(child)

  _replace(model)
  setattr(model, _PATCHED_ATTR, True)
  return replaced


@contextlib.contextmanager
def patch_qwen4_exp_model(model: nn.Module, export_config: Any):
  """Context manager patching `Qwen4ExpStaticForCausalLM` around tracing."""
  target: nn.Module | None = None
  if isinstance(
      model,
      (
          modeling_qwen4_exp_static.Qwen4ExpStaticForCausalLM,
          modeling_qwen4_exp_static.Qwen4ExpStaticModel,
      ),
  ):
    target = model
  elif hasattr(model, "static_model") and isinstance(
      model.static_model,
      modeling_qwen4_exp_static.Qwen4ExpStaticForCausalLM,
  ):
    target = model.static_model

  replaced = (
      apply_qwen4_exp_model_patches(target, export_config)
      if target is not None
      else []
  )
  try:
    yield
  finally:
    for module, name, original in reversed(replaced):
      if original is None:
        if hasattr(module, name):
          delattr(module, name)
      else:
        setattr(module, name, original)
    if target is not None and hasattr(target, _PATCHED_ATTR):
      delattr(target, _PATCHED_ATTR)
