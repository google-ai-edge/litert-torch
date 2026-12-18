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
"""Patch for NemotronH (Mamba2, MLP, MoE and attention layers).

`NemotronHMamba2Mixer` has the attribute names and the forward of the
GraniteMoeHybrid Mamba2 mixer, so its layers are exported with the same
`mamba2_mixer_forward`; see `granitemoehybrid/patch.py`. The differences are
read from the mixer itself: the time step limit is `(time_step_min, inf)` and
the gated norm is grouped. The MLP and MoE layers keep no state and get a
`LiteRTLMStatelessCacheLayer` in the cache.

`NemotronHBlock` builds its mixer from the module-level `MIXER_TYPES` dict, so
the forward is bound to the mixer instances of the loaded model rather than
swapped on the module attribute. In transformers 5.16.1 the block calls the
mixer without the keyword arguments of the model call, so the prefill
`valid_mask` reaches the mixer through the hooks of `patch_mamba2_mixers`. The
mask is computed from the positions of the chunk; see `_mark_pads_by_position`.

`NemotronHTopkRouter` selects the experts of a token with `torch.topk`, which
Converter V2 lowers to a `stablehlo.sort` that the flatbuffer exporter rejects.
The routers are exported with `topk_router_forward`, which emits a
`tfl.topk_v2`.
"""

import contextlib
import types
from typing import Any

# Registers torch.ops.tfl.* custom ops.
from litert_torch.backend.torch_tfl import _ops as _
from litert_torch.generative.export_hf.model_ext import patches as patches_lib
from litert_torch.generative.export_hf.model_ext.granitemoehybrid import patch as granitemoehybrid_patch
from litert_torch.generative.layers import normalization
import torch
import torch.nn.functional as F
from transformers.models.nemotron_h import configuration_nemotron_h
from transformers.models.nemotron_h import modeling_nemotron_h


class NemotronHRMSNorm(torch.nn.Module):
  """RMSNorm with the HLFB `odml.rms_norm` composite, computed in float32."""

  def __init__(self, hidden_size: int, eps: float = 1e-6):
    super().__init__()
    self.weight = torch.nn.Parameter(torch.ones(hidden_size))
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

  def extra_repr(self):
    return f"{self.hidden_size}, eps={self.variance_epsilon}"


def _check_config() -> configuration_nemotron_h.NemotronHConfig:
  return configuration_nemotron_h.NemotronHConfig(
      hidden_size=64,
      layers_block_type=["linear_attention"],
      mamba_num_heads=8,
      mamba_head_dim=16,
      ssm_state_size=16,
      n_groups=2,
      conv_kernel=4,
      chunk_size=8,
  )


@patches_lib.register_patch(["nemotron_h"])
@contextlib.contextmanager
def nemotron_h_litert_patch():
  """Builds the model with `NemotronHRMSNorm` above.

  The same swap as `granitemoehybrid_litert_patch`, for the same reason: the
  HLFB RMSNorm of `core/patches.py` reaches only modeling modules imported
  after it.
  """
  print("NemotronH patch applied.")
  original_norm = modeling_nemotron_h.NemotronHRMSNorm
  modeling_nemotron_h.NemotronHRMSNorm = NemotronHRMSNorm  # pyrefly: ignore[bad-assignment]
  try:
    yield
  finally:
    modeling_nemotron_h.NemotronHRMSNorm = original_norm


def topk_router_forward(
    self: Any, hidden_states: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Forward of `NemotronHTopkRouter` for export, with a `tfl.topk_v2`.

  The same routing as transformers for a single group of experts
  (`n_group == 1`), where every expert is a candidate of every token. The
  experts of a token are ordered by descending score.

  Args:
    self: The router.
    hidden_states: Tokens, `[..., hidden_size]`.

  Returns:
    The router logits `[num_tokens, num_experts]`, and the routing weights and
    the int32 indices of the experts of each token, `[num_tokens, top_k]`.
  """
  hidden_states = hidden_states.view(-1, self.hidden_dim)
  router_logits = F.linear(
      hidden_states.type(torch.float32), self.weight.type(torch.float32)
  )
  scores = router_logits.sigmoid()
  scores_for_choice = scores + self.e_score_correction_bias
  _, top_k_index = torch.ops.tfl.topk_v2(scores_for_choice, self.top_k)
  # The routing weights are the scores without the correction bias. Indexing
  # with `top_k_index` is not exportable, so a one-hot mask selects them.
  expert_ids = torch.arange(
      self.num_experts, dtype=top_k_index.dtype, device=top_k_index.device
  )
  is_expert = top_k_index.unsqueeze(-1) == expert_ids
  top_k_weights = (is_expert.to(scores.dtype) * scores.unsqueeze(1)).sum(dim=-1)
  if self.norm_topk_prob:
    denominator = top_k_weights.sum(dim=-1, keepdim=True) + 1e-20
    top_k_weights = top_k_weights / denominator
  top_k_weights = top_k_weights * self.routed_scaling_factor
  return router_logits, top_k_weights, top_k_index


@contextlib.contextmanager
def _patch_topk_routers(model: torch.nn.Module):
  """Binds `topk_router_forward` to every MoE router of `model`.

  Args:
    model: The model to patch.

  Yields:
    The patched routers.

  Raises:
    NotImplementedError: If a router has more than one group of experts.
  """
  routers = [
      m
      for m in model.modules()
      if isinstance(m, modeling_nemotron_h.NemotronHTopkRouter)
  ]
  if any(router.num_group != 1 for router in routers):
    raise NotImplementedError(
        "The export of NemotronH MoE routers with more than one group of"
        " experts (n_group > 1) is not supported."
    )
  for router in routers:
    router.forward = types.MethodType(topk_router_forward, router)
  try:
    yield routers
  finally:
    for router in routers:
      del router.forward


@contextlib.contextmanager
def _mark_pads_by_position(model: torch.nn.Module):
  """Marks the pads of a prefill chunk by their positions.

  The export marks the positions that hold the pad token as pads. The pad token
  of the Nemotron tokenizers is `<|im_end|>`, which also ends every turn of a
  prompt, so the Mamba2 layers would skip those tokens. The runtime gives every
  pad the position 0, so a position is real when it is the first of the chunk
  or greater than the position before it.

  Args:
    model: The model to patch.

  Yields:
    None.
  """

  def replace_valid_mask(module, args, kwargs):
    del module
    position_ids = kwargs.get("position_ids")
    if kwargs.get("valid_mask") is None or position_ids is None:
      return None
    first = torch.ones_like(position_ids[:, :1], dtype=torch.bool)
    increasing = position_ids[:, 1:] > position_ids[:, :-1]
    valid_mask = torch.cat([first, increasing], dim=1)
    return args, {**kwargs, "valid_mask": valid_mask}

  base_model = getattr(model, "base_model", model)
  # Prepended, so that it runs before the hook of `patch_mamba2_mixers` that
  # keeps the mask of the call for the mixers.
  handle = base_model.register_forward_pre_hook(
      replace_valid_mask, with_kwargs=True, prepend=True
  )
  try:
    yield
  finally:
    handle.remove()


@patches_lib.register_model_patch(["nemotron_h"])
@contextlib.contextmanager
def patch_nemotron_h_model(model: torch.nn.Module, export_config: Any):
  """Model patch for NemotronH export."""
  del export_config
  rel = granitemoehybrid_patch.check_mamba2_mixer_forward(
      modeling_nemotron_h.NemotronHMamba2Mixer, _check_config()
  )
  with (
      granitemoehybrid_patch.patch_mamba2_mixers(
          model, modeling_nemotron_h.NemotronHMamba2Mixer
      ) as mixers,
      _mark_pads_by_position(model),
      _patch_topk_routers(model) as routers,
  ):
    print(
        f"NemotronH model patch applied to {len(mixers)} Mamba2 layers"
        f" (check vs. transformers: relative max |difference| {rel:.1e}) and"
        f" {len(routers)} MoE routers."
    )
    yield
