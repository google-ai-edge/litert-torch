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
"""Short convolutions for LFM2."""

from typing import Optional
from litert_torch.generative.export_hf.experimental.composites import short_conv as short_conv_composite
from litert_torch.generative.export_hf.model_ext import patches as patches_lib
import torch
from transformers.models.lfm2 import modeling_lfm2


class Lfm2ShortConv(modeling_lfm2.Lfm2ShortConv):
  """Short convolutions for LFM2, suitable for LiteRT inference."""

  L_cache: int

  def __init__(
      self,
      config: modeling_lfm2.Lfm2Config,
      layer_idx: int,
      use_short_conv_composite: bool = False,
  ):
    super().__init__(config, layer_idx)
    self.conv_L_cache_size = config.conv_L_cache
    self.use_short_conv_composite = use_short_conv_composite
    self.conv = torch.nn.Conv1d(
        in_channels=config.hidden_size,
        out_channels=config.hidden_size,
        kernel_size=self.conv_L_cache_size,
        groups=config.hidden_size,
        bias=self.bias,
        padding=0,  # Padding is done in forward as part of state management.
    )

  def forward(
      self,
      hidden_states: torch.Tensor,
      past_key_values=None,
      cache_position: Optional[torch.LongTensor] = None,
      attention_mask: Optional[torch.Tensor] = None,
      valid_mask: Optional[torch.Tensor] = None,
      **kwargs,
  ):
    """Runs the LFM2 short convolution step.

    Accepts `cache` via `kwargs` (transformers >= 5.24) in addition to
    `past_key_values` (< 5.24); other `kwargs` are unused.
    """
    past_key_values = patches_lib.resolve_cache(past_key_values, kwargs)
    del kwargs
    seq_len = hidden_states.shape[1]

    # Compute valid_mask
    if seq_len == 1:  # Decode
      valid_mask = torch.ones(
          (1,), dtype=torch.bool, device=hidden_states.device
      )
    elif valid_mask is None:
      # Fallback to cache_position
      if cache_position is not None:
        # The first row and every row whose position increases are valid;
        # padding rows have position 0. Shifting with `cat` instead of slicing
        # `[1:]` adds no length guard under torch.export with a dynamic length.
        prev = torch.cat((cache_position[:1], cache_position), dim=0)[:-1]
        row_idx = torch.arange(
            cache_position.shape[0], device=cache_position.device
        )
        valid_mask = (cache_position > prev) | (row_idx == 0)
      else:
        valid_mask = None
    else:
      # Prefill with valid_mask passed
      if valid_mask.dim() > 1:
        valid_mask = valid_mask.squeeze(0)

    # Apply mask to hidden_states
    if valid_mask is not None:
      hidden_states = hidden_states * valid_mask.unsqueeze(0).unsqueeze(-1)

    state = past_key_values.layers[self.layer_idx].conv_states  # pyrefly: ignore[missing-attribute]

    in_proj_out = self.in_proj(hidden_states)
    num_valid_tokens = None
    if seq_len > 1 and valid_mask is not None:
      num_valid_tokens = (
          valid_mask.to(torch.float32).sum().to(torch.int32).reshape(1)
      )
    if self.use_short_conv_composite:
      y, next_state = short_conv_composite.apply_short_conv_step(
          in_proj_out=in_proj_out,
          conv_state=state,
          conv_weight=self.conv.weight,
          conv_bias=self.conv.bias,
          num_valid_tokens=num_valid_tokens,
          conv_L_cache=self.conv_L_cache_size,
      )
    else:
      y, next_state = short_conv_composite.short_conv(
          in_proj_out=in_proj_out,
          conv_state=state,
          conv_weight=self.conv.weight,
          conv_bias=self.conv.bias,
          num_valid_tokens=num_valid_tokens,
      )

    y = self.out_proj(y)
    past_key_values.layers[self.layer_idx].conv_states = next_state  # pyrefly: ignore[missing-attribute]
    return y
