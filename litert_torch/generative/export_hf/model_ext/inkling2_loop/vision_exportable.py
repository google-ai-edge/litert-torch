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
"""Static `rank <= 4` vision encoder and adapter exportables for Inkling-2-Mini."""

import math
from typing import Any

from litert_torch.generative.export_hf.core import exportable_module as exportable_module_base
from litert_torch.generative.export_hf.model_ext.inkling2_loop import modeling_inkling2_vision_static
import torch
from torch import nn

# Default 960x960 aligned size: 48x48 native 20x20 patches = 2304 patches =
# 24x24 = 576 LLM vision tokens (matching LiteRT-LM's canonical inkling2
# metadata `max_num_patches: 2304`).
DEFAULT_VISION_IMAGE_SIZE = 960


def resolve_vision_module(
    model: nn.Module,
) -> modeling_inkling2_vision_static.Inkling2StaticVisionModel:
  """Extracts the `Inkling2StaticVisionModel` from a multimodal model."""
  visual = getattr(getattr(model, "model", None), "visual", None)
  if visual is None:
    visual = getattr(model, "visual", None)
  if isinstance(
      visual, modeling_inkling2_vision_static.Inkling2StaticVisionModel
  ):
    return visual
  raise ValueError(
      "Model does not contain an `Inkling2StaticVisionModel` under "
      "`model.visual` or `visual`."
  )


def resolve_vision_image_size(
    model_config: Any,
    vision_image_size: int | None = None,
) -> tuple[int, int, int, int]:
  """Returns `(aligned_image_size, in_channels, num_patches, hidden_size)`."""
  vision_cfg = modeling_inkling2_vision_static.Inkling2VisionConfig.from_any(
      model_config
  )
  patch_size = vision_cfg.patch_size
  merge_size = vision_cfg.spatial_merge_size
  in_channels = vision_cfg.num_channels
  hidden_size = vision_cfg.hidden_size

  stride = max(1, patch_size * merge_size)
  if vision_image_size is None:
    requested = DEFAULT_VISION_IMAGE_SIZE
  else:
    requested = int(vision_image_size)
    if requested < 1:
      raise ValueError(
          f"vision_image_size must be >= 1, got {vision_image_size!r}."
      )
  aligned = max(stride, int(math.ceil(requested / stride)) * stride)
  grid_side = aligned // patch_size
  num_patches = grid_side * grid_side
  return aligned, in_channels, num_patches, hidden_size


def resolve_super_patch_shape(
    model_config: Any,
    vision_image_size: int | None = None,
) -> tuple[int, int, int, int]:
  """Returns `(grid_side, num_groups, group_dim, group_feature_dim)`."""
  vision_cfg = modeling_inkling2_vision_static.Inkling2VisionConfig.from_any(
      model_config
  )
  aligned, in_channels, num_patches, hidden_size = resolve_vision_image_size(
      model_config, vision_image_size
  )
  merge_size = vision_cfg.spatial_merge_size
  group_size = merge_size * merge_size
  grid_side = math.isqrt(num_patches)
  patch_size = aligned // grid_side
  group_dim = (merge_size * patch_size) ** 2 * in_channels
  return (
      grid_side,
      num_patches // group_size,
      group_dim,
      group_size * hidden_size,
  )


class LiteRTExportableModuleForInkling2VisionEncoder(
    exportable_module_base.ExportableModuleBase
):
  """Exports the Inkling-2-Mini vision tower on LiteRT-LM merged super-patches.

  Input `images` is `[1, N, (m*P)^2 * C]` (`[1, N, 4800]`, normalized to
  `[-1, 1]` by LiteRT-LM's `GenericDataProcessor` with `merge_patches=true`)
  and `positions_xy` is `[1, N, 2]` int32 `(x, y)` super-patch coordinates
  (`-1` for padded rows). Output `features` is `[1, N, m^2 * D_vis]`
  (`[1, N, 4096]`).
  """

  def __init__(self, model: nn.Module, export_config: Any):
    super().__init__(export_config)
    self.visual = resolve_vision_module(model)
    self.visual.prepare_dynamic_grid_constants()
    self.visual.set_use_sdpa_composite(
        bool(getattr(export_config, "use_sdpa_composite_for_vision", False))
    )

  def forward(
      self,
      images: torch.Tensor,
      positions_xy: torch.Tensor,
  ) -> dict[str, torch.Tensor]:
    return {
        "features": self.visual.encode_super_patches_dynamic(
            images, positions_xy
        ).to(torch.float32)
    }

  def get_sample_inputs(
      self,
      model_config: Any,
      **kwargs: Any,
  ) -> dict[str, tuple[dict[str, torch.Tensor], dict[str, Any]]]:
    raw_size = kwargs.get("vision_image_size")
    _, num_groups, group_dim, _ = resolve_super_patch_shape(
        model_config, vision_image_size=raw_size
    )
    inputs = {
        "images": torch.zeros((1, num_groups, group_dim), dtype=torch.float32),
        "positions_xy": torch.zeros((1, num_groups, 2), dtype=torch.int32),
    }
    return {f"vision_{num_groups}": (inputs, {})}


class LiteRTExportableModuleForInkling2VisionAdapter(
    exportable_module_base.ExportableModuleBase
):
  """Exports Inkling-2-Mini's 2x2 spatial merger MLP (`vision_adapter`)."""

  def __init__(self, model: nn.Module, export_config: Any, tokenizer: Any):
    super().__init__(export_config)
    self.visual = resolve_vision_module(model)
    self.tokenizer = tokenizer

  def forward(self, soft_tokens: torch.Tensor) -> dict[str, torch.Tensor]:
    return {
        "mm_embedding": self.visual.merge_features(soft_tokens).to(
            torch.float32
        )
    }

  def get_sample_inputs(
      self,
      model_config: Any,
      **kwargs: Any,
  ) -> dict[str, tuple[dict[str, torch.Tensor], dict[str, Any]]]:
    raw_size = kwargs.get("vision_image_size")
    _, num_groups, _, group_feature_dim = resolve_super_patch_shape(
        model_config, vision_image_size=raw_size
    )
    inputs = {
        "soft_tokens": torch.zeros(
            (1, num_groups, group_feature_dim), dtype=torch.float32
        ),
    }
    return {"vision_adapter": (inputs, {})}
