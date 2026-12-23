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
"""Static `rank <= 4` vision encoder and adapter exportables for Qwen4-Exp."""

from collections.abc import Mapping
import math
from typing import Any

from litert_torch.generative.export_hf.core import exportable_module as exportable_module_base
from litert_torch.generative.export_hf.model_ext.qwen4 import modeling_qwen4_exp_static
import torch
from torch import nn

DEFAULT_VISION_IMAGE_SIZE = 768


def resolve_vision_module(
    model: nn.Module,
) -> modeling_qwen4_exp_static.Qwen4ExpStaticVisionModel:
  """Extracts or converts the model's `visual` tower into static `rank <= 4`."""
  visual = getattr(getattr(model, "model", None), "visual", None)
  if visual is None:
    visual = getattr(model, "visual", None)
  if isinstance(visual, modeling_qwen4_exp_static.Qwen4ExpStaticVisionModel):
    return visual
  if visual is None:
    raise ValueError(
        "Model does not contain a `model.visual` or `visual` vision tower."
    )
  static_visual = modeling_qwen4_exp_static.Qwen4ExpStaticVisionModel(
      visual.config
  )
  static_visual.load_state_dict(visual.state_dict(), strict=False)
  return static_visual


def resolve_vision_image_size(
    model_config: Any,
    vision_image_size: int | None = None,
) -> tuple[int, int, int, int]:
  """Returns `(aligned_image_size, in_channels, num_patches, hidden_size)`."""
  vision_cfg = getattr(model_config, "vision_config", None) or model_config
  if isinstance(vision_cfg, dict):
    patch_raw = vision_cfg.get("patch_size", 16)
    merge_size = int(vision_cfg.get("spatial_merge_size", 2))
    in_channels = int(vision_cfg.get("in_channels", 3))
    hidden_size = int(vision_cfg.get("hidden_size", 1152))
  else:
    patch_raw = getattr(vision_cfg, "patch_size", 16)
    merge_size = int(getattr(vision_cfg, "spatial_merge_size", 2))
    in_channels = int(getattr(vision_cfg, "in_channels", 3))
    hidden_size = int(getattr(vision_cfg, "hidden_size", 1152))

  patch_size = (
      int(patch_raw[0])
      if isinstance(patch_raw, (list, tuple))
      else int(patch_raw)
  )
  stride = max(1, patch_size * merge_size)
  requested = int(vision_image_size or DEFAULT_VISION_IMAGE_SIZE)
  aligned = max(stride, int(math.ceil(requested / stride)) * stride)
  grid_side = aligned // patch_size
  num_patches = grid_side * grid_side
  return aligned, in_channels, num_patches, hidden_size


def resolve_temporal_patch_size(model_config: Any) -> int:
  """Returns the vision `temporal_patch_size` (frames per `Conv3d` patch)."""
  vision_cfg = getattr(model_config, "vision_config", None) or model_config
  if isinstance(vision_cfg, dict):
    raw = vision_cfg.get("temporal_patch_size", 2)
  else:
    raw = getattr(vision_cfg, "temporal_patch_size", 2)
  return int(raw[0]) if isinstance(raw, (list, tuple)) else int(raw)


def resolve_vision_temporal_inputs(
    model_config: Any, extra_kwargs: Mapping[str, Any] | None
) -> bool:
  """Returns whether vision encoder signatures take the `images_t1` input.

  `temporal_patch_size` is fixed by the checkpoint (the `Conv3d` kernel), and
  is 2 for Qwen4-Exp, so the two-frame encoder (exact video frame
  pairs; still images repeat the frame) is exported by default. Pass
  `vision_temporal_inputs=False` for the legacy single-frame encoder (still
  images only, for LiteRT-LM runtimes that do not fill `images_t1`).

  Args:
    model_config: Composite or vision config.
    extra_kwargs: Export extra kwargs; `vision_temporal_inputs` overrides the
      default.

  Returns:
    True to export the two-frame encoder.

  Raises:
    ValueError: If two-frame inputs are requested for a checkpoint whose
      `temporal_patch_size` is not 2.
  """
  supported = resolve_temporal_patch_size(model_config) == 2
  requested = (extra_kwargs or {}).get("vision_temporal_inputs")
  if requested is None:
    return supported
  if requested and not supported:
    raise ValueError(
        "vision_temporal_inputs requires temporal_patch_size == 2."
    )
  return bool(requested)


def resolve_super_patch_shape(
    model_config: Any,
    vision_image_size: int | None = None,
) -> tuple[int, int, int, int]:
  """Returns `(grid_side, num_groups, group_dim, group_feature_dim)`.

  The LiteRT-LM `Qwen4DataProcessor` feeds `images` as `[1, num_groups,
  group_dim]` merged super-patches (`group_dim = (m * P)^2 * C`); the encoder
  returns `[1, num_groups, group_feature_dim]` (`m * m * D_vis`).

  Args:
    model_config: Composite or vision config.
    vision_image_size: Requested square image size in pixels.

  Returns:
    The static patch grid side and the encoder input/output group shapes.
  """
  aligned, in_channels, num_patches, hidden_size = resolve_vision_image_size(
      model_config, vision_image_size
  )
  vision_cfg = getattr(model_config, "vision_config", None) or model_config
  if isinstance(vision_cfg, dict):
    merge_size = int(vision_cfg.get("spatial_merge_size", 2))
  else:
    merge_size = int(getattr(vision_cfg, "spatial_merge_size", 2))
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


class LiteRTExportableModuleForQwen4ExpVisionEncoder(
    exportable_module_base.ExportableModuleBase
):
  """Exports the Qwen4 vision tower on LiteRT-LM merged super-patches.

  Input `images` is `Qwen4DataProcessor`'s `[1, N, (m * P)^2 * C]` layout
  (already normalized, `merge_patches=true`) and `positions_xy` is its
  `[1, N, 2]` int32 `(x, y)` group grid. The processor keeps the aspect ratio,
  so an image uses `n <= N` groups; the runtime pads the rest (zeros / -1) and
  keeps the first `n` output rows. Position embeddings, 2D RoPE and the padding
  mask are computed from `positions_xy` in-graph. Output `features` is
  `[1, N, m * m * D_vis]` so the runtime counts vision tokens per group.
  """

  def __init__(self, model: nn.Module, export_config: Any):
    """Initializes the vision encoder exportable wrapper."""
    super().__init__(export_config)
    self.visual = resolve_vision_module(model)
    extra = getattr(export_config, "extra_kwargs", None) or {}
    cfg = getattr(model, "config", self.visual.config)
    self.grid_side, _, _, _ = resolve_super_patch_shape(
        cfg, vision_image_size=extra.get("vision_image_size")
    )
    # Materializes the folded patch-embedding weights and the position table.
    self.visual.prepare_static_grid(
        self.grid_side,
        self.grid_side,
        weights_loader=getattr(model, "_weights_loader", None),
    )

  def forward(
      self,
      images: torch.Tensor,
      positions_xy: torch.Tensor,
      images_t1: torch.Tensor | None = None,
  ) -> dict[str, torch.Tensor]:
    """Encodes `[1, N, (m * P)^2 * C]` super-patches to `[1, N, m^2 * D]`.

    Args:
      images: Super-patches of temporal frame 0.
      positions_xy: `[1, N, 2]` int32 group coordinates (-1 for padding).
      images_t1: Super-patches of temporal frame 1 (only in the
        `vision_temporal_inputs` export). Still images pass the same tensor as
        `images`; a video passes the second frame of each frame pair.

    Returns:
      `{"features": [1, N, m^2 * D_vis]}`.
    """
    return {
        "features": self.visual.encode_super_patches_dynamic(
            images, positions_xy, images_t1
        )
    }

  def get_sample_inputs(
      self,
      model_config: Any,
      **kwargs: Any,
  ) -> dict[str, tuple[dict[str, torch.Tensor], dict[str, Any]]]:
    """Returns super-patch sample inputs keyed by `vision_{image_size}`.

    Each signature also takes `images_t1` (same shape as `images`), the second
    frame of a `temporal_patch_size == 2` frame pair, unless
    `vision_temporal_inputs=False` (see `resolve_vision_temporal_inputs`).

    Args:
      model_config: Composite or vision config.
      **kwargs: Export extra kwargs (`vision_image_size`,
        `vision_temporal_inputs`).
    """
    raw_size = kwargs.get("vision_image_size")
    aligned, _, _, _ = resolve_vision_image_size(
        model_config, vision_image_size=raw_size
    )
    _, num_groups, group_dim, _ = resolve_super_patch_shape(
        model_config, vision_image_size=raw_size
    )
    inputs = {
        "images": torch.zeros((1, num_groups, group_dim), dtype=torch.float32),
        "positions_xy": torch.zeros((1, num_groups, 2), dtype=torch.int32),
    }
    if resolve_vision_temporal_inputs(model_config, kwargs):
      inputs["images_t1"] = torch.zeros(
          (1, num_groups, group_dim), dtype=torch.float32
      )
    return {f"vision_{aligned}": (inputs, {})}


class LiteRTExportableModuleForQwen4ExpVisionAdapter(
    exportable_module_base.ExportableModuleBase
):
  """Exports Qwen4 / Qwen4-Exp spatial 2x2 patch merger (`vision_adapter`)."""

  def __init__(self, model: nn.Module, export_config: Any, tokenizer: Any):
    """Initializes the static vision adapter exportable wrapper."""
    super().__init__(export_config)
    self.visual = resolve_vision_module(model)
    self.tokenizer = tokenizer

  def forward(self, soft_tokens: torch.Tensor) -> dict[str, torch.Tensor]:
    """Projects `[1, N, m^2 * D_vis]` encoder features to `[1, N, D_text]`."""
    return {"mm_embedding": self.visual.merger(soft_tokens)}

  def get_sample_inputs(
      self,
      model_config: Any,
      **kwargs: Any,
  ) -> dict[str, tuple[dict[str, torch.Tensor], dict[str, Any]]]:
    """Returns static `soft_tokens` sample inputs for `vision_adapter`."""
    _, num_groups, _, feature_dim = resolve_super_patch_shape(
        model_config, vision_image_size=kwargs.get("vision_image_size")
    )
    inputs = {
        "soft_tokens": torch.zeros(
            (1, num_groups, feature_dim), dtype=torch.float32
        )
    }
    return {"vision_adapter": (inputs, {})}
