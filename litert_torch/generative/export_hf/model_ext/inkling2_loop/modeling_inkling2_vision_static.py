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
"""Static `rank <= 4` vision encoder and merger for Inkling-2-Mini.

Implements Thinking Machines' `inkling2_vision` ViT backbone + 2x2 spatial
merger in a purely static `rank <= 4` form compatible with LiteRT Converter V2
and GPU/CPU backends:

- Unpacks LiteRT-LM merged super-patches `[1, N, (m*P)^2 * C]` (`40x40x3`) into
  `2x2` block-major native `20x20x3` patches using only rank-4 ops.
- Computes exact `align_corners=False`, border-clamped bilinear interpolation
  of the learned `32x32` position-embedding table in-graph from `positions_xy`
  via a single `FULLY_CONNECTED` (no gather op).
- Prepends `[CLS] = class_embedding + cls_position_embedding` at index 0 with
  2D RoPE coordinate `(0, 0)` and 1-indexed `(row + 1, col + 1)` patch coords.
- Runs 23 Pre-LN + LayerScale ViT encoder layers with pairwise-interleaved 2D
  axial RoPE (`[freq_w, freq_h]`, `theta=10000`) and additive padding-masked
  bidirectional SDPA.
- Drops `[CLS]`, reshapes `2x2` blocks to `[1, N, 4 * hidden_size]`, and maps
  through the 2-layer bias-free GELU projector (`4096 -> 4096 -> 2304`).
"""

from collections.abc import Mapping
import copy
from typing import Any
import weakref

from litert_torch.generative.export_hf.experimental.composites import bidirectional_sdpa as bidirectional_sdpa_lib
from litert_torch.generative.export_hf.model_ext.inkling2_loop import modeling_inkling2_loop_static
import torch
from torch import nn
import torch.nn.functional as F

DEFAULT_VISION_ROPE_THETA = 10000.0

# Maps unwrapped text configs (from `Inkling2LoopStaticForConditionalGeneration`
# or `Inkling2LoopExtension.load_config`) back to their parent vision config
# without mutating `PretrainedConfig.__dict__` / `to_dict()`. Keyed by `id()`
# because `transformers.PretrainedConfig` is unhashable.
_TEXT_TO_VISION_CONFIG: dict[int, tuple[weakref.ReferenceType[Any], Any]] = {}


def register_text_vision_config(text_config: Any, vision_config: Any) -> None:
  """Associates an unwrapped text config with its parent vision config."""
  if text_config is None or vision_config is None:
    return
  obj_id = id(text_config)
  ref = weakref.ref(text_config)
  _TEXT_TO_VISION_CONFIG[obj_id] = (ref, vision_config)

  def _cleanup(expected_id: int = obj_id, expected_ref: Any = ref) -> None:
    entry = _TEXT_TO_VISION_CONFIG.get(expected_id)
    if entry is not None and entry[0] is expected_ref:
      _TEXT_TO_VISION_CONFIG.pop(expected_id, None)

  weakref.finalize(text_config, _cleanup)


def _lookup_text_vision_config(text_config: Any) -> Any | None:
  """Returns the registered vision config for `text_config`, if any."""
  entry = _TEXT_TO_VISION_CONFIG.get(id(text_config))
  if entry is not None and entry[0]() is text_config:
    return entry[1]
  return None


class Inkling2VisionConfig:
  """Configuration for Inkling-2-Mini's `inkling2_vision` ViT + merger."""

  model_type = "inkling2_vision"

  def __init__(
      self,
      *,
      hidden_size: int = 1024,
      intermediate_size: int | None = None,
      num_hidden_layers: int = 23,
      num_attention_heads: int = 16,
      num_channels: int = 3,
      native_patch_size: int | None = None,
      patch_size: int = 20,
      adapter_merge_size: int | None = None,
      spatial_merge_size: int = 2,
      mlp_ratio: float = 4.0,
      posemb_grid_size: int = 32,
      projection_hidden_dim: int = 4096,
      projector_bias: bool = False,
      text_hidden_size: int = 2304,
      layer_norm_eps: float = 1e-5,
      layer_scale_init_value: float = 0.1,
      rope_theta: float = DEFAULT_VISION_ROPE_THETA,
      rope_parameters: Mapping[str, Any] | None = None,
      **kwargs: Any,
  ):
    del kwargs
    self.hidden_size = int(hidden_size)
    self.num_hidden_layers = int(num_hidden_layers)
    self.num_attention_heads = int(num_attention_heads)
    self.num_channels = int(num_channels)
    self.patch_size = int(
        native_patch_size if native_patch_size is not None else patch_size
    )
    self.spatial_merge_size = int(
        adapter_merge_size
        if adapter_merge_size is not None
        else spatial_merge_size
    )
    self.mlp_ratio = float(mlp_ratio)
    self.intermediate_size = int(
        intermediate_size
        if intermediate_size is not None
        else int(self.hidden_size * self.mlp_ratio)
    )
    self.posemb_grid_size = int(posemb_grid_size)
    self.projection_hidden_dim = int(projection_hidden_dim)
    self.projector_bias = bool(projector_bias)
    self.text_hidden_size = int(text_hidden_size)
    self.layer_norm_eps = float(layer_norm_eps)
    self.layer_scale_init_value = float(layer_scale_init_value)
    if rope_parameters is not None and "rope_theta" in rope_parameters:
      self.rope_theta = float(rope_parameters["rope_theta"])
    else:
      self.rope_theta = float(rope_theta)

  @classmethod
  def from_any(cls, raw: Any) -> "Inkling2VisionConfig":
    """Converts a dict, HF `Inkling2VisionConfig`, or composite config."""
    if isinstance(raw, cls):
      return raw
    if (
        hasattr(raw, "vision_config")
        and getattr(raw, "vision_config") is not None
    ):
      raw = getattr(raw, "vision_config")
    else:
      registered = _lookup_text_vision_config(raw)
      if registered is not None:
        raw = registered
    if isinstance(raw, cls):
      return raw
    if isinstance(raw, Mapping):
      return cls(**dict(raw))
    if hasattr(raw, "to_dict"):
      raw_model_type = getattr(raw, "model_type", None)
      if raw_model_type is not None and raw_model_type != cls.model_type:
        raise ValueError(
            "Cannot build Inkling2VisionConfig from non-vision config"
            f" (model_type={raw_model_type!r})."
        )
      return cls(**raw.to_dict())
    return cls()


def _rotate_pairwise(x: torch.Tensor) -> torch.Tensor:
  """Rotates interleaved channel pairs `(x1, x2) -> (-x2, x1)` in rank <= 4."""
  # x: [seq_len, num_heads, head_dim]
  seq_len, num_heads, head_dim = x.shape
  x_pair = x.reshape(seq_len, num_heads, head_dim // 2, 2)
  x1 = x_pair[:, :, :, 0]
  x2 = x_pair[:, :, :, 1]
  return torch.stack((-x2, x1), dim=-1).reshape(seq_len, num_heads, head_dim)


class Inkling2StaticVisionPosEmbed(nn.Module):
  """Linearized `32x32` learned 2D position table (`FULLY_CONNECTED`).

  Kept in its own module so quantization recipes can keep the small
  `[hidden_size, posemb_grid_size^2]` position table unquantized.
  """

  def __init__(self, grid_size: int, hidden_size: int):
    super().__init__()
    # Stored transposed `[hidden_size, grid_size^2]` so `F.linear(interp, w)`
    # computes `interp @ position_embedding` directly with zero runtime
    # transpose or gather.
    self.weight = nn.Parameter(
        torch.zeros((hidden_size, grid_size * grid_size))
    )

  def forward(self, interp_weights: torch.Tensor) -> torch.Tensor:
    return F.linear(interp_weights, self.weight)


class Inkling2StaticVisionEmbeddings(nn.Module):
  """Patch linear projection, 2D bilinear pos-emb, and `[CLS]` token."""

  def __init__(self, config: Inkling2VisionConfig):
    super().__init__()
    self.patch_size = config.patch_size
    self.merge_size = config.spatial_merge_size
    self.grid_size = config.posemb_grid_size
    self.num_channels = config.num_channels
    self.hidden_size = config.hidden_size

    patch_dim = config.num_channels * config.patch_size * config.patch_size
    self.patch_embedding = nn.Linear(patch_dim, config.hidden_size, bias=False)
    self.pos_embed_proj = Inkling2StaticVisionPosEmbed(
        config.posemb_grid_size, config.hidden_size
    )
    self.class_embedding = nn.Parameter(torch.zeros(config.hidden_size))
    self.cls_position_embedding = nn.Parameter(torch.zeros(config.hidden_size))


class Inkling2StaticVisionAttention(nn.Module):
  """Static rank <= 4 bidirectional self-attention with 2D axial RoPE."""

  def __init__(self, config: Inkling2VisionConfig):
    super().__init__()
    self.embed_dim = config.hidden_size
    self.num_heads = config.num_attention_heads
    self.head_dim = self.embed_dim // self.num_heads
    if self.head_dim * self.num_heads != self.embed_dim:
      raise ValueError(
          f"hidden_size ({self.embed_dim}) must be divisible by "
          f"num_attention_heads ({self.num_heads})."
      )
    self.scaling = self.head_dim**-0.5
    self.use_sdpa_composite = False

    self.q_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
    self.k_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
    self.v_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
    self.out_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)

  def forward(
      self,
      hidden_states: torch.Tensor,
      cos: torch.Tensor,
      sin: torch.Tensor,
      attention_mask: torch.Tensor,
  ) -> torch.Tensor:
    seq_len = hidden_states.shape[0]
    dtype = hidden_states.dtype

    q = self.q_proj(hidden_states).reshape(
        seq_len, self.num_heads, self.head_dim
    )
    k = self.k_proj(hidden_states).reshape(
        seq_len, self.num_heads, self.head_dim
    )
    v = self.v_proj(hidden_states).reshape(
        seq_len, self.num_heads, self.head_dim
    )

    q_f = q.float()
    k_f = k.float()
    q_rot_f = q_f * cos + _rotate_pairwise(q_f) * sin
    k_rot_f = k_f * cos + _rotate_pairwise(k_f) * sin

    if self.use_sdpa_composite:
      # Emit `odml.scaled_dot_product_attention` in native BTNH layout
      # `[1, seq_len, num_heads, head_dim]` so ML Drift GPU runs fused flash
      # attention without materializing `[1, num_heads, seq_len, seq_len]`.
      # Keep composite operands in float32 so Converter V2 never preserves
      # `bfloat16` across `shlo.composite` boundaries when traced under
      # `--model_dtype=bfloat16` (ML Drift GPU rejects `bfloat16`).
      attn_output = (
          bidirectional_sdpa_lib.bidirectional_sdpa(
              q_rot_f.unsqueeze(0),
              k_rot_f.unsqueeze(0),
              v.float().unsqueeze(0),
              scale=self.scaling,
              mask=attention_mask.float(),
          )
          .to(dtype)
          .reshape(seq_len, self.embed_dim)
      )
      return self.out_proj(attn_output)

    q = q_rot_f.to(dtype)
    k = k_rot_f.to(dtype)

    # [1, num_heads, seq_len, head_dim]
    q = q.transpose(0, 1).unsqueeze(0)
    k = k.transpose(0, 1).unsqueeze(0)
    v = v.transpose(0, 1).unsqueeze(0)

    attn_weights = torch.matmul(q, k.transpose(-2, -1)) * self.scaling
    attn_weights = attn_weights + attention_mask.to(attn_weights.dtype)
    attn_probs = F.softmax(attn_weights, dim=-1)
    attn_output = torch.matmul(attn_probs, v)

    attn_output = (
        attn_output.squeeze(0)
        .transpose(0, 1)
        .reshape(seq_len, self.embed_dim)
    )
    return self.out_proj(attn_output)


class Inkling2StaticVisionMLP(nn.Module):
  """Two-layer GELU MLP matching Inkling-2-Mini ViT."""

  def __init__(self, config: Inkling2VisionConfig):
    super().__init__()
    self.c_fc = nn.Linear(
        config.hidden_size, config.intermediate_size, bias=True
    )
    self.c_proj = nn.Linear(
        config.intermediate_size, config.hidden_size, bias=True
    )

  def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    return self.c_proj(F.gelu(self.c_fc(hidden_states), approximate="none"))


class Inkling2StaticVisionEncoderLayer(nn.Module):
  """Pre-LN + LayerScale ViT block."""

  def __init__(self, config: Inkling2VisionConfig):
    super().__init__()
    self.ln_1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
    self.self_attn = Inkling2StaticVisionAttention(config)
    self.ls_1_gamma = nn.Parameter(
        torch.full((config.hidden_size,), config.layer_scale_init_value)
    )
    self.ln_2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
    self.mlp = Inkling2StaticVisionMLP(config)
    self.ls_2_gamma = nn.Parameter(
        torch.full((config.hidden_size,), config.layer_scale_init_value)
    )

  def forward(
      self,
      hidden_states: torch.Tensor,
      cos: torch.Tensor,
      sin: torch.Tensor,
      attention_mask: torch.Tensor,
  ) -> torch.Tensor:
    residual = hidden_states
    attn_out = self.self_attn(
        self.ln_1(hidden_states), cos, sin, attention_mask
    )
    hidden_states = residual + self.ls_1_gamma.to(attn_out.dtype) * attn_out

    residual = hidden_states
    mlp_out = self.mlp(self.ln_2(hidden_states))
    return residual + self.ls_2_gamma.to(mlp_out.dtype) * mlp_out


class Inkling2StaticVisionBackbone(nn.Module):
  """Vision backbone matching `model.visual.backbone.*` hierarchy."""

  def __init__(self, config: Inkling2VisionConfig):
    super().__init__()
    self.embeddings = Inkling2StaticVisionEmbeddings(config)
    self.ln_pre = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
    self.layers = nn.ModuleList([
        Inkling2StaticVisionEncoderLayer(config)
        for _ in range(config.num_hidden_layers)
    ])


class Inkling2StaticVisionMerger(nn.Module):
  """2x2 spatial feature projector (`4 * D_vis -> projection_hidden_dim -> D_text`)."""

  def __init__(self, config: Inkling2VisionConfig):
    super().__init__()
    in_dim = (config.spatial_merge_size**2) * config.hidden_size
    self.proj_in = nn.Linear(
        in_dim, config.projection_hidden_dim, bias=config.projector_bias
    )
    self.proj_out = nn.Linear(
        config.projection_hidden_dim,
        config.text_hidden_size,
        bias=config.projector_bias,
    )

  def forward(self, soft_tokens: torch.Tensor) -> torch.Tensor:
    return self.proj_out(
        F.gelu(self.proj_in(soft_tokens), approximate="none")
    )


class Inkling2StaticVisionModel(nn.Module):
  """Static `rank <= 4` Inkling-2-Mini vision encoder + spatial merger."""

  def __init__(self, config: Inkling2VisionConfig):
    super().__init__()
    self.config = config
    self.patch_size = config.patch_size
    self.spatial_merge_size = config.spatial_merge_size
    self.num_channels = config.num_channels
    self.hidden_size = config.hidden_size
    self.posemb_grid_size = config.posemb_grid_size
    self.head_dim = config.hidden_size // config.num_attention_heads
    self.rope_theta = config.rope_theta

    self.backbone = Inkling2StaticVisionBackbone(config)
    self.merger = Inkling2StaticVisionMerger(config)

    # Small CPU buffers populated by `prepare_dynamic_grid_constants()` so
    # Converter V2 meta-device tracing preserves exact values instead of
    # lifting unrecoverable meta constants.
    self.register_buffer("_dyn_sub_offsets", None, persistent=False)
    self.register_buffer("_dyn_grid_index", None, persistent=False)
    self.register_buffer("_dyn_inv_freq", None, persistent=False)
    self.register_buffer("_dyn_max_idx", None, persistent=False)
    self.register_buffer("_dyn_zero_coord", None, persistent=False)

  def set_use_sdpa_composite(self, enabled: bool) -> None:
    """Enables or disables `odml.scaled_dot_product_attention` on all layers."""
    for layer in self.backbone.layers:
      if isinstance(layer, Inkling2StaticVisionEncoderLayer):
        layer.self_attn.use_sdpa_composite = bool(enabled)

  def _dynamic_grid_constants(
      self, device: torch.device | None = None
  ) -> tuple[
      torch.Tensor,
      torch.Tensor,
      torch.Tensor,
      torch.Tensor,
      torch.Tensor,
  ]:
    """Builds `(sub_offsets, grid_index, inv_freq, max_idx, zero_coord)`."""
    if device is None or device.type == "meta":
      device = torch.device("cpu")
    m = self.spatial_merge_size
    # Sub-patch (dx, dy) offsets in 2x2 block-major order:
    # (in_r=0, in_c=0), (in_r=0, in_c=1), (in_r=1, in_c=0), (in_r=1, in_c=1).
    offsets_list = []
    for in_r in range(m):
      for in_c in range(m):
        offsets_list.append([in_c, in_r])
    sub_offsets = torch.tensor(
        offsets_list,
        dtype=torch.float32,
        device=device,
    ).reshape(1, m * m, 2)
    grid_index = torch.arange(
        self.posemb_grid_size, dtype=torch.float32, device=device
    ).reshape(1, self.posemb_grid_size)
    spatial_dim = self.head_dim // 2
    inv_freq = (
        1.0
        / (
            self.rope_theta
            ** (
                torch.arange(
                    0, spatial_dim, 2, dtype=torch.float32, device=device
                )
                / float(spatial_dim)
            )
        )
    ).reshape(1, -1)
    max_idx = torch.tensor(
        float(self.posemb_grid_size - 1), dtype=torch.float32, device=device
    )
    zero_coord = torch.zeros((1, 1), dtype=torch.float32, device=device)
    return sub_offsets, grid_index, inv_freq, max_idx, zero_coord

  def prepare_dynamic_grid_constants(self) -> None:
    """Precomputes CPU grid buffers so Converter V2 meta tracing keeps values."""
    (
        self._dyn_sub_offsets,
        self._dyn_grid_index,
        self._dyn_inv_freq,
        self._dyn_max_idx,
        self._dyn_zero_coord,
    ) = self._dynamic_grid_constants(torch.device("cpu"))

  def _unpack_super_patches(self, super_patches: torch.Tensor) -> torch.Tensor:
    """Unpacks `[1, N, (m*P)^2 * C]` super-patches to `[N*m*m, P*P*C]`."""
    num_groups = super_patches.shape[1]
    m = self.spatial_merge_size
    p = self.patch_size
    c = self.num_channels
    # [1, N, (m*P)^2*C] -> [N*m, P, m, P*C] -> [N*m, m, P, P*C]
    # -> [N*m^2, P^2*C]
    x = super_patches.reshape(num_groups * m, p, m, p * c)
    x = x.transpose(1, 2)
    return x.reshape(num_groups * m * m, p * p * c)

  def encode_super_patches_dynamic(
      self,
      super_patches: torch.Tensor,
      positions_xy: torch.Tensor,
  ) -> torch.Tensor:
    """Encodes padded super-patches of any aspect ratio from `positions_xy`.

    Args:
      super_patches: `[1, N, (m*P)^2 * C]` normalized RGB super-patches
        (`[-1, 1]`, zero-padded beyond valid groups).
      positions_xy: `[1, N, 2]` int32 `(x, y)` super-patch grid coordinates
        (`-1` for padding groups).

    Returns:
      `[1, N, m^2 * D_vis]` encoded patch features (rows of padded groups are
      unused and sliced off by the runtime).
    """
    num_groups = super_patches.shape[1]
    m = self.spatial_merge_size
    group_size = m * m
    total_patches = num_groups * group_size
    seq_len = 1 + total_patches
    s = self.posemb_grid_size
    emb = self.backbone.embeddings
    dtype = emb.patch_embedding.weight.dtype

    # 1. Unpack 40x40 super-patches into 2x2 block-major 20x20 patches +
    #    project.
    flat_patches = self._unpack_super_patches(super_patches.to(dtype))
    patch_embeddings = emb.patch_embedding(flat_patches)

    # 2. Compute sub-patch (col, row) and grid size from `positions_xy`.
    if (
        self._dyn_sub_offsets is not None
        and self._dyn_grid_index is not None
        and self._dyn_inv_freq is not None
        and self._dyn_max_idx is not None
        and self._dyn_zero_coord is not None
    ):
      offsets = self._dyn_sub_offsets
      grid_index = self._dyn_grid_index
      inv_freq = self._dyn_inv_freq
      max_idx = self._dyn_max_idx
      zero_coord = self._dyn_zero_coord
    else:
      offsets, grid_index, inv_freq, max_idx, zero_coord = (
          self._dynamic_grid_constants(positions_xy.device)
      )
    pos = positions_xy.reshape(num_groups, 2).to(torch.float32)
    sub = (pos.reshape(num_groups, 1, 2) * float(m) + offsets).reshape(
        total_patches, 2
    )
    col = sub[:, 0:1]
    row = sub[:, 1:2]

    # Grid size in native patches from largest valid super-patch coord
    # (-1 never wins; clamp min=m to prevent 0/0 if all entries are -1 padded).
    grid_w = ((pos[:, 0:1].amax(dim=0, keepdim=True) + 1.0) * float(m)).clamp(
        min=float(m)
    )
    grid_h = ((pos[:, 1:2].amax(dim=0, keepdim=True) + 1.0) * float(m)).clamp(
        min=float(m)
    )

    # 3. Exact `align_corners=False`, border-clamped bilinear interpolation of
    #    the `s x s` learned position table via hat kernel + single linear op.
    src_h = (row + 0.5) * float(s) / grid_h - 0.5
    src_w = (col + 0.5) * float(s) / grid_w - 0.5
    # `minimum(relu(x), s-1)` clamps to `[0, s-1]` without triggering
    # `tfl.relu_0_to_1`.
    src_h = torch.minimum(torch.relu(src_h), max_idx)
    src_w = torch.minimum(torch.relu(src_w), max_idx)
    weight_h = torch.relu(1.0 - (src_h - grid_index).abs())
    weight_w = torch.relu(1.0 - (src_w - grid_index).abs())
    interp = (
        weight_h.reshape(total_patches, s, 1)
        * weight_w.reshape(total_patches, 1, s)
    ).reshape(total_patches, s * s)
    pos_embeds = emb.pos_embed_proj(interp.to(dtype)).to(dtype)
    patch_embeddings = patch_embeddings + pos_embeds

    # 4. Prepend [CLS] token at index 0 and apply pre-LayerNorm.
    cls_emb = (emb.class_embedding + emb.cls_position_embedding).reshape(
        1, self.hidden_size
    ).to(dtype)
    hidden_states = torch.cat([cls_emb, patch_embeddings], dim=0)
    hidden_states = self.backbone.ln_pre(hidden_states)

    # 5. 2D axial RoPE: [CLS] sits at (0, 0); patches are 1-indexed
    #    (row+1, col+1).
    w_pos = torch.cat([zero_coord, col + 1.0], dim=0)
    h_pos = torch.cat([zero_coord, row + 1.0], dim=0)
    freqs = torch.cat([w_pos * inv_freq, h_pos * inv_freq], dim=-1)
    cos_half = freqs.cos()
    sin_half = freqs.sin()
    cos = torch.stack((cos_half, cos_half), dim=-1).reshape(
        seq_len, 1, self.head_dim
    )
    sin = torch.stack((sin_half, sin_half), dim=-1).reshape(
        seq_len, 1, self.head_dim
    )

    # 6. Additive key mask: [CLS] and valid patches (col >= 0) get 0.0;
    #    padded patches (col in {-m, ..., -1}) get negative values in
    #    `[PADDING_MASK_VALUE, PADDING_MASK_VALUE / m]` (finite in fp16 flash
    #    SDPA). Avoids clamping to `[0, 1]`, which MLIR fuses into
    #    `tfl.relu_0_to_1` (unsupported by OpenCL/XNNPACK).
    patch_mask = torch.relu(-col) * (
        bidirectional_sdpa_lib.PADDING_MASK_VALUE / float(m)
    )
    attention_mask = torch.cat([zero_coord, patch_mask], dim=0).reshape(
        1, 1, 1, seq_len
    )

    # 7. Run 23 ViT encoder layers.
    for layer in self.backbone.layers:
      hidden_states = layer(hidden_states, cos, sin, attention_mask)

    # 8. Drop [CLS] and group each 2x2 neighborhood into one soft-token slot.
    patch_states = hidden_states[1:, :]
    return patch_states.reshape(1, num_groups, group_size * self.hidden_size)

  def merge_features(self, soft_tokens: torch.Tensor) -> torch.Tensor:
    """Projects `[1, N, m^2 * D_vis]` encoder features to `[1, N, D_text]`."""
    dtype = self.merger.proj_in.weight.dtype
    return self.merger(soft_tokens.to(dtype))


class _Inkling2LoopStaticMultimodalBody(nn.Module):
  """Container holding `language_model` and `visual` under `model.*`."""

  def __init__(
      self,
      language_model: nn.Module,
      visual: Inkling2StaticVisionModel,
  ):
    super().__init__()
    self.language_model = language_model
    self.visual = visual


class Inkling2LoopStaticForConditionalGeneration(nn.Module):
  """Static multimodal Inkling-2-Mini wrapper for text + vision export."""

  _can_compile_fullgraph = True
  _supports_attention_backend = True
  text_causal_lm: modeling_inkling2_loop_static.Inkling2LoopStaticForCausalLM
  lm_head: nn.Module

  def __init__(self, config: Any):
    super().__init__()
    self.config = copy.deepcopy(config)
    text_causal_lm = (
        modeling_inkling2_loop_static.Inkling2LoopStaticForCausalLM(config)
    )
    # Keep `text_causal_lm` outside `_modules` so `named_parameters()` emits
    # canonical `model.language_model.*`, `model.visual.*`, and `lm_head.*`
    # without duplicate parameter registration.
    self.__dict__["text_causal_lm"] = text_causal_lm
    vision_cfg = Inkling2VisionConfig.from_any(config)
    vision_cfg.text_hidden_size = int(text_causal_lm.config.hidden_size)
    register_text_vision_config(text_causal_lm.config, vision_cfg)
    self.model = _Inkling2LoopStaticMultimodalBody(
        language_model=text_causal_lm.model,
        visual=Inkling2StaticVisionModel(vision_cfg),
    )
    self.lm_head = text_causal_lm.lm_head

  def get_text_model(
      self,
  ) -> modeling_inkling2_loop_static.Inkling2LoopStaticForCausalLM:
    return self.text_causal_lm

  def get_input_embeddings(self) -> nn.Module:
    return self.text_causal_lm.get_input_embeddings()

  def set_input_embeddings(self, value: Any) -> None:
    self.text_causal_lm.set_input_embeddings(value)

  def get_output_embeddings(self) -> nn.Module:
    return self.text_causal_lm.get_output_embeddings()

  def set_output_embeddings(self, new_embeddings: Any) -> None:
    self.text_causal_lm.set_output_embeddings(new_embeddings)

  def set_attn_implementation(self, implementation: str) -> None:
    self.text_causal_lm.set_attn_implementation(implementation)

  def forward(self, *args: Any, **kwargs: Any) -> Any:
    return self.text_causal_lm(*args, **kwargs)
