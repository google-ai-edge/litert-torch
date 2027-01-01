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
"""Vision tower of NemoChonk checkpoints: config, layout folds and reference.

A NemoChonk checkpoint holds a vision tower in the upstream key layout:
`vision_encoder.*` (a ViT with 2D RoPE, RMS norms and gated feed-forwards),
`pre_mm_projector_norm`, `patch_merger` and `vision_language_adapter`. This
module derives the tower's dimensions from the `vision_encoder` section of
`params.json`, lists the checkpoint tensors the tower needs, and implements the
tower for a set of static image sizes (buckets) in the layout the export uses:

* The input is NHWC, `[1, H, W, C]`, and the patch convolution is a linear
  layer over reshaped patches (`fold_patch_conv`).
* The patch merger is a linear layer over reshaped `s x s` groups of patch
  embeddings (`fold_patch_merger`).
* The output holds one embedding per image token, row by row, in the width of
  the text model. The separators between rows (`image_token_ids`) are not part
  of it; the runtime inserts their text embeddings.

`VisionTower` is eager math and the reference the export is tested against.
The export replaces `VisionTower.ops` to emit composites.

Shape symbols: `D` tower width, `F` feed-forward width, `P` patch size, `C`
image channels, `s` merge size, `E` text width, `gh x gw` patch grid,
`N = gh * gw`, `h' x w'` image token grid, `T = h' * w'`.
"""

from collections.abc import Callable, Mapping, Sequence
import dataclasses
import hashlib
import math
import re
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

# The epsilon of every RMS norm of the tower. It is not a `params.json` field.
VISION_NORM_EPS = 1e-5

PROJECTOR_PATCH_MERGE = "patch_merge"

# Checkpoint key prefixes that belong to the vision tower.
CHECKPOINT_KEY_PREFIXES = (
    "vision_encoder.",
    "pre_mm_projector_norm.",
    "patch_merger.",
    "vision_language_adapter.",
)

_REQUIRED_FIELDS = (
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "num_attention_heads",
    "patch_size",
    "spatial_merge_size",
    "num_channels",
    "rope_theta",
    "image_token_id",
    "image_break_token_id",
    "image_end_token_id",
)

_LAYER_RE = re.compile(r"layers\.(\d+)\.(.+)$")

# Linear layers of one block, by module name, with their checkpoint group.
_ATTENTION_LINEARS = ("wq", "wk", "wv", "wo")
_FEED_FORWARD_LINEARS = ("w1", "w2", "w3")


def _positive(value: Any, name: str) -> int:
  if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
    raise ValueError(f"'{name}' must be a positive integer, got {value!r}.")
  return value


def _token_id(value: Any, name: str) -> int:
  if isinstance(value, bool) or not isinstance(value, int) or value < 0:
    raise ValueError(f"'{name}' must be a token id, got {value!r}.")
  return value


@dataclasses.dataclass(frozen=True)
class VisionConfig:
  """Dimensions of the vision tower of a checkpoint.

  Attributes:
    hidden_size: Tower width `D`.
    intermediate_size: Feed-forward width `F`.
    num_hidden_layers: Number of transformer blocks.
    num_attention_heads: Attention heads per block.
    patch_size: Patch size `P` in pixels.
    spatial_merge_size: Patches merged per image token along each axis, `s`.
    num_channels: Image channels `C`.
    max_image_size: Largest supported image height or width, in pixels.
    rope_theta: Base of the 2D RoPE frequencies.
    text_dim: Width `E` of the text model the tower projects into.
    image_token_id: Id of the image placeholder token.
    image_break_token_id: Id of the separator after a row of image tokens.
    image_end_token_id: Id of the separator after the last row.
    gelu_tanh_approximate: Whether the adapter GELU is the tanh approximation.
  """

  hidden_size: int
  intermediate_size: int
  num_hidden_layers: int
  num_attention_heads: int
  patch_size: int
  spatial_merge_size: int
  num_channels: int
  max_image_size: int
  rope_theta: float
  text_dim: int
  image_token_id: int
  image_break_token_id: int
  image_end_token_id: int
  gelu_tanh_approximate: bool = True

  @classmethod
  def from_params(cls, params: Mapping[str, Any]) -> "VisionConfig":
    """Builds and validates the config from a parsed `params.json`.

    Args:
      params: The parsed `params.json` (or the staged `config.json`).

    Returns:
      The validated config.

    Raises:
      ValueError: If the vision section is absent or malformed.
      NotImplementedError: If the tower is a variant this export does not
        implement.
    """
    section = params.get("vision_encoder")
    if not isinstance(section, Mapping) or not section:
      raise ValueError("params has no 'vision_encoder' section.")
    missing = [name for name in _REQUIRED_FIELDS if section.get(name) is None]
    if missing:
      raise ValueError(
          "params.vision_encoder lacks: " + ", ".join(sorted(missing)) + "."
      )
    projector = section.get("mm_projector_id")
    if projector != PROJECTOR_PATCH_MERGE:
      raise NotImplementedError(
          f"vision_encoder.mm_projector_id={projector!r} is not supported"
          f" (expected {PROJECTOR_PATCH_MERGE!r})."
      )
    if not section.get("add_pre_mm_projector_layer_norm", False):
      raise NotImplementedError(
          "vision_encoder.add_pre_mm_projector_layer_norm=false is not"
          " supported."
      )
    if section.get("adapter_bias", False):
      raise NotImplementedError(
          "vision_encoder.adapter_bias=true is not supported."
      )
    max_image_size = section.get("max_image_size")
    if max_image_size is None:
      max_image_size = section.get("image_size")
    config = cls(
        hidden_size=section["hidden_size"],
        intermediate_size=section["intermediate_size"],
        num_hidden_layers=section["num_hidden_layers"],
        num_attention_heads=section["num_attention_heads"],
        patch_size=section["patch_size"],
        spatial_merge_size=section["spatial_merge_size"],
        num_channels=section["num_channels"],
        max_image_size=max_image_size,
        rope_theta=float(section["rope_theta"]),
        text_dim=params.get("dim"),
        image_token_id=section["image_token_id"],
        image_break_token_id=section["image_break_token_id"],
        image_end_token_id=section["image_end_token_id"],
        gelu_tanh_approximate=bool(
            section.get("projector_gelu_tanh_approximate", True)
        ),
    )
    config.validate()
    return config

  @property
  def head_dim(self) -> int:
    """Width of one attention head, `D / heads`."""
    return self.hidden_size // self.num_attention_heads

  @property
  def token_stride(self) -> int:
    """Pixels covered by one image token along each axis."""
    return self.patch_size * self.spatial_merge_size

  @property
  def patch_dim(self) -> int:
    """Values of one flattened patch, `P * P * C`."""
    return self.patch_size * self.patch_size * self.num_channels

  @property
  def merge_dim(self) -> int:
    """Values of one flattened group of merged patches, `s * s * D`."""
    return self.spatial_merge_size * self.spatial_merge_size * self.hidden_size

  def validate(self) -> None:
    """Checks the dimensions.

    Raises:
      ValueError: If a field is malformed.
    """
    for name in (
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "patch_size",
        "spatial_merge_size",
        "num_channels",
        "max_image_size",
        "text_dim",
    ):
      _positive(getattr(self, name), name)
    for name in (
        "image_token_id",
        "image_break_token_id",
        "image_end_token_id",
    ):
      _token_id(getattr(self, name), name)
    if not self.rope_theta > 0.0:
      raise ValueError(f"rope_theta must be positive, got {self.rope_theta!r}.")
    if self.hidden_size % self.num_attention_heads != 0:
      raise ValueError(
          f"hidden_size ({self.hidden_size}) must be a multiple of"
          f" num_attention_heads ({self.num_attention_heads})."
      )
    if self.head_dim % 4 != 0:
      # Half of the rotated pairs encode the row and half the column.
      raise ValueError(
          f"The head dimension ({self.head_dim}) must be a multiple of 4 for"
          " 2D RoPE."
      )
    if self.max_image_size < self.token_stride:
      raise ValueError(
          f"max_image_size ({self.max_image_size}) is smaller than one image"
          f" token ({self.token_stride} pixels)."
      )


@dataclasses.dataclass(frozen=True)
class Grid:
  """One static image size (bucket) of a tower and what follows from it.

  Attributes:
    image_height: `H` in pixels.
    image_width: `W` in pixels.
    patches_height: `gh`.
    patches_width: `gw`.
    tokens_height: `h'`, rows of image tokens.
    tokens_width: `w'`, image tokens per row.
  """

  image_height: int
  image_width: int
  patches_height: int
  patches_width: int
  tokens_height: int
  tokens_width: int

  @property
  def num_patches(self) -> int:
    """`N`, the sequence length of the transformer."""
    return self.patches_height * self.patches_width

  @property
  def num_image_tokens(self) -> int:
    """`T = h' * w'`, the number of image embeddings the tower returns."""
    return self.tokens_height * self.tokens_width

  @property
  def num_positions(self) -> int:
    """Positions an image takes in a prompt: `T` plus one separator per row."""
    return self.tokens_height * (self.tokens_width + 1)

  @property
  def name(self) -> str:
    """`{H}x{W}`."""
    return f"{self.image_height}x{self.image_width}"


def parse_image_size(image_size: Any) -> tuple[int, int]:
  """Parses `S`, `'S'`, `'HxW'` or `(H, W)` into `(H, W)`."""
  if isinstance(image_size, bool):
    raise ValueError(f"Invalid image size: {image_size!r}.")
  if isinstance(image_size, int):
    return image_size, image_size
  if isinstance(image_size, str):
    match = re.fullmatch(r"\s*(\d+)\s*(?:[xX]\s*(\d+)\s*)?", image_size)
    if match is None:
      raise ValueError(
          f"Invalid image size {image_size!r}: expected 'S' or 'HxW'."
      )
    height = int(match.group(1))
    return height, int(match.group(2)) if match.group(2) else height
  if isinstance(image_size, Sequence) and len(image_size) == 2:
    height, width = image_size
    if all(isinstance(v, int) and not isinstance(v, bool) for v in image_size):
      return height, width
  raise ValueError(f"Invalid image size: {image_size!r}.")


def resolve_grid(config: VisionConfig, image_size: Any) -> Grid:
  """Returns the grid of a static image size.

  Args:
    config: The tower config.
    image_size: `S`, `'S'`, `'HxW'` or `(H, W)`, in pixels.

  Returns:
    The grid.

  Raises:
    ValueError: If a side is not a positive multiple of the pixels of one image
      token, or exceeds `config.max_image_size`.
  """
  height, width = parse_image_size(image_size)
  stride = config.token_stride
  for name, side in (("height", height), ("width", width)):
    if side <= 0 or side % stride != 0:
      raise ValueError(
          f"The image {name} ({side}) must be a positive multiple of {stride}"
          f" (patch size {config.patch_size} times merge size"
          f" {config.spatial_merge_size})."
      )
    if side > config.max_image_size:
      raise ValueError(
          f"The image {name} ({side}) exceeds the largest supported size"
          f" ({config.max_image_size})."
      )
  return Grid(
      image_height=height,
      image_width=width,
      patches_height=height // config.patch_size,
      patches_width=width // config.patch_size,
      tokens_height=height // stride,
      tokens_width=width // stride,
  )


def resolve_grids(config: VisionConfig, image_sizes: Any) -> list[Grid]:
  """Returns the grids of a list of static image sizes.

  Args:
    config: The tower config.
    image_sizes: One size (`S`, `'S'`, `'HxW'` or `(H, W)`), a comma-separated
      string of sizes, or a list of sizes.

  Returns:
    The grids, in the given order.

  Raises:
    ValueError: If there is no size, a size is not valid (see `resolve_grid`)
      or a size is given twice.
  """
  if isinstance(image_sizes, str):
    sizes = image_sizes.split(",")
  elif isinstance(image_sizes, list):
    sizes = list(image_sizes)
  else:
    sizes = [image_sizes]
  if not sizes:
    raise ValueError("At least one image size is required.")
  grids = []
  for size in sizes:
    grid = resolve_grid(config, size)
    if grid in grids:
      raise ValueError(f"The image size {grid.name} is given twice.")
    grids.append(grid)
  return grids


def image_token_ids(config: VisionConfig, grid: Grid) -> list[int]:
  """Returns the token ids an image stands for in a prompt, row by row.

  Each row is `w'` image tokens followed by the break token; the last token of
  the sequence is the end token instead. The tower returns the embeddings of
  the image tokens; the runtime embeds the break and end tokens as text.

  Args:
    config: The tower config, which holds the image, break and end token ids.
    grid: The image size, which gives the rows of image tokens and the image
      tokens per row.

  Returns:
    The token ids, `tokens_height * (tokens_width + 1)` of them.
  """
  row = [config.image_token_id] * grid.tokens_width
  ids = (row + [config.image_break_token_id]) * grid.tokens_height
  ids[-1] = config.image_end_token_id
  return ids


# ------------------------------------------------------------------------------
# Checkpoint tensors.
# ------------------------------------------------------------------------------


def expected_checkpoint_tensors(
    config: VisionConfig,
) -> dict[str, tuple[int, ...]]:
  """Returns the shape of every checkpoint tensor of the tower, by key."""
  d, f = config.hidden_size, config.intermediate_size
  p, c, t = config.patch_size, config.num_channels, config.text_dim
  tensors: dict[str, tuple[int, ...]] = {
      "patch_merger.merging_layer.weight": (d, config.merge_dim),
      "pre_mm_projector_norm.weight": (d,),
      "vision_encoder.ln_pre.weight": (d,),
      "vision_encoder.patch_conv.weight": (d, c, p, p),
      "vision_language_adapter.w_in.weight": (t, d),
      "vision_language_adapter.w_out.weight": (t, t),
  }
  for layer in range(config.num_hidden_layers):
    prefix = f"vision_encoder.transformer.layers.{layer}"
    for name in _ATTENTION_LINEARS:
      tensors[f"{prefix}.attention.{name}.weight"] = (d, d)
    tensors[f"{prefix}.attention_norm.weight"] = (d,)
    tensors[f"{prefix}.feed_forward.w1.weight"] = (f, d)
    tensors[f"{prefix}.feed_forward.w2.weight"] = (d, f)
    tensors[f"{prefix}.feed_forward.w3.weight"] = (f, d)
    tensors[f"{prefix}.ffn_norm.weight"] = (d,)
  return dict(sorted(tensors.items()))


def manifest_line(
    name: str, dtype: str, shape: Sequence[int], num_bytes: int
) -> str:
  return f"{name}\t{dtype}\t{list(shape)}\t{num_bytes}\n"


def manifest_tsv(config: VisionConfig, dtype: str = "BF16") -> str:
  """Returns the manifest of the tower's checkpoint tensors.

  One line `name<TAB>dtype<TAB>shape<TAB>bytes` per tensor, sorted by name.

  Args:
    config: The tower config.
    dtype: The safetensors dtype name of the tensors; 2-byte elements.
  """
  return "".join(
      manifest_line(name, dtype, shape, 2 * math.prod(shape))
      for name, shape in expected_checkpoint_tensors(config).items()
  )


def manifest_sha256(manifest: str) -> str:
  return hashlib.sha256(manifest.encode("utf-8")).hexdigest()


def fold_patch_conv(weight: torch.Tensor) -> torch.Tensor:
  """Reorders a patch convolution weight for NHWC patches.

  A flattened NHWC patch has index `ky * P * C + kx * C + c`.

  Args:
    weight: `[D, C, P, P]`, the weight of a stride-`P` convolution.

  Returns:
    `[D, P * P * C]`, the weight of the equivalent linear layer.
  """
  if weight.dim() != 4 or weight.shape[2] != weight.shape[3]:
    raise ValueError(
        "Expected a patch convolution weight [D, C, P, P], got"
        f" {tuple(weight.shape)}."
    )
  return weight.permute(0, 2, 3, 1).reshape(weight.shape[0], -1)


def fold_patch_merger(weight: torch.Tensor, merge_size: int) -> torch.Tensor:
  """Reorders a patch merger weight for position-major groups.

  The checkpoint merger reads a group of `s x s` patch embeddings channel-major
  (index `c * s * s + ki * s + kj`). The tower builds the group by reshaping,
  which yields it position-major (index `(ki * s + kj) * D + c`).

  Args:
    weight: `[out, D * s * s]`.
    merge_size: `s`.

  Returns:
    `[out, s * s * D]`.
  """
  positions = merge_size * merge_size
  if weight.dim() != 2 or weight.shape[1] % positions != 0:
    raise ValueError(
        f"Expected a patch merger weight [out, D * {positions}], got"
        f" {tuple(weight.shape)}."
    )
  out_features = weight.shape[0]
  return (
      weight.reshape(out_features, -1, positions)
      .permute(0, 2, 1)
      .reshape(out_features, -1)
  )


def parameter_source(name: str) -> tuple[str, str | None] | None:
  """Maps a `VisionTower` parameter to its checkpoint key.

  Args:
    name: Parameter name relative to the tower, e.g. `layers.3.wq.weight`.

  Returns:
    `(checkpoint key, fold)` with fold `'patch_conv'`, `'patch_merger'` or
    `None`; or `None` if `name` is not a tower parameter.
  """
  fixed = {
      "patch_embed.weight": ("vision_encoder.patch_conv.weight", "patch_conv"),
      "ln_pre_w": ("vision_encoder.ln_pre.weight", None),
      "proj_norm_w": ("pre_mm_projector_norm.weight", None),
      "merger.weight": ("patch_merger.merging_layer.weight", "patch_merger"),
      "w_in.weight": ("vision_language_adapter.w_in.weight", None),
      "w_out.weight": ("vision_language_adapter.w_out.weight", None),
  }
  if name in fixed:
    return fixed[name]
  match = _LAYER_RE.fullmatch(name)
  if match is None:
    return None
  prefix = f"vision_encoder.transformer.layers.{int(match.group(1))}"
  field = match.group(2)
  if field == "attn_norm_w":
    return f"{prefix}.attention_norm.weight", None
  if field == "ffn_norm_w":
    return f"{prefix}.ffn_norm.weight", None
  linear, _, attr = field.partition(".")
  if attr != "weight":
    return None
  if linear in _ATTENTION_LINEARS:
    return f"{prefix}.attention.{linear}.weight", None
  if linear in _FEED_FORWARD_LINEARS:
    return f"{prefix}.feed_forward.{linear}.weight", None
  return None


def resolve_parameter(
    name: str,
    read: Callable[[str], torch.Tensor],
    config: VisionConfig,
) -> torch.Tensor | None:
  """Builds the value of a tower parameter from its checkpoint tensor.

  The folds only reorder elements, so the checkpoint dtype and values are kept.

  Args:
    name: Parameter name relative to the tower.
    read: Returns a checkpoint tensor by key.
    config: The tower config.

  Returns:
    The parameter value in the checkpoint dtype, or `None` if `name` is not a
    tower parameter.
  """
  source = parameter_source(name)
  if source is None:
    return None
  key, fold = source
  value = read(key)
  if fold == "patch_conv":
    return fold_patch_conv(value)
  if fold == "patch_merger":
    return fold_patch_merger(value, config.spatial_merge_size)
  return value


# ------------------------------------------------------------------------------
# Reference math.
# ------------------------------------------------------------------------------


def rope_tables(
    config: VisionConfig, grid: Grid
) -> tuple[torch.Tensor, torch.Tensor]:
  """Returns the cosine and sine tables of the 2D RoPE of a grid.

  With `f[i] = theta ** (-2 * i / head_dim)`, pair `j` of a head (elements
  `2 * j` and `2 * j + 1`) is rotated by `gy * f[2 * j]` in the first half of
  the pairs and by `gx * f[2 * (j - head_dim / 4) + 1]` in the second half,
  where `(gy, gx)` is the position of the patch. The angle of a pair is stored
  for both of its elements.

  Args:
    config: The tower config.
    grid: The grid.

  Returns:
    `(cos, sin)`, each float32 `[1, N, 1, head_dim]`, computed in float64.
  """
  head_dim = config.head_dim
  freqs = config.rope_theta ** (
      -torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim
  )
  gh, gw = grid.patches_height, grid.patches_width
  rows = torch.arange(gh, dtype=torch.float64)[:, None] * freqs[0::2][None, :]
  cols = torch.arange(gw, dtype=torch.float64)[:, None] * freqs[1::2][None, :]
  angles = torch.cat(
      [
          rows[:, None, :].expand(gh, gw, -1),
          cols[None, :, :].expand(gh, gw, -1),
      ],
      dim=-1,
  )
  angles = angles.reshape(gh * gw, head_dim // 2).repeat_interleave(2, dim=-1)
  shape = (1, gh * gw, 1, head_dim)
  return (
      torch.cos(angles).to(torch.float32).reshape(shape),
      torch.sin(angles).to(torch.float32).reshape(shape),
  )


def rms_norm(
    x: torch.Tensor, weight: torch.Tensor, *, eps: float = VISION_NORM_EPS
) -> torch.Tensor:
  """`x * rsqrt(mean(x * x, -1) + eps) * weight`, normalized in float32."""
  wide = x.to(torch.float32)
  scale = torch.rsqrt(torch.mean(wide * wide, dim=-1, keepdim=True) + eps)
  return (wide * scale).to(x.dtype) * weight


def attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    scale: float,
) -> torch.Tensor:
  """Bidirectional attention: `softmax(scale * Q K^T) V`.

  Args:
    query: `[1, N, heads, head_dim]`.
    key: `[1, N, heads, head_dim]`.
    value: `[1, N, heads, head_dim]`.
    scale: Scale of the scores.

  Returns:
    `[1, N, heads, head_dim]`.
  """
  scores = torch.matmul(
      query.permute(0, 2, 1, 3) * scale, key.permute(0, 2, 3, 1)
  )
  probs = torch.softmax(scores.to(torch.float32), dim=-1).to(query.dtype)
  return torch.matmul(probs, value.permute(0, 2, 1, 3)).permute(0, 2, 1, 3)


def apply_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
  """Rotates the pairs `(x[2j], x[2j+1])` of every head.

  `out[2j] = x[2j] * cos - x[2j+1] * sin` and
  `out[2j+1] = x[2j] * sin + x[2j+1] * cos`, written with tensors of rank 4 and
  without negation or strided slicing.

  Args:
    x: `[1, N, heads, head_dim]`.
    cos: `[1, N, 1, head_dim]`.
    sin: `[1, N, 1, head_dim]`.

  Returns:
    `[1, N, heads, head_dim]`.
  """
  _, n, heads, head_dim = x.shape
  even, odd = torch.split(
      x.reshape(1, n, heads * head_dim // 2, 2), [1, 1], dim=-1
  )
  rotated = torch.cat([odd * -1.0, even], dim=-1).reshape(1, n, heads, head_dim)
  return x * cos + rotated * sin


class VisionOps:
  """Lowering points of the tower. The defaults are the reference math.

  The export replaces the instance on the tower with one that emits composites.
  """

  def rms_norm(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return rms_norm(x, weight, eps=VISION_NORM_EPS)

  def attention(
      self,
      query: torch.Tensor,
      key: torch.Tensor,
      value: torch.Tensor,
      *,
      scale: float,
  ) -> torch.Tensor:
    return attention(query, key, value, scale=scale)


# ------------------------------------------------------------------------------
# Modules.
# ------------------------------------------------------------------------------


def _linear(in_features: int, out_features: int) -> nn.Linear:
  return nn.Linear(in_features, out_features, bias=False)


def _norm_weight(size: int) -> nn.Parameter:
  return nn.Parameter(torch.ones((size,), dtype=torch.float32))


class VisionBlock(nn.Module):
  """A pre-norm block: rotary self-attention, then a gated feed-forward."""

  def __init__(self, config: VisionConfig):
    super().__init__()
    d, f = config.hidden_size, config.intermediate_size
    self.num_heads = config.num_attention_heads
    self.head_dim = config.head_dim
    self.scale = 1.0 / math.sqrt(config.head_dim)
    self.attn_norm_w = _norm_weight(d)
    self.wq = _linear(d, d)
    self.wk = _linear(d, d)
    self.wv = _linear(d, d)
    self.wo = _linear(d, d)
    self.ffn_norm_w = _norm_weight(d)
    self.w1 = _linear(d, f)
    self.w2 = _linear(f, d)
    self.w3 = _linear(d, f)

  def forward(
      self,
      x: torch.Tensor,
      cos: torch.Tensor,
      sin: torch.Tensor,
      ops: VisionOps,
  ) -> torch.Tensor:
    _, n, d = x.shape
    heads = (1, n, self.num_heads, self.head_dim)
    normed = ops.rms_norm(x, self.attn_norm_w)
    query = apply_rope(self.wq(normed).reshape(heads), cos, sin)
    key = apply_rope(self.wk(normed).reshape(heads), cos, sin)
    value = self.wv(normed).reshape(heads)
    mixed = ops.attention(query, key, value, scale=self.scale)
    x = x + self.wo(mixed.reshape(1, n, d))
    normed = ops.rms_norm(x, self.ffn_norm_w)
    gate = self.w1(normed)
    return x + self.w2(gate * torch.sigmoid(gate) * self.w3(normed))


class VisionTower(nn.Module):
  """The vision tower for a set of static image sizes.

  `forward` maps a normalized NHWC image `[1, H, W, C]` of one of the sizes to
  `[1, T, E]`: one embedding per image token, in the width of the text model.
  The sizes share every parameter; each has its own RoPE tables.

  Attributes:
    config: The tower config.
    grids: The static image sizes.
    ops: The lowering points.
  """

  def __init__(self, config: VisionConfig, grids: Sequence[Grid]):
    """Initializes the tower.

    Args:
      config: The tower config.
      grids: The static image sizes; at least one, without repeats.
    """
    super().__init__()
    if not grids or len(set(grids)) != len(grids):
      raise ValueError(
          "A tower needs at least one image size, each given once; got"
          f" {[grid.name for grid in grids]}."
      )
    self.config = config
    self.grids = tuple(grids)
    self.ops = VisionOps()
    d, e = config.hidden_size, config.text_dim
    self.patch_embed = _linear(config.patch_dim, d)
    self.ln_pre_w = _norm_weight(d)
    self.layers = nn.ModuleList(
        [VisionBlock(config) for _ in range(config.num_hidden_layers)]
    )
    self.proj_norm_w = _norm_weight(d)
    self.merger = _linear(config.merge_dim, d)
    self.w_in = _linear(d, e)
    self.w_out = _linear(e, e)
    for index, grid in enumerate(self.grids):
      cos, sin = rope_tables(config, grid)
      self.register_buffer(f"rope_cos_{index}", cos, persistent=False)
      self.register_buffer(f"rope_sin_{index}", sin, persistent=False)

  def set_attn_implementation(self, implementation: str) -> None:
    """Accepts the export pipeline's attention selection; there is only one."""
    del implementation

  def forward(self, images: torch.Tensor) -> torch.Tensor:
    """Encodes one image.

    Args:
      images: `[1, H, W, C]`, RGB, normalized, of one of the tower's sizes.

    Returns:
      `[1, T, E]`.
    """
    config = self.config
    shapes = [
        (1, grid.image_height, grid.image_width, config.num_channels)
        for grid in self.grids
    ]
    if tuple(images.shape) not in shapes:
      raise ValueError(
          f"images must have one of the shapes {shapes}, got"
          f" {tuple(images.shape)}."
      )
    index = shapes.index(tuple(images.shape))
    grid = self.grids[index]
    cos = getattr(self, f"rope_cos_{index}")
    sin = getattr(self, f"rope_sin_{index}")
    p, s = config.patch_size, config.spatial_merge_size
    gh, gw = grid.patches_height, grid.patches_width
    th, tw = grid.tokens_height, grid.tokens_width
    # Patches, in raster order, each flattened as (ky, kx, c).
    x = images.reshape(gh, p, gw, p * config.num_channels)
    x = x.permute(0, 2, 1, 3).reshape(1, gh * gw, config.patch_dim)
    x = self.ops.rms_norm(self.patch_embed(x), self.ln_pre_w)
    for layer in self.layers:
      x = layer(x, cos, sin, self.ops)
    x = self.ops.rms_norm(x, self.proj_norm_w)
    # Groups of s x s patch embeddings, each flattened as (ki, kj, channel).
    x = x.reshape(th, s, tw, s * config.hidden_size)
    x = x.permute(0, 2, 1, 3).reshape(1, th * tw, config.merge_dim)
    x = self.w_in(self.merger(x))
    x = F.gelu(
        x, approximate="tanh" if config.gelu_tanh_approximate else "none"
    )
    return self.w_out(x)


def load_parameters(
    tower: VisionTower, read: Callable[[str], torch.Tensor]
) -> VisionTower:
  """Loads every parameter of an eager tower from checkpoint tensors.

  Args:
    tower: The tower, with real (not meta) parameters.
    read: Returns a checkpoint tensor by key.

  Returns:
    The same tower.

  Raises:
    ValueError: If a parameter has no checkpoint mapping or a wrong shape.
  """
  with torch.no_grad():
    for name, param in tower.named_parameters():
      value = resolve_parameter(name, read, tower.config)
      if value is None:
        raise ValueError(f"No checkpoint mapping for parameter '{name}'.")
      if tuple(value.shape) != tuple(param.shape):
        raise ValueError(
            f"Checkpoint value of '{name}' has shape {tuple(value.shape)},"
            f" expected {tuple(param.shape)}."
        )
      param.copy_(value.to(param.dtype))
  return tower
