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
"""Pre-quantized Converter V2 export for `compressed-tensors` INT4 checkpoints.

Streams pre-quantized `compressed-tensors` (`format="pack-quantized"`,
symmetric 4-bit integer weights) directly into LiteRT Converter V2 without
materializing float expert weights or running post-conversion
`litert_quantizer`:

* Routed MoE experts stored per-expert as
  `{prefix}.{e}.{gate_proj,up_proj,down_proj}.{weight_packed,weight_scale}` are
  bit-repacked losslessly (`uint8 ^ 0x88`) into `PreQuantInt4MoEExperts`
  (`litert_torch::moe_int4` -> `tfl.custom "moe"`, `weight_type="int4"`).
* Dense `nn.Linear` projections that are themselves `compressed-tensors`
  INT4-packed are bit-repacked losslessly into `PreQuantBlockwiseLinear`.
* Unquantized (BF16/FP16/FP32) dense linears in `ignore` (including fused
  `qkv_proj`, `in_proj_zba`, `gate_up_proj`, and `lm_head`) are quantized
  on-the-fly during V2 streaming to symmetric per-channel INT8
  (`PreQuantPerChannelLinear`), leaving tiny router / `shared_expert_gate`
  weights in float.
* Unquantized `nn.Embedding` tables (`embed_tokens`) are quantized on-the-fly
  to blockwise INT4 (`PreQuantBlockwiseEmbedding`, block size 32, fp16 scales).
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
import contextlib
import re
from typing import Any

from litert_torch.generative.export_hf.core import quantization_layer
from litert_torch.generative.export_hf.core.quantization_layer import prequant_layers
from litert_torch.generative.layers import moe
import torch
from torch import nn

QUANT_METHOD = "compressed-tensors"
CHECKPOINT_PARAM_SUFFIXES = (
    "weight_packed",
    "weight_scale",
    "weight_shape",
)

# Minimum non-zero float16 scale so all-zero embedding/linear blocks never
# emit 0.0 fp16 scales (which XNNPACK rejects for INT4 blockwise ops), while
# still reconstructing exact 0.0 (`0 * scale == 0.0`).
_MIN_FP16_SCALE = 1e-4
_MIN_FP32_SCALE = 1e-8
_DEFAULT_EMBEDDING_BLOCK_SIZE = 32
_DEFAULT_INT4_GROUP_SIZE = 128

_WRAPPER_PREFIXES = (
    "model.static_model.model.",
    "model.static_model.",
    "static_model.model.",
    "static_model.",
    "model.language_model.",
    "language_model.",
    "model.model.",
    "model.",
)
_EXPERT_CHECKPOINT_PREFIXES = (
    "llm.model.",
    "llm.",
    "model.language_model.",
    "language_model.",
    "model.",
    "",
)
_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.mlp\.experts$")


def repack_compressed_tensors_int4_to_tflite(
    weight_packed: torch.Tensor,
) -> torch.Tensor:
  """Losslessly repacks `compressed-tensors` `int32` INT4 to TFLite `uint8`.

  `compressed-tensors` (`pack-quantized`, `num_bits=4`, `symmetric=True`)
  packs 8 unsigned offset-8 nibbles (`u = q + 8` for signed `q in [-8, 7]`)
  LSB-first into little-endian `int32`. TFLite signed INT4 packs two
  two's-complement nibbles (`q & 0xF`) LSB-first per `uint8`. Since
  `((q + 8) ^ 8) & 0xF == (q & 0xF)` for all `q in [-8, 7]`, viewing the
  little-endian `int32` buffer as `uint8` and XORing with `0x88` performs exact
  lossless bit conversion in O(1) memory overhead.

  Args:
    weight_packed: Tensor of shape `[..., in_features // 8]` and dtype `int32`.

  Returns:
    Packed TFLite INT4 `uint8` tensor of shape `[..., in_features // 2]`.

  Raises:
    ValueError: If `weight_packed` does not have dtype `torch.int32`.
  """
  if weight_packed.dtype != torch.int32:
    raise ValueError(
        f"Expected int32 weight_packed tensor, got {weight_packed.dtype}."
    )
  wp = weight_packed.detach().cpu().contiguous()
  # Use explicit little-endian byte extraction via view on little-endian CPUs,
  # which matches `safetensors` little-endian `I32` storage.
  packed_u8 = wp.view(torch.uint8)
  return torch.bitwise_xor(packed_u8, 0x88).contiguous()


def unpack_compressed_tensors_int4(
    weight_packed: torch.Tensor,
    weight_shape: Sequence[int] | None = None,
) -> torch.Tensor:
  """Unpacks `compressed-tensors` `int32` INT4 into signed `int8` `[-8, 7]`.

  Matches
  `compressed_tensors.compressors.pack_quantized.helpers.unpack_from_int32`
  for `num_bits=4` symmetric weights.

  Args:
    weight_packed: Tensor of shape `[..., in_features // 8]` and dtype `int32`.
    weight_shape: Optional target shape `[out_features, in_features]` to trim or
      validate unpacked dimensions.

  Returns:
    Signed `int8` tensor with values in `[-8, 7]`.
  """
  if weight_packed.dtype != torch.int32:
    raise ValueError(
        f"Expected int32 weight_packed tensor, got {weight_packed.dtype}."
    )
  wp = weight_packed.detach().cpu()
  shifts = torch.arange(0, 32, 4, dtype=torch.int32)
  # Shift in int32 then mask low 4 bits to get unsigned offset-8 codes [0, 15].
  nibbles = (wp.unsqueeze(-1) >> shifts) & 0xF
  codes = (nibbles - 8).reshape(*wp.shape[:-1], wp.shape[-1] * 8).to(torch.int8)
  if weight_shape is not None:
    target = tuple(int(d) for d in weight_shape)
    if codes.shape != target:
      codes = codes[..., : target[-1]].reshape(target)
  return codes.contiguous()


def quantize_symmetric_per_channel_int8(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Quantizes a 2D float weight to symmetric per-channel INT8.

  Args:
    weight: Float weight tensor of shape `[out_features, in_features]`.

  Returns:
    Tuple of `(qweight_int8, scales_fp32)` with shapes
    `[out_features, in_features]` and `[out_features]`.
  """
  w_f32 = weight.detach().cpu().to(torch.float32)
  max_abs = w_f32.abs().amax(dim=-1)
  scales = (max_abs / 127.0).clamp(min=_MIN_FP32_SCALE)
  qweight = (
      torch.round(w_f32 / scales.unsqueeze(-1))
      .clamp(-127.0, 127.0)
      .to(torch.int8)
  )
  return qweight.contiguous(), scales.contiguous()


def quantize_symmetric_blockwise_int4(
    weight: torch.Tensor,
    block_size: int = _DEFAULT_EMBEDDING_BLOCK_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Quantizes a 2D float weight to symmetric blockwise INT4 with fp16 scales.

  Args:
    weight: Float weight tensor of shape `[rows, cols]` where `cols` is
      divisible by `block_size`.
    block_size: Number of elements per quantization block along `cols`.

  Returns:
    Tuple of `(packed_u8, scales_fp16)` where `packed_u8` has shape
    `[rows, cols // 2]` (TFLite LSB-first signed INT4) and `scales_fp16` has
    shape `[rows, cols // block_size]`.

  Raises:
    ValueError: If `cols` is not divisible by `block_size`.
  """
  if weight.ndim != 2:
    raise ValueError(
        f"Expected 2D weight tensor, got shape {tuple(weight.shape)}."
    )
  rows, cols = weight.shape
  if cols % block_size != 0:
    raise ValueError(
        f"Weight columns ({cols}) must be divisible by block_size"
        f" ({block_size})."
    )
  w_f32 = weight.detach().cpu().to(torch.float32)
  blocks = w_f32.reshape(rows, cols // block_size, block_size)
  max_abs = blocks.abs().amax(dim=-1)
  scales_fp16 = (max_abs / 7.0).clamp(min=_MIN_FP16_SCALE).to(torch.float16)
  scales_f32 = scales_fp16.to(torch.float32)
  codes = (
      torch.round(blocks / scales_f32.unsqueeze(-1))
      .clamp(-8.0, 7.0)
      .to(torch.int8)
      .reshape(rows, cols)
  )
  packed = prequant_layers.pack_tflite_int4(codes)
  return packed.contiguous(), scales_fp16.contiguous()


def _extract_int4_group_spec(
    quant_config: Mapping[str, Any],
) -> tuple[int, str] | None:
  """Returns `(group_size, strategy)` if `quant_config` is INT4 pack-quantized.

  Args:
    quant_config: Plain `quantization_config` dictionary.

  Returns:
    `(group_size, strategy)` when `quant_config` declares symmetric 4-bit
    integer `pack-quantized` weights, or `None` otherwise.
  """
  if quant_config.get("quant_method") != QUANT_METHOD:
    return None
  status = quant_config.get("quantization_status", "compressed")
  if status not in ("compressed", None):
    return None
  top_format = quant_config.get("format")
  groups = quant_config.get("config_groups")
  if not isinstance(groups, Mapping) or not groups:
    return None
  for group in groups.values():
    if not isinstance(group, Mapping):
      continue
    fmt = group.get("format") or top_format
    if fmt != "pack-quantized":
      continue
    weights = group.get("weights")
    if not isinstance(weights, Mapping):
      continue
    if (
        weights.get("num_bits") == 4
        and weights.get("type", "int") == "int"
        and bool(weights.get("symmetric", True))
        and weights.get("strategy") in ("group", "channel")
    ):
      strategy = str(weights.get("strategy"))
      raw_gs = weights.get("group_size")
      group_size = (
          int(raw_gs)
          if raw_gs is not None and int(raw_gs) > 0
          else _DEFAULT_INT4_GROUP_SIZE
      )
      return group_size, strategy
  return None


def is_compressed_tensors_int4_config(quant_config: Mapping[str, Any]) -> bool:
  """Returns whether `quant_config` is a supported INT4 `compressed-tensors` cfg."""
  return _extract_int4_group_spec(quant_config) is not None


def _strip_export_prefix(name: str) -> str:
  """Strips export wrapper prefixes (`model.static_model.`, etc.) from `name`."""
  for prefix in _WRAPPER_PREFIXES:
    if name.startswith(prefix):
      return name[len(prefix) :]
  return name


def _get_weight_map(base_loader: Any) -> Mapping[str, str]:
  wmap = getattr(base_loader, "_weight_map", None)
  return wmap if isinstance(wmap, Mapping) else {}


def _find_checkpoint_key_with_suffix(
    mod_name: str,
    suffix: str,
    base_loader: Any,
) -> str | None:
  """Finds a checkpoint key `{prefix}{stripped}.{suffix}` in `base_loader`."""
  wmap = _get_weight_map(base_loader)
  stripped = _strip_export_prefix(mod_name)
  candidates = [f"{mod_name}.{suffix}", f"{stripped}.{suffix}"]
  for prefix in _EXPERT_CHECKPOINT_PREFIXES:
    candidates.append(f"{prefix}{stripped}.{suffix}")
  for cand in candidates:
    if cand in wmap:
      return cand
  return None


def _find_experts_checkpoint_prefix(
    mod_name: str,
    base_loader: Any,
) -> str | None:
  """Finds the checkpoint prefix for per-expert `compressed-tensors` weights."""
  wmap = _get_weight_map(base_loader)
  stripped = _strip_export_prefix(mod_name)
  match = _LAYER_RE.search(stripped)
  layer_suffix = (
      f"layers.{match.group(1)}.mlp.experts" if match is not None else stripped
  )
  candidates = [mod_name, stripped, layer_suffix]
  for prefix in _EXPERT_CHECKPOINT_PREFIXES:
    candidates.append(f"{prefix}{stripped}")
    candidates.append(f"{prefix}{layer_suffix}")
  for cand in dict.fromkeys(candidates):
    if f"{cand}.0.gate_proj.weight_packed" in wmap:
      return cand
  return None


def _infer_blocks_per_row(
    base_loader: Any,
    scale_key: str,
    in_features: int,
    fallback_group_size: int,
) -> int:
  """Infers `blocks_per_row` from the checkpoint's `weight_scale` tensor."""
  scale_t = prequant_layers.read_owned_tensor(base_loader, scale_key)
  if scale_t.ndim == 2 and scale_t.shape[1] >= 1:
    blocks = int(scale_t.shape[1])
    if in_features % blocks == 0:
      return blocks
  if in_features % fallback_group_size == 0:
    return in_features // fallback_group_size
  return 1


class CompressedTensorsInt4MoEExperts(prequant_layers.PreQuantInt4MoEExperts):
  """Pre-quantized INT4 MoE experts streaming from `compressed-tensors` shards."""

  def __init__(
      self,
      *,
      num_experts: int,
      num_active_experts: int,
      hidden_dim: int,
      intermediate_dim: int,
      experts_prefix: str,
      gate_blocks_per_row: int,
      down_blocks_per_row: int,
      activation: str = "silu",
      gate_softcap: float = 0.0,
      up_softcap: float = 0.0,
      per_expert_scale_binding: Any = None,
      per_expert_scale: torch.Tensor | None = None,
  ) -> None:
    super().__init__(
        num_experts=num_experts,
        num_active_experts=num_active_experts,
        hidden_dim=hidden_dim,
        intermediate_dim=intermediate_dim,
        gate_weight_key=f"{experts_prefix}.*.gate_proj.weight_packed",
        gate_scale_key=f"{experts_prefix}.*.gate_proj.weight_scale",
        up_weight_key=f"{experts_prefix}.*.up_proj.weight_packed",
        up_scale_key=f"{experts_prefix}.*.up_proj.weight_scale",
        down_weight_key=f"{experts_prefix}.*.down_proj.weight_packed",
        down_scale_key=f"{experts_prefix}.*.down_proj.weight_scale",
        gate_blocks_per_row=gate_blocks_per_row,
        down_blocks_per_row=down_blocks_per_row,
        activation=activation,
        gate_softcap=gate_softcap,
        up_softcap=up_softcap,
        per_expert_scale_binding=per_expert_scale_binding,
        per_expert_scale=per_expert_scale,
    )
    self._experts_prefix = experts_prefix
    self._gate_blocks_per_row = int(gate_blocks_per_row)
    self._down_blocks_per_row = int(down_blocks_per_row)
    if per_expert_scale_binding is None and per_expert_scale is None:
      # Register unit per_expert_scale as a CPU buffer so Converter V2's
      # `buffers_on_meta` cleanly moves it to meta during tracing and serves
      # its value in `params.bin` without cross-device fake-tensor issues.
      self.register_buffer(
          "per_expert_scale",
          torch.ones((1, 1, 1, self.num_experts), dtype=torch.float32),
          persistent=False,
      )

  def _load_packed_weight(
      self,
      weights_loader: prequant_layers.WeightsLoader,
      proj_name: str,
      out_dim: int,
      in_dim: int,
  ) -> torch.Tensor:
    """Streams and bit-repacks `[out_dim, num_experts, 1, in_dim // 2]` uint8."""
    out = torch.empty(
        (out_dim, self.num_experts, 1, in_dim // 2), dtype=torch.uint8
    )
    for expert_idx in range(self.num_experts):
      key = f"{self._experts_prefix}.{expert_idx}.{proj_name}.weight_packed"
      packed = prequant_layers.read_owned_tensor(weights_loader, key)
      out[:, expert_idx, 0, :] = repack_compressed_tensors_int4_to_tflite(
          packed
      )
    num_elems = out_dim * self.num_experts * in_dim
    # pylint: disable=protected-access
    return prequant_layers._maybe_unpack_small_int4(out, num_elems)
    # pylint: enable=protected-access

  def _load_scale(
      self,
      weights_loader: prequant_layers.WeightsLoader,
      proj_name: str,
      out_dim: int,
      blocks_per_row: int,
  ) -> torch.Tensor:
    """Streams `[out_dim, num_experts, 1, blocks_per_row]` float16 scales."""
    out = torch.empty(
        (out_dim, self.num_experts, 1, blocks_per_row), dtype=torch.float16
    )
    for expert_idx in range(self.num_experts):
      key = f"{self._experts_prefix}.{expert_idx}.{proj_name}.weight_scale"
      scale = prequant_layers.read_owned_tensor(weights_loader, key)
      scale_fp16 = scale.detach().cpu().to(torch.float16)
      if scale_fp16.ndim == 1:
        scale_fp16 = scale_fp16.unsqueeze(-1)
      out[:, expert_idx, 0, :] = scale_fp16
    return out

  def load_export_weight(
      self,
      weights_loader: prequant_layers.WeightsLoader,
      prefix: str,
      attr: str,
  ) -> torch.Tensor | None:
    """Streams OHWI bit-repacked INT4 expert weights and fp16 block scales."""
    del prefix
    if attr == "flattened_gate_weight":
      return self._load_packed_weight(
          weights_loader, "gate_proj", self.intermediate_dim, self.hidden_dim
      )
    if attr == "flattened_ff1_weight":
      return self._load_packed_weight(
          weights_loader, "up_proj", self.intermediate_dim, self.hidden_dim
      )
    if attr == "flattened_linear_weight":
      return self._load_packed_weight(
          weights_loader, "down_proj", self.hidden_dim, self.intermediate_dim
      )
    if attr == "flattened_gate_scale":
      return self._load_scale(
          weights_loader,
          "gate_proj",
          self.intermediate_dim,
          self._gate_blocks_per_row,
      )
    if attr == "flattened_ff1_scale":
      return self._load_scale(
          weights_loader,
          "up_proj",
          self.intermediate_dim,
          self._gate_blocks_per_row,
      )
    if attr == "flattened_linear_scale":
      return self._load_scale(
          weights_loader,
          "down_proj",
          self.hidden_dim,
          self._down_blocks_per_row,
      )
    return None


class CompressedTensorsBlockwiseLinear(prequant_layers.PreQuantBlockwiseLinear):
  """Pre-quantized INT4 blockwise linear streaming from `compressed-tensors`."""

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    in_dtype = x.dtype
    if in_dtype != torch.float32:
      return super().forward(x.to(torch.float32)).to(in_dtype)
    return super().forward(x)

  def load_export_weight(
      self,
      weights_loader: prequant_layers.WeightsLoader,
      prefix: str,
      attr: str,
  ) -> torch.Tensor | None:
    del prefix
    if attr == "weight":
      parts = [
          repack_compressed_tensors_int4_to_tflite(
              prequant_layers.read_owned_tensor(weights_loader, k)
          )
          for k in self._weight_keys
      ]
      combined = self._combine(parts)
      # pylint: disable=protected-access
      return prequant_layers._maybe_unpack_small_int4(
          combined, self.out_features * self.in_features
      )
      # pylint: enable=protected-access
    if attr == "weight_scale":
      parts = [
          prequant_layers.read_owned_tensor(weights_loader, k)
          .detach()
          .cpu()
          .to(torch.float16)
          for k in self._scale_keys
      ]
      combined = self._combine(parts)
      if self._scale_multiplier != 1.0:
        combined = (combined.to(torch.float32) * self._scale_multiplier).to(
            torch.float16
        )
      return combined
    if attr == "bias" and self._bias_keys:
      parts = [
          prequant_layers.read_owned_tensor(weights_loader, k).to(torch.float32)
          for k in self._bias_keys
      ]
      return self._combine(parts)
    return None


class OnTheFlyPerChannelInt8Linear(prequant_layers.PreQuantPerChannelLinear):
  """Quantizes an unquantized checkpoint `nn.Linear` to INT8 during V2 stream."""

  def __init__(
      self,
      out_features: int,
      in_features: int,
      weight_scale: torch.Tensor,
      *,
      param_weight_key: str,
      param_bias_key: str | None = None,
  ) -> None:
    super().__init__(
        out_features,
        in_features,
        weight_scale,
        weight_keys=(param_weight_key,),
        bias_keys=(param_bias_key,) if param_bias_key else (),
        num_bits=8,
    )
    self._param_weight_key = param_weight_key
    self._param_bias_key = param_bias_key

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    in_dtype = x.dtype
    if in_dtype != torch.float32:
      return super().forward(x.to(torch.float32)).to(in_dtype)
    return super().forward(x)

  def load_export_weight(
      self,
      weights_loader: prequant_layers.WeightsLoader,
      prefix: str,
      attr: str,
  ) -> torch.Tensor | None:
    del prefix
    if attr == "weight":
      w_f32 = prequant_layers.read_owned_tensor(
          weights_loader, self._param_weight_key
      ).to(torch.float32)
      return (
          torch.round(w_f32 / self._weight_scale.unsqueeze(-1))
          .clamp(-127.0, 127.0)
          .to(torch.int8)
          .contiguous()
      )
    if attr == "bias" and self._param_bias_key:
      return (
          prequant_layers.read_owned_tensor(
              weights_loader, self._param_bias_key
          )
          .to(torch.float32)
          .contiguous()
      )
    return None


class OnTheFlyBlockwiseEmbedding(prequant_layers.PreQuantBlockwiseEmbedding):
  """Quantizes an unquantized embedding table to INT4 blockwise during V2."""

  def __init__(
      self,
      num_embeddings: int,
      embedding_dim: int,
      block_size: int,
      *,
      float_weight_key: str,
  ) -> None:
    super().__init__(
        num_embeddings,
        embedding_dim,
        block_size,
        weight_keys=(float_weight_key,),
        scale_keys=(float_weight_key,),
        num_bits=4,
    )
    self._float_weight_key = float_weight_key
    self._cached_qweight: torch.Tensor | None = None
    self._cached_scales: torch.Tensor | None = None

  def _ensure_quantized(
      self, weights_loader: prequant_layers.WeightsLoader
  ) -> None:
    if self._cached_qweight is not None and self._cached_scales is not None:
      return
    raw = prequant_layers.read_owned_tensor(
        weights_loader, self._float_weight_key
    )
    packed, scales = quantize_symmetric_blockwise_int4(
        raw, block_size=self.block_size
    )
    # pylint: disable=protected-access
    self._cached_qweight = prequant_layers._maybe_unpack_small_int4(
        packed, self.num_embeddings * self.embedding_dim
    )
    # pylint: enable=protected-access
    self._cached_scales = scales

  def load_export_weight(
      self,
      weights_loader: prequant_layers.WeightsLoader,
      prefix: str,
      attr: str,
  ) -> torch.Tensor | None:
    del prefix
    if attr in ("qweight", "weight"):
      self._ensure_quantized(weights_loader)
      res = self._cached_qweight
      self._cached_qweight = None
      return res
    if attr == "weight_scale":
      self._ensure_quantized(weights_loader)
      res = self._cached_scales
      self._cached_scales = None
      return res
    return None

  def embed_tokens_on_cpu(
      self,
      ids: torch.Tensor,
      weights_loader: prequant_layers.WeightsLoader | None = None,
      prefix: str = "embed_tokens",
  ) -> torch.Tensor:
    del prefix
    if weights_loader is None:
      raise RuntimeError("embed_tokens_on_cpu requires a weights_loader.")
    raw = prequant_layers.read_owned_tensor(
        weights_loader, self._float_weight_key
    )
    return raw[ids.detach().cpu().long()].to(torch.float32).clone()


class CompressedTensorsPreQuantWeightsLoader:
  """Converter V2 weights loader + `prepare_export_modules` for `compressed-tensors`."""

  def __init__(
      self,
      base_weights_loader: Any,
      quant_config: Mapping[str, Any],
      *,
      model_config: Any = None,
      export_config: Any = None,
      quantize_non_expert_linears: bool = True,
      quantize_embeddings: bool = True,
      embedding_block_size: int = _DEFAULT_EMBEDDING_BLOCK_SIZE,
  ) -> None:
    """Initializes the loader for a `compressed-tensors` INT4 checkpoint."""
    self.base_weights_loader = base_weights_loader
    self._quant_config = dict(quant_config)
    self._model_config = model_config
    self._export_config = export_config
    spec = _extract_int4_group_spec(quant_config)
    self._group_size = spec[0] if spec is not None else _DEFAULT_INT4_GROUP_SIZE
    self._quantize_non_expert_linears = bool(quantize_non_expert_linears)
    self._quantize_embeddings = bool(quantize_embeddings)
    self._embedding_block_size = int(embedding_block_size)
    self._param_handlers: dict[str, tuple[nn.Module, str, str]] = {}

  def __call__(self, name: str) -> torch.Tensor:
    handler = self._param_handlers.get(name)
    if handler is not None:
      mod, prefix, attr = handler
      res = mod.load_export_weight(self.base_weights_loader, prefix, attr)
      if res is not None:
        return res
    return self.base_weights_loader(name)

  def __getattr__(self, name: str) -> Any:
    return getattr(self.base_weights_loader, name)

  def _register_module_buffers(self, mod_name: str, mod: nn.Module) -> None:
    """Registers parameter and buffer export handlers for replaced modules."""
    for sub_name, sub_mod in mod.named_modules():
      if not hasattr(sub_mod, "load_export_weight"):
        continue
      prefix = (
          f"{mod_name}.{sub_name}"
          if (mod_name and sub_name)
          else (mod_name or sub_name)
      )
      for buf_name, _ in sub_mod.named_buffers(recurse=False):
        full = f"{prefix}.{buf_name}" if prefix else buf_name
        self._param_handlers[full] = (sub_mod, prefix, buf_name)
      for param_name, _ in sub_mod.named_parameters(recurse=False):
        full = f"{prefix}.{param_name}" if prefix else param_name
        self._param_handlers[full] = (sub_mod, prefix, param_name)

  def _resolve_moe_config(
      self, mod: nn.Module
  ) -> tuple[int, int, int, int, str]:
    """Resolves MoE dimensions and activation name from module or config."""
    cfg = getattr(mod, "config", None) or self._model_config
    text_cfg = getattr(cfg, "text_config", None) or cfg
    num_experts = int(
        getattr(mod, "num_experts", None) or getattr(text_cfg, "num_experts", 0)
    )
    top_k = int(
        getattr(mod, "num_active_experts", None)
        or getattr(text_cfg, "num_experts_per_tok", 0)
    )
    hidden_dim = int(
        getattr(mod, "hidden_dim", None) or getattr(text_cfg, "hidden_size", 0)
    )
    intermediate_dim = int(
        getattr(mod, "intermediate_dim", None)
        or getattr(text_cfg, "moe_intermediate_size", 0)
    )
    activation = str(getattr(text_cfg, "hidden_act", "silu") or "silu")
    if (
        num_experts <= 0
        or top_k <= 0
        or hidden_dim <= 0
        or intermediate_dim <= 0
    ):
      raise ValueError(
          "Could not resolve MoE dimensions from module/config:"
          f" num_experts={num_experts}, top_k={top_k},"
          f" hidden_dim={hidden_dim}, intermediate_dim={intermediate_dim}"
      )
    return num_experts, top_k, hidden_dim, intermediate_dim, activation

  def _build_replacement(
      self,
      mod_name: str,
      mod: nn.Module,
      parent: nn.Module | None = None,
  ) -> nn.Module | None:
    """Returns a pre-quantized replacement module for `mod`, or `None`."""
    # 1. Routed MoE experts (`*.mlp.experts`).
    if not isinstance(mod, prequant_layers.PreQuantInt4MoEExperts) and (
        mod_name.endswith(".mlp.experts") or mod_name == "experts"
    ):
      experts_prefix = _find_experts_checkpoint_prefix(
          mod_name, self.base_weights_loader
      )
      if experts_prefix is None:
        return None
      num_experts, top_k, hidden_dim, intermediate_dim, activation = (
          self._resolve_moe_config(mod)
      )
      gate_blocks = _infer_blocks_per_row(
          self.base_weights_loader,
          f"{experts_prefix}.0.gate_proj.weight_scale",
          hidden_dim,
          self._group_size,
      )
      down_blocks = _infer_blocks_per_row(
          self.base_weights_loader,
          f"{experts_prefix}.0.down_proj.weight_scale",
          intermediate_dim,
          self._group_size,
      )
      return CompressedTensorsInt4MoEExperts(
          num_experts=num_experts,
          num_active_experts=top_k,
          hidden_dim=hidden_dim,
          intermediate_dim=intermediate_dim,
          experts_prefix=experts_prefix,
          gate_blocks_per_row=gate_blocks,
          down_blocks_per_row=down_blocks,
          activation=activation,
          per_expert_scale_binding=getattr(
              mod,
              moe._PER_EXPERT_SCALE_ATTR,  # pylint: disable=protected-access
              None,
          ),
          per_expert_scale=getattr(mod, "per_expert_scale", None),
      )

    # 2. Embedding tables (`embed_tokens` / external embedder module).
    if (
        self._quantize_embeddings
        and isinstance(mod, nn.Embedding)
        and not isinstance(mod, prequant_layers.PreQuantBlockwiseEmbedding)
    ):
      if mod.embedding_dim % self._embedding_block_size != 0:
        return None
      weight_key = _find_checkpoint_key_with_suffix(
          mod_name, "weight", self.base_weights_loader
      )
      if weight_key is None and mod_name in ("model", "embedder", "embedding"):
        weight_key = _find_checkpoint_key_with_suffix(
            "embed_tokens", "weight", self.base_weights_loader
        )
      if weight_key is None:
        return None
      return OnTheFlyBlockwiseEmbedding(
          mod.num_embeddings,
          mod.embedding_dim,
          self._embedding_block_size,
          float_weight_key=weight_key,
      )

    # 3. Linear layers.
    if isinstance(mod, nn.Linear) and not isinstance(
        mod,
        (
            prequant_layers.PreQuantBlockwiseLinear,
            prequant_layers.PreQuantPerChannelLinear,
        ),
    ):
      leaf = mod_name.rsplit(".", 1)[-1]
      # Leave `shared_expert_gate` (1 x hidden_dim) unquantized.
      if leaf == "shared_expert_gate":
        return None
      # Skip unfused GDN projections when `in_proj_zba` already fused them.
      if (
          leaf in ("in_proj_z", "in_proj_b", "in_proj_a")
          and parent is not None
          and getattr(parent, "in_proj_zba", None) is not None
      ):
        return None

      # 3a. Dense linear stored directly as `compressed-tensors` INT4.
      packed_key = _find_checkpoint_key_with_suffix(
          mod_name, "weight_packed", self.base_weights_loader
      )
      if packed_key is not None:
        stem = packed_key[: -len(".weight_packed")]
        scale_key = f"{stem}.weight_scale"
        blocks = _infer_blocks_per_row(
            self.base_weights_loader,
            scale_key,
            mod.in_features,
            self._group_size,
        )
        block_size = mod.in_features // blocks
        bias_key = f"{stem}.bias" if mod.bias is not None else None
        return CompressedTensorsBlockwiseLinear(
            mod.out_features,
            mod.in_features,
            block_size,
            weight_key=packed_key,
            scale_key=scale_key,
            bias_key=bias_key,
        )

      # 3b. Unquantized BF16/FP32 dense linear (including fused projections &
      # `lm_head`): quantize on-the-fly to symmetric per-channel INT8.
      if not self._quantize_non_expert_linears:
        return None
      param_weight_key = f"{mod_name}.weight"
      param_bias_key = f"{mod_name}.bias" if mod.bias is not None else None
      try:
        raw_weight = prequant_layers.read_owned_tensor(
            self.base_weights_loader, param_weight_key
        )
      except KeyError:
        return None
      if tuple(raw_weight.shape) != (mod.out_features, mod.in_features):
        return None
      w_f32 = raw_weight.detach().cpu().to(torch.float32)
      scales = (w_f32.abs().amax(dim=-1) / 127.0).clamp(min=_MIN_FP32_SCALE)
      del w_f32, raw_weight
      return OnTheFlyPerChannelInt8Linear(
          mod.out_features,
          mod.in_features,
          scales,
          param_weight_key=param_weight_key,
          param_bias_key=param_bias_key,
      )

    return None

  @contextlib.contextmanager
  def prepare_export_modules(
      self, *roots: nn.Module, weights_loader: Any = None
  ) -> Iterator[None]:
    """Replaces quantized submodules in `roots` for tracing & restores on exit."""
    del weights_loader
    saved: list[tuple[nn.Module, str, nn.Module]] = []
    saved_router_flags: list[tuple[nn.Module, bool]] = []
    old_handlers = dict(self._param_handlers)
    replaced_ids: set[int] = set()
    try:
      for root in roots:
        targets: list[tuple[nn.Module, str, str, nn.Module]] = []
        for full_name, child in root.named_modules():
          if not full_name:
            continue
          if id(child) in replaced_ids:
            self._register_module_buffers(full_name, child)
            continue
          parent_path, _, attr = full_name.rpartition(".")
          parent = root.get_submodule(parent_path) if parent_path else root
          rep = self._build_replacement(full_name, child, parent=parent)
          if rep is not None:
            targets.append((parent, attr, full_name, rep))
        for parent, attr, full_name, rep in targets:
          orig = getattr(parent, attr)
          saved.append((parent, attr, orig))
          setattr(parent, attr, rep)
          replaced_ids.add(id(rep))
          self._register_module_buffers(full_name, rep)
          # When MoE experts use `PreQuantInt4MoEExperts`, ask the sibling
          # router to emit int32 indices directly via `tfl.topk_v2`.
          if isinstance(rep, prequant_layers.PreQuantInt4MoEExperts):
            for router_attr in ("gate", "router"):
              router = getattr(parent, router_attr, None)
              if router is not None and hasattr(router, "use_int32_indices"):
                saved_router_flags.append(
                    (router, bool(getattr(router, "use_int32_indices")))
                )
                setattr(router, "use_int32_indices", True)
      yield
    finally:
      for router, orig_flag in reversed(saved_router_flags):
        setattr(router, "use_int32_indices", orig_flag)
      for parent, attr, orig in reversed(saved):
        setattr(parent, attr, orig)
      self._param_handlers = old_handlers


def prepare_compressed_tensors_for_export(
    model: nn.Module,
    quant_config: Mapping[str, Any],
    weights_loader: Any,
    *,
    export_config: Any = None,
) -> CompressedTensorsPreQuantWeightsLoader:
  """`register_export_quant_method` callback for `compressed-tensors` INT4."""
  return CompressedTensorsPreQuantWeightsLoader(
      weights_loader,
      quant_config,
      model_config=getattr(model, "config", None),
      export_config=export_config,
  )


def register() -> None:
  """Registers `compressed-tensors` INT4 with `export_hf`'s quant registry."""
  quantization_layer.register_export_quant_method(
      QUANT_METHOD,
      prepare_compressed_tensors_for_export,
      CHECKPOINT_PARAM_SUFFIXES,
      predicate=is_compressed_tensors_int4_config,
  )
