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
"""Generic pre-quantized layers for Converter V2 meta-device export.

Avoids materializing float weights or running post-conversion `litert_quantizer`
by emitting:
  - `quant.blockwise_dequantize` with tensor-operand `fp16` scales (and
    optional `zero_points`), fused by `FuseQDQPass` into `tfl.fully_connected`
    and `tfl.embedding_lookup` `BlockwiseQuantization` constants while streaming
    packed sub-byte codes and scales through `params.bin` with zero MLIR
    attribute blow-up.
  - `litert_torch::moe_int4` (`tfl.custom` `"moe"`, `weight_type="int4"`) with
    prepacked `i4` expert weights and `fp16` channelwise/blockwise scale tensors
    streamed straight through `params.bin`.
"""

from collections.abc import Callable, Sequence
import contextlib
import functools
import math
from typing import Any

from litert_torch._convert import converter_v2
from litert_torch._convert.fx_passes import lower_torchao_pass
from litert_torch.backend import lowerings
from litert_torch.backend.lowerings import utils as lowering_utils
from litert_torch.generative.layers import moe
from litert_converter.mlir import ir
import torch
import torch.nn.functional as F

WeightsLoader = Callable[[str], torch.Tensor]

# Converter V2 skips sub-byte retyping below `_MIN_PACKED_PARAM_ELEMENTS`; tiny
# INT4 tensors must be unpacked to int8 so shapes match the non-retyped buffer.
_MIN_PACKED_PARAM_ELEMENTS: int = getattr(
    converter_v2, "_MIN_PACKED_PARAM_ELEMENTS", 65
)


def read_owned_tensor(weights_loader: WeightsLoader, key: str) -> torch.Tensor:
  """Reads a tensor from `weights_loader` (respecting protected-key wrappers)."""
  base = getattr(weights_loader, "base_weights_loader", weights_loader)
  allow = getattr(base, "allow_protected_reads", None)
  with allow() if callable(allow) else contextlib.nullcontext():
    return base(key)


def pack_tflite_int4(codes: torch.Tensor) -> torch.Tensor:
  """Packs signed int8 codes `[-8, 7]` into TFLite LSB-first `uint8` pairs."""
  if codes.shape[-1] % 2 != 0:
    raise ValueError(
        f"INT4 packing requires even last dimension, got {tuple(codes.shape)}"
    )
  u = (codes.to(torch.int16) & 0xF).reshape(*codes.shape[:-1], -1, 2)
  return (u[..., 0] | (u[..., 1] << 4)).to(torch.uint8)


def unpack_tflite_int4(packed: torch.Tensor) -> torch.Tensor:
  """Unpacks TFLite LSB-first `uint8` pairs into signed `int8` codes `[-8, 7]`."""
  b = packed.to(torch.int16)
  lo = b & 0xF
  hi = (b >> 4) & 0xF
  lo = torch.where(lo >= 8, lo - 16, lo)
  hi = torch.where(hi >= 8, hi - 16, hi)
  return (
      torch.stack((lo, hi), dim=-1)
      .reshape(*packed.shape[:-1], -1)
      .to(torch.int8)
  )


def _maybe_unpack_small_int4(
    tensor: torch.Tensor, num_elements: int
) -> torch.Tensor:
  """Unpacks prepacked `uint8` INT4 weights when too small for sub-byte retype."""
  if num_elements < _MIN_PACKED_PARAM_ELEMENTS and tensor.dtype == torch.uint8:
    return unpack_tflite_int4(tensor)
  return tensor


@torch.library.custom_op("litert_torch::blockwise_dequantize", mutates_args=())
def blockwise_dequantize(
    weight: torch.Tensor,
    scales: torch.Tensor,
    block_shape: list[int],
    num_bits: int = 4,
    zero_points: torch.Tensor | None = None,
) -> torch.Tensor:
  """Blockwise dequantization of pre-quantized integer weights."""
  del num_bits
  w_f32 = weight.to(torch.float32)
  s_f32 = scales.to(torch.float32)
  for dim, b in enumerate(block_shape):
    if b > 1:
      s_f32 = s_f32.repeat_interleave(b, dim=dim)
  if zero_points is not None:
    zp_f32 = zero_points.to(torch.float32)
    for dim, b in enumerate(block_shape):
      if b > 1 and zp_f32.shape[dim] != w_f32.shape[dim]:
        if zp_f32.shape[dim] > 1:
          zp_f32 = zp_f32.repeat_interleave(b, dim=dim)
    w_f32 = w_f32 - zp_f32
  return w_f32 * s_f32


@blockwise_dequantize.register_fake
def _(
    weight: torch.Tensor,
    scales: torch.Tensor,
    block_shape: list[int],
    num_bits: int = 4,
    zero_points: torch.Tensor | None = None,
) -> torch.Tensor:
  del scales, block_shape, num_bits, zero_points
  return torch.empty(weight.shape, dtype=torch.float32, device=weight.device)


@lowerings.lower(torch.ops.litert_torch.blockwise_dequantize)
def _blockwise_dequantize_lower(
    lctx,
    weight: ir.Value,
    scales: ir.Value,
    block_shape: list[int],
    num_bits: int = 4,
    zero_points: ir.Value | None = None,
) -> ir.Value:
  """Lowers to `stablehlo.custom_call @quant.blockwise_dequantize`."""
  operands = (
      [weight, scales]
      if zero_points is None
      else [
          weight,
          scales,
          zero_points,
      ]
  )
  attrs: dict[str, ir.Attribute] = {
      "call_target_name": ir.StringAttr.get("quant.blockwise_dequantize"),
      "block_shape": ir.ArrayAttr.get([
          ir.IntegerAttr.get(ir.IntegerType.get_signless(64), int(b))
          for b in block_shape
      ]),
      "symmetric": ir.BoolAttr.get(zero_points is None),
      # `dtype` is a retype hint for Converter V2; MLIR's lowering reads the
      # bitwidth from the retyped operand element type.
      "dtype": ir.StringAttr.get(f"i{num_bits}"),
  }
  op = ir.Operation.create(
      "stablehlo.custom_call",
      results=lowering_utils.node_meta_to_ir_types(lctx.node),
      operands=operands,
      attributes=attrs,
  )
  return op.results[0]


def _make_drq_fake_quant() -> Callable[[torch.Tensor], torch.Tensor]:
  """Returns the empty-scale DRQ fake_quant that marks a hybrid FC input."""
  attrs = lower_torchao_pass._get_quant_composite_attributes(  # pylint: disable=protected-access
      scale=None,
      zero_point=None,
      dtype="i8",
      quant_dimension=None,
      narrow_range=False,
  )
  return lower_torchao_pass._create_fake_quant_function(attrs)  # pylint: disable=protected-access


@functools.lru_cache(maxsize=16)
def _shared_hadamard_meta_buffer(size: int) -> torch.Tensor:
  """Returns one shared meta buffer per Hadamard size for params.bin dedup."""
  return torch.empty((size, size), dtype=torch.int8, device="meta")


class PreQuantBlockwiseEmbedding(torch.nn.Module):
  """Pre-quantized INT4 blockwise embedding streamed from safetensors."""

  def __init__(
      self,
      num_embeddings: int,
      embedding_dim: int,
      block_size: int,
      *,
      weight_keys: Sequence[str],
      scale_keys: Sequence[str],
      num_bits: int = 4,
      scale_dtype: torch.dtype = torch.float16,
  ) -> None:
    super().__init__()
    if embedding_dim % block_size != 0:
      raise ValueError(
          f"embedding_dim ({embedding_dim}) must be divisible by block_size"
          f" ({block_size})"
      )
    self.num_embeddings = int(num_embeddings)
    self.embedding_dim = int(embedding_dim)
    self.block_size = int(block_size)
    self.num_bits = int(num_bits)
    self._weight_keys = tuple(weight_keys)
    self._scale_keys = tuple(scale_keys)
    self.register_buffer(
        "qweight",
        torch.empty(
            (self.num_embeddings, self.embedding_dim),
            dtype=torch.int8,
            device="meta",
        ),
        persistent=False,
    )
    self.register_buffer(
        "weight_scale",
        torch.empty(
            (self.num_embeddings, self.embedding_dim // self.block_size),
            dtype=scale_dtype,
            device="meta",
        ),
        persistent=False,
    )

  @property
  def weight(self) -> torch.Tensor:
    """Float32 meta sentinel so `.weight.dtype` / `.weight.device` match fp32."""
    return torch.empty(
        (self.num_embeddings, self.embedding_dim),
        dtype=torch.float32,
        device=self.qweight.device,
    )

  def load_export_weight(
      self, weights_loader: WeightsLoader, prefix: str, attr: str
  ) -> torch.Tensor | None:
    """Streams prepacked `uint8` INT4 codes or `fp16` scales (supports sharding)."""
    del prefix
    if attr in ("qweight", "weight"):
      if len(self._weight_keys) == 1:
        w = read_owned_tensor(weights_loader, self._weight_keys[0])
      else:
        w = torch.cat(
            [read_owned_tensor(weights_loader, k) for k in self._weight_keys],
            dim=0,
        )
      return _maybe_unpack_small_int4(
          w, self.num_embeddings * self.embedding_dim
      )
    if attr == "weight_scale":
      if len(self._scale_keys) == 1:
        return read_owned_tensor(weights_loader, self._scale_keys[0])
      parts = [read_owned_tensor(weights_loader, k) for k in self._scale_keys]
      return torch.cat(parts, dim=0)
    return None

  def embed_tokens_on_cpu(
      self,
      ids: torch.Tensor,
      weights_loader: WeightsLoader | None = None,
      prefix: str = "embed_tokens",
  ) -> torch.Tensor:
    """Evaluates looked-up rows on CPU (for VL special-token embeddings)."""
    del prefix
    if weights_loader is None or len(self._weight_keys) != 1:
      raise RuntimeError(
          "embed_tokens_on_cpu requires single-shard weights_loader."
      )
    ids_cpu = ids.detach().cpu().long()
    packed_rows = read_owned_tensor(weights_loader, self._weight_keys[0])[
        ids_cpu
    ].cpu()
    scale_rows = (
        read_owned_tensor(weights_loader, self._scale_keys[0])[ids_cpu]
        .cpu()
        .float()
    )
    codes = unpack_tflite_int4(packed_rows).float()
    return codes * scale_rows.repeat_interleave(self.block_size, dim=-1)

  def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
    table = blockwise_dequantize(
        self.qweight,
        self.weight_scale,
        [1, self.block_size],
        self.num_bits,
    )
    return F.embedding(input_ids, table)


class PreQuantBlockwiseLinear(torch.nn.Module):
  """Pre-quantized INT4 blockwise DRQ linear layer streamed from safetensors."""

  def __init__(
      self,
      out_features: int,
      in_features: int,
      block_size: int,
      *,
      weight_key: str | None = None,
      scale_key: str | None = None,
      weight_keys: Sequence[str] = (),
      scale_keys: Sequence[str] = (),
      bias_key: str | None = None,
      bias_keys: Sequence[str] = (),
      num_bits: int = 4,
      scale_dtype: torch.dtype = torch.float16,
      row_combiner: Callable[[list[torch.Tensor]], torch.Tensor] | None = None,
      scale_multiplier: float = 1.0,
  ) -> None:
    super().__init__()
    if in_features % block_size != 0:
      raise ValueError(
          f"in_features ({in_features}) must be divisible by block_size"
          f" ({block_size})"
      )
    self.out_features = int(out_features)
    self.in_features = int(in_features)
    self.block_size = int(block_size)
    self.num_bits = int(num_bits)
    self._row_combiner = row_combiner
    self._scale_multiplier = float(scale_multiplier)
    self._weight_keys = (
        tuple(weight_keys)
        if weight_keys
        else ((weight_key,) if weight_key else ())
    )
    self._scale_keys = (
        tuple(scale_keys) if scale_keys else ((scale_key,) if scale_key else ())
    )
    self._bias_keys = (
        tuple(bias_keys) if bias_keys else ((bias_key,) if bias_key else ())
    )
    self._drq_fn = _make_drq_fake_quant()
    self.register_buffer(
        "weight",
        torch.empty(
            (self.out_features, self.in_features),
            dtype=torch.int8,
            device="meta",
        ),
        persistent=False,
    )
    self.register_buffer(
        "weight_scale",
        torch.empty(
            (self.out_features, self.in_features // self.block_size),
            dtype=scale_dtype,
            device="meta",
        ),
        persistent=False,
    )
    if self._bias_keys:
      self.register_buffer(
          "bias",
          torch.empty((self.out_features,), dtype=torch.float32, device="meta"),
          persistent=False,
      )
    else:
      self.bias = None

  def _combine(self, parts: list[torch.Tensor]) -> torch.Tensor:
    if self._row_combiner is not None:
      return self._row_combiner(parts)
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)

  def load_export_weight(
      self, weights_loader: WeightsLoader, prefix: str, attr: str
  ) -> torch.Tensor | None:
    del prefix
    if attr == "weight":
      parts = [read_owned_tensor(weights_loader, k) for k in self._weight_keys]
      combined = self._combine(parts)
      return _maybe_unpack_small_int4(
          combined, self.out_features * self.in_features
      )
    if attr == "weight_scale":
      parts = [read_owned_tensor(weights_loader, k) for k in self._scale_keys]
      combined = self._combine(parts)
      if self._scale_multiplier != 1.0:
        combined = (combined.to(torch.float32) * self._scale_multiplier).to(
            combined.dtype
        )
      return combined
    if attr == "bias" and self._bias_keys:
      parts = [
          read_owned_tensor(weights_loader, k).to(torch.float32)
          for k in self._bias_keys
      ]
      return self._combine(parts)
    return None

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    w = blockwise_dequantize(
        self.weight,
        self.weight_scale,
        [1, self.block_size],
        self.num_bits,
    )
    return F.linear(self._drq_fn(x), w, self.bias)


@functools.lru_cache(maxsize=16)
def make_sylvester_hadamard_int8(size: int) -> tuple[torch.Tensor, float]:
  """Returns deterministic Sylvester Hadamard matrix quantized losslessly to int8.

  Matches `litert_quantizer`'s `DECOMPOSED_HADAMARD_ROTATION`
  (`randomize=False`,
  `q_init_mode="none"`) followed by `dynamic_wi8_afp32`: entries are `±127`
  with uniform per-channel scale `1 / (127 * sqrt(size))`.
  """
  if size < 2 or (size & (size - 1)) != 0:
    raise ValueError(f"Hadamard size must be a power of 2 >= 2, got {size}")
  h = torch.tensor([[1, 1], [1, -1]], dtype=torch.int8)
  cur = 2
  while cur < size:
    h = torch.kron(h, torch.tensor([[1, 1], [1, -1]], dtype=torch.int8))
    cur *= 2
  codes = (h * 127).contiguous()
  scale = 1.0 / (127.0 * math.sqrt(float(size)))
  return codes, scale


class PreQuantPerChannelLinear(torch.nn.Module):
  """Pre-quantized INT8/INT4 per-channel DRQ linear with optional Hadamard-d."""

  def __init__(
      self,
      out_features: int,
      in_features: int,
      weight_scale: torch.Tensor,
      *,
      weight_keys: Sequence[str],
      bias_keys: Sequence[str] = (),
      num_bits: int = 8,
      hadamard_size: int | None = None,
      row_combiner: Callable[[list[torch.Tensor]], torch.Tensor] | None = None,
  ) -> None:
    super().__init__()
    if num_bits not in (4, 8):
      raise ValueError(f"Unsupported num_bits={num_bits}; expected 4 or 8.")
    if hadamard_size is not None and in_features % hadamard_size != 0:
      raise ValueError(
          f"in_features ({in_features}) must be divisible by hadamard_size"
          f" ({hadamard_size})"
      )
    self.out_features = int(out_features)
    self.in_features = int(in_features)
    self.num_bits = int(num_bits)
    self.hadamard_size = (
        int(hadamard_size) if hadamard_size is not None else None
    )
    self._weight_keys = tuple(weight_keys)
    self._bias_keys = tuple(bias_keys)
    self._row_combiner = row_combiner
    self._drq_fn = _make_drq_fake_quant()
    scale = weight_scale.detach().cpu().float().reshape(-1)
    self._weight_scale = scale
    attrs = {
        "scale": [float(s) for s in scale.tolist()],
        "zero_point": [0],
        "dtype": f"i{self.num_bits}",
        "quantization_dimension": 0,
        "narrow_range": False,
    }
    self._dequant_fn = lower_torchao_pass._create_dequantize_function(attrs)  # pylint: disable=protected-access
    self.register_buffer(
        "weight",
        torch.empty(
            (self.out_features, self.in_features),
            dtype=torch.int8,
            device="meta",
        ),
        persistent=False,
    )
    if self.hadamard_size is not None:
      _, h_scale = make_sylvester_hadamard_int8(self.hadamard_size)
      self._h_drq_fn = _make_drq_fake_quant()
      h_attrs = {
          "scale": [h_scale] * self.hadamard_size,
          "zero_point": [0],
          "dtype": "i8",
          "quantization_dimension": 0,
          "narrow_range": False,
      }
      self._h_dequant_fn = lower_torchao_pass._create_dequantize_function(  # pylint: disable=protected-access
          h_attrs
      )
      self.register_buffer(
          "hadamard_weight",
          _shared_hadamard_meta_buffer(self.hadamard_size),
          persistent=False,
      )
    else:
      self._h_drq_fn = None
      self._h_dequant_fn = None
      self.hadamard_weight = None
    if self._bias_keys:
      self.register_buffer(
          "bias",
          torch.empty((self.out_features,), dtype=torch.float32, device="meta"),
          persistent=False,
      )
    else:
      self.bias = None

  def _combine(self, parts: list[torch.Tensor]) -> torch.Tensor:
    if self._row_combiner is not None:
      return self._row_combiner(parts)
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)

  def load_export_weight(
      self, weights_loader: WeightsLoader, prefix: str, attr: str
  ) -> torch.Tensor | None:
    del prefix
    if attr == "hadamard_weight" and self.hadamard_size is not None:
      codes, _ = make_sylvester_hadamard_int8(self.hadamard_size)
      return codes.clone()
    if attr == "weight":
      if self.num_bits == 4:
        parts = [
            read_owned_tensor(weights_loader, k) for k in self._weight_keys
        ]
        combined = self._combine(parts)
        return _maybe_unpack_small_int4(
            combined, self.out_features * self.in_features
        )
      parts = [
          read_owned_tensor(weights_loader, k).to(torch.int8)
          for k in self._weight_keys
      ]
      return self._combine(parts)
    if attr == "bias" and self._bias_keys:
      parts = [
          read_owned_tensor(weights_loader, k).to(torch.float32)
          for k in self._bias_keys
      ]
      return self._combine(parts)
    return None

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    if (
        self.hadamard_size is not None
        and self._h_drq_fn is not None
        and self._h_dequant_fn is not None
    ):
      orig_shape = x.shape
      x_rot = F.linear(
          self._h_drq_fn(x.reshape(-1, self.hadamard_size)),
          self._h_dequant_fn(self.hadamard_weight),
      ).reshape(orig_shape)
    else:
      x_rot = x
    return F.linear(
        self._drq_fn(x_rot), self._dequant_fn(self.weight), self.bias
    )


class PreQuantTopKRouter(torch.nn.Module):
  """Pre-quantized INT8 per-channel MoE top-k router."""

  def __init__(
      self,
      *,
      num_experts: int,
      hidden_dim: int,
      top_k: int,
      norm_topk_prob: bool,
      weight_scale: torch.Tensor,
      weight_key: str,
  ) -> None:
    super().__init__()
    self.num_experts = int(num_experts)
    self.hidden_dim = int(hidden_dim)
    self.top_k = int(top_k)
    self.norm_topk_prob = bool(norm_topk_prob)
    self.proj = PreQuantPerChannelLinear(
        self.num_experts,
        self.hidden_dim,
        weight_scale,
        weight_keys=(weight_key,),
    )

  def forward(
      self, hidden_states: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    router_logits = self.proj(hidden_states)
    router_probs = F.softmax(router_logits, dtype=torch.float32, dim=-1)
    router_top_value, router_indices = torch.topk(
        router_probs, self.top_k, dim=-1
    )
    if self.norm_topk_prob:
      router_top_value = router_top_value / router_top_value.sum(
          dim=-1, keepdim=True
      )
    router_scores = router_top_value.to(router_logits.dtype)
    return router_logits, router_scores, router_indices.to(torch.int32)


class PreQuantInt4MoEExperts(torch.nn.Module):
  """Pre-quantized INT4 MoE experts lowered directly to `litert_torch::moe_int4`."""

  def __init__(
      self,
      *,
      num_experts: int,
      num_active_experts: int,
      hidden_dim: int,
      intermediate_dim: int,
      gate_weight_key: str,
      gate_scale_key: str,
      up_weight_key: str,
      up_scale_key: str,
      down_weight_key: str,
      down_scale_key: str,
      gate_blocks_per_row: int = 1,
      down_blocks_per_row: int = 1,
      activation: str = "silu",
      gate_softcap: float = 0.0,
      up_softcap: float = 0.0,
      scale_dtype: torch.dtype = torch.float16,
      per_expert_scale_binding: Any = None,
      per_expert_scale: torch.Tensor | None = None,
  ) -> None:
    super().__init__()
    self.num_experts = int(num_experts)
    self.num_active_experts = int(num_active_experts)
    self.hidden_dim = int(hidden_dim)
    self.intermediate_dim = int(intermediate_dim)
    self.activation = activation
    self.gate_softcap = float(gate_softcap)
    self.up_softcap = float(up_softcap)
    self._keys = {
        "flattened_gate_weight": gate_weight_key,
        "flattened_gate_scale": gate_scale_key,
        "flattened_ff1_weight": up_weight_key,
        "flattened_ff1_scale": up_scale_key,
        "flattened_linear_weight": down_weight_key,
        "flattened_linear_scale": down_scale_key,
    }
    if per_expert_scale_binding is not None:
      setattr(self, moe._PER_EXPERT_SCALE_ATTR, per_expert_scale_binding)  # pylint: disable=protected-access
    if per_expert_scale is not None:
      self.per_expert_scale = per_expert_scale

    self.register_buffer(
        "flattened_gate_weight",
        torch.empty(
            (self.intermediate_dim, self.num_experts, 1, self.hidden_dim),
            dtype=torch.int8,
            device="meta",
        ),
        persistent=False,
    )
    self.register_buffer(
        "flattened_ff1_weight",
        torch.empty(
            (self.intermediate_dim, self.num_experts, 1, self.hidden_dim),
            dtype=torch.int8,
            device="meta",
        ),
        persistent=False,
    )
    self.register_buffer(
        "flattened_linear_weight",
        torch.empty(
            (self.hidden_dim, self.num_experts, 1, self.intermediate_dim),
            dtype=torch.int8,
            device="meta",
        ),
        persistent=False,
    )
    self.register_buffer(
        "flattened_gate_scale",
        torch.empty(
            (
                self.intermediate_dim,
                self.num_experts,
                1,
                int(gate_blocks_per_row),
            ),
            dtype=scale_dtype,
            device="meta",
        ),
        persistent=False,
    )
    self.register_buffer(
        "flattened_ff1_scale",
        torch.empty(
            (
                self.intermediate_dim,
                self.num_experts,
                1,
                int(gate_blocks_per_row),
            ),
            dtype=scale_dtype,
            device="meta",
        ),
        persistent=False,
    )
    self.register_buffer(
        "flattened_linear_scale",
        torch.empty(
            (self.hidden_dim, self.num_experts, 1, int(down_blocks_per_row)),
            dtype=scale_dtype,
            device="meta",
        ),
        persistent=False,
    )

  def load_export_weight(
      self, weights_loader: WeightsLoader, prefix: str, attr: str
  ) -> torch.Tensor | None:
    del prefix
    key = self._keys.get(attr)
    if key is None:
      return None
    tensor = read_owned_tensor(weights_loader, key)
    if attr in (
        "flattened_gate_weight",
        "flattened_ff1_weight",
        "flattened_linear_weight",
    ):
      num_elems = self.intermediate_dim * self.num_experts * self.hidden_dim
      return _maybe_unpack_small_int4(tensor, num_elems)
    return tensor

  def forward(
      self,
      hidden_states: torch.Tensor,
      top_k_index: torch.Tensor,
      top_k_weights: torch.Tensor,
  ) -> torch.Tensor:
    per_expert_scale = moe._per_expert_scale_input(self)  # pylint: disable=protected-access
    output = moe.moe_experts(
        hidden_states.reshape(1, -1, self.hidden_dim),
        top_k_weights.reshape(1, -1, self.num_active_experts),
        top_k_index.to(torch.int32).reshape(1, -1, self.num_active_experts),
        self.flattened_gate_weight,
        self.flattened_ff1_weight,
        self.flattened_linear_weight,
        per_expert_scale,
        num_experts=self.num_experts,
        num_active_experts=self.num_active_experts,
        model_dim=self.hidden_dim,
        hidden_dim=self.intermediate_dim,
        weight_type="int4",
        ff_gate_scale=self.flattened_gate_scale,
        ff1_scale=self.flattened_ff1_scale,
        linear_scale=self.flattened_linear_scale,
        activation=self.activation,
        gate_softcap=self.gate_softcap,
        up_softcap=self.up_softcap,
    )
    return output.reshape(hidden_states.shape)
