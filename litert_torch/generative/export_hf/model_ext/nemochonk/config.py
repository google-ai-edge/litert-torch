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
"""Configuration and fused-block schedule for NemoChonk checkpoints.

A NemoChonk checkpoint describes its architecture in `params.json`. The
`hybrid_layer_pattern` string has one character per checkpoint layer:

* `M`: GDP3 linear-attention mixer.
* `*`: DSA sparse multi-query attention mixer.
* `-`: dense feed-forward sublayer.
* `E`: shortcut latent mixture-of-experts sublayer.

The export groups the layers into fused blocks (`M-`, `M`, `ME`, `*E`), each
holding one mixer and at most one feed-forward sublayer. `NemoChonkConfig`
keeps every `params.json` field under its original name and derives the block
schedule and the per-module dimensions from them.
"""

from collections.abc import Mapping, Sequence
import dataclasses
import math
import re
from typing import Any

import transformers

MODEL_TYPE = "nemochonk"

# Routed expert storage layouts of the export-time model.
EXPERT_STORAGE_FP32 = "fp32"
EXPERT_STORAGE_LUT_RECORDS = "lut_records"
EXPERT_STORAGE_INT4 = "int4"
EXPERT_STORAGES = (
    EXPERT_STORAGE_FP32,
    EXPERT_STORAGE_LUT_RECORDS,
    EXPERT_STORAGE_INT4,
)

_BLOCK_RE = re.compile(r"[M*][-E]?")
_QUANT_BLOCK = 32

# `params.json` switches that select architecture variants this export does
# not implement. They must be unset (null / false / zero).
_UNSUPPORTED_SWITCHES = (
    "ragged_attention",
    "softmax_tanh_gating",
    "llama_4_scaling",
    "q_lora_rank",
    "qk_rope_head_dim",
    "qk_nope_head_dim",
    "kv_lora_rank",
    "v_head_dim",
    "ssmax_scaling",
    "lerope",
    "yarn",
    "kv_sharing",
)


@dataclasses.dataclass(frozen=True)
class BlockSpec:
  """One fused block of the export-time model.

  Attributes:
    index: Position in the exported block list. It is the module index and the
      cache layer index.
    block_index: Fused-block id in the full (untruncated) schedule.
    code: Block code: `M-`, `M`, `ME`, `*E` (or `*`, `*-`).
    mixer_layer: Checkpoint layer index holding the mixer tensors.
    ffn_layer: Checkpoint layer index holding the feed-forward or MoE tensors,
      or `None` for a mixer-only block.
  """

  index: int
  block_index: int
  code: str
  mixer_layer: int
  ffn_layer: int | None

  @property
  def is_gdp(self) -> bool:
    """Whether the mixer of the block is GDP3 linear attention."""
    return self.code[0] == "M"

  @property
  def is_dsa(self) -> bool:
    """Whether the mixer of the block is DSA sparse attention."""
    return self.code[0] == "*"

  @property
  def has_dense_ffn(self) -> bool:
    """Whether the block has a dense feed-forward sublayer."""
    return "-" in self.code

  @property
  def has_moe(self) -> bool:
    """Whether the block has a mixture-of-experts sublayer."""
    return "E" in self.code


def parse_block_schedule(pattern: str) -> list[BlockSpec]:
  """Maps `hybrid_layer_pattern` to the full list of fused blocks.

  Checkpoint layer numbering: a block with a dense feed-forward sublayer keeps
  the mixer at layer `i` and the feed-forward tensors at layer `i + 1`. A block
  with a MoE sublayer keeps both the mixer and the MoE tensors at layer `i`;
  layer `i + 1` holds no tensors. A mixer-only block uses one layer.

  Args:
    pattern: The `hybrid_layer_pattern` string.

  Returns:
    The fused blocks in order.

  Raises:
    ValueError: If the pattern is empty or is not a sequence of `[M*][-E]?`.
  """
  if not isinstance(pattern, str) or not pattern:
    raise ValueError("hybrid_layer_pattern must be a non-empty string.")
  codes = _BLOCK_RE.findall(pattern)
  if "".join(codes) != pattern:
    raise ValueError(f"Invalid hybrid_layer_pattern: {pattern!r}")
  schedule = []
  layer = 0
  for block_index, code in enumerate(codes):
    if "-" in code:
      ffn_layer, used = layer + 1, 2
    elif "E" in code:
      ffn_layer, used = layer, 2
    else:
      ffn_layer, used = None, 1
    schedule.append(
        BlockSpec(
            index=block_index,
            block_index=block_index,
            code=code,
            mixer_layer=layer,
            ffn_layer=ffn_layer,
        )
    )
    layer += used
  return schedule


def select_blocks(
    schedule: Sequence[BlockSpec],
    *,
    max_blocks: int | None = None,
    block_indices: Sequence[int] | None = None,
) -> list[BlockSpec]:
  """Returns the kept blocks of a truncated export.

  Kept blocks keep their checkpoint layer indices and their `block_index`;
  `index` becomes the position in the returned list.

  Args:
    schedule: The full schedule from `parse_block_schedule`.
    max_blocks: Keep the first `max_blocks` blocks.
    block_indices: Keep these fused-block ids. Must be strictly increasing.

  Returns:
    The kept blocks.

  Raises:
    ValueError: If both selectors are given or a selector is out of range.
  """
  if max_blocks is not None and block_indices is not None:
    raise ValueError("max_blocks and block_indices are mutually exclusive.")
  if max_blocks is not None:
    if not 1 <= int(max_blocks) <= len(schedule):
      raise ValueError(
          f"max_blocks must be in [1, {len(schedule)}], got {max_blocks}."
      )
    kept = list(range(int(max_blocks)))
  elif block_indices is not None:
    kept = [int(i) for i in block_indices]
    if not kept:
      raise ValueError("block_indices must not be empty.")
    if any(b <= a for a, b in zip(kept, kept[1:])):
      raise ValueError(
          f"block_indices must be strictly increasing, got {kept}."
      )
    if kept[0] < 0 or kept[-1] >= len(schedule):
      raise ValueError(
          f"block_indices must be in [0, {len(schedule) - 1}], got {kept}."
      )
  else:
    kept = list(range(len(schedule)))
  return [
      dataclasses.replace(schedule[block_index], index=index)
      for index, block_index in enumerate(kept)
  ]


def parse_block_indices(value: Any) -> list[int] | None:
  """Parses a `block_indices` option (`None`, `'1,3'`, or a sequence)."""
  if value is None or (isinstance(value, str) and not value):
    return None
  if isinstance(value, str):
    return [int(v) for v in value.split(",") if v.strip()]
  if isinstance(value, int):
    return [int(value)]
  return [int(v) for v in value]


def _section(value: Any, name: str) -> dict[str, Any]:
  if value is None:
    return {}
  if not isinstance(value, Mapping):
    raise ValueError(f"params field '{name}' must be an object.")
  return dict(value)


def _positive(value: Any, name: str) -> int:
  if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
    raise ValueError(f"'{name}' must be a positive integer, got {value!r}.")
  return value


class NemoChonkConfig(transformers.PretrainedConfig):
  """Configuration of a NemoChonk checkpoint, keyed like `params.json`."""

  model_type = MODEL_TYPE
  attribute_map = {
      "hidden_size": "dim",
      "num_attention_heads": "n_heads",
      "num_key_value_heads": "n_kv_heads",
  }

  def __init__(
      self,
      dim: int = 0,
      n_layers: int = 0,
      head_dim: int = 0,
      hidden_dim: int = 0,
      n_heads: int = 0,
      n_kv_heads: int = 0,
      rope_theta: float | None = None,
      norm_eps: float = 1e-5,
      vocab_size: int = 0,
      tied_embeddings: bool = False,
      max_position_embeddings: int = 0,
      ragged_attention: Any = None,
      nope: str = "nope",
      softmax_tanh_gating: Any = None,
      llama_4_scaling: Any = None,
      q_lora_rank: Any = None,
      qk_rope_head_dim: Any = None,
      qk_nope_head_dim: Any = None,
      kv_lora_rank: Any = None,
      v_head_dim: Any = None,
      ssmax_scaling: Any = False,
      lerope: Any = False,
      dsa: Mapping[str, Any] | None = None,
      yarn: Any = None,
      kv_sharing: Any = None,
      moe: Mapping[str, Any] | None = None,
      vision_encoder: Mapping[str, Any] | None = None,
      mtp: Mapping[str, Any] | None = None,
      hybrid_layer_pattern: str = "",
      layer_naming_convention: str = "megatron",
      ffn_type: str = "squared_relu",
      squared_relu_tanh_clamp_scale: float = 0.0,
      unemb_logits_in_fp32: bool = True,
      gdp: Mapping[str, Any] | None = None,
      residual: Mapping[str, Any] | None = None,
      mistral_quantization: Mapping[str, Any] | None = None,
      converted: Mapping[str, Any] | None = None,
      block_indices: Sequence[int] | None = None,
      expert_storage: str = EXPERT_STORAGE_FP32,
      shared_expert_hidden_dim: int | None = None,
      bos_token_id: int | None = None,
      eos_token_id: int | None = None,
      pad_token_id: int | None = None,
      **kwargs: Any,
  ):
    # The upstream key `quantization` describes how the checkpoint was
    # produced. It is kept under another name so that it is never mistaken for
    # a pre-quantized-checkpoint descriptor by generic export code.
    upstream_quantization = kwargs.pop("quantization", None)
    if mistral_quantization is None:
      mistral_quantization = upstream_quantization
    self.dim = dim
    self.n_layers = n_layers
    self.head_dim = head_dim
    self.hidden_dim = hidden_dim
    self.n_heads = n_heads
    self.n_kv_heads = n_kv_heads
    self.rope_theta = rope_theta
    self.norm_eps = norm_eps
    self.vocab_size = vocab_size
    self.tied_embeddings = tied_embeddings
    self.max_position_embeddings = max_position_embeddings
    self.ragged_attention = ragged_attention
    self.nope = nope
    self.softmax_tanh_gating = softmax_tanh_gating
    self.llama_4_scaling = llama_4_scaling
    self.q_lora_rank = q_lora_rank
    self.qk_rope_head_dim = qk_rope_head_dim
    self.qk_nope_head_dim = qk_nope_head_dim
    self.kv_lora_rank = kv_lora_rank
    self.v_head_dim = v_head_dim
    self.ssmax_scaling = ssmax_scaling
    self.lerope = lerope
    self.dsa = _section(dsa, "dsa")
    self.yarn = yarn
    self.kv_sharing = kv_sharing
    self.moe = _section(moe, "moe")
    self.vision_encoder = (
        dict(vision_encoder) if vision_encoder is not None else None
    )
    self.mtp = dict(mtp) if mtp is not None else None
    self.hybrid_layer_pattern = hybrid_layer_pattern
    self.layer_naming_convention = layer_naming_convention
    self.ffn_type = ffn_type
    self.squared_relu_tanh_clamp_scale = squared_relu_tanh_clamp_scale
    self.unemb_logits_in_fp32 = unemb_logits_in_fp32
    self.gdp = _section(gdp, "gdp")
    self.residual = _section(residual, "residual")
    self.mistral_quantization = (
        dict(mistral_quantization) if mistral_quantization is not None else None
    )
    self.converted = dict(converted) if converted is not None else None
    self.block_indices = (
        [int(i) for i in block_indices] if block_indices is not None else None
    )
    self.expert_storage = expert_storage
    self.shared_expert_hidden_dim = shared_expert_hidden_dim
    self.bos_token_id = bos_token_id
    self.eos_token_id = eos_token_id
    self.pad_token_id = pad_token_id
    self.tie_word_embeddings = False
    super().__init__(**kwargs)

  @classmethod
  def from_params(
      cls, params: Mapping[str, Any], **overrides: Any
  ) -> "NemoChonkConfig":
    """Builds and validates a config from a parsed `params.json`.

    Args:
      params: The parsed `params.json` (or the staged `config.json`).
      **overrides: Fields that replace or extend `params`, e.g. `block_indices`,
        `expert_storage`, `shared_expert_hidden_dim`.

    Returns:
      The validated config.
    """
    fields = dict(params)
    fields.pop("model_type", None)
    fields.pop("transformers_version", None)
    if "quantization" in fields:
      fields["mistral_quantization"] = fields.pop("quantization")
    fields.update(overrides)
    config = cls(**fields)
    config.validate()
    return config

  # ---------------------------------------------------------------------------
  # Schedule.
  # ---------------------------------------------------------------------------

  @property
  def full_schedule(self) -> list[BlockSpec]:
    """All fused blocks of the checkpoint."""
    return parse_block_schedule(self.hybrid_layer_pattern)

  @property
  def blocks(self) -> list[BlockSpec]:
    """The exported (kept) fused blocks."""
    return select_blocks(self.full_schedule, block_indices=self.block_indices)

  @property
  def num_hidden_layers(self) -> int:
    """Number of exported blocks: one cache layer per block."""
    return len(self.blocks)

  # ---------------------------------------------------------------------------
  # Wide residual.
  # ---------------------------------------------------------------------------

  @property
  def _wide_residual(self) -> dict[str, Any]:
    return _section(self.residual.get("wide_residual"), "wide_residual")

  @property
  def num_streams(self) -> int:
    return int(self._wide_residual.get("num_residuals", 1))

  @property
  def max_forget(self) -> float:
    retention = _section(self._wide_residual.get("retention"), "retention")
    return float(retention.get("max_forget", 0.0))

  @property
  def clamp_scale(self) -> float:
    return float(self.squared_relu_tanh_clamp_scale or 0.0)

  # ---------------------------------------------------------------------------
  # GDP3 linear attention.
  # ---------------------------------------------------------------------------

  @property
  def gdp_heads(self) -> int:
    return int(self.gdp["n_qk_heads"])

  @property
  def gdp_k_dim(self) -> int:
    return int(self.gdp["qk_head_dim"])

  @property
  def gdp_v_dim(self) -> int:
    return int(self.gdp["v_head_dim"])

  @property
  def gdp_householder(self) -> int:
    return int(self.gdp.get("num_householder", 1))

  @property
  def gdp_kernel(self) -> int:
    return int(self.gdp["conv_kernel_size"])

  @property
  def gdp_conv_channels(self) -> int:
    """Channels of the fused q | k_0.. | v_0.. projection."""
    return self.gdp_heads * (
        self.gdp_k_dim
        + self.gdp_householder * (self.gdp_k_dim + self.gdp_v_dim)
    )

  @property
  def gdp_inner_dim(self) -> int:
    return self.gdp_heads * self.gdp_v_dim

  @property
  def gdp_decay_min(self) -> float:
    decay = _section(self.gdp.get("decay"), "gdp.decay")
    return float(decay.get("lower_bound") or 0.0)

  @property
  def gdp_l2_eps(self) -> float:
    return 1e-6

  # ---------------------------------------------------------------------------
  # DSA sparse attention and its indexer.
  # ---------------------------------------------------------------------------

  @property
  def dsa_topk(self) -> int:
    return int(self.dsa["topk"])

  @property
  def dsa_index_heads(self) -> int:
    return int(self.dsa["n_heads"])

  @property
  def dsa_index_dim(self) -> int:
    return int(self.dsa["head_dim"])

  @property
  def dsa_norm_eps(self) -> float:
    return float(self.dsa.get("norm_eps", 1e-6))

  @property
  def dsa_weight_scale(self) -> float:
    return 1.0 / math.sqrt(self.dsa_index_heads * self.dsa_index_dim)

  # ---------------------------------------------------------------------------
  # Shortcut latent MoE.
  # ---------------------------------------------------------------------------

  @property
  def moe_num_experts(self) -> int:
    return int(self.moe["num_experts"])

  @property
  def moe_top_k(self) -> int:
    return int(self.moe["num_experts_per_tok"])

  @property
  def moe_latent_dim(self) -> int:
    return int(self.moe["expert_latent_dim"])

  @property
  def moe_hidden_dim(self) -> int:
    return int(self.moe["expert_hidden_dim"])

  @property
  def moe_shared_hidden_dim(self) -> int:
    """Hidden size of the shared expert (not a `params.json` field)."""
    if self.shared_expert_hidden_dim is not None:
      return int(self.shared_expert_hidden_dim)
    return self.moe_hidden_dim

  @property
  def moe_routed_scale(self) -> float:
    return float(self.moe.get("routed_scale", 1.0))

  @property
  def moe_renorm_eps(self) -> float:
    return 1e-6

  # ---------------------------------------------------------------------------
  # Ignored towers.
  # ---------------------------------------------------------------------------

  @property
  def has_vision(self) -> bool:
    return bool(self.vision_encoder)

  @property
  def has_mtp(self) -> bool:
    return bool(self.mtp)

  # ---------------------------------------------------------------------------
  # Validation.
  # ---------------------------------------------------------------------------

  def expected_dsa_sharing(self) -> list[str]:
    """The only supported `dsa.sharing`: `full` on DSA layers, else `off`."""
    sharing = ["off"] * int(self.n_layers)
    for block in self.full_schedule:
      if block.is_dsa:
        sharing[block.mixer_layer] = "full"
    return sharing

  def validate(self) -> None:
    """Checks that the checkpoint variant is one this export implements.

    Raises:
      ValueError: If a field is malformed.
      NotImplementedError: If the checkpoint uses an unsupported variant.
    """
    schedule = self.full_schedule
    if int(self.n_layers) != len(self.hybrid_layer_pattern):
      raise ValueError(
          f"n_layers ({self.n_layers}) must equal the length of"
          f" hybrid_layer_pattern ({len(self.hybrid_layer_pattern)})."
      )
    for name in ("dim", "vocab_size"):
      _positive(getattr(self, name), name)
    if not float(self.norm_eps) > 0.0:
      raise ValueError(f"norm_eps must be positive, got {self.norm_eps!r}.")
    if self.expert_storage not in EXPERT_STORAGES:
      raise ValueError(
          f"expert_storage must be one of {EXPERT_STORAGES}, got"
          f" {self.expert_storage!r}."
      )
    # Resolves and range-checks the truncation.
    blocks = self.blocks

    for name in _UNSUPPORTED_SWITCHES:
      if getattr(self, name, None):
        raise NotImplementedError(
            f"params.{name}={getattr(self, name)!r} is not supported."
        )
    if self.tied_embeddings:
      raise NotImplementedError("tied_embeddings is not supported.")
    if self.nope != "nope":
      raise NotImplementedError(f"nope={self.nope!r} is not supported.")
    if self.ffn_type != "squared_relu":
      raise NotImplementedError(f"ffn_type={self.ffn_type!r} is not supported.")
    if self.residual.get("residual_discount") is not None:
      raise NotImplementedError("residual.residual_discount is not supported.")
    wide = self._wide_residual
    if wide.get("wide_embedding"):
      raise NotImplementedError("wide_embedding is not supported.")
    _positive(self.num_streams, "residual.wide_residual.num_residuals")
    if not 0.0 <= self.max_forget <= 1.0:
      raise ValueError(
          f"retention.max_forget must be in [0, 1], got {self.max_forget}."
      )
    if self.clamp_scale < 0.0:
      raise ValueError("squared_relu_tanh_clamp_scale must not be negative.")

    if any(b.has_dense_ffn for b in schedule):
      _positive(self.hidden_dim, "hidden_dim")
    if any(b.is_gdp for b in schedule):
      self._validate_gdp()
    if any(b.is_dsa for b in schedule):
      self._validate_dsa()
    elif self.dsa.get("sharing") is not None:
      self._validate_dsa_sharing()
    if any(b.has_moe for b in schedule):
      self._validate_moe()
    del blocks

  def _validate_gdp(self) -> None:
    gdp = self.gdp
    for name in ("n_qk_heads", "qk_head_dim", "v_head_dim", "conv_kernel_size"):
      _positive(gdp.get(name), f"gdp.{name}")
    _positive(self.gdp_householder, "gdp.num_householder")
    if int(gdp.get("n_v_heads", gdp["n_qk_heads"])) != int(gdp["n_qk_heads"]):
      raise NotImplementedError(
          "gdp.n_qk_heads != gdp.n_v_heads is not supported."
      )
    if gdp.get("output_gate", "mamba2") != "mamba2":
      raise NotImplementedError(
          f"gdp.output_gate={gdp.get('output_gate')!r} is not supported."
      )
    decay = _section(gdp.get("decay"), "gdp.decay")
    if decay.get("activation", "softplus") != "softplus":
      raise NotImplementedError(
          f"gdp.decay.activation={decay.get('activation')!r} is not supported."
      )
    if self.gdp_decay_min >= 1.0:
      raise ValueError("gdp.decay.lower_bound must be below 1.")

  def _validate_dsa_sharing(self) -> None:
    sharing = self.dsa.get("sharing")
    if sharing is None:
      return
    if isinstance(sharing, str):
      entries = [entry.strip() for entry in sharing.split(",")]
    else:
      entries = [str(entry) for entry in sharing]
    if len(entries) != int(self.n_layers):
      raise ValueError(
          f"dsa.sharing has {len(entries)} entries, expected one per layer"
          f" ({self.n_layers})."
      )
    if entries != self.expected_dsa_sharing():
      raise NotImplementedError(
          "dsa.sharing must be 'full' on DSA layers and 'off' elsewhere."
      )

  def _validate_dsa(self) -> None:
    for name in ("head_dim", "n_heads", "n_kv_heads"):
      _positive(getattr(self, name), name)
    if self.n_heads % self.n_kv_heads != 0:
      raise ValueError("n_heads must be a multiple of n_kv_heads.")
    for name in ("topk", "n_heads", "head_dim"):
      _positive(self.dsa.get(name), f"dsa.{name}")
    if self.dsa.get("rope_head_dim"):
      raise NotImplementedError("dsa.rope_head_dim is not supported.")
    if self.dsa.get("ssmax_scaling"):
      raise NotImplementedError("dsa.ssmax_scaling is not supported.")
    if not self.dsa_norm_eps > 0.0:
      raise ValueError("dsa.norm_eps must be positive.")
    self._validate_dsa_sharing()

  def _validate_moe(self) -> None:
    moe = self.moe
    for name in (
        "num_experts",
        "num_experts_per_tok",
        "expert_latent_dim",
        "expert_hidden_dim",
    ):
      _positive(moe.get(name), f"moe.{name}")
    if self.moe_top_k > self.moe_num_experts:
      raise ValueError("moe.num_experts_per_tok exceeds moe.num_experts.")
    for name in ("expert_latent_dim", "expert_hidden_dim"):
      if int(moe[name]) % _QUANT_BLOCK != 0:
        raise ValueError(
            f"moe.{name} must be a multiple of {_QUANT_BLOCK}, got {moe[name]}."
        )
    if self.shared_expert_hidden_dim is not None:
      _positive(self.shared_expert_hidden_dim, "shared_expert_hidden_dim")
    expected = {
        "num_expert_groups": 1,
        "num_expert_groups_per_tok": 1,
        "num_shared_experts": 1,
        "route_every_n": 1,
        "first_k_dense_replace": 0,
        "shortcut_moe_pos1": True,
        "expert_latent_rms_norm": True,
        "use_load_balancing_bias": True,
        "renorm_strategy": "NORMALIZED_SIGMOID",
    }
    for name, value in expected.items():
      if moe.get(name, value) != value:
        raise NotImplementedError(
            f"moe.{name}={moe.get(name)!r} is not supported (expected"
            f" {value!r})."
        )
    if str(moe.get("router_bias_space", "score")).lower() != "score":
      raise NotImplementedError(
          f"moe.router_bias_space={moe.get('router_bias_space')!r} is not"
          " supported."
      )
    if moe.get("experts_fake_quant", "mxfp4") not in ("mxfp4", None):
      raise NotImplementedError(
          f"moe.experts_fake_quant={moe.get('experts_fake_quant')!r} is not"
          " supported."
      )
