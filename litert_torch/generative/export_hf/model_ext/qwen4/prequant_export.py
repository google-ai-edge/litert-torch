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
"""Lightweight `export_hf` integration for `litert_quant` pre-quantized ckpts."""

from collections.abc import Iterator, Mapping
import contextlib
import re
from typing import Any

from litert_torch.generative.export_hf.core import quantization_layer
from litert_torch.generative.export_hf.core.quantization_layer import prequant_layers
from litert_torch.generative.export_hf.model_ext.qwen4 import patch as qwen4_patch
from litert_torch.generative.layers import moe
import torch
from torch import nn

QUANT_METHOD = "litert_quant"
CHECKPOINT_PARAM_SUFFIXES = (
    "weight_scale",
    "flattened_gate_weight",
    "flattened_gate_scale",
    "flattened_ff1_weight",
    "flattened_ff1_scale",
    "flattened_linear_weight",
    "flattened_linear_scale",
)

_WRAPPER_PREFIXES = (
    "model.language_model.",
    "language_model.",
    "model.",
)
_FUSED_MAP: dict[str, tuple[str, ...]] = {
    "qkv_proj": ("q_proj", "k_proj", "v_proj"),
    "in_proj_zba": ("in_proj_z", "in_proj_b", "in_proj_a"),
    "input_mix_down_inject": ("input_mix_weight_down", "block_inject_weight"),
    "gate_up_proj": ("gate_proj", "up_proj"),
}
_PLE_SHARD_KEY_RE = re.compile(r"^(.*)\.shard_(\d+)$")


def _strip_export_prefix(name: str) -> str:
  """Strips wrapper prefixes added by ExportableModule (`model.static_model.`, etc.)."""
  for p in (
      "model.static_model.model.",
      "model.static_model.",
      "static_model.model.",
      "static_model.",
      "model.model.",
      "model.language_model.",
      "language_model.",
      "vision_encoder.",
      "vision_adapter.",
      "model.",
  ):
    if name.startswith(p):
      return name[len(p) :]
  return name


def _match_module_key(
    mod_name: str, modules_meta: Mapping[str, Mapping[str, Any]]
) -> str | None:
  """Finds the checkpoint module key matching an export module path."""
  candidates = [mod_name]
  stripped = _strip_export_prefix(mod_name)
  if stripped != mod_name:
    candidates.append(stripped)
  for c in list(candidates):
    for p in _WRAPPER_PREFIXES:
      candidates.append(p + c)
    if c.startswith("visual."):
      candidates.append("model." + c)
    elif not c.startswith("model."):
      candidates.append("model.visual." + c)
      candidates.append("model.visual.merger." + c)
  for c in candidates:
    if c in modules_meta:
      return c
  # Suffix match fallback (unique).
  hits = [
      k
      for k in modules_meta
      if k.endswith("." + stripped) or stripped.endswith("." + k)
  ]
  if len(hits) == 1:
    return hits[0]
  return None


def _find_ple_shards(
    modules_meta: Mapping[str, Mapping[str, Any]],
    mod_name: str = "",
) -> tuple[list[str], list[str], int, int, int] | None:
  """Returns (weight_keys, scale_keys, total_rows, dim, block_size) for PLE."""
  stripped = _strip_export_prefix(mod_name) if mod_name else ""
  by_base: dict[str, list[tuple[int, str, Mapping[str, Any]]]] = {}
  for k, meta in modules_meta.items():
    if meta.get("kind") == "blockwise_embedding_shard":
      m = _PLE_SHARD_KEY_RE.match(k)
      if m:
        by_base.setdefault(m.group(1), []).append((int(m.group(2)), k, meta))
  if not by_base:
    return None
  selected: list[tuple[int, str, Mapping[str, Any]]] | None = None
  if stripped:
    for base, items in by_base.items():
      if (
          base == stripped
          or base.endswith("." + stripped)
          or stripped.endswith("." + base)
      ):
        selected = items
        break
  if selected is None:
    if len(by_base) == 1:
      selected = next(iter(by_base.values()))
    else:
      return None
  selected.sort(key=lambda x: x[0])
  w_keys = [f"{k}.weight" for _, k, _ in selected]
  s_keys = [f"{k}.weight_scale" for _, k, _ in selected]
  total_rows = sum(int(meta["rows"]) for _, _, meta in selected)
  dim = int(selected[0][2]["dim"])
  block_size = int(selected[0][2]["block_size"])
  return w_keys, s_keys, total_rows, dim, block_size


def _hc_down_scale_multiplier(parent: nn.Module | None, leaf: str) -> float:
  """Returns `1.0 / hc_count` when HC's post-FC scale can be folded into scales."""
  if (
      parent is None
      or not hasattr(parent, "hc_count")
      or not hasattr(parent, "hc_down_scale_folded")
      or getattr(parent, "use_hc_composites", False)
  ):
    return 1.0
  if leaf == "input_mix_down_inject":
    return 1.0 / float(getattr(parent, "hc_count"))
  if (
      leaf == "input_mix_weight_down"
      and getattr(parent, "block_inject_weight", None) is None
      and getattr(parent, "input_mix_down_inject", None) is None
  ):
    return 1.0 / float(getattr(parent, "hc_count"))
  return 1.0


def _make_qkv_norm_rope_combiner(parent: nn.Module):
  """Builds the `[Q_perm, K_perm, V, Gate]` row combiner for `odml.qkv_norm_rope`."""
  num_heads = int(getattr(parent, "num_heads"))
  num_kv_heads = int(getattr(parent, "num_key_value_heads", num_heads))
  head_dim = int(getattr(parent, "head_dim"))
  cfg = getattr(parent, "config", None)
  perm = qwen4_patch.get_partial_rope_perm(cfg, head_dim=head_dim)
  q_only_size = num_heads * head_dim
  k_size = num_kv_heads * head_dim

  def _combine(parts: list[torch.Tensor]) -> torch.Tensor:
    q_t, k_t, v_t = parts
    tail = q_t.shape[1:]
    q_raw = q_t.reshape(num_heads, 2, head_dim, *tail)
    q_only = q_raw[:, 0, :, ...]
    gate = q_raw[:, 1, :, ...].reshape(q_only_size, *tail)
    k = k_t.reshape(num_kv_heads, head_dim, *tail)
    if perm is not None:
      p = perm.to(device=q_t.device)
      q_only = q_only[:, p, ...]
      k = k[:, p, ...]
    return torch.cat(
        [
            q_only.reshape(q_only_size, *tail),
            k.reshape(k_size, *tail),
            v_t,
            gate,
        ],
        dim=0,
    ).contiguous()

  return _combine


class Qwen4PreQuantWeightsLoader:
  """Weights loader + `prepare_export_modules` hook for `litert_quant` ckpts."""

  def __init__(
      self,
      base_weights_loader: Any,
      quant_config: Mapping[str, Any],
  ) -> None:
    self.base_weights_loader = base_weights_loader
    self._modules_meta: Mapping[str, Mapping[str, Any]] = quant_config.get(
        "modules", {}
    )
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

  def _build_replacement(
      self, mod_name: str, mod: nn.Module, parent: nn.Module | None = None
  ) -> nn.Module | None:
    """Returns a pre-quantized replacement module for `mod`, or None."""
    # 1. Sharded PLE `ngram_embedding`.
    if isinstance(mod, nn.Embedding) and mod_name.endswith("ngram_embedding"):
      ple_info = _find_ple_shards(self._modules_meta, mod_name)
      if ple_info is not None:
        w_keys, s_keys, total_rows, dim, block_size = ple_info
        return prequant_layers.PreQuantBlockwiseEmbedding(
            total_rows,
            dim,
            block_size,
            weight_keys=w_keys,
            scale_keys=s_keys,
        )

    # 2. Single-table `embed_tokens` (including `LiteRTExportableModuleForEmbedder.model`).
    if isinstance(mod, nn.Embedding):
      ck = _match_module_key(mod_name, self._modules_meta)
      if ck is None and mod_name in ("model", "embedder", "embedding"):
        ck = _match_module_key("embed_tokens", self._modules_meta)
      if ck and self._modules_meta[ck].get("kind") == "blockwise_embedding":
        meta = self._modules_meta[ck]
        return prequant_layers.PreQuantBlockwiseEmbedding(
            int(meta["rows"]),
            int(meta["dim"]),
            int(meta["block_size"]),
            weight_keys=(f"{ck}.weight",),
            scale_keys=(f"{ck}.weight_scale",),
        )
      return None

    # 3. MoE experts module.
    if not isinstance(mod, prequant_layers.PreQuantInt4MoEExperts) and (
        mod_name.endswith(".mlp.experts") or mod_name == "experts"
    ):
      ck = _match_module_key(mod_name, self._modules_meta)
      if ck and self._modules_meta[ck].get("kind") == "moe_int4":
        meta = self._modules_meta[ck]
        cfg = getattr(mod, "config", None)
        top_k = getattr(cfg, "num_experts_per_tok", None) if cfg else None
        if top_k is None:
          top_k = getattr(mod, "num_active_experts", None)
        if top_k is None:
          raise ValueError(
              "Cannot determine num_experts_per_tok for MoE module"
              f" {mod_name!r}"
          )
        activation = (
            getattr(cfg, "hidden_act", "silu") if cfg is not None else "silu"
        )
        gate_softcap = float(
            getattr(mod, "gate_softcap", getattr(cfg, "gate_softcap", 0.0))
            or 0.0
        )
        up_softcap = float(
            getattr(mod, "up_softcap", getattr(cfg, "up_softcap", 0.0)) or 0.0
        )
        return prequant_layers.PreQuantInt4MoEExperts(
            num_experts=int(meta["num_experts"]),
            num_active_experts=int(top_k),
            hidden_dim=int(meta["hidden_dim"]),
            intermediate_dim=int(meta["intermediate_dim"]),
            gate_weight_key=f"{ck}.flattened_gate_weight",
            gate_scale_key=f"{ck}.flattened_gate_scale",
            up_weight_key=f"{ck}.flattened_ff1_weight",
            up_scale_key=f"{ck}.flattened_ff1_scale",
            down_weight_key=f"{ck}.flattened_linear_weight",
            down_scale_key=f"{ck}.flattened_linear_scale",
            gate_blocks_per_row=int(meta.get("gate_blocks_per_row", 1)),
            down_blocks_per_row=int(meta.get("down_blocks_per_row", 1)),
            activation=str(activation),
            gate_softcap=gate_softcap,
            up_softcap=up_softcap,
            per_expert_scale_binding=getattr(
                mod, moe._PER_EXPERT_SCALE_ATTR, None  # pylint: disable=protected-access
            ),
            per_expert_scale=getattr(mod, "per_expert_scale", None),
        )
      return None

    # 3b. MoE top-k router (`Qwen4ExpStaticTopKRouter`, not an `nn.Linear`).
    if (
        not isinstance(mod, prequant_layers.PreQuantTopKRouter)
        and (mod_name.endswith(".mlp.gate") or mod_name == "gate")
        and hasattr(mod, "top_k")
        and hasattr(mod, "num_experts")
        and hasattr(mod, "hidden_dim")
    ):
      ck = _match_module_key(mod_name, self._modules_meta)
      if ck and self._modules_meta[ck].get("kind") == "per_channel_linear":
        scale = prequant_layers.read_owned_tensor(
            self.base_weights_loader, f"{ck}.weight_scale"
        )
        return prequant_layers.PreQuantTopKRouter(
            num_experts=int(getattr(mod, "num_experts")),
            hidden_dim=int(getattr(mod, "hidden_dim")),
            top_k=int(getattr(mod, "top_k")),
            norm_topk_prob=bool(getattr(mod, "norm_topk_prob", True)),
            weight_scale=scale,
            weight_key=f"{ck}.weight",
        )
      return None

    # 4. Linear layers (including fused qkv_proj / in_proj_zba / input_mix_down_inject / gate_up_proj).
    if isinstance(mod, nn.Linear):
      leaf = mod_name.rsplit(".", 1)[-1]
      parent_name = mod_name.rsplit(".", 1)[0] if "." in mod_name else ""
      has_bias = mod.bias is not None

      # `shared_expert_gate.weight` is accessed directly via elementwise
      # `(hidden_states * self.shared_expert_gate.weight).sum(...)` rather than
      # `nn.Linear.forward`; leave it unquantized.
      if leaf == "shared_expert_gate":
        return None

      if leaf in _FUSED_MAP:
        parts = _FUSED_MAP[leaf]
        raw_cks = [
            _match_module_key(
                f"{parent_name}.{p}" if parent_name else p, self._modules_meta
            )
            for p in parts
        ]
        part_cks = [ck for ck in raw_cks if ck is not None]
        if len(part_cks) == len(parts):
          hc_scale_mult = _hc_down_scale_multiplier(parent, leaf)
          row_combiner = (
              _make_qkv_norm_rope_combiner(parent)
              if (
                  leaf == "qkv_proj"
                  and parent is not None
                  and getattr(parent, "use_qkv_norm_rope_composite", False)
              )
              else None
          )
          kinds = {self._modules_meta[ck]["kind"] for ck in part_cks}
          if kinds == {"blockwise_linear"}:
            bs = int(self._modules_meta[part_cks[0]]["block_size"])
            return prequant_layers.PreQuantBlockwiseLinear(
                mod.out_features,
                mod.in_features,
                bs,
                weight_keys=tuple(f"{ck}.weight" for ck in part_cks),
                scale_keys=tuple(f"{ck}.weight_scale" for ck in part_cks),
                bias_keys=(
                    tuple(f"{ck}.bias" for ck in part_cks) if has_bias else ()
                ),
                row_combiner=row_combiner,
                scale_multiplier=hc_scale_mult,
            )
          if kinds == {"hadamard_int4_linear"}:
            hs = int(self._modules_meta[part_cks[0]]["hadamard_size"])
            scale_parts = [
                prequant_layers.read_owned_tensor(
                    self.base_weights_loader, f"{ck}.weight_scale"
                )
                for ck in part_cks
            ]
            scales = (
                row_combiner(scale_parts)
                if row_combiner is not None
                else torch.cat(scale_parts, dim=0)
            )
            if hc_scale_mult != 1.0:
              scales = scales * hc_scale_mult
            return prequant_layers.PreQuantPerChannelLinear(
                mod.out_features,
                mod.in_features,
                scales,
                weight_keys=tuple(f"{ck}.weight" for ck in part_cks),
                bias_keys=(
                    tuple(f"{ck}.bias" for ck in part_cks) if has_bias else ()
                ),
                num_bits=4,
                hadamard_size=hs,
                row_combiner=row_combiner,
            )
          if kinds == {"per_channel_linear"}:
            scale_parts = [
                prequant_layers.read_owned_tensor(
                    self.base_weights_loader, f"{ck}.weight_scale"
                )
                for ck in part_cks
            ]
            scales = (
                row_combiner(scale_parts)
                if row_combiner is not None
                else torch.cat(scale_parts, dim=0)
            )
            if hc_scale_mult != 1.0:
              scales = scales * hc_scale_mult
            return prequant_layers.PreQuantPerChannelLinear(
                mod.out_features,
                mod.in_features,
                scales,
                weight_keys=tuple(f"{ck}.weight" for ck in part_cks),
                bias_keys=(
                    tuple(f"{ck}.bias" for ck in part_cks) if has_bias else ()
                ),
                row_combiner=row_combiner,
            )
        return None

      ck = _match_module_key(mod_name, self._modules_meta)
      if not ck:
        return None
      meta = self._modules_meta[ck]
      kind = meta.get("kind")
      bias_keys = (f"{ck}.bias",) if has_bias else ()
      hc_scale_mult = _hc_down_scale_multiplier(parent, leaf)
      if kind == "blockwise_linear":
        return prequant_layers.PreQuantBlockwiseLinear(
            mod.out_features,
            mod.in_features,
            int(meta["block_size"]),
            weight_keys=(f"{ck}.weight",),
            scale_keys=(f"{ck}.weight_scale",),
            bias_keys=bias_keys,
            scale_multiplier=hc_scale_mult,
        )
      if kind == "hadamard_int4_linear":
        scale = prequant_layers.read_owned_tensor(
            self.base_weights_loader, f"{ck}.weight_scale"
        )
        if hc_scale_mult != 1.0:
          scale = scale * hc_scale_mult
        return prequant_layers.PreQuantPerChannelLinear(
            mod.out_features,
            mod.in_features,
            scale,
            weight_keys=(f"{ck}.weight",),
            bias_keys=bias_keys,
            num_bits=4,
            hadamard_size=int(meta["hadamard_size"]),
        )
      if kind == "per_channel_linear":
        scale = prequant_layers.read_owned_tensor(
            self.base_weights_loader, f"{ck}.weight_scale"
        )
        if hc_scale_mult != 1.0:
          scale = scale * hc_scale_mult
        return prequant_layers.PreQuantPerChannelLinear(
            mod.out_features,
            mod.in_features,
            scale,
            weight_keys=(f"{ck}.weight",),
            bias_keys=bias_keys,
        )
    return None

  @contextlib.contextmanager
  def prepare_export_modules(
      self, *roots: nn.Module, weights_loader: Any = None
  ) -> Iterator[None]:
    """Replaces quantized submodules in `roots` for tracing & restores on exit."""
    del weights_loader
    saved: list[tuple[nn.Module, str, nn.Module]] = []
    saved_hc_flags: list[tuple[nn.Module, bool]] = []
    old_handlers = dict(self._param_handlers)
    replaced_ids: set[int] = set()
    try:
      for root in roots:
        # Collect targets first so mutating doesn't disrupt iteration.
        targets: list[tuple[nn.Module, str, str, nn.Module]] = []
        for full_name, child in root.named_modules():
          if not full_name:
            continue
          if id(child) in replaced_ids:
            # Shared submodule already replaced under an earlier signature root;
            # still register buffer handlers under this root's prefix.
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
          if _hc_down_scale_multiplier(parent, attr) != 1.0:
            saved_hc_flags.append(
                (parent, bool(getattr(parent, "hc_down_scale_folded", False)))
            )
            setattr(parent, "hc_down_scale_folded", True)
      yield
    finally:
      for parent, orig_flag in reversed(saved_hc_flags):
        parent.hc_down_scale_folded = orig_flag
      for parent, attr, orig in reversed(saved):
        setattr(parent, attr, orig)
      self._param_handlers = old_handlers


def _is_kind_schema(quant_config: Mapping[str, Any]) -> bool:
  modules = quant_config.get("modules")
  if not isinstance(modules, Mapping) or not modules:
    return False
  return any(isinstance(m, Mapping) and "kind" in m for m in modules.values())


def prepare_qwen4_prequant_for_export(
    model: nn.Module,
    quant_config: Mapping[str, Any],
    weights_loader: Any,
) -> Any:
  """`register_export_quant_method` callback for `kind`-schema `litert_quant`."""
  del model
  return Qwen4PreQuantWeightsLoader(weights_loader, quant_config)


def register() -> None:
  """Registers `kind`-schema `litert_quant` with `export_hf`'s registry."""
  quantization_layer.register_export_quant_method(
      QUANT_METHOD,
      prepare_qwen4_prequant_for_export,
      CHECKPOINT_PARAM_SUFFIXES,
      predicate=_is_kind_schema,
  )
