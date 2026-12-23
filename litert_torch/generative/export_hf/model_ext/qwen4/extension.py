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
"""`ModelExtension` for Qwen4 (`qwen4*`) and Qwen4-Exp (`qwen4_exp*`).

Covers dense and sparse-MoE text models, Qwen Sparse Attention (QSA), Per-Layer
Embeddings (PLE), hyper-connections, MTP drafter and the vision tower.
`model_type="qwen4"` is picked up by the lazy `model_ext.<model_type>` lookup;
the other aliases need the `:export_main` binary in this package or
`--extension_modules=litert_torch.generative.export_hf.model_ext.qwen4.extension`.
"""

from collections.abc import Callable, Mapping
import contextlib
import copy
import inspect
import json
import os
from typing import Any

from litert_torch.generative.export_hf.core import quantization_layer
from litert_torch.generative.export_hf.core.quantization_layer import kv_cache_config
from litert_torch.generative.export_hf.model_ext import extension as extension_lib
from litert_torch.generative.export_hf.model_ext.qwen4 import cache as qwen4_cache
from litert_torch.generative.export_hf.model_ext.qwen4 import exportable_module as qwen4_exportable
from litert_torch.generative.export_hf.model_ext.qwen4 import metadata_builder as qwen4_metadata
from litert_torch.generative.export_hf.model_ext.qwen4 import modeling_qwen4_exp_static
from litert_torch.generative.export_hf.model_ext.qwen4 import mtp_exportable as qwen4_mtp_exportable
from litert_torch.generative.export_hf.model_ext.qwen4 import patch as qwen4_patch
from litert_torch.generative.export_hf.model_ext.qwen4 import prequant_export as _prequant_export
from litert_torch.generative.export_hf.model_ext.qwen4 import vision_exportable as qwen4_vision_exportable
from litert_torch.generative.layers import moe as moe_lib
import torch
import transformers

try:
  from litert_torch.generative.export_hf.model_ext.qwen4 import patch_int8_kv_cache  # pylint: disable=g-import-not-at-top
except ImportError:
  patch_int8_kv_cache = None

_WRAPPER_PREFIXES = (
    "model.",
    "module.",
    "static_model.",
    "original_hf_model.",
    "language_model.",
)
_UNIT_OFFSET_RMSNORM_SUFFIXES = (
    ".hc_norm.weight",
    ".self_attn.q_norm.weight",
    ".self_attn.k_norm.weight",
    ".indexer.q_layernorm.weight",
    ".indexer.k_layernorm.weight",
    ".ple.norm_key.weight",
    ".ple.norm_query.weight",
    ".ple.norm_conv.weight",
    ".input_layernorm.weight",
    ".post_attention_layernorm.weight",
)


def _strip_wrapper_prefixes(param_name: str) -> str:
  """Repeatedly strips standard export wrapper prefixes from `param_name`."""
  stripped = param_name
  while True:
    for prefix in _WRAPPER_PREFIXES:
      if stripped.startswith(prefix):
        stripped = stripped.removeprefix(prefix)
        break
    else:
      break
  return stripped


def _instantiate_relaxed_config(cls: Any, raw_dict: Mapping[str, Any]) -> Any:
  """Constructs `cls` while preserving unknown Day-0 keys under HF `@strict`."""
  data = copy.deepcopy(dict(raw_dict))
  orig_model_type = data.get("model_type")
  sig = inspect.signature(cls.__init__)
  has_var_kw = any(
      p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
  )
  if has_var_kw:
    try:
      cfg = cls(**data)
    except TypeError:
      known = {
          name
          for name, p in sig.parameters.items()
          if name != "self" and p.kind != inspect.Parameter.VAR_KEYWORD
      }
      base_keys = set(
          inspect.signature(
              transformers.PretrainedConfig.__init__
          ).parameters.keys()
      ) - {"self", "kwargs"}
      allowed = known | base_keys
      filtered = {k: v for k, v in data.items() if k in allowed}
      extras = {k: v for k, v in data.items() if k not in allowed}
      cfg = cls(**filtered)
      for k, v in extras.items():
        setattr(cfg, k, v)
  else:
    known = {name for name in sig.parameters if name != "self"}
    filtered = {k: v for k, v in data.items() if k in known}
    extras = {k: v for k, v in data.items() if k not in known}
    cfg = cls(**filtered)
    for k, v in extras.items():
      setattr(cfg, k, v)
  if orig_model_type:
    cfg.model_type = str(orig_model_type)
  return cfg


def _merge_generation_config_tokens(
    model_path: str, cfg: transformers.PretrainedConfig
) -> None:
  """Propagates `eos_token_id` / `pad_token_id` from `generation_config.json`."""
  if not os.path.isdir(model_path):
    return
  gen_cfg_path = os.path.join(model_path, "generation_config.json")
  if not os.path.isfile(gen_cfg_path):
    return
  try:
    with open(gen_cfg_path, "r", encoding="utf-8") as f:
      gen_dict = json.load(f)
  except (OSError, ValueError):
    return
  text_cfg = modeling_qwen4_exp_static.unwrap_config(cfg)
  gen_eos = gen_dict.get("eos_token_id")
  if gen_eos is not None:
    existing = getattr(text_cfg, "eos_token_id", None)
    merged: list[int] = []
    for src in (gen_eos, existing):
      if isinstance(src, (list, tuple)):
        for item in src:
          if isinstance(item, int) and item not in merged:
            merged.append(item)
      elif isinstance(src, int) and src not in merged:
        merged.append(src)
    if merged:
      val: int | list[int] = merged[0] if len(merged) == 1 else merged
      setattr(text_cfg, "eos_token_id", val)
      setattr(cfg, "eos_token_id", val)
  gen_pad = gen_dict.get("pad_token_id")
  if (
      isinstance(gen_pad, int)
      and getattr(text_cfg, "pad_token_id", None) is None
  ):
    setattr(text_cfg, "pad_token_id", gen_pad)
    setattr(cfg, "pad_token_id", gen_pad)


def _is_prime(value: int) -> bool:
  if value < 2:
    return False
  if value % 2 == 0:
    return value == 2
  divisor = 3
  while divisor * divisor <= value:
    if value % divisor == 0:
      return False
    divisor += 2
  return True


# LlmMetadata.max_num_tokens default of a QSA dynamic-block export.
_QSA_DYNAMIC_DEFAULT_MAX_NUM_TOKENS = 4096


def _configure_qsa_dynamic_blocks(
    export_config: Any,
    text_cfg: Any,
    num_blocks: int,
    explicit_qsa: Any,
    use_qsa_composites: Any,
) -> None:
  """Exports QSA with a prime block count so LiteRT-LM can resize the cache.

  The cache holds `num_blocks * indexer_compress_ratio` tokens. Every
  context-derived size of the graph (KV cache and mask `R * P`, the compressed
  block pool and block RoPE tables `P`, the prefill slot grid `R * P`) is then a
  multiple of the prime `P`, so LiteRT-LM's magic-number rewrite can shrink the
  whole cache to `ceil(max_num_tokens / R)` blocks at load time. `P` is the
  upper bound: constant tables sized by the context can only shrink. The window
  must hold at least `indexer_budget` tokens (top-k over the blocks).

  PLE models are supported: their extra state (`kv_cache_ple_ng_*`,
  `kv_cache_ple_c_*`) is a fixed-size short-conv window, and the externalized
  `embedder` / `per_layer_embedder` graphs have no context-sized dimension.

  Args:
    export_config: The export config to update in place.
    text_cfg: The text model config.
    num_blocks: Prime number of QSA blocks `P` of the exported cache.
    explicit_qsa: Value of the `enable_qsa_indexer` extra kwarg.
    use_qsa_composites: Value of the `use_qsa_composites` extra kwarg.

  Raises:
    ValueError: If the model or the flags do not support dynamic QSA blocks.
  """
  if explicit_qsa is not None and not explicit_qsa:
    raise ValueError("--qsa_dynamic_blocks requires --enable_qsa_indexer.")
  if use_qsa_composites is not None and not use_qsa_composites:
    # Only the composite indexer cache has the `P`-sized block pool
    # (`idx_block_k_*`) that LiteRT-LM reads the magic number from; the
    # Regime B cache (`R * P` indexer keys) would never be resized.
    raise ValueError("--qsa_dynamic_blocks requires --use_qsa_composites.")
  if getattr(export_config, "split_cache", False):
    raise ValueError("--qsa_dynamic_blocks does not support --split_cache.")
  layer_types = getattr(text_cfg, "layer_types", None) or []
  if not any(
      lt in qwen4_cache.SPARSE_ATTENTION_LAYER_TYPES for lt in layer_types
  ):
    raise ValueError("--qsa_dynamic_blocks requires QSA layers.")
  if num_blocks < 11 or not _is_prime(num_blocks):
    raise ValueError(
        f"--qsa_dynamic_blocks={num_blocks} must be a prime number >= 11."
    )
  ratio = int(getattr(text_cfg, "indexer_compress_ratio", 0) or 0)
  budget = int(getattr(text_cfg, "indexer_budget", 0) or 0)
  if ratio <= 0 or budget <= 0:
    raise ValueError("--qsa_dynamic_blocks requires a QSA indexer config.")
  if num_blocks * ratio <= budget:
    raise ValueError(
        f"--qsa_dynamic_blocks={num_blocks} must hold more than"
        f" indexer_budget={budget} tokens."
    )
  # Any other model size that is a multiple of the magic number would be
  # resized as well.
  clashes = sorted(
      f"{name}={value}"
      for name, value in vars(text_cfg).items()
      if isinstance(value, int)
      and not isinstance(value, bool)
      and value >= num_blocks
      and value % num_blocks == 0
  )
  if clashes:
    raise ValueError(
        f"--qsa_dynamic_blocks={num_blocks} divides model sizes {clashes};"
        " choose another prime."
    )
  cache_length = num_blocks * ratio
  export_config.enable_gpu_dynamic_cache = False
  export_config.cache_length = cache_length
  export_config.cache_lengths = [cache_length]
  if not getattr(export_config, "llm_metadata_max_num_tokens_override", None):
    export_config.llm_metadata_max_num_tokens_override = min(
        _QSA_DYNAMIC_DEFAULT_MAX_NUM_TOKENS, cache_length
    )


def _configure_kv_cache_scales(model_config: Any, export_config: Any) -> None:
  """Resolves per-layer INT8 KV scales from `--kv_scales_json` or config.json."""
  text_cfg = modeling_qwen4_exp_static.unwrap_config(model_config)
  extra_kwargs = getattr(export_config, "extra_kwargs", None) or {}
  kv_scales_json = str(extra_kwargs.get("kv_scales_json") or "").strip()
  kv_percentile = str(extra_kwargs.get("kv_percentile") or "p99_99").strip()
  if kv_scales_json:
    scales = kv_cache_config.load_kv_cache_scales(
        kv_scales_json, percentile=kv_percentile
    )
    if scales:
      text_cfg.kv_cache_scales = scales
    return
  qcfg = quantization_layer.get_quantization_config(model_config)
  if (
      qcfg is not None
      and not isinstance(qcfg, Mapping)
      and hasattr(qcfg, "to_dict")
  ):
    qcfg = qcfg.to_dict()
  if isinstance(qcfg, Mapping) and qcfg.get("kv_cache") is not None:
    scales = kv_cache_config.parse_kv_cache_quant_config(qcfg.get("kv_cache"))
    if scales:
      text_cfg.kv_cache_scales = scales


def _maybe_enable_pre_flatten_moe_experts(
    model_config: Any, export_config: Any
) -> None:
  """Loads MoE experts directly in the `moe` custom-op layout when requested.

  `moe.flatten_expert_weight` permutes `[experts, out, in]` to
  `[out, experts, 1, in]` inside the traced graph. The converter then
  materializes a permuted copy of every expert weight per exported signature,
  which dominates export memory for large MoE checkpoints. Loading the
  weights pre-permuted removes the in-graph permute.

  Opt-in via the `pre_flatten_moe_experts` export option
  (`--pre_flatten_moe_experts`); ignored without Converter V2, with split cache
  or `moe_exports_implementation`, for pre-quantized checkpoints with a
  supported export quantization layer (which already streams
  pre-flattened quantized experts), and for dense models, which keep the
  original in-graph flatten path.

  Args:
    model_config: The outer (or text) model config to inspect and annotate.
    export_config: The export config.
  """
  text_cfg = modeling_qwen4_exp_static.unwrap_config(model_config)
  extra_kwargs = getattr(export_config, "extra_kwargs", None) or {}
  quant_config = quantization_layer.get_quantization_config(model_config)
  if (
      bool(extra_kwargs.get("pre_flatten_moe_experts", False))
      and int(getattr(text_cfg, "num_experts", 0) or 0) > 0
      and getattr(export_config, "use_v2", False)
      and not getattr(export_config, "split_cache", False)
      and not getattr(export_config, "moe_exports_implementation", None)
      and not quantization_layer.is_supported_quantization_config(quant_config)
  ):
    text_cfg.pre_flatten_moe_experts = True


def _ple_export_rows_option(export_config: Any) -> int:
  """Returns the validated `ple_export_rows` export option (0: full table).

  Args:
    export_config: The export config, or None.

  Raises:
    ValueError: If `ple_export_rows` is not a non-negative integer.
  """
  extra_kwargs = getattr(export_config, "extra_kwargs", None) or {}
  raw = extra_kwargs.get("ple_export_rows")
  if raw is None:
    return 0
  if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
    raise ValueError(
        f"--ple_export_rows must be a non-negative integer, got {raw!r}."
    )
  return raw


def _configure_ple_export_rows(text_cfg: Any, export_config: Any) -> None:
  """Truncates the PLE n-gram tables to `ple_export_rows` rows for export.

  The full n-gram tables of large PLE checkpoints dominate export memory and
  time. With `ple_export_rows=N`, each `ngram_embedding` table is exported with
  only its first `N` rows; the exported bundle is incomplete until the full
  quantized table is spliced back with `splice_ple` (see README.md).

  Args:
    text_cfg: The text model config to annotate.
    export_config: The export config.

  Raises:
    ValueError: If `ple_export_rows` is invalid or the model has no PLE layers.
  """
  rows = _ple_export_rows_option(export_config)
  if rows == 0:
    return
  if not getattr(text_cfg, "ple_layer_ids", None):
    raise ValueError(
        "--ple_export_rows requires a checkpoint with PLE layers"
        " (`ple_layer_ids`)."
    )
  text_cfg.ple_export_rows = rows


def _resolved_ple_export_rows(model_config: Any, export_config: Any) -> int:
  """Returns the PLE row limit from `export_config` or the annotated config."""
  rows = _ple_export_rows_option(export_config)
  if rows == 0 and model_config is not None:
    text_cfg = modeling_qwen4_exp_static.unwrap_config(model_config)
    rows = int(getattr(text_cfg, "ple_export_rows", 0) or 0)
  return rows


def _truncate_ple_table(shards: list[torch.Tensor], rows: int) -> torch.Tensor:
  """Concatenates PLE table shards, keeping only the first `rows` if > 0."""
  if rows <= 0:
    return shards[0] if len(shards) == 1 else torch.cat(shards, dim=0)
  kept: list[torch.Tensor] = []
  remaining = rows
  for shard in shards:
    if remaining <= 0:
      break
    kept.append(shard[:remaining])
    remaining -= kept[-1].shape[0]
  # `clone()` drops references to the (mmapped) full shards.
  return kept[0].clone() if len(kept) == 1 else torch.cat(kept, dim=0)


@extension_lib.register_model_extension(override=False)
class Qwen4ExpExtension(extension_lib.ModelExtension):
  """`ModelExtension` for Qwen4 / Qwen4-Exp dense, MoE, QSA, PLE and VL."""

  model_types = modeling_qwen4_exp_static.SUPPORTED_MODEL_TYPES
  extra_kwargs_keys = (
      "pre_flatten_moe_experts",
      "use_fused_gdn",
      "gdn_mode",
      "gdn_use_fp32",
      "use_short_conv_composite",
      "fuse_gdn_zba",
      "enable_qsa_indexer",
      "use_qsa_composites",
      "qsa_dynamic_blocks",
      "vision_image_size",
      "vision_temporal_inputs",
      "use_hc_composites",
      "fuse_hc_down_inject",
      "default_reasoning_effort",
      "auto_skip_prequant_recipe",
      "export_mtp_drafter",
      "ple_export_rows",
      "ple_lookup_on_cpu",
      "kv_scales_json",
      "kv_percentile",
      "emit_mtp_hidden",
      "emit_verify_step_states",
      "verify_extra_widths",
  )
  is_causal_text_model = True
  checkpoint_key_prefixes = ("model.language_model.", "language_model.")
  fused_weight_specs = (
      extension_lib.FusedWeightSpec(
          "in_proj_zba", ("in_proj_z", "in_proj_b", "in_proj_a"), dim=0
      ),
      extension_lib.FusedWeightSpec(
          "input_mix_down_inject",
          ("input_mix_weight_down", "block_inject_weight"),
          dim=0,
      ),
  )

  def get_export_defaults(
      self,
      config_dict: Mapping[str, Any],
      task: Any = None,
      target: str = "cpu_gpu",
  ) -> extension_lib.ExportDefaults:
    """Returns Qwen4 export defaults aligned with Qwen3.5 32K dynamic cache."""
    task_val = getattr(task, "value", task)
    is_vlm = task_val in ("image_text_to_text", "multimodal_lm")
    is_npu = str(target or "").startswith("npu")
    raw_text_cfg = config_dict.get("text_config")
    text_cfg_dict: Mapping[str, Any] = (
        raw_text_cfg if isinstance(raw_text_cfg, Mapping) else config_dict
    )
    has_ple = bool(text_cfg_dict.get("ple_layer_ids"))
    is_moe = int(text_cfg_dict.get("num_experts") or 0) > 0
    raw_qcfg = config_dict.get("quantization_config") or text_cfg_dict.get(
        "quantization_config"
    )
    is_prequant = isinstance(
        raw_qcfg, Mapping
    ) and quantization_layer.is_supported_quantization_config(raw_qcfg)

    export_kwargs: dict[str, Any] = {
        "sampler_top_k": 20,
        "sampler_top_p": 0.95,
        "sampler_temperature": 1.0,
    }
    if is_vlm:
      export_kwargs["export_vision_encoder"] = True
    if is_prequant:
      export_kwargs["use_v2"] = True
      export_kwargs["quantization_recipe"] = None
    if not is_npu:
      if not is_prequant:
        default_recipe = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "recipes",
            # `recipe_i8h4.json` has no rule for the MoE `CUSTOM` op, so the
            # quantizer rejects MoE checkpoints with it (missing block_shape).
            "recipe_35b_moe_cw_b32.json" if is_moe else "recipe_i8h4.json",
        )
        export_kwargs["quantization_recipe"] = (
            default_recipe
            if os.path.isfile(default_recipe)
            else "dynamic_wi8_afp32"
        )
      export_kwargs["use_jinja_template"] = True
      if has_ple:
        # Externalize token embedding (`embedder.tflite`) + 1-input PLE token
        # limb encoder (`per_layer_embedder.tflite`); `kv_cache_ple_ng_*` and
        # `kv_cache_ple_c_*` update in-place via `odml.short_conv_step`.
        export_kwargs["externalize_embedder"] = True
        export_kwargs["enable_gpu_dynamic_cache"] = False
        export_kwargs["cache_length"] = 4096
        export_kwargs["use_qsa_composites"] = True
        if not is_moe:
          # Dense: large `ngram_embedding` tables stay inline in Converter V2.
          # MoE keeps the externalized default: inlining ~20 GiB of expert
          # weights would exceed the 2 GiB FlatBuffer limit.
          export_kwargs["externalize_weights"] = False

    resolved_task = (
        extension_lib.ExportTask.IMAGE_TEXT_TO_TEXT
        if is_vlm
        else extension_lib.ExportTask.TEXT_GENERATION
    )
    return extension_lib.ExportDefaults(
        task=resolved_task,
        export_kwargs=export_kwargs,
    )

  def load_config(
      self,
      model_path: str,
      export_config: Any = None,
      trust_remote_code: bool = False,
  ) -> transformers.PretrainedConfig | None:
    """Loads `qwen4*` / `qwen4_exp*` configs without requiring HF upgrades."""
    del export_config
    qwen4_patch.ensure_hf_qwen4_exp_compat()
    is_local = os.path.exists(str(model_path))
    config_dict, _ = transformers.PretrainedConfig.get_config_dict(
        model_path,
        trust_remote_code=trust_remote_code,
        local_files_only=is_local,
    )
    if not config_dict:
      return None
    raw = copy.deepcopy(config_dict)
    raw.pop("dtype", None)
    raw.pop("torch_dtype", None)
    orig_model_type = str(raw.get("model_type") or "qwen4_moe")

    is_composite = (
        "text_config" in raw
        or "vision_config" in raw
        or orig_model_type in ("qwen4_exp", "qwen4", "qwen4_moe")
        and "hidden_size" not in raw
    )
    if is_composite:
      text_raw = dict(raw.pop("text_config", None) or {})
      if not text_raw:
        # Top-level flat checkpoint with optional `vision_config` attached.
        vision_raw = raw.pop("vision_config", None)
        text_cfg = _instantiate_relaxed_config(
            modeling_qwen4_exp_static.Qwen4ExpTextConfig, raw
        )
        comp_kwargs: dict[str, Any] = {
            "text_config": text_cfg,
            "tie_word_embeddings": getattr(
                text_cfg, "tie_word_embeddings", False
            ),
        }
        if isinstance(vision_raw, Mapping):
          v_dict = dict(vision_raw)
          v_dict["model_type"] = "qwen4_moe_vision"
          comp_kwargs["vision_config"] = _instantiate_relaxed_config(
              modeling_qwen4_exp_static.Qwen4ExpVisionConfig, v_dict
          )
        cfg = _instantiate_relaxed_config(
            modeling_qwen4_exp_static.Qwen4ExpConfig, comp_kwargs
        )
      else:
        text_raw.setdefault("model_type", "qwen4_moe_text")
        text_cfg = _instantiate_relaxed_config(
            modeling_qwen4_exp_static.Qwen4ExpTextConfig, text_raw
        )
        vision_raw = raw.pop("vision_config", None)
        comp_kwargs = dict(raw)
        comp_kwargs["text_config"] = text_cfg
        if isinstance(vision_raw, Mapping):
          v_dict = dict(vision_raw)
          v_dict["model_type"] = "qwen4_moe_vision"
          comp_kwargs["vision_config"] = _instantiate_relaxed_config(
              modeling_qwen4_exp_static.Qwen4ExpVisionConfig, v_dict
          )
        cfg = _instantiate_relaxed_config(
            modeling_qwen4_exp_static.Qwen4ExpConfig, comp_kwargs
        )
      cfg.model_type = orig_model_type
    else:
      cfg = _instantiate_relaxed_config(
          modeling_qwen4_exp_static.Qwen4ExpTextConfig, raw
      )
      cfg.model_type = orig_model_type

    _merge_generation_config_tokens(model_path, cfg)
    if is_local:
      fab_path = os.path.join(str(model_path), "fabrication.json")
      if os.path.isfile(fab_path):
        with open(fab_path, "r", encoding="utf-8") as f:
          fab_dict = json.load(f)
        mtp_rms = fab_dict.get("mtp_hidden_rms")
        target_text_cfg = getattr(cfg, "text_config", None) or cfg
        if (
            mtp_rms is not None
            and getattr(target_text_cfg, "mtp_hidden_rms", None) is None
        ):
          setattr(target_text_cfg, "mtp_hidden_rms", float(mtp_rms))
    return cfg

  def update_export_config(
      self,
      export_config: Any,
      model_config: transformers.PretrainedConfig,
  ) -> Any:
    """Configures Qwen4-Exp cache implementation and pad token invariants."""
    text_cfg = modeling_qwen4_exp_static.unwrap_config(model_config)
    if getattr(export_config, "split_cache", False):
      export_config.cache_implementation = "Qwen4ExpSplitCache"
    else:
      export_config.cache_implementation = "Qwen4ExpLiteRTLMCache"

    _maybe_enable_pre_flatten_moe_experts(model_config, export_config)
    _configure_ple_export_rows(text_cfg, export_config)
    _configure_kv_cache_scales(model_config, export_config)

    is_bf16_trace = (
        hasattr(export_config, "get_torch_dtype")
        and export_config.get_torch_dtype() == torch.bfloat16
    )
    if is_bf16_trace and not getattr(export_config, "split_cache", False):
      # `CastBf16OpsToF32Pass` skips `stablehlo.composite` boundaries, so
      # disable bf16-typed GPU composites (`odml.rope`, `odml.swiglu`,
      # `odml.sdpa_transposed`) while keeping linear fusions (`fuse_gate_up`,
      # `fuse_qkv`) and fp32-bounded GDN/RMSNorm ops active.
      if getattr(export_config, "fuse_gate_up", None) is None:
        export_config.fuse_gate_up = True
      if getattr(export_config, "fuse_qkv", None) is None:
        export_config.fuse_qkv = True
      export_config.apply_gpu_composites = False
      export_config.use_sdpa_composite = False
      export_config.sdpa_use_composite = False
      export_config.use_swiglu_composite = False
      export_config.use_rope_composite = False
      export_config.use_qkv_norm_rope_composite = False
      export_config.use_bool_mask = False

    extra_kwargs = dict(getattr(export_config, "extra_kwargs", None) or {})
    if extra_kwargs.get("auto_skip_prequant_recipe") and getattr(
        export_config, "quantization_recipe", None
    ):
      src_qcfg = quantization_layer.get_quantization_config(model_config)
      if quantization_layer.is_supported_quantization_config(src_qcfg):
        export_config.quantization_recipe = None
    explicit_qsa = extra_kwargs.get("enable_qsa_indexer")
    has_ple = bool(getattr(text_cfg, "ple_layer_ids", None))
    qsa_dynamic_blocks = int(extra_kwargs.get("qsa_dynamic_blocks") or 0)
    use_qsa_composites_raw = extra_kwargs.get("use_qsa_composites")
    if qsa_dynamic_blocks > 0:
      _configure_qsa_dynamic_blocks(
          export_config,
          text_cfg,
          qsa_dynamic_blocks,
          explicit_qsa,
          use_qsa_composites_raw,
      )
    if (bool(explicit_qsa) or has_ple) and getattr(
        export_config, "enable_gpu_dynamic_cache", False
    ):
      export_config.enable_gpu_dynamic_cache = False
      orig_lengths = getattr(export_config, "cache_lengths", None) or []
      orig_len = max((int(c or 0) for c in orig_lengths), default=0)
      export_config.cache_length = 4096 if orig_len in (0, 32771) else orig_len
      export_config.cache_lengths = [export_config.cache_length]

    emit_idx_cache = qwen4_cache.should_emit_qsa_indexer_cache(
        text_cfg, export_config, export_config.cache_length
    )
    use_qsa_composites = (
        (has_ple or qsa_dynamic_blocks > 0)
        if use_qsa_composites_raw is None
        else bool(use_qsa_composites_raw)
    )
    if use_qsa_composites_raw is None and use_qsa_composites:
      extra_kwargs["use_qsa_composites"] = True
      export_config.extra_kwargs = extra_kwargs
    # Both PLE states (`kv_cache_ple_ng_*` and `kv_cache_ple_c_*`) update
    # in-place via `odml.short_conv_step`, so GDN / HC / SDPA composites stay
    # enabled under `kGpuOptimizedInplace`.
    if (emit_idx_cache and not use_qsa_composites) and not getattr(
        export_config, "split_cache", False
    ):
      # `kGpuOptimizedInplace` skips binding non-local state inputs and requires
      # every state buffer to be updated by an in-place ML Drift composite op.
      # QSA Regime B (`kv_cache_idx_k_*`) updates out-of-place via
      # `tfl.dynamic_update_slice`, so use `AllocationPolicy::kPingPong` on GPU.
      export_config.apply_gpu_composites = False
      export_config.use_sdpa_composite = False
      export_config.sdpa_use_composite = False
      export_config.use_qkv_norm_rope_composite = False
      export_config.use_short_conv_composite = False
      export_config.use_bool_mask = False
      extra_kwargs["apply_gpu_composites"] = False
      extra_kwargs["use_short_conv_composite"] = False
      extra_kwargs["use_bool_mask"] = False
      extra_kwargs["use_fused_gdn"] = False
      extra_kwargs.setdefault("gdn_mode", 1)
      export_config.extra_kwargs = extra_kwargs

    _configure_kv_cache_scales(model_config, export_config)
    if getattr(text_cfg, "kv_cache_scales", None):
      if getattr(export_config, "split_cache", False):
        raise ValueError(
            "INT8 QSA KV cache quantization is not supported with"
            " --split_cache=True."
        )
      if not getattr(export_config, "apply_gpu_composites", True):
        raise ValueError(
            "INT8 QSA KV cache quantization requires GPU composites"
            " (`apply_gpu_composites=True`)."
        )
      if not (emit_idx_cache and use_qsa_composites):
        raise ValueError(
            "INT8 QSA KV cache quantization requires QSA sparse SDPA"
            " composites (`odml.sparse_sdpa_transposed`, i.e. QSA indexer"
            " cache with `use_qsa_composites=True`)."
        )
      if (
          not qwen4_cache.uses_native_kv_cache(export_config)
          and patch_int8_kv_cache is None
      ):
        raise RuntimeError(
            "Post-conversion INT8 KV cache patching requires"
            " `patch_int8_kv_cache`, which is unavailable in this build. Enable"
            " native INT8 KV export via Converter V2 GPU cache_update"
            " composites."
        )

    orig_lengths = getattr(export_config, "cache_lengths", None) or [
        getattr(export_config, "cache_length", 0)
    ]
    raw_cache_len = max((int(c or 0) for c in orig_lengths), default=0)
    max_override = getattr(
        export_config, "llm_metadata_max_num_tokens_override", None
    )
    if (
        isinstance(max_override, int)
        and raw_cache_len > 0
        and raw_cache_len != 32771
        and max_override > raw_cache_len
    ):
      export_config.llm_metadata_max_num_tokens_override = raw_cache_len

    pad_id = getattr(export_config, "pad_token_id", None)
    if pad_id is None:
      pad_id = getattr(text_cfg, "pad_token_id", None)
    if pad_id is None:
      vocab_size = int(getattr(text_cfg, "vocab_size", 0) or 0)
      pad_id = (
          qwen4_metadata.DEFAULT_QWEN4_PAD_TOKEN_ID
          if vocab_size > qwen4_metadata.DEFAULT_QWEN4_PAD_TOKEN_ID
          else 0
      )
    export_config.pad_token_id = int(pad_id)
    if getattr(text_cfg, "pad_token_id", None) is None:
      text_cfg.pad_token_id = int(pad_id)
    if getattr(model_config, "pad_token_id", None) is None:
      model_config.pad_token_id = int(pad_id)

    if qwen4_cache.is_ple_lookup_on_cpu(export_config):
      if not bool(getattr(text_cfg, "ple_layer_ids", None)):
        raise ValueError(
            "--ple_lookup_on_cpu requires a PLE model with non-empty"
            " ple_layer_ids."
        )
      ngram_size = int(getattr(text_cfg, "ngram_size", 3) or 3)
      if ngram_size < 2:
        raise ValueError(
            f"--ple_lookup_on_cpu requires ngram_size >= 2, got {ngram_size}."
        )
      ext_emb = getattr(export_config, "externalize_embedder", None)
      if ext_emb is not None and not ext_emb:
        raise ValueError(
            "--ple_lookup_on_cpu requires externalize_embedder=True."
        )
      export_config.externalize_embedder = True

    extra_mtp = getattr(export_config, "extra_kwargs", None) or {}
    if extra_mtp.get("export_mtp_drafter", False):
      if getattr(export_config, "split_cache", False):
        raise ValueError("--export_mtp_drafter does not support --split_cache.")
      if getattr(text_cfg, "ple_layer_ids", None):
        raise ValueError(
            "--export_mtp_drafter requires ple_layer_ids=[] because"
            " LlmLiteRtMtpDrafter requires externalize_embedder=True."
        )
      export_config.externalize_embedder = True
      if getattr(export_config, "assistant_model", None) is None:
        export_config.assistant_model = "dummy"
      if getattr(export_config, "mtp_verifier_step", None) is None:
        export_config.mtp_verifier_step = 4
    return export_config

  @contextlib.contextmanager
  def patch_context(self):
    """Applies idempotent HF `qwen4_exp` config & layer compatibility shims."""
    qwen4_patch.ensure_hf_qwen4_exp_compat()
    yield

  @contextlib.contextmanager
  def patch_model(self, model: Any, export_config: Any):
    """Patches `Qwen4ExpStaticForCausalLM` around tracing/conversion."""
    with qwen4_patch.patch_qwen4_exp_model(model, export_config):
      yield

  def get_hf_model_cls(
      self,
      task: Any,
      model_config: transformers.PretrainedConfig,
      export_config: Any,
  ) -> Any | None:
    """Returns static Qwen4 classes for both V1 and V2 checkpoint loading."""
    text_cfg = modeling_qwen4_exp_static.unwrap_config(model_config)
    _maybe_enable_pre_flatten_moe_experts(model_config, export_config)
    _configure_ple_export_rows(text_cfg, export_config)
    _configure_kv_cache_scales(model_config, export_config)
    task_val = getattr(task, "value", task)
    if task_val == "text_generation":
      return modeling_qwen4_exp_static.Qwen4ExpStaticForCausalLM
    if task_val in ("image_text_to_text", "multimodal_lm"):
      return modeling_qwen4_exp_static.Qwen4ExpStaticForConditionalGeneration
    return None

  def postprocess_prefill_decode_model(
      self,
      model_path: str,
      model_config: transformers.PretrainedConfig,
      export_config: Any = None,
  ) -> str:
    """Applies streaming INT8 QSA KV patching only when native KV wasn't emitted."""
    _configure_kv_cache_scales(model_config, export_config)
    text_cfg = modeling_qwen4_exp_static.unwrap_config(model_config)
    kv_cache_scales = getattr(text_cfg, "kv_cache_scales", None)
    if not kv_cache_scales:
      return model_path
    # When Converter V2 GPU cache_update composites are enabled,
    # `odml.cache_update` and `odml.sparse_sdpa_transposed` emit native
    # INT8/INT4 KV tensors directly, so FlatBuffer patching is not needed.
    if qwen4_cache.uses_native_kv_cache(export_config):
      return model_path
    if patch_int8_kv_cache is None:
      raise RuntimeError(
          "Post-conversion INT8 KV cache patching requires"
          " `patch_int8_kv_cache`, which is unavailable in this build. Enable"
          " native INT8 KV export via Converter V2 GPU cache_update composites."
      )
    tmp_path = f"{model_path}.int8kv.tmp"
    try:
      patch_int8_kv_cache.patch_tflite(
          input_path=model_path,
          output_path=tmp_path,
          scales=kv_cache_scales,
      )
      os.replace(tmp_path, model_path)
    except Exception:
      if os.path.exists(tmp_path):
        os.unlink(tmp_path)
      raise
    return model_path

  def get_prefill_decode_exportables(
      self,
      model_config: transformers.PretrainedConfig,
      export_config: Any,
  ) -> tuple[Any, Any]:
    """Selects Qwen4-Exp prefill and decode exportable module classes."""
    del model_config
    if getattr(export_config, "split_cache", False):
      return (
          qwen4_exportable.LiteRTSplitCacheExportableModuleForQwen4ExpPrefill,
          qwen4_exportable.LiteRTSplitCacheExportableModuleForQwen4ExpGenerate,
      )
    if getattr(export_config, "externalize_embedder", False):
      return (
          qwen4_exportable.LiteRTExportableModuleForQwen4ExpPrefillExternalEmbedder,
          qwen4_exportable.LiteRTExportableModuleForQwen4ExpGenerateExternalEmbedder,
      )
    return (
        qwen4_exportable.LiteRTExportableModuleForQwen4ExpPrefill,
        qwen4_exportable.LiteRTExportableModuleForQwen4ExpGenerate,
    )

  def get_vision_exportables(
      self,
      model_config: transformers.PretrainedConfig,
      export_config: Any = None,
  ) -> extension_lib.VisionExportablesSpec:
    """Returns static `rank <= 4` vision encoder and spatial merger adapter."""
    del model_config, export_config
    return extension_lib.VisionExportablesSpec(
        encoder_cls=(
            qwen4_vision_exportable.LiteRTExportableModuleForQwen4ExpVisionEncoder
        ),
        adapter_cls=(
            qwen4_vision_exportable.LiteRTExportableModuleForQwen4ExpVisionAdapter
        ),
        eoi_cls=None,
    )

  def get_additional_exportables(
      self,
      model_config: transformers.PretrainedConfig,
      export_config: Any = None,
  ) -> dict[str, Any]:
    """Exports `per_layer_embedder` and/or `mtp_drafter` when enabled."""
    text_cfg = modeling_qwen4_exp_static.unwrap_config(model_config)
    extra_kwargs = getattr(export_config, "extra_kwargs", None) or {}
    exportables: dict[str, Any] = {}
    if getattr(text_cfg, "ple_layer_ids", None) and getattr(
        export_config, "externalize_embedder", False
    ):
      exportables["per_layer_embedder"] = (
          qwen4_exportable.LiteRTExportableModuleForQwen4ExpPerLayerEmbedder
      )
    if extra_kwargs.get("export_mtp_drafter", False):
      exportables["mtp_drafter"] = (
          qwen4_mtp_exportable.LiteRTExportableModuleForQwen4ExpMtpDrafter
      )
    return exportables

  def get_litert_lm_section_types(self) -> dict[str, Any]:
    """Maps auxiliary submodel names to LiteRT-LM container section types."""
    if qwen4_metadata.llm_metadata_pb2 is None:
      return {}
    return {
        "per_layer_embedder": (
            qwen4_metadata.llm_metadata_pb2.LlmMetadata.TF_LITE_PER_LAYER_EMBEDDER
        ),
        "mtp_drafter": (
            qwen4_metadata.llm_metadata_pb2.LlmMetadata.TF_LITE_MTP_DRAFTER
        ),
    }

  def get_llm_model_type_proto(
      self,
      model_config: transformers.PretrainedConfig,
      export_config: Any,
  ) -> Any:
    """Selects `qwen4` `LlmModelType` sized to the exported vision encoder."""
    if not getattr(export_config, "export_vision_encoder", False):
      # Text-only bundle (e.g. the text-only Qwen4 35B MoE checkpoint, or a
      # VL checkpoint exported without its vision encoder): no vision fields.
      return qwen4_metadata.get_qwen4_exp_llm_model_type_proto(text_only=True)
    # LiteRT-LM passes the text config here (no `vision_config`), so the ViT
    # geometry falls back to the Qwen4 defaults (16 px patches, 2x2 merge) that
    # `resolve_vision_image_size` also uses for the exported encoder.
    vision_cfg = getattr(model_config, "vision_config", None) or model_config
    patch_size = int(getattr(vision_cfg, "patch_size", 16))
    merge_size = int(getattr(vision_cfg, "spatial_merge_size", 2))
    temporal_patch_size = None
    extra = getattr(export_config, "extra_kwargs", None) or {}
    _, _, max_num_patches, _ = (
        qwen4_vision_exportable.resolve_vision_image_size(
            model_config, extra.get("vision_image_size")
        )
    )
    if qwen4_vision_exportable.resolve_vision_temporal_inputs(
        model_config, extra
    ):
      temporal_patch_size = 2
    return qwen4_metadata.get_qwen4_exp_llm_model_type_proto(
        max_num_patches=max_num_patches,
        patch_size=patch_size,
        pooling_kernel_size=merge_size,
        temporal_patch_size=temporal_patch_size,
    )

  def get_prefill_decode_prefer_activation_type(
      self,
      model_config: transformers.PretrainedConfig,
      export_config: Any,
  ) -> str | None:
    """Requests pure `float16` activations for fp16 prefill/decode exports.

    The default `fp32_fp16` maps to `CalculationsPrecision::kF32F16`, which
    fails WGSL compilation on GPU WebGPU for this model.

    Args:
      model_config: Loaded model config (unused).
      export_config: Active export config.

    Returns:
      `"float16"` for fp16 exports, else `None` (core default).
    """
    del model_config
    if getattr(export_config, "experimental_use_fp16", False):
      return "float16"
    return None

  def build_llm_metadata(
      self,
      source_model_artifacts: Any,
      export_config: Any,
      exported_model_artifacts: Any,
      llm_metadata: Any,
  ) -> Any:
    """Customizes `LlmMetadata` stop tokens, pad token, template, & thought."""
    return qwen4_metadata.build_qwen4_exp_llm_metadata(
        source_model_artifacts,
        export_config,
        exported_model_artifacts,
        llm_metadata,
    )

  def get_executor_metadata_builder(
      self,
      model_config: transformers.PretrainedConfig,
  ) -> Callable[..., Any]:
    """Returns Qwen4-Exp `ExecutorMetadata` state-buffer builder."""
    del model_config
    return qwen4_metadata.build_qwen4_exp_executor_metadata

  def _maybe_dequantize_fp8(
      self,
      tensor: torch.Tensor,
      key_name: str,
      try_load: Callable[[str], Any],
  ) -> torch.Tensor:
    """Dequantizes FP8 (`float8_e4m3fn`/`e5m2`) weights using block/row scales."""
    fp8_types = tuple(
        dt
        for dt in (
            getattr(torch, "float8_e4m3fn", None),
            getattr(torch, "float8_e5m2", None),
        )
        if dt is not None
    )
    if not fp8_types or tensor.dtype not in fp8_types:
      return tensor

    stem = (
        key_name[: -len(".weight")]
        if key_name.endswith(".weight")
        else key_name
    )
    scale = None
    for skey in (
        f"{key_name}_scale_inv",
        f"{stem}.weight_scale_inv",
        f"{key_name}_scale",
        f"{stem}.weight_scale",
        f"{stem}.scale_inv",
    ):
      scale = try_load(skey)
      if scale is not None:
        break
    w_f32 = tensor.to(torch.float32)
    if scale is None:
      return w_f32.to(torch.bfloat16)

    s_f32 = scale.to(torch.float32)
    if s_f32.ndim == 0 or s_f32.numel() == 1:
      return (w_f32 * s_f32).to(torch.bfloat16)
    if s_f32.ndim < w_f32.ndim:
      s_f32 = s_f32.reshape(s_f32.shape + (1,) * (w_f32.ndim - s_f32.ndim))
    if s_f32.ndim == w_f32.ndim:
      expanded = s_f32
      for dim in range(w_f32.ndim):
        w_dim = w_f32.shape[dim]
        s_dim = expanded.shape[dim]
        if s_dim > 1 and w_dim > s_dim:
          repeat = (w_dim + s_dim - 1) // s_dim
          expanded = expanded.repeat_interleave(repeat, dim=dim)
          expanded = expanded.narrow(dim, 0, w_dim)
      return (w_f32 * expanded).to(torch.bfloat16)
    return (w_f32 * s_f32).to(torch.bfloat16)

  def _resolve_qkv_proj_composite(
      self,
      param_name: str,
      try_load: Callable[[str], Any],
      model_config: Any,
  ) -> torch.Tensor | None:
    """Builds `[Q, K, V, Gate]` `qkv_proj` tensor for `odml.qkv_norm_rope`."""
    head, sep, tail = param_name.rpartition("qkv_proj.")
    if not sep or tail not in ("weight", "bias") or model_config is None:
      return None
    q_key = f"{head}q_proj.{tail}"
    k_key = f"{head}k_proj.{tail}"
    v_key = f"{head}v_proj.{tail}"
    q_t = try_load(q_key)
    k_t = try_load(k_key)
    v_t = try_load(v_key)
    if q_t is None or k_t is None or v_t is None:
      return None
    q_t = self._maybe_dequantize_fp8(q_t, q_key, try_load)
    k_t = self._maybe_dequantize_fp8(k_t, k_key, try_load)
    v_t = self._maybe_dequantize_fp8(v_t, v_key, try_load)

    cfg = modeling_qwen4_exp_static.unwrap_config(model_config)
    num_heads = int(cfg.num_attention_heads)
    num_kv_heads = int(getattr(cfg, "num_key_value_heads", num_heads))
    head_dim = int(
        getattr(cfg, "head_dim", None) or (cfg.hidden_size // num_heads)
    )
    q_only_size = num_heads * head_dim
    k_size = num_kv_heads * head_dim
    perm = qwen4_patch.get_partial_rope_perm(
        cfg, head_dim=head_dim, device=q_t.device
    )
    if tail == "weight":
      q_raw_w = q_t.view(num_heads, 2, head_dim, -1)
      q_only_w = q_raw_w[:, 0, :, :].clone()
      gate_w = q_raw_w[:, 1, :, :].reshape(q_only_size, -1)
      k_w = k_t.view(num_kv_heads, head_dim, -1).clone()
      if perm is not None:
        q_only_w = q_only_w[:, perm, :]
        k_w = k_w[:, perm, :]
      return torch.cat(
          [
              q_only_w.reshape(q_only_size, -1),
              k_w.reshape(k_size, -1),
              v_t,
              gate_w,
          ],
          dim=0,
      )

    q_raw_b = q_t.view(num_heads, 2, head_dim)
    q_only_b = q_raw_b[:, 0, :].clone()
    gate_b = q_raw_b[:, 1, :].reshape(q_only_size)
    k_b = k_t.view(num_kv_heads, head_dim).clone()
    if perm is not None:
      q_only_b = q_only_b[:, perm]
      k_b = k_b[:, perm]
    return torch.cat(
        [
            q_only_b.reshape(q_only_size),
            k_b.reshape(k_size),
            v_t,
            gate_b,
        ],
        dim=0,
    )

  def resolve_checkpoint_tensor(
      self,
      param_name: str,
      try_load: Callable[[str], Any],
      model_config: Any = None,
      export_config: Any = None,
      *,
      apply_norm_shift: bool = True,
  ) -> Any | None:
    """Resolves RMSNorm `(1+w)`, `qkv_norm_rope`, FP8, PLE, MoE, MTP, & vision."""
    if param_name == "mtp_lm_head.weight":
      cfg = (
          modeling_qwen4_exp_static.unwrap_config(model_config)
          if model_config is not None
          else None
      )
      for candidate_key in (
          "lm_head.weight",
          "model.embed_tokens.weight",
          "model.language_model.embed_tokens.weight",
      ):
        if candidate_key != "lm_head.weight" and not getattr(
            cfg, "tie_word_embeddings", True
        ):
          continue
        raw_head = try_load(candidate_key)
        if raw_head is not None:
          return self._maybe_dequantize_fp8(raw_head, candidate_key, try_load)
      return None

    if param_name.startswith("mtp."):
      raw_mtp = try_load(param_name)
      if raw_mtp is None:
        return None
      raw_mtp = self._maybe_dequantize_fp8(raw_mtp, param_name, try_load)
      if param_name == "mtp.pre_fc_norm_hidden.weight":
        cfg = (
            modeling_qwen4_exp_static.unwrap_config(model_config)
            if model_config is not None
            else None
        )
        mtp_hidden_rms = (
            getattr(cfg, "mtp_hidden_rms", None) if cfg is not None else None
        )
        hc_norm = try_load("model.hyper_connection_mixer.hc_norm.weight")
        if hc_norm is None:
          hc_norm = try_load(
              "model.language_model.hyper_connection_mixer.hc_norm.weight"
          )
        if (
            cfg is not None
            and mtp_hidden_rms is not None
            and hc_norm is not None
        ):
          return qwen4_mtp_exportable.unfold_pre_fc_norm_hidden_weight(
              raw_mtp,
              hc_norm,
              float(mtp_hidden_rms),
              int(cfg.hidden_size),
          )
      return raw_mtp

    use_qkv_norm_rope = bool(
        getattr(export_config, "use_qkv_norm_rope_composite", False)
    )
    is_patched_lookup = (
        export_config is None
        or bool(getattr(export_config, "use_v2", False))
        or param_name.startswith(("model.static_model.", "static_model."))
    )
    stripped = _strip_wrapper_prefixes(param_name)

    if (
        apply_norm_shift
        and is_patched_lookup
        and (
            stripped == "norm.weight"
            or stripped.endswith(_UNIT_OFFSET_RMSNORM_SUFFIXES)
        )
    ):
      raw = try_load(param_name)
      if raw is None:
        return None
      raw = self._maybe_dequantize_fp8(raw, param_name, try_load)
      tensor = raw.to(torch.float32) + 1.0
      if use_qkv_norm_rope and stripped.endswith(
          (".self_attn.q_norm.weight", ".self_attn.k_norm.weight")
      ):
        perm = qwen4_patch.get_partial_rope_perm(
            model_config, device=tensor.device
        )
        if perm is not None:
          tensor = tensor[perm]
      return tensor

    if (
        is_patched_lookup
        and use_qkv_norm_rope
        and stripped.endswith(
            (".self_attn.qkv_proj.weight", ".self_attn.qkv_proj.bias")
        )
    ):
      return self._resolve_qkv_proj_composite(
          param_name, try_load, model_config
      )

    direct = try_load(param_name)
    if direct is not None:
      direct = self._maybe_dequantize_fp8(direct, param_name, try_load)
      if param_name.endswith(".ngram_embedding.weight"):
        direct = _truncate_ple_table(
            [direct], _resolved_ple_export_rows(model_config, export_config)
        )
      return direct

    for vis_prefix in ("model.visual.", "visual."):
      if param_name.startswith(vis_prefix):
        suffix = param_name[len(vis_prefix) :]
        for alt_prefix in ("model.vision_tower.", "vision_tower."):
          alt = try_load(f"{alt_prefix}{suffix}")
          if alt is not None:
            return alt

    if param_name.endswith("patch_embed.proj_linear.weight"):
      conv_key = param_name.replace(
          "patch_embed.proj_linear.weight", "patch_embed.proj.weight"
      )
      conv_w = try_load(conv_key)
      if conv_w is None:
        for vis_prefix in ("model.visual.", "visual."):
          if conv_key.startswith(vis_prefix):
            suffix = conv_key[len(vis_prefix) :]
            for alt_prefix in ("model.vision_tower.", "vision_tower."):
              conv_w = try_load(f"{alt_prefix}{suffix}")
              if conv_w is not None:
                break
            if conv_w is not None:
              break
      if conv_w is not None:
        return conv_w.reshape(conv_w.shape[0], -1)

    if param_name.endswith("patch_embed.proj_linear.bias"):
      bias_key = param_name.replace(
          "patch_embed.proj_linear.bias", "patch_embed.proj.bias"
      )
      conv_b = try_load(bias_key)
      if conv_b is None:
        for vis_prefix in ("model.visual.", "visual."):
          if bias_key.startswith(vis_prefix):
            suffix = bias_key[len(vis_prefix) :]
            for alt_prefix in ("model.vision_tower.", "vision_tower."):
              conv_b = try_load(f"{alt_prefix}{suffix}")
              if conv_b is not None:
                break
            if conv_b is not None:
              break
      if conv_b is not None:
        return conv_b

    if stripped.endswith(".ple_embedding.ngram_shift_weight"):
      cfg = (
          modeling_qwen4_exp_static.unwrap_config(model_config)
          if model_config is not None
          else None
      )
      ngram_size = int(getattr(cfg, "ngram_size", 3) or 3)
      limb_dim = modeling_qwen4_exp_static.PLE_TOKEN_LIMB_DIM
      shift_w_rows = [
          [
              1.0 if (c // limb_dim) == (ngram_size - 1 - tap) else 0.0
              for c in range(limb_dim * ngram_size)
          ]
          for tap in range(ngram_size)
      ]
      return torch.tensor([shift_w_rows], dtype=torch.float32)

    if stripped.endswith((
        ".ple_embedding.bit_shifts_11",
        ".ple_embedding.head_moduli",
        ".ple_embedding.head_offsets_i32",
        ".ple_embedding.bit_weights_lo",
        ".ple_embedding.bit_weights_hi",
    )):
      cfg = (
          modeling_qwen4_exp_static.unwrap_config(model_config)
          if model_config is not None
          else None
      )
      ngram_size = int(getattr(cfg, "ngram_size", 3) or 3)
      heads_per_ngram = int(getattr(cfg, "heads_per_ngram", 2) or 2)
      ngram_heads = (ngram_size - 1) * heads_per_ngram
      vocab_base = int(
          getattr(cfg, "ngram_vocab_size_base", 20_000_000) or 20_000_000
      )
      ple_layer_ids = list(getattr(cfg, "ple_layer_ids", None) or [])
      layer_idx = 0
      parts = stripped.split(".")
      if "layers" in parts:
        idx_pos = parts.index("layers")
        if idx_pos + 1 < len(parts) and parts[idx_pos + 1].isdigit():
          layer_idx = int(parts[idx_pos + 1])
      ple_layer_index = (
          ple_layer_ids.index(layer_idx + 1)
          if (layer_idx + 1) in ple_layer_ids
          else 0
      )
      head_vocab_sizes: list[int] = []
      head_offsets: list[int] = []
      total_vocab_size = 0
      for head_idx in range(ngram_heads):
        global_head_idx = ple_layer_index * ngram_heads + head_idx
        size = modeling_qwen4_exp_static.find_nth_prime_after(
            vocab_base - 1, global_head_idx + 1
        )
        head_vocab_sizes.append(size)
        head_offsets.append(total_vocab_size)
        total_vocab_size += size
      tables = dict(
          zip(
              (
                  "bit_shifts_11",
                  "head_moduli",
                  "head_offsets_i32",
                  "bit_weights_lo",
                  "bit_weights_hi",
              ),
              modeling_qwen4_exp_static.build_ple_hash_bit_tables(
                  head_vocab_sizes, head_offsets
              ),
          )
      )
      return tables[stripped.rsplit(".", 1)[-1]]

    if stripped.endswith(".ple.conv_expansion_basis"):
      cfg = (
          modeling_qwen4_exp_static.unwrap_config(model_config)
          if model_config is not None
          else None
      )
      conv_k = int(getattr(cfg, "ple_conv_kernel_size", 4) or 4)
      dilation = int(getattr(cfg, "ngram_size", 3) or 3)
      num_taps = (conv_k - 1) * dilation + 1
      basis_rows = [
          [1.0 if j == k * dilation else 0.0 for j in range(num_taps)]
          for k in range(conv_k)
      ]
      return torch.tensor(basis_rows, dtype=torch.float32)

    if stripped.endswith(".ple.conv_delay_weight"):
      cfg = (
          modeling_qwen4_exp_static.unwrap_config(model_config)
          if model_config is not None
          else None
      )
      hidden_size = int(getattr(cfg, "hidden_size", 0) or 0)
      hc_count = int(getattr(cfg, "hc_count", 4) or 4)
      dilation = int(getattr(cfg, "ngram_size", 3) or 3)
      delay_w = torch.zeros(
          (hidden_size * hc_count, 1, dilation + 1), dtype=torch.float32
      )
      delay_w[:, :, 0] = 1.0
      return delay_w

    if param_name.endswith(".ngram_embedding.weight"):
      base = param_name[: -len(".weight")]
      ple_rows = _resolved_ple_export_rows(model_config, export_config)
      shards: list[torch.Tensor] = []
      loaded_rows = 0
      idx = 0
      while ple_rows <= 0 or loaded_rows < ple_rows:
        shard = None
        for key in (
            f"{base}.shard_{idx}.weight",
            f"{base}.weight_{idx}",
            f"{base}.{idx}.weight",
            f"{base}.shards.{idx}.weight",
            f"{param_name}_{idx}",
        ):
          candidate = try_load(key)
          if candidate is not None:
            shard = candidate
            break
        if shard is None:
          break
        shards.append(shard)
        loaded_rows += int(shard.shape[0])
        idx += 1
      if shards:
        return _truncate_ple_table(shards, ple_rows)

    if param_name.endswith((
        ".mlp.experts.flattened_gate_weight",
        ".mlp.experts.flattened_ff1_weight",
        ".mlp.experts.flattened_linear_weight",
    )):
      # Pre-flattened `moe` custom-op layout (`pre_flatten_moe_experts`).
      prefix, leaf = param_name.rsplit(".", 1)
      src_leaf = (
          "down_proj" if leaf == "flattened_linear_weight" else "gate_up_proj"
      )
      src_name = f"{prefix}.{src_leaf}"
      src = self.resolve_checkpoint_tensor(
          src_name,
          try_load,
          model_config,
          export_config,
          apply_norm_shift=apply_norm_shift,
      )
      if src is None:
        src = try_load(src_name)
        if src is not None:
          src = self._maybe_dequantize_fp8(src, src_name, try_load)
      if src is None:
        return None
      if leaf != "flattened_linear_weight":
        gate_w, up_w = src.chunk(2, dim=1)
        src = gate_w if leaf == "flattened_gate_weight" else up_w
      return moe_lib.flatten_expert_weight(src)

    if param_name.endswith(".mlp.experts.gate_up_proj"):
      prefix = param_name[: -len(".gate_up_proj")]
      expert_tensors: list[torch.Tensor] = []
      idx = 0
      while True:
        gate = try_load(f"{prefix}.{idx}.gate_proj.weight")
        up = try_load(f"{prefix}.{idx}.up_proj.weight")
        if gate is None or up is None:
          break
        gate = self._maybe_dequantize_fp8(
            gate, f"{prefix}.{idx}.gate_proj.weight", try_load
        )
        up = self._maybe_dequantize_fp8(
            up, f"{prefix}.{idx}.up_proj.weight", try_load
        )
        expert_tensors.append(torch.cat([gate, up], dim=0))
        idx += 1
      if expert_tensors:
        return torch.stack(expert_tensors, dim=0)

    if param_name.endswith(".mlp.experts.down_proj"):
      prefix = param_name[: -len(".down_proj")]
      expert_tensors = []
      idx = 0
      while True:
        down = try_load(f"{prefix}.{idx}.down_proj.weight")
        if down is None:
          break
        down = self._maybe_dequantize_fp8(
            down, f"{prefix}.{idx}.down_proj.weight", try_load
        )
        expert_tensors.append(down)
        idx += 1
      if expert_tensors:
        return torch.stack(expert_tensors, dim=0)

    return None


_prequant_export.register()
