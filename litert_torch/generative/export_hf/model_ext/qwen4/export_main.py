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
"""`export_hf` entry point for Qwen4 / Qwen4-Exp checkpoints.

Wraps `litert_torch.generative.export_hf.export.export` with the Qwen4
extension registered, recipe aliases (`--recipe`) and large-model defaults
(Converter V2 with `--delete_in_memory_params`, `--experimental_use_fp16=true`
for float16 KV & GPU activations; pass `--noexperimental_use_fp16` for float32
activations).
"""

from collections.abc import Sequence
import json
import os
from typing import Any

from absl import app
from absl import flags
from litert_torch.generative.export_hf import export as litert_torch_export
from litert_torch.generative.export_hf.core import quantization_layer
from litert_torch.generative.export_hf.model_ext.qwen4 import extension as qwen4_extension
from litert_torch.generative.export_hf.model_ext.qwen4 import presets as qwen4_presets


def _define_cli_flags() -> dict[str, flags.FlagHolder[Any]]:
  """Registers CLI flags only when invoked as a standalone binary."""
  return {
      "preset": flags.DEFINE_string(
          "preset",
          "",
          "Optional built-in export preset (see --list_presets). Explicit CLI"
          " flags override preset values.",
      ),
      "list_presets": flags.DEFINE_bool(
          "list_presets",
          False,
          "Print built-in --preset configurations and exit.",
      ),
      "model_dir": flags.DEFINE_string(
          "model_dir",
          "",
          "HuggingFace repo ID or local Qwen4-Exp checkpoint directory.",
      ),
      "output_dir": flags.DEFINE_string(
          "output_dir",
          "",
          "Output directory for the exported `.litertlm` bundle.",
      ),
      "target": flags.DEFINE_string(
          "target",
          "cpu_gpu",
          "Hardware target preset ('cpu_gpu', 'npu', 'npu:qualcomm', etc.).",
      ),
      "recipe": flags.DEFINE_string(
          "recipe",
          "i8h4",
          "Quantization recipe alias ('cw_b32_moe', 'cw_h256_moe',"
          " 'cw_h256_moe_ultra', 'm48h4_moe', 'm48h8_moe', 'i8h4', 'wi8_all',"
          " 'wi4b32', 'int8', 'fp32') or JSON path; comma-separate entries to"
          " apply several quantization passes.",
      ),
      "cache_length": flags.DEFINE_integer(
          "cache_length",
          0,
          "KV cache capacity (0 inherits 32771 32K dynamic cache on cpu_gpu).",
      ),
      "max_num_tokens": flags.DEFINE_integer(
          "max_num_tokens",
          0,
          "Optional LlmMetadata.max_num_tokens override (0 inherits 4096).",
      ),
      "prefill_lengths": flags.DEFINE_string(
          "prefill_lengths",
          "",
          "Comma-separated prefill bucket lengths (empty inherits 128,1024).",
      ),
      "externalize_embedder": flags.DEFINE_bool(
          "externalize_embedder",
          None,
          "Whether to export token embeddings as a separate TFLite model.",
      ),
      "split_cache": flags.DEFINE_bool(
          "split_cache",
          None,
          "Whether to export NPU-friendly split-cache signatures.",
      ),
      "enable_qsa_indexer": flags.DEFINE_bool(
          "enable_qsa_indexer",
          None,
          "Whether to emit fixed-cache QSA indexer state buffers (default"
          " False on 32K dynamic cache).",
      ),
      "use_qsa_composites": flags.DEFINE_bool(
          "use_qsa_composites",
          None,
          "Whether to emit `odml.qsa_indexer_update` and"
          " `odml.sparse_sdpa_transposed` composites (default False, True"
          " for PLE models and with --qsa_dynamic_blocks).",
      ),
      "qsa_dynamic_blocks": flags.DEFINE_integer(
          "qsa_dynamic_blocks",
          0,
          "Prime number of QSA blocks P. Exports a QSA cache of"
          " P * indexer_compress_ratio tokens that LiteRT-LM resizes to"
          " --max_num_tokens at load time (0 keeps a fixed cache).",
      ),
      "use_hc_composites": flags.DEFINE_bool(
          "use_hc_composites",
          None,
          "Whether to emit fused `odml.hc_*` hyper-connection composites on"
          " flat `[B, S, hc * D]` streams (needs the ML Drift HC kernels).",
      ),
      "fuse_hc_down_inject": flags.DEFINE_bool(
          "fuse_hc_down_inject",
          None,
          "Whether to fuse the HC down and inject projections into one FC"
          " (defaults to --use_hc_composites).",
      ),
      "use_rotated_linear_composite": flags.DEFINE_bool(
          "use_rotated_linear_composite",
          None,
          "Whether pre-quantized rotated linear layers emit"
          " `odml.rotated_linear` composites (default False).",
      ),
      "kv_scales_json": flags.DEFINE_string(
          "kv_scales_json",
          "",
          "Optional path to QSA INT8 KV calibration JSON (from"
          " `calibrate_qsa_kv_int8`) or v1 static `kv_cache` config to emit"
          " symmetric per-tensor INT8 KV caches natively during V2 export.",
      ),
      "kv_percentile": flags.DEFINE_enum(
          "kv_percentile",
          "p99_99",
          ["p99_99", "p99_9", "mse", "max"],
          "Statistic to select when reading `activation_stats` from"
          " `--kv_scales_json`.",
      ),
      "use_v2": flags.DEFINE_bool(
          "use_v2",
          True,
          "Whether to use Converter V2 meta-device streaming.",
      ),
      "delete_in_memory_params": flags.DEFINE_bool(
          "delete_in_memory_params",
          None,
          "Whether to close safetensors mmaps and free host parameters after"
          " V2 serialization (defaults to True when --use_v2 is set).",
      ),
      "model_dtype": flags.DEFINE_string(
          "model_dtype",
          "",
          "Optional tracing/loading dtype ('float32' or 'bfloat16'). Keep"
          " default ('float32') for ML Drift GPU composites.",
      ),
      "experimental_use_fp16": flags.DEFINE_bool(
          "experimental_use_fp16",
          True,
          "Whether to lower deployment activations and KV cache to float16 for"
          " ML Drift GPU (pass --noexperimental_use_fp16 for float32).",
      ),
      "externalize_weights": flags.DEFINE_bool(
          "externalize_weights",
          None,
          "Whether to store TFLite weights in a TFLiteWeights section inside"
          " `.litertlm` (defaults to True on cpu_gpu).",
      ),
      "externalize_moe_weights": flags.DEFINE_bool(
          "externalize_moe_weights",
          False,
          "With externalized weights, also move the quantized expert weights"
          ' and block scales of CUSTOM "moe" ops into TFLiteWeights. CPU'
          " (XNNPACK) only: the ML Drift GPU delegate rejects externalized moe"
          " inputs until its moe parsers accept external buffers.",
      ),
      "pre_flatten_moe_experts": flags.DEFINE_bool(
          "pre_flatten_moe_experts",
          False,
          "If True, load V2 MoE experts pre-flattened in the `moe` custom-op"
          " layout during export, which removes the in-graph expert weight"
          " permute and reduces peak host RAM (~2.4x for large MoE models)."
          " Ignored when --split_cache is enabled or the model is not a V2"
          " MoE export.",
      ),
      "export_vision_encoder": flags.DEFINE_bool(
          "export_vision_encoder",
          False,
          "Whether to export multimodal `vision_encoder` & `vision_adapter`"
          " TFLite.",
      ),
      "vision_image_size": flags.DEFINE_integer(
          "vision_image_size",
          768,
          "Static square NHWC image resolution when --export_vision_encoder is"
          " True.",
      ),
      "vision_temporal_inputs": flags.DEFINE_bool(
          "vision_temporal_inputs",
          True,
          "Whether every `vision_<N>` encoder signature takes a second"
          " `images_t1` frame input (the checkpoint's"
          " `temporal_patch_size == 2`): video frame pairs are encoded exactly,"
          " and still images pass the same frame twice. Needs a LiteRT-LM"
          " runtime that fills `images_t1`; pass --novision_temporal_inputs for"
          " the legacy single-frame (still images only) encoder.",
      ),
      "export_verifier": flags.DEFINE_bool(
          "export_verifier",
          False,
          "Whether to emit a multi-token 'verify' signature next to"
          " prefill/decode for draft verification.",
      ),
      "export_mtp_drafter": flags.DEFINE_bool(
          "export_mtp_drafter",
          False,
          "Whether to export `TF_LITE_MTP_DRAFTER` alongside verify(W=4) and"
          " externalized embedder.",
      ),
      "mtp_verifier_step": flags.DEFINE_integer(
          "mtp_verifier_step",
          4,
          "Sequence width W = K + 1 for the exported 'verify' signature when"
          " --export_verifier is True.",
      ),
      "emit_mtp_hidden": flags.DEFINE_bool(
          "emit_mtp_hidden",
          False,
          "Whether prefill/decode/verify emit `mtp_hidden` = the"
          " pre-final-mixer HC multi-stream `[1, S, hc_count * D]` consumed by"
          " the official Qwen4 MTP drafter.",
      ),
      "verify_extra_widths": flags.DEFINE_string(
          "verify_extra_widths",
          "",
          "Comma-separated extra verify widths (e.g. `2,3`), exported as"
          " `verify_<W>` next to `verify` (width --mtp_verifier_step).",
      ),
      "emit_verify_step_states": flags.DEFINE_bool(
          "emit_verify_step_states",
          False,
          "Whether verify(W) emits `vstep_*` rolling states (GDN conv /"
          " recurrent, PLE n-gram / conv) after every row so the runtime can"
          " select the accepted state instead of replaying decode steps.",
      ),
      "default_reasoning_effort": flags.DEFINE_string(
          "default_reasoning_effort",
          "high",
          "Default reasoning_effort ('xhigh', 'high', 'low', or 'off') in the"
          " exported Qwen4 chat template.",
      ),
      "ple_lookup_on_cpu": flags.DEFINE_bool(
          "ple_lookup_on_cpu",
          False,
          "PLE models: move the n-gram hash and the large `ngram_embedding`"
          " table gather from the decoder into the CPU `per_layer_embedder`"
          " (input: int32 token window [B, ngram_size]; output: [B, 1,"
          " num_ple_layers, ple_embed_dim]), so GPU backends never upload the"
          " table. Needs a LiteRT-LM runtime with n-gram embedder support.",
      ),
      "keep_temporary_files": flags.DEFINE_bool(
          "keep_temporary_files",
          False,
          "Whether to retain intermediate TFLite/tokenizer work files.",
      ),
      "ple_export_rows": flags.DEFINE_integer(
          "ple_export_rows",
          0,
          "Low-memory PLE export: keep only the first N rows of each PLE"
          " n-gram embedding table (0 exports the full table). The bundle is"
          " INCOMPLETE until `splice_ple` splices the full quantized table"
          " back; set N to the row count of checkpoint PLE shard 0. Implies"
          " --keep_temporary_files (see README.md).",
      ),
      "dry_run": flags.DEFINE_bool(
          "dry_run",
          False,
          "Resolve and print the `ExportPlan` without running model"
          " conversion.",
      ),
  }


_CLI_FLAGS: dict[str, flags.FlagHolder[Any]] = {}


def _extension_file_path() -> str:
  ext_file = qwen4_extension.__file__
  if ext_file is None:
    raise RuntimeError("qwen4_extension.__file__ is unexpectedly None.")
  return os.path.abspath(ext_file)


# Aliases for recipes that insert float32 Hadamard rotation matrices
# (`DECOMPOSED_HADAMARD_ROTATION`), mapped to their recipe file. They resolve to
# two passes: the recipe, then `dynamic_wi8_afp32`, which only quantizes the
# inserted rotation matrices since everything else is quantized in pass 1.
_ROTATION_ALIAS_TO_FILE = {
    "cw_h256_moe": "recipe_35b_moe_cw_h256.json",
    "cw_h256_moe_ultra": "recipe_35b_moe_cw_h256_ultra.json",
}
_ROTATION_MATRIX_PASS = "dynamic_wi8_afp32"


def resolve_recipe(recipe_spec: str) -> str | None:
  """Resolves recipe aliases or paths to a `quantization_recipe` argument.

  A comma-separated `recipe_spec` resolves each entry and returns them
  comma-separated; `export_hf` applies them as consecutive quantization passes.

  Args:
    recipe_spec: A recipe alias, a `litert_quantizer` recipe name or a JSON
      path, or a comma-separated list of them.

  Returns:
    The `quantization_recipe` argument, or None to disable quantization.

  Raises:
    FileNotFoundError: If an alias points to a missing recipe file.
    ValueError: If a comma-separated entry disables quantization.
  """
  specs = recipe_spec.split(",")
  if len(specs) == 1:
    return _resolve_single_recipe(recipe_spec)
  resolved = []
  for spec in specs:
    recipe = _resolve_single_recipe(spec)
    if recipe is None:
      raise ValueError(
          f"Multi-pass recipe {recipe_spec!r} cannot contain 'fp32', 'none' or"
          " empty entries."
      )
    for part in recipe.split(","):
      if not resolved or resolved[-1] != part:
        resolved.append(part)
  return ",".join(resolved)


def _resolve_single_recipe(recipe_spec: str) -> str | None:
  """Resolves one recipe alias or path to a `quantization_recipe` argument."""
  cleaned = recipe_spec.strip()
  lowered = cleaned.lower()
  recipes_dir = os.path.join(os.path.dirname(_extension_file_path()), "recipes")
  alias_to_file = {
      "i8h4": "recipe_i8h4.json",
      "m48h4_moe": "recipe_m48h4_moe.json",
      "m48h8_moe": "recipe_m48h8_moe.json",
      "cw_b32_moe": "recipe_35b_moe_cw_b32.json",
      "wi8_all": "recipe_wi8_all.json",
  }
  if lowered in alias_to_file:
    candidate = os.path.join(recipes_dir, alias_to_file[lowered])
    if not os.path.isfile(candidate):
      raise FileNotFoundError(f"Recipe file not found: {candidate}")
    return candidate
  if lowered in _ROTATION_ALIAS_TO_FILE:
    candidate = os.path.join(recipes_dir, _ROTATION_ALIAS_TO_FILE[lowered])
    if not os.path.isfile(candidate):
      raise FileNotFoundError(f"Recipe file not found: {candidate}")
    return f"{candidate},{_ROTATION_MATRIX_PASS}"
  if lowered in ("wi4b32", "int4"):
    return "dynamic_wi4b32_afp32"
  if lowered == "int8":
    return "dynamic_wi8_afp32"
  if lowered in ("fp32", "none", ""):
    return None
  if os.path.isfile(cleaned):
    return os.path.abspath(cleaned)
  return cleaned


def parse_prefill_lengths(spec: str) -> list[int]:
  """Parses comma-separated integer prefill lengths."""
  lengths = [int(part.strip()) for part in spec.split(",") if part.strip()]
  if not lengths:
    raise ValueError("--prefill_lengths must specify at least one integer.")
  return lengths


def _is_prequant_checkpoint(model_dir: str) -> bool:
  """Returns whether a local `model_dir` is a supported pre-quantized ckpt."""
  if not model_dir or not os.path.isdir(model_dir):
    return False
  cfg_path = os.path.join(model_dir, "config.json")
  if not os.path.isfile(cfg_path):
    return False
  try:
    with open(cfg_path, "r", encoding="utf-8") as f:
      cfg = json.load(f)
  except (OSError, json.JSONDecodeError):
    return False
  if not isinstance(cfg, dict):
    return False
  qcfg = cfg.get("quantization_config")
  if not qcfg:
    text_cfg = cfg.get("text_config")
    qcfg = (
        text_cfg.get("quantization_config")
        if isinstance(text_cfg, dict)
        else None
    )
  if not isinstance(qcfg, dict) or not qcfg:
    return False
  if quantization_layer.is_supported_quantization_config(qcfg):
    return True
  return qcfg.get("quant_method") == "litert_quant"


def build_export_kwargs(
    flag_values: dict[str, Any],
    present_flags: set[str] | None = None,
) -> dict[str, Any]:
  """Builds `export()` kwargs from CLI flag values, applying `--preset`."""
  present = set(present_flags or ())
  merged = dict(flag_values)
  preset_name = str(merged.get("preset") or "").strip()
  preset_keys: set[str] = set()
  if preset_name:
    preset = qwen4_presets.resolve_preset(preset_name)
    for key, val in preset.flag_overrides.items():
      if key not in present:
        merged[key] = val
        preset_keys.add(key)

  model_dir = str(merged.get("model_dir") or "")
  recipe_explicit = "recipe" in present
  if not recipe_explicit and _is_prequant_checkpoint(model_dir):
    quant_recipe = None
  else:
    quant_recipe = resolve_recipe(str(merged.get("recipe") or ""))
  prefill_spec = str(merged.get("prefill_lengths") or "").strip()
  prefill_lengths = (
      parse_prefill_lengths(prefill_spec) if prefill_spec else None
  )
  cache_len_val = int(merged.get("cache_length") or 0)
  cache_length = cache_len_val if cache_len_val > 0 else None
  max_tokens_val = int(merged.get("max_num_tokens") or 0)
  max_tokens_override = max_tokens_val if max_tokens_val > 0 else None
  use_v2 = bool(merged.get("use_v2", True))
  delete_params_flag = merged.get("delete_in_memory_params")
  delete_in_memory_params = (
      bool(use_v2) if delete_params_flag is None else bool(delete_params_flag)
  )
  model_dtype_raw = str(merged.get("model_dtype") or "").strip()
  model_dtype = model_dtype_raw or None
  experimental_use_fp16 = bool(merged.get("experimental_use_fp16", True))
  if (
      model_dtype is not None
      and model_dtype.lower() in ("bfloat16", "bf16")
      and "experimental_use_fp16" not in present
      and "experimental_use_fp16" not in preset_keys
  ):
    experimental_use_fp16 = False

  export_kwargs: dict[str, Any] = dict(
      model=merged.get("model_dir", ""),
      output_dir=merged.get("output_dir") or None,
      target=merged.get("target", "cpu_gpu"),
      dry_run=bool(merged.get("dry_run", False)),
      cache_length=cache_length,
      llm_metadata_max_num_tokens_override=max_tokens_override,
      prefill_lengths=prefill_lengths,
      quantization_recipe=quant_recipe,
      externalize_embedder=merged.get("externalize_embedder"),
      externalize_weights=merged.get("externalize_weights"),
      split_cache=merged.get("split_cache"),
      use_v2=use_v2,
      delete_in_memory_params=delete_in_memory_params,
      model_dtype=model_dtype,
      experimental_use_fp16=experimental_use_fp16,
      keep_temporary_files=bool(merged.get("keep_temporary_files", False)),
      extension_modules=[qwen4_extension.__name__],
  )
  if merged.get("externalize_moe_weights"):
    export_kwargs["externalize_moe_weights"] = True
  if merged.get("pre_flatten_moe_experts"):
    export_kwargs["pre_flatten_moe_experts"] = True
  if merged.get("enable_qsa_indexer") is not None:
    export_kwargs["enable_qsa_indexer"] = merged["enable_qsa_indexer"]
  if merged.get("use_qsa_composites") is not None:
    export_kwargs["use_qsa_composites"] = merged["use_qsa_composites"]
  if int(merged.get("qsa_dynamic_blocks") or 0) > 0:
    export_kwargs["qsa_dynamic_blocks"] = int(merged["qsa_dynamic_blocks"])
  for hc_flag in ("use_hc_composites", "fuse_hc_down_inject"):
    if merged.get(hc_flag) is not None:
      export_kwargs[hc_flag] = merged[hc_flag]
  if merged.get("use_rotated_linear_composite") is not None:
    export_kwargs["use_rotated_linear_composite"] = bool(
        merged["use_rotated_linear_composite"]
    )
  kv_scales_json = str(merged.get("kv_scales_json") or "").strip()
  if kv_scales_json:
    export_kwargs["kv_scales_json"] = kv_scales_json
    export_kwargs["kv_percentile"] = str(
        merged.get("kv_percentile") or "p99_99"
    ).strip()
  effort_val = str(merged.get("default_reasoning_effort") or "").strip()
  if effort_val:
    allowed_efforts = qwen4_extension.qwen4_metadata.QWEN4_REASONING_EFFORTS
    if effort_val not in allowed_efforts:
      raise ValueError(
          f"Unsupported --default_reasoning_effort {effort_val!r}; expected"
          f" one of {allowed_efforts}."
      )
    export_kwargs["default_reasoning_effort"] = effort_val
  if merged.get("export_vision_encoder"):
    raw_vision_size = merged.get("vision_image_size")
    vision_size = 768 if raw_vision_size is None else int(raw_vision_size)
    if vision_size < 1:
      raise app.UsageError("--vision_image_size must be >= 1.")
    export_kwargs["task"] = "image_text_to_text"
    export_kwargs["export_vision_encoder"] = True
    export_kwargs["vision_image_size"] = vision_size
    if merged.get("vision_temporal_inputs") is not None:
      export_kwargs["vision_temporal_inputs"] = bool(
          merged["vision_temporal_inputs"]
      )
  if merged.get("export_verifier") or merged.get("export_mtp_drafter"):
    raw_verify_width = merged.get("mtp_verifier_step")
    verify_width = 4 if raw_verify_width is None else int(raw_verify_width)
    if verify_width < 1:
      raise app.UsageError("--mtp_verifier_step must be >= 1.")
    export_kwargs["assistant_model"] = "dummy"
    export_kwargs["mtp_verifier_step"] = verify_width
  if merged.get("ple_lookup_on_cpu"):
    ext_emb = merged.get("externalize_embedder")
    if ext_emb is not None and not ext_emb:
      raise app.UsageError(
          "--ple_lookup_on_cpu requires --externalize_embedder=true."
      )
    export_kwargs["ple_lookup_on_cpu"] = True
    export_kwargs["externalize_embedder"] = True
  if merged.get("export_mtp_drafter"):
    export_kwargs["export_mtp_drafter"] = True
    export_kwargs["externalize_embedder"] = True
  has_verifier = bool(
      merged.get("export_verifier") or merged.get("export_mtp_drafter")
  )
  extra_widths = str(merged.get("verify_extra_widths") or "").strip()
  if merged.get("emit_verify_step_states") and not has_verifier:
    raise app.UsageError(
        "--emit_verify_step_states requires --export_verifier or"
        " --export_mtp_drafter."
    )
  if extra_widths and not has_verifier:
    raise app.UsageError(
        "--verify_extra_widths requires --export_verifier or"
        " --export_mtp_drafter."
    )
  if merged.get("split_cache") and (
      merged.get("emit_mtp_hidden") or merged.get("emit_verify_step_states")
  ):
    raise app.UsageError(
        "--emit_mtp_hidden and --emit_verify_step_states are not supported"
        " with --split_cache."
    )
  for side_flag in (
      "emit_mtp_hidden",
      "emit_verify_step_states",
  ):
    if merged.get(side_flag):
      export_kwargs[side_flag] = True
  if extra_widths:
    export_kwargs["verify_extra_widths"] = tuple(
        int(x) for x in extra_widths.split(",") if x.strip()
    )
  ple_export_rows = int(merged.get("ple_export_rows") or 0)
  if ple_export_rows < 0:
    raise app.UsageError("--ple_export_rows must be >= 0.")
  if ple_export_rows > 0:
    export_kwargs["ple_export_rows"] = ple_export_rows
    # `splice_ple` reads `model_quantized.tflite` and the metadata files.
    export_kwargs["keep_temporary_files"] = True
  if not recipe_explicit and quant_recipe is not None:
    export_kwargs["auto_skip_prequant_recipe"] = True
  return export_kwargs


def main(argv: Sequence[str]) -> None:
  if len(argv) > 1:
    raise app.UsageError(f"Unexpected positional arguments: {argv[1:]}")
  if _CLI_FLAGS["list_presets"].value:
    print(qwen4_presets.format_presets_table())
    return

  flag_values = {name: holder.value for name, holder in _CLI_FLAGS.items()}
  present_flags = {
      name for name, holder in _CLI_FLAGS.items() if holder.present
  }
  export_kwargs = build_export_kwargs(flag_values, present_flags)
  if not export_kwargs["model"]:
    raise app.UsageError("--model_dir is required.")
  if not _CLI_FLAGS["dry_run"].value and not export_kwargs["output_dir"]:
    raise app.UsageError("--output_dir is required unless --dry_run is set.")
  plan = litert_torch_export.export(**export_kwargs)
  if _CLI_FLAGS["dry_run"].value:
    print(plan)


if __name__ == "__main__":
  _CLI_FLAGS.update(_define_cli_flags())
  app.run(main)
