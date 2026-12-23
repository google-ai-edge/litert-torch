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
r"""One-command end-to-end exporter for the Qwen4-35B-A3B Day-0 RC bundle.

Chains all four stages in separate subprocesses (reclaiming host RAM between
stages) to reproduce the shipped `qwen4-35b-a3b.litertlm` bundle:

  1. Offline pre-quantization (`:quantize_safetensor --recipe_mode=rc_b32`)
     — skipped when `--prequant_dir` is provided.
  2. Per-layer QSA INT8 KV calibration (`:calibrate_qsa_kv_int8`) — skipped
     when `--kv_scales_json` is provided or `--skip_int8_kv` is set.
  3. Zero-copy Converter V2 export (`:export_main --preset=... --recipe=none`)
     — skipped when `--export_dir` is provided.
  4. Streaming INT8 QSA KV patch + `.litertlm` repack (`:patch_int8_kv_cache`)
     — skipped when `--skip_int8_kv` is set or native INT8 KV is used.

With `--export_mtp`, step 3 also exports the multi-width `verify*` signatures,
`mtp_hidden` and per-row verify states consumed by the official Qwen4 MTP
speculative drafter, an extra `export_mtp_drafter` step (`:export_mtp35b_main`)
writes `mtp_drafter.tflite` into the export directory, and the repack step
bundles it as the `tf_lite_mtp_drafter` section (using `--repack_only=true`
when KV patching is not needed).

Usage:
  python -m litert_torch.generative.export_hf.model_ext.qwen4.export \
    --model_dir=/path/to/Qwen4-35B-A3B \
    --output_dir=/path/to/out_dir
"""

from collections.abc import Callable, Sequence
import dataclasses
import importlib.util
import os
import shlex
import shutil
import subprocess
import sys
import time
from typing import Any

from absl import app
from absl import flags
from absl import logging

_PKG_SUBDIR = os.path.join(
    "third_party",
    "py",
    "litert_torch",
    "generative",
    "export_hf",
    "model_ext",
    "qwen4",
)
_OSS_MODULE_PREFIX = "litert_torch.generative.export_hf.model_ext.qwen4"
_DEFAULT_MTP_QUANT_RECIPE = "recipes/recipe_mtp35b_wi8_e4_h4.json"
_MTP_DRAFTER_TFLITE = "mtp_drafter.tflite"

_CLI_FLAGS: dict[str, flags.FlagHolder[Any]] = {}


def _define_cli_flags() -> dict[str, flags.FlagHolder[Any]]:
  """Registers CLI flags only when invoked as a standalone binary."""
  return {
      "model_dir": flags.DEFINE_string(
          "model_dir",
          "",
          "Source float/BF16 HuggingFace Qwen4 checkpoint directory.",
      ),
      "output_dir": flags.DEFINE_string(
          "output_dir",
          "",
          "Final output directory for the exported `model.litertlm` bundle.",
      ),
      "work_dir": flags.DEFINE_string(
          "work_dir",
          "",
          "Scratch directory for intermediate prequant/export/calibration"
          " artifacts (defaults to `<output_dir>/_rc_work`).",
      ),
      "preset": flags.DEFINE_string(
          "preset",
          "35b_moe_vl_ple_qsa1m_rc",
          "Built-in `export_main` preset name.",
      ),
      "recipe_mode": flags.DEFINE_enum(
          "recipe_mode",
          "rc_b32",
          ["rc_b32", "rc_h256", "cw_b32"],
          "Pre-quantization recipe mode passed to `quantize_safetensor`.",
      ),
      "prequant_dir": flags.DEFINE_string(
          "prequant_dir",
          "",
          "Existing pre-quantized checkpoint directory; skips step 1 when set.",
      ),
      "kv_scales_json": flags.DEFINE_string(
          "kv_scales_json",
          "",
          "Existing QSA INT8 KV calibration JSON; skips step 2 when set.",
      ),
      "export_dir": flags.DEFINE_string(
          "export_dir",
          "",
          "Existing `export_main --keep_temporary_files` directory; skips step"
          " 3 when set (with `--export_mtp`, it must have been exported with"
          " the MTP verify flags).",
      ),
      "skip_int8_kv": flags.DEFINE_bool(
          "skip_int8_kv",
          False,
          "Skip INT8 QSA KV calibration and patching (emit FP16 KV bundle"
          " directly to `--output_dir`).",
      ),
      "use_kv_patcher": flags.DEFINE_bool(
          "use_kv_patcher",
          False,
          "If True, export FP16 KV and apply post-conversion"
          " `patch_int8_kv_cache` instead of emitting symmetric INT8 QSA KV"
          " caches natively in `export_main`.",
      ),
      "kv_calibration_mode": flags.DEFINE_enum(
          "kv_calibration_mode",
          "high_accuracy",
          ["fast", "standard", "high_accuracy"],
          "Calibration prompt coverage mode passed to `calibrate_qsa_kv_int8`.",
      ),
      "kv_percentile": flags.DEFINE_enum(
          "kv_percentile",
          "p99_99",
          ["p99_99", "p99_9", "mse", "max"],
          "Percentile statistic used for INT8 QSA KV scale calibration and"
          " patching.",
      ),
      "prequant_jobs": flags.DEFINE_integer(
          "prequant_jobs",
          16,
          "Number of parallel worker processes for `quantize_safetensor`.",
          lower_bound=1,
      ),
      "calibration_threads": flags.DEFINE_integer(
          "calibration_threads",
          32,
          "CPU worker threads for `calibrate_qsa_kv_int8`.",
          lower_bound=1,
      ),
      "keep_work_dir": flags.DEFINE_bool(
          "keep_work_dir",
          False,
          "Keep the auto-created `<output_dir>/_rc_work` directory after"
          " completion.",
      ),
      "dry_run": flags.DEFINE_bool(
          "dry_run",
          False,
          "Print the planned commands for each stage without executing them.",
      ),
      "export_mtp": flags.DEFINE_bool(
          "export_mtp",
          False,
          "Also export the official Qwen4 MTP speculative drafter (verify"
          " signatures with `mtp_hidden` / per-row verify states in the main"
          " model, plus a `tf_lite_mtp_drafter` section built from"
          " `--model_dir`'s `mtp.*` weights).",
      ),
      "mtp_quant_recipe": flags.DEFINE_string(
          "mtp_quant_recipe",
          "",
          "`litert_quantizer` JSON recipe for the MTP drafter (defaults to the"
          f" packaged `{_DEFAULT_MTP_QUANT_RECIPE}`).",
      ),
      "mtp_verify_widths": flags.DEFINE_string(
          "mtp_verify_widths",
          "2,3",
          "Comma-separated extra verify widths exported as `verify_<W>` next to"
          " `verify` (width `--mtp_verifier_step`) when `--export_mtp` is set.",
      ),
      "mtp_verifier_step": flags.DEFINE_integer(
          "mtp_verifier_step",
          4,
          "Width W = K + 1 of the main `verify` signature and rows of the"
          " drafter's `mtp_prime` signature when `--export_mtp` is set.",
          lower_bound=2,
      ),
  }


@dataclasses.dataclass(frozen=True)
class PipelineStep:
  """One subprocess step in the RC export pipeline."""

  name: str
  argv: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class PipelineConfig:
  """Resolved configuration for `export`."""

  model_dir: str
  output_dir: str
  work_dir: str
  auto_work_dir: bool
  preset: str = "35b_moe_vl_ple_qsa1m_rc"
  recipe_mode: str = "rc_b32"
  prequant_dir: str = ""
  kv_scales_json: str = ""
  export_dir: str = ""
  skip_int8_kv: bool = False
  use_kv_patcher: bool = False
  kv_calibration_mode: str = "high_accuracy"
  kv_percentile: str = "p99_99"
  prequant_jobs: int = 16
  calibration_threads: int = 32
  keep_work_dir: bool = False
  dry_run: bool = False
  export_mtp: bool = False
  mtp_quant_recipe: str = ""
  mtp_verify_widths: str = "2,3"
  mtp_verifier_step: int = 4


def _runfiles_candidates(rel_path: str) -> list[str]:
  """Returns candidate paths of a package-relative file or executable."""
  candidates = [
      os.path.join(os.path.dirname(os.path.abspath(__file__)), rel_path),
  ]
  roots: list[str] = []
  for env_var in ("RUNFILES_DIR", "TEST_SRCDIR"):
    root = os.environ.get(env_var)
    if root:
      roots.append(root)
  if sys.argv and sys.argv[0]:
    roots.append(f"{os.path.abspath(sys.argv[0])}.runfiles")
  for root in roots:
    candidates.append(os.path.join(root, _PKG_SUBDIR, rel_path))
    if os.path.isdir(root):
      try:
        for entry in sorted(os.listdir(root)):
          sub = os.path.join(root, entry, _PKG_SUBDIR, rel_path)
          if os.path.exists(sub):
            candidates.append(sub)
      except OSError:
        pass
  return candidates


def _resolve_tool(tool_name: str) -> tuple[str, ...]:
  """Resolves a sibling executable or falls back to `python -m`."""
  for path in _runfiles_candidates(tool_name):
    if os.path.isfile(path) and os.access(path, os.X_OK):
      return (path,)
  if not sys.executable:
    raise FileNotFoundError(
        f"Could not locate executable for Qwen4 export tool {tool_name!r} and"
        " `sys.executable` is empty so `python -m` fallback is unavailable."
    )
  module_name = f"{_OSS_MODULE_PREFIX}.{tool_name}"
  if importlib.util.find_spec(module_name) is None:
    hint = (
        " For OSS exports, use native INT8 KV emission (default without"
        " --use_kv_patcher / --export_dir / --export_mtp) or pass"
        " --skip_int8_kv."
        if tool_name == "patch_int8_kv_cache"
        else ""
    )
    raise ModuleNotFoundError(
        f"Required Qwen4 export tool {tool_name!r} ({module_name}) is not"
        f" available in this installation.{hint}"
    )
  return (sys.executable, "-m", module_name)


def resolve_tool_binary(tool_name: str) -> tuple[str, ...]:
  """Resolves a sibling executable or falls back to `python -m`."""
  return _resolve_tool(tool_name)


def _as_tool_argv(resolved: str | Sequence[str]) -> tuple[str, ...]:
  """Normalizes a resolver result (single path or argv tuple) to a tuple."""
  if isinstance(resolved, str):
    return (resolved,)
  return tuple(resolved)


def _resolve_data_file(rel_path: str) -> str:
  """Resolves a package-relative data file via `__file__` or runfiles."""
  candidates = _runfiles_candidates(rel_path)
  for path in candidates:
    if os.path.isfile(path):
      return path
  raise FileNotFoundError(
      f"Could not locate data file {rel_path!r}; searched: {candidates}"
  )


def resolve_data_file(rel_path: str) -> str:
  """Resolves a package-relative data file via `__file__` or runfiles."""
  return _resolve_data_file(rel_path)


def parse_verify_widths(widths: str, verifier_step: int) -> tuple[int, ...]:
  """Parses and validates `--mtp_verify_widths` against `verifier_step`."""
  try:
    parsed = tuple(int(w) for w in widths.split(",") if w.strip())
  except ValueError as e:
    raise ValueError(
        f"--mtp_verify_widths must be comma-separated integers, got {widths!r}."
    ) from e
  for w in parsed:
    if w < 2 or w == verifier_step:
      raise ValueError(
          "--mtp_verify_widths entries must be >= 2 and differ from"
          f" --mtp_verifier_step={verifier_step}, got {widths!r}."
      )
  if len(set(parsed)) != len(parsed):
    raise ValueError(f"--mtp_verify_widths has duplicates: {widths!r}.")
  return parsed


def build_pipeline_steps(
    config: PipelineConfig,
    tool_resolver: Callable[[str], str | Sequence[str]] = resolve_tool_binary,
    data_resolver: Callable[[str], str] = resolve_data_file,
) -> list[PipelineStep]:
  """Builds the ordered list of subprocess steps for `config`."""
  if not config.preset.strip():
    raise ValueError("--preset must be non-empty.")
  if config.export_dir and config.skip_int8_kv and not config.export_mtp:
    raise ValueError(
        "--export_dir cannot be combined with --skip_int8_kv (no stages to"
        " run)."
    )
  verify_widths: tuple[int, ...] = ()
  if config.export_mtp:
    if config.mtp_verifier_step < 2:
      raise ValueError("--mtp_verifier_step must be >= 2.")
    verify_widths = parse_verify_widths(
        config.mtp_verify_widths, config.mtp_verifier_step
    )
  output_dir = os.path.abspath(config.output_dir)
  work_dir = os.path.abspath(config.work_dir)

  steps: list[PipelineStep] = []

  if config.prequant_dir:
    prequant_dir = os.path.abspath(config.prequant_dir)
  elif config.export_dir:
    prequant_dir = ""
  else:
    prequant_dir = os.path.join(work_dir, f"prequant_{config.recipe_mode}")
    steps.append(
        PipelineStep(
            name="prequant",
            argv=(
                *_as_tool_argv(tool_resolver("quantize_safetensor")),
                f"--source_dir={config.model_dir}",
                f"--output_dir={prequant_dir}",
                f"--recipe_mode={config.recipe_mode}",
                f"--jobs={config.prequant_jobs}",
            ),
        )
    )

  if config.export_dir and config.export_mtp:
    use_patcher = (not config.skip_int8_kv) and (
        config.use_kv_patcher or bool(config.kv_scales_json)
    )
  else:
    use_patcher = (not config.skip_int8_kv) and (
        config.use_kv_patcher or bool(config.export_dir)
    )
  use_native_int8_kv = (
      (not config.skip_int8_kv)
      and (not use_patcher)
      and (not config.export_dir)
  )
  needs_kv_scales = use_patcher or use_native_int8_kv
  needs_repack = use_patcher or config.export_mtp

  kv_scales_json = ""
  if needs_kv_scales:
    if config.kv_scales_json:
      kv_scales_json = os.path.abspath(config.kv_scales_json)
    else:
      kv_scales_json = os.path.join(
          work_dir,
          f"qsa_kv_scales_{config.kv_calibration_mode}_{config.kv_percentile}.json",
      )
      steps.append(
          PipelineStep(
              name="calibrate_qsa_kv_int8",
              argv=(
                  *_as_tool_argv(tool_resolver("calibrate_qsa_kv_int8")),
                  f"--model_dir={config.model_dir}",
                  f"--output_json={kv_scales_json}",
                  f"--mode={config.kv_calibration_mode}",
                  f"--percentile={config.kv_percentile}",
                  f"--num_threads={config.calibration_threads}",
              ),
          )
      )

  if config.export_dir:
    export_dir = os.path.abspath(config.export_dir)
  else:
    if needs_repack:
      export_dir = os.path.join(
          work_dir, "export_fp16kv" if use_patcher else "export_stage"
      )
    else:
      export_dir = output_dir
    export_argv = [
        *_as_tool_argv(tool_resolver("export_main")),
        f"--preset={config.preset}",
        f"--model_dir={prequant_dir}",
        "--recipe=none",
        f"--output_dir={export_dir}",
    ]
    if use_native_int8_kv:
      export_argv.extend([
          f"--kv_scales_json={kv_scales_json}",
          f"--kv_percentile={config.kv_percentile}",
      ])
    if needs_repack:
      export_argv.append("--keep_temporary_files=true")
    if config.export_mtp:
      export_argv.extend([
          "--export_verifier=true",
          f"--mtp_verifier_step={config.mtp_verifier_step}",
          "--emit_mtp_hidden=true",
          "--emit_verify_step_states=true",
      ])
      if verify_widths:
        export_argv.append(
            f"--verify_extra_widths={','.join(str(w) for w in verify_widths)}"
        )
    steps.append(PipelineStep(name="export_main", argv=tuple(export_argv)))

  mtp_drafter_tflite = ""
  if config.export_mtp:
    mtp_drafter_tflite = os.path.join(work_dir, _MTP_DRAFTER_TFLITE)
    mtp_quant_recipe = (
        os.path.abspath(config.mtp_quant_recipe)
        if config.mtp_quant_recipe
        else data_resolver(_DEFAULT_MTP_QUANT_RECIPE)
    )
    steps.append(
        PipelineStep(
            name="export_mtp_drafter",
            argv=(
                *_as_tool_argv(tool_resolver("export_mtp35b_main")),
                f"--model_dir={config.model_dir}",
                f"--output_tflite={mtp_drafter_tflite}",
                f"--quant_recipe={mtp_quant_recipe}",
                f"--prime_rows={config.mtp_verifier_step}",
            ),
        )
    )

  if use_patcher:
    patch_argv = [
        *_as_tool_argv(tool_resolver("patch_int8_kv_cache")),
        f"--export_dir={export_dir}",
        f"--out_dir={output_dir}",
        f"--scales_json={kv_scales_json}",
        f"--percentile={config.kv_percentile}",
    ]
    if mtp_drafter_tflite:
      patch_argv.append(f"--mtp_drafter_tflite={mtp_drafter_tflite}")
    steps.append(
        PipelineStep(name="patch_int8_kv_cache", argv=tuple(patch_argv))
    )
  elif config.export_mtp:
    steps.append(
        PipelineStep(
            name="repack_litertlm",
            argv=(
                *_as_tool_argv(tool_resolver("patch_int8_kv_cache")),
                "--repack_only=true",
                f"--export_dir={export_dir}",
                f"--out_dir={output_dir}",
                f"--mtp_drafter_tflite={mtp_drafter_tflite}",
            ),
        )
    )

  return steps


def run_pipeline(
    config: PipelineConfig,
    tool_resolver: Callable[[str], str | Sequence[str]] = resolve_tool_binary,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    data_resolver: Callable[[str], str] = resolve_data_file,
) -> list[PipelineStep]:
  """Executes (or prints on `--dry_run`) the full RC export pipeline."""
  steps = build_pipeline_steps(
      config, tool_resolver=tool_resolver, data_resolver=data_resolver
  )
  if config.dry_run:
    logging.info("Dry run (%d steps):", len(steps))
    for idx, step in enumerate(steps, start=1):
      print(f"[{idx}/{len(steps)}] {step.name}: {shlex.join(step.argv)}")
    return steps

  os.makedirs(os.path.abspath(config.output_dir), exist_ok=True)
  os.makedirs(os.path.abspath(config.work_dir), exist_ok=True)

  t0 = time.monotonic()
  for idx, step in enumerate(steps, start=1):
    step_t0 = time.monotonic()
    logging.info(
        "[%d/%d] Running %s: %s",
        idx,
        len(steps),
        step.name,
        shlex.join(step.argv),
    )
    runner(list(step.argv), check=True)
    logging.info(
        "[%d/%d] Finished %s in %.1fs.",
        idx,
        len(steps),
        step.name,
        time.monotonic() - step_t0,
    )

  if (
      config.auto_work_dir
      and not config.keep_work_dir
      and os.path.isdir(config.work_dir)
  ):
    logging.info("Cleaning up auto-created work_dir: %s", config.work_dir)
    shutil.rmtree(config.work_dir)

  logging.info(
      "RC export complete in %.1fs -> %s",
      time.monotonic() - t0,
      os.path.join(os.path.abspath(config.output_dir), "model.litertlm"),
  )
  return steps


def main(argv: Sequence[str]) -> None:
  if len(argv) > 1:
    raise app.UsageError(f"Unexpected positional arguments: {argv[1:]}")
  if not _CLI_FLAGS["output_dir"].value:
    raise app.UsageError("--output_dir is required.")
  needs_model_dir = (
      (
          not _CLI_FLAGS["prequant_dir"].value
          and not _CLI_FLAGS["export_dir"].value
      )
      or (
          not _CLI_FLAGS["skip_int8_kv"].value
          and not _CLI_FLAGS["kv_scales_json"].value
      )
      or _CLI_FLAGS["export_mtp"].value
  )
  if needs_model_dir and not _CLI_FLAGS["model_dir"].value:
    raise app.UsageError(
        "--model_dir is required when pre-quantization, calibration, or MTP"
        " export is enabled."
    )
  if _CLI_FLAGS["export_mtp"].value:
    try:
      parse_verify_widths(
          _CLI_FLAGS["mtp_verify_widths"].value,
          _CLI_FLAGS["mtp_verifier_step"].value,
      )
    except ValueError as e:
      raise app.UsageError(str(e)) from e
  output_dir = os.path.abspath(_CLI_FLAGS["output_dir"].value)
  auto_work_dir = not bool(_CLI_FLAGS["work_dir"].value)
  work_dir = (
      os.path.join(output_dir, "_rc_work")
      if auto_work_dir
      else os.path.abspath(_CLI_FLAGS["work_dir"].value)
  )
  config = PipelineConfig(
      model_dir=_CLI_FLAGS["model_dir"].value,
      output_dir=output_dir,
      work_dir=work_dir,
      auto_work_dir=auto_work_dir,
      preset=_CLI_FLAGS["preset"].value,
      recipe_mode=_CLI_FLAGS["recipe_mode"].value,
      prequant_dir=_CLI_FLAGS["prequant_dir"].value,
      kv_scales_json=_CLI_FLAGS["kv_scales_json"].value,
      export_dir=_CLI_FLAGS["export_dir"].value,
      skip_int8_kv=_CLI_FLAGS["skip_int8_kv"].value,
      use_kv_patcher=_CLI_FLAGS["use_kv_patcher"].value,
      kv_calibration_mode=_CLI_FLAGS["kv_calibration_mode"].value,
      kv_percentile=_CLI_FLAGS["kv_percentile"].value,
      prequant_jobs=_CLI_FLAGS["prequant_jobs"].value,
      calibration_threads=_CLI_FLAGS["calibration_threads"].value,
      keep_work_dir=_CLI_FLAGS["keep_work_dir"].value,
      dry_run=_CLI_FLAGS["dry_run"].value,
      export_mtp=_CLI_FLAGS["export_mtp"].value,
      mtp_quant_recipe=_CLI_FLAGS["mtp_quant_recipe"].value,
      mtp_verify_widths=_CLI_FLAGS["mtp_verify_widths"].value,
      mtp_verifier_step=_CLI_FLAGS["mtp_verifier_step"].value,
  )
  run_pipeline(config)


if __name__ == "__main__":
  _CLI_FLAGS.update(_define_cli_flags())
  app.run(main)
