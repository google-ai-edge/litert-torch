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
"""Custom export pipeline runner built on top of `export_hf.export`."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import dataclasses
import os
import shutil
import tempfile
from typing import Any

from litert_torch.generative.export_hf import export as export_hf_export
from litert_torch.generative.export_hf.core import export_lib
from litert_torch.generative.export_hf.core import exportable_module_config
from litert_torch.generative.export_hf.core import litert_lm_builder


def run_custom_export_pipeline(
    model: str,
    output_dir: str | None,
    export_tasks: Sequence[Callable[..., Any]],
    *,
    task: exportable_module_config.ExportTask | str | None = (
        export_hf_export.TASK_AUTO
    ),
    target: str | None = None,
    keep_temporary_files: bool | None = None,
    dry_run: bool = False,
    bundle_litert_lm: bool | None = None,
    include_tokenizer_and_package: bool = True,
    **plan_kwargs: Any,
) -> export_hf_export.ExportPlan:
  """Resolves an `ExportPlan` and runs custom export tasks with temp cleanup.

  Shared runner for custom multi-subgraph model extensions (such as ASR or TTS
  pipelines) that use `export_hf`'s extension discovery and defaults resolution
  but supply a custom model export task before tokenizer export and `.litertlm`
  packaging.

  Args:
    model: HuggingFace repo ID or local checkpoint directory.
    output_dir: Output directory (required when `dry_run=False`).
    export_tasks: Custom export task callables executed via `run_export_tasks`.
    task: Export task name or `ExportTask` enum (defaults to `'auto'`).
    target: Optional hardware target preset (e.g. `'cpu_gpu'`).
    keep_temporary_files: Optional override for whether to keep intermediate
      files in `output_dir`. When `None`, defers to `ModelExtension` / target /
      `ExportableModuleConfig` defaults.
    dry_run: If True, returns the resolved `ExportPlan` without executing tasks.
    bundle_litert_lm: Optional override for whether to bundle into a `.litertlm`
      artifact. When `None`, defers to `ModelExtension` / target /
      `ExportableModuleConfig` defaults.
    include_tokenizer_and_package: When True and `bundle_litert_lm` is enabled
      in the resolved config, appends `export_lib.export_tokenizer` and
      `litert_lm_builder.package_model` after `export_tasks`.
    **plan_kwargs: Additional overrides forwarded to `export_hf.export.export`.

  Returns:
    Resolved `ExportPlan` with `artifacts` populated when `dry_run=False`.

  Raises:
    ValueError: If `output_dir` is omitted when `dry_run=False`.
  """
  resolved_kwargs = dict(plan_kwargs)
  if bundle_litert_lm is not None:
    resolved_kwargs['bundle_litert_lm'] = bundle_litert_lm
  if keep_temporary_files is not None:
    resolved_kwargs['keep_temporary_files'] = keep_temporary_files

  plan = export_hf_export.export(
      model=model,
      task=task,
      target=target,
      dry_run=True,
      **resolved_kwargs,
  )
  if dry_run:
    return plan

  if not output_dir:
    raise ValueError('output_dir is required when dry_run=False.')

  os.makedirs(output_dir, exist_ok=True)
  explicit_fields = frozenset(
      {'model', 'output_dir', 'work_dir', 'task', 'extra_kwargs'}
  )
  valid_fields = (
      frozenset(
          f.name
          for f in dataclasses.fields(
              exportable_module_config.ExportableModuleConfig
          )
      )
      - explicit_fields
  )
  config_args: dict[str, Any] = {}
  extra_args: dict[str, Any] = {}
  for key, value in plan.export_kwargs.items():
    if key == 'extra_kwargs' and isinstance(value, Mapping):
      extra_args.update(value)
    elif key in explicit_fields:
      continue
    elif key in valid_fields:
      config_args[key] = value
    else:
      extra_args[key] = value

  default_keep_tmp = (
      exportable_module_config.ExportableModuleConfig.keep_temporary_files
  )
  default_bundle = (
      exportable_module_config.ExportableModuleConfig.bundle_litert_lm
  )
  effective_keep_tmp = bool(
      config_args.get(
          'keep_temporary_files',
          default_keep_tmp
          if keep_temporary_files is None
          else keep_temporary_files,
      )
  )
  effective_bundle = bool(
      config_args.get(
          'bundle_litert_lm',
          default_bundle if bundle_litert_lm is None else bundle_litert_lm,
      )
  )
  work_dir = (
      output_dir
      if (effective_keep_tmp or not effective_bundle)
      else tempfile.mkdtemp(dir=output_dir)
  )

  export_config = exportable_module_config.ExportableModuleConfig(
      model=model,
      output_dir=output_dir,
      work_dir=work_dir,
      task=exportable_module_config.ExportTask(plan.task),
      extra_kwargs=extra_args,
      **config_args,
  )

  tasks_to_run: list[Callable[..., Any]] = list(export_tasks)
  if export_config.bundle_litert_lm and include_tokenizer_and_package:
    tasks_to_run.extend([
        export_lib.export_tokenizer,
        litert_lm_builder.package_model,
    ])

  export_succeeded = False
  try:
    artifacts = export_hf_export.run_export_tasks(tasks_to_run, export_config)
    export_succeeded = True
  finally:
    if export_succeeded:
      keep_work_dir = (
          export_config.keep_temporary_files
          or not export_config.bundle_litert_lm
      )
    else:
      keep_work_dir = effective_keep_tmp
    if (
        work_dir != output_dir
        and os.path.exists(work_dir)
        and not keep_work_dir
    ):
      shutil.rmtree(work_dir, ignore_errors=True)

  return dataclasses.replace(plan, artifacts=artifacts)
