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
"""Unit tests for `export_hf.export_pipeline`."""

from __future__ import annotations

from collections.abc import Mapping
import json
import os
import tempfile
from typing import Any
from unittest import mock

from absl.testing import absltest
from litert_torch.generative.export_hf import export as export_hf_export
from litert_torch.generative.export_hf import export_pipeline
from litert_torch.generative.export_hf.core import exportable_module_config
from litert_torch.generative.export_hf.model_ext import extension as extension_lib


class _DefaultsTestExtension(extension_lib.ModelExtension):
  """Minimal extension overriding `bundle_litert_lm` and `keep_temporary_files`."""

  model_types = ('export_pipeline_defaults_test',)

  def get_export_defaults(
      self,
      config_dict: Mapping[str, Any],
      task: str | None = None,
      target: str = 'cpu_gpu',
  ) -> extension_lib.ExportDefaults:
    del config_dict, task, target
    return extension_lib.ExportDefaults(
        task=extension_lib.ExportTask.AUTOMATIC_SPEECH_RECOGNITION,
        export_kwargs={
            'bundle_litert_lm': False,
            'keep_temporary_files': True,
        },
    )


class ExportPipelineTest(absltest.TestCase):

  def test_run_custom_export_pipeline_dry_run_and_exec(self):
    exportable_module_config.register_extra_kwargs_keys(
        ('test_custom_flag', 'test_nested_flag')
    )
    fake_plan = export_hf_export.ExportPlan(
        model='dummy/model',
        task='automatic_speech_recognition',
        task_source='model',
        model_type='dummy_asr',
        target='cpu_gpu',
        export_kwargs={
            'model': 'ignored/override',
            'output_dir': '/ignored',
            'work_dir': '/ignored',
            'task': 'ignored',
            'quantization_recipe': 'dynamic_wi8_afp32',
            'bundle_litert_lm': True,
            'keep_temporary_files': False,
            'test_custom_flag': 123,
            'extra_kwargs': {'test_nested_flag': 'nested_val'},
        },
        sources={},
    )
    recorded: dict[str, Any] = {}

    def custom_task(*args, **kwargs):
      del args, kwargs

    def fake_run_export_tasks(tasks, export_config):
      recorded['tasks'] = list(tasks)
      recorded['work_dir'] = export_config.work_dir
      recorded['extra_kwargs'] = dict(export_config.extra_kwargs)
      artifact = os.path.join(export_config.output_dir, 'model.litertlm')
      with open(artifact, 'wb') as f:
        f.write(b'ok')
      return {'litert_lm': artifact}

    with (
        mock.patch.object(
            export_hf_export, 'export', return_value=fake_plan
        ) as mock_export,
        mock.patch.object(
            export_hf_export,
            'run_export_tasks',
            side_effect=fake_run_export_tasks,
        ),
    ):
      dry = export_pipeline.run_custom_export_pipeline(
          model='dummy/model',
          output_dir=None,
          export_tasks=[custom_task],
          dry_run=True,
      )
      self.assertIs(dry, fake_plan)
      # Default None must omit bundle_litert_lm / keep_temporary_files overrides
      # so ModelExtension.get_export_defaults() is not clobbered.
      self.assertNotIn('bundle_litert_lm', mock_export.call_args.kwargs)
      self.assertNotIn('keep_temporary_files', mock_export.call_args.kwargs)

      with self.assertRaisesRegex(ValueError, 'output_dir is required'):
        export_pipeline.run_custom_export_pipeline(
            model='dummy/model',
            output_dir=None,
            export_tasks=[custom_task],
            dry_run=False,
        )

      with tempfile.TemporaryDirectory() as out_dir:
        plan_out = export_pipeline.run_custom_export_pipeline(
            model='dummy/model',
            output_dir=out_dir,
            export_tasks=[custom_task],
            bundle_litert_lm=True,
            keep_temporary_files=False,
            include_tokenizer_and_package=True,
        )
        self.assertTrue(mock_export.call_args.kwargs['bundle_litert_lm'])
        self.assertFalse(mock_export.call_args.kwargs['keep_temporary_files'])
        self.assertEqual(
            plan_out.artifacts,
            {'litert_lm': os.path.join(out_dir, 'model.litertlm')},
        )
        self.assertEqual(recorded['extra_kwargs']['test_custom_flag'], 123)
        self.assertEqual(
            recorded['extra_kwargs']['test_nested_flag'], 'nested_val'
        )
        self.assertLen(recorded['tasks'], 3)
        # Temp work_dir inside out_dir must have been cleaned up.
        self.assertNotEqual(recorded['work_dir'], out_dir)
        self.assertFalse(os.path.exists(str(recorded['work_dir'])))

  def test_run_custom_export_pipeline_respects_extension_defaults(self):
    with tempfile.TemporaryDirectory() as tmp:
      ckpt_dir = os.path.join(tmp, 'ckpt')
      os.makedirs(ckpt_dir)
      with open(os.path.join(ckpt_dir, 'config.json'), 'w') as f:
        json.dump({'model_type': 'export_pipeline_defaults_test'}, f)

      # With None defaults, extension defaults (bundle=False, keep_tmp=True)
      # are preserved.
      plan_default = export_pipeline.run_custom_export_pipeline(
          model=ckpt_dir,
          output_dir=None,
          export_tasks=[],
          dry_run=True,
          model_extension=_DefaultsTestExtension,
      )
      self.assertFalse(plan_default.export_kwargs['bundle_litert_lm'])
      self.assertTrue(plan_default.export_kwargs['keep_temporary_files'])

      # Explicit overrides beat extension defaults.
      plan_override = export_pipeline.run_custom_export_pipeline(
          model=ckpt_dir,
          output_dir=None,
          export_tasks=[],
          dry_run=True,
          bundle_litert_lm=True,
          keep_temporary_files=False,
          model_extension=_DefaultsTestExtension,
      )
      self.assertTrue(plan_override.export_kwargs['bundle_litert_lm'])
      self.assertFalse(plan_override.export_kwargs['keep_temporary_files'])

  def test_run_custom_export_pipeline_cleanup_on_failure_and_unbundled(self):
    def custom_task(*args, **kwargs):
      del args, kwargs

    # When plan omits keep_temporary_files / bundle_litert_lm and caller passes
    # None, falls back to ExportableModuleConfig defaults (keep_tmp=False,
    # bundle=True) and cleans up the temp work_dir if run_export_tasks raises.
    minimal_plan = export_hf_export.ExportPlan(
        model='dummy/model',
        task='automatic_speech_recognition',
        task_source='model',
        model_type='dummy_asr',
        target='cpu_gpu',
        export_kwargs={},
        sources={},
    )
    seen_work_dirs: list[str] = []

    def failing_run_export_tasks(tasks, export_config):
      del tasks
      seen_work_dirs.append(export_config.work_dir)
      raise RuntimeError('boom')

    with (
        mock.patch.object(
            export_hf_export, 'export', return_value=minimal_plan
        ),
        mock.patch.object(
            export_hf_export,
            'run_export_tasks',
            side_effect=failing_run_export_tasks,
        ),
    ):
      with tempfile.TemporaryDirectory() as out_dir:
        with self.assertRaisesRegex(RuntimeError, 'boom'):
          export_pipeline.run_custom_export_pipeline(
              model='dummy/model',
              output_dir=out_dir,
              export_tasks=[custom_task],
          )
        self.assertLen(seen_work_dirs, 1)
        self.assertNotEqual(seen_work_dirs[0], out_dir)
        self.assertFalse(os.path.exists(seen_work_dirs[0]))

    # When plan.export_kwargs disables bundling, work_dir stays output_dir.
    unbundled_plan = export_hf_export.ExportPlan(
        model='dummy/model',
        task='automatic_speech_recognition',
        task_source='model',
        model_type='dummy_asr',
        target='cpu_gpu',
        export_kwargs={'bundle_litert_lm': False},
        sources={},
    )
    recorded: dict[str, Any] = {}

    def ok_run_export_tasks(tasks, export_config):
      recorded['tasks'] = list(tasks)
      recorded['work_dir'] = export_config.work_dir
      return {}

    with (
        mock.patch.object(
            export_hf_export, 'export', return_value=unbundled_plan
        ),
        mock.patch.object(
            export_hf_export,
            'run_export_tasks',
            side_effect=ok_run_export_tasks,
        ),
    ):
      with tempfile.TemporaryDirectory() as out_dir:
        export_pipeline.run_custom_export_pipeline(
            model='dummy/model',
            output_dir=out_dir,
            export_tasks=[custom_task],
        )
        self.assertEqual(recorded['work_dir'], out_dir)
        self.assertLen(recorded['tasks'], 1)
        self.assertTrue(os.path.isdir(out_dir))


if __name__ == '__main__':
  absltest.main()
