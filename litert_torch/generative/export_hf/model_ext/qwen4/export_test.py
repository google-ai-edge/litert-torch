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
"""Unit tests for the one-command Qwen4 RC export orchestrator."""

import os
import subprocess
from unittest import mock

from absl.testing import absltest
from litert_torch.generative.export_hf.model_ext.qwen4 import export as qwen4_export


def _fake_resolver(tool_name: str) -> str:
  return f"/fake/bin/{tool_name}"


def _fake_data_resolver(rel_path: str) -> str:
  return f"/fake/data/{rel_path}"


_MTP_EXPORT_FLAGS = (
    "--export_verifier=true",
    "--mtp_verifier_step=4",
    "--emit_mtp_hidden=true",
    "--emit_verify_step_states=true",
    "--verify_extra_widths=2,3",
)


class ExportRcTest(absltest.TestCase):

  def test_full_pipeline_builds_three_native_int8_kv_steps(self):
    tmpdir = self.create_tempdir().full_path
    out_dir = os.path.join(tmpdir, "out")
    work_dir = os.path.join(out_dir, "_rc_work")
    cfg = qwen4_export.PipelineConfig(
        model_dir="/tmp/ckpt",
        output_dir=out_dir,
        work_dir=work_dir,
        auto_work_dir=True,
    )
    steps = qwen4_export.build_pipeline_steps(cfg, tool_resolver=_fake_resolver)
    self.assertEqual(
        [s.name for s in steps],
        [
            "prequant",
            "calibrate_qsa_kv_int8",
            "export_main",
        ],
    )
    self.assertIn("--recipe_mode=rc_b32", steps[0].argv)
    self.assertIn("--mode=high_accuracy", steps[1].argv)
    self.assertIn("--percentile=p99_99", steps[1].argv)
    self.assertIn("--preset=35b_moe_vl_ple_qsa1m_rc", steps[2].argv)
    self.assertIn("--recipe=none", steps[2].argv)
    self.assertIn(f"--output_dir={out_dir}", steps[2].argv)
    self.assertIn("--kv_percentile=p99_99", steps[2].argv)
    self.assertTrue(
        any(arg.startswith("--kv_scales_json=") for arg in steps[2].argv)
    )
    self.assertNotIn("--keep_temporary_files=true", steps[2].argv)
    for flag in _MTP_EXPORT_FLAGS:
      self.assertNotIn(flag, steps[2].argv)

  def test_export_mtp_native_int8_kv_repacks_without_kv_patcher(self):
    tmpdir = self.create_tempdir().full_path
    out_dir = os.path.join(tmpdir, "out")
    work_dir = os.path.join(tmpdir, "work")
    cfg = qwen4_export.PipelineConfig(
        model_dir="/tmp/ckpt",
        output_dir=out_dir,
        work_dir=work_dir,
        auto_work_dir=False,
        export_mtp=True,
    )
    steps = qwen4_export.build_pipeline_steps(
        cfg,
        tool_resolver=_fake_resolver,
        data_resolver=_fake_data_resolver,
    )
    self.assertEqual(
        [s.name for s in steps],
        [
            "prequant",
            "calibrate_qsa_kv_int8",
            "export_main",
            "export_mtp_drafter",
            "repack_litertlm",
        ],
    )
    export_dir = os.path.join(work_dir, "export_stage")
    mtp_tflite = os.path.join(work_dir, "mtp_drafter.tflite")
    for flag in _MTP_EXPORT_FLAGS:
      self.assertIn(flag, steps[2].argv)
    self.assertIn("--keep_temporary_files=true", steps[2].argv)
    self.assertTrue(
        any(arg.startswith("--kv_scales_json=") for arg in steps[2].argv)
    )
    self.assertEqual(
        steps[3].argv,
        (
            "/fake/bin/export_mtp35b_main",
            "--model_dir=/tmp/ckpt",
            f"--output_tflite={mtp_tflite}",
            "--quant_recipe=/fake/data/recipes/recipe_mtp35b_wi8_e4_h4.json",
            "--prime_rows=4",
        ),
    )
    self.assertEqual(
        steps[4].argv,
        (
            "/fake/bin/patch_int8_kv_cache",
            "--repack_only=true",
            f"--export_dir={export_dir}",
            f"--out_dir={out_dir}",
            f"--mtp_drafter_tflite={mtp_tflite}",
        ),
    )

  def test_export_mtp_with_skip_int8_kv_repacks_without_kv_patcher(self):
    tmpdir = self.create_tempdir().full_path
    out_dir = os.path.join(tmpdir, "out")
    work_dir = os.path.join(tmpdir, "work")
    cfg = qwen4_export.PipelineConfig(
        model_dir="/tmp/ckpt",
        output_dir=out_dir,
        work_dir=work_dir,
        auto_work_dir=False,
        skip_int8_kv=True,
        export_mtp=True,
    )
    steps = qwen4_export.build_pipeline_steps(
        cfg,
        tool_resolver=_fake_resolver,
        data_resolver=_fake_data_resolver,
    )
    self.assertEqual(
        [s.name for s in steps],
        ["prequant", "export_main", "export_mtp_drafter", "repack_litertlm"],
    )
    export_dir = os.path.join(work_dir, "export_stage")
    mtp_tflite = os.path.join(work_dir, "mtp_drafter.tflite")
    for flag in _MTP_EXPORT_FLAGS:
      self.assertIn(flag, steps[1].argv)
    self.assertIn("--keep_temporary_files=true", steps[1].argv)
    self.assertFalse(
        any(arg.startswith("--kv_scales_json=") for arg in steps[1].argv)
    )
    self.assertEqual(
        steps[3].argv,
        (
            "/fake/bin/patch_int8_kv_cache",
            "--repack_only=true",
            f"--export_dir={export_dir}",
            f"--out_dir={out_dir}",
            f"--mtp_drafter_tflite={mtp_tflite}",
        ),
    )

  def test_export_mtp_with_use_kv_patcher_uses_patch_int8_kv_cache(self):
    tmpdir = self.create_tempdir().full_path
    out_dir = os.path.join(tmpdir, "out")
    work_dir = os.path.join(tmpdir, "work")
    cfg = qwen4_export.PipelineConfig(
        model_dir="/tmp/ckpt",
        output_dir=out_dir,
        work_dir=work_dir,
        auto_work_dir=False,
        use_kv_patcher=True,
        export_mtp=True,
    )
    steps = qwen4_export.build_pipeline_steps(
        cfg,
        tool_resolver=_fake_resolver,
        data_resolver=_fake_data_resolver,
    )
    self.assertEqual(
        [s.name for s in steps],
        [
            "prequant",
            "calibrate_qsa_kv_int8",
            "export_main",
            "export_mtp_drafter",
            "patch_int8_kv_cache",
        ],
    )
    export_dir = os.path.join(work_dir, "export_fp16kv")
    mtp_tflite = os.path.join(work_dir, "mtp_drafter.tflite")
    self.assertIn(f"--export_dir={export_dir}", steps[4].argv)
    self.assertIn(f"--mtp_drafter_tflite={mtp_tflite}", steps[4].argv)
    self.assertNotIn("--repack_only=true", steps[4].argv)

  def test_export_mtp_custom_widths_step_and_recipe(self):
    tmpdir = self.create_tempdir().full_path
    recipe = os.path.join(tmpdir, "recipe.json")
    cfg = qwen4_export.PipelineConfig(
        model_dir="/tmp/ckpt",
        output_dir=os.path.join(tmpdir, "out"),
        work_dir=os.path.join(tmpdir, "work"),
        auto_work_dir=False,
        export_mtp=True,
        mtp_quant_recipe=recipe,
        mtp_verify_widths="",
        mtp_verifier_step=3,
    )
    steps = qwen4_export.build_pipeline_steps(
        cfg,
        tool_resolver=_fake_resolver,
        data_resolver=_fake_data_resolver,
    )
    export_argv = steps[2].argv
    self.assertIn("--mtp_verifier_step=3", export_argv)
    self.assertFalse(
        any(a.startswith("--verify_extra_widths") for a in export_argv)
    )
    self.assertIn(f"--quant_recipe={recipe}", steps[3].argv)
    self.assertIn("--prime_rows=3", steps[3].argv)

  def test_export_mtp_with_export_dir_resume_runs_drafter_then_repack(self):
    tmpdir = self.create_tempdir().full_path
    export_dir = os.path.join(tmpdir, "cached_export")
    work_dir = os.path.join(tmpdir, "work")
    cfg = qwen4_export.PipelineConfig(
        model_dir="/tmp/ckpt",
        output_dir=os.path.join(tmpdir, "out"),
        work_dir=work_dir,
        auto_work_dir=False,
        kv_scales_json=os.path.join(tmpdir, "cached_scales.json"),
        export_dir=export_dir,
        export_mtp=True,
    )
    steps = qwen4_export.build_pipeline_steps(
        cfg,
        tool_resolver=_fake_resolver,
        data_resolver=_fake_data_resolver,
    )
    self.assertEqual(
        [s.name for s in steps], ["export_mtp_drafter", "patch_int8_kv_cache"]
    )
    mtp_tflite = os.path.join(work_dir, "mtp_drafter.tflite")
    self.assertIn(f"--output_tflite={mtp_tflite}", steps[0].argv)
    self.assertIn(f"--export_dir={export_dir}", steps[1].argv)
    self.assertIn(f"--mtp_drafter_tflite={mtp_tflite}", steps[1].argv)

  def test_export_mtp_with_export_dir_repack_only_skips_calibration(self):
    tmpdir = self.create_tempdir().full_path
    export_dir = os.path.join(tmpdir, "native_int8_kv_export_stage")
    out_dir = os.path.join(tmpdir, "out")
    work_dir = os.path.join(tmpdir, "work")
    cfg = qwen4_export.PipelineConfig(
        model_dir="/tmp/ckpt",
        output_dir=out_dir,
        work_dir=work_dir,
        auto_work_dir=False,
        export_dir=export_dir,
        export_mtp=True,
    )
    steps = qwen4_export.build_pipeline_steps(
        cfg,
        tool_resolver=_fake_resolver,
        data_resolver=_fake_data_resolver,
    )
    self.assertEqual(
        [s.name for s in steps], ["export_mtp_drafter", "repack_litertlm"]
    )
    mtp_tflite = os.path.join(work_dir, "mtp_drafter.tflite")
    self.assertIn(f"--output_tflite={mtp_tflite}", steps[0].argv)
    self.assertEqual(
        steps[1].argv,
        (
            "/fake/bin/patch_int8_kv_cache",
            "--repack_only=true",
            f"--export_dir={export_dir}",
            f"--out_dir={out_dir}",
            f"--mtp_drafter_tflite={mtp_tflite}",
        ),
    )

  def test_parse_verify_widths(self):
    self.assertEqual(qwen4_export.parse_verify_widths("2,3", 4), (2, 3))
    self.assertEqual(qwen4_export.parse_verify_widths(" 3 , 2 ", 4), (3, 2))
    self.assertEqual(qwen4_export.parse_verify_widths("", 4), ())
    for bad in ("1", "4", "2,2", "x"):
      with self.subTest(widths=bad):
        with self.assertRaises(ValueError):
          qwen4_export.parse_verify_widths(bad, 4)

  def test_use_kv_patcher_builds_four_steps(self):
    tmpdir = self.create_tempdir().full_path
    out_dir = os.path.join(tmpdir, "out")
    work_dir = os.path.join(out_dir, "_rc_work")
    cfg = qwen4_export.PipelineConfig(
        model_dir="/tmp/ckpt",
        output_dir=out_dir,
        work_dir=work_dir,
        auto_work_dir=True,
        use_kv_patcher=True,
    )
    steps = qwen4_export.build_pipeline_steps(cfg, tool_resolver=_fake_resolver)
    self.assertEqual(
        [s.name for s in steps],
        [
            "prequant",
            "calibrate_qsa_kv_int8",
            "export_main",
            "patch_int8_kv_cache",
        ],
    )
    self.assertIn("--keep_temporary_files=true", steps[2].argv)
    self.assertIn(f"--out_dir={out_dir}", steps[3].argv)
    self.assertIn("--percentile=p99_99", steps[3].argv)

  def test_reusing_prequant_and_kv_scales_skips_first_two_steps(self):
    tmpdir = self.create_tempdir().full_path
    cfg = qwen4_export.PipelineConfig(
        model_dir="/tmp/ckpt",
        output_dir=os.path.join(tmpdir, "out"),
        work_dir=os.path.join(tmpdir, "work"),
        auto_work_dir=False,
        prequant_dir=os.path.join(tmpdir, "cached_prequant"),
        kv_scales_json=os.path.join(tmpdir, "cached_scales.json"),
    )
    steps = qwen4_export.build_pipeline_steps(cfg, tool_resolver=_fake_resolver)
    self.assertEqual(
        [s.name for s in steps],
        ["export_main"],
    )
    self.assertIn(
        f"--model_dir={os.path.join(tmpdir, 'cached_prequant')}",
        steps[0].argv,
    )
    self.assertIn(
        f"--kv_scales_json={os.path.join(tmpdir, 'cached_scales.json')}",
        steps[0].argv,
    )

  def test_skip_int8_kv_runs_only_prequant_and_export_directly_to_output(self):
    tmpdir = self.create_tempdir().full_path
    out_dir = os.path.join(tmpdir, "out")
    cfg = qwen4_export.PipelineConfig(
        model_dir="/tmp/ckpt",
        output_dir=out_dir,
        work_dir=os.path.join(tmpdir, "work"),
        auto_work_dir=False,
        skip_int8_kv=True,
    )
    steps = qwen4_export.build_pipeline_steps(cfg, tool_resolver=_fake_resolver)
    self.assertEqual([s.name for s in steps], ["prequant", "export_main"])
    self.assertIn(f"--output_dir={out_dir}", steps[1].argv)
    self.assertNotIn("--keep_temporary_files=true", steps[1].argv)

  def test_empty_preset_raises(self):
    tmpdir = self.create_tempdir().full_path
    cfg = qwen4_export.PipelineConfig(
        model_dir="/tmp/ckpt",
        output_dir=os.path.join(tmpdir, "out"),
        work_dir=os.path.join(tmpdir, "work"),
        auto_work_dir=False,
        preset="   ",
    )
    with self.assertRaisesRegex(ValueError, "--preset must be non-empty"):
      qwen4_export.build_pipeline_steps(cfg, tool_resolver=_fake_resolver)

  def test_export_dir_with_skip_int8_kv_raises(self):
    tmpdir = self.create_tempdir().full_path
    cfg = qwen4_export.PipelineConfig(
        model_dir="/tmp/ckpt",
        output_dir=os.path.join(tmpdir, "out"),
        work_dir=os.path.join(tmpdir, "work"),
        auto_work_dir=False,
        export_dir=os.path.join(tmpdir, "existing_export"),
        skip_int8_kv=True,
    )
    with self.assertRaisesRegex(ValueError, "--export_dir cannot be combined"):
      qwen4_export.build_pipeline_steps(cfg, tool_resolver=_fake_resolver)

  def test_run_pipeline_succeeds_with_existing_output_and_work_dirs(self):
    tmpdir = self.create_tempdir().full_path
    out_dir = os.path.join(tmpdir, "out")
    work_dir = os.path.join(tmpdir, "work")
    os.makedirs(out_dir)
    os.makedirs(work_dir)
    cfg = qwen4_export.PipelineConfig(
        model_dir="/tmp/ckpt",
        output_dir=out_dir,
        work_dir=work_dir,
        auto_work_dir=False,
    )
    recorded = []

    def _fake_runner(argv, check=False):
      self.assertTrue(check)
      recorded.append(argv)
      return subprocess.CompletedProcess(argv, 0)

    steps = qwen4_export.run_pipeline(
        cfg, tool_resolver=_fake_resolver, runner=_fake_runner
    )
    self.assertLen(steps, 3)
    self.assertLen(recorded, 3)
    self.assertTrue(os.path.isdir(work_dir))

  def test_run_pipeline_executes_and_cleans_auto_work_dir(self):
    tmpdir = self.create_tempdir().full_path
    out_dir = os.path.join(tmpdir, "out")
    work_dir = os.path.join(out_dir, "_rc_work")
    cfg = qwen4_export.PipelineConfig(
        model_dir="/tmp/ckpt",
        output_dir=out_dir,
        work_dir=work_dir,
        auto_work_dir=True,
        keep_work_dir=False,
    )
    recorded = []

    def _fake_runner(argv, check=False):
      self.assertTrue(check)
      recorded.append(argv)
      return subprocess.CompletedProcess(argv, 0)

    steps = qwen4_export.run_pipeline(
        cfg, tool_resolver=_fake_resolver, runner=_fake_runner
    )
    self.assertLen(steps, 3)
    self.assertLen(recorded, 3)
    self.assertTrue(os.path.isdir(out_dir))
    self.assertFalse(os.path.exists(work_dir))

  def test_dry_run_does_not_invoke_runner_or_create_dirs(self):
    tmpdir = self.create_tempdir().full_path
    out_dir = os.path.join(tmpdir, "dry_out")
    work_dir = os.path.join(out_dir, "_rc_work")
    cfg = qwen4_export.PipelineConfig(
        model_dir="/tmp/ckpt",
        output_dir=out_dir,
        work_dir=work_dir,
        auto_work_dir=True,
        dry_run=True,
    )

    def _fail_runner(*args, **kwargs):
      del args, kwargs
      raise AssertionError("dry_run must not invoke subprocesses")

    steps = qwen4_export.run_pipeline(
        cfg, tool_resolver=_fake_resolver, runner=_fail_runner
    )
    self.assertLen(steps, 3)
    self.assertFalse(os.path.exists(out_dir))

  def test_resolve_tool_falls_back_to_python_m_outside_runfiles(self):
    with (
        mock.patch.object(
            qwen4_export,
            "_runfiles_candidates",
            return_value=["/nonexistent/tool"],
        ),
        mock.patch.object(qwen4_export.sys, "executable", "/usr/bin/python3"),
        mock.patch.object(
            qwen4_export.importlib.util, "find_spec", return_value=object()
        ),
    ):
      resolved = qwen4_export.resolve_tool_binary("export_main")
    self.assertEqual(
        resolved,
        (
            "/usr/bin/python3",
            "-m",
            "litert_torch.generative.export_hf.model_ext.qwen4.export_main",
        ),
    )

  def test_build_pipeline_fails_fast_when_patch_int8_kv_cache_unavailable(self):
    tmpdir = self.create_tempdir().full_path
    out_dir = os.path.join(tmpdir, "out")
    work_dir = os.path.join(tmpdir, "work")

    def _fake_find_spec(module_name: str):
      if module_name.endswith(".patch_int8_kv_cache"):
        return None
      return object()

    configs = [
        (
            "export_mtp",
            qwen4_export.PipelineConfig(
                model_dir="/tmp/ckpt",
                output_dir=out_dir,
                work_dir=work_dir,
                auto_work_dir=False,
                export_mtp=True,
            ),
        ),
        (
            "use_kv_patcher",
            qwen4_export.PipelineConfig(
                model_dir="/tmp/ckpt",
                output_dir=out_dir,
                work_dir=work_dir,
                auto_work_dir=False,
                use_kv_patcher=True,
            ),
        ),
        (
            "export_dir",
            qwen4_export.PipelineConfig(
                model_dir="/tmp/ckpt",
                output_dir=out_dir,
                work_dir=work_dir,
                auto_work_dir=False,
                export_dir=os.path.join(tmpdir, "existing_export"),
            ),
        ),
    ]
    with (
        mock.patch.object(
            qwen4_export,
            "_runfiles_candidates",
            return_value=["/nonexistent/tool"],
        ),
        mock.patch.object(qwen4_export.sys, "executable", "/usr/bin/python3"),
        mock.patch.object(
            qwen4_export.importlib.util,
            "find_spec",
            side_effect=_fake_find_spec,
        ),
    ):
      for label, cfg in configs:
        with self.subTest(mode=label):
          with self.assertRaisesRegex(
              ModuleNotFoundError, "patch_int8_kv_cache"
          ):
            qwen4_export.build_pipeline_steps(
                cfg, data_resolver=_fake_data_resolver
            )

  def test_resolve_tool_raises_when_sys_executable_empty(self):
    with (
        mock.patch.object(
            qwen4_export,
            "_runfiles_candidates",
            return_value=["/nonexistent/tool"],
        ),
        mock.patch.object(qwen4_export.sys, "executable", ""),
    ):
      with self.assertRaisesRegex(FileNotFoundError, "sys.executable"):
        qwen4_export.resolve_tool_binary("export_main")

  def test_resolve_tool_omits_kv_hint_for_non_patcher_tools(self):
    with (
        mock.patch.object(
            qwen4_export,
            "_runfiles_candidates",
            return_value=["/nonexistent/tool"],
        ),
        mock.patch.object(qwen4_export.sys, "executable", "/usr/bin/python3"),
        mock.patch.object(
            qwen4_export.importlib.util, "find_spec", return_value=None
        ),
    ):
      with self.assertRaises(ModuleNotFoundError) as ctx:
        qwen4_export.resolve_tool_binary("export_main")
      self.assertNotIn("--use_kv_patcher", str(ctx.exception))

  def test_resolve_data_file_supports_file_relative_lookup(self):
    tmpdir = self.create_tempdir().full_path
    recipe_dir = os.path.join(tmpdir, "recipes")
    os.makedirs(recipe_dir)
    recipe_path = os.path.join(recipe_dir, "demo.json")
    with open(recipe_path, "w", encoding="utf-8") as f:
      f.write("{}")
    fake_file = os.path.join(tmpdir, "export.py")
    with mock.patch.object(qwen4_export, "__file__", fake_file):
      self.assertEqual(
          qwen4_export.resolve_data_file("recipes/demo.json"), recipe_path
      )


if __name__ == "__main__":
  absltest.main()
