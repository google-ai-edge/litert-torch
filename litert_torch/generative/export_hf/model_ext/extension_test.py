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
"""Tests for pluggable ModelExtension architecture and registry."""

import contextlib
import dataclasses
import json
import os
import sys
import textwrap
import types
from unittest import mock

from litert_torch.generative.export_hf import export as export_pkg
from litert_torch.generative.export_hf.core import export_lib
from litert_torch.generative.export_hf.core import exportable_module
from litert_torch.generative.export_hf.core import exportable_module_config
from litert_torch.generative.export_hf.core import litert_lm_builder
from litert_torch.generative.export_hf.model_ext import builtin_extensions
from litert_torch.generative.export_hf.model_ext import exportables
from litert_torch.generative.export_hf.model_ext import extension
from litert_torch.generative.export_hf.model_ext import inspector
from litert_torch.generative.export_hf.model_ext import metadata_builder
from litert_torch.generative.export_hf.model_ext import patches
from litert_torch.generative.export_hf.model_ext import testing as ext_testing
import safetensors.torch
import torch
import transformers

from absl.testing import absltest as googletest
from absl.testing import parameterized
from litert_lm_builder.runtime.proto import llm_metadata_pb2
from litert_lm_builder.runtime.proto import llm_model_type_pb2

ExportableModuleConfig = exportable_module_config.ExportableModuleConfig
ModelExtension = extension.ModelExtension
VisionExportablesSpec = extension.VisionExportablesSpec
AudioExportablesSpec = extension.AudioExportablesSpec


class _DummyPrefill:
  pass


class _DummyDecode:
  pass


class _DummyVisionEncoder:
  pass


class _DummyVisionAdapter:
  pass


class _DummyEOI:
  pass


class _DummyAudioEncoder:
  pass


class _DummyAudioAdapter:
  pass


class _DummyEOA:
  pass


class _DummyExtraSubmodel:
  pass


class _DummySpeechModel:
  pass


class _DummyTtsModel:
  pass


class _DummyImageGenModel:
  pass


class _W13Mlp(torch.nn.Module):
  """Toy MLP whose checkpoint names gate / up projections `w1` / `w3`."""

  def __init__(self, dim: int = 8, hidden: int = 16):
    super().__init__()
    self.w1 = torch.nn.Linear(dim, hidden, bias=False)
    self.w2 = torch.nn.Linear(hidden, dim, bias=False)
    self.w3 = torch.nn.Linear(dim, hidden, bias=False)

  def forward(self, x):
    return self.w2(torch.nn.functional.silu(self.w1(x)) * self.w3(x))


class _FusedW13Mlp(torch.nn.Module):
  """Fuses `_W13Mlp.w1` / `w3` into `gate_up_proj`, keeping `w2`."""

  def __init__(self, mlp: _W13Mlp):
    super().__init__()
    self.w2 = mlp.w2
    self.gate_up_proj = torch.nn.Linear(
        mlp.w1.in_features, 2 * mlp.w1.out_features, bias=False
    )
    self.gate_up_proj.weight = torch.nn.Parameter(
        torch.cat([mlp.w1.weight.data, mlp.w3.weight.data], dim=0)
    )

  def forward(self, x):
    gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
    return self.w2(torch.nn.functional.silu(gate) * up)


class _W13Model(torch.nn.Module):

  def __init__(self):
    super().__init__()
    self.layers = torch.nn.ModuleList([_W13Mlp(), _W13Mlp()])


class _W13FusingExtension(ModelExtension):
  """Fuses `w1` / `w3` in `patch_model` without declaring a fused spec."""

  model_types = ('v2_weights_toy_arch',)

  @contextlib.contextmanager
  def patch_model(self, model, export_config):
    replaced = []
    if export_config.fuse_gate_up:
      for idx, layer in enumerate(model.layers):
        model.layers[idx] = _FusedW13Mlp(layer)
        replaced.append((idx, layer))
    try:
      yield
    finally:
      for idx, layer in replaced:
        model.layers[idx] = layer


class _W13FusingExtensionWithSpec(_W13FusingExtension):
  fused_weight_specs = (
      extension.FusedWeightSpec('gate_up_proj', ('w1', 'w3'), dim=0),
  )


class ModelExtensionTest(parameterized.TestCase, googletest.TestCase):

  def setUp(self):
    super().setUp()
    self._saved_registry = dict(extension._EXTENSION_REGISTRY)
    self._saved_builtins_loaded = extension._BUILTINS_LOADED
    self._saved_entry_points_loaded = extension._ENTRY_POINTS_LOADED
    self._saved_extra_kwargs = (
        exportable_module_config.get_registered_extra_kwargs()
    )

  def tearDown(self):
    extension._EXTENSION_REGISTRY.clear()
    extension._EXTENSION_REGISTRY.update(self._saved_registry)
    extension._BUILTINS_LOADED = self._saved_builtins_loaded
    extension._ENTRY_POINTS_LOADED = self._saved_entry_points_loaded
    exportable_module_config.reset_registered_extra_kwargs(
        self._saved_extra_kwargs
    )
    super().tearDown()

  def test_all_builtin_extensions_load_and_register(self):
    builtin_classes = [
        obj
        for name, obj in vars(builtin_extensions).items()
        if name.endswith('Extension')
        and isinstance(obj, type)
        and issubclass(obj, ModelExtension)
        and obj is not ModelExtension
    ]
    self.assertNotEmpty(builtin_classes)

    # 1. All built-in extensions are registered at import time.
    for ext_cls in builtin_classes:
      self.assertNotEmpty(ext_cls.model_types)
      for mt in ext_cls.model_types:
        resolved = extension.get_model_extension(mt)
        self.assertIsNotNone(resolved, f'Missing built-in extension for {mt}')
        self.assertEqual(type(resolved).__name__, ext_cls.__name__)

    # 2. _ensure_builtin_extensions_loaded() reloads and registers all built-ins
    # when the registry and module cache are cleared.
    extension._EXTENSION_REGISTRY.clear()
    extension._BUILTINS_LOADED = False
    model_ext_pkg = sys.modules.get(
        'litert_torch.generative.export_hf.model_ext'
    )
    if model_ext_pkg is not None and hasattr(
        model_ext_pkg, 'builtin_extensions'
    ):
      delattr(model_ext_pkg, 'builtin_extensions')
    for mod_name in list(sys.modules):
      if mod_name == (
          'litert_torch.generative.export_hf.model_ext.builtin_extensions'
      ):
        sys.modules.pop(mod_name, None)
      elif (
          mod_name.startswith('litert_torch.generative.export_hf.model_ext.')
          and mod_name.endswith('.extension')
          and mod_name
          != 'litert_torch.generative.export_hf.model_ext.extension'
      ):
        sys.modules.pop(mod_name, None)
        parent_pkg = sys.modules.get(mod_name.rsplit('.', 1)[0])
        if parent_pkg is not None and hasattr(parent_pkg, 'extension'):
          delattr(parent_pkg, 'extension')

    extension._ensure_builtin_extensions_loaded()
    self.assertTrue(extension._BUILTINS_LOADED)

    for ext_cls in builtin_classes:
      for mt in ext_cls.model_types:
        resolved = extension.get_model_extension(mt)
        self.assertIsNotNone(resolved, f'Missing built-in extension for {mt}')
        self.assertEqual(type(resolved).__name__, ext_cls.__name__)

    # 3. Missing `builtin_extensions` in modular build targets is ignored,
    # whereas an ImportError inside a built-in extension propagates.
    extension._BUILTINS_LOADED = False
    with mock.patch.object(
        extension.importlib,
        'import_module',
        side_effect=ModuleNotFoundError(
            'no catalog', name=extension._BUILTIN_EXTENSIONS_MODULE
        ),
    ):
      extension._ensure_builtin_extensions_loaded()

    extension._BUILTINS_LOADED = False
    with mock.patch.object(
        extension.importlib,
        'import_module',
        side_effect=ModuleNotFoundError('broken dep', name='broken_dep'),
    ):
      with self.assertRaises(ModuleNotFoundError):
        extension._ensure_builtin_extensions_loaded()

  def test_register_and_lookup_model_extension(self):

    @extension.register_model_extension(['custom_arch', 'custom_arch_text'])
    class CustomArchExtension(ModelExtension):

      def get_prefill_decode_exportables(self, model_config, export_config):
        return (_DummyPrefill, _DummyDecode)

    ext = extension.get_model_extension('custom_arch')
    self.assertIsInstance(ext, CustomArchExtension)
    self.assertIs(ext, extension.get_model_extension('custom_arch_text'))
    self.assertIn('custom_arch', extension.registered_model_types())

    model_cfg = transformers.PretrainedConfig(model_type='custom_arch')
    exp_cfg = ExportableModuleConfig(model='dummy')
    self.assertEqual(
        exportables.get_prefill_decode_exportables(model_cfg, exp_cfg),
        (_DummyPrefill, _DummyDecode),
    )

    removed = extension.unregister_model_extension('custom_arch')
    self.assertIs(removed, ext)
    self.assertNotIn('custom_arch', extension.registered_model_types())

  def test_direct_model_extension_in_export_config(self):
    events: list[str] = []

    class InlineExtension(ModelExtension):

      def update_export_config(self, export_config, model_config):
        events.append(f'update_config:{model_config.model_type}')
        return dataclasses.replace(export_config, externalize_embedder=True)

      @contextlib.contextmanager
      def patch_context(self):
        events.append('enter_patch_context')
        try:
          yield
        finally:
          events.append('exit_patch_context')

      @contextlib.contextmanager
      def patch_model(self, model, export_config):
        events.append(f'enter_patch_model:{model}')
        try:
          yield
        finally:
          events.append('exit_patch_model')

      def get_vision_exportables(self, model_config, export_config=None):
        return VisionExportablesSpec(
            encoder_cls=_DummyVisionEncoder,
            adapter_cls=_DummyVisionAdapter,
            eoi_cls=_DummyEOI,
        )

      def get_audio_exportables(self, model_config, export_config=None):
        return AudioExportablesSpec(
            encoder_cls=_DummyAudioEncoder,
            adapter_cls=_DummyAudioAdapter,
            eoa_cls=_DummyEOA,
        )

      def get_additional_exportables(self, model_config, export_config=None):
        return {'custom_submodel': _DummyExtraSubmodel}

      def get_llm_model_type_proto(self, model_config, export_config):
        return llm_model_type_pb2.LlmModelType(qwen3=llm_model_type_pb2.Qwen3())

      def build_llm_metadata(
          self,
          source_model_artifacts,
          export_config,
          exported_model_artifacts,
          llm_metadata,
      ):
        llm_metadata.max_num_tokens = 777
        return llm_metadata

    model_cfg = transformers.PretrainedConfig(model_type='inline_test_arch')
    exp_cfg = ExportableModuleConfig(
        model='dummy',
        model_extension=InlineExtension(),
    )
    # Verify __repr__ works with arbitrary object in model_extension.
    self.assertIn('InlineExtension', repr(exp_cfg))

    updated_cfg = extension.update_export_config(exp_cfg, model_cfg)
    self.assertTrue(updated_cfg.externalize_embedder)

    with patches.get_patch_context('inline_test_arch', updated_cfg):
      events.append('inside_load')
    with patches.patch_model('fake_model', 'inline_test_arch', updated_cfg):
      events.append('inside_export')

    self.assertEqual(
        events,
        [
            'update_config:inline_test_arch',
            'enter_patch_context',
            'inside_load',
            'exit_patch_context',
            'enter_patch_model:fake_model',
            'inside_export',
            'exit_patch_model',
        ],
    )

    self.assertEqual(
        exportables.get_vision_exportables(model_cfg, updated_cfg),
        (_DummyVisionEncoder, _DummyVisionAdapter, _DummyEOI),
    )
    self.assertEqual(
        exportables.get_audio_exportables(model_cfg, updated_cfg),
        (_DummyAudioEncoder, _DummyAudioAdapter, _DummyEOA),
    )
    self.assertEqual(
        exportables.get_additional_exportables(model_cfg, updated_cfg),
        {'custom_submodel': _DummyExtraSubmodel},
    )

    fake_model = types.SimpleNamespace(config=model_cfg, generation_config=None)
    fake_tokenizer = types.SimpleNamespace(
        bos_token=None,
        pad_token=None,
        pad_token_id=None,
        eos_token='</s>',
        chat_template=None,
    )
    source_artifacts = export_lib.SourceModelArtifacts(
        model=fake_model,  # pyrefly: ignore[bad-argument-type]
        model_config=model_cfg,
        text_model_config=model_cfg,
        tokenizer=fake_tokenizer,  # pyrefly: ignore[bad-argument-type]
    )
    exported_artifacts = export_lib.ExportedModelArtifacts()
    llm_meta = litert_lm_builder.build_llm_metadata(
        source_artifacts,
        updated_cfg,
        ((None, None), (None, None), (None, None)),
        exported_artifacts,
    )
    self.assertTrue(llm_meta.llm_model_type.HasField('qwen3'))
    self.assertEqual(llm_meta.max_num_tokens, 777)

  def test_prefill_decode_prefer_activation_type_hook(self):

    class Fp16ActivationExtension(ModelExtension):

      def get_prefill_decode_prefer_activation_type(
          self, model_config, export_config
      ):
        return 'float16' if export_config.experimental_use_fp16 else None

    model_cfg = transformers.PretrainedConfig(model_type='prefer_act_arch')
    for use_fp16, ext, expected in (
        (True, None, 'fp32_fp16'),
        (False, None, None),
        (True, Fp16ActivationExtension(), 'float16'),
        (False, Fp16ActivationExtension(), None),
        (
            True,
            [Fp16ActivationExtension(), ModelExtension()],
            'float16',
        ),
    ):
      with self.subTest(use_fp16=use_fp16, ext=ext):
        exp_cfg = ExportableModuleConfig(
            model='dummy',
            experimental_use_fp16=use_fp16,
            model_extension=ext,
        )
        self.assertEqual(
            litert_lm_builder.get_prefill_decode_prefer_activation_type(
                model_cfg, exp_cfg
            ),
            expected,
        )

  def test_composite_extension_and_registered_override_priority(self):
    order: list[str] = []

    @extension.register_model_extension('comp_arch')
    class BaseExtension(ModelExtension):  # pylint: disable=unused-variable

      @contextlib.contextmanager
      def patch_context(self):
        order.append('base_enter')
        try:
          yield
        finally:
          order.append('base_exit')

      def get_prefill_decode_exportables(self, model_config, export_config):
        return (_DummyPrefill, _DummyDecode)

      def get_additional_exportables(self, model_config, export_config=None):
        return {'sub_a': _DummyPrefill, 'sub_b': _DummyDecode}

      def build_llm_metadata(
          self,
          source_model_artifacts,
          export_config,
          exported_model_artifacts,
          llm_metadata,
      ):
        llm_metadata.max_num_tokens = 100
        return llm_metadata

    class UserOverrideExtension(ModelExtension):

      @contextlib.contextmanager
      def patch_context(self):
        order.append('override_enter')
        try:
          yield
        finally:
          order.append('override_exit')

      def get_vision_exportables(self, model_config, export_config=None):
        return (_DummyVisionEncoder, None, None)

      def get_additional_exportables(self, model_config, export_config=None):
        return {'sub_b': _DummyExtraSubmodel, 'sub_c': _DummyVisionAdapter}

      def build_llm_metadata(
          self,
          source_model_artifacts,
          export_config,
          exported_model_artifacts,
          llm_metadata,
      ):
        llm_metadata.max_num_tokens += 50
        return llm_metadata

    model_cfg = transformers.PretrainedConfig(model_type='comp_arch')
    exp_cfg = ExportableModuleConfig(
        model='dummy',
        model_extension=UserOverrideExtension(),
    )

    with patches.get_patch_context('comp_arch', exp_cfg):
      order.append('body')
    self.assertEqual(
        order,
        ['base_enter', 'override_enter', 'body', 'override_exit', 'base_exit'],
    )

    # Inherited from BaseExtension since UserOverrideExtension returns None.
    self.assertEqual(
        exportables.get_prefill_decode_exportables(model_cfg, exp_cfg),
        (_DummyPrefill, _DummyDecode),
    )
    # Provided by UserOverrideExtension.
    self.assertEqual(
        exportables.get_vision_exportables(model_cfg, exp_cfg),
        (_DummyVisionEncoder, None, None),
    )
    # Merged dict with UserOverrideExtension taking precedence on 'sub_b'.
    self.assertEqual(
        exportables.get_additional_exportables(model_cfg, exp_cfg),
        {
            'sub_a': _DummyPrefill,
            'sub_b': _DummyExtraSubmodel,
            'sub_c': _DummyVisionAdapter,
        },
    )

    builder_fn = metadata_builder.get_metadata_builder(model_cfg, exp_cfg)
    meta = llm_metadata_pb2.LlmMetadata()
    meta = builder_fn(None, exp_cfg, None, meta)
    self.assertEqual(meta.max_num_tokens, 150)

  def test_load_extension_modules_via_config(self):
    mod_name = '_fake_user_litert_ext_mod'
    fake_mod = types.ModuleType(mod_name)

    @extension.register_model_extension('dynamic_mod_arch')
    class DynamicModExtension(ModelExtension):

      def get_speech_model_cls(self, model_type):
        return _DummySpeechModel

    # Unregister first, then attach registration inside the fake module import.
    extension.unregister_model_extension('dynamic_mod_arch')

    def _register_on_import():
      extension.register_model_extension('dynamic_mod_arch')(
          DynamicModExtension
      )

    fake_mod._register_on_import = _register_on_import  # pylint: disable=protected-access
    sys.modules[mod_name] = fake_mod
    try:
      with mock.patch.object(
          extension.importlib,
          'import_module',
          side_effect=lambda name: _register_on_import()
          if name == mod_name
          else None,
      ):
        exp_cfg = ExportableModuleConfig(
            model='dummy',
            extension_modules=f' {mod_name} , ',
        )
        self.assertEqual(exp_cfg.extension_modules, [mod_name])
        cls = exportables.get_speech_model_cls('dynamic_mod_arch', exp_cfg)
        self.assertIs(cls, _DummySpeechModel)
    finally:
      sys.modules.pop(mod_name, None)

  def test_entry_point_discovery_for_oss_wheels(self):

    class WheelPluginExtension(ModelExtension):
      model_types = ('oss_wheel_arch',)

      def get_tts_model_cls(self, model_type):
        return _DummyTtsModel

      @classmethod
      def is_matching_tts_checkpoint(cls, config_dict, model_path):
        return bool(config_dict.get('custom_tts_flag'))

      def get_image_gen_model_cls(self, model_type):
        return _DummyImageGenModel

    fake_ep = mock.MagicMock()
    fake_ep.name = 'oss_wheel_arch'
    fake_ep.load.return_value = WheelPluginExtension

    extension._ENTRY_POINTS_LOADED = False
    with mock.patch.object(
        extension.importlib_metadata,
        'entry_points',
        return_value=[fake_ep],
    ) as mock_eps:
      inferred = exportables.infer_tts_model_type(
          {'custom_tts_flag': True}, '/tmp/fake_ckpt'
      )
      self.assertEqual(inferred, 'oss_wheel_arch')
      self.assertIs(
          exportables.get_tts_model_cls('oss_wheel_arch'), _DummyTtsModel
      )
      self.assertIs(
          exportables.get_image_gen_model_cls('oss_wheel_arch'),
          _DummyImageGenModel,
      )
      mock_eps.assert_called_once_with(group=extension.ENTRY_POINT_GROUP)

  def test_builtin_extensions_registered(self):
    registered = extension.registered_model_types()
    for expected in (
        'gemma3',
        'gemma3n',
        'gemma4',
        'qwen2',
        'qwen3',
        'qwen3_5',
        'lfm2',
        'lfm2_vl',
        'parakeet_ctc',
        'whisper',
        'qwen3_asr',
        'qwen3_tts',
        'kokoro',
        'bonsai_flux2',
        'flux2_klein',
        'minicpm5',
        'minicpmo',
    ):
      self.assertIn(expected, registered)

  @parameterized.named_parameters(
      (
          'qwen2_cpu_gpu',
          'qwen2',
          {'model_type': 'qwen2'},
          None,
          'cpu_gpu',
          extension.ExportTask.TEXT_GENERATION,
          {
              'use_jinja_template': True,
              'litert_lm_llm_metadata_override': 'qwen2_5',
          },
      ),
      (
          'qwen3_0_6b_cpu_gpu',
          'qwen3',
          {'text_config': {'hidden_size': 1024}},
          None,
          'cpu_gpu',
          extension.ExportTask.TEXT_GENERATION,
          {
              'quantization_recipe': 'dynamic_wi4b32_afp32',
              'use_jinja_template': True,
              'litert_lm_llm_metadata_override': 'qwen3',
          },
      ),
      (
          'qwen3_1_7b_cpu_gpu',
          'qwen3',
          {'hidden_size': 2048},
          None,
          'cpu_gpu',
          extension.ExportTask.TEXT_GENERATION,
          {
              'quantization_recipe': 'dynamic_wi8_afp32',
              'use_jinja_template': True,
              'litert_lm_llm_metadata_override': 'qwen3',
          },
      ),
      (
          'qwen3_4b_npu',
          'qwen3',
          {'hidden_size': 2560},
          None,
          'npu:qualcomm',
          extension.ExportTask.TEXT_GENERATION,
          {
              'quantization_recipe': 'dynamic_wi8_afp32',
              'use_jinja_template': True,
              'litert_lm_llm_metadata_override': 'qwen3',
          },
      ),
      (
          'qwen3_tts_task',
          'qwen3',
          {'hidden_size': 1024},
          extension.ExportTask.TEXT_TO_SPEECH,
          'cpu_gpu',
          extension.ExportTask.TEXT_TO_SPEECH,
          {},
      ),
      (
          'gemma3n_text_override',
          'gemma3n',
          {'model_type': 'gemma3n'},
          extension.ExportTask.TEXT_GENERATION,
          'cpu_gpu',
          extension.ExportTask.TEXT_GENERATION,
          {
              'externalize_embedder': True,
              'single_token_embedder': True,
              'export_vision_encoder': False,
              'use_jinja_template': False,
          },
      ),
      (
          'lfm2_vl_text_override',
          'lfm2_vl',
          {'model_type': 'lfm2_vl'},
          extension.ExportTask.TEXT_GENERATION,
          'cpu_gpu',
          extension.ExportTask.TEXT_GENERATION,
          {
              'quantization_recipe': 'dynamic_wi4b32_afp32',
              'export_vision_encoder': False,
              'auto_model_override': 'AutoModelForImageTextToText',
              'use_jinja_template': True,
              'litert_lm_llm_metadata_override': 'lfm2',
          },
      ),
      (
          'gemma4_text_only',
          'gemma4',
          {'model_type': 'gemma4', 'vision_config': None},
          None,
          'cpu_gpu',
          extension.ExportTask.TEXT_GENERATION,
          {
              'quantization_recipe': 'dynamic_wi4b32_afp32',
              'externalize_embedder': True,
              'single_token_embedder': True,
              'export_vision_encoder': False,
              'export_audio_encoder': False,
              'use_jinja_template': True,
              'jinja_chat_template_override': (
                  'litert-community/gemma-4-E2B-it-litert-lm'
              ),
          },
      ),
      (
          'gemma4_vision',
          'gemma4',
          {'model_type': 'gemma4', 'vision_config': {'hidden_size': 768}},
          None,
          'cpu_gpu',
          extension.ExportTask.IMAGE_TEXT_TO_TEXT,
          {
              'quantization_recipe': 'dynamic_wi4b32_afp32',
              'externalize_embedder': True,
              'single_token_embedder': True,
              'export_vision_encoder': True,
              'export_audio_encoder': False,
              'use_jinja_template': True,
              'jinja_chat_template_override': (
                  'litert-community/gemma-4-E2B-it-litert-lm'
              ),
          },
      ),
      (
          'gemma4_vision_text_override',
          'gemma4',
          {'model_type': 'gemma4', 'vision_config': {'hidden_size': 768}},
          extension.ExportTask.TEXT_GENERATION,
          'cpu_gpu',
          extension.ExportTask.TEXT_GENERATION,
          {
              'quantization_recipe': 'dynamic_wi4b32_afp32',
              'externalize_embedder': True,
              'single_token_embedder': True,
              'export_vision_encoder': False,
              'export_audio_encoder': False,
              'use_jinja_template': True,
              'jinja_chat_template_override': (
                  'litert-community/gemma-4-E2B-it-litert-lm'
              ),
          },
      ),
      (
          'gemma4_multimodal_audio_vision',
          'gemma4',
          {
              'model_type': 'gemma4',
              'vision_config': {'hidden_size': 768},
              'audio_config': {'hidden_size': 512},
          },
          None,
          'cpu_gpu',
          extension.ExportTask.MULTIMODAL_LM,
          {
              'quantization_recipe': 'dynamic_wi4b32_afp32',
              'externalize_embedder': True,
              'single_token_embedder': True,
              'export_vision_encoder': True,
              'export_audio_encoder': True,
              'use_jinja_template': True,
              'jinja_chat_template_override': (
                  'litert-community/gemma-4-E2B-it-litert-lm'
              ),
          },
      ),
      (
          'whisper_small_and_medium_asr',
          'whisper',
          {'model_type': 'whisper', 'd_model': 768, 'num_mel_bins': 80},
          None,
          'cpu_gpu',
          extension.ExportTask.AUTOMATIC_SPEECH_RECOGNITION,
          {
              'input_sec': 30.0,
          },
      ),
  )
  def test_builtin_get_export_defaults(
      self,
      model_type,
      config_dict,
      task,
      target,
      expected_task,
      expected_kwargs,
  ):
    ext = extension.get_model_extension(model_type)
    self.assertIsNotNone(ext)
    defaults = ext.get_export_defaults(config_dict, task=task, target=target)
    self.assertIsNotNone(defaults)
    self.assertEqual(defaults.task, expected_task)
    self.assertEqual(dict(defaults.export_kwargs), expected_kwargs)

  def test_non_text_generation_checkpoint_matching_and_section_types(self):

    class CustomDiffusionExtension(ModelExtension):
      model_types = ('custom_diffusion',)

      def get_image_gen_model_cls(self, model_type):
        return _DummyImageGenModel

      def get_litert_lm_section_types(self):
        return {'custom_denoiser': 'tf_lite_custom_denoiser'}

      @classmethod
      def match_checkpoint(cls, model_path, task=None, config_dict=None):
        return (
            str(task) == 'text_to_image'
            and config_dict is not None
            and config_dict.get('_class_name') == 'CustomDiffusionPipeline'
        )

    exp_cfg = ExportableModuleConfig(
        model='dummy',
        model_extension=CustomDiffusionExtension(),
    )
    inferred = exportables.infer_model_type(
        model_path='/tmp/custom_diff',
        task='text_to_image',
        config_dict={'_class_name': 'CustomDiffusionPipeline'},
        export_config=exp_cfg,
    )
    self.assertEqual(inferred, 'custom_diffusion')
    ext = extension.resolve_model_extension('custom_diffusion', exp_cfg)
    self.assertIsNotNone(ext)
    self.assertEqual(
        ext.get_litert_lm_section_types(),
        {'custom_denoiser': 'tf_lite_custom_denoiser'},
    )

  def test_load_extension_from_py_file_and_auto_register(self):
    temp_dir = self.create_tempdir().full_path
    ext_file = os.path.join(temp_dir, 'bare_model_ext.py')
    with open(ext_file, 'w') as f:
      f.write(
          textwrap.dedent("""
          from litert_torch.generative.export_hf import model_ext

          class BareFileExtension(model_ext.ModelExtension):
            model_types = ('bare_file_arch',)
            extra_kwargs_keys = ('bare_file_flag',)
          """)
      )

    extension.load_extension_modules(ext_file)
    exp_cfg = ExportableModuleConfig(
        model='dummy',
        extension_modules=ext_file,
        extra_kwargs={'bare_file_flag': 'ok'},
    )
    self.assertIsNotNone(extension.get_model_extension('bare_file_arch'))
    self.assertEqual(exp_cfg.extra_kwargs['bare_file_flag'], 'ok')

    # Verify an undecorated subclass in `--extension_modules` overrides an
    # existing model_type registration and registers its `extra_kwargs_keys`.
    override_file = os.path.join(temp_dir, 'override_bare_ext.py')
    with open(override_file, 'w') as f:
      f.write(textwrap.dedent("""
          from litert_torch.generative.export_hf import model_ext


          class OverrideBareFileExtension(model_ext.ModelExtension):
            model_types = ('bare_file_arch',)
            extra_kwargs_keys = ('override_bare_flag',)
          """))
    extension.load_extension_modules(override_file)
    override_cfg = ExportableModuleConfig(
        model='dummy',
        extension_modules=override_file,
        extra_kwargs={'override_bare_flag': 'overridden'},
    )
    self.assertEqual(
        override_cfg.extra_kwargs['override_bare_flag'], 'overridden'
    )
    self.assertEqual(
        type(extension.get_model_extension('bare_file_arch')).__name__,
        'OverrideBareFileExtension',
    )

  def test_composite_extension_merges_zero_touch_hooks(self):

    class BaseZeroTouchExt(ModelExtension):
      extra_kwargs_keys = ('flag_a',)
      checkpoint_key_prefixes = ('backbone.',)
      fused_weight_specs = (extension.FusedWeightSpec('w13', ('w1', 'w3')),)
      is_causal_text_model = True
      sliding_window_layers = 'all'

      def resolve_checkpoint_tensor(self, param_name, try_load):
        if param_name == 'base_tensor':
          return torch.ones(2)
        return None

    class OverrideZeroTouchExt(ModelExtension):
      extra_kwargs_keys = ('flag_b',)
      checkpoint_key_prefixes = ('decoder.',)
      fused_weight_specs = (
          extension.FusedWeightSpec('col_ab', ('col_a', 'col_b'), dim=1),
      )
      is_causal_text_model = False
      sliding_window_layers = 'none'

      def resolve_checkpoint_tensor(self, param_name, try_load):
        if param_name == 'override_tensor':
          return torch.zeros(3)
        return None

      def load_config(self, model_path, export_config, trust_remote_code=False):
        return transformers.PretrainedConfig(model_type='merged_arch')

      def get_hf_model_cls(self, task, model_config, export_config):
        return _DummySpeechModel

    comp = extension.compose_extensions(
        BaseZeroTouchExt(), OverrideZeroTouchExt()
    )
    self.assertEqual(comp.extra_kwargs_keys, ('flag_a', 'flag_b'))
    self.assertEqual(
        comp.checkpoint_key_prefixes, ('backbone.', 'decoder.')
    )
    # Override extension specs come first so they take precedence when tried in
    # order by HFCheckpointWeightsLoader.
    self.assertEqual(
        [s.fused_name for s in comp.fused_weight_specs], ['col_ab', 'w13']
    )
    dummy_cfg = ExportableModuleConfig(model='dummy')
    self.assertFalse(comp.is_causal_text_model)
    self.assertEqual(comp.sliding_window_layers, 'none')
    self.assertEqual(
        comp.resolve_checkpoint_tensor('base_tensor', lambda _: None).shape,
        torch.Size([2]),
    )
    self.assertEqual(
        comp.resolve_checkpoint_tensor('override_tensor', lambda _: None).shape,
        torch.Size([3]),
    )
    loaded_cfg = comp.load_config('/tmp/fake', dummy_cfg)
    self.assertEqual(loaded_cfg.model_type, 'merged_arch')
    self.assertIs(
        comp.get_hf_model_cls('text_generation', loaded_cfg, dummy_cfg),
        _DummySpeechModel,
    )

  def test_zero_touch_out_of_tree_new_model_end_to_end(self):
    temp_dir = self.create_tempdir().full_path
    ckpt_dir = os.path.join(temp_dir, 'ckpt')
    os.makedirs(ckpt_dir, exist_ok=True)

    with open(os.path.join(ckpt_dir, 'config.json'), 'w') as f:
      json.dump(
          {
              'model_type': 'zero_touch_arch',
              'vocab_size': 8,
              'hidden_size': 4,
              'intermediate_size': 6,
          },
          f,
      )

    # Minimal fast tokenizer JSON so out-of-tree checkpoints without a built-in
    # AutoTokenizer mapping still load cleanly.
    with open(os.path.join(ckpt_dir, 'tokenizer.json'), 'w') as f:
      json.dump(
          {
              'version': '1.0',
              'truncation': None,
              'padding': None,
              'added_tokens': [],
              'normalizer': None,
              'pre_tokenizer': {'type': 'Whitespace'},
              'post_processor': None,
              'decoder': None,
              'model': {
                  'type': 'WordLevel',
                  'vocab': {'<unk>': 0, '<bos>': 1, '<eos>': 2, 'hi': 3},
                  'unk_token': '<unk>',
              },
          },
          f,
      )

    ckpt_tensors = {
        'backbone.embed_tokens.weight': torch.randn(8, 4),
        'backbone.layers.0.w1.weight': torch.randn(6, 4),
        'backbone.layers.0.w3.weight': torch.randn(6, 4),
        'backbone.layers.0.layer_scale': torch.tensor([1.5]),
    }
    safetensors.torch.save_file(
        ckpt_tensors, os.path.join(ckpt_dir, 'model.safetensors')
    )

    ext_py = os.path.join(temp_dir, 'zero_touch_ext.py')
    with open(ext_py, 'w') as f:
      f.write(
          textwrap.dedent("""
          import dataclasses
          import json
          import os
          from litert_torch.generative.export_hf import model_ext
          import torch
          from torch import nn
          import transformers


          class ZeroTouchConfig(transformers.PretrainedConfig):
            model_type = 'zero_touch_arch'


          class _ZeroTouchLayer(nn.Module):

            def __init__(self, hidden_size: int, intermediate_size: int):
              super().__init__()
              self.w13 = nn.Linear(hidden_size, intermediate_size * 2, bias=False)
              self.register_buffer('layer_scale', torch.ones(1))


          class ZeroTouchCausalLM(nn.Module):
            _can_compile_fullgraph = True
            _supports_attention_backend = True

            def __init__(self, config: ZeroTouchConfig):
              super().__init__()
              self.config = config
              self.embed_tokens = nn.Embedding(
                  config.vocab_size, config.hidden_size
              )
              self.layers = nn.ModuleList([
                  _ZeroTouchLayer(config.hidden_size, config.intermediate_size)
              ])
              self.lm_head = nn.Linear(
                  config.hidden_size, config.vocab_size, bias=False
              )
              self.lm_head.weight = self.embed_tokens.weight

            def get_input_embeddings(self):
              return self.embed_tokens

            def get_output_embeddings(self):
              return self.lm_head


          class ZeroTouchExtension(model_ext.ModelExtension):
            model_types = ('zero_touch_arch',)
            extra_kwargs_keys = ('zero_touch_scale',)
            is_causal_text_model = True
            checkpoint_key_prefixes = ('backbone.',)
            fused_weight_specs = (
                model_ext.FusedWeightSpec('w13', ('w1', 'w3')),
            )

            def load_config(
                self, model_path, export_config, trust_remote_code=False
            ):
              with open(os.path.join(model_path, 'config.json'), 'r') as cfg_f:
                return ZeroTouchConfig.from_dict(json.load(cfg_f))

            def get_hf_model_cls(self, task, model_config, export_config):
              return ZeroTouchCausalLM

            def update_export_config(self, export_config, model_config):
              return dataclasses.replace(
                  export_config, externalize_embedder=True
              )
          """)
      )

    # 1. Verify Converter V2 meta loading + custom fused/prefixed weights + CLI
    # extra_kwargs_keys purely from the standalone .py extension file.
    extension.load_extension_modules(ext_py)
    v2_cfg = ExportableModuleConfig(
        model=ckpt_dir,
        output_dir=os.path.join(temp_dir, 'out_v2'),
        extension_modules=ext_py,
        use_v2=True,
        bundle_litert_lm=False,
        extra_kwargs={'zero_touch_scale': 2.5},
    )
    artifacts_v2 = export_lib.load_model(ckpt_dir, v2_cfg)
    self.assertEqual(artifacts_v2.model_config.model_type, 'zero_touch_arch')
    self.assertTrue(
        all(p.is_meta for p in artifacts_v2.model.parameters())
    )
    self.assertIsNotNone(artifacts_v2.weights_loader)
    torch.testing.assert_close(
        artifacts_v2.model.layers[0].layer_scale,
        ckpt_tensors['backbone.layers.0.layer_scale'],
    )
    torch.testing.assert_close(
        artifacts_v2.weights_loader('model.layers.0.w13.weight'),
        torch.cat(
            [
                ckpt_tensors['backbone.layers.0.w1.weight'],
                ckpt_tensors['backbone.layers.0.w3.weight'],
            ],
            dim=0,
        ),
    )
    torch.testing.assert_close(
        artifacts_v2.weights_loader('model.lm_head.weight'),
        ckpt_tensors['backbone.embed_tokens.weight'],
    )
    artifacts_v2.weights_loader.close()

    # 2. Verify eager (use_v2=False) parameter loading onto custom nn.Module
    # AND task list rebuilding when update_export_config flips
    # externalize_embedder=True.
    v1_cfg = ExportableModuleConfig(
        model=ckpt_dir,
        output_dir=os.path.join(temp_dir, 'out_v1'),
        extension_modules=ext_py,
        use_v2=False,
        bundle_litert_lm=False,
        extra_kwargs={'zero_touch_scale': 1.0},
    )
    initial_tasks, _ = export_pkg._build_export_tasks(v1_cfg)  # pylint: disable=protected-access
    self.assertNotIn(export_lib.export_embedder_model, initial_tasks)

    called_steps: list[str] = []

    def _record_step(name):
      def _fn(src, cfg, out):
        del src, cfg
        called_steps.append(name)
        return out

      return _fn

    with (
        mock.patch.object(
            export_lib,
            'export_embedder_model',
            side_effect=_record_step('embedder'),
        ),
        mock.patch.object(
            export_lib,
            'export_additional_models',
            side_effect=_record_step('additional'),
        ),
        mock.patch.object(
            export_lib,
            'export_text_prefill_decode_model',
            side_effect=_record_step('prefill_decode'),
        ),
        mock.patch.object(
            export_lib,
            'export_tokenizer',
            side_effect=_record_step('tokenizer'),
        ),
    ):
      rebuilt_initial_tasks, _ = export_pkg._build_export_tasks(v1_cfg)  # pylint: disable=protected-access
      export_pkg.run_export_tasks(rebuilt_initial_tasks, v1_cfg)

    self.assertEqual(
        called_steps,
        ['embedder', 'additional', 'prefill_decode', 'tokenizer'],
    )

  def test_assert_v2_weights_resolvable_reports_missing_fused_spec(self):
    model = _W13Model()
    with self.assertRaisesRegex(
        AssertionError,
        r'2 parameter\(s\)[\s\S]*model\.layers\.0\.gate_up_proj\.weight: not'
        r' found[\s\S]*model\.layers\.1\.gate_up_proj\.weight: not found',
    ):
      ext_testing.assert_v2_weights_resolvable(_W13FusingExtension(), model)
    # `patch_model` is restored even when the check fails.
    self.assertIsInstance(model.layers[0], _W13Mlp)

  def test_assert_v2_weights_resolvable_with_fused_spec(self):
    resolved = ext_testing.assert_v2_weights_resolvable(
        _W13FusingExtensionWithSpec(), _W13Model()
    )
    self.assertEqual(
        resolved,
        [
            'model.layers.0.gate_up_proj.weight',
            'model.layers.0.w2.weight',
            'model.layers.1.gate_up_proj.weight',
            'model.layers.1.w2.weight',
        ],
    )

  def test_assert_v2_weights_resolvable_builtin_qwen3_defaults(self):
    ext = builtin_extensions.Qwen3Extension()
    qwen3_cfg = transformers.Qwen3Config(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
    )
    with ext.patch_context():
      tiny_model = transformers.Qwen3ForCausalLM(qwen3_cfg).eval()
    resolved = ext_testing.assert_v2_weights_resolvable(ext, tiny_model)
    self.assertIn('model.model.layers.0.mlp.gate_up_proj.weight', resolved)
    self.assertIn('model.model.layers.0.self_attn.qkv_proj.weight', resolved)

  def test_assert_patch_numerical_parity_and_tiny_prefill_decode_export(self):
    ext = builtin_extensions.Qwen3Extension()
    qwen3_cfg = transformers.Qwen3Config(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
    )
    with ext.patch_context():
      tiny_model = transformers.Qwen3ForCausalLM(qwen3_cfg).eval()

    export_cfg = ExportableModuleConfig(
        model='dummy',
        prefill_lengths=[8],
        cache_length=16,
        cache_lengths=[16],
        externalize_embedder=True,
        fuse_gate_up=True,
        fuse_qkv=True,
    )
    sample_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    ext_testing.assert_patch_numerical_parity(
        ext=ext,
        model=tiny_model,
        sample_kwargs={'input_ids': sample_ids, 'use_cache': False},
        export_config=export_cfg,
    )

    exported_programs = ext_testing.assert_tiny_prefill_decode_torch_export(
        ext=ext,
        model=tiny_model,
        model_config=qwen3_cfg,
        export_config=export_cfg,
    )
    self.assertIn('prefill_8', exported_programs)
    self.assertIn('decode', exported_programs)

  def test_prefill_exports_with_a_dynamic_length_from_one(self):
    qwen3_cfg = transformers.Qwen3Config(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=64,
    )
    export_cfg = ExportableModuleConfig(
        model='dummy',
        prefill_lengths=[8],
        cache_length=16,
        enable_dynamic_shape=True,
        apply_gpu_composites=False,
    )
    with (
        torch.no_grad(),
        patches.get_patch_context(qwen3_cfg.model_type, export_cfg),
    ):
      model = transformers.Qwen3ForCausalLM(qwen3_cfg).eval()
      with patches.patch_model(model, qwen3_cfg.model_type, export_cfg):
        model.set_attn_implementation('lrt_transposed_attention')
        prefill_cls, _ = export_lib.get_prefill_decode_exportable_cls(
            qwen3_cfg, export_cfg
        )
        prefill = prefill_cls(model, export_cfg).eval()
        inputs, dynamic_shapes = prefill.get_sample_inputs(qwen3_cfg)['prefill']
        self.assertEqual(dynamic_shapes['tokens'][1].min, 1)
        exported = torch.export.export(
            prefill, args=(), kwargs=inputs, dynamic_shapes=dynamic_shapes
        ).module()

        for length in (1, 2):
          with self.subTest(length=length):
            short_inputs, _ = prefill.get_sample_inputs(qwen3_cfg)['prefill']
            short_inputs['tokens'] = short_inputs['tokens'][:, :length]
            short_inputs['input_pos'] = torch.arange(
                length, dtype=short_inputs['input_pos'].dtype
            )
            short_inputs['mask'] = short_inputs['mask'][:, :, :length, :]
            outputs = torch.utils._pytree.tree_leaves(exported(**short_inputs))
            self.assertNotEmpty(outputs)
            for output in outputs:
              self.assertTrue(torch.isfinite(output).all())

  def test_prefill_external_embedder_exports_with_dynamic_length_from_one(self):
    qwen3_cfg = transformers.Qwen3Config(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=64,
    )
    export_cfg = ExportableModuleConfig(
        model='dummy',
        prefill_lengths=[8],
        cache_length=16,
        enable_dynamic_shape=True,
        externalize_embedder=True,
        apply_gpu_composites=False,
    )
    with (
        torch.no_grad(),
        patches.get_patch_context(qwen3_cfg.model_type, export_cfg),
    ):
      model = transformers.Qwen3ForCausalLM(qwen3_cfg).eval()
      with patches.patch_model(model, qwen3_cfg.model_type, export_cfg):
        model.set_attn_implementation('lrt_transposed_attention')
        prefill_cls, _ = export_lib.get_prefill_decode_exportable_cls(
            qwen3_cfg, export_cfg
        )
        prefill = prefill_cls(model, export_cfg).eval()
        inputs, dynamic_shapes = prefill.get_sample_inputs(qwen3_cfg)['prefill']
        self.assertEqual(dynamic_shapes['embeddings'][1].min, 1)
        exported = torch.export.export(
            prefill, args=(), kwargs=inputs, dynamic_shapes=dynamic_shapes
        ).module()

        for length in (1, 2):
          with self.subTest(length=length):
            short_inputs, _ = prefill.get_sample_inputs(qwen3_cfg)['prefill']
            short_inputs['embeddings'] = short_inputs['embeddings'][
                :, :length, :
            ]
            short_inputs['input_pos'] = torch.arange(
                length, dtype=short_inputs['input_pos'].dtype
            )
            short_inputs['mask'] = short_inputs['mask'][:, :, :length, :]
            outputs = torch.utils._pytree.tree_leaves(exported(**short_inputs))
            self.assertNotEmpty(outputs)
            for output in outputs:
              self.assertTrue(torch.isfinite(output).all())

  def test_prefill_valid_mask_with_tokens(self):
    model = torch.nn.Module()
    model.config = types.SimpleNamespace(pad_token_id=0)
    prefill = exportable_module.LiteRTExportableModuleForDecoderOnlyLMPrefill(
        model, ExportableModuleConfig(model='dummy')
    )
    for positions, expected in (
        ([0], [[True]]),
        ([5], [[True]]),
        ([0, 1, 2], [[True, True, True]]),
        ([0, 1, 2, 0, 0], [[True, True, True, False, False]]),
        ([3, 4, 5, 0], [[True, True, True, False]]),
        ([7, 0], [[True, False]]),
        ([0, 2, 1], [[True, True, False]]),
    ):
      with self.subTest(input_pos=positions):
        inputs = prefill.adapt_inputs(
            tokens=torch.zeros((1, len(positions)), dtype=torch.int32),
            embeddings=None,
            input_pos=torch.tensor(positions, dtype=torch.int32),
            kv_cache=mock.Mock(),
            mask=None,
        )
        torch.testing.assert_close(
            inputs['valid_mask'], torch.tensor(expected, dtype=torch.bool)
        )

  def test_sliding_window_ring_buffer_mask_uses_position_valid_mask(self):
    model = torch.nn.Module()
    model.config = types.SimpleNamespace(
        pad_token_id=0,
        sliding_window=4,
        layer_types=['sliding_attention', 'full_attention'],
        model_type='gemma3_text',
    )
    export_cfg = ExportableModuleConfig(
        model='dummy',
        sliding_window_ring_buffer_size=32,
    )
    prefill = exportable_module.LiteRTExportableModuleForDecoderOnlyLMPrefill(
        model, export_cfg
    )
    positions = torch.tensor([0, 1, 2, 0], dtype=torch.int32)
    with_pad_tokens = prefill.adapt_inputs(
        tokens=torch.zeros((1, 4), dtype=torch.int32),
        embeddings=None,
        input_pos=positions,
        kv_cache=mock.Mock(),
        mask=torch.zeros((1, 1, 4, 36), dtype=torch.float32),
        use_bool_mask=True,
    )
    without_tokens = prefill.adapt_inputs(
        tokens=None,
        embeddings=torch.zeros((1, 4, 8), dtype=torch.float32),
        input_pos=positions,
        kv_cache=mock.Mock(),
        mask=torch.zeros((1, 1, 4, 36), dtype=torch.float32),
        use_bool_mask=True,
    )
    torch.testing.assert_close(
        with_pad_tokens['attention_mask']['sliding_attention'],
        without_tokens['attention_mask']['sliding_attention'],
    )
    # Right block (last 4 columns) marks real rows 0..2 valid and row 3 padded.
    right_mask = with_pad_tokens['attention_mask']['sliding_attention'][
        0, 0, :, -4:
    ]
    expected_right = torch.tensor(
        [
            [True, False, False, False],
            [True, True, False, False],
            [True, True, True, False],
            [False, False, False, False],
        ],
        dtype=torch.bool,
    )
    torch.testing.assert_close(right_mask, expected_right)

  def test_inspector_analyzes_checkpoint_and_runs_dry_run_export(self):
    temp_dir = self.create_tempdir().full_path
    qwen3_cfg = {
        'model_type': 'qwen3',
        'architectures': ['Qwen3ForCausalLM'],
        'vocab_size': 64,
        'hidden_size': 16,
        'intermediate_size': 32,
        'num_hidden_layers': 4,
        'num_attention_heads': 2,
        'num_key_value_heads': 2,
        'head_dim': 8,
        'max_position_embeddings': 64,
    }
    with open(os.path.join(temp_dir, 'config.json'), 'w') as f:
      json.dump(qwen3_cfg, f)
    safetensors.torch.save_file(
        {'backbone.layers.0.weight': torch.ones(4, 4)},
        os.path.join(temp_dir, 'model.safetensors'),
    )

    report = inspector.inspect_model_architecture(
        model=temp_dir,
        run_dry_run_export=True,
    )
    self.assertEqual(report.model_type, 'qwen3')
    self.assertEqual(report.registered_extension_cls, 'Qwen3Extension')
    self.assertIn('backbone.', report.unrecognized_safetensors_prefixes)
    self.assertTrue(report.dry_run_results)
    self.assertTrue(report.dry_run_results[0].passed)
    md = report.to_markdown()
    self.assertIn('Qwen3Extension', md)
    self.assertIn("checkpoint_key_prefixes = ('backbone.',)", md)

  def test_sliding_window_layers_extension_hook_enables_sliding_window(self):
    @extension.register_model_extension(override=True)
    class _UniformSwaExt(ModelExtension):
      model_types = ('custom_swa_arch',)
      sliding_window_layers = 'all'

    del _UniformSwaExt
    cfg = transformers.PretrainedConfig(
        model_type='custom_swa_arch',
        sliding_window=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        hidden_size=32,
    )
    export_cfg = ExportableModuleConfig(
        model='dummy',
        cache_length=256,
        sliding_window_ring_buffer_size=128,
    )
    mod = exportable_module.LiteRTExportableModuleForDecoderOnlyLMPrefill(
        model=torch.nn.Module(),
        export_config=export_cfg,
    )
    self.assertTrue(mod._has_sliding_window(cfg))

    # Verify `_apply_extension_config_defaults` normalizes `layer_types` on
    # loaded configs and `build_executor_metadata` emits local KV cache states.
    ext_instance = extension.resolve_model_extension(cfg, export_cfg)
    export_lib._apply_extension_config_defaults(cfg, ext_instance)  # pylint: disable=protected-access
    self.assertEqual(
        cfg.layer_types, ['sliding_attention', 'sliding_attention']
    )

    # Without the extension hook (or when set to 'none'), a non-Mistral model
    # without `layer_types` defaults to False.
    cfg_no_ext = transformers.PretrainedConfig(
        model_type='unregistered_swa_arch',
        sliding_window=128,
    )
    self.assertFalse(mod._has_sliding_window(cfg_no_ext))

  def test_shrink_config_preserves_distinct_layer_types_and_clamps_token_ids(
      self,
  ):
    tri_hybrid_cfg = transformers.PretrainedConfig.from_dict({
        'model_type': 'lfm3_like',
        'vocab_size': 256,
        'pad_token_id': 124893,
        'bos_token_id': 124800,
        'eos_token_id': [124801, 124809],
        'num_hidden_layers': 24,
        'layer_types': (
            [
                'conv',
                'conv',
                'sliding_attention',
                'conv',
                'full_attention',
            ]
            + ['conv'] * 19
        ),
        'dtype': 'bfloat16',
    })
    shrunk = inspector._shrink_config_for_tiny_model(tri_hybrid_cfg)  # pylint: disable=protected-access
    self.assertEqual(shrunk.num_hidden_layers, 3)
    self.assertEqual(
        shrunk.layer_types,
        ['conv', 'sliding_attention', 'full_attention'],
    )
    self.assertEqual(shrunk.pad_token_id, 0)
    self.assertEqual(shrunk.bos_token_id, 1)
    self.assertEqual(shrunk.eos_token_id, [2, 2])
    self.assertEqual(shrunk.dtype, torch.float32)

  def test_assert_patch_numerical_parity_casts_bfloat16_models_to_fp32(self):
    ext = builtin_extensions.Qwen3Extension()
    qwen3_cfg = transformers.Qwen3Config(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
    )
    with ext.patch_context():
      bf16_model = (
          transformers.Qwen3ForCausalLM(qwen3_cfg).to(torch.bfloat16).eval()
      )
    export_cfg = ExportableModuleConfig(
        model='dummy',
        externalize_embedder=True,
        fuse_gate_up=True,
        fuse_qkv=True,
    )
    sample_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    ext_testing.assert_patch_numerical_parity(
        ext=ext,
        model=bf16_model,
        sample_kwargs={'input_ids': sample_ids, 'use_cache': False},
        export_config=export_cfg,
        atol=1e-4,
        rtol=1e-4,
    )
    # Original model remains in bfloat16 after parity check and restoration.
    self.assertEqual(next(bf16_model.parameters()).dtype, torch.bfloat16)

  def test_generate_extension_skeleton_sanitizes_hyphenated_model_type(self):
    skeleton = inspector._generate_extension_skeleton(  # pylint: disable=protected-access
        model_type='qwen2-vl',
        unrecognized_prefixes=(),
        unpatched_rmsnorm_classes=('Qwen2VLTextRMSNorm',),
        has_dual_rope_attrs=False,
        rotary_accepts_layer_type=True,
        has_dual_rope_parameters=False,
        has_auto_map=True,
        architectures=('Qwen2VLForConditionalGeneration',),
        mlp_proj_names=('w1', 'w2', 'w3'),
    )
    # Must be syntactically valid Python even with a hyphenated model_type.
    compile(skeleton, '<skeleton>', 'exec')
    self.assertIn('class Qwen2VlExtension(extension.ModelExtension):', skeleton)
    self.assertIn('def _find_qwen2_vl_modeling_module():', skeleton)
    self.assertIn('mod = _find_qwen2_vl_modeling_module()', skeleton)

  def test_skeleton_rmsnorm_patch_needs_a_single_input_forward(self):
    class _RMSNorm(torch.nn.Module):

      def forward(self, hidden_states):
        return hidden_states

    class _RMSNormGated(torch.nn.Module):

      def forward(self, hidden_states, gate=None):
        del gate
        return hidden_states

    self.assertTrue(
        inspector._forward_takes_only_hidden_states(_RMSNorm)  # pylint: disable=protected-access
    )
    self.assertFalse(
        inspector._forward_takes_only_hidden_states(_RMSNormGated)  # pylint: disable=protected-access
    )

  def test_tiny_prefill_decode_export_auto_enables_gpu_composites_after_update_export_config(
      self,
  ):
    class _RingBufferInUpdateConfigExt(builtin_extensions.Gemma3Extension):
      model_types = ('gemma3_text_ring_test',)

      def update_export_config(self, export_config, model_config):
        del model_config
        return dataclasses.replace(
            export_config, sliding_window_ring_buffer_size=32
        )

    ext = _RingBufferInUpdateConfigExt()
    gemma3_cfg = transformers.Gemma3TextConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        sliding_window=8,
        layer_types=['sliding_attention', 'full_attention'],
        max_position_embeddings=64,
    )
    with ext.patch_context():
      tiny_model = transformers.Gemma3ForCausalLM(gemma3_cfg).eval()
    # Default export_config=None; `sliding_window_ring_buffer_size` is only set
    # inside `ext.update_export_config`.
    exported = ext_testing.assert_tiny_prefill_decode_torch_export(
        ext=ext,
        model=tiny_model,
    )
    self.assertIn('decode', exported)

  def test_whisper_metadata_supports_small_medium_and_language_override(self):
    ext = extension.get_model_extension('whisper')
    self.assertIsNotNone(ext)
    speech_cls = ext.get_speech_model_cls('whisper')

    class _FakeHfWhisperModel(torch.nn.Module):

      def __init__(self, num_mel_bins: int = 80):
        super().__init__()
        self.config = types.SimpleNamespace(num_mel_bins=num_mel_bins)

    class _FakeWhisperTokenizer:

      def __init__(self, include_yue: bool = False):
        self._include_yue = include_yue

      def convert_tokens_to_ids(self, token: str) -> int:
        shift = 1 if self._include_yue else 0
        vocab = {
            '<|endoftext|>': 50257,
            '<|startoftranscript|>': 50258,
            '<|en|>': 50259,
            '<|zh|>': 50260,
            '<|ko|>': 50264,
            '<|ja|>': 50266,
            '<|id|>': 50275,
            '<|hi|>': 50276,
            '<|he|>': 50279,
            '<|no|>': 50288,
            '<|yi|>': 50335,
            '<|tl|>': 50348,
            '<|jw|>': 50356,
            '<|translate|>': 50358 + shift,
            '<|transcribe|>': 50359 + shift,
            '<|notimestamps|>': 50363 + shift,
        }
        if self._include_yue:
          vocab['<|yue|>'] = 50358
        return vocab.get(token, -1)

    # Class-level call (`speech_cls.get_speech2text_metadata(speech_cls, cfg)`)
    # without `_model` or `_processor` succeeds and leaves start tokens unset.
    meta_cls = speech_cls.get_speech2text_metadata(
        speech_cls, ExportableModuleConfig(model='openai/whisper-small')
    )
    self.assertTrue(meta_cls.asr_model_type.HasField('whisper'))
    self.assertEmpty(meta_cls.decode_start_token_ids)

    with (
        mock.patch.object(
            transformers.WhisperForConditionalGeneration,
            'from_pretrained',
            return_value=_FakeHfWhisperModel(num_mel_bins=80),
        ),
        mock.patch.object(
            transformers.AutoProcessor,
            'from_pretrained',
            return_value=types.SimpleNamespace(
                tokenizer=_FakeWhisperTokenizer(include_yue=False)
            ),
        ),
    ):
      whisper_v2 = speech_cls('openai/whisper-small')

    meta_default = whisper_v2.get_speech2text_metadata(
        ExportableModuleConfig(model='openai/whisper-small')
    )
    self.assertTrue(meta_default.asr_model_type.HasField('whisper'))
    self.assertFalse(meta_default.log_mel_spectrogram_config.HasField('n_mels'))
    self.assertEqual(
        list(meta_default.decode_start_token_ids), [50258, 50259, 50359, 50363]
    )

    meta_ja = whisper_v2.get_speech2text_metadata(
        ExportableModuleConfig(
            model='openai/whisper-medium',
            extra_kwargs={'whisper_language': 'ja-JP'},
        )
    )
    self.assertEqual(
        list(meta_ja.decode_start_token_ids), [50258, 50266, 50359, 50363]
    )

    for alias, expected_lang_id in (
        ('cmn_hans_cn', 50260),
        ('cn', 50260),
        ('jp', 50266),
        ('kr', 50264),
        ('iw', 50279),
        ('in', 50275),
        ('ji', 50335),
        ('nb-NO', 50288),
        ('jv', 50356),
        ('fil', 50348),
    ):
      meta_alias = whisper_v2.get_speech2text_metadata(
          ExportableModuleConfig(
              model='openai/whisper-small',
              extra_kwargs={'whisper_language': alias},
          )
      )
      self.assertEqual(
          list(meta_alias.decode_start_token_ids),
          [50258, expected_lang_id, 50359, 50363],
      )

    with self.assertRaises(ValueError):
      whisper_v2.get_speech2text_metadata(
          ExportableModuleConfig(
              model='openai/whisper-small',
              extra_kwargs={'whisper_language': 'yue'},
          )
      )

    with (
        mock.patch.object(
            transformers.WhisperForConditionalGeneration,
            'from_pretrained',
            return_value=_FakeHfWhisperModel(num_mel_bins=128),
        ),
        mock.patch.object(
            transformers.AutoProcessor,
            'from_pretrained',
            return_value=types.SimpleNamespace(
                tokenizer=_FakeWhisperTokenizer(include_yue=True)
            ),
        ),
    ):
      whisper_v3 = speech_cls('openai/whisper-large-v3')

    meta_v3_default = whisper_v3.get_speech2text_metadata(
        ExportableModuleConfig(model='openai/whisper-large-v3')
    )
    self.assertEqual(
        list(meta_v3_default.decode_start_token_ids),
        [50258, 50259, 50360, 50364],
    )

    meta_v3_hi = whisper_v3.get_speech2text_metadata(
        ExportableModuleConfig(
            model='openai/whisper-large-v3',
            extra_kwargs={'whisper_language': 'hi'},
        )
    )
    self.assertEqual(meta_v3_hi.log_mel_spectrogram_config.n_mels, 128)
    self.assertEqual(
        list(meta_v3_hi.decode_start_token_ids), [50258, 50276, 50360, 50364]
    )

    meta_v3_yue = whisper_v3.get_speech2text_metadata(
        ExportableModuleConfig(
            model='openai/whisper-large-v3',
            extra_kwargs={'whisper_language': 'yue'},
        )
    )
    self.assertEqual(
        list(meta_v3_yue.decode_start_token_ids), [50258, 50358, 50360, 50364]
    )


class BuiltinQwen3ExtensionContractTest(
    ext_testing.ModelExtensionTestMixin, googletest.TestCase
):
  extension_cls = builtin_extensions.Qwen3Extension


class BuiltinQwen35ExtensionContractTest(
    ext_testing.ModelExtensionTestMixin, googletest.TestCase
):
  extension_cls = builtin_extensions.Qwen3_5Extension


class BuiltinLfm2ExtensionContractTest(
    ext_testing.ModelExtensionTestMixin, googletest.TestCase
):
  extension_cls = builtin_extensions.Lfm2Extension


class BuiltinQwen3AsrExtensionContractTest(
    ext_testing.ModelExtensionTestMixin, googletest.TestCase
):
  extension_cls = builtin_extensions.Qwen3AsrExtension


class BuiltinQwen3TtsExtensionContractTest(
    ext_testing.ModelExtensionTestMixin, googletest.TestCase
):
  extension_cls = builtin_extensions.Qwen3TtsExtension


class BuiltinParakeetCtcExtensionContractTest(
    ext_testing.ModelExtensionTestMixin, googletest.TestCase
):
  extension_cls = builtin_extensions.ParakeetCtcExtension

  def test_patch_context_and_sample_input_duration(self):
    ext = self.get_extension()
    model_cls = ext.get_speech_model_cls('parakeet_ctc')
    self.assertAlmostEqual(
        model_cls.get_sample_input_duration(None, 5.0), 4.99
    )
    attn_funs = transformers.modeling_utils.ALL_ATTENTION_FUNCTIONS
    orig_sdpa = attn_funs.get('sdpa')
    with ext.patch_context():
      self.assertIsNot(attn_funs.get('sdpa'), orig_sdpa)
    self.assertIs(attn_funs.get('sdpa'), orig_sdpa)


class BuiltinParakeetTdtExtensionContractTest(
    ext_testing.ModelExtensionTestMixin, googletest.TestCase
):
  extension_cls = builtin_extensions.ParakeetTdtExtension

  def test_patch_context_and_sample_input_duration(self):
    ext = self.get_extension()
    model_cls = ext.get_speech_model_cls('parakeet_tdt')
    self.assertAlmostEqual(
        model_cls.get_sample_input_duration(None, 5.0), 4.99
    )
    attn_funs = transformers.modeling_utils.ALL_ATTENTION_FUNCTIONS
    orig_sdpa = attn_funs.get('sdpa')
    with ext.patch_context():
      self.assertIsNot(attn_funs.get('sdpa'), orig_sdpa)
    self.assertIs(attn_funs.get('sdpa'), orig_sdpa)


class BuiltinMiniCpmOExtensionContractTest(
    ext_testing.ModelExtensionTestMixin, googletest.TestCase
):
  extension_cls = builtin_extensions.MiniCpmOExtension

  def test_infer_model_type_for_minicpm_o(self):
    self.assertEqual(
        exportables.infer_model_type(
            model_path='openbmb/MiniCPM-o-4_5',
            task='any_to_any',
            config_dict=None,
        ),
        'minicpmo',
    )
    self.assertIsNone(
        exportables.infer_model_type(
            model_path='/tmp/unlabeled_checkpoint',
            task='any_to_any',
            config_dict={'istftnet': {}, 'n_token': 178},
        )
    )

  def test_match_checkpoint_for_minicpm_o(self):
    match = builtin_extensions.MiniCpmOExtension.match_checkpoint
    # `model_type` from config.json wins regardless of path.
    self.assertTrue(
        match('/tmp/any_dir', 'any_to_any', {'model_type': 'minicpmo'})
    )
    # Path heuristic only for unlabeled configs, and only for MiniCPM-o.
    for path in (
        'openbmb/MiniCPM-o-4_5',
        '/data/ckpts/MiniCPM-o-4_5/v1',
        '/tmp/minicpm_o_4p5',
        '/tmp/minicpmo',
    ):
      self.assertTrue(match(path, 'any_to_any', None), path)
    for path in (
        'openbmb/MiniCPM-V-4',
        'openbmb/MiniCPM3-4B',
        'openbmb/MiniCPM4-8B',
        'openbmb/MiniCPM5-1B',
    ):
      self.assertFalse(match(path, 'any_to_any', None), path)
    # Never overrides another declared `model_type`.
    self.assertFalse(
        match(
            '/tmp/minicpm-o-copy',
            'any_to_any',
            {'model_type': 'qwen2_5_omni'},
        )
    )
    # Only applies to `any_to_any`.
    self.assertFalse(match('openbmb/MiniCPM-o-4_5', 'text_generation', None))


class BuiltinBonsaiFlux2ExtensionContractTest(
    ext_testing.ModelExtensionTestMixin, googletest.TestCase
):
  extension_cls = builtin_extensions.BonsaiFlux2Extension

  def test_infer_model_type_for_bonsai_and_default_t2i(self):
    self.assertEqual(
        exportables.infer_model_type(
            model_path='prism-ml/bonsai-image-ternary-4B-unpacked',
            task='text_to_image',
            config_dict={'_class_name': 'Flux2KleinPipeline'},
        ),
        'bonsai_flux2',
    )
    self.assertEqual(
        exportables.infer_model_type(
            model_path='/tmp/custom_t2i_checkpoint',
            task='text_to_image',
            config_dict={'_class_name': 'BonsaiFlux2Pipeline'},
        ),
        'bonsai_flux2',
    )
    self.assertIsNone(
        exportables.infer_model_type(
            model_path='/tmp/unlabeled_checkpoint',
            task='text_to_image',
            config_dict={'istftnet': {}, 'n_token': 178},
        )
    )
    self.assertEqual(
        exportables.infer_model_type(
            model_path='black-forest-labs/FLUX.2-klein-4B',
            task='text_to_image',
            config_dict={'_class_name': 'Flux2KleinPipeline'},
        ),
        'Flux2KleinPipeline',
    )


class BuiltinGemma3nExtensionContractTest(
    ext_testing.ModelExtensionTestMixin, googletest.TestCase
):
  extension_cls = builtin_extensions.Gemma3nExtension

  def test_tiny_prefill_decode_and_per_layer_embedder_with_cpu_gpu_defaults(
      self,
  ):
    ext = self.get_extension()
    gemma3n_cfg = transformers.Gemma3nTextConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=3,
        num_kv_shared_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        hidden_size_per_layer_input=4,
        vocab_size_per_layer_input=64,
        altup_num_inputs=2,
        sliding_window=8,
        layer_types=[
            'sliding_attention',
            'full_attention',
            'full_attention',
        ],
        max_position_embeddings=64,
    )
    with ext.patch_context():
      tiny_model = transformers.Gemma3nForCausalLM(gemma3n_cfg).eval()

    export_cfg = ExportableModuleConfig(
        model='dummy',
        prefill_lengths=[8, 16],
        cache_length=32,
        externalize_embedder=True,
        single_token_embedder=True,
        apply_gpu_composites=True,
        model_extension=ext,
    )
    exported = self.assert_tiny_prefill_decode_torch_export(
        model=tiny_model,
        model_config=gemma3n_cfg,
        export_config=export_cfg,
    )
    self.assertIn('prefill_8', exported)
    self.assertIn('prefill_16', exported)
    self.assertIn('decode', exported)

    per_layer_cls = ext.get_additional_exportables(
        gemma3n_cfg, export_cfg
    )['per_layer_embedder']
    per_layer_mod = per_layer_cls(tiny_model).eval()
    single_inputs = per_layer_mod.get_sample_inputs(gemma3n_cfg, export_cfg)
    self.assertEqual(list(single_inputs.keys()), ['per_layer_embedder'])

    multi_prefill_cfg = dataclasses.replace(
        export_cfg, single_token_embedder=False
    )
    multi_inputs = per_layer_mod.get_sample_inputs(
        gemma3n_cfg, multi_prefill_cfg
    )
    self.assertEqual(
        sorted(multi_inputs.keys()),
        [
            'decode_per_layer_embedder',
            'prefill_per_layer_embedder_16',
            'prefill_per_layer_embedder_8',
        ],
    )

  def test_resolve_cache_handles_legacy_and_v5_24_kwargs(self):
    cache_a = object()
    cache_b = object()

    kwargs = {'cache': cache_a, 'other': 1}
    self.assertIs(patches.resolve_cache(None, kwargs), cache_a)
    self.assertEqual(kwargs, {'other': 1})

    kwargs = {'other': 2}
    self.assertIs(patches.resolve_cache(cache_a, kwargs), cache_a)
    self.assertEqual(kwargs, {'other': 2})

    kwargs = {'cache': cache_a}
    self.assertIs(patches.resolve_cache(cache_a, kwargs), cache_a)
    self.assertEqual(kwargs, {})

    self.assertIsNone(patches.resolve_cache(None, {}))

    with self.assertRaisesRegex(ValueError, 'cache_params.*cache'):
      patches.resolve_cache(
          cache_a, {'cache': cache_b}, legacy_name='cache_params'
      )


if __name__ == '__main__':
  googletest.main()
