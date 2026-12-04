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
"""Unit tests for `export_hf.model_ext.extension_utils`."""

from __future__ import annotations

import os
import re
import tempfile
from unittest import mock

from absl.testing import absltest
import litert_torch
from litert_torch.generative.export_hf.model_ext import extension as extension_lib
from litert_torch.generative.export_hf.model_ext import extension_utils
from litert_torch.generative.export_hf.model_ext import omni_testing
import torch
from torch import nn

try:
  from litert_lm_builder.runtime.proto import any2any_metadata_pb2
except ImportError:
  any2any_metadata_pb2 = None
try:
  from litert_lm_builder.runtime.proto import speech2text_metadata_pb2
except ImportError:
  speech2text_metadata_pb2 = None
try:
  from litert_lm_builder.runtime.proto import text2image_metadata_pb2
except ImportError:
  text2image_metadata_pb2 = None
try:
  from litert_lm_builder.runtime.proto import text2speech_metadata_pb2
except ImportError:
  text2speech_metadata_pb2 = None


class _TinyLinear(nn.Module):

  def __init__(self):
    super().__init__()
    # > 256 elements so weight externalization exercises `TFLiteWeights`.
    self.proj = nn.Linear(32, 32, bias=False)

  def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
    return {'y': self.proj(x)}


class ExtensionUtilsTest(absltest.TestCase):

  def test_match_checkpoint_by_metadata(self):
    # Task filtering rejects disallowed tasks and `None` unless opted in.
    self.assertFalse(
        extension_utils.match_checkpoint_by_metadata(
            'org/my-asr-model',
            task=extension_lib.ExportTask.TEXT_TO_IMAGE,
            config_dict={'model_type': 'my_asr'},
            allowed_tasks=(
                extension_lib.ExportTask.AUTOMATIC_SPEECH_RECOGNITION,
            ),
            model_types=('my_asr',),
        )
    )
    self.assertFalse(
        extension_utils.match_checkpoint_by_metadata(
            'org/my-asr-model',
            task=None,
            config_dict={'model_type': 'my_asr'},
            allowed_tasks=(
                extension_lib.ExportTask.AUTOMATIC_SPEECH_RECOGNITION,
            ),
            model_types=('my_asr',),
        )
    )
    self.assertTrue(
        extension_utils.match_checkpoint_by_metadata(
            'org/my-asr-model',
            task=None,
            config_dict={'model_type': 'my_asr'},
            allowed_tasks=(
                None,
                extension_lib.ExportTask.AUTOMATIC_SPEECH_RECOGNITION,
            ),
            model_types=('my_asr',),
        )
    )
    self.assertFalse(
        extension_utils.match_checkpoint_by_metadata(
            'org/my-asr-model',
            task={'unhashable': True},
            config_dict={'model_type': 'my_asr'},
            allowed_tasks=(
                extension_lib.ExportTask.AUTOMATIC_SPEECH_RECOGNITION,
            ),
            model_types=('my_asr',),
        )
    )
    # Matching by model_type and architecture key.
    self.assertTrue(
        extension_utils.match_checkpoint_by_metadata(
            '/tmp/ckpt',
            task='auto',
            config_dict={'model_type': 'my_asr'},
            allowed_tasks=(
                extension_lib.ExportTask.AUTOMATIC_SPEECH_RECOGNITION,
            ),
            model_types=('my_asr',),
        )
    )
    self.assertTrue(
        extension_utils.match_checkpoint_by_metadata(
            '/tmp/ckpt',
            config_dict={'architecture': 'voxcpm'},
            model_types=('voxcpm',),
        )
    )
    # Matching by architectures and _class_name.
    self.assertTrue(
        extension_utils.match_checkpoint_by_metadata(
            '/tmp/ckpt',
            config_dict={
                'architectures': ['CustomOmniForConditionalGeneration']
            },
            architectures=('CustomOmniForConditionalGeneration',),
        )
    )
    self.assertTrue(
        extension_utils.match_checkpoint_by_metadata(
            '/tmp/ckpt',
            config_dict={'_class_name': 'OmniGen2Pipeline'},
            class_names=('OmniGen2Pipeline',),
        )
    )
    # Matching by path_substrings and regex pattern (str & compiled Pattern).
    self.assertTrue(
        extension_utils.match_checkpoint_by_metadata(
            '/tmp/my_Cosmos3-Edge_ckpt',
            path_pattern=r'cosmos[-_]?3[-_]?edge',
        )
    )
    self.assertTrue(
        extension_utils.match_checkpoint_by_metadata(
            '/tmp/my_Cosmos3-Edge_ckpt',
            path_pattern=re.compile(r'cosmos[-_]?3[-_]?edge', re.IGNORECASE),
        )
    )
    self.assertTrue(
        extension_utils.match_checkpoint_by_metadata(
            '/tmp/local_dir',
            config_dict={'_name_or_path': 'nvidia/Nemotron-3.5-ASR-Streaming'},
            path_substrings=('nemotron-3.5-asr-streaming',),
        )
    )
    self.assertFalse(
        extension_utils.match_checkpoint_by_metadata(
            '/tmp/other',
            config_dict={'model_type': 'llama'},
            model_types=('my_asr',),
            path_substrings=('my_asr',),
        )
    )

  def test_match_checkpoint_by_metadata_rejects_conflicting_config_on_path(
      self,
  ):
    # Conflicting model_type skips path fallback.
    self.assertFalse(
        extension_utils.match_checkpoint_by_metadata(
            '/tmp/my_asr_checkpoint',
            config_dict={'model_type': 'llama'},
            model_types=('my_asr',),
            path_substrings=('my_asr',),
            path_pattern=r'my_asr',
        )
    )
    # Conflicting architecture skips path fallback.
    self.assertFalse(
        extension_utils.match_checkpoint_by_metadata(
            '/tmp/voxcpm_other',
            config_dict={'architecture': 'voxcpm2'},
            model_types=('voxcpm',),
            path_substrings=('voxcpm',),
        )
    )
    # Conflicting _class_name skips path fallback.
    self.assertFalse(
        extension_utils.match_checkpoint_by_metadata(
            '/tmp/omnigen2_comparison',
            config_dict={'_class_name': 'Flux2Pipeline'},
            class_names=('OmniGen2Pipeline',),
            path_substrings=('omnigen2',),
        )
    )
    # Empty/missing model_type still allows path fallback.
    self.assertTrue(
        extension_utils.match_checkpoint_by_metadata(
            '/tmp/my_asr_checkpoint',
            config_dict={'model_type': ''},
            model_types=('my_asr',),
            path_substrings=('my_asr',),
        )
    )
    # Path-only matching (no model_types) still matches arbitrary model_type.
    self.assertTrue(
        extension_utils.match_checkpoint_by_metadata(
            'openbmb/MiniCPM5',
            config_dict={'model_type': 'llama'},
            path_pattern=r'minicpm5',
        )
    )

  def test_match_checkpoint_by_metadata_handles_malformed_config_types(self):
    malformed = {
        'model_type': {'nested': 'dict'},
        'architecture': ['unhashable'],
        'architectures': 'BareStringArchitecture',
        '_class_name': ['NotAStr'],
        '_name_or_path': {'path': 'my_asr'},
    }
    self.assertFalse(
        extension_utils.match_checkpoint_by_metadata(
            '/tmp/unrelated',
            config_dict=malformed,
            model_types=('my_asr',),
            architectures=('BareStringArchitecture',),
            class_names=('MyPipeline',),
            path_substrings=('my_asr',),
        )
    )
    # Bytes for architectures is rejected; non-str list entries are skipped.
    self.assertFalse(
        extension_utils.match_checkpoint_by_metadata(
            '/tmp/unrelated',
            config_dict={'architectures': b'MyArch'},
            architectures=('MyArch',),
        )
    )
    self.assertFalse(
        extension_utils.match_checkpoint_by_metadata(
            '/tmp/unrelated',
            config_dict={'architectures': [{'bad': 1}, 123]},
            architectures=('MyArch',),
        )
    )
    self.assertTrue(
        extension_utils.match_checkpoint_by_metadata(
            '/tmp/unrelated',
            config_dict={'architectures': [{'bad': 1}, 'ValidArch']},
            architectures=('ValidArch',),
        )
    )

  def test_pack_custom_model_metadata_all_capabilities(self):
    if text2speech_metadata_pb2 is None:
      self.skipTest('text2speech_metadata_pb2 not available.')
    payload = text2speech_metadata_pb2.Text2SpeechMetadata(
        output_sample_rate=24000
    )
    candidates = [
        (any2any_metadata_pb2, 'Any2AnyMetadata', 'any2any_model_type'),
        (text2speech_metadata_pb2, 'Text2SpeechMetadata', 'tts_model_type'),
        (text2image_metadata_pb2, 'Text2ImageMetadata', 'image_gen_model_type'),
        (speech2text_metadata_pb2, 'Speech2TextMetadata', 'asr_model_type'),
    ]
    for proto_mod, cls_name, expected_field in candidates:
      if proto_mod is None:
        continue
      metadata_proto = getattr(proto_mod, cls_name)()
      returned = extension_utils.pack_custom_model_metadata(
          metadata_proto, payload
      )
      self.assertIs(returned, metadata_proto)
      unpacked = text2speech_metadata_pb2.Text2SpeechMetadata()
      self.assertTrue(
          getattr(metadata_proto, expected_field).custom_model.Unpack(unpacked)
      )
      self.assertEqual(unpacked.output_sample_rate, 24000)

    with self.assertRaisesRegex(ValueError, 'Cannot locate model_type field'):
      extension_utils.pack_custom_model_metadata(
          payload, payload, model_type_field='nonexistent'
      )
    with self.assertRaisesRegex(ValueError, 'has no `custom_model`'):
      extension_utils.pack_custom_model_metadata(
          payload, payload, model_type_field='output_sample_rate'
      )

  def test_build_litertlm_bundle_and_peek(self):
    if text2speech_metadata_pb2 is None:
      self.skipTest('text2speech_metadata_pb2 not available.')
    with tempfile.TemporaryDirectory() as tmp:
      tflite_path = os.path.join(tmp, 'sub.tflite')
      litert_torch.convert(
          _TinyLinear().eval(),
          sample_kwargs={'x': torch.zeros(1, 32, dtype=torch.float32)},
      ).export(tflite_path)

      tok_path = omni_testing.write_tiny_wordlevel_tokenizer(tmp, vocab_size=16)
      extra_bin = os.path.join(tmp, 'extra.bin')
      with open(extra_bin, 'wb') as f:
        f.write(b'binary-payload')

      meta = text2speech_metadata_pb2.Text2SpeechMetadata(
          output_sample_rate=44100,
          supported_languages=['en-US'],
      )
      bundle_path = os.path.join(tmp, 'nested', 'custom_tts.litertlm')
      orig_build = extension_utils.litertlm_builder.LitertLmFileBuilder.build
      recorded_kwargs: list[dict[str, object]] = []

      def _spy_build(builder_self, stream, **kwargs):
        recorded_kwargs.append(kwargs)
        return orig_build(builder_self, stream, **kwargs)

      with mock.patch.object(
          extension_utils.litertlm_builder.LitertLmFileBuilder,
          'build',
          autospec=True,
          side_effect=_spy_build,
      ):
        out = extension_utils.build_litertlm_bundle(
            bundle_path,
            tflite_sections=[(
                tflite_path,
                text2speech_metadata_pb2.Text2SpeechMetadata.TF_LITE_VOCODER,
            )],
            metadata=meta,
            hf_tokenizer_path=tok_path,
            generic_binary_sections=[('custom_shard', extra_bin)],
            system_metadata={'Authors': 'LiteRT Torch Tests'},
        )
      self.assertEqual(out, bundle_path)
      self.assertTrue(os.path.isfile(bundle_path))
      self.assertEqual(recorded_kwargs, [{'weights_in_model_graph': True}])

      report = omni_testing.inspect_litertlm_bundle(bundle_path)
      self.assertIn('LiteRT Torch Tests', report)
      self.assertIn('custom_shard', report)
      self.assertIn('44100', report)
      self.assertNotIn('TFLiteWeights', report)

      # Explicit `weights_in_model_graph=False` externalizes weights.
      ext_bundle_path = os.path.join(tmp, 'externalized.litertlm')
      extension_utils.build_litertlm_bundle(
          ext_bundle_path,
          tflite_sections=[(
              tflite_path,
              text2speech_metadata_pb2.Text2SpeechMetadata.TF_LITE_VOCODER,
          )],
          metadata=meta,
          weights_in_model_graph=False,
      )
      ext_report = omni_testing.inspect_litertlm_bundle(ext_bundle_path)
      self.assertIn('TFLiteWeights', ext_report)

      # Explicit metadata_kind and SentencePiece tokenizer path.
      sp_path = os.path.join(tmp, 'tokenizer.model')
      with open(sp_path, 'wb') as f:
        f.write(b'fake-sentencepiece-model')
      sp_bundle_path = os.path.join(tmp, 'custom_sp.litertlm')
      out_sp = extension_utils.build_litertlm_bundle(
          sp_bundle_path,
          tflite_sections=[(
              tflite_path,
              text2speech_metadata_pb2.Text2SpeechMetadata.TF_LITE_VOCODER,
          )],
          metadata=meta,
          metadata_kind=' Text2Speech ',
          sp_tokenizer_path=sp_path,
      )
      self.assertEqual(out_sp, sp_bundle_path)
      self.assertTrue(os.path.isfile(sp_bundle_path))
      sp_report = omni_testing.inspect_litertlm_bundle(sp_bundle_path)
      self.assertIn('SP_Tokenizer', sp_report)

      # Invalid explicit metadata_kind and unmapped descriptor error paths.
      with self.assertRaisesRegex(ValueError, 'Unsupported metadata_kind'):
        extension_utils.build_litertlm_bundle(
            os.path.join(tmp, 'bad_kind.litertlm'),
            metadata=meta,
            metadata_kind='unknown_kind',
        )
      with self.assertRaisesRegex(ValueError, 'Cannot infer metadata_kind'):
        extension_utils.build_litertlm_bundle(
            os.path.join(tmp, 'bad_proto.litertlm'),
            metadata=meta.tts_model_type,
        )

  def test_build_litertlm_bundle_atomic_write_cleans_up_on_failure(self):
    with tempfile.TemporaryDirectory() as tmp:
      out_dir = os.path.join(tmp, 'out')
      os.makedirs(out_dir)

      def _failing_build(builder_self, stream, **kwargs):
        del builder_self, kwargs
        stream.write(b'partial-corrupt-bytes')
        stream.flush()
        raise RuntimeError('simulated build failure')

      # Non-existent destination must not be created and temp file is removed.
      new_bundle = os.path.join(out_dir, 'new.litertlm')
      with mock.patch.object(
          extension_utils.litertlm_builder.LitertLmFileBuilder,
          'build',
          autospec=True,
          side_effect=_failing_build,
      ):
        with self.assertRaisesRegex(RuntimeError, 'simulated build failure'):
          extension_utils.build_litertlm_bundle(new_bundle)
      self.assertFalse(os.path.exists(new_bundle))
      self.assertEqual(os.listdir(out_dir), [])

      # Existing destination must remain intact when rebuild fails.
      existing_bundle = os.path.join(out_dir, 'existing.litertlm')
      with open(existing_bundle, 'wb') as f:
        f.write(b'original-good-bundle')
      with mock.patch.object(
          extension_utils.litertlm_builder.LitertLmFileBuilder,
          'build',
          autospec=True,
          side_effect=_failing_build,
      ):
        with self.assertRaisesRegex(RuntimeError, 'simulated build failure'):
          extension_utils.build_litertlm_bundle(existing_bundle)
      with open(existing_bundle, 'rb') as f:
        self.assertEqual(f.read(), b'original-good-bundle')
      self.assertEqual(os.listdir(out_dir), ['existing.litertlm'])


if __name__ == '__main__':
  absltest.main()
