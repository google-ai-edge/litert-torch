# Copyright 2026 The LiteRT Torch Authors. All Rights Reserved.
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
"""Tests for litert_lm_npu_compiler."""

import json
import os
import pathlib
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import flatbuffers
from litert_torch.generative.export_hf.experimental.litert_lm_npu_compiler import litert_lm_npu_compiler

from ai_edge_litert.aot.core import aot_types
from ai_edge_litert.tools import flatbuffer_utils
import litert_lm_builder as litertlm_builder
from litert_lm_builder.runtime.proto import embedding_metadata_pb2
from litert_lm_builder.runtime.proto import llm_metadata_pb2

schema_fb = flatbuffer_utils.schema_fb


def build_dummy_tflite_model(signatures_info: list[tuple[str, int]]) -> bytes:
  """Creates a dummy flatbuffer model with specified signatures."""
  builder = flatbuffers.Builder(1024)

  # Create buffers
  schema_fb.BufferStart(builder)
  buffer0_offset = schema_fb.BufferEnd(builder)
  schema_fb.ModelStartBuffersVector(builder, 1)
  builder.PrependUOffsetTRelative(buffer0_offset)
  buffers_offset = builder.EndVector()

  # Create Operator Codes (required for valid operators)
  schema_fb.OperatorCodeStart(builder)
  schema_fb.OperatorCodeAddBuiltinCode(builder, schema_fb.BuiltinOperator.ADD)
  op_code_offset = schema_fb.OperatorCodeEnd(builder)
  schema_fb.ModelStartOperatorCodesVector(builder, 1)
  builder.PrependUOffsetTRelative(op_code_offset)
  op_codes_offset = builder.EndVector()

  # Create a dummy subgraph for each unique subgraph index in signatures
  subgraph_indices = sorted(list(set([idx for _, idx in signatures_info])))
  if not subgraph_indices:
    subgraph_indices = [0]

  subgraph_offsets = []
  for sg_idx in subgraph_indices:
    # We need some dummy tensors to make it valid
    schema_fb.TensorStart(builder)
    schema_fb.TensorAddType(builder, 0)
    schema_fb.TensorAddBuffer(builder, 0)
    tensor_offset = schema_fb.TensorEnd(builder)

    schema_fb.SubGraphStartTensorsVector(builder, 1)
    builder.PrependUOffsetTRelative(tensor_offset)
    tensors_offset = builder.EndVector()

    # Dummy Operator
    schema_fb.OperatorStart(builder)
    schema_fb.OperatorAddOpcodeIndex(builder, 0)
    op_offset = schema_fb.OperatorEnd(builder)

    schema_fb.SubGraphStartOperatorsVector(builder, 1)
    builder.PrependUOffsetTRelative(op_offset)
    ops_offset = builder.EndVector()

    schema_fb.SubGraphStart(builder)
    schema_fb.SubGraphAddTensors(builder, tensors_offset)
    schema_fb.SubGraphAddOperators(builder, ops_offset)
    subgraph_offset = schema_fb.SubGraphEnd(builder)
    subgraph_offsets.append(subgraph_offset)

  schema_fb.ModelStartSubgraphsVector(builder, len(subgraph_offsets))
  for sg_offset in reversed(subgraph_offsets):
    builder.PrependUOffsetTRelative(sg_offset)
  subgraphs_offset = builder.EndVector()

  # Create signature defs
  sig_offsets = []
  for key, sg_idx in signatures_info:
    sig_key_offset = builder.CreateString(key)
    schema_fb.SignatureDefStart(builder)
    schema_fb.SignatureDefAddSignatureKey(builder, sig_key_offset)
    schema_fb.SignatureDefAddSubgraphIndex(builder, sg_idx)
    sig_offset = schema_fb.SignatureDefEnd(builder)
    sig_offsets.append(sig_offset)

  schema_fb.ModelStartSignatureDefsVector(builder, len(sig_offsets))
  for sig_offset in reversed(sig_offsets):
    builder.PrependUOffsetTRelative(sig_offset)
  signature_defs_offset = builder.EndVector()

  # Create model
  schema_fb.ModelStart(builder)
  schema_fb.ModelAddVersion(builder, 3)
  schema_fb.ModelAddSubgraphs(builder, subgraphs_offset)
  schema_fb.ModelAddBuffers(builder, buffers_offset)
  schema_fb.ModelAddSignatureDefs(builder, signature_defs_offset)
  schema_fb.ModelAddOperatorCodes(builder, op_codes_offset)
  model_offset = schema_fb.ModelEnd(builder)
  builder.Finish(model_offset)

  return builder.Output()


class LitertLmNpuCompilerTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.test_dir = self.create_tempdir()

  @parameterized.named_parameters(
      ('no_signatures', [], None),
      ('other_signatures', [('serving_default', 0)], None),
      (
          'mask_signatures',
          [('prefill_mask_128', 1), ('decode_mask', 4)],
          [1, 4],
      ),
      (
          'mixed_signatures',
          [('serving_default', 0), ('prefill_mask_128', 1), ('decode_mask', 4)],
          [1, 4],
      ),
  )
  def test_resolve_subgraphs_to_compile(self, signatures, expected):
    model_bytes = build_dummy_tflite_model(signatures)
    model_path = pathlib.Path(self.test_dir) / 'test_model.tflite'
    with open(model_path, 'wb') as f:
      f.write(model_bytes)

    resolved = litert_lm_npu_compiler._resolve_subgraphs_to_compile(
        model_path, 'aux'
    )
    self.assertEqual(resolved, expected)

  def test_resolve_subgraphs_to_compile_non_aux(self):
    model_bytes = build_dummy_tflite_model([('prefill_mask_128', 1)])
    model_path = pathlib.Path(self.test_dir) / 'test_model.tflite'
    with open(model_path, 'wb') as f:
      f.write(model_bytes)

    resolved = litert_lm_npu_compiler._resolve_subgraphs_to_compile(
        model_path, 'prefill_decode'
    )
    self.assertIsNone(resolved)

  @mock.patch(
      'litert_torch.generative.export_hf.experimental.litert_lm_npu_compiler.litert_lm_npu_compiler.ApplyPlugin'
  )
  def test_main_flow(self, mock_apply_plugin_class):
    compiled_instances = []

    # Setup mock compiler side effect to create dummy compiled file
    def apply_plugin_init_side_effect(*args, **kwargs):
      instance_mock = mock.MagicMock()

      def compile_call_side_effect(*args, **kwargs):
        input_model = kwargs.get('input_model')
        output_model = kwargs.get('output_model')
        model_path = input_model.path
        compiled_path = output_model.path
        with open(model_path, 'rb') as orig_f:
          model_bytes = orig_f.read()
        with open(compiled_path, 'wb') as f:
          f.write(model_bytes)

      instance_mock.side_effect = compile_call_side_effect
      compiled_instances.append(instance_mock)
      return instance_mock

    mock_apply_plugin_class.side_effect = apply_plugin_init_side_effect

    # Create dummy models
    main_model_bytes = build_dummy_tflite_model([('serving_default', 0)])
    aux_model_bytes = build_dummy_tflite_model(
        [('prefill_mask_128', 1), ('decode_mask', 2)]
    )

    main_model_path = os.path.join(self.test_dir, 'model.tflite')
    aux_model_path = os.path.join(self.test_dir, 'aux.tflite')

    with open(main_model_path, 'wb') as f:
      f.write(main_model_bytes)
    with open(aux_model_path, 'wb') as f:
      f.write(aux_model_bytes)

    # Create dummy metadata and tokenizer
    metadata_path = os.path.join(self.test_dir, 'metadata.pb')
    metadata = llm_metadata_pb2.LlmMetadata()
    with open(metadata_path, 'wb') as f:
      f.write(metadata.SerializeToString())

    tokenizer_path = os.path.join(self.test_dir, 'tokenizer.model')
    with open(tokenizer_path, 'w') as f:
      f.write('dummy tokenizer content')

    # Build input .litertlm
    input_litertlm_path = os.path.join(self.test_dir, 'input.litertlm')
    builder = litertlm_builder.LitertLmFileBuilder()
    builder.add_tflite_model(
        main_model_path, llm_metadata_pb2.LlmMetadata.TF_LITE_PREFILL_DECODE
    )
    builder.add_tflite_model(
        aux_model_path, llm_metadata_pb2.LlmMetadata.TF_LITE_AUX
    )
    builder.add_llm_metadata(metadata_path)
    builder.add_sentencepiece_tokenizer(tokenizer_path)

    with open(input_litertlm_path, 'wb') as f:
      builder.build(f)

    # Output path
    output_litertlm_path = os.path.join(self.test_dir, 'output.litertlm')

    # Run litert_lm_npu_compiler
    litert_lm_npu_compiler.compile_litertlm(
        input_litertlm=input_litertlm_path,
        output_litertlm=output_litertlm_path,
        backend='qualcomm',
        soc_model='SM8550',
        compile_configs=json.dumps({
            'prefill_decode': ['--qualcomm_enable_weight_sharing=true'],
            'aux': ['--qualcomm_optimization_level=O3'],
        }),
    )

    # Verify ApplyPlugin was instantiated correctly for each model
    # We expect 2 compilations: prefill_decode and aux
    self.assertEqual(mock_apply_plugin_class.call_count, 2)

    # First call should be for prefill_decode (or aux, order depends on TOML, but let's check both)
    # Actually, we can check calls
    calls = mock_apply_plugin_class.call_args_list

    # One call should have subgraphs_to_compile=None (prefill_decode)
    # Another should have subgraphs_to_compile=[1, 2] (aux, resolved from signatures)
    subgraphs_compiled = [call[1].get('subgraphs_to_compile') for call in calls]
    self.assertIn(None, subgraphs_compiled)
    self.assertIn([1, 2], subgraphs_compiled)

    # Verify compiler calls
    self.assertEqual(len(compiled_instances), 2)

    compiler_calls = []
    for inst in compiled_instances:
      self.assertEqual(inst.call_count, 1)
      compiler_calls.append(inst.call_args)

    # Verify kwargs passed to compiler
    # For prefill_decode we passed --qualcomm_enable_weight_sharing=true
    # For aux we passed --qualcomm_optimization_level=O3
    passed_kwargs = [call[1] for call in compiler_calls]

    # We need to find which call is which
    prefill_decode_call = None
    aux_call = None
    for kw in passed_kwargs:
      if 'qualcomm_enable_weight_sharing' in kw:
        prefill_decode_call = kw
      if 'qualcomm_optimization_level' in kw:
        aux_call = kw

    self.assertIsNotNone(prefill_decode_call)
    self.assertIsNotNone(aux_call)

    self.assertTrue(prefill_decode_call['qualcomm_enable_weight_sharing'])
    self.assertEqual(aux_call['qualcomm_optimization_level'], 'O3')

    self.assertEqual(prefill_decode_call['soc_manufacturer'], 'Qualcomm')
    self.assertEqual(prefill_decode_call['soc_model'], 'SM8550')

    # Verify output file exists
    self.assertTrue(os.path.exists(output_litertlm_path))

  @mock.patch(
      'litert_torch.generative.export_hf.experimental.litert_lm_npu_compiler.litert_lm_npu_compiler.ApplyPlugin'
  )
  def test_generic_defaults_qualcomm(self, mock_apply_plugin_class):
    compiled_instances = []

    def apply_plugin_init_side_effect(*args, **kwargs):
      instance_mock = mock.MagicMock()

      def compile_call_side_effect(*args, **kwargs):
        input_model = kwargs.get('input_model')
        output_model = kwargs.get('output_model')
        model_path = input_model.path
        compiled_path = output_model.path
        with open(model_path, 'rb') as orig_f:
          model_bytes = orig_f.read()
        with open(compiled_path, 'wb') as f:
          f.write(model_bytes)

      instance_mock.side_effect = compile_call_side_effect
      compiled_instances.append(instance_mock)
      return instance_mock

    mock_apply_plugin_class.side_effect = apply_plugin_init_side_effect

    main_model_bytes = build_dummy_tflite_model([('serving_default', 0)])
    aux_model_bytes = build_dummy_tflite_model([('prefill_mask_128', 1)])
    main_model_path = os.path.join(self.test_dir, 'model.tflite')
    aux_model_path = os.path.join(self.test_dir, 'aux.tflite')
    with open(main_model_path, 'wb') as f:
      f.write(main_model_bytes)
    with open(aux_model_path, 'wb') as f:
      f.write(aux_model_bytes)

    metadata_path = os.path.join(self.test_dir, 'metadata.pb')
    with open(metadata_path, 'wb') as f:
      f.write(llm_metadata_pb2.LlmMetadata().SerializeToString())
    tokenizer_path = os.path.join(self.test_dir, 'tokenizer.model')
    with open(tokenizer_path, 'w') as f:
      f.write('dummy')

    input_litertlm_path = os.path.join(self.test_dir, 'input.litertlm')
    builder = litertlm_builder.LitertLmFileBuilder()
    builder.add_tflite_model(
        main_model_path, llm_metadata_pb2.LlmMetadata.TF_LITE_PREFILL_DECODE
    )
    builder.add_tflite_model(
        aux_model_path, llm_metadata_pb2.LlmMetadata.TF_LITE_AUX
    )
    builder.add_llm_metadata(metadata_path)
    builder.add_sentencepiece_tokenizer(tokenizer_path)
    with open(input_litertlm_path, 'wb') as f:
      builder.build(f)

    output_litertlm_path = os.path.join(self.test_dir, 'output.litertlm')

    litert_lm_npu_compiler.compile_litertlm(
        input_litertlm=input_litertlm_path,
        output_litertlm=output_litertlm_path,
        backend='qualcomm',
        soc_model='SM8550',
    )

    self.assertLen(compiled_instances, 2)
    prefill_decode_call = None
    aux_call = None
    for inst in compiled_instances:
      inst.assert_called_once()
      args, kwargs = inst.call_args
      input_model = kwargs.get('input_model') or args[0]
      if 'aux' in str(input_model.path):
        aux_call = kwargs
      elif 'prefill_decode' in str(input_model.path):
        prefill_decode_call = kwargs

    self.assertIsNotNone(prefill_decode_call)
    self.assertIsNotNone(aux_call)

    self.assertEqual(prefill_decode_call['qualcomm_optimization_level'], 'O3')
    self.assertEqual(prefill_decode_call['qualcomm_log_level'], 'off')
    self.assertTrue(prefill_decode_call['qualcomm_enable_weight_sharing'])

    self.assertEqual(aux_call['qualcomm_optimization_level'], 'O3')
    self.assertEqual(aux_call['qualcomm_log_level'], 'off')
    self.assertNotIn('qualcomm_enable_weight_sharing', aux_call)

  @mock.patch(
      'litert_torch.generative.export_hf.experimental.litert_lm_npu_compiler.litert_lm_npu_compiler.ApplyPlugin'
  )
  def test_generic_defaults_mediatek(self, mock_apply_plugin_class):
    compiled_instances = []

    def apply_plugin_init_side_effect(*args, **kwargs):
      instance_mock = mock.MagicMock()

      def compile_call_side_effect(**kwargs):
        input_model = kwargs.get('input_model')
        output_model = kwargs.get('output_model')
        model_path = input_model.path
        compiled_path = output_model.path
        with open(model_path, 'rb') as orig_f:
          model_bytes = orig_f.read()
        with open(compiled_path, 'wb') as f:
          f.write(model_bytes)

      instance_mock.side_effect = compile_call_side_effect
      compiled_instances.append(instance_mock)
      return instance_mock

    mock_apply_plugin_class.side_effect = apply_plugin_init_side_effect

    main_model_bytes = build_dummy_tflite_model([('serving_default', 0)])
    aux_model_bytes = build_dummy_tflite_model([('prefill_mask_128', 1)])
    main_model_path = os.path.join(self.test_dir, 'model.tflite')
    aux_model_path = os.path.join(self.test_dir, 'aux.tflite')
    with open(main_model_path, 'wb') as f:
      f.write(main_model_bytes)
    with open(aux_model_path, 'wb') as f:
      f.write(aux_model_bytes)

    metadata_path = os.path.join(self.test_dir, 'metadata.pb')
    with open(metadata_path, 'wb') as f:
      f.write(llm_metadata_pb2.LlmMetadata().SerializeToString())
    tokenizer_path = os.path.join(self.test_dir, 'tokenizer.model')
    with open(tokenizer_path, 'w') as f:
      f.write('dummy')

    input_litertlm_path = os.path.join(self.test_dir, 'input.litertlm')
    builder = litertlm_builder.LitertLmFileBuilder()
    builder.add_tflite_model(
        main_model_path, llm_metadata_pb2.LlmMetadata.TF_LITE_PREFILL_DECODE
    )
    builder.add_tflite_model(
        aux_model_path, llm_metadata_pb2.LlmMetadata.TF_LITE_AUX
    )
    builder.add_llm_metadata(metadata_path)
    builder.add_sentencepiece_tokenizer(tokenizer_path)
    with open(input_litertlm_path, 'wb') as f:
      builder.build(f)

    output_litertlm_path = os.path.join(self.test_dir, 'output.litertlm')

    litert_lm_npu_compiler.compile_litertlm(
        input_litertlm=input_litertlm_path,
        output_litertlm=output_litertlm_path,
        backend='mediatek',
        soc_model='mt6991',
    )

    # Only prefill_decode should be compiled, aux should be skipped (not in configs for mediatek)
    self.assertLen(compiled_instances, 1)
    inst = compiled_instances[0]
    inst.assert_called_once()
    kwargs = inst.call_args[1]
    self.assertTrue(kwargs['mediatek_enable_gemma_compiler_optimizations'])
    self.assertEqual(kwargs['mediatek_performance_mode_type'], 'turbo_boost')
    self.assertNotIn('mediatek_option_bundle', kwargs)

  @mock.patch.object(
      litert_lm_npu_compiler, 'ApplyPlugin', autospec=True, spec_set=True
  )
  def test_google_tensor_compile_configs_flags(self, mock_apply_plugin_class):
    def compile_call_side_effect(*, input_model, output_model, **kwargs):
      del kwargs  # Unused.
      with open(input_model.path, 'rb') as orig_f:
        model_bytes = orig_f.read()
      with open(output_model.path, 'wb') as f:
        f.write(model_bytes)

    mock_apply_plugin = mock_apply_plugin_class.return_value
    mock_apply_plugin.side_effect = compile_call_side_effect

    main_model_path = os.path.join(self.test_dir, 'model.tflite')
    with open(main_model_path, 'wb') as f:
      f.write(build_dummy_tflite_model([('serving_default', 0)]))
    metadata_path = os.path.join(self.test_dir, 'metadata.pb')
    with open(metadata_path, 'wb') as f:
      f.write(llm_metadata_pb2.LlmMetadata().SerializeToString())
    tokenizer_path = os.path.join(self.test_dir, 'tokenizer.model')
    with open(tokenizer_path, 'w') as f:
      f.write('dummy')

    input_litertlm_path = os.path.join(self.test_dir, 'input.litertlm')
    builder = litertlm_builder.LitertLmFileBuilder()
    builder.add_tflite_model(
        main_model_path, llm_metadata_pb2.LlmMetadata.TF_LITE_PREFILL_DECODE
    )
    builder.add_llm_metadata(metadata_path)
    builder.add_sentencepiece_tokenizer(tokenizer_path)
    with open(input_litertlm_path, 'wb') as f:
      builder.build(f)

    # Base64-encoded CompilerOptions (as written by encode_compiler_options),
    # including '=' padding, must reach the plugin unchanged.
    extra_options = '4gQG4AwBwBABsAcDuAcDuA8BkhMCCAE='
    litert_lm_npu_compiler.compile_litertlm(
        input_litertlm=input_litertlm_path,
        output_litertlm=os.path.join(self.test_dir, 'output.litertlm'),
        backend='google_tensor',
        soc_model='Tensor_G6',
        compile_configs={
            'prefill_decode': {
                'flags': [
                    f'--google_tensor_extra_options={extra_options}',
                    '--google_tensor_sharding_intensity=minimal',
                ]
            }
        },
    )

    mock_apply_plugin.assert_called_once()
    kwargs = mock_apply_plugin.call_args.kwargs
    self.assertEqual(kwargs['soc_manufacturer'], 'Google')
    self.assertEqual(kwargs['soc_model'], 'Tensor_G6')
    self.assertEqual(kwargs['google_tensor_extra_options'], extra_options)
    self.assertEqual(kwargs['google_tensor_sharding_intensity'], 'minimal')

  def test_google_tensor_sdk_libs_path_from_env(self):
    with mock.patch.dict(
        os.environ, {'GOOGLE_TENSOR_COMPILER_LIB': '/path/to/compiler'}
    ):
      self.assertEqual(
          litert_lm_npu_compiler._get_google_tensor_sdk_libs_path(),
          '/path/to/compiler',
      )

  @mock.patch(
      'litert_torch.generative.export_hf.experimental.litert_lm_npu_compiler.litert_lm_npu_compiler.ApplyPlugin'
  )
  def test_disable_weight_sharing(self, mock_apply_plugin_class):
    compiled_instances = []

    def apply_plugin_init_side_effect(*args, **kwargs):
      instance_mock = mock.MagicMock()

      def compile_call_side_effect(*args, **kwargs):
        input_model = kwargs.get('input_model')
        output_model = kwargs.get('output_model')
        model_path = input_model.path
        compiled_path = output_model.path
        with open(model_path, 'rb') as orig_f:
          model_bytes = orig_f.read()
        with open(compiled_path, 'wb') as f:
          f.write(model_bytes)

      instance_mock.side_effect = compile_call_side_effect
      compiled_instances.append(instance_mock)
      return instance_mock

    mock_apply_plugin_class.side_effect = apply_plugin_init_side_effect

    main_model_bytes = build_dummy_tflite_model([('serving_default', 0)])
    aux_model_bytes = build_dummy_tflite_model([('prefill_mask_128', 1)])
    main_model_path = os.path.join(self.test_dir, 'model.tflite')
    aux_model_path = os.path.join(self.test_dir, 'aux.tflite')
    with open(main_model_path, 'wb') as f:
      f.write(main_model_bytes)
    with open(aux_model_path, 'wb') as f:
      f.write(aux_model_bytes)

    metadata_path = os.path.join(self.test_dir, 'metadata.pb')
    with open(metadata_path, 'wb') as f:
      f.write(llm_metadata_pb2.LlmMetadata().SerializeToString())
    tokenizer_path = os.path.join(self.test_dir, 'tokenizer.model')
    with open(tokenizer_path, 'w') as f:
      f.write('dummy')

    input_litertlm_path = os.path.join(self.test_dir, 'input.litertlm')
    builder = litertlm_builder.LitertLmFileBuilder()
    builder.add_tflite_model(
        main_model_path, llm_metadata_pb2.LlmMetadata.TF_LITE_PREFILL_DECODE
    )
    builder.add_tflite_model(
        aux_model_path, llm_metadata_pb2.LlmMetadata.TF_LITE_AUX
    )
    builder.add_llm_metadata(metadata_path)
    builder.add_sentencepiece_tokenizer(tokenizer_path)
    with open(input_litertlm_path, 'wb') as f:
      builder.build(f)

    output_litertlm_path = os.path.join(self.test_dir, 'output.litertlm')

    litert_lm_npu_compiler.compile_litertlm(
        input_litertlm=input_litertlm_path,
        output_litertlm=output_litertlm_path,
        backend='qualcomm',
        soc_model='SM8550',
        disable_weight_sharing=True,
    )

    self.assertLen(compiled_instances, 2)

    prefill_decode_call = None
    for inst in compiled_instances:
      args, kwargs = inst.call_args
      input_model = kwargs.get('input_model') or args[0]
      if 'prefill_decode' in str(input_model.path):
        prefill_decode_call = kwargs

    self.assertIsNotNone(prefill_decode_call)
    self.assertFalse(prefill_decode_call['qualcomm_enable_weight_sharing'])

  def test_validation_aux_mediatek_raises(self):
    main_model_bytes = build_dummy_tflite_model([('serving_default', 0)])
    aux_model_bytes = build_dummy_tflite_model([('prefill_mask_128', 1)])
    main_model_path = os.path.join(self.test_dir, 'model.tflite')
    aux_model_path = os.path.join(self.test_dir, 'aux.tflite')
    with open(main_model_path, 'wb') as f:
      f.write(main_model_bytes)
    with open(aux_model_path, 'wb') as f:
      f.write(aux_model_bytes)

    metadata_path = os.path.join(self.test_dir, 'metadata.pb')
    with open(metadata_path, 'wb') as f:
      f.write(llm_metadata_pb2.LlmMetadata().SerializeToString())
    tokenizer_path = os.path.join(self.test_dir, 'tokenizer.model')
    with open(tokenizer_path, 'w') as f:
      f.write('dummy')

    input_litertlm_path = os.path.join(self.test_dir, 'input.litertlm')
    builder = litertlm_builder.LitertLmFileBuilder()
    builder.add_tflite_model(
        main_model_path, llm_metadata_pb2.LlmMetadata.TF_LITE_PREFILL_DECODE
    )
    builder.add_tflite_model(
        aux_model_path, llm_metadata_pb2.LlmMetadata.TF_LITE_AUX
    )
    builder.add_llm_metadata(metadata_path)
    builder.add_sentencepiece_tokenizer(tokenizer_path)
    with open(input_litertlm_path, 'wb') as f:
      builder.build(f)

    output_litertlm_path = os.path.join(self.test_dir, 'output.litertlm')

    with self.assertRaises(ValueError):
      litert_lm_npu_compiler.compile_litertlm(
          input_litertlm=input_litertlm_path,
          output_litertlm=output_litertlm_path,
          backend='mediatek',
          soc_model='mt6991',
          compile_configs=json.dumps({'aux': {'compile': True}}),
      )

  @mock.patch(
      'litert_torch.generative.export_hf.experimental.litert_lm_npu_compiler.litert_lm_npu_compiler.ApplyPlugin'
  )
  def test_disable_aux_compilation(self, mock_apply_plugin_class):
    compiled_instances = []

    def apply_plugin_init_side_effect(*args, **kwargs):
      instance_mock = mock.MagicMock()

      def compile_call_side_effect(*args, **kwargs):
        input_model = kwargs.get('input_model')
        output_model = kwargs.get('output_model')
        model_path = input_model.path
        compiled_path = output_model.path
        with open(model_path, 'rb') as orig_f:
          model_bytes = orig_f.read()
        with open(compiled_path, 'wb') as f:
          f.write(model_bytes)

      instance_mock.side_effect = compile_call_side_effect
      compiled_instances.append(instance_mock)
      return instance_mock

    mock_apply_plugin_class.side_effect = apply_plugin_init_side_effect

    main_model_bytes = build_dummy_tflite_model([('serving_default', 0)])
    aux_model_bytes = build_dummy_tflite_model([('prefill_mask_128', 1)])
    main_model_path = os.path.join(self.test_dir, 'model.tflite')
    aux_model_path = os.path.join(self.test_dir, 'aux.tflite')
    with open(main_model_path, 'wb') as f:
      f.write(main_model_bytes)
    with open(aux_model_path, 'wb') as f:
      f.write(aux_model_bytes)

    metadata_path = os.path.join(self.test_dir, 'metadata.pb')
    with open(metadata_path, 'wb') as f:
      f.write(llm_metadata_pb2.LlmMetadata().SerializeToString())
    tokenizer_path = os.path.join(self.test_dir, 'tokenizer.model')
    with open(tokenizer_path, 'w') as f:
      f.write('dummy')

    input_litertlm_path = os.path.join(self.test_dir, 'input.litertlm')
    builder = litertlm_builder.LitertLmFileBuilder()
    builder.add_tflite_model(
        main_model_path, llm_metadata_pb2.LlmMetadata.TF_LITE_PREFILL_DECODE
    )
    builder.add_tflite_model(
        aux_model_path, llm_metadata_pb2.LlmMetadata.TF_LITE_AUX
    )
    builder.add_llm_metadata(metadata_path)
    builder.add_sentencepiece_tokenizer(tokenizer_path)
    with open(input_litertlm_path, 'wb') as f:
      builder.build(f)

    output_litertlm_path = os.path.join(self.test_dir, 'output.litertlm')

    litert_lm_npu_compiler.compile_litertlm(
        input_litertlm=input_litertlm_path,
        output_litertlm=output_litertlm_path,
        backend='qualcomm',
        soc_model='SM8550',
        disable_aux_compilation=True,
    )

    # Only prefill_decode should be compiled, aux should be skipped (disabled by flag)
    self.assertLen(compiled_instances, 1)
    inst = compiled_instances[0]
    inst.assert_called_once()
    args, kwargs = inst.call_args
    input_model = kwargs.get('input_model') or args[0]
    self.assertIn('prefill_decode', str(input_model.path))

  @mock.patch(
      'litert_torch.generative.export_hf.experimental.litert_lm_npu_compiler.litert_lm_npu_compiler.ApplyPlugin'
  )
  def test_generic_defaults_qualcomm_encoders(self, mock_apply_plugin_class):
    compiled_instances = []

    def apply_plugin_init_side_effect(*args, **kwargs):
      instance_mock = mock.MagicMock()

      def compile_call_side_effect(*args, **kwargs):
        input_model = kwargs.get('input_model') or args[0]
        output_model = kwargs.get('output_model') or args[1]
        model_path = input_model.path
        compiled_path = output_model.path
        with open(model_path, 'rb') as orig_f:
          model_bytes = orig_f.read()
        with open(compiled_path, 'wb') as f:
          f.write(model_bytes)

      instance_mock.side_effect = compile_call_side_effect
      compiled_instances.append(instance_mock)
      return instance_mock

    mock_apply_plugin_class.side_effect = apply_plugin_init_side_effect

    text_enc_bytes = build_dummy_tflite_model([('serving_default', 0)])
    audio_enc_bytes = build_dummy_tflite_model([('serving_default', 0)])
    vision_enc_bytes = build_dummy_tflite_model([('serving_default', 0)])

    text_enc_path = os.path.join(self.test_dir, 'text_encoder.tflite')
    audio_enc_path = os.path.join(self.test_dir, 'audio_encoder.tflite')
    vision_enc_path = os.path.join(self.test_dir, 'vision_encoder.tflite')

    with open(text_enc_path, 'wb') as f:
      f.write(text_enc_bytes)
    with open(audio_enc_path, 'wb') as f:
      f.write(audio_enc_bytes)
    with open(vision_enc_path, 'wb') as f:
      f.write(vision_enc_bytes)

    metadata_path = os.path.join(self.test_dir, 'metadata.pb')
    with open(metadata_path, 'wb') as f:
      f.write(llm_metadata_pb2.LlmMetadata().SerializeToString())
    tokenizer_path = os.path.join(self.test_dir, 'tokenizer.model')
    with open(tokenizer_path, 'w') as f:
      f.write('dummy')

    input_litertlm_path = os.path.join(self.test_dir, 'input.litertlm')
    builder = litertlm_builder.LitertLmFileBuilder()
    builder.add_tflite_model(
        text_enc_path,
        embedding_metadata_pb2.EmbeddingMetadata.TfLiteModelType.Name(
            embedding_metadata_pb2.EmbeddingMetadata.TF_LITE_TEXT_ENCODER
        ).lower(),
    )
    builder.add_tflite_model(
        audio_enc_path,
        llm_metadata_pb2.LlmMetadata.TF_LITE_AUDIO_ENCODER_HW,
        backend_constraint='cpu',
    )
    builder.add_tflite_model(
        vision_enc_path,
        llm_metadata_pb2.LlmMetadata.TF_LITE_VISION_ENCODER,
        prefer_activation_type='fp16',
    )
    builder.add_llm_metadata(metadata_path)
    builder.add_sentencepiece_tokenizer(tokenizer_path)
    with open(input_litertlm_path, 'wb') as f:
      builder.build(f)

    output_litertlm_path = os.path.join(self.test_dir, 'output.litertlm')

    litert_lm_npu_compiler.compile_litertlm(
        input_litertlm=input_litertlm_path,
        output_litertlm=output_litertlm_path,
        backend='qualcomm',
        soc_model='SM8750',
    )

    # By default, text_encoder, audio_encoder_hw, and vision_encoder compile.
    self.assertLen(compiled_instances, 3)
    for inst in compiled_instances:
      inst.assert_called_once()
      args, kwargs = inst.call_args
      input_model = kwargs.get('input_model') or args[0]
      model_name = os.path.basename(str(input_model.path))
      self.assertEqual(kwargs['qualcomm_optimization_level'], 'O3')
      self.assertEqual(kwargs['qualcomm_log_level'], 'off')
      self.assertTrue(kwargs['qualcomm_enable_weight_sharing'])
      if 'vision_encoder' in model_name:
        self.assertEqual(
            kwargs.get('qualcomm_graph_transform'), 'experimental_all'
        )

  @mock.patch(
      'litert_torch.generative.export_hf.experimental.litert_lm_npu_compiler.litert_lm_npu_compiler.ApplyPlugin'
  )
  def test_compile_encoders_optional_flags(self, mock_apply_plugin_class):
    compiled_instances = []

    def apply_plugin_init_side_effect(*args, **kwargs):
      instance_mock = mock.MagicMock()

      def compile_call_side_effect(*args, **kwargs):
        input_model = kwargs.get('input_model') or args[0]
        output_model = kwargs.get('output_model') or args[1]
        model_path = input_model.path
        compiled_path = output_model.path
        with open(model_path, 'rb') as orig_f:
          model_bytes = orig_f.read()
        with open(compiled_path, 'wb') as f:
          f.write(model_bytes)

      instance_mock.side_effect = compile_call_side_effect
      compiled_instances.append(instance_mock)
      return instance_mock

    mock_apply_plugin_class.side_effect = apply_plugin_init_side_effect

    text_enc_bytes = build_dummy_tflite_model([('serving_default', 0)])
    audio_enc_bytes = build_dummy_tflite_model([('serving_default', 0)])
    vision_enc_bytes = build_dummy_tflite_model([('serving_default', 0)])

    text_enc_path = os.path.join(self.test_dir, 'text_encoder.tflite')
    audio_enc_path = os.path.join(self.test_dir, 'audio_encoder.tflite')
    vision_enc_path = os.path.join(self.test_dir, 'vision_encoder.tflite')

    with open(text_enc_path, 'wb') as f:
      f.write(text_enc_bytes)
    with open(audio_enc_path, 'wb') as f:
      f.write(audio_enc_bytes)
    with open(vision_enc_path, 'wb') as f:
      f.write(vision_enc_bytes)

    metadata_path = os.path.join(self.test_dir, 'metadata.pb')
    with open(metadata_path, 'wb') as f:
      f.write(llm_metadata_pb2.LlmMetadata().SerializeToString())
    tokenizer_path = os.path.join(self.test_dir, 'tokenizer.model')
    with open(tokenizer_path, 'w') as f:
      f.write('dummy')

    input_litertlm_path = os.path.join(self.test_dir, 'input.litertlm')
    builder = litertlm_builder.LitertLmFileBuilder()
    builder.add_tflite_model(
        text_enc_path,
        embedding_metadata_pb2.EmbeddingMetadata.TfLiteModelType.Name(
            embedding_metadata_pb2.EmbeddingMetadata.TF_LITE_TEXT_ENCODER
        ).lower(),
    )
    builder.add_tflite_model(
        audio_enc_path,
        llm_metadata_pb2.LlmMetadata.TF_LITE_AUDIO_ENCODER_HW,
        backend_constraint='cpu',
    )
    builder.add_tflite_model(
        vision_enc_path,
        llm_metadata_pb2.LlmMetadata.TF_LITE_VISION_ENCODER,
        prefer_activation_type='fp16',
    )
    builder.add_llm_metadata(metadata_path)
    builder.add_sentencepiece_tokenizer(tokenizer_path)
    with open(input_litertlm_path, 'wb') as f:
      builder.build(f)

    output_litertlm_path = os.path.join(self.test_dir, 'output.litertlm')

    litert_lm_npu_compiler.compile_litertlm(
        input_litertlm=input_litertlm_path,
        output_litertlm=output_litertlm_path,
        backend='qualcomm',
        soc_model='SM8750',
        enable_audio_encoder_compilation=True,
        enable_vision_encoder_compilation=True,
    )

    # All 3 encoders should be compiled
    self.assertLen(compiled_instances, 3)
    compiled_model_names = []
    for inst in compiled_instances:
      inst.assert_called_once()
      args, kwargs = inst.call_args
      input_model = kwargs.get('input_model') or args[0]
      model_name = os.path.basename(str(input_model.path))
      compiled_model_names.append(model_name)
      self.assertEqual(kwargs['qualcomm_optimization_level'], 'O3')
      self.assertEqual(kwargs['qualcomm_log_level'], 'off')
      self.assertTrue(kwargs['qualcomm_enable_weight_sharing'])
      if 'vision_encoder' in model_name:
        self.assertEqual(
            kwargs.get('qualcomm_graph_transform'), 'experimental_all'
        )

    self.assertTrue(
        any('text_encoder' in name for name in compiled_model_names)
    )
    self.assertTrue(
        any('audio_encoder' in name for name in compiled_model_names)
    )
    self.assertTrue(
        any('vision_encoder' in name for name in compiled_model_names)
    )

    # Verify repacked model.toml has backend_constraint removed from audio_encoder_hw
    import io

    import tomllib
    from litert_lm_builder import litertlm_peek

    dump_dir = os.path.join(self.test_dir, 'output_unpacked')
    litertlm_peek.peek_litertlm_file(
        output_litertlm_path, dump_dir, io.StringIO()
    )
    with open(os.path.join(dump_dir, 'model.toml'), 'r') as f:
      repacked_toml = tomllib.loads(f.read())

    for sec in repacked_toml.get('section', []):
      if sec.get('model_type') == 'audio_encoder_hw':
        self.assertNotIn('backend_constraint', sec)

  @mock.patch(
      'litert_torch.generative.export_hf.experimental.litert_lm_npu_compiler.litert_lm_npu_compiler.ApplyPlugin'
  )
  def test_disable_text_encoder_compilation(self, mock_apply_plugin_class):
    compiled_instances = []

    def apply_plugin_init_side_effect(*args, **kwargs):
      instance_mock = mock.MagicMock()
      compiled_instances.append(instance_mock)
      return instance_mock

    mock_apply_plugin_class.side_effect = apply_plugin_init_side_effect

    text_enc_bytes = build_dummy_tflite_model([('serving_default', 0)])
    text_enc_path = os.path.join(self.test_dir, 'text_encoder.tflite')
    with open(text_enc_path, 'wb') as f:
      f.write(text_enc_bytes)

    metadata_path = os.path.join(self.test_dir, 'metadata.pb')
    with open(metadata_path, 'wb') as f:
      f.write(llm_metadata_pb2.LlmMetadata().SerializeToString())
    tokenizer_path = os.path.join(self.test_dir, 'tokenizer.model')
    with open(tokenizer_path, 'w') as f:
      f.write('dummy')

    input_litertlm_path = os.path.join(self.test_dir, 'input.litertlm')
    builder = litertlm_builder.LitertLmFileBuilder()
    builder.add_tflite_model(
        text_enc_path,
        embedding_metadata_pb2.EmbeddingMetadata.TfLiteModelType.Name(
            embedding_metadata_pb2.EmbeddingMetadata.TF_LITE_TEXT_ENCODER
        ).lower(),
    )
    builder.add_llm_metadata(metadata_path)
    builder.add_sentencepiece_tokenizer(tokenizer_path)
    with open(input_litertlm_path, 'wb') as f:
      builder.build(f)

    output_litertlm_path = os.path.join(self.test_dir, 'output.litertlm')

    litert_lm_npu_compiler.compile_litertlm(
        input_litertlm=input_litertlm_path,
        output_litertlm=output_litertlm_path,
        backend='qualcomm',
        soc_model='SM8750',
        disable_text_encoder_compilation=True,
    )

    # text_encoder compilation was disabled
    self.assertEmpty(compiled_instances)

  @mock.patch(
      'litert_torch.generative.export_hf.experimental.litert_lm_npu_compiler.litert_lm_npu_compiler.ApplyPlugin'
  )
  def test_unmatched_compile_configs_warns(self, mock_apply_plugin_class):
    main_model_bytes = build_dummy_tflite_model([('serving_default', 0)])
    main_model_path = os.path.join(self.test_dir, 'model.tflite')
    with open(main_model_path, 'wb') as f:
      f.write(main_model_bytes)

    metadata_path = os.path.join(self.test_dir, 'metadata.pb')
    with open(metadata_path, 'wb') as f:
      f.write(llm_metadata_pb2.LlmMetadata().SerializeToString())
    tokenizer_path = os.path.join(self.test_dir, 'tokenizer.model')
    with open(tokenizer_path, 'w') as f:
      f.write('dummy')

    input_litertlm_path = os.path.join(self.test_dir, 'input.litertlm')
    builder = litertlm_builder.LitertLmFileBuilder()
    builder.add_tflite_model(
        main_model_path, llm_metadata_pb2.LlmMetadata.TF_LITE_PREFILL_DECODE
    )
    builder.add_llm_metadata(metadata_path)
    builder.add_sentencepiece_tokenizer(tokenizer_path)
    with open(input_litertlm_path, 'wb') as f:
      builder.build(f)

    output_litertlm_path = os.path.join(self.test_dir, 'output.litertlm')

    # 'prefill' does not match the 'prefill_decode' section.
    with self.assertLogs(level='WARNING') as logs:
      litert_lm_npu_compiler.compile_litertlm(
          input_litertlm=input_litertlm_path,
          output_litertlm=output_litertlm_path,
          backend='qualcomm',
          soc_model='SM8750',
          compile_configs={'prefill': {'compile': True}},
      )

    mock_apply_plugin_class.assert_not_called()
    self.assertTrue(
        any('No model was compiled' in line for line in logs.output)
    )
    self.assertTrue(any("'prefill_decode'" in line for line in logs.output))
    self.assertTrue(any("'prefill'" in line for line in logs.output))

  @mock.patch(
      'litert_torch.generative.export_hf.experimental.litert_lm_npu_compiler.litert_lm_npu_compiler.ApplyPlugin'
  )
  def test_generic_defaults_mediatek_encoders(self, mock_apply_plugin_class):
    compiled_instances = []

    def apply_plugin_init_side_effect(*args, **kwargs):
      instance_mock = mock.MagicMock()

      def compile_call_side_effect(**kwargs):
        input_model = kwargs.get('input_model')
        output_model = kwargs.get('output_model')
        model_path = input_model.path
        compiled_path = output_model.path
        with open(model_path, 'rb') as orig_f:
          model_bytes = orig_f.read()
        with open(compiled_path, 'wb') as f:
          f.write(model_bytes)

      instance_mock.side_effect = compile_call_side_effect
      compiled_instances.append(instance_mock)
      return instance_mock

    mock_apply_plugin_class.side_effect = apply_plugin_init_side_effect

    text_enc_bytes = build_dummy_tflite_model([('serving_default', 0)])
    text_enc_path = os.path.join(self.test_dir, 'text_encoder.tflite')
    with open(text_enc_path, 'wb') as f:
      f.write(text_enc_bytes)

    metadata_path = os.path.join(self.test_dir, 'metadata.pb')
    with open(metadata_path, 'wb') as f:
      f.write(llm_metadata_pb2.LlmMetadata().SerializeToString())
    tokenizer_path = os.path.join(self.test_dir, 'tokenizer.model')
    with open(tokenizer_path, 'w') as f:
      f.write('dummy')

    input_litertlm_path = os.path.join(self.test_dir, 'input.litertlm')
    builder = litertlm_builder.LitertLmFileBuilder()
    builder.add_tflite_model(
        text_enc_path,
        embedding_metadata_pb2.EmbeddingMetadata.TfLiteModelType.Name(
            embedding_metadata_pb2.EmbeddingMetadata.TF_LITE_TEXT_ENCODER
        ).lower(),
    )
    builder.add_llm_metadata(metadata_path)
    builder.add_sentencepiece_tokenizer(tokenizer_path)
    with open(input_litertlm_path, 'wb') as f:
      builder.build(f)

    output_litertlm_path = os.path.join(self.test_dir, 'output.litertlm')

    litert_lm_npu_compiler.compile_litertlm(
        input_litertlm=input_litertlm_path,
        output_litertlm=output_litertlm_path,
        backend='mediatek',
        soc_model='MT6991',
    )

    self.assertLen(compiled_instances, 1)
    inst = compiled_instances[0]
    inst.assert_called_once()
    _, kwargs = inst.call_args
    self.assertEqual(kwargs['mediatek_performance_mode_type'], 'turbo_boost')
    self.assertEqual(kwargs['mediatek_optimization_hint'], 'low_latency')
    self.assertEqual(kwargs['mediatek_sdk_version_type'], 'version8')
    self.assertEqual(kwargs['mediatek_option_bundle'], 'gemma-decode')
    self.assertEqual(kwargs['soc_manufacturer'], 'MediaTek')
    self.assertEqual(kwargs['soc_model'], 'mt6991')

  @mock.patch(
      'litert_torch.generative.export_hf.experimental.litert_lm_npu_compiler.litert_lm_npu_compiler.ApplyPlugin'
  )
  def test_mediatek_mt6993_sdk_version9_and_vision_encoder(
      self, mock_apply_plugin_class
  ):
    compiled_instances = []

    def apply_plugin_init_side_effect(*args, **kwargs):
      instance_mock = mock.MagicMock()

      def compile_call_side_effect(**kwargs):
        input_model = kwargs.get('input_model')
        output_model = kwargs.get('output_model')
        model_path = input_model.path
        compiled_path = output_model.path
        with open(model_path, 'rb') as orig_f:
          model_bytes = orig_f.read()
        with open(compiled_path, 'wb') as f:
          f.write(model_bytes)

      instance_mock.side_effect = compile_call_side_effect
      compiled_instances.append(instance_mock)
      return instance_mock

    mock_apply_plugin_class.side_effect = apply_plugin_init_side_effect

    text_enc_bytes = build_dummy_tflite_model([('serving_default', 0)])
    text_enc_path = os.path.join(self.test_dir, 'text_encoder.tflite')
    with open(text_enc_path, 'wb') as f:
      f.write(text_enc_bytes)

    vision_enc_bytes = build_dummy_tflite_model([('serving_default', 0)])
    vision_enc_path = os.path.join(self.test_dir, 'vision_encoder.tflite')
    with open(vision_enc_path, 'wb') as f:
      f.write(vision_enc_bytes)

    metadata_path = os.path.join(self.test_dir, 'metadata.pb')
    with open(metadata_path, 'wb') as f:
      f.write(llm_metadata_pb2.LlmMetadata().SerializeToString())
    tokenizer_path = os.path.join(self.test_dir, 'tokenizer.model')
    with open(tokenizer_path, 'w') as f:
      f.write('dummy')

    input_litertlm_path = os.path.join(self.test_dir, 'input.litertlm')
    builder = litertlm_builder.LitertLmFileBuilder()
    builder.add_tflite_model(
        text_enc_path,
        embedding_metadata_pb2.EmbeddingMetadata.TfLiteModelType.Name(
            embedding_metadata_pb2.EmbeddingMetadata.TF_LITE_TEXT_ENCODER
        ).lower(),
    )
    builder.add_tflite_model(
        vision_enc_path, llm_metadata_pb2.LlmMetadata.TF_LITE_VISION_ENCODER
    )
    builder.add_llm_metadata(metadata_path)
    builder.add_sentencepiece_tokenizer(tokenizer_path)
    with open(input_litertlm_path, 'wb') as f:
      builder.build(f)

    output_litertlm_path = os.path.join(self.test_dir, 'output.litertlm')

    litert_lm_npu_compiler.compile_litertlm(
        input_litertlm=input_litertlm_path,
        output_litertlm=output_litertlm_path,
        backend='mediatek',
        soc_model='MT6993',
    )

    # Both text_encoder and vision_encoder should be compiled
    self.assertLen(compiled_instances, 2)
    for inst in compiled_instances:
      inst.assert_called_once()
      _, kwargs = inst.call_args
      self.assertEqual(kwargs['mediatek_performance_mode_type'], 'turbo_boost')
      self.assertEqual(kwargs['mediatek_optimization_hint'], 'low_latency')
      self.assertEqual(kwargs['mediatek_sdk_version_type'], 'version9')
      self.assertEqual(kwargs['mediatek_option_bundle'], 'gemma-decode')
      self.assertEqual(kwargs['soc_manufacturer'], 'MediaTek')
      self.assertEqual(kwargs['soc_model'], 'mt6993')

  @mock.patch(
      'litert_torch.generative.export_hf.experimental.litert_lm_npu_compiler.litert_lm_npu_compiler.ApplyPlugin'
  )
  def test_mediatek_custom_option_bundle_preserved(
      self, mock_apply_plugin_class
  ):
    compiled_instances = []

    def apply_plugin_init_side_effect(*args, **kwargs):
      instance_mock = mock.MagicMock()

      def compile_call_side_effect(**kwargs):
        input_model = kwargs.get('input_model')
        output_model = kwargs.get('output_model')
        model_path = input_model.path
        compiled_path = output_model.path
        with open(model_path, 'rb') as orig_f:
          model_bytes = orig_f.read()
        with open(compiled_path, 'wb') as f:
          f.write(model_bytes)

      instance_mock.side_effect = compile_call_side_effect
      compiled_instances.append(instance_mock)
      return instance_mock

    mock_apply_plugin_class.side_effect = apply_plugin_init_side_effect

    text_enc_bytes = build_dummy_tflite_model([('serving_default', 0)])
    text_enc_path = os.path.join(self.test_dir, 'text_encoder.tflite')
    with open(text_enc_path, 'wb') as f:
      f.write(text_enc_bytes)

    metadata_path = os.path.join(self.test_dir, 'metadata.pb')
    with open(metadata_path, 'wb') as f:
      f.write(llm_metadata_pb2.LlmMetadata().SerializeToString())
    tokenizer_path = os.path.join(self.test_dir, 'tokenizer.model')
    with open(tokenizer_path, 'w') as f:
      f.write('dummy')

    input_litertlm_path = os.path.join(self.test_dir, 'input.litertlm')
    builder = litertlm_builder.LitertLmFileBuilder()
    builder.add_tflite_model(
        text_enc_path,
        embedding_metadata_pb2.EmbeddingMetadata.TfLiteModelType.Name(
            embedding_metadata_pb2.EmbeddingMetadata.TF_LITE_TEXT_ENCODER
        ).lower(),
    )
    builder.add_llm_metadata(metadata_path)
    builder.add_sentencepiece_tokenizer(tokenizer_path)
    with open(input_litertlm_path, 'wb') as f:
      builder.build(f)

    output_litertlm_path = os.path.join(self.test_dir, 'output.litertlm')

    custom_configs = {
        'text_encoder': {
            'compile': True,
            'flags': [
                '--mediatek_enable_gemma_compiler_optimizations=true',
                '--mediatek_option_bundle=custom-bundle',
            ],
        }
    }

    litert_lm_npu_compiler.compile_litertlm(
        input_litertlm=input_litertlm_path,
        output_litertlm=output_litertlm_path,
        backend='mediatek',
        soc_model='MT6991',
        compile_configs=custom_configs,
    )

    self.assertLen(compiled_instances, 1)
    inst = compiled_instances[0]
    inst.assert_called_once()
    _, kwargs = inst.call_args
    self.assertEqual(kwargs['mediatek_option_bundle'], 'custom-bundle')

  def _setup_mock_plugin_and_litertlm(
      self, mock_apply_plugin_class, include_aux: bool = False
  ):
    compiled_instances = []

    def apply_plugin_init_side_effect(*unused_args, **unused_kwargs):
      instance_mock = mock.MagicMock()

      def compile_call_side_effect(*args, **kwargs):
        input_model = kwargs.get('input_model') or args[0]
        output_model = kwargs.get('output_model') or args[1]
        with open(input_model.path, 'rb') as orig_f:
          model_bytes = orig_f.read()
        with open(output_model.path, 'wb') as f:
          f.write(model_bytes)

      instance_mock.side_effect = compile_call_side_effect
      compiled_instances.append(instance_mock)
      return instance_mock

    mock_apply_plugin_class.side_effect = apply_plugin_init_side_effect

    main_model_bytes = build_dummy_tflite_model([('serving_default', 0)])
    main_model_path = os.path.join(self.test_dir, 'model.tflite')
    with open(main_model_path, 'wb') as f:
      f.write(main_model_bytes)

    metadata_path = os.path.join(self.test_dir, 'metadata.pb')
    with open(metadata_path, 'wb') as f:
      f.write(llm_metadata_pb2.LlmMetadata().SerializeToString())
    tokenizer_path = os.path.join(self.test_dir, 'tokenizer.model')
    with open(tokenizer_path, 'w') as f:
      f.write('dummy')

    input_litertlm_path = os.path.join(self.test_dir, 'input.litertlm')
    builder = litertlm_builder.LitertLmFileBuilder()
    builder.add_tflite_model(
        main_model_path, llm_metadata_pb2.LlmMetadata.TF_LITE_PREFILL_DECODE
    )
    if include_aux:
      aux_model_bytes = build_dummy_tflite_model([('prefill_mask_128', 1)])
      aux_model_path = os.path.join(self.test_dir, 'aux.tflite')
      with open(aux_model_path, 'wb') as f:
        f.write(aux_model_bytes)
      builder.add_tflite_model(
          aux_model_path, llm_metadata_pb2.LlmMetadata.TF_LITE_AUX
      )
    builder.add_llm_metadata(metadata_path)
    builder.add_sentencepiece_tokenizer(tokenizer_path)
    with open(input_litertlm_path, 'wb') as f:
      builder.build(f)

    output_litertlm_path = os.path.join(self.test_dir, 'output.litertlm')
    return compiled_instances, input_litertlm_path, output_litertlm_path

  @mock.patch(
      'litert_torch.generative.export_hf.experimental.litert_lm_npu_compiler.litert_lm_npu_compiler.ApplyPlugin'
  )
  def test_kv_cache_init_value(self, mock_apply_plugin_class):
    _, input_litertlm_path, output_litertlm_path = (
        self._setup_mock_plugin_and_litertlm(
            mock_apply_plugin_class, include_aux=True
        )
    )
    unpack_dir = os.path.join(self.test_dir, 'unpacked')

    litert_lm_npu_compiler.compile_litertlm(
        input_litertlm=input_litertlm_path,
        output_litertlm=output_litertlm_path,
        backend='qualcomm',
        soc_model='SM8750',
        kv_cache_init_value=32768,
        intermediate_dir=unpack_dir,
    )

    with open(os.path.join(unpack_dir, 'LlmMetadataProto.pbtext'), 'r') as f:
      pbtext = f.read()
    self.assertIn('kv_cache_init_value: 32768', pbtext)

  @mock.patch(
      'litert_torch.generative.export_hf.experimental.litert_lm_npu_compiler.litert_lm_npu_compiler.ApplyPlugin'
  )
  def test_qualcomm_weight_sharing_channel_tile_size(
      self, mock_apply_plugin_class
  ):
    compiled_instances, input_litertlm_path, output_litertlm_path = (
        self._setup_mock_plugin_and_litertlm(mock_apply_plugin_class)
    )

    litert_lm_npu_compiler.compile_litertlm(
        input_litertlm=input_litertlm_path,
        output_litertlm=output_litertlm_path,
        backend='qualcomm',
        soc_model='SM8750',
        qualcomm_weight_sharing_channel_tile_size=64,
    )

    self.assertLen(compiled_instances, 1)
    inst = compiled_instances[0]
    inst.assert_called_once()
    _, kwargs = inst.call_args
    self.assertEqual(
        kwargs['qualcomm_htp_weight_sharing_channel_tile_size'], 64
    )

  @mock.patch(
      'litert_torch.generative.export_hf.experimental.litert_lm_npu_compiler.litert_lm_npu_compiler.ApplyPlugin'
  )
  def test_qualcomm_graph_transform(self, mock_apply_plugin_class):
    compiled_instances, input_litertlm_path, output_litertlm_path = (
        self._setup_mock_plugin_and_litertlm(mock_apply_plugin_class)
    )

    litert_lm_npu_compiler.compile_litertlm(
        input_litertlm=input_litertlm_path,
        output_litertlm=output_litertlm_path,
        backend='qualcomm',
        soc_model='SM8750',
        qualcomm_graph_transform='gqa',
    )

    self.assertLen(compiled_instances, 1)
    inst = compiled_instances[0]
    inst.assert_called_once()
    _, kwargs = inst.call_args
    self.assertEqual(kwargs['qualcomm_graph_transform'], 'gqa')

  @mock.patch(
      'litert_torch.generative.export_hf.experimental.litert_lm_npu_compiler.litert_lm_npu_compiler.ApplyPlugin'
  )
  def test_npu_executor_metadata_overrides(self, mock_apply_plugin_class):
    _, input_litertlm_path, output_litertlm_path = (
        self._setup_mock_plugin_and_litertlm(mock_apply_plugin_class)
    )
    exec_meta_path = os.path.join(self.test_dir, 'executor_metadata.pbtext')
    with open(exec_meta_path, 'w') as f:
      f.write(
          'llm_executor_metadata {\n  max_history_size: 1024\n}\n'
          'llm_npu_executor_metadata {\n'
          '  use_hw_cache_update_for_npu: true\n'
          '}\n'
      )
    main_model_path = os.path.join(self.test_dir, 'model.tflite')
    metadata_path = os.path.join(self.test_dir, 'metadata.pb')
    tokenizer_path = os.path.join(self.test_dir, 'tokenizer.model')
    builder = litertlm_builder.LitertLmFileBuilder()
    builder.add_tflite_model(
        main_model_path, llm_metadata_pb2.LlmMetadata.TF_LITE_PREFILL_DECODE
    )
    builder.add_llm_metadata(metadata_path)
    builder.add_executor_metadata(exec_meta_path)
    builder.add_sentencepiece_tokenizer(tokenizer_path)
    with open(input_litertlm_path, 'wb') as f:
      builder.build(f)

    unpack_dir = os.path.join(self.test_dir, 'unpacked_exec_meta')
    litert_lm_npu_compiler.compile_litertlm(
        input_litertlm=input_litertlm_path,
        output_litertlm=output_litertlm_path,
        backend='qualcomm',
        soc_model='SM8750',
        enable_neon_for_npu_greedy_sampling=True,
        use_hw_masking_for_npu=True,
        use_hw_cache_update_for_npu=True,
        use_hw_ple_for_npu=False,
        intermediate_dir=unpack_dir,
    )

    with open(
        os.path.join(unpack_dir, 'ExecutorMetadataProto.pbtext'), 'r'
    ) as f:
      pbtext = f.read()
    self.assertIn('enable_neon_for_npu_greedy_sampling: true', pbtext)
    self.assertIn('use_hw_masking_for_npu: true', pbtext)
    self.assertIn('use_hw_cache_update_for_npu: true', pbtext)
    self.assertIn('use_hw_ple_for_npu: false', pbtext)

  @mock.patch(
      'litert_torch.generative.export_hf.experimental.litert_lm_npu_compiler.litert_lm_npu_compiler.ApplyPlugin'
  )
  def test_vendor_sdk_plugin_dir_and_weights_in_graph(
      self, mock_apply_plugin_class
  ):
    compiled_instances, input_litertlm_path, output_litertlm_path = (
        self._setup_mock_plugin_and_litertlm(mock_apply_plugin_class)
    )
    sdk_root = pathlib.Path(self.test_dir) / 'ai_edge_litert_sdk_qualcomm'
    sdk_plugin_dir = sdk_root / 'vendors' / 'qualcomm' / 'compiler'
    sdk_plugin_dir.mkdir(parents=True)
    sdk_init = sdk_root / '__init__.py'
    sdk_init.touch()

    recorded_build_kwargs = []
    orig_build = litertlm_builder.LitertLmFileBuilder.build

    def spy_build(builder_self, stream, **kwargs):
      recorded_build_kwargs.append(kwargs)
      return orig_build(builder_self, stream, **kwargs)

    with (
        mock.patch.object(
            litert_lm_npu_compiler.importlib.util,
            'find_spec',
            return_value=mock.MagicMock(origin=str(sdk_init)),
        ),
        mock.patch.object(
            litertlm_builder.LitertLmFileBuilder,
            'build',
            autospec=True,
            side_effect=spy_build,
        ),
    ):
      litert_lm_npu_compiler.compile_litertlm(
          input_litertlm=input_litertlm_path,
          output_litertlm=output_litertlm_path,
          backend='qualcomm',
          soc_model='SM8750',
      )

    self.assertLen(compiled_instances, 1)
    _, kwargs = compiled_instances[0].call_args
    self.assertEqual(kwargs['libs'], str(sdk_plugin_dir))
    self.assertEqual(recorded_build_kwargs, [{'weights_in_model_graph': True}])


if __name__ == '__main__':
  absltest.main()
