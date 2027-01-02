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
"""Tests for export_lib."""

import json
import os
import shutil
import tempfile

from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized

from litert_torch.generative.export_hf.core import export_lib


class ExportLibTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.test_dir = tempfile.mkdtemp()

  def tearDown(self):
    shutil.rmtree(self.test_dir)
    super().tearDown()

  def test_maybe_patch_tokenizer_patches_incorrect_config(self):
    tokenizer_path = os.path.join(self.test_dir, "tokenizer.json")

    # BPE + Metaspace + BPE chars in vocab
    incorrect_config = {
        "model": {"type": "BPE", "vocab": {"ĠI": 1, "Ċ": 2, "hello": 3}},
        "pre_tokenizer": {"type": "Metaspace", "replacement": " "},
        "decoder": {
            "type": "Sequence",
            "decoders": [
                {
                    "type": "Replace",
                    "pattern": {"String": " "},
                    "content": " ",
                }
            ],
        },
    }

    with open(tokenizer_path, "w") as f:
      json.dump(incorrect_config, f)

    export_lib._maybe_patch_tokenizer(tokenizer_path)

    with open(tokenizer_path, "r") as f:
      patched_config = json.load(f)

    self.assertEqual(patched_config["pre_tokenizer"]["type"], "ByteLevel")
    self.assertEqual(patched_config["decoder"]["type"], "ByteLevel")
    self.assertTrue(patched_config["pre_tokenizer"]["use_regex"])
    self.assertTrue(patched_config["decoder"]["use_regex"])

  def test_maybe_patch_tokenizer_skips_correct_config(self):
    tokenizer_path = os.path.join(self.test_dir, "tokenizer.json")

    # BPE + ByteLevel
    correct_config = {
        "model": {"type": "BPE", "vocab": {"ĠI": 1, "Ċ": 2}},
        "pre_tokenizer": {"type": "ByteLevel"},
        "decoder": {"type": "ByteLevel"},
    }

    with open(tokenizer_path, "w") as f:
      json.dump(correct_config, f)

    export_lib._maybe_patch_tokenizer(tokenizer_path)

    with open(tokenizer_path, "r") as f:
      config = json.load(f)

    self.assertEqual(config["pre_tokenizer"]["type"], "ByteLevel")
    self.assertEqual(config["decoder"]["type"], "ByteLevel")
    self.assertNotIn("use_regex", config["pre_tokenizer"])

  def test_maybe_patch_tokenizer_skips_non_bpe(self):
    tokenizer_path = os.path.join(self.test_dir, "tokenizer.json")

    # WordPiece + Metaspace (dummy)
    config = {
        "model": {"type": "WordPiece", "vocab": {"hello": 1}},
        "pre_tokenizer": {"type": "Metaspace"},
    }

    with open(tokenizer_path, "w") as f:
      json.dump(config, f)

    export_lib._maybe_patch_tokenizer(tokenizer_path)

    with open(tokenizer_path, "r") as f:
      result_config = json.load(f)

    self.assertEqual(result_config["pre_tokenizer"]["type"], "Metaspace")

  def test_maybe_patch_tokenizer_handles_null_pre_tokenizer(self):
    tokenizer_path = os.path.join(self.test_dir, "tokenizer.json")
    config = {
        "model": {"type": "BPE", "vocab": {"hello": 1}},
        "pre_tokenizer": None,
        "decoder": None,
    }
    with open(tokenizer_path, "w") as f:
      json.dump(config, f)

    export_lib._maybe_patch_tokenizer(tokenizer_path)

    with open(tokenizer_path, "r") as f:
      result_config = json.load(f)
    self.assertIsNone(result_config["pre_tokenizer"])

  def test_maybe_patch_tokenizer_handles_unigram_list_vocab(self):
    tokenizer_path = os.path.join(self.test_dir, "tokenizer.json")
    config = {
        "model": {
            "type": "Unigram",
            "vocab": [["<unk>", 0.0], ["▁hello", -1.0]],
        },
        "pre_tokenizer": {"type": "Metaspace"},
    }
    with open(tokenizer_path, "w") as f:
      json.dump(config, f)

    export_lib._maybe_patch_tokenizer(tokenizer_path)

    with open(tokenizer_path, "r") as f:
      result_config = json.load(f)
    self.assertEqual(result_config["model"]["type"], "Unigram")

  def test_maybe_patch_tokenizer_skips_no_bpe_chars(self):
    tokenizer_path = os.path.join(self.test_dir, "tokenizer.json")

    # BPE + Metaspace but NO BPE chars in vocab
    config = {
        "model": {"type": "BPE", "vocab": {"hello": 1, "world": 2}},
        "pre_tokenizer": {"type": "Metaspace"},
    }

    with open(tokenizer_path, "w") as f:
      json.dump(config, f)

    export_lib._maybe_patch_tokenizer(tokenizer_path)

    with open(tokenizer_path, "r") as f:
      result_config = json.load(f)

    self.assertEqual(result_config["pre_tokenizer"]["type"], "Metaspace")

  def test_maybe_patch_tokenizer_skips_metaspace_with_literal_maltese_chars(
      self,
  ):
    tokenizer_path = os.path.join(self.test_dir, "tokenizer.json")

    # Genuine multilingual SentencePiece/Metaspace BPE (e.g. Parakeet-TDT-v3)
    # whose vocab predominantly uses '▁' but also includes Maltese 'Ġ' and 'Ċ'.
    config = {
        "model": {
            "type": "BPE",
            "vocab": {
                "▁what": 1,
                "▁paintings": 2,
                "▁were": 3,
                "Ġ": 4,
                "Ċ": 5,
            },
        },
        "pre_tokenizer": {"type": "Metaspace", "replacement": "▁"},
        "decoder": {"type": "Metaspace", "replacement": "▁"},
    }

    with open(tokenizer_path, "w") as f:
      json.dump(config, f)

    export_lib._maybe_patch_tokenizer(tokenizer_path)

    with open(tokenizer_path, "r") as f:
      result_config = json.load(f)

    self.assertEqual(result_config["pre_tokenizer"]["type"], "Metaspace")
    self.assertEqual(result_config["decoder"]["type"], "Metaspace")

  def _write_tokenizer_json(self, directory):
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, "tokenizer.json")
    with open(path, "w") as f:
      json.dump({"version": "1.0"}, f)
    return path

  def test_load_tokenizer_root_success_does_not_look_at_fallbacks(self):
    self._write_tokenizer_json(os.path.join(self.test_dir, "tokenizer-compat"))
    sentinel = object()
    with mock.patch.object(
        export_lib.transformers.AutoTokenizer,
        "from_pretrained",
        return_value=sentinel,
    ) as mock_from_pretrained, mock.patch.object(
        export_lib.transformers, "PreTrainedTokenizerFast"
    ) as mock_fast:
      tok = export_lib._load_tokenizer(self.test_dir, trust_remote_code=False)

    self.assertIs(tok, sentinel)
    mock_from_pretrained.assert_called_once_with(
        self.test_dir, trust_remote_code=False
    )
    mock_fast.assert_not_called()

  def test_load_tokenizer_falls_back_to_tokenizer_compat(self):
    compat_dir = os.path.join(self.test_dir, "tokenizer-compat")
    self._write_tokenizer_json(compat_dir)

    sentinel = object()
    with mock.patch.object(
        export_lib.transformers.AutoTokenizer,
        "from_pretrained",
        side_effect=[ValueError("requires trust_remote_code"), sentinel],
    ) as mock_from_pretrained:
      tok = export_lib._load_tokenizer(self.test_dir, trust_remote_code=False)

    self.assertIs(tok, sentinel)
    self.assertEqual(mock_from_pretrained.call_count, 2)
    self.assertEqual(mock_from_pretrained.call_args_list[1].args[0], compat_dir)

  def test_load_tokenizer_falls_back_to_tokenizer_compat_json(self):
    compat_json = self._write_tokenizer_json(
        os.path.join(self.test_dir, "tokenizer-compat")
    )
    self._write_tokenizer_json(self.test_dir)
    sentinel = object()
    with mock.patch.object(
        export_lib.transformers.AutoTokenizer,
        "from_pretrained",
        side_effect=[
            ValueError("requires trust_remote_code"),
            OSError("compat config"),
        ],
    ), mock.patch.object(
        export_lib.transformers,
        "PreTrainedTokenizerFast",
        return_value=sentinel,
    ) as mock_fast:
      tok = export_lib._load_tokenizer(self.test_dir, trust_remote_code=False)

    self.assertIs(tok, sentinel)
    mock_fast.assert_called_once_with(tokenizer_file=compat_json)

  def test_load_tokenizer_falls_back_to_root_tokenizer_json(self):
    os.makedirs(os.path.join(self.test_dir, "tokenizer-compat"))
    root_json = self._write_tokenizer_json(self.test_dir)
    sentinel = object()
    with mock.patch.object(
        export_lib.transformers.AutoTokenizer,
        "from_pretrained",
        side_effect=[
            ValueError("requires trust_remote_code"),
            OSError("compat config"),
        ],
    ), mock.patch.object(
        export_lib.transformers,
        "PreTrainedTokenizerFast",
        return_value=sentinel,
    ) as mock_fast:
      tok = export_lib._load_tokenizer(self.test_dir, trust_remote_code=False)

    self.assertIs(tok, sentinel)
    mock_fast.assert_called_once_with(tokenizer_file=root_json)

  def test_load_tokenizer_reraises_original_error_when_all_fallbacks_fail(
      self,
  ):
    os.makedirs(os.path.join(self.test_dir, "tokenizer-compat"))
    with mock.patch.object(
        export_lib.transformers.AutoTokenizer,
        "from_pretrained",
        side_effect=[
            ValueError("requires trust_remote_code"),
            OSError("compat config"),
        ],
    ):
      with self.assertRaisesRegex(ValueError, "requires trust_remote_code"):
        export_lib._load_tokenizer(self.test_dir, trust_remote_code=False)

  def test_load_tokenizer_hub_id_reraises_without_fallback(self):
    with mock.patch.object(
        export_lib.transformers.AutoTokenizer,
        "from_pretrained",
        side_effect=ValueError("requires trust_remote_code"),
    ) as mock_from_pretrained:
      with self.assertRaisesRegex(ValueError, "requires trust_remote_code"):
        export_lib._load_tokenizer(
            "org/does-not-exist-locally", trust_remote_code=False
        )
    mock_from_pretrained.assert_called_once()

  def test_asr_export_config_rules(self):
    config = export_lib.exportable_module_config.ExportableModuleConfig(
        model="dummy_asr_model",
        task=export_lib.exportable_module_config.ExportTask.AUTOMATIC_SPEECH_RECOGNITION,
        split_cache=True,
        export_vision_encoder=True,
    )
    self.assertEqual(
        config.task,
        export_lib.exportable_module_config.ExportTask.AUTOMATIC_SPEECH_RECOGNITION,
    )
    self.assertFalse(config.export_audio_encoder)
    self.assertTrue(config.bundle_litert_lm)
    self.assertFalse(config.export_vision_encoder)
    self.assertFalse(config.split_cache)
    self.assertFalse(config.externalize_embedder)
    self.assertFalse(config.single_token_embedder)
    self.assertFalse(config.externalize_rope)
    self.assertEqual(config.input_sec, 1.0)
    self.assertEqual(config.stateful_after, -1)

    config_legacy = export_lib.exportable_module_config.ExportableModuleConfig(
        model="dummy_asr_model",
        task=export_lib.exportable_module_config.ExportTask.AUTOMATIC_SPEECH_RECOGNITION,
        bundle_litert_lm=False,
    )
    self.assertFalse(config_legacy.bundle_litert_lm)
    self.assertFalse(config_legacy.export_audio_encoder)

  def test_exported_model_artifacts_audio_fields(self):
    artifacts = export_lib.ExportedModelArtifacts(
        audio_encoder_model_path="path/to/audio_encoder.tflite",
    )
    self.assertEqual(
        artifacts.audio_encoder_model_path, "path/to/audio_encoder.tflite"
    )

  def test_cache_lengths_config_rules(self):
    # Test default initialization
    config = export_lib.exportable_module_config.ExportableModuleConfig(
        model="dummy_model",
        cache_length=1024,
    )
    self.assertEqual(config.cache_lengths, [1024])

    # Test explicit initialization
    config = export_lib.exportable_module_config.ExportableModuleConfig(
        model="dummy_model",
        cache_lengths=[1024, 4096],
    )
    self.assertEqual(config.cache_lengths, [1024, 4096])

    # Test empty cache_lengths defaults to cache_length
    config = export_lib.exportable_module_config.ExportableModuleConfig(
        model="dummy_model",
        cache_length=2048,
        cache_lengths=[],
    )
    self.assertEqual(config.cache_lengths, [2048])

    # Test error when dynamic shape is enabled with multiple cache lengths
    with self.assertRaisesRegex(
        ValueError,
        "Dynamic shape is not supported with multiple cache lengths.",
    ):
      export_lib.exportable_module_config.ExportableModuleConfig(
          model="dummy_model",
          enable_dynamic_shape=True,
          cache_lengths=[1024, 4096],
      )

  def test_gpu_dynamic_shapes_config_rules(self):
    # Only prefill
    config = export_lib.exportable_module_config.ExportableModuleConfig(
        model="dummy_model",
        prefill_lengths=[32, 128],
        cache_length=1024,
        enable_gpu_dynamic_prefill=True,
    )
    self.assertEqual(config.prefill_lengths, [37, 131])
    self.assertEqual(config.cache_length, 1024)

    # Only cache
    config = export_lib.exportable_module_config.ExportableModuleConfig(
        model="dummy_model",
        prefill_lengths=[32, 128],
        cache_length=1024,
        enable_gpu_dynamic_cache=True,
    )
    self.assertEqual(config.prefill_lengths, [32, 128])
    self.assertEqual(config.cache_length, 1031)

    # Both
    config = export_lib.exportable_module_config.ExportableModuleConfig(
        model="dummy_model",
        prefill_lengths=[32, 128],
        cache_length=1024,
        enable_gpu_dynamic_prefill=True,
        enable_gpu_dynamic_cache=True,
    )
    self.assertEqual(config.prefill_lengths, [37, 131])
    self.assertEqual(config.cache_length, 1031)

  def test_gpu_dynamic_shapes_conflict(self):
    with self.assertRaises(ValueError):
      export_lib.exportable_module_config.ExportableModuleConfig(
          model="dummy_model",
          enable_dynamic_shape=True,
          enable_gpu_dynamic_prefill=True,
      )
    with self.assertRaises(ValueError):
      export_lib.exportable_module_config.ExportableModuleConfig(
          model="dummy_model",
          enable_dynamic_shape=True,
          enable_gpu_dynamic_cache=True,
      )

  @mock.patch(
      "litert_torch.generative.export_hf.core.export_lib.mu_pass_lib"
      ".update_model"
  )
  @mock.patch(
      "litert_torch.generative.export_hf.core.export_lib"
      ".get_prefill_decode_exportable_cls"
  )
  @mock.patch(
      "litert_torch.generative.export_hf.core.export_lib.converter_utils"
      ".Converter"
  )
  @mock.patch(
      "litert_torch.generative.export_hf.core.export_lib.model_ext_patches"
      ".get_patch_context"
  )
  def test_export_signature_naming(
      self,
      mock_patch_context,
      mock_converter_cls,
      mock_get_cls,
      mock_update_model,
  ):
    del mock_patch_context  # Unused.
    # Setup mocks
    mock_update_model.side_effect = lambda x: x
    mock_prefill_cls = mock.MagicMock()
    mock_decode_cls = mock.MagicMock()
    mock_get_cls.return_value = (mock_prefill_cls, mock_decode_cls)

    def mock_prefill_init(model, export_config, source_model_artifacts):
      del model, source_model_artifacts  # Unused.
      instance = mock.MagicMock()
      def get_sample_inputs(model_config):
        del model_config  # Unused.
        return {
            f"prefill_{length}": ({"input": 1}, None)
            for length in export_config.prefill_lengths
        }
      instance.get_sample_inputs.side_effect = get_sample_inputs
      return instance

    mock_prefill_cls.side_effect = mock_prefill_init

    mock_decode_instance = mock_decode_cls.return_value
    mock_decode_instance.get_sample_inputs.return_value = {
        "decode": ({"input": 2}, None)
    }

    mock_converter = mock_converter_cls.return_value
    added_signatures = []

    def mock_add_signature(name, module, sample_kwargs, dynamic_shapes=None):
      del module, sample_kwargs, dynamic_shapes  # Unused.
      added_signatures.append(name)
    mock_converter.add_signature.side_effect = mock_add_signature

    mock_model = mock.MagicMock()
    mock_artifacts = mock.MagicMock()
    mock_artifacts.model = mock_model
    mock_artifacts.model_config.model_type = "dummy"
    mock_artifacts.text_model_config = mock.MagicMock()

    # Scenario 1: Single cache length (backward compatible)
    config_single = export_lib.exportable_module_config.ExportableModuleConfig(
        model="dummy_model",
        cache_length=1024,
        quantization_recipe=None,
        work_dir=self.test_dir,
    )

    export_lib.export_text_prefill_decode_model(
        mock_artifacts, config_single, export_lib.ExportedModelArtifacts()
    )

    expected_sigs_single = [
        f"prefill_{length}" for length in config_single.prefill_lengths
    ] + ["decode"]
    self.assertEqual(added_signatures, expected_sigs_single)

    # Scenario 2: Multiple cache lengths
    added_signatures.clear()
    config_multi = export_lib.exportable_module_config.ExportableModuleConfig(
        model="dummy_model",
        cache_lengths=[1024, 2048],
        quantization_recipe=None,
        work_dir=self.test_dir,
    )

    export_lib.export_text_prefill_decode_model(
        mock_artifacts, config_multi, export_lib.ExportedModelArtifacts()
    )

    expected_sigs_multi = []
    for cache_len in config_multi.cache_lengths:
      for length in config_multi.prefill_lengths:
        expected_sigs_multi.append(f"prefill_{length}_cache_{cache_len}")
      expected_sigs_multi.append(f"decode_cache_{cache_len}")
    self.assertEqual(added_signatures, expected_sigs_multi)

  @mock.patch(
      "litert_torch.generative.export_hf.core.export_lib"
      ".verify_model_compatibility"
  )
  @mock.patch(
      "litert_torch.generative.export_hf.core.export_lib.weights_loader_lib"
  )
  @mock.patch(
      "litert_torch.generative.export_hf.core.export_lib.model_ext_patches"
      ".get_patch_context"
  )
  @mock.patch("litert_torch.generative.export_hf.core.export_lib.transformers")
  def test_load_model_use_v2_loads_generation_config(
      self,
      mock_transformers,
      mock_patch_context,
      mock_weights_loader_lib,
      mock_verify_compat,
  ):
    del mock_patch_context, mock_verify_compat  # Unused.
    mock_config = mock.MagicMock()
    mock_config.model_type = "gemma3"
    del mock_config.text_config
    mock_transformers.AutoConfig.from_pretrained.return_value = mock_config

    mock_model = mock.MagicMock()
    mock_model.to.return_value = mock_model
    mock_transformers.AutoModelForCausalLM.from_config.return_value = mock_model
    mock_weights_loader_lib.cast_params_.return_value = mock_model

    mock_gen_config = mock.MagicMock()
    mock_transformers.GenerationConfig.from_pretrained.return_value = (
        mock_gen_config
    )

    export_config = export_lib.exportable_module_config.ExportableModuleConfig(
        model="dummy_model",
        use_v2=True,
        use_random_weights=False,
    )
    artifacts = export_lib.load_model("dummy_model", export_config)

    mock_weights_loader_lib.HFCheckpointWeightsLoader.assert_called_once()
    loader_kwargs = (
        mock_weights_loader_lib.HFCheckpointWeightsLoader.call_args.kwargs
    )
    self.assertIs(loader_kwargs["config"], mock_config)
    self.assertIs(loader_kwargs["export_config"], export_config)
    mock_transformers.GenerationConfig.from_pretrained.assert_called_once_with(
        "dummy_model",
        trust_remote_code=False,
    )
    self.assertIs(artifacts.model.generation_config, mock_gen_config)
    self.assertEqual(mock_gen_config.cache_implementation, "static")
    self.assertFalse(mock_gen_config.do_sample)

  @parameterized.named_parameters(
      dict(
          testcase_name="keep_temporary_files",
          keep_temporary_files=True,
          expected_export_dir="/out/model_intermediates",
      ),
      dict(
          testcase_name="converter_managed_scratch_dir",
          keep_temporary_files=False,
          expected_export_dir=None,
      ),
  )
  def test_v2_convert_kwargs_export_dir(
      self, keep_temporary_files, expected_export_dir
  ):
    config = export_lib.exportable_module_config.ExportableModuleConfig(
        model="dummy_model",
        use_v2=True,
        keep_temporary_files=keep_temporary_files,
    )
    kwargs = export_lib._v2_convert_kwargs(config, None, "/out/model.tflite")
    self.assertEqual(kwargs.get("export_dir"), expected_export_dir)
    self.assertEqual(kwargs["output_file_path"], "/out/model.tflite")

  @parameterized.named_parameters(
      dict(testcase_name="cleanup", keep_temporary_files=False),
      dict(testcase_name="keep_temporary_files", keep_temporary_files=True),
  )
  def test_quantize_and_cleanup(self, keep_temporary_files):
    unquantized_path = os.path.join(self.test_dir, "model.tflite")
    quantized_path = os.path.join(
        self.test_dir, "model_quantized_dynamic_wi8_afp32.tflite"
    )
    with open(unquantized_path, "w") as f:
      f.write("fp32")
    with open(quantized_path, "w") as f:
      f.write("int8")

    with mock.patch.object(
        export_lib.quantization,
        "maybe_quantize_model",
        return_value=quantized_path,
    ):
      result_path = export_lib._quantize_and_cleanup(
          unquantized_path,
          "dynamic_wi8_afp32",
          keep_temporary_files=keep_temporary_files,
      )
    self.assertEqual(result_path, quantized_path)
    self.assertEqual(os.path.exists(unquantized_path), keep_temporary_files)
    self.assertTrue(os.path.exists(quantized_path))

  @parameterized.named_parameters(
      ("weight_only_wi8", "weight_only_wi8_afp32"),
      ("weight_only_wi4", "weight_only_wi4_afp32"),
  )
  def test_export_embedder_model_weight_only_skips_dequantize(
      self, recipe_name
  ):
    from ai_edge_litert import interpreter as interpreter_lib
    from ai_edge_litert import schema_py_generated as schema_fb
    from ai_edge_litert.tools import flatbuffer_utils
    import numpy as np
    import torch
    import transformers

    class _DummyLM(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self._embed = torch.nn.Embedding(4096, 128)

      def get_input_embeddings(self):
        return self._embed

    torch.manual_seed(0)
    model = _DummyLM().eval()
    model_cfg = transformers.PretrainedConfig(
        model_type="llama", vocab_size=4096, hidden_size=128
    )
    source_artifacts = export_lib.SourceModelArtifacts(
        model=model,
        model_config=model_cfg,
        text_model_config=model_cfg,
        tokenizer=None,
    )
    export_config = export_lib.exportable_module_config.ExportableModuleConfig(
        model="dummy",
        work_dir=self.test_dir,
        use_v2=False,
        prefill_lengths=[4],
        single_token_embedder=False,
        quantization_recipe=recipe_name,
    )

    exported = export_lib.export_embedder_model(
        source_artifacts, export_config, export_lib.ExportedModelArtifacts()
    )
    self.assertIsNotNone(exported.embedder_model_path)
    assert exported.embedder_model_path is not None
    self.assertTrue(os.path.isfile(exported.embedder_model_path))

    fb = flatbuffer_utils.read_model(exported.embedder_model_path)
    self.assertLen(fb.subgraphs, 2)
    for sg in fb.subgraphs:
      op_codes = [
          flatbuffer_utils.get_builtin_code_from_operator_code(
              fb.operatorCodes[op.opcodeIndex]
          )
          for op in sg.operators
      ]
      self.assertNotIn(schema_fb.BuiltinOperator.DEQUANTIZE, op_codes)
      self.assertIn(schema_fb.BuiltinOperator.EMBEDDING_LOOKUP, op_codes)

    interp = interpreter_lib.Interpreter(
        model_path=exported.embedder_model_path
    )
    decode_runner = interp.get_signature_runner("decode_embedder")
    out = decode_runner(token_ids=np.array([[3]], dtype=np.int32))["embeddings"]
    self.assertEqual(out.shape, (1, 1, 128))

  def test_export_additional_models_per_layer_embedder_skips_dequantize(self):
    from ai_edge_litert import schema_py_generated as schema_fb
    from ai_edge_litert.tools import flatbuffer_utils
    import torch
    import transformers

    class _DummyPerLayerModel(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.ple = torch.nn.Embedding(64, 32)

    class _DummyPerLayerExportable(torch.nn.Module):

      def __init__(self, model):
        super().__init__()
        self.ple = model.ple

      def forward(self, token_ids):
        return {"per_layer_embeddings": self.ple(token_ids)}

      def get_sample_inputs(self, text_model_config, export_config):
        del text_model_config, export_config
        return {
            "decode_per_layer_embedder": (
                {"token_ids": torch.ones((1, 1), dtype=torch.int32)},
                {},
            )
        }

    torch.manual_seed(0)
    model_cfg = transformers.PretrainedConfig(
        model_type="gemma4", vocab_size=64, hidden_size=32
    )
    source_artifacts = export_lib.SourceModelArtifacts(
        model=_DummyPerLayerModel().eval(),
        model_config=model_cfg,
        text_model_config=model_cfg,
        tokenizer=None,
    )
    export_config = export_lib.exportable_module_config.ExportableModuleConfig(
        model="dummy",
        work_dir=self.test_dir,
        use_v2=False,
        quantization_recipe="weight_only_wi8_afp32",
    )

    exported = export_lib.export_additional_models_impl(
        "per_layer_embedder",
        _DummyPerLayerExportable,
        source_artifacts,
        export_config,
        export_lib.ExportedModelArtifacts(),
    )
    self.assertIsNotNone(exported.additional_model_paths)
    assert exported.additional_model_paths is not None
    ple_path = exported.additional_model_paths["per_layer_embedder"]
    fb = flatbuffer_utils.read_model(ple_path)
    op_codes = [
        flatbuffer_utils.get_builtin_code_from_operator_code(
            fb.operatorCodes[op.opcodeIndex]
        )
        for sg in fb.subgraphs
        for op in sg.operators
    ]
    self.assertNotIn(schema_fb.BuiltinOperator.DEQUANTIZE, op_codes)
    self.assertIn(schema_fb.BuiltinOperator.EMBEDDING_LOOKUP, op_codes)


if __name__ == "__main__":
  absltest.main()
