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
"""Export tests for Gemma 4 with an MTP drafter (`gemma4_assistant`).

The target model is shaped like the dense Gemma 4 models (no per-layer
embeddings, five sliding layers per global layer, `attention_k_eq_v`, fewer KV
heads and wider heads on global layers), only tiny.
"""

import io
import json
import os

from litert_torch.generative.export_hf import export as export_pkg
import litert_torch.generative.export_hf.model_ext as _
import numpy as np
import torch
from transformers.models.gemma4 import configuration_gemma4
from transformers.models.gemma4 import modeling_gemma4
from transformers.models.gemma4_assistant import configuration_gemma4_assistant
from transformers.models.gemma4_assistant import modeling_gemma4_assistant

from absl.testing import absltest as googletest
import litert_lm
from litert_lm_builder import litertlm_header_schema_py_generated as header_schema
from litert_lm_builder import litertlm_peek
from ai_edge_litert import interpreter as interpreter_lib
from tensorflow.lite.python import schema_py_generated as schema_fb

_SLIDING = "sliding_attention"
_FULL = "full_attention"
_DENSE_LAYER_TYPES = ([_SLIDING] * 5 + [_FULL]) * 2
_VOCAB_SIZE = 96
_HIDDEN_SIZE = 64
_DRAFTER_HIDDEN_SIZE = 32
_SLIDING_WINDOW = 16
# The export rounds the ring up to a multiple of 32.
_RING = 32
_CACHE_LENGTH = 64
_VERIFY_WIDTH = 5
_PREFILL_LENGTH = 8
_PROMPT = "tok_5 tok_9 tok_12"
_MAX_OUTPUT_TOKENS = 32


def _text_config(
    *,
    hidden_size,
    intermediate_size,
    layer_types,
    num_kv_shared_layers,
    hidden_size_per_layer_input=0,
):
  return configuration_gemma4.Gemma4TextConfig(
      vocab_size=_VOCAB_SIZE,
      vocab_size_per_layer_input=(
          _VOCAB_SIZE if hidden_size_per_layer_input else 0
      ),
      hidden_size=hidden_size,
      intermediate_size=intermediate_size,
      hidden_size_per_layer_input=hidden_size_per_layer_input,
      num_hidden_layers=len(layer_types),
      num_kv_shared_layers=num_kv_shared_layers,
      num_attention_heads=4,
      num_key_value_heads=2,
      num_global_key_value_heads=1,
      attention_k_eq_v=True,
      head_dim=8,
      global_head_dim=16,
      sliding_window=_SLIDING_WINDOW,
      layer_types=list(layer_types),
      final_logit_softcapping=30.0,
      attention_dropout=0.0,
      hidden_activation="gelu_pytorch_tanh",
  )


def _write_tokenizer(checkpoint_dir):
  vocab = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3}
  for idx in range(4, _VOCAB_SIZE):
    vocab[f"tok_{idx}"] = idx
  tokenizer = {
      "version": "1.0",
      "truncation": None,
      "padding": None,
      "added_tokens": [],
      "normalizer": None,
      "pre_tokenizer": {"type": "Whitespace"},
      "post_processor": None,
      "decoder": None,
      "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "<unk>"},
  }
  tokenizer_config = {
      "tokenizer_class": "PreTrainedTokenizerFast",
      "pad_token": "<pad>",
      "bos_token": "<bos>",
      "eos_token": "<eos>",
      "unk_token": "<unk>",
  }
  with open(os.path.join(checkpoint_dir, "tokenizer.json"), "w") as f:
    json.dump(tokenizer, f)
  with open(os.path.join(checkpoint_dir, "tokenizer_config.json"), "w") as f:
    json.dump(tokenizer_config, f)


def _signatures(tflite_path):
  """Returns `{signature: (inputs, outputs)}` as `{name: (dtype, shape)}`."""
  with open(tflite_path, "rb") as f:
    model = schema_fb.ModelT.InitFromPackedBuf(f.read(), 0)
  type_names = {
      v: k for k, v in vars(schema_fb.TensorType).items() if isinstance(v, int)
  }
  signatures = {}
  for sig in model.signatureDefs:
    tensors = model.subgraphs[sig.subgraphIndex].tensors

    def describe(tensor_maps, tensors=tensors):
      return {
          m.name.decode("utf-8"): (
              type_names[tensors[m.tensorIndex].type],
              tuple(int(d) for d in tensors[m.tensorIndex].shape),
          )
          for m in tensor_maps
      }

    signatures[sig.signatureKey.decode("utf-8")] = (
        describe(sig.inputs),
        describe(sig.outputs),
    )
  return signatures


def _kv_cache(tensors):
  return {k: v for k, v in tensors.items() if k.startswith("kv_cache_")}


def _bundle_sections(bundle_path):
  """Returns the section data type names and the TFLite model types."""
  header = litertlm_peek.read_litertlm_header(bundle_path, io.StringIO())
  section_meta = header.SectionMetadata()
  data_type_names = {
      v: k
      for k, v in vars(header_schema.AnySectionDataType).items()
      if isinstance(v, int)
  }
  data_types = []
  model_types = []
  num_sections = section_meta.ObjectsLength() if section_meta else 0
  for idx in range(num_sections):
    section = section_meta.Objects(idx)
    if section is None:
      continue
    data_type = section.DataType()
    data_types.append(data_type_names[data_type])
    if data_type != header_schema.AnySectionDataType.TFLiteModel:
      continue
    model_type = litertlm_peek.get_model_type(section)
    if model_type is not None:
      model_types.append(model_type)
  return data_types, model_types


# The three helpers below fill the runtime inputs the way LiteRT-LM does for a
# step that starts at position `start` and covers `steps` tokens (one for
# `decode` and `draft`, the verify width for `verify`).
def _global_mask(start, steps, cache_length):
  mask = np.zeros((1, 1, steps, cache_length), dtype=np.bool_)
  for row in range(steps):
    mask[0, 0, row, : start + row + 1] = True
  return mask


def _ring_mask(start, steps, ring):
  mask = np.zeros((1, 1, steps, ring), dtype=np.bool_)
  for row in range(steps):
    position = start + row
    for slot in range(ring):
      distance = (position - slot) % ring
      mask[0, 0, row, slot] = (
          distance <= _SLIDING_WINDOW - 1
          and distance <= position
          and distance <= ring - steps
      )
  return mask


def _param_tensor(start, end):
  return np.array([[[[start, end, end, 0, 0, 0, 0]]]], dtype=np.int32)


class _TfliteModel:
  """Runs the signatures of a `.tflite` file on the CPU reference kernels."""

  def __init__(self, path):
    self._interpreter = interpreter_lib.Interpreter(
        model_path=path,
        experimental_op_resolver_type=(
            interpreter_lib.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
        ),
    )

  def input_shapes(self, signature):
    runner = self._interpreter.get_signature_runner(signature)
    return {
        name: tuple(int(d) for d in detail["shape"])
        for name, detail in runner.get_input_details().items()
    }

  def run(self, signature, **inputs):
    runner = self._interpreter.get_signature_runner(signature)
    return {name: np.array(value) for name, value in runner(**inputs).items()}


class _TargetModel:
  """Drives the exported target model one position at a time."""

  def __init__(self, path):
    self.model = _TfliteModel(path)
    shapes = self.model.input_shapes("decode")
    self.ring = shapes["local_mask"][-1]
    self.cache_length = shapes["mask"][-1]
    # Shape of one token of each per-token input ([1, tokens, ...]).
    self.token_input_shapes = {
        name: shapes[name][2:]
        for name in ("embeddings", "per_layer_embeddings")
        if name in shapes
    }
    self.kv_cache = {
        name: np.zeros(shape, dtype=np.float32)
        for name, shape in shapes.items()
        if name.startswith("kv_cache_")
    }

  def decode(self, token_inputs, position):
    """Decodes the token at `position` of the `[tokens, ...]` inputs."""
    outputs = self.model.run(
        "decode",
        input_pos=np.array([position], dtype=np.int32),
        mask=_global_mask(position, 1, self.cache_length),
        local_mask=_ring_mask(position, 1, self.ring),
        param_tensor=_param_tensor(position, position + 1),
        **{
            name: values[np.newaxis, position : position + 1]
            for name, values in token_inputs.items()
        },
        **self.kv_cache,
    )
    self.kv_cache = _kv_cache(outputs)
    return outputs["logits"][0, 0], outputs["activations"][0, 0]

  def verify(self, token_inputs, start, steps):
    """Verifies `steps` tokens from `start` of the `[tokens, ...]` inputs."""
    outputs = self.model.run(
        "verify",
        input_pos=np.arange(start, start + steps, dtype=np.int32),
        **{
            name: values[np.newaxis, start : start + steps]
            for name, values in token_inputs.items()
        },
        mask=_global_mask(start, steps, self.cache_length),
        local_mask=_ring_mask(start, steps, self.ring),
        param_tensor=_param_tensor(start, start + steps),
        **self.kv_cache,
    )
    self.kv_cache = _kv_cache(outputs)
    return outputs["logits"][0], outputs["activations"][0]


def _engine(bundle_path, *, speculative):
  mode = (
      litert_lm.SpeculativeDecodingMode.ON
      if speculative
      else litert_lm.SpeculativeDecodingMode.OFF
  )
  config = litert_lm.SpeculativeDecodingConfig(mode=mode)
  engine = litert_lm.Engine(
      bundle_path,
      backend=litert_lm.Backend.CPU(thread_count=2),
      max_num_tokens=_CACHE_LENGTH,
      cache_dir=":nocache",
      speculative_decoding_config=config,
  )
  return engine, config


def _generate(bundle_path, *, speculative):
  """Generates greedily from `_PROMPT` with LiteRT-LM on the CPU."""
  engine, config = _engine(bundle_path, speculative=speculative)
  with engine.create_session(
      max_output_tokens=_MAX_OUTPUT_TOKENS, speculative_decoding_config=config
  ) as session:
    session.run_prefill([_PROMPT])
    return list(session.run_decode().texts)


def _speculative_turn_metrics(bundle_path):
  """Returns the executor metrics of one speculatively decoded turn."""
  engine, _ = _engine(bundle_path, speculative=True)
  with engine.create_conversation() as conversation:
    message = conversation.send_message(
        _PROMPT, max_output_tokens=_MAX_OUTPUT_TOKENS
    )
  return dict(message.executor_stats.metrics)


class Gemma4MtpExportTest(googletest.TestCase):

  def _save_base(self, layer_types, **config_kwargs):
    torch.manual_seed(0)
    kwargs = dict(num_kv_shared_layers=0)
    kwargs.update(config_kwargs)
    config = _text_config(
        hidden_size=_HIDDEN_SIZE,
        intermediate_size=128,
        layer_types=layer_types,
        **kwargs,
    )
    model = modeling_gemma4.Gemma4ForCausalLM(config).eval()
    with torch.no_grad():
      # Zero logits for the special tokens, so that greedy generation never
      # picks the end-of-sequence token and runs to the output limit.
      model.lm_head.weight[:4].zero_()
    checkpoint_dir = self.create_tempdir().full_path
    model.save_pretrained(checkpoint_dir, safe_serialization=True)
    _write_tokenizer(checkpoint_dir)
    return checkpoint_dir

  def _save_assistant(self, **config_kwargs):
    torch.manual_seed(1)
    kwargs = dict(backbone_hidden_size=_HIDDEN_SIZE)
    kwargs.update(config_kwargs)
    config = configuration_gemma4_assistant.Gemma4AssistantConfig(
        text_config=_text_config(
            hidden_size=_DRAFTER_HIDDEN_SIZE,
            intermediate_size=64,
            layer_types=[_SLIDING, _SLIDING, _SLIDING, _FULL],
            num_kv_shared_layers=4,
        ),
        **kwargs,
    )
    model = modeling_gemma4_assistant.Gemma4AssistantForCausalLM(config).eval()
    checkpoint_dir = self.create_tempdir().full_path
    model.save_pretrained(checkpoint_dir, safe_serialization=True)
    return checkpoint_dir

  def _export(self, base_dir, assistant_model, **overrides):
    """Exports with the dense Gemma 4 GPU flag set, scaled down."""
    output_dir = self.create_tempdir().full_path
    kwargs = dict(
        model=base_dir,
        output_dir=output_dir,
        task="text_generation",
        target="cpu_gpu",
        use_v2=True,
        delete_in_memory_params=True,
        prefill_lengths=[_PREFILL_LENGTH],
        cache_length=_CACHE_LENGTH,
        enable_gpu_dynamic_cache=True,
        apply_gpu_composites=True,
        use_rope_composite=True,
        use_qkv_norm_rope_composite=True,
        use_sdpa_composite=True,
        sliding_window_ring_buffer_size=_SLIDING_WINDOW,
        use_bool_mask=True,
        externalize_embedder=True,
        single_token_embedder=True,
        externalize_weights=False,
        bundle_litert_lm=True,
        quantization_recipe=None,
        keep_temporary_files=True,
        litert_lm_llm_metadata_override="none",
        jinja_chat_template_override=None,
        sampler_top_k=1,
        assistant_model=assistant_model,
        mtp_verifier_step=_VERIFY_WIDTH,
    )
    kwargs.update(overrides)
    export_pkg.export(**kwargs)
    return output_dir

  def _assert_verify_matches_decode(self, model_path, start, rng):
    """Checks one `verify` call at `start` against one `decode` per token.

    Returns the target model after it decoded the verified tokens.
    """
    stepwise = _TargetModel(model_path)
    token_inputs = {
        name: rng.standard_normal((start + _VERIFY_WIDTH, *shape)).astype(
            np.float32
        )
        for name, shape in stepwise.token_input_shapes.items()
    }
    for position in range(start):
      stepwise.decode(token_inputs, position)
    kv_cache_at_start = dict(stepwise.kv_cache)

    expected = [
        stepwise.decode(token_inputs, position)
        for position in range(start, start + _VERIFY_WIDTH)
    ]
    verifier = _TargetModel(model_path)
    verifier.kv_cache = dict(kv_cache_at_start)
    logits, activations = verifier.verify(token_inputs, start, _VERIFY_WIDTH)

    np.testing.assert_allclose(
        logits, np.stack([row[0] for row in expected]), atol=1e-4
    )
    np.testing.assert_allclose(
        activations, np.stack([row[1] for row in expected]), atol=1e-4
    )
    for name, value in stepwise.kv_cache.items():
      np.testing.assert_allclose(
          verifier.kv_cache[name], value, atol=1e-5, err_msg=name
      )
    return stepwise

  def test_bundle_has_verify_and_draft_signatures(self):
    base_dir = self._save_base(_DENSE_LAYER_TYPES)
    assistant_dir = self._save_assistant()

    output_dir = self._export(base_dir, assistant_dir)

    data_types, model_types = _bundle_sections(
        os.path.join(output_dir, "model.litertlm")
    )
    self.assertIn("LlmMetadataProto", data_types)
    self.assertContainsSubset(
        ["tf_lite_prefill_decode", "tf_lite_embedder", "tf_lite_mtp_drafter"],
        model_types,
    )
    target = _signatures(os.path.join(output_dir, "model.tflite"))
    self.assertContainsSubset(
        ["decode", f"prefill_{_PREFILL_LENGTH}", "verify"], target
    )
    decode_inputs, decode_outputs = target["decode"]
    verify_inputs, verify_outputs = target["verify"]
    global_length = decode_inputs["mask"][1][-1]
    self.assertEqual(
        decode_outputs["activations"], ("FLOAT32", (1, 1, _HIDDEN_SIZE))
    )
    self.assertLen(_kv_cache(decode_inputs), 2 * len(_DENSE_LAYER_TYPES))
    self.assertEqual(
        verify_inputs,
        {
            "embeddings": ("FLOAT32", (1, _VERIFY_WIDTH, _HIDDEN_SIZE)),
            "input_pos": ("INT32", (_VERIFY_WIDTH,)),
            "mask": ("BOOL", (1, 1, _VERIFY_WIDTH, global_length)),
            "local_mask": ("BOOL", (1, 1, _VERIFY_WIDTH, _RING)),
            "param_tensor": ("INT32", (1, 1, 1, 7)),
            **_kv_cache(decode_inputs),
        },
    )
    self.assertEqual(
        verify_outputs,
        {
            "logits": ("FLOAT32", (1, _VERIFY_WIDTH, _VOCAB_SIZE)),
            "activations": ("FLOAT32", (1, _VERIFY_WIDTH, _HIDDEN_SIZE)),
            **_kv_cache(decode_outputs),
        },
    )
    drafter = _signatures(os.path.join(output_dir, "mtp_drafter.tflite"))
    self.assertEqual(list(drafter), ["draft"])
    draft_inputs, draft_outputs = drafter["draft"]
    # Layers 10 and 11 are the last sliding and the last global layer.
    donor_caches = {
        name: decode_outputs[name]
        for name in (
            "kv_cache_k_10",
            "kv_cache_v_10",
            "kv_cache_k_11",
            "kv_cache_v_11",
        )
    }
    self.assertEqual(
        draft_inputs,
        {
            "activations": ("FLOAT32", (1, 1, 2 * _HIDDEN_SIZE)),
            "input_pos": ("INT32", (1,)),
            "mask": ("BOOL", (1, 1, 1, global_length)),
            "local_mask": ("BOOL", (1, 1, 1, _RING)),
            "param_tensor": ("INT32", (1, 1, 1, 7)),
            **donor_caches,
        },
    )
    self.assertEqual(
        draft_outputs,
        {
            "logits": ("FLOAT32", (1, 1, _VOCAB_SIZE)),
            "projected_activations": ("FLOAT32", (1, 1, _HIDDEN_SIZE)),
        },
    )

  def test_verify_matches_decode_and_draft_matches_transformers(self):
    base_dir = self._save_base(_DENSE_LAYER_TYPES)
    assistant_dir = self._save_assistant()
    output_dir = self._export(base_dir, assistant_dir, bundle_litert_lm=False)
    model_path = os.path.join(output_dir, "model.tflite")
    drafter = _TfliteModel(os.path.join(output_dir, "mtp_drafter.tflite"))
    reference_drafter = (
        modeling_gemma4_assistant.Gemma4AssistantForCausalLM.from_pretrained(
            assistant_dir
        ).eval()
    )
    rng = np.random.default_rng(0)

    # The second start position makes `verify` write slots 30, 31, 0, 1, 2 of
    # the ring.
    for start in (3, _RING - 2):
      with self.subTest(start=start):
        stepwise = self._assert_verify_matches_decode(model_path, start, rng)

        # Draft the token after `start + _VERIFY_WIDTH - 1`, reading the
        # caches the target model has just written.
        num_tokens = start + _VERIFY_WIDTH
        last = num_tokens - 1
        kv_cache = stepwise.kv_cache
        draft_input = rng.standard_normal((1, 1, 2 * _HIDDEN_SIZE)).astype(
            np.float32
        )
        outputs = drafter.run(
            "draft",
            activations=draft_input,
            input_pos=np.array([last], dtype=np.int32),
            mask=_global_mask(last, 1, stepwise.cache_length),
            local_mask=_ring_mask(last, 1, stepwise.ring),
            param_tensor=_param_tensor(last, num_tokens),
            kv_cache_k_10=kv_cache["kv_cache_k_10"],
            kv_cache_v_10=kv_cache["kv_cache_v_10"],
            kv_cache_k_11=kv_cache["kv_cache_k_11"],
            kv_cache_v_11=kv_cache["kv_cache_v_11"],
        )

        # The reference gets the same keys and values in Transformers'
        # [batch, heads, tokens, head_dim] layout: the tokens inside the
        # sliding window, oldest first, and every token for the global layer.
        window = [
            position % stepwise.ring
            for position in range(num_tokens)
            if last - position < _SLIDING_WINDOW
        ]
        shared_kv_states = {
            _SLIDING: (
                torch.from_numpy(kv_cache["kv_cache_k_10"][:, :, window, :]),
                torch.from_numpy(
                    kv_cache["kv_cache_v_10"][:, :, :, window]
                ).transpose(-1, -2),
            ),
            _FULL: (
                torch.from_numpy(kv_cache["kv_cache_k_11"][:, :, :num_tokens]),
                torch.from_numpy(
                    kv_cache["kv_cache_v_11"][:, :, :, :num_tokens]
                ).transpose(-1, -2),
            ),
        }
        with torch.no_grad():
          reference = reference_drafter(
              inputs_embeds=torch.from_numpy(draft_input),
              position_ids=torch.tensor([[last]]),
              shared_kv_states=shared_kv_states,
              use_cache=False,
          )
        np.testing.assert_allclose(
            outputs["logits"], reference.logits.numpy(), atol=1e-3
        )
        np.testing.assert_allclose(
            outputs["projected_activations"],
            reference.last_hidden_state.numpy(),
            atol=1e-3,
        )

  def test_verify_matches_decode_with_shared_kv_and_fused_cache_update(self):
    # With the fused prefill cache update, the last KV-shared layer writes the
    # ring buffer its donor layer shares. `verify` must not do that: its rows
    # are written by the donor before any layer attends over the ring.
    base_dir = self._save_base(
        [_SLIDING, _SLIDING, _FULL, _SLIDING, _FULL, _SLIDING, _FULL],
        num_kv_shared_layers=2,
        hidden_size_per_layer_input=8,
    )
    output_dir = self._export(
        base_dir,
        "dummy",
        use_fused_sdpa_cache_update=True,
        bundle_litert_lm=False,
    )
    model_path = os.path.join(output_dir, "model.tflite")
    rng = np.random.default_rng(0)

    for start in (3, _RING - 2):
      with self.subTest(start=start):
        self._assert_verify_matches_decode(model_path, start, rng)

  def test_speculative_decoding_generates_the_same_tokens(self):
    base_dir = self._save_base(_DENSE_LAYER_TYPES)
    assistant_dir = self._save_assistant()
    output_dir = self._export(base_dir, assistant_dir)
    bundle_path = os.path.join(output_dir, "model.litertlm")

    plain = _generate(bundle_path, speculative=False)
    speculative = _generate(bundle_path, speculative=True)
    metrics = _speculative_turn_metrics(bundle_path)

    self.assertLen(plain, 1)
    self.assertGreaterEqual(len(plain[0].split()), 24)
    self.assertEqual(speculative, plain)
    self.assertGreater(metrics["mtp_rounds"], 0)

  def test_quantized_bundle_with_external_weights_runs(self):
    base_dir = self._save_base(_DENSE_LAYER_TYPES)
    assistant_dir = self._save_assistant()

    output_dir = self._export(
        base_dir,
        assistant_dir,
        quantization_recipe="dynamic_wi4b32_afp32",
        externalize_weights=True,
    )

    bundle_path = os.path.join(output_dir, "model.litertlm")
    data_types, model_types = _bundle_sections(bundle_path)
    self.assertIn("TFLiteWeights", data_types)
    self.assertIn("tf_lite_mtp_drafter", model_types)
    plain = _generate(bundle_path, speculative=False)
    speculative = _generate(bundle_path, speculative=True)
    metrics = _speculative_turn_metrics(bundle_path)
    self.assertGreaterEqual(len(plain[0].split()), 24)
    self.assertEqual(speculative, plain)
    self.assertGreater(metrics["mtp_rounds"], 0)

  def test_donors_are_the_last_cache_owning_layers_of_each_type(self):
    base_dir = self._save_base(
        [_SLIDING, _SLIDING, _FULL, _SLIDING, _FULL, _FULL]
    )
    assistant_dir = self._save_assistant()

    output_dir = self._export(base_dir, assistant_dir, bundle_litert_lm=False)

    draft_inputs, _ = _signatures(
        os.path.join(output_dir, "mtp_drafter.tflite")
    )["draft"]
    self.assertCountEqual(
        _kv_cache(draft_inputs),
        ["kv_cache_k_3", "kv_cache_v_3", "kv_cache_k_5", "kv_cache_v_5"],
    )

  def test_placeholder_assistant_exports_verify_without_drafter(self):
    base_dir = self._save_base([_SLIDING, _SLIDING, _FULL])

    output_dir = self._export(base_dir, "dummy")

    self.assertIn(
        "verify", _signatures(os.path.join(output_dir, "model.tflite"))
    )
    self.assertNotIn("mtp_drafter.tflite", os.listdir(output_dir))
    _, model_types = _bundle_sections(
        os.path.join(output_dir, "model.litertlm")
    )
    self.assertNotIn("tf_lite_mtp_drafter", model_types)

  def test_assistant_for_another_hidden_size_raises(self):
    base_dir = self._save_base([_SLIDING, _SLIDING, _FULL])
    assistant_dir = self._save_assistant(backbone_hidden_size=48)

    with self.assertRaisesRegex(ValueError, "hidden size 48.*has 64"):
      self._export(base_dir, assistant_dir)

  def test_assistant_with_ordered_embeddings_raises(self):
    base_dir = self._save_base([_SLIDING, _SLIDING, _FULL])
    assistant_dir = self._save_assistant(
        use_ordered_embeddings=True, num_centroids=8
    )

    with self.assertRaisesRegex(ValueError, "use_ordered_embeddings"):
      self._export(base_dir, assistant_dir)

  def test_int8_kv_cache_of_a_donor_layer_raises_before_the_export(self):
    base_dir = self._save_base([_SLIDING, _SLIDING, _FULL])
    assistant_dir = self._save_assistant()
    stats = {"max_abs": 2.0, "p99_99": 1.5}
    scales_json = self.create_tempfile(
        content=json.dumps(
            {"activation_stats": {"2": {"k_post": stats, "v": stats}}}
        )
    ).full_path
    output_dir = self.create_tempdir().full_path

    # The drafter would read the INT8 cache of layer 2 as float.
    with self.assertRaisesRegex(
        ValueError, r"layers \[2\] as INT8.*MTP drafter"
    ):
      self._export(
          base_dir,
          assistant_dir,
          output_dir=output_dir,
          kv_scales_json=scales_json,
      )

    self.assertNotIn("model.tflite", os.listdir(output_dir))

  def test_int8_kv_cache_that_no_drafter_reads_exports_with_the_drafter(self):
    base_dir = self._save_base(_DENSE_LAYER_TYPES)
    assistant_dir = self._save_assistant()
    stats = {"max_abs": 2.0, "p99_99": 1.5}
    scales_json = self.create_tempfile(
        content=json.dumps(
            {"activation_stats": {"5": {"k_post": stats, "v": stats}}}
        )
    ).full_path

    # Layers 5 and 11 are global. The drafter reads the caches of the last
    # sliding layer (10) and of the last global layer (11), so the cache of
    # layer 5 can be INT8.
    output_dir = self._export(
        base_dir,
        assistant_dir,
        kv_scales_json=scales_json,
        bundle_litert_lm=False,
    )

    target = _signatures(os.path.join(output_dir, "model.tflite"))
    for name in ("decode", f"prefill_{_PREFILL_LENGTH}", "verify"):
      for tensors in target[name]:
        int8_caches = sorted(
            key
            for key, (dtype, _) in _kv_cache(tensors).items()
            if dtype == "INT8"
        )
        self.assertEqual(int8_caches, ["kv_cache_k_5", "kv_cache_v_5"], name)
    draft_inputs, _ = _signatures(
        os.path.join(output_dir, "mtp_drafter.tflite")
    )["draft"]
    self.assertEqual(
        {key: dtype for key, (dtype, _) in _kv_cache(draft_inputs).items()},
        {
            "kv_cache_k_10": "FLOAT32",
            "kv_cache_v_10": "FLOAT32",
            "kv_cache_k_11": "FLOAT32",
            "kv_cache_v_11": "FLOAT32",
        },
    )


if __name__ == "__main__":
  googletest.main()
