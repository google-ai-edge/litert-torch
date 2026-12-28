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
"""Tests for static INT8 KV caches of Gemma 4 global attention layers.

The export tests run a tiny random Gemma 4 text model with the layer structure
of the large dense models (5 sliding-window layers per global layer,
`attention_k_eq_v`, wider and fewer KV heads in the global layers) through the
full `export()` pipeline, and then check the produced flatbuffer and run it in
the LiteRT CPU interpreter.
"""

import json
import os
import shutil
import tempfile
from typing import Any

from absl import logging
from absl.testing import parameterized
import flatbuffers.flexbuffers as flexbuffers
from litert_torch.generative.export_hf import export as export_lib
from litert_torch.generative.export_hf.core import cache as cache_lib
from litert_torch.generative.export_hf.core import exportable_module_config
from litert_torch.generative.export_hf.core.sliding_window import attention_mask as sliding_window_attention_mask
from litert_torch.generative.export_hf.experimental.composites import sdpa as sdpa_lib
from litert_torch.generative.export_hf.model_ext import extension as extension_lib
from litert_torch.generative.export_hf.model_ext.gemma4 import check_kv_int8_export
from litert_torch.generative.export_hf.model_ext.gemma4 import extension as gemma4_extension
from litert_torch.generative.export_hf.model_ext.gemma4 import patch as gemma4_patch
import numpy as np
import torch
import transformers
from transformers.models.gemma4 import configuration_gemma4
from transformers.models.gemma4 import modeling_gemma4

from absl.testing import absltest as googletest
from ai_edge_litert import interpreter as interpreter_lib  # pylint: disable=g-direct-tensorflow-import
from ai_edge_litert import schema_py_generated as schema_fb

_NUM_LAYERS = 12
_GLOBAL_LAYERS = (5, 11)
_LOCAL_LAYERS = tuple(i for i in range(_NUM_LAYERS) if i not in _GLOBAL_LAYERS)
_HIDDEN_SIZE = 32
_VOCAB_SIZE = 64
_NUM_HEADS = 4
_LOCAL_KV_HEADS = 2
_LOCAL_HEAD_DIM = 8
_GLOBAL_KV_HEADS = 1
_GLOBAL_HEAD_DIM = 16
_SLIDING_WINDOW = 16
_RING_BUFFER_SIZE = 32
_PREFILL_LENGTH = 8
_CACHE_LENGTH = 32
# `enable_gpu_dynamic_cache` rounds the cache length up to the next prime.
_EXPORTED_CACHE_LENGTH = 37
_DECODE_STEPS = 4
_NUM_TOKENS = _PREFILL_LENGTH + _DECODE_STEPS
_PREFILL_SIGNATURE = f"prefill_{_PREFILL_LENGTH}"
_SIGNATURE_TOKENS = {_PREFILL_SIGNATURE: _PREFILL_LENGTH, "decode": 1}


def _tiny_text_config(**overrides) -> configuration_gemma4.Gemma4TextConfig:
  """A tiny text config with the structure of the large dense Gemma 4 models."""
  kwargs = dict(
      vocab_size=_VOCAB_SIZE,
      vocab_size_per_layer_input=_VOCAB_SIZE,
      hidden_size=_HIDDEN_SIZE,
      intermediate_size=2 * _HIDDEN_SIZE,
      hidden_size_per_layer_input=0,
      num_hidden_layers=_NUM_LAYERS,
      num_kv_shared_layers=0,
      num_attention_heads=_NUM_HEADS,
      num_key_value_heads=_LOCAL_KV_HEADS,
      num_global_key_value_heads=_GLOBAL_KV_HEADS,
      attention_k_eq_v=True,
      head_dim=_LOCAL_HEAD_DIM,
      global_head_dim=_GLOBAL_HEAD_DIM,
      sliding_window=_SLIDING_WINDOW,
      layer_types=[
          "full_attention" if i in _GLOBAL_LAYERS else "sliding_attention"
          for i in range(_NUM_LAYERS)
      ],
      attention_dropout=0.0,
      hidden_activation="gelu_pytorch_tanh",
  )
  kwargs.update(overrides)
  return configuration_gemma4.Gemma4TextConfig(**kwargs)


def _build_tiny_model() -> modeling_gemma4.Gemma4ForCausalLM:
  """Builds the tiny model with weights large enough for attention to matter."""
  torch.manual_seed(0)
  model = modeling_gemma4.Gemma4ForCausalLM(_tiny_text_config()).eval()
  with torch.no_grad():
    for param in model.parameters():
      if param.dim() >= 2:
        # Unit-variance layer outputs, so every layer changes the residual
        # stream visibly and an error in one attention layer reaches the logits.
        param.normal_(std=param.shape[-1] ** -0.5)
      else:
        # Norm weights: distinct per-dimension scales, as in a trained model.
        param.uniform_(0.5, 1.5)
  return model


def _write_minimal_tokenizer(checkpoint_dir: str) -> None:
  """Writes a word-level tokenizer; `export()` loads one from the checkpoint."""
  vocab = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3}
  vocab.update({f"tok_{i}": i for i in range(4, _VOCAB_SIZE)})
  with open(os.path.join(checkpoint_dir, "tokenizer.json"), "w") as f:
    json.dump(
        {
            "version": "1.0",
            "truncation": None,
            "padding": None,
            "added_tokens": [],
            "normalizer": None,
            "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": None,
            "decoder": None,
            "model": {
                "type": "WordLevel",
                "vocab": vocab,
                "unk_token": "<unk>",
            },
        },
        f,
    )
  with open(os.path.join(checkpoint_dir, "tokenizer_config.json"), "w") as f:
    json.dump(
        {
            "tokenizer_class": "PreTrainedTokenizerFast",
            "pad_token": "<pad>",
            "bos_token": "<bos>",
            "eos_token": "<eos>",
            "unk_token": "<unk>",
        },
        f,
    )


def _export(checkpoint_dir: str, output_dir: str, **overrides) -> str:
  """Exports the tiny checkpoint with the production flags."""
  kwargs = dict(
      model=checkpoint_dir,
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
      sliding_window_ring_buffer_size=_RING_BUFFER_SIZE,
      use_bool_mask=True,
      externalize_embedder=True,
      single_token_embedder=True,
      # The interpreter needs the weights in the flatbuffer.
      externalize_weights=False,
      bundle_litert_lm=False,
      keep_temporary_files=True,
      quantization_recipe=None,
      litert_lm_llm_metadata_override="none",
      jinja_chat_template_override=None,
  )
  kwargs.update(overrides)
  export_lib.export(**kwargs)
  # The weight quantizer writes its output next to the float model.
  name = (
      "model_quantized.tflite"
      if kwargs["quantization_recipe"]
      else "model.tflite"
  )
  return os.path.join(output_dir, name)


def _load_flatbuffer(path: str) -> Any:
  with open(path, "rb") as f:
    return schema_fb.ModelT.InitFromPackedBuf(f.read(), 0)


def _decode(value: Any) -> str:
  return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def _signature(
    model: Any, key: str
) -> tuple[Any, dict[str, int], dict[str, int]]:
  """Returns (main subgraph, input name -> tensor, output name -> tensor)."""
  for sig in model.signatureDefs:
    if _decode(sig.signatureKey) == key:
      return (
          model.subgraphs[sig.subgraphIndex],
          {_decode(t.name): int(t.tensorIndex) for t in sig.inputs},
          {_decode(t.name): int(t.tensorIndex) for t in sig.outputs},
      )
  raise AssertionError(
      f"No signature {key!r} in"
      f" {[_decode(s.signatureKey) for s in model.signatureDefs]}"
  )


def _builtin_code(model: Any, op: Any) -> int:
  code = model.operatorCodes[op.opcodeIndex]
  return max(int(code.builtinCode), int(code.deprecatedBuiltinCode))


def _composite_name(model: Any, op: Any) -> str:
  if _builtin_code(model, op) != schema_fb.BuiltinOperator.STABLEHLO_COMPOSITE:
    return ""
  return _decode(op.builtinOptions2.name)


def _composite_attributes(op: Any) -> dict[str, Any]:
  raw = op.builtinOptions2.compositeAttributes
  if raw is None or len(raw) == 0:  # pylint: disable=g-explicit-length-test
    return {}
  return flexbuffers.Loads(bytes(bytearray(raw)))


def _composites(model: Any, subgraph: Any, name: str) -> list[Any]:
  return [op for op in subgraph.operators if _composite_name(model, op) == name]


def _op_sequence(model: Any, subgraph: Any) -> list[tuple[int, str]]:
  return [
      (_builtin_code(model, op), _composite_name(model, op))
      for op in subgraph.operators
  ]


def _shape(tensor: Any) -> list[int]:
  return [] if tensor.shape is None else [int(d) for d in tensor.shape]


def _scales(tensor: Any) -> list[float]:
  quant = tensor.quantization
  if quant is None or quant.scale is None:
    return []
  return [float(s) for s in quant.scale]


def _zero_points(tensor: Any) -> list[int]:
  quant = tensor.quantization
  if quant is None or quant.zeroPoint is None:
    return []
  return [int(z) for z in quant.zeroPoint]


def _global_mask(start: int, tokens: int) -> np.ndarray:
  """Causal mask of a global layer: the cache is written before it is read."""
  keys = np.arange(_EXPORTED_CACHE_LENGTH)[None, :]
  rows = start + np.arange(tokens)[:, None]
  return (keys <= rows)[None, None]


def _local_mask(start: int, tokens: int) -> np.ndarray:
  """The sliding-window mask the runtime passes for a ring buffer cache."""
  if tokens == 1:
    mask = sliding_window_attention_mask.build_sliding_window_decode_mask(
        _SLIDING_WINDOW,
        _RING_BUFFER_SIZE,
        torch.tensor([start], dtype=torch.int32),
        use_bool_mask=True,
    )
  else:
    mask = sliding_window_attention_mask.build_full_mask_with_valid_mask(
        torch.ones((1, tokens), dtype=torch.bool),
        _SLIDING_WINDOW,
        _RING_BUFFER_SIZE,
        torch.tensor(start, dtype=torch.int32),
        use_bool_mask=True,
    )
  return mask.numpy()


def _run_model(
    model_path: str,
    embeddings: np.ndarray,
    zero_global_caches_before_decode: bool = False,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
  """Runs one prefill chunk and `_DECODE_STEPS` decode steps on CPU.

  Args:
    model_path: The exported prefill/decode model.
    embeddings: `[1, _NUM_TOKENS, hidden]` input embeddings.
    zero_global_caches_before_decode: Whether to clear the global layers' KV
      caches after the prefill, so decode loses what they held.

  Returns:
    The decode logits `[_DECODE_STEPS, vocab]` and the final KV caches.
  """
  interp = interpreter_lib.Interpreter(
      model_path=model_path,
      experimental_op_resolver_type=(
          interpreter_lib.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
      ),
  )
  prefill = interp.get_signature_runner(_PREFILL_SIGNATURE)
  decode = interp.get_signature_runner("decode")
  caches = {
      name: np.zeros(detail["shape"], dtype=detail["dtype"])
      for name, detail in prefill.get_input_details().items()
      if name.startswith("kv_cache_")
  }

  def step(runner, start: int, tokens: int) -> dict[str, np.ndarray]:
    end = start + tokens
    return runner(
        embeddings=embeddings[:, start:end],
        input_pos=np.arange(start, end, dtype=np.int32),
        mask=_global_mask(start, tokens),
        local_mask=_local_mask(start, tokens),
        # [0]: tokens in the cache before this call, [1]: after it.
        param_tensor=np.array(
            [[[[start, end, end, 0, 0, 0, 0]]]], dtype=np.int32
        ),
        **caches,
    )

  outputs = step(prefill, 0, _PREFILL_LENGTH)
  caches = {name: outputs[name] for name in caches}
  if zero_global_caches_before_decode:
    for layer in _GLOBAL_LAYERS:
      for kind in ("k", "v"):
        caches[f"kv_cache_{kind}_{layer}"] = np.zeros_like(
            caches[f"kv_cache_{kind}_{layer}"]
        )
  logits = []
  for i in range(_DECODE_STEPS):
    outputs = step(decode, _PREFILL_LENGTH + i, 1)
    caches = {name: outputs[name] for name in caches}
    logits.append(outputs["logits"].reshape(-1))
  return np.stack(logits), caches


def _written_rows(caches: dict[str, np.ndarray], kind: str, layer: int):
  """Returns the written and unwritten entries `[heads, tokens, dim]`."""
  cache = caches[f"kv_cache_{kind}_{layer}"][0]
  if kind == "v":
    cache = cache.transpose(0, 2, 1)  # [heads, dim, S] -> [heads, S, dim]
  return cache[:, :_NUM_TOKENS], cache[:, _NUM_TOKENS:]


def _quantize(values: np.ndarray, scale: float) -> np.ndarray:
  return np.clip(np.rint(values / np.float32(scale)), -128, 127)


class Int8KvExportTest(parameterized.TestCase):
  """Exports the tiny model with float and with INT8 global KV caches."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls._tmp_dir = tempfile.mkdtemp()
    cls.addClassCleanup(shutil.rmtree, cls._tmp_dir, ignore_errors=True)
    checkpoint_dir = os.path.join(cls._tmp_dir, "checkpoint")
    cls.hf_model = _build_tiny_model()
    cls.hf_model.save_pretrained(checkpoint_dir, safe_serialization=True)
    _write_minimal_tokenizer(checkpoint_dir)
    cls.checkpoint_dir = checkpoint_dir

    rng = np.random.default_rng(0)
    cls.embeddings = rng.standard_normal((1, _NUM_TOKENS, _HIDDEN_SIZE)).astype(
        np.float32
    )

    # 1. The float export, and the K/V range of its global layers.
    cls.float_path = _export(
        checkpoint_dir, os.path.join(cls._tmp_dir, "float")
    )
    cls.float_logits, cls.float_caches = _run_model(
        cls.float_path, cls.embeddings
    )
    cls.max_abs = {}
    for layer in _GLOBAL_LAYERS:
      cls.max_abs[layer] = tuple(
          float(np.abs(_written_rows(cls.float_caches, kind, layer)[0]).max())
          for kind in ("k", "v")
      )

    # 2. The INT8 export. `max` and `p99_99` give different scales, so the
    # exported scales also show which statistic was used.
    cls.scales_json = os.path.join(cls._tmp_dir, "kv_scales.json")
    with open(cls.scales_json, "w") as f:
      json.dump(
          {
              "activation_stats": {
                  str(layer): {
                      "k_post": {"max_abs": k_max, "p99_99": 0.5 * k_max},
                      "v": {"max_abs": v_max, "p99_99": 0.5 * v_max},
                  }
                  for layer, (k_max, v_max) in cls.max_abs.items()
              }
          },
          f,
      )
    cls.max_scales = {
        layer: (k_max / 127.0, v_max / 127.0)
        for layer, (k_max, v_max) in cls.max_abs.items()
    }
    cls.p99_99_scales = {
        layer: (0.5 * k_max / 127.0, 0.5 * v_max / 127.0)
        for layer, (k_max, v_max) in cls.max_abs.items()
    }
    cls.int8_path = _export(
        checkpoint_dir,
        os.path.join(cls._tmp_dir, "int8"),
        kv_scales_json=cls.scales_json,
        kv_percentile="max",
    )

  def _assert_int8_kv_graph(
      self, model_path: str, scales: dict[int, tuple[float, float]]
  ):
    """Checks the signature tensors and the per-layer composite wiring."""
    model = _load_flatbuffer(model_path)
    for key, tokens in _SIGNATURE_TOKENS.items():
      subgraph, inputs, outputs = _signature(model, key)
      tensors = subgraph.tensors
      updates = _composites(model, subgraph, "odml.cache_update")
      sdpas = _composites(model, subgraph, "odml.sdpa_transposed")
      logging.info(
          "%s %s: %d ops, %d odml.cache_update, %d odml.sdpa_transposed",
          os.path.basename(os.path.dirname(model_path)),
          key,
          len(subgraph.operators),
          len(updates),
          len(sdpas),
      )

      for layer in _GLOBAL_LAYERS:
        k_scale, v_scale = scales[layer]
        self.assertNotAlmostEqual(k_scale, v_scale)
        k_shape = [
            1,
            _GLOBAL_KV_HEADS,
            _EXPORTED_CACHE_LENGTH,
            _GLOBAL_HEAD_DIM,
        ]
        v_shape = [
            1,
            _GLOBAL_KV_HEADS,
            _GLOBAL_HEAD_DIM,
            _EXPORTED_CACHE_LENGTH,
        ]
        expected = {
            f"kv_cache_k_{layer}": (k_shape, k_scale),
            f"kv_cache_v_{layer}": (v_shape, v_scale),
        }
        for name, (shape, scale) in expected.items():
          for io_name, io in (("input", inputs), ("output", outputs)):
            with self.subTest(signature=key, tensor=name, io=io_name):
              tensor = tensors[io[name]]
              self.assertEqual(tensor.type, schema_fb.TensorType.INT8)
              self.assertEqual(_shape(tensor), shape)
              self.assertEqual(_zero_points(tensor), [0])
              self.assertLen(_scales(tensor), 1)
              self.assertEqual(
                  np.float32(_scales(tensor)[0]), np.float32(scale)
              )

        k_in, v_in = (
            inputs[f"kv_cache_k_{layer}"],
            inputs[f"kv_cache_v_{layer}"],
        )
        k_out = outputs[f"kv_cache_k_{layer}"]
        v_out = outputs[f"kv_cache_v_{layer}"]
        with self.subTest(signature=key, layer=layer, op="odml.cache_update"):
          layer_updates = [
              op for op in updates if k_in in op.inputs or v_in in op.inputs
          ]
          self.assertLen(layer_updates, 1)
          update = layer_updates[0]
          self.assertEqual([int(i) for i in update.inputs[3:5]], [k_in, v_in])
          self.assertEqual([int(i) for i in update.outputs], [k_out, v_out])
          for new_values in update.inputs[:2]:
            tensor = tensors[new_values]
            self.assertEqual(tensor.type, schema_fb.TensorType.FLOAT32)
            self.assertEmpty(_scales(tensor))
            self.assertEqual(
                _shape(tensor),
                [1, _GLOBAL_KV_HEADS, tokens, _GLOBAL_HEAD_DIM],
            )
          attrs = _composite_attributes(update)
          self.assertAlmostEqual(
              attrs["scale_k"], k_scale, delta=1e-6 * k_scale
          )
          self.assertAlmostEqual(
              attrs["scale_v"], v_scale, delta=1e-6 * v_scale
          )

        with self.subTest(
            signature=key, layer=layer, op="odml.sdpa_transposed"
        ):
          layer_sdpas = [
              op for op in sdpas if k_out in op.inputs or v_out in op.inputs
          ]
          self.assertLen(layer_sdpas, 1)
          sdpa = layer_sdpas[0]
          # The attention reads the very tensors the update produced.
          self.assertEqual([int(i) for i in sdpa.inputs[1:3]], [k_out, v_out])
          query = tensors[sdpa.inputs[0]]
          self.assertEqual(query.type, schema_fb.TensorType.FLOAT32)
          self.assertEmpty(_scales(query))
          self.assertEqual(
              _shape(query), [1, _NUM_HEADS, tokens, _GLOBAL_HEAD_DIM]
          )
          mask = tensors[sdpa.inputs[3]]
          self.assertEqual(mask.type, schema_fb.TensorType.BOOL)
          self.assertEqual(_shape(mask), [1, 1, tokens, _EXPORTED_CACHE_LENGTH])
          attrs = _composite_attributes(sdpa)
          self.assertEqual(attrs["k_ts_idx"], 2)
          self.assertEqual(attrs["v_ts_idx"], 3)
          self.assertAlmostEqual(
              attrs["scale_k"], k_scale, delta=1e-6 * k_scale
          )
          self.assertAlmostEqual(
              attrs["scale_v"], v_scale, delta=1e-6 * v_scale
          )
          self.assertEqual(attrs.get("scale", 1.0), 1.0)
          self.assertNotIn("softcap", attrs)

      for layer in _LOCAL_LAYERS:
        expected = {
            f"kv_cache_k_{layer}": [
                1,
                _LOCAL_KV_HEADS,
                _RING_BUFFER_SIZE,
                _LOCAL_HEAD_DIM,
            ],
            f"kv_cache_v_{layer}": [
                1,
                _LOCAL_KV_HEADS,
                _LOCAL_HEAD_DIM,
                _RING_BUFFER_SIZE,
            ],
        }
        for name, shape in expected.items():
          for io_name, io in (("input", inputs), ("output", outputs)):
            with self.subTest(signature=key, tensor=name, io=io_name):
              tensor = tensors[io[name]]
              self.assertEqual(tensor.type, schema_fb.TensorType.FLOAT32)
              self.assertEmpty(_scales(tensor))
              self.assertEqual(_shape(tensor), shape)

  def test_signature_tensors_and_composite_wiring(self):
    self._assert_int8_kv_graph(self.int8_path, self.max_scales)

  def test_no_quantize_or_dequantize_in_the_main_subgraphs(self):
    model = _load_flatbuffer(self.int8_path)
    for key in _SIGNATURE_TOKENS:
      subgraph, _, _ = _signature(model, key)
      codes = [code for code, _ in _op_sequence(model, subgraph)]
      with self.subTest(signature=key):
        self.assertEqual(codes.count(schema_fb.BuiltinOperator.QUANTIZE), 0)
        self.assertEqual(codes.count(schema_fb.BuiltinOperator.DEQUANTIZE), 0)

  def test_only_the_global_kv_tensors_differ_from_the_float_export(self):
    float_model = _load_flatbuffer(self.float_path)
    int8_model = _load_flatbuffer(self.int8_path)
    for key in _SIGNATURE_TOKENS:
      float_sg, float_in, float_out = _signature(float_model, key)
      int8_sg, int8_in, int8_out = _signature(int8_model, key)
      with self.subTest(signature=key):
        self.assertEqual(
            _op_sequence(int8_model, int8_sg),
            _op_sequence(float_model, float_sg),
        )
        self.assertEqual(int8_in, float_in)
        self.assertEqual(int8_out, float_out)
        global_kv = set()
        for layer in _GLOBAL_LAYERS:
          for kind in ("k", "v"):
            name = f"kv_cache_{kind}_{layer}"
            global_kv.update((int8_in[name], int8_out[name]))
        self.assertLen(int8_sg.tensors, len(float_sg.tensors))
        differing = [
            i
            for i, (a, b) in enumerate(zip(int8_sg.tensors, float_sg.tensors))
            if (a.type, _shape(a), _scales(a))
            != (b.type, _shape(b), _scales(b))
        ]
        self.assertCountEqual(differing, global_kv)

  def test_float_export_matches_the_source_model(self):
    # Shows that the interpreter is driven the way the model expects (masks,
    # positions, cache hand-over), so the comparisons below are meaningful.
    with torch.no_grad():
      reference = (
          self.hf_model(inputs_embeds=torch.from_numpy(self.embeddings))
          .logits[0, _PREFILL_LENGTH:]
          .numpy()
      )
    logging.info(
        "float export vs source model: max |diff| %.3e, max |logit| %.3e",
        np.abs(self.float_logits - reference).max(),
        np.abs(reference).max(),
    )
    np.testing.assert_allclose(
        self.float_logits,
        reference,
        atol=1e-3 * np.abs(reference).max(),
        rtol=0,
    )

  def test_int8_logits_are_close_to_the_float_logits(self):
    int8_logits, _ = _run_model(self.int8_path, self.embeddings)
    tolerance = 0.05 * np.abs(self.float_logits).max()
    int8_error = np.abs(int8_logits - self.float_logits).max()
    self.assertLessEqual(int8_error, tolerance)
    # The tolerance is tight enough to notice a broken global KV cache: losing
    # the prefill's global K/V moves the float logits by more than that.
    ablated_logits, _ = _run_model(
        self.float_path, self.embeddings, zero_global_caches_before_decode=True
    )
    ablated_error = np.abs(ablated_logits - self.float_logits).max()
    logging.info(
        "INT8 vs float logits: max |diff| %.3e, tolerance %.3e, max |logit|"
        " %.3e; without the prefill's global K/V: max |diff| %.3e",
        int8_error,
        tolerance,
        np.abs(self.float_logits).max(),
        ablated_error,
    )
    self.assertGreater(ablated_error, 2 * tolerance)

  def test_int8_caches_hold_the_quantized_float_values(self):
    _, int8_caches = _run_model(self.int8_path, self.embeddings)
    for layer in _GLOBAL_LAYERS:
      for kind, scale in zip(("k", "v"), self.max_scales[layer]):
        with self.subTest(layer=layer, kind=kind):
          float_written, _ = _written_rows(self.float_caches, kind, layer)
          int8_written, int8_rest = _written_rows(int8_caches, kind, layer)
          self.assertEqual(int8_written.dtype, np.int8)
          self.assertGreater(np.abs(int8_written).max(), 100)
          code_error = np.abs(
              int8_written.astype(np.float32) - _quantize(float_written, scale)
          )
          logging.info(
              "layer %d %s: scale %.6f, max |code| %d, max code error %d,"
              " %.2f%% of %d entries within 1 code",
              layer,
              kind,
              scale,
              np.abs(int8_written).max(),
              code_error.max(),
              100 * np.mean(code_error <= 1),
              code_error.size,
          )
          if layer == _GLOBAL_LAYERS[0]:
            # Only float layers precede it, so its K/V are the float model's.
            self.assertLessEqual(code_error.max(), 1)
          else:
            self.assertGreaterEqual(np.mean(code_error <= 1), 0.99)
          # Slots that were never written are zero.
          self.assertEqual(np.abs(int8_rest).max(), 0)

  def test_export_checker_on_the_tflite_exports(self):
    report = check_kv_int8_export.inspect_kv_int8_export(
        self.int8_path,
        kv_scales_json=self.scales_json,
        kv_percentile="max",
        expected_cache_length=_EXPORTED_CACHE_LENGTH,
        reference_model_path=self.float_path,
    )
    logging.info("%s", report.format_report())
    self.assertEqual(report.problems, [])
    self.assertCountEqual(report.signatures, _SIGNATURE_TOKENS)
    self.assertEqual(report.checked_layers, list(_GLOBAL_LAYERS))
    for signature in report.signatures.values():
      self.assertTrue(signature.reference_op_sequence_identical)
      self.assertEqual(signature.cache_update_op_count, _NUM_LAYERS)
      self.assertEqual(signature.quantize_op_count, 0)
      self.assertEqual(signature.dequantize_op_count, 0)
    # Prefill uses the composite for the global layers only.
    self.assertEqual(
        report.signatures["decode"].sdpa_transposed_op_count, _NUM_LAYERS
    )
    self.assertEqual(
        report.signatures[_PREFILL_SIGNATURE].sdpa_transposed_op_count,
        len(_GLOBAL_LAYERS),
    )

    # The checker is not a rubber stamp: it rejects the float export, and the
    # INT8 export when it is asked for the scales of another statistic.
    float_report = check_kv_int8_export.inspect_kv_int8_export(
        self.float_path, kv_scales_json=self.scales_json, kv_percentile="max"
    )
    self.assertNotEmpty(float_report.problems)
    other_scales_report = check_kv_int8_export.inspect_kv_int8_export(
        self.int8_path, kv_scales_json=self.scales_json
    )
    self.assertNotEmpty(other_scales_report.problems)

  def test_weight_quantized_bundle_keeps_the_int8_kv_caches(self):
    # The production packaging: 4-bit weights in their own section of a
    # `.litertlm` bundle whose metadata caps the context below the exported
    # cache length. Without `--kv_percentile` the scales come from `p99_99`.
    output_dir = os.path.join(self._tmp_dir, "int8_bundle")
    quantized_path = _export(
        self.checkpoint_dir,
        output_dir,
        kv_scales_json=self.scales_json,
        quantization_recipe="dynamic_wi4b32_afp32",
        externalize_weights=True,
        bundle_litert_lm=True,
        llm_metadata_max_num_tokens_override=_CACHE_LENGTH,
    )
    # The weight quantizer ran, and left the INT8 KV tensors as they were.
    quantized = _load_flatbuffer(quantized_path)
    subgraph, _, _ = _signature(quantized, "decode")
    self.assertIn(
        schema_fb.TensorType.INT4, {tensor.type for tensor in subgraph.tensors}
    )
    self._assert_int8_kv_graph(quantized_path, self.p99_99_scales)

    bundles = [f for f in os.listdir(output_dir) if f.endswith(".litertlm")]
    self.assertLen(bundles, 1)
    report = check_kv_int8_export.inspect_kv_int8_export(
        os.path.join(output_dir, bundles[0]),
        kv_scales_json=self.scales_json,
        expected_cache_length=_EXPORTED_CACHE_LENGTH,
        expected_max_num_tokens=_CACHE_LENGTH,
    )
    logging.info("%s", report.format_report())
    self.assertEqual(report.problems, [])
    self.assertTrue(report.is_litertlm)
    self.assertEqual(report.llm_metadata_max_num_tokens, _CACHE_LENGTH)
    self.assertCountEqual(report.signatures, _SIGNATURE_TOKENS)


def _buffer_float32(
    model_path: str, model: Any, tensor: Any
) -> np.ndarray | None:
  buf = model.buffers[int(tensor.buffer)]
  if buf.data is not None and len(buf.data) > 0:  # pylint: disable=g-explicit-length-test
    return np.frombuffer(bytes(buf.data), dtype=np.float32)
  offset = int(getattr(buf, "offset", 0) or 0)
  size = int(getattr(buf, "size", 0) or 0)
  if offset > 0 and size > 0:
    with open(model_path, "rb") as f:
      f.seek(offset)
      raw = f.read(size)
    if len(raw) == size:
      return np.frombuffer(raw, dtype=np.float32)
  return None


_EQ_NUM_LAYERS = 6
_EQ_GLOBAL_LAYERS = (2, 5)


def _build_heavy_channel_model() -> modeling_gemma4.Gemma4ForCausalLM:
  """Tiny 6-layer Gemma 4 model with planted heavy K/V channels on global layers."""
  torch.manual_seed(0)
  cfg = _tiny_text_config(
      num_hidden_layers=_EQ_NUM_LAYERS,
      layer_types=[
          "full_attention" if i in _EQ_GLOBAL_LAYERS else "sliding_attention"
          for i in range(_EQ_NUM_LAYERS)
      ],
  )
  model = modeling_gemma4.Gemma4ForCausalLM(cfg).eval()
  with torch.no_grad():
    for param in model.parameters():
      if param.dim() >= 2:
        param.normal_(std=param.shape[-1] ** -0.5)
      else:
        param.uniform_(0.5, 1.5)
    for layer_idx in _EQ_GLOBAL_LAYERS:
      attn = model.model.layers[layer_idx].self_attn
      # Boost one unrotated K/V channel (index 6; global D=16, rope_angles=2 ->
      # rotated pairs are (0,8) and (1,9)) and one rotated pair (0,8) via
      # k_proj and k_norm so per-tensor INT8 suffers heavy resolution loss while
      # per-channel equalization preserves the bulk channels.
      attn.k_proj.weight[6, :] *= 20.0
      attn.k_norm.weight[6] = 12.0
      attn.k_norm.weight[0] = 8.0
      attn.k_norm.weight[8] = 8.0
  return model


class EqualizedInt8KvExportTest(parameterized.TestCase):
  """Per-channel equalized INT8 global KV export on a heavy-channel model."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls._tmp_dir = tempfile.mkdtemp()
    cls.addClassCleanup(shutil.rmtree, cls._tmp_dir, ignore_errors=True)
    checkpoint_dir = os.path.join(cls._tmp_dir, "checkpoint")
    cls.hf_model = _build_heavy_channel_model()
    cls.hf_model.save_pretrained(checkpoint_dir, safe_serialization=True)
    _write_minimal_tokenizer(checkpoint_dir)
    cls.checkpoint_dir = checkpoint_dir

    rng = np.random.default_rng(7)
    cls.embeddings = rng.standard_normal((1, _NUM_TOKENS, _HIDDEN_SIZE)).astype(
        np.float32
    )

    # 1. Float export baseline.
    cls.float_path = _export(
        checkpoint_dir, os.path.join(cls._tmp_dir, "float")
    )
    cls.float_logits, cls.float_caches = _run_model(
        cls.float_path, cls.embeddings
    )

    # 2. Per-tensor max INT8 export on the same heavy-channel model.
    cls.pertensor_json = os.path.join(cls._tmp_dir, "pertensor_scales.json")
    pertensor_stats = {}
    for layer in _EQ_GLOBAL_LAYERS:
      k_w, _ = _written_rows(cls.float_caches, "k", layer)
      v_w, _ = _written_rows(cls.float_caches, "v", layer)
      pertensor_stats[str(layer)] = {
          "k_post": {"max_abs": float(np.abs(k_w).max())},
          "v": {"max_abs": float(np.abs(v_w).max())},
      }
    with open(cls.pertensor_json, "w") as f:
      json.dump({"activation_stats": pertensor_stats}, f)
    cls.pertensor_path = _export(
        checkpoint_dir,
        os.path.join(cls._tmp_dir, "pertensor_int8"),
        kv_scales_json=cls.pertensor_json,
        kv_percentile="max",
    )

    # 3. Per-channel equalized INT8 export from the model's own per-channel
    # maxima (sharing pair norms on rotated pairs (d, d + D // 2)).
    half = _GLOBAL_HEAD_DIM // 2
    rope_angles = int(0.25 * _GLOBAL_HEAD_DIM // 2)  # 2
    cls.channel_scales: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    eq_cs_json: dict[str, dict[str, list[float]]] = {}
    for layer in _EQ_GLOBAL_LAYERS:
      k_w, _ = _written_rows(cls.float_caches, "k", layer)  # [H, T, D]
      v_w, _ = _written_rows(cls.float_caches, "v", layer)
      m_k = np.abs(k_w).max(axis=(0, 1)).astype(np.float32)
      pair = np.hypot(k_w[..., :rope_angles], k_w[..., half : half + rope_angles]).max(
          axis=(0, 1)
      ).astype(np.float32)
      m_k[:rope_angles] = pair
      m_k[half : half + rope_angles] = pair
      m_k = np.maximum(m_k, 1e-3 * float(np.median(m_k)))
      m_v = np.abs(v_w).max(axis=(0, 1)).astype(np.float32)
      m_v = np.maximum(m_v, 1e-3 * float(np.median(m_v)))
      cls.channel_scales[layer] = (m_k, m_v)
      k_list = [float(x) for x in m_k]
      for d in range(rope_angles):
        k_list[d + half] = k_list[d]
      eq_cs_json[str(layer)] = {
          "k": k_list,
          "v": [float(x) for x in m_v],
      }

    inv_127 = 1.0 / 127.0
    cls.eq_scales_json = os.path.join(cls._tmp_dir, "eq_scales.json")
    with open(cls.eq_scales_json, "w") as f:
      json.dump(
          {
              "scales": {str(l): [inv_127, inv_127] for l in _EQ_GLOBAL_LAYERS},
              "channel_scales": eq_cs_json,
              "equalization": {
                  "headroom": 1.0,
                  "rotated_channels": rope_angles,
                  "pair_offset": half,
              },
              "raw_activation_stats": pertensor_stats,
          },
          f,
      )
    cls.eq_path = _export(
        checkpoint_dir,
        os.path.join(cls._tmp_dir, "eq_int8"),
        kv_scales_json=cls.eq_scales_json,
    )

  def _assert_equalized_structure(self, model_path: str):
    float_model = _load_flatbuffer(self.float_path)
    eq_model = _load_flatbuffer(model_path)
    inv_127 = np.float32(1.0 / 127.0)
    for key in _SIGNATURE_TOKENS:
      f_sg, _, _ = _signature(float_model, key)
      e_sg, e_in, e_out = _signature(eq_model, key)
      f_qnrs = _composites(float_model, f_sg, "odml.qkv_norm_rope")
      e_qnrs = _composites(eq_model, e_sg, "odml.qkv_norm_rope")
      e_updates = _composites(eq_model, e_sg, "odml.cache_update")
      e_sdpas = _composites(eq_model, e_sg, "odml.sdpa_transposed")
      self.assertLen(e_qnrs, len(f_qnrs))

      producer_of: dict[int, Any] = {}
      consumers_of: dict[int, list[Any]] = {}
      for op in e_sg.operators:
        for o in op.outputs:
          producer_of[int(o)] = op
        for i in op.inputs:
          consumers_of.setdefault(int(i), []).append(op)

      # Zero QUANTIZE / DEQUANTIZE ops in main subgraphs.
      codes = [code for code, _ in _op_sequence(eq_model, e_sg)]
      self.assertEqual(codes.count(schema_fb.BuiltinOperator.QUANTIZE), 0)
      self.assertEqual(codes.count(schema_fb.BuiltinOperator.DEQUANTIZE), 0)
      # Exactly 2 extra MUL ops per global layer compared to the float export.
      self.assertEqual(
          len(e_sg.operators), len(f_sg.operators) + 2 * len(_EQ_GLOBAL_LAYERS)
      )

      for layer in _EQ_GLOBAL_LAYERS:
        m_k, m_v = self.channel_scales[layer]
        k_in = e_in[f"kv_cache_k_{layer}"]
        v_in = e_in[f"kv_cache_v_{layer}"]
        k_out = e_out[f"kv_cache_k_{layer}"]
        v_out = e_out[f"kv_cache_v_{layer}"]

        for t_idx in (k_in, v_in, k_out, v_out):
          t = e_sg.tensors[t_idx]
          self.assertEqual(t.type, schema_fb.TensorType.INT8)
          self.assertEqual(_zero_points(t), [0])
          self.assertEqual(np.float32(_scales(t)[0]), inv_127)

        # V-write MUL between odml.qkv_norm_rope output 2 and cache_update in 1.
        upd = [op for op in e_updates if list(op.inputs[3:5]) == [k_in, v_in]][0]
        v_mul = producer_of[int(upd.inputs[1])]
        self.assertEqual(
            _builtin_code(eq_model, v_mul), schema_fb.BuiltinOperator.MUL
        )
        qnr_op = None
        c_inv_idx = None
        for slot, in_idx in enumerate(v_mul.inputs):
          p = producer_of.get(int(in_idx))
          if p is not None and _composite_name(eq_model, p) == "odml.qkv_norm_rope":
            self.assertEqual(int(p.outputs[2]), int(in_idx))
            qnr_op = p
            c_inv_idx = int(v_mul.inputs[1 - slot])
            break
        self.assertIsNotNone(qnr_op)
        self.assertIsNotNone(c_inv_idx)
        c_inv_t = e_sg.tensors[c_inv_idx]
        self.assertEqual(c_inv_t.type, schema_fb.TensorType.FLOAT32)
        self.assertEmpty(_scales(c_inv_t))
        c_inv_vals = _buffer_float32(model_path, eq_model, c_inv_t)
        self.assertIsNotNone(c_inv_vals)
        np.testing.assert_allclose(c_inv_vals, 1.0 / m_v, rtol=1e-5, atol=1e-6)

        # Q/K norm gains on odml.qkv_norm_rope inputs 2 & 3 remain FLOAT32
        # constants equal to float export gains * m_k and / m_k.
        f_qnr = f_qnrs[layer]
        self.assertIs(qnr_op, e_qnrs[layer])
        f_q_gain = _buffer_float32(
            self.float_path, float_model, f_sg.tensors[int(f_qnr.inputs[2])]
        )
        f_k_gain = _buffer_float32(
            self.float_path, float_model, f_sg.tensors[int(f_qnr.inputs[3])]
        )
        self.assertIsNotNone(f_q_gain)
        self.assertIsNotNone(f_k_gain)
        e_q_t = e_sg.tensors[int(qnr_op.inputs[2])]
        e_k_t = e_sg.tensors[int(qnr_op.inputs[3])]
        for t in (e_q_t, e_k_t):
          self.assertEqual(t.type, schema_fb.TensorType.FLOAT32)
          self.assertEmpty(_scales(t))
          self.assertGreater(int(t.buffer), 0)
        e_q_gain = _buffer_float32(model_path, eq_model, e_q_t)
        e_k_gain = _buffer_float32(model_path, eq_model, e_k_t)
        self.assertIsNotNone(e_q_gain)
        self.assertIsNotNone(e_k_gain)
        np.testing.assert_allclose(e_q_gain, f_q_gain * m_k, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(e_k_gain, f_k_gain / m_k, rtol=1e-5, atol=1e-6)

        # V-output MUL directly on odml.sdpa_transposed output.
        sdpa = [op for op in e_sdpas if list(op.inputs[1:3]) == [k_out, v_out]][0]
        sdpa_out_idx = int(sdpa.outputs[0])
        out_consumers = consumers_of.get(sdpa_out_idx, [])
        self.assertLen(out_consumers, 1)
        out_mul = out_consumers[0]
        self.assertEqual(
            _builtin_code(eq_model, out_mul), schema_fb.BuiltinOperator.MUL
        )
        c_out_idx = (
            int(out_mul.inputs[1])
            if int(out_mul.inputs[0]) == sdpa_out_idx
            else int(out_mul.inputs[0])
        )
        c_out_t = e_sg.tensors[c_out_idx]
        self.assertEqual(c_out_t.type, schema_fb.TensorType.FLOAT32)
        self.assertEmpty(_scales(c_out_t))
        c_out_vals = _buffer_float32(model_path, eq_model, c_out_t)
        self.assertIsNotNone(c_out_vals)
        np.testing.assert_allclose(c_out_vals, m_v, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(
            c_inv_vals * c_out_vals, np.ones(_GLOBAL_HEAD_DIM), atol=1e-5
        )

  def test_equalized_structure_and_checker_on_tflite(self):
    self._assert_equalized_structure(self.eq_path)
    report = check_kv_int8_export.inspect_kv_int8_export(
        self.eq_path,
        kv_scales_json=self.eq_scales_json,
        expected_cache_length=_EXPORTED_CACHE_LENGTH,
        reference_model_path=self.float_path,
    )
    logging.info("%s", report.format_report())
    self.assertEqual(report.problems, [])
    self.assertTrue(report.equalized)
    for sig in report.signatures.values():
      self.assertTrue(sig.reference_op_sequence_identical)
      self.assertEqual(sig.equalization_mul_op_count, 2 * len(_EQ_GLOBAL_LAYERS))

  def test_equalized_written_codes_and_better_logits_than_pertensor(self):
    eq_logits, eq_caches = _run_model(self.eq_path, self.embeddings)
    pt_logits, _ = _run_model(self.pertensor_path, self.embeddings)

    # First global layer has only float layers preceding it, so its written
    # INT8 codes match clip(round(x / m / (1/127))) to within 1 code.
    inv_127 = 1.0 / 127.0
    for layer in _EQ_GLOBAL_LAYERS:
      m_k, m_v = self.channel_scales[layer]
      for kind, m_vec in (("k", m_k), ("v", m_v)):
        float_w, _ = _written_rows(self.float_caches, kind, layer)
        eq_w, eq_rest = _written_rows(eq_caches, kind, layer)
        self.assertEqual(eq_w.dtype, np.int8)
        expected_codes = _quantize(float_w / m_vec[None, None, :], inv_127)
        code_err = np.abs(eq_w.astype(np.float32) - expected_codes)
        if layer == _EQ_GLOBAL_LAYERS[0]:
          self.assertLessEqual(code_err.max(), 1)
        else:
          self.assertGreaterEqual(np.mean(code_err <= 1), 0.95)
        self.assertEqual(np.abs(eq_rest).max(), 0)

    eq_err = float(np.abs(eq_logits - self.float_logits).max())
    pt_err = float(np.abs(pt_logits - self.float_logits).max())
    logging.info(
        "Heavy-channel model logits max |diff| vs float: equalized=%.3e,"
        " per-tensor=%.3e",
        eq_err,
        pt_err,
    )
    self.assertLess(eq_err, pt_err)

  def test_equalized_weight_quantized_bundle(self):
    out_dir = os.path.join(self._tmp_dir, "eq_bundle")
    quantized_path = _export(
        self.checkpoint_dir,
        out_dir,
        kv_scales_json=self.eq_scales_json,
        quantization_recipe="dynamic_wi4b32_afp32",
        externalize_weights=True,
        bundle_litert_lm=True,
        llm_metadata_max_num_tokens_override=_CACHE_LENGTH,
    )
    quantized = _load_flatbuffer(quantized_path)
    subgraph, _, _ = _signature(quantized, "decode")
    self.assertIn(
        schema_fb.TensorType.INT4, {tensor.type for tensor in subgraph.tensors}
    )
    # Constants remain FLOAT32 unquantized even after dynamic_wi4b32_afp32!
    self._assert_equalized_structure(quantized_path)

    bundles = [f for f in os.listdir(out_dir) if f.endswith(".litertlm")]
    self.assertLen(bundles, 1)
    report = check_kv_int8_export.inspect_kv_int8_export(
        os.path.join(out_dir, bundles[0]),
        kv_scales_json=self.eq_scales_json,
        expected_cache_length=_EXPORTED_CACHE_LENGTH,
        expected_max_num_tokens=_CACHE_LENGTH,
        reference_model_path=self.float_path,
    )
    logging.info("%s", report.format_report())
    self.assertEqual(report.problems, [])
    self.assertTrue(report.is_litertlm)
    self.assertTrue(report.equalized)

  def test_unfused_plain_and_equalized_exports_without_fusion(self):
    # Static INT8 KV (both plain and equalized) must replace Gemma 4 attention
    # and succeed even when fuse_qkv, rope, and qkv_norm_rope composites are
    # all disabled.
    plain_path = _export(
        self.checkpoint_dir,
        os.path.join(self._tmp_dir, "unfused_plain"),
        fuse_qkv=False,
        use_rope_composite=False,
        use_qkv_norm_rope_composite=False,
        kv_scales_json=self.pertensor_json,
        kv_percentile="max",
    )
    plain_report = check_kv_int8_export.inspect_kv_int8_export(
        plain_path,
        kv_scales_json=self.pertensor_json,
        kv_percentile="max",
        expected_cache_length=_EXPORTED_CACHE_LENGTH,
    )
    self.assertEqual(plain_report.problems, [], plain_report.format_report())

    eq_path = _export(
        self.checkpoint_dir,
        os.path.join(self._tmp_dir, "unfused_eq"),
        fuse_qkv=False,
        use_rope_composite=False,
        use_qkv_norm_rope_composite=False,
        kv_scales_json=self.eq_scales_json,
    )
    eq_report = check_kv_int8_export.inspect_kv_int8_export(
        eq_path,
        kv_scales_json=self.eq_scales_json,
        expected_cache_length=_EXPORTED_CACHE_LENGTH,
    )
    self.assertEqual(eq_report.problems, [], eq_report.format_report())
    self.assertTrue(eq_report.equalized)


class Int8KvGuardTest(parameterized.TestCase):
  """Invalid KV scale requests fail instead of exporting float KV caches."""

  def _scales_json(self, layers=_GLOBAL_LAYERS) -> str:
    return self.create_tempfile(
        content=json.dumps({"scales": {str(i): [0.05, 0.02] for i in layers}})
    ).full_path

  def _export_config(self, scales_json=None, extra_kwargs=None, **overrides):
    kwargs = dict(
        model="dummy",
        use_v2=True,
        apply_gpu_composites=True,
        use_sdpa_composite=True,
        sliding_window_ring_buffer_size=_RING_BUFFER_SIZE,
        extra_kwargs={
            **({"kv_scales_json": scales_json} if scales_json else {}),
            **(extra_kwargs or {}),
        },
    )
    kwargs.update(overrides)
    return exportable_module_config.ExportableModuleConfig(**kwargs)

  def _update(self, export_config, text_config=None):
    return gemma4_extension.Gemma4Extension().update_export_config(
        export_config, text_config or _tiny_text_config()
    )

  def test_scales_are_resolved_for_the_global_layers(self):
    updated = self._update(self._export_config(self._scales_json()))
    self.assertEqual(
        updated.kv_cache_scales, {5: (0.05, 0.02), 11: (0.05, 0.02)}
    )

  def test_a_subset_of_the_global_layers_is_allowed(self):
    updated = self._update(self._export_config(self._scales_json([11])))
    self.assertEqual(updated.kv_cache_scales, {11: (0.05, 0.02)})

  def test_no_scales_without_the_flag(self):
    export_config = self._export_config()
    self.assertIsNone(self._update(export_config).kv_cache_scales)

  def test_multimodal_config_uses_its_text_config(self):
    config = configuration_gemma4.Gemma4Config(
        text_config=_tiny_text_config().to_dict()
    )
    updated = self._update(self._export_config(self._scales_json()), config)
    self.assertEqual(sorted(updated.kv_cache_scales), [5, 11])

  @parameterized.named_parameters(
      ("sliding_layer", [4, 5], r"layers \[4\], which are not"),
      ("several_sliding_layers", [0, 5, 6], r"layers \[0, 6\], which are not"),
      ("layer_out_of_range", [5, 12], r"layers \[12\], but the model has"),
  )
  def test_scales_for_other_layers_are_rejected(self, layers, regex):
    export_config = self._export_config(self._scales_json(layers))
    with self.assertRaisesRegex(ValueError, regex):
      self._update(export_config)

  @parameterized.named_parameters(
      ("converter_v1", {"use_v2": False}, "use_v2=True"),
      (
          "no_gpu_composites",
          {"apply_gpu_composites": False, "use_sdpa_composite": False},
          "apply_gpu_composites=True",
      ),
      (
          "no_sdpa_composite",
          {"use_sdpa_composite": False},
          "use_sdpa_composite=True",
      ),
      ("k_layout", {"k_ts_idx": 3}, "k_ts_idx=2"),
      ("v_layout", {"v_ts_idx": 2}, "v_ts_idx=3"),
      ("split_cache", {"split_cache": True}, "split_cache=False"),
      (
          "dynamic_shape",
          {"enable_dynamic_shape": True},
          "enable_dynamic_shape=False",
      ),
  )
  def test_incompatible_export_options_are_rejected(self, overrides, regex):
    export_config = self._export_config(self._scales_json(), **overrides)
    with self.assertRaisesRegex(ValueError, regex):
      self._update(export_config)

  def test_kv_shared_layers_are_rejected(self):
    text_config = _tiny_text_config(num_kv_shared_layers=6)
    export_config = self._export_config(self._scales_json([5]))
    with self.assertRaisesRegex(ValueError, "KV-shared layers"):
      self._update(export_config, text_config)

  def test_percentile_without_scales_is_rejected(self):
    export_config = self._export_config(extra_kwargs={"kv_percentile": "max"})
    with self.assertRaisesRegex(ValueError, "kv_percentile has no effect"):
      self._update(export_config)

  def test_unknown_percentile_is_rejected(self):
    export_config = self._export_config(
        self._scales_json(), extra_kwargs={"kv_percentile": "p50"}
    )
    with self.assertRaisesRegex(ValueError, "Unsupported percentile"):
      self._update(export_config)

  @parameterized.named_parameters(
      ("no_extension", transformers.PretrainedConfig()),
      ("other_extension", transformers.Gemma3TextConfig()),
  )
  def test_flag_is_rejected_for_models_that_do_not_read_it(self, model_config):
    export_config = self._export_config(self._scales_json())
    with self.assertRaisesRegex(ValueError, "kv_scales_json was given"):
      extension_lib.update_export_config(export_config, model_config)

  def test_flag_is_accepted_through_the_generic_dispatch(self):
    updated = extension_lib.update_export_config(
        self._export_config(self._scales_json()), _tiny_text_config()
    )
    self.assertEqual(sorted(updated.kv_cache_scales), [5, 11])

  def test_unquantized_write_into_a_quantized_cache_is_rejected(self):
    # Without `odml.cache_update` the new K/V would be stored unquantized.
    layer = cache_lib.LiteRTLMCacheLayer(
        torch.zeros((1, 1, 8, 4), dtype=torch.int8),
        torch.zeros((1, 1, 4, 8), dtype=torch.int8),
        layer_type="full_attention",
        kv_scale_k=0.05,
        kv_scale_v=0.02,
    )
    layer.set_cache_runtime_args(
        {"cache_position": torch.zeros((1,), dtype=torch.int32)}
    )
    with self.assertRaisesRegex(ValueError, "must be written by"):
      layer.update(torch.ones((1, 1, 1, 4)), torch.ones((1, 1, 1, 4)))

  def test_integer_cache_without_scales_is_rejected_by_the_attention(self):
    # A model patch that does not hand the cache layer to the attention.
    with self.assertRaisesRegex(ValueError, "without its quantization scales"):
      sdpa_lib.scaled_dot_product_attention_transposed(
          query=torch.ones((1, 2, 1, 4)),
          key=torch.zeros((1, 1, 8, 4), dtype=torch.int8),
          value=torch.zeros((1, 1, 4, 8), dtype=torch.int8),
          head_size=4,
          k_ts_idx=2,
          v_ts_idx=3,
          mask=torch.ones((1, 1, 1, 8), dtype=torch.bool),
          param_tensor=torch.ones((1, 1, 1, 7), dtype=torch.int32),
          is_global=True,
      )

  def _eq_scales_json(
      self,
      *,
      scales_layers=_GLOBAL_LAYERS,
      cs_layers=_GLOBAL_LAYERS,
      k_vec=None,
      v_vec=None,
      extra=None,
  ) -> str:
    inv_127 = 1.0 / 127.0
    default_vec = [1.5] * _GLOBAL_HEAD_DIM
    payload: dict[str, Any] = {
        "scales": {str(i): [inv_127, inv_127] for i in scales_layers},
        "channel_scales": {
            str(i): {
                "k": list(k_vec if k_vec is not None else default_vec),
                "v": list(v_vec if v_vec is not None else default_vec),
            }
            for i in cs_layers
        },
    }
    if extra:
      payload.update(extra)
    return self.create_tempfile(content=json.dumps(payload)).full_path

  def test_scales_for_a_cache_that_an_mtp_drafter_reads_are_rejected(self):
    # A real `assistant_model` exports an MTP drafter. It reads the KV cache of
    # the last global layer (11) as float, and the runtime binds the cache of
    # the target model to it as it is.
    drafter = "/path/to/a/gemma4_assistant/checkpoint"
    for scales_json in (self._scales_json(), self._eq_scales_json()):
      export_config = self._export_config(scales_json, assistant_model=drafter)
      with self.assertRaisesRegex(
          ValueError, r"layers \[11\] as INT8.*MTP drafter"
      ):
        self._update(export_config)
    # The same for scales that are set on the config and not read from JSON.
    with self.assertRaisesRegex(ValueError, r"layers \[11\] as INT8"):
      self._update(
          self._export_config(
              assistant_model=drafter, kv_cache_scales={11: (0.05, 0.02)}
          )
      )

    # The other global layer can be INT8, because no drafter reads its cache.
    updated = self._update(
        self._export_config(self._scales_json([5]), assistant_model=drafter)
    )
    self.assertEqual(sorted(updated.kv_cache_scales), [5])
    # A placeholder asks for the `verify` signature alone and exports no
    # drafter.
    updated = self._update(
        self._export_config(self._scales_json(), assistant_model="dummy")
    )
    self.assertEqual(sorted(updated.kv_cache_scales), [5, 11])

  def test_equalized_channel_scales_resolved(self):
    updated = self._update(self._export_config(self._eq_scales_json()))
    self.assertEqual(sorted(updated.kv_cache_scales), list(_GLOBAL_LAYERS))
    self.assertEqual(
        sorted(updated.kv_cache_channel_scales), list(_GLOBAL_LAYERS)
    )
    for layer in _GLOBAL_LAYERS:
      mk, mv = updated.kv_cache_channel_scales[layer]
      self.assertLen(mk, _GLOBAL_HEAD_DIM)
      self.assertLen(mv, _GLOBAL_HEAD_DIM)

  def test_e7_guards_reject_invalid_channel_scales(self):
    # 1. Layer set differs from `scales`.
    with self.assertRaisesRegex(ValueError, "layer set.*differs"):
      self._update(
          self._export_config(
              self._eq_scales_json(scales_layers=[5, 11], cs_layers=[5])
          )
      )
    # 2. Vector not D long.
    with self.assertRaisesRegex(ValueError, "must have length 16"):
      self._update(
          self._export_config(
              self._eq_scales_json(k_vec=[1.0] * (_GLOBAL_HEAD_DIM - 1))
          )
      )
    with self.assertRaisesRegex(ValueError, "must have length 16"):
      self._update(
          self._export_config(
              self._eq_scales_json(v_vec=[1.0] * (_GLOBAL_HEAD_DIM + 1))
          )
      )
    # 3. Non-positive or non-finite values.
    for bad_val, pattern in (
        (0.0, "strictly positive"),
        (-1.0, "strictly positive"),
        (float("nan"), "finite"),
        (float("inf"), "finite"),
    ):
      bad_k = [1.0] * _GLOBAL_HEAD_DIM
      bad_k[3] = bad_val
      with self.assertRaisesRegex(ValueError, pattern):
        self._update(self._export_config(self._eq_scales_json(k_vec=bad_k)))
    # 4. Unequal rotated pair `(0, 8)` (D=16, partial_rotary_factor=0.25 ->
    # rope_angles=2, pairs (0, 8) and (1, 9)).
    unequal_k = [1.0] * _GLOBAL_HEAD_DIM
    unequal_k[0] = 2.0
    unequal_k[8] = 3.0
    with self.assertRaisesRegex(ValueError, r"unequal rotated pair \(0, 8\)"):
      self._update(self._export_config(self._eq_scales_json(k_vec=unequal_k)))
    # 5. Equalized JSON must not also include top-level `activation_stats`.
    with self.assertRaisesRegex(ValueError, "activation_stats"):
      self._update(
          self._export_config(
              self._eq_scales_json(
                  extra={
                      "activation_stats": {
                          "5": {
                              "k_post": {"p99_99": 1.0},
                              "v": {"p99_99": 1.0},
                          },
                          "11": {
                              "k_post": {"p99_99": 1.0},
                              "v": {"p99_99": 1.0},
                          },
                      }
                  }
              )
          )
      )
    # 6. Equalized JSON with `scales != 1/127` is rejected at export time.
    bad_scale_json = self._eq_scales_json(
        extra={"scales": {str(i): [0.05, 0.05] for i in _GLOBAL_LAYERS}}
    )
    with self.assertRaisesRegex(ValueError, "!= 1/127"):
      self._update(self._export_config(bad_scale_json))
    # 7. Float32 overflow / non-finite float32 reciprocal values rejected.
    for extreme_val, pattern in (
        (1e-40, "reciprocal"),
        (1e39, "overflows float32"),
    ):
      bad_v = [1.0] * _GLOBAL_HEAD_DIM
      bad_v[2] = extreme_val
      with self.assertRaisesRegex(ValueError, pattern):
        self._update(self._export_config(self._eq_scales_json(v_vec=bad_v)))
    # 8. Direct ExportableModuleConfig guard when scales and channel_scales
    # disagree.
    with self.assertRaisesRegex(ValueError, "exact same layer set"):
      exportable_module_config.ExportableModuleConfig(
          model="dummy",
          use_v2=True,
          apply_gpu_composites=True,
          use_sdpa_composite=True,
          kv_cache_scales={5: (1.0 / 127.0, 1.0 / 127.0)},
          kv_cache_channel_scales={
              11: ((1.0,) * 16, (1.0,) * 16),
          },
      )

  def test_direct_scale_maps_validated_and_rejected_on_non_gemma(self):
    inv_127 = 1.0 / 127.0
    valid_vec = (1.5,) * _GLOBAL_HEAD_DIM

    def _direct_cfg(scales, channel_scales=None):
      return exportable_module_config.ExportableModuleConfig(
          model="dummy",
          use_v2=True,
          apply_gpu_composites=True,
          use_sdpa_composite=True,
          kv_cache_scales=scales,
          kv_cache_channel_scales=channel_scales,
      )

    # Valid direct plain & equalized maps succeed on Gemma 4.
    plain_ok = extension_lib.update_export_config(
        _direct_cfg({5: (0.05, 0.02)}), _tiny_text_config()
    )
    self.assertEqual(sorted(plain_ok.kv_cache_scales), [5])
    eq_ok = extension_lib.update_export_config(
        _direct_cfg(
            {5: (inv_127, inv_127)},
            {5: (valid_vec, valid_vec)},
        ),
        _tiny_text_config(),
    )
    self.assertEqual(sorted(eq_ok.kv_cache_channel_scales), [5])

    # Unequal rotated pair in direct channel_scales is rejected.
    bad_rot = list(valid_vec)
    bad_rot[0] = 2.0
    bad_rot[8] = 3.0
    with self.assertRaisesRegex(ValueError, r"unequal rotated pair \(0, 8\)"):
      extension_lib.update_export_config(
          _direct_cfg({5: (inv_127, inv_127)}, {5: (tuple(bad_rot), valid_vec)}),
          _tiny_text_config(),
      )

    # Local sliding-window layer in direct map is rejected.
    with self.assertRaisesRegex(ValueError, "not `full_attention`"):
      extension_lib.update_export_config(
          _direct_cfg({0: (0.05, 0.02)}), _tiny_text_config()
      )

    # Wrong vector length in direct channel_scales is rejected.
    with self.assertRaisesRegex(ValueError, "must have length 16"):
      extension_lib.update_export_config(
          _direct_cfg({5: (inv_127, inv_127)}, {5: ((1.0,) * 15, valid_vec)}),
          _tiny_text_config(),
      )

    # Float32 range and reciprocal guards apply to direct maps too.
    for bad_val in (1e-40, 1e39, float("nan"), 0.0, -1.0):
      with self.assertRaises(ValueError):
        extension_lib.update_export_config(
            _direct_cfg({5: (bad_val, 0.02)}), _tiny_text_config()
        )
      bad_vec = list(valid_vec)
      bad_vec[3] = bad_val
      with self.assertRaises(ValueError):
        extension_lib.update_export_config(
            _direct_cfg(
                {5: (inv_127, inv_127)}, {5: (tuple(bad_vec), valid_vec)}
            ),
            _tiny_text_config(),
        )

    # Direct scale maps on non-Gemma models are rejected.
    for non_gemma in (
        transformers.PretrainedConfig(),
        transformers.Gemma3TextConfig(),
    ):
      with self.assertRaisesRegex(ValueError, "KV cache quantization is not"):
        extension_lib.update_export_config(
            _direct_cfg({5: (0.05, 0.02)}), non_gemma
        )
      with self.assertRaisesRegex(ValueError, "KV cache quantization is not"):
        extension_lib.update_export_config(
            _direct_cfg(
                {5: (inv_127, inv_127)}, {5: (valid_vec, valid_vec)}
            ),
            non_gemma,
        )

  def test_default_rope_type_rotates_all_pairs_and_rejects_unsupported(self):
    inv_127 = 1.0 / 127.0
    valid_vec = (1.5,) * _GLOBAL_HEAD_DIM

    # With rope_type="default" and partial_rotary_factor=0.25, HF and patch.py
    # rotate ALL head_dim // 2 pairs (not just the first 25%).
    cfg_default = _tiny_text_config()
    cfg_default.rope_parameters = {
        "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
        "full_attention": {
            "rope_type": "default",
            "partial_rotary_factor": 0.25,
            "rope_theta": 1000000.0,
        },
    }
    # Pair (5, 13) is outside the first 25% (pairs (0, 8) and (1, 9)) for D=16.
    outer_unequal_k = list(valid_vec)
    outer_unequal_k[5] = 2.0
    outer_unequal_k[13] = 3.0
    with self.assertRaisesRegex(ValueError, r"unequal rotated pair \(5, 13\)"):
      self._update(
          self._export_config(self._eq_scales_json(k_vec=outer_unequal_k)),
          text_config=cfg_default,
      )
    # Also test a full 512-dim global head where pair (100, 356) is outside the
    # first 64 pairs.
    cfg_default_512 = _tiny_text_config(global_head_dim=512)
    cfg_default_512.rope_parameters = {
        "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
        "full_attention": {
            "rope_type": "default",
            "partial_rotary_factor": 0.25,
            "rope_theta": 1000000.0,
        },
    }
    vec_512 = [1.5] * 512
    vec_512[100] = 2.5
    vec_512[356] = 4.0
    with self.assertRaisesRegex(
        ValueError, r"unequal rotated pair \(100, 356\)"
    ):
      extension_lib.update_export_config(
          exportable_module_config.ExportableModuleConfig(
              model="dummy",
              use_v2=True,
              apply_gpu_composites=True,
              use_sdpa_composite=True,
              kv_cache_scales={5: (inv_127, inv_127)},
              kv_cache_channel_scales={
                  5: (tuple(vec_512), tuple([1.5] * 512))
              },
          ),
          cfg_default_512,
      )

    # Tied outer pair (100, 356) passes under rope_type="default".
    vec_512[356] = 2.5
    ok_cfg = extension_lib.update_export_config(
        exportable_module_config.ExportableModuleConfig(
            model="dummy",
            use_v2=True,
            apply_gpu_composites=True,
            use_sdpa_composite=True,
            kv_cache_scales={5: (inv_127, inv_127)},
            kv_cache_channel_scales={
                5: (tuple(vec_512), tuple([1.5] * 512))
            },
        ),
        cfg_default_512,
    )
    self.assertEqual(sorted(ok_cfg.kv_cache_channel_scales), [5])

    # Unsupported rope_type is rejected consistently.
    cfg_linear = _tiny_text_config()
    cfg_linear.rope_parameters = {
        "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
        "full_attention": {
            "rope_type": "linear",
            "factor": 2.0,
            "rope_theta": 1000000.0,
        },
    }
    with self.assertRaisesRegex(ValueError, "Unsupported full_attention rope_type"):
      self._update(
          self._export_config(self._eq_scales_json()), text_config=cfg_linear
      )

  def test_equalized_scale_matches_float32_1_over_127_exactly(self):
    valid_vec = (1.5,) * _GLOBAL_HEAD_DIM
    inv_127_f32 = float(np.float32(1.0 / 127.0))
    # Exact float32(1/127) is accepted; truncated 0.007874 is rejected (aligned
    # with check_kv_int8_export).
    ok = extension_lib.update_export_config(
        exportable_module_config.ExportableModuleConfig(
            model="dummy",
            use_v2=True,
            apply_gpu_composites=True,
            use_sdpa_composite=True,
            kv_cache_scales={5: (inv_127_f32, inv_127_f32)},
            kv_cache_channel_scales={5: (valid_vec, valid_vec)},
        ),
        _tiny_text_config(),
    )
    self.assertEqual(sorted(ok.kv_cache_channel_scales), [5])

    with self.assertRaisesRegex(ValueError, "!= 1/127"):
      self._update(
          self._export_config(
              self._eq_scales_json(
                  extra={
                      "scales": {
                          str(i): [0.007874, 0.007874] for i in _GLOBAL_LAYERS
                      }
                  }
              )
          )
      )
    with self.assertRaisesRegex(ValueError, "1/127"):
      extension_lib.update_export_config(
          exportable_module_config.ExportableModuleConfig(
              model="dummy",
              use_v2=True,
              apply_gpu_composites=True,
              use_sdpa_composite=True,
              kv_cache_scales={5: (0.007874, 0.007874)},
              kv_cache_channel_scales={5: (valid_vec, valid_vec)},
          ),
          _tiny_text_config(),
      )

  def test_in_memory_patch_folds_norms_without_mutating_caller_weights(self):
    model = _build_heavy_channel_model()
    inv_127 = 1.0 / 127.0
    m_k = tuple(
        1.0 + 0.25 * (i % (_GLOBAL_HEAD_DIM // 2))
        for i in range(_GLOBAL_HEAD_DIM)
    )
    m_v = tuple(1.5 + 0.1 * i for i in range(_GLOBAL_HEAD_DIM))
    export_cfg = exportable_module_config.ExportableModuleConfig(
        model="in_memory",
        use_v2=True,
        apply_gpu_composites=True,
        use_sdpa_composite=True,
        kv_cache_scales={layer: (inv_127, inv_127) for layer in _EQ_GLOBAL_LAYERS},
        kv_cache_channel_scales={
            layer: (m_k, m_v) for layer in _EQ_GLOBAL_LAYERS
        },
    )

    orig_q_refs = {}
    orig_k_refs = {}
    orig_q_snapshots = {}
    orig_k_snapshots = {}
    for layer_idx in _EQ_GLOBAL_LAYERS:
      attn = model.model.layers[layer_idx].self_attn
      orig_q_refs[layer_idx] = attn.q_norm.weight
      orig_k_refs[layer_idx] = attn.k_norm.weight
      orig_q_snapshots[layer_idx] = attn.q_norm.weight.detach().clone()
      orig_k_snapshots[layer_idx] = attn.k_norm.weight.detach().clone()

    m_k_t = torch.tensor(m_k, dtype=torch.float32)
    m_v_t = torch.tensor(m_v, dtype=torch.float32)
    with gemma4_patch.patch_gemma4_model(model, export_cfg):
      for layer_idx in _EQ_GLOBAL_LAYERS:
        patched = model.model.layers[layer_idx].self_attn
        self.assertIsNot(patched.q_norm.weight, orig_q_refs[layer_idx])
        self.assertIsNot(patched.k_norm.weight, orig_k_refs[layer_idx])
        torch.testing.assert_close(
            patched.q_norm.weight.float(),
            orig_q_snapshots[layer_idx].float() * m_k_t,
            rtol=1e-5,
            atol=1e-5,
        )
        torch.testing.assert_close(
            patched.k_norm.weight.float(),
            orig_k_snapshots[layer_idx].float() / m_k_t,
            rtol=1e-5,
            atol=1e-5,
        )
        torch.testing.assert_close(
            patched.kv_v_inv_scale.float(), 1.0 / m_v_t, rtol=1e-5, atol=1e-5
        )
        torch.testing.assert_close(
            patched.kv_v_scale.float(), m_v_t, rtol=1e-5, atol=1e-5
        )
        # Original tensor objects remain bit-for-bit untouched during patching.
        torch.testing.assert_close(
            orig_q_refs[layer_idx], orig_q_snapshots[layer_idx], rtol=0, atol=0
        )
        torch.testing.assert_close(
            orig_k_refs[layer_idx], orig_k_snapshots[layer_idx], rtol=0, atol=0
        )

    # After context exit, the caller's original layers and weights are restored
    # and completely unchanged.
    for layer_idx in _EQ_GLOBAL_LAYERS:
      restored = model.model.layers[layer_idx].self_attn
      self.assertIs(restored.q_norm.weight, orig_q_refs[layer_idx])
      self.assertIs(restored.k_norm.weight, orig_k_refs[layer_idx])
      torch.testing.assert_close(
          restored.q_norm.weight, orig_q_snapshots[layer_idx], rtol=0, atol=0
      )
      torch.testing.assert_close(
          restored.k_norm.weight, orig_k_snapshots[layer_idx], rtol=0, atol=0
      )

  def test_failed_patch_entry_leaves_the_callers_model_unchanged(self):
    model = _build_heavy_channel_model()
    inv_127 = 1.0 / 127.0
    good_vec = (1.5,) * _GLOBAL_HEAD_DIM
    first_layer, last_layer = _EQ_GLOBAL_LAYERS
    # `ExportableModuleConfig` does not know the head dimension, so the vector
    # of the wrong length reaches `FusedGemma4TextAttention` of the last layer,
    # after the modules of the layers before it are replaced.
    export_cfg = exportable_module_config.ExportableModuleConfig(
        model="in_memory",
        use_v2=True,
        apply_gpu_composites=True,
        use_sdpa_composite=True,
        kv_cache_scales={
            layer: (inv_127, inv_127) for layer in _EQ_GLOBAL_LAYERS
        },
        kv_cache_channel_scales={
            first_layer: (good_vec, good_vec),
            last_layer: (good_vec[:-1], good_vec[:-1]),
        },
    )
    modules_before = dict(model.named_modules())

    with self.assertRaisesRegex(ValueError, "must equal head_dim"):
      with gemma4_patch.patch_gemma4_model(model, export_cfg):
        self.fail("The patch must not start with a vector of the wrong length.")

    modules_after = dict(model.named_modules())
    self.assertEqual(list(modules_after), list(modules_before))
    for name, module in modules_before.items():
      self.assertIs(modules_after[name], module, name)


if __name__ == "__main__":
  googletest.main()
