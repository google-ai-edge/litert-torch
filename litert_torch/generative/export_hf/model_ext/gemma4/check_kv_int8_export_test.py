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
"""Unit tests for Gemma 4 INT8 KV cache export inspection."""

from __future__ import annotations

from collections.abc import Sequence
import json
import os
import shutil
import struct
from typing import Any

from absl import flags
from absl.testing import absltest
import flatbuffers
import flatbuffers.flexbuffers as flexbuffers
from litert_torch.generative.export_hf.model_ext.gemma4 import check_kv_int8_export as checker

import litert_lm_builder as litertlm_builder
from ai_edge_litert import schema_py_generated as schema_fb

_GLOBAL_LAYERS = (2, 5)
_LOCAL_LAYERS = (0, 1)
_SCALES_BY_LAYER: dict[int, tuple[float, float]] = {
    2: (0.04125, 0.01953125),
    5: (0.05625, 0.0234375),
}
_DEFAULT_S = 65537
_LOCAL_S = 1024
_H_GLOBAL = 4
_D_GLOBAL = 512
_H_Q = 32
_H_LOCAL = 8
_D_LOCAL = 256


def _write_scales_json(path: str) -> str:
  payload = {
      "activation_stats": {
          str(layer_idx): {
              "k_post": {
                  "max_abs": sk * 127.0,
                  "p99_99": sk * 127.0,
                  "p99_9": sk * 127.0,
                  "mse_opt": sk * 127.0,
              },
              "v": {
                  "max_abs": sv * 127.0,
                  "p99_99": sv * 127.0,
                  "p99_9": sv * 127.0,
                  "mse_opt": sv * 127.0,
              },
          }
          for layer_idx, (sk, sv) in _SCALES_BY_LAYER.items()
      }
  }
  with open(path, "w", encoding="utf-8") as f:
    json.dump(payload, f)
  return path


def _make_tensor(
    name: str,
    tensor_type: int,
    shape: list[int],
    *,
    scale: float | None = None,
    zero_point: int | None = None,
    buffer_idx: int = 0,
) -> schema_fb.TensorT:
  t = schema_fb.TensorT()
  t.name = name.encode("utf-8")
  t.type = tensor_type
  t.shape = shape
  t.buffer = buffer_idx
  if scale is not None or zero_point is not None:
    q = schema_fb.QuantizationParametersT()
    if scale is not None:
      q.scale = [float(scale)]
    if zero_point is not None:
      q.zeroPoint = [int(zero_point)]
    t.quantization = q
  return t


def _make_tmap(name: str, tidx: int) -> schema_fb.TensorMapT:
  tm = schema_fb.TensorMapT()
  tm.name = name.encode("utf-8")
  tm.tensorIndex = tidx
  return tm


def _make_composite_op(
    opcode_index: int,
    composite_name: str,
    inputs: list[int],
    outputs: list[int],
    attrs: dict[str, Any] | None = None,
) -> schema_fb.OperatorT:
  op = schema_fb.OperatorT()
  op.opcodeIndex = opcode_index
  op.inputs = inputs
  op.outputs = outputs
  opt = schema_fb.StableHLOCompositeOptionsT()
  opt.name = composite_name.encode("utf-8")
  opt.decompositionSubgraphIndex = 0
  if attrs is not None:
    opt.compositeAttributes = list(flexbuffers.Dumps(attrs))
  op.builtinOptions2Type = schema_fb.BuiltinOptions2.StableHLOCompositeOptions
  op.builtinOptions2 = opt
  return op


def _make_simple_op(
    opcode_index: int, inputs: list[int], outputs: list[int]
) -> schema_fb.OperatorT:
  op = schema_fb.OperatorT()
  op.opcodeIndex = opcode_index
  op.inputs = inputs
  op.outputs = outputs
  return op


def _build_synthetic_model(
    *,
    quantize_global: bool = True,
    global_cache_length: int = _DEFAULT_S,
    override_tensor_scales: dict[tuple[str, int, str], float] | None = None,
    override_zero_points: dict[tuple[str, int, str], int] | None = None,
    force_float_global_layers: set[int] | None = None,
    quantize_local_layers: set[int] | None = None,
    break_sdpa_cache_link_layer: int | None = None,
    add_dequantize_in_sig: str | None = None,
    add_quantize_in_sig: str | None = None,
    sdpa_attr_overrides: dict[str, Any] | None = None,
    cache_update_attr_overrides: dict[str, Any] | None = None,
    mask_last_dim_override: int | None = None,
    add_extra_add_op_in_sig: str | None = None,
    swap_first_two_ops_in_sig: str | None = None,
    signatures: (
        Sequence[tuple[str, int, bool, int | None, bool | None]] | None
    ) = None,
    prefill_logits: bool = True,
    drop_sdpa: set[tuple[str, int]] | None = None,
    k_as_v: set[tuple[str, int]] | None = None,
) -> schema_fb.ModelT:
  """Builds a synthetic Gemma 4 prefill+decode TFLite ModelT.

  `prefill_logits=False` leaves the `logits` output out of the prefill
  signatures, and `drop_sdpa` names the `(signature, global layer)` pairs that
  get no `odml.sdpa_transposed`. `k_as_v` names the pairs whose
  `odml.cache_update` takes the new K as the new V too, which is a wiring
  error.
  """
  drop_sdpa = drop_sdpa or set()
  k_as_v = k_as_v or set()
  override_tensor_scales = override_tensor_scales or {}
  override_zero_points = override_zero_points or {}
  force_float_global_layers = force_float_global_layers or set()
  quantize_local_layers = quantize_local_layers or set()
  sdpa_attr_overrides = sdpa_attr_overrides or {}
  cache_update_attr_overrides = cache_update_attr_overrides or {}

  model = schema_fb.ModelT()
  model.version = 3
  model.description = b"synthetic_gemma4_kv_int8_test"

  def _opcode(code: int) -> schema_fb.OperatorCodeT:
    oc = schema_fb.OperatorCodeT()
    oc.builtinCode = code
    oc.deprecatedBuiltinCode = code if code < 127 else 127
    return oc

  # Opcode table:
  # 0: STABLEHLO_COMPOSITE, 1: DEQUANTIZE, 2: QUANTIZE, 3: ADD
  model.operatorCodes = [
      _opcode(schema_fb.BuiltinOperator.STABLEHLO_COMPOSITE),
      _opcode(schema_fb.BuiltinOperator.DEQUANTIZE),
      _opcode(schema_fb.BuiltinOperator.QUANTIZE),
      _opcode(schema_fb.BuiltinOperator.ADD),
  ]
  # Buffer 0 is empty sentinel; buffer 1 is a dummy external weight buffer.
  ext_buf = schema_fb.BufferT()
  ext_buf.offset = 0
  ext_buf.size = 0
  model.buffers = [schema_fb.BufferT(), ext_buf]

  model.subgraphs = []
  model.signatureDefs = []

  sig_specs = (
      signatures
      if signatures is not None
      else (
          ("decode", 1, True, None, None),
          ("prefill_1024", 1024, False, None, None),
      )
  )
  for (
      sig_key,
      t_len,
      local_uses_sdpa,
      sig_cache_len_override,
      sig_quant_override,
  ) in sig_specs:
    sig_global_s = (
        sig_cache_len_override
        if sig_cache_len_override is not None
        else global_cache_length
    )
    sig_quantize_global = (
        sig_quant_override if sig_quant_override is not None else quantize_global
    )
    tensors: list[schema_fb.TensorT] = []
    sg_inputs: list[int] = []
    sg_outputs: list[int] = []
    sig_in_maps: list[schema_fb.TensorMapT] = []
    sig_out_maps: list[schema_fb.TensorMapT] = []
    operators: list[schema_fb.OperatorT] = []

    def _add_tensor(
        name: str,
        tensor_type: int,
        shape: list[int],
        *,
        scale: float | None = None,
        zero_point: int | None = None,
        buffer_idx: int = 0,
    ) -> int:
      idx = len(tensors)
      tensors.append(
          _make_tensor(
              name,
              tensor_type,
              shape,
              scale=scale,
              zero_point=zero_point,
              buffer_idx=buffer_idx,
          )
      )
      return idx

    param_t = _add_tensor(
        "param_tensor", schema_fb.TensorType.INT32, [1, 1, 1, 7]
    )
    k_start = _add_tensor("k_start", schema_fb.TensorType.INT32, [4])
    v_start = _add_tensor("v_start", schema_fb.TensorType.INT32, [4])
    mask_s = (
        mask_last_dim_override
        if mask_last_dim_override is not None
        else sig_global_s
    )
    global_mask = _add_tensor(
        "mask", schema_fb.TensorType.BOOL, [1, 1, t_len, mask_s]
    )
    local_mask = _add_tensor(
        "local_mask", schema_fb.TensorType.BOOL, [1, 1, t_len, _LOCAL_S]
    )
    # Dummy weight tensor backed by external buffer 1 (must never be read).
    _add_tensor("ext_weight", schema_fb.TensorType.INT8, [64], buffer_idx=1)

    sg_inputs.extend([param_t, k_start, v_start, global_mask, local_mask])
    sig_in_maps.append(_make_tmap("mask", global_mask))
    sig_in_maps.append(_make_tmap("local_mask", local_mask))

    # Local layers (0, 1).
    for layer_idx in _LOCAL_LAYERS:
      is_bad_quant = layer_idx in quantize_local_layers
      t_type = (
          schema_fb.TensorType.INT8
          if is_bad_quant
          else schema_fb.TensorType.FLOAT32
      )
      q_scale = 0.05 if is_bad_quant else None
      q_zp = 0 if is_bad_quant else None

      q_t = _add_tensor(
          f"q_l{layer_idx}",
          schema_fb.TensorType.FLOAT32,
          [1, _H_Q, t_len, _D_LOCAL],
      )
      k_new = _add_tensor(
          f"k_new_l{layer_idx}",
          schema_fb.TensorType.FLOAT32,
          [1, _H_LOCAL, t_len, _D_LOCAL],
      )
      v_new = _add_tensor(
          f"v_new_l{layer_idx}",
          schema_fb.TensorType.FLOAT32,
          [1, _H_LOCAL, t_len, _D_LOCAL],
      )
      k_in = _add_tensor(
          f"kv_cache_k_{layer_idx}_in",
          t_type,
          [1, _H_LOCAL, _LOCAL_S, _D_LOCAL],
          scale=q_scale,
          zero_point=q_zp,
      )
      v_in = _add_tensor(
          f"kv_cache_v_{layer_idx}_in",
          t_type,
          [1, _H_LOCAL, _D_LOCAL, _LOCAL_S],
          scale=q_scale,
          zero_point=q_zp,
      )
      k_out = _add_tensor(
          f"kv_cache_k_{layer_idx}_out",
          t_type,
          [1, _H_LOCAL, _LOCAL_S, _D_LOCAL],
          scale=q_scale,
          zero_point=q_zp,
      )
      v_out = _add_tensor(
          f"kv_cache_v_{layer_idx}_out",
          t_type,
          [1, _H_LOCAL, _D_LOCAL, _LOCAL_S],
          scale=q_scale,
          zero_point=q_zp,
      )
      attn_out = _add_tensor(
          f"attn_out_l{layer_idx}",
          schema_fb.TensorType.FLOAT32,
          [1, _H_Q, t_len, _D_LOCAL],
      )
      sg_inputs.extend([k_in, v_in])
      sg_outputs.extend([k_out, v_out])
      sig_in_maps.append(_make_tmap(f"kv_cache_k_{layer_idx}", k_in))
      sig_in_maps.append(_make_tmap(f"kv_cache_v_{layer_idx}", v_in))
      sig_out_maps.append(_make_tmap(f"kv_cache_k_{layer_idx}", k_out))
      sig_out_maps.append(_make_tmap(f"kv_cache_v_{layer_idx}", v_out))

      operators.append(
          _make_composite_op(
              opcode_index=0,
              composite_name="odml.cache_update",
              inputs=[k_new, v_new, param_t, k_in, v_in, k_start, v_start],
              outputs=[k_out, v_out],
              attrs={"is_ring_buffer": True, "cache_size": _LOCAL_S},
          )
      )
      if local_uses_sdpa:
        operators.append(
            _make_composite_op(
                opcode_index=0,
                composite_name="odml.sdpa_transposed",
                inputs=[q_t, k_out, v_out, local_mask, param_t],
                outputs=[attn_out],
                attrs={"k_ts_idx": 2, "v_ts_idx": 3, "is_causal": True},
            )
        )

    # Global layers (2, 5).
    last_attn_out = -1
    for layer_idx in _GLOBAL_LAYERS:
      sk, sv = _SCALES_BY_LAYER[layer_idx]
      is_quant = sig_quantize_global and (
          layer_idx not in force_float_global_layers
      )
      k_type = (
          schema_fb.TensorType.INT8
          if is_quant
          else schema_fb.TensorType.FLOAT32
      )
      v_type = (
          schema_fb.TensorType.INT8
          if is_quant
          else schema_fb.TensorType.FLOAT32
      )
      k_in_scale = (
          override_tensor_scales.get((sig_key, layer_idx, "k_in"), sk)
          if is_quant
          else None
      )
      k_out_scale = (
          override_tensor_scales.get((sig_key, layer_idx, "k_out"), sk)
          if is_quant
          else None
      )
      v_in_scale = (
          override_tensor_scales.get((sig_key, layer_idx, "v_in"), sv)
          if is_quant
          else None
      )
      v_out_scale = (
          override_tensor_scales.get((sig_key, layer_idx, "v_out"), sv)
          if is_quant
          else None
      )
      k_in_zp = (
          override_zero_points.get((sig_key, layer_idx, "k_in"), 0)
          if is_quant
          else None
      )
      k_out_zp = (
          override_zero_points.get((sig_key, layer_idx, "k_out"), 0)
          if is_quant
          else None
      )
      v_in_zp = (
          override_zero_points.get((sig_key, layer_idx, "v_in"), 0)
          if is_quant
          else None
      )
      v_out_zp = (
          override_zero_points.get((sig_key, layer_idx, "v_out"), 0)
          if is_quant
          else None
      )

      q_t = _add_tensor(
          f"q_g{layer_idx}",
          schema_fb.TensorType.FLOAT32,
          [1, _H_Q, t_len, _D_GLOBAL],
      )
      k_new = _add_tensor(
          f"k_new_g{layer_idx}",
          schema_fb.TensorType.FLOAT32,
          [1, _H_GLOBAL, t_len, _D_GLOBAL],
      )
      v_new = _add_tensor(
          f"v_new_g{layer_idx}",
          schema_fb.TensorType.FLOAT32,
          [1, _H_GLOBAL, t_len, _D_GLOBAL],
      )
      k_in = _add_tensor(
          f"kv_cache_k_{layer_idx}_in",
          k_type,
          [1, _H_GLOBAL, sig_global_s, _D_GLOBAL],
          scale=k_in_scale,
          zero_point=k_in_zp,
      )
      v_in = _add_tensor(
          f"kv_cache_v_{layer_idx}_in",
          v_type,
          [1, _H_GLOBAL, _D_GLOBAL, sig_global_s],
          scale=v_in_scale,
          zero_point=v_in_zp,
      )
      k_out = _add_tensor(
          f"kv_cache_k_{layer_idx}_out",
          k_type,
          [1, _H_GLOBAL, sig_global_s, _D_GLOBAL],
          scale=k_out_scale,
          zero_point=k_out_zp,
      )
      v_out = _add_tensor(
          f"kv_cache_v_{layer_idx}_out",
          v_type,
          [1, _H_GLOBAL, _D_GLOBAL, sig_global_s],
          scale=v_out_scale,
          zero_point=v_out_zp,
      )
      attn_out = _add_tensor(
          f"attn_out_g{layer_idx}",
          schema_fb.TensorType.FLOAT32,
          [1, _H_Q, t_len, _D_GLOBAL],
      )
      last_attn_out = attn_out
      sg_inputs.extend([k_in, v_in])
      sg_outputs.extend([k_out, v_out])
      sig_in_maps.append(_make_tmap(f"kv_cache_k_{layer_idx}", k_in))
      sig_in_maps.append(_make_tmap(f"kv_cache_v_{layer_idx}", v_in))
      sig_out_maps.append(_make_tmap(f"kv_cache_k_{layer_idx}", k_out))
      sig_out_maps.append(_make_tmap(f"kv_cache_v_{layer_idx}", v_out))

      upd_attrs: dict[str, Any] = {
          "cache_size": sig_global_s,
          "head_size": _D_GLOBAL,
      }
      if is_quant:
        upd_attrs["scale_k"] = sk
        upd_attrs["scale_v"] = sv
      if layer_idx == _GLOBAL_LAYERS[0] and cache_update_attr_overrides:
        upd_attrs.update(cache_update_attr_overrides)
      if (sig_key, layer_idx) in k_as_v:
        v_new = k_new
      operators.append(
          _make_composite_op(
              opcode_index=0,
              composite_name="odml.cache_update",
              inputs=[k_new, v_new, param_t, k_in, v_in, k_start, v_start],
              outputs=[k_out, v_out],
              attrs=upd_attrs,
          )
      )

      sdpa_k_in = k_out
      sdpa_v_in = v_out
      if break_sdpa_cache_link_layer == layer_idx:
        sdpa_k_in = _add_tensor(
            f"detached_k_g{layer_idx}",
            k_type,
            [1, _H_GLOBAL, global_cache_length, _D_GLOBAL],
            scale=k_out_scale,
            zero_point=k_out_zp,
        )

      sdpa_attrs: dict[str, Any] = {
          "k_ts_idx": 2,
          "v_ts_idx": 3,
          "from_cache_update": True,
          "is_causal": True,
      }
      if is_quant:
        sdpa_attrs["scale_k"] = sk
        sdpa_attrs["scale_v"] = sv
      sdpa_attrs.update(sdpa_attr_overrides)
      if (sig_key, layer_idx) not in drop_sdpa:
        operators.append(
            _make_composite_op(
                opcode_index=0,
                composite_name="odml.sdpa_transposed",
                inputs=[q_t, sdpa_k_in, sdpa_v_in, global_mask, param_t],
                outputs=[attn_out],
                attrs=sdpa_attrs,
            )
        )

    # An export returns `logits` from `decode`, and from `prefill*` unless it
    # is made with `prefill_logits=False`.
    if prefill_logits or sig_key.startswith("decode"):
      logits_t = _add_tensor(
          "logits", schema_fb.TensorType.FLOAT32, [1, 1, 64]
      )
      sg_outputs.append(logits_t)
      sig_out_maps.append(_make_tmap("logits", logits_t))

    if add_dequantize_in_sig == sig_key:
      deq_out = _add_tensor(
          "stray_deq", schema_fb.TensorType.FLOAT32, [1, _H_Q, t_len, _D_GLOBAL]
      )
      operators.append(_make_simple_op(1, [last_attn_out], [deq_out]))

    if add_quantize_in_sig == sig_key:
      q_out = _add_tensor(
          "stray_quant",
          schema_fb.TensorType.INT8,
          [1, _H_Q, t_len, _D_GLOBAL],
          scale=0.1,
          zero_point=0,
      )
      operators.append(_make_simple_op(2, [last_attn_out], [q_out]))

    if add_extra_add_op_in_sig == sig_key:
      add_out = _add_tensor(
          "extra_add", schema_fb.TensorType.FLOAT32, [1, _H_Q, t_len, _D_GLOBAL]
      )
      operators.append(
          _make_simple_op(3, [last_attn_out, last_attn_out], [add_out])
      )

    if swap_first_two_ops_in_sig == sig_key and len(operators) >= 2:
      operators[0], operators[1] = operators[1], operators[0]

    sg = schema_fb.SubGraphT()
    sg.name = sig_key.encode("utf-8")
    sg.tensors = tensors
    sg.inputs = sg_inputs
    sg.outputs = sg_outputs
    sg.operators = operators
    sg_idx = len(model.subgraphs)
    model.subgraphs.append(sg)

    sig = schema_fb.SignatureDefT()
    sig.signatureKey = sig_key.encode("utf-8")
    sig.subgraphIndex = sg_idx
    sig.inputs = sig_in_maps
    sig.outputs = sig_out_maps
    model.signatureDefs.append(sig)

  return model


def _write_tflite(
    model: schema_fb.ModelT, path: str, *, append_external_bytes: int = 0
) -> str:
  builder = flatbuffers.Builder(8192)
  root = model.Pack(builder)
  builder.Finish(root, file_identifier=b"TFL3")
  packed = bytes(builder.Output())
  if append_external_bytes > 0 and len(model.buffers) > 1:
    # Point buffer 1 at appended external payload without embedding it.
    data_offset = (len(packed) + 15) // 16 * 16
    model.buffers[1].offset = data_offset
    model.buffers[1].size = append_external_bytes
    builder2 = flatbuffers.Builder(8192)
    root2 = model.Pack(builder2)
    builder2.Finish(root2, file_identifier=b"TFL3")
    packed2 = bytes(builder2.Output())
    if len(packed2) <= data_offset:
      pad = b"\x00" * (data_offset - len(packed2))
      with open(path, "wb") as f:
        f.write(packed2)
        f.write(pad)
        f.write(b"\xab" * append_external_bytes)
      return path
  with open(path, "wb") as f:
    f.write(packed)
  return path


def _build_dummy_embedder_tflite(path: str) -> str:
  model = schema_fb.ModelT()
  model.version = 3
  model.operatorCodes = []
  model.buffers = [schema_fb.BufferT()]
  sg = schema_fb.SubGraphT()
  sg.name = b"embedder"
  sg.tensors = [_make_tensor("tokens", schema_fb.TensorType.INT32, [1, 1])]
  sg.inputs = [0]
  sg.outputs = [0]
  sg.operators = []
  model.subgraphs = [sg]
  sig = schema_fb.SignatureDefT()
  sig.signatureKey = b"embedder"
  sig.subgraphIndex = 0
  sig.inputs = [_make_tmap("tokens", 0)]
  sig.outputs = [_make_tmap("embeddings", 0)]
  model.signatureDefs = [sig]
  return _write_tflite(model, path)


class CheckKvInt8ExportTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self._tmpdir = self.create_tempdir().full_path
    self._scales_json = _write_scales_json(
        os.path.join(self._tmpdir, "scales.json")
    )
    self._ref_tflite = _write_tflite(
        _build_synthetic_model(quantize_global=False),
        os.path.join(self._tmpdir, "ref_float.tflite"),
    )

  def _inspect(self, model: schema_fb.ModelT, name: str, **kwargs):
    path = _write_tflite(
        model,
        os.path.join(self._tmpdir, f"{name}.tflite"),
        append_external_bytes=256,
    )
    return checker.inspect_kv_int8_export(
        model_path=path,
        kv_scales_json=self._scales_json,
        kv_percentile="p99_99",
        expected_cache_length=kwargs.pop("expected_cache_length", _DEFAULT_S),
        **kwargs,
    )

  def test_conforming_model_passes_with_reference_and_counts(self):
    report = self._inspect(
        _build_synthetic_model(quantize_global=True),
        "conforming",
        reference_model_path=self._ref_tflite,
    )
    self.assertTrue(report.ok, report.format_report())
    self.assertEqual(report.checked_layers, [2, 5])
    self.assertEqual(sorted(report.signatures.keys()), ["decode", "prefill_1024"])

    decode = report.signatures["decode"]
    self.assertEqual(decode.int8_kv_tensor_count, 4)
    self.assertEqual(decode.float32_kv_tensor_count, 4)
    self.assertEqual(decode.cache_update_op_count, 4)
    self.assertEqual(decode.sdpa_transposed_op_count, 4)
    self.assertEqual(decode.quantize_op_count, 0)
    self.assertEqual(decode.dequantize_op_count, 0)
    self.assertEqual(decode.total_op_count, 8)
    self.assertTrue(decode.reference_op_sequence_identical)
    self.assertEmpty(decode.reference_op_histogram_diff)

    prefill = report.signatures["prefill_1024"]
    self.assertEqual(prefill.int8_kv_tensor_count, 4)
    self.assertEqual(prefill.float32_kv_tensor_count, 4)
    self.assertEqual(prefill.cache_update_op_count, 4)
    self.assertEqual(prefill.sdpa_transposed_op_count, 2)
    self.assertEqual(prefill.total_op_count, 6)
    self.assertTrue(prefill.reference_op_sequence_identical)

    # Also verify scale=1.0 on sdpa is accepted.
    report_s1 = self._inspect(
        _build_synthetic_model(sdpa_attr_overrides={"scale": 1.0}),
        "conforming_scale_one",
    )
    self.assertTrue(report_s1.ok, report_s1.format_report())

  def test_litertlm_bundle_and_max_num_tokens_check(self):
    pd_tflite = _write_tflite(
        _build_synthetic_model(quantize_global=True),
        os.path.join(self._tmpdir, "pd.tflite"),
    )
    emb_tflite = _build_dummy_embedder_tflite(
        os.path.join(self._tmpdir, "emb.tflite")
    )
    meta_pbtext = os.path.join(self._tmpdir, "LlmMetadata.pbtext")
    with open(meta_pbtext, "w", encoding="utf-8") as f:
      f.write("max_num_tokens: 65536\n")

    bundle_path = os.path.join(self._tmpdir, "gemma4_int8.litertlm")
    builder = litertlm_builder.LitertLmFileBuilder()
    builder.add_llm_metadata(meta_pbtext)
    builder.add_tflite_model(emb_tflite, "embedder")
    builder.add_tflite_model(pd_tflite, "prefill_decode")
    with open(bundle_path, "wb") as f:
      builder.build(f, validate_metadata=False, weights_in_model_graph=True)

    # Reference .litertlm bundle too (tests .litertlm as --reference_model).
    ref_bundle_path = os.path.join(self._tmpdir, "gemma4_fp16.litertlm")
    ref_builder = litertlm_builder.LitertLmFileBuilder()
    ref_builder.add_llm_metadata(meta_pbtext)
    ref_builder.add_tflite_model(self._ref_tflite, "prefill_decode")
    with open(ref_bundle_path, "wb") as f:
      ref_builder.build(
          f, validate_metadata=False, weights_in_model_graph=True
      )

    report = checker.inspect_kv_int8_export(
        model_path=bundle_path,
        kv_scales_json=self._scales_json,
        kv_percentile="p99_99",
        expected_cache_length=_DEFAULT_S,
        expected_max_num_tokens=65536,
        reference_model_path=ref_bundle_path,
    )
    self.assertTrue(report.ok, report.format_report())
    self.assertTrue(report.is_litertlm)
    self.assertEqual(report.llm_metadata_max_num_tokens, 65536)

    # Wrong expected_max_num_tokens must fail.
    bad_meta = checker.inspect_kv_int8_export(
        model_path=bundle_path,
        kv_scales_json=self._scales_json,
        kv_percentile="p99_99",
        expected_cache_length=_DEFAULT_S,
        expected_max_num_tokens=32768,
    )
    self.assertFalse(bad_meta.ok)
    self.assertTrue(
        any("max_num_tokens=65536 != expected 32768" in p for p in bad_meta.problems),
        bad_meta.problems,
    )

  def test_detects_wrong_scale(self):
    report = self._inspect(
        _build_synthetic_model(
            override_tensor_scales={("decode", 2, "k_in"): 0.12345}
        ),
        "wrong_scale",
    )
    self.assertFalse(report.ok)
    self.assertTrue(
        any("decode input kv_cache_k_2: scale mismatch" in p for p in report.problems),
        report.problems,
    )

  def test_detects_swapped_kv_scales(self):
    sk, sv = _SCALES_BY_LAYER[5]
    report = self._inspect(
        _build_synthetic_model(
            override_tensor_scales={
                ("decode", 5, "k_in"): sv,
                ("decode", 5, "k_out"): sv,
                ("decode", 5, "v_in"): sk,
                ("decode", 5, "v_out"): sk,
            }
        ),
        "swapped_kv",
    )
    self.assertFalse(report.ok)
    self.assertTrue(
        any("possible K/V scale swap" in p for p in report.problems),
        report.problems,
    )

  def test_detects_nonzero_zero_point(self):
    report = self._inspect(
        _build_synthetic_model(
            override_zero_points={("prefill_1024", 2, "v_out"): 1}
        ),
        "nonzero_zp",
    )
    self.assertFalse(report.ok)
    self.assertTrue(
        any(
            "prefill_1024 output kv_cache_v_2: expected zero_point [0], got [1]"
            in p
            for p in report.problems
        ),
        report.problems,
    )

  def test_detects_float_cache_where_int8_required(self):
    report = self._inspect(
        _build_synthetic_model(force_float_global_layers={5}),
        "float_global",
    )
    self.assertFalse(report.ok)
    self.assertTrue(
        any("kv_cache_k_5: expected INT8 tensor, got FLOAT32" in p for p in report.problems),
        report.problems,
    )

  def test_detects_int8_cache_on_layer_without_scales(self):
    report = self._inspect(
        _build_synthetic_model(quantize_local_layers={1}),
        "int8_local",
    )
    self.assertFalse(report.ok)
    self.assertTrue(
        any(
            "non-quantized input kv_cache_k_1: expected FLOAT32, got INT8" in p
            for p in report.problems
        ),
        report.problems,
    )

  def test_detects_sdpa_reading_different_tensor_than_update_output(self):
    report = self._inspect(
        _build_synthetic_model(break_sdpa_cache_link_layer=2),
        "broken_sdpa_link",
    )
    self.assertFalse(report.ok)
    self.assertTrue(
        any(
            "expected exactly 1 odml.sdpa_transposed" in p and "found 0" in p
            for p in report.problems
        ),
        report.problems,
    )

  def test_detects_dequantize_and_quantize_in_main_subgraph(self):
    deq_report = self._inspect(
        _build_synthetic_model(add_dequantize_in_sig="decode"),
        "stray_deq",
    )
    self.assertFalse(deq_report.ok)
    self.assertEqual(deq_report.signatures["decode"].dequantize_op_count, 1)
    self.assertTrue(
        any("unexpected DEQUANTIZE op" in p for p in deq_report.problems),
        deq_report.problems,
    )

    q_report = self._inspect(
        _build_synthetic_model(add_quantize_in_sig="prefill_1024"),
        "stray_quant",
    )
    self.assertFalse(q_report.ok)
    self.assertEqual(q_report.signatures["prefill_1024"].quantize_op_count, 1)
    self.assertTrue(
        any("unexpected QUANTIZE op" in p for p in q_report.problems),
        q_report.problems,
    )

  def test_detects_wrong_k_ts_idx(self):
    report = self._inspect(
        _build_synthetic_model(sdpa_attr_overrides={"k_ts_idx": 3}),
        "wrong_k_ts_idx",
    )
    self.assertFalse(report.ok)
    self.assertTrue(
        any("expected k_ts_idx==2, got 3" in p for p in report.problems),
        report.problems,
    )

  def test_detects_softcap_and_bad_scale_attributes(self):
    softcap_report = self._inspect(
        _build_synthetic_model(sdpa_attr_overrides={"softcap": 50.0}),
        "softcap",
    )
    self.assertFalse(softcap_report.ok)
    self.assertTrue(
        any("unexpected 'softcap' attribute" in p for p in softcap_report.problems),
        softcap_report.problems,
    )

    scale_report = self._inspect(
        _build_synthetic_model(sdpa_attr_overrides={"scale": 0.5}),
        "bad_scale_attr",
    )
    self.assertFalse(scale_report.ok)
    self.assertTrue(
        any("expected 'scale' absent or 1.0, got 0.5" in p for p in scale_report.problems),
        scale_report.problems,
    )

  def test_detects_wrong_sdpa_scale_k_attr(self):
    report = self._inspect(
        _build_synthetic_model(sdpa_attr_overrides={"scale_k": 0.999}),
        "bad_sdpa_scale_k",
    )
    self.assertFalse(report.ok)
    self.assertTrue(
        any("attribute 'scale_k'=0.999 differs" in p for p in report.problems),
        report.problems,
    )

  def test_detects_wrong_cache_length_s_and_mask_width(self):
    report = self._inspect(
        _build_synthetic_model(global_cache_length=32771),
        "wrong_s",
        expected_cache_length=_DEFAULT_S,
    )
    self.assertFalse(report.ok)
    self.assertTrue(
        any(f"cache length S=32771 != expected {_DEFAULT_S}" in p for p in report.problems),
        report.problems,
    )

    mask_report = self._inspect(
        _build_synthetic_model(mask_last_dim_override=32771),
        "wrong_mask_s",
        expected_cache_length=_DEFAULT_S,
    )
    self.assertFalse(mask_report.ok)
    self.assertTrue(
        any(f"input[3] (mask): last dim 32771 != cache length S={_DEFAULT_S}" in p for p in mask_report.problems),
        mask_report.problems,
    )

  def test_detects_op_sequence_and_order_diff_from_reference(self):
    hist_report = self._inspect(
        _build_synthetic_model(add_extra_add_op_in_sig="decode"),
        "extra_add",
        reference_model_path=self._ref_tflite,
    )
    self.assertFalse(hist_report.ok)
    decode = hist_report.signatures["decode"]
    self.assertFalse(decode.reference_op_sequence_identical)
    self.assertIn("ADD", decode.reference_op_histogram_diff)
    self.assertEqual(decode.reference_op_histogram_diff["ADD"], (1, 0, 1))
    self.assertTrue(
        any("ADD: 1 vs ref 0 (+1)" in p for p in hist_report.problems),
        hist_report.problems,
    )

    order_report = self._inspect(
        _build_synthetic_model(swap_first_two_ops_in_sig="decode"),
        "swapped_ops",
        reference_model_path=self._ref_tflite,
    )
    self.assertFalse(order_report.ok)
    self.assertFalse(order_report.signatures["decode"].reference_op_sequence_identical)
    self.assertTrue(
        any("op sequence order differs" in p for p in order_report.problems),
        order_report.problems,
    )

  def test_cli_flags_parse(self):
    fv = flags.FlagValues()
    holders = checker._define_cli_flags(flag_values=fv)  # pylint: disable=protected-access
    fv([
        "check_kv_int8_export",
        "--model=/tmp/m.litertlm",
        "--kv_scales_json=/tmp/s.json",
        "--kv_percentile=mse",
        "--expected_cache_length=65537",
        "--expected_max_num_tokens=65536",
        "--reference_model=/tmp/ref.litertlm",
    ])
    self.assertEqual(holders["model"].value, "/tmp/m.litertlm")
    self.assertEqual(holders["kv_scales_json"].value, "/tmp/s.json")
    self.assertEqual(holders["kv_percentile"].value, "mse")
    self.assertEqual(holders["expected_cache_length"].value, 65537)
    self.assertEqual(holders["expected_max_num_tokens"].value, 65536)
    self.assertEqual(holders["reference_model"].value, "/tmp/ref.litertlm")

  def test_main_exits_nonzero_on_problems(self):
    good_path = _write_tflite(
        _build_synthetic_model(quantize_global=True),
        os.path.join(self._tmpdir, "cli_good.tflite"),
    )
    bad_path = _write_tflite(
        _build_synthetic_model(add_dequantize_in_sig="decode"),
        os.path.join(self._tmpdir, "cli_bad.tflite"),
    )

    def _run_main(model_path: str) -> None:
      fv = flags.FlagValues()
      holders = checker._define_cli_flags(flag_values=fv)  # pylint: disable=protected-access
      fv([
          "check_kv_int8_export",
          f"--model={model_path}",
          f"--kv_scales_json={self._scales_json}",
          f"--expected_cache_length={_DEFAULT_S}",
      ])
      orig = dict(checker._CLI_FLAGS)  # pylint: disable=protected-access
      checker._CLI_FLAGS.clear()  # pylint: disable=protected-access
      checker._CLI_FLAGS.update(holders)  # pylint: disable=protected-access
      try:
        checker.main(["check_kv_int8_export"])
      finally:
        checker._CLI_FLAGS.clear()  # pylint: disable=protected-access
        checker._CLI_FLAGS.update(orig)  # pylint: disable=protected-access

    _run_main(good_path)
    with self.assertRaises(SystemExit) as ctx:
      _run_main(bad_path)
    self.assertNotEqual(ctx.exception.code, 0)

  def _build_equalized_pair(
      self,
      *,
      inline_constants: bool = True,
      override_inv_const: list[float] | None = None,
      override_out_const: list[float] | None = None,
      skip_v_write_mul: bool = False,
      skip_v_out_mul: bool = False,
      wrong_eq_scale: float | None = None,
      add_extra_op: bool = False,
      prefill_logits: bool = True,
      cache_only_last_layer: bool | None = None,
      v_write_from_k: bool = False,
      cache_only_v_write_from_k: bool = False,
      prefill_last_v_source: str = "own",
      head_dim: int = 16,
      prefill_len: int = 1024,
      scale_len: int | None = None,
      inv_const_shape: list[int] | None = None,
      out_const_shape: list[int] | None = None,
      fused: bool = True,
  ) -> tuple[str, str, str]:
    """Builds a synthetic equalized INT8 model, its FP16 ref, and eq JSON.

    With `prefill_logits=False` the prefill signature has no `logits` output,
    and its last layer is unfused and has a cache write and no attention, as
    the converter leaves it. `cache_only_last_layer=False` keeps that layer
    fused, with its attention. `v_write_from_k` feeds every V-write MUL from
    the K output of `odml.qkv_norm_rope`, which is a wiring error.
    `cache_only_v_write_from_k` makes that error in the cache-only layer alone,
    where K is the output of `odml.rope`.

    `prefill_last_v_source` names the tensor that the V-write MUL of the last
    layer scales in the prefill signature: its `"own"` V, or the V of the first
    layer after its V-write MUL (`"first_scaled"`) or before it
    (`"first_raw"`), which are wiring errors. The caches have `head_dim`
    channels and the prefill signature takes `prefill_len` tokens. The JSON
    gains and the constants have `scale_len` elements, `head_dim` by default.
    `inv_const_shape` and `out_const_shape` replace the shape `[scale_len]` of
    the constants of the V-write MULs and of the V-output MULs.

    `fused=False` builds the graph of an export with
    `use_qkv_norm_rope_composite=False`: no layer has an `odml.qkv_norm_rope`,
    and Q and K come from `odml.rope` and V from `odml.rms_norm`.
    """
    if cache_only_last_layer is None:
      cache_only_last_layer = not prefill_logits
    d = head_dim
    if scale_len is None:
      scale_len = d
    prefill_key = f"prefill_{prefill_len}"
    inv_127 = 1.0 / 127.0
    k_gains = [1.0 + 0.1 * (i % 8) for i in range(d)]
    m_k = [1.0 + 0.1 * (i % 8) for i in range(scale_len)]
    m_v = [1.5 + 0.2 * i for i in range(scale_len)]
    eq_json_path = os.path.join(self._tmpdir, "eq_scales.json")
    with open(eq_json_path, "w", encoding="utf-8") as f:
      json.dump(
          {
              "scales": {str(l): [inv_127, inv_127] for l in _GLOBAL_LAYERS},
              "channel_scales": {
                  str(l): {"k": m_k, "v": m_v} for l in _GLOBAL_LAYERS
              },
              "equalization": {
                  "headroom": 1.25,
                  "rotated_channels": 2,
                  "pair_offset": d // 2,
              },
          },
          f,
      )

    def _write_appended_tflite(
        model: schema_fb.ModelT,
        appended_payloads: list[tuple[int, bytes]],
        path: str,
    ) -> str:
      if not appended_payloads:
        return _write_tflite(model, path)
      # Two-pass serialization: first pass sets placeholder non-zero offsets so
      # FlatBuffer table size stabilizes, second pass writes exact offsets.
      for buf_idx, payload in appended_payloads:
        model.buffers[buf_idx].offset = 1 << 20
        model.buffers[buf_idx].size = len(payload)
      b1 = flatbuffers.Builder(4096)
      b1.Finish(model.Pack(b1), file_identifier=b"TFL3")
      base_len = len(bytes(b1.Output()))
      cur_off = (base_len + 15) & ~15
      offsets: list[tuple[int, bytes]] = []
      for buf_idx, payload in appended_payloads:
        model.buffers[buf_idx].offset = cur_off
        model.buffers[buf_idx].size = len(payload)
        offsets.append((cur_off, payload))
        cur_off = ((cur_off + len(payload)) + 15) & ~15
      b2 = flatbuffers.Builder(4096)
      b2.Finish(model.Pack(b2), file_identifier=b"TFL3")
      fb_bytes = bytearray(b2.Output())
      self.assertLessEqual(len(fb_bytes), offsets[0][0])
      for off, payload in offsets:
        if len(fb_bytes) < off:
          fb_bytes.extend(b"\x00" * (off - len(fb_bytes)))
        fb_bytes.extend(payload)
      with open(path, "wb") as f:
        f.write(fb_bytes)
      return path

    def _make_model(
        equalized: bool,
    ) -> tuple[schema_fb.ModelT, list[tuple[int, bytes]]]:
      model = schema_fb.ModelT()
      model.version = 3
      model.description = b"synthetic_eq_test"

      def _oc(code: int) -> schema_fb.OperatorCodeT:
        oc = schema_fb.OperatorCodeT()
        oc.builtinCode = code
        oc.deprecatedBuiltinCode = code if code < 127 else 127
        return oc

      # 0: STABLEHLO_COMPOSITE, 1: MUL, 2: ADD
      model.operatorCodes = [
          _oc(schema_fb.BuiltinOperator.STABLEHLO_COMPOSITE),
          _oc(schema_fb.BuiltinOperator.MUL),
          _oc(schema_fb.BuiltinOperator.ADD),
      ]
      model.buffers = [schema_fb.BufferT()]
      appended_payloads: list[tuple[int, bytes]] = []

      def _add_f32_const_buf(vals: list[float]) -> int:
        buf = schema_fb.BufferT()
        raw = struct.pack(f"<{len(vals)}f", *vals)
        idx = len(model.buffers)
        if inline_constants:
          buf.data = list(raw)
        else:
          appended_payloads.append((idx, raw))
        model.buffers.append(buf)
        return idx

      model.subgraphs = []
      model.signatureDefs = []
      for sig_key, t_len in (("decode", 1), (prefill_key, prefill_len)):
        # The V of the first layer before and after its V-write MUL.
        first_v: dict[str, int] = {}
        tensors: list[schema_fb.TensorT] = []
        sg_inputs: list[int] = []
        sg_outputs: list[int] = []
        sig_in_maps: list[schema_fb.TensorMapT] = []
        sig_out_maps: list[schema_fb.TensorMapT] = []
        operators: list[schema_fb.OperatorT] = []

        def _add_t(
            name: str,
            ttype: int,
            shape: list[int],
            *,
            scale: float | None = None,
            zp: int | None = None,
            buf_idx: int = 0,
        ) -> int:
          idx = len(tensors)
          tensors.append(
              _make_tensor(
                  name,
                  ttype,
                  shape,
                  scale=scale,
                  zero_point=zp,
                  buffer_idx=buf_idx,
              )
          )
          return idx

        param_t = _add_t("param", schema_fb.TensorType.INT32, [1, 1, 1, 7])
        k_start = _add_t("ks", schema_fb.TensorType.INT32, [4])
        v_start = _add_t("vs", schema_fb.TensorType.INT32, [4])
        gmask = _add_t(
            "mask", schema_fb.TensorType.BOOL, [1, 1, t_len, _DEFAULT_S]
        )
        sg_inputs.extend([param_t, k_start, v_start, gmask])
        sig_in_maps.append(_make_tmap("mask", gmask))

        for layer_idx in _GLOBAL_LAYERS:
          qkv_in = _add_t(
              f"qkv_{layer_idx}",
              schema_fb.TensorType.FLOAT32,
              [1, t_len, (_H_Q + 2 * _H_GLOBAL) * d],
          )
          pos_in = _add_t(f"pos_{layer_idx}", schema_fb.TensorType.INT32, [t_len])
          q_gain = _add_t(
              f"q_gain_{layer_idx}",
              schema_fb.TensorType.FLOAT32,
              [d],
              buf_idx=_add_f32_const_buf(k_gains),
          )
          k_gain = _add_t(
              f"k_gain_{layer_idx}",
              schema_fb.TensorType.FLOAT32,
              [d],
              buf_idx=_add_f32_const_buf([1.0 / x for x in k_gains]),
          )
          q_t = _add_t(
              f"q_{layer_idx}",
              schema_fb.TensorType.FLOAT32,
              [1, _H_Q, t_len, d],
          )
          k_new = _add_t(
              f"k_new_{layer_idx}",
              schema_fb.TensorType.FLOAT32,
              [1, _H_GLOBAL, t_len, d],
          )
          v_raw = _add_t(
              f"v_raw_{layer_idx}",
              schema_fb.TensorType.FLOAT32,
              [1, _H_GLOBAL, t_len, d],
          )
          is_cache_only = (
              cache_only_last_layer
              and sig_key != "decode"
              and layer_idx == _GLOBAL_LAYERS[-1]
          )
          if is_cache_only or not fused:
            # Unfused: K and V come from their own composites. Nothing computes
            # the Q of a cache-only layer.
            operators.append(
                _make_composite_op(0, "odml.rope", [qkv_in, pos_in], [k_new])
            )
            operators.append(
                _make_composite_op(0, "odml.rms_norm", [qkv_in], [v_raw])
            )
            if not is_cache_only:
              operators.append(
                  _make_composite_op(0, "odml.rope", [qkv_in, pos_in], [q_t])
              )
          else:
            operators.append(
                _make_composite_op(
                    0,
                    "odml.qkv_norm_rope",
                    [qkv_in, pos_in, q_gain, k_gain],
                    [q_t, k_new, v_raw],
                    {
                        "num_heads": _H_Q,
                        "num_kv_heads": _H_GLOBAL,
                        "head_dim": d,
                    },
                )
            )

          if equalized and not skip_v_write_mul:
            inv_vals = (
                override_inv_const
                if override_inv_const is not None
                else [1.0 / x for x in m_v]
            )
            c_inv = _add_t(
                f"v_inv_{layer_idx}",
                schema_fb.TensorType.FLOAT32,
                inv_const_shape
                if inv_const_shape is not None
                else [len(inv_vals)],
                buf_idx=_add_f32_const_buf(inv_vals),
            )
            v_scaled = _add_t(
                f"v_scaled_{layer_idx}",
                schema_fb.TensorType.FLOAT32,
                [1, _H_GLOBAL, t_len, d],
            )
            takes_k = v_write_from_k or (
                cache_only_v_write_from_k and is_cache_only
            )
            v_source = k_new if takes_k else v_raw
            if (
                prefill_last_v_source != "own"
                and sig_key == prefill_key
                and layer_idx == _GLOBAL_LAYERS[-1]
            ):
              v_source = first_v[prefill_last_v_source]
            operators.append(_make_simple_op(1, [v_source, c_inv], [v_scaled]))
          else:
            v_scaled = v_raw
          if layer_idx == _GLOBAL_LAYERS[0]:
            first_v = {"first_raw": v_raw, "first_scaled": v_scaled}

          sc = (
              (wrong_eq_scale if wrong_eq_scale is not None else inv_127)
              if equalized
              else None
          )
          zp = 0 if equalized else None
          kv_t = (
              schema_fb.TensorType.INT8
              if equalized
              else schema_fb.TensorType.FLOAT32
          )
          k_in = _add_t(
              f"kv_cache_k_{layer_idx}_in",
              kv_t,
              [1, _H_GLOBAL, _DEFAULT_S, d],
              scale=sc,
              zp=zp,
          )
          v_in = _add_t(
              f"kv_cache_v_{layer_idx}_in",
              kv_t,
              [1, _H_GLOBAL, d, _DEFAULT_S],
              scale=sc,
              zp=zp,
          )
          k_out = _add_t(
              f"kv_cache_k_{layer_idx}_out",
              kv_t,
              [1, _H_GLOBAL, _DEFAULT_S, d],
              scale=sc,
              zp=zp,
          )
          v_out = _add_t(
              f"kv_cache_v_{layer_idx}_out",
              kv_t,
              [1, _H_GLOBAL, d, _DEFAULT_S],
              scale=sc,
              zp=zp,
          )
          sg_inputs.extend([k_in, v_in])
          sg_outputs.extend([k_out, v_out])
          sig_in_maps.append(_make_tmap(f"kv_cache_k_{layer_idx}", k_in))
          sig_in_maps.append(_make_tmap(f"kv_cache_v_{layer_idx}", v_in))
          sig_out_maps.append(_make_tmap(f"kv_cache_k_{layer_idx}", k_out))
          sig_out_maps.append(_make_tmap(f"kv_cache_v_{layer_idx}", v_out))

          upd_attrs: dict[str, Any] = {"cache_size": _DEFAULT_S, "head_size": d}
          if equalized:
            upd_attrs["scale_k"] = sc
            upd_attrs["scale_v"] = sc
          operators.append(
              _make_composite_op(
                  0,
                  "odml.cache_update",
                  [k_new, v_scaled, param_t, k_in, v_in, k_start, v_start],
                  [k_out, v_out],
                  upd_attrs,
              )
          )
          if is_cache_only:
            continue

          attn_out = _add_t(
              f"attn_out_{layer_idx}",
              schema_fb.TensorType.FLOAT32,
              [1, _H_Q, t_len, d],
          )
          sdpa_attrs: dict[str, Any] = {
              "k_ts_idx": 2,
              "v_ts_idx": 3,
              "is_causal": True,
          }
          if equalized:
            sdpa_attrs["scale_k"] = sc
            sdpa_attrs["scale_v"] = sc
          operators.append(
              _make_composite_op(
                  0,
                  "odml.sdpa_transposed",
                  [q_t, k_out, v_out, gmask, param_t],
                  [attn_out],
                  sdpa_attrs,
              )
          )

          if equalized and not skip_v_out_mul:
            out_vals = (
                override_out_const if override_out_const is not None else m_v
            )
            c_out = _add_t(
                f"v_out_{layer_idx}",
                schema_fb.TensorType.FLOAT32,
                out_const_shape
                if out_const_shape is not None
                else [len(out_vals)],
                buf_idx=_add_f32_const_buf(out_vals),
            )
            unscaled_out = _add_t(
                f"attn_unscaled_{layer_idx}",
                schema_fb.TensorType.FLOAT32,
                [1, _H_Q, t_len, d],
            )
            operators.append(_make_simple_op(1, [attn_out, c_out], [unscaled_out]))
            if add_extra_op and layer_idx == _GLOBAL_LAYERS[-1]:
              extra_out = _add_t(
                  "extra_add", schema_fb.TensorType.FLOAT32, [1, _H_Q, t_len, d]
              )
              operators.append(
                  _make_simple_op(2, [unscaled_out, unscaled_out], [extra_out])
              )

        if prefill_logits or sig_key == "decode":
          logits_t = _add_t("logits", schema_fb.TensorType.FLOAT32, [1, 1, 64])
          sg_outputs.append(logits_t)
          sig_out_maps.append(_make_tmap("logits", logits_t))

        sg = schema_fb.SubGraphT()
        sg.name = sig_key.encode("utf-8")
        sg.tensors = tensors
        sg.inputs = sg_inputs
        sg.outputs = sg_outputs
        sg.operators = operators
        sg_idx = len(model.subgraphs)
        model.subgraphs.append(sg)

        sig = schema_fb.SignatureDefT()
        sig.signatureKey = sig_key.encode("utf-8")
        sig.subgraphIndex = sg_idx
        sig.inputs = sig_in_maps
        sig.outputs = sig_out_maps
        model.signatureDefs.append(sig)
      return model, appended_payloads

    ref_model, ref_appended = _make_model(equalized=False)
    ref_path = _write_appended_tflite(
        ref_model,
        ref_appended,
        os.path.join(self._tmpdir, "eq_ref.tflite"),
    )
    eq_model, eq_appended = _make_model(equalized=True)
    eq_path = _write_appended_tflite(
        eq_model,
        eq_appended,
        os.path.join(self._tmpdir, "eq_model.tflite"),
    )
    return eq_path, ref_path, eq_json_path

  def test_equalized_conforming_inline_and_external_pass_with_reference(self):
    for inline in (True, False):
      eq_path, ref_path, eq_json = self._build_equalized_pair(
          inline_constants=inline
      )
      report = checker.inspect_kv_int8_export(
          model_path=eq_path,
          kv_scales_json=eq_json,
          expected_cache_length=_DEFAULT_S,
          reference_model_path=ref_path,
      )
      self.assertTrue(report.ok, report.format_report())
      self.assertTrue(report.equalized)
      for sig in report.signatures.values():
        self.assertEqual(sig.equalization_mul_op_count, 2 * len(_GLOBAL_LAYERS))
        self.assertTrue(sig.reference_op_sequence_identical)
        self.assertEqual(
            sig.total_op_count,
            (sig.reference_total_op_count or 0) + 2 * len(_GLOBAL_LAYERS),
        )

  def test_equalized_detects_missing_muls_wrong_constants_and_extra_ops(self):
    # Missing V-write MUL.
    eq_path, ref_path, eq_json = self._build_equalized_pair(
        skip_v_write_mul=True
    )
    rep = checker.inspect_kv_int8_export(
        model_path=eq_path, kv_scales_json=eq_json, reference_model_path=ref_path
    )
    self.assertFalse(rep.ok)
    self.assertTrue(
        any("expected MUL feeding odml.cache_update input[1]" in p for p in rep.problems),
        rep.problems,
    )

    # Missing V-output MUL.
    eq_path, ref_path, eq_json = self._build_equalized_pair(
        skip_v_out_mul=True
    )
    rep = checker.inspect_kv_int8_export(
        model_path=eq_path, kv_scales_json=eq_json, reference_model_path=ref_path
    )
    self.assertFalse(rep.ok)
    self.assertTrue(
        any("expected exactly 1 MUL on odml.sdpa_transposed output" in p for p in rep.problems),
        rep.problems,
    )

    # Inline constant mismatch & product != 1.
    eq_path, _, eq_json = self._build_equalized_pair(
        override_out_const=[9.0] * 16
    )
    rep = checker.inspect_kv_int8_export(
        model_path=eq_path, kv_scales_json=eq_json
    )
    self.assertFalse(rep.ok)
    self.assertTrue(
        any("inline constant differs from JSON" in p for p in rep.problems),
        rep.problems,
    )
    self.assertTrue(
        any("do not multiply to 1" in p for p in rep.problems),
        rep.problems,
    )

    # Non-1/127 INT8 scale in equalized mode.
    eq_path, _, eq_json = self._build_equalized_pair(wrong_eq_scale=0.05)
    rep = checker.inspect_kv_int8_export(
        model_path=eq_path, kv_scales_json=eq_json
    )
    self.assertFalse(rep.ok)
    self.assertTrue(
        any("scale mismatch" in p for p in rep.problems),
        rep.problems,
    )

    # Corrupted appended-buffer constant (Converter V2 offset/size storage) is
    # caught and fails both JSON-match and unit-product checks.
    eq_path, _, eq_json = self._build_equalized_pair(
        inline_constants=False, override_out_const=[9.0] * 16
    )
    rep = checker.inspect_kv_int8_export(
        model_path=eq_path, kv_scales_json=eq_json
    )
    self.assertFalse(rep.ok)
    self.assertTrue(
        any("appended constant differs from JSON" in p for p in rep.problems),
        rep.problems,
    )
    self.assertTrue(
        any("do not multiply to 1" in p for p in rep.problems),
        rep.problems,
    )

    # Extra non-equalization op breaks reference comparison.
    eq_path, ref_path, eq_json = self._build_equalized_pair(add_extra_op=True)
    rep = checker.inspect_kv_int8_export(
        model_path=eq_path, kv_scales_json=eq_json, reference_model_path=ref_path
    )
    self.assertFalse(rep.ok)
    self.assertTrue(
        any("ADD: 1 vs ref 0 (+1)" in p for p in rep.problems),
        rep.problems,
    )

  def test_truncated_appended_constant_reported_and_cli_exits_nonzero(self):
    eq_path, _, eq_json = self._build_equalized_pair(inline_constants=False)
    with open(eq_path, "rb") as f:
      raw = f.read()
    trunc_path = os.path.join(self._tmpdir, "eq_truncated.tflite")
    with open(trunc_path, "wb") as f:
      f.write(raw[:-1])

    rep = checker.inspect_kv_int8_export(
        model_path=trunc_path, kv_scales_json=eq_json
    )
    self.assertFalse(rep.ok)
    self.assertTrue(
        any("lies outside the model" in p for p in rep.problems),
        rep.problems,
    )

    fv = flags.FlagValues()
    holders = checker._define_cli_flags(flag_values=fv)  # pylint: disable=protected-access
    fv([
        "check_kv_int8_export",
        f"--model={trunc_path}",
        f"--kv_scales_json={eq_json}",
    ])
    orig_flags = dict(checker._CLI_FLAGS)  # pylint: disable=protected-access
    try:
      checker._CLI_FLAGS.clear()  # pylint: disable=protected-access
      checker._CLI_FLAGS.update(holders)  # pylint: disable=protected-access
      with self.assertRaises(SystemExit) as ctx:
        checker.main(["check_kv_int8_export"])
      self.assertNotEqual(ctx.exception.code, 0)
    finally:
      checker._CLI_FLAGS.clear()  # pylint: disable=protected-access
      checker._CLI_FLAGS.update(orig_flags)  # pylint: disable=protected-access

  def test_missing_kv_output_reports_problem_without_key_error(self):
    model = _build_synthetic_model(quantize_global=True)
    # Drop `kv_cache_k_2` from the decode signature's outputs while keeping it
    # in `sig_inputs`; previously triggered KeyError on sig_outputs[kv_name].
    decode_sig = model.signatureDefs[0]
    decode_sig.outputs = [
        tm
        for tm in decode_sig.outputs
        if tm.name.decode("utf-8") != "kv_cache_k_2"
    ]
    path = _write_tflite(model, os.path.join(self._tmpdir, "missing_out.tflite"))
    rep = checker.inspect_kv_int8_export(
        model_path=path, kv_scales_json=self._scales_json
    )
    self.assertFalse(rep.ok)
    self.assertTrue(
        any(
            "missing quantized KV signature tensor(s)" in p
            and "output kv_cache_k_2" in p
            for p in rep.problems
        ),
        rep.problems,
    )

  def test_multi_bucket_decode_signatures_and_counterpart_checks(self):
    # 1. Valid multi-bucket export with decode_cache_1024 + prefill_128_cache_1024
    # and decode_cache_4096 + prefill_128_cache_4096 (with dynamic-cache prime
    # sizes 1031 and 4099).
    multi_model = _build_synthetic_model(
        quantize_global=True,
        signatures=(
            ("decode_cache_1024", 1, True, 1031, True),
            ("prefill_128_cache_1024", 128, False, 1031, True),
            ("decode_cache_4096", 1, True, 4099, True),
            ("prefill_128_cache_4096", 128, False, 4099, True),
        ),
    )
    multi_path = _write_tflite(
        multi_model, os.path.join(self._tmpdir, "multi_bucket_ok.tflite")
    )
    rep_ok = checker.inspect_kv_int8_export(
        model_path=multi_path,
        kv_scales_json=self._scales_json,
        expected_cache_length=4099,
    )
    self.assertTrue(rep_ok.ok, rep_ok.format_report())
    self.assertCountEqual(
        rep_ok.signatures.keys(),
        [
            "decode_cache_1024",
            "prefill_128_cache_1024",
            "decode_cache_4096",
            "prefill_128_cache_4096",
        ],
    )

    # Single multi-bucket pair with expected_cache_length matching that bucket.
    single_bucket = _build_synthetic_model(
        quantize_global=True,
        signatures=(
            ("decode_cache_1024", 1, True, 1024, True),
            ("prefill_128_cache_1024", 128, False, 1024, True),
        ),
    )
    single_bucket_path = _write_tflite(
        single_bucket, os.path.join(self._tmpdir, "single_bucket_1024.tflite")
    )
    rep_single = checker.inspect_kv_int8_export(
        model_path=single_bucket_path,
        kv_scales_json=self._scales_json,
        expected_cache_length=1024,
    )
    self.assertTrue(rep_single.ok, rep_single.format_report())

    # 2. Broken decode_cache_1024 (float caches) + valid prefills MUST fail.
    broken_bucket_decode = _build_synthetic_model(
        quantize_global=True,
        signatures=(
            ("decode_cache_1024", 1, True, 1024, False),
            ("prefill_128_cache_1024", 128, False, 1024, True),
        ),
    )
    broken_bucket_path = _write_tflite(
        broken_bucket_decode,
        os.path.join(self._tmpdir, "broken_decode_bucket.tflite"),
    )
    rep_broken_bucket = checker.inspect_kv_int8_export(
        model_path=broken_bucket_path, kv_scales_json=self._scales_json
    )
    self.assertFalse(rep_broken_bucket.ok)
    self.assertTrue(
        any(
            "decode_cache_1024" in p and "expected INT8 tensor, got FLOAT32" in p
            for p in rep_broken_bucket.problems
        ),
        rep_broken_bucket.problems,
    )

    # Also verify broken standard `decode` + valid `prefill_1024` fails.
    broken_std_decode = _build_synthetic_model(
        quantize_global=True,
        signatures=(
            ("decode", 1, True, _DEFAULT_S, False),
            ("prefill_1024", 1024, False, _DEFAULT_S, True),
        ),
    )
    broken_std_path = _write_tflite(
        broken_std_decode, os.path.join(self._tmpdir, "broken_std_decode.tflite")
    )
    rep_broken_std = checker.inspect_kv_int8_export(
        model_path=broken_std_path, kv_scales_json=self._scales_json
    )
    self.assertFalse(rep_broken_std.ok)
    self.assertTrue(
        any(
            "decode input kv_cache_k_2" in p
            and "expected INT8 tensor, got FLOAT32" in p
            for p in rep_broken_std.problems
        ),
        rep_broken_std.problems,
    )

    # 3. Missing decode or missing prefill counterparts MUST fail.
    missing_decode = _build_synthetic_model(
        quantize_global=True,
        signatures=(("prefill_128_cache_1024", 128, False, 1024, True),),
    )
    missing_decode_path = _write_tflite(
        missing_decode, os.path.join(self._tmpdir, "missing_decode.tflite")
    )
    rep_no_dec = checker.inspect_kv_int8_export(
        model_path=missing_decode_path, kv_scales_json=self._scales_json
    )
    self.assertFalse(rep_no_dec.ok)
    self.assertTrue(
        any("Missing 'decode_cache_1024'" in p for p in rep_no_dec.problems),
        rep_no_dec.problems,
    )

    missing_prefill = _build_synthetic_model(
        quantize_global=True,
        signatures=(("decode", 1, True, _DEFAULT_S, True),),
    )
    missing_prefill_path = _write_tflite(
        missing_prefill, os.path.join(self._tmpdir, "missing_prefill.tflite")
    )
    rep_no_pre = checker.inspect_kv_int8_export(
        model_path=missing_prefill_path, kv_scales_json=self._scales_json
    )
    self.assertFalse(rep_no_pre.ok)
    self.assertTrue(
        any("Missing 'prefill*'" in p for p in rep_no_pre.problems),
        rep_no_pre.problems,
    )

  def test_plain_export_cache_update_swapped_scales_rejected(self):
    sk2, sv2 = _SCALES_BY_LAYER[2]
    model = _build_synthetic_model(
        quantize_global=True,
        cache_update_attr_overrides={"scale_k": sv2, "scale_v": sk2},
    )
    path = _write_tflite(
        model, os.path.join(self._tmpdir, "plain_swapped_cache_update.tflite")
    )
    rep = checker.inspect_kv_int8_export(
        model_path=path, kv_scales_json=self._scales_json
    )
    self.assertFalse(rep.ok)
    self.assertTrue(
        any(
            "odml.cache_update" in p and "matches opposite" in p
            for p in rep.problems
        ),
        rep.problems,
    )

  def test_plain_export_new_k_written_as_new_v_rejected(self):
    first = _GLOBAL_LAYERS[0]
    # The op sequence is the one of the reference, so the comparison alone
    # would pass.
    report = self._inspect(
        _build_synthetic_model(k_as_v={("decode", first)}),
        "k_as_v",
        reference_model_path=self._ref_tflite,
    )
    self.assertLen(report.problems, 1, report.problems)
    self.assertIn(f"decode layer {first}:", report.problems[0])
    self.assertIn(
        "one tensor as input[0] (new K) and as input[1] (new V)",
        report.problems[0],
    )
    self.assertTrue(report.signatures["decode"].reference_op_sequence_identical)

  def test_equalized_truncated_1_over_127_scale_rejected(self):
    # Matches kv_cache_quant.py: 0.007874 differs from float32(1/127) and must
    # be rejected consistently by both validators.
    eq_path, _, _ = self._build_equalized_pair(inline_constants=True)
    truncated_json = os.path.join(self._tmpdir, "eq_truncated_scale.json")
    with open(truncated_json, "w", encoding="utf-8") as f:
      json.dump(
          {
              "scales": {"2": [0.007874, 0.007874], "5": [0.007874, 0.007874]},
              "channel_scales": {
                  "2": {"k": [1.5] * 16, "v": [2.0] * 16},
                  "5": {"k": [1.25] * 16, "v": [3.0] * 16},
              },
          },
          f,
      )
    rep = checker.inspect_kv_int8_export(
        model_path=eq_path, kv_scales_json=truncated_json
    )
    self.assertFalse(rep.ok)
    self.assertTrue(
        any("float32(1/127)" in p for p in rep.problems),
        rep.problems,
    )

  def test_plain_export_without_prefill_logits(self):
    last = _GLOBAL_LAYERS[-1]
    # Without prefill logits the converter removes the attention of the last
    # layer from the prefill signature. The cache write stays.
    no_logits_ref = _write_tflite(
        _build_synthetic_model(
            quantize_global=False,
            prefill_logits=False,
            drop_sdpa={("prefill_1024", last)},
        ),
        os.path.join(self._tmpdir, "ref_no_logits.tflite"),
    )
    report = self._inspect(
        _build_synthetic_model(
            prefill_logits=False, drop_sdpa={("prefill_1024", last)}
        ),
        "no_logits",
        reference_model_path=no_logits_ref,
    )
    self.assertTrue(report.ok, report.format_report())
    decode = report.signatures["decode"]
    prefill = report.signatures["prefill_1024"]
    self.assertEqual(decode.cache_only_layers, [])
    self.assertEqual(decode.sdpa_transposed_op_count, 4)
    self.assertEqual(prefill.cache_only_layers, [last])
    self.assertEqual(prefill.cache_update_op_count, 4)
    self.assertEqual(prefill.sdpa_transposed_op_count, 1)
    for sig in (decode, prefill):
      self.assertTrue(sig.reference_op_sequence_identical)
    self.assertIn(
        "Cache write without attention (prefill without logits): layers"
        f" [{last}]",
        report.format_report(),
    )

    # The attention of the last layer may also be there, and is then checked.
    kept = self._inspect(
        _build_synthetic_model(prefill_logits=False), "no_logits_kept"
    )
    self.assertTrue(kept.ok, kept.format_report())
    self.assertEqual(kept.signatures["prefill_1024"].cache_only_layers, [])
    bad_kept = self._inspect(
        _build_synthetic_model(
            prefill_logits=False, sdpa_attr_overrides={"k_ts_idx": 3}
        ),
        "no_logits_bad_kept",
    )
    self.assertTrue(
        any(
            f"prefill_1024 layer {last} odml.sdpa_transposed: expected"
            " k_ts_idx==2" in p
            for p in bad_kept.problems
        ),
        bad_kept.problems,
    )

    def _problems(name: str, **kwargs: Any) -> list[str]:
      rep = self._inspect(_build_synthetic_model(**kwargs), name)
      self.assertFalse(rep.ok, rep.format_report())
      return rep.problems

    def _lacks_attention(problems: list[str], sig_key: str, layer: int) -> bool:
      return any(
          f"{sig_key} layer {layer}: expected exactly 1 odml.sdpa_transposed"
          in p
          and "found 0" in p
          for p in problems
      )

    # `decode` returns logits and needs the attention of every layer.
    decode_problems = _problems(
        "no_logits_decode",
        prefill_logits=False,
        drop_sdpa={("decode", last), ("prefill_1024", last)},
    )
    self.assertTrue(
        _lacks_attention(decode_problems, "decode", last), decode_problems
    )
    self.assertFalse(
        any(p.startswith("prefill_1024") for p in decode_problems),
        decode_problems,
    )
    # A prefill signature that returns logits needs it too.
    logits_problems = _problems(
        "logits_no_attention", drop_sdpa={("prefill_1024", last)}
    )
    self.assertTrue(
        _lacks_attention(logits_problems, "prefill_1024", last), logits_problems
    )
    # Only the last layer that owns a KV cache can be without attention.
    first = _GLOBAL_LAYERS[0]
    first_problems = _problems(
        "no_logits_first_layer",
        prefill_logits=False,
        drop_sdpa={("prefill_1024", first)},
    )
    self.assertTrue(
        _lacks_attention(first_problems, "prefill_1024", first), first_problems
    )
    # An attention that reads one cache tensor of the last layer is not absent.
    detached_problems = _problems(
        "no_logits_detached",
        prefill_logits=False,
        break_sdpa_cache_link_layer=last,
    )
    self.assertTrue(
        _lacks_attention(detached_problems, "prefill_1024", last),
        detached_problems,
    )

  def test_equalized_export_without_prefill_logits(self):
    last = _GLOBAL_LAYERS[-1]
    for inline in (True, False):
      eq_path, ref_path, eq_json = self._build_equalized_pair(
          inline_constants=inline, prefill_logits=False
      )
      report = checker.inspect_kv_int8_export(
          model_path=eq_path,
          kv_scales_json=eq_json,
          expected_cache_length=_DEFAULT_S,
          reference_model_path=ref_path,
      )
      self.assertTrue(report.ok, report.format_report())
      decode = report.signatures["decode"]
      prefill = report.signatures["prefill_1024"]
      self.assertEqual(decode.cache_only_layers, [])
      self.assertEqual(
          decode.equalization_mul_op_count, 2 * len(_GLOBAL_LAYERS)
      )
      # The cache-only layer has its V-write MUL and no V-output MUL, so the
      # reference lacks one MUL less.
      self.assertEqual(prefill.cache_only_layers, [last])
      self.assertEqual(
          prefill.equalization_mul_op_count, 2 * len(_GLOBAL_LAYERS) - 1
      )
      for sig in (decode, prefill):
        self.assertTrue(sig.reference_op_sequence_identical)
        self.assertEqual(
            sig.total_op_count,
            (sig.reference_total_op_count or 0) + sig.equalization_mul_op_count,
        )

    # The V-write MUL of the cache-only layer is checked against the JSON.
    eq_path, _, eq_json = self._build_equalized_pair(
        prefill_logits=False, override_inv_const=[9.0] * 16
    )
    rep = checker.inspect_kv_int8_export(
        model_path=eq_path, kv_scales_json=eq_json
    )
    self.assertTrue(
        any(
            f"prefill_1024 layer {last} V-write MUL constant (1/m_v)" in p
            and "differs from JSON" in p
            for p in rep.problems
        ),
        rep.problems,
    )
    # It must be there.
    eq_path, _, eq_json = self._build_equalized_pair(
        prefill_logits=False, skip_v_write_mul=True
    )
    rep = checker.inspect_kv_int8_export(
        model_path=eq_path, kv_scales_json=eq_json
    )
    self.assertTrue(
        any(
            f"prefill_1024 layer {last}: expected MUL feeding"
            " odml.cache_update input[1]" in p
            for p in rep.problems
        ),
        rep.problems,
    )

    # The last layer can stay fused, with its attention. Its V is then
    # output 2 of `odml.qkv_norm_rope`, as in every fused layer.
    eq_path, ref_path, eq_json = self._build_equalized_pair(
        prefill_logits=False, cache_only_last_layer=False
    )
    rep = checker.inspect_kv_int8_export(
        model_path=eq_path,
        kv_scales_json=eq_json,
        reference_model_path=ref_path,
    )
    self.assertTrue(rep.ok, rep.format_report())
    self.assertEqual(rep.signatures["prefill_1024"].cache_only_layers, [])
    self.assertEqual(
        rep.signatures["prefill_1024"].equalization_mul_op_count,
        2 * len(_GLOBAL_LAYERS),
    )
    eq_path, _, eq_json = self._build_equalized_pair(
        prefill_logits=False, cache_only_last_layer=False, v_write_from_k=True
    )
    rep = checker.inspect_kv_int8_export(
        model_path=eq_path, kv_scales_json=eq_json
    )
    self.assertTrue(
        any(
            f"prefill_1024 layer {last}: MUL" in p
            and "does not take odml.qkv_norm_rope output[2]" in p
            for p in rep.problems
        ),
        rep.problems,
    )

    # In the unfused last layer K comes from `odml.rope`, and its V-write MUL
    # must not take it either. The op sequence is the one of the reference, so
    # the comparison alone would pass.
    eq_path, ref_path, eq_json = self._build_equalized_pair(
        prefill_logits=False, cache_only_v_write_from_k=True
    )
    rep = checker.inspect_kv_int8_export(
        model_path=eq_path,
        kv_scales_json=eq_json,
        reference_model_path=ref_path,
    )
    self.assertLen(rep.problems, 1, rep.problems)
    self.assertIn(f"prefill_1024 layer {last}: MUL", rep.problems[0])
    self.assertIn("takes the tensor of input[0] (new K)", rep.problems[0])
    self.assertTrue(
        rep.signatures["prefill_1024"].reference_op_sequence_identical
    )

    # A reference with prefill logits has another prefill graph, and the
    # comparison reports it.
    eq_path, _, eq_json = self._build_equalized_pair(prefill_logits=False)
    no_logits_path = os.path.join(self._tmpdir, "eq_no_logits.tflite")
    shutil.copyfile(eq_path, no_logits_path)
    _, logits_ref_path, _ = self._build_equalized_pair()
    rep = checker.inspect_kv_int8_export(
        model_path=no_logits_path,
        kv_scales_json=eq_json,
        reference_model_path=logits_ref_path,
    )
    self.assertFalse(rep.ok)
    self.assertTrue(rep.signatures["decode"].reference_op_sequence_identical)
    self.assertFalse(
        rep.signatures["prefill_1024"].reference_op_sequence_identical
    )

  def test_equalized_fused_layer_writes_the_v_of_its_own_qkv_norm_rope(self):
    first, last = _GLOBAL_LAYERS[0], _GLOBAL_LAYERS[-1]

    def _other_layer_v(problem: str) -> bool:
      return (
          f"prefill_1024 layer {last}: MUL" in problem
          and "does not take odml.qkv_norm_rope output[2] of the op" in problem
          and "that produces input[0] (new K)" in problem
      )

    # Without prefill logits the last layer can stay fused: its K is output 1
    # of an `odml.qkv_norm_rope`, and its V-write MUL must scale output 2 of
    # that op. Here it scales the V that the first layer writes. The constant
    # is the right one and the op sequence is the one of the reference, so
    # those two checks alone would pass, while decode would read the values of
    # the first layer from the cache of the last.
    eq_path, ref_path, eq_json = self._build_equalized_pair(
        prefill_logits=False,
        cache_only_last_layer=False,
        prefill_last_v_source="first_scaled",
    )
    rep = checker.inspect_kv_int8_export(
        model_path=eq_path,
        kv_scales_json=eq_json,
        expected_cache_length=_DEFAULT_S,
        reference_model_path=ref_path,
    )
    self.assertLen(rep.problems, 1, rep.problems)
    self.assertTrue(_other_layer_v(rep.problems[0]), rep.problems)
    prefill = rep.signatures["prefill_1024"]
    self.assertEqual(prefill.cache_only_layers, [])
    self.assertTrue(prefill.reference_op_sequence_identical)
    self.assertEqual(prefill.equalization_mul_op_count, 2 * len(_GLOBAL_LAYERS))

    # Output 2 of the `odml.qkv_norm_rope` of the first layer is no better.
    # The first layer then has two MULs on its V too.
    eq_path, ref_path, eq_json = self._build_equalized_pair(
        prefill_logits=False,
        cache_only_last_layer=False,
        prefill_last_v_source="first_raw",
    )
    rep = checker.inspect_kv_int8_export(
        model_path=eq_path,
        kv_scales_json=eq_json,
        expected_cache_length=_DEFAULT_S,
        reference_model_path=ref_path,
    )
    self.assertLen(rep.problems, 2, rep.problems)
    self.assertLen(
        [p for p in rep.problems if _other_layer_v(p)], 1, rep.problems
    )
    self.assertTrue(
        any(
            f"prefill_1024 layer {first}: expected exactly 1 MUL consuming"
            " odml.qkv_norm_rope output[2], found 2" in p
            for p in rep.problems
        ),
        rep.problems,
    )

    # A prefill signature with logits has no unfused layer, and the same
    # wiring is refused there too.
    eq_path, ref_path, eq_json = self._build_equalized_pair(
        prefill_last_v_source="first_scaled"
    )
    rep = checker.inspect_kv_int8_export(
        model_path=eq_path,
        kv_scales_json=eq_json,
        reference_model_path=ref_path,
    )
    self.assertLen(rep.problems, 1, rep.problems)
    self.assertTrue(_other_layer_v(rep.problems[0]), rep.problems)

    # The cache-only last layer is not fused: its K comes from `odml.rope`,
    # and no `odml.qkv_norm_rope` names its V. It still passes, as does a
    # fused last layer that writes its own V.
    for cache_only in (True, False):
      eq_path, ref_path, eq_json = self._build_equalized_pair(
          prefill_logits=False, cache_only_last_layer=cache_only
      )
      rep = checker.inspect_kv_int8_export(
          model_path=eq_path,
          kv_scales_json=eq_json,
          expected_cache_length=_DEFAULT_S,
          reference_model_path=ref_path,
      )
      self.assertTrue(rep.ok, rep.format_report())
      self.assertEqual(
          rep.signatures["prefill_1024"].cache_only_layers,
          [last] if cache_only else [],
      )

  def test_equalized_export_without_qkv_norm_rope(self):
    last = _GLOBAL_LAYERS[-1]

    def _inspect_pair(**kwargs: Any):
      eq_path, ref_path, eq_json = self._build_equalized_pair(
          fused=False, **kwargs
      )
      return checker.inspect_kv_int8_export(
          model_path=eq_path,
          kv_scales_json=eq_json,
          expected_cache_length=_DEFAULT_S,
          reference_model_path=ref_path,
      )

    # An export with `use_qkv_norm_rope_composite=False` has no
    # `odml.qkv_norm_rope`: no K names the V of its layer, and the constant
    # operand of each V-write MUL is checked as it is. That holds with prefill
    # logits, and without them for a last layer with and without attention.
    for kwargs, cache_only_layers in (
        ({}, []),
        ({"prefill_logits": False, "cache_only_last_layer": False}, []),
        ({"prefill_logits": False}, [last]),
    ):
      for inline in (True, False):
        rep = _inspect_pair(inline_constants=inline, **kwargs)
        self.assertTrue(rep.ok, rep.format_report())
        self.assertEqual(rep.signatures["decode"].cache_only_layers, [])
        self.assertEqual(
            rep.signatures["decode"].equalization_mul_op_count,
            2 * len(_GLOBAL_LAYERS),
        )
        prefill = rep.signatures["prefill_1024"]
        self.assertEqual(prefill.cache_only_layers, cache_only_layers)
        self.assertEqual(
            prefill.equalization_mul_op_count,
            2 * len(_GLOBAL_LAYERS) - len(cache_only_layers),
        )
        for sig in rep.signatures.values():
          self.assertTrue(sig.reference_op_sequence_identical)

    # The constants are checked there like everywhere else.
    rep = _inspect_pair(override_inv_const=[9.0] * 16)
    self.assertLen(rep.problems, 4 * len(_GLOBAL_LAYERS), rep.problems)
    for sig_key in ("decode", "prefill_1024"):
      for layer in _GLOBAL_LAYERS:
        self.assertLen(
            [
                p
                for p in rep.problems
                if f"{sig_key} layer {layer} V-write MUL constant (1/m_v)" in p
                and "differs from JSON" in p
            ],
            1,
            rep.problems,
        )
        self.assertLen(
            [
                p
                for p in rep.problems
                if f"{sig_key} layer {layer}: inline V equalization constants"
                " do not multiply to 1" in p
            ],
            1,
            rep.problems,
        )

    # A V-write MUL must not take the new K, the output of `odml.rope`. The op
    # sequence is the one of the reference.
    for kwargs in (
        {},
        {"prefill_logits": False, "cache_only_last_layer": False},
    ):
      rep = _inspect_pair(v_write_from_k=True, **kwargs)
      self.assertLen(rep.problems, 2 * len(_GLOBAL_LAYERS), rep.problems)
      for sig_key in ("decode", "prefill_1024"):
        for layer in _GLOBAL_LAYERS:
          self.assertLen(
              [
                  p
                  for p in rep.problems
                  if f"{sig_key} layer {layer}: MUL" in p
                  and "takes the tensor of input[0] (new K)" in p
              ],
              1,
              rep.problems,
          )
      for sig in rep.signatures.values():
        self.assertTrue(sig.reference_op_sequence_identical)

  def test_equalized_gains_are_one_per_channel_of_the_cache_head(self):
    last = _GLOBAL_LAYERS[-1]
    d = 16

    def _inspect_pair(**kwargs: Any):
      eq_path, ref_path, eq_json = self._build_equalized_pair(**kwargs)
      return checker.inspect_kv_int8_export(
          model_path=eq_path,
          kv_scales_json=eq_json,
          expected_cache_length=_DEFAULT_S,
          reference_model_path=ref_path,
      )

    def _wrong_shape(problem: str, label: str, shape: list[int]) -> bool:
      return (
          f"{label}: expected a per-channel vector with trailing dimension"
          f" D={d} and only singleton leading dimensions" in problem
          and f"got shape {tuple(shape)}" in problem
      )

    # A prefill of D tokens with D channels: a `[D, 1]` constant has the D
    # values of the JSON, and broadcasts over `[1, H, D, D]` along the token
    # axis. It then scales each token instead of each channel.
    for inline in (True, False):
      rep = _inspect_pair(
          inline_constants=inline, prefill_len=d, inv_const_shape=[d, 1]
      )
      self.assertLen(rep.problems, 2 * len(_GLOBAL_LAYERS), rep.problems)
      for sig_key in ("decode", f"prefill_{d}"):
        for layer in _GLOBAL_LAYERS:
          label = f"{sig_key} layer {layer} V-write MUL constant (1/m_v)"
          self.assertLen(
              [p for p in rep.problems if _wrong_shape(p, label, [d, 1])],
              1,
              rep.problems,
          )
      for sig in rep.signatures.values():
        self.assertTrue(sig.reference_op_sequence_identical)

    # The same holds for the constant of the V-output MUL.
    rep = _inspect_pair(prefill_len=d, out_const_shape=[d, 1])
    self.assertLen(rep.problems, 2 * len(_GLOBAL_LAYERS), rep.problems)
    for sig_key in ("decode", f"prefill_{d}"):
      for layer in _GLOBAL_LAYERS:
        label = f"{sig_key} layer {layer} V-output MUL constant (m_v)"
        self.assertLen(
            [p for p in rep.problems if _wrong_shape(p, label, [d, 1])],
            1,
            rep.problems,
        )

    # The cache-only layer has no V-output MUL, so its V-write constant is the
    # only one that can show the wrong axis.
    rep = _inspect_pair(
        prefill_logits=False, prefill_len=d, inv_const_shape=[d, 1]
    )
    self.assertEqual(rep.signatures[f"prefill_{d}"].cache_only_layers, [last])
    self.assertLen(
        [
            p
            for p in rep.problems
            if _wrong_shape(
                p,
                f"prefill_{d} layer {last} V-write MUL constant (1/m_v)",
                [d, 1],
            )
        ],
        1,
        rep.problems,
    )

    # Other shapes that do not keep the channels on the last axis are refused
    # as well, and so is a scalar.
    for shape in ([1, d, 1], [1, 1, d, 1], [2, d // 2], [d // 2, 2], []):
      rep = _inspect_pair(prefill_len=d, inv_const_shape=shape)
      self.assertLen(
          [
              p
              for p in rep.problems
              if _wrong_shape(
                  p, f"decode layer {last} V-write MUL constant (1/m_v)", shape
              )
          ],
          1,
          rep.problems,
      )

    # Leading dimensions of 1 keep the last axis, and pass.
    for shape in ([d], [1, d], [1, 1, 1, d]):
      rep = _inspect_pair(
          prefill_len=d, inv_const_shape=shape, out_const_shape=shape
      )
      self.assertTrue(rep.ok, rep.format_report())

    # One gain for a head of 16 channels: the JSON vector and both constants
    # have one element, the bytes match and the product is 1, and one value
    # would scale every channel.
    rep = _inspect_pair(scale_len=1)
    self.assertFalse(rep.ok, rep.format_report())
    for sig_key in ("decode", "prefill_1024"):
      for layer in _GLOBAL_LAYERS:
        for name in ("k", "v"):
          self.assertLen(
              [
                  p
                  for p in rep.problems
                  if f"{sig_key} layer {layer}: channel_scales '{name}' has 1"
                  f" elements, expected the cache head dimension D={d}" in p
              ],
              1,
              rep.problems,
          )
        for label in (
            "V-write MUL constant (1/m_v)",
            "V-output MUL constant (m_v)",
        ):
          self.assertLen(
              [
                  p
                  for p in rep.problems
                  if _wrong_shape(p, f"{sig_key} layer {layer} {label}", [1])
              ],
              1,
              rep.problems,
          )
    self.assertLen(rep.problems, 4 * 2 * len(_GLOBAL_LAYERS), rep.problems)

    # A JSON vector of another length than D is refused when the constants
    # have D elements too.
    for scale_len in (d // 2, 2 * d):
      rep = _inspect_pair(
          scale_len=scale_len, inv_const_shape=[d], out_const_shape=[d]
      )
      self.assertTrue(
          any(
              f"decode layer {last}: channel_scales 'v' has {scale_len}"
              f" elements, expected the cache head dimension D={d}" in p
              for p in rep.problems
          ),
          rep.problems,
      )


if __name__ == "__main__":
  absltest.main()
