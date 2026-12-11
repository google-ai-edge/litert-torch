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
"""Wheel-friendly LiteRT parity, compatibility, bundle, and fixture helpers."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
import io
import json
import math
import os
import struct
import subprocess
from typing import Any
import wave
import zlib

import numpy as np
import torch
from torch import nn

from litert_lm_builder import litertlm_peek

from ai_edge_litert import compiled_model as compiled_model_lib

from ai_edge_litert import schema_py_generated as schema_fb

_PNG_SIGNATURE = b'\x89PNG\r\n\x1a\n'
_MAX_PNG_PIXELS = 64_000_000

_DEFAULT_FORBIDDEN_GPU_OPS: tuple[tuple[int, str], ...] = (
    (schema_fb.BuiltinOperator.BROADCAST_TO, 'BROADCAST_TO'),
    (schema_fb.BuiltinOperator.GATHER_ND, 'GATHER_ND'),
)


def run_tflite_signature(
    model_or_path: str | Any,
    inputs: Mapping[str, np.ndarray],
    *,
    signature_name: str = 'serving_default',
    reshape_outputs: bool = True,
) -> dict[str, np.ndarray]:
  """Runs a LiteRT `CompiledModel` signature by exact input/output tensor names.

  Args:
    model_or_path: Path to a `.tflite` flatbuffer or an already-loaded
      `CompiledModel` instance.
    inputs: Mapping from signature input tensor name to NumPy array.
    signature_name: Signature key to execute (defaults to `'serving_default'`).
    reshape_outputs: When True (default), reshapes each output array to its
      reported tensor shape; when False, returns flat 1D buffers.

  Returns:
    Mapping from signature output tensor name to NumPy output array.

  Raises:
    KeyError: If `signature_name` or a required input tensor name is missing.
    ValueError: If an input array's dtype does not match the model signature or
      if resizing a static input dimension fails.
  """
  owns_model = isinstance(model_or_path, str)
  cm = (
      compiled_model_lib.CompiledModel.from_file(model_or_path)
      if owns_model
      else model_or_path
  )
  in_map: dict[str, Any] = {}
  out_map: dict[str, Any] = {}
  try:
    sig_list = cm.get_signature_list()
    if signature_name not in sig_list:
      raise KeyError(
          f'Signature {signature_name!r} not found; available signatures: '
          f'{sorted(sig_list.keys())}.'
      )
    sig_info = sig_list[signature_name]

    # Validate dtypes and settle dynamic shapes before allocating buffers:
    # `create_input_buffer_by_name` sizes each buffer from the current compiled
    # layout, so every resize must happen first (mirrors
    # `litert_torch/model.py`).
    input_details = cm.get_input_tensor_details(signature_name)
    arrays: dict[str, np.ndarray] = {}
    for name in sig_info['inputs']:
      if name not in inputs:
        raise KeyError(
            f'Missing required input {name!r} for signature {signature_name!r}.'
        )
      array = np.ascontiguousarray(inputs[name])
      expected = input_details[name]
      expected_dtype = np.dtype(expected['dtype'])
      if array.dtype != expected_dtype:
        raise ValueError(
            f'Input {name!r} for signature {signature_name!r} has dtype '
            f'{array.dtype}, expected {expected_dtype}.'
        )
      arrays[name] = array
      if tuple(array.shape) != tuple(expected['shape']):
        cm.resize_input_tensor_by_name(
            signature_name, name, array.shape, strict=True
        )

    for name, array in arrays.items():
      buf = cm.create_input_buffer_by_name(signature_name, name)
      in_map[name] = buf
      buf.write(array)

    for name in sig_info['outputs']:
      out_map[name] = cm.create_output_buffer_by_name(signature_name, name)

    cm.run_by_name(signature_name, in_map, out_map)

    outputs: dict[str, np.ndarray] = {}
    for name, buf in out_map.items():
      details = buf.get_tensor_details()
      shape = tuple(int(dim) for dim in details['shape'])
      dtype = np.dtype(details['dtype'])
      num_elements = int(np.prod(shape))
      arr = buf.read(num_elements, dtype)
      outputs[name] = arr.reshape(shape) if reshape_outputs else arr
    return outputs
  finally:
    for buf in in_map.values():
      buf.destroy()
    for buf in out_map.values():
      buf.destroy()
    if owns_model:
      cm.close()


def assert_tflite_parity(
    tflite_path: str,
    torch_module: nn.Module,
    inputs: Mapping[str, np.ndarray | torch.Tensor],
    *,
    signature_name: str = 'serving_default',
    atol: float = 1e-4,
    rtol: float = 1e-4,
    output_names: Sequence[str] | None = None,
) -> dict[str, np.ndarray]:
  """Asserts numerical parity between a PyTorch module and an exported TFLite.

  Args:
    tflite_path: Path to the exported `.tflite` model.
    torch_module: Reference PyTorch module evaluated under `torch.no_grad()`.
    inputs: Keyword inputs mapping name -> `np.ndarray` or `torch.Tensor`.
    signature_name: TFLite signature name to run.
    atol: Absolute tolerance passed to `np.testing.assert_allclose`.
    rtol: Relative tolerance passed to `np.testing.assert_allclose`.
    output_names: Optional ordered output names used when `torch_module` returns
      a single tensor or tuple/list rather than a dictionary.

  Returns:
    The dictionary of NumPy arrays produced by the TFLite model.

  Raises:
    AssertionError: If output keys, shapes, or numerical values diverge beyond
      `(atol, rtol)`.
  """
  torch_kwargs: dict[str, torch.Tensor] = {}
  np_inputs: dict[str, np.ndarray] = {}
  for name, val in inputs.items():
    if isinstance(val, torch.Tensor):
      t_cpu = val.detach().cpu()
      torch_kwargs[name] = t_cpu
      np_inputs[name] = t_cpu.numpy()
    else:
      arr = np.asarray(val)
      np_inputs[name] = arr
      torch_kwargs[name] = torch.from_numpy(arr)

  torch_module.eval()
  with torch.no_grad():
    pt_raw = torch_module(**torch_kwargs)

  tfl_out = run_tflite_signature(
      tflite_path, np_inputs, signature_name=signature_name
  )

  if isinstance(pt_raw, Mapping):
    pt_out = {
        k: (
            v.detach().cpu().numpy()
            if isinstance(v, torch.Tensor)
            else np.asarray(v)
        )
        for k, v in pt_raw.items()
    }
  elif isinstance(pt_raw, (tuple, list)):
    names = list(output_names) if output_names is not None else list(tfl_out)
    if len(names) != len(pt_raw):
      raise AssertionError(
          f'Output count mismatch: PyTorch returned {len(pt_raw)} outputs, '
          f'expected {len(names)} ({names}).'
      )
    pt_out = {
        k: (
            v.detach().cpu().numpy()
            if isinstance(v, torch.Tensor)
            else np.asarray(v)
        )
        for k, v in zip(names, pt_raw)
    }
  else:
    names = list(output_names) if output_names is not None else list(tfl_out)
    if len(names) != 1:
      raise AssertionError(
          f'Single PyTorch output cannot match {len(names)} TFLite outputs: '
          f'{names}.'
      )
    val = (
        pt_raw.detach().cpu().numpy()
        if isinstance(pt_raw, torch.Tensor)
        else np.asarray(pt_raw)
    )
    pt_out = {names[0]: val}

  if set(pt_out.keys()) != set(tfl_out.keys()):
    raise AssertionError(
        f'Output keys mismatch: PyTorch={sorted(pt_out.keys())}, '
        f'TFLite={sorted(tfl_out.keys())}.'
    )

  for key in sorted(pt_out.keys()):
    np.testing.assert_allclose(
        tfl_out[key],
        pt_out[key],
        atol=atol,
        rtol=rtol,
        err_msg=f'Numerical mismatch for output {key!r} ({signature_name!r})',
    )
  return tfl_out


def assert_gpu_compatible_tflite(
    tflite_path: str,
    *,
    max_rank: int = 4,
    forbidden_ops: Collection[int | str] | None = None,
    forbid_same_transpose_conv: bool = False,
    forbid_dynamic_embedding_lookup: bool = False,
) -> None:
  """Asserts a TFLite model has no high-rank tensors or forbidden GPU ops.

  By default rejects any tensor with rank `> 4` and any `BROADCAST_TO` or
  `GATHER_ND` builtin operator across all subgraphs.

  Args:
    tflite_path: Path to the `.tflite` flatbuffer file.
    max_rank: Maximum allowed tensor rank (defaults to `4`).
    forbidden_ops: Optional collection of `schema_fb.BuiltinOperator` enum codes
      or attribute names (e.g., `'BROADCAST_TO'`) to forbid. Defaults to
      `(BROADCAST_TO, GATHER_ND)`.
    forbid_same_transpose_conv: When True, rejects `TRANSPOSE_CONV` operators
      using `Padding.SAME` (which cause shape/phase shifts on ML Drift GPU).
    forbid_dynamic_embedding_lookup: When True, rejects `EMBEDDING_LOOKUP`
      operators whose table input is not backed by a constant buffer.

  Raises:
    ValueError: If `forbidden_ops` contains an unknown operator name.
    AssertionError: If a tensor exceeds `max_rank` or a forbidden op/pattern is
      present.
  """
  with open(tflite_path, 'rb') as f:
    buf = f.read()
  model = schema_fb.Model.GetRootAsModel(buf, 0)
  if forbidden_ops is None:
    forbidden_map = dict(_DEFAULT_FORBIDDEN_GPU_OPS)
  else:
    forbidden_map: dict[int, str] = {}
    for entry in forbidden_ops:
      if isinstance(entry, str):
        code = getattr(schema_fb.BuiltinOperator, entry, None)
        if not isinstance(code, int):
          raise ValueError(f'Unknown BuiltinOperator name: {entry!r}')
        forbidden_map[int(code)] = entry
      else:
        forbidden_map[int(entry)] = str(entry)

  for sg_idx in range(model.SubgraphsLength()):
    sg = model.Subgraphs(sg_idx)
    for t_idx in range(sg.TensorsLength()):
      tensor = sg.Tensors(t_idx)
      if tensor.ShapeLength() > max_rank:
        raise AssertionError(
            f'Tensor {tensor.Name()!r} in subgraph[{sg_idx}] has rank '
            f'{tensor.ShapeLength()} > {max_rank} in {tflite_path}.'
        )
    for op_idx in range(sg.OperatorsLength()):
      op = sg.Operators(op_idx)
      oc = model.OperatorCodes(op.OpcodeIndex())
      code = max(oc.BuiltinCode(), oc.DeprecatedBuiltinCode())
      if code in forbidden_map:
        raise AssertionError(
            f'Forbidden GPU op {forbidden_map[code]} (code={code}) in '
            f'subgraph[{sg_idx}] of {tflite_path}.'
        )
      if (
          forbid_dynamic_embedding_lookup
          and code == schema_fb.BuiltinOperator.EMBEDDING_LOOKUP
      ):
        value_tensor = sg.Tensors(op.Inputs(1))
        value_buf = model.Buffers(value_tensor.Buffer())
        if value_buf.DataLength() == 0:
          raise AssertionError(
              f'EMBEDDING_LOOKUP op[{op_idx}] in subgraph[{sg_idx}] of '
              f'{tflite_path} has non-constant table {value_tensor.Name()!r}; '
              'ML Drift GPU requires constant EMBEDDING_LOOKUP weights.'
          )
      if (
          forbid_same_transpose_conv
          and code == schema_fb.BuiltinOperator.TRANSPOSE_CONV
      ):
        opts = schema_fb.TransposeConvOptions()
        opts.Init(op.BuiltinOptions().Bytes, op.BuiltinOptions().Pos)
        if opts.Padding() == schema_fb.Padding.SAME:
          raise AssertionError(
              f'TRANSPOSE_CONV op[{op_idx}] in subgraph[{sg_idx}] of '
              f'{tflite_path} uses Padding.SAME; export with VALID + slice.'
          )


def inspect_litertlm_bundle(
    litertlm_path: str,
    *,
    dump_files_dir: str | None = None,
) -> str:
  """Inspects a `.litertlm` bundle via `litertlm_peek` and returns text."""
  out = io.StringIO()
  litertlm_peek.peek_litertlm_file(litertlm_path, dump_files_dir, out)
  return out.getvalue()


def write_tiny_wordlevel_tokenizer(
    model_dir: str,
    *,
    vocab_size: int = 64,
    base_tokens: Mapping[str, int] | None = None,
    special_tokens: Collection[str] | None = None,
    unk_token: str = '<unk>',
    filename: str = 'tokenizer.json',
) -> str:
  """Writes a minimal HuggingFace WordLevel `tokenizer.json` for tests.

  Args:
    model_dir: Directory where `filename` will be created.
    vocab_size: Total vocabulary size (filled with `tok_<id>` placeholders).
    base_tokens: Optional explicit `token -> id` entries to include.
    special_tokens: Optional token strings to mark in `added_tokens`. When
      `None`, marks any token starting with `'<'` as special.
    unk_token: Unknown token string (automatically assigned ID 0 if absent).
    filename: Output JSON filename inside `model_dir`.

  Returns:
    Path to the written tokenizer JSON file.
  """
  os.makedirs(model_dir, exist_ok=True)
  if base_tokens is not None:
    vocab: dict[str, int] = dict(base_tokens)
  else:
    vocab = {
        unk_token: 0,
        '<s>': 1,
        '</s>': 2,
        'hello': 3,
        'world': 4,
    }
  used_ids = set(vocab.values())
  if unk_token not in vocab:
    unk_id = 0
    while unk_id in used_ids:
      unk_id += 1
    vocab[unk_token] = unk_id
    used_ids.add(unk_id)

  for idx in range(vocab_size):
    if idx not in used_ids:
      vocab[f'tok_{idx}'] = idx
      used_ids.add(idx)

  special_set = (
      set(special_tokens)
      if special_tokens is not None
      else {tok for tok in vocab if tok.startswith('<')}
  )
  added_tokens = [
      {
          'id': tid,
          'content': tok,
          'single_word': False,
          'lstrip': False,
          'rstrip': False,
          'normalized': False,
          'special': True,
      }
      for tok, tid in sorted(vocab.items(), key=lambda kv: kv[1])
      if tok in special_set
  ]
  payload = {
      'version': '1.0',
      'truncation': None,
      'padding': None,
      'added_tokens': added_tokens,
      'normalizer': None,
      'pre_tokenizer': {'type': 'WhitespaceSplit'},
      'post_processor': None,
      'decoder': None,
      'model': {
          'type': 'WordLevel',
          'vocab': vocab,
          'unk_token': unk_token,
      },
  }
  out_path = os.path.join(model_dir, filename)
  with open(out_path, 'w', encoding='utf-8') as f:
    json.dump(payload, f)
  return out_path


def write_test_wav(
    path: str,
    *,
    sample_rate_hz: int = 16000,
    num_samples: int = 1600,
    frequency_hz: float = 440.0,
    amplitude: float = 0.5,
) -> str:
  """Writes a valid 16-bit mono PCM WAV file containing a sine wave."""
  if parent_dir := os.path.dirname(path):
    os.makedirs(parent_dir, exist_ok=True)
  frames = bytearray()
  for i in range(num_samples):
    sample = amplitude * math.sin(
        2.0 * math.pi * frequency_hz * i / sample_rate_hz
    )
    pcm16 = max(-32768, min(32767, int(round(sample * 32767.0))))
    frames.extend(struct.pack('<h', pcm16))
  with wave.open(path, 'wb') as wf:
    wf.setnchannels(1)
    wf.setsampwidth(2)
    wf.setframerate(sample_rate_hz)
    wf.writeframes(bytes(frames))
  return path


def assert_valid_non_zero_wav(
    wav_path: str,
    *,
    expected_sample_rate_hz: int | None = None,
    expected_channels: int = 1,
    expected_sample_width: int = 2,
    min_frames: int = 1,
) -> tuple[int, int]:
  """Asserts `wav_path` is a valid PCM WAV with non-zero, non-constant audio.

  Args:
    wav_path: Path to the WAV file to inspect.
    expected_sample_rate_hz: Optional expected sample rate in Hz.
    expected_channels: Expected channel count (default `1`).
    expected_sample_width: Expected sample width in bytes (default `2`, int16).
    min_frames: Minimum required frame count (default `1`).

  Returns:
    Tuple `(sample_rate_hz, num_frames)`.

  Raises:
    AssertionError: If the file is missing, header fields mismatch, or samples
      are silent or constant.
  """
  if not os.path.isfile(wav_path):
    raise AssertionError(f'Missing WAV file: {wav_path}')
  with wave.open(wav_path, 'rb') as wf:
    channels = wf.getnchannels()
    sampwidth = wf.getsampwidth()
    sample_rate = wf.getframerate()
    nframes = wf.getnframes()
    if channels != expected_channels:
      raise AssertionError(
          f'Expected {expected_channels} channels in {wav_path}, got {channels}'
      )
    if sampwidth != expected_sample_width:
      raise AssertionError(
          f'Expected sample width {expected_sample_width} in {wav_path}, '
          f'got {sampwidth}'
      )
    if (
        expected_sample_rate_hz is not None
        and sample_rate != expected_sample_rate_hz
    ):
      raise AssertionError(
          f'Expected sample rate {expected_sample_rate_hz} Hz in {wav_path}, '
          f'got {sample_rate} Hz'
      )
    if nframes < min_frames:
      raise AssertionError(
          f'Expected at least {min_frames} frames in {wav_path}, got {nframes}'
      )
    raw = wf.readframes(nframes)
    expected_bytes = nframes * channels * sampwidth
    if len(raw) != expected_bytes:
      raise AssertionError(
          f'Truncated WAV file {wav_path}: expected {expected_bytes} bytes for'
          f' {nframes} frames ({channels} ch, {sampwidth} B/sample), got'
          f' {len(raw)} bytes.'
      )

  if expected_sample_width == 1:
    samples = np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0
  elif expected_sample_width == 2:
    samples = np.frombuffer(raw, dtype='<i2').astype(np.float64)
  elif expected_sample_width == 4:
    samples = np.frombuffer(raw, dtype='<i4').astype(np.float64)
  else:
    raise AssertionError(
        f'Unsupported WAV sample width {expected_sample_width} in {wav_path}.'
    )
  if samples.size == 0 or float(np.max(np.abs(samples))) == 0.0:
    raise AssertionError(f'WAV file {wav_path} contains all-zero silence.')
  if float(np.var(samples)) <= 0.0:
    raise AssertionError(f'WAV file {wav_path} contains a constant waveform.')
  return sample_rate, nframes


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
  crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
  return (
      struct.pack('>I', len(data)) + chunk_type + data + struct.pack('>I', crc)
  )


def write_test_png(
    path: str,
    width: int,
    height: int,
    *,
    rgb: tuple[int, int, int] | None = None,
) -> str:
  """Writes a valid 8-bit RGB PNG file using pure stdlib (no Pillow required).

  Args:
    path: Destination PNG file path.
    width: Image width in pixels (`> 0`).
    height: Image height in pixels (`> 0`).
    rgb: Optional solid `(r, g, b)` tuple in `[0, 255]`. When `None`, writes a
      deterministic non-constant RGB gradient.

  Returns:
    `path`.

  Raises:
    ValueError: If `width <= 0` or `height <= 0`.
  """
  if width <= 0 or height <= 0:
    raise ValueError(
        f'PNG dimensions must be positive, got ({width}, {height})'
    )
  if parent_dir := os.path.dirname(path):
    os.makedirs(parent_dir, exist_ok=True)
  ihdr = struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0)
  rows: list[bytes] = []
  if rgb is not None:
    row_bytes = bytes(rgb) * width
    for _ in range(height):
      rows.append(b'\x00' + row_bytes)
  else:
    for y in range(height):
      r = int((y * 255) // max(1, height - 1)) if height > 1 else 128
      row = bytearray(1 + width * 3)
      row[0] = 0
      for x in range(width):
        g = int((x * 255) // max(1, width - 1)) if width > 1 else 128
        offset = 1 + x * 3
        row[offset] = r
        row[offset + 1] = g
        row[offset + 2] = 128
      rows.append(bytes(row))
  raw = b''.join(rows)
  png_bytes = (
      _PNG_SIGNATURE
      + _png_chunk(b'IHDR', ihdr)
      + _png_chunk(b'IDAT', zlib.compress(raw))
      + _png_chunk(b'IEND', b'')
  )
  with open(path, 'wb') as f:
    f.write(png_bytes)
  return path


def _paeth_predictor(a: int, b: int, c: int) -> int:
  p = a + b - c
  pa = abs(p - a)
  pb = abs(p - b)
  pc = abs(p - c)
  if pa <= pb and pa <= pc:
    return a
  if pb <= pc:
    return b
  return c


def parse_rgb_png(
    path: str,
    *,
    max_pixels: int = _MAX_PNG_PIXELS,
) -> tuple[int, int, bytes]:
  """Parses and validates an 8-bit RGB PNG file, returning `(w, h, rgb_bytes)`.

  Supports non-interlaced PNG scanline filter types 0 (None), 1 (Sub), 2 (Up),
  3 (Average), and 4 (Paeth) using pure stdlib.

  Args:
    path: Path to the PNG file.
    max_pixels: Maximum allowed `width * height` pixel count (default
      `64_000_000`) to guard against decompression bombs.

  Returns:
    Tuple `(width, height, raw_rgb_bytes)` where `len(raw_rgb_bytes) ==
    width * height * 3`.

  Raises:
    ValueError: If the PNG signature, chunk CRCs, header, dimensions, or pixel
      stream are invalid or not non-interlaced 8-bit RGB.
  """
  with open(path, 'rb') as f:
    data = f.read()
  if not data.startswith(_PNG_SIGNATURE):
    raise ValueError(f'Invalid PNG signature in {path}')

  offset = len(_PNG_SIGNATURE)
  width = 0
  height = 0
  bit_depth = 0
  color_type = -1
  compression = -1
  filter_method = -1
  interlace = -1
  saw_ihdr = False
  idat_parts: list[bytes] = []
  saw_iend = False
  while offset + 12 <= len(data):
    length = struct.unpack('>I', data[offset : offset + 4])[0]
    chunk_type = data[offset + 4 : offset + 8]
    payload_start = offset + 8
    payload_end = payload_start + length
    if payload_end + 4 > len(data):
      raise ValueError(f'Truncated PNG chunk in {path}')
    payload = data[payload_start:payload_end]
    expected_crc = struct.unpack('>I', data[payload_end : payload_end + 4])[0]
    actual_crc = zlib.crc32(chunk_type + payload) & 0xFFFFFFFF
    if actual_crc != expected_crc:
      raise ValueError(
          f'CRC mismatch for PNG chunk {chunk_type!r} in {path}: '
          f'expected {expected_crc:#x}, got {actual_crc:#x}.'
      )
    offset = payload_end + 4
    if chunk_type == b'IHDR':
      if len(payload) != 13:
        raise ValueError(f'Invalid IHDR length {len(payload)} in {path}')
      (
          width,
          height,
          bit_depth,
          color_type,
          compression,
          filter_method,
          interlace,
      ) = struct.unpack('>IIBBBBB', payload)
      saw_ihdr = True
    elif chunk_type == b'IDAT':
      idat_parts.append(payload)
    elif chunk_type == b'IEND':
      saw_iend = True
      break

  if not saw_ihdr or not saw_iend or width <= 0 or height <= 0:
    raise ValueError(f'Incomplete PNG file: {path}')
  if bit_depth != 8 or color_type != 2:
    raise ValueError(
        f'Expected 8-bit RGB PNG (bit_depth=8, color_type=2) in {path}, '
        f'got bit_depth={bit_depth}, color_type={color_type}.'
    )
  if compression != 0 or filter_method != 0 or interlace != 0:
    raise ValueError(
        f'Unsupported PNG IHDR methods in {path}: compression={compression}, '
        f'filter_method={filter_method}, interlace={interlace} '
        '(expected 0, 0, 0 for standard non-interlaced PNG).'
    )
  if width * height > max_pixels:
    raise ValueError(
        f'PNG dimensions ({width}x{height} = {width * height} pixels) in '
        f'{path} exceed max_pixels={max_pixels}.'
    )

  stride = width * 3
  expected_len = height * (1 + stride)
  decomp = zlib.decompressobj()
  try:
    decompressed = decomp.decompress(b''.join(idat_parts), expected_len + 1)
    if not decomp.unconsumed_tail:
      decompressed += decomp.flush()
  except zlib.error as exc:
    raise ValueError(f'Invalid PNG IDAT zlib stream in {path}: {exc}') from exc
  if (
      not decomp.eof
      or decomp.unconsumed_tail
      or len(decompressed) != expected_len
  ):
    raise ValueError(
        f'Unexpected PNG decompressed size in {path}: expected {expected_len}, '
        f'got {len(decompressed)} (eof={decomp.eof}, '
        f'unconsumed_tail={len(decomp.unconsumed_tail)} bytes).'
    )

  rgb_out = bytearray(height * stride)
  bpp = 3
  prev_row = bytearray(stride)
  for y in range(height):
    row_start = y * (1 + stride)
    filter_type = decompressed[row_start]
    scanline = decompressed[row_start + 1 : row_start + 1 + stride]
    cur_row = bytearray(stride)
    if filter_type == 0:
      cur_row[:] = scanline
    elif filter_type == 1:
      for i in range(stride):
        left = cur_row[i - bpp] if i >= bpp else 0
        cur_row[i] = (scanline[i] + left) & 0xFF
    elif filter_type == 2:
      for i in range(stride):
        cur_row[i] = (scanline[i] + prev_row[i]) & 0xFF
    elif filter_type == 3:
      for i in range(stride):
        left = cur_row[i - bpp] if i >= bpp else 0
        up = prev_row[i]
        cur_row[i] = (scanline[i] + ((left + up) >> 1)) & 0xFF
    elif filter_type == 4:
      for i in range(stride):
        left = cur_row[i - bpp] if i >= bpp else 0
        up = prev_row[i]
        up_left = prev_row[i - bpp] if i >= bpp else 0
        cur_row[i] = (scanline[i] + _paeth_predictor(left, up, up_left)) & 0xFF
    else:
      raise ValueError(f'Unsupported PNG filter type {filter_type} in {path}')
    rgb_out[y * stride : (y + 1) * stride] = cur_row
    prev_row = cur_row

  return width, height, bytes(rgb_out)


def run_omni_runner(
    runner_bin: str,
    args: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
    timeout_s: int = 300,
    check: bool = False,
) -> subprocess.CompletedProcess[str]:
  """Executes a binary with plain-path arguments and captures text output.

  Args:
    runner_bin: Filesystem path to the executable binary.
    args: Command-line arguments passed after `runner_bin`.
    env: Optional environment mapping passed to `subprocess.run`.
    timeout_s: Subprocess timeout in seconds (default `300`).
    check: Forwarded to `subprocess.run` (default `False`).

  Returns:
    `subprocess.CompletedProcess[str]` with captured `stdout` and `stderr`.
  """
  cmd = [runner_bin, *args]
  resolved_env = dict(env) if env is not None else None
  return subprocess.run(
      cmd,
      capture_output=True,
      text=True,
      env=resolved_env,
      timeout=timeout_s,
      check=check,
  )
