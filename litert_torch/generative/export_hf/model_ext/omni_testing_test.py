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
"""Unit tests for `export_hf.model_ext.omni_testing`."""

from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
from typing import Any
from unittest import mock
import wave
import zlib

from absl.testing import absltest
import litert_torch
from litert_torch.generative.export_hf.model_ext import omni_testing
import numpy as np
import torch
from torch import nn

from ai_edge_litert import schema_py_generated as schema_fb


class _DictModule(nn.Module):

  def __init__(self):
    super().__init__()
    self.fc = nn.Linear(4, 3)

  def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
    return {'logits': self.fc(x)}

  def forward_scaled(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
    return {'logits': self.fc(x) * 2.0}


class _ScaledDictModule(nn.Module):

  def __init__(self, mod: _DictModule):
    super().__init__()
    self.mod = mod

  def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
    return self.mod.forward_scaled(x)


class _Rank5Module(nn.Module):

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return x + 1.0


class _SingleTensorModule(nn.Module):

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return x + 1.0


class _TupleModule(nn.Module):

  def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return (x + 1.0, x * 2.0)


class _TrainEvalModule(nn.Module):

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return x * 100.0 if self.training else x + 1.0


def _make_png_chunk(ctype: bytes, data: bytes) -> bytes:
  crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
  return struct.pack('>I', len(data)) + ctype + data + struct.pack('>I', crc)


class _FakeTensorBuffer:

  def __init__(
      self,
      *,
      shape: tuple[int, ...] = (),
      dtype: Any = np.float32,
      fail_on_write: bool = False,
  ):
    self.shape = shape
    self.dtype = np.dtype(dtype)
    self.fail_on_write = fail_on_write
    self.written: np.ndarray | None = None
    self.data: np.ndarray | None = None
    self.destroyed = False

  def write(self, arr: np.ndarray) -> None:
    if self.fail_on_write:
      raise RuntimeError('simulated write failure')
    self.written = arr.copy()

  def get_tensor_details(self) -> dict[str, Any]:
    return {'shape': list(self.shape), 'dtype': self.dtype}

  def read(self, num_elements: int, dtype: Any) -> np.ndarray:
    assert self.data is not None
    flat = self.data.astype(np.dtype(dtype)).reshape(-1)
    assert flat.size == num_elements
    return flat

  def destroy(self) -> None:
    self.destroyed = True


class _FakeDynamicCompiledModel:

  def __init__(
      self,
      *,
      fail_on_run: bool = False,
      fail_on_write: bool = False,
  ):
    self.fail_on_run = fail_on_run
    self.fail_on_write = fail_on_write
    self.events: list[str] = []
    self.resized_calls: list[tuple[str, str, tuple[int, ...], bool]] = []
    self.created_in_buffers: list[_FakeTensorBuffer] = []
    self.created_out_buffers: list[_FakeTensorBuffer] = []
    self.closed = False
    self._current_in_shape: tuple[int, ...] = (-1, 4)

  def get_signature_list(self) -> dict[str, dict[str, list[str]]]:
    return {'serving_default': {'inputs': ['x'], 'outputs': ['y']}}

  def get_input_tensor_details(self, signature_name: str) -> dict[str, Any]:
    del signature_name
    return {'x': {'shape': list(self._current_in_shape), 'dtype': np.float32}}

  def get_output_tensor_details(self, signature_name: str) -> dict[str, Any]:
    del signature_name
    raise AssertionError('Pre-run get_output_tensor_details must not be used')

  def resize_input_tensor_by_name(
      self,
      signature_name: str,
      name: str,
      dims: tuple[int, ...],
      strict: bool = True,
  ) -> None:
    self.events.append('resize')
    self.resized_calls.append((signature_name, name, tuple(dims), strict))
    self._current_in_shape = tuple(dims)

  def create_input_buffer_by_name(
      self, signature_name: str, name: str
  ) -> _FakeTensorBuffer:
    del signature_name, name
    self.events.append('create_in')
    buf = _FakeTensorBuffer(
        shape=self._current_in_shape,
        dtype=np.float32,
        fail_on_write=self.fail_on_write,
    )
    self.created_in_buffers.append(buf)
    return buf

  def create_output_buffer_by_name(
      self, signature_name: str, name: str
  ) -> _FakeTensorBuffer:
    del signature_name, name
    self.events.append('create_out')
    # Pre-run shape is still dynamic (-1, 2); updated during run_by_name.
    buf = _FakeTensorBuffer(shape=(-1, 2), dtype=np.float32)
    self.created_out_buffers.append(buf)
    return buf

  def run_by_name(
      self,
      signature_name: str,
      in_map: dict[str, _FakeTensorBuffer],
      out_map: dict[str, _FakeTensorBuffer],
  ) -> None:
    del signature_name
    self.events.append('run')
    if self.fail_on_run:
      raise RuntimeError('simulated run failure')
    x = in_map['x'].written
    assert x is not None
    # Dynamic output batch dimension determined at runtime.
    out = x[:, :2] * 3.0
    out_map['y'].shape = out.shape
    out_map['y'].dtype = out.dtype
    out_map['y'].data = out

  def close(self) -> None:
    self.closed = True


class OmniTestingTest(absltest.TestCase):

  def test_run_tflite_signature_and_assert_parity(self):
    with tempfile.TemporaryDirectory() as tmp:
      mod = _DictModule().eval()
      sample = torch.randn(1, 4, dtype=torch.float32)

      # Multi-signature export.
      tflite_path = os.path.join(tmp, 'dual.tflite')
      scaled_mod = _ScaledDictModule(mod).eval()
      (
          litert_torch.signature('primary', mod, sample_kwargs={'x': sample})
          .signature(
              'scaled',
              scaled_mod,
              sample_kwargs={'x': sample},
          )
          .convert()
          .export(tflite_path)
      )

      omni_testing.assert_gpu_compatible_tflite(tflite_path)

      x_np = np.array([[0.25, -0.5, 1.0, 0.1]], dtype=np.float32)
      out_primary = omni_testing.assert_tflite_parity(
          tflite_path, mod, {'x': x_np}, signature_name='primary'
      )
      self.assertEqual(out_primary['logits'].shape, (1, 3))

      # Also accept torch.Tensor inputs and reshape_outputs=False.
      out_from_torch = omni_testing.assert_tflite_parity(
          tflite_path,
          mod,
          {'x': torch.from_numpy(x_np)},
          signature_name='primary',
      )
      np.testing.assert_allclose(
          out_from_torch['logits'], out_primary['logits'], atol=1e-6
      )
      flat_out = omni_testing.run_tflite_signature(
          tflite_path,
          {'x': x_np},
          signature_name='primary',
          reshape_outputs=False,
      )
      self.assertEqual(flat_out['logits'].shape, (3,))

      out_scaled = omni_testing.assert_tflite_parity(
          tflite_path,
          scaled_mod,
          {'x': x_np},
          signature_name='scaled',
      )
      np.testing.assert_allclose(
          out_scaled['logits'], out_primary['logits'] * 2.0, atol=1e-4
      )

      # Unknown signature raises KeyError with available signatures.
      with self.assertRaisesRegex(KeyError, 'not found.*available signatures'):
        omni_testing.run_tflite_signature(
            tflite_path, {'x': x_np}, signature_name='missing'
        )

      # Missing required input raises KeyError.
      with self.assertRaisesRegex(KeyError, 'Missing required input'):
        omni_testing.run_tflite_signature(
            tflite_path, {}, signature_name='primary'
        )

      # Mismatched input dtypes (float64 / int64) raise ValueError instead of
      # silently reinterpreting memory.
      with self.assertRaisesRegex(ValueError, 'dtype'):
        omni_testing.run_tflite_signature(
            tflite_path,
            {'x': x_np.astype(np.float64)},
            signature_name='primary',
        )
      with self.assertRaisesRegex(ValueError, 'dtype'):
        omni_testing.run_tflite_signature(
            tflite_path,
            {'x': np.zeros((1, 4), dtype=np.int64)},
            signature_name='primary',
        )

      # Static shape mismatch fails loudly via strict resize.
      with self.assertRaises(Exception):
        omni_testing.run_tflite_signature(
            tflite_path,
            {'x': np.zeros((2, 4), dtype=np.float32)},
            signature_name='primary',
        )

      # Numerical mismatch in assert_tflite_parity raises AssertionError.
      with self.assertRaisesRegex(AssertionError, 'Numerical mismatch'):
        omni_testing.assert_tflite_parity(
            tflite_path,
            scaled_mod,
            {'x': x_np},
            signature_name='primary',
        )

  def test_run_tflite_signature_dynamic_resize_and_cleanup(self):
    fake_cm = _FakeDynamicCompiledModel()
    x_np = np.arange(12, dtype=np.float32).reshape(3, 4)

    out = omni_testing.run_tflite_signature(fake_cm, {'x': x_np})
    self.assertEqual(
        fake_cm.resized_calls, [('serving_default', 'x', (3, 4), True)]
    )
    self.assertEqual(
        fake_cm.events, ['resize', 'create_in', 'create_out', 'run']
    )
    self.assertEqual(out['y'].shape, (3, 2))
    np.testing.assert_allclose(out['y'], x_np[:, :2] * 3.0)
    self.assertTrue(all(b.destroyed for b in fake_cm.created_in_buffers))
    self.assertTrue(all(b.destroyed for b in fake_cm.created_out_buffers))
    # Caller-owned CompiledModel must not be closed.
    self.assertFalse(fake_cm.closed)

    # Internally opened CompiledModel + buffers are cleaned up on run error.
    failing_run_cm = _FakeDynamicCompiledModel(fail_on_run=True)
    with mock.patch.object(
        omni_testing.compiled_model_lib.CompiledModel,
        'from_file',
        return_value=failing_run_cm,
    ):
      with self.assertRaisesRegex(RuntimeError, 'simulated run failure'):
        omni_testing.run_tflite_signature('/fake/model.tflite', {'x': x_np})
    self.assertTrue(all(b.destroyed for b in failing_run_cm.created_in_buffers))
    self.assertTrue(
        all(b.destroyed for b in failing_run_cm.created_out_buffers)
    )
    self.assertTrue(failing_run_cm.closed)

    # Buffer created before a write failure is also destroyed and model closed.
    failing_write_cm = _FakeDynamicCompiledModel(fail_on_write=True)
    with mock.patch.object(
        omni_testing.compiled_model_lib.CompiledModel,
        'from_file',
        return_value=failing_write_cm,
    ):
      with self.assertRaisesRegex(RuntimeError, 'simulated write failure'):
        omni_testing.run_tflite_signature('/fake/model.tflite', {'x': x_np})
    self.assertLen(failing_write_cm.created_in_buffers, 1)
    self.assertTrue(failing_write_cm.created_in_buffers[0].destroyed)
    self.assertTrue(failing_write_cm.closed)

  def test_assert_tflite_parity_output_variants_and_eval_mode(self):
    with tempfile.TemporaryDirectory() as tmp:
      sample = torch.randn(1, 4, dtype=torch.float32)
      x_np = np.array([[0.25, -0.5, 1.0, 0.1]], dtype=np.float32)

      # Single-tensor output + verifies torch_module.eval() is called.
      eval_mod = _TrainEvalModule().eval()
      single_path = os.path.join(tmp, 'single.tflite')
      litert_torch.convert(eval_mod, sample_kwargs={'x': sample}).export(
          single_path
      )
      eval_mod.train()
      self.assertTrue(eval_mod.training)
      single_out = omni_testing.assert_tflite_parity(
          single_path, eval_mod, {'x': x_np}
      )
      self.assertFalse(eval_mod.training)
      self.assertLen(single_out, 1)

      # Output keys mismatch when output_names does not match TFLite output.
      with self.assertRaisesRegex(AssertionError, 'Output keys mismatch'):
        omni_testing.assert_tflite_parity(
            single_path,
            _SingleTensorModule().eval(),
            {'x': x_np},
            output_names=['wrong_name'],
        )

      # Tuple output module.
      tuple_mod = _TupleModule().eval()
      tuple_path = os.path.join(tmp, 'tuple.tflite')
      litert_torch.convert(tuple_mod, sample_kwargs={'x': sample}).export(
          tuple_path
      )
      tuple_out = omni_testing.assert_tflite_parity(
          tuple_path, tuple_mod, {'x': x_np}
      )
      self.assertLen(tuple_out, 2)

      # Tuple output count mismatch raises AssertionError.
      with self.assertRaisesRegex(AssertionError, 'Output count mismatch'):
        omni_testing.assert_tflite_parity(
            tuple_path,
            tuple_mod,
            {'x': x_np},
            output_names=['only_one'],
        )

      # Single PyTorch output against 2-output TFLite raises AssertionError.
      with self.assertRaisesRegex(
          AssertionError, 'Single PyTorch output cannot match'
      ):
        omni_testing.assert_tflite_parity(
            tuple_path, _SingleTensorModule().eval(), {'x': x_np}
        )

  def test_inspect_litertlm_bundle(self):
    def _fake_peek(path, dump_dir, out_stream):
      out_stream.write(f'bundle={path} dump={dump_dir}')

    with mock.patch.object(
        omni_testing.litertlm_peek,
        'peek_litertlm_file',
        autospec=True,
        side_effect=_fake_peek,
    ):
      text = omni_testing.inspect_litertlm_bundle(
          '/tmp/test.litertlm', dump_files_dir='/tmp/dump'
      )
    self.assertEqual(text, 'bundle=/tmp/test.litertlm dump=/tmp/dump')

  def test_assert_gpu_compatible_tflite_catches_rank5_and_forbidden_op(self):
    with tempfile.TemporaryDirectory() as tmp:
      rank5_path = os.path.join(tmp, 'rank5.tflite')
      litert_torch.convert(
          _Rank5Module().eval(),
          sample_kwargs={'x': torch.zeros(1, 1, 1, 2, 2, dtype=torch.float32)},
      ).export(rank5_path)
      with self.assertRaisesRegex(AssertionError, 'rank'):
        omni_testing.assert_gpu_compatible_tflite(rank5_path, max_rank=4)

      # Explicit forbidden op check on a simple ADD model.
      class _Add(nn.Module):

        def forward(self, x: torch.Tensor) -> torch.Tensor:
          return x + x

      add_path = os.path.join(tmp, 'add.tflite')
      litert_torch.convert(
          _Add().eval(),
          sample_kwargs={'x': torch.zeros(1, 4, dtype=torch.float32)},
      ).export(add_path)
      with self.assertRaisesRegex(AssertionError, 'Forbidden GPU op'):
        omni_testing.assert_gpu_compatible_tflite(
            add_path, forbidden_ops=(schema_fb.BuiltinOperator.ADD,)
        )
      with self.assertRaisesRegex(AssertionError, 'Forbidden GPU op ADD'):
        omni_testing.assert_gpu_compatible_tflite(
            add_path, forbidden_ops=('ADD',)
        )
      self.assertRaisesRegex(
          ValueError,
          'Unknown BuiltinOperator name',
          omni_testing.assert_gpu_compatible_tflite,
          add_path,
          forbidden_ops=('NOT_A_REAL_OP',),
      )

      # SAME vs VALID TRANSPOSE_CONV check.
      class _SameTConv(nn.Module):

        def __init__(self):
          super().__init__()
          self.up = nn.ConvTranspose1d(2, 2, kernel_size=4, stride=2, padding=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
          return self.up(x)

      class _ValidTConv(nn.Module):

        def __init__(self):
          super().__init__()
          self.up = nn.ConvTranspose1d(2, 2, kernel_size=4, stride=2, padding=0)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
          return self.up(x)

      same_tconv_path = os.path.join(tmp, 'same_tconv.tflite')
      litert_torch.convert(
          _SameTConv().eval(),
          sample_kwargs={'x': torch.zeros(1, 2, 4, dtype=torch.float32)},
      ).export(same_tconv_path)
      omni_testing.assert_gpu_compatible_tflite(same_tconv_path)
      with self.assertRaisesRegex(AssertionError, 'Padding.SAME'):
        omni_testing.assert_gpu_compatible_tflite(
            same_tconv_path, forbid_same_transpose_conv=True
        )

      valid_tconv_path = os.path.join(tmp, 'valid_tconv.tflite')
      litert_torch.convert(
          _ValidTConv().eval(),
          sample_kwargs={'x': torch.zeros(1, 2, 4, dtype=torch.float32)},
      ).export(valid_tconv_path)
      omni_testing.assert_gpu_compatible_tflite(
          valid_tconv_path, forbid_same_transpose_conv=True
      )

      # Dynamic-table vs constant-table EMBEDDING_LOOKUP check.
      class _DynEmb(nn.Module):

        def forward(
            self, idx: torch.Tensor, table: torch.Tensor
        ) -> torch.Tensor:
          return torch.nn.functional.embedding(idx, table)

      class _ConstEmb(nn.Module):

        def __init__(self):
          super().__init__()
          self.emb = nn.Embedding(4, 3)

        def forward(self, idx: torch.Tensor) -> torch.Tensor:
          return self.emb(idx)

      dyn_emb_path = os.path.join(tmp, 'dyn_emb.tflite')
      litert_torch.convert(
          _DynEmb().eval(),
          sample_kwargs={
              'idx': torch.tensor([0, 2, 1], dtype=torch.int32),
              'table': torch.randn(4, 3, dtype=torch.float32),
          },
      ).export(dyn_emb_path)
      omni_testing.assert_gpu_compatible_tflite(dyn_emb_path)
      with self.assertRaisesRegex(AssertionError, 'non-constant table'):
        omni_testing.assert_gpu_compatible_tflite(
            dyn_emb_path, forbid_dynamic_embedding_lookup=True
        )

      const_emb_path = os.path.join(tmp, 'const_emb.tflite')
      litert_torch.convert(
          _ConstEmb().eval(),
          sample_kwargs={'idx': torch.tensor([0, 2, 1], dtype=torch.int32)},
      ).export(const_emb_path)
      omni_testing.assert_gpu_compatible_tflite(
          const_emb_path, forbid_dynamic_embedding_lookup=True
      )

  def test_write_tiny_wordlevel_tokenizer(self):
    with tempfile.TemporaryDirectory() as tmp:
      # Default base_tokens=None path.
      default_path = omni_testing.write_tiny_wordlevel_tokenizer(
          tmp, vocab_size=8, filename='default_tokenizer.json'
      )
      with open(default_path, 'r', encoding='utf-8') as f:
        default_data = json.load(f)
      self.assertEqual(default_data['model']['vocab']['<unk>'], 0)
      self.assertEqual(default_data['model']['vocab']['hello'], 3)
      self.assertLen(default_data['model']['vocab'], 8)

      # Explicit base_tokens omitting unk_token when ID 0 is taken + explicit
      # special_tokens.
      no_unk_path = omni_testing.write_tiny_wordlevel_tokenizer(
          tmp,
          vocab_size=6,
          base_tokens={'first': 0},
          special_tokens=['<unk>'],
          filename='no_unk_tokenizer.json',
      )
      with open(no_unk_path, 'r', encoding='utf-8') as f:
        no_unk_data = json.load(f)
      self.assertEqual(no_unk_data['model']['vocab']['<unk>'], 1)
      self.assertEqual(
          {t['content'] for t in no_unk_data['added_tokens']}, {'<unk>'}
      )

      tok_path = omni_testing.write_tiny_wordlevel_tokenizer(
          tmp,
          vocab_size=12,
          base_tokens={'<unk>': 0, '<|im_start|>': 5, 'hello': 6},
      )
      self.assertTrue(os.path.isfile(tok_path))
      with open(tok_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
      self.assertEqual(data['model']['type'], 'WordLevel')
      self.assertLen(data['model']['vocab'], 12)
      self.assertEqual(data['model']['vocab']['<|im_start|>'], 5)
      added_contents = {t['content'] for t in data['added_tokens']}
      self.assertEqual(added_contents, {'<unk>', '<|im_start|>'})

  def test_wav_write_and_validation(self):
    with tempfile.TemporaryDirectory() as tmp:
      with self.assertRaisesRegex(AssertionError, 'Missing WAV'):
        omni_testing.assert_valid_non_zero_wav(os.path.join(tmp, 'nope.wav'))

      wav_path = os.path.join(tmp, 'sine.wav')
      omni_testing.write_test_wav(
          wav_path, sample_rate_hz=24000, num_samples=2400
      )
      sr, nframes = omni_testing.assert_valid_non_zero_wav(
          wav_path, expected_sample_rate_hz=24000, min_frames=2000
      )
      self.assertEqual((sr, nframes), (24000, 2400))

      with self.assertRaisesRegex(AssertionError, 'channels'):
        omni_testing.assert_valid_non_zero_wav(wav_path, expected_channels=2)
      with self.assertRaisesRegex(AssertionError, 'sample width'):
        omni_testing.assert_valid_non_zero_wav(
            wav_path, expected_sample_width=1
        )
      with self.assertRaisesRegex(AssertionError, 'sample rate'):
        omni_testing.assert_valid_non_zero_wav(
            wav_path, expected_sample_rate_hz=16000
        )
      with self.assertRaisesRegex(AssertionError, 'frames'):
        omni_testing.assert_valid_non_zero_wav(wav_path, min_frames=5000)

      # Truncated WAV files (both even and odd byte counts) must fail.
      with open(wav_path, 'rb') as f:
        valid_wav_bytes = f.read()
      for drop_bytes, name in [(20, 'trunc_even.wav'), (19, 'trunc_odd.wav')]:
        trunc_path = os.path.join(tmp, name)
        with open(trunc_path, 'wb') as f:
          f.write(valid_wav_bytes[:-drop_bytes])
        with self.assertRaisesRegex(AssertionError, 'Truncated WAV'):
          omni_testing.assert_valid_non_zero_wav(
              trunc_path, expected_sample_rate_hz=24000
          )

      # Silent WAV must fail.
      silent_path = os.path.join(tmp, 'silent.wav')
      omni_testing.write_test_wav(
          silent_path, sample_rate_hz=16000, num_samples=160, amplitude=0.0
      )
      with self.assertRaisesRegex(AssertionError, 'all-zero'):
        omni_testing.assert_valid_non_zero_wav(silent_path)

      # 8-bit unsigned PCM WAV (centered at 128) passes when non-constant.
      wav8_path = os.path.join(tmp, 'u8.wav')
      with wave.open(wav8_path, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(1)
        wf.setframerate(8000)
        wf.writeframes(bytes([128, 180, 128, 76] * 20))
      sr8, n8 = omni_testing.assert_valid_non_zero_wav(
          wav8_path, expected_sample_rate_hz=8000, expected_sample_width=1
      )
      self.assertEqual((sr8, n8), (8000, 80))

      # 32-bit signed PCM WAV passes when non-constant.
      wav32_path = os.path.join(tmp, 'i32.wav')
      with wave.open(wav32_path, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(4)
        wf.setframerate(16000)
        wf.writeframes(struct.pack('<4i', 0, 100000, -100000, 50000))
      sr32, n32 = omni_testing.assert_valid_non_zero_wav(
          wav32_path, expected_sample_rate_hz=16000, expected_sample_width=4
      )
      self.assertEqual((sr32, n32), (16000, 4))

      # 24-bit (width 3) PCM WAV is rejected cleanly.
      wav24_path = os.path.join(tmp, 'i24.wav')
      with wave.open(wav24_path, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(3)
        wf.setframerate(16000)
        wf.writeframes(b'\x00\x01\x02' * 4)
      with self.assertRaisesRegex(AssertionError, 'Unsupported WAV sample'):
        omni_testing.assert_valid_non_zero_wav(
            wav24_path, expected_sample_width=3
        )

      # Constant non-zero WAV must fail.
      const_path = os.path.join(tmp, 'const.wav')
      with wave.open(const_path, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(struct.pack('<h', 1000) * 100)
      with self.assertRaisesRegex(AssertionError, 'constant'):
        omni_testing.assert_valid_non_zero_wav(const_path)

  def test_png_write_and_parse_including_filters(self):
    with tempfile.TemporaryDirectory() as tmp:
      with self.assertRaisesRegex(ValueError, 'positive'):
        omni_testing.write_test_png(os.path.join(tmp, 'bad.png'), 0, 4)

      solid_path = os.path.join(tmp, 'solid.png')
      omni_testing.write_test_png(solid_path, 4, 3, rgb=(10, 20, 30))
      w, h, rgb_bytes = omni_testing.parse_rgb_png(solid_path)
      self.assertEqual((w, h), (4, 3))
      self.assertEqual(rgb_bytes, bytes([10, 20, 30]) * 12)

      grad_path = os.path.join(tmp, 'grad.png')
      omni_testing.write_test_png(grad_path, 8, 6)
      gw, gh, gbytes = omni_testing.parse_rgb_png(grad_path)
      self.assertEqual((gw, gh), (8, 6))
      self.assertLen(gbytes, 8 * 6 * 3)
      self.assertGreater(max(gbytes), min(gbytes))

      # Construct a valid PNG using Sub (1), Up (2), Avg (3), Paeth (4) filters.
      filtered_path = os.path.join(tmp, 'filtered.png')
      ihdr = struct.pack('>IIBBBBB', 2, 4, 8, 2, 0, 0, 0)
      # Row 0 (filter 1 Sub): (10,20,30),(15,25,35) -> diffs (10,20,30),(5,5,5).
      # Row 1 (filter 2 Up):  pixels (10,20,30), (15,25,35) -> diffs all 0
      # Row 2 (filter 3 Avg): pixels (10,20,30), (15,25,35)
      # Row 3 (filter 4 Paeth): pixels (10,20,30), (15,25,35)
      raw_rows = b''.join([
          bytes([1, 10, 20, 30, 5, 5, 5]),
          bytes([2, 0, 0, 0, 0, 0, 0]),
          bytes([3, 5, 10, 15, 3, 3, 3]),
          bytes([4, 0, 0, 0, 0, 0, 0]),
      ])
      with open(filtered_path, 'wb') as f:
        f.write(
            b'\x89PNG\r\n\x1a\n'
            + _make_png_chunk(b'IHDR', ihdr)
            + _make_png_chunk(b'IDAT', zlib.compress(raw_rows))
            + _make_png_chunk(b'IEND', b'')
        )
      fw, fh, fbytes = omni_testing.parse_rgb_png(filtered_path)
      self.assertEqual((fw, fh), (2, 4))
      self.assertEqual(fbytes, bytes([10, 20, 30, 15, 25, 35]) * 4)

      # Corrupt byte must trigger CRC failure.
      corrupt_path = os.path.join(tmp, 'corrupt.png')
      with open(solid_path, 'rb') as f:
        raw = bytearray(f.read())
      raw[20] ^= 0xFF
      with open(corrupt_path, 'wb') as f:
        f.write(bytes(raw))
      with self.assertRaisesRegex(ValueError, 'CRC mismatch'):
        omni_testing.parse_rgb_png(corrupt_path)

  def test_parse_rgb_png_rejects_invalid_headers_and_decompression_bombs(self):
    with tempfile.TemporaryDirectory() as tmp:
      # Invalid PNG signature.
      bad_sig = os.path.join(tmp, 'bad_sig.png')
      with open(bad_sig, 'wb') as f:
        f.write(b'not-a-png')
      with self.assertRaisesRegex(ValueError, 'Invalid PNG signature'):
        omni_testing.parse_rgb_png(bad_sig)

      # Truncated chunk.
      trunc_chunk = os.path.join(tmp, 'trunc_chunk.png')
      with open(trunc_chunk, 'wb') as f:
        f.write(
            b'\x89PNG\r\n\x1a\n' + struct.pack('>I', 100) + b'IHDR' + b'0000'
        )
      with self.assertRaisesRegex(ValueError, 'Truncated PNG chunk'):
        omni_testing.parse_rgb_png(trunc_chunk)

      # Invalid IHDR length.
      bad_ihdr_len = os.path.join(tmp, 'bad_ihdr_len.png')
      with open(bad_ihdr_len, 'wb') as f:
        f.write(
            b'\x89PNG\r\n\x1a\n'
            + _make_png_chunk(b'IHDR', b'\x00' * 10)
            + _make_png_chunk(b'IEND', b'')
        )
      with self.assertRaisesRegex(ValueError, 'Invalid IHDR length'):
        omni_testing.parse_rgb_png(bad_ihdr_len)

      # Incomplete PNG (missing IEND).
      no_iend = os.path.join(tmp, 'no_iend.png')
      with open(no_iend, 'wb') as f:
        f.write(
            b'\x89PNG\r\n\x1a\n'
            + _make_png_chunk(
                b'IHDR', struct.pack('>IIBBBBB', 1, 1, 8, 2, 0, 0, 0)
            )
        )
      with self.assertRaisesRegex(ValueError, 'Incomplete PNG'):
        omni_testing.parse_rgb_png(no_iend)

      # Non-8-bit RGB (RGBA color_type=6).
      rgba_path = os.path.join(tmp, 'rgba.png')
      with open(rgba_path, 'wb') as f:
        f.write(
            b'\x89PNG\r\n\x1a\n'
            + _make_png_chunk(
                b'IHDR', struct.pack('>IIBBBBB', 1, 1, 8, 6, 0, 0, 0)
            )
            + _make_png_chunk(b'IDAT', zlib.compress(b'\x00\x01\x02\x03\x04'))
            + _make_png_chunk(b'IEND', b'')
        )
      with self.assertRaisesRegex(ValueError, 'Expected 8-bit RGB'):
        omni_testing.parse_rgb_png(rgba_path)

      # Non-zero compression, filter_method, and Adam7 interlace (bytes 10-12).
      for comp, filt, interlace, name in [
          (1, 0, 0, 'bad_comp.png'),
          (0, 1, 0, 'bad_filt.png'),
          (0, 0, 1, 'adam7.png'),
      ]:
        p = os.path.join(tmp, name)
        ihdr = struct.pack('>IIBBBBB', 1, 1, 8, 2, comp, filt, interlace)
        with open(p, 'wb') as f:
          f.write(
              b'\x89PNG\r\n\x1a\n'
              + _make_png_chunk(b'IHDR', ihdr)
              + _make_png_chunk(b'IDAT', zlib.compress(b'\x00\x01\x02\x03'))
              + _make_png_chunk(b'IEND', b'')
          )
        with self.assertRaisesRegex(ValueError, 'Unsupported PNG IHDR'):
          omni_testing.parse_rgb_png(p)

      # Pathological dimensions exceeding max_pixels.
      huge_dim = os.path.join(tmp, 'huge_dim.png')
      with open(huge_dim, 'wb') as f:
        f.write(
            b'\x89PNG\r\n\x1a\n'
            + _make_png_chunk(
                b'IHDR', struct.pack('>IIBBBBB', 10000, 10000, 8, 2, 0, 0, 0)
            )
            + _make_png_chunk(b'IDAT', zlib.compress(b'\x00'))
            + _make_png_chunk(b'IEND', b'')
        )
      with self.assertRaisesRegex(ValueError, 'exceed max_pixels'):
        omni_testing.parse_rgb_png(huge_dim)

      # Oversized / decompression-bomb IDAT stream (1x1 header, 1 MiB payload).
      bomb_path = os.path.join(tmp, 'bomb.png')
      bomb_idat = zlib.compress(b'\x00' * (1024 * 1024), level=9)
      with open(bomb_path, 'wb') as f:
        f.write(
            b'\x89PNG\r\n\x1a\n'
            + _make_png_chunk(
                b'IHDR', struct.pack('>IIBBBBB', 1, 1, 8, 2, 0, 0, 0)
            )
            + _make_png_chunk(b'IDAT', bomb_idat)
            + _make_png_chunk(b'IEND', b'')
        )
      with self.assertRaisesRegex(ValueError, 'Unexpected PNG decompressed'):
        omni_testing.parse_rgb_png(bomb_path)

      # Invalid/corrupt zlib stream in IDAT.
      bad_zlib = os.path.join(tmp, 'bad_zlib.png')
      with open(bad_zlib, 'wb') as f:
        f.write(
            b'\x89PNG\r\n\x1a\n'
            + _make_png_chunk(
                b'IHDR', struct.pack('>IIBBBBB', 1, 1, 8, 2, 0, 0, 0)
            )
            + _make_png_chunk(b'IDAT', b'not-valid-zlib')
            + _make_png_chunk(b'IEND', b'')
        )
      with self.assertRaisesRegex(ValueError, 'Invalid PNG IDAT zlib stream'):
        omni_testing.parse_rgb_png(bad_zlib)

      # Unsupported scanline filter type (5).
      bad_scanline = os.path.join(tmp, 'bad_scanline.png')
      with open(bad_scanline, 'wb') as f:
        f.write(
            b'\x89PNG\r\n\x1a\n'
            + _make_png_chunk(
                b'IHDR', struct.pack('>IIBBBBB', 1, 1, 8, 2, 0, 0, 0)
            )
            + _make_png_chunk(b'IDAT', zlib.compress(b'\x05\x01\x02\x03'))
            + _make_png_chunk(b'IEND', b'')
        )
      with self.assertRaisesRegex(ValueError, 'Unsupported PNG filter type'):
        omni_testing.parse_rgb_png(bad_scanline)

  def test_run_omni_runner(self):
    if sys.executable:
      proc = omni_testing.run_omni_runner(
          sys.executable,
          ['-c', 'import os; print(os.environ.get("OMNI_TEST_ENV", ""))'],
          env={'OMNI_TEST_ENV': 'omni-ok'},
      )
    else:
      proc = omni_testing.run_omni_runner('/bin/echo', ['omni-ok'])
    self.assertEqual(proc.returncode, 0)
    self.assertEqual(proc.stdout.strip(), 'omni-ok')


if __name__ == '__main__':
  absltest.main()
