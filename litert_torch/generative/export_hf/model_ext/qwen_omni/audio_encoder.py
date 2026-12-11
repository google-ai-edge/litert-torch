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
"""Static-shape export wrapper for HF `Qwen2_5OmniAudioEncoder`."""

from __future__ import annotations

from typing import Any, TYPE_CHECKING

import torch
from torch import nn
import torch.nn.functional as F

if TYPE_CHECKING:
  from transformers.models.qwen2_5_omni import modeling_qwen2_5_omni as hf_qwen25  # pylint: disable=g-import-not-at-top


class QwenOmniAudioEncoderWrapper(nn.Module):
  """Static-shape export wrapper around HF `Qwen2_5OmniAudioEncoder`.

  Matches C++ `QwenOmniAudioStage` tensor contract:
    Input:  `mel_features: float32[1, num_mel_bins, chunk_frames]`
    Output: `float32[1, num_audio_tokens, output_dim]`

  Why a wrapper is needed (cannot export `Qwen2_5OmniAudioEncoder` directly):
    1. I/O contract: C++ `QwenOmniAudioStage` supplies 3D
       `mel_features: [1, num_mel_bins, chunk_frames]` and expects 3D
       `[1, num_audio_tokens, output_dim]`, whereas HF takes 2D
       `[num_mel_bins, total_frames]` plus dynamic `feature_lens` and returns a
       `BaseModelOutputWithPooling` with 2D `last_hidden_state`.
    2. Untraceable length-dependent preprocessing and WebGPU-unsupported
       pooling: upstream `chunk_and_pad_features`, `get_valid_indices`,
       `get_pool_indices`, and `get_audio_cu_seqlens` call `.tolist()`,
       `.nonzero()`, and `pad_sequence`, which fail `torch.export`, and
       upstream stride-2 pooling indexes with `hidden_states[pool_indices]`
       (emitting `tfl.gather_nd`, unsupported on WebGPU). Precomputing chunk
       lengths and valid indices for fixed `chunk_frames` and inlining
       `audio_tower`'s forward with static reshape+mean pooling reuses the
       upstream convs, positional embeddings, transformer layers, `ln_post`,
       and `proj` without `GATHER_ND`.
    3. Untraceable `cu_seqlens.tolist()` in `Qwen2_5OmniAudioAttention.forward`:
       the non-flash path splits Q/K/V using `(cu_seqlens[1:] - cu_seqlens[:-1])
       .tolist()`. Passing `cu_seqlens` as a static NumPy array resolves that to
       Python ints at trace time so upstream attention layers export without any
       re-implementation.
  """

  def __init__(
      self,
      audio_tower: hf_qwen25.Qwen2_5OmniAudioEncoder,
      chunk_frames: int,
  ):
    super().__init__()
    try:
      from transformers.models.qwen2_5_omni import modeling_qwen2_5_omni as hf_qwen25_rt  # pylint: disable=g-import-not-at-top
    except ImportError as e:
      raise ImportError(
          "QwenOmniAudioEncoderWrapper requires transformers>=5 "
          "(transformers.models.qwen2_5_omni.modeling_qwen2_5_omni)."
      ) from e
    if not all(
        hasattr(hf_qwen25_rt, name)
        for name in (
            "get_pool_indices",
            "get_audio_cu_seqlens",
            "get_valid_indices",
        )
    ):
      raise ImportError(
          "QwenOmniAudioEncoderWrapper requires transformers>=5 "
          "(get_pool_indices, get_audio_cu_seqlens, get_valid_indices in "
          "transformers.models.qwen2_5_omni.modeling_qwen2_5_omni)."
      )
    audio_tower.set_attn_implementation("eager")
    self.audio_tower = audio_tower
    self.chunk_frames = chunk_frames

    max_chunk = int(audio_tower.n_window) * 2
    full_chunks, rem = divmod(chunk_frames, max_chunk)
    self._chunk_lens: list[int] = [max_chunk] * full_chunks + (
        [rem] if rem else []
    )
    self._max_chunk_len = max(self._chunk_lens)

    chunk_lengths = torch.tensor(self._chunk_lens, dtype=torch.long)
    feature_lens = torch.tensor([chunk_frames], dtype=torch.long)
    pool_indices = hf_qwen25_rt.get_pool_indices(feature_lens)
    self.num_audio_tokens = int(pool_indices.numel())

    # Keep `cu_seqlens` as a NumPy array so upstream `Qwen2_5OmniAudioAttention`
    # resolves `(cu_seqlens[1:] - cu_seqlens[:-1]).tolist()` to static Python
    # ints during `torch.export` tracing.
    self._cu_seqlens: Any = hf_qwen25_rt.get_audio_cu_seqlens(
        chunk_lengths
    ).numpy()
    self.register_buffer("_chunk_lengths", chunk_lengths, persistent=False)
    valid_indices = hf_qwen25_rt.get_valid_indices(chunk_lengths).to(
        torch.int64
    )
    self._num_valid_frames = int(valid_indices.numel())
    self._valid_is_prefix = bool(
        torch.equal(
            valid_indices,
            torch.arange(self._num_valid_frames, dtype=torch.int64),
        )
    )
    if not self._valid_is_prefix:
      total_padded = len(self._chunk_lens) * (
          (self._max_chunk_len - 1) // 2 + 1
      )
      self.register_buffer(
          "_valid_sel",
          F.one_hot(valid_indices, num_classes=total_padded).to(torch.float32),
          persistent=False,
      )

  def forward(self, mel_features: torch.Tensor) -> torch.Tensor:
    """Runs an inlined `audio_tower` forward with static chunking and pooling.

    Cannot call `audio_tower(mel_features, feature_lens)` directly because HF's
    default path uses untraceable `.tolist()`/`.nonzero()`, expects 2D I/O, and
    performs stride-2 pooling via `hidden_states[pool_indices]` (`GATHER_ND`).

    Args:
      mel_features: Mel spectrogram tensor of shape `[1, num_mel_bins,
        chunk_frames]`.

    Returns:
      Audio feature embeddings of shape `[1, num_audio_tokens, output_dim]`.
    """
    if len(self._chunk_lens) == 1:
      padded = mel_features
    else:
      chunks = torch.split(mel_features.squeeze(0), self._chunk_lens, dim=1)
      padded = torch.stack(
          [
              F.pad(c, (0, self._max_chunk_len - c.shape[1]))
              if c.shape[1] < self._max_chunk_len
              else c
              for c in chunks
          ],
          dim=0,
      )
    tower = self.audio_tower
    padded_feature = padded.to(tower.conv1.weight.dtype)
    padded_mask = (
        (
            torch.arange(padded_feature.shape[2], device=padded_feature.device)
            < self._chunk_lengths.unsqueeze(1)
        )
        .unsqueeze(1)
        .to(padded_feature.dtype)
    )
    padded_embed = F.gelu(tower.conv1(padded_feature)) * padded_mask
    padded_embed = F.gelu(tower.conv2(padded_embed)).transpose(1, 2)
    padded_embed = (
        padded_embed
        + tower.positional_embedding.positional_embedding[
            : padded_embed.shape[1], :
        ]
        .unsqueeze(0)
        .to(padded_embed.dtype)
    )
    flat_embed = padded_embed.reshape(-1, padded_embed.shape[-1])
    # Avoid `F.embedding` on runtime activations (emits `EMBEDDING_LOOKUP` with
    # a non-constant table, rejected by ML Drift GPU). Full chunks precede the
    # optional remainder chunk, so valid frames are a contiguous prefix.
    if self._valid_is_prefix:
      hidden_states = (
          flat_embed
          if flat_embed.shape[0] == self._num_valid_frames
          else flat_embed[: self._num_valid_frames]
      )
    else:
      hidden_states = F.linear(
          flat_embed.transpose(0, 1),
          self._valid_sel.to(dtype=flat_embed.dtype),
      ).transpose(0, 1)
    for encoder_layer in tower.layers:
      layer_outputs = encoder_layer(
          hidden_states,
          cu_seqlens=self._cu_seqlens,
          max_seqlen=None,
      )
      hidden_states = layer_outputs[0]

    # Stride-2 average pooling via static reshape+mean avoids `tfl.gather_nd`
    # emitted by upstream `hidden_states[pool_indices]` indexing.
    hidden_states = (
        hidden_states[: 2 * self.num_audio_tokens]
        .reshape(self.num_audio_tokens, 2, -1)
        .mean(dim=1)
    )
    hidden_states = tower.proj(tower.ln_post(hidden_states))
    return hidden_states.unsqueeze(0)
