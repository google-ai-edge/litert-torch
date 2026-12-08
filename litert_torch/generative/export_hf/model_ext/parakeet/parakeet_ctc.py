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

"""Wrapper for ParakeetCTC to compute logits."""

import copy

from litert_torch.generative.export_hf.core.speech import asr_model
import torch
import transformers


def _rescale_layer0_for_fp16(encoder: torch.nn.Module) -> torch.nn.Module:
  """Returns an encoder view with `input_scale > 1.0` folded into Layer 0.

  Parakeet-CTC sets `input_scale = sqrt(hidden_size) = 32.0`, pushing
  subsampling output above the FP16 max (65504) on WebGPU. Because every
  sub-block in `layers[0]` starts with scale-invariant LayerNorm and ends with
  `layers[0].norm_out`, scaling `input_scale -> 1.0` and scaling Layer 0's four
  residual-adding projections by `1 / input_scale` leaves Layer 0's output and
  all subsequent layers mathematically equivalent while giving ~32x FP16
  activation headroom.

  Only the encoder shell and `layers[0]` are copied so `encoder` (and any
  reference model holding it, e.g. `ParakeetCTC.run_original_model()`) remains
  unmodified without duplicating Layers 1..N in memory.

  Args:
    encoder: HuggingFace `ParakeetEncoder` module (left unmodified).

  Returns:
    The original `encoder` when no rescaling is needed, or a shallow copy whose
    `input_scale` is `1.0` and whose `layers[0]` is a deep-copied, rescaled
    layer sharing `layers[1:]` with `encoder`.
  """
  input_scale = float(getattr(encoder, 'input_scale', 1.0))
  orig_layers = getattr(encoder, 'layers', None)
  if input_scale <= 1.0 or not orig_layers:
    return encoder

  cloned_encoder = copy.copy(encoder)
  # Detach nn.Module's internal registries so rebinding `layers` on the shallow
  # copy does not mutate `encoder._modules`.
  # pylint: disable=protected-access
  cloned_encoder._modules = encoder._modules.copy()
  cloned_encoder._parameters = encoder._parameters.copy()
  cloned_encoder._buffers = encoder._buffers.copy()
  # pylint: enable=protected-access

  cloned_layer0 = copy.deepcopy(orig_layers[0])
  scale = 1.0 / input_scale
  projections = (
      cloned_layer0.feed_forward1.linear2,
      cloned_layer0.self_attn.o_proj,
      cloned_layer0.conv.pointwise_conv2,
      cloned_layer0.feed_forward2.linear2,
  )
  with torch.no_grad():
    for proj in projections:
      proj.weight.mul_(scale)
      if proj.bias is not None:
        proj.bias.mul_(scale)
  cloned_encoder.layers = torch.nn.ModuleList(
      [cloned_layer0, *list(orig_layers[1:])]
  )
  cloned_encoder.input_scale = 1.0
  return cloned_encoder


class ParakeetCTCEncoder(torch.nn.Module):
  """Wrapper for ParakeetCTC for encoder outputs."""

  def __init__(self, model: torch.nn.Module):
    super().__init__()
    self._encoder = _rescale_layer0_for_fp16(model.encoder)
    self._ctc_head = model.ctc_head

  def forward(self, input_features: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Simplified forward() to remove unnecessary BROADCAST_TO."""
    hidden_states = self._encoder.subsampling(input_features)
    if float(self._encoder.input_scale) != 1.0:
      hidden_states = hidden_states * self._encoder.input_scale
    position_embeddings = self._encoder.encode_positions(hidden_states)

    for encoder_layer in self._encoder.layers:
      hidden_states = encoder_layer(
          hidden_states, position_embeddings=position_embeddings
      )

    if type(self._ctc_head).forward is torch.nn.Conv1d.forward:
      # Older transformers: `ctc_head` is a plain Conv1d over channels.
      logits = self._ctc_head(hidden_states.transpose(1, 2)).transpose(1, 2)
    else:
      # transformers v5 `ParakeetEncoderCTCHead` transposes internally.
      logits = self._ctc_head(hidden_states)
    return (logits,)


class ParakeetCTC(asr_model.AsrModel):
  """Wrapper for ParakeetCTC to return only sequences."""

  HF_MODEL_ID = 'nvidia/parakeet-ctc-0.6b'

  def __init__(
      self, model_id: str = HF_MODEL_ID, override_transformers: bool = False
  ):
    super().__init__(override_transformers)
    factory = transformers.AutoModelForCTC
    self._model = factory.from_pretrained(model_id).float().eval()
    self._replace_normalizations(self._model)
    self._encoder = ParakeetCTCEncoder(self._model).eval()
    self._processor = asr_model.TransformersProcessor(model_id)

  def get_speech2text_metadata(self, export_config):
    return self.build_speech2text_metadata(
        'parakeet', export_config, mel_frames_per_second=100
    )

  def get_encoder(self) -> torch.nn.Module:
    return self._encoder

  def get_processor(self) -> asr_model.AsrProcessor:
    return self._processor

  def get_sample_input_duration(self, input_sec: float) -> float:
    return input_sec - 0.01  # Parakeet processor adds extra 10ms.

  def get_encoder_sample_input(
      self, processed_audio: dict[str, torch.Tensor]
  ) -> tuple[torch.Tensor, ...]:
    return (processed_audio['input_features'],)

  def run_original_model(
      self, processed_audio: dict[str, torch.Tensor]
  ) -> asr_model.AsrModel.OriginalModelOutput:
    out = self._model.generate(**processed_audio, return_dict_in_generate=True)
    return asr_model.AsrModel.OriginalModelOutput(
        logits=out.logits, tokens=out.sequences
    )
