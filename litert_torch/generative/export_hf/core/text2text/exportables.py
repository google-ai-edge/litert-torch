"""Exportable modules for seq2seq (encoder-decoder text) models."""

from litert_torch.generative.export_hf.core import exportable_module as exportable_module_base
from litert_torch.generative.export_hf.core.text2text import seq2seq_model as seq2seq_model_lib
import torch


class LiteRTExportableModuleForSeq2SeqEncode(
    exportable_module_base.ExportableModuleBase
):
  """Exportable module for seq2seq encoder."""

  def __init__(
      self,
      seq2seq_model: seq2seq_model_lib.Seq2SeqModel,
      export_config,
      seq_len: int,
  ):
    super().__init__(export_config)
    self.seq2seq_model = seq2seq_model
    self.encoder = seq2seq_model.get_encoder()
    self._seq_len = seq_len

  def forward(self, *args, **kwargs):
    return self.encoder(*args, **kwargs)

  def get_sample_inputs(self, model_config, **kwargs):
    """Returns the sample inputs for the seq2seq encoder."""

    encoder_inputs = self.seq2seq_model.get_encoder_sample_input(self._seq_len)
    return {"encode": (encoder_inputs, {})}


class LiteRTExportableModuleForSeq2SeqDecode(
    exportable_module_base.ExportableModuleBase
):
  """Exportable module for seq2seq decoder."""

  def __init__(
      self,
      seq2seq_model: seq2seq_model_lib.Seq2SeqModel,
      export_config,
      encoder_output: torch.Tensor | None = None,
  ):
    super().__init__(export_config)
    self.seq2seq_model = seq2seq_model
    self.decoder = seq2seq_model.get_decoder()
    self._encoder_output = encoder_output

  def forward(self, *args, **kwargs):
    return self.decoder(*args, **kwargs)

  def get_sample_inputs(self, model_config):
    num_tokens = self.export_config.max_output_len
    stateful_after = self.export_config.stateful_after

    stateful = 0 <= stateful_after

    if stateful:
      signatures = {
          "decode": (
              self.seq2seq_model.get_decoder_sample_input(
                  self._encoder_output, 1, stateful=True
              ),
              {},
          )
      }
    else:
      signatures = {
          "decode": (
              self.seq2seq_model.get_decoder_sample_input(
                  self._encoder_output, num_tokens, stateful=False
              ),
              {},
          )
      }
    return signatures
