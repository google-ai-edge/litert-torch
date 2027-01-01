"""Built-in `ModelExtension` for Marian MT (`marian`)."""

from litert_torch.generative.export_hf.model_ext import extension as extension_lib
# Registers marian patches.
from litert_torch.generative.export_hf.model_ext.marian import marian as marian_lib
from litert_torch.generative.export_hf.model_ext.marian import patch as _


@extension_lib.register_model_extension(override=False)
class MarianExtension(extension_lib.ModelExtension):
  """Built-in extension for Helsinki-NLP MarianMT encoder-decoder models."""

  model_types = ("marian",)

  def get_export_defaults(self, config_dict, task=None, target="cpu_gpu"):
    """See base class."""
    del config_dict, task, target
    return extension_lib.ExportDefaults(
        task=extension_lib.ExportTask.SEQ2SEQ,
    )

  def update_export_config(self, export_config, model_config):
    """Validates seq2seq signature lengths against the model's limits."""
    max_pos = model_config.max_position_embeddings

    for seq_len in export_config.prefill_lengths or []:
      if seq_len > max_pos:
        raise ValueError(
            f"prefill_lengths {seq_len} exceeds "
            f"max_position_embeddings {max_pos}"
        )

    max_output_len = export_config.max_output_len
    stateful_after = export_config.stateful_after
    if max_output_len is not None:
      if max_output_len > max_pos:
        raise ValueError(
            f"max_output_len {max_output_len} exceeds "
            f"max_position_embeddings {max_pos}"
        )
      if stateful_after >= max_output_len:
        raise ValueError(
            f"stateful_after {stateful_after} exceeds "
            f"max_output_len {max_output_len}"
        )

    return export_config

  def get_seq2seq_model_cls(self, model_type):
    """See base class."""
    del model_type
    return marian_lib.Marian
