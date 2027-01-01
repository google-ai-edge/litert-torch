"""Patches for Marian MT model."""

import contextlib

from litert_torch.generative.export_hf.core.text2text import seq2seq_model
from litert_torch.generative.export_hf.model_ext import patches as patches_lib
import transformers


@patches_lib.register_patch(["marian"])
@contextlib.contextmanager
def marian_litert_patch():
  attn_funs = transformers.modeling_utils.ALL_ATTENTION_FUNCTIONS
  original_sdpa = attn_funs.get("sdpa")
  attn_funs["sdpa"] = seq2seq_model._sdpa
  try:
    yield
  finally:
    attn_funs["sdpa"] = original_sdpa
