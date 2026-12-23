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
"""Static `rank <= 4` MTP drafter exportable for Qwen4-Exp (`LlmLiteRtMtpDrafter`)."""

import copy
import itertools
from typing import Any

from litert_torch.generative.export_hf.core import weights_loader as weights_loader_lib
from litert_torch.generative.export_hf.model_ext.qwen4 import modeling_qwen4_exp_static
import torch
from torch import nn


def make_mtp_text_config(
    text_config: Any,
) -> modeling_qwen4_exp_static.Qwen4ExpTextConfig:
  """Builds a single-layer eager Qwen4-Exp text config for `mtp.layers.0`."""
  cfg = copy.deepcopy(modeling_qwen4_exp_static.unwrap_config(text_config))
  cfg.num_hidden_layers = 1
  cfg.layer_types = [modeling_qwen4_exp_static.QSA_LAYER_TYPE]
  cfg.ple_layer_ids = []
  # MTP drafter weights are loaded from `mtp.*` checkpoint keys without the
  # main-model pre-flattened MoE layout rewrite.
  cfg.pre_flatten_moe_experts = False
  # Avoid `lrt_transposed_attention` / 5D GQA `repeat_kv` inside the
  # single-token drafter; rank<=4 eager attention keeps all tensors rank <= 4.
  cfg._attn_implementation = "lrt_eager_rank4"  # pylint: disable=protected-access
  return cfg


def unfold_pre_fc_norm_hidden_weight(
    v3_weight: torch.Tensor,
    final_hc_norm_weight: torch.Tensor,
    mtp_hidden_rms: float,
    hidden_size: int,
) -> torch.Tensor:
  """Unfolds `pre_fc_norm_hidden` from `v3_mtp` so it accepts post-mixer acts.

  `graft_mtp_state_dict` folds `(1 + final_norm[:D]) / mtp_hidden_rms` into
  `mtp.pre_fc_norm_hidden.weight` assuming pre-mixer streams `r`. In LiteRT-LM,
  `decode` / `verify` emit `activations = mixed_final` (post-`model.norm`) and
  the drafter feeds back `projected_activations = mtp.hyper_connection_mixer`
  (post-`mtp.norm`). Recovering `(1 + w_base)` makes `RmsNorm(mixed_final,
  w_base)` match the original Qwen3.5 MTP pre-FC hidden normalization without
  constant-RMS error.

  Args:
    v3_weight: Grafted `mtp.pre_fc_norm_hidden.weight` (`[hc_count * D]`).
    final_hc_norm_weight: Base `model.hyper_connection_mixer.hc_norm.weight`
      (`[hc_count * D]`, or `[D]`).
    mtp_hidden_rms: Scalar `mtp_hidden_rms` recorded during fabrication.
    hidden_size: Model hidden size `D`.

  Returns:
    Unfolded weight matching `v3_weight.shape` (`[hc_count * D]`).
  """
  hc_count = v3_weight.shape[0] // hidden_size
  v3_slice = v3_weight[:hidden_size].to(torch.float32)
  g = final_hc_norm_weight[:hidden_size].to(torch.float32)
  w_base = (1.0 + v3_slice) * float(mtp_hidden_rms) / (1.0 + g) - 1.0
  return w_base.repeat(hc_count).to(dtype=v3_weight.dtype)


class Qwen4ExpStaticMtpBlock(nn.Module):
  """Single-layer Qwen4-Exp MTP predictor matching `mtp.*` checkpoint keys."""

  def __init__(self, text_config: Any):
    """Initializes `mtp.*` norms, FC projections, decoder layer, and mixer."""
    super().__init__()
    mtp_cfg = make_mtp_text_config(text_config)
    self.config = mtp_cfg
    self.hidden_size = int(mtp_cfg.hidden_size)
    self.hc_count = int(mtp_cfg.hc_count)
    hc_hidden_size = self.hc_count * self.hidden_size

    self.pre_fc_norm_embedding = (
        modeling_qwen4_exp_static.Qwen4ExpTextRMSNorm(
            self.hidden_size, eps=mtp_cfg.rms_norm_eps
        )
    )
    self.pre_fc_norm_hidden = (
        modeling_qwen4_exp_static.Qwen4ExpTextRMSNorm(
            hc_hidden_size,
            group_size=self.hidden_size,
            eps=mtp_cfg.rms_norm_eps,
        )
    )
    self.fc_embedding = nn.Linear(
        self.hidden_size, self.hidden_size, bias=False
    )
    self.fc_hidden = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
    self.layers = nn.ModuleList(
        [modeling_qwen4_exp_static.Qwen4ExpStaticDecoderLayer(mtp_cfg, 0)]
    )
    self.hyper_connection_mixer = (
        modeling_qwen4_exp_static.Qwen4ExpStaticGatedResidual(
            mtp_cfg, use_combine=False
        )
    )
    self.rotary_emb = modeling_qwen4_exp_static.Qwen4ExpStaticRotaryEmbedding(
        mtp_cfg, device=torch.device("cpu")
    )

  def forward(
      self,
      inputs_embeds: torch.Tensor,
      hidden_states: torch.Tensor,
      positions: torch.Tensor,
      past_key_values: Any = None,
      attention_mask: torch.Tensor | None = None,
  ) -> torch.Tensor:
    """Computes `[B, S, D]` post-mixer MTP hidden state for draft/verify."""
    batch_size, seq_len, _ = inputs_embeds.shape
    emb_norm = self.pre_fc_norm_embedding(inputs_embeds)
    emb_proj = self.fc_embedding(emb_norm)

    # Accept either `[B, S, D]` (`LlmLiteRtMtpDrafter`) or `[B, S, hc * D]`.
    if hidden_states.shape[-1] == self.hidden_size:
      h_streams = hidden_states.repeat(1, 1, self.hc_count)
    else:
      h_streams = hidden_states
    h_norm = self.pre_fc_norm_hidden(h_streams)
    h_flat = h_norm.reshape(
        batch_size, seq_len * self.hc_count, self.hidden_size
    )
    h_proj = self.fc_hidden(h_flat).reshape(
        batch_size, seq_len, self.hc_count * self.hidden_size
    )
    fused_streams = h_proj + emb_proj.repeat(1, 1, self.hc_count)

    position_embeddings = self.rotary_emb(emb_proj, position_ids=positions)
    layer_out = self.layers[0](
        fused_streams,
        position_embeddings,
        positions=positions,
        past_key_values=past_key_values,
        attention_mask=attention_mask,
    )
    mixed_final = self.hyper_connection_mixer(
        layer_out, batch_size=batch_size, seq_len=seq_len
    )
    assert isinstance(mixed_final, torch.Tensor)
    return mixed_final


def _get_text_config(model: nn.Module) -> Any:
  """Extracts text config from either CausalLM or ConditionalGeneration."""
  cfg = getattr(model, "config", None)
  if cfg is not None and hasattr(cfg, "text_config"):
    return cfg.text_config
  if hasattr(model, "model") and hasattr(model.model, "language_model"):
    return model.model.language_model.config
  if hasattr(model, "model") and hasattr(model.model, "config"):
    return model.model.config
  return cfg


def _get_lm_head(model: nn.Module) -> nn.Linear:
  """Returns LM head Linear layer from `model`."""
  if hasattr(model, "get_output_embeddings"):
    out_emb = model.get_output_embeddings()
    if out_emb is not None:
      return out_emb
  return model.lm_head  # type: ignore[return-value]


class LiteRTExportableModuleForQwen4ExpMtpDrafter(nn.Module):
  """Exportable MTP drafter satisfying `LlmLiteRtMtpDrafter`'s contract.

  Signature 0 (`mtp_drafter`):
    Inputs:
      - `activations`: `float32` `[1, 1, 2 * D]` = `concat(embed, prev_act)`.
      - `input_pos`: `int32` `[1]` = `[position - 1]`.
    Outputs:
      - `logits`: `float32` `[1, 1, vocab_size]`.
      - `projected_activations`: `float32` `[1, 1, D]`.
  """

  def __init__(self, model: nn.Module):
    """Initializes the MTP drafter wrapper aligned to `model` device/dtype."""
    super().__init__()
    text_config = _get_text_config(model)
    self.text_config = modeling_qwen4_exp_static.unwrap_config(text_config)
    self.hidden_size = int(self.text_config.hidden_size)

    src_param = next(model.parameters(), None)
    is_meta = src_param is not None and src_param.is_meta
    target_dtype = src_param.dtype if src_param is not None else torch.float32

    src_lm_head = _get_lm_head(model)
    if is_meta:
      with weights_loader_lib.init_params_on_meta():
        self.mtp = Qwen4ExpStaticMtpBlock(self.text_config)
        self.mtp_lm_head = nn.Linear(
            self.hidden_size, src_lm_head.out_features, bias=False
        )
      weights_loader_lib.cast_params_(self, target_dtype)
    else:
      self.mtp = Qwen4ExpStaticMtpBlock(self.text_config).to(dtype=target_dtype)
      self.mtp_lm_head = nn.Linear(
          self.hidden_size,
          src_lm_head.out_features,
          bias=False,
          dtype=target_dtype,
      )
      with torch.no_grad():
        self.mtp_lm_head.weight.copy_(src_lm_head.weight)

  @property
  def device(self) -> torch.device:
    """Device of parameters/buffers (`meta` for Converter V2)."""
    first_device = None
    for t in itertools.chain(self.parameters(), self.buffers()):
      if t.device.type == "meta":
        return t.device
      if first_device is None:
        first_device = t.device
    return first_device if first_device is not None else torch.empty(0).device

  def forward(
      self,
      activations: torch.Tensor,
      input_pos: torch.Tensor,
  ) -> dict[str, torch.Tensor]:
    """Runs one stateless draft step for `LlmLiteRtMtpDrafter`."""
    compute_dtype = next(self.mtp.parameters()).dtype
    acts = activations.to(dtype=compute_dtype)
    inputs_embeds = acts[:, :, : self.hidden_size]
    prev_hidden = acts[:, :, self.hidden_size :]
    positions = input_pos.unsqueeze(0)
    projected = self.mtp(inputs_embeds, prev_hidden, positions=positions)
    logits = self.mtp_lm_head(projected)
    return {
        "logits": logits.to(torch.float32),
        "projected_activations": projected.to(torch.float32),
    }

  def get_sample_inputs(
      self,
      model_config: Any,
      export_config: Any,
      **kwargs: Any,
  ) -> dict[str, tuple[dict[str, torch.Tensor], dict[str, Any]]]:
    """Returns sample inputs for `export_additional_models_impl`."""
    del model_config, export_config, kwargs
    device = self.device
    sample_inputs = {
        "activations": torch.zeros(
            (1, 1, 2 * self.hidden_size),
            dtype=torch.float32,
            device=device,
        ),
        "input_pos": torch.zeros((1,), dtype=torch.int32, device=device),
    }
    return {"mtp_drafter": (sample_inputs, {})}
