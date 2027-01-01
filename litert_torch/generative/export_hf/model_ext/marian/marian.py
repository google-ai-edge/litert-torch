"""Marian (MarianMTModel) wrapper."""

import math

import litert_torch.generative.custom_ops.dynamic_update_slice as tfl_dus
from litert_torch.generative.export_hf.core import exportable_module_config
from litert_torch.generative.export_hf.core.text2text import seq2seq_model
import torch
import transformers


class MarianEncoder(torch.nn.Module):
  """Traceable encoder wrapper around HF MarianEncoder."""

  def __init__(self, model: transformers.MarianMTModel):
    super().__init__()
    self._encoder = model.get_encoder()

  def forward(
      self, input_ids: torch.Tensor, attention_mask: torch.Tensor
  ) -> dict[str, torch.Tensor]:
    encoder = self._encoder
    inputs_embeds = encoder.embed_tokens(input_ids) * encoder.embed_scale
    positions = encoder.embed_positions(inputs_embeds.shape[:-1])
    hidden_states = inputs_embeds + positions

    attn_mask = (
        1.0 - attention_mask[:, None, None, :].to(hidden_states.dtype)
    ) * torch.finfo(hidden_states.dtype).min

    for layer in encoder.layers:
      hidden_states = layer(hidden_states, attn_mask)
    return {
        "last_hidden_state": hidden_states,
    }


class MarianDecoder(torch.nn.Module):
  """Traceable decoder wrapper around HF MarianDecoder."""

  def __init__(self, model: transformers.MarianMTModel):
    super().__init__()
    self._model = model
    decoder = model.get_decoder()
    self._num_layers = len(decoder.layers)
    self._num_heads = model.config.decoder_attention_heads
    self._head_dim = model.config.d_model // self._num_heads
    self._embed_scale = (
        math.sqrt(self._model.config.d_model)
        if self._model.config.scale_embedding
        else 1.0
    )
    self.register_buffer(
        "_pos",
        torch.arange(model.config.max_position_embeddings),
        persistent=False,
    )

  def forward(
      self,
      encoder_hidden_states,
      encoder_attention_mask,
      input_ids,
      causal_mask=None,
      step=None,
      kv_cache=None,
  ) -> dict[str, torch.Tensor]:
    if kv_cache is None:
      return self._forward_stateless(
          encoder_hidden_states,
          encoder_attention_mask,
          input_ids,
          causal_mask,
      )
    return self._forward_stateful(
        encoder_hidden_states,
        encoder_attention_mask,
        input_ids,
        step,
        kv_cache,
    )

  def _forward_stateless(
      self,
      encoder_hidden_states,
      encoder_attention_mask,
      input_ids,
      causal_mask,
  ):
    decoder = self._model.get_decoder()
    hidden_states = decoder.embed_tokens(input_ids.long()) * self._embed_scale
    hidden_states = hidden_states + decoder.embed_positions(
        input_ids.shape, cache_length=0
    )

    cross_mask = (
        1.0 - encoder_attention_mask[:, None, None, :].to(hidden_states.dtype)
    ) * torch.finfo(hidden_states.dtype).min

    for layer in decoder.layers:
      hidden_states = layer(
          hidden_states,
          causal_mask,
          encoder_hidden_states,
          encoder_attention_mask=cross_mask,
      )

    logits = self._model.lm_head(hidden_states) + self._model.final_logits_bias
    return {"logits": logits}

  def _forward_stateful(
      self,
      encoder_hidden_states,
      encoder_attention_mask,
      input_ids,
      step,
      kv_cache,
  ):
    decoder = self._model.get_decoder()
    hidden_states = decoder.embed_tokens(input_ids.long()) * self._embed_scale
    hidden_states = hidden_states + decoder.embed_positions(
        (1, 1), position_ids=step.reshape(1)
    )

    seq_len = kv_cache.shape[3]
    causal_mask = torch.where(
        self._pos[:seq_len].reshape(1, 1, 1, seq_len)
        <= step.reshape(1, 1, 1, 1),
        torch.zeros(1, dtype=hidden_states.dtype, device=hidden_states.device),
        torch.tensor(
            -torch.inf, dtype=hidden_states.dtype, device=hidden_states.device
        ),
    )
    cross_mask = (
        1.0 - encoder_attention_mask[:, None, None, :].to(hidden_states.dtype)
    ) * torch.finfo(hidden_states.dtype).min

    zeros = torch.zeros((), dtype=torch.int32, device=step.device)
    start_indices = [zeros, zeros, step.reshape(()).to(torch.int32), zeros]

    new_kv = []
    for i, layer in enumerate(decoder.layers):
      k_cache = kv_cache[2 * i]  # (1, H, S, D)
      v_cache = kv_cache[2 * i + 1]

      residual = hidden_states
      q = layer.self_attn.q_proj(hidden_states) * layer.self_attn.scaling
      q = q.view(1, 1, self._num_heads, self._head_dim).transpose(1, 2)
      k = layer.self_attn.k_proj(hidden_states)
      k = k.view(1, 1, self._num_heads, self._head_dim).transpose(1, 2)
      v = layer.self_attn.v_proj(hidden_states)
      v = v.view(1, 1, self._num_heads, self._head_dim).transpose(1, 2)

      k_cache = tfl_dus.dynamic_update_slice(k_cache, k, start_indices)
      v_cache = tfl_dus.dynamic_update_slice(v_cache, v, start_indices)
      new_kv += [k_cache, v_cache]

      attn = torch.matmul(q, k_cache.transpose(2, 3)) + causal_mask
      attn = torch.softmax(attn, dim=-1)
      attn = torch.matmul(attn, v_cache)
      attn = attn.transpose(1, 2).reshape(1, 1, -1)
      hidden_states = residual + layer.self_attn.out_proj(attn)
      hidden_states = layer.self_attn_layer_norm(hidden_states)

      residual = hidden_states
      q = layer.encoder_attn.q_proj(hidden_states) * layer.encoder_attn.scaling
      q = q.view(1, 1, self._num_heads, self._head_dim).transpose(1, 2)
      ck = layer.encoder_attn.k_proj(encoder_hidden_states)
      ck = ck.view(1, -1, self._num_heads, self._head_dim).transpose(1, 2)
      cv = layer.encoder_attn.v_proj(encoder_hidden_states)
      cv = cv.view(1, -1, self._num_heads, self._head_dim).transpose(1, 2)

      attn = torch.matmul(q, ck.transpose(2, 3)) + cross_mask
      attn = torch.softmax(attn, dim=-1)
      attn = torch.matmul(attn, cv)
      attn = attn.transpose(1, 2).reshape(1, 1, -1)
      hidden_states = residual + layer.encoder_attn.out_proj(attn)
      hidden_states = layer.encoder_attn_layer_norm(hidden_states)

      residual = hidden_states
      hidden_states = layer.fc2(layer.activation_fn(layer.fc1(hidden_states)))
      hidden_states = residual + hidden_states
      hidden_states = layer.final_layer_norm(hidden_states)

    logits = self._model.lm_head(hidden_states) + self._model.final_logits_bias
    next_step = (step + 1).to(torch.int32)
    return {
        "logits": logits,
        "next_step": next_step,
        "kv_cache": torch.stack(new_kv),
    }


class Marian(seq2seq_model.Seq2SeqModel):
  """Seq2SeqModel implementation for MarianMTModel."""

  def __init__(
      self,
      model_path: str,
      export_config: (
          exportable_module_config.ExportableModuleConfig | None
      ) = None,
  ):
    super().__init__(
        export_config=export_config,
    )
    self._model = (
        transformers.MarianMTModel.from_pretrained(model_path).float().eval()
    )
    self._replace_normalizations(self._model)
    self._encoder = MarianEncoder(self._model).eval()
    self._decoder = MarianDecoder(self._model).eval()

  def get_encoder(self) -> torch.nn.Module:
    return self._encoder

  def get_decoder(self) -> torch.nn.Module:
    return self._decoder

  def get_encoder_sample_input(self, seq_len: int):
    self._check_seq_len(seq_len)
    input_ids = torch.zeros((1, seq_len), dtype=torch.int32)
    attention_mask = torch.ones((1, seq_len), dtype=torch.int32)
    inputs = {"input_ids": input_ids, "attention_mask": attention_mask}
    return inputs

  def get_decoder_sample_input(
      self, enc_out: torch.Tensor, num_tokens: int, stateful: bool = False
  ):
    self._check_seq_len(num_tokens)
    enc_mask = torch.ones((1, enc_out.shape[1]), dtype=torch.int32)
    tokens = torch.zeros((1, num_tokens), dtype=torch.int32)

    inputs = {
        "encoder_hidden_states": enc_out,
        "encoder_attention_mask": enc_mask,
        "input_ids": tokens,
    }
    if stateful:
      inputs["step"] = torch.zeros((1,), dtype=torch.int32)
      inputs["kv_cache"] = torch.zeros(
          (
              2 * self._model.config.decoder_layers,
              1,
              self._model.config.decoder_attention_heads,
              (
                  self.export_config.max_output_len
                  if self.export_config is not None
                  else self.get_max_seq_len() or 128
              ),
              self._model.config.d_model
              // self._model.config.decoder_attention_heads,
          ),
          dtype=torch.float32,
      )
    else:
      inputs["causal_mask"] = seq2seq_model.get_causal_mask(num_tokens)
    return inputs

  def get_max_seq_len(self) -> int | None:
    return getattr(self._model.config, "max_position_embeddings", None)

  def _check_seq_len(self, seq_len: int) -> None:
    max_len = self.get_max_seq_len()
    if max_len is not None and seq_len > max_len:
      raise ValueError(
          f"seq_len={seq_len} exceeds max_position_embeddings={max_len}"
      )
