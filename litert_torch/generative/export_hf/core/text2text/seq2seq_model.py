from __future__ import annotations

import abc

from litert_torch.backend.composite import StableHLOCompositeBuilder
from litert_torch.generative.export_hf.core import exportable_module_config
import torch
from torch.nn import functional as F
import transformers


class Seq2SeqLayerNorm(torch.nn.Module):
  """Custom LayerNorm with SHLO composite ops for GPU inference."""

  def __init__(
      self,
      normalized_shape: torch.Size,
      eps: float,
      weight: torch.Tensor,
      bias: torch.Tensor,
  ):
    super().__init__()
    self._normalized_shape = normalized_shape
    self._eps = eps
    self._weight = torch.nn.Parameter(weight, requires_grad=False)
    self._bias = torch.nn.Parameter(
        bias if bias is not None else torch.zeros_like(weight),
        requires_grad=False,
    )
    self._attr = {
        "sub_type": 1,  # LayerNorm
        "epsilon": self._eps,
    }

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    composite = StableHLOCompositeBuilder("odml.group_norm", self._attr)
    x, w, b = composite.mark_inputs(x, self._weight, self._bias)
    y = F.layer_norm(x, self._normalized_shape, w, b, self._eps)
    y = composite.mark_outputs(y)
    return y


class Seq2SeqRMSNorm(torch.nn.Module):
  """Custom RMSNorm with SHLO composite ops for GPU inference."""

  def __init__(
      self, eps: float, weight: torch.Tensor, center_weight: bool = False
  ):
    super().__init__()
    self._eps = eps
    self._weight = torch.nn.Parameter(
        weight + 1.0 if center_weight else weight, requires_grad=False
    )
    self._attr = {"epsilon": self._eps}

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    composite = StableHLOCompositeBuilder("odml.rms_norm", self._attr)
    x, w = composite.mark_inputs(x, self._weight)
    y = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self._eps) * w
    y = composite.mark_outputs(y)
    return y


def _sdpa(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    is_causal: bool | None = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
  """Implements SDPA with SHLO composite ops for GPU inference."""
  attrs = {"scale": scaling}
  composite = StableHLOCompositeBuilder(
      "odml.scaled_dot_product_attention", attrs
  )

  q = query.float().transpose(1, 2)
  k = key.float().transpose(1, 2)
  v = value.float().transpose(1, 2)
  if attention_mask is None:
    q, k, v = composite.mark_inputs(q, k, v)
  else:
    q, k, v, attention_mask = composite.mark_inputs(q, k, v, attention_mask)

  q = q.transpose(1, 2)
  k = k.transpose(1, 2)
  v = v.transpose(1, 2)
  y, _ = transformers.integrations.sdpa_attention.sdpa_attention_forward(
      module, q, k, v, attention_mask, dropout, scaling, is_causal, **kwargs
  )

  y = composite.mark_outputs(y)
  return y, None


def get_causal_mask(num_tokens: int) -> torch.Tensor:
  """Returns a causal mask of float32 in [1, 1, num_tokens, num_tokens]."""
  cond = torch.tril(torch.ones((num_tokens, num_tokens), dtype=torch.bool))
  cond = cond.unsqueeze(0).unsqueeze(0)
  return torch.where(cond, 0.0, -torch.inf).to(torch.float32)


class Seq2SeqModel(abc.ABC):
  """Base class of Seq2Seq models to be converted to tflite."""

  def __init__(
      self,
      export_config: (
          exportable_module_config.ExportableModuleConfig | None
      ) = None,
  ):
    self.export_config = export_config

  @abc.abstractmethod
  def get_encoder(self) -> torch.nn.Module:
    """Returns the encoder to be converted to 'encode' subgraph in tflite."""
    raise NotImplementedError()

  @abc.abstractmethod
  def get_decoder(self) -> torch.nn.Module:
    """Returns the decoder to be converted to 'decode' subgraph in tflite."""
    raise NotImplementedError()

  @abc.abstractmethod
  def get_encoder_sample_input(self, seq_len: int) -> dict[str, torch.Tensor]:
    """Builds the encoder inputs as sample args for conversion."""
    raise NotImplementedError()

  @abc.abstractmethod
  def get_decoder_sample_input(
      self,
      encoder_output: torch.Tensor,
      num_tokens: int,
      stateful: bool = False,
  ) -> dict[str, torch.Tensor]:
    """Builds the decoder inputs as sample args for conversion."""
    raise NotImplementedError()

  def get_max_seq_len(self) -> int | None:
    """Returns the max sequence length the model can represent, or None if unbounded."""
    return None

  def _get_norm_replacement(self, child: torch.nn.Module):
    """Maps a norm module to its composite replacement. Override per-arch if needed."""
    if isinstance(child, torch.nn.LayerNorm):
      weight = (
          child.weight
          if child.elementwise_affine
          else torch.ones(child.normalized_shape)
      )
      bias = (
          child.bias
          if child.elementwise_affine and child.bias is not None
          else torch.zeros_like(weight)
      )
      return Seq2SeqLayerNorm(child.normalized_shape, child.eps, weight, bias)
    # Note: No plan RMSNorm since not relevant seq2seq models use it in HF transformers according to AI
    if (
        hasattr(child, "variance_epsilon")
        and getattr(child, "bias", None) is None
    ):
      return Seq2SeqRMSNorm(child.variance_epsilon, child.weight)
    elif (
        hasattr(child, "eps")
        and not hasattr(child, "variance_epsilon")
        and getattr(child, "bias", None) is None
        and hasattr(child, "weight")
    ):
      return Seq2SeqRMSNorm(child.eps, child.weight, center_weight=True)
    return None

  def _replace_normalizations(self, module: torch.nn.Module):
    """Replaces normalizations with composite ops for GPU inference."""
    for name, child in list(module.named_children()):
      replacement = self._get_norm_replacement(child)
      if replacement is not None:
        setattr(module, name, replacement)
      else:
        self._replace_normalizations(child)
