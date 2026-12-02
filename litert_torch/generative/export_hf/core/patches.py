# Copyright 2025 The LiteRT Torch Authors.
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
"""Patches for transformers."""


from litert_torch.generative.layers import normalization
import torch
import transformers


class RMSNorm(torch.nn.Module):
  """RMSNorm Layer."""

  def __init__(self, hidden_size, eps=1e-6):
    """RMSNorm Layer."""
    super().__init__()
    self.weight = torch.nn.Parameter(torch.ones(hidden_size))
    self.variance_epsilon = eps
    self.hidden_size = hidden_size

  def forward(self, hidden_states):
    dtype = hidden_states.dtype
    hidden_states = hidden_states.to(torch.float32)
    hidden_states = normalization.rms_norm_with_hlfb(
        hidden_states,
        self.weight,
        self.variance_epsilon,
        torch.ones(
            (self.hidden_size,),
            dtype=torch.float32,
            device=hidden_states.device,
        ),
    )
    return hidden_states.to(dtype)

  def extra_repr(self):
    return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


# TODO(weiyiw): Add model specific patches to cover more models.
def _use_kernel_forward_from_hub(layer_name):

  def decorator(cls):
    if layer_name == "RMSNorm":
      return RMSNorm
    return cls

  return decorator


def _use_kernelized_func(*args, **kwargs):
  """No-op replacement for `use_kernelized_func`.

  `_use_kernel_forward_from_hub` returns decorated functions (e.g.
  `apply_rotary_pos_emb`) unchanged, without the `kernel_layer_name` attribute
  that the `kernels` implementation of `use_kernelized_func` requires. Hub
  kernels are never used for export, so the decorator is a no-op, as it is in
  transformers when `kernels` is not installed. Since transformers 5.25,
  `kernels` is a required dependency, and without this replacement importing
  e.g. `modeling_granitemoehybrid` raises `ValueError: Function
  `apply_rotary_pos_emb` is not decorated with @use_kernel_forward_from_hub`.

  Args:
    *args: The functions to attach to the decorated class; ignored.
    **kwargs: Ignored.

  Returns:
    A decorator that returns the class unchanged.
  """
  del args, kwargs

  def decorator(cls):
    return cls

  return decorator


original_use_kernel_forward_from_hub = (
    transformers.integrations.use_kernel_forward_from_hub
)

transformers.integrations.use_kernel_forward_from_hub = (
    _use_kernel_forward_from_hub
)

# `use_kernelized_func` is not available in transformers v4.
original_use_kernelized_func = getattr(
    transformers.integrations, "use_kernelized_func", None
)

if original_use_kernelized_func is not None:
  transformers.integrations.use_kernelized_func = _use_kernelized_func
