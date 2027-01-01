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
"""Export-specific pieces of the NemoChonk extension.

Weight codecs for the routed experts.
"""

import torch

# MXFP4: 4-bit E2M1 codes (sign, 2 exponent bits, 1 mantissa bit) with one
# shared power-of-two scale per block of consecutive input elements.
E2M1_VALUES = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)  # pyformat: disable
MXFP4_BLOCK = 32
_UE8M0_BIAS = 127
_UE8M0_NAN = 255


def mxfp4_decode(
    codes_u8: torch.Tensor, scales_u8: torch.Tensor
) -> torch.Tensor:
  """Decodes packed MXFP4 weights to float32.

  Byte `i` of a row holds element `2 * i` in its low nibble and element
  `2 * i + 1` in its high nibble. Each block of `MXFP4_BLOCK` consecutive
  elements shares one scale byte `e`, an exponent: the scale is
  `2 ** (e - 127)`, and `e == 255` decodes to a zero scale.

  Args:
    codes_u8: uint8 `[..., K / 2]` packed codes.
    scales_u8: uint8 `[..., K / MXFP4_BLOCK]` block exponents.

  Returns:
    float32 `[..., K]`.

  Raises:
    NotImplementedError: If an input is a meta tensor (no data to decode).
    ValueError: If the dtypes or shapes are not those of packed MXFP4.
  """
  if codes_u8.is_meta or scales_u8.is_meta:
    raise NotImplementedError("MXFP4 decoding needs tensor data.")
  if codes_u8.dtype != torch.uint8 or scales_u8.dtype != torch.uint8:
    raise ValueError("MXFP4 codes and scales must have dtype uint8.")
  leading = tuple(codes_u8.shape[:-1])
  k = codes_u8.shape[-1] * 2
  if k % MXFP4_BLOCK != 0:
    raise ValueError(
        f"MXFP4 row length must be a multiple of {MXFP4_BLOCK}, got {k}."
    )
  if tuple(scales_u8.shape) != (*leading, k // MXFP4_BLOCK):
    raise ValueError(
        f"MXFP4 scales shape {tuple(scales_u8.shape)} does not match codes"
        f" shape {tuple(codes_u8.shape)}."
    )
  nibbles = torch.stack((codes_u8 & 0x0F, codes_u8 >> 4), dim=-1)
  values = torch.tensor(E2M1_VALUES, dtype=torch.float32)[
      nibbles.to(torch.long)
  ]
  exponents = scales_u8.to(torch.int32) - _UE8M0_BIAS
  scales = torch.ldexp(
      torch.ones(scales_u8.shape, dtype=torch.float32), exponents
  )
  scales = torch.where(
      scales_u8 == _UE8M0_NAN, torch.zeros_like(scales), scales
  )
  values = values.reshape(*leading, k // MXFP4_BLOCK, MXFP4_BLOCK)
  return (values * scales.unsqueeze(-1)).reshape(*leading, k)
