# Copyright 2024 The LiteRT Torch Authors.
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
"""Provides lowering for coreaten to stablehlo for Convolution."""

from typing import Optional

from litert_torch.backend.lowerings import registry
from litert_torch.backend.lowerings import utils
from litert_converter.mlir import ir
from litert_converter.mlir.dialects import stablehlo
import torch


def make_padding(padding):
  """Change the padding from pytorch to stablehlo style.

  Stablehlo allows start and end padding for each dimension while aten only
  allows symmetric padding and so only has one number per dimension.

  Args:
    padding: The padding of the convolution

  Returns:
    The padding in stablehlo style
  """
  return tuple((p, p) for p in padding)


def create_conv_dimension_numbers(lhs, transposed: bool = False):
  """Create the dimension numbers for the convolution.

  Args:
    lhs: The input tensor
    transposed: Whether the convolution is transposed

  Returns:
    The dimension numbers for the convolution
  """
  num_spatial_dims = len(lhs.type.shape) - 2
  spatial_dimensions = []
  for i in range(0, num_spatial_dims):
    spatial_dimensions.append(i + 2)

  # Regular kernels are OIHW
  # TransposedConv kernels are IOHW
  dimension_numbers = stablehlo.ConvDimensionNumbers.get(
      input_batch_dimension=0,
      input_feature_dimension=1,
      input_spatial_dimensions=spatial_dimensions,
      kernel_input_feature_dimension=0 if transposed else 1,
      kernel_output_feature_dimension=1 if transposed else 0,
      kernel_spatial_dimensions=spatial_dimensions,
      output_batch_dimension=0,
      output_feature_dimension=1,
      output_spatial_dimensions=spatial_dimensions,
  )
  return dimension_numbers


def _build_grouped_transpose_conv(
    lctx,
    output_type: ir.RankedTensorType,
    lhs: ir.Value,
    rhs: ir.Value,
    stride: list[int],
    padding: list[int],
    dilation: list[int],
    output_padding: list[int],
    groups: int,
):
  # The converter sends grouped transposed convolutions that look like an
  # upsample to RESIZE_BILINEAR, which drops the weights.
  lhs_shape = list(lhs.type.shape)
  rhs_shape = list(rhs.type.shape)
  rank = len(lhs_shape)
  c_in_per_group = lhs_shape[1] // groups
  group_output_shape = list(output_type.shape)
  group_output_shape[1] //= groups
  group_output_type = ir.RankedTensorType.get(
      group_output_shape, output_type.element_type
  )
  results = []
  for g in range(groups):
    lo = g * c_in_per_group
    hi = lo + c_in_per_group
    lhs_g = stablehlo.slice(
        lhs,
        [0, lo] + [0] * (rank - 2),
        [lhs_shape[0], hi] + lhs_shape[2:],
        [1] * rank,
    )
    rhs_g = stablehlo.slice(
        rhs, [lo] + [0] * (rank - 1), [hi] + rhs_shape[1:], [1] * rank
    )
    results.append(
        build_transpose_conv(
            lctx,
            group_output_type,
            lhs_g,
            rhs_g,
            stride,
            padding,
            dilation,
            output_padding,
            1,
        )
    )
  return stablehlo.concatenate(results, 1)


def build_transpose_conv(
    lctx,
    output_type: ir.RankedTensorType,
    lhs: ir.Value,
    rhs: ir.Value,
    stride: list[int],
    padding: list[int],
    dilation: list[int],
    output_padding: list[int],
    groups: int,
):
  if groups > 1:
    return _build_grouped_transpose_conv(
        lctx,
        output_type,
        lhs,
        rhs,
        stride,
        padding,
        dilation,
        output_padding,
        groups,
    )
  del lctx
  lhs_type: ir.RankedTensorType = lhs.type
  num_spatial_dims = len(lhs_type.shape) - 2
  rhs = stablehlo.reverse(rhs, list(range(2, 2 + num_spatial_dims)))

  kernel_size = rhs.type.shape
  effective_kernel = [
      dilation[dim] * (kernel_size[dim + 2] - 1) + 1
      for dim in range(num_spatial_dims)
  ]
  full_size = [
      (lhs_type.shape[dim + 2] - 1) * stride[dim] + effective_kernel[dim]
      for dim in range(num_spatial_dims)
  ]
  has_output_padding = bool(output_padding) and any(output_padding)
  # The converter only legalizes SAME (in * stride) and VALID (full) output
  # sizes. Other sizes either fail to legalize or, when one spatial dim is
  # upsampled, are rewritten to RESIZE_BILINEAR, which ignores the weights.
  is_tfl_native = not has_output_padding and all(
      padding[dim] == 0
      or full_size[dim] - 2 * padding[dim]
      == lhs_type.shape[dim + 2] * stride[dim]
      for dim in range(num_spatial_dims)
  )
  if is_tfl_native:
    conv_padding = [
        effective_kernel[dim] - 1 - padding[dim]
        for dim in range(num_spatial_dims)
    ]
    conv_shape = list(output_type.shape)
  else:
    conv_padding = [effective_kernel[dim] - 1 for dim in range(num_spatial_dims)]
    conv_shape = list(output_type.shape)
    for dim in range(num_spatial_dims):
      conv_shape[dim + 2] = full_size[dim]
  conv_output_type = ir.RankedTensorType.get(
      conv_shape, output_type.element_type
  )

  if num_spatial_dims == 1:
    # TFLite schema only natively supports 2D spatial TRANSPOSE_CONV.
    # Expand 1D spatial tensors [N, C, L] to 2D [N, C, 1, L], perform 2D
    # transposed conv, and reshape back to 1D [N, C, L'].
    lhs_2d_type = ir.RankedTensorType.get(
        [lhs_type.shape[0], lhs_type.shape[1], 1, lhs_type.shape[2]],
        lhs_type.element_type,
    )
    lhs_2d = stablehlo.ReshapeOp(lhs_2d_type, lhs).result

    rhs_2d_type = ir.RankedTensorType.get(
        [rhs.type.shape[0], rhs.type.shape[1], 1, rhs.type.shape[2]],
        rhs.type.element_type,
    )
    rhs_2d = stablehlo.ReshapeOp(rhs_2d_type, rhs).result

    conv_2d_out_type = ir.RankedTensorType.get(
        [conv_shape[0], conv_shape[1], 1, conv_shape[2]],
        output_type.element_type,
    )

    conv_2d_res = stablehlo.convolution(
        result=conv_2d_out_type,
        lhs=lhs_2d,
        rhs=rhs_2d,
        dimension_numbers=create_conv_dimension_numbers(lhs_2d, True),
        feature_group_count=1,
        batch_group_count=1,
        padding=make_padding([0, conv_padding[0]]),
        lhs_dilation=[1, stride[0]],
        rhs_dilation=[1, dilation[0]],
    )
    res = stablehlo.ReshapeOp(conv_output_type, conv_2d_res).result
  else:
    res = stablehlo.convolution(
        result=conv_output_type,
        lhs=lhs,
        rhs=rhs,
        dimension_numbers=create_conv_dimension_numbers(lhs, True),
        feature_group_count=1,
        batch_group_count=1,
        padding=make_padding(conv_padding),
        lhs_dilation=stride,
        rhs_dilation=dilation,
    )

  if is_tfl_native:
    return res

  rank = len(output_type.shape)
  start = [0] * rank
  limit = list(conv_shape)
  edge_high = [0] * rank
  for dim in range(num_spatial_dims):
    end = padding[dim] + output_type.shape[dim + 2]
    start[dim + 2] = padding[dim]
    limit[dim + 2] = min(end, conv_shape[dim + 2])
    edge_high[dim + 2] = end - limit[dim + 2]
  res = stablehlo.slice(res, start, limit, [1] * rank)
  if any(edge_high):
    res = stablehlo.pad(
        res,
        utils.splat(0, output_type.element_type, []),
        edge_padding_low=[0] * rank,
        edge_padding_high=edge_high,
        interior_padding=[0] * rank,
    )
  return res


# convolution(Tensor input, Tensor weight, Tensor? bias, SymInt[] stride,
#   SymInt[] padding, SymInt[] dilation, bool transposed,
#   SymInt[] output_padding, SymInt groups) -> Tensor
@registry.lower(torch.ops.aten.convolution)
def _aten_convolution(
    lctx,
    lhs: ir.Value,
    rhs: ir.Value,
    bias: Optional[ir.Value],
    stride: list[int],
    padding: list[int],
    dilation: list[int],
    transposed: bool,
    output_padding: list[int],
    groups: int,
):

  # TODO(b/365559296) Add support for output_padding on regular convs
  if not transposed and any(output_padding):
    raise NotImplementedError(
        "Output padding on regular convolution is not implemented."
    )

  out_aval = lctx.node.meta.get("tensor_meta") or lctx.node.meta.get("val")
  lhs_type: ir.RankedTensorType = lhs.type
  output_type = ir.RankedTensorType.get(out_aval.shape, lhs_type.element_type)

  num_spatial_dims = len(lhs_type.shape) - 2

  # If the padding is a single value, we assume it is applied to all spatial
  # dimensions.
  if len(padding) == 1 and num_spatial_dims > 1:
    padding = padding * num_spatial_dims

  if transposed:
    res = build_transpose_conv(
        lctx,
        output_type,
        lhs,
        rhs,
        stride,
        padding,
        dilation,
        output_padding,
        groups,
    )
  else:
    res = stablehlo.convolution(
        result=output_type,
        lhs=lhs,
        rhs=rhs,
        dimension_numbers=create_conv_dimension_numbers(lhs),
        feature_group_count=groups,
        batch_group_count=1,
        window_strides=stride,
        padding=make_padding(padding),
        rhs_dilation=dilation,
    )

  if bias is not None:
    # broadcast [C] to [NCHW]
    broadcasted_bias = stablehlo.broadcast_in_dim(
        output_type, bias, ir.DenseI64ArrayAttr.get([1])
    )
    res = stablehlo.add(
        lhs=res,
        rhs=broadcasted_bias,
    )

  return res
