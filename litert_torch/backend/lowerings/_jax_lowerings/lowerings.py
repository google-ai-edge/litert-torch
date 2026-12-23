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
"""ATen ops implemented in JAX."""

import functools
import logging

import jax
import jax.numpy as jnp
from litert_torch.backend import export_utils
from litert_torch.backend import jax_bridge
from litert_torch.backend.lowerings import context
from litert_torch.backend.lowerings import registry
from litert_torch.backend.lowerings._jax_lowerings import torchax_ops
from litert_converter.mlir import ir
import numpy as np
import torch

LoweringContext = context.LoweringContext


@functools.cache
def _log_usage(op):
  logging.info("Use JAX lowering: %s", str(op))


def lower_by_jax(op, ir_input_names=None):
  def inner(lowering):
    bridged = jax_bridge.wrap(lowering, ir_input_names)

    @registry.lower(op)
    def _jax_lowering(lctx, *args, **kwargs):
      _log_usage(op)
      return bridged(lctx, *args, **kwargs)

    return lowering

  return inner


def lower_by_torchax(op):
  return lower_by_jax(op)(torchax_ops.ALL_OPS[op])


lower_by_torchax(torch.ops.aten._adaptive_avg_pool2d)
lower_by_torchax(torch.ops.aten._adaptive_avg_pool3d)
lower_by_torchax(torch.ops.aten._cdist_forward)
lower_by_torchax(torch.ops.aten._local_scalar_dense)
lower_by_torchax(torch.ops.aten._log_softmax)
lower_by_torchax(torch.ops.aten._pdist_forward)
lower_by_torchax(torch.ops.aten._softmax)
lower_by_torchax(torch.ops.aten._unsafe_index)
lower_by_torchax(torch.ops.aten._unsafe_view)
lower_by_torchax(torch.ops.aten.acos)
lower_by_torchax(torch.ops.aten.acosh)
lower_by_torchax(torch.ops.aten.addbmm.default)
lower_by_torchax(torch.ops.aten.addmm)
lower_by_torchax(torch.ops.aten.addmv)
lower_by_torchax(torch.ops.aten.alias)
lower_by_torchax(torch.ops.aten.allclose)
lower_by_torchax(torch.ops.aten.amax)
lower_by_torchax(torch.ops.aten.amin)
lower_by_torchax(torch.ops.aten.any)
lower_by_torchax(torch.ops.aten.arange.default)
lower_by_torchax(torch.ops.aten.arange.start)
lower_by_torchax(torch.ops.aten.arange.start_step)
lower_by_torchax(torch.ops.aten.argmax)
lower_by_torchax(torch.ops.aten.argmin)
lower_by_torchax(torch.ops.aten.as_strided)
lower_by_torchax(torch.ops.aten.as_strided_copy)
lower_by_torchax(torch.ops.aten.asin)
lower_by_torchax(torch.ops.aten.asinh)
lower_by_torchax(torch.ops.aten.atan)
lower_by_torchax(torch.ops.aten.atan2)
lower_by_torchax(torch.ops.aten.atanh)
lower_by_torchax(torch.ops.aten.avg_pool2d)
lower_by_torchax(torch.ops.aten.avg_pool3d)
lower_by_torchax(torch.ops.aten.bitwise_and)
lower_by_torchax(torch.ops.aten.bitwise_not)
lower_by_torchax(torch.ops.aten.bitwise_or)
lower_by_torchax(torch.ops.aten.bitwise_xor)
lower_by_torchax(torch.ops.aten.bmm)
lower_by_torchax(torch.ops.aten.ceil)
lower_by_torchax(torch.ops.aten.clamp.Tensor)
lower_by_torchax(torch.ops.aten.clamp.default)
lower_by_torchax(torch.ops.aten.clone)
lower_by_torchax(torch.ops.aten.clone.default)
lower_by_torchax(torch.ops.aten.constant_pad_nd)
lower_by_torchax(torch.ops.aten.cos)
lower_by_torchax(torch.ops.aten.cosh)
lower_by_torchax(torch.ops.aten.cumsum)
lower_by_torchax(torch.ops.aten.detach)
lower_by_torchax(torch.ops.aten.diagonal)
lower_by_torchax(torch.ops.aten.dot)
lower_by_torchax(torch.ops.aten.embedding)
lower_by_torchax(torch.ops.aten.empty)
lower_by_torchax(torch.ops.aten.eq)
lower_by_torchax(torch.ops.aten.erf)
lower_by_torchax(torch.ops.aten.exp)
lower_by_torchax(torch.ops.aten.expand)
lower_by_torchax(torch.ops.aten.expand_copy)
lower_by_torchax(torch.ops.aten.expm1)
lower_by_torchax(torch.ops.aten.fill)
lower_by_torchax(torch.ops.aten.flip)
lower_by_torchax(torch.ops.aten.fmod)
lower_by_torchax(torch.ops.aten.full)
lower_by_torchax(torch.ops.aten.full_like)
lower_by_torchax(torch.ops.aten.gather)
lower_by_torchax(torch.ops.aten.ge)
lower_by_torchax(torch.ops.aten.gelu)
lower_by_torchax(torch.ops.aten.glu)
lower_by_torchax(torch.ops.aten.glu.default)
lower_by_torchax(torch.ops.aten.gt)
lower_by_torchax(torch.ops.aten.hardtanh)
lower_by_torchax(torch.ops.aten.index)
lower_by_torchax(torch.ops.aten.index.Tensor)
lower_by_torchax(torch.ops.aten.index_copy)
lower_by_torchax(torch.ops.aten.index_put)
lower_by_torchax(torch.ops.aten.index_select)
lower_by_torchax(torch.ops.aten.isinf)
lower_by_torchax(torch.ops.aten.isnan)
lower_by_torchax(torch.ops.aten.le)
lower_by_torchax(torch.ops.aten.leaky_relu)
lower_by_torchax(torch.ops.aten.lift_fresh_copy)
lower_by_torchax(torch.ops.aten.linalg_vector_norm)
lower_by_torchax(torch.ops.aten.log)
lower_by_torchax(torch.ops.aten.log10)
lower_by_torchax(torch.ops.aten.log1p)
lower_by_torchax(torch.ops.aten.log2)
lower_by_torchax(torch.ops.aten.logical_and)
lower_by_torchax(torch.ops.aten.logical_not)
lower_by_torchax(torch.ops.aten.logical_or)
lower_by_torchax(torch.ops.aten.logical_xor)
lower_by_torchax(torch.ops.aten.max)
lower_by_torchax(torch.ops.aten.max_pool2d_with_indices_backward)
lower_by_torchax(torch.ops.aten.maximum)
lower_by_torchax(torch.ops.aten.mean)
lower_by_torchax(torch.ops.aten.min)
lower_by_torchax(torch.ops.aten.minimum)
lower_by_torchax(torch.ops.aten.mm)
lower_by_torchax(torch.ops.aten.native_batch_norm)
lower_by_torchax(torch.ops.aten.native_layer_norm_backward)
lower_by_torchax(torch.ops.aten.ne)
lower_by_torchax(torch.ops.aten.neg)
lower_by_torchax(torch.ops.aten.nonzero)
lower_by_torchax(torch.ops.aten.outer)
lower_by_torchax(torch.ops.aten.permute)
lower_by_torchax(torch.ops.aten.permute_copy)
lower_by_torchax(torch.ops.aten.pow)
lower_by_torchax(torch.ops.aten.prod)
lower_by_torchax(torch.ops.aten.reciprocal)
lower_by_torchax(torch.ops.aten.reflection_pad1d)
lower_by_torchax(torch.ops.aten.relu)
lower_by_torchax(torch.ops.aten.remainder)
lower_by_torchax(torch.ops.aten.repeat)
lower_by_torchax(torch.ops.aten.reshape)
lower_by_torchax(torch.ops.aten.roll)
lower_by_torchax(torch.ops.aten.round)
lower_by_torchax(torch.ops.aten.rsqrt)
lower_by_torchax(torch.ops.aten.scalar_tensor)
lower_by_torchax(torch.ops.aten.scatter.src)
lower_by_torchax(torch.ops.aten.scatter.value)
lower_by_torchax(torch.ops.aten.scatter_add)
lower_by_torchax(torch.ops.aten.scatter_reduce)
lower_by_torchax(torch.ops.aten.select)
lower_by_torchax(torch.ops.aten.select_copy)
lower_by_torchax(torch.ops.aten.select_scatter)
lower_by_torchax(torch.ops.aten.sign)
lower_by_torchax(torch.ops.aten.silu)
lower_by_torchax(torch.ops.aten.sin)
lower_by_torchax(torch.ops.aten.sinh)
lower_by_torchax(torch.ops.aten.sort)
lower_by_torchax(torch.ops.aten.split)
lower_by_torchax(torch.ops.aten.split_copy)
lower_by_torchax(torch.ops.aten.split_with_sizes)
lower_by_torchax(torch.ops.aten.sqrt)
lower_by_torchax(torch.ops.aten.squeeze)
lower_by_torchax(torch.ops.aten.squeeze_copy)
lower_by_torchax(torch.ops.aten.stack)
lower_by_torchax(torch.ops.aten.sum)
lower_by_torchax(torch.ops.aten.t)
lower_by_torchax(torch.ops.aten.tan)
lower_by_torchax(torch.ops.aten.tanh)
lower_by_torchax(torch.ops.aten.tensor_split.sections)
lower_by_torchax(torch.ops.aten.to.device)
lower_by_torchax(torch.ops.aten.to.dtype)
lower_by_torchax(torch.ops.aten.transpose)
lower_by_torchax(torch.ops.aten.transpose_copy)
lower_by_torchax(torch.ops.aten.triu)
lower_by_torchax(torch.ops.aten.true_divide)
lower_by_torchax(torch.ops.aten.trunc)
lower_by_torchax(torch.ops.aten.unbind_copy)
lower_by_torchax(torch.ops.aten.unsqueeze)
lower_by_torchax(torch.ops.aten.unsqueeze.default)
lower_by_torchax(torch.ops.aten.unsqueeze_copy)
lower_by_torchax(torch.ops.aten.var.correction)
lower_by_torchax(torch.ops.aten.var_mean.correction)
lower_by_torchax(torch.ops.aten.view)
lower_by_torchax(torch.ops.aten.view_as_complex)
lower_by_torchax(torch.ops.aten.view_as_real)
lower_by_torchax(torch.ops.aten.view_copy)
lower_by_torchax(torch.ops.aten.where.ScalarOther)
lower_by_torchax(torch.ops.aten.where.ScalarSelf)
lower_by_torchax(torch.ops.prims.broadcast_in_dim)
lower_by_torchax(torch.ops.prims.var)


def _ceil_mode_padding(
    padding: list[int],
    input_shape: list[int],
    kernel_size: list[int],
    stride: list[int],
    dilation: list[int],
    ceil_mode: bool,
):
  """Creates low and high padding specification for ceil mode.

  This is for the given padding (which is symmetric). Additional high padding
  could be required when ceil mode is set.
  """
  ceil_mode_padding = []
  for i in range(len(padding)):
    left_padding = padding[i]
    right_padding = left_padding

    input_size = input_shape[2 + i]
    output_size_rem = (
        input_size + 2 * left_padding - (kernel_size[i] - 1) * dilation[i] - 1
    ) % stride[i]
    if ceil_mode and output_size_rem != 0:
      extra_padding = stride[i] - output_size_rem
      new_output_size = (
          input_size
          + left_padding
          + right_padding
          + extra_padding
          - (kernel_size[i] - 1) * dilation[i]
          - 1
          + stride[i]
          - 1
      ) // stride[i] + 1
      # Ensure that the last pooling starts inside the image.
      size_to_compare = input_size + left_padding

      if (new_output_size - 1) * stride[i] < size_to_compare:
        right_padding += extra_padding

    ceil_mode_padding.append((left_padding, right_padding))
  return ceil_mode_padding


def max_pool(
    inputs,
    kernel_size,
    strides=None,
    padding=0,
    dilation=1,
    ceil_mode=False,
    with_index=False,
):
  num_spatial_dims = len(kernel_size)
  num_batch_dims = inputs.ndim - num_spatial_dims - 1
  kernel_size_tup = tuple(kernel_size)
  # Default stride is kernel_size
  strides_tup = tuple(strides) if strides else kernel_size_tup
  if isinstance(padding, int):
    padding_list = [padding for _ in range(num_spatial_dims)]
  elif not padding:  # padding can be [], meaning all zeros.
    padding_list = [0 for _ in range(num_spatial_dims)]
  else:
    padding_list = padding

  if isinstance(dilation, int):
    dilation_tup = tuple(dilation for _ in range(num_spatial_dims))
  elif not dilation:
    dilation_tup = tuple(1 for _ in range(num_spatial_dims))
  elif isinstance(dilation, list):
    dilation_tup = tuple(dilation)
  else:
    dilation_tup = dilation

  input_shape_for_ceil = inputs.shape
  if num_batch_dims == 0:
    input_shape_for_ceil = [1, *input_shape_for_ceil]
  padding_pairs = _ceil_mode_padding(
      padding_list,
      input_shape_for_ceil,
      kernel_size_tup,
      strides_tup,
      dilation_tup,
      ceil_mode,
  )

  assert len(kernel_size_tup) == len(
      strides_tup
  ), f"len({kernel_size_tup=}) must equal len({strides_tup=})"
  assert len(kernel_size_tup) == len(
      dilation_tup
  ), f"len({kernel_size_tup=}) must equal len({dilation_tup=})"

  is_single_input = False
  if num_batch_dims == 0:
    inputs = inputs[None]
    is_single_input = True

  reduce_window_strides = (1,) * (inputs.ndim - num_spatial_dims) + strides_tup
  reduce_window_dims = (1,) * (inputs.ndim - num_spatial_dims) + kernel_size_tup
  reduce_window_dilation = (1,) * (
      inputs.ndim - num_spatial_dims
  ) + dilation_tup

  assert inputs.ndim == len(
      reduce_window_dims
  ), f"len({inputs.shape}) != len({reduce_window_dims})"
  if not isinstance(padding_pairs, str):
    padding_pairs_tup = tuple(padding_pairs)
    assert all(
        [len(x) == 2 for x in padding_pairs_tup]
    ), f"each entry in padding {padding_pairs_tup} must be length 2"
    padding_lax = ((0, 0),) * (
        inputs.ndim - len(padding_pairs_tup)
    ) + padding_pairs_tup
  else:
    padding_lax = padding_pairs

  indices = jnp.arange(
      np.prod(inputs.shape[-num_spatial_dims:]), dtype=jnp.int64
  )
  indices = indices.reshape(inputs.shape[-num_spatial_dims:])
  indices_shape = (1,) * (inputs.ndim - indices.ndim) + indices.shape
  indices = jnp.broadcast_to(indices.reshape(indices_shape), inputs.shape)

  return_dtype = inputs.dtype
  if jnp.issubdtype(inputs.dtype, jnp.integer):
    init_val = jnp.int32(jnp.iinfo(jnp.int32).min)
    inputs = inputs.astype(jnp.int32)
  else:
    init_val = jnp.float32(-jnp.inf)
    inputs = inputs.astype(jnp.float32)

  if not with_index:
    y = jax.lax.reduce_window(
        inputs,
        init_val,
        jax.lax.max,
        reduce_window_dims,
        reduce_window_strides,
        padding_lax,
        window_dilation=reduce_window_dilation,
    )
    if is_single_input:
      y = jnp.squeeze(y, axis=0)
    return y.astype(return_dtype)
  else:

    def reduce_fn(a, b):
      ai, av = a
      bi, bv = b
      which = av >= bv
      return jnp.where(which, ai, bi), jnp.where(which, av, bv)

    indices, y = jax.lax.reduce_window(
        (indices, inputs),
        (jnp.int64(0), init_val),
        reduce_fn,
        reduce_window_dims,
        reduce_window_strides,
        padding_lax,
        window_dilation=reduce_window_dilation,
    )
    if is_single_input:
      indices = jnp.squeeze(indices, axis=0)
      y = jnp.squeeze(y, axis=0)
    y = y.astype(return_dtype)
    return y, indices


def _max_pool2d_indices(
    x, y, kernel_size, stride, padding, dilation, ceil_mode
):
  """Computes the flat H * W input index of each max_pool2d output.

  TFLite's reduce_window kernel doesn't support multiple inputs/outputs, so
  instead of a reduce_window over (value, index) pairs, this compares each
  kernel tap (a strided slice of the padded input) with the pooled output y
  and selects the index of the matching tap, like PyTorch: the first tap equal
  to the max, or the last NaN tap.

  Args:
    x: The input, with shape [..., H, W].
    y: The max_pool2d output for x, with shape [..., OH, OW].
    kernel_size: The kernel size, a list of 2 ints.
    stride: The stride, a list of 2 ints.
    padding: The padding, a list of 2 ints.
    dilation: The dilation, a list of 2 ints.
    ceil_mode: Whether ceil mode is used.

  Returns:
    The int64 indices, with the shape of y.
  """
  h, w = x.shape[-2:]
  oh, ow = y.shape[-2:]
  input_shape_for_ceil = [1] * (4 - x.ndim) + list(x.shape)
  padding_pairs = _ceil_mode_padding(
      padding, input_shape_for_ceil, kernel_size, stride, dilation, ceil_mode
  )
  if jnp.issubdtype(x.dtype, jnp.integer):
    x = x.astype(jnp.int32)
    y = y.astype(jnp.int32)
    pad_value = jnp.iinfo(jnp.int32).min
  else:
    x = x.astype(jnp.float32)
    y = y.astype(jnp.float32)
    pad_value = -jnp.inf
  batch_padding = [(0, 0)] * (x.ndim - 2)
  x = jnp.pad(x, batch_padding + padding_pairs, constant_values=pad_value)
  # Flat input index of each padded position, -1 in the padding.
  flat_index = np.pad(
      np.arange(h * w, dtype=np.int64).reshape(h, w),
      padding_pairs,
      constant_values=-1,
  )

  taps = []
  for i in range(kernel_size[0]):
    for j in range(kernel_size[1]):
      start = (i * dilation[0], j * dilation[1])
      limit = (
          start[0] + (oh - 1) * stride[0] + 1,
          start[1] + (ow - 1) * stride[1] + 1,
      )
      value = jax.lax.slice(
          x,
          (0,) * (x.ndim - 2) + start,
          x.shape[:-2] + limit,
          (1,) * (x.ndim - 2) + tuple(stride),
      )
      index = flat_index[
          start[0] : limit[0] : stride[0], start[1] : limit[1] : stride[1]
      ]
      taps.append((value, index))

  # Every window holds at least one input position. Start from the first one,
  # which PyTorch also returns when no tap is larger than -inf.
  first_valid = np.full((oh, ow), -1, dtype=np.int64)
  for _, index in reversed(taps):
    first_valid = np.where(index >= 0, index, first_valid)
  indices = jnp.broadcast_to(jnp.asarray(first_valid), y.shape)
  for value, index in reversed(taps):
    indices = jnp.where((value == y) & (index >= 0), index, indices)
  if jnp.issubdtype(x.dtype, jnp.floating):
    for value, index in taps:
      indices = jnp.where(jnp.isnan(value) & (index >= 0), index, indices)
  return indices


@lower_by_jax(torch.ops.aten.max_pool2d_with_indices)
def _aten_max_pool2d_with_indices(
    self, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False
):
  stride = stride if stride is not None else []
  y = max_pool(
      self,
      kernel_size,
      strides=stride,
      padding=padding,
      dilation=dilation,
      ceil_mode=ceil_mode,
      with_index=False,
  )
  kernel_size = list(kernel_size)
  stride = list(stride) if stride else kernel_size
  padding = [padding] * 2 if isinstance(padding, int) else list(padding or [0])
  dilation = (
      [dilation] * 2 if isinstance(dilation, int) else list(dilation or [1])
  )
  if len(padding) == 1:
    padding = padding * 2
  if len(dilation) == 1:
    dilation = dilation * 2
  if len(kernel_size) == 1:
    kernel_size = kernel_size * 2
  if len(stride) == 1:
    stride = stride * 2
  indices = _max_pool2d_indices(
      self, y, kernel_size, stride, padding, dilation, ceil_mode
  )
  return y, indices.astype(jnp.int64)


@lower_by_jax(torch.ops.aten.max_pool3d_with_indices.default)
def _aten_max_pool3d_with_indices(
    self, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False
):
  stride = stride if stride is not None else []
  y = max_pool(
      self,
      kernel_size,
      strides=stride,
      padding=padding,
      dilation=dilation,
      ceil_mode=ceil_mode,
      with_index=False,
  )
  # TFLite's reduce_window kernel doesn't support multiple inputs/outputs,
  # so we emit reduce_window with a single output and return dummy indices.
  return y, jnp.zeros_like(y, dtype=jnp.int64)


# torchax implements aten.slice with jnp basic indexing, whose step > 1 path
# lowers to gather (TFLite GATHER_ND), which the GPU delegate rejects. Emit
# jax.lax.slice (TFLite STRIDED_SLICE) for static strided slices instead and
# keep the torchax lowering for everything else.
_torchax_slice = torchax_ops.ALL_OPS[torch.ops.aten.slice]


@lower_by_jax(torch.ops.aten.slice)
@lower_by_jax(torch.ops.aten.slice_copy)
def _aten_slice(self, dim=0, start=None, end=None, step=1):
  if dim < 0:
    dim += len(self.shape)
  dim_size = self.shape[dim]
  # A dynamic dimension reaches this lowering as export_utils.IR_DYNAMIC,
  # which is a plain int, so isinstance alone cannot prove staticness.
  # jax.lax.slice also needs concrete bounds for every dimension (not just
  # the sliced one), so require the full shape to be static.
  static = (
      all(
          isinstance(d, int) and not export_utils.is_ir_dynamic(d)
          for d in self.shape
      )
      and isinstance(step, int)
      and (start is None or isinstance(start, int))
      and (end is None or isinstance(end, int))
  )
  if static and step > 1:
    if start is None:
      start = 0
    elif start < 0:
      start += dim_size
    start = min(max(start, 0), dim_size)
    if end is None:
      end = dim_size
    elif end < 0:
      end += dim_size
    end = min(max(end, start), dim_size)
    start_indices = [0] * len(self.shape)
    limit_indices = list(self.shape)
    strides = [1] * len(self.shape)
    start_indices[dim] = start
    limit_indices[dim] = end
    strides[dim] = step
    return jax.lax.slice(self, start_indices, limit_indices, strides)
  return _torchax_slice(self, dim, start, end, step)


@lower_by_jax(torch.ops.aten.unbind)
def _aten_copy(self, *args, **kwargs):
  return torchax_ops.ALL_OPS[torch.ops.aten.unbind_copy](self, *args, **kwargs)


@lower_by_jax(torch.ops.aten.copy, ir_input_names=["src"])
def _aten_copy(self, src, **kwargs):
  return torchax_ops.ALL_OPS[torch.ops.aten.copy](self, src)


@lower_by_jax(torch.ops.aten.elu.default)
def _aten_elu(self, alpha=1.0, scale=1.0, input_scale=1.0):
  pos_coef = scale
  neg_coef = alpha * scale
  neg_input_coef = input_scale

  pos_branch = self * pos_coef
  neg_branch = jnp.expm1(self * neg_input_coef) * neg_coef
  return jnp.where(self >= 0, pos_branch, neg_branch)


@registry.lower(torch.ops.aten.add.Scalar)
def _aten_add_scalar(lctx: LoweringContext, self, other):
  _log_usage(torch.ops.aten.add.Scalar)

  @jax_bridge.wrap
  def jax_lowering(self, other):
    other_dtype = jnp.result_type(other)
    promoted_type = jnp.promote_types(self.dtype, other_dtype)
    if promoted_type == jnp.float64:
      promoted_type = jnp.float32
    return jnp.add(
        self.astype(promoted_type), jnp.array(other, dtype=promoted_type)
    )

  return jax_lowering(lctx, self, other)


@registry.lower(torch.ops.aten.add.Tensor)
def _aten_add_tensor(lctx: LoweringContext, self, other):
  _log_usage(torch.ops.aten.add.Tensor)

  @jax_bridge.wrap
  def jax_lowering(self, other):
    promoted_type = jnp.promote_types(self.dtype, other.dtype)
    if promoted_type == jnp.float64:
      promoted_type = jnp.float32
    return jnp.add(self.astype(promoted_type), other.astype(promoted_type))

  return jax_lowering(lctx, self, other)


@registry.lower(torch.ops.aten.sub.Scalar)
def _aten_sub_scalar(lctx: LoweringContext, self, other):
  _log_usage(torch.ops.aten.sub.Scalar)

  @jax_bridge.wrap
  def jax_lowering(self, other):
    other_dtype = jnp.result_type(other)
    promoted_type = jnp.promote_types(self.dtype, other_dtype)
    if promoted_type == jnp.float64:
      promoted_type = jnp.float32
    return jnp.subtract(
        self.astype(promoted_type), jnp.array(other, dtype=promoted_type)
    )

  return jax_lowering(lctx, self, other)


@registry.lower(torch.ops.aten.sub.Tensor)
def _aten_sub_tensor(lctx: LoweringContext, self, other):
  _log_usage(torch.ops.aten.sub.Tensor)

  @jax_bridge.wrap
  def jax_lowering(self, other):
    promoted_type = jnp.promote_types(self.dtype, other.dtype)
    if promoted_type == jnp.float64:
      promoted_type = jnp.float32
    return jnp.subtract(self.astype(promoted_type), other.astype(promoted_type))

  return jax_lowering(lctx, self, other)


@registry.lower(torch.ops.aten.lt.Scalar)
def _aten_lt_scalar(lctx: LoweringContext, self, other):
  _log_usage(torch.ops.aten.lt.Scalar)

  @jax_bridge.wrap
  def jax_lowering(self, other):
    other_dtype = jnp.result_type(other)
    promoted_type = jnp.promote_types(self.dtype, other_dtype)
    if promoted_type == jnp.float64:
      promoted_type = jnp.float32
    return jnp.less(
        self.astype(promoted_type), jnp.array(other, dtype=promoted_type)
    )

  return jax_lowering(lctx, self, other)


@registry.lower(torch.ops.aten.lt.Tensor)
def _aten_lt_tensor(lctx: LoweringContext, self, other):
  _log_usage(torch.ops.aten.lt.Tensor)

  @jax_bridge.wrap
  def jax_lowering(self, other):
    promoted_type = jnp.promote_types(self.dtype, other.dtype)
    return jnp.less(self.astype(promoted_type), other.astype(promoted_type))

  return jax_lowering(lctx, self, other)


@registry.lower(torch.ops.aten.mul.Scalar)
def _aten_mul_scalar(lctx: LoweringContext, self, other):
  _log_usage(torch.ops.aten.mul.Scalar)

  @jax_bridge.wrap
  def jax_lowering(self, other):
    other_dtype = jnp.result_type(other)
    promoted_type = jnp.promote_types(self.dtype, other_dtype)
    if promoted_type == jnp.float64:
      promoted_type = jnp.float32
    elif promoted_type == jnp.int64:
      promoted_type = jnp.int32
    return jnp.multiply(
        self.astype(promoted_type), jnp.array(other, dtype=promoted_type)
    )

  return jax_lowering(lctx, self, other)


@registry.lower(torch.ops.aten.mul.Tensor)
def _aten_mul_tensor(lctx: LoweringContext, self, other):
  _log_usage(torch.ops.aten.mul.Tensor)

  @jax_bridge.wrap
  def jax_lowering(self, other):
    other_dtype = jnp.result_type(other)
    promoted_type = jnp.promote_types(self.dtype, other_dtype)
    if promoted_type == jnp.float64:
      promoted_type = jnp.float32
    elif promoted_type == jnp.int64:
      promoted_type = jnp.int32
    return jnp.multiply(
        self.astype(promoted_type), jnp.array(other, dtype=promoted_type)
    )

  return jax_lowering(lctx, self, other)


@registry.lower(torch.ops.aten.div.Scalar)
def _aten_div_scalar(lctx: LoweringContext, self, other):
  _log_usage(torch.ops.aten.div.Scalar)

  @jax_bridge.wrap
  def jax_lowering(self, other):
    other_dtype = jnp.result_type(other)
    promoted_type = jnp.promote_types(self.dtype, other_dtype)
    if promoted_type == jnp.float64:
      promoted_type = jnp.float32
    elif promoted_type == jnp.int64:
      promoted_type = jnp.int32
    return jnp.divide(
        self.astype(promoted_type), jnp.array(other, dtype=promoted_type)
    )

  return jax_lowering(lctx, self, other)


@registry.lower(torch.ops.aten.div.Scalar_mode)
def _aten_div_scalar_mode(lctx: LoweringContext, self, other, rounding_mode=""):
  _log_usage(torch.ops.aten.div.Scalar_mode)

  @jax_bridge.wrap
  def jax_lowering(self, other):
    other_dtype = jnp.result_type(other)
    promoted_type = jnp.promote_types(self.dtype, other_dtype)
    if promoted_type == jnp.float64:
      promoted_type = jnp.float32
    elif promoted_type == jnp.int64:
      promoted_type = jnp.int32
    if rounding_mode == "floor":
      return jnp.floor_divide(
          self.astype(promoted_type), jnp.array(other, dtype=promoted_type)
      )
    result = jnp.divide(
        self.astype(promoted_type), jnp.array(other, dtype=promoted_type)
    )
    if rounding_mode == "trunc":
      result = jnp.trunc(result)
    return result

  return jax_lowering(lctx, self, other)


@registry.lower(torch.ops.aten.div.Tensor)
def _aten_div_tensor(lctx: LoweringContext, self, other):
  _log_usage(torch.ops.aten.div.Tensor)

  @jax_bridge.wrap
  def jax_lowering(self, other):
    other_dtype = jnp.result_type(other)
    promoted_type = jnp.promote_types(self.dtype, other_dtype)
    if promoted_type == jnp.float64:
      promoted_type = jnp.float32
    elif promoted_type == jnp.int64:
      promoted_type = jnp.int32
    return jnp.divide(
        self.astype(promoted_type), jnp.array(other, dtype=promoted_type)
    )

  return jax_lowering(lctx, self, other)


@registry.lower(torch.ops.aten.div.Tensor_mode)
def _aten_div_tensor_mode(lctx: LoweringContext, self, other, rounding_mode=""):
  _log_usage(torch.ops.aten.div.Tensor_mode)

  @jax_bridge.wrap
  def jax_lowering(self, other):
    other_dtype = jnp.result_type(other)
    promoted_type = jnp.promote_types(self.dtype, other_dtype)
    if promoted_type == jnp.float64:
      promoted_type = jnp.float32
    elif promoted_type == jnp.int64:
      promoted_type = jnp.int32
    if rounding_mode == "floor":
      return jnp.floor_divide(
          self.astype(promoted_type), jnp.array(other, dtype=promoted_type)
      )
    result = jnp.divide(
        self.astype(promoted_type), jnp.array(other, dtype=promoted_type)
    )
    if rounding_mode == "trunc":
      result = jnp.trunc(result)
    return result

  return jax_lowering(lctx, self, other)


@registry.lower(torch.ops.aten.where.self)
def _aten_where_self(lctx: LoweringContext, condition, self, other):
  _log_usage(torch.ops.aten.where.self)

  @jax_bridge.wrap
  def jax_lowering(condition, self, other):
    promoted_type = jnp.promote_types(self.dtype, other.dtype)
    if promoted_type == jnp.float64:
      promoted_type = jnp.float32
    return jnp.where(
        condition,
        self.astype(promoted_type),
        other.astype(promoted_type),
    )

  return jax_lowering(lctx, condition, self, other)


# Schema:
#   - aten::einsum(str equation, Tensor[] tensors, *, int[]? path=None)
#       -> Tensor
# Torch Reference:
#   - https://pytorch.org/docs/stable/generated/torch.einsum.html
#   - https://github.com/pytorch/pytorch/blob/1b3f8b75896720e88362cbec7db32abc52afa83e/aten/src/ATen/native/Linear.cpp#L255
@registry.lower(torch.ops.aten.einsum.default)
def _aten_einsum_default(
    lctx: LoweringContext,
    equation: str,
    tensors: list[ir.Value],
    path=None,
):
  _log_usage(torch.ops.aten.einsum.default)

  @jax_bridge.wrap
  def jax_lowering(operands):
    # Ignore the input path and let JAX determine the path.
    return jnp.einsum(equation, *operands, optimize="optimal")

  return jax_lowering(lctx, tuple(tensors))


@registry.lower(torch.ops.aten.topk)
def _aten_topk(
    lctx: LoweringContext, self, k, dim=-1, largest=True, sorted=True
):
  _log_usage(torch.ops.aten.topk)

  if not sorted:
    logging.warning(
        "aten.topk lowering ignores `sorted=False` and always returns sorted"
        " results."
    )

  @jax_bridge.wrap
  def jax_lowering(self, k):
    if not largest:
      self = -self
    # jax.lax.top_k always sorts and operates on the last dimension.
    move_dim_to_last = dim != -1 and dim != self.ndim - 1
    if move_dim_to_last:
      input_tensor = jnp.moveaxis(self, dim, -1)
    else:
      input_tensor = self
    values, indices = jax.lax.top_k(input_tensor, k)
    if move_dim_to_last:
      values = jnp.moveaxis(values, -1, dim)
      indices = jnp.moveaxis(indices, -1, dim)
    if not largest:
      values = -values
    return values, indices

  return jax_lowering(lctx, self, k)
