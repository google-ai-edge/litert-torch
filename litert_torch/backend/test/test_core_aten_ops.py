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
import re
import sys
from unittest import mock

import litert_torch
from litert_torch import backend
import numpy as np
import torch
from torch.utils import _pytree as pytree

from absl.testing import absltest as googletest
from absl.testing import parameterized


def export_without_scalar_inputs(model, args, kwargs):

  flatten_args, treespec = pytree.tree_flatten([args, kwargs])

  export_args = []
  indices = []
  for i, arg in enumerate(flatten_args):
    if isinstance(arg, torch.Tensor):
      export_args.append(arg)
      indices.append(i)

  class ModuleWrapper(torch.nn.Module):

    def __init__(self, func, original_args, original_kwargs):
      super().__init__()
      self.original_args = list(flatten_args)
      self.func = func

    def forward(self, *export_args):
      flatten_args = self.original_args.copy()
      for i, arg in zip(indices, export_args):
        flatten_args[i] = arg
      args, kwargs = pytree.tree_unflatten(flatten_args, treespec)
      return self.func(*args, **kwargs)

  export_args = tuple(export_args)
  export_kwargs = {}
  return (
      torch.export.export(
          ModuleWrapper(model, args, kwargs).eval(),
          export_args,
          export_kwargs,
      ),
      export_args,
      export_kwargs,
  )


def rnd(dtype, shape, min_v=None, max_v=None):
  """Shortcut for creating a random torch tensor."""
  if dtype in (torch.int32, torch.int64, torch.bool):
    min_v = min_v if min_v else 1
    max_v = max_v if max_v else 10
    return torch.randint(min_v, max_v, shape).to(dtype)
  else:
    min_v = min_v if min_v else 0.0
    max_v = max_v if max_v else 1.0
    return (torch.rand(shape) * (max_v - min_v) + min_v).to(dtype)


class TestCoreAtenOps(parameterized.TestCase):
  """Test core aten ops lowering and validation."""

  def setUp(self):
    super().setUp()
    torch.manual_seed(0)
    self.enter_context(
        mock.patch.dict("os.environ", {"LITERT_TORCH_FULL_TFL_DECOMPS": "0"})
    )

  def _diff_output(
      self, output1, output2, rtol, atol, equal_nan=True, check_values=True
  ):
    """Assert two outputs are numerically equal."""
    if isinstance(output1, (tuple, list)):
      self.assertIsInstance(output2, (tuple, list))

    output1 = pytree.tree_flatten([output1])[0]
    output2 = pytree.tree_flatten([output2])[0]

    self.assertEqual(len(output1), len(output2))
    for o1, o2 in zip(output1, output2):
      o1 = np.array(o1)
      o2 = np.array(o2)
      self.assertEqual(o1.dtype, o2.dtype)
      self.assertEqual(o1.shape, o2.shape)
      if check_values and not np.allclose(
          o1, o2, atol=atol, rtol=rtol, equal_nan=equal_nan
      ):
        self.fail('"%r" not close to "%r"' % (o1, o2))

  def _run_export_and_compare(
      self,
      func,
      args,
      kwargs,
      atol=1e-3,
      rtol=1e-5,
      equal_nan=True,
      ignore_indices=False,
      check_values=True,
  ):
    """Assert func, args, and kwargs can be lowered and pass numerical validation."""
    with self.subTest("torch_eval"):
      res = func(*args, **kwargs)

    with self.subTest("lower"):
      ep, args, kwargs = export_without_scalar_inputs(func, args, kwargs)
      lowered = backend.export.exported_program_to_mlir(ep)

      np_args, np_kwargs = pytree.tree_map_only(
          torch.is_tensor, lambda x: x.detach().numpy(), [args, kwargs]
      )
      res2 = lowered(*np_args, **np_kwargs)

    with self.subTest("torch_lower_eval_diff:" + str(atol)):
      if ignore_indices and isinstance(res, tuple) and len(res) == 2:
        res = res[0]
        res2 = res2[0]

      self._diff_output(
          res,
          res2,
          atol=atol,
          rtol=rtol,
          equal_nan=equal_nan,
          check_values=check_values,
      )

  @parameterized.named_parameters(
      # fmt: off
      # pyformat: disabledef
      ("aten_abs_0", torch.ops.aten.abs, (rnd(torch.float32, (10, 10)),), dict()),
      ("aten_abs_1", torch.ops.aten.abs, (rnd(torch.float32, (10, 10), -10, 0),), dict()),
      ("aten_abs_2", torch.ops.aten.abs, (rnd(torch.float32, (10, 10), 0, 10),), dict()),
      ("aten_abs_3", torch.ops.aten.abs, (rnd(torch.int64, (10, 10), -100, 100),), dict()),
      ("aten_acos_0", torch.ops.aten.acos, (rnd(torch.float32, (10, 10)),), dict()),
      ("aten_acosh_0", torch.ops.aten.acosh, (rnd(torch.float32, (10, 10)),), dict()),
      ("aten_unsqueeze_0", torch.ops.aten.unsqueeze, (rnd(torch.float32, (1, 3, 10)), -2,), dict()),
      ("aten_unsqueeze_3", torch.ops.aten.unsqueeze, (rnd(torch.float32, (1, 3, 10)), -2,), dict()),
      ("aten_unsqueeze_6", torch.ops.aten.unsqueeze, (rnd(torch.float32, (10, 10)), 1,), dict()),
      ("aten__adaptive_avg_pool2d_0", torch.ops.aten._adaptive_avg_pool2d, (rnd(torch.float32, (1, 3, 1, 10)), [1, 5],), dict()),
      ("aten__adaptive_avg_pool2d_1", torch.ops.aten._adaptive_avg_pool2d, (rnd(torch.float32, (1, 3, 10, 10)), [5, 5],), dict()),
      ("aten_squeeze_dim_0", torch.ops.aten.squeeze.dim, (rnd(torch.float32, (1, 3, 1, 5)), -2,), dict()),
      ("aten_squeeze_dim_1", torch.ops.aten.squeeze.dim, (rnd(torch.float32, (1, 3, 1, 5)), -2,), dict()),
      ("aten_squeeze_dim_2", torch.ops.aten.squeeze.dim, (rnd(torch.float32, (10, 10)), 1,), dict()),
      # ("aten__adaptive_avg_pool3d_0", torch.ops.aten._adaptive_avg_pool3d, (rnd(torch.float32, (1, 3, 10, 10, 10)), [5, 5, 5],), dict()),
      # ("aten_add_Scalar_0", torch.ops.aten.add.Scalar, (rnd(torch.float32, (10, 10)), 0.1,), dict()),
      ("aten_add_Tensor_0", torch.ops.aten.add.Tensor, (rnd(torch.float32, (10, 10)), rnd(torch.float32, (10, 10)),), dict()),
      ("aten_addmm_0", torch.ops.aten.addmm, (rnd(torch.float32, (10, 10)), rnd(torch.float32, (10, 10)), rnd(torch.float32, (10, 10)),), dict()),
      ("aten_alias_0", torch.ops.aten.alias, (rnd(torch.float32, (10, 10)),), dict()),
      ("aten_amax_0", torch.ops.aten.amax, (rnd(torch.float32, (10, 10)), [0, 1],), dict()),
      ("aten_amin_0", torch.ops.aten.amin, (rnd(torch.float32, (10, 10)), [0, 1],), dict()),
      ("aten_any_0", torch.ops.aten.any, (rnd(torch.float32, (10, 10)),), dict()),
      ("aten_any_dim_0", torch.ops.aten.any.dim, (rnd(torch.float32, (10, 10)), 1,), dict()),
      ("aten_any_dims_0", torch.ops.aten.any.dim, (rnd(torch.float32, (10, 10)), 0,), dict()),
      ("aten_argmax_0", torch.ops.aten.argmax, (rnd(torch.float32, (10, 10)),), dict()),
      ("aten_argmin_0", torch.ops.aten.argmin, (rnd(torch.float32, (10, 10)),), dict()),
      ("aten_as_strided_0", torch.ops.aten.as_strided, (rnd(torch.float32, (10, 10)), [2, 2, 2], [8, 4, 1],), dict()),
      ("aten_as_strided_1", torch.ops.aten.as_strided, (rnd(torch.float32, (1, 768)), [1, 768, 1, 1], [768, 1, 768, 768],), dict()),
      ("aten_as_strided_2", torch.ops.aten.as_strided, (rnd(torch.float32, (10, 10)), [4, 5], [5, 1], 20,), dict()),
      ("aten_as_strided_copy_0", torch.ops.aten.as_strided_copy, (rnd(torch.float32, (10, 10)), [5, 5], [2, 2],), dict()),
      ("aten_asin_0", torch.ops.aten.asin, (rnd(torch.float32, (10, 10)),), dict()),
      ("aten_asinh_0", torch.ops.aten.asinh, (rnd(torch.float32, (10, 10)),), dict()),
      ("aten_atan_0", torch.ops.aten.atan, (rnd(torch.float32, (10, 10)),), dict()),
      ("aten_atan2_0", torch.ops.aten.atan2, (rnd(torch.float32, (10, 10)), rnd(torch.float32, (10, 10)),), dict()),
      ("aten_atanh_0", torch.ops.aten.atanh, (rnd(torch.float32, (10, 10)),), dict()),
      ("aten_avg_pool2d_0", torch.ops.aten.avg_pool2d, (rnd(torch.float32, (1, 3, 1, 10)), [1, 2], [1, 2],), dict()),
      ("aten_avg_pool2d_1", torch.ops.aten.avg_pool2d, (rnd(torch.float32, (3, 2, 10)), [2, 2], [1, 1], [1, 1],), dict()),
      ("aten_avg_pool2d_stride", torch.ops.aten.avg_pool2d, (rnd(torch.float32, (1, 3, 6, 6)), [3, 3], [2, 2], [0, 0], False, True, None), dict()),
      ("aten_avg_pool2d_default_values", torch.ops.aten.avg_pool2d, (rnd(torch.float32, (1, 3, 6, 6)), [3, 3]), dict()),
      ("aten_avg_pool2d_padding", torch.ops.aten.avg_pool2d, (rnd(torch.float32, (1, 3, 6, 6)), [3, 3], [1, 1], [1, 1], False, True, None), dict()),
      ("aten_avg_pool2d_padding_2", torch.ops.aten.avg_pool2d, (rnd(torch.float32, (1, 3, 6, 6)), [3, 3], [1, 1], [0, 1], False, True, None), dict()),
      ("aten_avg_pool2d_stride_padding", torch.ops.aten.avg_pool2d, (rnd(torch.float32, (1, 3, 6, 6)), [3, 3], [2, 2], [1, 1], False, True, None), dict()),
      ("aten_avg_pool2d_no_count_include_pad", torch.ops.aten.avg_pool2d, (rnd(torch.float32, (1, 3, 6, 6)), [3, 3], [1, 1], [1, 1], False, False, None), dict()),
      ("aten_avg_pool2d_ceil_mode", torch.ops.aten.avg_pool2d, (rnd(torch.float32, (1, 3, 6, 6)), [3, 3], [1, 1], [1, 1], True, True, None), dict()),
      # ("aten_avg_pool2d_ceil_mode_stride_3", torch.ops.aten.avg_pool2d, (rnd(torch.float32, (1, 3, 6, 6)), [3, 3], [3, 3], [1, 1], True, True, None), dict()),
      ("aten_avg_pool2d_divisor_override", torch.ops.aten.avg_pool2d, (rnd(torch.float32, (1, 3, 6, 6)), [3, 3], [1, 1], 0, False, True, 6), dict()),
      ("aten_avg_pool2d_padding_num", torch.ops.aten.avg_pool2d, (rnd(torch.float32, (1, 3, 6, 6)), [3, 3], [1, 1], 1, False, True, None), dict()),
      # ("aten_avg_pool3d_0", torch.ops.aten.avg_pool3d, (rnd(torch.float32, (1, 3, 10, 10, 10)), [2, 2, 2], [2, 2, 2], [0, 0, 0], False, False,), dict()),
      ("aten_bmm_0", torch.ops.aten.bmm, (rnd(torch.float32, (10, 10, 10)), rnd(torch.float32, (10, 10, 10)),), dict()),
      ("aten_cat_0", torch.ops.aten.cat, ([rnd(torch.float32, (10, 10)), rnd(torch.float32, (1, 10))], 0,), dict()),
      ("aten_cat_1", torch.ops.aten.cat, ([rnd(torch.float32, (10, 10)), rnd(torch.float32, (0, 10))], 0,), dict()),
      ("aten_cat_2", torch.ops.aten.cat, ([rnd(torch.float32, (10, 10)), rnd(torch.float32, (0,))], 0,), dict()),
      ("aten_cat_3", torch.ops.aten.cat, ([rnd(torch.float32, (10, 10)), rnd(torch.float32, (10, 10)), rnd(torch.float32, (10, 10))], 0,), dict()),
      ("aten__cdist_forward_0", torch.ops.aten._cdist_forward, (rnd(torch.float32, (5, 7, 10)), rnd(torch.float32, (5, 8, 10)), 1.0, None,), dict()),
      ("aten_ceil_0", torch.ops.aten.ceil, (rnd(torch.float32, (10, 10)),), dict()),
      ("aten_clamp_0", torch.ops.aten.clamp, (rnd(torch.float32, (10, 10)), 0, 1,), dict()),
      ("aten_clamp_Tensor_0", torch.ops.aten.clamp.Tensor, (rnd(torch.float32, (10, 10)), rnd(torch.float32, (1,)),), dict()),
      ("aten_clone_0", torch.ops.aten.clone, (rnd(torch.float32, (10, 10)),), dict()),
      ("aten_constant_pad_nd_0", torch.ops.aten.constant_pad_nd, (rnd(torch.float32, (10, 10)), [0, 1], 1,), dict()),
      ("aten_convolution_0", torch.ops.aten.convolution, (rnd(torch.float32, (3, 2, 10)), rnd(torch.float32, (2, 2, 2)), None, [2], [0], [1], False, [0], 1,), dict()),
      ("aten_convolution_1", torch.ops.aten.convolution, (rnd(torch.float32, (2, 3, 4, 4)), rnd(torch.float32, (2, 3, 2, 2)), None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1,), dict()),
      ("aten_convolution_2", torch.ops.aten.convolution, (rnd(torch.float32, (2, 3, 4, 4)), rnd(torch.float32, (2, 3, 2, 2)), None, [2, 2], [0, 0], [1, 1], False, [0, 0], 1,), dict()),
      ("aten_convolution_3", torch.ops.aten.convolution, (rnd(torch.float32, (2, 3, 4, 4)), rnd(torch.float32, (2, 3, 2, 2)), None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1,), dict()),
      ("aten_convolution_4", torch.ops.aten.convolution, (rnd(torch.float32, (2, 3, 4, 4)), rnd(torch.float32, (2, 3, 2, 2)), None, [2, 2], [2, 2], [1, 1], False, [0, 0], 1,), dict()),
      ("aten_convolution_5", torch.ops.aten.convolution, (rnd(torch.float32, (2, 3, 4, 4)), rnd(torch.float32, (2, 3, 2, 2)), None, [1, 1], [0, 0], [2, 2], False, [0, 0], 1,), dict()),
      ("aten_convolution_6", torch.ops.aten.convolution, (rnd(torch.float32, (2, 3, 4, 4)), rnd(torch.float32, (2, 3, 2, 2)), None, [2, 2], [0, 0], [2, 2], False, [0, 0], 1,), dict()),
      ("aten_convolution_7", torch.ops.aten.convolution, (rnd(torch.float32, (2, 3, 4, 4)), rnd(torch.float32, (2, 3, 2, 2)), None, [2, 2], [1, 1], [2, 2], False, [0, 0], 1,), dict()),
      ("aten_convolution_8", torch.ops.aten.convolution, (rnd(torch.float32, (2, 6, 4, 4)), rnd(torch.float32, (2, 3, 2, 2)), None, [1, 1], [0, 0], [1, 1], False, [0, 0], 2,), dict()),
      ("aten_convolution_9", torch.ops.aten.convolution, (rnd(torch.float32, (2, 6, 4, 4)), rnd(torch.float32, (2, 3, 2, 2)), None, [2, 2], [0, 0], [1, 1], False, [0, 0], 2,), dict()),
      ("aten_convolution_10", torch.ops.aten.convolution, (rnd(torch.float32, (2, 6, 4, 4)), rnd(torch.float32, (2, 3, 2, 2)), None, [1, 1], [1, 1], [1, 1], False, [0, 0], 2,), dict()),
      ("aten_convolution_11", torch.ops.aten.convolution, (rnd(torch.float32, (2, 6, 4, 4)), rnd(torch.float32, (2, 3, 2, 2)), None, [2, 2], [2, 2], [1, 1], False, [0, 0], 2,), dict()),
      ("aten_convolution_12", torch.ops.aten.convolution, (rnd(torch.float32, (2, 6, 4, 4)), rnd(torch.float32, (2, 3, 2, 2)), None, [1, 1], [0, 0], [2, 2], False, [0, 0], 2,), dict()),
      ("aten_convolution_13", torch.ops.aten.convolution, (rnd(torch.float32, (2, 6, 4, 4)), rnd(torch.float32, (2, 3, 2, 2)), None, [2, 2], [0, 0], [2, 2], False, [0, 0], 2,), dict()),
      ("aten_convolution_14", torch.ops.aten.convolution, (rnd(torch.float32, (2, 6, 4, 4)), rnd(torch.float32, (2, 3, 2, 2)), None, [2, 2], [1, 1], [2, 2], False, [0, 0], 2,), dict()),
      ("aten_convolution_15", torch.ops.aten.convolution, (rnd(torch.float32, (2, 3, 4, 4)), rnd(torch.float32, (3, 2, 2, 2)), None, [1, 1], [0, 0], [1, 1], True, [0, 0], 1,), dict()),
      ("aten_convolution_16", torch.ops.aten.convolution, (rnd(torch.float32, (2, 3, 4, 4)), rnd(torch.float32, (3, 2, 2, 2)), None, [2, 2], [0, 0], [1, 1], True, [0, 0], 1,), dict()),
      ("aten_convolution_17", torch.ops.aten.convolution, (rnd(torch.float32, (2, 3, 4, 4)), rnd(torch.float32, (3, 2, 2, 2)), None, [1, 1], [1, 1], [1, 1], True, [0, 0], 1,), dict()),
      ("aten_convolution_18", torch.ops.aten.convolution, (rnd(torch.float32, (2, 3, 4, 4)), rnd(torch.float32, (3, 2, 2, 2)), None, [2, 2], [2, 2], [1, 1], True, [0, 0], 1,), dict()),
      ("aten_convolution_19", torch.ops.aten.convolution, (rnd(torch.float32, (2, 3, 4, 4)), rnd(torch.float32, (3, 2, 2, 2)), None, [2, 2], [1, 1], [2, 2], True, [0, 0], 1,), dict()),
      ("aten_convolution_20", torch.ops.aten.convolution, (rnd(torch.float32, (2, 3, 4, 4)), rnd(torch.float32, (2, 3, 2, 2)), rnd(torch.float32, (2)), [1, 1], [0, 0], [1, 1], False, [0, 0], 1,), dict()),
      ("aten_convolution_21", torch.ops.aten.convolution, (rnd(torch.float32, (2, 3, 4, 4)), rnd(torch.float32, (3, 2, 2, 2)), rnd(torch.float32, (2)), [1, 1], [0, 0], [1, 1], True, [0, 0], 1,), dict()),
      ("aten_convolution_22", torch.ops.aten.convolution, (rnd(torch.float32, (2, 3, 4, 4)), rnd(torch.float32, (2, 3, 2, 2)), rnd(torch.float32, (2)), [1, 1], [1, 1], [1, 1], False, [0, 0], 1,), dict()),
      ("aten_convolution_23", torch.ops.aten.convolution, (rnd(torch.float32, (2, 3, 4, 4)), rnd(torch.float32, (3, 2, 2, 2)), rnd(torch.float32, (2)), [1, 1], [1, 1], [1, 1], True, [0, 0], 1,), dict()),
      ("aten_convolution_24", torch.ops.aten.convolution, (rnd(torch.float32, (2, 3, 4, 4)), rnd(torch.float32, (2, 3, 2, 2)), rnd(torch.float32, (2)), [1, 1], [1, 1], [2, 2], False, [0, 0], 1,), dict()),
      ("aten_convolution_25", torch.ops.aten.convolution, (rnd(torch.float32, (2, 3, 4, 4)), rnd(torch.float32, (3, 2, 2, 2)), rnd(torch.float32, (2)), [1, 1], [1, 1], [2, 2], True, [0, 0], 1,), dict()),
      ("aten_convolution_26", torch.ops.aten.convolution, (rnd(torch.float32, (2, 6, 4, 4)), rnd(torch.float32, (2, 3, 2, 2)), rnd(torch.float32, (2)), [1, 1], [1, 1], [1, 1], False, [0, 0], 2,), dict()),
      # # TODO(b/365559296): Add tests for output_padding.
      ("aten_copy_0", torch.ops.aten.copy, (rnd(torch.float32, (10, 10)), rnd(torch.float32, (10, 10))), dict()),
      ("aten_copy_broadcast", torch.ops.aten.copy, (rnd(torch.float32, (10, 10)), torch.tensor(1.0, dtype=torch.float32)), dict()),
      ("aten_copy_cast_dtype", torch.ops.aten.copy, (rnd(torch.float32, (10, 10)), rnd(torch.int64, (10, 10))), dict()),
      ("aten_cos_0", torch.ops.aten.cos, (rnd(torch.float32, (10, 10)),), dict()),
      ("aten_cosh_0", torch.ops.aten.cosh, (rnd(torch.float32, (10, 10)),), dict()),
      ("aten_cumsum_0", torch.ops.aten.cumsum, (rnd(torch.float32, (10, 10)), 1,), dict()),
      ("aten_diagonal_0", torch.ops.aten.diagonal, (rnd(torch.float32, (10, 20)),), dict()),
      ("aten_div_Scalar_0", torch.ops.aten.div.Scalar, (rnd(torch.float32, (10, 10)), 0.5,), dict()),
      ("aten_div_Scalar_mode_0", torch.ops.aten.div.Scalar_mode, (rnd(torch.float32, (10, 10)), 0.123,), {"rounding_mode": "trunc"}),
      ("aten_div_Tensor_0", torch.ops.aten.div.Tensor, (rnd(torch.float32, (10, 10)), rnd(torch.float32, (10, 10)),), dict()),
      ("aten_div_Tensor_mode_trunc_0", torch.ops.aten.div.Tensor_mode, (rnd(torch.float32, (10, 10)), rnd(torch.float32, (10, 10)),), {"rounding_mode": "trunc"}),
      ("aten_div_Tensor_mode_trunc_1", torch.ops.aten.div.Tensor_mode, (rnd(torch.int32, (10, 10)), rnd(torch.int32, (10, 10)),), {"rounding_mode": "trunc"}),
      ("aten_einsum", torch.ops.aten.einsum, ("abcd,abed->abce", [rnd(torch.float32, (1, 4, 2, 16)), rnd(torch.float32, (1, 4, 32, 16))]), dict()),
      ("aten_embedding_0", torch.ops.aten.embedding, (rnd(torch.float32, (10, 10)), rnd(torch.int64, (10,)),), dict()),
      ("aten_eq_Scalar_2", torch.ops.aten.eq.Scalar, (rnd(torch.float32, (10, 10)), 1,), dict()),
      ("aten_eq_Tensor_0", torch.ops.aten.eq.Tensor, (rnd(torch.float32, (10, 10)), rnd(torch.float32, (10, 10)),), dict()),
      ("aten_erf_0", torch.ops.aten.erf, (rnd(torch.float32, (10, 10)),), dict()),
      ("aten_exp_0", torch.ops.aten.exp, (rnd(torch.float32, (10, 10)),), dict()),
      ("aten_elu_0", torch.ops.aten.elu.default, (rnd(torch.float32, (10, 10), min_v=-1.0, max_v=1.0),), dict()),
      ("aten_elu_1", torch.ops.aten.elu.default, (rnd(torch.float32, (10, 10), min_v=-1.0, max_v=1.0), 1.5), dict()),
      ("aten_elu_2", torch.ops.aten.elu.default, (rnd(torch.float32, (10, 10), min_v=-1.0, max_v=1.0), 1.5, 1.5), dict()),
      ("aten_elu_3", torch.ops.aten.elu.default, (rnd(torch.float32, (10, 10), min_v=-1.0, max_v=1.0), 1.5, 1.5, 1.5), dict()),
      ("aten_expand_0", torch.ops.aten.expand, (rnd(torch.float32, (10, 1)), [10, 10],), dict()),
      ("aten_expand_copy_0", torch.ops.aten.expand_copy, (rnd(torch.float32, (10, 10)), [10, 10],), dict()),
      ("aten_expm1_0", torch.ops.aten.expm1, (rnd(torch.float32, (10, 10)),), dict()),
      # ("aten_fill_Scalar_0", torch.ops.aten.fill.Scalar, (rnd(torch.float32, (10, 10)), 0.123,), dict()),
      ("aten_flip_0", torch.ops.aten.flip, (rnd(torch.float32, (10, 10)), [0, 1],), dict()),
      ("aten_floor_0", torch.ops.aten.floor, (rnd(torch.float32, (10, 10)),), dict()),
      ("aten_floor_1", torch.ops.aten.floor, (rnd(torch.float32, (10, 10), -10, 0),), dict()),
      ("aten_floor_2", torch.ops.aten.floor, (rnd(torch.float32, (10, 10), 0, 10),), dict()),
      ("aten_floor_3", torch.ops.aten.floor, (rnd(torch.float32, (10, 10), -100, 100),), dict()),
      ("aten_fmod_Scalar_0", torch.ops.aten.fmod.Scalar, (rnd(torch.float32, (10, 10)), 0.123,), dict()),
      ("aten_fmod_Tensor_0", torch.ops.aten.fmod.Tensor, (rnd(torch.float32, (10, 10)), rnd(torch.float32, (10, 10)),), dict()),
      ("aten_full_0", torch.ops.aten.full, ((5, 5), 0.123,), dict()),
      ("aten_full_float32", torch.ops.aten.full, ((5, 5), 0.123,), dict(dtype=torch.float32)),
      ("aten_full_int64", torch.ops.aten.full, ((5, 5), 10), dict(dtype=torch.int64)),
      ("aten_full_like_0", torch.ops.aten.full_like, (rnd(torch.float32, (10, 10)), 0.123,), dict()),
      ("aten_gather_0", torch.ops.aten.gather, (rnd(torch.float32, (10, 10)), 1, rnd(torch.int64, (2, 2)),), dict()),
      ("aten_ge_Scalar_0", torch.ops.aten.ge.Scalar, (rnd(torch.float32, (10, 10)), 0.123,), dict()),
      ("aten_ge_Tensor_0", torch.ops.aten.ge.Tensor, (rnd(torch.float32, (10, 10)), rnd(torch.float32, (10, 10)),), dict()),
      ("aten_gelu_0", torch.ops.aten.gelu, (rnd(torch.float32, (10, 10)),), dict()),
      ("aten_glu_0", torch.ops.aten.glu, (rnd(torch.float32, (10, 10)), 0,), dict()),
      # ("aten_grid_sampler_2d_0", torch.ops.aten.grid_sampler_2d, (rnd(torch.float32, (1, 3, 2, 10)), rnd(torch.float32, (1, 2, 2, 2)), 0, 0, False,), dict()),
      ("aten_gt_Scalar_0", torch.ops.aten.gt.Scalar, (rnd(torch.float32, (10, 10)), 0.123,), dict()),
      ("aten_gt_Tensor_0", torch.ops.aten.gt.Tensor, (rnd(torch.float32, (10, 10)), rnd(torch.float32, (10, 10)),), dict()),
      ("aten_hann_window_default_0", torch.ops.aten.hann_window.default, (10,), dict()),
      ("aten_hann_window_periodic_0", torch.ops.aten.hann_window.periodic, (10, True,), dict()),
      ("aten_hann_window_periodic_1", torch.ops.aten.hann_window.periodic, (10, False,), dict()),
      ("aten_hardtanh_0", torch.ops.aten.hardtanh, (rnd(torch.float32, (10, 10)), 1,), dict()),
      # ("aten_index_put_0", torch.ops.aten.index_put, (rnd(torch.float32, (10, 10)), [torch.randint(0, 10, (1,)).to(torch.int64)], rnd(torch.float32, (10,)),), dict()),
      ("aten_index_select_int64_index", torch.ops.aten.index_select, (rnd(torch.float32, (2, 10)), 1, rnd(torch.int64, (2,)),), dict()),
      ("aten_index_select_int32_index", torch.ops.aten.index_select, (rnd(torch.float32, (2, 10)), 1, rnd(torch.int32, (2,)),), dict()),
      ("aten_index_Tensor_0", torch.ops.aten.index.Tensor, (rnd(torch.float32, (10, 10)), [torch.randint(0, 10, (2,)).to(torch.int64)],), dict()),
      ("aten_isinf_0", torch.ops.aten.isinf, (rnd(torch.float32, (10, 10)),), dict()),
      ("aten_isnan_0", torch.ops.aten.isnan, (rnd(torch.float32, (10, 10)),), dict()),
      ("aten_le_Scalar_0", torch.ops.aten.le.Scalar, (rnd(torch.float32, (10, 10)), 0.123,), dict()),
      ("aten_le_Tensor_0", torch.ops.aten.le.Tensor, (rnd(torch.float32, (10, 10)), rnd(torch.float32, (10, 10)),), dict()),
      ("aten_leaky_relu_0", torch.ops.aten.leaky_relu, (rnd(torch.float32, (10, 10)), 1,), dict()),
      ("aten_lift_fresh_copy_0", torch.ops.aten.lift_fresh_copy, (rnd(torch.float32, (10, 10)),), dict()),
      ("aten_log_0", torch.ops.aten.log, (rnd(torch.float32, (10, 10)),), dict()),
      ("aten_log10_0", torch.ops.aten.log10, (rnd(torch.float32, (10, 10)),), dict()),
      ("aten_log1p_0", torch.ops.aten.log1p, (rnd(torch.float32, (10, 10)),), dict()),
      ("aten_log2_0", torch.ops.aten.log2, (rnd(torch.float32, (10, 10)),), dict()),
      ("aten__log_softmax_0", torch.ops.aten._log_softmax, (rnd(torch.float32, (10, 10)), 1, False,), dict()),
      ("aten_logical_and_0", torch.ops.aten.logical_and, (rnd(torch.float32, (10, 10)), rnd(torch.float32, (10, 10)),), dict()),
      ("aten_logical_not_0", torch.ops.aten.logical_not, (rnd(torch.float32, (10, 10)),), dict()),
      ("aten_logical_or_0", torch.ops.aten.logical_or, (rnd(torch.float32, (10, 10)), rnd(torch.float32, (10, 10)),), dict()),
      ("aten_logical_xor_0", torch.ops.aten.logical_xor, (rnd(torch.float32, (10, 10)), rnd(torch.float32, (10, 10)),), dict()),
      ("aten_logit_0", torch.ops.aten.logit, (rnd(torch.float32, (10, 10)),), dict()),
      ("aten_lt_Scalar_0", torch.ops.aten.lt.Scalar, (rnd(torch.float32, (10, 10)), 0.123,), dict()),
      ("aten_lt_Tensor_0", torch.ops.aten.lt.Tensor, (rnd(torch.float32, (10, 10)), rnd(torch.float32, (10, 10)),), dict()),
      # ("aten_masked_fill_Scalar_0", torch.ops.aten.masked_fill.Scalar, (rnd(torch.float32, (10, 10)), rnd(torch.bool, (10, 10)), 0.123,), dict()),
      ("aten_max_dim_0", torch.ops.aten.max.dim, (rnd(torch.float32, (10, 10)), 1,), dict()),
      # ("aten_max_pool2d_with_indices_0", torch.ops.aten.max_pool2d_with_indices, (rnd(torch.float32, (3, 2, 10)), [2, 2], [1, 1], [1, 1],), dict()),
      # ("aten_max_pool2d_with_indices_2", torch.ops.aten.max_pool2d_with_indices, (torch.arange(0, 60).reshape(3, 2, 10), [2, 2], [1, 1], [1, 1],), dict()),
      # ("aten_max_pool3d_with_indices_0", torch.ops.aten.max_pool3d_with_indices, (rnd(torch.float32, (1, 3, 2, 10)), [2, 2, 2], [1, 1, 1], [1, 1, 1],), dict()),
      # ("aten_max_pool3d_with_indices_2", torch.ops.aten.max_pool3d_with_indices, (torch.arange(0, 60).reshape(1, 3, 2, 10), [2, 2, 2], [1, 1, 1], [1, 1, 1],), dict()),
      ("aten_maximum_0", torch.ops.aten.maximum, (rnd(torch.float32, (10, 10)), rnd(torch.float32, (10, 10)),), dict()),
      ("aten_mean_0", torch.ops.aten.mean, (rnd(torch.float32, (10, 10)),), dict()),
      ("aten_mean_dim_0", torch.ops.aten.mean.dim, (rnd(torch.float32, (10, 10)), None,), dict()),
      # ("aten_min_dim_0", torch.ops.aten.min.dim, (rnd(torch.float32, (10, 10)), 1,), dict()),
      ("aten_minimum_0", torch.ops.aten.minimum, (rnd(torch.float32, (10, 10)), rnd(torch.float32, (10, 10)),), dict()),
      ("aten_mm_0", torch.ops.aten.mm, (rnd(torch.float32, (10, 10)), rnd(torch.float32, (10, 10)),), dict()),
      ("aten_mul_Scalar_0", torch.ops.aten.mul.Scalar, (rnd(torch.float32, (10, 10)), 0.123,), dict()),
      ("aten_mul_Tensor_0", torch.ops.aten.mul.Tensor, (rnd(torch.float32, (10, 10)), rnd(torch.float32, (10, 10)),), dict()),
      # ("aten__native_batch_norm_legit_0", torch.ops.aten._native_batch_norm_legit, (rnd(torch.float32, (10, 10)), None, None, rnd(torch.float32, (10,)), rnd(torch.float32, (10,)), False, 1.0, 1.0,), dict()),
      ("aten__native_batch_norm_legit_no_stats_0", torch.ops.aten._native_batch_norm_legit.no_stats, (rnd(torch.float32, (1, 3, 2, 10)), rnd(torch.float32, (1, 3, 1, 1)), rnd(torch.float32, (1, 3, 1, 1)), True, 0.0, 1.0,), dict()),
      # skip below test for wip jax lowering
      # ("aten__native_batch_norm_legit_no_training_0", torch.ops.aten._native_batch_norm_legit_no_training, (rnd(torch.float32, (10, 10)), None, None, rnd(torch.float32, (10,)), rnd(torch.float32, (10,)), 1.0, 1.0,), dict()),
      # ("aten_native_dropout_0", torch.ops.aten.native_dropout, (rnd(torch.float32, (10, 10)), 1.0, True,), dict()),
      ("aten_native_group_norm_0", torch.ops.aten.native_group_norm, (rnd(torch.float32, (1, 3, 2, 10)), None, None, 1, 3, 20, 1, 0.0,), dict()),
      ("aten_native_group_norm_1", torch.ops.aten.native_group_norm, (rnd(torch.float32, (1, 3, 2, 10)), rnd(torch.float32, (3,)), rnd(torch.float32, (3,)), 1, 3, 20, 1, 0.0,), dict()),
      ("aten_native_layer_norm_0", torch.ops.aten.native_layer_norm, (rnd(torch.float32, (1, 3, 2, 10)), [1, 3, 2, 10], None, None, 0.0,), dict()),
      ("aten_native_layer_norm_1", torch.ops.aten.native_layer_norm, (rnd(torch.float32, (1, 3, 2, 10)), [3, 2, 10], None, None, 0.0,), dict()),
      ("aten_native_layer_norm_2", torch.ops.aten.native_layer_norm, (rnd(torch.float32, (2, 3, 2, 10)), [2, 10], None, None, 0.0,), dict()),
      ("aten_native_layer_norm_3", torch.ops.aten.native_layer_norm, (rnd(torch.float32, (2, 3, 2, 10)), [3, 2, 10], rnd(torch.float32, (3, 2, 10)), rnd(torch.float32, (3, 2, 10)), 0.0,), dict()),
      ("aten_native_layer_norm_4", torch.ops.aten.native_layer_norm, (rnd(torch.float32, (2, 3, 2, 10)), [3, 2, 10], rnd(torch.float32, (3, 2, 10)), rnd(torch.float32, (3, 2, 10)), 2,), dict()),
      ("aten_native_layer_norm_5", torch.ops.aten.native_layer_norm, (rnd(torch.float32, (2, 3, 2, 4, 5)), [3, 2, 4, 5], rnd(torch.float32, (3, 2, 4, 5)), rnd(torch.float32, (3, 2, 4, 5)), 0.1,), dict()),
      ("aten_native_layer_norm_6", torch.ops.aten.native_layer_norm, (rnd(torch.float32, (2, 3, 2, 4, 5)), [2, 4, 5], rnd(torch.float32, (2, 4, 5)), rnd(torch.float32, (2, 4, 5)), 0.1,), dict()),
      ("aten_ne_Scalar_2", torch.ops.aten.ne.Scalar, (rnd(torch.float32, (10, 10)), 1,), dict()),
      ("aten_ne_Tensor_0", torch.ops.aten.ne.Tensor, (rnd(torch.float32, (10, 10)), rnd(torch.float32, (10, 10)),), dict()),
      ("aten_neg_0", torch.ops.aten.neg, (rnd(torch.float32, (10, 10)),), dict()),
      # ("aten_nonzero_2", torch.ops.aten.nonzero, (rnd(torch.float32, (10, 10)),), dict()),
      ("aten__pdist_forward_0", torch.ops.aten._pdist_forward, (rnd(torch.float32, (10, 10)), 1.0,), dict()),
      ("aten_permute_0", torch.ops.aten.permute, (rnd(torch.float32, (10, 10)), [0, 1],), dict()),
      ("aten_permute_copy_0", torch.ops.aten.permute_copy, (rnd(torch.float32, (2, 2, 2)), [1, 2, 0],), dict()),
      ("aten_pixel_shuffle_0", torch.ops.aten.pixel_shuffle, (rnd(torch.float32, (1, 3, 10, 10)), 1,), dict()),
      ("aten_pixel_shuffle_1", torch.ops.aten.pixel_shuffle, (rnd(torch.float32, (1, 12, 10, 10)), 2,), dict()),
      ("aten_pixel_shuffle_2", torch.ops.aten.pixel_shuffle, (rnd(torch.float32, (2, 18, 5, 7)), 3,), dict()),
      ("aten_pixel_shuffle_3", torch.ops.aten.pixel_shuffle, (rnd(torch.float32, (12, 10, 10)), 2,), dict()),
      ("aten_pixel_unshuffle_0", torch.ops.aten.pixel_unshuffle, (rnd(torch.float32, (1, 3, 10, 10)), 2,), dict()),
      ("aten_pixel_unshuffle_1", torch.ops.aten.pixel_unshuffle, (rnd(torch.float32, (2, 2, 15, 21)), 3,), dict()),
      ("aten_pixel_unshuffle_2", torch.ops.aten.pixel_unshuffle, (rnd(torch.float32, (3, 10, 10)), 2,), dict()),
      ("aten_prelu_0", torch.ops.aten.prelu, (rnd(torch.float32, (1, 8, 5, 5), -1.0, 1.0), rnd(torch.float32, (8,)),), dict()),
      ("aten_prelu_1", torch.ops.aten.prelu, (rnd(torch.float32, (10, 10), -1.0, 1.0), rnd(torch.float32, (1,)),), dict()),
      # `rnd` never produces signed zeros, non-finite values, or a zero/negative
      # weight, which is where the relu-based lowering registered in
      # `_decomp_registry.py` could diverge from the reference
      # `where(x > 0, x, w * x)` form. Cover them explicitly.
      ("aten_prelu_signed_zero", torch.ops.aten.prelu, (torch.tensor([-0.0, 0.0, -1.0, 1.0]), torch.tensor([0.25]),), dict()),
      ("aten_prelu_non_finite", torch.ops.aten.prelu, (torch.tensor([float("nan"), float("inf"), float("-inf"), -2.0, 2.0]), torch.tensor([0.25]),), dict()),
      ("aten_prelu_zero_weight", torch.ops.aten.prelu, (torch.tensor([-1.0, -0.0, 0.0, 1.0]), torch.tensor([0.0]),), dict()),
      ("aten_prelu_negative_weight", torch.ops.aten.prelu, (torch.tensor([-1.0, -0.0, 0.0, 1.0]), torch.tensor([-0.5]),), dict()),
      ("aten_prelu_per_channel_edges", torch.ops.aten.prelu, (torch.tensor([[[[-0.0]], [[float("inf")]], [[float("-inf")]], [[float("nan")]]]]), torch.tensor([0.0, 0.25, -0.5, 1.0]),), dict()),
      ("aten_pow_Scalar_0", torch.ops.aten.pow.Scalar, (1.123, rnd(torch.float32, (10, 10)),), dict()),
      ("aten_pow_Tensor_Scalar_0", torch.ops.aten.pow.Tensor_Scalar, (rnd(torch.float32, (10, 10)), 1.2,), dict()),
      ("aten_pow_Scalar_1", torch.ops.aten.pow.Scalar, (10000, torch.randn(16 * 8),), dict()),
      ("aten_pow_Tensor_Tensor_0", torch.ops.aten.pow.Tensor_Tensor, (rnd(torch.float32, (10, 10)), rnd(torch.float32, (10, 10)),), dict()),
      ("aten_prod_0", torch.ops.aten.prod, (rnd(torch.float32, (10, 10)),), dict()),
      ("aten_prod_dim_int_0", torch.ops.aten.prod.dim_int, (rnd(torch.float32, (10, 10)), 1,), dict()),
      ("aten_reciprocal_0", torch.ops.aten.reciprocal, (rnd(torch.float32, (10, 10)),), dict()),
      ("aten_reflection_pad1d_0", torch.ops.aten.reflection_pad1d, (rnd(torch.float32, (10, 10)), [0, 1],), dict()),
      ("aten_reflection_pad2d_0", torch.ops.aten.reflection_pad2d, (rnd(torch.float32, (3, 2, 10)), [1, 1, 1, 1],), dict()),
      ("aten_reflection_pad3d_0", torch.ops.aten.reflection_pad3d, (rnd(torch.float32, (3, 3, 3, 3)), [1, 2, 1, 2, 1, 2],), dict()),
      ("aten_relu_0", torch.ops.aten.relu, (rnd(torch.float32, (10, 10)),), dict()),
      ("aten_remainder_Scalar_2", torch.ops.aten.remainder.Scalar, (rnd(torch.float32, (10, 10)), 2,), dict()),
      ("aten_remainder_Tensor_0", torch.ops.aten.remainder.Tensor, (rnd(torch.float32, (10, 10)), rnd(torch.float32, (10, 10)),), dict()),
      # ("aten_replication_pad2d_0", torch.ops.aten.replication_pad2d, (rnd(torch.float32, (3, 2, 10)), [1, 1, 1, 1],), dict()),
      # ("aten_replication_pad3d_0", torch.ops.aten.replication_pad3d, (rnd(torch.float32, (1, 3, 2, 10)), [1, 1, 1, 1, 1, 1],), dict()),
      ("aten_roll_0", torch.ops.aten.roll, (rnd(torch.float32, (10, 10)), [0, 1], [0, 1],), dict()),
      ("aten_round_0", torch.ops.aten.round, (rnd(torch.float32, (10, 10)),), dict()),
      ("aten_rsqrt_0", torch.ops.aten.rsqrt, (rnd(torch.float32, (10, 10)),), dict()),
      ("aten_rsub_Scalar_0", torch.ops.aten.rsub.Scalar, (rnd(torch.float32, (10, 10)), 0.123,), dict()),
      ("aten_scatter_add_0", torch.ops.aten.scatter_add, (rnd(torch.float32, (10, 10)), 1, rnd(torch.int64, (2, 2)), rnd(torch.float32, (10, 10)),), dict()),
      ("aten_scatter_reduce_two_0", torch.ops.aten.scatter_reduce.two, (rnd(torch.float32, (10, 10)), 1, rnd(torch.int64, (10, 10)), rnd(torch.float32, (10, 10)), "sum",), dict()),
      ("aten_scatter_src_0", torch.ops.aten.scatter.src, (rnd(torch.float32, (10, 10)), 1, rnd(torch.int64, (10, 10)), rnd(torch.float32, (10, 10)),), dict()),
      ("aten_scatter_value_0", torch.ops.aten.scatter.value, (rnd(torch.float32, (10, 10)), 1, rnd(torch.int64, (10, 10)), 1,), dict()),
      ("aten_select_copy_int_0", torch.ops.aten.select_copy.int, (rnd(torch.float32, (10, 10)), 1, 0,), dict()),
      ("aten_select_int_0", torch.ops.aten.select.int, (rnd(torch.float32, (10, 10)), 1, 1,), dict()),
      ("aten_select_scatter_0", torch.ops.aten.select_scatter, (rnd(torch.float32, (10, 10)), rnd(torch.int64, (10,)), 1, 0,), dict()),
      ("aten_sigmoid_0", torch.ops.aten.sigmoid, (rnd(torch.float32, (10, 10)),), dict()),
      ("aten_sign_0", torch.ops.aten.sign, (rnd(torch.float32, (10, 10)),), dict()),
      ("aten_sin_0", torch.ops.aten.sin, (rnd(torch.float32, (10, 10)),), dict()),
      ("aten_sinh_0", torch.ops.aten.sinh, (rnd(torch.float32, (10, 10)),), dict()),
      ("aten_slice_copy_Tensor_0", torch.ops.aten.slice_copy.Tensor, (rnd(torch.float32, (10, 10)),), dict()),
      # TODO b/478909085 - Re-enable below tests once MLIR in OSS is updated.
      # ("aten_slice_scatter_0", torch.ops.aten.slice_scatter, (rnd(torch.float32, (10, 10)), rnd(torch.float32, (10, 10)), 1,), dict()),
      # ("aten_slice_scatter_1", torch.ops.aten.slice_scatter, (rnd(torch.float32, (10, 10)), rnd(torch.float32, (4, 10)), 0, 1, 5), dict()),
      # ("aten_slice_scatter_2", torch.ops.aten.slice_scatter, (rnd(torch.float32, (10, 10)), rnd(torch.float32, (3, 10)), 0, -6, -3), dict()),
      # ("aten_slice_scatter_3", torch.ops.aten.slice_scatter, (rnd(torch.float32, (10, 10)), rnd(torch.float32, (3, 10)), 0, 2, 8, 2), dict()),
      # ("aten_slice_scatter_4", torch.ops.aten.slice_scatter, (rnd(torch.float32, (10, 10)), rnd(torch.float32, (2, 10)), 0, 2, 7, 3), dict()),
      # ("aten_slice_scatter_5", torch.ops.aten.slice_scatter, (rnd(torch.float32, (0, 10)), rnd(torch.float32, (0, 3)), 1, 0, -7), dict()),
      # ("aten_slice_scatter_6", torch.ops.aten.slice_scatter, (rnd(torch.float32, (8, 3, 3)), rnd(torch.float32, (0, 3, 3)), 0, -8, 0), dict()),
      ("aten_slice_Tensor_0", torch.ops.aten.slice.Tensor, (rnd(torch.float32, (10, 10)), 1,), dict()),
      ("aten_slice_Tensor_1", torch.ops.aten.slice.Tensor, (rnd(torch.float32, (10, 10)), 1, 0, 9, 2), dict()),
      ("aten_slice_Tensor_2", torch.ops.aten.slice.Tensor, (rnd(torch.float32, (2, 5, 10, 10)), 2, 1, None, 2), dict()),
      ("aten_slice_Tensor_3", torch.ops.aten.slice.Tensor, (rnd(torch.float32, (10, 10)), 0, -8, -1, 3), dict()),
      ("aten_slice_Tensor_4", torch.ops.aten.slice.Tensor, (rnd(torch.float32, (10, 10)), 1, 0, sys.maxsize, 2), dict()),
      ("aten_slice_Tensor_5", torch.ops.aten.slice.Tensor, (rnd(torch.float32, (2, 5, 10, 10)), 2, None, sys.maxsize, 2), dict()),
      ("aten_slice_copy_Tensor_1", torch.ops.aten.slice_copy.Tensor, (rnd(torch.float32, (10, 10)), 1, 0, 10, 2), dict()),
      ("aten__softmax_0", torch.ops.aten._softmax, (rnd(torch.float32, (10, 10)), 1, False,), dict()),
      ("aten_split_copy_Tensor_0", torch.ops.aten.split_copy.Tensor, (rnd(torch.float32, (10, 10)), 2,), dict()),
      ("aten_split_with_sizes_0", torch.ops.aten.split_with_sizes, (rnd(torch.float32, (10, 10)), [1, 2, 3, 4],), dict()),
      ("aten_split_with_sizes_1", torch.ops.aten.split_with_sizes, (rnd(torch.float32, (10, 10)), [10],), dict()),
      ("aten_sqrt_0", torch.ops.aten.sqrt, (rnd(torch.float32, (10, 10)),), dict()),
      ("aten_squeeze_copy_dim_0", torch.ops.aten.squeeze_copy.dim, (rnd(torch.float32, (10, 10)), 0,), dict()),
      ("aten_squeeze_dims_0", torch.ops.aten.squeeze.dims, (rnd(torch.float32, (10, 10)), [0, 1],), dict()),
      # ("aten_stack_0", torch.ops.aten.stack, ([torch.randn((10, 10)).to(torch.float32), torch.randn((10, 10)).to(torch.float32), torch.randn((10, 10)).to(torch.float32)],), dict()),
      # ("aten_stack_1", torch.ops.aten.stack, ([torch.randn((10, 10)).to(torch.float32), torch.randn((10, 10)).to(torch.float32), torch.randn((10, 10)).to(torch.float32)],), dict()),
      # ("aten_stack_2", torch.ops.aten.stack, ([torch.randn((10, 10)).to(torch.float32), torch.randn((10, 10)).to(torch.float32), torch.randn((10, 10)).to(torch.float32)],), dict()),
      ("aten_sub_Scalar_0", torch.ops.aten.sub.Scalar, (rnd(torch.float32, (10, 10)), 0.123,), dict()),
      ("aten_sub_Tensor_0", torch.ops.aten.sub.Tensor, (rnd(torch.float32, (10, 10)), rnd(torch.float32, (10, 10)),), dict()),
      ("aten_sum_dim_IntList_0", torch.ops.aten.sum.dim_IntList, (rnd(torch.float32, (10, 10)), None,), dict()),
      ("aten_tan_0", torch.ops.aten.tan, (rnd(torch.float32, (10, 10)),), dict()),
      ("aten_tanh_0", torch.ops.aten.tanh, (rnd(torch.float32, (10, 10)),), dict()),
      ("aten_topk_dim-1_largest", torch.ops.aten.topk, (rnd(torch.float32, (4, 6)), 3), dict(dim=-1, largest=True, sorted=True)),
      ("aten_topk_dim0_smallest", torch.ops.aten.topk, (rnd(torch.float32, (4, 6)), 2), dict(dim=0, largest=False, sorted=True)),
      ("aten_topk_dim1_largest", torch.ops.aten.topk, (rnd(torch.float32, (3, 4, 5)), 2), dict(dim=1, largest=True, sorted=True)),
      ("aten_topk_dim-1_smallest", torch.ops.aten.topk, (torch.arange(0, 12, dtype=torch.float32).reshape(4, 3), 2), dict(dim=-1, largest=False, sorted=True)),
      ("aten_topk_dim0_largest", torch.ops.aten.topk, (torch.arange(0, 12, dtype=torch.float32).reshape(4, 3), 2), dict(dim=0, largest=True, sorted=True)),
      ("aten_transpose_copy_int_0", torch.ops.aten.transpose_copy.int, (rnd(torch.float32, (10, 10)), 0, 1,), dict()),
      ("aten_tril_0", torch.ops.aten.tril, (rnd(torch.float32, (10, 10)),), dict()),
      ("aten_trunc_0", torch.ops.aten.trunc, (rnd(torch.float32, (10, 10)),), dict()),
      ("aten_unbind_copy_int_0", torch.ops.aten.unbind_copy.int, (rnd(torch.float32, (10, 10)),), dict()),
      ("aten_unfold_copy_0", torch.ops.aten.unfold, (rnd(torch.float32, (4, 4)), 0, 2, 1), dict()),
      ("aten_unfold_copy_1", torch.ops.aten.unfold, (rnd(torch.float32, (4, 4)), 1, 2, 1), dict()),
      ("aten_unfold_copy_2", torch.ops.aten.unfold, (rnd(torch.float32, (5, 5)), 1, 1, 2), dict()),
      ("aten_unfold_copy_3", torch.ops.aten.unfold, (rnd(torch.float32, (2, 4, 4)), -1, 2, 1), dict()),
      ("aten_unsqueeze_copy_0", torch.ops.aten.unsqueeze_copy, (rnd(torch.float32, (2, 0, 2)), 1,), dict()),
      ("aten_upsample_bilinear2d_0", torch.ops.aten.upsample_bilinear2d, (rnd(torch.float32, (1, 3, 2, 10)), [3, 20], False,), dict()),
      ("aten_upsample_nearest2d_0", torch.ops.aten.upsample_nearest2d, (rnd(torch.float32, (1, 3, 2, 10)), [3, 20],), dict()),
      # ("aten_var_correction_0", torch.ops.aten.var.correction, (rnd(torch.float32, (10, 10)),), dict()),
      # ("aten_var_correction_2", torch.ops.aten.var.correction, (rnd(torch.float32, (10, 10)),), dict(correction=0)),
      ("aten_view_0", torch.ops.aten.view, (rnd(torch.float32, (10, 10)), [1, 100],), dict()),
      ("aten_view_copy_0", torch.ops.aten.view_copy, (rnd(torch.float32, (10, 10)), [2, 5, 10],), dict()),
      ("aten_where_self_0", torch.ops.aten.where.self, (rnd(torch.bool, (10, 10)), rnd(torch.float32, (10, 10)), rnd(torch.float32, (10, 10)),), dict()),
      # fmt: on
      # pyformat: enable
  )
  def test_lowering_op(self, op, args, kwargs):
    self._run_export_and_compare(op, args, kwargs)

  @parameterized.named_parameters(
      # fmt: off
      # pyformat: disable
      ("prelu", torch.ops.aten.prelu, (rnd(torch.float32, (1, 8, 5, 5), -1.0, 1.0), rnd(torch.float32, (8,)),), dict()),
      ("pixel_shuffle", torch.ops.aten.pixel_shuffle, (rnd(torch.float32, (1, 12, 10, 10)), 2,), dict()),
      ("pixel_unshuffle", torch.ops.aten.pixel_unshuffle, (rnd(torch.float32, (1, 3, 10, 10)), 2,), dict()),
      ("slice_step2", torch.ops.aten.slice.Tensor, (rnd(torch.float32, (1, 4, 10, 10)), 2, 0, sys.maxsize, 2), dict()),
      # fmt: on
      # pyformat: enable
  )
  def test_gpu_clean_lowering(self, op, args, kwargs):
    """Asserts these ops lower to forms the TFLite GPU delegate accepts.

    The lowered module must contain no op that legalizes to TFLite GATHER_ND
    (stablehlo.gather), GREATER (stablehlo.compare), or SELECT
    (stablehlo.select), and no tensor of rank greater than 4.

    This is a coarse proxy: it greps the StableHLO dump, which is an
    intermediate rather than the flatbuffer the delegate consumes, against a
    hand-maintained list of op names. It catches the regressions these
    lowerings were written to prevent, but it cannot see delegate constraints
    beyond that list. Treat a failure here as real and a pass as weak
    evidence.
    """
    ep, args, kwargs = export_without_scalar_inputs(op, args, kwargs)
    lowered = backend.export.exported_program_to_mlir(ep)
    text = lowered.get_text()
    for bad_op in ("stablehlo.gather", "stablehlo.compare", "stablehlo.select"):
      self.assertNotIn(bad_op, text)
    for shape_str in re.findall(r"tensor<([^>]*)>", text):
      rank = len(re.findall(r"(?:\d+|\?)x", shape_str))
      self.assertLessEqual(rank, 4, f"tensor<{shape_str}> exceeds rank 4")

  def test_prelu_preserves_signed_zero(self):
    """PReLU's relu-based lowering must agree with torch on the sign of zero.

    `_run_export_and_compare` compares with `np.allclose`, which treats 0.0 and
    -0.0 as equal, so the parameterized cases above cannot catch a sign flip.
    `relu(x) - w * relu(-x)` and `where(x > 0, x, w * x)` are only bit-identical
    at x = -0.0 because `relu` propagates the negative zero; assert that
    directly rather than relying on the value comparison.
    """
    x = torch.tensor([-0.0, 0.0, -1.0, 1.0])
    weight = torch.tensor([0.25])

    expected = torch.ops.aten.prelu(x, weight)
    ep, args, kwargs = export_without_scalar_inputs(
        torch.ops.aten.prelu, (x, weight), dict()
    )
    lowered = backend.export.exported_program_to_mlir(ep)
    np_args, np_kwargs = pytree.tree_map_only(
        torch.is_tensor, lambda t: t.detach().numpy(), [args, kwargs]
    )
    actual = pytree.tree_flatten([lowered(*np_args, **np_kwargs)])[0][0]
    actual = np.array(actual)
    expected_np = expected.detach().numpy()

    # Guard the fixture: without a negative zero in the reference output the
    # signbit comparison below would pass vacuously.
    self.assertTrue(np.signbit(expected_np[0]), "fixture lost its -0.0")

    np.testing.assert_array_equal(
        np.signbit(actual),
        np.signbit(expected_np),
        err_msg=f"sign of zero not preserved: got {actual!r}",
    )

  @googletest.skip("wip jax lowering")
  def test_aten_native_batch_norm_legit(self):
    batch = 3
    channel = 2
    args = (
        torch.randn((batch, channel, 2, 2)).to(torch.float32),
        torch.ones(channel),
        torch.zeros(channel),
        torch.zeros(channel),
        torch.ones(channel),
        False,
        0.5,
        1,
    )
    kwargs = dict()
    self._run_export_and_compare(
        torch.ops.aten._native_batch_norm_legit, args, kwargs
    )

  @googletest.skip("wip jax lowering")
  def test_aten_native_batch_norm_legit_none(self):
    batch = 3
    channel = 2
    args = (
        torch.randn((batch, channel, 4, 4)).to(torch.float32),
        None,
        None,
        torch.ones(channel),
        torch.zeros(channel),
        False,
        0.5,
        1,
    )
    kwargs = dict()
    self._run_export_and_compare(
        torch.ops.aten._native_batch_norm_legit, args, kwargs
    )

  @googletest.skip("wip jax lowering")
  def test_aten_native_batch_norm_legit_training_none(self):
    batch = 3
    channel = 2
    args = (
        torch.randn((batch, channel, 4, 3)).to(torch.float32),
        None,
        None,
        torch.zeros(channel),
        torch.ones(channel),
        True,
        0.2,
        2e-05,
    )
    kwargs = dict()
    self._run_export_and_compare(
        torch.ops.aten._native_batch_norm_legit, args, kwargs
    )

  @googletest.skip("wip jax lowering")
  def test_aten_native_batch_norm_legit_no_training(self):
    batch = 3
    channel = 2
    args = (
        torch.randn((batch, channel, 4, 3)).to(torch.float32),
        torch.ones(channel),
        torch.zeros(channel),
        torch.zeros(channel),
        torch.ones(channel),
        0.2,
        2e-05,
    )
    kwargs = dict()
    self._run_export_and_compare(
        torch.ops.aten._native_batch_norm_legit_no_training, args, kwargs
    )

  @googletest.skip("wip jax lowering")
  def test_aten_native_batch_norm_training(self):
    batch = 3
    channel = 2
    args = (
        torch.randn((batch, channel, 4, 3)).to(torch.float32),
        torch.ones(channel),
        torch.zeros(channel),
        torch.zeros(channel),
        torch.ones(channel),
        True,
        0.1,
        1e-05,
    )
    kwargs = dict()
    self._run_export_and_compare(torch.ops.aten.native_batch_norm, args, kwargs)

  @googletest.skip("wip jax lowering")
  def test_aten_native_batch_norm_training_none(self):
    batch = 3
    channel = 2
    args = (
        torch.randn((batch, channel, 4, 3)).to(torch.float32),
        None,
        None,
        torch.zeros(channel),
        torch.ones(channel),
        True,
        0.1,
        1e-05,
    )
    kwargs = dict()
    self._run_export_and_compare(torch.ops.aten.native_batch_norm, args, kwargs)

  @googletest.skip("wip jax lowering")
  def test_aten_native_batch_norm_eval(self):
    batch = 3
    channel = 2
    args = (
        torch.randn((batch, channel, 4, 3)).to(torch.float32),
        torch.ones(channel),
        torch.zeros(channel),
        torch.zeros(channel),
        torch.ones(channel),
        False,
        0.2,
        2e-05,
    )
    kwargs = dict()
    self._run_export_and_compare(torch.ops.aten.native_batch_norm, args, kwargs)

  def _run_export_convert_and_compare(
      self,
      func,
      args,
      kwargs,
      atol=1e-3,
      rtol=1e-5,
      equal_nan=True,
      ignore_indices=False,
      check_values=True,
  ):
    """Assert func, args, and kwargs can be converted and pass numerical validation."""
    with self.subTest("torch_eval"):
      expected = func(*args, **kwargs)

    with self.subTest("torch_convert_eval"):
      ep, new_args, new_kwargs = export_without_scalar_inputs(
          func, args, kwargs
      )
      # These are op-fidelity tests against torch semantics, which include
      # int64 inputs and outputs; keep 64-bit types rather than relying on the
      # converter's downcast default.
      edge_model = litert_torch.convert(
          ep.module(), new_args, new_kwargs, enable_x64=True
      )

      np_args, np_kwargs = pytree.tree_map_only(
          torch.is_tensor, lambda x: x.detach().numpy(), [new_args, new_kwargs]
      )
      actual = pytree.tree_flatten(edge_model(*np_args, **np_kwargs))[0]

    with self.subTest("torch_convert_eval_diff:" + str(atol)):
      if ignore_indices and isinstance(expected, tuple) and len(expected) == 2:
        expected = expected[0]
        actual = actual[0]

      self._diff_output(
          expected,
          actual,
          atol=atol,
          rtol=rtol,
          equal_nan=equal_nan,
          check_values=check_values,
      )

  @parameterized.named_parameters(
      # fmt: off
      # pyformat: disable
      ("aten_multinomial_1d_no_replacement", torch.ops.aten.multinomial, (rnd(torch.float32, (10,), 0.1, 1.0), 3, False), dict()),
      ("aten_multinomial_2d_no_replacement", torch.ops.aten.multinomial, (rnd(torch.float32, (4, 10), 0.1, 1.0), 3, False), dict()),
      # fmt: on
      # pyformat: enable
  )
  def test_convert_stochastic_op(self, op, args, kwargs):
    self._run_export_convert_and_compare(op, args, kwargs, check_values=False)

  @parameterized.named_parameters(
      # fmt: off
      # pyformat: disable
      ("aten_full_0", torch.ops.aten.full, ((5, 5), 0.123,), dict()),
      ("aten_view_0", torch.ops.aten.view, (rnd(torch.float32, (10, 10)), [1, 100],), dict()),
      # fmt: on
      # pyformat: enable
  )
  def test_convert_op(self, op, args, kwargs):
    self._run_export_convert_and_compare(op, args, kwargs)

  def test_conv_transpose1d(self):
    x = torch.randn(1, 1, 16)
    weight = torch.randn(1, 1, 4)
    bias = torch.randn(1)
    self._run_export_convert_and_compare(
        torch.ops.aten.convolution.default,
        (x, weight, bias, [2], [0], [1], True, [0], 1),
        dict(),
    )

  def test_conv_transpose2d_output_padding(self):
    x = torch.randn(1, 1, 8, 8)
    weight = torch.randn(1, 1, 3, 3)
    bias = torch.randn(1)
    self._run_export_convert_and_compare(
        torch.ops.aten.convolution.default,
        (x, weight, bias, [2, 2], [0, 0], [1, 1], True, [1, 1], 1),
        dict(),
    )

  def test_conv_transpose_output_padding_with_padding(self):
    # With padding > 0 the rows and columns added by output_padding get
    # contributions from the input, so they are not zeros.
    configs = [
        # (in_shape, weight_shape, stride, pad, output_pad, groups)
        ((1, 4, 7, 6), (4, 8, 4, 4), [2, 2], [1, 1], [1, 1], 1),
        ((1, 4, 7, 6), (4, 8, 3, 3), [2, 2], [1, 1], [1, 1], 1),
        ((1, 4, 7, 6), (4, 8, 3, 3), [3, 3], [1, 1], [2, 0], 1),
        ((1, 4, 7, 6), (4, 4, 4, 4), [2, 2], [2, 1], [1, 1], 2),
        ((1, 4, 16), (4, 8, 3), [2], [1], [1], 1),
    ]
    for in_shape, weight_shape, stride, pad, output_pad, groups in configs:
      x = torch.randn(in_shape)
      weight = torch.randn(weight_shape)
      bias = torch.randn(weight_shape[1] * groups)
      dilation = [1] * len(stride)
      self._run_export_convert_and_compare(
          torch.ops.aten.convolution.default,
          (x, weight, bias, stride, pad, dilation, True, output_pad, groups),
          dict(),
      )

  def test_conv_transpose1d_grouped(self):
    configs = [
        # (in_c, out_c, k, stride, pad, dilation, output_pad, groups, bias, in_shape)
        (4, 8, 4, [2], [0], [1], [0], 2, True, (1, 4, 16)),
        (4, 8, 3, [1], [1], [1], [0], 2, False, (1, 4, 16)),
        (4, 8, 3, [2], [0], [1], [0], 4, True, (1, 4, 16)),
        (6, 12, 3, [1], [0], [1], [0], 3, False, (2, 6, 16)),
    ]
    for (
        in_c,
        out_c,
        k,
        stride,
        pad,
        dilation,
        output_pad,
        groups,
        has_bias,
        in_shape,
    ) in configs:
      x = torch.randn(in_shape)
      weight = torch.randn(in_c, out_c // groups, k)
      bias = torch.randn(out_c) if has_bias else None
      self._run_export_convert_and_compare(
          torch.ops.aten.convolution.default,
          (x, weight, bias, stride, pad, dilation, True, output_pad, groups),
          dict(),
      )

  def test_conv_transpose2d_grouped(self):
    configs = [
        # (in_c, out_c, k, stride, pad, dilation, output_pad, groups, bias, in_shape)
        # VALID padding (pad=0, stride=2)
        (4, 8, 3, [2, 2], [0, 0], [1, 1], [0, 0], 2, True, (1, 4, 8, 8)),
        (4, 8, 3, [2, 2], [0, 0], [1, 1], [0, 0], 2, False, (1, 4, 8, 8)),
        # SAME padding (pad=1, stride=1)
        (4, 8, 3, [1, 1], [1, 1], [1, 1], [0, 0], 2, False, (1, 4, 8, 8)),
        # Depthwise (G=in_c)
        (4, 8, 3, [2, 2], [0, 0], [1, 1], [0, 0], 4, True, (1, 4, 8, 8)),
        (4, 4, 3, [2, 2], [0, 0], [1, 1], [0, 0], 4, False, (1, 4, 8, 8)),
        (4, 4, 3, [1, 1], [1, 1], [1, 1], [0, 0], 4, True, (1, 4, 8, 8)),
        # Channel reducing
        (8, 4, 3, [2, 2], [0, 0], [1, 1], [0, 0], 2, True, (1, 8, 8, 8)),
        # 3 groups
        (6, 12, 3, [1, 1], [0, 0], [1, 1], [0, 0], 3, True, (1, 6, 8, 8)),
        (6, 12, 3, [2, 2], [0, 0], [1, 1], [0, 0], 3, False, (1, 6, 8, 8)),
    ]
    for (
        in_c,
        out_c,
        k,
        stride,
        pad,
        dilation,
        output_pad,
        groups,
        has_bias,
        in_shape,
    ) in configs:
      x = torch.randn(in_shape)
      weight = torch.randn(in_c, out_c // groups, k, k)
      bias = torch.randn(out_c) if has_bias else None
      self._run_export_convert_and_compare(
          torch.ops.aten.convolution.default,
          (x, weight, bias, stride, pad, dilation, True, output_pad, groups),
          dict(),
      )


if __name__ == "__main__":
  googletest.main()
