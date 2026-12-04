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
"""Tests for litert_torch.convert."""

import dataclasses
import logging
from typing import Tuple

import litert_torch
from litert_torch import testing
from litert_torch.backend.lowerings import _decomp_registry
from litert_torch.quantize import pt2e_quantizer
from litert_torch.testing import model_coverage
import numpy as np
import torch
from torch import nn
from torchao.quantization.pt2e import quantize_pt2e
import torchvision

from absl.testing import absltest as googletest
try:
  from ai_edge_litert.aot.core import aot_types as litert_types
except ImportError:
  from ai_edge_litert.aot.core import types as litert_types
from ai_edge_litert.aot.vendors import fallback_backend
from ai_edge_litert import interpreter as tfl_interpreter  # pylint: disable=g-direct-tensorflow-import


@dataclasses.dataclass
class TestContainer1:
  data_1: torch.Tensor
  data_2: Tuple[torch.Tensor, torch.Tensor]


torch.export.register_dataclass(
    TestContainer1, serialized_type_name="TestContainer1"
)


@testing.parameterized_class(testing.V1_V2_PARAMETERS)
class TestConvert(testing.V1V2TestCase):
  """Tests conversion of various modules."""

  def setUp(self):
    super().setUp()
    torch.manual_seed(0)

  def test_convert_add(self):
    """Tests conversion of a simple Add module."""

    class Add(nn.Module):

      def forward(self, a, b):
        return a + b

    args = (
        torch.randn((5, 10)),
        torch.randn((5, 10)),
    )
    torch_module = Add().eval()
    edge_model = litert_torch.convert(torch_module, args)

    self.assertTrue(
        model_coverage.compare_tflite_torch(edge_model, torch_module, args)
    )

  def test_convert_dot_add(self):
    """Tests conversion of a matrix multiplication followed by an add."""

    class DotAdd(nn.Module):

      def forward(self, a, b, c):
        return a @ b + c

    args = (
        torch.randn((5, 10)),
        torch.randn((10, 5)),
        torch.randn((5, 5)),
    )
    torch_module = DotAdd().eval()
    edge_model = litert_torch.convert(torch_module, args)

    self.assertTrue(
        model_coverage.compare_tflite_torch(edge_model, torch_module, args)
    )

  def test_convert_resnet18(self):
    args = (torch.randn(4, 3, 224, 224),)
    torch_module = torchvision.models.resnet18().eval()
    edge_model = litert_torch.convert(torch_module, args)

    self.assertTrue(
        model_coverage.compare_tflite_torch(edge_model, torch_module, args)
    )

  def test_signature_args_ordering(self):
    """Tests conversion of a model with more than 10 arguments."""

    class AddChainWith11Args(nn.Module):
      """A model with 11 arguments."""

      def forward(
          self,
          arg0: torch.Tensor,
          arg1: torch.Tensor,
          arg2: torch.Tensor,
          arg3: torch.Tensor,
          arg4: torch.Tensor,
          arg5: torch.Tensor,
          arg6: torch.Tensor,
          arg7: torch.Tensor,
          arg8: torch.Tensor,
          arg9: torch.Tensor,
          arg10: torch.Tensor,
      ):
        add0 = torch.add(arg0, arg1)
        add1 = torch.add(add0, arg2)
        add2 = torch.add(add1, arg3)
        add3 = torch.add(add2, arg4)
        add4 = torch.add(add3, arg5)
        add5 = torch.add(add4, arg6)
        add6 = torch.add(add5, arg7)
        add7 = torch.add(add6, arg8)
        add8 = torch.add(add7, arg9)
        add9 = torch.add(add8, arg10)
        return add9

    sample_input = lambda: (
        torch.rand((64,), dtype=torch.float32),
        torch.rand((64,), dtype=torch.float32),
        torch.rand((64,), dtype=torch.float32),
        torch.rand((64,), dtype=torch.float32),
        torch.rand((64,), dtype=torch.float32),
        torch.rand((64,), dtype=torch.float32),
        torch.rand((64,), dtype=torch.float32),
        torch.rand((64,), dtype=torch.float32),
        torch.rand((64,), dtype=torch.float32),
        torch.rand((64,), dtype=torch.float32),
        torch.rand((64,), dtype=torch.float32),
    )
    torch_model = AddChainWith11Args().eval()
    edge_model = litert_torch.convert(torch_model, sample_input())

    result = model_coverage.compare_tflite_torch(
        edge_model, torch_model, sample_input, num_valid_inputs=10
    )
    self.assertTrue(result)

  def test_multi_output_model(self):
    """Tests conversion of a model that returns multiple outputs."""

    class BasicAddModelWithMultipleOutputs(nn.Module):
      """A model that returns multiple outputs."""

      def forward(self, arg0, arg1):
        add0 = arg0 + arg1
        mul0 = arg0 * arg1
        return add0, mul0

    sample_input = (
        torch.rand((64,), dtype=torch.float32),
        torch.rand((64,), dtype=torch.float32),
    )

    torch_model = BasicAddModelWithMultipleOutputs().eval()
    edge_model = litert_torch.convert(torch_model, sample_input)

    result = model_coverage.compare_tflite_torch(
        edge_model, torch_model, sample_input
    )
    self.assertTrue(result)

  def test_12_outputs_model(self):
    """Tests conversion of a model that returns more than 10 outputs."""

    class BasicAddModelWithMultipleOutputs(nn.Module):
      """A model that returns multiple outputs."""

      def forward(self, arg0, arg1):
        add0 = arg0 + arg1
        mul0 = arg0 * arg1
        add1 = add0 + mul0
        mul1 = add0 * mul0
        add2 = add1 + mul1
        mul2 = add1 * mul1
        add3 = add2 + mul2
        mul3 = add2 * mul2
        add4 = add3 + mul3
        mul4 = add3 * mul3
        add5 = add4 + mul4
        mul5 = add4 * mul4

        return (
            add0,
            mul0,
            add1,
            mul1,
            add2,
            mul2,
            add3,
            mul3,
            add4,
            mul4,
            add5,
            mul5,
        )

    sample_input = (
        torch.rand((64,), dtype=torch.float32),
        torch.rand((64,), dtype=torch.float32),
    )

    torch_model = BasicAddModelWithMultipleOutputs().eval()
    edge_model = litert_torch.convert(torch_model, sample_input)

    result = model_coverage.compare_tflite_torch(
        edge_model, torch_model, sample_input
    )
    self.assertTrue(result)

  def test_convert_conv_transpose_batch_norm(self):
    """Tests conversion of a model with ConvTranspose2d and BatchNorm2d."""

    channels = 2
    size = 2
    torch_model = nn.Sequential(
        nn.ConvTranspose2d(
            channels, channels, 1, stride=2, dilation=1, bias=False
        ),
        nn.BatchNorm2d(channels),
    )

    torch_model.eval()
    sample_input = (torch.rand(1, channels, size, size),)
    edge_model = litert_torch.convert(torch_model, sample_input)

    result = model_coverage.compare_tflite_torch(
        edge_model, torch_model, sample_input
    )
    self.assertTrue(result)

  def test_convert_model_with_kwargs(self):
    """Test converting a simple model with sample_kwargs."""

    class SampleModel(nn.Module):

      def forward(self, x, y):
        return x + y

    kwargs_gen = lambda: dict(x=torch.randn(10, 10), y=torch.randn(10, 10))

    model = SampleModel().eval()
    edge_model = litert_torch.convert(model, sample_kwargs=kwargs_gen())

    self.assertTrue(
        model_coverage.compare_tflite_torch(
            edge_model, model, kwargs=kwargs_gen
        )
    )

  def test_convert_model_with_args_kwargs(self):
    """Test converting a simple model with both sample_args and sample_kwargs."""

    class SampleModel(nn.Module):

      def forward(self, x, y):
        return x + y

    args_gen = lambda: (torch.randn(10, 10),)
    kwargs_gen = lambda: dict(y=torch.randn(10, 10))

    model = SampleModel().eval()
    edge_model = litert_torch.convert(model, args_gen(), kwargs_gen())

    self.assertTrue(
        model_coverage.compare_tflite_torch(
            edge_model, model, args_gen, kwargs_gen
        )
    )

  def test_convert_model_with_args_nested_kwargs_1(self):
    """Test converting a simple model with both sample_args and nested sample_kwargs."""

    class SampleModel(nn.Module):

      def forward(self, x: torch.Tensor, y: torch.Tensor, z: TestContainer1):
        return x + y + z.data_1 + z.data_2[0] + z.data_2[1]

    args = (torch.randn(10, 10),)
    kwargs = dict(
        y=torch.randn(10, 10),
        z=TestContainer1(
            data_1=torch.randn(10, 10),
            data_2=(torch.randn(10, 10), torch.randn(10, 10)),
        ),
    )
    flat_inputs = {
        "args_0": args[0].numpy(),
        "y": kwargs["y"].numpy(),
        "z_data_1": kwargs["z"].data_1.numpy(),
        "z_data_2_0": kwargs["z"].data_2[0].numpy(),
        "z_data_2_1": kwargs["z"].data_2[1].numpy(),
    }
    self._compare_tflite_torch_args_kwargs(
        SampleModel(), args, kwargs, flat_inputs
    )

  def test_convert_model_with_args_nested_kwargs_2(self):
    """Test converting a simple model with both sample_args and nested sample_kwargs."""

    class SampleModel(nn.Module):

      def forward(self, x, y, z):
        return x + y + z.data_1 + z.data_2[0][0] + z.data_2[1]

    args = (torch.randn(10, 10),)
    kwargs = dict(
        y=torch.randn(10, 10),
        z=TestContainer1(
            data_1=torch.randn(10, 10),
            data_2=[(torch.randn(10, 10),), torch.randn(10, 10)],
        ),
    )
    flat_inputs = {
        "args_0": args[0].numpy(),
        "y": kwargs["y"].numpy(),
        "z_data_1": kwargs["z"].data_1.numpy(),
        "z_data_2_0_0": kwargs["z"].data_2[0][0].numpy(),
        "z_data_2_1": kwargs["z"].data_2[1].numpy(),
    }
    self._compare_tflite_torch_args_kwargs(
        SampleModel(), args, kwargs, flat_inputs
    )

  def test_convert_model_with_args_nested_kwargs_3(self):
    """Test converting a simple model with both sample_args and nested sample_kwargs."""

    class SampleModel(nn.Module):

      def forward(self, x, y, z):
        return x + y + z.data_1 + z.data_2[0]["foo"] + z.data_2[1]

    args = (torch.randn(10, 10),)
    kwargs = dict(
        y=torch.randn(10, 10),
        z=TestContainer1(
            data_1=torch.randn(10, 10),
            data_2=(dict(foo=torch.randn(10, 10)), torch.randn(10, 10)),
        ),
    )
    flat_inputs = {
        "args_0": args[0].numpy(),
        "y": kwargs["y"].numpy(),
        "z_data_1": kwargs["z"].data_1.numpy(),
        "z_data_2_0_foo": kwargs["z"].data_2[0]["foo"].numpy(),
        "z_data_2_1": kwargs["z"].data_2[1].numpy(),
    }
    self._compare_tflite_torch_args_kwargs(
        SampleModel(), args, kwargs, flat_inputs
    )

  def test_convert_model_non_flat_output_dict(self):
    """Test converting a model with non-flat output structure."""

    class SampleModel(nn.Module):

      def forward(self, x, y, z):
        return {"x": x, "y": TestContainer1(data_1=y, data_2=[y, z])}

    args = (torch.randn(10, 10), torch.randn(10, 10), torch.randn(10, 10))
    kwargs = dict()
    flat_inputs = {
        "args_0": args[0].numpy(),
        "args_1": args[1].numpy(),
        "args_2": args[2].numpy(),
    }

    edge_model = litert_torch.convert(SampleModel().eval(), args, kwargs)
    edge_output = edge_model(**flat_inputs)
    np.testing.assert_almost_equal(edge_output["x"], args[0])
    np.testing.assert_almost_equal(edge_output["y_data_1"], args[1])
    np.testing.assert_almost_equal(edge_output["y_data_2_0"], args[1])
    np.testing.assert_almost_equal(edge_output["y_data_2_1"], args[2])

    interpreter = tfl_interpreter.Interpreter(
        model_content=edge_model.model_content()
    )
    runner = interpreter.get_signature_runner("serving_default")
    output_details = runner.get_output_details()
    self.assertIn("x", output_details.keys())
    self.assertIn("y_data_1", output_details.keys())
    self.assertIn("y_data_2_0", output_details.keys())
    self.assertIn("y_data_2_1", output_details.keys())

  def _compare_tflite_torch_args_kwargs(self, model, args, kwargs, flat_inputs):
    model.eval()
    edge_model = litert_torch.convert(model, args, kwargs)
    interpreter = tfl_interpreter.Interpreter(
        model_content=edge_model.model_content()
    )
    runner = interpreter.get_signature_runner("serving_default")
    input_details = runner.get_input_details()
    self.assertEqual(input_details.keys(), flat_inputs.keys())

    reference_output = model(*args, **kwargs)
    tflite_output = edge_model(**flat_inputs)
    np.testing.assert_almost_equal(reference_output, tflite_output)

  def test_convert_model_with_input_mutation(self):
    class SampleModel(nn.Module):

      def forward(self, x):
        x /= 1
        x = x + 10
        return x

    args = (torch.randn(10, 10),)
    torch_module = SampleModel().eval()
    edge_model = litert_torch.convert(torch_module, args)

    self.assertTrue(
        model_coverage.compare_tflite_torch(edge_model, torch_module, args)
    )

  def test_convert_resnet18_pt2e_per_layer(self):
    # Step 1: export resnet18
    args = (torch.randn(1, 3, 224, 224),)
    m = torchvision.models.resnet18().eval()
    m = torch.export.export(m, args).module()

    # Step 2: Insert observers or fake quantize modules
    quantizer = pt2e_quantizer.PT2EQuantizer().set_global(
        pt2e_quantizer.get_symmetric_quantization_config(is_per_channel=False)
    )
    m = quantize_pt2e.prepare_pt2e(m, quantizer)

    # Step 3: Quantize the model
    m = quantize_pt2e.convert_pt2e(m, fold_quantize=False)

    # pylint: disable=broad-except
    try:
      litert_torch.convert(m, args)
    except Exception as err:
      self.fail(f"PT2E conversion failed: {err}")
    # pylint: enable=broad-except

  def test_convert_resnet18_pt2e_per_channel(self):
    # Step 1: export resnet18
    args = (torch.randn(1, 3, 224, 224),)
    m = torchvision.models.resnet18().eval()
    m = torch.export.export(m, args).module()

    # Step 2: Insert observers or fake quantize modules
    quantizer = pt2e_quantizer.PT2EQuantizer().set_global(
        pt2e_quantizer.get_symmetric_quantization_config(is_per_channel=True)
    )
    m = quantize_pt2e.prepare_pt2e(m, quantizer)
    # Step 3: Run through example inputs, otherwise per-channel
    # quant may have scalar scale/zero_point
    m(*args)
    # Step 4: Quantize the model
    m = quantize_pt2e.convert_pt2e(m, fold_quantize=False)

    # pylint: disable=broad-except
    try:
      litert_torch.convert(m, args)
    except Exception as err:
      self.fail(f"PT2E conversion failed: {err}")
    # pylint: enable=broad-except

  def test_convert_model_with_bfloat16_inputs(self):
    """Test converting a simple model with torch.bfloat16 input.

    bf16 inputs would remain in converted model signature but be casted to f32
    right after the model inputs.
    """

    class SampleModel(nn.Module):

      def forward(self, x: torch.Tensor):
        return (x + 1) * 1.2

    model = SampleModel().eval()
    args = (torch.randn(10, 10).to(torch.bfloat16),)
    # pylint: disable=broad-except
    try:
      litert_torch.convert(model, args)
    except Exception as err:
      self.fail(f"Conversion failed with bloat16 inputs: {err}")
    # pylint: enable=broad-except

  def test_convert_model_with_torch_linspace_operation(self):
    """Test converting a simple model with torch.linspace operation."""

    class SampleModel(nn.Module):

      def forward(self, x: torch.Tensor):
        return torch.linspace(0.5, 10.5, steps=x.shape[0], dtype=torch.float64)

    model = SampleModel().eval()
    args = (torch.randint(0, 100, (10, 10), dtype=torch.int64),)

    try:
      # Expect this to fix the error during conversion
      litert_torch.convert(model, args)
    except Exception as err:
      self.fail(f"Conversion failed with int64 inputs: {err}")
    # pylint: enable=broad-except

  def test_convert_model_with_torch_div_operation(self):
    """Test converting a simple model with torch.div operation."""

    class SampleModel(nn.Module):

      def forward(self, x: torch.Tensor, y: torch.Tensor):
        return x / y

    model = SampleModel().eval()
    args = (
        torch.randint(0, 100, (10, 10), dtype=torch.int64),
        torch.randint(0, 100, (10, 10), dtype=torch.int64),
    )

    try:
      # Expect this to fix the error during conversion
      litert_torch.convert(model, args)
    except Exception as err:
      self.fail(f"Conversion failed with int64 inputs: {err}")
    # pylint: enable=broad-except

  def _io_dtypes(self, edge_model):
    interpreter = tfl_interpreter.Interpreter(
        model_content=edge_model.model_content()
    )
    runner = interpreter.get_signature_runner("serving_default")
    inputs = {k: v["dtype"] for k, v in runner.get_input_details().items()}
    outputs = {k: v["dtype"] for k, v in runner.get_output_details().items()}
    return inputs, outputs

  def test_convert_downcasts_x64_by_default(self):
    """enable_x64 defaults to False: int64 inputs and outputs become int32."""

    class SampleModel(nn.Module):

      def forward(self, ids: torch.Tensor):
        return ids + 1

    model = SampleModel().eval()
    args = (torch.randint(0, 100, (1, 8), dtype=torch.int64),)

    if self.use_v2:
      # The V2 pipeline downcasts in the TFLite converter and does not emit
      # the per-signature downcast warning.
      edge_model = litert_torch.convert(model, args)
    else:
      with self.assertLogs(level="WARNING") as logs:
        edge_model = litert_torch.convert(model, args)
      downcast_logs = [m for m in logs.output if "downcasts 64-bit" in m]
      self.assertLen(downcast_logs, 1)
      self.assertIn("input 'args_0' (torch.int64)", downcast_logs[0])
      self.assertIn("output 'output_0' (torch.int64)", downcast_logs[0])
    inputs, outputs = self._io_dtypes(edge_model)
    self.assertEqual(set(inputs.values()), {np.int32})
    self.assertEqual(set(outputs.values()), {np.int32})
    np.testing.assert_array_equal(
        edge_model(args[0].to(torch.int32)), model(*args).numpy()
    )

    records = []
    handler = logging.Handler()
    handler.emit = records.append
    logging.getLogger().addHandler(handler)
    try:
      edge_model = litert_torch.convert(model, args, enable_x64=True)
    finally:
      logging.getLogger().removeHandler(handler)
    self.assertEmpty(
        [r for r in records if "downcasts 64-bit" in r.getMessage()]
    )
    inputs, outputs = self._io_dtypes(edge_model)
    self.assertEqual(set(inputs.values()), {np.int64})
    self.assertEqual(set(outputs.values()), {np.int64})

  def test_convert_x64_sentinel_constants_saturate(self):
    """INT64_MAX/INT64_MIN sentinels keep their meaning under enable_x64=False.

    The downcast pass saturates int64 constants to the int32 range rather than
    truncating them, so framework sentinels like `iinfo(long).max` still act as
    +inf/-inf for min/argmax after conversion.
    """
    int64_max = torch.iinfo(torch.int64).max
    int64_min = torch.iinfo(torch.int64).min

    class SampleModel(nn.Module):

      def forward(self, x: torch.Tensor, mask: torch.Tensor):
        # aten.slice with end=INT64_MAX.
        tail = x[:, 1:]
        positions = torch.arange(x.shape[1])
        # First set position: INT64_MAX fill must not become -1.
        first = torch.where(mask, positions, int64_max).min()
        # Last set position: INT64_MIN fill must not become 0.
        last = positions.masked_fill(~mask, int64_min).argmax()
        return tail, first, last

    model = SampleModel().eval()
    x = torch.randint(0, 100, (2, 8), dtype=torch.int64)
    mask = torch.tensor([False, False, True, True, False, True, False, False])
    expected = model(x, mask)
    self.assertEqual(expected[1].item(), 2)
    self.assertEqual(expected[2].item(), 5)

    edge_model = litert_torch.convert(model, (x, mask))
    actual = edge_model(x.to(torch.int32), mask)
    self.assertLen(actual, 3)
    for got, want in zip(actual, expected):
      np.testing.assert_array_equal(got, want.numpy())

  def test_convert_model_with_torch_div_operation_6d_inputs(self):
    """Test converting a simple model with torch.div operation and 6d inputs."""

    class SampleModel(nn.Module):

      def forward(self, x: torch.Tensor, y: torch.Tensor):
        return x / y

    model = SampleModel().eval()
    args = (
        torch.randn((1, 2, 3, 4, 5, 6)),
        torch.randn((1, 1, 1, 1, 1, 1)),
    )

    try:
      # Expect this to fix the error during conversion
      litert_torch.convert(model, args)
    except Exception as err:
      self.fail(f"Conversion failed with 6d inputs: {err}")
    # pylint: enable=broad-except

  def test_convert_model_with_slice_6d_inputs(self):
    """Test converting a simple model with slice and 6d inputs."""

    class SampleModel(nn.Module):

      def forward(self, x: torch.Tensor):
        return x[0:1, 0:2, 0:3, 0:4, 0:5, 0:1]

    model = SampleModel().eval()
    args = (torch.randn((1, 2, 3, 4, 5, 6)),)

    try:
      # Expect this to fix the error during conversion
      litert_torch.convert(model, args)
    except Exception as err:
      self.fail(f"Conversion failed with 6d inputs for slice: {err}")
    # pylint: enable=broad-except

  def test_convert_model_with_strided_slice_6d_inputs(self):
    """Test converting a simple model with strided_slice and 6d inputs."""

    class SampleModel(nn.Module):

      def forward(self, x: torch.Tensor):
        return x[:, :, :, :, :, ::2]

    model = SampleModel().eval()
    args = (torch.randn((1, 2, 3, 4, 5, 6)),)

    try:
      # Expect this to fix the error during conversion
      litert_torch.convert(model, args)
    except Exception as err:
      self.fail(f"Conversion failed with 6d inputs for strided_slice: {err}")
    # pylint: enable=broad-except

  @googletest.skipIf(
      litert_torch.config.in_oss,
      "wait until converter next is completely OSS ready.",
  )
  def test_convert_large_model_with_lightweight_conversion(self):
    """Test converting a simple model with large lazy constants."""

    class SampleModel(nn.Module):

      def __init__(self):
        super().__init__()
        self.weights = [torch.randn(32 * 1024 * 1024) for _ in range(3)]

      def forward(self, x):
        for w in self.weights:
          x = torch.sin(x * w)
        return x

    model = SampleModel().eval()
    args = (torch.randn(1),)
    try:
      em = litert_torch.convert(model, args, lightweight_conversion=True)
    except Exception as err:
      self.fail(f"Conversion failed with large lazy constants: {err}")

    np.testing.assert_allclose(
        em(args[0]),
        model(args[0]).detach().numpy(),
        atol=1e-4,
    )

  def test_convert_model_with_runtime_folding(self):
    """Test converting a simple model with runtime folding."""

    class SampleModel(nn.Module):

      def __init__(self):
        super().__init__()
        self.weights = [torch.randn(32 * 1024 * 1024) for _ in range(6)]

      def forward(self, x):
        for w1, w2 in zip(self.weights, self.weights[1:]):
          x = torch.sin(x * (torch.sin(w1) + torch.cos(w2)))
        return x

    model = SampleModel().eval()
    args = (torch.randn(1),)
    try:
      em = litert_torch.convert(
          model,
          args,
          lightweight_conversion=True,
          runtime_constant_folding=True,
      )
    except Exception as err:
      self.fail(f"Conversion failed with runtime constant folding: {err}")

    np.testing.assert_allclose(
        em(args[0]),
        model(args[0]).detach().numpy(),
        atol=1e-4,
    )

  def test_runtime_folding_removes_constant_subgraph(self):
    """Runtime folding must replace input-independent ops with constants."""
    if self.use_v2:
      self.skipTest("runtime_constant_folding is not supported with use_v2.")

    def mask(n, value):
      # Built from constants only, the way Swin builds its attention mask.
      m = torch.zeros((n, n))
      m[: n // 2, n // 2 :] = value
      return m.masked_fill(m != 0, -100.0 * value)

    class MaskedAdd(nn.Module):

      def forward(self, x, y, z):
        # x and y get same-shape masks with different values, z a different
        # shape: each folded array must land in its own constant.
        return x + mask(8, 1.0), y + mask(8, 2.0), z + mask(4, 3.0)

    model = MaskedAdd().eval()
    args = (torch.randn(8, 8), torch.randn(8, 8), torch.randn(4, 4))
    em = litert_torch.convert(model, args, runtime_constant_folding=True)

    interpreter = tfl_interpreter.Interpreter(model_content=em.model_content())
    op_names = [op["op_name"] for op in interpreter._get_ops_details()]
    self.assertEqual(op_names, ["ADD", "ADD", "ADD"])
    for got, want in zip(em(*args), model(*args)):
      np.testing.assert_allclose(got, want.detach().numpy(), atol=1e-4)

  def test_compile_model(self):
    """Tests AOT compilation of a simple Add module."""

    class Add(nn.Module):

      def forward(self, a, b):
        return a + b

    args = (
        torch.randn((5, 10)),
        torch.randn((5, 10)),
    )
    torch_module = Add().eval()
    compilation_result = litert_torch.experimental_add_compilation_backend(
        fallback_backend.FallbackTarget()
    ).convert(torch_module, args)
    assert isinstance(compilation_result, litert_types.CompilationResult)
    self.assertLen(compilation_result.models_with_backend, 1)
    self.assertEqual(
        compilation_result.models_with_backend[0][0].id(),
        fallback_backend.FallbackBackend.id(),
    )

  def test_convert_conv1d(self):
    """Tests conversion of various nn.Conv1d modules."""
    test_configs = [
        # (in_channels, out_channels, kernel_size, stride, padding, dilation,
        #  groups, bias, input_shape)
        (3, 7, 5, 2, 2, 1, 1, True, (2, 3, 32)),
        (4, 4, 3, 1, 1, 1, 1, False, (1, 4, 16)),
        (4, 8, 3, 1, 1, 2, 2, True, (2, 4, 24)),
    ]
    for (
        in_c,
        out_c,
        k,
        stride,
        padding,
        dilation,
        groups,
        bias,
        in_shape,
    ) in test_configs:
      torch_module = nn.Conv1d(
          in_channels=in_c,
          out_channels=out_c,
          kernel_size=k,
          stride=stride,
          padding=padding,
          dilation=dilation,
          groups=groups,
          bias=bias,
      ).eval()
      args = (torch.randn(in_shape),)
      edge_model = litert_torch.convert(torch_module, args)
      self.assertTrue(
          model_coverage.compare_tflite_torch(edge_model, torch_module, args)
      )

  def test_convert_conv1d_string_padding(self):
    """Tests conversion of nn.Conv1d with padding given as "same" or "valid"."""
    test_configs = [
        # (kernel_size, padding, dilation, groups)
        (3, "same", 1, 1),
        # Even kernels need one more padded element at the end.
        (4, "same", 1, 1),
        (2, "same", 3, 2),
        (5, "same", 2, 1),
        (3, "valid", 1, 1),
        (4, "valid", 2, 2),
    ]
    for k, padding, dilation, groups in test_configs:
      torch_module = nn.Conv1d(
          in_channels=4,
          out_channels=6,
          kernel_size=k,
          padding=padding,
          dilation=dilation,
          groups=groups,
      ).eval()
      args = (torch.randn(1, 4, 16),)
      edge_model = litert_torch.convert(torch_module, args)
      self.assertTrue(
          model_coverage.compare_tflite_torch(edge_model, torch_module, args)
      )

  def test_convert_conv1d_sequential(self):
    """Tests conversion of chained 1D convolutions with bias fusion."""

    class TinyConv1D(nn.Module):

      def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(32, 4, 3, padding=1)
        self.conv2 = nn.Conv1d(4, 1, 3, padding=1)

      def forward(self, x):
        return self.conv2(torch.relu(self.conv1(x)))

    torch_module = TinyConv1D().eval()
    args = (torch.randn(1, 32, 2),)
    edge_model = litert_torch.convert(torch_module, args)
    self.assertTrue(
        model_coverage.compare_tflite_torch(edge_model, torch_module, args)
    )

  def test_decomp_registry_conv1d_and_convolution(self):
    """Tests _conv1d_decomp and _convolution_decomp directly with scalar, tuple, list args."""
    # pylint: disable=protected-access
    x = torch.randn(2, 3, 16)
    w = torch.randn(4, 3, 3)
    b = torch.randn(4)

    # 1. Test _conv1d_decomp with scalar int stride, padding, dilation

    out_conv1d_scalar = _decomp_registry._conv1d_decomp(
        x, w, b, stride=2, padding=1, dilation=1, groups=1
    )
    self.assertEqual(out_conv1d_scalar.shape, (2, 4, 8))

    # 2. Test _conv1d_decomp with list and tuple stride, padding, dilation
    out_conv1d_list = _decomp_registry._conv1d_decomp(
        x, w, b, stride=[2], padding=[1], dilation=[1], groups=1
    )
    self.assertEqual(out_conv1d_list.shape, (2, 4, 8))
    self.assertTrue(torch.allclose(out_conv1d_scalar, out_conv1d_list))

    # 3. Test _convolution_decomp with scalar int args
    out_conv_scalar = _decomp_registry._convolution_decomp(
        x,
        w,
        b,
        stride=2,
        padding=1,
        dilation=1,
        transposed=False,
        output_padding=0,
        groups=1,
    )
    self.assertEqual(out_conv_scalar.shape, (2, 4, 8))
    self.assertTrue(torch.allclose(out_conv1d_scalar, out_conv_scalar))

    # 4. Test _convolution_decomp with list args
    out_conv_list = _decomp_registry._convolution_decomp(
        x,
        w,
        b,
        stride=[2],
        padding=[1],
        dilation=[1],
        transposed=False,
        output_padding=[0],
        groups=1,
    )
    self.assertEqual(out_conv_list.shape, (2, 4, 8))
    self.assertTrue(torch.allclose(out_conv_scalar, out_conv_list))

    # 5. Test SymInt scalar if available
    if hasattr(torch, "sym_int"):
      s = torch.sym_int(2)
      if isinstance(s, torch.SymInt):
        out_sym = _decomp_registry._conv1d_decomp(
            x, w, b, stride=s, padding=1, dilation=1, groups=1
        )
        self.assertEqual(out_sym.shape, (2, 4, 8))

    # 6. Test rank != 3 returns NotImplemented
    x_rank4 = torch.randn(2, 3, 4, 4)
    self.assertEqual(
        _decomp_registry._conv1d_decomp(x_rank4, w), NotImplemented
    )
    self.assertEqual(
        _decomp_registry._convolution_decomp(x_rank4, w), NotImplemented
    )

  def test_convert_model_with_dict_arg(self):
    """Test converting a model taking a dictionary as positional argument."""

    class DictModel(torch.nn.Module):

      def forward(self, inputs: dict):
        return inputs["x"] + inputs["y"]

    args = ({"x": torch.randn(10, 10), "y": torch.randn(10, 10)},)
    kwargs = {}
    flat_inputs = {
        "args_0_x": args[0]["x"].numpy(),
        "args_0_y": args[0]["y"].numpy(),
    }

    self._compare_tflite_torch_args_kwargs(
        DictModel(), args, kwargs, flat_inputs
    )

  def test_conv_transpose_grouped(self):
    """Tests grouped 1D and 2D transposed convolution across diverse parameters (Issue #604)."""
    torch.manual_seed(42)

    # 2D Transposed Convolution Parameter Sweep
    # (in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias, input_shape)
    conv2d_configs = [
        # Standard grouped (1 < G < in_channels) with VALID padding (pad=0, stride=2)
        (4, 8, 3, 2, 0, 1, 2, True, (1, 4, 8, 8)),
        (4, 8, 3, 2, 0, 1, 2, False, (1, 4, 8, 8)),
        # Standard grouped with SAME padding (pad=1, stride=1)
        (4, 8, 3, 1, 1, 1, 2, True, (1, 4, 8, 8)),
        # Standard grouped with pad=0, stride=1
        (4, 8, 3, 1, 0, 1, 2, False, (2, 4, 6, 6)),
        # Depthwise (G == in_channels) with channel multiplier M=2
        (4, 8, 3, 2, 0, 1, 4, True, (1, 4, 8, 8)),
        # Depthwise (G == in_channels) with channel multiplier M=1
        (4, 4, 3, 2, 0, 1, 4, False, (1, 4, 8, 8)),
        (4, 4, 3, 1, 1, 1, 4, True, (1, 4, 8, 8)),
        # Depthwise with channel multiplier M=3
        (4, 12, 3, 1, 0, 1, 4, True, (1, 4, 6, 6)),
        # Channel reducing (in_channels > out_channels)
        (8, 4, 3, 2, 0, 1, 2, True, (1, 8, 8, 8)),
        # 3 groups
        (6, 12, 3, 1, 0, 1, 3, True, (1, 6, 8, 8)),
        (6, 12, 3, 2, 0, 1, 3, False, (1, 6, 8, 8)),
    ]
    for (
        in_c,
        out_c,
        k,
        stride,
        pad,
        dilation,
        groups,
        bias,
        in_shape,
    ) in conv2d_configs:
      m2d = nn.ConvTranspose2d(
          in_channels=in_c,
          out_channels=out_c,
          kernel_size=k,
          stride=stride,
          padding=pad,
          dilation=dilation,
          groups=groups,
          bias=bias,
      ).eval()
      x2d = (torch.randn(in_shape),)
      edge_model2d = litert_torch.convert(m2d, x2d)
      self.assertTrue(
          model_coverage.compare_tflite_torch(edge_model2d, m2d, x2d)
      )

    # 1D Transposed Convolution Parameter Sweep
    # (in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias, input_shape)
    conv1d_configs = [
        # Standard grouped
        (4, 8, 3, 2, 0, 1, 2, True, (1, 4, 16)),
        (4, 8, 3, 1, 1, 1, 2, False, (1, 4, 16)),
        # Depthwise 1D (M=2)
        (4, 8, 3, 2, 0, 1, 4, True, (1, 4, 16)),
        # Depthwise 1D (M=1)
        (4, 4, 3, 1, 0, 1, 4, False, (2, 4, 16)),
        # 3 groups 1D
        (6, 12, 3, 1, 0, 1, 3, True, (1, 6, 16)),
        (6, 12, 3, 2, 0, 1, 3, False, (1, 6, 16)),
    ]
    for (
        in_c,
        out_c,
        k,
        stride,
        pad,
        dilation,
        groups,
        bias,
        in_shape,
    ) in conv1d_configs:
      m1d = nn.ConvTranspose1d(
          in_channels=in_c,
          out_channels=out_c,
          kernel_size=k,
          stride=stride,
          padding=pad,
          dilation=dilation,
          groups=groups,
          bias=bias,
      ).eval()
      x1d = (torch.randn(in_shape),)
      edge_model1d = litert_torch.convert(m1d, x1d)
      self.assertTrue(
          model_coverage.compare_tflite_torch(edge_model1d, m1d, x1d)
      )


if __name__ == "__main__":
  googletest.main()
