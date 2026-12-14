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
"""Tests for the quantizer."""

import litert_torch
from litert_torch.quantize import pt2e_quantizer
from litert_torch.quantize import quant_config
import torch
from torchao.quantization.pt2e import quantize_pt2e
import torchvision

from absl.testing import absltest as googletest


class TestQuantizerSanityBasic(googletest.TestCase):
  """Test the basic sanity of the quantizer.

  This test is to ensure that the quantizer is working as expected.
  """

  def setUp(self):
    super().setUp()
    torch.manual_seed(0)

  def test_quantizer_arg(self):
    """Compare the sizes of models.

    Compare the sizes of models with and without PT2EQuantizer passed in. Expect
    a smaller binary size for the model with PT2EQuantizer.
    """
    model = torchvision.models.vgg16().eval()
    sample_input = (torch.randn(4, 3, 224, 224),)

    quantizer = pt2e_quantizer.PT2EQuantizer().set_global(
        pt2e_quantizer.get_symmetric_quantization_config()
    )
    model = torch.export.export(model, sample_input).module()
    model = quantize_pt2e.prepare_pt2e(model, quantizer)
    model = quantize_pt2e.convert_pt2e(model, fold_quantize=False)

    without_quantizer = litert_torch.convert(model, sample_input)
    with_quantizer = litert_torch.convert(
        model,
        sample_input,
        quant_config=quant_config.QuantConfig(pt2e_quantizer=quantizer),
    )

    without_quantizer_size = len(without_quantizer.model_content())
    with_quantizer_size = len(with_quantizer.model_content())

    self.assertNotEqual(
        with_quantizer_size,
        without_quantizer_size,
        "Quantized model size is expected to differ from unquantized's.",
    )

  def test_prepare_qat_pt2e_conv_bn(self):
    """Verifies prepare_qat_pt2e handles and fuses conv-bn[-relu] patterns."""
    cases = [
        (
            "conv2d_no_bias_bn_relu_per_channel",
            torch.nn.Sequential(
                torch.nn.Conv2d(3, 4, 3, padding=1, bias=False),
                torch.nn.BatchNorm2d(4),
                torch.nn.ReLU(),
            ),
            (torch.randn(1, 3, 8, 8),),
            True,
            True,
        ),
        (
            "conv2d_bn_relu_inplace",
            torch.nn.Sequential(
                torch.nn.Conv2d(3, 4, 3, padding=1),
                torch.nn.BatchNorm2d(4),
                torch.nn.ReLU(inplace=True),
            ),
            (torch.randn(1, 3, 8, 8),),
            True,
            False,
        ),
        (
            "conv2d_bn",
            torch.nn.Sequential(
                torch.nn.Conv2d(3, 4, 3, padding=1),
                torch.nn.BatchNorm2d(4),
            ),
            (torch.randn(1, 3, 8, 8),),
            False,
            False,
        ),
        (
            "conv1d_bn_relu",
            torch.nn.Sequential(
                torch.nn.Conv1d(3, 4, 3, padding=1),
                torch.nn.BatchNorm1d(4),
                torch.nn.ReLU(),
            ),
            (torch.randn(1, 3, 8),),
            True,
            True,
        ),
    ]
    for name, model, sample_input, has_relu, is_per_channel in cases:
      with self.subTest(name=name):
        quantizer = pt2e_quantizer.PT2EQuantizer().set_global(
            pt2e_quantizer.get_symmetric_quantization_config(
                is_per_channel=is_per_channel, is_qat=True
            )
        )
        exported = torch.export.export(model.train(), sample_input).module()
        prepared = quantize_pt2e.prepare_qat_pt2e(exported, quantizer)
        fq_nodes = [
            node
            for node in prepared.graph.nodes
            if "activation_post_process" in node.name
        ]
        # Expect exactly 3 fake-quant observers (input, BN-folded weight, output)
        # with no observer inserted between conv/batch_norm and relu.
        self.assertLen(fq_nodes, 3)
        output_node = next(
            node for node in prepared.graph.nodes if node.op == "output"
        )
        final_val = output_node.args[0][0]
        self.assertIn("activation_post_process", final_val.name)
        pre_output = final_val.args[0]
        if has_relu:
          self.assertIn("relu", str(pre_output.target))
        else:
          # BatchNorm output is either getitem(batch_norm, 0) or batch_norm.
          self.assertTrue(
              "batch_norm" in str(pre_output.target)
              or (
                  pre_output.args
                  and "batch_norm" in str(pre_output.args[0].target)
              )
          )
        out = prepared(*sample_input)
        self.assertEqual(tuple(out.shape), (1, 4, *sample_input[0].shape[2:]))

  def test_prepare_qat_pt2e_non_conv_model(self):
    """Verifies prepare_qat_pt2e works for models without Conv/BatchNorm."""
    model = torch.nn.Linear(4, 4)
    sample_input = (torch.randn(1, 4),)
    quantizer = pt2e_quantizer.PT2EQuantizer().set_global(
        pt2e_quantizer.get_symmetric_quantization_config(is_qat=True)
    )
    exported = torch.export.export(model.train(), sample_input).module()
    prepared = quantize_pt2e.prepare_qat_pt2e(exported, quantizer)
    self.assertTrue(
        any(
            "activation_post_process" in node.name
            for node in prepared.graph.nodes
        )
    )
    out = prepared(*sample_input)
    self.assertEqual(tuple(out.shape), (1, 4))


if __name__ == "__main__":
  googletest.main()
