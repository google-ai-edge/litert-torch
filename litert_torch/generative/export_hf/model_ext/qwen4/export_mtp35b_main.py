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
"""Exports the official Qwen4 MTP head as a stateful LiteRT drafter.

Reads only `mtp.*` and `lm_head.weight` from a Hugging Face Qwen4 checkpoint
and emits a `.tflite` with two signatures sharing weights:

- `mtp_step`: 1 row (recursive draft step).
- `mtp_prime`: `--prime_rows` rows (writes the MTP KV for verified rows and
  produces the first draft).
"""

from collections.abc import Sequence
import json
import os
import time
from typing import Any

from absl import app
from absl import flags
from absl import logging
import litert_torch
from litert_torch.generative.export_hf.core import checkpoint_utils
from litert_torch.generative.export_hf.model_ext.qwen4 import modeling_qwen4_exp_static
from litert_torch.generative.export_hf.model_ext.qwen4 import mtp35b_exportable
from litert_torch.generative.export_hf.model_ext.qwen4 import patch as qwen4_patch
from litert_torch.generative.layers import moe as moe_lib
import safetensors
import torch
from torch import nn

from litert_quantizer import quantizer as litert_quantizer

_CLI_FLAGS: dict[str, flags.FlagHolder[Any]] = {}


def _define_cli_flags() -> dict[str, flags.FlagHolder[Any]]:
  """Registers CLI flags only when invoked as a standalone binary."""
  return {
      "model_dir": flags.DEFINE_string(
          "model_dir", None, "HF Qwen4 checkpoint directory.", required=True
      ),
      "output_tflite": flags.DEFINE_string(
          "output_tflite", None, "Output `.tflite` path.", required=True
      ),
      "quant_recipe": flags.DEFINE_string(
          "quant_recipe", "", "Optional `litert_quantizer` JSON recipe."
      ),
      "ring_size": flags.DEFINE_integer(
          "ring_size", 2048, "MTP KV ring slots (dense attention window)."
      ),
      "prime_rows": flags.DEFINE_integer(
          "prime_rows",
          4,
          "Rows of the `mtp_prime` signature (= verify width W).",
      ),
      "emit_logits": flags.DEFINE_bool(
          "emit_logits", False, "Also emit full `logits` (debug)."
      ),
      "pre_flatten_moe_experts": flags.DEFINE_bool(
          "pre_flatten_moe_experts",
          True,
          "Store experts in the `moe` custom-op layout (no per-signature"
          " copies).",
      ),
  }


def _load_text_config(model_dir: str) -> Any:
  qwen4_patch.ensure_hf_qwen4_exp_compat()
  config_path = checkpoint_utils._validate_contained_path(  # pylint: disable=protected-access
      model_dir, "config.json"
  )
  with open(config_path, "r") as f:
    cfg = json.load(f)
  text_cfg = dict(cfg.get("text_config", cfg))
  text_cfg.setdefault("model_type", "qwen4_exp_text")
  for key in ("pad_token_id", "eos_token_id", "bos_token_id"):
    if key in cfg and key not in text_cfg:
      text_cfg[key] = cfg[key]
  if "mtp" in cfg and "mtp" not in text_cfg:
    text_cfg["mtp"] = cfg["mtp"]
  return modeling_qwen4_exp_static.Qwen4ExpTextConfig.from_dict(text_cfg)


def _load_tensors(
    model_dir: str, prefixes: tuple[str, ...]
) -> dict[str, torch.Tensor]:
  index_path = checkpoint_utils._validate_contained_path(  # pylint: disable=protected-access
      model_dir, "model.safetensors.index.json"
  )
  with open(index_path, "r") as f:
    index_data = json.load(f)
  if not isinstance(index_data, dict) or not isinstance(
      index_data.get("weight_map"), dict
  ):
    raise ValueError(f"Invalid checkpoint index JSON in {index_path!r}.")
  weight_map = index_data["weight_map"]
  by_file: dict[str, list[str]] = {}
  for name, fname in weight_map.items():
    if name.startswith(prefixes):
      by_file.setdefault(fname, []).append(name)
  out: dict[str, torch.Tensor] = {}
  for fname, names in by_file.items():
    shard_path = checkpoint_utils._validate_contained_path(  # pylint: disable=protected-access
        model_dir, fname
    )
    with safetensors.safe_open(shard_path, framework="pt") as f:
      for name in names:
        out[name] = f.get_tensor(name)
  return out


def main(argv: Sequence[str]) -> None:
  del argv
  t0 = time.time()
  model_dir = _CLI_FLAGS["model_dir"].value
  output_tflite = _CLI_FLAGS["output_tflite"].value
  quant_recipe = _CLI_FLAGS["quant_recipe"].value
  ring = _CLI_FLAGS["ring_size"].value
  prime_rows = _CLI_FLAGS["prime_rows"].value
  emit_logits = _CLI_FLAGS["emit_logits"].value
  pre_flatten = _CLI_FLAGS["pre_flatten_moe_experts"].value

  text_cfg = _load_text_config(model_dir)
  tensors = _load_tensors(model_dir, ("mtp.", "lm_head.weight"))
  logging.info(
      "Loaded %d MTP/lm_head tensors in %.1fs", len(tensors), time.time() - t0
  )

  block = mtp35b_exportable.Qwen4MtpBlock(
      text_cfg, pre_flatten_moe_experts=pre_flatten
  ).eval()
  state = {}
  for name, tensor in tensors.items():
    if not name.startswith("mtp."):
      continue
    key = name[len("mtp.") :]
    tensor = tensor.to(torch.float32)
    if pre_flatten and key.endswith(".mlp.experts.gate_up_proj"):
      prefix = key[: -len("gate_up_proj")]
      gate_w, up_w = tensor.chunk(2, dim=1)
      state[prefix + "flattened_gate_weight"] = moe_lib.flatten_expert_weight(
          gate_w
      )
      state[prefix + "flattened_ff1_weight"] = moe_lib.flatten_expert_weight(
          up_w
      )
      continue
    if pre_flatten and key.endswith(".mlp.experts.down_proj"):
      prefix = key[: -len("down_proj")]
      state[prefix + "flattened_linear_weight"] = moe_lib.flatten_expert_weight(
          tensor
      )
      continue
    state[key] = tensor
  missing, unexpected = block.load_state_dict(state, strict=False)
  missing = [m for m in missing if "rotary" not in m]
  if missing or unexpected:
    raise ValueError(
        f"MTP weight mismatch: missing={missing} unexpected={unexpected}"
    )

  lm_w = tensors["lm_head.weight"].to(torch.float32)
  lm_head = nn.Linear(lm_w.shape[1], lm_w.shape[0], bias=False).eval()
  with torch.no_grad():
    lm_head.weight.copy_(lm_w)
  del tensors, state, lm_w

  drafter = mtp35b_exportable.LiteRTExportableQwen4MtpDrafter(
      block, lm_head, emit_logits=emit_logits
  ).eval()
  t1 = time.time()
  edge_model = (
      litert_torch.signature(
          "mtp_step",
          drafter,
          sample_kwargs=mtp35b_exportable.sample_inputs(text_cfg, 1, ring),
      )
      .signature(
          "mtp_prime",
          drafter,
          sample_kwargs=mtp35b_exportable.sample_inputs(
              text_cfg, prime_rows, ring
          ),
      )
      .convert()
  )
  logging.info("Converted float MTP drafter in %.1fs", time.time() - t1)
  os.makedirs(os.path.dirname(os.path.abspath(output_tflite)), exist_ok=True)
  if quant_recipe:
    float_path = output_tflite + ".float.tflite"
    edge_model.export(float_path)
    t2 = time.time()
    qt = litert_quantizer.Quantizer(float_path)
    qt.load_quantization_recipe(quant_recipe)
    qt.quantize().export_model(output_tflite, overwrite=True)
    os.remove(float_path)
    logging.info(
        "Quantized MTP drafter: %s (%.1f MB) in %.1fs",
        output_tflite,
        os.path.getsize(output_tflite) / 1e6,
        time.time() - t2,
    )
  else:
    edge_model.export(output_tflite)
    logging.info(
        "Float MTP drafter: %s (%.1f MB)",
        output_tflite,
        os.path.getsize(output_tflite) / 1e6,
    )


if __name__ == "__main__":
  _CLI_FLAGS.update(_define_cli_flags())
  app.run(main)
