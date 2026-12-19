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
"""Shared post-conversion quantization for export_hf models.

Kept separate from `export_lib` so model extensions (which `export_lib` imports
through the `model_ext` registry) can quantize their own artifacts without an
import cycle.
"""

from __future__ import annotations

import dataclasses
import gc
import os
import shutil
from typing import Any

from litert_torch import progress

from litert_quantizer import algorithm_manager
from litert_quantizer import qtyping
from litert_quantizer import quantizer as quantizer_lib
from litert_quantizer import recipe as recipe_lib
from litert_quantizer import recipe_manager

_DISABLED_QUANT_VALUES: frozenset[str] = frozenset(
    {'', 'none', 'null', 'false'}
)


def _dynamic_wi8_emb4_afp32():
  """Local recipe with 4-bit embedding tables and 8-bit fully connected weights."""
  return recipe_lib.dynamic_wi4c_afp32(
      operation_name=recipe_lib.TFLOperationName.EMBEDDING_LOOKUP,
  ) + recipe_lib.dynamic_wi8c_afp32(
      operation_name=recipe_lib.TFLOperationName.FULLY_CONNECTED,
  )


def _dynamic_fc_weight_only_conv_wi8_afp32():
  """Local recipe with 8-bit dynamic FC and 8-bit weight-only Conv2D."""
  rp_manager = recipe_manager.RecipeManager()
  rp_manager.add_dynamic_config(
      regex='.*',
      operation_name=recipe_lib.TFLOperationName.FULLY_CONNECTED,
      num_bits=8,
  )
  rp_manager.add_weight_only_config(
      regex='.*',
      operation_name=recipe_lib.TFLOperationName.CONV_2D,
      num_bits=8,
  )
  return rp_manager.get_quantization_recipe()


def _dynamic_wi4b32_octav_afp32():
  """Local recipe with 4-bit blockwise-32 OCTAV FC weights and float32 activations."""
  return recipe_lib.dynamic_wi4b32_afp32() + recipe_lib.dynamic_wi4b32_afp32(
      algorithm_key=recipe_lib.AlgorithmName.OCTAV,
      operation_name=recipe_lib.TFLOperationName.FULLY_CONNECTED,
  )


def _gemma4_mixed48_b32_octav():
  """Local recipe with 4-bit blockwise-32 OCTAV FC weights and 8-bit OCTAV per-layer FC."""
  return (
      recipe_lib.dynamic_wi4b32_afp32()
      + recipe_lib.dynamic_wi4b32_afp32(
          algorithm_key=recipe_lib.AlgorithmName.OCTAV,
          operation_name=recipe_lib.TFLOperationName.FULLY_CONNECTED,
      )
      + recipe_lib.dynamic_wi8c_afp32(
          algorithm_key=recipe_lib.AlgorithmName.OCTAV,
          regex='per_layer',
          operation_name=recipe_lib.TFLOperationName.FULLY_CONNECTED,
      )
  )


def _qwen3_5_mixed48_b32():
  """Local Qwen3.5 recipe with int4 weights and int8 output projections.

  Weights are int4 blockwise-32, except the projections that write back to the
  residual stream in every decoder layer (MLP `down_proj`, GatedDeltaNet
  `out_proj` and attention `o_proj`), which are int8 channelwise. On
  Qwen3.5-0.8B that recovers part of the accuracy lost with all-int4 weights.
  The tied embedding / LM head stays int4: it is the largest weight, and int8
  there costs the most decode speed. The regex matches the op output names that
  `export_hf` emits for Qwen3.5.
  """
  return recipe_lib.dynamic_wi4b32_afp32() + recipe_lib.dynamic_wi8c_afp32(
      regex=r'Linear_(down|out|o)_proj',
      operation_name=recipe_lib.TFLOperationName.FULLY_CONNECTED,
  )


def _qwen3_5_mixed48_h1024():
  """Local Qwen3.5 recipe with H=1024 Hadamard int4 and int8 output projections.

  Weights are int4 channelwise with a 1-stage 1024x1024 randomized Hadamard
  rotation (`q_init_mode='none'`, `sizing_mode='max_power_of_two'`) on
  `FULLY_CONNECTED` and `EMBEDDING_LOOKUP`, except the residual-writing output
  projections (MLP `down_proj`, GatedDeltaNet `out_proj`, and attention
  `o_proj`), which remain unrotated int8 channelwise.

  Use with `--fuse_qkv=True` and a second `dynamic_wi8_afp32` pass
  (`--quantization_recipe=qwen3_5_mixed48_h1024,dynamic_wi8_afp32`) so the
  inserted 1024x1024 Hadamard matrices are quantized losslessly to int8.
  """
  rp_manager = recipe_manager.RecipeManager()
  hadamard_op_config = qtyping.OpQuantizationConfig(
      weight_tensor_config=qtyping.TensorQuantizationConfig(
          num_bits=4,
          symmetric=True,
          granularity=qtyping.QuantGranularity.CHANNELWISE,
          algorithm_params={
              'max_hadamard_size': 1024,
              'q_init_mode': 'none',
              'randomize': True,
              'sizing_mode': 'max_power_of_two',
          },
      ),
      compute_precision=qtyping.ComputePrecision.INTEGER,
      explicit_dequantize=False,
  )
  for op_name in (
      recipe_lib.TFLOperationName.FULLY_CONNECTED,
      recipe_lib.TFLOperationName.EMBEDDING_LOOKUP,
  ):
    rp_manager.add_quantization_config(
        regex='.*',
        operation_name=op_name,
        op_config=hadamard_op_config,
        algorithm_key=recipe_lib.AlgorithmName.DECOMPOSED_HADAMARD_ROTATION,
    )
  return rp_manager.get_quantization_recipe() + recipe_lib.dynamic_wi8c_afp32(
      regex=r'Linear_(down|out|o)_proj',
      operation_name=recipe_lib.TFLOperationName.FULLY_CONNECTED,
  )


def _dynamic_moe_afp32(
    num_bits: int,
    granularity: qtyping.QuantGranularity = (
        qtyping.QuantGranularity.CHANNELWISE
    ),
):
  """Local recipe with explicit multi-axis (0, 1) MoE CUSTOM_OP quantization."""
  rp_manager = recipe_manager.RecipeManager()
  rp_manager.add_dynamic_config(
      regex='.*',
      operation_name=recipe_lib.TFLOperationName.ALL_SUPPORTED,
      num_bits=num_bits,
      granularity=granularity,
  )
  rp_manager.add_quantization_config(
      regex='.*',
      operation_name=recipe_lib.TFLOperationName.CUSTOM_OP,
      op_config=qtyping.OpQuantizationConfig(
          weight_tensor_config=qtyping.TensorQuantizationConfig(
              num_bits=num_bits,
              symmetric=True,
              granularity=granularity,
              quantized_dimensions=(0, 1),
          ),
          compute_precision=qtyping.ComputePrecision.INTEGER,
          explicit_dequantize=False,
      ),
  )
  return rp_manager.get_quantization_recipe()


def _dynamic_wi8_moe_afp32():
  """Local recipe with 8-bit channelwise dynamic quantization including MoE."""
  return _dynamic_moe_afp32(num_bits=8)


def _dynamic_wi4_moe_afp32():
  """Local recipe with 4-bit channelwise dynamic quantization including MoE."""
  return _dynamic_moe_afp32(num_bits=4)


def _dynamic_wi4b32_moe_afp32():
  """Local recipe with 4-bit blockwise-32 dynamic quantization including MoE."""
  return _dynamic_moe_afp32(
      num_bits=4,
      granularity=qtyping.QuantGranularity.BLOCKWISE_32,
  )


_LOCAL_QUANTIZATION_RECIPES = {
    'dynamic_wi8_emb4_afp32': _dynamic_wi8_emb4_afp32,
    'dynamic_fc_weight_only_conv_wi8_afp32': (
        _dynamic_fc_weight_only_conv_wi8_afp32
    ),
    'dynamic_wi4b32_octav_afp32': _dynamic_wi4b32_octav_afp32,
    'gemma4_mixed48_b32_octav': _gemma4_mixed48_b32_octav,
    'qwen3_5_mixed48_b32': _qwen3_5_mixed48_b32,
    'qwen3_5_mixed48_h1024': _qwen3_5_mixed48_h1024,
    'dynamic_wi8_moe_afp32': _dynamic_wi8_moe_afp32,
    'dynamic_wi4_moe_afp32': _dynamic_wi4_moe_afp32,
    'dynamic_wi4b32_moe_afp32': _dynamic_wi4b32_moe_afp32,
}


def normalize_quant_recipe(recipe: Any) -> str | None:
  """Normalizes a quantization recipe string (supports comma-separated passes).

  Returns `None` when quantization is disabled (`None`, `False`, `''`,
  `'none'`, `'null'`, `'false'`), otherwise returns the stripped comma-joined
  recipe string.

  Args:
    recipe: Raw recipe value from CLI or `ExportableModuleConfig`.

  Returns:
    Normalized recipe string, or `None` if disabled.
  """
  if recipe is None:
    return None
  active = [
      part.strip()
      for part in str(recipe).split(',')
      if part.strip() and part.strip().lower() not in _DISABLED_QUANT_VALUES
  ]
  return ','.join(active) if active else None


def is_quant_disabled(recipe: Any) -> bool:
  """Returns True when `recipe` disables quantization."""
  return normalize_quant_recipe(recipe) is None


def maybe_quantize_model(
    model_path: str,
    quantization_recipe: str | None = None,
    *,
    direct_embedding_lookup: bool = False,
) -> str:
  """Quantizes a .tflite model if a recipe is provided.

  Args:
    model_path: Path of the float .tflite model.
    quantization_recipe: A `litert_quantizer` recipe name, a local recipe name
      or a path to a `.json` recipe. `None`, `''`, `'none'`, `'null'` and
      `'false'` disable quantization.
    direct_embedding_lookup: If True, overrides wildcard weight-only rules so
      `EMBEDDING_LOOKUP` reads symmetric quantized tables directly instead of
      inserting a `DEQUANTIZE` op.

  Returns:
    The path of the quantized model, or `model_path` if quantization is
    disabled.

  Raises:
    ValueError: If the recipe is unknown or cannot be loaded.
  """
  if is_quant_disabled(quantization_recipe):
    return model_path
  assert quantization_recipe is not None
  return quantize_model(
      model_path,
      str(quantization_recipe).strip(),
      direct_embedding_lookup=direct_embedding_lookup,
  )


def quantize_and_cleanup(
    model_path: str,
    quantization_recipe: Any,
    *,
    keep_temporary_files: bool = False,
    output_path: str | None = None,
    run_gc: bool = True,
    direct_embedding_lookup: bool = False,
) -> str:
  """Applies optional comma-separated quantization passes and cleans up intermediates.

  Deletes superseded intermediate `.tflite` files (unless
  `keep_temporary_files=True`) and optionally moves the final artifact to
  `output_path` (e.g. `.bin` for externalized generic binary sections in
  `.litertlm` bundles).

  Args:
    model_path: Path to the exported float32 `.tflite` model.
    quantization_recipe: Quantization recipe string (may be comma-separated) or
      disabled sentinel (`None`, `False`, `'none'`, `'null'`, `'false'`, `''`).
    keep_temporary_files: If False, deletes each input `.tflite` once its
      quantized version is written, so only the final model stays on disk.
    output_path: Optional final destination path. When provided and different
      from the resulting path, moves the final artifact to `output_path`.
    run_gc: Whether to invoke `gc.collect()` after each quantization pass.
    direct_embedding_lookup: If True, overrides wildcard weight-only rules so
      `EMBEDDING_LOOKUP` reads symmetric quantized tables directly instead of
      inserting a `DEQUANTIZE` op.

  Returns:
    Path to the final `.tflite` (or moved `output_path`) artifact.
  """
  normalized = normalize_quant_recipe(quantization_recipe)
  current_path = model_path
  if normalized is not None:
    for pass_recipe in normalized.split(','):
      prev_path = current_path
      if direct_embedding_lookup:
        current_path = maybe_quantize_model(
            prev_path, pass_recipe, direct_embedding_lookup=True
        )
      else:
        current_path = maybe_quantize_model(prev_path, pass_recipe)
      if (
          not keep_temporary_files
          and current_path != prev_path
          and os.path.exists(prev_path)
      ):
        os.remove(prev_path)
      if run_gc:
        gc.collect()
  elif run_gc:
    gc.collect()

  if output_path is not None:
    src_abs = os.path.abspath(current_path)
    dst_abs = os.path.abspath(output_path)
    if src_abs != dst_abs:
      if parent_dir := os.path.dirname(output_path):
        os.makedirs(parent_dir, exist_ok=True)
      shutil.move(current_path, output_path)
      current_path = output_path
  return current_path


def _enable_direct_embedding_lookup(
    recipe: qtyping.ModelQuantizationRecipe,
) -> qtyping.ModelQuantizationRecipe:
  """Overrides wildcard weight-only rules so EMBEDDING_LOOKUP skips DEQUANTIZE.

  Weight-only recipes (such as `weight_only_wi8_afp32` and
  `weight_only_wi4_afp32`) apply `explicit_dequantize=True` via a wildcard
  `operation='*'` rule, causing `litert_quantizer` to emit
  `DEQUANTIZE(quantized_table) -> EMBEDDING_LOOKUP`. That materializes the
  entire float32 vocabulary table at runtime before indexing a single token.
  LiteRT's `EMBEDDING_LOOKUP` natively reads symmetric quantized tables
  (INT8/INT4/INT2) and dequantizes only the looked-up rows with bit-exact
  results.

  For each wildcard rule with `explicit_dequantize=True` whose weight config is
  valid for direct `EMBEDDING_LOOKUP` (`compute_precision=INTEGER`,
  `explicit_dequantize=False`) under `litert_quantizer`'s policy, this appends
  an `EMBEDDING_LOOKUP` override for the same `regex` unless that `regex`
  already carries an explicit `EMBEDDING_LOOKUP` rule. Preserving rule order
  ensures any later explicit `EMBEDDING_LOOKUP` or `NO_QUANTIZE` rule still
  takes precedence.

  Args:
    recipe: Resolved `ModelQuantizationRecipe` (list of rule dicts).

  Returns:
    The recipe, with direct `EMBEDDING_LOOKUP` overrides inserted where valid.
  """
  explicit_emb_regexes = {
      rule.get('regex')
      for rule in recipe
      if rule.get('operation') == recipe_lib.TFLOperationName.EMBEDDING_LOOKUP
  }
  updated: qtyping.ModelQuantizationRecipe = []
  for rule in recipe:
    updated.append(rule)
    if rule.get('operation') != recipe_lib.TFLOperationName.ALL_SUPPORTED:
      continue
    regex = rule.get('regex')
    if regex in explicit_emb_regexes:
      continue
    algorithm_key = rule.get('algorithm_key')
    raw_op_config = rule.get('op_config')
    if (
        not algorithm_key
        or algorithm_key == recipe_lib.AlgorithmName.NO_QUANTIZE
        or not raw_op_config
    ):
      continue
    op_config = qtyping.OpQuantizationConfig.from_dict(raw_op_config)
    if (
        not op_config.explicit_dequantize
        or op_config.compute_precision != qtyping.ComputePrecision.FLOAT
        or op_config.activation_tensor_config is not None
        or op_config.weight_tensor_config is None
    ):
      continue
    direct_op_config = dataclasses.replace(
        op_config,
        compute_precision=qtyping.ComputePrecision.INTEGER,
        explicit_dequantize=False,
    )
    try:
      algorithm_manager.check_op_quantization_config(
          algorithm_key,
          recipe_lib.TFLOperationName.EMBEDDING_LOOKUP,
          direct_op_config,
      )
    except ValueError:
      continue
    override_mgr = recipe_manager.RecipeManager()
    override_mgr.add_quantization_config(
        regex=regex,
        operation_name=recipe_lib.TFLOperationName.EMBEDDING_LOOKUP,
        op_config=direct_op_config,
        algorithm_key=algorithm_key,
    )
    updated.extend(override_mgr.get_quantization_recipe())
  return updated


@progress.task('Quantize model')
def quantize_model(
    model_path: str,
    quantization_recipe: str,
    *,
    direct_embedding_lookup: bool = False,
) -> str:
  """Quantizes a .tflite model with the given recipe.

  Args:
    model_path: Path of the float .tflite model.
    quantization_recipe: A `litert_quantizer` recipe name, a local recipe name
      or a path to a `.json` recipe.
    direct_embedding_lookup: If True, overrides wildcard weight-only rules so
      `EMBEDDING_LOOKUP` reads symmetric quantized tables directly instead of
      inserting a `DEQUANTIZE` op.

  Returns:
    The path of the quantized model, `<model>_quantized.tflite`.

  Raises:
    ValueError: If the recipe is unknown or cannot be loaded.
  """
  quantized_model_path = (
      model_path.removesuffix('.tflite').removesuffix('_quantized')
      + '_quantized.tflite'
  )
  qt = quantizer_lib.Quantizer(model_path)
  try:
    if quantization_recipe.endswith('.json'):
      recipe = quantization_recipe
    elif quantization_recipe in _LOCAL_QUANTIZATION_RECIPES:
      recipe = _LOCAL_QUANTIZATION_RECIPES[quantization_recipe]()
    else:
      recipe = recipe_lib.__dict__[quantization_recipe]()
    qt.load_quantization_recipe(recipe)
  except Exception as e:
    raise ValueError(
        f'Invalid quantization recipe: {quantization_recipe}. Please check'
        ' the recipe name.'
    ) from e
  if direct_embedding_lookup:
    current_recipe = qt.get_quantization_recipe()
    updated_recipe = _enable_direct_embedding_lookup(current_recipe)
    if len(updated_recipe) != len(current_recipe):
      qt.load_quantization_recipe(updated_recipe)
  qt.quantize().export_model(quantized_model_path, overwrite=True)
  return quantized_model_path
