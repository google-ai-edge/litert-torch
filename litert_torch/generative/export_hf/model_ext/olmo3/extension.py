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
"""Built-in `ModelExtension` for OLMo 3 (`olmo3`).

Patch-only extension on the generic core prefill / decode exportables (see
`olmo3/patch.py`): RMSNorm composites (including full-width QK norms), fused
`qkv_proj` with `odml.rope` on default-RoPE sliding layers and exact Hugging
Face cos/sin rotation on YaRN full layers, ring-buffer sliding-window KV cache,
and fused SwiGLU MLPs.
"""

from typing import Any

from litert_torch.generative.export_hf.model_ext import extension as extension_lib
from litert_torch.generative.export_hf.model_ext.olmo3 import patch as olmo3_patch

# Extra local KV cache slots beyond `sliding_window` for prefill chunks.
RING_BUFFER_PREFILL_MARGIN = 128


@extension_lib.register_model_extension(override=False)
class Olmo3Extension(extension_lib.ModelExtension):
  """Built-in extension for OLMo 3 dense LLMs."""

  model_types = olmo3_patch.MODEL_TYPES
  is_causal_text_model = True

  def get_export_defaults(self, config_dict, task=None, target="cpu_gpu"):
    """See base class."""
    is_npu = str(target or "").startswith("npu")
    export_kwargs: dict[str, Any] = {
        "quantization_recipe": (
            "dynamic_wi8_afp32" if is_npu else "dynamic_wi4b32_afp32"
        ),
        "externalize_embedder": True,
        "single_token_embedder": not is_npu,
        "use_jinja_template": True,
    }
    sliding_window = extension_lib.text_config_dict(config_dict).get(
        "sliding_window"
    )
    if sliding_window and not is_npu:
      export_kwargs.update({
          "sliding_window_ring_buffer_size": (
              int(sliding_window) + RING_BUFFER_PREFILL_MARGIN
          ),
          "use_fused_sdpa_cache_update": True,
      })
    return extension_lib.ExportDefaults(
        task=task or extension_lib.ExportTask.TEXT_GENERATION,
        export_kwargs=export_kwargs,
    )

  def update_export_config(self, export_config, model_config):
    """Validates embedder setting and clears GPU-only ring-buffer defaults.

    Args:
      export_config: Current export config.
      model_config: Loaded model config.

    Returns:
      The updated `export_config`.

    Raises:
      ValueError: If `externalize_embedder` is False.
    """
    del model_config
    if not export_config.externalize_embedder:
      raise ValueError(
          "OLMo 3 only supports externalize_embedder=True; export with"
          " externalize_embedder=True."
      )
    if not export_config.apply_gpu_composites and not export_config.split_cache:
      export_config.sliding_window_ring_buffer_size = None
      export_config.use_fused_sdpa_cache_update = False
    return export_config
