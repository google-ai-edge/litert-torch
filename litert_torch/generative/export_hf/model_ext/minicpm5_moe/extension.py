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
"""Built-in `ModelExtension` for MiniCPM5 MoE (`minicpm5_moe`).

Patch-only extension on the generic core prefill / decode exportables:

* Runtime patches (`minicpm5_moe/patch.py`): RMSNorm composites, fused
  `[Q, K, V, Gate]` attention with `odml.rope` and sigmoid output gate, fused
  SwiGLU MLPs, `tfl.topk_v2` router, and the `moe` custom op for routed
  experts.
* Converter V2 `resolve_checkpoint_tensor`: de-interleaves per-head `q_proj`
  rows into `qkvg_proj` and stacks per-expert 2D weights into 3D expert
  tensors.
* Canonical `minicpm5` LiteRT-LM metadata and chat template.
"""

import re
from typing import Any

from litert_torch.generative.export_hf.model_ext import extension as extension_lib
from litert_torch.generative.export_hf.model_ext.minicpm5_moe import patch as minicpm5_moe_patch
import torch

_QKVG_RE = re.compile(r"^(.*\.self_attn\.)qkvg_proj\.weight$")
_Q_GATE_RE = re.compile(r"^(.*\.self_attn\.)q_gate_proj\.weight$")
_EXPERTS_RE = re.compile(r"^(.*\.mlp\.experts\.)(gate_up_proj|down_proj)$")


def _text_config(model_config: Any) -> Any:
  return getattr(model_config, "text_config", None) or model_config


def _resolve_qkvg(prefix: str, try_load: Any, cfg: Any) -> torch.Tensor | None:
  q_gate = try_load(f"{prefix}q_proj.weight")
  if q_gate is None:
    q_gate = try_load(f"{prefix}q_gate_proj.weight")
  k = try_load(f"{prefix}k_proj.weight")
  v = try_load(f"{prefix}v_proj.weight")
  if q_gate is None or k is None or v is None:
    return None
  head_dim = getattr(cfg, "head_dim", None) or (
      cfg.hidden_size // cfg.num_attention_heads
  )
  return minicpm5_moe_patch.build_qkvg(
      q_gate, k, v, cfg.num_attention_heads, head_dim
  )


def _resolve_experts(
    prefix: str, kind: str, try_load: Any, cfg: Any
) -> torch.Tensor | None:
  """Stacks per-expert 2D checkpoint weights into the 3D experts parameters."""
  fused = try_load(f"{prefix}{kind}")
  if fused is not None:
    return fused
  rows = []
  for i in range(int(cfg.n_routed_experts)):
    if kind == "gate_up_proj":
      gate = try_load(f"{prefix}{i}.gate_proj.weight")
      up = try_load(f"{prefix}{i}.up_proj.weight")
      if gate is None or up is None:
        return None
      rows.append(torch.cat([gate, up], dim=0))
    else:
      down = try_load(f"{prefix}{i}.down_proj.weight")
      if down is None:
        return None
      rows.append(down)
  return torch.stack(rows, dim=0)


@extension_lib.register_model_extension(override=False)
class MiniCpm5MoeExtension(extension_lib.ModelExtension):
  """Built-in extension for MiniCPM5 MoE LLMs."""

  model_types = minicpm5_moe_patch.MODEL_TYPES
  is_causal_text_model = True

  def get_export_defaults(self, config_dict, task=None, target="cpu_gpu"):
    """See base class."""
    del config_dict
    is_npu = str(target or "").startswith("npu")
    return extension_lib.ExportDefaults(
        task=task or extension_lib.ExportTask.TEXT_GENERATION,
        export_kwargs={
            "quantization_recipe": (
                "dynamic_wi8_afp32" if is_npu else "dynamic_wi4b32_moe_afp32"
            ),
            "externalize_embedder": True,
            "single_token_embedder": not is_npu,
            "use_jinja_template": True,
            "litert_lm_llm_metadata_override": "minicpm5",
        },
    )

  def update_export_config(self, export_config, model_config):
    """Requires an externalized embedder so the decoder traces cleanly.

    Args:
      export_config: Current export config.
      model_config: Loaded model config.

    Returns:
      `export_config`, unchanged.

    Raises:
      ValueError: If `externalize_embedder` is False.
    """
    del model_config
    if not export_config.externalize_embedder:
      raise ValueError(
          "MiniCPM5 MoE only supports externalize_embedder=True; export with"
          " externalize_embedder=True."
      )
    return export_config

  def resolve_checkpoint_tensor(
      self,
      param_name: str,
      try_load: Any,
      model_config: Any = None,
      export_config: Any = None,
  ) -> torch.Tensor | None:
    """Streams the fused attention and stacked expert tensors."""
    del export_config
    if model_config is None:
      return None
    cfg = _text_config(model_config)
    m = _QKVG_RE.match(param_name)
    if m:
      return _resolve_qkvg(m.group(1), try_load, cfg)
    m = _Q_GATE_RE.match(param_name)
    if m:
      return try_load(f"{m.group(1)}q_proj.weight")
    m = _EXPERTS_RE.match(param_name)
    if m:
      return _resolve_experts(m.group(1), m.group(2), try_load, cfg)
    return None
