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
"""Catalog module that imports and registers all built-in `ModelExtension`s.

Centralizing built-in extension imports here keeps `model_ext/__init__.py` and
dispatcher modules (`exportables.py`, `metadata_builder.py`) free of
per-architecture import clutter. Every built-in extension registers itself with
`@register_model_extension(override=False)` so custom extensions registered by
callers take priority, and is re-exported here so callers can subclass or
compose built-in extensions directly (e.g.
`compose_extensions(builtin_extensions.Gemma3Extension, MyCustomPatch)`).
"""

# Imported first: replaces `use_kernel_forward_from_hub` / `use_kernelized_func`
# before transformers modeling modules apply them to RMSNorm classes at import
# time.
from litert_torch.generative.export_hf.core import patches as _
from litert_torch.generative.export_hf.model_ext.bonsai_flux2 import extension as bonsai_flux2_ext
from litert_torch.generative.export_hf.model_ext.falcon_h1 import extension as falcon_h1_ext
from litert_torch.generative.export_hf.model_ext.flux2_klein import extension as flux2_klein_ext
from litert_torch.generative.export_hf.model_ext.gemma3 import extension as gemma3_ext
from litert_torch.generative.export_hf.model_ext.gemma3n import extension as gemma3n_ext
from litert_torch.generative.export_hf.model_ext.gemma4 import extension as gemma4_ext
from litert_torch.generative.export_hf.model_ext.gemma4_unified import extension as gemma4_unified_ext
from litert_torch.generative.export_hf.model_ext.granitemoehybrid import extension as granitemoehybrid_ext
from litert_torch.generative.export_hf.model_ext.inkling2_loop import extension as inkling2_loop_ext
from litert_torch.generative.export_hf.model_ext.kokoro_tts import extension as kokoro_tts_ext
from litert_torch.generative.export_hf.model_ext.lfm2 import extension as lfm2_ext
from litert_torch.generative.export_hf.model_ext.lfm2_vl import extension as lfm2_vl_ext
from litert_torch.generative.export_hf.model_ext.lfm3 import extension as lfm3_ext
from litert_torch.generative.export_hf.model_ext.minicpm5_moe import extension as minicpm5_moe_ext
from litert_torch.generative.export_hf.model_ext.minicpm_o import extension as minicpm_o_ext
from litert_torch.generative.export_hf.model_ext.moonshine import extension as moonshine_ext
from litert_torch.generative.export_hf.model_ext.nemochonk import extension as nemochonk_ext
from litert_torch.generative.export_hf.model_ext.nemotron_h import extension as nemotron_h_ext
from litert_torch.generative.export_hf.model_ext.olmo3 import extension as olmo3_ext
from litert_torch.generative.export_hf.model_ext.parakeet import extension as parakeet_ext
from litert_torch.generative.export_hf.model_ext.qwen3 import extension as qwen3_ext
from litert_torch.generative.export_hf.model_ext.qwen3_5 import extension as qwen3_5_ext
from litert_torch.generative.export_hf.model_ext.qwen3_tts import extension as qwen3_tts_ext
from litert_torch.generative.export_hf.model_ext.qwen4 import extension as qwen4_ext
from litert_torch.generative.export_hf.model_ext.qwen_omni import extension as qwen_omni_ext
from litert_torch.generative.export_hf.model_ext.whisper import extension as whisper_ext
from litert_torch.generative.export_hf.model_ext.zamba2 import extension as zamba2_ext

BonsaiFlux2Extension = bonsai_flux2_ext.BonsaiFlux2Extension
FalconH1Extension = falcon_h1_ext.FalconH1Extension
Flux2KleinExtension = flux2_klein_ext.Flux2KleinExtension
Gemma3Extension = gemma3_ext.Gemma3Extension
Gemma3nExtension = gemma3n_ext.Gemma3nExtension
Gemma4Extension = gemma4_ext.Gemma4Extension
Gemma4UnifiedExtension = gemma4_unified_ext.Gemma4UnifiedExtension
GraniteMoeHybridExtension = granitemoehybrid_ext.GraniteMoeHybridExtension
Inkling2LoopExtension = inkling2_loop_ext.Inkling2LoopExtension
KokoroTtsExtension = kokoro_tts_ext.KokoroTtsExtension
Lfm2Extension = lfm2_ext.Lfm2Extension
Lfm2VlExtension = lfm2_vl_ext.Lfm2VlExtension
Lfm3Extension = lfm3_ext.Lfm3Extension
MiniCpm5Extension = minicpm_o_ext.MiniCpm5Extension
MiniCpm5MoeExtension = minicpm5_moe_ext.MiniCpm5MoeExtension
MiniCpmOExtension = minicpm_o_ext.MiniCpmOExtension
MoonshineExtension = moonshine_ext.MoonshineExtension
NemoChonkExtension = nemochonk_ext.NemoChonkExtension
NemotronHExtension = nemotron_h_ext.NemotronHExtension
Olmo3Extension = olmo3_ext.Olmo3Extension
ParakeetCtcExtension = parakeet_ext.ParakeetCtcExtension
ParakeetTdtExtension = parakeet_ext.ParakeetTdtExtension
Qwen2Extension = qwen3_ext.Qwen2Extension
Qwen3AsrExtension = qwen3_ext.Qwen3AsrExtension
Qwen3Extension = qwen3_ext.Qwen3Extension
Qwen3TtsExtension = qwen3_tts_ext.Qwen3TtsExtension
Qwen3_5Extension = qwen3_5_ext.Qwen3_5Extension
Qwen4ExpExtension = qwen4_ext.Qwen4ExpExtension
QwenOmniExtension = qwen_omni_ext.QwenOmniExtension
WhisperExtension = whisper_ext.WhisperExtension
Zamba2Extension = zamba2_ext.Zamba2Extension
