# Copyright 2025 The LiteRT Torch Authors.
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
"""Exportable modules."""

from collections.abc import Sequence
import dataclasses
import difflib
import enum
import pprint
from typing import Any
import warnings

from litert_torch.generative.export_hf.core import utils
from litert_torch.generative.export_hf.experimental.npu_export.configs import vendor_configs
import torch


class ExportTask(str, enum.Enum):
  TEXT_GENERATION = "text_generation"
  IMAGE_TEXT_TO_TEXT = "image_text_to_text"
  MULTIMODAL_LM = "multimodal_lm"
  AUTOMATIC_SPEECH_RECOGNITION = "automatic_speech_recognition"
  TEXT_TO_SPEECH = "text_to_speech"
  TEXT_TO_IMAGE = "text_to_image"
  ANY_TO_ANY = "any_to_any"


# Keys that are legitimately passed through to model-specific code via
# `extra_kwargs`. Anything else is rejected so that a mistyped flag fails loudly
# instead of being silently ignored.
_KNOWN_EXTRA_KWARGS = frozenset({
    "audio_include_mask_inputs",
    "audio_mel_frames",
    "audio_num_layers",
    "litert_samples_conversion_dir",
    "llm_intermediate_size",
    "llm_num_layers",
    "max_seq_len",
    "targets",
    "vision_num_layers",
    "vision_num_patches",
})

# Legacy flag names accepted for one release, mapped in `__post_init__`.
_DEPRECATED_EXTRA_KWARGS = frozenset({
    "use_sdpa_composite",
    "use_sdpa_composite_for_prefill",
})

# Additional `extra_kwargs` flag names declared by registered `ModelExtension`s.
_REGISTERED_EXTRA_KWARGS: set[str] = set()


def register_extra_kwargs_keys(keys: Sequence[str]) -> None:
  """Registers extra CLI / `extra_kwargs` keys declared by a `ModelExtension`.

  Called when a `ModelExtension` with `extra_kwargs_keys` is registered (see
  `model_ext/gemma4/extension.py` for an example) so `ExportableModuleConfig`
  accepts those flags without raising an unknown-argument `ValueError`.

  Args:
    keys: Sequence of flag names to allow in `ExportableModuleConfig`.
  """
  for key in keys:
    if key:
      _REGISTERED_EXTRA_KWARGS.add(key)


def get_registered_extra_kwargs() -> frozenset[str]:
  """Returns the `extra_kwargs` flag names registered by `ModelExtension`s."""
  return frozenset(_REGISTERED_EXTRA_KWARGS)


def reset_registered_extra_kwargs(keys: Sequence[str] = ()) -> None:
  """Replaces dynamically registered `extra_kwargs` keys with `keys`.

  Used when unregistering a `ModelExtension` or resetting state between tests.

  Args:
    keys: Replacement sequence of allowed `extra_kwargs` flag names.
  """
  _REGISTERED_EXTRA_KWARGS.clear()
  _REGISTERED_EXTRA_KWARGS.update(k for k in keys if k)


# GPU composite and fusion flags that default to `True` when
# `apply_gpu_composites=True` and `False` otherwise, unless explicitly set.
# `use_rope_composite` is resolved separately: `odml.rope` keeps rotary angle
# computation in fp32 on GPU (avoiding fp16 position rounding past token 2048)
# while remaining compatible with CPU via its embedded decomposition, so it
# defaults to `True` whenever RoPE is not externalized (`split_cache=False`).
_GPU_OPTIMIZATION_FLAGS = (
    "fuse_gate_up",
    "fuse_qkv",
    "use_swiglu_composite",
    "use_qkv_norm_rope_composite",
    "use_short_conv_composite",
    "use_sdpa_composite",
    "use_sdpa_composite_for_vision",
    "use_bool_mask",
    "enable_gpu_dynamic_cache",
)


_DTYPE_ALIASES: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
}


def _parse_dtype(dtype: str) -> torch.dtype:
  """Parses a dtype string (e.g. "bfloat16") into a torch.dtype."""
  parsed = _DTYPE_ALIASES.get(str(dtype).lower().strip())
  if parsed is None:
    raise ValueError(
        f"Unsupported dtype: {dtype!r}. Supported: {sorted(_DTYPE_ALIASES)}."
    )
  return parsed


@dataclasses.dataclass
class ExportableModuleConfig:
  """Config for exportable modules."""

  model: str
  # Directory holding the `*.safetensors` shards when they live apart from the
  # config / tokenizer files in `model` (e.g. remote storage streamed by
  # `HFCheckpointWeightsLoader`). Defaults to `model`.
  weights_dir: str | None = None
  output_dir: str | None = None
  task: ExportTask | str = ExportTask.TEXT_GENERATION
  keep_temporary_files: bool = False
  trust_remote_code: bool = False
  prefill_lengths: list[int] = dataclasses.field(default_factory=lambda: [128])
  cache_length: int = 4096
  cache_lengths: list[int] | None = None
  sliding_window_ring_buffer_size: int | None = None
  # For quantization
  quantization_recipe: str | None = "dynamic_wi8_afp32"
  # For dynamic shape
  enable_dynamic_shape: bool = False
  # If True, prefill lengths are adjusted to magic numbers for GPU execution.
  enable_gpu_dynamic_prefill: bool = False
  # If True, cache length is adjusted to a magic number for GPU execution.
  enable_gpu_dynamic_cache: bool | None = None
  # Export configs
  externalize_embedder: bool = False
  single_token_embedder: bool = False
  k_ts_idx: int | None = None
  v_ts_idx: int | None = None
  split_cache: bool = False
  # Experimental, requires split_cache and a static cache length. If set, the
  # layers whose KV cache length equals the signature's (bucket's)
  # cache_length (global layers, and sliding layers without a ring buffer)
  # attend over it in blocks of this many slots, each block
  # softmax-normalized with its own row max and combined exactly at the end
  # (see split_cache/attention.py). Must be a positive int that divides every
  # cache length (bucket) larger than it; buckets that are not larger use
  # plain attention, as do ring-buffer caches of any other length (also a
  # ring buffer larger than a small bucket). In FP16, see the value bound in
  # split_cache/attention.py's _blocked_attention.
  attention_kv_block_size: int | None = None
  # Experimental, requires split_cache. Pass the KV cache of all layers with
  # the same cache layout as one K tensor and one V tensor (layer index as the
  # leading dimension, e.g. kv_cache_k_0: [num_layers, num_kv_heads,
  # cache_length, head_dim]) and emit the new entries as one kv_slice_k_<g> /
  # kv_slice_v_<g> output per group, instead of one tensor per layer. Layers
  # are grouped by (layer type, cache shape): e.g. one group for Qwen3, and one
  # for the sliding and one for the global layers of Gemma 4. The auxiliary
  # cache update model uses the same layout. Do not depend on this option: it
  # is subject to change or removal without notice.
  split_cache_combined_layers: bool = False
  cache_implementation: str | None = None
  auto_model_override: str | None = None
  use_jinja_template: bool = True
  bundle_litert_lm: bool = True
  # Moves eligible TFLite weight tensors into a separate `tflite_weights`
  # section when packaging the `.litertlm` file.
  externalize_weights: bool = False
  # With `externalize_weights`, also moves the quantized expert weights and
  # block scales of CUSTOM "moe" ops into the `tflite_weights` section. Only
  # the CPU (XNNPACK) backend can run such bundles for now; the GPU backend
  # rejects externalized "moe" inputs.
  externalize_moe_weights: bool = False
  # Dtype the model is loaded and traced in (weights and graph): "float32"
  # (default when None) or "bfloat16". Not the deployment activation dtype.
  model_dtype: str | None = None
  # Experimental configs
  experimental_use_mixed_precision: bool = False
  # Keeps weights and graph in float32, makes the KV cache and `inputs_embeds`
  # float16, and tells the runtime to compute activations in float16.
  experimental_use_fp16: bool = False
  export_vision_encoder: bool = True
  export_audio_encoder: bool | None = None
  fuse_gate_up: bool | None = None
  fuse_qkv: bool | None = None
  use_rope_composite: bool | None = None
  use_swiglu_composite: bool | None = None
  use_qkv_norm_rope_composite: bool | None = None
  use_short_conv_composite: bool | None = None
  # Whether pre-quantized rotated linear layers emit `odml.rotated_linear`
  # composites instead of unfused rotation + FC ops. Defaults to False until
  # the weight externalizer and ML Drift GPU parser land.
  use_rotated_linear_composite: bool = False
  # Whether to emit the fused `odml.sdpa_transposed` composite in both prefill
  # and decode signatures.
  use_sdpa_composite: bool | None = None
  # Whether the vision encoder emits the `odml.scaled_dot_product_attention`
  # composite for its (non-autoregressive, bidirectional) attention, so GPU
  # runtimes can use a fused (flash) attention kernel instead of materializing
  # the [B, N, T, T] attention logits. Vision exportables opt in per model (see
  # `core/attention.py:BIDIRECTIONAL_SDPA_ATTENTION`).
  use_sdpa_composite_for_vision: bool | None = None
  # Master switch for GPU composite emission. Implied by use_sdpa_composite.
  apply_gpu_composites: bool = False
  # Use a boolean attention mask instead of materializing fp32 mask constants.
  use_bool_mask: bool | None = None
  # Emit `odml.fused_sdpa_cache_update` for sliding-window (ring buffer)
  # layers: attention over the old cache plus the new tokens and the ring
  # buffer write in one op, so the backend orders the write after every read.
  # Requires `apply_gpu_composites` and `sliding_window_ring_buffer_size`.
  use_fused_sdpa_cache_update: bool = False
  # Whether the prefill signature returns logits for the final position.
  # The LiteRT-LM runtime samples from the decode signature and never reads
  # the prefill logits, so emitting them adds a vocabulary-sized `lm_head`
  # matmul to every prefill call -- cheap on GPU, very visible on CPU/YNNPACK.
  #
  # Multi-output composites whose `pos=0` activation output is not part of
  # `past_key_values` (`odml.qkv_norm_rope` and `odml.short_conv`) require a
  # live consumer in the final layer so FX/MLIR DCE does not delete `pos=0`
  # while keeping `pos>=1`, which crashes `BuildStableHLOCompositePass`.
  # Note that `apply_gpu_composites` and `use_sdpa_composite` are also used by
  # YNNPACK and only emit single-output or full-cache-output composites, so
  # `prefill_logits` stays `False` for them by default.
  prefill_logits: bool | None = None
  input_sec: float = 1.0
  t2i_output_image_size: int = 512
  # If >= 0, the model runs in stateful mode after this many tokens.
  stateful_after: int = -1
  # TODO(weiyiw): Update when b/481323182 is fixed.
  # For now, for vision encoder, if there's conv op, set weight_only_wi8_afp32
  # if you intend to run on CPU, and set dynamic_wi8_afp32 if you intend to run
  # on GPU.
  vision_encoder_quantization_recipe: str | None = "dynamic_wi8_afp32"
  audio_encoder_quantization_recipe: str | None = "dynamic_wi8_afp32"
  litert_lm_model_type_override: str | None = None
  litert_lm_llm_metadata_override: str | None = None
  tokenizer_path_override: str | None = None
  llm_metadata_max_num_tokens_override: int | None = None
  sampler_top_p: float | None = None
  sampler_temperature: float | None = None
  sampler_top_k: int | None = None
  jinja_chat_template_override: str | None = None
  use_random_weights: bool = False

  experimental_lightweight_conversion: bool = False
  experimental_transpile_chat_template_for_minijinja: bool = False

  assistant_model: str | None = None
  mtp_verifier_step: int = 5

  # If set, the model will be exported with the specified MoE implementation.
  # However it requires transformers>=5.7.0.
  moe_exports_implementation: str | None = None

  # AOT Compilation.
  aot_backend: str | None = None
  aot_soc_model: str | None = None
  aot_compilation_config_dict: dict[str, Any] | None = None

  # New Compiler & Pipeline settings
  use_litert_lm_compiler: bool = False
  compile_configs: str | None = None

  # NPU Executor configs
  enable_neon_for_npu_greedy_sampling: bool | None = None
  use_hw_masking_for_npu: bool | None = None
  use_hw_cache_update_for_npu: bool | None = None
  use_hw_ple_for_npu: bool | None = None

  # Calibration & Static Quantization settings
  calibration_dataset_dir: str | None = None
  calibration_dataset_format: str = "jsonl"
  calibration_eval_task_names: str | list[str] = "ALL"
  max_calibration_decode_steps: int = 32
  calibration_range_scale: float = 1.0
  use_float_input_output_normalizer: bool = False
  skip_mlir_passes: bool = True
  use_profiler_based_calibration: bool = True
  enable_min_max_calibration_update: bool = True
  ema_smoothing_factor: float = 0.1
  static_quantization_recipe: str | None = None

  # LiteRT V2 export settings
  use_v2: bool = False
  delete_in_memory_params: bool = False

  # Pluggable model extension settings (see `model_ext/extension.py` and
  # built-in examples under `model_ext/<arch>/extension.py`).
  # Optional `ModelExtension` subclass/instance (or sequence of extensions)
  # layered over any registered extension for the target `model_type`.
  model_extension: Any = None
  # Optional dotted Python module path(s) or `.py` file path(s) imported before
  # model loading so `@register_model_extension` / `@register_patch` decorators
  # execute.
  extension_modules: list[str] | tuple[str, ...] | str | None = None

  extra_kwargs: dict[str, Any] = dataclasses.field(default_factory=dict)

  # Internal configs
  work_dir: str | None = None
  batch_size: int = 1
  cache_length_dim: torch.export.Dim | None = None
  prefill_length_dim: torch.export.Dim | None = None
  externalize_rope: bool = False
  # Per-layer static KV cache quantization, `{layer_index: (k_scale,
  # v_scale)}`, resolved and validated by a `ModelExtension` from its own flags
  # (e.g. `--kv_scales_json` for Gemma 4). The listed layers get symmetric
  # per-tensor INT8 KV caches written by `odml.cache_update`; every other layer
  # keeps the float cache dtype.
  kv_cache_scales: dict[int, tuple[float, float]] | None = None
  # Per-layer per-channel KV cache equalization scales, `{layer_index: (m_k,
  # m_v)}`, resolved and validated by a `ModelExtension` when `--kv_scales_json`
  # includes `channel_scales`. Q/K norm gains are folded by `* m_k` / `/ m_k`,
  # V is scaled by `1 / m_v` before `odml.cache_update`, and `odml.sdpa_transposed`
  # output is scaled by `m_v`.
  kv_cache_channel_scales: (
      dict[int, tuple[tuple[float, ...], tuple[float, ...]]] | None
  ) = None
  _explicit_export_audio_encoder: bool | None = dataclasses.field(
      default=None, repr=False
  )

  # For FunctionGemma, use the template (True) or runtime (False) to format
  # function calls. None uses the bundled template probe.
  function_gemma_use_template_for_fc_format: bool | None = None

  def _normalize_sdpa_composite(self):
    """Normalizes `use_sdpa_composite` and resolves GPU optimization flags.

    Historically `use_sdpa_composite_for_prefill` was an undeclared
    `extra_kwargs` flag needed to enable `odml.sdpa_transposed` in the prefill
    signature. `use_sdpa_composite=True` now enables the composite in both
    prefill and decode; the legacy prefill flag is accepted with a
    `DeprecationWarning`.
    """
    legacy_prefill = self.extra_kwargs.pop(
        "use_sdpa_composite_for_prefill", None
    )
    legacy_decode = self.extra_kwargs.pop("use_sdpa_composite", None)
    if legacy_decode is not None and not self.use_sdpa_composite:
      self.use_sdpa_composite = legacy_decode

    if legacy_prefill is not None:
      warnings.warn(
          "use_sdpa_composite_for_prefill is deprecated; use"
          " use_sdpa_composite=True.",
          DeprecationWarning,
          stacklevel=3,
      )
      if legacy_prefill:
        self.use_sdpa_composite = True

    # Fill every unset flag with the master-switch default first and apply the
    # dependent defaults afterwards, so the result does not depend on the order
    # of `_GPU_OPTIMIZATION_FLAGS`.
    unset_flags = [
        name for name in _GPU_OPTIMIZATION_FLAGS if getattr(self, name) is None
    ]
    for name in unset_flags:
      setattr(self, name, bool(self.apply_gpu_composites))
    # A composite that consumes a fused projection follows that fusion when it
    # is left unset, so `fuse_qkv=False` / `fuse_gate_up=False` also turn off
    # `odml.qkv_norm_rope` / `odml.swiglu` instead of being re-fused for them.
    if "use_qkv_norm_rope_composite" in unset_flags and not self.fuse_qkv:
      self.use_qkv_norm_rope_composite = False
    if "use_swiglu_composite" in unset_flags and not self.fuse_gate_up:
      self.use_swiglu_composite = False
    # The GPU magic-number cache length cannot be combined with dynamic shapes.
    if "enable_gpu_dynamic_cache" in unset_flags and self.enable_dynamic_shape:
      self.enable_gpu_dynamic_cache = False

    if not isinstance(self.use_sdpa_composite, bool):
      raise TypeError(
          "use_sdpa_composite must be bool, got"
          f" {type(self.use_sdpa_composite).__name__}."
      )

    # The fused SDPA kernels are only reachable on the GPU composite path, so
    # enabling them implies the master switch. Centralizing the implication here
    # keeps the prefill/decode traces and their sample inputs consistent.
    if self.use_sdpa_composite:
      self.apply_gpu_composites = True

    # Transitional: several call sites still read these through `extra_kwargs`.
    # Mirror the typed fields so they observe the resolved values.
    # TODO: Migrate those readers to the typed fields and drop this.
    self.extra_kwargs["apply_gpu_composites"] = self.apply_gpu_composites
    self.extra_kwargs["use_bool_mask"] = self.use_bool_mask

  def _collect_model_extension_extra_kwargs(self) -> set[str]:
    """Collects `extra_kwargs_keys` declared on `self.model_extension`."""
    collected: set[str] = set()

    def _visit(ext: Any) -> None:
      if ext is None:
        return
      if isinstance(ext, (list, tuple)):
        for item in ext:
          _visit(item)
        return
      nested = getattr(ext, "extensions", None)
      if isinstance(nested, (list, tuple)):
        for item in nested:
          _visit(item)
      extra_keys = getattr(ext, "extra_kwargs_keys", ())
      if isinstance(extra_keys, (list, tuple, set, frozenset)):
        collected.update(k for k in extra_keys if k)

    _visit(self.model_extension)
    return collected

  def _known_extra_kwargs(self) -> set[str]:
    return (
        set(_KNOWN_EXTRA_KWARGS)
        | set(_DEPRECATED_EXTRA_KWARGS)
        | _REGISTERED_EXTRA_KWARGS
        | self._collect_model_extension_extra_kwargs()
        | {f.name for f in dataclasses.fields(self)}
    )

  def _validate_extra_kwargs(self):
    """Rejects unrecognized `extra_kwargs` keys.

    `export()` funnels every unrecognized keyword argument into `extra_kwargs`,
    so without this check a mistyped flag is silently ignored and the model is
    exported without the requested optimization.
    """
    known = self._known_extra_kwargs()
    unknown = sorted(set(self.extra_kwargs) - known)
    if not unknown:
      return
    details = []
    for key in unknown:
      close = difflib.get_close_matches(key, sorted(known), n=3, cutoff=0.7)
      hint = f" (did you mean: {', '.join(close)}?)" if close else ""
      details.append(f"  {key}{hint}")
    raise ValueError(
        "Unrecognized export flag(s):\n"
        + "\n".join(details)
        + "\nPass them via extra_kwargs={...} if this is intentional."
    )

  def __post_init__(self):
    """Refines configuration based on task-specific rules."""
    if isinstance(self.extension_modules, str):
      self.extension_modules = [
          x.strip() for x in self.extension_modules.split(",") if x.strip()
      ]
    elif isinstance(self.extension_modules, tuple):
      self.extension_modules = list(self.extension_modules)

    self._validate_extra_kwargs()
    self._normalize_sdpa_composite()
    if self.prefill_logits is None:
      self.prefill_logits = bool(
          self.use_qkv_norm_rope_composite or self.use_short_conv_composite
      )
    if self.aot_backend:
      backend_clean = self.aot_backend.lower()
      if backend_clean in vendor_configs.VENDOR_CONFIGS:
        defaults = vendor_configs.VENDOR_CONFIGS[backend_clean]
        if self.k_ts_idx is None:
          self.k_ts_idx = defaults.get("k_ts_idx")
        if self.v_ts_idx is None:
          self.v_ts_idx = defaults.get("v_ts_idx")
        self.split_cache = True
        self.externalize_embedder = True

    if self.k_ts_idx is None:
      self.k_ts_idx = 2
    if self.v_ts_idx is None:
      self.v_ts_idx = 3

    if isinstance(self.prefill_lengths, int):
      self.prefill_lengths = [self.prefill_lengths]
    elif isinstance(self.prefill_lengths, str):
      self.prefill_lengths = [
          int(x) for x in self.prefill_lengths.split(",") if x
      ]

    if isinstance(self.cache_lengths, int):
      self.cache_lengths = [self.cache_lengths]
    elif isinstance(self.cache_lengths, str):
      self.cache_lengths = [int(x) for x in self.cache_lengths.split(",") if x]

    if not self.cache_lengths:
      self.cache_lengths = [self.cache_length]

    if self.enable_dynamic_shape and len(self.cache_lengths) > 1:
      raise ValueError(
          "Dynamic shape is not supported with multiple cache lengths."
      )
    # pylint: disable=g-bool-id-comparison
    match self.task:
      case ExportTask.IMAGE_TEXT_TO_TEXT:
        if self.export_vision_encoder:
          self.externalize_embedder = True
          self.single_token_embedder = True
        self.export_audio_encoder = False
      case ExportTask.MULTIMODAL_LM:
        if self.export_audio_encoder is None:
          self.export_audio_encoder = True
        if self.export_vision_encoder:
          self.externalize_embedder = True
          self.single_token_embedder = True
        if self.export_audio_encoder:
          self.externalize_embedder = True
          self.single_token_embedder = True
      case ExportTask.AUTOMATIC_SPEECH_RECOGNITION:
        self.export_vision_encoder = False
        if self.export_audio_encoder is None:
          self.export_audio_encoder = False
          if self._explicit_export_audio_encoder is None:
            self._explicit_export_audio_encoder = False
        elif self._explicit_export_audio_encoder is None:
          self._explicit_export_audio_encoder = True
        self.split_cache = False
        self.externalize_rope = False
        if not self.export_audio_encoder:
          self.externalize_embedder = False
          self.single_token_embedder = False
      case ExportTask.TEXT_TO_SPEECH:
        self.export_vision_encoder = False
        self.export_audio_encoder = False
        self.split_cache = False
        self.externalize_embedder = True
        self.single_token_embedder = True
        self.externalize_rope = False
        self.bundle_litert_lm = False
      case ExportTask.TEXT_TO_IMAGE:
        self.export_vision_encoder = False
        self.export_audio_encoder = False
        self.split_cache = False
        self.externalize_embedder = False
        self.single_token_embedder = False
        self.externalize_rope = False
      case ExportTask.ANY_TO_ANY:
        if self.export_audio_encoder is None:
          self.export_audio_encoder = True
        self.split_cache = False
        self.externalize_embedder = True
        self.single_token_embedder = True
        self.externalize_rope = False
      case _:
        self.export_vision_encoder = False
        self.export_audio_encoder = False

    if self.split_cache:
      self.externalize_embedder = True
      self.externalize_rope = True
      self.single_token_embedder = False
      if self.cache_implementation is None:
        self.cache_implementation = "LiteRTLMSplitCache"
      self.moe_exports_implementation = "litert_moe_sequential"

    if self.split_cache_combined_layers and not self.split_cache:
      raise ValueError("split_cache_combined_layers requires split_cache.")

    if self.use_rope_composite is None:
      self.use_rope_composite = bool(
          self.apply_gpu_composites or not self.externalize_rope
      )

    if self.enable_gpu_dynamic_prefill or self.enable_gpu_dynamic_cache:
      if self.enable_dynamic_shape:
        raise ValueError(
            "enable_dynamic_shape and enable_gpu_dynamic_prefill/cache"
            " cannot be both True."
        )
    if self.enable_gpu_dynamic_prefill:
      self.prefill_lengths = [
          utils.get_magic_number_for(l) for l in self.prefill_lengths
      ]
    if self.enable_gpu_dynamic_cache:
      self.cache_length = utils.get_magic_number_for(self.cache_length)

    if self.enable_dynamic_shape:
      self.prefill_length_dim = torch.export.Dim(
          "prefill_length", min=1, max=self.cache_length
      )
      self.cache_length_dim = torch.export.Dim("cache_length")

    if self.cache_implementation is None:
      self.cache_implementation = "LiteRTLMCache"
    # pylint: enable=g-bool-id-comparison

    if self.attention_kv_block_size is not None:
      self._validate_attention_kv_block_size()

    if self.sliding_window_ring_buffer_size is not None:
      # Round up to the nearest 32.
      self.sliding_window_ring_buffer_size = (
          (self.sliding_window_ring_buffer_size + 31) // 32
      ) * 32

    self._validate_dtype_and_v2_options()
    if self.kv_cache_scales or self.kv_cache_channel_scales is not None:
      self._validate_static_kv_cache()

  def _validate_static_kv_cache(self) -> None:
    """Rejects options that cannot emit native static INT8 KV caches.

    `kv_cache_scales` is honoured only when the cache is written by
    `odml.cache_update` and read by `odml.sdpa_transposed` in a Converter V2
    export, with K `[1, H, S, D]` and V `[1, H, D, S]` caches of a static
    length. Any other combination would store unquantized values in an integer
    cache, or dequantize the whole cache in the graph, so it fails here instead
    of exporting a model that only looks quantized.
    """
    required = []
    if not self.use_v2:
      required.append("use_v2=True")
    if not self.apply_gpu_composites:
      required.append("apply_gpu_composites=True")
    if not self.use_sdpa_composite:
      required.append("use_sdpa_composite=True")
    if self.k_ts_idx != 2:
      required.append("k_ts_idx=2")
    if self.v_ts_idx != 3:
      required.append("v_ts_idx=3")
    if self.split_cache:
      required.append("split_cache=False")
    if self.enable_dynamic_shape:
      required.append("enable_dynamic_shape=False")
    if self.cache_implementation != "LiteRTLMCache":
      required.append("cache_implementation='LiteRTLMCache'")
    if self.kv_cache_channel_scales is not None:
      if not self.kv_cache_scales or set(self.kv_cache_channel_scales) != set(
          self.kv_cache_scales
      ):
        raise ValueError(
            "kv_cache_channel_scales requires kv_cache_scales with the exact"
            " same layer set."
        )
    if required:
      raise ValueError(
          "Static INT8 KV cache quantization (KV scales) requires: "
          + ", ".join(required)
          + "."
      )

  def _validate_attention_kv_block_size(self) -> None:
    """Rejects attention_kv_block_size values that wouldn't take effect."""
    block = self.attention_kv_block_size
    if not self.split_cache:
      task = getattr(self.task, "value", self.task)
      raise ValueError(
          "attention_kv_block_size requires split_cache (split_cache is off"
          f" or not supported for task {task})."
      )
    if self.enable_dynamic_shape or self.enable_gpu_dynamic_cache:
      raise ValueError(
          "attention_kv_block_size requires a static cache length (no"
          " enable_dynamic_shape or enable_gpu_dynamic_cache)."
      )
    if not isinstance(block, int) or isinstance(block, bool) or block <= 0:
      raise ValueError(
          f"attention_kv_block_size must be a positive int, got {block!r}."
      )
    cache_lengths = sorted(set(self.cache_lengths or []) | {self.cache_length})
    blocked = [length for length in cache_lengths if length > block]
    if not blocked:
      raise ValueError(
          f"attention_kv_block_size={block} must be smaller than the cache"
          f" length (cache lengths: {cache_lengths})."
      )
    not_dividing = [length for length in blocked if length % block]
    if not_dividing:
      raise ValueError(
          f"attention_kv_block_size={block} must divide every cache length"
          f" larger than it, got {not_dividing}."
      )

  def _validate_dtype_and_v2_options(self) -> None:
    """Rejects unsupported or conflicting dtype / Converter V2 options."""
    model_dtype = self.get_torch_dtype()  # Raises on unsupported values.
    if self.experimental_use_fp16 and model_dtype != torch.float32:
      raise ValueError(
          "`experimental_use_fp16` requires `model_dtype` float32; it keeps"
          " the model in float32 and only makes the KV cache and"
          " `inputs_embeds` float16."
      )
    if self.delete_in_memory_params and not self.use_v2:
      raise ValueError("`delete_in_memory_params` requires `use_v2=True`.")
    if not self.use_v2:
      return
    unsupported = []
    if self.task not in (
        ExportTask.TEXT_GENERATION,
        ExportTask.IMAGE_TEXT_TO_TEXT,
        ExportTask.MULTIMODAL_LM,
        ExportTask.TEXT_TO_SPEECH,
        ExportTask.ANY_TO_ANY,
    ):
      unsupported.append(f"task={self.task}")
    # `split_cache` always sets `litert_moe_sequential`, which only affects
    # models with experts; those are rejected when the model is loaded.
    if self.moe_exports_implementation and not self.split_cache:
      unsupported.append("moe_exports_implementation")
    if self.experimental_use_mixed_precision:
      unsupported.append("experimental_use_mixed_precision")
    if unsupported:
      raise ValueError(
          "`use_v2=True` does not support: " + ", ".join(unsupported)
      )

  def get_torch_dtype(self) -> torch.dtype:
    """Returns the dtype the source model is loaded and traced in."""
    if self.model_dtype is None:
      return torch.float32
    return _parse_dtype(self.model_dtype)

  def get_cache_dtype(self) -> torch.dtype:
    """Returns the KV cache dtype."""
    if self.experimental_use_fp16:
      return torch.float16
    return self.get_torch_dtype()

  def __repr__(self):
    """Returns a pretty-printed string representation of the config."""

    data = {
        field.name: getattr(self, field.name)
        for field in dataclasses.fields(self)
    }
    lines = [f"{' Export Configuration ':=^50}"]
    for key, value in sorted(data.items()):
      val_str = pprint.pformat(value, width=60, compact=True)
      if "\n" in val_str:
        val_str = val_str.replace("\n", "\n" + " " * 25)
      lines.append(f"{key:<22} : {val_str}")
    lines.append("=" * 50)

    return "\n".join(lines)

  def print_summary(self):
    """Directly prints the formatted configuration."""
    print(self.__repr__())
