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
"""`ModelExtension` for NemoChonk checkpoints.

A NemoChonk checkpoint is a directory with `params.json`, `tekken.json` and
`*.safetensors` shards in the upstream key layout. The extension loads the
config from `params.json` (or from a staged `config.json` holding the same
fields), builds the reference model of `modeling_nemochonk.py`, and maps every
model parameter to checkpoint tensors (folding the residual read/write gates
and reordering the GDP3 projections).
"""

from collections.abc import Callable, Iterator, Mapping
import contextlib
import copy
import dataclasses
import glob
import json
import os
import re
import struct
from typing import Any

from litert_torch.generative.export_hf.core import export_utils
from litert_torch.generative.export_hf.core import weights_loader as weights_loader_lib
from litert_torch.generative.export_hf.model_ext import extension as extension_lib
from litert_torch.generative.export_hf.model_ext.nemochonk import config as config_lib
from litert_torch.generative.export_hf.model_ext.nemochonk import modeling_nemochonk
from litert_torch.generative.export_hf.model_ext.nemochonk import patch
import torch

from litert_lm_builder.runtime.proto import executor_metadata_pb2
from litert_lm_builder.runtime.proto import llm_model_type_pb2

PARAMS_FILE = "params.json"
CONFIG_FILE = "config.json"

MOE_IMPLEMENTATION_CUSTOM_OP = patch.MOE_IMPLEMENTATION_CUSTOM_OP
MOE_IMPLEMENTATION_DECOMPOSED = patch.MOE_IMPLEMENTATION_DECOMPOSED
EXPERT_FORMAT_MXFP4 = "mxfp4"
EXPERT_FORMAT_INT4 = "int4"

IN_GRAPH_MXFP4_ERROR = (
    "in-graph MXFP4 needs BlockwiseQuantization.aux in the TFLite schema, which"
    " is not available; use --externalize_experts=True or --expert_format=int4"
)
_IN_GRAPH_MXFP4_NOT_LOWERED_ERROR = (
    "in-graph MXFP4 experts are not lowered by this export yet; use"
    " --externalize_experts=True or --expert_format=int4"
)


def _schema_has_blockwise_aux() -> bool:
  """Whether the TFLite schema can hold MXFP4 codebooks on a constant."""
  # TensorFlow is not a litert-torch pip dependency, and this module is
  # imported with every built-in extension.
  try:
    from tensorflow.lite.python import schema_py_generated  # pylint: disable=g-import-not-at-top,g-direct-tensorflow-import
  except ImportError:
    return False
  return hasattr(schema_py_generated, "QuantAuxT")


CACHE_IMPLEMENTATION = modeling_nemochonk.NemoChonkLiteRTLMCache.__name__

# Export options the model cannot honor. `None` (automatic) is accepted.
_UNSUPPORTED_EXPORT_OPTIONS = (
    "split_cache",
    "use_fused_sdpa_cache_update",
    "enable_dynamic_shape",
    "enable_gpu_dynamic_prefill",
    "enable_gpu_dynamic_cache",
    "externalize_embedder",
    "experimental_use_fp16",
)

# Names relative to `NemoChonkForCausalLM`, whatever wrapper prefix the caller
# uses.
_PARAM_RE = re.compile(
    r"(model\.(?:embed_tokens|blocks|readout_read_w|final_norm_w).*"
    r"|lm_head\.weight)$"
)

TryLoad = Callable[[str], torch.Tensor | None]


# ------------------------------------------------------------------------------
# Checkpoint files.
# ------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class TensorEntry:
  """Location of a tensor in a safetensors shard.

  Attributes:
    path: The shard file.
    dtype: The safetensors dtype name (`BF16`, `U8`, ...).
    shape: The tensor shape.
    begin: Absolute file offset of the first data byte.
    end: Absolute file offset past the last data byte.
  """

  path: str
  dtype: str
  shape: tuple[int, ...]
  begin: int
  end: int


def read_safetensors_index(weights_dir: str) -> dict[str, TensorEntry]:
  """Indexes every tensor of the `*.safetensors` shards in a directory.

  Only the shard headers are read.

  Args:
    weights_dir: Directory holding the shards.

  Returns:
    Maps each tensor name to its location.
  """
  glob_fn, open_fn = glob.glob, open
  index: dict[str, TensorEntry] = {}
  for path in sorted(glob_fn(os.path.join(weights_dir, "*.safetensors"))):
    with open_fn(path, "rb") as f:
      (header_size,) = struct.unpack("<Q", f.read(8))
      header = json.loads(f.read(header_size))
    data_start = 8 + header_size
    for name, meta in header.items():
      if name == "__metadata__":
        continue
      begin, end = meta["data_offsets"]
      index[name] = TensorEntry(
          path=path,
          dtype=str(meta["dtype"]),
          shape=tuple(int(d) for d in meta["shape"]),
          begin=data_start + int(begin),
          end=data_start + int(end),
      )
  return index


def read_params(model_path: str) -> dict[str, Any]:
  """Reads the architecture fields of a checkpoint directory.

  Args:
    model_path: Directory with a staged `config.json` (`model_type` `nemochonk`)
      or the upstream `params.json`.

  Returns:
    The parsed fields.

  Raises:
    FileNotFoundError: If the directory has neither file.
  """
  config_path = os.path.join(model_path, CONFIG_FILE)
  if os.path.isfile(config_path):
    with open(config_path, "r") as f:
      config_dict = json.load(f)
    if config_dict.get("model_type") == config_lib.MODEL_TYPE:
      return config_dict
  params_path = os.path.join(model_path, PARAMS_FILE)
  if os.path.isfile(params_path):
    with open(params_path, "r") as f:
      return json.load(f)
  raise FileNotFoundError(
      f"{model_path} has no NemoChonk {CONFIG_FILE} or {PARAMS_FILE}."
  )


def expert_storage_from_options(options: Mapping[str, Any]) -> str:
  """Maps the MoE export options to the expert storage of the export model.

  Args:
    options: May hold `moe_implementation` (`custom_op` or `decomposed`),
      `expert_format` (`mxfp4` or `int4`) and `externalize_experts`.

  Returns:
    One of `config.EXPERT_STORAGES`.

  Raises:
    ValueError: If an option has an unknown value, or `externalize_experts` is
      not a boolean.
    NotImplementedError: For MXFP4 experts kept as in-graph constants.
  """
  implementation = options.get("moe_implementation")
  if implementation is None:
    implementation = MOE_IMPLEMENTATION_CUSTOM_OP
  expert_format = options.get("expert_format")
  if expert_format is None:
    expert_format = EXPERT_FORMAT_MXFP4
  externalize = export_utils.parse_bool_flag(
      options.get("externalize_experts"),
      default=True,
      flag_name="externalize_experts",
  )
  if implementation not in (
      MOE_IMPLEMENTATION_CUSTOM_OP,
      MOE_IMPLEMENTATION_DECOMPOSED,
  ):
    raise ValueError(f"Unknown moe_implementation: {implementation!r}")
  if expert_format not in (EXPERT_FORMAT_MXFP4, EXPERT_FORMAT_INT4):
    raise ValueError(f"Unknown expert_format: {expert_format!r}")
  if implementation == MOE_IMPLEMENTATION_DECOMPOSED:
    return config_lib.EXPERT_STORAGE_FP32
  if expert_format == EXPERT_FORMAT_INT4:
    return config_lib.EXPERT_STORAGE_INT4
  if not externalize:
    raise NotImplementedError(
        _IN_GRAPH_MXFP4_NOT_LOWERED_ERROR
        if _schema_has_blockwise_aux()
        else IN_GRAPH_MXFP4_ERROR
    )
  return config_lib.EXPERT_STORAGE_LUT_RECORDS


def load_nemochonk_config(
    model_path: str,
    *,
    weights_dir: str | None = None,
    options: Mapping[str, Any] | None = None,
) -> config_lib.NemoChonkConfig:
  """Loads and validates the config of a checkpoint directory.

  Args:
    model_path: Directory with `config.json` or `params.json`.
    weights_dir: Directory with the safetensors shards, if not `model_path`.
    options: Export options: `max_blocks` / `block_indices` truncate the model,
      and the MoE options of `expert_storage_from_options` select the expert
      storage. Without MoE options the storage of the config is kept (`fp32` by
      default).

  Returns:
    The validated config.
  """
  options = dict(options or {})
  params = read_params(model_path)
  overrides: dict[str, Any] = {}

  max_blocks = options.get("max_blocks")
  block_indices = config_lib.parse_block_indices(options.get("block_indices"))
  if max_blocks is not None or block_indices is not None:
    kept = config_lib.select_blocks(
        config_lib.parse_block_schedule(params.get("hybrid_layer_pattern", "")),
        max_blocks=int(max_blocks) if max_blocks is not None else None,
        block_indices=block_indices,
    )
    overrides["block_indices"] = [block.block_index for block in kept]

  if any(
      options.get(key) is not None
      for key in ("moe_implementation", "expert_format", "externalize_experts")
  ):
    overrides["expert_storage"] = expert_storage_from_options(options)

  if params.get("shared_expert_hidden_dim") is None:
    # The shared expert width is not an architecture field; read it from the
    # shape of its up projection.
    index = read_safetensors_index(weights_dir or model_path)
    for block in config_lib.parse_block_schedule(
        params.get("hybrid_layer_pattern", "")
    ):
      entry = index.get(f"layers.{block.ffn_layer}.shared_experts.w1.weight")
      if block.has_moe and entry is not None:
        overrides["shared_expert_hidden_dim"] = entry.shape[0]
        break
  return config_lib.NemoChonkConfig.from_params(params, **overrides)


# ------------------------------------------------------------------------------
# Checkpoint tensor resolution.
# ------------------------------------------------------------------------------


def _reorder_update_major(
    weight: torch.Tensor, num_heads: int, num_householder: int
) -> torch.Tensor:
  """Reorders rows from `[H, R, head_dim]` to `[R, H, head_dim]`.

  The checkpoint stores the per-step GDP3 key, value and gate projections
  head-major; the export model keeps all heads of one Householder step
  contiguous.

  Args:
    weight: `[H * R * head_dim, ...]`.
    num_heads: `H`.
    num_householder: `R`.

  Returns:
    The reordered tensor, same shape.
  """
  groups = num_heads * num_householder
  if weight.shape[0] % groups != 0:
    raise ValueError(
        f"Cannot reorder a GDP3 tensor of shape {tuple(weight.shape)} for"
        f" {num_heads} heads and {num_householder} Householder steps."
    )
  head_dim = weight.shape[0] // groups
  return (
      weight.reshape(num_heads, num_householder, head_dim, -1)
      .transpose(0, 1)
      .reshape(weight.shape)
  )


def _depthwise_taps(weight: torch.Tensor) -> torch.Tensor:
  """`[C, 1, K]` or `[C, K]` depthwise conv weight -> `[C, K]`."""
  if weight.dim() == 2:
    return weight
  if weight.dim() != 3 or weight.shape[1] != 1:
    raise ValueError(
        "Expected a depthwise conv weight [C, 1, K] or [C, K], got"
        f" {tuple(weight.shape)}."
    )
  return weight[:, 0, :]


def resolve_float_tensor(
    name: str, try_load: TryLoad, cfg: config_lib.NemoChonkConfig
) -> torch.Tensor | None:
  """Builds the float value of a model parameter from checkpoint tensors.

  Args:
    name: Parameter name relative to `NemoChonkForCausalLM`.
    try_load: Returns a checkpoint tensor by key, or `None` if absent.
    cfg: The model config.

  Returns:
    The float32 parameter value, or `None` if `name` is not a parameter this
    function knows.

  Raises:
    ValueError: If a checkpoint tensor the parameter needs is missing.
  """

  def raw(key: str) -> torch.Tensor:
    tensor = try_load(key)
    if tensor is None:
      raise ValueError(
          f"Checkpoint tensor '{key}' (needed by '{name}') is missing."
      )
    return tensor

  def f32(key: str) -> torch.Tensor:
    return raw(key).to(torch.float32)

  def read_w(key: str) -> torch.Tensor:
    return torch.sigmoid(f32(key))

  def ret_w(key: str) -> torch.Tensor:
    return 1.0 - cfg.max_forget * torch.sigmoid(-f32(key))

  def write_w(key: str) -> torch.Tensor:
    return 2.0 * torch.sigmoid(f32(key))

  if name == "lm_head.weight":
    return f32("output.weight")
  if name == "model.embed_tokens.weight":
    return f32("tok_embeddings.weight")
  if name == "model.final_norm_w":
    return f32("norm.weight")
  if name == "model.readout_read_w":
    return read_w("wide_residual_readout.read_logit")

  parts = name.split(".")
  if (
      len(parts) < 4
      or parts[:2] != ["model", "blocks"]
      or not parts[2].isdigit()
  ):
    return None
  blocks = cfg.blocks
  if int(parts[2]) >= len(blocks):
    return None
  spec = blocks[int(parts[2])]
  field = ".".join(parts[3:])
  mixer = f"layers.{spec.mixer_layer}"
  attn = f"{mixer}.attention"
  ffn = f"layers.{spec.ffn_layer}"

  if field == "attn_read_w":
    return read_w(f"{mixer}.attention_connection.reader.read_logit")
  if field == "attn_ret_w":
    return ret_w(
        f"{mixer}.attention_connection.writer.discount.retention_logit"
    )
  if field == "attn_write_w":
    return write_w(f"{mixer}.attention_connection.writer.write_logit")
  if field == "attn_norm_w":
    return f32(f"{mixer}.attention_norm.weight")

  if spec.is_gdp:
    heads, steps = cfg.gdp_heads, cfg.gdp_householder

    def update_major(tensor: torch.Tensor) -> torch.Tensor:
      return _reorder_update_major(tensor, heads, steps)

    if field == "mixer.qkv_proj.weight":
      return torch.cat([
          f32(f"{attn}.wq.weight"),
          update_major(f32(f"{attn}.wk.weight")),
          update_major(f32(f"{attn}.wv.weight")),
      ])
    if field == "mixer.conv_weight":
      return torch.cat([
          _depthwise_taps(f32(f"{attn}.q_conv1d.weight")),
          update_major(_depthwise_taps(f32(f"{attn}.k_conv1d.weight"))),
          update_major(_depthwise_taps(f32(f"{attn}.v_conv1d.weight"))),
      ])
    if field == "mixer.beta_proj.weight":
      return update_major(f32(f"{attn}.w_beta.weight"))
    if field == "mixer.a_neg_exp":
      return -torch.exp(f32(f"{attn}.decay.A_log"))
    gdp_keys = {
        "mixer.alpha_proj.weight": "w_decay.weight",
        "mixer.z_proj.weight": "wo_gate.weight",
        "mixer.dt_bias": "decay.dt_bias",
        "mixer.o_norm_w": "o_norm.weight",
        "mixer.o_proj.weight": "wo.weight",
    }
    if field in gdp_keys:
      return f32(f"{attn}.{gdp_keys[field]}")
  else:
    if field == "mixer.qkv_proj.weight":
      return torch.cat([
          f32(f"{attn}.wq.weight"),
          f32(f"{attn}.wk.weight"),
          f32(f"{attn}.wv.weight"),
      ])
    dsa_keys = {
        "mixer.o_proj.weight": "wo.weight",
        "mixer.indexer.q_input_norm_w": "indexer.q_input_norm.weight",
        "mixer.indexer.q_input_norm_b": "indexer.q_input_norm.bias",
        "mixer.indexer.wq_b.weight": "indexer.wq_b.weight",
        "mixer.indexer.wk.weight": "indexer.wk.weight",
        "mixer.indexer.k_norm_w": "indexer.k_norm.weight",
        "mixer.indexer.k_norm_b": "indexer.k_norm.bias",
        "mixer.indexer.weights_proj_w": "indexer.weights_proj.weight",
    }
    if field in dsa_keys:
      return f32(f"{attn}.{dsa_keys[field]}")

  if spec.ffn_layer is None:
    return None
  if field == "ffn_read_w":
    return read_w(f"{ffn}.ffn_connection.reader.read_logit")
  if field == "ffn_ret_w":
    return ret_w(f"{ffn}.ffn_connection.writer.discount.retention_logit")
  if field == "ffn_write_w":
    return write_w(f"{ffn}.ffn_connection.writer.write_logit")
  if field == "ffn_norm_w":
    return f32(f"{ffn}.ffn_norm.weight")

  if spec.has_dense_ffn:
    dense_keys = {"ffn.up.weight": "w1.weight", "ffn.down.weight": "w2.weight"}
    if field in dense_keys:
      return f32(f"{ffn}.ffn.ffn.{dense_keys[field]}")
  if spec.has_moe:
    if field == "moe.shortcut_read_w":
      return read_w(f"{ffn}.shortcut_moe_reader.read_logit")
    moe_keys = {
        "moe.shortcut_norm_w": "shortcut_moe_pre_norm.weight",
        "moe.router.weight": "gate.weight",
        "moe.router_bias": "router_biases",
        "moe.latent_down.weight": "routed_expert_down_proj.weight",
        "moe.routed_norm_w": "routed_expert_norm.weight",
        "moe.latent_up.weight": "routed_expert_up_proj.weight",
        "moe.shared_up.weight": "shared_experts.w1.weight",
        "moe.shared_down.weight": "shared_experts.w2.weight",
    }
    if field in moe_keys:
      return f32(f"{ffn}.{moe_keys[field]}")
    expert_keys = {"moe.experts.up": "w1", "moe.experts.down": "w2"}
    if field in expert_keys:
      return torch.stack([
          load_expert_matrix(
              try_load, f"{ffn}.experts.{expert}.{expert_keys[field]}"
          )
          for expert in range(cfg.moe_num_experts)
      ])
  return None


load_expert_matrix = patch.load_expert_matrix


def resolve_parameter(
    name: str, try_load: TryLoad, cfg: config_lib.NemoChonkConfig
) -> torch.Tensor | None:
  """`resolve_float_tensor` for a name with any export wrapper prefix.

  A name that holds no model parameter path is relative to an export wrapper
  around a submodule (the embedder wraps the embedding table as `model`, so
  its weight is `model.weight`). The loader of such a wrapper maps the name to
  the parameter itself, so the name is read as it is.

  Args:
    name: Parameter name, with or without the prefix of an export wrapper.
    try_load: Returns a checkpoint tensor by key, or `None` if absent.
    cfg: The model config.

  Returns:
    The float32 parameter value. It is `None` if `name` holds a model parameter
    path that `resolve_float_tensor` does not know, or if it holds none and
    `try_load` has no tensor of that name.
  """
  match = _PARAM_RE.search(name)
  if match is None:
    value = try_load(name)
    return None if value is None else value.to(torch.float32)
  return resolve_float_tensor(match.group(1), try_load, cfg)


# ------------------------------------------------------------------------------
# Extension.
# ------------------------------------------------------------------------------


@extension_lib.register_model_extension(override=False)
class NemoChonkExtension(extension_lib.ModelExtension):
  """Exports NemoChonk checkpoints (text-only)."""

  model_types = (config_lib.MODEL_TYPE,)
  is_causal_text_model = True
  extra_kwargs_keys = (
      "max_blocks",
      "block_indices",
      "moe_implementation",
      "expert_format",
      "externalize_experts",
      "octav_iters",
      "dense_quant",
      "embeddings_input",
  )

  @classmethod
  def match_checkpoint(
      cls,
      model_path: str,
      task: Any = None,
      config_dict: dict[str, Any] | None = None,
  ) -> bool:
    """Matches a local directory whose `params.json` describes a NemoChonk."""
    del config_dict
    task_name = getattr(task, "value", task)
    if task_name not in (None, "text_generation"):
      return False
    if not isinstance(model_path, str) or not os.path.isdir(model_path):
      return False
    params_path = os.path.join(model_path, PARAMS_FILE)
    if not os.path.isfile(params_path):
      return False
    try:
      with open(params_path, "r") as f:
        params = json.load(f)
    except (OSError, ValueError):
      return False
    if not isinstance(params, dict):
      return False
    residual = params.get("residual")
    return (
        isinstance(params.get("hybrid_layer_pattern"), str)
        and isinstance(params.get("gdp"), dict)
        and isinstance(residual, dict)
        and isinstance(residual.get("wide_residual"), dict)
    )

  def load_config(
      self,
      model_path: str,
      export_config: Any,
      trust_remote_code: bool = False,
  ) -> config_lib.NemoChonkConfig | None:
    del trust_remote_code
    if not isinstance(model_path, str) or not os.path.isdir(model_path):
      return None
    options = dict(getattr(export_config, "extra_kwargs", None) or {})
    # An export always resolves the expert storage from the MoE options, so
    # that the model holds what the selected lowering needs.
    if options.get("moe_implementation") is None:
      options["moe_implementation"] = MOE_IMPLEMENTATION_CUSTOM_OP
    return load_nemochonk_config(
        model_path,
        weights_dir=getattr(export_config, "weights_dir", None),
        options=options,
    )

  def get_hf_model_cls(
      self, task: Any, model_config: Any, export_config: Any
  ) -> Any:
    del task, model_config, export_config
    return modeling_nemochonk.NemoChonkForCausalLM

  def get_export_defaults(
      self,
      config_dict: Mapping[str, Any],
      task: str | None = None,
      target: str = "cpu_gpu",
  ) -> extension_lib.ExportDefaults:
    del config_dict, task, target
    return extension_lib.ExportDefaults(
        task="text_generation",
        export_kwargs={
            # The GDP3 recurrence is unrolled over the prefill tokens, so the
            # graph grows linearly with the prefill length.
            "prefill_lengths": (128,),
            # Multi-output composites need a live consumer in prefill.
            "prefill_logits": True,
            "use_v2": True,
            "delete_in_memory_params": True,
            "quantization_recipe": None,
            "use_sdpa_composite": False,
            "use_bool_mask": False,
            "enable_gpu_dynamic_cache": False,
        },
    )

  def update_export_config(self, export_config: Any, model_config: Any) -> Any:
    del model_config
    extra_kwargs = getattr(export_config, "extra_kwargs", None) or {}
    # Opt-in: the prefill/decode graph takes `embeddings` instead of token
    # ids, and the embedding table is exported as a single-token embedder.
    embeddings_input = bool(extra_kwargs.get("embeddings_input"))
    unsupported = [
        name
        for name in _UNSUPPORTED_EXPORT_OPTIONS
        if getattr(export_config, name, None)
        and not (embeddings_input and name == "externalize_embedder")
    ]
    if export_config.get_torch_dtype() != torch.float32:
      unsupported.append("model_dtype")
    if unsupported:
      raise ValueError(
          "NemoChonk export does not support: " + ", ".join(unsupported)
      )
    export_config.cache_implementation = CACHE_IMPLEMENTATION
    export_config.prefill_logits = True
    if embeddings_input:
      export_config.externalize_embedder = True
      export_config.single_token_embedder = True
    return export_config

  @contextlib.contextmanager
  def patch_model(self, model: Any, export_config: Any) -> Iterator[None]:
    with patch.patch_nemochonk_model(
        model, export_config, float_resolver=resolve_parameter
    ):
      yield

  def build_llm_metadata(
      self,
      source_model_artifacts: Any,
      export_config: Any,
      exported_model_artifacts: Any,
      llm_metadata: Any,
  ) -> Any:
    """Sets the start, stop and pad tokens from the tokenizer.

    Only runs when no metadata file override is given.

    Args:
      source_model_artifacts: The source model artifacts. The tokens are read
        from their `tokenizer`.
      export_config: Unused.
      exported_model_artifacts: Unused.
      llm_metadata: The LlmMetadata proto, which is changed in place.

    Returns:
      `llm_metadata`. A token is set only if the tokenizer has it as a
      non-empty string.
    """
    del export_config, exported_model_artifacts
    tokenizer = getattr(source_model_artifacts, "tokenizer", None)
    bos = getattr(tokenizer, "bos_token", None)
    eos = getattr(tokenizer, "eos_token", None)
    pad = getattr(tokenizer, "pad_token", None)
    if isinstance(bos, str) and bos:
      llm_metadata.ClearField("start_token")
      llm_metadata.start_token.token_str = bos
    if isinstance(eos, str) and eos:
      llm_metadata.ClearField("stop_tokens")
      llm_metadata.stop_tokens.add().token_str = eos
    if isinstance(pad, str) and pad:
      llm_metadata.ClearField("pad_token")
      llm_metadata.pad_token.token_str = pad
    return llm_metadata

  def get_llm_model_type_proto(
      self, model_config: Any, export_config: Any
  ) -> Any:
    del model_config, export_config
    return llm_model_type_pb2.LlmModelType(
        generic_model=llm_model_type_pb2.GenericModel()
    )

  def get_executor_metadata_builder(
      self, model_config: Any
  ) -> Callable[..., Any]:
    del model_config
    return build_nemochonk_executor_metadata

  def resolve_checkpoint_tensor(
      self,
      param_name: str,
      try_load: TryLoad,
      model_config: Any = None,
      export_config: Any = None,
  ) -> torch.Tensor | None:
    del export_config
    match = _PARAM_RE.search(param_name)
    if match is None or not isinstance(
        model_config, config_lib.NemoChonkConfig
    ):
      return None
    return resolve_float_tensor(match.group(1), try_load, model_config)


def state_tensor_names(cfg: config_lib.NemoChonkConfig) -> list[str]:
  """Returns the state tensor names of the signatures, in cache order.

  A GDP3 block has a conv state `kv_cache_c_{j}` and a recurrence state
  `kv_cache_r_{j}`. A DSA block has attention keys `kv_cache_k_{j}`, values
  `kv_cache_v_{j}` and indexer keys `kv_cache_ik_{j}`.

  Args:
    cfg: The model config.
  """
  names = []
  for block in cfg.blocks:
    kinds = ("c", "r") if block.is_gdp else ("k", "v", "ik")
    names.extend(f"kv_cache_{kind}_{block.index}" for kind in kinds)
  return names


def build_nemochonk_executor_metadata(
    source_model_artifacts: Any,
    export_config: Any,
    exported_model_artifacts: Any,
    executor_metadata: Any = None,
) -> Any:
  """Describes the state tensors of every exported block to the runtime."""
  del exported_model_artifacts
  if executor_metadata is None:
    executor_metadata = executor_metadata_pb2.ExecutorMetadata()
  cfg = source_model_artifacts.model_config
  llm = executor_metadata.llm_executor_metadata
  cache_length = int(export_config.cache_length)
  state_buffer = executor_metadata_pb2.StateBuffer

  def add(name: str, buffer_type: Any, sequence_axis: int | None = None):
    buffer = llm.state_buffers.add()
    buffer.prefill_input_name = name
    buffer.prefill_output_name = name
    buffer.decode_input_name = name
    buffer.decode_output_name = name
    buffer.policy = state_buffer.POLICY_DEFAULT
    buffer.type = buffer_type
    if sequence_axis is not None:
      buffer.sequence_axis = sequence_axis
      buffer.maximum_sequence_length = cache_length

  for block in cfg.blocks:
    j = block.index
    if block.is_gdp:
      add(f"kv_cache_c_{j}", state_buffer.TYPE_LINEAR_ATTENTION)
      add(f"kv_cache_r_{j}", state_buffer.TYPE_LINEAR_ATTENTION)
    else:
      add(f"kv_cache_k_{j}", state_buffer.TYPE_GLOBAL_KEY_CACHE, 2)
      add(f"kv_cache_v_{j}", state_buffer.TYPE_GLOBAL_VALUE_CACHE, 2)
      add(f"kv_cache_ik_{j}", state_buffer.TYPE_GLOBAL_KEY_CACHE, 1)
  llm.attention_mask_settings.attention_mask_type = (
      executor_metadata_pb2.ATTENTION_MASK_TYPE_CAUSAL
  )
  # The conv and recurrence states cannot be rolled back by truncating history.
  llm.max_history_size = 0
  return executor_metadata


def load_eager_model(
    checkpoint_dir: str,
    config: config_lib.NemoChonkConfig,
    *,
    weights_dir: str | None = None,
) -> modeling_nemochonk.NemoChonkForCausalLM:
  """Builds the eager float32 model of `config` and loads its parameters.

  Args:
    checkpoint_dir: Directory with the checkpoint.
    config: The config to build; its expert storage is kept.
    weights_dir: Directory with the safetensors shards, if not `checkpoint_dir`.

  Returns:
    The model in eval mode with every parameter loaded.
  """
  model = modeling_nemochonk.NemoChonkForCausalLM(config).eval()
  with weights_loader_lib.HFCheckpointWeightsLoader(
      checkpoint_dir,
      tensor_resolver=NemoChonkExtension().resolve_checkpoint_tensor,
      config=config,
      weights_dir=weights_dir,
  ) as loader:
    with torch.no_grad():
      for name, param in model.named_parameters():
        value = loader(name)
        if tuple(value.shape) != tuple(param.shape):
          raise ValueError(
              f"Checkpoint value of '{name}' has shape {tuple(value.shape)},"
              f" expected {tuple(param.shape)}."
          )
        param.copy_(value.to(param.dtype))
  return model


def load_reference_model(
    checkpoint_dir: str,
    config: config_lib.NemoChonkConfig | None = None,
    *,
    weights_dir: str | None = None,
) -> modeling_nemochonk.NemoChonkForCausalLM:
  """Loads the eager float32 reference model of a checkpoint.

  Routed experts are decoded to float (`expert_storage == 'fp32'`), so this is
  meant for tiny or truncated checkpoints.

  Args:
    checkpoint_dir: Directory with `config.json` or `params.json`.
    config: The config to build, or `None` to load it from `checkpoint_dir`. Its
      expert storage is replaced by `fp32`.
    weights_dir: Directory with the safetensors shards, if not `checkpoint_dir`.

  Returns:
    The model in eval mode with every parameter loaded.
  """
  if config is None:
    config = load_nemochonk_config(checkpoint_dir, weights_dir=weights_dir)
  config = copy.deepcopy(config)
  config.expert_storage = config_lib.EXPERT_STORAGE_FP32
  config.validate()
  return load_eager_model(checkpoint_dir, config, weights_dir=weights_dir)
