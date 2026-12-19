# Copyright 2026 The LiteRT Torch Authors. All Rights Reserved.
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
"""Tool for compiling TFLite models inside .litertlm file for NPU."""

import contextlib
import importlib.util
import json
import os
import pathlib
import re
import sys
import tempfile
import tomllib
from typing import Any, Sequence

from absl import app
from absl import flags
from absl import logging
from litert_torch.generative.export_hf.experimental.litert_lm_npu_compiler import litert_lm_npu_compiler_configs

gfile = None

from ai_edge_litert.aot.core import aot_types
from ai_edge_litert.aot.core.apply_plugin import ApplyPlugin
from ai_edge_litert.tools import flatbuffer_utils
import litert_lm_builder as litertlm_builder
from litert_lm_builder import litertlm_peek


def _open(path: str | pathlib.Path, mode: str = 'r'):
  if gfile:
    return gfile.Open(str(path), mode)
  return open(path, mode)


FLAGS = flags.FLAGS


def _define_flag(define_fn, name, *args, **kwargs):
  try:
    return define_fn(name, *args, **kwargs)
  except flags.DuplicateFlagError:
    return flags.FLAGS[name]


_define_flag(
    flags.DEFINE_string, 'input_litertlm', None, 'Path to input .litertlm file.'
)
_define_flag(
    flags.DEFINE_string,
    'output_litertlm',
    None,
    'Path to output .litertlm file.',
)
_define_flag(
    flags.DEFINE_enum,
    'backend',
    None,
    ['qualcomm', 'mediatek', 'google_tensor'],
    'Target NPU backend.',
)
_define_flag(
    flags.DEFINE_string,
    'soc_model',
    None,
    'Target SoC model (e.g., SM8850, MT6993).',
)
_define_flag(
    flags.DEFINE_string,
    'compile_configs',
    None,
    'JSON string or path to JSON file containing compilation flags for each'
    ' model type.',
)
_define_flag(
    flags.DEFINE_string,
    'model_name',
    None,
    'Model name to use default configurations (e.g., gemma4_2b).',
)
_define_flag(
    flags.DEFINE_bool,
    'disable_weight_sharing',
    False,
    'Disable weight sharing for Qualcomm backend compiler.',
)
_define_flag(
    flags.DEFINE_bool,
    'disable_aux_compilation',
    False,
    'Disable compiling aux model.',
)
_define_flag(
    flags.DEFINE_bool,
    'disable_text_encoder_compilation',
    False,
    'Disable compiling text encoder model.',
)
_define_flag(
    flags.DEFINE_bool,
    'disable_audio_encoder_compilation',
    False,
    'Disable compiling audio encoder model.',
)
_define_flag(
    flags.DEFINE_bool,
    'enable_audio_encoder_compilation',
    False,
    'Enable compiling audio encoder model.',
)
_define_flag(
    flags.DEFINE_bool,
    'enable_vision_encoder_compilation',
    False,
    'Enable compiling vision encoder model.',
)
_define_flag(
    flags.DEFINE_integer,
    'kv_cache_init_value',
    None,
    'Initial fill value for integer KV caches (e.g., 32768 for 16-bit zero'
    ' point). Overrides value in compile_configs if specified.',
)

_define_flag(
    flags.DEFINE_integer,
    'qualcomm_weight_sharing_channel_tile_size',
    None,
    'Channel tile size used by Qualcomm weight sharing during graph'
    ' finalization (e.g. 32, 64, 128, 256).',
)
_define_flag(
    flags.DEFINE_alias,
    'qualcomm_htp_weight_sharing_channel_tile_size',
    'qualcomm_weight_sharing_channel_tile_size',
)
_define_flag(
    flags.DEFINE_string,
    'qualcomm_graph_transform',
    None,
    'Comma-separated list of graph transformations to enable for Qualcomm'
    ' backend (e.g. "gqa"). Overrides value in'
    ' compile_configs if specified.',
)
_define_flag(
    flags.DEFINE_bool,
    'enable_neon_for_npu_greedy_sampling',
    None,
    'Whether to enable NEON optimizations for greedy sampling on NPU in'
    ' ExecutorMetadata. Overrides value in compile_configs if specified.',
)
_define_flag(
    flags.DEFINE_bool,
    'use_hw_masking_for_npu',
    None,
    'Whether to enable handwritten attention mask updates on NPU in'
    ' ExecutorMetadata. Overrides value in compile_configs if specified.',
)
_define_flag(
    flags.DEFINE_bool,
    'use_hw_cache_update_for_npu',
    None,
    'Whether to enable handwritten KV-cache updates on NPU in'
    ' ExecutorMetadata. Overrides value in compile_configs if specified.',
)
_define_flag(
    flags.DEFINE_bool,
    'use_hw_ple_for_npu',
    None,
    'Whether to enable handwritten per-layer embedding lookup on NPU in'
    ' ExecutorMetadata. Overrides value in compile_configs if specified.',
)

_NPU_EXECUTOR_METADATA_FIELDS = (
    'enable_neon_for_npu_greedy_sampling',
    'use_hw_masking_for_npu',
    'use_hw_cache_update_for_npu',
    'use_hw_ple_for_npu',
)

_WEIGHT_SHARING_MODEL_TYPES = (
    'prefill_decode',
    'text_encoder',
    'audio_encoder_hw',
    'vision_encoder',
)


def _get_soc_manufacturer(backend: str) -> str:
  if backend == 'qualcomm':
    return 'Qualcomm'
  elif backend == 'mediatek':
    return 'MediaTek'
  elif backend == 'google_tensor':
    return 'Google'
  else:
    raise ValueError(f'Unsupported backend: {backend}')


def _get_google_tensor_sdk_libs_path() -> str | None:
  """Returns the directory of the Google Tensor compiler library, if found.

  Looks up the `ai_edge_litert_sdk_google_tensor` package, then the
  `GOOGLE_TENSOR_COMPILER_LIB` environment variable (as the LiteRT Google Tensor
  AOT backend does).
  """
  try:
    import ai_edge_litert_sdk_google_tensor  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]

    return str(ai_edge_litert_sdk_google_tensor.path_to_sdk_libs())
  except ModuleNotFoundError:
    pass
  if env_path := os.environ.get('GOOGLE_TENSOR_COMPILER_LIB'):
    return env_path
  return None


def _get_mediatek_sdk_version(soc_model: str) -> tuple[str, str]:
  """Returns (sdk_version_type, np_version_str) for the given MediaTek SoC."""
  if soc_model.upper() == 'MT6993':
    return ('version9', 'v9')
  return ('version8', 'v8')


def _resolve_subgraphs_to_compile(
    model_path: pathlib.Path, model_type: str
) -> list[int] | None:
  """Resolve which subgraphs to compile based on model type and signatures."""
  if model_type != 'aux':
    return None

  try:
    model = flatbuffer_utils.read_model(str(model_path))
    if not model.signatureDefs:
      logging.warning('No signatures found in aux model.')
      return None

    subgraphs_to_compile = []
    for sig in model.signatureDefs:
      key = sig.signatureKey
      if isinstance(key, bytes):
        key = key.decode('utf-8')
      if re.search(r'(prefill_mask|decode_mask)', key):
        subgraphs_to_compile.append(sig.subgraphIndex)

    if subgraphs_to_compile:
      logging.info(
          'Resolved subgraphs to compile for aux model: %s',
          subgraphs_to_compile,
      )
      return sorted(list(set(subgraphs_to_compile)))

  except Exception as e:  # pylint: disable=broad-except
    logging.exception('Failed to parse aux model for signatures')

  return None


_DEFAULT_INTERMEDIATE_ARTIFACTS_DIR = 'intermediate_compiler_artifacts'


def _update_npu_executor_metadata_pbtext(
    pbtext_content: str,
    npu_overrides: dict[str, bool],
) -> str:
  """Updates or appends `llm_npu_executor_metadata` fields in textproto."""
  if not npu_overrides:
    return pbtext_content
  block_match = re.search(
      r'(?ms)^(\s*llm_npu_executor_metadata\s*\{)(.*?)^(\s*\})',
      pbtext_content,
  )
  if block_match:
    header, body, footer = block_match.groups()
    for field_name, field_val in npu_overrides.items():
      val_str = 'true' if field_val else 'false'
      field_pattern = (
          rf'(?m)^(\s*{re.escape(field_name)}:\s*)(?:true|false)\b'
      )
      if re.search(field_pattern, body):
        body = re.sub(field_pattern, rf'\g<1>{val_str}', body)
      else:
        body = body.rstrip('\n') + f'\n  {field_name}: {val_str}\n'
    new_block = f'{header}{body}{footer}'
    return (
        pbtext_content[: block_match.start()]
        + new_block
        + pbtext_content[block_match.end() :]
    )
  lines = ['llm_npu_executor_metadata {']
  for field_name, field_val in npu_overrides.items():
    val_str = 'true' if field_val else 'false'
    lines.append(f'  {field_name}: {val_str}')
  lines.append('}')
  prefix = pbtext_content.rstrip()
  return (f'{prefix}\n' if prefix else '') + '\n'.join(lines) + '\n'


def compile_litertlm(
    input_litertlm: str | pathlib.Path,
    output_litertlm: str | pathlib.Path,
    backend: str,
    soc_model: str,
    compile_configs: str | dict[str, Any] | None = None,
    model_name: str | None = None,
    disable_weight_sharing: bool = False,
    disable_aux_compilation: bool = False,
    disable_text_encoder_compilation: bool = False,
    disable_audio_encoder_compilation: bool = False,
    enable_audio_encoder_compilation: bool = False,
    enable_vision_encoder_compilation: bool = False,
    kv_cache_init_value: int | None = None,
    qualcomm_weight_sharing_channel_tile_size: int | None = None,
    qualcomm_graph_transform: str | None = None,
    enable_neon_for_npu_greedy_sampling: bool | None = None,
    use_hw_masking_for_npu: bool | None = None,
    use_hw_cache_update_for_npu: bool | None = None,
    use_hw_ple_for_npu: bool | None = None,
    intermediate_dir: str | pathlib.Path | None = None,
    keep_temporary_files: bool = False,
    overwrite: bool = True,
) -> None:
  """Compiles LiteRT-LM models inside a package for the target NPU.

  Args:
    input_litertlm: Path to the input .litertlm file.
    output_litertlm: Path to the output .litertlm file.
    backend: Target backend ('qualcomm', 'mediatek' or 'google_tensor').
    soc_model: SoC model ID (e.g. 'SM8850', 'MT6993').
    compile_configs: Optional JSON string or dictionary representing compilation
      configs.
    model_name: Optional model name to resolve model-specific default configs.
    disable_weight_sharing: If True, disables weight sharing for Qualcomm.
    disable_aux_compilation: If True, disables compiling auxiliary model.
    disable_text_encoder_compilation: If True, disables compiling text encoder.
    enable_audio_encoder_compilation: If True, enables compiling audio encoder.
    enable_vision_encoder_compilation: If True, enables compiling vision
      encoder.
    kv_cache_init_value: Optional initial fill value for integer KV caches
      (e.g., 32768 for 16-bit zero point). Overrides value in compile_configs if
      specified.
    qualcomm_weight_sharing_channel_tile_size: Optional channel tile size for
      weight sharing during graph finalization (e.g. 32, 64, 128, 256).
    qualcomm_graph_transform: Optional comma-separated list of Qualcomm graph
      transformations (e.g. "gqa").
    enable_neon_for_npu_greedy_sampling: Optional override for NEON greedy
      sampling in `ExecutorMetadata.llm_npu_executor_metadata`.
    use_hw_masking_for_npu: Optional override for handwritten attention masking
      in `ExecutorMetadata.llm_npu_executor_metadata`.
    use_hw_cache_update_for_npu: Optional override for handwritten KV-cache
      updates in `ExecutorMetadata.llm_npu_executor_metadata`.
    use_hw_ple_for_npu: Optional override for handwritten per-layer embedding
      lookup in `ExecutorMetadata.llm_npu_executor_metadata`.
    intermediate_dir: If set, intermediate artifacts will be stored here. If not
      set and keep_temporary_files is True, intermediate artifacts will be
      stored in a temporary directory.
    keep_temporary_files: If True, keep intermediate artifacts.
    overwrite: If True, overwrite existing output file. If False, raise an error
      if the output file already exists.

  Raises:
    ValueError: If compile options are invalid.
    RuntimeError: If compilation fails.
  """
  if (
      overwrite
      and output_litertlm
      and isinstance(output_litertlm, pathlib.Path)
  ):
    if output_litertlm.exists():
      output_litertlm.unlink()
  elif overwrite and output_litertlm and os.path.exists(str(output_litertlm)):
    os.remove(str(output_litertlm))
  configs = {}
  if compile_configs:
    if isinstance(compile_configs, dict):
      configs = compile_configs
    elif compile_configs.startswith('{'):
      configs = json.loads(compile_configs)
    else:
      with _open(compile_configs, 'r') as f:
        configs = json.load(f)
  else:
    # Resolve default configs
    if model_name:
      key = (backend, model_name)
      if key in litert_lm_npu_compiler_configs.MODEL_SPECIFIC_DEFAULTS:
        configs = litert_lm_npu_compiler_configs.MODEL_SPECIFIC_DEFAULTS[key]
        logging.info(
            'Using model-specific defaults for %s on %s',
            model_name,
            backend,
        )
      else:
        configs = litert_lm_npu_compiler_configs.GENERIC_DEFAULT_CONFIGS.get(
            backend, {}
        )
        logging.info(
            'No model-specific defaults for %s, using generic defaults for %s',
            model_name,
            backend,
        )
    else:
      configs = litert_lm_npu_compiler_configs.GENERIC_DEFAULT_CONFIGS.get(
          backend, {}
      )
      logging.info('Using generic defaults for %s', backend)

  model_defaults = {}
  if model_name:
    model_defaults = litert_lm_npu_compiler_configs.MODEL_SPECIFIC_DEFAULTS.get(
        (backend, model_name), {}
    )
  default_kv_init = model_defaults.get('kv_cache_init_value')
  effective_kv_cache_init_value = configs.get(
      'kv_cache_init_value', default_kv_init
  )
  if kv_cache_init_value is not None:
    effective_kv_cache_init_value = kv_cache_init_value

  explicit_npu_executor_args = {
      'enable_neon_for_npu_greedy_sampling': (
          enable_neon_for_npu_greedy_sampling
      ),
      'use_hw_masking_for_npu': use_hw_masking_for_npu,
      'use_hw_cache_update_for_npu': use_hw_cache_update_for_npu,
      'use_hw_ple_for_npu': use_hw_ple_for_npu,
  }
  effective_npu_executor_overrides: dict[str, bool] = {}
  for field_name in _NPU_EXECUTOR_METADATA_FIELDS:
    explicit_val = explicit_npu_executor_args[field_name]
    if explicit_val is not None:
      effective_npu_executor_overrides[field_name] = bool(explicit_val)
    elif field_name in configs and configs[field_name] is not None:
      effective_npu_executor_overrides[field_name] = bool(configs[field_name])
    elif (
        field_name in model_defaults and model_defaults[field_name] is not None
    ):
      effective_npu_executor_overrides[field_name] = bool(
          model_defaults[field_name]
      )

  soc_manufacturer = _get_soc_manufacturer(backend)

  if intermediate_dir:
    temp_dir_path = pathlib.Path(intermediate_dir)
    temp_dir_path.mkdir(parents=True, exist_ok=True)
    ctx = contextlib.nullcontext(str(temp_dir_path))
  elif keep_temporary_files:
    temp_dir_path = (
        pathlib.Path(str(output_litertlm)).parent
        / _DEFAULT_INTERMEDIATE_ARTIFACTS_DIR
    )
    temp_dir_path.mkdir(parents=True, exist_ok=True)
    ctx = contextlib.nullcontext(str(temp_dir_path))
  else:
    ctx = tempfile.TemporaryDirectory()

  with ctx as temp_dir:
    temp_dir_path = pathlib.Path(temp_dir)
    logging.info('Unpacking %s to %s', input_litertlm, temp_dir)

    litertlm_peek.peek_litertlm_file(str(input_litertlm), temp_dir, sys.stdout)

    toml_path = temp_dir_path / 'model.toml'
    if not toml_path.exists():
      raise RuntimeError(
          f'Failed to unpack, model.toml not found in {temp_dir}'
      )

    with _open(toml_path, 'r') as f:
      toml_data = tomllib.loads(f.read())

    sections_to_clear_constraint: list[str] = []
    found_model_types: list[str] = []
    num_compiled = 0

    if 'section' in toml_data:
      for section in toml_data['section']:
        if (
            section.get('section_type') in ('LlmMetadata', 'LlmMetadataProto')
            and effective_kv_cache_init_value is not None
        ):
          metadata_path = temp_dir_path / section.get('data_path')
          if metadata_path.exists():
            with _open(metadata_path, 'r') as f:
              pbtext_content = f.read()
            if re.search(
                r'(?m)^\s*kv_cache_init_value:\s*-?\d+', pbtext_content
            ):
              pbtext_content = re.sub(
                  r'(?m)^(\s*kv_cache_init_value:\s*)-?\d+',
                  rf'\g<1>{effective_kv_cache_init_value}',
                  pbtext_content,
              )
            else:
              pbtext_content = (
                  pbtext_content.rstrip()
                  + f'\nkv_cache_init_value: {effective_kv_cache_init_value}\n'
              )
            with _open(metadata_path, 'w') as f:
              f.write(pbtext_content)
            logging.info(
                'Set kv_cache_init_value: %d in %s',
                effective_kv_cache_init_value,
                metadata_path,
            )
        elif (
            section.get('section_type')
            in ('ExecutorMetadata', 'ExecutorMetadataProto')
            and effective_npu_executor_overrides
        ):
          metadata_path = temp_dir_path / section.get('data_path')
          if metadata_path.exists():
            with _open(metadata_path, 'r') as f:
              pbtext_content = f.read()
            pbtext_content = _update_npu_executor_metadata_pbtext(
                pbtext_content, effective_npu_executor_overrides
            )
            with _open(metadata_path, 'w') as f:
              f.write(pbtext_content)
            logging.info(
                'Updated llm_npu_executor_metadata %s in %s',
                effective_npu_executor_overrides,
                metadata_path,
            )
        elif section.get('section_type') == 'TFLiteModel':
          model_type = section.get('model_type')
          found_model_types.append(model_type)
          relative_data_path = section.get('data_path')
          model_path = temp_dir_path / relative_data_path

          should_compile = False
          extra_flags: list[str] = []

          if model_type in configs:
            model_cfg = configs[model_type]
            if isinstance(model_cfg, list):
              should_compile = True
              extra_flags = list(model_cfg)
            elif isinstance(model_cfg, dict):
              should_compile = bool(model_cfg.get('compile', True))
              flags_val = model_cfg.get('flags', [])
              if isinstance(flags_val, list):
                extra_flags = list(flags_val)

          if model_type == 'aux' and disable_aux_compilation:
            should_compile = False
          if model_type == 'text_encoder' and disable_text_encoder_compilation:
            should_compile = False
          if (
              model_type == 'audio_encoder_hw'
              and disable_audio_encoder_compilation
          ):
            should_compile = False
          if (
              model_type == 'audio_encoder_hw'
              and enable_audio_encoder_compilation
          ):
            should_compile = True
          if (
              model_type == 'vision_encoder'
              and enable_vision_encoder_compilation
          ):
            should_compile = True

          if should_compile and model_type == 'aux' and backend != 'qualcomm':
            raise ValueError(
                'Compiling aux model is only supported for Qualcomm backend.'
            )

          if (
              should_compile
              and backend == 'qualcomm'
              and model_type in _WEIGHT_SHARING_MODEL_TYPES
          ):
            if not disable_weight_sharing:
              if not any(
                  'qualcomm_enable_weight_sharing' in f for f in extra_flags
              ):
                extra_flags = list(extra_flags)
                extra_flags.append('--qualcomm_enable_weight_sharing=true')
              if (
                  qualcomm_weight_sharing_channel_tile_size is not None
                  and qualcomm_weight_sharing_channel_tile_size > 0
              ):
                if not any(
                    'weight_sharing_channel_tile_size' in f for f in extra_flags
                ):
                  extra_flags = list(extra_flags)
                  extra_flags.append(
                      f'--qualcomm_htp_weight_sharing_channel_tile_size={qualcomm_weight_sharing_channel_tile_size}'
                  )
            else:
              extra_flags = [
                  f
                  for f in extra_flags
                  if 'qualcomm_enable_weight_sharing' not in f
              ]
              extra_flags = list(extra_flags)
              extra_flags.append('--qualcomm_enable_weight_sharing=false')

          if (
              should_compile
              and backend == 'qualcomm'
              and model_type == 'prefill_decode'
          ):
            if qualcomm_graph_transform and not any(
                'qualcomm_graph_transform' in f for f in extra_flags
            ):
              extra_flags = list(extra_flags)
              extra_flags.append(
                  f'--qualcomm_graph_transform={qualcomm_graph_transform}'
              )

          if should_compile and backend == 'mediatek':
            sdk_version_type, _ = _get_mediatek_sdk_version(soc_model)
            if not any('mediatek_sdk_version_type' in f for f in extra_flags):
              extra_flags = list(extra_flags)
              extra_flags.append(
                  f'--mediatek_sdk_version_type={sdk_version_type}'
              )
            if model_type in ('text_encoder', 'vision_encoder'):
              if not any('mediatek_option_bundle' in f for f in extra_flags):
                extra_flags = list(extra_flags)
                extra_flags.append('--mediatek_option_bundle=gemma-decode')

          if should_compile:
            if section.get('backend_constraint') == 'cpu':
              sections_to_clear_constraint.append(model_type)
            logging.info('Compiling model %s (%s)', model_type, model_path)

            subgraphs = _resolve_subgraphs_to_compile(model_path, model_type)

            kwargs = {}
            for flag in extra_flags:
              flag = flag.lstrip('-')
              if '=' in flag:
                k, v = flag.split('=', 1)
                if v.lower() == 'true':
                  v = True
                elif v.lower() == 'false':
                  v = False
                else:
                  try:
                    v = int(v)
                  except ValueError:
                    pass
                kwargs[k] = v
              else:
                kwargs[flag] = True

            compiled_model_path = model_path.with_suffix('.compiled.tflite')

            input_model = aot_types.Model(path=str(model_path))
            output_model = aot_types.Model(path=str(compiled_model_path))

            compiler = ApplyPlugin(
                subgraphs_to_compile=subgraphs, experimental_capture_stderr=True
            )

            # Resolve plugin directory from ai_edge_litert or vendor SDK package
            try:
              apply_plugin_module = sys.modules[ApplyPlugin.__module__]
              if apply_plugin_module:
                apply_plugin_file_str = getattr(
                    apply_plugin_module, '__file__', None
                )
                if apply_plugin_file_str is not None:
                  apply_plugin_file = pathlib.Path(apply_plugin_file_str)
                  package_root = apply_plugin_file.parent.parent.parent
                  plugin_dir = package_root / 'vendors' / backend / 'compiler'
                  if not plugin_dir.exists():
                    # Fallback for monorepo source tree layout
                    plugin_dir = (
                        package_root.parent / 'vendors' / backend / 'compiler'
                    )
                  if not plugin_dir.exists():
                    # Fallback for vendor SDK package (ai-edge-litert >= 2.5.0)
                    sdk_spec = importlib.util.find_spec(
                        f'ai_edge_litert_sdk_{backend}'
                    )
                    if sdk_spec and sdk_spec.origin:
                      plugin_dir = (
                          pathlib.Path(sdk_spec.origin).parent
                          / 'vendors'
                          / backend
                          / 'compiler'
                      )

                  if plugin_dir.exists():
                    logging.info('Found plugin directory: %s', plugin_dir)
                    kwargs['libs'] = str(plugin_dir)
                  else:
                    logging.warning(
                        'Could not find plugin directory for backend %s',
                        backend,
                    )
            except Exception as e:  # pylint: disable=broad-except
              logging.warning('Failed to resolve plugin directory: %s', e)

            # Resolve vendor SDK library path if installed
            try:
              sdk_libs_path = None
              if backend == 'qualcomm':
                import ai_edge_litert_sdk_qualcomm  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]

                sdk_libs_path = str(
                    ai_edge_litert_sdk_qualcomm.path_to_sdk_libs()
                )
              elif backend == 'mediatek':
                import ai_edge_litert_sdk_mediatek  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]

                _, np_version = _get_mediatek_sdk_version(soc_model)
                try:
                  sdk_libs_path = str(
                      ai_edge_litert_sdk_mediatek.path_to_sdk_libs(np_version)
                  )
                except TypeError:
                  sdk_libs_path = str(
                      ai_edge_litert_sdk_mediatek.path_to_sdk_libs()
                  )
              elif backend == 'google_tensor':
                sdk_libs_path = _get_google_tensor_sdk_libs_path()

              if sdk_libs_path:
                logging.info('Found vendor SDK library path: %s', sdk_libs_path)
                kwargs['sdk_libs_path'] = sdk_libs_path
            except ModuleNotFoundError:
              logging.info(
                  'Vendor SDK package not installed for %s. Falling back to'
                  ' default search paths.',
                  backend,
              )
            except Exception as e:  # pylint: disable=broad-except
              logging.warning(
                  'Failed to resolve vendor SDK library path: %s', e
              )

            try:
              target_soc = (
                  soc_model.lower() if backend == 'mediatek' else soc_model
              )
              compiler(
                  input_model=input_model,
                  output_model=output_model,
                  soc_manufacturer=soc_manufacturer,
                  soc_model=target_soc,
                  **kwargs,
              )
              os.replace(compiled_model_path, model_path)
              num_compiled += 1
              logging.info('Successfully compiled %s', model_type)
            except Exception as e:
              if model_path.exists():
                logging.error(
                    'Model path %s size: %d',
                    model_path,
                    model_path.stat().st_size,
                )
              else:
                logging.error('Model path %s does not exist!', model_path)
              logging.error('Failed to compile %s: %s', model_type, e)
              raise

    if num_compiled == 0:
      logging.warning(
          'No model was compiled for backend %s; the output package will be'
          ' uncompiled. Model types in the package: %s. Compile config keys:'
          ' %s.',
          backend,
          found_model_types,
          sorted(configs),
      )

    logging.info('Repacking to %s', output_litertlm)
    output_dir = os.path.dirname(output_litertlm)
    if output_dir and not os.path.exists(output_dir):
      os.makedirs(output_dir, exist_ok=True)
    builder = litertlm_builder.LitertLmFileBuilder.from_toml_file(
        str(toml_path)
    )
    for model_type in sections_to_clear_constraint:
      builder.remove_backend_constraint(model_type)
    with _open(output_litertlm, 'wb') as f:
      builder.build(f, weights_in_model_graph=True)
    logging.info('Done')


def main(argv: Sequence[str]) -> None:
  if len(argv) > 1:
    raise app.UsageError('Too many command-line arguments.')

  if not (
      FLAGS.input_litertlm
      and FLAGS.output_litertlm
      and FLAGS.backend
      and FLAGS.soc_model
  ):
    raise app.UsageError(
        'Missing required flags: --input_litertlm, --output_litertlm,'
        ' --backend, --soc_model'
    )

  try:
    compile_litertlm(
        input_litertlm=FLAGS.input_litertlm,
        output_litertlm=FLAGS.output_litertlm,
        backend=FLAGS.backend,
        soc_model=FLAGS.soc_model,
        compile_configs=FLAGS.compile_configs,
        model_name=FLAGS.model_name,
        disable_weight_sharing=FLAGS.disable_weight_sharing,
        disable_aux_compilation=FLAGS.disable_aux_compilation,
        disable_text_encoder_compilation=FLAGS.disable_text_encoder_compilation,
        disable_audio_encoder_compilation=FLAGS.disable_audio_encoder_compilation,
        enable_audio_encoder_compilation=FLAGS.enable_audio_encoder_compilation,
        enable_vision_encoder_compilation=FLAGS.enable_vision_encoder_compilation,
        kv_cache_init_value=FLAGS.kv_cache_init_value,
        qualcomm_weight_sharing_channel_tile_size=FLAGS.qualcomm_weight_sharing_channel_tile_size,
        qualcomm_graph_transform=FLAGS.qualcomm_graph_transform,
        enable_neon_for_npu_greedy_sampling=FLAGS.enable_neon_for_npu_greedy_sampling,
        use_hw_masking_for_npu=FLAGS.use_hw_masking_for_npu,
        use_hw_cache_update_for_npu=FLAGS.use_hw_cache_update_for_npu,
        use_hw_ple_for_npu=FLAGS.use_hw_ple_for_npu,
    )
  except ValueError as e:
    raise app.UsageError(str(e)) from e


if __name__ == '__main__':
  app.run(main)
