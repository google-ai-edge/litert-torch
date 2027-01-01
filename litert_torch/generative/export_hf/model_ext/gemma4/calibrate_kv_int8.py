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
r"""Calibrates per-layer INT8 KV cache scales for Gemma 4 global layers.

Loads a Gemma 4 HuggingFace checkpoint, runs forward passes in inference mode
over calibration prompts (built-in or supplied via `--prompts`), records the
cached post-RoPE K and post-v_norm V tensors for every global
(`full_attention`) KV layer via a `DynamicCache` subclass, optionally covers
long-context RoPE positions by rotating recorded K tensors at configured
position offsets, and writes a calibration JSON directly readable by
`kv_cache_config.load_kv_cache_scales`.

When `--eval` is enabled, runs fake symmetric per-tensor INT8 KV quantization
on held-out text (including a subset with shifted `position_ids`) and reports
mean KL(float || int8), top-1 agreement, and teacher-forced NLL per candidate
statistic.

Usage:
  calibrate_kv_int8 \
    --model=/path/to/gemma4_checkpoint \
    --output_json=/path/to/gemma4_kv_int8.json \
    --alsologtostderr \
    --dtype=bfloat16 --device=cpu --num_threads=64 \
    --prompts=builtin --prompts_mode=standard --max_calibration_tokens=8192 \
    --max_tokens_per_prompt=1024 \
    --position_offsets=0,16384,32768,49152,63488 \
    --eval --eval_prompts=/path/to/held_out.txt --eval_stats=mse,p99_99 \
    --max_rss_gib=85 --max_swap_gib=2.0
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
import concurrent.futures as cf
import contextlib
import dataclasses
import gc
import json
import math
import os
import re
import threading
import time
import types
from typing import Any

from absl import app
from absl import flags
from absl import logging
from litert_torch.generative.export_hf.core.quantization_layer import kv_cache_config
from litert_torch.generative.export_hf.model_ext.gemma4 import kv_cache_quant
from litert_torch.generative.export_hf.model_ext.qwen4 import calibrate_qsa_kv_int8
import torch
import torch.nn.functional as F
from transformers import AutoConfig
from transformers import AutoModelForCausalLM
from transformers import cache_utils
from transformers.models.gemma4 import modeling_gemma4 as hf_gemma4

VALID_STATS: tuple[str, ...] = ("p99_99", "p99_9", "mse", "max")
VALID_EVAL_STATS: tuple[str, ...] = ("p99_99", "p99_9", "mse", "max", "eq")
VALID_VARIANT_MODES: tuple[str, ...] = (
    "float",
    "max",
    "mse",
    "p99_99",
    "p99_9",
    "chan",
    "eq",
)
VALID_EVAL_TASKS: tuple[str, ...] = ("continue", "copy")
DEFAULT_POSITION_OFFSETS: tuple[int, ...] = (0, 16384, 32768, 49152, 63488)
DEFAULT_EVAL_STATS: tuple[str, ...] = ("mse", "p99_99")
DEFAULT_MAX_CALIBRATION_TOKENS: int = 8192
DEFAULT_MAX_SWAP_GIB: float = 2.0
DEFAULT_MAX_RSS_GIB: float = 0.0
DEFAULT_MIN_EVAL_POSITIONS: int = 8000
DEFAULT_MIN_SHIFTED_POSITIONS: int = 2000
DEFAULT_EQUALIZE_HEADROOM: float = 1.25
EQUALIZED_INT8_SCALE: float = 1.0 / 127.0
CONTINUE_CONTEXT_TOKENS: int = 400

_CONTINUE_INSTRUCTION = "Continue the following text:\n\n"
_COPY_INSTRUCTION = "Repeat the following text exactly:\n\n"

KvScale = float | torch.Tensor | None
LayerKvScales = tuple[KvScale, KvScale]

_VARIANT_PATTERN = re.compile(
    r"^k:(?P<k_mode>[a-z0-9_]+)/v:(?P<v_mode>[a-z0-9_]+)(?:@L(?P<layer>\d+))?$"
)

# Fake-quantization evaluation quality gates (per-tensor vs equalized/chat).
GATE_MAX_KL: float = 0.01
GATE_MAX_NLL_REL_INCREASE: float = 0.005  # 0.5% relative increase.
GATE_MIN_TOP1_AGREEMENT: float = 0.95  # 95.0%.

EQUALIZED_GATE_MAX_KL: float = 0.03
EQUALIZED_GATE_MAX_NLL_REL_INCREASE: float = 0.005  # 0.5% relative increase.
EQUALIZED_GATE_MIN_TOP1_AGREEMENT: float = 0.97  # 97.0%.
COPY_TASK_MAX_FLOAT_NLL: float = 0.5

_EVAL_LOGIT_CHUNK_TOKENS = 128
_LINEAR_MAX_CHUNK_ROWS = 1024
_KIB_PER_GIB = 1024.0 * 1024.0
_DTYPE_MAP: Mapping[str, torch.dtype] = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}

# `fast_bf16_cpu_fp32_compute` replaces functions of `torch.nn.functional` for
# the whole process, so one context at most can be active, in any thread.
_FAST_BF16_CPU_LOCK = threading.Lock()

_CLI_FLAGS: dict[str, flags.FlagHolder[Any]] = {}


def _define_cli_flags(
    flag_values: flags.FlagValues = flags.FLAGS,
) -> dict[str, flags.FlagHolder[Any]]:
  """Registers CLI flags only when invoked as a standalone binary."""
  return {
      "model": flags.DEFINE_string(
          "model",
          None,
          "Path to a Gemma 4 HuggingFace checkpoint directory or model ID.",
          required=True,
          flag_values=flag_values,
      ),
      "output_json": flags.DEFINE_string(
          "output_json",
          None,
          "Output path for the calibration JSON readable by"
          " kv_cache_config.load_kv_cache_scales.",
          required=True,
          flag_values=flag_values,
      ),
      "load_calibration_json": flags.DEFINE_string(
          "load_calibration_json",
          "",
          "Optional path to a previously saved calibration JSON. When set,"
          " skips calibration passes and loads `activation_stats` from this"
          " file before running evaluation and writing --output_json.",
          flag_values=flag_values,
      ),
      "dtype": flags.DEFINE_enum(
          "dtype",
          "bfloat16",
          ["float32", "bfloat16"],
          "Model weight storage dtype ('bfloat16' default; on CPU, bfloat16"
          " weights run FP32 arithmetic via chunked pool GEMM, pooled SDPA,"
          " and the eager MoE expert implementation).",
          flag_values=flag_values,
      ),
      "device": flags.DEFINE_enum(
          "device",
          "cpu",
          ["cpu", "cuda"],
          "Execution device ('cpu' or 'cuda').",
          flag_values=flag_values,
      ),
      "num_threads": flags.DEFINE_integer(
          "num_threads",
          32,
          "Number of CPU worker threads (pool size for BF16 fast path, or"
          " PyTorch intra-op threads for FP32).",
          lower_bound=1,
          flag_values=flag_values,
      ),
      "attn_implementation": flags.DEFINE_enum(
          "attn_implementation",
          "sdpa",
          ["sdpa", "eager"],
          "HuggingFace attention implementation for calibration and eval"
          " ('eager' is rejected on CPU).",
          flag_values=flag_values,
      ),
      "prompts": flags.DEFINE_string(
          "prompts",
          "builtin",
          "Calibration prompt source: 'builtin' (built-in prompt set selected"
          " by --prompts_mode), or path to a .json (list/dict of strings) or"
          " plain-text file.",
          flag_values=flag_values,
      ),
      "prompts_mode": flags.DEFINE_enum(
          "prompts_mode",
          "high_accuracy",
          ["fast", "standard", "high_accuracy"],
          "Built-in prompt set size when --prompts=builtin: 'fast' (5),"
          " 'standard' (32), or 'high_accuracy' (64).",
          flag_values=flag_values,
      ),
      "max_calibration_tokens": flags.DEFINE_integer(
          "max_calibration_tokens",
          DEFAULT_MAX_CALIBRATION_TOKENS,
          "Maximum total calibration tokens across all sequences (0 = no cap)."
          " Stops adding sequences at the cap, truncating the last sequence if"
          " needed.",
          lower_bound=0,
          flag_values=flag_values,
      ),
      "max_tokens_per_prompt": flags.DEFINE_integer(
          "max_tokens_per_prompt",
          2048,
          "Maximum tokens per calibration prompt and default eval chunk size.",
          lower_bound=2,
          flag_values=flag_values,
      ),
      "calibration_text": flags.DEFINE_string(
          "calibration_text",
          "",
          "Optional plain-text file whose BOS-prefixed chunks from the start"
          " are added to the calibration sequences alongside --prompts.",
          flag_values=flag_values,
      ),
      "calibration_text_tokens": flags.DEFINE_integer(
          "calibration_text_tokens",
          0,
          "Maximum tokens to take from --calibration_text (0 = all tokens).",
          lower_bound=0,
          flag_values=flag_values,
      ),
      "equalize": flags.DEFINE_bool(
          "equalize",
          False,
          "If true, compute per-channel KV equalization scales (`m_k`, `m_v`)"
          " and write an equalized JSON (`scales` = 1/127, `channel_scales`,"
          " `equalization`, `raw_activation_stats`, omitting"
          " `activation_stats`).",
          flag_values=flag_values,
      ),
      "equalize_headroom": flags.DEFINE_float(
          "equalize_headroom",
          DEFAULT_EQUALIZE_HEADROOM,
          "Multiplicative headroom applied to per-channel calibration maxima"
          " before clamping to theoretical RMSNorm bounds.",
          flag_values=flag_values,
      ),
      "position_offsets": flags.DEFINE_list(
          "position_offsets",
          [str(o) for o in DEFAULT_POSITION_OFFSETS],
          "Comma-separated non-negative RoPE position offsets applied to"
          " recorded global-layer K tensors to cover long-context positions.",
          flag_values=flag_values,
      ),
      "percentile": flags.DEFINE_enum(
          "percentile",
          "p99_99",
          list(VALID_STATS),
          "Statistic used to populate the default top-level 'scales' table.",
          flag_values=flag_values,
      ),
      "eval": flags.DEFINE_bool(
          "eval",
          False,
          "If true, run fake INT8 KV quantization evaluation on held-out text.",
          flag_values=flag_values,
      ),
      "eval_prompts": flags.DEFINE_string(
          "eval_prompts",
          "",
          "Path to held-out text (.txt or .json) for --eval.",
          flag_values=flag_values,
      ),
      "eval_tasks": flags.DEFINE_list(
          "eval_tasks",
          [],
          "Optional comma-separated teacher-forced chat tasks from"
          " {continue, copy}. When set, chunks are formatted with the"
          " tokenizer's chat template and scored on model-turn positions only.",
          flag_values=flag_values,
      ),
      "eval_stats": flags.DEFINE_list(
          "eval_stats",
          list(DEFAULT_EVAL_STATS),
          "Comma-separated candidate statistics from"
          " {p99_99, p99_9, mse, max, eq} to evaluate when --eval is true.",
          flag_values=flag_values,
      ),
      "eval_variants": flags.DEFINE_list(
          "eval_variants",
          [],
          "Optional comma-separated diagnostic variants of the form"
          " `k:<mode>/v:<mode>[@L<i>]` where mode is one of"
          " {float, max, mse, p99_99, p99_9, chan, eq}. Variants are reported"
          " under `eval.variants` and never become `recommended_stat`.",
          flag_values=flag_values,
      ),
      "eval_prepend_bos": flags.DEFINE_bool(
          "eval_prepend_bos",
          True,
          "If true, prepend the tokenizer's BOS token to every eval chunk"
          " while keeping chunk length <= --max_tokens_per_prompt.",
          flag_values=flag_values,
      ),
      "eval_shift_offset": flags.DEFINE_integer(
          "eval_shift_offset",
          32768,
          "Position ID shift applied to the shifted subset of eval chunks.",
          lower_bound=0,
          flag_values=flag_values,
      ),
      "eval_shifted_fraction": flags.DEFINE_float(
          "eval_shifted_fraction",
          0.25,
          "Fraction of eval chunks evaluated with position_ids shifted by"
          " --eval_shift_offset.",
          lower_bound=0.0,
          upper_bound=1.0,
          flag_values=flag_values,
      ),
      "eval_start_token": flags.DEFINE_integer(
          "eval_start_token",
          0,
          "Number of leading tokens to skip when reading --eval_prompts.",
          lower_bound=0,
          flag_values=flag_values,
      ),
      "eval_max_tokens": flags.DEFINE_integer(
          "eval_max_tokens",
          0,
          "Maximum total tokens to read from --eval_prompts (0 = all tokens).",
          lower_bound=0,
          flag_values=flag_values,
      ),
      "min_eval_positions": flags.DEFINE_integer(
          "min_eval_positions",
          DEFAULT_MIN_EVAL_POSITIONS,
          "Minimum total evaluated token positions required to start --eval.",
          lower_bound=0,
          flag_values=flag_values,
      ),
      "min_shifted_positions": flags.DEFINE_integer(
          "min_shifted_positions",
          DEFAULT_MIN_SHIFTED_POSITIONS,
          "Minimum shifted-position token count required to start --eval.",
          lower_bound=0,
          flag_values=flag_values,
      ),
      "max_rss_gib": flags.DEFINE_float(
          "max_rss_gib",
          DEFAULT_MAX_RSS_GIB,
          "Abort if process VmRSS exceeds this limit in GiB (0 = disabled).",
          lower_bound=0.0,
          flag_values=flag_values,
      ),
      "max_swap_gib": flags.DEFINE_float(
          "max_swap_gib",
          DEFAULT_MAX_SWAP_GIB,
          "Abort if process VmSwap exceeds this limit in GiB.",
          lower_bound=0.0,
          flag_values=flag_values,
      ),
  }


class MemoryLimitExceededError(RuntimeError):
  """Raised when process VmRSS or VmSwap exceeds configured safety limits."""


@dataclasses.dataclass(frozen=True)
class ProcessMemory:
  """Process resident, peak resident, and swap memory in GiB."""

  vm_rss_gib: float = 0.0
  vm_hwm_gib: float = 0.0
  vm_swap_gib: float = 0.0


def parse_proc_status_memory(status_text: str) -> ProcessMemory:
  """Parses VmRSS, VmHWM, and VmSwap (in GiB) from `/proc/self/status` text."""
  values_kib = {"VmRSS": 0.0, "VmHWM": 0.0, "VmSwap": 0.0}
  for line in status_text.splitlines():
    key, sep, rest = line.partition(":")
    if not sep or key not in values_kib:
      continue
    parts = rest.split()
    if not parts:
      continue
    try:
      values_kib[key] = float(parts[0])
    except ValueError:
      continue
  return ProcessMemory(
      vm_rss_gib=values_kib["VmRSS"] / _KIB_PER_GIB,
      vm_hwm_gib=values_kib["VmHWM"] / _KIB_PER_GIB,
      vm_swap_gib=values_kib["VmSwap"] / _KIB_PER_GIB,
  )


def read_proc_status_memory(
    status_path: str = "/proc/self/status",
) -> ProcessMemory:
  """Reads VmRSS, VmHWM, and VmSwap from `/proc/self/status`."""
  try:
    with open(status_path, "r", encoding="utf-8") as f:
      return parse_proc_status_memory(f.read())
  except OSError:
    return ProcessMemory()


def check_memory_guards(
    memory: ProcessMemory,
    *,
    max_swap_gib: float | None = DEFAULT_MAX_SWAP_GIB,
    max_rss_gib: float = DEFAULT_MAX_RSS_GIB,
    context: str = "",
) -> None:
  """Aborts with `MemoryLimitExceededError` when RSS or swap exceeds limits."""
  ctx = f" ({context})" if context else ""
  if max_swap_gib is not None and memory.vm_swap_gib > max_swap_gib:
    raise MemoryLimitExceededError(
        f"Aborting{ctx}: VmSwap={memory.vm_swap_gib:.2f} GiB exceeds"
        f" --max_swap_gib={max_swap_gib:.2f} GiB"
        f" (VmRSS={memory.vm_rss_gib:.2f} GiB,"
        f" VmHWM={memory.vm_hwm_gib:.2f} GiB)."
    )
  if max_rss_gib > 0.0 and memory.vm_rss_gib > max_rss_gib:
    raise MemoryLimitExceededError(
        f"Aborting{ctx}: VmRSS={memory.vm_rss_gib:.2f} GiB exceeds"
        f" --max_rss_gib={max_rss_gib:.2f} GiB"
        f" (VmHWM={memory.vm_hwm_gib:.2f} GiB,"
        f" VmSwap={memory.vm_swap_gib:.2f} GiB)."
    )


def _format_eta(seconds: float) -> str:
  """Formats an ETA duration in seconds as a compact human-readable string."""
  if not math.isfinite(seconds) or seconds < 0.0:
    return "n/a"
  if seconds < 60.0:
    return f"{seconds:.1f}s"
  total_s = int(round(seconds))
  hours, rem = divmod(total_s, 3600)
  minutes, secs = divmod(rem, 60)
  if hours > 0:
    return f"{hours}h{minutes:02d}m{secs:02d}s"
  return f"{minutes}m{secs:02d}s"


@dataclasses.dataclass
class _RunHealthTracker:
  """Tracks forward throughput, ETA, and process memory health guards."""

  total_forward_tokens: int
  memory_reader: Callable[[], ProcessMemory] = read_proc_status_memory
  max_swap_gib: float | None = DEFAULT_MAX_SWAP_GIB
  max_rss_gib: float = DEFAULT_MAX_RSS_GIB
  completed_tokens: int = 0
  forward_elapsed_s: float = 0.0
  calibration_tokens: int = 0
  calibration_elapsed_s: float = 0.0
  eval_tokens: int = 0
  eval_elapsed_s: float = 0.0
  peak_vm_hwm_gib: float = 0.0
  last_memory: ProcessMemory = dataclasses.field(default_factory=ProcessMemory)

  def sample_and_check(self, context: str) -> ProcessMemory:
    mem = self.memory_reader()
    self.last_memory = mem
    self.peak_vm_hwm_gib = max(
        self.peak_vm_hwm_gib, mem.vm_hwm_gib, mem.vm_rss_gib
    )
    check_memory_guards(
        mem,
        max_swap_gib=self.max_swap_gib,
        max_rss_gib=self.max_rss_gib,
        context=context,
    )
    return mem

  def record_tokens(self, phase: str, tokens: int, elapsed_s: float) -> None:
    self.completed_tokens += tokens
    self.forward_elapsed_s += elapsed_s
    if phase == "calibration":
      self.calibration_tokens += tokens
      self.calibration_elapsed_s += elapsed_s
    elif phase == "eval":
      self.eval_tokens += tokens
      self.eval_elapsed_s += elapsed_s

  def overall_tok_per_s(self) -> float:
    return (
        self.completed_tokens / self.forward_elapsed_s
        if self.forward_elapsed_s > 0.0
        else 0.0
    )

  def eta_seconds(self) -> float:
    remaining = max(0, self.total_forward_tokens - self.completed_tokens)
    if remaining == 0:
      return 0.0
    rate = self.overall_tok_per_s()
    return remaining / rate if rate > 0.0 else float("inf")

  def to_dict(
      self,
      *,
      dtype_mode: str,
      device: str,
      num_threads: int | None,
      wall_time_s: float,
  ) -> dict[str, Any]:
    mem = self.memory_reader()
    self.last_memory = mem
    self.peak_vm_hwm_gib = max(
        self.peak_vm_hwm_gib, mem.vm_hwm_gib, mem.vm_rss_gib
    )
    cal_rate = (
        self.calibration_tokens / self.calibration_elapsed_s
        if self.calibration_elapsed_s > 0.0
        else 0.0
    )
    eval_rate = (
        self.eval_tokens / self.eval_elapsed_s
        if self.eval_elapsed_s > 0.0
        else 0.0
    )
    return {
        "dtype_mode": dtype_mode,
        "device": device,
        "num_threads": num_threads,
        "torch_num_threads": torch.get_num_threads(),
        "calibration_tokens": self.calibration_tokens,
        "calibration_tok_per_s": round(cal_rate, 3),
        "eval_forward_tokens": self.eval_tokens,
        "eval_tok_per_s": round(eval_rate, 3),
        "total_forward_tokens": self.completed_tokens,
        "overall_tok_per_s": round(self.overall_tok_per_s(), 3),
        "wall_time_s": round(wall_time_s, 3),
        "vm_rss_gib": round(mem.vm_rss_gib, 4),
        "vm_hwm_gib": round(self.peak_vm_hwm_gib, 4),
        "vm_swap_gib": round(mem.vm_swap_gib, 4),
    }


def _fp32_scaled_embedding_hook(
    module: Any,
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
    _output: torch.Tensor,
) -> torch.Tensor:
  """Computes `Gemma4TextScaledWordEmbedding` output in float32."""
  input_ids = args[0] if args else kwargs["input_ids"]
  emb = F.embedding(
      input_ids,
      module.weight,
      padding_idx=module.padding_idx,
      max_norm=module.max_norm,
      norm_type=module.norm_type,
      scale_grad_by_freq=module.scale_grad_by_freq,
      sparse=module.sparse,
  ).float()
  scale = getattr(module, "scalar_embed_scale", None)
  if scale is not None:
    emb = emb * torch.tensor(
        float(scale), dtype=torch.float32, device=emb.device
    )
  elif hasattr(module, "embed_scale"):
    emb = emb * module.embed_scale.to(device=emb.device, dtype=torch.float32)
  return emb


class _EagerMoeExperts:
  """Runs the MoE experts of a Gemma 4 text model through `F.linear`.

  The expert projections of a MoE block are 3D parameters. The default expert
  implementation of Transformers (`auto`) multiplies them with a grouped matmul
  on CPU, and casts the activations to the BF16 dtype of the weights first. It
  never calls `F.linear`, so the experts would compute in BF16 while every
  other layer computes in FP32. The `eager` implementation projects with
  `F.linear`, one expert at a time, which `fast_bf16_cpu_fp32_compute` runs in
  FP32.
  """

  def __init__(self, text_model: Any) -> None:
    self._text_model = text_model
    self._previous = text_model.get_experts_implementation()
    text_model.set_experts_implementation("eager")
    # Each experts module reads the implementation from its own config.
    selected: set[str | None] = set()
    for layer in text_model.layers:
      experts = getattr(layer, "experts", None)
      if experts is not None:
        selected.add(experts.config._experts_implementation)  # pylint: disable=protected-access
    if selected != {"eager"}:
      self.remove()
      raise ValueError(
          "Could not select the eager MoE expert implementation (got"
          f" {sorted(map(str, selected))}), so the expert projections would not"
          " compute in FP32 from BF16 weights. Use --dtype=float32."
      )

  def remove(self) -> None:
    """Puts the expert implementation back."""
    self._text_model.set_experts_implementation(self._previous)


class _FastBf16CpuContext:
  """Handle yielded by `fast_bf16_cpu_fp32_compute` to attach models."""

  def __init__(
      self,
      pool: cf.ThreadPoolExecutor,
      hook_handles: list[Any],
  ) -> None:
    self.pool = pool
    self._hook_handles = hook_handles

  def attach_model(self, model: Any) -> None:
    """Makes the embeddings and the MoE experts of `model` compute in FP32.

    Hooks `embed_tokens` (and PLE embeddings if present) to emit FP32, and
    selects the eager expert implementation on a model with MoE blocks. Both
    are undone when the context exits.

    Args:
      model: A Gemma 4 causal or multimodal model.

    Raises:
      ValueError: If the text model has no `embed_tokens`, or if the eager
        expert implementation cannot be selected.
    """
    text_model = get_text_model(model)
    embed_tokens = getattr(text_model, "embed_tokens", None)
    if embed_tokens is None:
      raise ValueError(
          "Text model is missing 'embed_tokens' for FP32 activation hook."
      )
    self._hook_handles.append(
        embed_tokens.register_forward_hook(
            _fp32_scaled_embedding_hook, with_kwargs=True
        )
    )
    embed_tokens_per_layer = getattr(
        text_model, "embed_tokens_per_layer", None
    )
    if embed_tokens_per_layer is not None:
      self._hook_handles.append(
          embed_tokens_per_layer.register_forward_hook(
              _fp32_scaled_embedding_hook, with_kwargs=True
          )
      )
    if getattr(get_text_config(model.config), "enable_moe_block", False):
      self._hook_handles.append(_EagerMoeExperts(text_model))


@contextlib.contextmanager
def fast_bf16_cpu_fp32_compute(
    model: Any | None = None,
    *,
    num_threads: int = 32,
) -> Iterator[_FastBf16CpuContext]:
  """Runs BF16-stored Gemma 4 weights with FP32 arithmetic across a CPU pool.

  Sets PyTorch intra-op threads to 1, creates a `ThreadPoolExecutor` with
  `num_threads` workers, patches `F.linear` with chunked output-row FP32 GEMM
  and `F.scaled_dot_product_attention` with per-query-head pooled SDPA, and
  hooks `embed_tokens` (plus `embed_tokens_per_layer` if present) on `model`
  to emit float32 activations. On a model with MoE blocks it also selects the
  eager expert implementation, whose projections call `F.linear` (see
  `_EagerMoeExperts`). Always restores all patches, hooks, the expert
  implementation, and thread count in `finally`.

  When PyTorch uses its native intra-op backend (`AT_PARALLEL_NATIVE`),
  `torch.set_num_threads(1)` only takes effect before parallel PyTorch work
  starts. Enter this context before loading the model and call
  `ctx.attach_model(model)` once loaded.

  The patches replace functions of `torch.nn.functional` for the whole process,
  so one context at most can be active, in any thread. A second entry would
  save the wrappers of the first as the functions to restore, and put them back
  after the first has shut its pool down. It is refused before it changes
  anything, and the active context keeps working.

  Args:
    model: Optional Gemma 4 model whose text embeddings are hooked to FP32.
    num_threads: Number of worker threads in the thread pool (>= 1).

  Yields:
    A `_FastBf16CpuContext` exposing `pool` and `attach_model(model)`.

  Raises:
    ValueError: If `num_threads < 1`, or if `model` has MoE blocks and the
      eager expert implementation cannot be selected.
    RuntimeError: If another context is active in this process.
  """
  if num_threads < 1:
    raise ValueError(f"num_threads must be >= 1, got {num_threads}.")
  if not _FAST_BF16_CPU_LOCK.acquire(blocking=False):
    raise RuntimeError(
        "fast_bf16_cpu_fp32_compute is already active in this process. It"
        " replaces torch.nn.functional.linear and"
        " torch.nn.functional.scaled_dot_product_attention for the whole"
        " process, so two contexts cannot overlap."
    )
  try:
    yield from _patch_torch_for_fast_bf16_cpu(model, num_threads)
  finally:
    _FAST_BF16_CPU_LOCK.release()


def _patch_torch_for_fast_bf16_cpu(
    model: Any | None, num_threads: int
) -> Iterator[_FastBf16CpuContext]:
  """Applies and restores the patches of `fast_bf16_cpu_fp32_compute`.

  The caller holds `_FAST_BF16_CPU_LOCK`, so the functions saved here are never
  the wrappers of another context.

  Args:
    model: Optional Gemma 4 model whose text embeddings are hooked to FP32.
    num_threads: Number of worker threads in the thread pool (>= 1).

  Yields:
    A `_FastBf16CpuContext` exposing `pool` and `attach_model(model)`.
  """
  orig_linear = torch.nn.functional.linear
  orig_sdpa = torch.nn.functional.scaled_dot_product_attention
  orig_threads = torch.get_num_threads()
  hook_handles: list[Any] = []
  pool: cf.ThreadPoolExecutor | None = None

  try:
    torch.set_num_threads(1)
    effective_torch_threads = torch.get_num_threads()
    if effective_torch_threads != 1:
      logging.warning(
          "torch.set_num_threads(1) left torch.get_num_threads()=%d (PyTorch"
          " native intra-op pool was already initialized earlier in this"
          " process).",
          effective_torch_threads,
      )
    pool = cf.ThreadPoolExecutor(max_workers=num_threads)
    active_pool = pool

    def fast_linear(
        input: torch.Tensor,  # pylint: disable=redefined-builtin
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
      if input.device.type != "cpu":
        return orig_linear(input, weight, bias)
      orig_dtype = input.dtype
      inputs_fp32 = input.float() if orig_dtype != torch.float32 else input
      out_features = weight.shape[0]
      rows = inputs_fp32.numel() // max(inputs_fp32.shape[-1], 1)
      if out_features >= 512 and rows * out_features * weight.shape[1] >= (
          1 << 21
      ):
        min_chunks_for_mem = (
            out_features + _LINEAR_MAX_CHUNK_ROWS - 1
        ) // _LINEAR_MAX_CHUNK_ROWS
        num_chunks = max(
            min(num_threads, max(1, out_features // 128)),
            min_chunks_for_mem,
        )
        weight_chunks = torch.chunk(weight, num_chunks, 0)
        bias_chunks = (
            torch.chunk(bias, num_chunks, 0)
            if bias is not None
            else [None] * len(weight_chunks)
        )

        infer_mode = torch.is_inference_mode_enabled()
        grad_enabled = torch.is_grad_enabled()

        def _run_chunk(
            wb: tuple[torch.Tensor, torch.Tensor | None],
        ) -> torch.Tensor:
          with (
              torch.inference_mode()
              if infer_mode
              else (
                  contextlib.nullcontext()
                  if grad_enabled
                  else torch.no_grad()
              )
          ):
            w_chunk, b_chunk = wb
            w_f32 = (
                w_chunk.float() if w_chunk.dtype != torch.float32 else w_chunk
            )
            b_f32 = (
                b_chunk.float()
                if (b_chunk is not None and b_chunk.dtype != torch.float32)
                else b_chunk
            )
            return orig_linear(inputs_fp32, w_f32, b_f32)

        if num_threads > 1 and len(weight_chunks) > 1:
          parts = list(
              active_pool.map(_run_chunk, zip(weight_chunks, bias_chunks))
          )
        else:
          parts = [_run_chunk(wb) for wb in zip(weight_chunks, bias_chunks)]
        out = torch.cat(parts, dim=-1)
      else:
        weight_fp32 = (
            weight.float() if weight.dtype != torch.float32 else weight
        )
        bias_fp32 = (
            bias.float()
            if (bias is not None and bias.dtype != torch.float32)
            else bias
        )
        out = orig_linear(inputs_fp32, weight_fp32, bias_fp32)
      return out.to(orig_dtype) if orig_dtype != torch.float32 else out

    def fast_sdpa(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        dropout_p: float = 0.0,
        is_causal: bool = False,
        scale: float | None = None,
        enable_gqa: bool = False,
    ) -> torch.Tensor:
      if query.device.type != "cpu" or query.ndim != 4:
        return orig_sdpa(
            query,
            key,
            value,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=is_causal,
            scale=scale,
            enable_gqa=enable_gqa,
        )

      h_q = query.shape[1]
      h_kv = key.shape[1]
      if h_q <= 0 or value.shape[1] != h_kv:
        return orig_sdpa(
            query,
            key,
            value,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=is_causal,
            scale=scale,
            enable_gqa=enable_gqa,
        )

      if h_kv == h_q:
        kv_indices = tuple(range(h_q))
      elif h_kv == 1:
        kv_indices = (0,) * h_q
      elif enable_gqa and h_q % h_kv == 0:
        group_size = h_q // h_kv
        kv_indices = tuple(h // group_size for h in range(h_q))
      else:
        return orig_sdpa(
            query,
            key,
            value,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=is_causal,
            scale=scale,
            enable_gqa=enable_gqa,
        )

      mask_has_head_axis = False
      if attn_mask is not None and attn_mask.ndim >= 3:
        mask_heads = attn_mask.shape[-3]
        if mask_heads == h_q:
          mask_has_head_axis = True
        elif mask_heads != 1:
          return orig_sdpa(
              query,
              key,
              value,
              attn_mask=attn_mask,
              dropout_p=dropout_p,
              is_causal=is_causal,
              scale=scale,
              enable_gqa=enable_gqa,
          )

      orig_dtype = query.dtype
      compute_dtype = (
          torch.float32
          if orig_dtype in (torch.bfloat16, torch.float16)
          else orig_dtype
      )

      infer_mode = torch.is_inference_mode_enabled()
      grad_enabled = torch.is_grad_enabled()

      def _run_head(head_idx: int) -> torch.Tensor:
        with (
            torch.inference_mode()
            if infer_mode
            else (
                contextlib.nullcontext() if grad_enabled else torch.no_grad()
            )
        ):
          kv_idx = kv_indices[head_idx]
          q_h = query[:, head_idx : head_idx + 1, :, :]
          k_h = key[:, kv_idx : kv_idx + 1, :, :]
          v_h = value[:, kv_idx : kv_idx + 1, :, :]
          if q_h.dtype != compute_dtype:
            q_h = q_h.to(dtype=compute_dtype)
          if k_h.dtype != compute_dtype:
            k_h = k_h.to(dtype=compute_dtype)
          if v_h.dtype != compute_dtype:
            v_h = v_h.to(dtype=compute_dtype)
          if not q_h.is_contiguous():
            q_h = q_h.contiguous()
          if not k_h.is_contiguous():
            k_h = k_h.contiguous()
          if not v_h.is_contiguous():
            v_h = v_h.contiguous()

          mask_h = (
              attn_mask[..., head_idx : head_idx + 1, :, :]
              if mask_has_head_axis and attn_mask is not None
              else attn_mask
          )
          if mask_h is not None:
            if mask_h.is_floating_point() and mask_h.dtype != compute_dtype:
              mask_h = mask_h.to(dtype=compute_dtype)
            if not mask_h.is_contiguous():
              mask_h = mask_h.contiguous()

          return orig_sdpa(
              q_h,
              k_h,
              v_h,
              attn_mask=mask_h,
              dropout_p=dropout_p,
              is_causal=is_causal,
              scale=scale,
          )

      if num_threads > 1 and h_q > 1:
        head_outs = list(active_pool.map(_run_head, range(h_q)))
      else:
        head_outs = [_run_head(h) for h in range(h_q)]
      out = torch.cat(head_outs, dim=1)
      return out.to(dtype=orig_dtype) if out.dtype != orig_dtype else out

    setattr(torch.nn.functional, "linear", fast_linear)
    setattr(torch.nn.functional, "scaled_dot_product_attention", fast_sdpa)

    ctx = _FastBf16CpuContext(active_pool, hook_handles)
    if model is not None:
      ctx.attach_model(model)

    yield ctx
  finally:
    # Every step runs even if another one raises: a model whose expert
    # implementation cannot be put back must not leave `torch.nn.functional`
    # patched and the pool alive after the lock is released.
    with contextlib.ExitStack() as cleanup:
      if pool is not None:
        cleanup.callback(pool.shutdown, wait=True)
      cleanup.callback(torch.set_num_threads, orig_threads)
      cleanup.callback(
          setattr,
          torch.nn.functional,
          "scaled_dot_product_attention",
          orig_sdpa,
      )
      cleanup.callback(setattr, torch.nn.functional, "linear", orig_linear)
      # The callbacks run last in, first out, so the handles go first and the
      # newest one before the others: a model that was attached twice gets
      # back the expert implementation that it had before the first time.
      for handle in hook_handles:
        cleanup.callback(handle.remove)


@dataclasses.dataclass(frozen=True)
class EvalChunk:
  """One evaluation token sequence paired with its RoPE position offset."""

  name: str
  token_ids: tuple[int, ...]
  position_offset: int = 0
  task: str = "raw"
  score_start: int = 0

  @property
  def scored_positions(self) -> int:
    return max(0, (len(self.token_ids) - 1) - self.score_start)


@dataclasses.dataclass(frozen=True)
class EvalMetrics:
  """Fake-quantization evaluation metrics aggregated over token positions."""

  num_tokens: int
  mean_kl: float
  top1_agreement: float
  float_nll: float
  quant_nll: float
  nll_rel_increase: float

  def to_dict(self) -> dict[str, Any]:
    return {
        "num_tokens": self.num_tokens,
        "mean_kl": self.mean_kl,
        "top1_agreement": self.top1_agreement,
        "top1_agreement_pct": self.top1_agreement * 100.0,
        "float_nll": self.float_nll,
        "quant_nll": self.quant_nll,
        "nll_rel_increase": self.nll_rel_increase,
        "nll_rel_increase_pct": self.nll_rel_increase * 100.0,
    }


@dataclasses.dataclass
class _MetricAccumulator:
  num_tokens: int = 0
  kl_sum: float = 0.0
  top1_matches: int = 0
  float_nll_sum: float = 0.0
  quant_nll_sum: float = 0.0

  def add(
      self,
      num_tokens: int,
      kl_sum: float,
      top1_matches: int,
      float_nll_sum: float,
      quant_nll_sum: float,
  ) -> None:
    self.num_tokens += num_tokens
    self.kl_sum += kl_sum
    self.top1_matches += top1_matches
    self.float_nll_sum += float_nll_sum
    self.quant_nll_sum += quant_nll_sum

  def finalize(self) -> EvalMetrics:
    if self.num_tokens == 0:
      return EvalMetrics(
          num_tokens=0,
          mean_kl=0.0,
          top1_agreement=0.0,
          float_nll=0.0,
          quant_nll=0.0,
          nll_rel_increase=0.0,
      )
    float_nll = self.float_nll_sum / self.num_tokens
    quant_nll = self.quant_nll_sum / self.num_tokens
    nll_rel_increase = (
        (quant_nll - float_nll) / float_nll if float_nll > 0.0 else 0.0
    )
    return EvalMetrics(
        num_tokens=self.num_tokens,
        mean_kl=self.kl_sum / self.num_tokens,
        top1_agreement=self.top1_matches / self.num_tokens,
        float_nll=float_nll,
        quant_nll=quant_nll,
        nll_rel_increase=nll_rel_increase,
    )


def get_text_model(model: Any) -> Any:
  """Returns the underlying `Gemma4TextModel` for causal or multimodal models."""
  text_model = getattr(model, "model", model)
  if hasattr(text_model, "language_model"):
    return text_model.language_model
  return text_model


def get_text_config(config: Any) -> Any:
  """Returns the text sub-config from a Gemma 4 config."""
  if hasattr(config, "get_text_config"):
    return config.get_text_config()
  return getattr(config, "text_config", config)


def get_global_kv_layer_indices(config: Any) -> list[int]:
  """Returns sorted indices of global (`full_attention`) KV-producing layers."""
  text_config = get_text_config(config)
  layer_types = getattr(text_config, "layer_types", None)
  if not layer_types:
    raise ValueError("Gemma 4 text config is missing 'layer_types'.")
  kv_sharing_modes = getattr(text_config, "kv_sharing_modes", None)
  global_layers: list[int] = []
  for idx, layer_type in enumerate(layer_types):
    if layer_type != "full_attention":
      continue
    if kv_sharing_modes is not None and kv_sharing_modes[idx] == "reuse":
      continue
    global_layers.append(idx)
  if not global_layers:
    raise ValueError(
        "No global ('full_attention') KV-producing layers found in config."
    )
  return global_layers


def parse_position_offsets(
    raw_offsets: Sequence[int | str] | str,
) -> tuple[int, ...]:
  """Parses and deduplicates non-negative integer RoPE position offsets."""
  if isinstance(raw_offsets, str):
    items: Sequence[int | str] = [
        part.strip() for part in raw_offsets.split(",") if part.strip()
    ]
  else:
    items = raw_offsets
  offsets: list[int] = []
  seen: set[int] = set()
  for item in items:
    if isinstance(item, bool):
      raise ValueError(f"Position offset must be an int, got bool {item!r}.")
    val = int(str(item).strip())
    if val < 0:
      raise ValueError(f"Position offset must be non-negative, got {val}.")
    if val not in seen:
      seen.add(val)
      offsets.append(val)
  if not offsets:
    return (0,)
  return tuple(offsets)


def parse_eval_stats(
    raw_stats: Sequence[str] | str, *, allow_empty: bool = False
) -> tuple[str, ...]:
  """Parses and validates candidate evaluation statistic names."""
  if isinstance(raw_stats, str):
    items = [part.strip() for part in raw_stats.split(",") if part.strip()]
  else:
    items = [str(part).strip() for part in raw_stats if str(part).strip()]
  stats: list[str] = []
  seen: set[str] = set()
  for item in items:
    if item not in VALID_EVAL_STATS:
      raise ValueError(
          f"Unsupported eval stat {item!r}; expected one of"
          f" {list(VALID_EVAL_STATS)}."
      )
    if item not in seen:
      seen.add(item)
      stats.append(item)
  if not stats and not allow_empty:
    raise ValueError("eval_stats must contain at least one statistic.")
  return tuple(stats)


def parse_eval_tasks(
    raw_tasks: Sequence[str] | str | None,
) -> tuple[str, ...]:
  """Parses and validates teacher-forced chat evaluation tasks."""
  if not raw_tasks:
    return ()
  if isinstance(raw_tasks, str):
    items = [part.strip() for part in raw_tasks.split(",") if part.strip()]
  else:
    items = [str(part).strip() for part in raw_tasks if str(part).strip()]
  tasks: list[str] = []
  seen: set[str] = set()
  for item in items:
    if item not in VALID_EVAL_TASKS:
      raise ValueError(
          f"Unsupported eval task {item!r}; expected one of"
          f" {list(VALID_EVAL_TASKS)}."
      )
    if item not in seen:
      seen.add(item)
      tasks.append(item)
  return tuple(tasks)


@dataclasses.dataclass(frozen=True)
class EvalVariantSpec:
  """Diagnostic evaluation variant specification (`k:<mode>/v:<mode>[@L<i>]`)."""

  name: str
  k_mode: str
  v_mode: str
  layer_idx: int | None = None

  @property
  def uses_chan(self) -> bool:
    return self.k_mode == "chan" or self.v_mode == "chan"


def parse_eval_variants(
    raw_variants: Sequence[str] | str | None,
) -> tuple[EvalVariantSpec, ...]:
  """Parses diagnostic `--eval_variants` entries."""
  if not raw_variants:
    return ()
  if isinstance(raw_variants, str):
    items = [part.strip() for part in raw_variants.split(",") if part.strip()]
  else:
    items = [str(part).strip() for part in raw_variants if str(part).strip()]

  specs: list[EvalVariantSpec] = []
  seen: set[str] = set()
  for item in items:
    match = _VARIANT_PATTERN.match(item)
    if not match:
      raise ValueError(
          f"Malformed eval variant {item!r}; expected"
          " `k:<mode>/v:<mode>` or `k:<mode>/v:<mode>@L<i>`."
      )
    k_mode = match.group("k_mode")
    v_mode = match.group("v_mode")
    if k_mode not in VALID_VARIANT_MODES:
      raise ValueError(
          f"Unsupported K variant mode {k_mode!r} in {item!r}; expected one of"
          f" {list(VALID_VARIANT_MODES)}."
      )
    if v_mode not in VALID_VARIANT_MODES:
      raise ValueError(
          f"Unsupported V variant mode {v_mode!r} in {item!r}; expected one of"
          f" {list(VALID_VARIANT_MODES)}."
      )
    layer_str = match.group("layer")
    layer_idx = int(layer_str) if layer_str is not None else None
    canonical = (
        f"k:{k_mode}/v:{v_mode}@L{layer_idx}"
        if layer_idx is not None
        else f"k:{k_mode}/v:{v_mode}"
    )
    if canonical not in seen:
      seen.add(canonical)
      specs.append(
          EvalVariantSpec(
              name=canonical,
              k_mode=k_mode,
              v_mode=v_mode,
              layer_idx=layer_idx,
          )
      )
  return tuple(specs)


_SUPPORTED_FULL_ATTENTION_ROPE_TYPES = frozenset({"default", "proportional"})


def get_full_attention_rope_angles(config: Any, head_dim: int) -> int:
  """Returns the number of rotated RoPE channel pairs for global layers."""
  text_config = get_text_config(config)
  rope_params = getattr(text_config, "rope_parameters", None)
  layer_params: Mapping[str, Any] | None = None
  if isinstance(rope_params, Mapping):
    full_params = rope_params.get("full_attention")
    layer_params = (
        full_params if isinstance(full_params, Mapping) else rope_params
    )
  raw_rope_type = (
      layer_params.get("rope_type", "default")
      if layer_params is not None
      else "default"
  )
  rope_type = "default" if raw_rope_type is None else str(raw_rope_type)
  if rope_type not in _SUPPORTED_FULL_ATTENTION_ROPE_TYPES:
    raise ValueError(
        f"Unsupported full_attention rope_type {rope_type!r}; supported"
        f" types are {sorted(_SUPPORTED_FULL_ATTENTION_ROPE_TYPES)}."
    )
  if rope_type == "proportional":
    raw_factor = (
        layer_params.get("partial_rotary_factor", 1.0)
        if layer_params is not None
        else 1.0
    )
    partial_rotary_factor = 1.0 if raw_factor is None else float(raw_factor)
    if not math.isfinite(partial_rotary_factor) or not (
        0.0 <= partial_rotary_factor <= 1.0
    ):
      raise ValueError(
          f"Invalid full_attention partial_rotary_factor"
          f" {partial_rotary_factor!r}; expected a finite value in [0, 1]."
      )
    return int(partial_rotary_factor * head_dim // 2)
  # Matches HF Gemma4TextRotaryEmbedding.compute_default_rope_parameters and
  # patch.py:_get_rope_proportion: when rope_type == "default", all
  # head_dim // 2 pairs rotate regardless of partial_rotary_factor.
  return head_dim // 2


def build_per_channel_kv_scales(
    k_chan_max: Mapping[int, torch.Tensor],
    v_chan_max: Mapping[int, torch.Tensor],
    config: Any,
) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
  """Builds per-channel INT8 scales (`chan_max / 127`), sharing rotated K pairs.

  For K, `rotate_half` pairs channel `d` with `d + head_dim // 2` for
  `0 <= d < rope_angles`, where `rope_angles = int(partial_rotary_factor *
  head_dim // 2)`. Those paired channels share the larger of their two maxima
  so folding the gain vector into Q/K norm weights preserves `q . k` exactly.

  Args:
    k_chan_max: Per-layer 1D float tensors of per-channel `max(|K|)`.
    v_chan_max: Per-layer 1D float tensors of per-channel `max(|V|)`.
    config: Gemma 4 model or text config.

  Returns:
    Mapping `{layer_idx: (k_scale_vec, v_scale_vec)}` with 1D float32 tensors.
  """
  scales: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
  for layer_idx, k_raw in k_chan_max.items():
    k_max = k_raw.detach().to(device="cpu", dtype=torch.float32).clone()
    v_max = (
        v_chan_max[layer_idx]
        .detach()
        .to(device="cpu", dtype=torch.float32)
        .clone()
    )
    head_dim = int(k_max.shape[0])
    rope_angles = get_full_attention_rope_angles(config, head_dim)
    if rope_angles > 0:
      half = head_dim // 2
      pair_max = torch.maximum(
          k_max[:rope_angles], k_max[half : half + rope_angles]
      )
      k_max[:rope_angles] = pair_max
      k_max[half : half + rope_angles] = pair_max
    k_scale = torch.clamp(k_max / 127.0, min=kv_cache_config.MIN_KV_SCALE)
    v_scale = torch.clamp(v_max / 127.0, min=kv_cache_config.MIN_KV_SCALE)
    scales[int(layer_idx)] = (k_scale, v_scale)
  return scales


def resolve_variant_scales(
    variant: EvalVariantSpec,
    global_layers: Sequence[int],
    *,
    activation_stats: Mapping[str, Mapping[str, Mapping[str, float]]]
    | None = None,
    chan_scales: Mapping[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
    eq_scales: Mapping[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
) -> dict[int, LayerKvScales]:
  """Resolves an `EvalVariantSpec` into per-layer `(k_scale, v_scale)` entries."""
  global_set = set(global_layers)
  if variant.layer_idx is not None:
    if variant.layer_idx not in global_set:
      raise ValueError(
          f"Variant {variant.name!r} targets layer {variant.layer_idx}, which"
          f" is not a global KV layer ({list(global_layers)})."
      )
    target_layers = [variant.layer_idx]
  else:
    target_layers = list(global_layers)

  stat_cache: dict[str, dict[int, tuple[float, float]]] = {}

  def _get_stat_scales(stat_mode: str) -> dict[int, tuple[float, float]]:
    if stat_mode not in stat_cache:
      if activation_stats is None:
        raise ValueError(
            f"Variant {variant.name!r} requires `activation_stats` for mode"
            f" {stat_mode!r}."
        )
      stat_cache[stat_mode] = scales_from_activation_stats(
          activation_stats, stat_mode
      )
    return stat_cache[stat_mode]

  resolved: dict[int, LayerKvScales] = {}
  for layer_idx in target_layers:
    if variant.k_mode == "float":
      sk: KvScale = None
    elif variant.k_mode == "chan":
      if chan_scales is None or layer_idx not in chan_scales:
        raise ValueError(
            f"Variant {variant.name!r} requires per-channel scales for layer"
            f" {layer_idx}."
        )
      sk = chan_scales[layer_idx][0]
    elif variant.k_mode == "eq":
      if eq_scales is None or layer_idx not in eq_scales:
        raise ValueError(
            f"Variant {variant.name!r} requires equalized scales for layer"
            f" {layer_idx}."
        )
      sk = eq_scales[layer_idx][0]
    else:
      sk = _get_stat_scales(variant.k_mode)[layer_idx][0]

    if variant.v_mode == "float":
      sv: KvScale = None
    elif variant.v_mode == "chan":
      if chan_scales is None or layer_idx not in chan_scales:
        raise ValueError(
            f"Variant {variant.name!r} requires per-channel scales for layer"
            f" {layer_idx}."
        )
      sv = chan_scales[layer_idx][1]
    elif variant.v_mode == "eq":
      if eq_scales is None or layer_idx not in eq_scales:
        raise ValueError(
            f"Variant {variant.name!r} requires equalized scales for layer"
            f" {layer_idx}."
        )
      sv = eq_scales[layer_idx][1]
    else:
      sv = _get_stat_scales(variant.v_mode)[layer_idx][1]

    if sk is not None or sv is not None:
      resolved[layer_idx] = (sk, sv)
  return resolved


def fake_quantize_int8(
    tensor: torch.Tensor, scale: float | torch.Tensor
) -> torch.Tensor:
  """Symmetric per-tensor or per-channel INT8 fake quantization.

  Computes `clamp(round(x / scale), -128, 127) * scale` using float32 scale
  arithmetic and half-to-even rounding (`torch.round`), matching
  `int8_cache_write_kernel.cu` with zero_point = 0. When `scale` is a 1D
  per-channel tensor of shape `[D]`, it broadcasts across the trailing head-dim
  axis to emulate per-channel equalization followed by symmetric per-tensor
  INT8 quantization.

  Args:
    tensor: Float tensor to fake-quantize.
    scale: Positive finite float scalar or 1D per-channel float tensor.

  Returns:
    Fake-quantized tensor with the same shape and dtype as `tensor`.
  """
  if isinstance(scale, torch.Tensor):
    scale_f32: float | torch.Tensor = scale.to(
        device=tensor.device, dtype=torch.float32
    )
  else:
    scale_f32 = float(torch.tensor(scale, dtype=torch.float32).item())
  q = torch.clamp(torch.round(tensor.float() / scale_f32), -128.0, 127.0)
  return (q * scale_f32).to(dtype=tensor.dtype)


def _validate_kv_scale_entry(scale: KvScale, name: str) -> KvScale:
  """Validates a scalar, 1D per-channel tensor, or `None` KV scale."""
  if scale is None:
    return None
  if isinstance(scale, torch.Tensor):
    if scale.ndim != 1 or scale.numel() == 0:
      raise ValueError(
          f"{name} tensor scale must be non-empty 1D, got shape"
          f" {tuple(scale.shape)}."
      )
    s_f32 = scale.detach().to(device="cpu", dtype=torch.float32)
    if not bool(torch.isfinite(s_f32).all().item()):
      raise ValueError(f"{name} tensor scale contains non-finite values.")
    if not bool((s_f32 > 0.0).all().item()):
      raise ValueError(f"{name} tensor scale must be strictly positive.")
    return s_f32
  val = kv_cache_config.validate_kv_scale(scale, name)
  return float(torch.tensor(val, dtype=torch.float32).item())


class _EvalDiagnosticsCollector:
  """Collects streaming per-channel KV maxima and top-5 per-token |V|."""

  def __init__(self, global_layers: Sequence[int], config: Any) -> None:
    self.global_layers = list(global_layers)
    self.config = config
    self.k_chan_max: dict[int, torch.Tensor] = {}
    self.v_chan_max: dict[int, torch.Tensor] = {}
    self.top_v_tokens: dict[int, list[dict[str, Any]]] = {
        layer_idx: [] for layer_idx in self.global_layers
    }
    self._chunk_idx: int = 0
    self._chunk: EvalChunk | None = None

  def set_chunk(self, chunk_idx: int, chunk: EvalChunk) -> None:
    self._chunk_idx = chunk_idx
    self._chunk = chunk

  def record(
      self,
      layer_idx: int,
      key_states: torch.Tensor,
      value_states: torch.Tensor,
  ) -> None:
    k_abs = key_states.detach().float().abs()
    v_abs = value_states.detach().float().abs()
    k_cmax = k_abs.amax(dim=(0, 1, 2)).cpu()
    v_cmax = v_abs.amax(dim=(0, 1, 2)).cpu()
    if layer_idx not in self.k_chan_max:
      self.k_chan_max[layer_idx] = k_cmax
      self.v_chan_max[layer_idx] = v_cmax
    else:
      self.k_chan_max[layer_idx] = torch.maximum(
          self.k_chan_max[layer_idx], k_cmax
      )
      self.v_chan_max[layer_idx] = torch.maximum(
          self.v_chan_max[layer_idx], v_cmax
      )

    if self._chunk is not None and v_abs.shape[0] > 0 and v_abs.shape[2] > 0:
      v_tok_cmax = v_abs[0].amax(dim=0)  # [T, D]
      tok_vals, tok_chans = v_tok_cmax.max(dim=-1)  # [T], [T]
      k_top = min(5, int(tok_vals.shape[0]))
      top_vals, top_pos = torch.topk(tok_vals, k=k_top)
      entries = list(self.top_v_tokens[layer_idx])
      for val, pos_idx in zip(top_vals.tolist(), top_pos.tolist()):
        pos_i = int(pos_idx)
        tok_id = (
            int(self._chunk.token_ids[pos_i])
            if pos_i < len(self._chunk.token_ids)
            else -1
        )
        entries.append({
            "chunk": self._chunk.name,
            "chunk_index": self._chunk_idx,
            "position": pos_i,
            "absolute_position": pos_i + self._chunk.position_offset,
            "token_id": tok_id,
            "value": round(float(val), 4),
            "channel": int(tok_chans[pos_i].item()),
        })
      entries.sort(key=lambda e: e["value"], reverse=True)
      self.top_v_tokens[layer_idx] = entries[:5]

  def compute_chan_scales(self) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    return build_per_channel_kv_scales(
        self.k_chan_max, self.v_chan_max, self.config
    )

  @staticmethod
  def _summarize_chan_max(cmax: torch.Tensor) -> dict[str, Any]:
    max_val = float(cmax.max().item())
    median_val = float(cmax.median().item())
    count_gt_2x = int((cmax > 2.0 * median_val).sum().item())
    top_k = min(8, int(cmax.numel()))
    top_vals, top_idx = torch.topk(cmax, k=top_k)
    top8 = [
        {"channel": int(ch), "max_abs": round(float(val), 4)}
        for val, ch in zip(top_vals.tolist(), top_idx.tolist())
    ]
    return {
        "max": round(max_val, 4),
        "median": round(median_val, 4),
        "count_gt_2x_median": count_gt_2x,
        "top8": top8,
    }

  def to_dict(self) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for layer_idx in self.global_layers:
      if layer_idx not in self.k_chan_max:
        continue
      out[str(layer_idx)] = {
          "k_post": self._summarize_chan_max(self.k_chan_max[layer_idx]),
          "v": self._summarize_chan_max(self.v_chan_max[layer_idx]),
          "top5_v_tokens": list(self.top_v_tokens[layer_idx]),
      }
    return out


class _EqualizationStatsCollector:
  """Accumulates streaming per-channel K (pair-norm on rotated pairs) & V max."""

  def __init__(self, global_layers: Sequence[int], config: Any) -> None:
    self.global_layers = list(global_layers)
    self.config = config
    self.k_raw_max: dict[int, torch.Tensor] = {}
    self.v_raw_max: dict[int, torch.Tensor] = {}

  def record(
      self,
      layer_idx: int,
      key_states: torch.Tensor,
      value_states: torch.Tensor,
  ) -> None:
    k_f32 = key_states.detach().float()
    v_f32 = value_states.detach().float()
    head_dim = int(k_f32.shape[-1])
    rope_angles = get_full_attention_rope_angles(self.config, head_dim)
    half = head_dim // 2

    k_cmax = k_f32.abs().amax(dim=(0, 1, 2)).cpu()
    if rope_angles > 0:
      pair_norm = (
          torch.hypot(
              k_f32[..., :rope_angles],
              k_f32[..., half : half + rope_angles],
          )
          .amax(dim=(0, 1, 2))
          .cpu()
      )
      k_cmax[:rope_angles] = pair_norm
      k_cmax[half : half + rope_angles] = pair_norm

    v_cmax = v_f32.abs().amax(dim=(0, 1, 2)).cpu()
    if layer_idx not in self.k_raw_max:
      self.k_raw_max[layer_idx] = k_cmax
      self.v_raw_max[layer_idx] = v_cmax
    else:
      self.k_raw_max[layer_idx] = torch.maximum(
          self.k_raw_max[layer_idx], k_cmax
      )
      self.v_raw_max[layer_idx] = torch.maximum(
          self.v_raw_max[layer_idx], v_cmax
      )


class _ClippingStatsCollector:
  """Tracks per-layer fraction of elements exceeding `m` and max `|x| / m`."""

  def __init__(
      self,
      channel_scales: Mapping[int, tuple[torch.Tensor, torch.Tensor]],
  ) -> None:
    self._m_by_layer: dict[int, tuple[torch.Tensor, torch.Tensor]] = {
        int(layer_idx): (
            m_k.detach().to(device="cpu", dtype=torch.float32),
            m_v.detach().to(device="cpu", dtype=torch.float32),
        )
        for layer_idx, (m_k, m_v) in channel_scales.items()
    }
    self._stats: dict[int, dict[str, list[Any]]] = {
        int(layer_idx): {
            "k_post": [0, 0, 0.0],  # [clipped, total, max_ratio]
            "v": [0, 0, 0.0],
        }
        for layer_idx in channel_scales
    }

  def record(
      self,
      layer_idx: int,
      key_states: torch.Tensor,
      value_states: torch.Tensor,
  ) -> None:
    if layer_idx not in self._m_by_layer:
      return
    m_k, m_v = self._m_by_layer[layer_idx]
    for tensor_key, tensor, m_vec in (
        ("k_post", key_states, m_k),
        ("v", value_states, m_v),
    ):
      m_dev = m_vec.to(device=tensor.device, dtype=torch.float32)
      ratios = tensor.detach().float().abs() / m_dev
      clipped = int((ratios > 1.0).sum().item())
      total = int(ratios.numel())
      max_ratio = float(ratios.max().item()) if total > 0 else 0.0
      acc = self._stats[layer_idx][tensor_key]
      acc[0] += clipped
      acc[1] += total
      if max_ratio > acc[2]:
        acc[2] = max_ratio

  def to_dict(self) -> dict[str, dict[str, dict[str, Any]]]:
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for layer_idx in sorted(self._stats):
      layer_out: dict[str, dict[str, Any]] = {}
      for tensor_key in ("k_post", "v"):
        clipped, total, max_ratio = self._stats[layer_idx][tensor_key]
        layer_out[tensor_key] = {
            "clipped_elements": int(clipped),
            "total_elements": int(total),
            "clip_fraction": float(clipped / total) if total > 0 else 0.0,
            "max_ratio": float(max_ratio),
        }
      out[str(layer_idx)] = layer_out
    return out


def extract_k_norm_weights(
    model: Any, global_layers: Sequence[int]
) -> dict[int, torch.Tensor]:
  """Extracts CPU float32 `k_norm.weight` vectors for global attention layers."""
  text_model = get_text_model(model)
  layers = getattr(text_model, "layers", None)
  if layers is None:
    raise ValueError("Gemma 4 text model is missing `layers`.")
  weights: dict[int, torch.Tensor] = {}
  for layer_idx in global_layers:
    attn = layers[layer_idx].self_attn
    k_norm = getattr(attn, "k_norm", None)
    if k_norm is None or getattr(k_norm, "weight", None) is None:
      raise ValueError(
          f"Global layer {layer_idx} attention is missing `k_norm.weight`."
      )
    weights[int(layer_idx)] = (
        k_norm.weight.detach().to(device="cpu", dtype=torch.float32).clone()
    )
  return weights


def compute_equalization_channel_scales(
    k_raw_max: Mapping[int, torch.Tensor],
    v_raw_max: Mapping[int, torch.Tensor],
    k_norm_weights: Mapping[int, torch.Tensor],
    config: Any,
    *,
    headroom: float = DEFAULT_EQUALIZE_HEADROOM,
) -> tuple[dict[str, dict[str, list[float]]], dict[str, Any]]:
  """Computes headroom-buffered, RMSNorm-bounded equalization scales `m_k`, `m_v`.

  Applies:
    - Rotated pairs `(d, d + D // 2)` for `d < rope_angles` share both raw
      pair-norm maxima and `max(|w_k|)` bounds so Q/K gain folding commutes
      with RoPE.
    - `m <- min(bound, headroom * m_raw)`, where `bound_v = sqrt(D)` and
      `bound_k[d] = max(|w_k|) over channel or pair * sqrt(D)`.
    - Floor: `m >= max(1e-3 * median(m), 127 * MIN_KV_SCALE)`.

  Args:
    k_raw_max: Per-layer 1D tensors of calibrated K channel/pair maxima.
    v_raw_max: Per-layer 1D tensors of calibrated V channel maxima.
    k_norm_weights: Per-layer 1D `k_norm.weight` tensors.
    config: Gemma 4 model or text config.
    headroom: Multiplicative headroom factor (default 1.25).

  Returns:
    Tuple `(channel_scales_json, equalization_meta)` matching the export contract.
  """
  if not math.isfinite(headroom) or headroom <= 0.0:
    raise ValueError(
        f"equalize_headroom must be finite and positive, got {headroom!r}."
    )
  if not k_raw_max or set(k_raw_max) != set(v_raw_max):
    raise ValueError(
        "k_raw_max and v_raw_max must be non-empty with identical layer sets."
    )

  channel_scales: dict[str, dict[str, list[float]]] = {}
  meta_rot = 0
  meta_half = 0
  min_abs = kv_cache_config.MIN_KV_SCALE * 127.0

  for layer_idx in sorted(k_raw_max):
    k_raw = (
        k_raw_max[layer_idx]
        .detach()
        .to(device="cpu", dtype=torch.float32)
        .clone()
    )
    v_raw = (
        v_raw_max[layer_idx]
        .detach()
        .to(device="cpu", dtype=torch.float32)
        .clone()
    )
    w_k = (
        k_norm_weights[layer_idx]
        .detach()
        .to(device="cpu", dtype=torch.float32)
        .abs()
        .clone()
    )
    head_dim = int(k_raw.shape[0])
    if v_raw.shape != (head_dim,) or w_k.shape != (head_dim,):
      raise ValueError(
          f"Layer {layer_idx}: shape mismatch among k_raw {tuple(k_raw.shape)},"
          f" v_raw {tuple(v_raw.shape)}, and k_norm.weight {tuple(w_k.shape)}."
      )
    rope_angles = get_full_attention_rope_angles(config, head_dim)
    half = head_dim // 2
    meta_rot = rope_angles
    meta_half = half
    sqrt_d = math.sqrt(head_dim)

    if rope_angles > 0:
      k_pair = torch.maximum(
          k_raw[:rope_angles], k_raw[half : half + rope_angles]
      )
      k_raw[:rope_angles] = k_pair
      k_raw[half : half + rope_angles] = k_pair

      w_pair = torch.maximum(w_k[:rope_angles], w_k[half : half + rope_angles])
      w_k[:rope_angles] = w_pair
      w_k[half : half + rope_angles] = w_pair

    bound_k = w_k * sqrt_d
    bound_v = torch.full((head_dim,), sqrt_d, dtype=torch.float32)

    m_k = torch.minimum(bound_k, float(headroom) * k_raw)
    m_v = torch.minimum(bound_v, float(headroom) * v_raw)

    k_floor = max(1e-3 * float(m_k.median().item()), min_abs)
    v_floor = max(1e-3 * float(m_v.median().item()), min_abs)
    m_k = torch.clamp(m_k, min=k_floor)
    m_v = torch.clamp(m_v, min=v_floor)

    k_list = [float(x) for x in m_k.tolist()]
    v_list = [float(x) for x in m_v.tolist()]
    for d in range(rope_angles):
      k_list[d + half] = k_list[d]

    channel_scales[str(layer_idx)] = {"k": k_list, "v": v_list}

  eq_meta = {
      "headroom": float(headroom),
      "rotated_channels": int(meta_rot),
      "pair_offset": int(meta_half),
  }
  return channel_scales, eq_meta


def channel_scales_to_tensors(
    channel_scales: Mapping[str, Mapping[str, Sequence[float]]],
) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
  """Converts JSON `channel_scales` into `{layer_idx: (m_k, m_v)}` tensors."""
  tensors: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
  for layer_key, entry in channel_scales.items():
    layer_idx = int(layer_key)
    m_k = torch.tensor(list(entry["k"]), dtype=torch.float32)
    m_v = torch.tensor(list(entry["v"]), dtype=torch.float32)
    tensors[layer_idx] = (m_k, m_v)
  return tensors


def eq_scales_from_channel_scales(
    channel_scales: Mapping[str, Mapping[str, Sequence[float]]],
) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
  """Builds fake-quant per-channel steps `m[d] / 127` from `channel_scales`.

  The step has no floor. The export divides K and V by the saved gain `m` and
  quantizes with `1 / 127`, so a floor on the step would evaluate another
  quantizer than the exported one for a gain below `127 * MIN_KV_SCALE`.
  `compute_equalization_channel_scales` floors the gain itself, once, before it
  is saved.

  Args:
    channel_scales: JSON `channel_scales` table,
      `{layer: {"k": m_k, "v": m_v}}`.

  Returns:
    Mapping `{layer_idx: (k_step, v_step)}` with 1D float32 tensors.
  """
  eq_scales: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
  for layer_idx, (m_k, m_v) in channel_scales_to_tensors(
      channel_scales
  ).items():
    eq_scales[layer_idx] = (m_k / 127.0, m_v / 127.0)
  return eq_scales


class Gemma4KvCalibrationCache(cache_utils.DynamicCache):
  """`DynamicCache` subclass that records and/or fake-quantizes global KV.

  HuggingFace Gemma 4 calls `cache.update(key_states, value_states, layer_idx)`
  with post-RoPE K and post-v_norm V and attends over the returned tensors.
  Intercepting `update()` therefore captures exactly what is cached and
  faithfully reproduces quantize-on-write semantics during evaluation.
  """

  def __init__(
      self,
      config: Any,
      target_layers: Collection[int],
      *,
      collected: dict[int, dict[str, list[torch.Tensor]]] | None = None,
      fake_quant_scales: Mapping[int, LayerKvScales] | None = None,
      diagnostics_collector: _EvalDiagnosticsCollector | None = None,
      equalization_collector: _EqualizationStatsCollector | None = None,
      clipping_collector: _ClippingStatsCollector | None = None,
  ) -> None:
    super().__init__(config=config)
    self.target_layers: frozenset[int] = frozenset(target_layers)
    self.collected = collected
    self.diagnostics_collector = diagnostics_collector
    self.equalization_collector = equalization_collector
    self.clipping_collector = clipping_collector
    self.target_layers_seen: set[int] = set()
    self.quantized_layers_seen: set[int] = set()
    if fake_quant_scales is not None:
      validated: dict[int, LayerKvScales] = {}
      for layer_idx, (scale_k, scale_v) in fake_quant_scales.items():
        sk = _validate_kv_scale_entry(scale_k, f"layer {layer_idx} k_scale")
        sv = _validate_kv_scale_entry(scale_v, f"layer {layer_idx} v_scale")
        if sk is not None or sv is not None:
          validated[int(layer_idx)] = (sk, sv)
      self.fake_quant_scales: dict[int, LayerKvScales] | None = validated
    else:
      self.fake_quant_scales = None

  def update(
      self,
      key_states: torch.Tensor,
      value_states: torch.Tensor,
      layer_idx: int,
      *args: Any,
      **kwargs: Any,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    if layer_idx in self.target_layers:
      self.target_layers_seen.add(int(layer_idx))
    if self.collected is not None and layer_idx in self.target_layers:
      bucket = self.collected[layer_idx]
      bucket["k_post"].append(
          key_states.detach().to(device="cpu", dtype=torch.float32)
      )
      bucket["v"].append(
          value_states.detach().to(device="cpu", dtype=torch.float32)
      )

    if (
        self.equalization_collector is not None
        and layer_idx in self.target_layers
    ):
      self.equalization_collector.record(layer_idx, key_states, value_states)

    if (
        self.diagnostics_collector is not None
        and layer_idx in self.target_layers
    ):
      self.diagnostics_collector.record(layer_idx, key_states, value_states)

    if (
        self.clipping_collector is not None
        and layer_idx in self.target_layers
    ):
      self.clipping_collector.record(layer_idx, key_states, value_states)

    if (
        self.fake_quant_scales is not None
        and layer_idx in self.fake_quant_scales
    ):
      self.quantized_layers_seen.add(int(layer_idx))
      scale_k, scale_v = self.fake_quant_scales[layer_idx]
      if scale_k is not None:
        key_states = fake_quantize_int8(key_states, scale_k)
      if scale_v is not None:
        value_states = fake_quantize_int8(value_states, scale_v)

    return super().update(key_states, value_states, layer_idx, *args, **kwargs)


def rotate_keys_by_offset(
    keys: torch.Tensor,
    rotary_emb: Any,
    offset: int,
    layer_type: str = "full_attention",
) -> torch.Tensor:
  """Rotates post-RoPE keys `[B, H, T, D]` by an additional position `offset`.

  Because RoPE rotations in the same planes compose additively, rotating K
  recorded at position `p` by `offset` produces K at position `p + offset`
  without running a long-sequence forward pass.

  Args:
    keys: Post-RoPE key tensor of shape `[B, H, T, D]`.
    rotary_emb: The model's `Gemma4TextRotaryEmbedding`.
    offset: Non-negative integer position shift.
    layer_type: Layer type key in `rotary_emb` (default `"full_attention"`).

  Returns:
    Rotated key tensor of the same shape and dtype as `keys`.
  """
  if offset < 0:
    raise ValueError(f"Position offset must be non-negative, got {offset}.")
  if offset == 0:
    return keys
  delta_pos = torch.full((1, 1), offset, dtype=torch.long, device=keys.device)
  cos, sin = rotary_emb(keys, delta_pos, layer_type)
  attention_scaling = getattr(rotary_emb, f"{layer_type}_attention_scaling", 1.0)
  if attention_scaling != 1.0:
    cos = cos / attention_scaling
    sin = sin / attention_scaling
  return hf_gemma4.apply_rotary_pos_emb(keys, cos, sin, unsqueeze_dim=1)


def collect_global_kv_tensors(
    model: Any,
    token_id_sequences: Sequence[Sequence[int]],
    *,
    position_offset: int = 0,
    device: torch.device | str | None = None,
    logits_to_keep: int = 1,
    health_tracker: _RunHealthTracker | None = None,
    equalization_collector: _EqualizationStatsCollector | None = None,
) -> tuple[list[int], dict[int, dict[str, list[torch.Tensor]]]]:
  """Runs inference passes and records global-layer post-RoPE K and V tensors."""
  if position_offset < 0:
    raise ValueError(
        f"position_offset must be non-negative, got {position_offset}."
    )
  if not token_id_sequences:
    raise ValueError("token_id_sequences must be non-empty.")

  global_layers = get_global_kv_layer_indices(model.config)
  if device is None:
    device = next(model.parameters()).device
  else:
    device = torch.device(device)

  collected: dict[int, dict[str, list[torch.Tensor]]] = {
      layer_idx: {"k_post": [], "v": []} for layer_idx in global_layers
  }

  tracker = health_tracker or _RunHealthTracker(
      total_forward_tokens=sum(len(seq) for seq in token_id_sequences),
      max_swap_gib=None,
      max_rss_gib=0.0,
  )

  with torch.inference_mode():
    for seq_idx, seq in enumerate(token_id_sequences):
      if not seq:
        continue
      step_t0 = time.time()
      input_ids = torch.tensor([list(seq)], dtype=torch.long, device=device)
      seq_len = input_ids.shape[1]
      position_ids = (
          torch.arange(seq_len, dtype=torch.long, device=device)
          + position_offset
      ).unsqueeze(0)
      cache = Gemma4KvCalibrationCache(
          config=model.config,
          target_layers=global_layers,
          collected=collected,
          equalization_collector=equalization_collector,
      )
      model(
          input_ids=input_ids,
          position_ids=position_ids,
          cache=cache,
          use_cache=True,
          logits_to_keep=logits_to_keep,
      )
      del cache
      step_dt = max(time.time() - step_t0, 1e-9)
      tracker.record_tokens("calibration", seq_len, step_dt)
      mem = tracker.sample_and_check(
          f"calibration sequence {seq_idx + 1}/{len(token_id_sequences)}"
      )
      logging.info(
          "Calibrated sequence %d/%d (%d tokens, offset=%d) in %.2fs"
          " (%.2f tok/s) | total=%d/%d tok (%.2f tok/s, ETA %s) |"
          " VmRSS=%.2f GiB VmHWM=%.2f GiB VmSwap=%.2f GiB",
          seq_idx + 1,
          len(token_id_sequences),
          seq_len,
          position_offset,
          step_dt,
          seq_len / step_dt,
          tracker.completed_tokens,
          tracker.total_forward_tokens,
          tracker.overall_tok_per_s(),
          _format_eta(tracker.eta_seconds()),
          mem.vm_rss_gib,
          mem.vm_hwm_gib,
          mem.vm_swap_gib,
      )

  if not collected[global_layers[0]]["k_post"]:
    raise ValueError("No non-empty token sequences were calibrated.")
  return global_layers, collected


def compute_global_kv_stats(
    collected: Mapping[int, Mapping[str, Sequence[torch.Tensor]]],
    global_layers: Sequence[int],
    rotary_emb: Any,
    position_offsets: Sequence[int] = DEFAULT_POSITION_OFFSETS,
) -> dict[str, dict[str, dict[str, float]]]:
  """Computes per-layer K (across position offsets) and V activation stats."""
  offsets = parse_position_offsets(position_offsets)
  activation_stats: dict[str, dict[str, dict[str, float]]] = {}
  with torch.inference_mode():
    for layer_idx in global_layers:
      bucket = collected[layer_idx]
      k_base = torch.cat(list(bucket["k_post"]), dim=2)
      k_rotated = [
          rotate_keys_by_offset(k_base, rotary_emb, offset)
          for offset in offsets
      ]
      k_stats = dict(calibrate_qsa_kv_int8.compute_tensor_stats(k_rotated))
      del k_rotated, k_base

      v_stats = dict(calibrate_qsa_kv_int8.compute_tensor_stats(bucket["v"]))
      activation_stats[str(layer_idx)] = {
          "k_post": k_stats,
          "v": v_stats,
      }
  return activation_stats


def scales_from_activation_stats(
    activation_stats: Mapping[str, Mapping[str, Mapping[str, float]]],
    stat: str,
) -> dict[int, tuple[float, float]]:
  """Converts `activation_stats` into `{layer_idx: (k_scale, v_scale)}`."""
  if stat not in kv_cache_config.VALID_PERCENTILES:
    raise ValueError(
        f"Unsupported stat {stat!r}; expected one of"
        f" {sorted(kv_cache_config.VALID_PERCENTILES)}."
    )
  if stat == "max":
    stat_key = "max_abs"
  elif stat == "mse":
    stat_key = "mse_opt"
  else:
    stat_key = stat

  scales: dict[int, tuple[float, float]] = {}
  for layer_key, layer_stats in activation_stats.items():
    layer_idx = int(layer_key)
    k_mag = float(layer_stats["k_post"][stat_key])
    v_mag = float(layer_stats["v"][stat_key])
    scale_k = kv_cache_config.validate_kv_scale(
        max(k_mag / 127.0, kv_cache_config.MIN_KV_SCALE),
        f"layer {layer_idx} k_scale",
    )
    scale_v = kv_cache_config.validate_kv_scale(
        max(v_mag / 127.0, kv_cache_config.MIN_KV_SCALE),
        f"layer {layer_idx} v_scale",
    )
    scales[layer_idx] = (scale_k, scale_v)
  return scales


def load_calibration_prompts(
    prompts: str = "builtin",
    mode: str = "high_accuracy",
) -> tuple[Mapping[str, str], bool]:
  """Loads calibration prompts from built-ins, JSON, or plain-text file.

  Args:
    prompts: `'builtin'` (or empty), a `.json` file path, or a plain-text path.
    mode: Built-in prompt set mode (`'fast'`, `'standard'`, `'high_accuracy'`).

  Returns:
    Tuple `(prompt_map, is_plain_text_doc)`.
  """
  if not prompts or prompts.lower() == "builtin":
    return calibrate_qsa_kv_int8.load_prompts("", mode=mode), False
  if prompts.endswith(".json"):
    return calibrate_qsa_kv_int8.load_prompts(prompts, mode=mode), False
  with open(prompts, "r", encoding="utf-8") as f:
    text = f.read()
  if not text.strip():
    raise ValueError(f"Calibration prompt file {prompts!r} is empty.")
  return {os.path.basename(prompts): text}, True


def tokenize_calibration_prompts(
    prompts: Mapping[str, str],
    tokenizer: Any,
    max_tokens_per_prompt: int = 2048,
    *,
    chunk_long_docs: bool = False,
    max_calibration_tokens: int = 0,
) -> list[tuple[str, list[int]]]:
  """Tokenizes calibration prompts, capping per-prompt and total token count."""
  if max_tokens_per_prompt < 2:
    raise ValueError(
        f"max_tokens_per_prompt must be >= 2, got {max_tokens_per_prompt}."
    )
  if max_calibration_tokens < 0:
    raise ValueError(
        f"max_calibration_tokens must be >= 0, got {max_calibration_tokens}."
    )
  remaining = max_calibration_tokens if max_calibration_tokens > 0 else None
  sequences: list[tuple[str, list[int]]] = []
  for name, text in prompts.items():
    if remaining is not None and remaining <= 0:
      break
    if chunk_long_docs:
      ids = tokenizer.encode(text, add_special_tokens=False)
      for idx, start in enumerate(range(0, len(ids), max_tokens_per_prompt)):
        if remaining is not None and remaining <= 0:
          break
        chunk = ids[start : start + max_tokens_per_prompt]
        if remaining is not None and len(chunk) > remaining:
          chunk = chunk[:remaining]
        if chunk:
          sequences.append((f"{name}[{idx}]", chunk))
          if remaining is not None:
            remaining -= len(chunk)
    else:
      ids = tokenizer.encode(text, add_special_tokens=True)[
          :max_tokens_per_prompt
      ]
      if remaining is not None and len(ids) > remaining:
        ids = ids[:remaining]
      if ids:
        sequences.append((name, ids))
        if remaining is not None:
          remaining -= len(ids)
  if not sequences:
    raise ValueError("Calibration prompts produced zero tokens.")
  return sequences


def tokenize_calibration_text_chunks(
    text_path: str,
    tokenizer: Any,
    *,
    max_tokens_per_chunk: int = 1024,
    max_tokens: int = 0,
    bos_token_id: int | None = None,
) -> list[tuple[str, list[int]]]:
  """Builds BOS-prefixed calibration chunks from the start of a text file."""
  if max_tokens_per_chunk < 2:
    raise ValueError(
        f"max_tokens_per_chunk must be >= 2, got {max_tokens_per_chunk}."
    )
  if max_tokens < 0:
    raise ValueError(f"max_tokens must be >= 0, got {max_tokens}.")
  resolved_bos_id = (
      bos_token_id
      if bos_token_id is not None
      else getattr(tokenizer, "bos_token_id", None)
  )
  if resolved_bos_id is None:
    raise ValueError(
        "--calibration_text requires tokenizer.bos_token_id or"
        " config.bos_token_id to prepend BOS to each chunk."
    )
  with open(text_path, "r", encoding="utf-8") as f:
    text = f.read()
  if not text.strip():
    raise ValueError(f"Calibration text file {text_path!r} is empty.")
  ids = list(tokenizer.encode(text, add_special_tokens=False))
  if not ids:
    raise ValueError(f"Calibration text file {text_path!r} produced 0 tokens.")

  name = os.path.basename(text_path)
  sequences: list[tuple[str, list[int]]] = []
  pos = 0
  chunk_idx = 0
  remaining = max_tokens if max_tokens > 0 else None
  while pos < len(ids):
    if remaining is not None and remaining < 2:
      break
    chunk_limit = (
        min(max_tokens_per_chunk, remaining)
        if remaining is not None
        else max_tokens_per_chunk
    )
    if ids[pos] == resolved_bos_id:
      piece = list(ids[pos : pos + chunk_limit])
      pos += len(piece)
    else:
      text_take = chunk_limit - 1
      piece = [resolved_bos_id] + list(ids[pos : pos + text_take])
      pos += len(piece) - 1
    if len(piece) >= 2:
      sequences.append((f"{name}[{chunk_idx}]", piece))
      chunk_idx += 1
      if remaining is not None:
        remaining -= len(piece)
  if not sequences:
    raise ValueError(
        f"Calibration text file {text_path!r} produced zero chunks."
    )
  return sequences


def load_eval_texts(eval_prompts_path: str) -> Mapping[str, str]:
  """Loads held-out evaluation text from a plain-text or JSON file."""
  if not eval_prompts_path:
    raise ValueError("--eval_prompts must be set when --eval is enabled.")
  if eval_prompts_path.endswith(".json"):
    return calibrate_qsa_kv_int8.load_prompts(eval_prompts_path)
  with open(eval_prompts_path, "r", encoding="utf-8") as f:
    text = f.read()
  if not text.strip():
    raise ValueError(f"Evaluation text file {eval_prompts_path!r} is empty.")
  return {os.path.basename(eval_prompts_path): text}


def _parse_activation_stats_table(
    raw_stats: Any, *, path: str, field_name: str
) -> dict[str, dict[str, dict[str, float]]]:
  """Validates and normalizes an activation_stats / raw_activation_stats table.

  Every required statistic must be a finite, non-negative magnitude, which is
  what the loader of the export requires of the statistic that it reads.
  `scales_from_activation_stats` would turn a negative one into the smallest
  step and score it.

  Args:
    raw_stats: The table as loaded from JSON.
    path: The JSON file, for error messages.
    field_name: The key of the table in the JSON, for error messages.

  Returns:
    The table as `{layer: {"k_post" or "v": {statistic: value}}}`.

  Raises:
    ValueError: If the table is missing, incomplete, or holds a statistic that
      is no magnitude.
  """
  if not isinstance(raw_stats, Mapping) or not raw_stats:
    raise ValueError(
        f"Calibration JSON {path!r} is missing non-empty {field_name!r}."
    )
  required_keys = ("max_abs", "p99_9", "p99_99", "mse_opt")
  activation_stats: dict[str, dict[str, dict[str, float]]] = {}
  for layer_key, layer_val in raw_stats.items():
    layer_idx = int(layer_key)
    if not isinstance(layer_val, Mapping):
      raise ValueError(
          f"Invalid {field_name} entry for layer {layer_idx} in {path!r}."
      )
    layer_dict: dict[str, dict[str, float]] = {}
    for tensor_key in ("k_post", "v"):
      tensor_stats = layer_val.get(tensor_key)
      if not isinstance(tensor_stats, Mapping):
        raise ValueError(
            f"Layer {layer_idx} in {path!r} is missing {tensor_key!r} stats."
        )
      for stat_key in required_keys:
        if stat_key not in tensor_stats:
          raise ValueError(
              f"Layer {layer_idx} {tensor_key!r} in {path!r} is missing"
              f" {stat_key!r}."
          )
        value = float(tensor_stats[stat_key])
        if not math.isfinite(value) or value < 0.0:
          raise ValueError(
              f"Layer {layer_idx} {tensor_key!r} {stat_key!r} in {path!r} is"
              f" {value!r}; a magnitude must be finite and non-negative."
          )
      layer_dict[tensor_key] = {
          str(k): float(v) for k, v in tensor_stats.items()
      }
    activation_stats[str(layer_idx)] = layer_dict
  return activation_stats


def load_calibration_stats_from_json(
    path: str,
) -> tuple[dict[str, dict[str, dict[str, float]]], dict[str, Any]]:
  """Loads and validates `activation_stats` from a calibration JSON file."""
  with open(path, "r", encoding="utf-8") as f:
    payload = json.load(f)
  if not isinstance(payload, dict):
    raise ValueError(
        f"Calibration JSON {path!r} must contain a JSON object, got"
        f" {type(payload).__name__}."
    )
  activation_stats = _parse_activation_stats_table(
      payload.get("activation_stats"),
      path=path,
      field_name="activation_stats",
  )
  return activation_stats, payload


def load_calibration_from_json(
    path: str,
) -> tuple[
    dict[str, dict[str, dict[str, float]]] | None,
    dict[str, dict[str, list[float]]] | None,
    dict[str, Any],
]:
  """Loads legacy (`activation_stats`) or equalized (`channel_scales`) JSON.

  `raw_activation_stats` is read from an equalized file alone, which keeps the
  table for comparison. No export reads that table. For a file without
  `activation_stats` an export takes the `scales` pairs as they are, so the raw
  table of a file without `channel_scales` must not be scored in place of
  `activation_stats`.

  Args:
    path: The calibration JSON.

  Returns:
    `(activation_stats, channel_scales, payload)`. For an equalized file
    `activation_stats` is the raw table, or `None` when the file has none. For
    a plain file `channel_scales` is `None`.

  Raises:
    ValueError: If the file has neither `activation_stats` nor
      `channel_scales`, has the raw table without `channel_scales`, or holds an
      invalid entry.
  """
  with open(path, "r", encoding="utf-8") as f:
    payload = json.load(f)
  if not isinstance(payload, dict):
    raise ValueError(
        f"Calibration JSON {path!r} must contain a JSON object, got"
        f" {type(payload).__name__}."
    )

  channel_scales: dict[str, dict[str, list[float]]] | None = None
  raw_cs = payload.get("channel_scales")
  if raw_cs is not None:
    if not isinstance(raw_cs, Mapping) or not raw_cs:
      raise ValueError(
          f"Calibration JSON {path!r} has invalid 'channel_scales'."
      )
    channel_scales = {}
    for layer_key, entry in raw_cs.items():
      layer_idx = int(layer_key)
      if not isinstance(entry, Mapping) or "k" not in entry or "v" not in entry:
        raise ValueError(
            f"Calibration JSON {path!r} channel_scales[{layer_idx}] must"
            " contain 'k' and 'v'."
        )
      k_vals = [float(x) for x in entry["k"]]
      v_vals = [float(x) for x in entry["v"]]
      if not k_vals or len(k_vals) != len(v_vals):
        raise ValueError(
            f"Calibration JSON {path!r} channel_scales[{layer_idx}] must have"
            " non-empty equal-length 'k' and 'v'."
        )
      if any(not math.isfinite(x) or x <= 0.0 for x in (*k_vals, *v_vals)):
        raise ValueError(
            f"Calibration JSON {path!r} channel_scales[{layer_idx}] must"
            " contain finite positive floats."
        )
      channel_scales[str(layer_idx)] = {"k": k_vals, "v": v_vals}

  activation_stats: dict[str, dict[str, dict[str, float]]] | None = None
  if "activation_stats" in payload and payload["activation_stats"] is not None:
    activation_stats = _parse_activation_stats_table(
        payload["activation_stats"],
        path=path,
        field_name="activation_stats",
    )
  elif (
      "raw_activation_stats" in payload
      and payload["raw_activation_stats"] is not None
  ):
    if channel_scales is None:
      raise ValueError(
          f"Calibration JSON {path!r} has 'raw_activation_stats' without"
          " 'channel_scales'. An equalized file keeps the raw table for"
          " comparison, and no export reads it, so it cannot stand in for"
          " 'activation_stats'."
      )
    activation_stats = _parse_activation_stats_table(
        payload["raw_activation_stats"],
        path=path,
        field_name="raw_activation_stats",
    )

  if activation_stats is None and channel_scales is None:
    raise ValueError(
        f"Calibration JSON {path!r} is missing both 'activation_stats' and"
        " 'channel_scales'."
    )
  return activation_stats, channel_scales, payload


def validate_model_for_export(
    config: Any, global_layers: Sequence[int]
) -> None:
  """Raises if no export can store the KV caches of `global_layers` as INT8.

  The export refuses some models whatever the scales are, such as a model with
  KV-shared layers. A calibration of such a model would write a file that no
  export accepts. This runs `kv_cache_quant.validate_kv_cache_quant`, the
  validation of the export, with a placeholder scale for each layer.

  Args:
    config: Gemma 4 model or text config.
    global_layers: The layers that a calibration writes scales for.

  Raises:
    ValueError: If the export would refuse scales for these layers.
  """
  placeholder = {
      int(layer): (1.0 / 127.0, 1.0 / 127.0) for layer in global_layers
  }
  try:
    kv_cache_quant.validate_kv_cache_quant(get_text_config(config), placeholder)
  except ValueError as e:
    raise ValueError(
        "No export can store the KV caches of this model as INT8, so there is"
        f" nothing to calibrate: {e}"
    ) from e


def validate_calibration_json_for_export(
    calibration_json: str, config: Any, *, percentile: str
) -> None:
  """Raises if an export with this `--kv_percentile` would refuse the file.

  The evaluation needs less of a calibration file than the export does. A gain
  vector of one element broadcasts over a head and scores, and a statistic too
  large for a float32 scale is found only when it is scored. This runs
  `kv_cache_quant.resolve_kv_cache_quant`, the function that an export with
  `--kv_scales_json` calls, so a file is scored only when the export accepts
  it.

  Args:
    calibration_json: Path to the plain or equalized calibration JSON.
    config: Gemma 4 model or text config.
    percentile: The `--kv_percentile` that the export would read the file with.

  Raises:
    ValueError: If the export would refuse the file.
  """
  export_flags = types.SimpleNamespace(
      extra_kwargs={
          kv_cache_quant.KV_SCALES_JSON: calibration_json,
          kv_cache_quant.KV_PERCENTILE: percentile,
      }
  )
  try:
    kv_cache_quant.resolve_kv_cache_quant(export_flags, get_text_config(config))
  except ValueError as e:
    raise ValueError(
        f"--load_calibration_json={calibration_json!r} is not a file that an"
        f" export with --{kv_cache_quant.KV_SCALES_JSON} accepts: {e}"
    ) from e


def _ensure_chat_template(tokenizer: Any, model_path: str) -> None:
  """Populates `tokenizer.chat_template` from checkpoint files if absent."""
  if getattr(tokenizer, "chat_template", None):
    return
  if not model_path or not os.path.isdir(model_path):
    return
  jinja_path = os.path.join(model_path, "chat_template.jinja")
  if os.path.isfile(jinja_path):
    with open(jinja_path, "r", encoding="utf-8") as f:
      content = f.read()
    if content.strip():
      tokenizer.chat_template = content
      return
  json_path = os.path.join(model_path, "chat_template.json")
  if os.path.isfile(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
      data = json.load(f)
    if isinstance(data, Mapping) and data.get("chat_template"):
      tokenizer.chat_template = str(data["chat_template"])


def _encode_chat_user_prefix(
    tokenizer: Any,
    user_content: str,
    *,
    bos_token_id: int | None = None,
) -> list[int]:
  """Renders a single-turn user prompt with generation prompt into token IDs."""
  if not getattr(tokenizer, "chat_template", None):
    raise ValueError(
        "--eval_tasks requires a tokenizer with `chat_template` configured."
    )
  messages = [{"role": "user", "content": user_content}]
  try:
    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
  except TypeError:
    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
  if not isinstance(rendered, str):
    ids = [int(x) for x in rendered]
  else:
    ids = [int(x) for x in tokenizer.encode(rendered, add_special_tokens=False)]
  if bos_token_id is not None and (not ids or ids[0] != bos_token_id):
    ids = [int(bos_token_id)] + ids
  return ids


def _assign_shifted_offsets(
    raw_chunks: Sequence[tuple[str, tuple[int, ...], str, int]],
    *,
    shift_offset: int,
    shifted_fraction: float,
) -> list[EvalChunk]:
  """Assigns offset 0 or `shift_offset` to every chunk, by scored coverage.

  The shifted chunks are the shortest run at the end of `raw_chunks` whose
  scored positions reach `ceil(shifted_fraction * total scored positions)`, so
  the shifted share of the scores is at least `shifted_fraction`. Every chunk
  is returned exactly once and is never split: one chunk is shifted as a whole
  for any positive fraction, and `shifted_fraction=1.0` shifts every chunk.

  Args:
    raw_chunks: `(name, token_ids, task, score_start)` of each chunk, in order.
    shift_offset: RoPE position offset of the shifted chunks.
    shifted_fraction: Share of the scored positions to shift, in `[0, 1]`.

  Returns:
    One `EvalChunk` per entry of `raw_chunks`, in the same order.
  """
  num_shifted = 0
  if shift_offset != 0 and shifted_fraction > 0.0:
    if shifted_fraction >= 1.0:
      num_shifted = len(raw_chunks)
    else:
      scored_counts = [
          max(len(ids) - 1 - score_start, 0)
          for _, ids, _, score_start in raw_chunks
      ]
      target_scored = math.ceil(sum(scored_counts) * shifted_fraction)
      shifted_scored = 0
      for scored in reversed(scored_counts):
        if shifted_scored >= target_scored:
          break
        num_shifted += 1
        shifted_scored += scored
  split_idx = len(raw_chunks) - num_shifted
  return [
      EvalChunk(
          name=name,
          token_ids=ids,
          position_offset=0 if idx < split_idx else shift_offset,
          task=task,
          score_start=score_start,
      )
      for idx, (name, ids, task, score_start) in enumerate(raw_chunks)
  ]


def build_task_eval_chunks(
    eval_texts: Mapping[str, str],
    tokenizer: Any,
    *,
    tasks: Sequence[str] = VALID_EVAL_TASKS,
    max_tokens_per_chunk: int = 1024,
    start_token: int = 0,
    max_total_tokens: int = 0,
    shift_offset: int = 63488,
    shifted_fraction: float = 0.25,
    bos_token_id: int | None = None,
    continue_context_tokens: int = CONTINUE_CONTEXT_TOKENS,
) -> list[EvalChunk]:
  """Builds alternating chat-formatted teacher-forced `continue` / `copy` chunks."""
  resolved_tasks = parse_eval_tasks(tasks)
  if not resolved_tasks:
    raise ValueError("tasks must be non-empty.")
  if max_tokens_per_chunk < 4:
    raise ValueError(
        f"max_tokens_per_chunk must be >= 4, got {max_tokens_per_chunk}."
    )
  if start_token < 0:
    raise ValueError(f"start_token must be >= 0, got {start_token}.")
  if max_total_tokens < 0:
    raise ValueError(f"max_total_tokens must be >= 0, got {max_total_tokens}.")
  if shift_offset < 0:
    raise ValueError(f"shift_offset must be >= 0, got {shift_offset}.")
  if not 0.0 <= shifted_fraction <= 1.0:
    raise ValueError(
        f"shifted_fraction must be in [0, 1], got {shifted_fraction}."
    )

  resolved_bos_id = (
      bos_token_id
      if bos_token_id is not None
      else getattr(tokenizer, "bos_token_id", None)
  )
  # Validate template upfront and measure fixed per-task prompt overhead.
  continue_overhead = len(
      _encode_chat_user_prefix(
          tokenizer, _CONTINUE_INSTRUCTION, bos_token_id=resolved_bos_id
      )
  )
  copy_overhead = len(
      _encode_chat_user_prefix(
          tokenizer, _COPY_INSTRUCTION, bos_token_id=resolved_bos_id
      )
  )

  doc_ids: list[int] = []
  for text in eval_texts.values():
    doc_ids.extend(int(x) for x in tokenizer.encode(text, add_special_tokens=False))
  if start_token >= len(doc_ids):
    raise ValueError(
        f"--eval_start_token={start_token} >= available document tokens"
        f" ({len(doc_ids)})."
    )
  doc_ids = doc_ids[start_token:]

  raw_chunks: list[tuple[str, tuple[int, ...], str, int]] = []
  pos = 0
  chunk_idx = 0
  budget_remaining = max_total_tokens if max_total_tokens > 0 else None

  while pos < len(doc_ids):
    task = resolved_tasks[chunk_idx % len(resolved_tasks)]
    overhead = continue_overhead if task == "continue" else copy_overhead
    if (
        raw_chunks
        and budget_remaining is not None
        and budget_remaining < max(overhead + 2, max_tokens_per_chunk // 2)
    ):
      # Avoid emitting a tiny runt tail chunk from slight copy-chunk padding
      # leftovers; a runt tail steals a shifted slot without contributing full
      # model-turn positions.
      break
    chunk_limit = (
        min(max_tokens_per_chunk, budget_remaining)
        if budget_remaining is not None
        else max_tokens_per_chunk
    )
    avail = chunk_limit - overhead
    if avail < 2:
      break

    if task == "continue":
      target_a = (
          continue_context_tokens
          if avail >= continue_context_tokens + 2
          else max(1, (avail * 2) // 5)
      )
      a_len = min(target_a, len(doc_ids) - pos - 1)
      if a_len < 1:
        break
      prefix_ids: list[int] = []
      while a_len >= 1:
        a_text = tokenizer.decode(
            doc_ids[pos : pos + a_len], skip_special_tokens=False
        ).strip()
        if not a_text:
          break
        prefix_ids = _encode_chat_user_prefix(
            tokenizer,
            f"{_CONTINUE_INSTRUCTION}{a_text}",
            bos_token_id=resolved_bos_id,
        )
        b_budget = chunk_limit - len(prefix_ids)
        if b_budget >= 1:
          break
        a_len -= max(1, 1 - b_budget)
      b_budget = chunk_limit - len(prefix_ids)
      if a_len < 1 or not prefix_ids or b_budget < 1:
        break
      b_ids = doc_ids[pos + a_len : pos + a_len + b_budget]
      if not b_ids:
        break
      piece = tuple(prefix_ids) + tuple(b_ids)
      score_start = len(prefix_ids) - 1
      pos += a_len + len(b_ids)
    else:
      # `copy`: choose A as long as fits twice (user turn + verbatim model turn).
      a_len = min(avail // 2, len(doc_ids) - pos)
      if a_len < 1:
        break
      prefix_ids = []
      response_ids: list[int] = []
      while a_len >= 1:
        a_text = tokenizer.decode(
            doc_ids[pos : pos + a_len], skip_special_tokens=False
        ).strip()
        if not a_text:
          break
        prefix_ids = _encode_chat_user_prefix(
            tokenizer,
            f"{_COPY_INSTRUCTION}{a_text}",
            bos_token_id=resolved_bos_id,
        )
        response_ids = [
            int(x) for x in tokenizer.encode(a_text, add_special_tokens=False)
        ]
        total_len = len(prefix_ids) + len(response_ids)
        if response_ids and total_len <= chunk_limit:
          break
        excess = max(1, total_len - chunk_limit)
        a_len -= max(1, (excess + 1) // 2)
      if (
          a_len < 1
          or not prefix_ids
          or not response_ids
          or len(prefix_ids) + len(response_ids) > chunk_limit
      ):
        break
      piece = tuple(prefix_ids) + tuple(response_ids)
      score_start = len(prefix_ids) - 1
      pos += a_len

    raw_chunks.append((f"{task}[{chunk_idx}]", piece, task, score_start))
    chunk_idx += 1
    if budget_remaining is not None:
      budget_remaining -= len(piece)

  if not raw_chunks:
    raise ValueError(
        f"Evaluation tasks {list(resolved_tasks)} produced zero valid chunks."
    )
  return _assign_shifted_offsets(
      raw_chunks,
      shift_offset=shift_offset,
      shifted_fraction=shifted_fraction,
  )


def build_eval_chunks(
    eval_texts: Mapping[str, str],
    tokenizer: Any,
    *,
    max_tokens_per_chunk: int = 2048,
    start_token: int = 0,
    max_total_tokens: int = 0,
    shift_offset: int = 32768,
    shifted_fraction: float = 0.25,
    prepend_bos: bool = True,
    bos_token_id: int | None = None,
) -> list[EvalChunk]:
  """Tokenizes and chunks held-out text, optionally prepending BOS per chunk."""
  if max_tokens_per_chunk < 2:
    raise ValueError(
        f"max_tokens_per_chunk must be >= 2, got {max_tokens_per_chunk}."
    )
  if start_token < 0:
    raise ValueError(f"start_token must be >= 0, got {start_token}.")
  if max_total_tokens < 0:
    raise ValueError(f"max_total_tokens must be >= 0, got {max_total_tokens}.")
  if shift_offset < 0:
    raise ValueError(f"shift_offset must be >= 0, got {shift_offset}.")
  if not 0.0 <= shifted_fraction <= 1.0:
    raise ValueError(
        f"shifted_fraction must be in [0, 1], got {shifted_fraction}."
    )

  resolved_bos_id: int | None = None
  if prepend_bos:
    resolved_bos_id = (
        bos_token_id
        if bos_token_id is not None
        else getattr(tokenizer, "bos_token_id", None)
    )
    if resolved_bos_id is None:
      raise ValueError(
          "--eval_prepend_bos is true, but neither bos_token_id nor"
          " tokenizer.bos_token_id is defined."
      )

  raw_chunks: list[tuple[str, tuple[int, ...]]] = []
  skip_remaining = start_token
  budget_remaining = max_total_tokens if max_total_tokens > 0 else None

  for name, text in eval_texts.items():
    if budget_remaining is not None and budget_remaining < 2:
      break
    ids = tokenizer.encode(text, add_special_tokens=False)
    if skip_remaining > 0:
      if len(ids) <= skip_remaining:
        skip_remaining -= len(ids)
        continue
      ids = ids[skip_remaining:]
      skip_remaining = 0

    pos = 0
    chunk_idx = 0
    while pos < len(ids):
      if budget_remaining is not None and budget_remaining < 2:
        break
      chunk_limit = (
          min(max_tokens_per_chunk, budget_remaining)
          if budget_remaining is not None
          else max_tokens_per_chunk
      )
      if prepend_bos:
        assert resolved_bos_id is not None
        if ids[pos] == resolved_bos_id:
          piece = list(ids[pos : pos + chunk_limit])
          pos += len(piece)
        else:
          text_take = chunk_limit - 1
          piece = [resolved_bos_id] + list(ids[pos : pos + text_take])
          pos += len(piece) - 1
      else:
        piece = list(ids[pos : pos + chunk_limit])
        pos += len(piece)

      if len(piece) >= 2:
        raw_chunks.append((f"{name}[{chunk_idx}]", tuple(piece)))
        chunk_idx += 1
        if budget_remaining is not None:
          budget_remaining -= len(piece)

  if not raw_chunks:
    raise ValueError(
        "Evaluation prompts produced no chunks of at least 2 tokens."
    )

  return _assign_shifted_offsets(
      [(name, ids, "raw", 0) for name, ids in raw_chunks],
      shift_offset=shift_offset,
      shifted_fraction=shifted_fraction,
  )


def validate_eval_sample_sizes(
    eval_chunks: Sequence[EvalChunk],
    *,
    min_eval_positions: int = DEFAULT_MIN_EVAL_POSITIONS,
    min_shifted_positions: int = DEFAULT_MIN_SHIFTED_POSITIONS,
    required_tasks: Sequence[str] = (),
) -> tuple[int, int]:
  """Validates eval chunk position counts against minimum sample-size gates."""
  if min_eval_positions < 0:
    raise ValueError(
        f"min_eval_positions must be >= 0, got {min_eval_positions}."
    )
  if min_shifted_positions < 0:
    raise ValueError(
        f"min_shifted_positions must be >= 0, got {min_shifted_positions}."
    )
  if required_tasks:
    scored_by_task: dict[str, int] = {}
    for c in eval_chunks:
      scored_by_task[c.task] = scored_by_task.get(c.task, 0) + c.scored_positions
    missing_tasks = [
        t for t in required_tasks if scored_by_task.get(t, 0) <= 0
    ]
    if missing_tasks:
      raise ValueError(
          f"Evaluation chunks have zero scored positions for requested"
          f" --eval_tasks {missing_tasks} (observed task counts:"
          f" {scored_by_task}); increase --eval_max_tokens or"
          " --max_tokens_per_prompt."
      )
  total_positions = sum(c.scored_positions for c in eval_chunks)
  shifted_positions = sum(
      c.scored_positions for c in eval_chunks if c.position_offset > 0
  )
  if total_positions < min_eval_positions:
    raise ValueError(
        f"Evaluation chunks hold only {total_positions} positions, below"
        f" --min_eval_positions={min_eval_positions}."
    )
  if shifted_positions < min_shifted_positions:
    raise ValueError(
        f"Evaluation chunks hold only {shifted_positions} shifted positions,"
        f" below --min_shifted_positions={min_shifted_positions}."
    )
  return total_positions, shifted_positions


def _accumulate_chunk_metrics(
    logits_float: torch.Tensor,
    logits_quant: torch.Tensor,
    targets: torch.Tensor,
    *,
    chunk_tokens: int = _EVAL_LOGIT_CHUNK_TOKENS,
) -> tuple[int, float, int, float, float]:
  """Computes KL(float || int8), top-1 matches, and NLLs in float64 slices."""
  num_tokens = int(targets.shape[0])
  kl_sum = 0.0
  top1_matches = 0
  float_nll_sum = 0.0
  quant_nll_sum = 0.0

  for start in range(0, num_tokens, chunk_tokens):
    end = min(start + chunk_tokens, num_tokens)
    lf = logits_float[start:end].double()
    lq = logits_quant[start:end].double()
    tgt = targets[start:end]

    log_p = F.log_softmax(lf, dim=-1)
    log_q = F.log_softmax(lq, dim=-1)
    kl = (log_p.exp() * (log_p - log_q)).sum(dim=-1)
    kl = torch.clamp(kl, min=0.0)

    kl_sum += float(kl.sum().item())
    top1_matches += int((lf.argmax(dim=-1) == lq.argmax(dim=-1)).sum().item())
    float_nll_sum += float(
        (-log_p.gather(dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1))
        .sum()
        .item()
    )
    quant_nll_sum += float(
        (-log_q.gather(dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1))
        .sum()
        .item()
    )
    del lf, lq, log_p, log_q, kl

  return num_tokens, kl_sum, top1_matches, float_nll_sum, quant_nll_sum


@dataclasses.dataclass(frozen=True)
class EvalRunReport:
  """Full fake-quantization evaluation output including variants & diagnostics."""

  stats: dict[str, dict[str, EvalMetrics]]
  variants: dict[str, dict[str, EvalMetrics]]
  float_nll: dict[str, float]
  diagnostics: dict[str, dict[str, Any]]
  chan_scales: dict[int, tuple[torch.Tensor, torch.Tensor]]
  user_turn_stats: dict[str, EvalMetrics] = dataclasses.field(
      default_factory=dict
  )
  user_turn_variants: dict[str, EvalMetrics] = dataclasses.field(
      default_factory=dict
  )
  stats_by_task: dict[str, dict[str, EvalMetrics]] = dataclasses.field(
      default_factory=dict
  )
  variants_by_task: dict[str, dict[str, EvalMetrics]] = dataclasses.field(
      default_factory=dict
  )
  float_nll_by_task: dict[str, float] = dataclasses.field(default_factory=dict)
  clipping: dict[str, dict[str, dict[str, Any]]] = dataclasses.field(
      default_factory=dict
  )
  copy_sanity: dict[str, Any] | None = None


def _compute_float_nll_sum(
    logits_float: torch.Tensor,
    targets: torch.Tensor,
    *,
    chunk_tokens: int = _EVAL_LOGIT_CHUNK_TOKENS,
) -> float:
  """Computes teacher-forced float baseline NLL sum in float64 slices."""
  num_tokens = int(targets.shape[0])
  nll_sum = 0.0
  for start in range(0, num_tokens, chunk_tokens):
    end = min(start + chunk_tokens, num_tokens)
    lf = logits_float[start:end].double()
    tgt = targets[start:end]
    log_p = F.log_softmax(lf, dim=-1)
    nll_sum += float(
        (-log_p.gather(dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1))
        .sum()
        .item()
    )
    del lf, log_p
  return nll_sum


def evaluate_fake_quant_detailed(
    model: Any,
    eval_chunks: Sequence[EvalChunk],
    candidate_scales: Mapping[str, Mapping[int, LayerKvScales] | None],
    *,
    variant_specs: Sequence[EvalVariantSpec] = (),
    activation_stats: Mapping[str, Mapping[str, Mapping[str, float]]]
    | None = None,
    eq_scales: Mapping[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
    eq_channel_scales: Mapping[int, tuple[torch.Tensor, torch.Tensor]]
    | None = None,
    global_layers: Sequence[int] | None = None,
    device: torch.device | str | None = None,
    min_eval_positions: int = 0,
    min_shifted_positions: int = 0,
    health_tracker: _RunHealthTracker | None = None,
) -> EvalRunReport:
  """Evaluates candidate stats and diagnostic variants against float baseline.

  When no variant uses `chan`, processes one chunk at a time so peak logits
  memory stays bounded by two single-chunk logit tensors. When any variant uses
  `chan`, runs all chunks' float passes first (caching their logits and
  collecting per-channel maxima across all chunks), derives the `chan` scales,
  and then runs all quantized passes chunk-by-chunk while freeing cached float
  logits as each chunk finishes.

  Args:
    model: Gemma 4 causal LM or conditional generation model.
    eval_chunks: Evaluation token chunks with optional `position_offset`.
    candidate_scales: Mapping `{stat_name: {layer_idx: (k_scale, v_scale)}}`
      (or `None` to evaluate with fake quantization disabled).
    variant_specs: Optional diagnostic `EvalVariantSpec` entries.
    activation_stats: Calibration activation stats (required if any variant uses
      per-tensor stat modes such as `max`/`mse`/`p99_99`/`p99_9`).
    global_layers: Global KV layer indices (inferred from config if omitted).
    device: Execution device (inferred from model parameters if omitted).
    min_eval_positions: Minimum total evaluated positions required to start.
    min_shifted_positions: Minimum shifted positions required to start.
    health_tracker: Optional shared run-health tracker for throughput/guards.

  Returns:
    `EvalRunReport` containing per-stat metrics, per-variant metrics, float NLL
    splits, per-layer KV channel/token diagnostics, and per-channel scales.
  """
  if not eval_chunks:
    raise ValueError("eval_chunks must be non-empty.")
  if not candidate_scales and not variant_specs:
    raise ValueError(
        "At least one of candidate_scales or variant_specs must be non-empty."
    )
  validate_eval_sample_sizes(
      eval_chunks,
      min_eval_positions=min_eval_positions,
      min_shifted_positions=min_shifted_positions,
  )

  resolved_layers = (
      list(global_layers)
      if global_layers is not None
      else get_global_kv_layer_indices(model.config)
  )
  for variant in variant_specs:
    if (
        variant.layer_idx is not None
        and variant.layer_idx not in set(resolved_layers)
    ):
      raise ValueError(
          f"Variant {variant.name!r} targets layer {variant.layer_idx}, which"
          f" is not a global KV layer ({resolved_layers})."
      )

  if device is None:
    resolved_device = next(model.parameters()).device
  else:
    resolved_device = torch.device(device)

  needs_two_phase = any(v.uses_chan for v in variant_specs)
  static_variant_scales: dict[str, dict[int, LayerKvScales]] = {}
  if not needs_two_phase:
    for variant in variant_specs:
      static_variant_scales[variant.name] = resolve_variant_scales(
          variant,
          resolved_layers,
          activation_stats=activation_stats,
          eq_scales=eq_scales,
      )

  passes_per_chunk = 1 + len(candidate_scales) + len(variant_specs)
  tracker = health_tracker or _RunHealthTracker(
      total_forward_tokens=(
          sum(len(c.token_ids) for c in eval_chunks) * passes_per_chunk
      ),
      max_swap_gib=None,
      max_rss_gib=0.0,
  )

  task_names = sorted({c.task for c in eval_chunks})
  stat_accumulators: dict[str, dict[str, _MetricAccumulator]] = {
      stat_name: {
          "overall": _MetricAccumulator(),
          "unshifted": _MetricAccumulator(),
          "shifted": _MetricAccumulator(),
      }
      for stat_name in candidate_scales
  }
  stat_user_accumulators: dict[str, _MetricAccumulator] = {
      stat_name: _MetricAccumulator() for stat_name in candidate_scales
  }
  stat_task_accumulators: dict[str, dict[str, _MetricAccumulator]] = {
      stat_name: {t: _MetricAccumulator() for t in task_names}
      for stat_name in candidate_scales
  }
  variant_accumulators: dict[str, dict[str, _MetricAccumulator]] = {
      v.name: {
          "overall": _MetricAccumulator(),
          "unshifted": _MetricAccumulator(),
          "shifted": _MetricAccumulator(),
      }
      for v in variant_specs
  }
  variant_user_accumulators: dict[str, _MetricAccumulator] = {
      v.name: _MetricAccumulator() for v in variant_specs
  }
  variant_task_accumulators: dict[str, dict[str, _MetricAccumulator]] = {
      v.name: {t: _MetricAccumulator() for t in task_names}
      for v in variant_specs
  }
  float_nll_sums = {
      "overall": 0.0,
      "unshifted": 0.0,
      "shifted": 0.0,
      "user_turn": 0.0,
  }
  float_pos_counts = {
      "overall": 0,
      "unshifted": 0,
      "shifted": 0,
      "user_turn": 0,
  }
  float_task_nll_sums = {t: 0.0 for t in task_names}
  float_task_pos_counts = {t: 0 for t in task_names}
  diag_collector = _EvalDiagnosticsCollector(resolved_layers, model.config)
  clipping_collector = (
      _ClippingStatsCollector(eq_channel_scales)
      if eq_channel_scales is not None
      else None
  )

  def _run_float_pass(
      chunk_idx: int, chunk: EvalChunk
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, ProcessMemory]:
    if len(chunk.token_ids) < 2:
      raise ValueError(
          f"Eval chunk {chunk.name!r} has length {len(chunk.token_ids)} < 2."
      )
    input_ids = torch.tensor(
        [list(chunk.token_ids)], dtype=torch.long, device=resolved_device
    )
    seq_len = input_ids.shape[1]
    position_ids = (
        torch.arange(seq_len, dtype=torch.long, device=resolved_device)
        + chunk.position_offset
    ).unsqueeze(0)
    targets = input_ids[0, 1:].detach().cpu()

    pass_t0 = time.time()
    diag_collector.set_chunk(chunk_idx, chunk)
    float_cache = Gemma4KvCalibrationCache(
        config=model.config,
        target_layers=resolved_layers,
        fake_quant_scales=None,
        diagnostics_collector=diag_collector,
    )
    float_out = model(
        input_ids=input_ids,
        position_ids=position_ids,
        cache=float_cache,
        use_cache=True,
    )
    logits_float = float_out.logits[0, :-1, :].detach().float().cpu()
    del float_out, float_cache
    tracker.record_tokens("eval", seq_len, max(time.time() - pass_t0, 1e-9))
    mem = tracker.sample_and_check(
        f"eval chunk {chunk_idx + 1}/{len(eval_chunks)} float pass"
    )
    bucket_key = "shifted" if chunk.position_offset > 0 else "unshifted"
    s = chunk.score_start
    if s < 0 or s >= int(targets.shape[0]):
      raise ValueError(
          f"Eval chunk {chunk.name!r} has invalid score_start={s} for"
          f" {int(targets.shape[0])} positions."
      )
    scored_n = int(targets.shape[0]) - s
    scored_nll_sum = _compute_float_nll_sum(logits_float[s:], targets[s:])
    float_nll_sums["overall"] += scored_nll_sum
    float_pos_counts["overall"] += scored_n
    float_nll_sums[bucket_key] += scored_nll_sum
    float_pos_counts[bucket_key] += scored_n
    float_task_nll_sums[chunk.task] += scored_nll_sum
    float_task_pos_counts[chunk.task] += scored_n
    if s > 0:
      user_nll_sum = _compute_float_nll_sum(logits_float[:s], targets[:s])
      float_nll_sums["user_turn"] += user_nll_sum
      float_pos_counts["user_turn"] += s
    return input_ids, position_ids, targets, logits_float, mem

  def _run_quant_passes_for_chunk(
      chunk_idx: int,
      chunk: EvalChunk,
      input_ids: torch.Tensor,
      position_ids: torch.Tensor,
      targets: torch.Tensor,
      logits_float: torch.Tensor,
      resolved_variant_scales: Mapping[str, dict[int, LayerKvScales]],
  ) -> ProcessMemory:
    seq_len = input_ids.shape[1]
    bucket_key = "shifted" if chunk.position_offset > 0 else "unshifted"
    s = chunk.score_start
    mem = tracker.last_memory

    for stat_name, scales in candidate_scales.items():
      pass_t0 = time.time()
      quant_cache = Gemma4KvCalibrationCache(
          config=model.config,
          target_layers=resolved_layers,
          fake_quant_scales=scales,
          clipping_collector=(
              clipping_collector if stat_name == "eq" else None
          ),
      )
      quant_out = model(
          input_ids=input_ids,
          position_ids=position_ids,
          cache=quant_cache,
          use_cache=True,
      )
      expected_quant_layers = (
          set(quant_cache.fake_quant_scales) & set(resolved_layers)
          if quant_cache.fake_quant_scales is not None
          else set()
      )
      missing_quant_layers = sorted(
          expected_quant_layers - quant_cache.quantized_layers_seen
      )
      if missing_quant_layers:
        raise RuntimeError(
            f"Fake-quant evaluation (chunk {chunk_idx + 1}/{len(eval_chunks)},"
            f" stat={stat_name}) did not invoke the KV cache quantization hook"
            f" for requested global layer(s) {missing_quant_layers} (seen:"
            f" {sorted(quant_cache.quantized_layers_seen)}); refusing to"
            " report unquantized scores."
        )
      logits_quant = quant_out.logits[0, :-1, :].detach().float().cpu()
      del quant_out, quant_cache
      tracker.record_tokens("eval", seq_len, max(time.time() - pass_t0, 1e-9))

      metrics_tuple = _accumulate_chunk_metrics(
          logits_float[s:], logits_quant[s:], targets[s:]
      )
      stat_accumulators[stat_name]["overall"].add(*metrics_tuple)
      stat_accumulators[stat_name][bucket_key].add(*metrics_tuple)
      stat_task_accumulators[stat_name][chunk.task].add(*metrics_tuple)
      if s > 0:
        user_tuple = _accumulate_chunk_metrics(
            logits_float[:s], logits_quant[:s], targets[:s]
        )
        stat_user_accumulators[stat_name].add(*user_tuple)
      del logits_quant
      mem = tracker.sample_and_check(
          f"eval chunk {chunk_idx + 1}/{len(eval_chunks)} stat={stat_name}"
      )

    for variant in variant_specs:
      pass_t0 = time.time()
      quant_cache = Gemma4KvCalibrationCache(
          config=model.config,
          target_layers=resolved_layers,
          fake_quant_scales=resolved_variant_scales[variant.name],
      )
      quant_out = model(
          input_ids=input_ids,
          position_ids=position_ids,
          cache=quant_cache,
          use_cache=True,
      )
      expected_quant_layers = (
          set(quant_cache.fake_quant_scales) & set(resolved_layers)
          if quant_cache.fake_quant_scales is not None
          else set()
      )
      missing_quant_layers = sorted(
          expected_quant_layers - quant_cache.quantized_layers_seen
      )
      if missing_quant_layers:
        raise RuntimeError(
            f"Fake-quant evaluation (chunk {chunk_idx + 1}/{len(eval_chunks)},"
            f" variant={variant.name}) did not invoke the KV cache"
            f" quantization hook for requested global layer(s)"
            f" {missing_quant_layers} (seen:"
            f" {sorted(quant_cache.quantized_layers_seen)}); refusing to"
            " report unquantized scores."
        )
      logits_quant = quant_out.logits[0, :-1, :].detach().float().cpu()
      del quant_out, quant_cache
      tracker.record_tokens("eval", seq_len, max(time.time() - pass_t0, 1e-9))

      metrics_tuple = _accumulate_chunk_metrics(
          logits_float[s:], logits_quant[s:], targets[s:]
      )
      variant_accumulators[variant.name]["overall"].add(*metrics_tuple)
      variant_accumulators[variant.name][bucket_key].add(*metrics_tuple)
      variant_task_accumulators[variant.name][chunk.task].add(*metrics_tuple)
      if s > 0:
        user_tuple = _accumulate_chunk_metrics(
            logits_float[:s], logits_quant[:s], targets[:s]
        )
        variant_user_accumulators[variant.name].add(*user_tuple)
      del logits_quant
      mem = tracker.sample_and_check(
          f"eval chunk {chunk_idx + 1}/{len(eval_chunks)}"
          f" variant={variant.name}"
      )
    return mem

  chan_scales: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
  with torch.inference_mode():
    if needs_two_phase:
      cached_chunks: list[
          tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None
      ] = []
      for chunk_idx, chunk in enumerate(eval_chunks):
        pass_t0 = time.time()
        input_ids, position_ids, targets, logits_float, mem = _run_float_pass(
            chunk_idx, chunk
        )
        cached_chunks.append((input_ids, position_ids, targets, logits_float))
        step_dt = max(time.time() - pass_t0, 1e-9)
        seq_len = int(input_ids.shape[1])
        logging.info(
            "Float pass chunk %d/%d (%s, %d positions, offset=%d) in %.2fs"
            " (%.2f tok/s) | total=%d/%d tok (%.2f tok/s, ETA %s) |"
            " VmRSS=%.2f GiB VmHWM=%.2f GiB VmSwap=%.2f GiB",
            chunk_idx + 1,
            len(eval_chunks),
            chunk.name,
            seq_len - 1,
            chunk.position_offset,
            step_dt,
            seq_len / step_dt,
            tracker.completed_tokens,
            tracker.total_forward_tokens,
            tracker.overall_tok_per_s(),
            _format_eta(tracker.eta_seconds()),
            mem.vm_rss_gib,
            mem.vm_hwm_gib,
            mem.vm_swap_gib,
        )

      chan_scales = diag_collector.compute_chan_scales()
      resolved_variant_scales = {
          v.name: resolve_variant_scales(
              v,
              resolved_layers,
              activation_stats=activation_stats,
              chan_scales=chan_scales,
              eq_scales=eq_scales,
          )
          for v in variant_specs
      }

      for chunk_idx, chunk in enumerate(eval_chunks):
        chunk_t0 = time.time()
        cached = cached_chunks[chunk_idx]
        assert cached is not None
        input_ids, position_ids, targets, logits_float = cached
        cached_chunks[chunk_idx] = None
        mem = _run_quant_passes_for_chunk(
            chunk_idx,
            chunk,
            input_ids,
            position_ids,
            targets,
            logits_float,
            resolved_variant_scales,
        )
        del logits_float, cached
        chunk_dt = max(time.time() - chunk_t0, 1e-9)
        quant_passes = len(candidate_scales) + len(variant_specs)
        seq_len = int(input_ids.shape[1])
        chunk_forward_tokens = seq_len * quant_passes
        logging.info(
            "Quantized passes chunk %d/%d (%s, %d positions, %d forward tok,"
            " offset=%d) in %.2fs (%.2f tok/s) | total=%d/%d tok"
            " (%.2f tok/s, ETA %s) | VmRSS=%.2f GiB VmHWM=%.2f GiB"
            " VmSwap=%.2f GiB",
            chunk_idx + 1,
            len(eval_chunks),
            chunk.name,
            seq_len - 1,
            chunk_forward_tokens,
            chunk.position_offset,
            chunk_dt,
            chunk_forward_tokens / chunk_dt,
            tracker.completed_tokens,
            tracker.total_forward_tokens,
            tracker.overall_tok_per_s(),
            _format_eta(tracker.eta_seconds()),
            mem.vm_rss_gib,
            mem.vm_hwm_gib,
            mem.vm_swap_gib,
        )
    else:
      for chunk_idx, chunk in enumerate(eval_chunks):
        chunk_t0 = time.time()
        input_ids, position_ids, targets, logits_float, mem = _run_float_pass(
            chunk_idx, chunk
        )
        mem = _run_quant_passes_for_chunk(
            chunk_idx,
            chunk,
            input_ids,
            position_ids,
            targets,
            logits_float,
            static_variant_scales,
        )
        del logits_float
        chunk_dt = max(time.time() - chunk_t0, 1e-9)
        seq_len = int(input_ids.shape[1])
        chunk_forward_tokens = seq_len * passes_per_chunk
        logging.info(
            "Evaluated chunk %d/%d (%s, %d positions, %d forward tok, offset=%d)"
            " in %.2fs (%.2f tok/s) | total=%d/%d tok (%.2f tok/s, ETA %s) |"
            " VmRSS=%.2f GiB VmHWM=%.2f GiB VmSwap=%.2f GiB",
            chunk_idx + 1,
            len(eval_chunks),
            chunk.name,
            seq_len - 1,
            chunk_forward_tokens,
            chunk.position_offset,
            chunk_dt,
            chunk_forward_tokens / chunk_dt,
            tracker.completed_tokens,
            tracker.total_forward_tokens,
            tracker.overall_tok_per_s(),
            _format_eta(tracker.eta_seconds()),
            mem.vm_rss_gib,
            mem.vm_hwm_gib,
            mem.vm_swap_gib,
        )
      chan_scales = diag_collector.compute_chan_scales()

  float_nll = {
      split: (
          float_nll_sums[split] / float_pos_counts[split]
          if float_pos_counts[split] > 0
          else 0.0
      )
      for split in ("overall", "unshifted", "shifted")
  }
  if float_pos_counts["user_turn"] > 0:
    float_nll["user_turn"] = (
        float_nll_sums["user_turn"] / float_pos_counts["user_turn"]
    )
  float_nll_by_task = {
      t: (
          float_task_nll_sums[t] / float_task_pos_counts[t]
          if float_task_pos_counts[t] > 0
          else 0.0
      )
      for t in task_names
  }
  copy_sanity: dict[str, Any] | None = None
  if "copy" in float_task_pos_counts:
    copy_pos = float_task_pos_counts["copy"]
    copy_nll = float_nll_by_task["copy"]
    copy_sanity = {
        "required_max_float_nll": COPY_TASK_MAX_FLOAT_NLL,
        "copy_float_nll": copy_nll,
        "copy_positions": copy_pos,
        "passed": bool(
            copy_pos > 0
            and math.isfinite(copy_nll)
            and copy_nll < COPY_TASK_MAX_FLOAT_NLL
        ),
    }

  clipping_report = (
      clipping_collector.to_dict()
      if clipping_collector is not None and "eq" in candidate_scales
      else {}
  )
  return EvalRunReport(
      stats={
          stat_name: {
              split_name: acc.finalize() for split_name, acc in splits.items()
          }
          for stat_name, splits in stat_accumulators.items()
      },
      variants={
          var_name: {
              split_name: acc.finalize() for split_name, acc in splits.items()
          }
          for var_name, splits in variant_accumulators.items()
      },
      float_nll=float_nll,
      diagnostics=diag_collector.to_dict(),
      chan_scales=chan_scales,
      user_turn_stats={
          stat_name: acc.finalize()
          for stat_name, acc in stat_user_accumulators.items()
          if acc.num_tokens > 0
      },
      user_turn_variants={
          var_name: acc.finalize()
          for var_name, acc in variant_user_accumulators.items()
          if acc.num_tokens > 0
      },
      stats_by_task={
          stat_name: {
              t: acc.finalize()
              for t, acc in by_task.items()
              if acc.num_tokens > 0
          }
          for stat_name, by_task in stat_task_accumulators.items()
      },
      variants_by_task={
          var_name: {
              t: acc.finalize()
              for t, acc in by_task.items()
              if acc.num_tokens > 0
          }
          for var_name, by_task in variant_task_accumulators.items()
      },
      float_nll_by_task=float_nll_by_task,
      clipping=clipping_report,
      copy_sanity=copy_sanity,
  )


def evaluate_fake_quant(
    model: Any,
    eval_chunks: Sequence[EvalChunk],
    candidate_scales: Mapping[str, Mapping[int, LayerKvScales] | None],
    *,
    global_layers: Sequence[int] | None = None,
    device: torch.device | str | None = None,
    min_eval_positions: int = 0,
    min_shifted_positions: int = 0,
    health_tracker: _RunHealthTracker | None = None,
) -> dict[str, dict[str, EvalMetrics]]:
  """Evaluates fake INT8 KV quantization against the float model."""
  return evaluate_fake_quant_detailed(
      model,
      eval_chunks,
      candidate_scales,
      global_layers=global_layers,
      device=device,
      min_eval_positions=min_eval_positions,
      min_shifted_positions=min_shifted_positions,
      health_tracker=health_tracker,
  ).stats


def passes_eval_gates(
    metrics: EvalMetrics,
    *,
    max_kl: float = GATE_MAX_KL,
    max_nll_rel_increase: float = GATE_MAX_NLL_REL_INCREASE,
    min_top1_agreement: float = GATE_MIN_TOP1_AGREEMENT,
    copy_sanity_passed: bool = True,
) -> bool:
  """Returns whether `metrics` passes all fake-quantization quality gates."""
  return (
      copy_sanity_passed
      and metrics.num_tokens > 0
      and metrics.mean_kl <= max_kl
      and metrics.nll_rel_increase <= max_nll_rel_increase
      and metrics.top1_agreement >= min_top1_agreement
  )


def select_best_stat(
    eval_results: Mapping[str, Mapping[str, EvalMetrics]],
    *,
    max_kl: float = GATE_MAX_KL,
    max_nll_rel_increase: float = GATE_MAX_NLL_REL_INCREASE,
    min_top1_agreement: float = GATE_MIN_TOP1_AGREEMENT,
    copy_sanity_passed: bool = True,
    required_tasks: Sequence[str] = (),
    stats_by_task: Mapping[str, Mapping[str, EvalMetrics]] | None = None,
    equalized: bool = False,
) -> str | None:
  """Selects the passing statistic with lowest KL; ties go to `'mse'`."""
  if not copy_sanity_passed:
    return None

  def _tasks_complete(stat_name: str) -> bool:
    if not required_tasks:
      return True
    if stats_by_task is None or stat_name not in stats_by_task:
      return False
    task_map = stats_by_task[stat_name]
    return all(
        t in task_map and task_map[t].num_tokens > 0 for t in required_tasks
    )

  passing = [
      stat_name
      for stat_name, splits in eval_results.items()
      if (not equalized or stat_name == "eq")
      and _tasks_complete(stat_name)
      and passes_eval_gates(
          splits["overall"],
          max_kl=max_kl,
          max_nll_rel_increase=max_nll_rel_increase,
          min_top1_agreement=min_top1_agreement,
          copy_sanity_passed=copy_sanity_passed,
      )
  ]
  if not passing:
    return None
  best_kl = min(eval_results[s]["overall"].mean_kl for s in passing)
  tied = [
      s
      for s in passing
      if math.isclose(
          eval_results[s]["overall"].mean_kl, best_kl, rel_tol=0.0, abs_tol=1e-12
      )
  ]
  if "mse" in tied:
    return "mse"
  return min(tied, key=lambda s: eval_results[s]["overall"].mean_kl)


def _log_eval_summary(
    eval_results: Mapping[str, Mapping[str, EvalMetrics]],
    recommended_stat: str | None,
    *,
    variant_results: Mapping[str, Mapping[str, EvalMetrics]] | None = None,
    float_nll: Mapping[str, float] | None = None,
    float_nll_by_task: Mapping[str, float] | None = None,
    eval_prepend_bos: bool | None = None,
    diagnostics: Mapping[str, Mapping[str, Any]] | None = None,
    clipping: Mapping[str, Mapping[str, Mapping[str, Any]]] | None = None,
    copy_sanity: Mapping[str, Any] | None = None,
    user_turn_stats: Mapping[str, EvalMetrics] | None = None,
    stats_by_task: Mapping[str, Mapping[str, EvalMetrics]] | None = None,
    max_kl: float = GATE_MAX_KL,
    max_nll_rel_increase: float = GATE_MAX_NLL_REL_INCREASE,
    min_top1_agreement: float = GATE_MIN_TOP1_AGREEMENT,
    equalized: bool = False,
) -> None:
  """Logs a summary table for float NLL, candidate stats, variants, and diags."""
  copy_ok = True if copy_sanity is None else bool(copy_sanity.get("passed"))
  if float_nll is not None:
    task_str = ""
    if float_nll_by_task:
      task_str = " | " + " ".join(
          f"{k}={v:.4f}" for k, v in sorted(float_nll_by_task.items())
      )
    user_str = (
        f" | user_turn={float_nll['user_turn']:.4f}"
        if "user_turn" in float_nll
        else ""
    )
    logging.info(
        "EVAL float baseline | overall NLL=%.4f | unshifted NLL=%.4f |"
        " shifted NLL=%.4f%s%s | prepend_bos=%s",
        float_nll.get("overall", 0.0),
        float_nll.get("unshifted", 0.0),
        float_nll.get("shifted", 0.0),
        user_str,
        task_str,
        eval_prepend_bos,
    )
  if copy_sanity is not None:
    status = "PASS" if copy_ok else "FAIL"
    log_fn = logging.info if copy_ok else logging.error
    log_fn(
        "EVAL copy sanity [%s] | copy_float_nll=%.4f (threshold < %.2f,"
        " N=%d)",
        status,
        copy_sanity["copy_float_nll"],
        copy_sanity["required_max_float_nll"],
        copy_sanity["copy_positions"],
    )
  for stat_name, splits in eval_results.items():
    overall = splits["overall"]
    gate_str = (
        "PASS"
        if passes_eval_gates(
            overall,
            max_kl=max_kl,
            max_nll_rel_increase=max_nll_rel_increase,
            min_top1_agreement=min_top1_agreement,
            copy_sanity_passed=copy_ok,
        )
        else "FAIL"
    )
    logging.info(
        "EVAL %-7s [%s] | overall (N=%d): KL=%.6f top1=%.2f%%"
        " NLL=%.4f->%.4f (%+.3f%%)",
        stat_name,
        gate_str,
        overall.num_tokens,
        overall.mean_kl,
        overall.top1_agreement * 100.0,
        overall.float_nll,
        overall.quant_nll,
        overall.nll_rel_increase * 100.0,
    )
    for split_name in ("unshifted", "shifted"):
      sub = splits[split_name]
      if sub.num_tokens > 0:
        logging.info(
            "  %-9s (N=%d): KL=%.6f top1=%.2f%% NLL=%.4f->%.4f (%+.3f%%)",
            split_name,
            sub.num_tokens,
            sub.mean_kl,
            sub.top1_agreement * 100.0,
            sub.float_nll,
            sub.quant_nll,
            sub.nll_rel_increase * 100.0,
        )
    if stats_by_task and stat_name in stats_by_task:
      for task_name, sub in sorted(stats_by_task[stat_name].items()):
        if task_name != "raw" and sub.num_tokens > 0:
          logging.info(
              "  task:%-8s (N=%d): KL=%.6f top1=%.2f%% NLL=%.4f->%.4f"
              " (%+.3f%%)",
              task_name,
              sub.num_tokens,
              sub.mean_kl,
              sub.top1_agreement * 100.0,
              sub.float_nll,
              sub.quant_nll,
              sub.nll_rel_increase * 100.0,
          )
    if user_turn_stats and stat_name in user_turn_stats:
      sub = user_turn_stats[stat_name]
      if sub.num_tokens > 0:
        logging.info(
            "  user_turn (N=%d): KL=%.6f top1=%.2f%% NLL=%.4f->%.4f (%+.3f%%)",
            sub.num_tokens,
            sub.mean_kl,
            sub.top1_agreement * 100.0,
            sub.float_nll,
            sub.quant_nll,
            sub.nll_rel_increase * 100.0,
        )
  if variant_results:
    for var_name, splits in variant_results.items():
      overall = splits["overall"]
      gate_str = (
          "PASS"
          if passes_eval_gates(
              overall,
              max_kl=max_kl,
              max_nll_rel_increase=max_nll_rel_increase,
              min_top1_agreement=min_top1_agreement,
              copy_sanity_passed=copy_ok,
          )
          else "FAIL"
      )
      logging.info(
          "VARIANT %-18s [%s] | overall (N=%d): KL=%.6f top1=%.2f%%"
          " NLL=%.4f->%.4f (%+.3f%%)",
          var_name,
          gate_str,
          overall.num_tokens,
          overall.mean_kl,
          overall.top1_agreement * 100.0,
          overall.float_nll,
          overall.quant_nll,
          overall.nll_rel_increase * 100.0,
      )
      for split_name in ("unshifted", "shifted"):
        sub = splits[split_name]
        if sub.num_tokens > 0:
          logging.info(
              "  %-9s (N=%d): KL=%.6f top1=%.2f%% NLL=%.4f->%.4f (%+.3f%%)",
              split_name,
              sub.num_tokens,
              sub.mean_kl,
              sub.top1_agreement * 100.0,
              sub.float_nll,
              sub.quant_nll,
              sub.nll_rel_increase * 100.0,
          )
  if clipping:
    for layer_key, layer_clip in clipping.items():
      kc = layer_clip["k_post"]
      vc = layer_clip["v"]
      logging.info(
          "CLIP L%02d | K_post clip=%.4f%% (%d/%d) max_ratio=%.4f | V"
          " clip=%.4f%% (%d/%d) max_ratio=%.4f",
          int(layer_key),
          kc["clip_fraction"] * 100.0,
          kc["clipped_elements"],
          kc["total_elements"],
          kc["max_ratio"],
          vc["clip_fraction"] * 100.0,
          vc["clipped_elements"],
          vc["total_elements"],
          vc["max_ratio"],
      )
  if diagnostics:
    for layer_key, diag in diagnostics.items():
      k_d = diag["k_post"]
      v_d = diag["v"]
      top1_v = diag["top5_v_tokens"][0] if diag.get("top5_v_tokens") else None
      top1_str = (
          f"top|V|={top1_v['value']:.2f}@ch{top1_v['channel']}"
          f"(tok={top1_v['token_id']},pos={top1_v['position']})"
          if top1_v is not None
          else "top|V|=n/a"
      )
      logging.info(
          "DIAG L%02d | K chan max=%.3f med=%.3f (>2x:%d) | V chan max=%.3f"
          " med=%.3f (>2x:%d) | %s",
          int(layer_key),
          k_d["max"],
          k_d["median"],
          k_d["count_gt_2x_median"],
          v_d["max"],
          v_d["median"],
          v_d["count_gt_2x_median"],
          top1_str,
      )
  if recommended_stat is not None:
    logging.info("Recommended KV scale statistic: %s", recommended_stat)
  elif equalized and "eq" not in eval_results:
    logging.warning(
        "Recommended KV scale statistic is None: equalized calibration only"
        " recommends 'eq', and 'eq' was not among evaluated --eval_stats (%s);"
        " per-tensor statistics are report-only under --equalize.",
        list(eval_results.keys()),
    )
  else:
    logging.warning(
        "No candidate statistic passed all fake-quantization quality gates"
        " (KL <= %.4f, NLL rel increase <= %.2f%%, top-1 >= %.1f%%,"
        " copy_sanity=%s).",
        max_kl,
        max_nll_rel_increase * 100.0,
        min_top1_agreement * 100.0,
        copy_ok,
    )


def _write_json(path: str, payload: Mapping[str, Any]) -> None:
  parent = os.path.dirname(os.path.abspath(path))
  if parent:
    os.makedirs(parent, exist_ok=True)
  with open(path, "w", encoding="utf-8") as f:
    json.dump(payload, f, indent=2)


def calibrate_checkpoint(
    model_path: str,
    output_json: str,
    *,
    load_calibration_json: str = "",
    dtype: str = "bfloat16",
    device: str = "cpu",
    num_threads: int | None = None,
    attn_implementation: str = "sdpa",
    prompts: str = "builtin",
    prompts_mode: str = "high_accuracy",
    max_calibration_tokens: int = DEFAULT_MAX_CALIBRATION_TOKENS,
    max_tokens_per_prompt: int = 2048,
    calibration_text: str = "",
    calibration_text_tokens: int = 0,
    equalize: bool = False,
    equalize_headroom: float = DEFAULT_EQUALIZE_HEADROOM,
    position_offsets: Sequence[int | str] | str = DEFAULT_POSITION_OFFSETS,
    percentile: str = "p99_99",
    run_eval: bool = False,
    eval_prompts: str = "",
    eval_tasks: Sequence[str] | str | None = (),
    eval_stats: Sequence[str] | str | None = None,
    eval_variants: Sequence[str] | str | None = (),
    eval_prepend_bos: bool = True,
    eval_shift_offset: int = 32768,
    eval_shifted_fraction: float = 0.25,
    eval_start_token: int = 0,
    eval_max_tokens: int = 0,
    min_eval_positions: int = DEFAULT_MIN_EVAL_POSITIONS,
    min_shifted_positions: int = DEFAULT_MIN_SHIFTED_POSITIONS,
    max_rss_gib: float = DEFAULT_MAX_RSS_GIB,
    max_swap_gib: float | None = DEFAULT_MAX_SWAP_GIB,
    memory_reader: Callable[[], ProcessMemory] = read_proc_status_memory,
) -> dict[str, Any]:
  """Calibrates Gemma 4 global-layer INT8 KV scales and writes output JSON."""
  if dtype not in _DTYPE_MAP:
    raise ValueError(
        f"Unsupported dtype {dtype!r}; expected one of {sorted(_DTYPE_MAP)}."
    )
  if device == "cpu" and attn_implementation == "eager":
    raise ValueError(
        "--attn_implementation=eager is not supported on CPU; use"
        " --attn_implementation=sdpa."
    )
  if percentile not in kv_cache_config.VALID_PERCENTILES:
    raise ValueError(
        f"Unsupported percentile {percentile!r}; expected one of"
        f" {sorted(kv_cache_config.VALID_PERCENTILES)}."
    )
  if max_calibration_tokens < 0:
    raise ValueError(
        f"max_calibration_tokens must be >= 0, got {max_calibration_tokens}."
    )
  if calibration_text_tokens < 0:
    raise ValueError(
        f"calibration_text_tokens must be >= 0, got {calibration_text_tokens}."
    )
  if calibration_text_tokens > 0 and not calibration_text:
    raise ValueError(
        "--calibration_text_tokens has no effect without --calibration_text."
    )
  if not math.isfinite(equalize_headroom) or equalize_headroom <= 0.0:
    raise ValueError(
        f"--equalize_headroom must be finite and positive, got"
        f" {equalize_headroom!r}."
    )
  if max_rss_gib < 0.0:
    raise ValueError(f"max_rss_gib must be >= 0, got {max_rss_gib}.")
  if max_swap_gib is not None and max_swap_gib < 0.0:
    raise ValueError(f"max_swap_gib must be >= 0, got {max_swap_gib}.")
  resolved_offsets = parse_position_offsets(position_offsets)
  resolved_eval_tasks = parse_eval_tasks(eval_tasks) if run_eval else ()
  resolved_variants = parse_eval_variants(eval_variants) if run_eval else ()
  if run_eval and not eval_prompts:
    raise ValueError("--eval_prompts must be provided when --eval is enabled.")

  start_time = time.time()
  use_bf16_cpu_fast_path = device == "cpu" and dtype == "bfloat16"
  dtype_mode = (
      "bfloat16_weights_fp32_compute" if use_bf16_cpu_fast_path else dtype
  )
  resolved_threads = (
      num_threads if num_threads is not None else torch.get_num_threads()
  )

  # Read model config (JSON only; zero PyTorch ops) up front so global layers
  # and BOS fallback can be validated before loading weights.
  model_config = AutoConfig.from_pretrained(
      model_path, trust_remote_code=False
  )
  expected_global_layers = get_global_kv_layer_indices(model_config)
  validate_model_for_export(model_config, expected_global_layers)
  config_bos_id = getattr(get_text_config(model_config), "bos_token_id", None)

  for variant in resolved_variants:
    if (
        variant.layer_idx is not None
        and variant.layer_idx not in set(expected_global_layers)
    ):
      raise ValueError(
          f"Variant {variant.name!r} targets layer {variant.layer_idx}, which"
          f" is not a global KV layer ({expected_global_layers})."
      )

  loaded_activation_stats: dict[str, dict[str, dict[str, float]]] | None = None
  loaded_channel_scales: dict[str, dict[str, list[float]]] | None = None
  loaded_payload: dict[str, Any] | None = None
  if load_calibration_json:
    loaded_activation_stats, loaded_channel_scales, loaded_payload = (
        load_calibration_from_json(load_calibration_json)
    )
    if loaded_activation_stats is not None:
      loaded_layers = sorted(int(k) for k in loaded_activation_stats)
      if loaded_layers != expected_global_layers:
        raise ValueError(
            f"Calibration JSON {load_calibration_json!r} has layers"
            f" {loaded_layers}, expected global layers"
            f" {expected_global_layers}."
        )
    if loaded_channel_scales is not None:
      cs_layers = sorted(int(k) for k in loaded_channel_scales)
      if cs_layers != expected_global_layers:
        raise ValueError(
            f"Calibration JSON {load_calibration_json!r} channel_scales has"
            f" layers {cs_layers}, expected global layers"
            f" {expected_global_layers}."
        )
    elif equalize:
      raise ValueError(
          f"--equalize was passed with --load_calibration_json="
          f"{load_calibration_json!r}, which does not contain 'channel_scales'."
          " Remove --load_calibration_json to calibrate equalization scales,"
          " or pass an equalized calibration JSON."
      )

  is_equalized = bool(equalize or loaded_channel_scales is not None)
  if run_eval:
    effective_eval_stats: Sequence[str] | str = (
        (("eq",) if is_equalized else DEFAULT_EVAL_STATS)
        if eval_stats is None
        else eval_stats
    )
    resolved_eval_stats = parse_eval_stats(
        effective_eval_stats, allow_empty=bool(resolved_variants)
    )
  else:
    resolved_eval_stats = ()
  needs_eq_eval = run_eval and (
      "eq" in resolved_eval_stats
      or any(v.k_mode == "eq" or v.v_mode == "eq" for v in resolved_variants)
  )
  if needs_eq_eval and not is_equalized:
    raise ValueError(
        "Evaluation mode 'eq' requires --equalize or an equalized"
        " --load_calibration_json containing 'channel_scales'."
    )
  if load_calibration_json:
    # Validate the file as the export does, before the tokenizer and the
    # weights load. The INT8 scales of an equalized file are fixed, so one
    # statistic is enough. A plain file is read with the statistic of the
    # output scales and with each one that the evaluation scores.
    export_stats = {percentile}
    if loaded_channel_scales is None:
      export_stats.update(s for s in resolved_eval_stats if s in VALID_STATS)
      for variant in resolved_variants:
        export_stats.update(
            mode
            for mode in (variant.k_mode, variant.v_mode)
            if mode in VALID_STATS
        )
    for stat in sorted(export_stats):
      validate_calibration_json_for_export(
          load_calibration_json, model_config, percentile=stat
      )

  cal_sequences: list[tuple[str, list[int]]] = []
  num_cal_tokens = 0
  num_cal_text_tokens = 0
  tokenizer: Any = None
  if not load_calibration_json or run_eval:
    tokenizer = calibrate_qsa_kv_int8.load_tokenizer(model_path)
    _ensure_chat_template(tokenizer, model_path)

  if not load_calibration_json:
    prompt_map, is_plain_text = load_calibration_prompts(
        prompts=prompts, mode=prompts_mode
    )
    cal_sequences = tokenize_calibration_prompts(
        prompt_map,
        tokenizer,
        max_tokens_per_prompt=max_tokens_per_prompt,
        chunk_long_docs=is_plain_text,
        max_calibration_tokens=max_calibration_tokens,
    )
    if calibration_text:
      tok_bos = getattr(tokenizer, "bos_token_id", None)
      effective_cal_bos = tok_bos if tok_bos is not None else config_bos_id
      used_prompt_tokens = sum(len(ids) for _, ids in cal_sequences)
      remaining_total: int | None = (
          max(0, max_calibration_tokens - used_prompt_tokens)
          if max_calibration_tokens > 0
          else None
      )
      if remaining_total is not None and remaining_total < 2:
        logging.info(
            "Skipping --calibration_text=%s: --max_calibration_tokens=%d"
            " already reached by calibration prompts (%d tokens).",
            calibration_text,
            max_calibration_tokens,
            used_prompt_tokens,
        )
        text_seqs = []
      else:
        if remaining_total is None:
          effective_text_budget = calibration_text_tokens
        elif calibration_text_tokens > 0:
          effective_text_budget = min(calibration_text_tokens, remaining_total)
        else:
          effective_text_budget = remaining_total
        text_seqs = tokenize_calibration_text_chunks(
            calibration_text,
            tokenizer,
            max_tokens_per_chunk=max_tokens_per_prompt,
            max_tokens=effective_text_budget,
            bos_token_id=effective_cal_bos,
        )
      num_cal_text_tokens = sum(len(ids) for _, ids in text_seqs)
      cal_sequences.extend(text_seqs)
    num_cal_tokens = sum(len(ids) for _, ids in cal_sequences)

  eval_chunks: list[EvalChunk] = []
  eval_forward_tokens = 0
  if run_eval:
    eval_texts = load_eval_texts(eval_prompts)
    tok_bos = getattr(tokenizer, "bos_token_id", None)
    effective_bos = tok_bos if tok_bos is not None else config_bos_id
    if resolved_eval_tasks:
      eval_chunks = build_task_eval_chunks(
          eval_texts,
          tokenizer,
          tasks=resolved_eval_tasks,
          max_tokens_per_chunk=max_tokens_per_prompt,
          start_token=eval_start_token,
          max_total_tokens=eval_max_tokens,
          shift_offset=eval_shift_offset,
          shifted_fraction=eval_shifted_fraction,
          bos_token_id=effective_bos,
      )
    else:
      eval_chunks = build_eval_chunks(
          eval_texts,
          tokenizer,
          max_tokens_per_chunk=max_tokens_per_prompt,
          start_token=eval_start_token,
          max_total_tokens=eval_max_tokens,
          shift_offset=eval_shift_offset,
          shifted_fraction=eval_shifted_fraction,
          prepend_bos=eval_prepend_bos,
          bos_token_id=effective_bos,
      )
    del eval_texts
    total_eval_pos, shifted_eval_pos = validate_eval_sample_sizes(
        eval_chunks,
        min_eval_positions=min_eval_positions,
        min_shifted_positions=min_shifted_positions,
        required_tasks=resolved_eval_tasks,
    )
    eval_forward_tokens = sum(len(c.token_ids) for c in eval_chunks) * (
        1 + len(resolved_eval_stats) + len(resolved_variants)
    )
    logging.info(
        "Evaluation plan: chunks=%d, tasks=%s, scored_positions=%d"
        " (shifted=%d), prepend_bos=%s, stats=%s, variants=%s,"
        " forward_tokens=%d",
        len(eval_chunks),
        list(resolved_eval_tasks) if resolved_eval_tasks else ["raw"],
        total_eval_pos,
        shifted_eval_pos,
        eval_prepend_bos,
        list(resolved_eval_stats),
        [v.name for v in resolved_variants],
        eval_forward_tokens,
    )

  health_tracker = _RunHealthTracker(
      total_forward_tokens=num_cal_tokens + eval_forward_tokens,
      memory_reader=memory_reader,
      max_swap_gib=max_swap_gib,
      max_rss_gib=max_rss_gib,
  )

  if load_calibration_json:
    logging.info(
        "Loaded calibration stats from %s (equalized=%s; skipping calibration"
        " passes; total_forward_tokens=%d).",
        load_calibration_json,
        is_equalized,
        health_tracker.total_forward_tokens,
    )
  else:
    logging.info(
        "Calibration prompts: source=%s, sequences=%d, tokens=%d (cap=%d,"
        " cal_text_tokens=%d), equalize=%s, position_offsets=%s,"
        " total_forward_tokens=%d",
        f"builtin:{prompts_mode}" if prompts.lower() == "builtin" else prompts,
        len(cal_sequences),
        num_cal_tokens,
        max_calibration_tokens,
        num_cal_text_tokens,
        is_equalized,
        list(resolved_offsets),
        health_tracker.total_forward_tokens,
    )

  def _build_base_result(
      *,
      global_layers_list: list[int],
      act_stats: dict[str, dict[str, dict[str, float]]] | None,
      ch_scales: dict[str, dict[str, list[float]]] | None,
      eq_meta: dict[str, Any] | None,
  ) -> dict[str, Any]:
    if ch_scales is not None:
      scales_table = {
          str(layer_idx): [EQUALIZED_INT8_SCALE, EQUALIZED_INT8_SCALE]
          for layer_idx in sorted(global_layers_list)
      }
    else:
      assert act_stats is not None
      default_sc = scales_from_activation_stats(act_stats, percentile)
      scales_table = {
          str(layer_idx): [scale_k, scale_v]
          for layer_idx, (scale_k, scale_v) in sorted(default_sc.items())
      }

    out: dict[str, Any] = {
        "model_type": getattr(model_config, "model_type", "gemma4"),
        "global_layers": list(global_layers_list),
        "dtype": dtype,
        "dtype_mode": dtype_mode,
        "prompts_source": (
            loaded_payload.get("prompts_source", "")
            if loaded_payload is not None
            else (
                f"builtin:{prompts_mode}"
                if (not prompts or prompts.lower() == "builtin")
                else prompts
            )
        ),
        "num_prompts": (
            loaded_payload.get("num_prompts", 0)
            if loaded_payload is not None
            else len(cal_sequences)
        ),
        "num_calibration_tokens": (
            loaded_payload.get("num_calibration_tokens", 0)
            if loaded_payload is not None
            else num_cal_tokens
        ),
        "max_calibration_tokens": (
            loaded_payload.get("max_calibration_tokens", max_calibration_tokens)
            if loaded_payload is not None
            else max_calibration_tokens
        ),
        "max_tokens_per_prompt": max_tokens_per_prompt,
        "position_offsets": (
            loaded_payload.get("position_offsets", list(resolved_offsets))
            if loaded_payload is not None
            else list(resolved_offsets)
        ),
        "scales": scales_table,
    }
    if calibration_text:
      out["calibration_text"] = calibration_text
      out["calibration_text_tokens"] = calibration_text_tokens
      out["num_calibration_text_tokens"] = num_cal_text_tokens
    elif loaded_payload is not None and "calibration_text" in loaded_payload:
      out["calibration_text"] = loaded_payload["calibration_text"]
      if "calibration_text_tokens" in loaded_payload:
        out["calibration_text_tokens"] = loaded_payload[
            "calibration_text_tokens"
        ]
      if "num_calibration_text_tokens" in loaded_payload:
        out["num_calibration_text_tokens"] = loaded_payload[
            "num_calibration_text_tokens"
        ]

    if ch_scales is not None:
      # Omit top-level `activation_stats` so `kv_cache_config.load_kv_cache_scales`
      # reads the 1/127 pairs from `scales`.
      out["channel_scales"] = ch_scales
      if eq_meta is not None:
        out["equalization"] = eq_meta
      if act_stats is not None:
        out["raw_activation_stats"] = act_stats
    else:
      out["percentile"] = percentile
      out["activation_stats"] = act_stats

    if load_calibration_json:
      out["loaded_calibration_json"] = load_calibration_json
    out["run_health"] = health_tracker.to_dict(
        dtype_mode=dtype_mode,
        device=device,
        num_threads=resolved_threads,
        wall_time_s=time.time() - start_time,
    )
    return out

  # Fast path when loading an existing calibration JSON without --eval:
  # no weights need to be loaded and zero forward passes run.
  if load_calibration_json and not run_eval:
    assert loaded_payload is not None
    result = _build_base_result(
        global_layers_list=expected_global_layers,
        act_stats=loaded_activation_stats,
        ch_scales=loaded_channel_scales,
        eq_meta=loaded_payload.get("equalization"),
    )
    _write_json(output_json, result)
    logging.info(
        "Wrote calibration JSON from %s to %s without running forward passes.",
        load_calibration_json,
        output_json,
    )
    return result

  @contextlib.contextmanager
  def _execution_context() -> Iterator[_FastBf16CpuContext | None]:
    # Enter BEFORE `from_pretrained` so `torch.set_num_threads(...)` runs
    # before any parallel PyTorch op locks the native intra-op thread pool.
    if use_bf16_cpu_fast_path:
      with fast_bf16_cpu_fp32_compute(num_threads=resolved_threads) as fast_ctx:
        yield fast_ctx
      return
    orig_threads = torch.get_num_threads()
    changed_threads = (
        device == "cpu"
        and num_threads is not None
        and num_threads != orig_threads
    )
    try:
      if changed_threads:
        torch.set_num_threads(resolved_threads)
      yield None
    finally:
      if changed_threads:
        torch.set_num_threads(orig_threads)

  with _execution_context() as fast_ctx:
    logging.info(
        "Loading Gemma 4 model from %s (dtype=%s, dtype_mode=%s, device=%s,"
        " threads=%d, torch_num_threads=%d, attn=%s)...",
        model_path,
        dtype,
        dtype_mode,
        device,
        resolved_threads,
        torch.get_num_threads(),
        attn_implementation,
    )
    load_t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=_DTYPE_MAP[dtype],
        attn_implementation=attn_implementation,
        trust_remote_code=False,
    ).eval()
    if device != "cpu":
      model = model.to(device)
    for param in model.parameters():
      param.requires_grad_(False)
    if fast_ctx is not None:
      fast_ctx.attach_model(model)
    load_mem = health_tracker.sample_and_check("after model load")
    logging.info(
        "Model loaded in %.1fs | VmRSS=%.2f GiB VmHWM=%.2f GiB VmSwap=%.2f GiB",
        time.time() - load_t0,
        load_mem.vm_rss_gib,
        load_mem.vm_hwm_gib,
        load_mem.vm_swap_gib,
    )

    channel_scales_json: dict[str, dict[str, list[float]]] | None = None
    eq_meta: dict[str, Any] | None = None
    if load_calibration_json:
      assert loaded_payload is not None
      global_layers = get_global_kv_layer_indices(model.config)
      activation_stats = loaded_activation_stats
      channel_scales_json = loaded_channel_scales
      eq_meta = loaded_payload.get("equalization")
    else:
      eq_collector = (
          _EqualizationStatsCollector(expected_global_layers, model.config)
          if equalize
          else None
      )
      global_layers, collected = collect_global_kv_tensors(
          model,
          [ids for _, ids in cal_sequences],
          position_offset=0,
          device=device,
          health_tracker=health_tracker,
          equalization_collector=eq_collector,
      )
      text_model = get_text_model(model)
      activation_stats = compute_global_kv_stats(
          collected,
          global_layers,
          text_model.rotary_emb,
          position_offsets=resolved_offsets,
      )
      del collected
      gc.collect()
      if eq_collector is not None:
        k_norm_weights = extract_k_norm_weights(model, global_layers)
        channel_scales_json, eq_meta = compute_equalization_channel_scales(
            eq_collector.k_raw_max,
            eq_collector.v_raw_max,
            k_norm_weights,
            model.config,
            headroom=equalize_headroom,
        )

    if activation_stats is not None:
      default_scales = scales_from_activation_stats(
          activation_stats, percentile
      )
      for layer_idx in global_layers:
        k_st = activation_stats[str(layer_idx)]["k_post"]
        v_st = activation_stats[str(layer_idx)]["v"]
        sk, sv = default_scales[layer_idx]
        logging.info(
            "L%02d | K_post max=%.4f p99.9=%.4f p99.99=%.4f mse=%.4f"
            " (scale=%.6f) | V max=%.4f p99.9=%.4f p99.99=%.4f mse=%.4f"
            " (scale=%.6f)",
            layer_idx,
            k_st["max_abs"],
            k_st["p99_9"],
            k_st["p99_99"],
            k_st["mse_opt"],
            sk,
            v_st["max_abs"],
            v_st["p99_9"],
            v_st["p99_99"],
            v_st["mse_opt"],
            sv,
        )
    if channel_scales_json is not None:
      for layer_idx in global_layers:
        entry = channel_scales_json[str(layer_idx)]
        k_vals = entry["k"]
        v_vals = entry["v"]
        logging.info(
            "L%02d EQ | m_k min=%.4f max=%.4f | m_v min=%.4f max=%.4f |"
            " INT8 scale=%.7f",
            layer_idx,
            min(k_vals),
            max(k_vals),
            min(v_vals),
            max(v_vals),
            EQUALIZED_INT8_SCALE,
        )

    result = _build_base_result(
        global_layers_list=global_layers,
        act_stats=activation_stats,
        ch_scales=channel_scales_json,
        eq_meta=eq_meta,
    )
    _write_json(output_json, result)
    logging.info("Wrote calibration JSON to %s.", output_json)

    if run_eval:
      eq_channel_tensors = (
          channel_scales_to_tensors(channel_scales_json)
          if channel_scales_json is not None
          else None
      )
      eq_fake_quant_scales = (
          eq_scales_from_channel_scales(channel_scales_json)
          if channel_scales_json is not None
          else None
      )
      candidate_scales: dict[str, Mapping[int, LayerKvScales] | None] = {}
      for stat_name in resolved_eval_stats:
        if stat_name == "eq":
          assert eq_fake_quant_scales is not None
          candidate_scales["eq"] = eq_fake_quant_scales
        else:
          if activation_stats is None:
            raise ValueError(
                f"Eval stat {stat_name!r} requires `activation_stats` or"
                " `raw_activation_stats`."
            )
          candidate_scales[stat_name] = scales_from_activation_stats(
              activation_stats, stat_name
          )

      eval_report = evaluate_fake_quant_detailed(
          model,
          eval_chunks,
          candidate_scales,
          variant_specs=resolved_variants,
          activation_stats=activation_stats,
          eq_scales=eq_fake_quant_scales,
          eq_channel_scales=eq_channel_tensors,
          global_layers=global_layers,
          device=device,
          min_eval_positions=min_eval_positions,
          min_shifted_positions=min_shifted_positions,
          health_tracker=health_tracker,
      )

      use_equalized_gates = bool(
          is_equalized
          or "eq" in resolved_eval_stats
          or bool(resolved_eval_tasks)
      )
      gate_max_kl = EQUALIZED_GATE_MAX_KL if use_equalized_gates else GATE_MAX_KL
      gate_max_nll_rel = (
          EQUALIZED_GATE_MAX_NLL_REL_INCREASE
          if use_equalized_gates
          else GATE_MAX_NLL_REL_INCREASE
      )
      gate_min_top1 = (
          EQUALIZED_GATE_MIN_TOP1_AGREEMENT
          if use_equalized_gates
          else GATE_MIN_TOP1_AGREEMENT
      )
      copy_sanity_ok = (
          (
              eval_report.copy_sanity is not None
              and bool(eval_report.copy_sanity["passed"])
          )
          if "copy" in resolved_eval_tasks
          else (
              True
              if eval_report.copy_sanity is None
              else bool(eval_report.copy_sanity["passed"])
          )
      )

      # Variants are report-only and never eligible for `recommended_stat`.
      # Under `--equalize`, only `eq` can be recommended (per-tensor stats are
      # reported for comparison only). Every requested eval task must also have
      # scored positions.
      recommended_stat = select_best_stat(
          eval_report.stats,
          max_kl=gate_max_kl,
          max_nll_rel_increase=gate_max_nll_rel,
          min_top1_agreement=gate_min_top1,
          copy_sanity_passed=copy_sanity_ok,
          required_tasks=resolved_eval_tasks,
          stats_by_task=eval_report.stats_by_task,
          equalized=is_equalized,
      )
      _log_eval_summary(
          eval_report.stats,
          recommended_stat,
          variant_results=eval_report.variants,
          float_nll=eval_report.float_nll,
          float_nll_by_task=eval_report.float_nll_by_task,
          eval_prepend_bos=eval_prepend_bos,
          diagnostics=eval_report.diagnostics,
          clipping=eval_report.clipping,
          copy_sanity=eval_report.copy_sanity,
          user_turn_stats=eval_report.user_turn_stats,
          stats_by_task=eval_report.stats_by_task,
          max_kl=gate_max_kl,
          max_nll_rel_increase=gate_max_nll_rel,
          min_top1_agreement=gate_min_top1,
          equalized=is_equalized,
      )
      variant_by_name = {v.name: v for v in resolved_variants}
      gates_dict: dict[str, Any] = {
          "max_kl": gate_max_kl,
          "max_nll_rel_increase": gate_max_nll_rel,
          "min_top1_agreement": gate_min_top1,
      }
      if eval_report.copy_sanity is not None:
        gates_dict["max_copy_float_nll"] = COPY_TASK_MAX_FLOAT_NLL

      stats_payload: dict[str, Any] = {}
      for stat_name, splits in eval_report.stats.items():
        stat_entry: dict[str, Any] = {
            "passes_gates": passes_eval_gates(
                splits["overall"],
                max_kl=gate_max_kl,
                max_nll_rel_increase=gate_max_nll_rel,
                min_top1_agreement=gate_min_top1,
                copy_sanity_passed=copy_sanity_ok,
            ),
            "overall": splits["overall"].to_dict(),
            "unshifted": splits["unshifted"].to_dict(),
            "shifted": splits["shifted"].to_dict(),
        }
        if stat_name in eval_report.user_turn_stats:
          stat_entry["user_turn"] = eval_report.user_turn_stats[
              stat_name
          ].to_dict()
        if resolved_eval_tasks and stat_name in eval_report.stats_by_task:
          stat_entry["by_task"] = {
              t: m.to_dict()
              for t, m in sorted(eval_report.stats_by_task[stat_name].items())
          }
        stats_payload[stat_name] = stat_entry

      variants_payload: dict[str, Any] = {}
      for var_name, splits in eval_report.variants.items():
        var_entry: dict[str, Any] = {
            "k_mode": variant_by_name[var_name].k_mode,
            "v_mode": variant_by_name[var_name].v_mode,
            "layer_idx": variant_by_name[var_name].layer_idx,
            "passes_gates": passes_eval_gates(
                splits["overall"],
                max_kl=gate_max_kl,
                max_nll_rel_increase=gate_max_nll_rel,
                min_top1_agreement=gate_min_top1,
                copy_sanity_passed=copy_sanity_ok,
            ),
            "overall": splits["overall"].to_dict(),
            "unshifted": splits["unshifted"].to_dict(),
            "shifted": splits["shifted"].to_dict(),
        }
        if var_name in eval_report.user_turn_variants:
          var_entry["user_turn"] = eval_report.user_turn_variants[
              var_name
          ].to_dict()
        if resolved_eval_tasks and var_name in eval_report.variants_by_task:
          var_entry["by_task"] = {
              t: m.to_dict()
              for t, m in sorted(eval_report.variants_by_task[var_name].items())
          }
        variants_payload[var_name] = var_entry

      eval_section: dict[str, Any] = {
          "eval_prompts": eval_prompts,
          "eval_tasks": list(resolved_eval_tasks),
          "eval_prepend_bos": eval_prepend_bos,
          "eval_shift_offset": eval_shift_offset,
          "eval_shifted_fraction": eval_shifted_fraction,
          "num_chunks": len(eval_chunks),
          "float_nll": eval_report.float_nll,
          "gates": gates_dict,
          "recommended_stat": recommended_stat,
          "stats": stats_payload,
          "variants": variants_payload,
          "diagnostics": eval_report.diagnostics,
      }
      if resolved_eval_tasks:
        eval_section["float_nll_by_task"] = eval_report.float_nll_by_task
      if eval_report.copy_sanity is not None:
        eval_section["copy_sanity"] = eval_report.copy_sanity
      if eval_report.clipping:
        eval_section["clipping"] = eval_report.clipping
      result["eval"] = eval_section

      result["run_health"] = health_tracker.to_dict(
          dtype_mode=dtype_mode,
          device=device,
          num_threads=resolved_threads,
          wall_time_s=time.time() - start_time,
      )
      _write_json(output_json, result)
      logging.info("Updated %s with fake-quant evaluation results.", output_json)

  final_health = result["run_health"]
  logging.info(
      "Finished Gemma 4 KV calibration in %.1fs | dtype_mode=%s |"
      " forward_tokens=%d (%.2f tok/s) | VmRSS=%.2f GiB VmHWM=%.2f GiB"
      " VmSwap=%.2f GiB",
      final_health["wall_time_s"],
      final_health["dtype_mode"],
      final_health["total_forward_tokens"],
      final_health["overall_tok_per_s"],
      final_health["vm_rss_gib"],
      final_health["vm_hwm_gib"],
      final_health["vm_swap_gib"],
  )
  return result


def main(argv: Sequence[str]) -> None:
  if len(argv) > 1:
    raise app.UsageError(f"Unexpected positional arguments: {argv[1:]}")
  calibrate_checkpoint(
      model_path=_CLI_FLAGS["model"].value,
      output_json=_CLI_FLAGS["output_json"].value,
      load_calibration_json=_CLI_FLAGS["load_calibration_json"].value,
      dtype=_CLI_FLAGS["dtype"].value,
      device=_CLI_FLAGS["device"].value,
      num_threads=_CLI_FLAGS["num_threads"].value,
      attn_implementation=_CLI_FLAGS["attn_implementation"].value,
      prompts=_CLI_FLAGS["prompts"].value,
      prompts_mode=_CLI_FLAGS["prompts_mode"].value,
      max_calibration_tokens=_CLI_FLAGS["max_calibration_tokens"].value,
      max_tokens_per_prompt=_CLI_FLAGS["max_tokens_per_prompt"].value,
      calibration_text=_CLI_FLAGS["calibration_text"].value,
      calibration_text_tokens=_CLI_FLAGS["calibration_text_tokens"].value,
      equalize=_CLI_FLAGS["equalize"].value,
      equalize_headroom=_CLI_FLAGS["equalize_headroom"].value,
      position_offsets=_CLI_FLAGS["position_offsets"].value,
      percentile=_CLI_FLAGS["percentile"].value,
      run_eval=_CLI_FLAGS["eval"].value,
      eval_prompts=_CLI_FLAGS["eval_prompts"].value,
      eval_tasks=_CLI_FLAGS["eval_tasks"].value,
      eval_stats=(
          _CLI_FLAGS["eval_stats"].value
          if _CLI_FLAGS["eval_stats"].present
          else None
      ),
      eval_variants=_CLI_FLAGS["eval_variants"].value,
      eval_prepend_bos=_CLI_FLAGS["eval_prepend_bos"].value,
      eval_shift_offset=_CLI_FLAGS["eval_shift_offset"].value,
      eval_shifted_fraction=_CLI_FLAGS["eval_shifted_fraction"].value,
      eval_start_token=_CLI_FLAGS["eval_start_token"].value,
      eval_max_tokens=_CLI_FLAGS["eval_max_tokens"].value,
      min_eval_positions=_CLI_FLAGS["min_eval_positions"].value,
      min_shifted_positions=_CLI_FLAGS["min_shifted_positions"].value,
      max_rss_gib=_CLI_FLAGS["max_rss_gib"].value,
      max_swap_gib=_CLI_FLAGS["max_swap_gib"].value,
  )


if __name__ == "__main__":
  _CLI_FLAGS.update(_define_cli_flags())
  app.run(main)
