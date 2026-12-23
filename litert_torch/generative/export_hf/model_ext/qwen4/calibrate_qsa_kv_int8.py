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
r"""Calibrates per-layer QSA INT8 KV cache scales for a Qwen4 HF checkpoint.

Loads a Qwen4 HuggingFace checkpoint, runs forward passes on a diverse set of
calibration prompts (built-in by default, or supplied via `--prompts_json`),
collects per-layer K (pre- and post-RoPE) and V activation statistics on every
QSA full-attention layer, and writes a calibration JSON directly consumable by
`patch_int8_kv_cache`.

Usage:
  python -m litert_torch.generative.export_hf.model_ext.qwen4.calibrate_qsa_kv_int8 \
    --model_dir=/path/to/qwen4_checkpoint \
    --output_json=/path/to/qsa_kv_scales.json
"""

from __future__ import annotations

import collections
from collections.abc import Mapping, Sequence
import concurrent.futures as cf
import json
import math
import os
import time
import types
from typing import Any

from absl import app
from absl import flags
from absl import logging
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
from transformers import PreTrainedTokenizerFast
from transformers.models.qwen4_moe import configuration_qwen4_moe as hf_qwen4_cfg
from transformers.models.qwen4_moe import modeling_qwen4_moe as hf_qwen4

_CLI_FLAGS: dict[str, flags.FlagHolder[Any]] = {}


def _define_cli_flags() -> dict[str, flags.FlagHolder[Any]]:
  """Registers CLI flags only when invoked as a standalone binary."""
  return {
      "model_dir": flags.DEFINE_string(
          "model_dir",
          None,
          "Path to a Qwen4 HuggingFace checkpoint directory.",
          required=True,
      ),
      "output_json": flags.DEFINE_string(
          "output_json",
          None,
          "Output path for the calibration JSON consumable by"
          " patch_int8_kv_cache.",
          required=True,
      ),
      "prompts_json": flags.DEFINE_string(
          "prompts_json",
          "",
          "Optional path to a JSON file containing calibration prompts (either"
          " a list of prompt strings or a mapping of {name: prompt_text}). If"
          " set, overrides --mode.",
      ),
      "mode": flags.DEFINE_enum(
          "mode",
          "high_accuracy",
          ["fast", "standard", "high_accuracy"],
          "Built-in calibration prompt coverage mode when --prompts_json is"
          " empty: 'fast' (5 prompts, ~900 tokens), 'standard' (32 prompts,"
          " ~8K-12K tokens), or 'high_accuracy' (64 prompts, ~20K-30K tokens;"
          " default).",
      ),
      "percentile": flags.DEFINE_enum(
          "percentile",
          "p99_99",
          ["p99_99", "p99_9", "mse", "max"],
          "Statistic used to populate the default 'scales' table in the output"
          " JSON.",
      ),
      "num_threads": flags.DEFINE_integer(
          "num_threads",
          32,
          "Worker threads for fast BF16->FP32 SIMD linear/MoE execution on"
          " CPU.",
          lower_bound=1,
      ),
      "device": flags.DEFINE_enum(
          "device",
          "cpu",
          ["cpu", "cuda"],
          "Execution device ('cpu' uses BF16 weights with threaded FP32 SIMD"
          " GEMM).",
      ),
  }


_MIN_SCALE = 1e-6
_MSE_MAX_SAMPLES = 200_000
_VALID_MODES = frozenset({"fast", "standard", "high_accuracy"})

_DEFAULT_PROMPTS = types.MappingProxyType({
    "code": (
        "Write an efficient C++20 implementation of a lock-free single-producer"
        " single-consumer ring buffer with cache-line padding to prevent false"
        " sharing, and explain the memory ordering constraints"
        " (`memory_order_acquire` vs `memory_order_release`) for both `push()`"
        " and `pop()`.\n\nHere is the complete header-only"
        " implementation:\n```cpp\n#include <atomic>\n#include"
        " <cstddef>\n#include <new>\n#include <type_traits>\n\ntemplate"
        " <typename T, std::size_t Capacity>\nclass SpscRingBuffer {\n "
        ' static_assert((Capacity & (Capacity - 1)) == 0, "Capacity must be'
        ' power of 2");\n  alignas(64) std::atomic<std::size_t> head_{0};\n '
        " alignas(64) std::atomic<std::size_t> tail_{0};\n  T"
        " buffer_[Capacity];\npublic:\n  bool push(const T& item) {\n    const"
        " std::size_t t = tail_.load(std::memory_order_relaxed);\n    const"
        " std::size_t next = (t + 1) & (Capacity - 1);\n    if (next =="
        " head_.load(std::memory_order_acquire)) return false;\n    buffer_[t]"
        " = item;\n    tail_.store(next, std::memory_order_release);\n   "
        " return true;\n  }\n"
    ),
    "math": (
        "Prove that for any prime number p > 3, p^2 - 1 is divisible by 24."
        " Then compute the remainder when 7^100 + 11^100 is divided by"
        " 24.\n\nProof:\n1. Since p > 3 is prime, p is odd, so p - 1 and p + 1"
        " are two consecutive even integers. One of them is divisible by 2 and"
        " the other by 4, hence their product p^2 - 1 = (p - 1)(p + 1) is"
        " divisible by 8.\n2. Also, among the three consecutive integers p - 1,"
        " p, p + 1, exactly one is divisible by 3. Since p > 3 is prime, 3 does"
        " not divide p, so 3 divides either p - 1 or p + 1. Therefore 3 divides"
        " p^2 - 1.\n3. Since gcd(8, 3) = 1, 24 divides p^2 - 1. Now for 7^100 +"
        " 11^100 mod 24: 7^2 = 49 = 1 (mod 24) and 11^2 = 121 = 1 (mod 24), so"
        " 7^100 + 11^100 = 1^50 + 1^50 = 2 (mod 24)."
    ),
    "reasoning": (
        "A farmer has 3 baskets labeled 'Apples', 'Oranges', and 'Mixed'. Every"
        " single label is guaranteed to be incorrect. You may reach into only"
        " ONE basket and pull out a single piece of fruit without looking"
        " inside. Which basket should you pick from, and how can you uniquely"
        " determine the true contents of all three baskets?\n\nSolution: Pick"
        " one fruit from the basket labeled 'Mixed'. Because its label is"
        " wrong, it cannot contain a mix--it must contain exclusively apples or"
        " exclusively oranges. Suppose you draw an apple. Then the 'Mixed'"
        " basket is actually 'Apples'. Now consider the basket labeled"
        " 'Oranges': it cannot be 'Oranges' (wrong label) and cannot be"
        " 'Apples' (already taken), so it must be 'Mixed'. Finally, the basket"
        " labeled 'Apples' must contain 'Oranges'."
    ),
    "chinese": (
        "请用通俗易懂的语言解释量子纠缠与经典关联的本质区别，并说明为什么贝尔不等式"
        "（Bell's inequality）的实验违背排除了局域隐变量理论（local hidden"
        " variable theory）。\n\n经典关联就像把一双手套分别放进两个不透明的盒子里，"
        "寄给相距遥远的爱丽丝和鲍勃。当爱丽丝打开盒子看到左手套时，她立刻知道鲍勃"
        "的是右手套——但这只是因为手套的左右属性在装箱时就已经确定了。而在量子纠缠"
        "中，两个粒子的自旋在测量之前并不具备确定的经典值，它们处于联合叠加态。"
        "贝尔不等式给出了任何满足局域性与实在性的隐变量模型所能达到的关联上限，"
        "而阿斯佩等人的光学实验明确测得了超过该上限的关联值，证明微观世界无法用"
        "局域隐变量来描述。"
    ),
    "tool_calling": (
        "<|im_start|>system\nYou are a helpful assistant with access to"
        ' tools:\n<tools>\n{"type":"function","function":{"name":"get_weather","description":"Get'
        " current"
        ' weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"unit":{"type":"string","enum":["celsius","fahrenheit"]}},"required":["city"]}}}\n{"type":"function","function":{"name":"convert_currency","description":"Convert'
        ' currency","parameters":{"type":"object","properties":{"amount":{"type":"number"},"from_curr":{"type":"string"},"to_curr":{"type":"string"}},"required":["amount","from_curr","to_curr"]}}}\n</tools><|im_end|>\n<|im_start|>user\nWhat'
        " is the weather in Tokyo in celsius, and how much is 250 USD in"
        ' JPY?<|im_end|>\n<|im_start|>assistant\n<tool_call>\n{"name":'
        ' "get_weather", "arguments": {"city": "Tokyo", "unit":'
        ' "celsius"}}\n</tool_call>\n<tool_call>\n{"name": "convert_currency",'
        ' "arguments": {"amount": 250, "from_curr": "USD", "to_curr":'
        ' "JPY"}}\n</tool_call><|im_end|>'
    ),
})


def _make_long_passage(
    title: str,
    intro: str,
    sections: Sequence[tuple[str, Sequence[str]]],
    conclusion: str,
) -> str:
  """Assembles a structured multi-section technical or narrative passage."""
  parts = [f"# {title}\n\n{intro}"]
  for heading, paragraphs in sections:
    parts.append(f"## {heading}\n\n" + "\n\n".join(paragraphs))
  parts.append(f"## Summary\n\n{conclusion}")
  return "\n\n".join(parts)


def _make_agentic_trajectory(
    system_role: str,
    tools: Sequence[tuple[str, str, str]],
    user_query: str,
    steps: Sequence[tuple[str, str, str, str]],
    final_answer: str,
) -> str:
  """Builds a multi-tool agentic trajectory with <think> and <tool_call>."""
  tool_defs = "\n".join(
      json.dumps(
          {
              "type": "function",
              "function": {
                  "name": name,
                  "description": desc,
                  "parameters": {
                      "type": "object",
                      "properties": {"query": {"type": "string"}},
                      "required": ["query"],
                  },
              },
          },
          separators=(",", ":"),
      )
      for name, desc, _ in tools
  )
  parts = [
      (
          f"<|im_start|>system\n{system_role}\n<tools>\n{tool_defs}\n"
          "</tools><|im_end|>"
      ),
      f"<|im_start|>user\n{user_query}<|im_end|>",
  ]
  for thought, tool_name, args_json, response_json in steps:
    parts.append(
        "<|im_start|>assistant\n"
        f"<think>\n{thought}\n</think>\n"
        f'<tool_call>\n{{"name": "{tool_name}", "arguments": {args_json}}}\n'
        "</tool_call><|im_end|>"
    )
    parts.append(
        "<|im_start|>user\n"
        f"<tool_response>\n{response_json}\n</tool_response><|im_end|>"
    )
  parts.append(f"<|im_start|>assistant\n{final_answer}<|im_end|>")
  return "\n".join(parts)


def _build_standard_extra_prompts() -> dict[str, str]:
  """Returns 27 diverse prompts added on top of fast mode (32 total)."""
  prompts: dict[str, str] = {
      "code_python_async": (
          "Implement a bounded asyncio worker pool in Python 3.12 with"
          " exponential backoff, jitter, and graceful"
          " cancellation.\n```python\nimport asyncio\nimport random\nfrom"
          " collections.abc import Awaitable, Callable, Iterable\n\nasync def"
          " run_bounded(\n    items: Iterable[str],\n    worker:"
          " Callable[[str], Awaitable[dict]],\n    concurrency: int = 8,\n   "
          " max_retries: int = 3,\n) -> list[dict]:\n  sem ="
          " asyncio.Semaphore(concurrency)\n\n  async def _one(item: str) ->"
          " dict:\n    async with sem:\n      for attempt in"
          " range(max_retries):\n        try:\n          return await"
          " worker(item)\n        except TimeoutError:\n          if attempt =="
          " max_retries - 1:\n            raise\n          delay = (0.2 *"
          " (2**attempt)) + random.uniform(0.0, 0.1)\n          await"
          " asyncio.sleep(delay)\n      raise RuntimeError('unreachable')\n\n "
          " async with asyncio.TaskGroup() as tg:\n    tasks ="
          " [tg.create_task(_one(x)) for x in items]\n  return [t.result() for"
          " t in tasks]\n```\nUsing `TaskGroup` ensures that any unhandled"
          " exception cancels sibling tasks promptly while preserving"
          " structured concurrency guarantees."
      ),
      "code_rust_lifetimes": (
          "Write a zero-copy CSV record iterator in Rust that borrows slices"
          " directly from the input buffer without allocating per field.\n"
          "```rust\npub struct CsvFields<'a> {\n    rest: &'a str,\n    done:"
          " bool,\n}\n\nimpl<'a> CsvFields<'a> {\n    pub fn new(line: &'a str)"
          " -> Self {\n        Self { rest: line.trim_end_matches(['\\r',"
          " '\\n']), done: false }\n    }\n}\n\nimpl<'a> Iterator for"
          " CsvFields<'a> {\n    type Item = &'a str;\n    fn next(&mut self)"
          " -> Option<Self::Item> {\n        if self.done { return None; }\n"
          "        match self.rest.find(',') {\n            Some(idx) => {\n"
          "                let field = &self.rest[..idx];\n                "
          "self.rest = &self.rest[idx + 1..];\n                Some(field)\n"
          "            }\n            None => {\n                self.done ="
          " true;\n                Some(self.rest)\n            }\n        }\n"
          "    }\n}\n```\nBecause `Item = &'a str` shares the lifetime `'a` of"
          " the input slice, callers can collect or inspect fields with zero"
          " heap allocations."
      ),
      "code_sql_windows": (
          "Write a SQL query that computes each merchant's daily revenue,"
          " 7-day rolling average, and flags days exceeding 2.5x the rolling"
          " baseline.\n```sql\nWITH daily AS (\n  SELECT\n    merchant_id,\n"
          "    DATE(created_at) AS day,\n    SUM(amount_cents) / 100.0 AS"
          " revenue\n  FROM orders\n  WHERE status = 'SETTLED'\n  GROUP BY 1,"
          " 2\n),\nwindowed AS (\n  SELECT\n    merchant_id,\n    day,\n"
          "    revenue,\n    AVG(revenue) OVER (\n      PARTITION BY"
          " merchant_id\n      ORDER BY day\n      ROWS BETWEEN 7 PRECEDING AND"
          " 1 PRECEDING\n    ) AS rolling_7d_avg\n  FROM daily\n)\nSELECT\n"
          "  merchant_id,\n  day,\n  ROUND(revenue, 2) AS revenue,\n"
          "  ROUND(rolling_7d_avg, 2) AS baseline,\n  revenue > 2.5 *"
          " rolling_7d_avg AS is_spike\nFROM windowed\nWHERE rolling_7d_avg IS"
          " NOT NULL\nORDER BY day DESC, revenue DESC;\n```"
      ),
      "code_go_pipeline": (
          "Show a Go fan-out/fan-in pipeline with context cancellation that"
          " never leaks goroutines when a downstream consumer stops early.\n"
          "```go\nfunc FanOut(ctx context.Context, in <-chan int, workers int)"
          " <-chan int {\n\tout := make(chan int, workers)\n\tvar wg"
          " sync.WaitGroup\n\twg.Add(workers)\n\tfor i := 0; i < workers; i++"
          " {\n\t\tgo func() {\n\t\t\tdefer wg.Done()\n\t\t\tfor {\n\t\t\t\t"
          "select {\n\t\t\t\tcase <-ctx.Done():\n\t\t\t\t\treturn\n\t\t\t\t"
          "case v, ok := <-in:\n\t\t\t\t\tif !ok {\n\t\t\t\t\t\treturn\n\t\t\t"
          "\t\t}\n\t\t\t\t\tselect {\n\t\t\t\t\tcase out <- v * v:\n\t\t\t\t\t"
          "case <-ctx.Done():\n\t\t\t\t\t\treturn\n\t\t\t\t\t}\n\t\t\t\t}\n"
          "\t\t\t}\n\t\t}()\n\t}\n\tgo func() {\n\t\twg.Wait()\n\t\tclose(out)"
          "\n\t}()\n\treturn out\n}\n```"
      ),
      "code_ts_generics": (
          "Design a type-safe event emitter in TypeScript using mapped types"
          " so listener payload types are inferred automatically.\n"
          "```typescript\ntype EventMap = {\n  connect: { host: string; port:"
          " number };\n  metric: { name: string; value: number; ts: number };\n"
          "  close: { code: number; reason: string };\n};\n\nclass"
          " TypedEmitter<M extends Record<string, unknown>> {\n  private"
          " listeners: { [K in keyof M]?: Set<(payload: M[K]) => void> } ="
          " {};\n\n  on<K extends keyof M>(event: K, fn: (payload: M[K]) =>"
          " void): () => void {\n    const bucket = (this.listeners[event] ??="
          " new Set());\n    bucket.add(fn);\n    return () =>"
          " bucket.delete(fn);\n  }\n\n  emit<K extends keyof M>(event: K,"
          " payload: M[K]): void {\n    this.listeners[event]?.forEach((fn) =>"
          " fn(payload));\n  }\n}\n```"
      ),
      "math_linear_algebra": (
          "Let A be a real symmetric 3x3 matrix with eigenvalues 5, 2, and -1."
          " Prove that for every unit vector x in R^3, -1 <= x^T A x <= 5, and"
          " characterize when equality holds.\n\nBy the Spectral Theorem, there"
          " exists an orthogonal matrix Q = [v1, v2, v3] whose columns form an"
          " orthonormal eigenbasis with A = Q diag(5, 2, -1) Q^T. Set y = Q^T"
          " x; since Q is orthogonal, ||y||_2^2 = ||x||_2^2 = 1. Then x^T A x ="
          " 5 y_1^2 + 2 y_2^2 - y_3^2. Since y_1^2 + y_2^2 + y_3^2 = 1 and each"
          " y_i^2 >= 0, we obtain -1(y_1^2 + y_2^2 + y_3^2) <= 5 y_1^2 + 2"
          " y_2^2 - y_3^2 <= 5(y_1^2 + y_2^2 + y_3^2). Upper equality holds iff"
          " y_2 = y_3 = 0 (x = +/- v1); lower equality holds iff y_1 = y_2 = 0"
          " (x = +/- v3)."
      ),
      "math_probability": (
          "A rare manufacturing defect occurs in 0.4% of chips. A test detects"
          " a defective chip with 98% sensitivity and clears a good chip with"
          " 95% specificity. If a chip fails two independent tests in a row,"
          " what is the posterior probability that it is defective?\n\nLet D be"
          " the event the chip is defective, P(D) = 0.004, P(~D) = 0.996. For"
          " two independent positive tests (++): P(++ | D) = 0.98^2 = 0.9604;"
          " P(++ | ~D) = 0.05^2 = 0.0025. By Bayes' theorem:\nP(D | ++) ="
          " (0.004 * 0.9604) / (0.004 * 0.9604 + 0.996 * 0.0025) = 0.0038416 /"
          " (0.0038416 + 0.00249) = 0.0038416 / 0.0063316 ~= 0.6067 (60.7%)."
          " Even after two positive tests, nearly 39% of flagged chips are"
          " false positives because the base rate is so small."
      ),
      "math_calculus": (
          "Show that the Gamma function Gamma(s) = integral_0^inf t^(s-1) e^-t"
          " dt satisfies Gamma(s+1) = s Gamma(s) for all s > 0, and deduce"
          " Gamma(n+1) = n! for non-negative integers n.\n\nIntegrate by parts"
          " on [eps, R] with u = t^s and dv = e^-t dt, so du = s t^(s-1) dt and"
          " v = -e^-t:\nintegral_eps^R t^s e^-t dt = [-t^s e^-t]_eps^R + s"
          " integral_eps^R t^(s-1) e^-t dt.\nAs eps -> 0+, eps^s e^-eps -> 0"
          " because s > 0. As R -> inf, R^s e^-R -> 0 since exponential decay"
          " dominates any polynomial power. Hence the boundary term vanishes"
          " and Gamma(s+1) = s Gamma(s). Since Gamma(1) = integral_0^inf e^-t"
          " dt = 1, induction yields Gamma(n+1) = n!."
      ),
      "math_combinatorics": (
          "Derive the number of derangements D_n of n labeled items using"
          " inclusion-exclusion and find lim_{n->inf} D_n / n!.\n\nLet A_i be"
          " the set of permutations fixing element i. For any subset S of size"
          " k, |intersection_{i in S} A_i| = (n - k)!. There are C(n, k) such"
          " subsets. By inclusion-exclusion:\nD_n = n! - sum_{k=1}^n (-1)^(k-1)"
          " C(n, k) (n - k)! = n! * sum_{k=0}^n (-1)^k / k!.\nDividing by n!"
          " gives the truncated Taylor series of e^-1, so D_n / n! -> 1/e ~="
          " 0.367879."
      ),
      "math_graph_theory": (
          "Prove that Dijkstra's algorithm computes exact shortest paths on a"
          " directed graph with non-negative edge weights.\n\nInduction on the"
          " set S of finalized vertices: assume every v in S has d[v] ="
          " delta(s, v). Suppose u is the next vertex extracted from the"
          " priority queue with minimum tentative distance d[u]. Consider any"
          " shortest path P from s to u, and let (x, y) be the first edge on P"
          " leaving S (x in S, y not in S). Because all edge weights are"
          " non-negative, delta(s, y) <= delta(s, u). When x was finalized,"
          " edge (x, y) was relaxed, so d[y] <= d[x] + w(x, y) = delta(s, x) +"
          " w(x, y) = delta(s, y) <= delta(s, u) <= d[u]. Since u had minimum"
          " key among vertices outside S, d[u] <= d[y], forcing d[u] ="
          " delta(s, u)."
      ),
      "think_scheduling": (
          "<|im_start|>user\nFive jobs A, B, C, D, E take 2, 4, 3, 1, and 5"
          " hours respectively on a single machine. Constraints: B must finish"
          " before D starts; E must start after A finishes; C cannot be first"
          " or last. Minimize total completion time"
          " sum(C_i).<|im_end|>\n<|im_start|>assistant\n<think>\nTo minimize"
          " sum of completion times on a single machine, Shortest Processing"
          " Time (SPT) is optimal without constraints: D(1), A(2), C(3), B(4),"
          " E(5). Check constraints:\n1. B before D: violated! Putting B(4)"
          " immediately before D(1) forms a coupled block (B, D) with average"
          " processing time (4+1)/2 = 2.5.\n2. Compare average times: A(2) <"
          " (B,D)(2.5) < C(3) < E(5). Let's test order A, B, D, C, E.\n3. Check"
          " E after A: satisfied. Check C not first or last: C is 4th,"
          " satisfied.\n4. Completion times for A, B, D, C, E: A=2, B=6, D=7,"
          " C=10, E=15 -> sum = 40.\n5. Could A, C, B, D, E beat it? C=5, B=9,"
          " D=10, E=15 -> sum = 2+5+9+10+15 = 41 > 40. Could B, D, A, C, E beat"
          " it? 4+5+7+10+15 = 41 > 40. Thus A, B, D, C, E with sum 40 is"
          " optimal.\n</think>\nThe optimal schedule is **A -> B -> D -> C ->"
          " E**, with completion times 2, 6, 7, 10, and 15 hours (total = 40"
          " hours).<|im_end|>"
      ),
      "think_debugging": (
          "<|im_start|>user\nOur service uses cache-aside with Redis and"
          " Postgres. On writes we update Postgres then DELETE the Redis key."
          " Yet under high concurrency, users occasionally see stale values"
          " cached for the full 10-minute TTL. Why?<|im_end|>\n"
          "<|im_start|>assistant\n<think>\nTrace interleaving of Reader R and"
          " Writer W:\n1. Cache key K is initially missing (cold or expired).\n"
          "2. Reader R misses Redis and queries Postgres, reading old value"
          " V1.\n3. Before R writes to Redis, Writer W updates Postgres to V2"
          " and calls DEL K (a no-op because K is not yet populated).\n4."
          " Reader R resumes and executes SET K V1 EX 600.\nNow Redis holds"
          " stale V1 for 10 minutes even though Postgres has V2!\nHow to fix?"
          " Options: (a) store monotonic version/LSN in cache and use a Lua"
          " script to only SET if incoming version > stored version, (b) use"
          " short TTL + probabilistic early refresh, or (c) delayed double"
          " delete / CDC log-based invalidation.\n</think>\nThis is the classic"
          " read-miss vs. write-invalidation race: a slow reader fetches old"
          " value V1 from Postgres, a concurrent writer commits V2 and deletes"
          " the empty cache key, and then the slow reader populates Redis with"
          " V1. Fix it by tagging cached entries with a monotonic row version"
          " (or updated_at + LSN) and using a Redis Lua script that rejects"
          " older writes, or drive cache updates from Postgres CDC."
          "<|im_end|>"
      ),
      "think_physics": (
          "<|im_start|>user\nA 2 kg block slides down a 30-degree incline of"
          " length 4 m with kinetic friction coefficient mu_k = 0.25. Find its"
          " speed at the bottom (g = 9.8 m/s^2).<|im_end|>\n"
          "<|im_start|>assistant\n<think>\nForces along the incline:\n- Gravity"
          " component: m g sin(30) = 2 * 9.8 * 0.5 = 9.8 N.\n- Normal force:"
          " N = m g cos(30) = 2 * 9.8 * 0.8660 = 16.974 N.\n- Friction:"
          " f_k = mu_k N = 0.25 * 16.974 = 4.2435 N.\nNet acceleration:"
          " a = g (sin(30) - mu_k cos(30)) = 9.8 * (0.5 - 0.2165) = 9.8 *"
          " 0.2835 = 2.778 m/s^2.\nUsing v^2 = 2 a d = 2 * 2.778 * 4 = 22.226"
          " m^2/s^2 -> v = sqrt(22.226) = 4.714 m/s.\nEnergy cross-check:"
          " Delta PE = m g (4 sin 30) = 2 * 9.8 * 2 = 39.2 J. Work by friction"
          " = -4.2435 * 4 = -16.974 J. KE = 22.226 J -> v = sqrt(2 * 22.226 /"
          " 2) = 4.714 m/s. Matches.\n</think>\nThe block reaches the bottom at"
          " approximately **4.71 m/s**.<|im_end|>"
      ),
      "think_logic_grid": (
          "<|im_start|>user\nFour engineers (Lin, Maya, Omar, Priya) each use a"
          " distinct language (C++, Go, Python, Rust) and sit in a row 1..4."
          " Clues: (1) Rust sits immediately left of Go. (2) Maya uses Python"
          " and does not sit at an end. (3) Omar sits at seat 4. (4) Lin does"
          " not use Rust. Determine each seat, person, and"
          " language.<|im_end|>\n<|im_start|>assistant\n<think>\nSeats: 1, 2,"
          " 3, 4. Omar = seat 4. Maya = Python, in {2, 3}.\nRust is immediately"
          " left of Go -> pair (Rust, Go) occupies (1,2), (2,3), or (3,4).\n-"
          " If Maya is at seat 2, (Rust, Go) cannot be (1,2) or (2,3), so it"
          " must be (3,4). Then Omar(4)=Go, seat 3=Rust, seat 1=C++. Who is at"
          " 1 and 3? Lin and Priya. Clue 4 says Lin != Rust, so Lin=seat 1"
          " (C++), Priya=seat 3 (Rust). Check all clues: valid!\n- What if Maya"
          " is at seat 3? Then (Rust, Go) must be (1,2), leaving Omar(4)=C++."
          " Seat 1=Rust, seat 2=Go. Since Lin != Rust, Priya=seat 1 (Rust),"
          " Lin=seat 2 (Go). Check all clues: (1) Rust(1) left of Go(2) ok; (2)"
          " Maya(3) Python not end ok; (3) Omar(4) ok; (4) Lin(Go) != Rust"
          " ok.\nWait: both configurations satisfy all four clues! Good"
          " catch—always verify uniqueness.\n</think>\nThere are **two valid"
          " solutions** consistent with the four clues:\n1. Seat 1: Lin (C++),"
          " Seat 2: Maya (Python), Seat 3: Priya (Rust), Seat 4: Omar (Go).\n2."
          " Seat 1: Priya (Rust), Seat 2: Lin (Go), Seat 3: Maya (Python), Seat"
          " 4: Omar (C++).<|im_end|>"
      ),
      "think_complexity": (
          "<|im_start|>user\nProve that dynamic array append with 2x growth"
          " takes O(1) amortized time using the potential method.<|im_end|>\n"
          "<|im_start|>assistant\n<think>\nDefine potential Phi(n, c) = 2n - c"
          " where n is current size and c is capacity (with c >= n >= c/2 after"
          " first growth, so Phi >= 0; initialize Phi(0, 0) = 0).\nCase 1: no"
          " resize (n < c). Actual cost = 1. Delta Phi = (2(n+1) - c) - (2n -"
          " c) = 2. Amortized cost = 1 + 2 = 3.\nCase 2: resize (n = c)."
          " Allocate 2c, copy c elements, insert 1 -> actual cost = c + 1."
          " New size c+1, new capacity 2c. Phi_before = 2c - c = c. Phi_after ="
          " 2(c+1) - 2c = 2. Delta Phi = 2 - c. Amortized cost = (c + 1) +"
          " (2 - c) = 3.\nIn both cases, amortized cost is 3 = O(1).\n"
          "</think>\nUsing the potential function Phi(n, c) = 2n - c, every"
          " append—whether or not it triggers a 2x reallocation—has an"
          " amortized cost of exactly **3 = O(1)**.<|im_end|>"
      ),
      "chinese_distributed": (
          "请详细解释 Raft 共识算法如何通过任期（Term）、投票限制和日志匹配特性"
          "（Log Matching Property）同时保证安全性（Safety）与活性（Liveness），"
          "并说明为什么新当选的 Leader 不能直接提交前任任期遗留的日志条目。\n\n"
          "在 Raft 中，每个节点维护单调递增的当前任期号。每次选举中，候选人必须"
          "向集群发送 RequestVote RPC，只有日志至少与投票者一样新的候选人才能"
          "获得选票（比较最后一条日志的任期，若相同则比较索引）。这保证了任何"
          "已提交的日志条目必然存在于未来所有 Leader 的日志中。然而，如果 Leader"
          " 仅凭多数派复制就提交旧任期的日志，在特定网络分区与节点崩溃交替场景下，"
          "该条目仍可能被后续更高任期的 Leader 覆盖。因此 Raft 规定：Leader 只能"
          "通过计算副本数提交当前任期的日志；一旦当前任期的某条日志提交，依据"
          "日志匹配特性，之前所有旧任期的日志条目也会被间接安全地提交。"
      ),
      "chinese_quantization": (
          "在移动端大语言模型推理中，为什么长上下文解码阶段通常是内存带宽受限"
          "（Memory-Bandwidth Bound）而非算力受限？将注意力层的 KV Cache 从 FP16"
          " 量化为对称逐张量 INT8 后，会对显存占用、带宽吞吐和数值精度带来哪些"
          "具体权衡？\n\n在自回归解码阶段，每生成一个新 token，注意力层都需要读取"
          "此前所有历史 token 的 Key 和 Value 向量，计算密度极低，因此性能瓶颈"
          "主要取决于从 DRAM 读取 KV Cache 的带宽。采用对称 INT8 量化（scale"
          " > 0，"
          "zero_point = 0）后，KV Cache 体积和读取流量直接减半，可显著扩展手机端"
          "支持的最大上下文长度并提升长文本解码速度。精度方面，K 向量经过 RoPE"
          " 旋转后分布相对平稳，而 V 向量在部分注意力汇聚（attention sink）位置"
          "可能出现极端离群值；通过校准集统计 p99.99、p99.9 或 MSE 最优截断阈值，"
          "可以在控制离群截断误差的同时为常规激活保留充足的 8-bit 分辨率。"
      ),
      "chinese_multiturn": (
          "<|im_start|>user\n我们需要设计一个每秒处理 50 万条事件的日志收集队列，"
          "要求不丢数据且支持按租户回放。应该如何选型和分区？<|im_end|>\n"
          "<|im_start|>assistant\n建议采用追加写日志架构（类似 Kafka 分区模型）："
          "按 `tenant_id` 做一致性哈希分区，单分区内顺序写盘以利用操作系统页缓存"
          "与零拷贝发送；副本因子设为 3 且 `min.insync.replicas=2`，生产者开启"
          "`acks=all` 与幂等序列号。<|im_end|>\n"
          "<|im_start|>user\n如果某个大租户流量突发，占了总流量的 40%，单个分区"
          "成为热点怎么办？<|im_end|>\n"
          "<|im_start|>assistant\n可以引入二级分片键 `tenant_id#shard`，对热点租户"
          "动态拆分为 N 个子分区（例如 N=16），消费端按事件时间戳或聚合键归并；"
          "同时在接入层为租户配置令牌桶配额与独立背压队列，防止热点租户拖垮"
          "同集群中小租户的尾延迟。<|im_end|>"
      ),
      "chinese_thinking": (
          "<|im_start|>user\n一个水池有甲、乙两个进水管和一个丙排水管。单开甲管"
          " 6 小时注满，单开乙管 8 小时注满，单开丙管 12 小时排空。若三管同时"
          "打开，多少小时可以注满水池？<|im_end|>\n"
          "<|im_start|>assistant\n<think>\n设水池总容量为 1。\n"
          "- 甲管速率：1/6 / 小时\n- 乙管速率：1/8 / 小时\n"
          "- 丙管排水速率：1/12 / 小时\n"
          "三管同时打开的净进水速率 = 1/6 + 1/8 - 1/12。\n"
          "通分到 24：(4 + 3 - 2) / 24 = 5/24 / 小时。\n"
          "注满所需时间 = 1 / (5/24) = 24/5 = 4.8 小时（即 4 小时 48 分钟）。\n"
          "</think>\n三管同时打开需要 **4.8 小时**（4 小时 48 分钟）注满水池。"
          "<|im_end|>"
      ),
      "chat_code_review": (
          "<|im_start|>user\nCan you review this Python memoization helper?\n"
          "```python\ndef memoize(fn):\n  cache = {}\n  def wrapper(*args):\n"
          "    if args not in cache:\n      cache[args] = fn(*args)\n"
          "    return cache[args]\n  return wrapper\n```<|im_end|>\n"
          "<|im_start|>assistant\nThree main issues: (1) unbounded memory"
          " growth—there is no eviction policy; (2) not thread-safe under"
          " concurrent misses; (3) drops function metadata without"
          " `functools.wraps(fn)` and ignores keyword arguments. Prefer"
          " `functools.lru_cache(maxsize=1024)`.<|im_end|>\n"
          "<|im_start|>user\nWhat if the cached values are large NumPy arrays"
          " and we want a 256 MiB byte budget instead of an entry count?"
          "<|im_end|>\n"
          "<|im_start|>assistant\nUse an `OrderedDict` guarded by a"
          " `threading.RLock`, tracking `current_bytes += val.nbytes` on insert"
          " and evicting least-recently-used entries with `popitem(last=False)`"
          " until `current_bytes <= max_bytes`. Also handle single entries"
          " larger than `max_bytes` by bypassing the cache.<|im_end|>"
      ),
      "chat_architecture": (
          "<|im_start|>user\nShould we use event sourcing for our billing"
          " ledger or stick with relational CRUD tables?<|im_end|>\n"
          "<|im_start|>assistant\nBilling ledgers are one of the strongest fits"
          " for append-only event/journal tables because auditability,"
          " idempotent retries, and point-in-time balance reconstruction are"
          " core requirements. However, you do not need a complex distributed"
          " event store: an immutable SQL `ledger_entries` table with a"
          " materialized `account_balances` projection updated in the same ACID"
          " transaction gives you both auditability and simple queries."
          "<|im_end|>\n"
          "<|im_start|>user\nHow do we prevent double-charging when a client"
          " retries a timed-out HTTP request?<|im_end|>\n"
          "<|im_start|>assistant\nRequire a client-generated `idempotency_key`"
          " with a UNIQUE constraint on `(account_id, idempotency_key)` in the"
          " ledger table. On duplicate key conflict, return the previously"
          " committed entry instead of inserting a second debit.<|im_end|>"
      ),
      "tool_db_analytics": _make_agentic_trajectory(
          system_role="You are a data analytics assistant with SQL tools.",
          tools=[
              ("list_tables", "List tables in a schema", ""),
              ("run_sql", "Execute read-only SQL query", ""),
          ],
          user_query=(
              "Check why checkout conversion dropped yesterday compared to the"
              " prior 7-day average."
          ),
          steps=[
              (
                  "First inspect available tables in the commerce schema.",
                  "list_tables",
                  '{"query": "commerce"}',
                  '{"tables": ["checkout_events", "payment_errors"]}',
              ),
              (
                  (
                      "Query yesterday's funnel conversion and payment error"
                      " breakdown by gateway."
                  ),
                  "run_sql",
                  (
                      '{"query": "SELECT gateway, COUNT(*) AS errs FROM'
                      " payment_errors WHERE ds = '2026-11-30' GROUP BY 1\"}"
                  ),
                  (
                      '{"rows": [["gateway_a", 4120], ["gateway_b", 83]],'
                      ' "baseline_gateway_a": 95}'
                  ),
              ),
          ],
          final_answer=(
              "Checkout conversion dropped due to a 43x spike in payment errors"
              " on `gateway_a` (4,120 errors vs. 95 daily baseline) while"
              " `gateway_b` remained normal."
          ),
      ),
      "tool_travel_planner": _make_agentic_trajectory(
          system_role="You are a travel planning assistant.",
          tools=[
              ("search_flights", "Search nonstop flights", ""),
              ("check_calendar", "Check user calendar availability", ""),
          ],
          user_query=(
              "Find a nonstop morning flight from SFO to SEA next Tuesday that"
              " does not conflict with my 9 AM standup."
          ),
          steps=[
              (
                  "Check calendar events for next Tuesday morning.",
                  "check_calendar",
                  '{"query": "2026-12-08 morning"}',
                  '{"busy": ["09:00-09:30 Team Standup"]}',
              ),
              (
                  "Search nonstop SFO->SEA flights departing after 10:00 AM.",
                  "search_flights",
                  '{"query": "SFO SEA 2026-12-08 nonstop >=10:00"}',
                  (
                      '{"flights": [{"id": "AS1042", "dep": "10:35", "arr":'
                      ' "12:50", "price_usd": 148}]}'
                  ),
              ),
          ],
          final_answer=(
              "Flight AS1042 departs SFO at 10:35 AM and arrives SEA at 12:50"
              " PM ($148), leaving ample time after your 9:00-9:30 AM standup."
          ),
      ),
      "passage_raft": _make_long_passage(
          title="Raft Consensus Protocol in Practice",
          intro=(
              "Distributed databases rely on replicated state machines so that"
              " a cluster of commodity servers can tolerate machine crashes"
              " and network partitions without losing committed writes. Raft"
              " decomposes consensus into three orthogonal subproblems: leader"
              " election, log replication, and safety."
          ),
          sections=[
              (
                  "Leader Election and Randomized Timeouts",
                  [
                      (
                          "Time in Raft is partitioned into arbitrarily long"
                          " terms numbered with consecutive integers. Every"
                          " server begins in the follower state and listens"
                          " for periodic AppendEntries heartbeats from the"
                          " current leader. If a follower receives no message"
                          " before its randomized election timeout expires,"
                          " it increments its current term, transitions to"
                          " candidate, votes for itself, and broadcasts"
                          " RequestVote RPCs to all peers."
                      ),
                      (
                          "Randomizing election timeouts across an interval"
                          " such as 150-300 ms dramatically reduces split"
                          " votes. Even when two candidates start elections"
                          " simultaneously, one typically times out earlier"
                          " in the next round and secures a strict majority."
                          " Pre-Vote extensions further prevent partitioned"
                          " nodes from inflating cluster terms upon"
                          " reconnecting."
                      ),
                  ],
              ),
              (
                  "Log Replication and Consistency",
                  [
                      (
                          "Clients send commands to the leader, which appends"
                          " each command as a new entry tagged with the"
                          " current term and index. The leader issues parallel"
                          " AppendEntries RPCs containing the preceding entry's"
                          " index and term. Followers reject the RPC if their"
                          " log does not contain a matching predecessor,"
                          " causing the leader to decrement nextIndex (or jump"
                          " back using conflict-term hints) until the logs"
                          " converge."
                      ),
                      (
                          "Once a majority of servers acknowledge the entry,"
                          " the leader advances its commitIndex, applies the"
                          " command to its local state machine, and returns"
                          " the result to the client. Followers learn of the"
                          " updated commitIndex in subsequent heartbeats and"
                          " apply entries in identical order."
                      ),
                  ],
              ),
              (
                  "Log Compaction and Snapshots",
                  [
                      (
                          "Unbounded logs eventually exhaust disk space and"
                          " slow crash recovery. Raft nodes periodically"
                          " serialize their state machine up to a given"
                          " lastIncludedIndex and lastIncludedTerm, discarding"
                          " earlier log entries. When a lagging follower needs"
                          " entries already compacted away, the leader streams"
                          " the snapshot via InstallSnapshot RPCs before"
                          " resuming normal incremental log replication."
                      ),
                  ],
              ),
          ],
          conclusion=(
              "By enforcing strong leadership and strict log prefix matching,"
              " Raft achieves linearizable consensus with an implementation"
              " footprint that engineers can reason about, test with"
              " deterministic simulation, and operate reliably in production."
          ),
      ),
      "passage_kv_quant": _make_long_passage(
          title="KV Cache Quantization for Long-Context Transformers",
          intro=(
              "Modern autoregressive Transformers cache projected Key and Value"
              " tensors for every past token so decode steps avoid recomputing"
              " the entire prompt. At 128K-1M context lengths, however, the KV"
              " cache dominates both device RAM and memory bandwidth."
          ),
          sections=[
              (
                  "Memory Bandwidth Bottleneck During Decode",
                  [
                      (
                          "During single-token generation, each attention layer"
                          " performs a matrix-vector product between one query"
                          " vector and thousands of cached keys and values."
                          " Because arithmetic intensity is low, mobile GPUs"
                          " and CPUs spend most of their latency waiting on"
                          " DRAM transfers rather than ALU execution. Halving"
                          " KV precision from FP16 to INT8 reduces both"
                          " storage footprint and memory traffic by 2x."
                      ),
                      (
                          "Query-Sparse Attention (QSA) further reduces decode"
                          " work by selecting a top-k subset of compressed"
                          " key blocks via a lightweight indexer. Combining"
                          " QSA with symmetric INT8 KV caches keeps on-device"
                          " memory tractable even for multi-hundred-kilotoken"
                          " sessions."
                      ),
                  ],
              ),
              (
                  "Outlier Distributions and Calibration Trade-Offs",
                  [
                      (
                          "Post-RoPE Key tensors and Value tensors exhibit"
                          " distinct statistical profiles across layers. Early"
                          " and final layers frequently develop heavy-tailed"
                          " Value outliers concentrated on initial attention"
                          " sink tokens or punctuation tokens. Naive max-abs"
                          " scaling stretches the quantization grid to cover a"
                          " single extreme outlier, starving the remaining"
                          " 99.9% of activations of resolution."
                      ),
                      (
                          "Calibration with diverse prompts—spanning code,"
                          " mathematics, multilingual prose, tool schemas, and"
                          " long reasoning chains—exposes realistic outlier"
                          " tails. Comparing p99.99, p99.9, and MSE-optimal"
                          " clipping lets practitioners balance tail fidelity"
                          " against quantization noise per layer without"
                          " retraining."
                      ),
                  ],
              ),
          ],
          conclusion=(
              "Symmetric per-tensor INT8 KV quantization (zero_point = 0) maps"
              " cleanly onto XNNPACK and ML Drift kernels, delivering 2x KV"
              " memory savings with minimal quality degradation when calibrated"
              " on representative prompts."
          ),
      ),
      "passage_compilers": _make_long_passage(
          title="SSA Form and Modern Compiler Optimization Passes",
          intro=(
              "Optimizing compilers translate high-level source code into fast"
              " machine instructions by representing programs in Static Single"
              " Assignment (SSA) intermediate representation, where every"
              " virtual register is assigned at exactly one program point."
          ),
          sections=[
              (
                  "Dominance Frontiers and Phi Nodes",
                  [
                      (
                          "Converting a control-flow graph to SSA inserts phi"
                          " pseudo-instructions at join blocks where multiple"
                          " definitions of a variable converge. Using the"
                          " dominator tree and iterated dominance frontiers,"
                          " minimal SSA placement runs in near-linear time"
                          " and makes def-use chains explicit without costly"
                          " iterative dataflow analysis."
                      ),
                      (
                          "With explicit def-use edges, Sparse Conditional"
                          " Constant Propagation (SCCP), Global Value"
                          " Numbering (GVN), and Dead Code Elimination (DCE)"
                          " compose cleanly and run rapidly even on large"
                          " translation units."
                      ),
                  ],
              ),
              (
                  "Loop Vectorization and Register Allocation",
                  [
                      (
                          "After scalar cleanup, loop optimizers analyze"
                          " induction variables and memory dependence distances"
                          " to pack scalar iterations into SIMD lanes (NEON,"
                          " AVX2, or SVE). Vectorization profitability models"
                          " weigh alignment overhead, gather/scatter cost, and"
                          " trip-count uncertainty before transforming loops."
                      ),
                      (
                          "Finally, backend register allocators map unbounded"
                          " SSA virtual registers onto finite physical register"
                          " files via graph coloring or linear scan, inserting"
                          " spill/reload instructions at cold basic blocks and"
                          " coalescing copy instructions to avoid redundant"
                          " moves."
                      ),
                  ],
              ),
          ],
          conclusion=(
              "SSA-based IRs unify analysis and transformation across middle"
              " and backend stages, enabling predictable code generation across"
              " CPU and accelerator targets."
          ),
      ),
      "passage_storage": _make_long_passage(
          title="LSM-Trees vs. B+-Trees in Storage Engines",
          intro=(
              "Database storage engines trade off read latency, write"
              " throughput, and space amplification. B+-trees update fixed-size"
              " pages in place, whereas Log-Structured Merge-trees (LSM-trees)"
              " buffer mutations in memory and flush sorted immutable runs."
          ),
          sections=[
              (
                  "Write Path and Amplification",
                  [
                      (
                          "In a B+-tree, inserting a random key requires"
                          " locating the target leaf page, modifying a few"
                          " bytes, writing a WAL record, and eventually"
                          " flushing the entire 4-16 KiB dirty page to flash."
                          " An LSM-tree appends to the WAL and inserts into an"
                          " in-memory skip list (MemTable). When full, the"
                          " MemTable flushes sequentially as an immutable"
                          " SSTable, turning random writes into sequential I/O."
                      ),
                      (
                          "Background compaction merges overlapping SSTables"
                          " to bound read fan-out and reclaim deleted keys."
                          " Leveled compaction minimizes space amplification"
                          " (~1.1x) at higher write amplification, whereas"
                          " size-tiered compaction favors heavy write ingest at"
                          " the expense of temporary disk overhead."
                      ),
                  ],
              ),
              (
                  "Accelerating Point Lookups and Range Scans",
                  [
                      (
                          "Because a key might reside in any level of an"
                          " LSM-tree, point lookups check per-SSTable Bloom"
                          " filters (typically 10 bits per key for ~1% false"
                          " positive rate) before reading index and data"
                          " blocks. Prefix Bloom filters similarly accelerate"
                          " short range scans over composite keys, narrowing"
                          " the read-latency gap with B+-trees."
                      ),
                  ],
              ),
          ],
          conclusion=(
              "Choosing between B+-trees and LSM-trees depends on workload"
              " ratio, flash endurance, and tail-latency SLOs; hybrid designs"
              " increasingly combine write-optimized tiers with cache-friendly"
              " read structures."
          ),
      ),
  }
  return prompts


def _build_high_accuracy_extra_prompts() -> dict[str, str]:
  """Returns 32 additional prompts for high_accuracy mode (64 total)."""
  prompts: dict[str, str] = {}

  # 1. Six long technical and narrative passages (~1.5K-2.5K tokens each).
  prompts["long_gpu_memory"] = _make_long_passage(
      title="GPU Memory Hierarchies, Occupancy, and Roofline Optimization",
      intro=(
          "High-performance GPU kernels are governed less by peak FLOP/s than"
          " by how effectively they move data through the memory hierarchy."
          " Understanding registers, shared memory/SRAM, L2 caches, and HBM"
          " bandwidth is essential for writing fast matrix multiplication and"
          " fused attention kernels."
      ),
      sections=[
          (
              "Physical Memory Tiers and Bandwidth Ratios",
              [
                  (
                      "Modern GPUs expose a steep memory pyramid. At the base"
                      " sits High Bandwidth Memory (HBM) or LPDDR on mobile"
                      " SoCs, delivering hundreds of GB/s to several TB/s at"
                      " latencies of 200-400 cycles. Above DRAM lies a shared"
                      " L2 cache of tens of megabytes, followed by per-SM"
                      " configurable L1/shared memory (SRAM) of 64-228 KiB"
                      " with ~20-30 cycle latency and an order of magnitude"
                      " higher aggregate bandwidth. At the apex sits the"
                      " register file, supplying multiple operands per cycle"
                      " directly to tensor and vector ALUs."
                  ),
                  (
                      "Because arithmetic throughput has scaled far faster"
                      " than DRAM bandwidth over the last decade, the machine"
                      " balance point (FLOP/s divided by bytes/s) often"
                      " exceeds 150-300 ops/byte for FP16/BF16 tensor cores."
                      " Any kernel whose operational intensity falls below"
                      " this ridge point is strictly memory-bandwidth bound:"
                      " doubling ALU speed will not improve wall-clock time"
                      " unless bytes transferred from DRAM are reduced."
                  ),
              ],
          ),
          (
              "Coalescing, Bank Conflicts, and Warp Scheduling",
              [
                  (
                      "Global memory controllers service requests in 32-byte"
                      " or 128-byte cache-line transactions. When 32 threads"
                      " in a warp access contiguous 4-byte floats aligned to"
                      " a 128-byte boundary, the hardware coalesces all 32"
                      " loads into a single memory transaction. Strided or"
                      " scattered accesses fracture into dozens of partial"
                      " transactions, wasting bus bandwidth and polluting L2."
                  ),
                  (
                      "On-chip shared memory is partitioned into 32 4-byte"
                      " banks. If multiple threads in a warp address distinct"
                      " words mapped to the same bank, accesses serialize."
                      " Padding 2D shared-memory tiles by one extra element"
                      " per row or applying XOR swizzling eliminates bank"
                      " conflicts during matrix transposes and WMMA loads."
                  ),
                  (
                      "Warp schedulers hide memory latency by rapidly"
                      " switching between resident warps without context-"
                      "switch overhead. However, excessive register usage or"
                      " large shared-memory allocations per thread block"
                      " reduce occupancy—the fraction of active warps per SM."
                      " Optimal kernels balance register blocking (for data"
                      " reuse) against enough resident warps to keep memory"
                      " pipelines saturated."
                  ),
              ],
          ),
          (
              "Fused Tiling and FlashAttention",
              [
                  (
                      "Standard scaled dot-product attention materializes the"
                      " N x N attention score matrix in HBM, requiring O(N^2)"
                      " memory and O(N^2) HBM reads/writes. For N = 32,768,"
                      " storing FP16 attention weights alone would consume"
                      " 2 GiB per head. FlashAttention restructures the"
                      " computation into tiled blocks of Q, K, and V loaded"
                      " into SRAM, maintaining running per-row softmax"
                      " maxima and normalization denominators."
                  ),
                  (
                      "When a new key/value tile produces a larger logit"
                      " maximum m_new, the kernel rescales the previously"
                      " accumulated output tile by exp(m_old - m_new) before"
                      " adding the new tile's weighted values. Because the"
                      " N x N matrix never touches HBM, memory usage drops to"
                      " O(N) and wall-clock speed improves by 2x-4x on long"
                      " sequences."
                  ),
              ],
          ),
          (
              "Quantized Kernels and Mobile GPU Constraints",
              [
                  (
                      "On mobile GPUs such as Adreno and Mali, unified LPDDR"
                      " bandwidth is shared with the CPU, display controller,"
                      " and ISP, making bandwidth conservation even more"
                      " critical. Storing weights in INT4 and KV caches in"
                      " INT8 cuts DRAM traffic dramatically, provided"
                      " dequantization fuses directly into the register-level"
                      " dot product rather than writing intermediate FP16"
                      " tensors back to memory."
                  ),
                  (
                      "Careful subgroup shuffling, vectorized 4-element"
                      " loads, and double-buffered tile prefetching allow"
                      " quantized attention kernels to approach hardware"
                      " memory bandwidth limits while staying within mobile"
                      " thermal envelopes."
                  ),
              ],
          ),
      ],
      conclusion=(
          "Roofline analysis provides a disciplined methodology: measure"
          " achieved bytes/s and FLOP/s, fuse memory-bound elementwise and"
          " softmax stages, eliminate bank conflicts, and shrink operand"
          " bitwidth where accuracy permits."
      ),
  )

  prompts["long_attention_sinks"] = _make_long_passage(
      title="Attention Sinks, RoPE Scaling, and Long-Context KV Dynamics",
      intro=(
          "Extending Transformer context windows from 4K to 256K+ tokens"
          " exposes subtle numerical phenomena that rarely appear on short"
          " benchmarks. Among the most consequential are attention sinks,"
          " rotary position embedding frequency aliasing, and layer-dependent"
          " Value outlier growth."
      ),
      sections=[
          (
              "Origin of Attention Sinks",
              [
                  (
                      "Softmax forces attention weights over all visible"
                      " tokens to sum to one. When a query token does not"
                      " strongly match any content token in the prefix, the"
                      " head still must allocate probability mass somewhere."
                      " During pretraining, the initial BOS token (and a few"
                      " early tokens) is visible to every subsequent position"
                      " in causal attention, so models naturally learn to"
                      " park unused attention mass on those early positions."
                  ),
                  (
                      "Because these sink tokens receive large attention"
                      " weights from thousands of later queries, their Key"
                      " and Value norms often diverge sharply from ordinary"
                      " tokens. Evicting or coarsely clipping sink tokens can"
                      " destabilize downstream layer norms and cause sudden"
                      " perplexity spikes."
                  ),
              ],
          ),
          (
              "Rotary Position Embeddings and Frequency Extrapolation",
              [
                  (
                      "Rotary Position Embeddings (RoPE) encode relative"
                      " offset m - n by rotating adjacent channel pairs"
                      " (2i, 2i+1) by angle m * theta_i where theta_i ="
                      " base^(-2i/d). High-frequency pairs complete many"
                      " rotations within a few dozen tokens, whereas"
                      " low-frequency pairs rotate slowly across tens of"
                      " thousands of tokens."
                  ),
                  (
                      "When evaluating beyond the pretraining length, naive"
                      " extrapolation pushes low-frequency dimensions into"
                      " unseen phase regimes. NTK-aware base scaling and YaRN"
                      " partition frequencies into high, medium, and low"
                      " bands—preserving local high-frequency resolution"
                      " while interpolating slow dimensions and applying"
                      " attention temperature correction."
                  ),
                  (
                      "Crucially for KV cache quantization, applying RoPE"
                      " mixes paired channels (x_2i, x_2i+1) via an"
                      " orthogonal 2D rotation. While L2 norm is preserved,"
                      " L-infinity magnitude can grow by up to sqrt(2) across"
                      " positions, which is why calibration must measure"
                      " post-RoPE keys (`k_post`) across diverse sequence"
                      " lengths rather than pre-RoPE keys alone."
                  ),
              ],
          ),
          (
              "Sparse Block Indexing and Hybrid Architectures",
              [
                  (
                      "Hybrid models interleave linear-time recurrence or"
                      " sliding-window layers with periodic full-attention"
                      " QSA layers. In QSA layers, a lightweight block"
                      " indexer pools consecutive keys into fixed blocks,"
                      " scores each block against the current query, and"
                      " attends only to the top-k blocks plus the local tail."
                  ),
                  (
                      "Because only a small fraction of layers maintain a"
                      " full-context KV cache, quantizing those QSA KV"
                      " tensors to INT8 yields outsized memory savings. At"
                      " the same time, those full-attention layers carry the"
                      " model's long-range retrieval capacity, so accurate"
                      " per-layer calibration of both K and V scales is"
                      " essential."
                  ),
              ],
          ),
      ],
      conclusion=(
          "Calibrating INT8 KV caches on a mix of short prompts, multi-tool"
          " trajectories, and multi-kilotoken passages captures both typical"
          " activation bulk and long-context sink/outlier tails."
      ),
  )

  prompts["long_os_virtual_memory"] = _make_long_passage(
      title="Virtual Memory, Multi-Level Page Tables, and TLB Performance",
      intro=(
          "Virtual memory decouples a process's logical address space from"
          " physical DRAM layout, providing process isolation, demand paging,"
          " memory-mapped I/O, and transparent copy-on-write sharing. Yet"
          " address translation sits on the critical path of every load and"
          " store instruction."
      ),
      sections=[
          (
              "Four- and Five-Level Radix Page Tables",
              [
                  (
                      "On 64-bit x86-64 and ARM64 processors, a 48-bit"
                      " virtual address is split into four 9-bit page-table"
                      " indices and a 12-bit offset within a 4 KiB page."
                      " Translating an address on a TLB miss requires four"
                      " dependent memory reads by the hardware page-table"
                      " walker. Under virtualization with nested Extended"
                      " Page Tables (EPT), a worst-case walk can trigger up"
                      " to 24 memory accesses."
                  ),
                  (
                      "To amortize translation overhead, CPUs maintain"
                      " multi-level Translation Lookaside Buffers (L1 dTLB,"
                      " L1 iTLB, and shared L2 STLB) plus intermediate"
                      " paging-structure caches. Large working sets such as"
                      " multi-gigabyte model weights or hash tables quickly"
                      " exceed the reach of 4 KiB TLB entries (often only"
                      " 4-8 MiB), turning memory-intensive workloads"
                      " TLB-miss bound."
                  ),
              ],
          ),
          (
              "Huge Pages and TLB Shootdowns",
              [
                  (
                      "Using 2 MiB or 1 GiB huge pages expands TLB reach by"
                      " 512x or more and trims one or two levels off page-"
                      "table walks. Linux Transparent Huge Pages (THP)"
                      " promotes aligned anonymous regions automatically,"
                      " though background compaction can occasionally"
                      " introduce allocation stalls unless configured with"
                      " `madvise`."
                  ),
                  (
                      "When a multithreaded process unmaps pages (`munmap`)"
                      " or changes protections (`mprotect`), the kernel must"
                      " invalidate stale TLB entries on every CPU core"
                      " running threads of that address space. These"
                      " cross-core inter-processor interrupts—known as TLB"
                      " shootdowns—scale poorly on high-core-count servers"
                      " and motivate batching unmaps or reusing slab arenas."
                  ),
              ],
          ),
          (
              "Memory-Mapped Files and Page Cache Reclamation",
              [
                  (
                      "Mapping large read-only files such as TFLite or"
                      " safetensors checkpoints with `mmap(MAP_SHARED)` lets"
                      " the OS stream pages on demand directly from the"
                      " unified page cache without duplicating data into"
                      " private anonymous heaps. Hints like"
                      " `MADV_SEQUENTIAL` trigger aggressive kernel"
                      " read-ahead, while `MADV_DONTNEED` lets streaming"
                      " tools release already-processed weight pages promptly."
                  ),
              ],
          ),
      ],
      conclusion=(
          "Understanding page-table geometry, huge pages, and page-cache"
          " semantics allows systems engineers to eliminate hidden translation"
          " bottlenecks and keep large-file tools memory-efficient."
      ),
  )

  prompts["long_network_quic"] = _make_long_passage(
      title="From TCP to QUIC: Congestion Control and Multiplexing",
      intro=(
          "For four decades TCP carried the vast majority of Internet traffic,"
          " pairing reliable byte-stream delivery with loss-based congestion"
          " control. Modern mobile networks and multiplexed HTTP workloads,"
          " however, exposed structural limitations that motivated QUIC and"
          " HTTP/3."
      ),
      sections=[
          (
              "Head-of-Line Blocking and Handshake Latency",
              [
                  (
                      "HTTP/2 multiplexed multiple concurrent request streams"
                      " over a single TCP connection to avoid opening dozens"
                      " of sockets. Yet TCP views all bytes as one ordered"
                      " stream: a single lost packet stalls delivery of every"
                      " other multiplexed stream at the receiver until the"
                      " missing segment is retransmitted—even if their frames"
                      " have already arrived intact."
                  ),
                  (
                      "Establishing a secure TCP + TLS 1.2 connection also"
                      " required up to three round trips before application"
                      " bytes could flow. On high-RTT cellular links, setup"
                      " latency dominated short API requests."
                  ),
              ],
          ),
          (
              "QUIC Stream Independence and Connection Migration",
              [
                  (
                      "QUIC runs over UDP, integrating TLS 1.3 key exchange"
                      " directly into the transport handshake (1-RTT initial,"
                      " 0-RTT on resumption) and encrypting almost all"
                      " transport headers to prevent middlebox ossification."
                      " Each stream carries independent offset tracking, so"
                      " packet loss delays only the affected stream."
                  ),
                  (
                      "Instead of identifying connections by the 4-tuple"
                      " (src IP, src port, dst IP, dst port), QUIC uses"
                      " cryptographic Connection IDs. When a phone roams"
                      " from Wi-Fi to 5G and acquires a new IP address,"
                      " active QUIC connections validate the new path and"
                      " continue seamlessly without resetting downloads or"
                      " streaming RPCs."
                  ),
              ],
          ),
          (
              "Model-Based Congestion Control (BBR vs. CUBIC)",
              [
                  (
                      "Traditional loss-based algorithms like CUBIC increase"
                      " the congestion window until bottleneck buffers fill"
                      " and drop packets, causing bufferbloat and high tail"
                      " latency. BBR instead estimates bottleneck bandwidth"
                      " (BtlBw) and minimum propagation delay (RTprop),"
                      " pacing packets to keep inflight data near the"
                      " bandwidth-delay product (BDP) with shallow queues."
                  ),
              ],
          ),
      ],
      conclusion=(
          "QUIC and model-based congestion control jointly address handshake"
          " latency, head-of-line blocking, and mobile network handoffs,"
          " making them the foundation of modern low-latency transport."
      ),
  )

  prompts["long_tls_crypto"] = _make_long_passage(
      title="TLS 1.3 Cryptography and Post-Quantum Hybrid Key Exchange",
      intro=(
          "Transport Layer Security 1.3 streamlined the Internet's primary"
          " confidentiality and authentication protocol by removing legacy"
          " static RSA key exchange, CBC-mode padding oracles, and weak hash"
          " constructions in favor of ephemeral Diffie-Hellman and AEAD"
          " ciphers."
      ),
      sections=[
          (
              "One-RTT Handshake and Forward Secrecy",
              [
                  (
                      "In TLS 1.3, the client sends its supported cipher"
                      " suites alongside an optimistic ECDHE key share (such"
                      " as X25519) in the very first ClientHello flight. The"
                      " server selects a suite, generates its ephemeral key"
                      " share, derives handshake traffic keys via HKDF, and"
                      " returns ServerHello plus encrypted Certificate,"
                      " CertificateVerify, and Finished messages in one round"
                      " trip."
                  ),
                  (
                      "Because ephemeral private keys are discarded once the"
                      " session ends, compromising a server's long-term"
                      " signing certificate later cannot decrypt recorded"
                      " past traffic—a property known as Perfect Forward"
                      " Secrecy."
                  ),
              ],
          ),
          (
              "Authenticated Encryption (AEAD) and Key Schedule",
              [
                  (
                      "TLS 1.3 mandates Authenticated Encryption with"
                      " Associated Data—primarily AES-GCM on hardware with"
                      " AES-NI/ARMv8 crypto extensions and ChaCha20-Poly1305"
                      " on devices without dedicated AES instructions. Every"
                      " record mixes a per-record sequence number into the"
                      " nonce, guaranteeing both confidentiality and"
                      " tamper-evident integrity in a single pass."
                  ),
              ],
          ),
          (
              "Transition to Post-Quantum Hybrids",
              [
                  (
                      "To defend against harvest-now-decrypt-later threats"
                      " from future fault-tolerant quantum computers, modern"
                      " TLS deployments combine classical X25519 with"
                      " lattice-based ML-KEM-768 in a hybrid key exchange."
                      " Both shared secrets are concatenated into the HKDF"
                      " extract step so security holds as long as at least"
                      " one of the two primitives remains unbroken."
                  ),
              ],
          ),
      ],
      conclusion=(
          "TLS 1.3 pairs clean cryptographic composition with minimal latency,"
          " and its extensible key-share design enables smooth adoption of"
          " post-quantum hybrid schemes."
      ),
  )

  prompts["long_narrative_observatory"] = _make_long_passage(
      title="Four Seasons at the Cerro Alto Radio Observatory",
      intro=(
          "At 4,800 meters above sea level in the dry Atacama plateau, the"
          " air holds so little water vapor that millimeter-wave photons from"
          " distant star-forming galaxies reach the dishes almost unattenuated."
          " Building and calibrating an array at this elevation is equal parts"
          " astrophysics, civil engineering, and patience."
      ),
      sections=[
          (
              "Autumn: Foundations in Thin Air",
              [
                  (
                      "Elena checked the oxygen saturation monitor clipped to"
                      " her index finger before stepping out of the press-"
                      "urized operations trailer. Outside, the morning wind"
                      " swept fine volcanic grit across twenty-four concrete"
                      " pads arranged in a logarithmic spiral. Each pad held"
                      " a recessed steel anchor ring surveyed to sub-millimeter"
                      " tolerance, alongside fiber-optic conduits that would"
                      " carry synchronized atomic-clock timing signals."
                  ),
                  (
                      "\"Dish Seven's azimuth encoder drifted three arcseconds"
                      ' overnight," Mateo called over the handheld radio.'
                      ' "Thermal contraction dropped twenty-two degrees'
                      ' between sunset and dawn." Elena logged the offset in'
                      " the pointing model notebook; at 230 GHz, even a few"
                      " arcseconds meant missing the core of a protoplanetary"
                      " disk."
                  ),
              ],
          ),
          (
              "Winter: Cryogenics and First Fringes",
              [
                  (
                      "By July, storms dusted the volcanic peaks in white,"
                      " though the plateau itself stayed bone-dry. Inside"
                      " each antenna cabin, closed-cycle helium refrigerators"
                      " cooled superconducting SIS mixers to 4 Kelvin."
                      " When the correlator room finally locked phase across"
                      " the first baseline between Dish Three and Dish Nine,"
                      " a crisp sinusoidal interference fringe appeared on the"
                      " waterfall display, drawing quiet applause from the"
                      " night shift."
                  ),
              ],
          ),
          (
              "Spring and Summer: All-Sky Calibration",
              [
                  (
                      "Over the next six months the team cycled through"
                      " quasar calibrators every fifteen minutes to track"
                      " subtle atmospheric phase fluctuations. Automated"
                      " water-vapor radiometers mounted beside each receiver"
                      " measured sky brightness along the exact line of"
                      " sight, allowing the pipeline to subtract turbulent"
                      " delay cells in real time."
                  ),
                  (
                      "By the end of the first observing season, the combined"
                      " dataset resolved concentric dust rings around a young"
                      " sun-like star 450 light-years away—clear evidence of"
                      " nascent planets carving lanes through a primordial"
                      " disk."
                  ),
              ],
          ),
      ],
      conclusion=(
          "Years of meticulous mechanical alignment, cryogenic maintenance,"
          " and phase calibration culminated in images sharp enough to watch"
          " solar systems take shape."
      ),
  )

  # 2. Ten multi-tool agentic trajectories (~400-600 tokens each).
  trajectory_specs = [
      (
          "agent_incident_triage",
          "You are an SRE incident triage assistant.",
          [
              ("query_metrics", "Query service latency and error metrics", ""),
              ("fetch_logs", "Fetch recent error logs by service", ""),
              ("get_rollouts", "List recent binary/config rollouts", ""),
          ],
          "Checkout API p99 latency jumped from 120ms to 1.8s at 14:05 UTC.",
          [
              (
                  "Check p99 latency and error rate by endpoint since 13:45.",
                  "query_metrics",
                  '{"query": "checkout_api p99_ms error_rate 13:45..14:20"}',
                  (
                      '{"p99_ms": 1820, "error_rate": 0.042,'
                      ' "slow_rpc": "TaxService.Compute"}'
                  ),
              ),
              (
                  "Inspect recent rollouts for TaxService and Checkout API.",
                  "get_rollouts",
                  '{"query": "TaxService checkout_api last_2h"}',
                  (
                      '{"rollouts": [{"svc": "TaxService", "ver": "r482",'
                      ' "time": "14:03Z", "note": "enable_remote_rule_fetch"}]}'
                  ),
              ),
              (
                  "Pull TaxService error logs around 14:05 UTC to confirm.",
                  "fetch_logs",
                  '{"query": "TaxService level=ERROR 14:03..14:10"}',
                  (
                      '{"sample": "RuleCache miss -> synchronous HTTP timeout'
                      ' to rules-cdn after 1500ms (count=3841)"}'
                  ),
              ),
          ],
          (
              "Root cause: TaxService rollout `r482` at 14:03Z enabled"
              " synchronous remote rule fetches that time out at 1500ms on"
              " cache misses. Roll back `r482` and re-enable local rule"
              " snapshots."
          ),
      ),
      (
          "agent_flaky_bisect",
          "You are a CI debugging assistant.",
          [
              ("list_runs", "List recent test runs", ""),
              ("read_test_log", "Read failure excerpt from a test run", ""),
              ("git_blame", "Inspect recent commits touching a file", ""),
          ],
          "Why did `kv_cache_quant_test` start flaking in CI today?",
          [
              (
                  (
                      "Check recent CI runs to see failure rate and first bad"
                      " commit."
                  ),
                  "list_runs",
                  '{"query": "kv_cache_quant_test last_20"}',
                  '{"passed": 15, "failed": 5, "first_fail_commit": "abc1234"}',
              ),
              (
                  "Read the failure stack trace and assertion mismatch.",
                  "read_test_log",
                  '{"query": "kv_cache_quant_test run_18"}',
                  (
                      '{"error": "AssertionError: max_diff 0.014 > 0.01 at'
                      ' layer 7 (unseeded np.random.randn)"}'
                  ),
              ),
              (
                  "Check recent changes to `kv_cache_quant_test.py`.",
                  "git_blame",
                  '{"query": "kv_cache_quant_test.py"}',
                  (
                      '{"commit": "abc1234", "summary": "Add random tensor'
                      ' stress test without fixed RNG seed"}'
                  ),
              ),
          ],
          (
              "`abc1234` added a randomized stress test using unseeded"
              " `np.random.randn`, which occasionally draws >4-sigma outliers"
              " exceeding the 0.01 tolerance. Fix by using a deterministic"
              " `np.random.default_rng(0)` seed."
          ),
      ),
      (
          "agent_sql_funnel",
          "You are a product analytics assistant.",
          [
              ("describe_table", "Inspect table schema", ""),
              ("run_sql", "Run read-only analytical SQL", ""),
              ("compare_cohorts", "Compare two date cohorts", ""),
          ],
          "Compare Android vs iOS onboarding completion after v4.2 launched.",
          [
              (
                  "Inspect columns of `onboarding_events`.",
                  "describe_table",
                  '{"query": "onboarding_events"}',
                  '{"cols": ["user_id", "platform", "app_ver", "step", "ts"]}',
              ),
              (
                  "Compute completion rate by platform for v4.1 vs v4.2.",
                  "run_sql",
                  (
                      '{"query": "SELECT platform, app_ver,'
                      ' AVG(completed) FROM onboarding_summary GROUP BY 1, 2"}'
                  ),
                  (
                      '{"rows": [["android", "4.1", 0.74], ["android", "4.2",'
                      ' 0.61], ["ios", "4.1", 0.76], ["ios", "4.2", 0.77]]}'
                  ),
              ),
              (
                  "Drill into Android v4.2 step-by-step drop-off.",
                  "compare_cohorts",
                  '{"query": "android 4.1 vs 4.2 by step"}',
                  '{"biggest_drop_step": "permissions_prompt", "delta": -0.12}',
              ),
          ],
          (
              "iOS completion rose slightly (76% -> 77%), while Android dropped"
              " 13 points (74% -> 61%), concentrated at `permissions_prompt`"
              " (-12 pts). Audit the new Android v4.2 permission dialog flow."
          ),
      ),
      (
          "agent_memory_leak",
          "You are a performance profiling assistant.",
          [
              ("heap_profile", "Fetch top heap allocation sites", ""),
              ("read_source", "Read source lines around a function", ""),
              ("check_metrics", "Check RSS trend over 24h", ""),
          ],
          "Worker pods are OOM-killing every 18 hours with steady RSS growth.",
          [
              (
                  "Check 24h RSS and heap object count.",
                  "check_metrics",
                  '{"query": "worker_pod rss_mb 24h"}',
                  '{"start_mb": 620, "end_mb": 4096, "slope_mb_hr": 193}',
              ),
              (
                  "Pull top retained heap allocations from pprof.",
                  "heap_profile",
                  '{"query": "worker_pod inuse_space top5"}',
                  (
                      '{"top": [{"fn": "SessionRegistry.Track",'
                      ' "inuse_mb": 3120, "objects": 940000}]}'
                  ),
              ),
              (
                  "Read `SessionRegistry.Track` to see how entries expire.",
                  "read_source",
                  '{"query": "SessionRegistry.Track"}',
                  (
                      '{"code": "self._sessions[sid] = payload  # removed only'
                      ' in on_close(), never on abrupt disconnect"}'
                  ),
              ),
          ],
          (
              "`SessionRegistry.Track` retains ~3.1 GiB because abrupt client"
              " disconnects skip `on_close()`. Add an idle TTL sweeper or"
              " bounded LRU eviction."
          ),
      ),
      (
          "agent_release_gate",
          "You are a release readiness assistant.",
          [
              ("check_canary", "Inspect canary vs prod metrics", ""),
              ("list_bugs", "List open release-blocking bugs", ""),
              ("check_evals", "Fetch model quality eval scores", ""),
          ],
          "Is the Qwen4 INT8 KV build ready to promote from canary to 100%?",
          [
              (
                  "Check canary crash rate, memory, and decode tok/s.",
                  "check_canary",
                  '{"query": "qwen4_int8kv_canary"}',
                  (
                      '{"crash_rate": 0.0001, "kv_ram_mb": 412,'
                      ' "baseline_kv_ram_mb": 824, "decode_tps": 28.4}'
                  ),
              ),
              (
                  "Check MMLU and tool-calling eval regressions.",
                  "check_evals",
                  '{"query": "qwen4_int8kv_evals"}',
                  '{"mmlu_delta": -0.002, "tool_call_pass": "6/6"}',
              ),
              (
                  "Verify no open P0/P1 release blockers.",
                  "list_bugs",
                  '{"query": "label:qwen4-release priority<=P1 status:open"}',
                  '{"open_blockers": []}',
              ),
          ],
          (
              "Ready to promote: KV RAM halved (824 MB -> 412 MB), decode is"
              " 28.4 tok/s, MMLU delta is -0.2%, tool calling passes 6/6, and"
              " zero P0/P1 blockers remain."
          ),
      ),
      (
          "agent_api_migration",
          "You are a codebase refactoring assistant.",
          [
              ("code_search", "Search repository for symbol references", ""),
              ("read_file", "Read a source file", ""),
              ("run_tests", "Execute unit test targets", ""),
          ],
          (
              "Find all callers of deprecated `LegacyClient.Send()` and plan"
              " migration."
          ),
          [
              (
                  "Search for `LegacyClient.Send` across the codebase.",
                  "code_search",
                  '{"query": "LegacyClient.Send"}',
                  '{"files": ["billing/sync.py", "notify/dispatch.py"]}',
              ),
              (
                  "Inspect call sites in `billing/sync.py`.",
                  "read_file",
                  '{"query": "billing/sync.py:40-65"}',
                  '{"snippet": "client.Send(payload, timeout=5)"}',
              ),
              (
                  "Run existing tests for both packages to establish baseline.",
                  "run_tests",
                  '{"query": "billing/sync_test.py notify/dispatch_test.py"}',
                  '{"status": "PASSED", "duration_s": 4.2}',
              ),
          ],
          (
              "Only two callers remain (`billing/sync.py` and"
              " `notify/dispatch.py`), and both test suites pass. Replace"
              " `Send(payload, timeout=5)` with `SendV2(request, deadline=5.0)`"
              " and re-run tests."
          ),
      ),
      (
          "agent_container_oom",
          "You are a Kubernetes troubleshooting assistant.",
          [
              ("describe_pod", "Inspect pod status and events", ""),
              ("get_limits", "Check container CPU/memory limits", ""),
              ("inspect_env", "Inspect JVM/runtime memory flags", ""),
          ],
          "Why is `search-indexer-2` restarting with Exit Code 137?",
          [
              (
                  "Check pod termination reason and events.",
                  "describe_pod",
                  '{"query": "search-indexer-2"}',
                  '{"last_state": "OOMKilled", "exit_code": 137}',
              ),
              (
                  "Compare container memory limit with runtime flags.",
                  "get_limits",
                  '{"query": "search-indexer-2"}',
                  '{"mem_request": "4Gi", "mem_limit": "4Gi"}',
              ),
              (
                  "Check JVM heap flags inside the container.",
                  "inspect_env",
                  '{"query": "search-indexer-2 JAVA_OPTS"}',
                  '{"JAVA_OPTS": "-Xmx3800m -XX:MaxDirectMemorySize=1g"}',
              ),
          ],
          (
              "The container has a 4 GiB cgroup limit, but JVM heap (3.8 GiB)"
              " plus direct memory (1 GiB) and metaspace exceed 4 GiB, causing"
              " kernel OOMKill (137). Lower `-Xmx` to `2600m` or raise the"
              " container limit to `6Gi`."
          ),
      ),
      (
          "agent_dep_audit",
          "You are a security and dependency audit assistant.",
          [
              ("scan_deps", "Scan lockfile for CVEs", ""),
              (
                  "check_changelog",
                  "Check breaking changes between versions",
                  "",
              ),
              ("run_build", "Verify build compatibility", ""),
          ],
          "Audit our Python dependencies for high-severity CVEs.",
          [
              (
                  "Run lockfile vulnerability scan.",
                  "scan_deps",
                  '{"query": "requirements.lock severity>=HIGH"}',
                  (
                      '{"findings": [{"pkg": "urllib3", "cur": "1.26.15",'
                      ' "fixed": "1.26.19", "cve": "CVE-2024-XXXX"}]}'
                  ),
              ),
              (
                  (
                      "Check `urllib3` 1.26.15 -> 1.26.19 changelog for"
                      " breaking changes."
                  ),
                  "check_changelog",
                  '{"query": "urllib3 1.26.15..1.26.19"}',
                  '{"breaking": false, "notes": "Header stripping fix only"}',
              ),
              (
                  "Dry-run build with upgraded version.",
                  "run_build",
                  '{"query": "urllib3==1.26.19"}',
                  '{"status": "OK"}',
              ),
          ],
          (
              "Found one high-severity finding in `urllib3==1.26.15`. Upgrading"
              " to `1.26.19` has no breaking changes and builds cleanly."
          ),
      ),
      (
          "agent_latency_trace",
          "You are a distributed tracing assistant.",
          [
              ("search_traces", "Find slow distributed traces", ""),
              ("get_span_tree", "Inspect span breakdown for a trace ID", ""),
              ("check_db_plan", "Inspect SQL query plan", ""),
          ],
          "Trace why `/v1/feed` takes 900ms for power users.",
          [
              (
                  "Fetch a slow trace for `/v1/feed` > 800ms.",
                  "search_traces",
                  '{"query": "/v1/feed min_ms=800"}',
                  '{"trace_id": "tr_99182", "total_ms": 940}',
              ),
              (
                  "Inspect span tree for `tr_99182`.",
                  "get_span_tree",
                  '{"query": "tr_99182"}',
                  (
                      '{"spans": [{"name": "auth", "ms": 8}, {"name":'
                      ' "db.select_follows", "ms": 885}, {"name": "rank",'
                      ' "ms": 34}]}'
                  ),
              ),
              (
                  "Check SQL plan for `db.select_follows`.",
                  "check_db_plan",
                  '{"query": "select_follows"}',
                  (
                      '{"plan": "Seq Scan on follows (missing composite index'
                      ' on (user_id, created_at DESC))"}'
                  ),
              ),
          ],
          (
              "885ms of the 940ms trace is spent in a sequential scan on"
              " `follows`. Create a composite index on `(user_id, created_at"
              " DESC)` to turn it into an index-only scan."
          ),
      ),
      (
          "agent_schema_evolution",
          "You are a database migration assistant.",
          [
              ("inspect_schema", "Inspect current table DDL", ""),
              ("check_lock_risk", "Estimate DDL lock impact", ""),
              ("check_readers", "Find active services reading the table", ""),
          ],
          (
              "We need to rename `users.full_name` to `users.display_name` with"
              " zero downtime."
          ),
          [
              (
                  "Inspect `users` table size and DDL.",
                  "inspect_schema",
                  '{"query": "users"}',
                  '{"rows": 48000000, "col": "full_name VARCHAR(255)"}',
              ),
              (
                  "Check which services read `users.full_name`.",
                  "check_readers",
                  '{"query": "users.full_name"}',
                  '{"services": ["auth-svc", "profile-api", "billing-worker"]}',
              ),
              (
                  "Evaluate lock impact of adding a nullable column.",
                  "check_lock_risk",
                  '{"query": "ALTER TABLE users ADD COLUMN display_name"}',
                  '{"metadata_only": true, "lock_ms": "<5ms"}',
              ),
          ],
          (
              "Use expand-and-contract: (1) add nullable `display_name`"
              " (<5ms metadata lock), (2) dual-write both columns and backfill"
              " in batches, (3) migrate `auth-svc`, `profile-api`, and"
              " `billing-worker` to read `display_name`, (4) drop `full_name`"
              " after verifying zero readers."
          ),
      ),
  ]
  for name, role, tools, query, steps, answer in trajectory_specs:
    prompts[name] = _make_agentic_trajectory(role, tools, query, steps, answer)

  # 3. Eight long <think>...</think> reasoning chains (~400-550 tokens each).
  prompts["think_olympiad_nt"] = (
      "<|im_start|>user\nFind all positive integers n such that n^2 + 1 divides"
      " n^3 + 2n + 5.<|im_end|>\n<|im_start|>assistant\n<think>\nWe want"
      " (n^2 + 1) | (n^3 + 2n + 5). First perform polynomial division:\n"
      "n^3 + 2n + 5 = n(n^2 + 1) + (n + 5).\nTherefore (n^2 + 1) | (n + 5)."
      " Since n >= 1, n + 5 > 0, so we must have n^2 + 1 <= n + 5, which"
      " rearranges to n^2 - n - 4 <= 0.\nCheck positive integers n:\n"
      "- n = 1: n^2 + 1 = 2, n + 5 = 6. 2 | 6 -> YES!\n"
      "- n = 2: n^2 + 1 = 5, n + 5 = 7. 5 does not divide 7 -> NO.\n"
      "- n = 3: n^2 + 1 = 10, n + 5 = 8. 10 > 8 -> NO (and for all n >= 3,"
      " n^2 + 1 > n + 5 since n^2 - n - 4 = n(n-1) - 4 >= 2 > 0).\nDouble"
      " check n = 1 in original expression: n^3 + 2n + 5 = 1 + 2 + 5 = 8,"
      " n^2 + 1 = 2, and 2 | 8. Unique solution is n = 1.\n</think>\nThe only"
      " positive integer solution is **n = 1**.<|im_end|>"
  )
  prompts["think_dp_edit_dist"] = (
      "<|im_start|>user\nCompute the Levenshtein edit distance between"
      " 'kitten' and 'sitting', and show how to reduce DP space from O(mn) to"
      " O(min(m, n)).<|im_end|>\n<|im_start|>assistant\n<think>\nLet s ="
      " 'kitten' (len 6), t = 'sitting' (len 7).\nRow 0: [0,1,2,3,4,5,6,7]\n"
      "Row 1 ('k'): [1,1,2,3,4,5,6,7]\nRow 2 ('i'): [2,2,1,2,3,4,5,6]\n"
      "Row 3 ('t'): [3,3,2,1,2,3,4,5]\nRow 4 ('t'): [4,4,3,2,1,2,3,4]\n"
      "Row 5 ('e'): [5,5,4,3,2,2,3,4]\nRow 6 ('n'): [6,6,5,4,3,3,2,3]\n"
      "Distance = 3 (k->s, e->i, insert g).\nSpace optimization: each cell"
      " dp[i][j] depends only on dp[i-1][j-1], dp[i-1][j], and dp[i][j-1]. By"
      " iterating over the longer string in the outer loop and keeping a"
      " single 1D array of length min(m, n) + 1 plus a scalar `prev_diag`"
      " holding the old dp[j-1] before overwrite, space drops to O(min(m, n))."
      "\n</think>\nThe Levenshtein distance is **3** (substitute `k->s`,"
      " substitute `e->i`, insert `g`). Keeping one rolling 1D row of size"
      " `min(m, n) + 1` plus a scalar `prev_diag` achieves O(min(m, n)) space."
      "<|im_end|>"
  )
  prompts["think_dist_lock"] = (
      "<|im_start|>user\nWhy is a Redis SET NX EX lease insufficient on its own"
      " to protect writes to a shared storage server, and how do fencing"
      " tokens fix it?<|im_end|>\n<|im_start|>assistant\n<think>\nSuppose"
      " Client A acquires lease with TTL 10s, then pauses for 15s (GC pause or"
      " OS preemption). Lease expires at t=10s. Client B acquires lease and"
      " writes state S2 to storage. At t=15s, Client A wakes up, still"
      " believing it holds the lease, and sends stale write S1, clobbering"
      " S2!\nFencing token fix: the lock service returns a strictly"
      " monotonically increasing integer token with each grant (e.g., A gets"
      " 33, B gets 34). Every write includes the token, and the storage server"
      " rejects any write whose token is smaller than the highest token it has"
      " already accepted. Thus A's delayed write with token 33 is rejected"
      " after B's token 34 commits.\n</think>\nA client can suffer a GC or"
      " scheduling pause longer than the lease TTL and issue a stale write"
      " after another client acquires the lock. Pairing leases with"
      " monotonically increasing **fencing tokens** verified by the storage"
      " server guarantees mutual exclusion.<|im_end|>"
  )
  prompts["think_numerical_softmax"] = (
      "<|im_start|>user\nExplain why naive `exp(x) / sum(exp(x))` overflows in"
      " FP16 and derive the numerically stable log-sum-exp"
      " identity.<|im_end|>\n<|im_start|>assistant\n<think>\nFP16 max finite"
      " value is 65504. Since ln(65504) ~= 11.09, any logit x_i > 11.1"
      " overflows exp(x_i) to +inf, yielding inf/inf = NaN! Similarly, if all"
      " logits are < -17, exp(x_i) underflows to 0, yielding 0/0 = NaN.\nShift"
      " invariance: let m = max_j(x_j). Multiply numerator and denominator by"
      " exp(-m):\nexp(x_i) / sum_j exp(x_j) = exp(x_i - m) / sum_j exp(x_j -"
      " m).\nNow every exponent x_j - m <= 0, so exp(x_j - m) is in (0, 1] and"
      " at least one term equals exp(0) = 1, preventing both overflow and"
      " division by zero.\nFor log-sum-exp: log(sum_j exp(x_j)) = m + log(sum_j"
      " exp(x_j - m)).\n</think>\nIn FP16, `exp(x)` overflows above `x ~="
      " 11.09`. Subtracting `m = max(x)` before exponentiation keeps all"
      " exponentials in `(0, 1]` with at least one term equal to `1`, avoiding"
      " both overflow and underflow.<|im_end|>"
  )
  prompts["think_chinese_logic"] = (
      "<|im_start|>user\n某公司会议室预约系统要求：每次会议时长为整数小时，"
      "在 9:00 到 17:00 之间进行。现有 5 个会议申请：[9,11), [10,13),"
      " [11,14), [13,15), [14,17)。最多可以同时安排多少个不冲突的会议？"
      "<|im_end|>\n<|im_start|>assistant\n<think>\n这是经典的区间调度最大化问题"
      "（Interval Scheduling），贪心策略是按结束时间从小到大排序并依次选择与"
      "上一个已选区间不重叠的区间。\n按结束时间排序：\n1. [9, 11) -> 选中，"
      "当前结束时间 = 11。\n2. [10, 13) -> 开始时间 10 < 11，冲突，跳过。\n"
      "3. [11, 14) -> 开始时间 11 >= 11，选中，当前结束时间 = 14。\n"
      "4. [13, 15) -> 开始时间 13 < 14，冲突，跳过。\n"
      "5. [14, 17) -> 开始时间 14 >= 14，选中，当前结束时间 = 17。\n"
      "共选中 3 个会议：[9,11)、[11,14)、[14,17)，总时长恰好填满 8 小时，"
      "不可能选出 4 个。\n</think>\n最多可以安排 **3 个**不冲突的会议："
      "`[9, 11)`、`[11, 14)` 和 `[14, 17)`。<|im_end|>"
  )
  prompts["think_db_isolation"] = (
      "<|im_start|>user\nConstruct a concrete write-skew anomaly under Snapshot"
      " Isolation (SI) and explain why Serializable Snapshot Isolation (SSI)"
      " aborts it.<|im_end|>\n<|im_start|>assistant\n<think>\nInvariant: at"
      " least one doctor must remain on call. Initially Alice=on_call,"
      " Bob=on_call.\nT1 (Alice) reads count(on_call) = 2 >= 2, updates"
      " Alice=off_call.\nT2 (Bob) concurrently reads from the same snapshot:"
      " count(on_call) = 2 >= 2, updates Bob=off_call.\nBecause T1 and T2"
      " modify disjoint rows (Alice vs Bob), SI's first-committer-wins rule"
      " sees no write-write conflict and commits both -> 0 doctors on call!\n"
      "SSI tracks SIREAD predicate locks and rw-antidependency edges (T1"
      " read what T2 overwrote, and T2 read what T1 overwrote), forming a"
      " dangerous cycle of two consecutive rw-edges; SSI aborts the second"
      " committer with serialization failure.\n</think>\nTwo concurrent"
      " transactions reading the same on-call count and updating disjoint"
      " rows violate the invariant under Snapshot Isolation. SSI detects the"
      " mutual rw-antidependency cycle via SIREAD locks and aborts one"
      " transaction.<|im_end|>"
  )
  prompts["think_aliasing_bug"] = (
      "<|im_start|>user\nWhy does `void saxpy(int n, float a, float* x,"
      " float* y)` fail to auto-vectorize in C/C++ unless `restrict` or a"
      " runtime alias check is added?<|im_end|>\n<|im_start|>assistant\n"
      "<think>\nIn `for (int i=0; i<n; ++i) y[i] = a * x[i] + y[i]`, the"
      " compiler does not know whether `x` and `y` overlap (for example,"
      " `x == y + 1` or `y == x + 1`). If `y == x + 1`, then iteration `i`"
      " writes `x[i+1]`, creating a loop-carried true dependence that changes"
      " the result if 4 or 8 iterations execute simultaneously in a SIMD"
      " register! Therefore the compiler must either emit a runtime overlap"
      " guard (`y + n <= x || x + n <= y`) with a scalar fallback loop, or"
      " rely on `__restrict__` to prove disjointness statically.\n</think>\n"
      "Without `__restrict__`, pointers `x` and `y` might overlap (e.g., `y ="
      " x + 1`), creating a loop-carried data dependence that invalidates"
      " SIMD vectorization unless the compiler inserts a runtime alias check."
      "<|im_end|>"
  )
  prompts["think_littles_law"] = (
      "<|im_start|>user\nAn inference service receives 120 requests/sec with"
      " mean latency 250 ms. Using Little's Law, how many requests are in"
      " flight on average, and how many worker threads are needed if each"
      " worker handles 1 request at a time with 70% target utilization?"
      "<|im_end|>\n<|im_start|>assistant\n<think>\nLittle's Law: L = lambda *"
      " W.\nlambda = 120 req/s, W = 0.25 s -> L = 120 * 0.25 = 30 concurrent"
      " requests in flight on average.\nIf target utilization rho = 0.70 and"
      " each worker handles 1 request at a time, required workers c ="
      " ceil(L / rho) = ceil(30 / 0.70) = ceil(42.86) = 43 workers.\n"
      "Cross-check: 43 workers / 0.25 s = 172 req/s capacity; 120 / 172 ="
      " 69.8% utilization.\n</think>\nAverage concurrency is **30 in-flight"
      " requests**, requiring at least **43 workers** to stay at or below 70%"
      " utilization.<|im_end|>"
  )

  # 4. Eight diverse structured, multilingual, and formatting prompts.
  prompts["struct_json_schema"] = (
      "Validate this JSON payload against the schema and list every violation:"
      '\nSchema: `{"type":"object","required":["id","tags","score"],'
      '"properties":{"id":{"type":"integer","minimum":1},"tags":{"type":'
      '"array","items":{"type":"string"},"minItems":1},"score":{"type":'
      '"number","minimum":0,"maximum":1}}}`\nPayload: `{"id": 0, "tags": [],'
      ' "score": 1.25}`\n\nViolations:\n1. `id`: 0 is below `minimum: 1`.\n'
      "2. `tags`: empty array violates `minItems: 1`.\n3. `score`: 1.25"
      " exceeds `maximum: 1`."
  )
  prompts["struct_k8s_yaml"] = (
      "Find the configuration bug in this Kubernetes Deployment snippet:\n"
      "```yaml\napiVersion: apps/v1\nkind: Deployment\nmetadata:\n  name:"
      " api-gw\nspec:\n  replicas: 3\n  selector:\n    matchLabels:\n"
      "      app: api-gateway\n  template:\n    metadata:\n      labels:\n"
      "        app: api-gw\n    spec:\n      containers:\n      - name: gw\n"
      "        image: registry.internal/gw:v2.4\n```\nThe `selector."
      "matchLabels` (`app: api-gateway`) does not match `template.metadata."
      "labels` (`app: api-gw`), so the API server will reject the manifest."
  )
  prompts["struct_markdown_table"] = (
      "Summarize symmetric INT8 vs FP16 KV cache trade-offs in a compact"
      " Markdown table:\n\n| Metric | FP16 KV Cache | Symmetric INT8 KV Cache"
      " |\n| --- | --- | --- |\n| Bytes per element | 2 bytes | 1 byte (+ 4"
      " bytes scale/layer) |\n| 128K context RAM | 2.0x baseline | 1.0x (50%"
      " reduction) |\n| Decode bandwidth | High | ~2x lower KV read traffic |"
      "\n| Calibration needed | None | Per-layer K/V scale (p99.99 / mse) |"
  )
  prompts["struct_regex_logs"] = (
      "Write a Python regex with named capture groups to parse structured"
      " access logs of the form `2026-11-30T14:22:01Z status=503"
      " latency_ms=412.7 path=/v1/infer`.\n```python\nimport re\nLOG_RE ="
      ' re.compile(\n    r"^(?P<ts>\\d{4}-\\d{2}-\\d{2}T\\d{2}:\\d{2}:\\d{2}'
      'Z)\\s+"\n    r"status=(?P<status>\\d{3})\\s+"\n'
      '    r"latency_ms=(?P<latency>[0-9.]+)\\s+"\n'
      '    r"path=(?P<path>\\S+)$"\n)\n```'
  )
  prompts["chinese_rfc_summary"] = (
      "请为以下技术方案撰写一段简洁的架构摘要：\n背景：端侧多模态模型在 64K"
      " 长上下文推理时，FP16 KV Cache 占用超过 1.2 GB 内存，触发系统 LMK 查杀。"
      "\n方案：针对 QSA 全注意力层引入离线校准（支持"
      " fast/standard/high_accuracy"
      " 三档提示覆盖与 p99.99/p99.9/mse/max 四档截断策略），并通过流式"
      " FlatBuffer 补丁将 `kv_cache_k_*` 与 `kv_cache_v_*` 原地转换为对称"
      " INT8，同时校验外部权重块 SHA256 一致性。\n收益：KV 显存减半至约 600 MB，"
      "核心基准精度波动控制在 0.5% 以内。"
  )
  prompts["multilingual_qa"] = (
      "Translate the technical sentence 'Quantizing the key-value cache to"
      " 8-bit integers halves memory bandwidth during autoregressive decoding'"
      " into French, Spanish, German, and Japanese.\n\n- **French**: La"
      " quantification du cache clé-valeur en entiers de 8 bits réduit de"
      " moitié la bande passante mémoire lors du décodage autorégressif.\n"
      "- **Spanish**: Cuantizar la caché clave-valor a enteros de 8 bits"
      " reduce a la mitad el ancho de banda de memoria durante la"
      " decodificación autorregresiva.\n- **German**: Die Quantisierung des"
      " Key-Value-Caches auf 8-Bit-Ganzzahlen halbiert die Speicherbandbreite"
      " während der autoregressiven Dekodierung.\n- **Japanese**:"
      " キー・バリューキャッシュを8ビット整数に量子化することで、自己回帰デコード"
      "時のメモリ帯域幅が半減します。"
  )
  prompts["code_unit_tests"] = (
      "Write edge-case unit tests for a symmetric INT8 scale calculator"
      " `scale_from_alpha(alpha)` that floors scales at `1e-6`.\n```python\n"
      "def test_scale_from_alpha():\n  assert abs(scale_from_alpha(12.7) -"
      " 0.1) < 1e-9\n  assert scale_from_alpha(0.0) == 1e-6\n  assert"
      " scale_from_alpha(1e-9) == 1e-6\n```\nCovering zero tensors and"
      " near-zero activations ensures downstream quantized kernels never"
      " divide by zero."
  )
  prompts["code_diff_explain"] = (
      "Explain what this unified diff fixes and whether it is backward"
      " compatible:\n```diff\n- _PERCENTILE = flags.DEFINE_enum('percentile',"
      " 'p99_99', ['p99_99', 'p99_9', 'max'], ...)\n+ _PERCENTILE ="
      " flags.DEFINE_enum('percentile', 'p99_99', ['p99_99', 'p99_9', 'mse',"
      " 'max'], ...)\n```\nThe diff adds `'mse'` (MSE-optimal 1D clipping) as"
      " an additional enum option while keeping the default `'p99_99'` and all"
      " existing choices unchanged, so it is fully backward compatible."
  )

  return prompts


def _build_builtin_prompts(mode: str) -> Mapping[str, str]:
  """Builds the deterministic built-in calibration prompt set for `mode`."""
  if mode not in _VALID_MODES:
    raise ValueError(
        f"Unsupported mode {mode!r}; expected one of {sorted(_VALID_MODES)}."
    )
  prompts = dict(_DEFAULT_PROMPTS)
  if mode in ("standard", "high_accuracy"):
    prompts.update(_build_standard_extra_prompts())
  if mode == "high_accuracy":
    prompts.update(_build_high_accuracy_extra_prompts())
  return types.MappingProxyType(prompts)


def _enable_fast_bf16_cpu_ops(
    num_threads: int,
) -> tuple[cf.ThreadPoolExecutor, Any, Any, int]:
  """Replaces slow scalar CPU BF16 F.linear with threaded FP32 SIMD GEMM."""
  orig_linear = torch.nn.functional.linear
  orig_conv1d = torch.nn.functional.conv1d
  orig_threads = torch.get_num_threads()
  torch.set_num_threads(1)
  pool = cf.ThreadPoolExecutor(num_threads)

  def fast_linear(
      input: torch.Tensor,  # pylint: disable=redefined-builtin
      weight: torch.Tensor,
      bias: torch.Tensor | None = None,
  ) -> torch.Tensor:
    orig_dtype = input.dtype
    inputs_fp32 = input.float() if orig_dtype != torch.float32 else input
    out_features = weight.shape[0]
    rows = inputs_fp32.numel() // max(inputs_fp32.shape[-1], 1)
    if out_features >= 512 and rows * out_features * weight.shape[1] >= (
        1 << 21
    ):
      num_chunks = min(num_threads, max(1, out_features // 128))
      weight_chunks = torch.chunk(weight, num_chunks, 0)
      bias_chunks = (
          torch.chunk(bias, num_chunks, 0)
          if bias is not None
          else [None] * len(weight_chunks)
      )
      parts = list(
          pool.map(
              lambda wb: orig_linear(
                  inputs_fp32,
                  wb[0].float() if wb[0].dtype != torch.float32 else wb[0],
                  wb[1].float()
                  if (wb[1] is not None and wb[1].dtype != torch.float32)
                  else wb[1],
              ),
              zip(weight_chunks, bias_chunks),
          )
      )
      out = torch.cat(parts, dim=-1)
    else:
      weight_fp32 = weight.float() if weight.dtype != torch.float32 else weight
      bias_fp32 = (
          bias.float()
          if (bias is not None and bias.dtype != torch.float32)
          else bias
      )
      out = orig_linear(inputs_fp32, weight_fp32, bias_fp32)
    return out.to(orig_dtype) if orig_dtype != torch.float32 else out

  def fast_conv1d(
      input: torch.Tensor,  # pylint: disable=redefined-builtin
      weight: torch.Tensor,
      bias: torch.Tensor | None = None,
      stride: Any = 1,
      padding: Any = 0,
      dilation: Any = 1,
      groups: int = 1,
  ) -> torch.Tensor:
    orig_dtype = input.dtype
    inputs_fp32 = input.float() if orig_dtype != torch.float32 else input
    weight_fp32 = weight.float() if weight.dtype != torch.float32 else weight
    bias_fp32 = (
        bias.float()
        if (bias is not None and bias.dtype != torch.float32)
        else bias
    )
    out = orig_conv1d(
        inputs_fp32, weight_fp32, bias_fp32, stride, padding, dilation, groups
    )
    return out.to(orig_dtype) if orig_dtype != torch.float32 else out

  setattr(torch.nn.functional, "linear", fast_linear)
  setattr(torch.nn.functional, "conv1d", fast_conv1d)
  return pool, orig_linear, orig_conv1d, orig_threads


def _get_text_model(model: Any) -> Any:
  text_model = getattr(model, "model", model)
  if hasattr(text_model, "language_model"):
    return text_model.language_model
  return text_model


def _patch_fast_moe_experts(
    model: Any,
    pool: cf.ThreadPoolExecutor,
    orig_linear: Any,
) -> None:
  """Parallelizes Qwen4ExpTextExperts.forward across active experts on CPU."""
  text_model = _get_text_model(model)
  for layer in text_model.layers:
    mlp = getattr(layer, "mlp", None)
    experts = getattr(mlp, "experts", None)
    if experts is None or not isinstance(experts, hf_qwen4.Qwen4MoeTextExperts):
      continue

    def make_moe_forward(exp_mod: Any):
      def fast_moe_forward(
          hidden_states: torch.Tensor,
          top_k_index: torch.Tensor,
          top_k_weights: torch.Tensor,
      ) -> torch.Tensor:
        final_hidden = torch.zeros_like(hidden_states, dtype=torch.float32)
        expert_mask = F.one_hot(
            top_k_index, num_classes=exp_mod.num_experts + 1
        ).permute(2, 1, 0)
        expert_hit = (
            torch.greater(expert_mask.sum(dim=(-1, -2)), 0)
            .nonzero()
            .flatten()
            .tolist()
        )
        hidden_fp32 = hidden_states.float()
        weights_fp32 = top_k_weights.float()

        def run_one(expert_idx: int):
          if expert_idx == exp_mod.num_experts:
            return None
          top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
          cur = hidden_fp32[token_idx]
          w_gu = exp_mod.gate_up_proj[expert_idx].float()
          w_dn = exp_mod.down_proj[expert_idx].float()
          gate, up = orig_linear(cur, w_gu).chunk(2, dim=-1)
          hidden = exp_mod.act_fn(gate) * up
          hidden = orig_linear(hidden, w_dn)
          hidden = hidden * weights_fp32[token_idx, top_k_pos, None]
          return token_idx, hidden

        if len(expert_hit) > 4:
          results = list(pool.map(run_one, expert_hit))
        else:
          results = [run_one(e_idx) for e_idx in expert_hit]
        for item in results:
          if item is not None:
            final_hidden.index_add_(0, item[0], item[1])
        return final_hidden.to(hidden_states.dtype)

      return fast_moe_forward

    experts.forward = make_moe_forward(experts)


def _install_fast_vectorized_indexer(indexer_mod: Any) -> None:
  """Vectorizes QSA indexer for batch=1 causal attention."""
  orig_forward = indexer_mod.forward

  def fast_indexer_forward(
      hidden_states: torch.Tensor,
      position_embeddings: tuple[torch.Tensor, torch.Tensor],
      attention_mask: torch.Tensor,
      past_key_values: Any,
  ) -> torch.Tensor:
    batch_size, seq_length, _ = hidden_states.shape
    if batch_size != 1:
      return orig_forward(
          hidden_states, position_embeddings, attention_mask, past_key_values
      )

    hidden_shape = (batch_size, seq_length, -1, indexer_mod.index_head_dim)
    full_cos, full_sin = position_embeddings
    cur_cos = full_cos[:, -seq_length:, :]
    cur_sin = full_sin[:, -seq_length:, :]

    qk = indexer_mod.index_qk_proj(hidden_states)
    query, token_k = torch.split(
        qk,
        [
            indexer_mod.index_n_heads * indexer_mod.index_head_dim,
            indexer_mod.index_kv_heads * indexer_mod.index_head_dim,
        ],
        dim=-1,
    )
    query = query.reshape(*hidden_shape)
    raw_keys = token_k.reshape(*hidden_shape).squeeze(2)
    query = indexer_mod.q_layernorm(query)
    query = hf_qwen4.apply_rotary_pos_emb(
        query, cos=cur_cos, sin=cur_sin, unsqueeze_dim=2
    )

    if past_key_values is not None:
      raw_keys = past_key_values.update_indexer(raw_keys, indexer_mod.layer_idx)

    kv_length = attention_mask.shape[-1]
    compress_ratio = indexer_mod.compress_ratio
    num_total_blocks = kv_length // compress_ratio
    if kv_length <= indexer_mod.token_budget + compress_ratio - 1:
      if attention_mask.is_floating_point():
        return torch.zeros_like(attention_mask)
      return torch.ones_like(attention_mask, dtype=torch.bool)

    rk = raw_keys[0, : num_total_blocks * compress_ratio].view(
        num_total_blocks, compress_ratio, indexer_mod.index_head_dim
    )
    pooled = rk.float().mean(dim=1).to(raw_keys.dtype)
    pooled = indexer_mod.k_layernorm(pooled)
    group_starts = torch.arange(
        0,
        num_total_blocks * compress_ratio,
        compress_ratio,
        device=hidden_states.device,
    )
    block_keys = hf_qwen4.apply_rotary_pos_emb(
        pooled.unsqueeze(1),
        cos=full_cos[0].index_select(0, group_starts),
        sin=full_sin[0].index_select(0, group_starts),
    ).squeeze(1)

    scores_all = torch.matmul(query[0].float(), block_keys.float().t())
    scores_all = torch.relu(scores_all).sum(dim=1) / math.sqrt(
        indexer_mod.index_head_dim
    )

    past_len = kv_length - seq_length
    q_pos = torch.arange(past_len, kv_length, device=hidden_states.device)
    block_end = (
        torch.arange(num_total_blocks, device=hidden_states.device) + 1
    ) * compress_ratio - 1
    block_vis = block_end.unsqueeze(0) <= q_pos.unsqueeze(1)

    scores_masked = scores_all.masked_fill(~block_vis, float("-inf"))
    k_blocks = min(indexer_mod.block_topk, num_total_blocks)
    topk_vals, topk_idx = torch.topk(scores_masked, k_blocks, dim=-1)

    selected_block_mask = torch.zeros(
        (seq_length, num_total_blocks),
        dtype=torch.bool,
        device=hidden_states.device,
    )
    valid_topk = torch.isfinite(topk_vals)
    row_ids = (
        torch.arange(seq_length, device=hidden_states.device)
        .unsqueeze(1)
        .expand_as(topk_idx)
    )
    selected_block_mask[row_ids[valid_topk], topk_idx[valid_topk]] = True

    tok_mask = torch.zeros(
        (seq_length, kv_length), dtype=torch.bool, device=hidden_states.device
    )
    tok_mask[:, : num_total_blocks * compress_ratio] = (
        selected_block_mask.repeat_interleave(compress_ratio, dim=1)
    )
    tail_start = ((q_pos + 1) // compress_ratio) * compress_ratio
    kv_pos = torch.arange(kv_length, device=hidden_states.device).unsqueeze(0)
    tail_mask = (kv_pos >= tail_start.unsqueeze(1)) & (
        kv_pos <= q_pos.unsqueeze(1)
    )
    tok_mask = tok_mask | tail_mask

    selected_token_mask = tok_mask.unsqueeze(0).unsqueeze(0)
    if attention_mask.is_floating_point():
      min_dtype = torch.finfo(attention_mask.dtype).min
      return torch.where(
          selected_token_mask, attention_mask.new_zeros(()), min_dtype
      )
    return selected_token_mask

  indexer_mod.forward = fast_indexer_forward


def _install_kv_collector_hooks(
    model: Any,
    collected: dict[int, dict[str, list[torch.Tensor]]],
) -> list[int]:
  """Hooks every QSA attention module to record K_pre, K_post, and V tensors."""
  text_model = _get_text_model(model)
  qsa_layers: list[int] = []

  for layer_idx, layer in enumerate(text_model.layers):
    attn = getattr(layer, "self_attn", None)
    if not isinstance(attn, hf_qwen4.Qwen4MoeTextAttention):
      continue
    if hasattr(attn, "indexer") and attn.indexer is not None:
      _install_fast_vectorized_indexer(attn.indexer)

    def make_forward(mod: Any):
      def hooked_forward(
          hidden_states: torch.Tensor,
          position_embeddings: tuple[torch.Tensor, torch.Tensor],
          attention_mask: torch.Tensor,
          past_key_values: Any = None,
          **kwargs: Any,
      ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if hasattr(mod, "indexer") and mod.indexer is not None:
          selected_mask = mod.indexer(
              hidden_states,
              position_embeddings,
              attention_mask,
              past_key_values,
          )
          if attention_mask.is_floating_point():
            attention_mask = attention_mask + selected_mask
          else:
            attention_mask = attention_mask & selected_mask

        cur_pos_emb = tuple(
            x[:, -hidden_states.shape[1] :, :] for x in position_embeddings
        )
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, mod.head_dim)

        query_states, gate = torch.chunk(
            mod.q_proj(hidden_states).view(*input_shape, -1, mod.head_dim * 2),
            2,
            dim=-1,
        )
        gate = gate.reshape(*input_shape, -1)

        query_states = mod.q_norm(query_states.view(hidden_shape)).transpose(
            1, 2
        )
        key_pre_rope = mod.k_norm(
            mod.k_proj(hidden_states).view(hidden_shape)
        ).transpose(1, 2)
        value_states = (
            mod.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        )

        cos, sin = cur_pos_emb
        query_states, key_states = hf_qwen4.apply_rotary_pos_emb(
            query_states, key_pre_rope, cos, sin
        )

        layer_bucket = collected[mod.layer_idx]
        layer_bucket["k_pre"].append(key_pre_rope.detach().float().cpu())
        layer_bucket["k_post"].append(key_states.detach().float().cpu())
        layer_bucket["v"].append(value_states.detach().float().cpu())

        if past_key_values is not None:
          key_states, value_states = past_key_values.update(
              key_states, value_states, mod.layer_idx
          )

        attention_interface = hf_qwen4.ALL_ATTENTION_FUNCTIONS.get_interface(
            mod.config._attn_implementation,  # pylint: disable=protected-access
            hf_qwen4.eager_attention_forward,
        )
        attn_output, attn_weights = attention_interface(
            mod,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0,
            scaling=mod.scaling,
            **kwargs,
        )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = attn_output * torch.sigmoid(gate)
        attn_output = mod.o_proj(attn_output)
        return attn_output, attn_weights

      return hooked_forward

    attn.forward = make_forward(attn)
    qsa_layers.append(layer_idx)

  if not qsa_layers:
    raise ValueError("No Qwen4ExpTextAttention QSA layers found in model.")
  logging.info("Hooked %d QSA layers: %s", len(qsa_layers), qsa_layers)
  return qsa_layers


def _compute_mse_optimal_alpha(
    flat: torch.Tensor,
    p99: float,
    max_abs: float,
) -> float:
  """Finds symmetric INT8 clipping threshold alpha in [p99, max_abs] min MSE."""
  if max_abs <= 1e-12 or p99 >= max_abs:
    return max_abs
  arr = flat.numpy()
  if arr.size > _MSE_MAX_SAMPLES:
    indices = np.linspace(0, arr.size - 1, _MSE_MAX_SAMPLES, dtype=np.int64)
    sample = arr[indices]
  else:
    sample = arr

  low = max(p99, 1e-12)
  candidates = np.unique(
      np.concatenate([
          np.geomspace(low, max_abs, num=25),
          np.linspace(low, max_abs, num=20),
      ])
  )
  best_alpha = max_abs
  best_mse = float("inf")
  for alpha in candidates:
    scale = float(alpha) / 127.0
    if scale <= 0.0:
      continue
    dequant = np.clip(np.rint(sample / scale), -127.0, 127.0) * scale
    diff = sample - dequant
    mse = float(np.mean(diff * diff))
    if mse < best_mse:
      best_mse = mse
      best_alpha = float(alpha)
  return best_alpha


def compute_tensor_stats(
    tensors: Sequence[torch.Tensor],
) -> Mapping[str, float]:
  """Computes activation magnitude and outlier statistics for K or V tensors."""
  cat = torch.cat(list(tensors), dim=2)  # [1, H, S_tot, D]
  flat = cat.reshape(-1)
  abs_flat = flat.abs()
  mean = float(flat.mean())
  std = float(flat.std())
  kurt = (
      float(((flat - mean) / std).pow(4).mean() - 3.0) if std > 1e-12 else 0.0
  )
  max_abs = float(abs_flat.max())
  arr = abs_flat.numpy()
  p99, p999, p9999 = [float(x) for x in np.quantile(arr, [0.99, 0.999, 0.9999])]
  mse_opt = _compute_mse_optimal_alpha(flat, p99=p99, max_abs=max_abs)
  tok_max = cat.abs().amax(dim=-1)
  chan_max = cat.abs().amax(dim=2)
  chan_ratio = float(chan_max.max() / chan_max.median().clamp(min=1e-8))
  tok_ratio = float(tok_max.max() / tok_max.median().clamp(min=1e-8))
  return {
      "max_abs": round(max_abs, 4),
      "p99": round(p99, 4),
      "p99_9": round(p999, 4),
      "p99_99": round(p9999, 4),
      "mse_opt": round(mse_opt, 4),
      "std": round(std, 4),
      "excess_kurtosis": round(kurt, 2),
      "mean_per_tok_max": round(float(tok_max.mean()), 4),
      "chan_max_over_median": round(chan_ratio, 2),
      "tok_max_over_median": round(tok_ratio, 2),
  }


def load_prompts(
    prompts_json: str,
    mode: str = "high_accuracy",
) -> Mapping[str, str]:
  """Loads calibration prompts from JSON or builds the built-in set for mode."""
  if not prompts_json:
    return _build_builtin_prompts(mode)
  with open(prompts_json, "r", encoding="utf-8") as f:
    payload = json.load(f)
  if isinstance(payload, list):
    return {f"prompt_{i}": str(text) for i, text in enumerate(payload)}
  if isinstance(payload, dict):
    return {str(k): str(v) for k, v in payload.items()}
  raise ValueError(
      f"Expected JSON list or dict in {prompts_json!r}, got"
      f" {type(payload).__name__}."
  )


def _scale_from_stats(stats: Mapping[str, float], percentile: str) -> float:
  if percentile == "max":
    key = "max_abs"
  elif percentile == "mse":
    key = "mse_opt"
  else:
    key = percentile
  return max(float(stats[key]) / 127.0, _MIN_SCALE)


def load_tokenizer(model_dir: str) -> Any:
  """Loads the calibration tokenizer for `model_dir`.

  Prefers `<model_dir>/tokenizer-compat/`, then `<model_dir>`. Checkpoints whose
  `tokenizer_config.json` points to custom remote tokenizer code (e.g. an
  `auto_map` to `Qwen4Tokenizer`) fall back to the fast tokenizer defined by
  `tokenizer.json`, which is all `tokenizer.encode` needs here.

  Args:
    model_dir: HuggingFace checkpoint directory.

  Returns:
    A HuggingFace tokenizer.
  """
  tok_dir = os.path.join(model_dir, "tokenizer-compat")
  if not os.path.isdir(tok_dir):
    tok_dir = model_dir
  logging.info("Loading tokenizer from %s...", tok_dir)
  try:
    return AutoTokenizer.from_pretrained(tok_dir, trust_remote_code=False)
  except ValueError as e:
    tokenizer_json = os.path.join(tok_dir, "tokenizer.json")
    if not os.path.isfile(tokenizer_json):
      raise
    logging.warning(
        "AutoTokenizer failed for %s (%s); falling back to"
        " PreTrainedTokenizerFast(tokenizer_file=%s).",
        tok_dir,
        e,
        tokenizer_json,
    )
    return PreTrainedTokenizerFast(tokenizer_file=tokenizer_json)


@torch.no_grad()
def calibrate_checkpoint(
    model_dir: str,
    output_json: str,
    prompts_json: str = "",
    mode: str = "high_accuracy",
    percentile: str = "p99_99",
    num_threads: int = 32,
    device: str = "cpu",
) -> Mapping[str, Any]:
  """Collects QSA K/V activation stats and writes a calibration JSON file."""
  start_time = time.time()
  effective_mode = "custom" if prompts_json else mode
  prompts = load_prompts(prompts_json, mode=mode)
  logging.info(
      "Calibration mode=%s, prompts=%d, percentile=%s",
      effective_mode,
      len(prompts),
      percentile,
  )

  pool: cf.ThreadPoolExecutor | None = None
  orig_linear = torch.nn.functional.linear
  orig_conv1d = torch.nn.functional.conv1d
  orig_threads: int | None = None
  if device == "cpu":
    pool, orig_linear, orig_conv1d, orig_threads = _enable_fast_bf16_cpu_ops(
        num_threads
    )

  try:
    tokenizer = load_tokenizer(model_dir)

    with open(
        os.path.join(model_dir, "config.json"), "r", encoding="utf-8"
    ) as f:
      raw_cfg = json.load(f)
    if "text_config" in raw_cfg:
      raw_cfg["model_type"] = "qwen4_moe"
      raw_cfg["text_config"]["model_type"] = "qwen4_moe_text"
      if "vision_config" in raw_cfg:
        raw_cfg["vision_config"]["model_type"] = "qwen4_moe_vision"
      config: Any = hf_qwen4_cfg.Qwen4MoeConfig(**raw_cfg)
      model_cls: Any = hf_qwen4.Qwen4MoeForConditionalGeneration
    else:
      raw_cfg["model_type"] = "qwen4_moe_text"
      config = hf_qwen4_cfg.Qwen4MoeTextConfig(**raw_cfg)
      model_cls = hf_qwen4.Qwen4MoeForCausalLM

    logging.info(
        "Loading Qwen4 model from %s (device=%s)...", model_dir, device
    )
    load_t0 = time.time()
    model = model_cls.from_pretrained(
        model_dir,
        config=config,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).eval()
    if device != "cpu":
      model = model.to(device)
    for param in model.parameters():
      param.requires_grad_(False)
    logging.info("Model loaded in %.1fs.", time.time() - load_t0)

    if pool is not None:
      _patch_fast_moe_experts(model, pool, orig_linear)

    collected: dict[int, dict[str, list[torch.Tensor]]] = (
        collections.defaultdict(lambda: {"k_pre": [], "k_post": [], "v": []})
    )
    qsa_layers = _install_kv_collector_hooks(model, collected)

    for name, text in prompts.items():
      token_ids = tokenizer.encode(text, add_special_tokens=False)
      step_t0 = time.time()
      inputs = torch.tensor([token_ids], dtype=torch.long, device=device)
      model(input_ids=inputs, use_cache=False)
      logging.info(
          "Calibrated prompt %-14s (%4d tokens) in %.2fs",
          name,
          len(token_ids),
          time.time() - step_t0,
      )

    activation_stats: dict[str, Mapping[str, Mapping[str, float]]] = {}
    scales: dict[str, list[float]] = {}
    for layer_idx in qsa_layers:
      bucket = collected[layer_idx]
      k_pre = compute_tensor_stats(bucket["k_pre"])
      k_post = compute_tensor_stats(bucket["k_post"])
      val_stats = compute_tensor_stats(bucket["v"])
      activation_stats[str(layer_idx)] = {
          "k_pre": k_pre,
          "k_post": k_post,
          "v": val_stats,
      }
      scale_k = _scale_from_stats(k_post, percentile)
      scale_v = _scale_from_stats(val_stats, percentile)
      scales[str(layer_idx)] = [scale_k, scale_v]
      logging.info(
          "L%02d | K_post max=%.2f p99.9=%.2f p99.99=%.2f mse=%.2f"
          " (scale=%.6f) | V max=%.2f p99.9=%.2f p99.99=%.2f mse=%.2f"
          " (scale=%.6f)",
          layer_idx,
          k_post["max_abs"],
          k_post["p99_9"],
          k_post["p99_99"],
          k_post["mse_opt"],
          scale_k,
          val_stats["max_abs"],
          val_stats["p99_9"],
          val_stats["p99_99"],
          val_stats["mse_opt"],
          scale_v,
      )
  finally:
    if pool is not None:
      setattr(torch.nn.functional, "linear", orig_linear)
      setattr(torch.nn.functional, "conv1d", orig_conv1d)
      if orig_threads is not None:
        torch.set_num_threads(orig_threads)
      pool.shutdown(wait=True)

  result = {
      "qsa_layers": qsa_layers,
      "mode": effective_mode,
      "percentile": percentile,
      "num_prompts": len(prompts),
      "scales": scales,
      "activation_stats": activation_stats,
  }
  os.makedirs(os.path.dirname(os.path.abspath(output_json)), exist_ok=True)
  with open(output_json, "w", encoding="utf-8") as f:
    json.dump(result, f, indent=2)
  logging.info(
      "Wrote calibration JSON to %s in %.1fs.",
      output_json,
      time.time() - start_time,
  )
  return result


def main(argv: Sequence[str]) -> None:
  if len(argv) > 1:
    raise app.UsageError(f"Unexpected positional arguments: {argv[1:]}")
  calibrate_checkpoint(
      model_dir=_CLI_FLAGS["model_dir"].value,
      output_json=_CLI_FLAGS["output_json"].value,
      prompts_json=_CLI_FLAGS["prompts_json"].value,
      mode=_CLI_FLAGS["mode"].value,
      percentile=_CLI_FLAGS["percentile"].value,
      num_threads=_CLI_FLAGS["num_threads"].value,
      device=_CLI_FLAGS["device"].value,
  )


if __name__ == "__main__":
  _CLI_FLAGS.update(_define_cli_flags())
  app.run(main)
