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
"""Stateful official Qwen4 MTP drafter exportable (own KV ring, HC streams).

Matches the reference Qwen4 MTP (`vllm/models/qwen4_exp/nvidia/mtp.py`):

- The target model provides its materialized pre-final-mixer HC multi-stream
  hidden state `h [T, hc * D]` (`mtp_hidden`).
- `pre_fc_norm_hidden` is an *ungrouped* (1 + w) RMSNorm over `hc * D`,
  `fc_hidden` is shared across the `hc` streams, and the normalized + projected
  token embedding is injected into every stream with unit weight.
- One QSA decoder layer (dense attention here, exact while the context fits the
  `indexer_budget`) with its **own** KV history, followed by the final HC mixer
  and the shared `lm_head`.
- Recursive drafts feed the MTP layer's output multi-stream back as `h`.

The KV history is a ring buffer of `ring_size` slots written with a pure
rank <= 4 slot-mask blend (no scatter), so every op delegates to the GPU. The
runtime supplies the write slot per row (`cache_slot`, -1 = no write) and the
additive attention mask over the ring.
"""

import copy
from typing import Any

from litert_torch.generative.export_hf.model_ext.qwen4 import modeling_qwen4_exp_static
import torch
from torch import nn

MTP_KV_K = "mtp_kv_k"
MTP_KV_V = "mtp_kv_v"


def make_mtp_text_config(
    text_config: Any, pre_flatten_moe_experts: bool = False
) -> Any:
  """Single QSA layer config for `mtp.layers.0` (dense rank <= 4 attention)."""
  cfg = copy.deepcopy(modeling_qwen4_exp_static.unwrap_config(text_config))
  cfg.num_hidden_layers = 1
  cfg.layer_types = [modeling_qwen4_exp_static.QSA_LAYER_TYPE]
  cfg.ple_layer_ids = []
  cfg.pre_flatten_moe_experts = pre_flatten_moe_experts
  cfg._attn_implementation = "lrt_eager_rank4"  # pylint: disable=protected-access
  mtp_cfg = getattr(cfg, "mtp", None)
  if isinstance(mtp_cfg, dict) and mtp_cfg.get("rope_theta"):
    rope = dict(getattr(cfg, "rope_parameters", None) or {})
    rope["rope_theta"] = float(mtp_cfg["rope_theta"])
    cfg.rope_parameters = rope
  return cfg


class MtpRingKVCache:
  """HF-style single-layer cache writing new K/V rows into ring slots."""

  def __init__(
      self,
      k_cache: torch.Tensor,
      v_cache: torch.Tensor,
      slot_onehot: torch.Tensor,
  ):
    """`k_cache`/`v_cache`: `[1, Hkv, R, hd]`; `slot_onehot`: `[1, 1, R, S]`."""
    self.k_cache = k_cache
    self.v_cache = v_cache
    self.slot_onehot = slot_onehot

  def _write(self, cache: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    rows = rows.to(cache.dtype)
    onehot = self.slot_onehot.to(cache.dtype)
    keep = 1.0 - onehot.sum(dim=-1, keepdim=True)  # [1, 1, R, 1]
    if rows.shape[2] == 1:
      written = onehot * rows  # [1,1,R,1] * [1,Hkv,1,hd] -> [1,Hkv,R,hd]
    else:
      written = torch.matmul(onehot, rows)  # [1,1,R,S] @ [1,Hkv,S,hd]
    return cache * keep + written

  def update(
      self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Writes `[1, Hkv, S, hd]` rows and returns the full ring K/V."""
    del layer_idx
    self.k_cache = self._write(self.k_cache, key_states)
    self.v_cache = self._write(self.v_cache, value_states)
    return self.k_cache, self.v_cache


class Qwen4MtpBlock(nn.Module):
  """Official Qwen4 MTP block (`mtp.*` checkpoint keys)."""

  def __init__(self, text_config: Any, pre_flatten_moe_experts: bool = False):
    super().__init__()
    cfg = make_mtp_text_config(text_config, pre_flatten_moe_experts)
    self.config = cfg
    self.hidden_size = int(cfg.hidden_size)
    self.hc_count = int(cfg.hc_count)
    hc_hidden = self.hc_count * self.hidden_size
    norm_cls = modeling_qwen4_exp_static.Qwen4ExpTextRMSNorm
    self.pre_fc_norm_embedding = norm_cls(
        self.hidden_size, eps=cfg.rms_norm_eps
    )
    # Ungrouped (1 + w) RMSNorm over all `hc * D` stream elements.
    self.pre_fc_norm_hidden = norm_cls(hc_hidden, eps=cfg.rms_norm_eps)
    self.fc_embedding = nn.Linear(
        self.hidden_size, self.hidden_size, bias=False
    )
    self.fc_hidden = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
    self.layers = nn.ModuleList(
        [modeling_qwen4_exp_static.Qwen4ExpStaticDecoderLayer(cfg, 0)]
    )
    attn: Any = self.layers[0].self_attn
    # Dense attention over the MTP ring (exact while context <= budget).
    attn.indexer.disable_indexer = True
    self.hyper_connection_mixer = (
        modeling_qwen4_exp_static.Qwen4ExpStaticGatedResidual(
            cfg, use_combine=False
        )
    )
    self.rotary_emb = modeling_qwen4_exp_static.Qwen4ExpStaticRotaryEmbedding(
        cfg, device=torch.device("cpu")
    )

  def forward(
      self,
      embeddings: torch.Tensor,
      hidden: torch.Tensor,
      positions: torch.Tensor,
      cache: MtpRingKVCache | None,
      attention_mask: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns `(mixed [1, S, D], streams [1, S, hc * D])`."""
    batch, seq, _ = embeddings.shape
    d = self.hidden_size
    emb = self.fc_embedding(self.pre_fc_norm_embedding(embeddings))
    h = self.pre_fc_norm_hidden(hidden.reshape(batch, seq, self.hc_count * d))
    h = self.fc_hidden(h.reshape(batch, seq * self.hc_count, d)).reshape(
        batch, seq, self.hc_count * d
    )
    streams = h + emb.repeat(1, 1, self.hc_count)
    position_embeddings = self.rotary_emb(emb, positions)
    layer_out = self.layers[0](
        streams,
        position_embeddings,
        positions=positions,
        past_key_values=cache,
        attention_mask=attention_mask,
        batch_size=batch,
        seq_len=seq,
    )
    mixed = self.hyper_connection_mixer(
        layer_out, batch_size=batch, seq_len=seq
    )
    assert isinstance(mixed, torch.Tensor)
    return (
        mixed.reshape(batch, seq, d),
        layer_out.reshape(batch, seq, self.hc_count * d),
    )


class LiteRTExportableQwen4MtpDrafter(nn.Module):
  """Stateful MTP drafter signature (`mtp_step` with S=1, `mtp_prime` with S=W).

  Inputs:
    - `embeddings`: `[1, S, D]` target token embeddings of the *next* tokens.
    - `hidden`: `[1, S, hc * D]` target `mtp_hidden` rows (prime) or the
      previous MTP `projected` streams (recursive steps).
    - `input_pos`: `[S]` positions of the `hidden` rows.
    - `cache_slot`: `[S]` ring slot to write per row (`-1` = padding row).
    - `mask`: `[1, 1, S, ring]` additive attention mask over the ring *after*
      this call's writes.
    - `mtp_kv_k` / `mtp_kv_v`: `[1, Hkv, ring, head_dim]` MTP KV ring.
  Outputs:
    - `draft_ids`: `[1, S]` int32 greedy tokens.
    - `logits`: `[1, S, vocab]` (optional, `emit_logits`).
    - `projected`: `[1, S, hc * D]` MTP layer output streams.
    - `mtp_kv_k` / `mtp_kv_v`: updated ring.
  """

  def __init__(
      self,
      mtp: Qwen4MtpBlock,
      lm_head: nn.Linear,
      emit_logits: bool = False,
  ):
    super().__init__()
    self.mtp = mtp
    self.lm_head = lm_head
    self.emit_logits = emit_logits

  def forward(
      self,
      embeddings: torch.Tensor,
      hidden: torch.Tensor,
      input_pos: torch.Tensor,
      cache_slot: torch.Tensor,
      mask: torch.Tensor,
      mtp_kv_k: torch.Tensor,
      mtp_kv_v: torch.Tensor,
  ) -> dict[str, torch.Tensor]:
    ring = int(mtp_kv_k.shape[2])
    seq = int(embeddings.shape[1])
    slots = torch.arange(ring, dtype=torch.int32, device=embeddings.device)
    onehot = (
        (slots.view(ring, 1) == cache_slot.to(torch.int32).view(1, seq))
        .to(torch.float32)
        .view(1, 1, ring, seq)
    )
    cache = MtpRingKVCache(mtp_kv_k, mtp_kv_v, onehot)
    positions = input_pos.to(torch.int32).view(1, seq)
    mixed, streams = self.mtp(
        embeddings.to(torch.float32),
        hidden.to(torch.float32),
        positions,
        cache,
        mask.to(torch.float32),
    )
    logits = self.lm_head(mixed).to(torch.float32)
    out = {
        "draft_ids": torch.argmax(logits, dim=-1).to(torch.int32),
        "projected": streams.to(torch.float32),
        MTP_KV_K: cache.k_cache,
        MTP_KV_V: cache.v_cache,
    }
    if self.emit_logits:
      out["logits"] = logits
    return out


def sample_inputs(
    text_config: Any, seq: int, ring_size: int
) -> dict[str, torch.Tensor]:
  """Sample kwargs for a `seq`-row MTP drafter signature."""
  cfg = modeling_qwen4_exp_static.unwrap_config(text_config)
  d = int(cfg.hidden_size)
  hc = int(cfg.hc_count)
  head_dim = int(
      getattr(cfg, "head_dim", None) or d // int(cfg.num_attention_heads)
  )
  hkv = int(cfg.num_key_value_heads)
  return {
      "embeddings": torch.zeros((1, seq, d), dtype=torch.float32),
      "hidden": torch.zeros((1, seq, hc * d), dtype=torch.float32),
      "input_pos": torch.arange(seq, dtype=torch.int32),
      "cache_slot": torch.arange(seq, dtype=torch.int32),
      "mask": torch.zeros((1, 1, seq, ring_size), dtype=torch.float32),
      MTP_KV_K: torch.zeros((1, hkv, ring_size, head_dim), dtype=torch.float32),
      MTP_KV_V: torch.zeros((1, hkv, ring_size, head_dim), dtype=torch.float32),
  }
