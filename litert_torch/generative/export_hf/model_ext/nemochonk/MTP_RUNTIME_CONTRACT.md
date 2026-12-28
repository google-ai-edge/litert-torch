# NemoChonk MTP speculative decoding: export and runtime contract

This document describes what the NemoChonk export emits for multi-token
prediction (MTP) speculative decoding and what it assumes of the LiteRT-LM
runtime. The reference math is in `mtp_modeling.py`, the export-facing code in
`mtp_exportable.py`, and the tests in `mtp_test.py`.

An MTP drafter is a small model that drafts the next few tokens from a hidden
state of the target (main) model. The target model then checks the drafts in a
single pass over `W` rows and keeps the longest prefix it agrees with.

Symbols:

| Symbol | Meaning |
|---|---|
| `D`, `V` | model dimension, vocabulary size |
| `H = 2 * D` | width of `mtp_hidden` and of the drafter's `hidden` |
| `S` | `--cache_length` of the target model |
| `P` | a prefill length |
| `W` | rows of a verify signature, in `[2, 8]` |
| `N` | valid rows of a pass, `1 <= N <= W` |
| `p` | position of the first row of a pass |
| `G`, `A` | number of GDP3 blocks, number of DSA blocks |
| `Di` | width of an index key |
| `R` | rows of `mtp_prime`, in `[2, 8]` |
| `ring` | positions of the drafter's key/value ring |
| `E_mtp`, `K` | experts of the MTP layer, experts per row |

## 1. Export in two steps

Step 1 exports the target model once. It does not depend on how the MTP head is
wired.

```
export_nemochonk_main \
  --input_dir=/path/to/checkpoint \
  --output_dir=/path/to/output \
  --export_mtp
```

Step 2 converts the drafter and adds it to the bundle. It is quick and can be
repeated for another variant without touching the target model.

```
export_nemochonk_mtp_main \
  --input_dir=/path/to/checkpoint \
  --litertlm=/path/to/output/model.litertlm \
  --output_litertlm=/path/to/output/model_mtp.litertlm
```

Step 1 writes the exact step 2 command into its report (`mtp.drafter_command`).

Options of step 1:

| Flag | Default | Meaning |
|---|---|---|
| `--export_mtp` | off | emit `mtp_hidden`, the verify signatures and their per-row states |
| `--verify_widths` | `4` | rows of the verify signatures; at most the MTP depth plus one |
| `--attention_mask_input` | `auto` | `keep`, `omit`, or `auto`: drop the `mask` input, which the graph does not read, once the largest one would exceed 64 MiB |
| `--alias_padding_routes` | on with `--export_mtp` | padding rows take the routed experts of row 0 |
| `--dsa_topk` | checkpoint value | keys the sparse attention selects per row |

Options of step 2:

| Flag | Default | Meaning |
|---|---|---|
| `--concat_order` | `eh` | input of the MTP projection: `[embedding, hidden]` or `[hidden, embedding]` |
| `--h_tap` | `post_norm` | half of `mtp_hidden` the drafter reads |
| `--recur_feed` | `normed` | hidden state of a recursive draft step |
| `--ring_size` | `min(topk, 2048)` | positions of the ring, at most the MTP layer's `dsa.topk` |
| `--prime_rows` | widest verify signature | rows of `mtp_prime` |
| `--resident_mtp_experts` | off | bank as an ordinary external buffer instead of a streamed one |
| `--dense_quant` | `auto` | follows the target model, which the LM head must match to be shared |
| `--embedder` | `auto` | add an embedder model if the bundle has none |
| `--check_mtp_parity` | off | score the wirings of the MTP head on a text and exit |

`--check_mtp_parity` needs no target model. It exits 0 if the data supports the
configured `--concat_order`, 2 if it supports the other order and 3 if it does
not tell. It does not tell the `--h_tap` values apart: compare those on the
exported target model.

## 2. Target model (`TF_LITE_PREFILL_DECODE`)

### 2.1 Signatures

| Signature | Rows | Inputs | Outputs |
|---|---|---|---|
| `decode` | 1 | `tokens [1, 1]` i32, `input_pos [1]` i32, `param_tensor [1, 1, 1, 7]` i32, optional `mask [1, 1, 1, S]` f32, every `kv_cache_*` | `logits [1, 1, V]`, every `kv_cache_*`, `mtp_hidden [1, 1, H]` |
| `prefill_{P}` | `P` | the same with `P` rows | every `kv_cache_*`, `mtp_hidden [1, P, H]`; `logits [1, 1, V]` of the last row only if the conversion needs them |
| `verify_{W}` | `W` | exactly the inputs of `decode`, with `W` rows | `logits [1, W, V]`, every `kv_cache_*`, `mtp_hidden [1, W, H]`, `kv_cache_vstep{t}_c_{j}` and `kv_cache_vstep{t}_r_{j}` for every GDP3 block `j` and `t` in `[0, W - 2]` |

States, all FLOAT32:

| State | Block | Shape |
|---|---|---|
| `kv_cache_c_{j}` | GDP3 | short-conv tail |
| `kv_cache_r_{j}` | GDP3 | recurrence state |
| `kv_cache_k_{j}`, `kv_cache_v_{j}` | DSA | `[1, Hkv, S, Dh]` |
| `kv_cache_ik_{j}` | DSA | `[1, S, Di]` |

Rules:

- `mtp_hidden[..., :D]` is the readout of the residual streams before the final
  norm. `mtp_hidden[..., D:]` is the final-normed hidden state, the tensor the
  LM head reads. Both are emitted for every row of every signature.
- `kv_cache_vstep{t}_{c|r}_{j}` is state `kv_cache_{c|r}_{j}` after rows `0..t`:
  the same element type and byte size as the state. The terminal state output
  is the state after all `W` rows.
- The DSA states have no per-row outputs, and `decode` and `prefill_{P}` have
  none at all.
- No state name holds the token `ring`.
- A verify pass issues one `odml.gdp3_block` per row and GDP3 block, each
  reading one state buffer and writing another, so the per-row states cost no
  copies. A fused kernel that replaces these must keep every per-row output.

### 2.2 Rollback: by rows, or by checkpoint and replay

After a pass the runtime keeps the first `kept` rows. It classifies every
in-place state of the verify signature, in this order:

| Class | Rule | Rollback |
|---|---|---|
| rolling | has `kv_cache_vstep{t}_{suffix}` for every `t` in `[0, W - 2]` | restore the output after row `kept - 1` |
| position ring | name holds the token `ring` | none; drafting stops where the ring would wrap |
| position-indexed | declared `TYPE_GLOBAL_KEY_CACHE` or `TYPE_GLOBAL_VALUE_CACHE` in the `ExecutorMetadata` of the bundle, or named like a known key/value cache | none |
| checkpoint | anything else | copy before the pass, restore and replay |

A state with per-row outputs for some rows only fails the creation of the
verifier.

The states of this export:

| State | Class | By |
|---|---|---|
| `kv_cache_c_{j}`, `kv_cache_r_{j}` | rolling | their per-row outputs |
| `kv_cache_k_{j}`, `kv_cache_v_{j}` | position-indexed | metadata type and name |
| `kv_cache_ik_{j}` | position-indexed | **metadata type only** |

That is `2 * G` rolling and `3 * A` position-indexed states, and no checkpoint
state: the runtime rolls back by rows.

**One checkpoint state switches the whole verifier** to checkpoint and replay:
before every pass it copies every state that is not position-indexed, the
rolling ones included, and a partially accepted round costs a restore and
`1 + accepted` single-row `decode` passes. Replay needs `decode` among the
selected signatures and fails above 1 GiB of saved states. The switch is only
logged as a warning.

The index key caches are position-indexed by the `ExecutorMetadata` section
alone. If a re-pack of the bundle loses that section, every `kv_cache_ik_{j}`
(`S * Di * 4` bytes each) becomes a checkpoint state. The export therefore
checks the packed bundle, not the builder:

- step 1 fails if any state of a verify signature is neither rolling nor
  declared a global key or value cache in the metadata of the bundle it wrote
  (`mtp_exportable.check_rollback_by_rows`), and records
  `verification.rollback = {"mode": "rows", "verify_<W>": {"rolling": 2 * G,
  "position_indexed": 3 * A, "checkpoint": 0}}` in its report;
- step 2 carries every section of the bundle through byte for byte.

Why position-indexed states need no rollback: after a pass at `p` keeps
`kept < W` rows, stale rows sit at `p + kept .. p + W - 1`. The next pass starts
at `p + kept`, writes each of its rows before reading it and never reads past
its own position, so every stale row is rewritten before it is visible.

### 2.3 Padding rows

A verify pass with `N < W` tokens is fed:

- `tokens`: the `N` tokens, then pad tokens;
- `input_pos = [p, ..., p + N - 1, 0, ..., 0]`;
- `param_tensor = [p, p + N, p + N, 0, ...]`;
- `mask`, if the signature has it: causal rows for the valid rows, fully masked
  rows after them.

No cache write is keyed by a per-row position:

| Cache | Writer | Row `t` goes to | Valid length |
|---|---|---|---|
| `kv_cache_k_{j}`, `kv_cache_v_{j}` | one `odml.cache_update` at `[0, 0, input_pos[0], 0]` | slot `input_pos[0] + t` | element 3 of the param tensor, rewritten in the graph to `param[1] - param[0] = N` |
| `kv_cache_ik_{j}` | `odml.dsa_indexer` with `start_pos = input_pos[:1]` | slot `start_pos + t` | none needed |

Per-row positions are read in one place only, the valid-row mask
`(pos > previous pos) | first row`, which marks the first `N` rows for every
`p >= 0`. It drives the GDP3 identity updates, the short-conv valid length and
the expert routes of padding rows, never a cache index.

Consequences:

1. Slots `[0, p)` and `[p + W, S)` of every `k`, `v` and `ik` cache keep their
   bits across a pass. Slot 0 is written only by a pass that starts at `p = 0`,
   by its row 0, which is valid.
2. Padding rows do write the slots `[p + N, p + W)`. These are stale rows like
   those of rejected drafts: the pass that owns a position writes it before any
   row reads it.
3. A pass needs `p + W <= S`. The export guarantees it through
   `max_num_tokens <= S - max(prefill lengths and verify widths)`; the runtime
   does not check the cache end itself.
4. The terminal `c` and `r` states treat padding rows as the identity. The
   per-row outputs at padding rows (`t >= N`) are unspecified: the short-conv
   outputs are static slices that hold the inputs of the padding rows. They
   are never read, since `kept <= N`.
5. `logits` and `mtp_hidden` of rows `>= N` are finite and meaningless.

Rule for a fused kernel that replaces one of these composites: positions come
from `start_pos` or the param tensor, never from the per-row `input_pos`.

With `--alias_padding_routes`, padding rows take the expert indices of row 0
with zero weights, so a padded pass streams no expert record of its own.

### 2.4 Sizes and long contexts

| Quantity | Bytes |
|---|---|
| DSA caches | `A * S * (2 * Hkv * Dh + Di) * 4` (`kv_cache_bytes` in the report) |
| `mask` input of a signature | `rows * S * 4` |
| rows copied by a rollback | the `2 * G` rolling states, once |

`--attention_mask_input=auto` keeps the `mask` input up to 64 MiB for the
widest signature and drops it from every signature above that. The report
holds the decision (`attention_mask_input`).

The targeted runtime kernels take at most 2048 keys per row and a cache of at
most `2^24` positions. These limits can move, so exceeding them is a
`runtime_limit_warnings` entry of the report, not an export error.

## 3. Drafter (`TF_LITE_MTP_DRAFTER`)

### 3.1 Signatures

`mtp_step` (one row) and `mtp_prime` (`R` rows) share every weight.

| Tensor | Direction | Type and shape | Meaning |
|---|---|---|---|
| `embeddings` | in | f32 `[1, R, D]` | embedding of the token after `input_pos` |
| `hidden` | in | f32 `[1, R, H]` | a row of the target's `mtp_hidden`, or of the previous call's `projected` |
| `input_pos` | in | i32 `[R]` | position of the row; not read by the math, but it must exist |
| `cache_slot` | in | i32 `[R]` | ring slot to write; `-1` for a padding row |
| `mask` | in | f32 `[1, 1, R, ring]` | additive, over the ring after the writes of the call |
| `mtp_kv_k`, `mtp_kv_v` | in and out | f32 `[1, Hkv, ring, Dh]` | the drafter's ring; all zeros is a valid state |
| `draft_ids` | out | i32 `[1, R]` | greedy token; the runtime reads the last valid row |
| `projected` | out | f32 `[1, R, H]` | `[p, p]`, see the math |
| `logits` | out | f32 `[1, R, V]` | only with `--emit_logits` |

Rules, checked by `mtp_exportable.check_stateful_mtp_drafter_contract`:

- state names start with `mtp_kv` and each has an output of the same name;
- no tensor is named `kv_cache_*`, which the runtime would take for a state
  shared with the target model;
- `mtp_step` and `mtp_prime` agree on `D`, `H`, `ring` and the state names;
- external buffers are in the groups `tflite_weights` and
  `tflite_weights:tf_lite_prefill_decode` only (section 3.4).

### 3.2 Math

Per row, with `RMS(x; w) = x * rsqrt(mean(x^2) + eps) * w`:

```
h   = hidden[s * D : (s + 1) * D]     s = 1 (post_norm) or 0 (pre_norm)
x0  = mtp_linear @ cat[RMS(e; mtp_norm_e), RMS(h; mtp_norm_h)]     (eh)
s0  = RMS(x0; shortcut_moe_pre_norm)
idx, w = route(gate @ s0, router_biases)
u   = RMS(x0; attention_norm)
q, k_new, v_new = wq @ u, wk @ u, wv @ u
K, V = ring_write(mtp_kv_k, mtp_kv_v, k_new, v_new, cache_slot)
x1  = x0 + wo @ flatten(softmax(q K^T / sqrt(Dh) + mask) V)
f   = RMS(x1; ffn_norm)
r   = up_proj @ RMS(experts(down_proj @ s0, idx, w); routed_expert_norm)
y   = x1 + shared.w2 @ crs(shared.w1 @ f) + r
n   = RMS(y; mtp_norm)
draft_id = argmax(lm_head @ n)
p   = n (normed) or y (raw);   projected = cat[p, p]
```

- This is the sublayer order of a sparse-attention + MoE block of the target
  model with one residual stream.
- Dense attention over the ring equals the sparse attention as long as the
  ring holds at most `topk` keys, so `ring <= topk` is enforced and the indexer
  tensors of the MTP layer are not loaded.
- The ring is written before it is read, as a slot-mask blend without scatter.
- Padding rows (`cache_slot < 0`) write nothing and take the experts of row 0
  with zero weights. The runtime leaves stale data in the padding rows of
  `hidden` and `embeddings`.
- `mtp_prime` runs the LM head on the last valid row only and broadcasts its
  token to `draft_ids`.
- The graph is lowered like the target model: the same `odml.rms_norm`,
  `odml.clamped_relu_square`, `TOPK_V2` and routed-expert ops.

### 3.3 Checkpoint keys

| Checkpoint key | Use |
|---|---|
| `mtp_norm_e.weight`, `mtp_norm_h.weight`, `mtp_norm.weight`, `mtp_linear.weight` | input norms, final norm, `[D, 2 * D]` projection |
| `mtp_layers.0.{attention_norm,ffn_norm,shortcut_moe_pre_norm}.weight` | block norms |
| `mtp_layers.0.attention.{wq,wk,wv,wo}.weight` | attention |
| `mtp_layers.0.{gate.weight,router_biases,routed_expert_down_proj.weight,routed_expert_norm.weight,routed_expert_up_proj.weight}` | router and latent path |
| `mtp_layers.0.shared_experts.{w1,w2}.weight` | shared expert |
| `mtp_layers.0.experts.{e}.{w1,w2}.{weight,weight_scale}` | bank records, as stored |
| `mtp_layers.0.attention.indexer.*` | ignored: the ring is dense |
| `*.qscale_weight` | ignored by default: the weights are stored dequantized (`--qscale_mode`) |
| `output.weight`, `tok_embeddings.weight` | LM head, embedder |

Inside the prefixes `mtp_layers.`, `mtp_linear.` and `mtp_norm` the loader
fails on a missing key and on any key outside these sets. Unsupported MTP
params fail up front, naming the field.

### 3.4 Bank, weights and sections

- The routed experts of both signatures are one `odml.lut_moe` op with the
  operands `[x, top_indices, top_weights, bank]`. The bank is a
  `UINT8 [bank_bytes]` tensor: the `ODMLLUTM` header, then one zero-padded
  record per expert at 4 KiB alignment, byte for byte the checkpoint's packed
  tensors.
- By default the bank is streamed: its external buffer has the packing
  `odml.lut_moe_records.v1`. With `--resident_mtp_experts` it is the same bytes
  without a packing, which the runtime maps whole. Switching is a re-run of
  step 2, not of step 1.
- The drafter's weights section holds its dense payloads, then the bank. The
  LM head is not among them: its external buffer points at the payload the
  target model already stores, in the group
  `tflite_weights:tf_lite_prefill_decode`. A payload is shared only if its
  length and SHA-256 equal the target's, so a mismatch (for instance another
  `--dense_quant`) leaves the drafter its own copy and a warning in the report.
- Sections added by step 2: `TFLiteModel` and `TFLiteWeights` of model type
  `tf_lite_mtp_drafter`, and of `tf_lite_embedder` if the bundle had no
  embedder (the drafter takes embeddings; the target model embeds its tokens in
  the graph). Every other section is carried through unchanged.

## 4. Drafter weights and budgets

The runtime compiles the drafter with a copy of the target model's executor
settings and resolves its external buffers by the name of their group:
`tflite_weights` is the drafter's own weights section, and
`tflite_weights:<model type>` the weights section of that model type. A buffer
of any other group is skipped with a warning and stays unresolved.

`mtp_export_report.json` gives what a runtime that streams expert records
needs:

| Key | Meaning |
|---|---|
| `mtp_bank.mode` | `streamed` or `resident` |
| `mtp_bank.group`, `mtp_bank.packing` | of the bank's external buffer |
| `mtp_bank.bytes` | header and records: `header_bytes + records * record_bytes` |
| `mtp_bank.records`, `mtp_bank.record_bytes` | `E_mtp` and the record stride |
| `mtp_bank.top_k` | `K`, records read per row |
| `mtp_bank.rows_per_call` | `{"mtp_step": 1, "mtp_prime": R}` |
| `drafter_dense_bytes` | dense payloads in the drafter's own weights section |
| `external_buffer_groups` | groups the drafter's buffers are in, sorted |

Once weight streaming is combined with the drafter:

1. **Budget.** The drafter's bank is one layer. A call reads at most `K`
   records per row over 1 or `R <= 8` rows, so it always runs in the
   record-cache mode, and a cache larger than `mtp_bank.bytes` is never useful.
   A fixed device cache size copied from the target model must not be applied
   to the drafter a second time. Give the drafter the automatic budget, or a
   value of at most `mtp_bank.bytes`, or use `--resident_mtp_experts`.
2. **Bank overrides.** Target and drafter each keep their bank in their own
   weights section under the same group name. An override keyed by group name
   alone applies to both when settings are cloned, and the drafter's offsets
   are relative to its own section: qualify it by model type or drop it for
   the drafter.
3. **Dense weights.** `drafter_dense_bytes` and a resident bank are not tracked
   by the record-cache budget. Create the drafter before the first run of the
   target model, or cover them with the device reserve.

## 5. Gaps and open points

| # | Topic | Export | Runtime |
|---|---|---|---|
| G1 | The drafter needs an embedding lookup | adds an embedder model when the bundle has none | a token-input target model with a separate embedder has not been run on device |
| G2 | Streaming the drafter's bank | streamed external buffer in the drafter's own weights section; the report gives its budget (section 4) | do not reuse the target's fixed cache size; qualify bank overrides by model type. `--resident_mtp_experts` needs no runtime support |
| G3 | Rollback classes | zero checkpoint states, guarded on the packed bundle | rows mode needs zero checkpoint states; verify on device (section 6) |
| G4 | A pass must fit the cache | `max_num_tokens <= S - max(prefill lengths and verify widths)` | the verifier does not check the cache end |
| G5 | LM head stored once | the drafter's head aliases the target's payload | the cross-type group lookup is covered by runtime tests; that both engines map one device block is still to confirm |
| G6 | Stale padding rows in `mtp_prime` | no ring write, routes aliased to row 0 | none |
| G7 | Rows per pass | `verify_{W}`, `mtp_step` and `mtp_prime` take at most 8 rows | passes of at most 8 rows stay in the record-cache mode; a prefill streams whole banks |
| G8 | Prefill selection | exports every `--prefill_lengths` | only the largest prefill may be compiled by default |
| G9 | Preparing a verify pass ahead | the verify signatures take `tokens` | preparation ahead only works for embedding-input signatures |
| G10 | Depth-aware ring | one ring | recursive rows attend the depth-1 rows of verified positions |
| G11 | Priming after a prefill | every prefill row has `mtp_hidden` | the number of prompt rows the drafter is primed with bounds its context |
| G12 | Padding rows of a verify pass | contract of section 2.3, covered by `mtp_test` on the exported graph | runtime tests do not issue padded passes |

Not part of this export: a compact INT8 key/value cache (one scale per row).
It needs INT8 states end to end and another cache-write composite, and can
follow separately.

## 6. Device checks

These need a device and are not covered by `mtp_test`:

1. `export_nemochonk_mtp_main --check_mtp_parity` on the real checkpoint:
   verdict `eh`, exit 0, and the block-scale probe reports `dequantized`.
2. Steps 1 and 2 on the real checkpoint: step 1 reports
   `verification.rollback.mode == "rows"` and no `runtime_limit_warnings`,
   step 2 reports `lm_head_shared == true` and no `warnings`.
3. Run with `LITERT_NVIDIA_MTP_CHECKPOINT_REPLAY=0`: creating the verifier must
   succeed. With that setting a runtime fails closed instead of falling back to
   replay.
4. The log has these two lines, with `2 * G` and `3 * A` as numbers (a runtime
   without checkpoint and replay ends the first at `position_indexed states.`):

   ```
   RollingStateVerifier (verify_4, W=4): <2 * G> rolling, 0 position_ring, <3 * A> position_indexed states, 0 checkpoint states; rollback by rows.
   StatefulMtpDrafter: drafts=3 verify=verify_4 width=4 ... rollback=rows checkpoint_states=0
   ```
5. Token parity against plain decoding with `LITERT_NVIDIA_MTP_STATE_DIGEST=1`,
   including rounds with fewer than `W - 1` drafts.
6. Acceptance over the step 2 variants (`--h_tap`, `--recur_feed`, and
   `--concat_order` if check 1 was inconclusive): pick the highest number of
   emitted tokens per round.
7. If the drafter fails to compile its `odml.lut_moe`, re-run step 2 with
   `--resident_mtp_experts`.
