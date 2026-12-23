# Qwen4 / Qwen4-MoE `ModelExtension`

`ModelExtension` for exporting Qwen4 (`qwen4`, `qwen4_text`, `qwen4_moe`,
`qwen4_moe_text`, `qwen4_exp`, `qwen4_exp_text`) Hugging Face checkpoints to
`.litertlm` bundles for LiteRT-LM CPU (XNNPACK) and GPU (ML Drift).

## Coverage

*   Hybrid Gated DeltaNet (`linear_attention`) with `silu` / `sigmoid` output
    gates, plus Qwen Sparse Attention (QSA) indexer layers.
*   Hyper-connection residual streams, optionally fused into `odml.hc_*`
    composites (`hc_composites.py`).
*   Dense MLP and static sparse MoE (fused 3D or per-expert 2D checkpoints), FP8
    `weight_scale_inv` dequantization, sharded PLE `ngram_embedding` tables.
*   Static `rank <= 4` vision encoder and adapter (`vision_exportable.py`).
*   MTP drafter and multi-token `verify` signature (`mtp_exportable.py`,
    `mtp35b_exportable.py`).
*   32K dynamic KV cache by default (runtime window 4096), split-cache NPU
    export, and externalized embedder export.

## Quick Start

### Generic `export_hf` (BF16 or pre-quantized `litert_quant` checkpoints)

Qwen4 is registered as a built-in extension, so standard `export_hf` works
directly with both BF16 and pre-quantized `litert_quant` Hugging Face
checkpoints:

```shell
python -m litert_torch.generative.export_hf.export_main \
  --model=/path/to/qwen4_checkpoint \
  --output_dir=/path/to/output_dir
```

### Preset Export (`export_main`)

`export_main` adds named `--preset` configurations (run `--list_presets` to
inspect all options), recipe aliases (`--recipe`), and large-model defaults
(Converter V2 with `--delete_in_memory_params=true`, float32 tracing, and
float16 KV & GPU activations; pass `--noexperimental_use_fp16` for FP32 KV):

```shell
# 35B MoE VL (recommended default: 35b_moe_vl_ple_qsa256k_cw_b32).
TMPDIR=/path/to/large_disk_tmp python -m litert_torch.generative.export_hf.model_ext.qwen4.export_main \
  --preset=35b_moe_vl_ple_qsa256k_cw_b32 \
  --model_dir=/path/to/qwen4_35b_moe_vl \
  --output_dir=/tmp/qwen4_35b_moe_vl_litertlm
```

Built-in presets (`--list_presets`; all default to `experimental_use_fp16=true`,
pass `--noexperimental_use_fp16` for FP32 KV):

| Preset | Highlights |
| :--- | :--- |
| `35b_moe_vl_ple_qsa1m_rc` | **Flagship 35B MoE + PLE VLM**: 256K default context (`max_num_tokens=262144`) / 1M dynamic QSA (`P=262147`), `768px` vision (576 tokens), `--ple_lookup_on_cpu=true`, `--fuse_hc_down_inject=true`, `--pre_flatten_moe_experts=true` |
| `35b_moe_ple_qsa256k_cw_b32` | 35B MoE + PLE text (`cw_b32_moe`, ~17.1 GiB, single-pass fast-decode), 256K dynamic QSA (`P=65537`) |
| `35b_moe_vl_ple_qsa256k_cw_b32` / `_m48h8` | Same + `--export_vision_encoder=true` (`768px`, 576 tokens) |
| `35b_moe_ple_qsa256k_m48h4` / `_m48h8` | 35B MoE + PLE text, 256K dynamic QSA (`P=65537`) |
| `35b_moe_ple_qsa4k_m48h4` / `_m48h8` | 35B MoE + PLE text, fixed 4096 QSA composites |

Other useful flags: `--dry_run` (print the resolved export plan),
`--export_vision_encoder`, `--export_mtp_drafter`, `--enable_qsa_indexer`,
`--use_hc_composites`, `--target=npu:<vendor>`.

### Quantization Recipes (`--recipe=<alias>`)

| Alias | Recipe | Notes |
| :--- | :--- | :--- |
| `cw_b32_moe` | `recipe_35b_moe_cw_b32.json` | 35B MoE float-PTQ default (~17.1 GiB, single-pass fast-decode): OCTAV channelwise int4 MoE experts, OCTAV b32 int4 backbone FCs, int8 `lm_head`/shared/router. |
| `cw_h256_moe` | `recipe_35b_moe_cw_h256.json`, then `dynamic_wi8_afp32` | 35B MoE H256 alternative (~17.0 GiB). |
| `cw_h256_moe_ultra` | `recipe_35b_moe_cw_h256_ultra.json`, then `dynamic_wi8_afp32` | 35B MoE ultra-compact (~16.7 GiB). |
| `m48h4_moe` | `recipe_m48h4_moe.json` | 35B MoE with int4 experts, int4 MLP, and int4 embeddings/`lm_head`. |
| `m48h8_moe` | `recipe_m48h8_moe.json` | 35B MoE with int8 backbone/embeddings/`lm_head` and int4 experts. |
| `i8h4` (default) | `recipe_i8h4.json` | int8 linear / GDN / HC / router, int4 embeddings and `lm_head`. |
| `wi8_all` | `recipe_wi8_all.json` | Channelwise int8 everywhere. |

Comma-separated `--recipe` entries (e.g. `--recipe=<recipe.json>,int8`) are
applied as consecutive quantization passes.

## One-Command 35B MoE RC Export Pipeline (`export`)

The 35B MoE bundle (`max_num_tokens=262144` default context, resizable up to 1M)
can be exported in **one command** with `export`, which runs offline OCTAV
pre-quantization, QSA INT8 KV calibration, and zero-copy Converter V2 export in
separate subprocesses to keep peak host RAM low:

```shell
python -m litert_torch.generative.export_hf.model_ext.qwen4.export \
  --model_dir=/path/to/Qwen4-35B-A3B \
  --output_dir=/path/to/out_dir
```

Pass `--prequant_dir=<dir>` or `--kv_scales_json=<path>` to reuse cached
artifacts across runs, `--skip_int8_kv` for an FP16-KV bundle, or `--dry_run`
to inspect the exact commands. `--model_dir` shards must be regular files (or
hard links), not symlinks pointing outside the checkpoint directory.

To run the stages individually:

1.  **Offline pre-quantization (`--recipe_mode=rc_b32`):** Quantizes backbone
    FCs and `embed_tokens` to OCTAV INT4 b32, PLE n-gram shards to OCTAV INT4
    b128, HC mixers to per-channel INT8, MoE experts to OCTAV INT4 CW with FP16
    scales (and OCTAV INT4 b128 on outlier layers 0/14/18/34/35/37/38/39), and
    `lm_head`/router/shared/vision to per-channel INT8.

    ```shell
    python -m litert_torch.generative.export_hf.model_ext.qwen4.quantize_safetensor \
      --source_dir=$CKPT --output_dir=$PREQUANT_DIR --recipe_mode=rc_b32
    ```

2.  **QSA INT8 KV calibration (once per checkpoint):** Collects per-layer K/V
    activation statistics across 64 prompts (`high_accuracy`, `p99_99`).

    ```shell
    python -m litert_torch.generative.export_hf.model_ext.qwen4.calibrate_qsa_kv_int8 \
      --model_dir=$CKPT --output_json=$KV_SCALES_JSON \
      --mode=high_accuracy --percentile=p99_99
    ```

3.  **Zero-copy Converter V2 export (`--preset=35b_moe_vl_ple_qsa1m_rc`
    `--recipe=none`):** Streams the pre-quantized safetensors directly into
    `.litertlm` with native symmetric INT8 QSA KV caches.

    ```shell
    python -m litert_torch.generative.export_hf.model_ext.qwen4.export_main \
      --preset=35b_moe_vl_ple_qsa1m_rc \
      --model_dir=$PREQUANT_DIR --recipe=none \
      --kv_scales_json=$KV_SCALES_JSON --kv_percentile=p99_99 \
      --output_dir=$OUT_DIR
    ```
