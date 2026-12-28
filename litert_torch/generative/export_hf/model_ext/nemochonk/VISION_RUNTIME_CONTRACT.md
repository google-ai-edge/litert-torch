# NemoChonk vision runtime contract

Contract id: `nemochonk.vision.static_buckets.v2`

This file describes what a bundle exported with `--export_vision` expects from
the LiteRT-LM runtime and the TensorRT-RTX compiler plugin. It follows the
runtime's pixel-bucket vision ABI (`GenericModel.pixtral`). A runtime without
that ABI cannot load the vision part of the bundle.

## Models in the bundle

| Model type | Signature | Inputs | Outputs |
| --- | --- | --- | --- |
| `TF_LITE_VISION_ENCODER` | one per bucket, `vision_{H}x{W}` | `images` FLOAT32 `[1, H, W, 3]` | `features` FLOAT32 `[1, T, 3072]` |
| `TF_LITE_EMBEDDER` | `embedder` | `token_ids` INT32 `[1, 1]` | `embeddings` FLOAT32 `[1, 1, 3072]` |
| `TF_LITE_PREFILL_DECODE` | `decode`, `prefill_{N}` | `embeddings` FLOAT32 `[1, N, 3072]` (`N = 1` for `decode`) in place of `tokens`; the other inputs are those of the text-only export | `logits`, `kv_cache_*` |

There is no `TF_LITE_VISION_ADAPTER`. The patch merger and the vision-language
adapter are part of the encoder graph. The weights of the encoder are in a
weights section of the same model type, except with the `fp16` recipe.

## Encoder signatures

- The runtime selects a signature by the static shape of input 0, not by name.
- Each signature has exactly one input. There is no `patch_attention_mask`
  input, so images must not be padded (`pad_to_bucket` is false).
- `H` and `W` are multiples of 28 and at most 1540. The default export has one
  bucket, 896 x 896.
- All signatures share one set of weights.

## Image input

`images` is one RGB image, NHWC, resized to the bucket and normalized as
`(pixel / 255 - mean) / std` with mean `[0.48145466, 0.4578275, 0.40821073]`
and std `[0.26862954, 0.26130258, 0.27577711]`. The runtime preprocessor does
this: it downscales to at most `longest_edge`, rounds each side up to a
multiple of 28, picks the bucket with the closest aspect ratio and then the
closest area, and resizes to the bucket with bicubic filtering.

## Feature output

`features` has `T = (H / 28) * (W / 28)` rows in row-major order, one per merged
patch, each of width 3072 (the text embedding width). It contains **no**
separator rows.

The runtime builds the token layout
`([IMG] * w' + [IMG_BREAK]) * h'` with the last token replaced by `[IMG_END]`,
copies `features` to the `[IMG]` positions, and fills the separator positions
with the embeddings of ids 12 and 13 from `TF_LITE_EMBEDDER`. An image therefore
occupies `h' * (w' + 1)` positions; `max_num_tokens` must exceed that for the
largest bucket.

## Metadata

`LlmMetadata.llm_model_type.generic_model`:

| Field | Value |
| --- | --- |
| `image_enabled` | `true` |
| `delimiter_regex`, `image_token_regex` | `(\[IMG\])` |
| `normalization_config` | mean and std above, `rescale_factor = 1/255` |
| `pixtral` (field 45) | `buckets` (the exported sizes), `pad_to_bucket` unset (false), `longest_edge = 1540`, `patch_size = 14`, `spatial_merge_size = 2`, `image_token_id = 10`, `image_break_token_id = 12`, `image_end_token_id = 13` |
| `add_image_end` | `false` |

Must stay unset: `image_tensor_height`, `image_tensor_width`, `patch_width`,
`patch_height`, `max_num_patches`, `pooling_kernel_size`, `emit_positions`,
`merge_patches`, `start_of_image_token`, `end_of_image_token`, `image_prefix`,
`image_suffix`. The runtime rejects a fixed size or patchify config next to
`pixtral`.

Field 45 is not in the metadata schema this exporter is built against, so the
exporter writes it as raw wire bytes. Unpacking the bundle to text and packing
it again with a builder that lacks the field removes it. Attach vision last,
and check the result with the exporter's verification.

Section metadata of the vision model: `nemochonk_vision_contract`,
`vision_buckets` (comma-separated `{H}x{W}`, in signature order),
`max_image_tokens` (the positions of the largest bucket, `h' * (w' + 1)`),
`patch_size`, `spatial_merge_size`, `image_token_id`, `image_break_token_id`,
`image_end_token_id`, `vision_quant`.

Prompt template: each image part must render as the literal `[IMG]`, for
example:

```
{%- if part['type'] == 'image' -%}[IMG]{%- elif part['type'] == 'text' -%}{{ part['text'] }}{%- endif -%}
```

## Graph properties relied on for TensorRT-RTX

- Static shapes, every tensor of rank at most 4.
- Ops: `RESHAPE`, `TRANSPOSE`, `FULLY_CONNECTED`, `STABLEHLO_COMPOSITE`, `MUL`,
  `ADD`, `LOGISTIC`, `SLICE`, `CONCATENATION`, `GELU`. The `fp16` recipe adds
  `DEQUANTIZE`.
- Composites: `odml.rms_norm` (inputs `x`, `w`; attribute `epsilon = 1e-5`) and
  `odml.scaled_dot_product_attention` with 3 inputs (`q`, `k`, `v` as
  `[1, N, 16, 128]`) and the single attribute `scale`. There is no mask input.
- Patch embedding is a `FULLY_CONNECTED` over reshaped NHWC patches. There is no
  `CONV_2D`.
- The 2D rotary tables are constants per bucket.
- Weights: see the recipes below.

Recommended activation type: the plugin default (BF16). Do not set
`LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS` to an FP16 value for this model.

## Weight recipes (`--vision_quant`)

With `L` transformer blocks each signature has `7L + 4` `FULLY_CONNECTED` ops:
seven per block, plus the patch embedding, the patch merger and the two adapter
layers. All signatures read the same weight constants.

| Recipe | `FULLY_CONNECTED` weights |
| --- | --- |
| `int8` (default) | Per-row symmetric INT8, except the patch embedding, which is FLOAT32. |
| `int4` | INT4 with one scale per 32 inputs (OCTAV clipping) for the `7L` block layers; per-row INT8 for the patch merger and the two adapter layers; FLOAT32 for the patch embedding. Refused unless every bucket has `N % 128 == 0` (G5). |
| `fp32` | FLOAT32. |
| `fp16` | FLOAT16 constants, each behind a `DEQUANTIZE` op (G4). They stay in the model section; the bundle then has no vision weights section. |

The patch embedding (`[2048, 588]`) stays FLOAT32 in `int8` and `int4`: it is
the layer that reads the pixels, and its input width is not a multiple of 64,
which the plugin's INT8 matrix kernel needs.

`bf16` is refused (G7). Norm weights and the RoPE tables are FLOAT32 constants
in every recipe.

## Checking delegation on device

Run with `LITERT_NVIDIA_TENSORRT_LOG_PARTITION_OPS=1` and the vision backend set
to the NPU. For each bucket signature the log line
`NVIDIA TensorRT-RTX partition scan:` must show `selected_ops` equal to
`total_ops`, `unsupported_kinds=0`, `policy_rejected_ops=0` and
`cap_rejected_ops=0`.

## Known gaps (runtime and compiler, not fixed by the exporter)

| Id | Gap | Effect | Where |
| --- | --- | --- | --- |
| G1 | Images are resized to a fixed bucket. The reference model uses a variable grid. | Some quality loss when no bucket matches the image shape. | By design of static buckets |
| G3 | Padding to a bucket needs a masked attention composite, which the plugin rejects. | `pad_to_bucket` must stay false. | Compiler plugin |
| G4 | `DEQUANTIZE` of a FLOAT16 constant is accepted only under the diffusion partition policy. | The `fp16` recipe is not fully delegated under the default policy. | `diffusion_lowering.h`, `tensorrt_graph_builder.cc` |
| G5 | INT4 block weights need the CUDA GEMM, which takes a row count that is a multiple of 128. | `int4` is limited to buckets with `N % 128 == 0`; the exporter refuses others. | `trtllm/subbyte_gemm.h` |
| G7 | A BFLOAT16-stored recipe is not offered: the converter writes FLOAT32 constants for bfloat16 parameters. | None for accuracy or size: `fp16` stores BF16 checkpoint values exactly for `abs(w) >= 2^-17` at the same size, and becomes the compact lossless option once G4 is closed. | Converter |
| G8 | The embedder runs on the CPU and, with `dense_quant=octav`, reads an INT4 block table from an external weights section. The vision executor also uses it for the separators. | Needs an on-device check. | Embedding lookup |
| G9 | Field 45 is carried as raw bytes until the schema is available to the exporter. | A text repack drops it. | Metadata schema |
| G10 | Each bucket is a separate static graph that is prewarmed at start. | VRAM per extra bucket is unmeasured. | Vision executor, compiler plugin |

Closed by the runtime's pixel-bucket ABI: selection among several static sizes
(old G2), bicubic aspect-aware preprocessing (most of old G1), and separator
insertion by the runtime.

The pending TensorRT-RTX vision changes (patch-embedding `CONV_2D`, pooling ops)
are not required by this contract.

## What has been checked

- On the CPU, with tiny synthetic checkpoints (`vision_test`): the eager tower
  against an independent float64 implementation of the checkpoint math; every
  recipe's graph against the properties above, with two buckets per export;
  the exported graphs against the eager tower; weight sharing across
  signatures; the bundle sections; and the metadata, including field 45 read
  back from the final bundle and compared with the protobuf runtime's
  serialization of the same schema.
- Not checked: an export of the full-size checkpoint, a bundle loaded by the
  runtime, and any run through the TensorRT-RTX plugin. The delegation check
  above is still to be done on device.
