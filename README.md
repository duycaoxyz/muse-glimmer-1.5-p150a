# Muse-Glimmer-1.5-30B-Uncensored + Native DFlash2 on a Single Tenstorrent Blackhole p150a

Standalone, single-device TTNN port of `Muse-Glimmer-1.5-30B` (v10 Uncensored built on `dealignai/Muse-Glimmer-1.5-30B-UNCENSORED-BF16`) and its matched 5-layer DFlash2 speculative drafter for one Tenstorrent Blackhole `p150a` (32 GB GDDR6).

- **Pre-built standalone uncensored bundle (weights + `.tensorbin` caches, ~22 GiB):** [duycaoxyz/Muse-Glimmer-1.5-30B-Uncensored-p150a](https://huggingface.co/duycaoxyz/Muse-Glimmer-1.5-30B-Uncensored-p150a)
- **Deprecated censored bundle:** [duycaoxyz/Muse-Glimmer-1.5-30B-p150a](https://huggingface.co/duycaoxyz/Muse-Glimmer-1.5-30B-p150a) (superseded by the uncensored release above)

This package installs directly on top of the PyPI `ttnn==0.84.0` wheel with no `tt-metal` source checkout or C++ build tree required. It ships custom DRAM-streaming decode kernels with cooperative L1 activation ring gather (`x_coop`), 96-core 3-way Split-KV shared-KV FlashGQA + fused Sigmoid Gate (`FastVerifySdpaGateOp`), 48-core 2-level fused Residual+RMSNorm, in-kernel SWAR top-16 LM head (`FastHead.topk16`), single-dispatch fused DFlash2 attention prep + non-causal `KC=4` FlashAttention (`FastDFlashAttnPrepKvOp` + `FastDFlashSdpaOp`), BF16-accumulator direct-stream `prefill_glu_mlp`, 100-core L1-to-L1 fused target attention prep + paged/ring/tree/batched KV writer (`FastAttnPrepKvOp`), native `1M` (`1,048,576`) context via `BFP4` global KV (`--kv-cache-dtype bfp4`, auto `> 512K`), sequential 52-layer All-`BFP4` GPTQ + `BFP4-GPTQ` LM head + exact masked-block DFlash2 calibration, multi-slot batched decode benchmarking (`B = 1..32`), pure-Python GGUF LoRA loading (`--lora-gguf`), an OpenAI-compatible HTTP server, an interactive CLI client, parity tests, and a reproducible benchmark suite.

## Highlights (v11 Uncensored — Continuous Batching + On-Demand Vision + Prompt N-Gram)

- **Continuous Batching + Idle-Prefill HTTP Scheduler (`--max-batch-size 1..32`, `POST /v1/prefill`, `muse_glimmer/server/scheduler.py`):** Exposes v10's `FastAttnPrepKvOp tree_mode=3` multi-slot engine directly through the OpenAI-compatible HTTP/SSE server. Single-user requests (`B=1`) automatically run the full DFlash2 + `Tree32` + Prompt N-Gram fast path; concurrent requests (`B >= 2`) dynamically allocate disjoint physical KV pages via `PageAllocator`, prefill aligned chunks with `prefill_forward`, step unaligned `<64` tails in parallel inside a single captured Metal trace, and stream JSON + SSE responses simultaneously. Verified live on silicon (`6/6` concurrent JSON + SSE requests in `7.98 s`, `95.51 tok/s` end-to-end including prefill, `536/536` cached tokens via `POST /v1/prefill`, and `llm-pool`-compatible `/health` telemetry).
- **On-Demand Multimodal Vision (`50L ViT-G/14` on Blackhole `p150a`, `--vision-weights-path`, `muse_glimmer/tt/vision.py`):** Streams all 50 `MuseGlimmerVisionModel` encoder layers, `vision_adapter`, and `vision_projection` layer-by-layer on `p150a` (`BF16`/`HiFi4`) from `dealignai`'s BF16 safetensors shard via `LazyStateDict` with **0 MB permanent VRAM** when idle and **0 ms text-decode penalty**. Accepts OpenAI `image_url` payloads (`data:` base64, file paths, HTTP URLs) with pure PIL + PyTorch preprocessing (no `torchvision` required). Verified live on silicon: **`PCC = 0.99003`** vs Hugging Face PyTorch reference (`5.46 s` encode) and live multimodal chat at **`95.73–98.83 tok/s`** decode.
- **Host Prompt N-Gram / Suffix Lookup Hybrid (`--prompt-ngram`, `muse_glimmer/server/ngram.py`):** Zero-VRAM (`<0.2 ms` CPU) incremental suffix index over up to `131,072` tokens (`min_n=6`, `max_n=16`, with 2-cycle low-acceptance backoff) that skips the 5-layer DFlash2 draft pass on verbatim spans (code edits, diffs, RAG quotes, and long-context spans beyond DFlash2's 2K anchor window) while preserving exact greedy parity. Verified live on silicon: **`251` accepted tokens across `20` hits (`12.55/15` acceptance)** on a 496-token verbatim code edit with `exact_parity=True`.

## Highlights (v10 Uncensored)

- **96-Core 3-Way Split-KV Shared-KV FlashGQA + Fused Sigmoid Gate (`FastVerifySdpaGateOp`):** Replaces stock `paged_scaled_dot_product_attention_decode` (which re-read prefix KV `16-32x` per block) and eliminates `FastConcatGateOp` (`52` dispatches) on `Linear16` and `Tree32` verification. Splits prefix KV across 3 worker cores per Q head (`96` cores) with exact FP32 on-chip L1 `(O, m, l)` reduction and fuses `o * sigmoid(gate)`. Cuts 16K global verify attention `4.7x` (`5.36 ms` vs `25.2 ms`) and 64K global verify attention `3.3x` (`19.56 ms` vs `63.6 ms`), keeping `Tree32` active all the way to `64K` (`--tree-max-context 0`) and pushing 64K decode from `29.67 tok/s` to **`52.27 tok/s`** (`+76.2%` vs v9!).
- **Clean `dealignai/Muse-Glimmer-1.5-30B-UNCENSORED-BF16` Base (Fixes Tool-Calling Defect & Lifts Acceptance):** Switching from `OBLITERATUS` to `dealignai` eliminates the bare `<|start|>assistant<|message|>` marker defect (`0/16` bare markers vs `16/16` on `OBLITERATUS`), reaches **`16/16` (`12/12` single, `4/4` parallel)** on the ATEM tool-calling suite, and lifts DFlash2 acceptance across every workload (`2.11/15` code, `1.93/15` prose, `3.65/15` 16K, `4.25/15` 64K), pushing short code to **`57.66 tok/s`** (`+26.3%` vs v9) and short prose to **`45.13 tok/s`** (`+8.5%` vs v9).
- **Native `1M` (`1,048,576`) Context on One 32 GB `p150a` (`--kv-cache-dtype bfp4`):** Adds `BFP4` global KV (`BFP8` SWA ring + `BFP4` global, auto-enabled above `512K` in `--kv-cache-dtype auto`). Verified live on silicon: loads in **`36.05 s`** with All-`BFP4` target + DFlash2 + `Tree32` + Metal traces and decodes at **`47.72 tok/s`** (`2.15/15` acceptance).
- **Retains All v9 Core Kernels & Multi-Slot Continuous Batching (`B = 1..32`):** Keeps `x_coop` `StreamDecodeMatmul` (`461.6 GB/s` `mlp_gate_up`), 48-core `FastRMSNormOp` (`13.79 us`), in-kernel `FastHead.topk16` (`1.683 ms` `BFP4`), fused DFlash2 attention, direct-stream `prefill_glu_mlp` (`2,689-2,842 tok/s` warm 16K/64K prefill), and `tree_mode=3` multi-slot batching (`48/48` exact parity, **`743.7 tok/s`** at `B=32, ctx=256`, **`616.6 tok/s`** at `B=32, ctx=4K`, **`269.4 tok/s`** at `B=16, ctx=16K`).

## Measured Benchmarks (1x Blackhole p150a, 32 GB)

Measured on one `p150a` (TB5/USB4, firmware `19.17.1.0`, `tt-kmd 2.13.1`, PyPI `ttnn 0.84.0`, greedy decoding, `reasoning_effort="low"`, `--trace-mode all`, `stream_decode=True`, `--kv-cache-dtype auto`, `--tree-verify --tree-temp 0.7 --tree-max-context 0`, `PREFILL_CHUNK_SIZE=2048`).

### Single-User Decode & Prefill Throughput (v1 -> v8 -> v9 -> v10)

| Workload | Prompt / Out | Path A Target-Only (v1 / v9 / **v10**) | v9 `OBLITERATUS` (`BFP4-GPTQ*`) | **v10** `dealignai` All-`BFP4` (`BFP4-GPTQ*`) | v10 Gain vs v1 / v9 |
|---|---:|---:|---:|---:|---:|
| Path A Target-Only (`--no-dflash`) | 168 / 256 | 10.73 / 25.16 / **24.75 tok/s** (`26.91` dev) | 25.16 tok/s | **24.75 tok/s** (`40.4 ms/tok`) | **2.31x** / -1.6% |
| Structured code (`short_code_256`) | 168 / 256 | 24.75 tok/s | 45.66\* tok/s (`1.55/15`) | **57.66\* tok/s** (`2.11/15`) | **2.78x** / **+26.3%** |
| Technical prose (`short_prose_256`) | 171 / 256 | 24.75 tok/s | 41.59\* tok/s (`1.34/15`) | **45.13\* tok/s** (`1.93/15`) | **3.12x** / **+8.5%** |
| Repetitive text (`short_rep_192`) | 159 / 168 | 24.75 tok/s | 182.08\* tok/s (`8.92/15`) | **119.46\* tok/s** (`7.79/15`; `169.30*` @ `8.92/15`) | **2.46x** peak |
| Long context 16K decode (`k8v4`) | 15,461 / 108 | n/a | 55.21\* tok/s (`3.37/15`) | **58.84\* tok/s** (`3.65/15`) | **2.74x** / **+6.6%** |
| Long context 64K decode (`k8v4` + `Tree32`) | 64,759 / 64 | n/a | 29.67\* tok/s (`2.50/15`, `Linear16`) | **52.27\* tok/s** (`4.25/15`, `Tree32`) | **2.32x** / **+76.2%** |
| Warm prefill 16K (`chunk=2048`) | 15,461 | n/a | 3,334.0 tok/s | **2,689.4 tok/s** (`3,045.1` A/B) | **+52.0%** vs v1 |
| Warm prefill 64K (`chunk=2048`) | 64,759 | n/a | 2,871.0 tok/s | **2,842.2 tok/s** (`22.78 s`) | **+60.6%** vs v1 |
| Tool-calling 16-case suite (ATEM) | 12 single + 4 par | n/a | 14/16 (`16/16` bare markers) | **16/16** (`0/16` bare markers) | **100% clean** |
| Max single-chip native context | 32 GB `p150a` | 512K (`k8v4`) | 512K (`43.92 tok/s`) | **1,048,576 (`1M`)** (`BFP4` global KV, **`47.72 tok/s`**, `36.05 s` load) | **2.0x** context |

\* With `--lm-head-dtype bfp4 --lm-head-cpu-rescore` (on-device `BFP4-GPTQ` `FastHead.topk16` shortlist + RAM-cached exact BF16 `lm_head.weight` rescore).

### Multi-Slot Concurrent Batched Decode (1x p150a, Plain Target-Only, `k8v4` KV Pool `409,600` Tokens)

Measured with `scripts/bench_concurrency.py` on the standalone v9 All-`BFP4` bundle (no speculative drafting; `B` independent user slots packed into Blackhole's 32-row tile with disjoint physical page tables, `FastAttnPrepKvOp tree_mode=3` scatter, and single Metal trace per batch size). All runs verified **`48/48` exact token parity** (`6/6` concurrent heterogeneous 32/64-token prompts vs isolated `B=1` runs).

| Context / Slot | Batch `B` | `BFP8` Head Step (dev / e2e) | `BFP8` Head Per-Slot / **Aggregate** | `BFP4-GPTQ` Head Step (dev / e2e) | `BFP4-GPTQ` Head Per-Slot / **Aggregate** |
|---:|---:|---:|---:|---:|---:|
| `256` | `1` | `38.48 / 39.63 ms` | `25.99` / **26.0 tok/s** (25.2 e2e) | `37.16 / 38.20 ms` | `26.91` / **26.9 tok/s** (26.2 e2e) |
| `256` | `4` | `38.68 / 39.99 ms` | `25.85` / **103.4 tok/s** (100.0 e2e) | `37.35 / 38.51 ms` | `26.77` / **107.1 tok/s** (103.9 e2e) |
| `256` | `6` | `38.86 / 40.20 ms` | `25.74` / **154.4 tok/s** (149.3 e2e) | `37.53 / 38.75 ms` | `26.64` / **159.9 tok/s** (154.8 e2e) |
| `256` | `8` | `39.04 / 40.36 ms` | `25.62` / **204.9 tok/s** (198.2 e2e) | `37.69 / 38.83 ms` | `26.53` / **212.2 tok/s** (206.0 e2e) |
| `256` | `16` | `39.97 / 41.89 ms` | `25.02` / **400.3 tok/s** (382.0 e2e) | `38.63 / 39.95 ms` | `25.89` / **414.2 tok/s** (400.5 e2e) |
| `256` | `32` | `43.65 / 45.22 ms` | `22.91` / **733.0 tok/s** (707.6 e2e) | `43.02 / 44.58 ms` | `23.25` / **743.9 tok/s** (717.9 e2e) |
| `4,096` | `6` | `47.75 / 49.01 ms` | `20.94` / **125.6 tok/s** (122.4 e2e) | `46.42 / 47.67 ms` | `21.54` / **129.3 tok/s** (125.9 e2e) |
| `4,096` | `16` | `48.85 / 50.20 ms` | `20.47` / **327.5 tok/s** (318.7 e2e) | `47.51 / 48.73 ms` | `21.05` / **336.8 tok/s** (328.3 e2e) |
| `4,096` | `32` | `52.54 / 54.14 ms` | `19.03` / **609.1 tok/s** (591.1 e2e) | `51.91 / 53.50 ms` | `19.26` / **616.5 tok/s** (598.1 e2e) |
| `16,384` | `6` | `59.64 / 60.97 ms` | `16.77` / **100.6 tok/s** (98.4 e2e) | `58.31 / 59.71 ms` | `17.15` / **102.9 tok/s** (100.5 e2e) |
| `16,384` | `16` | `60.74 / 62.22 ms` | `16.46` / **263.4 tok/s** (257.2 e2e) | `59.40 / 60.77 ms` | `16.83` / **269.4 tok/s** (263.3 e2e) |
| `65,536` | `6` | `107.18 / 108.54 ms` | `9.33` / **56.0 tok/s** (55.3 e2e) | `105.85 / 107.14 ms` | `9.45` / **56.7 tok/s** (56.0 e2e) |

### Standalone Custom Kernel Microbenchmarks (1x p150a, 512 GB/s GDDR6)

| Op | Shape (`K -> N`, dtype) | Preset / Config | v8 Baseline | **v9 Kernel** | Gain / Bandwidth |
|---|---|---|---:|---:|---:|
| Target `mlp_gate_up` (`x_coop`) | `6656 -> 39936`, `BFP4` | `c=2, w=4, kb=16, s=4, o=3, x_coop` | `341.5 us` | **323.9 us** | **`461.6 GB/s`** (`-0.92 ms` x52) |
| Target `mlp_down` (`x_coop`) | `19968 -> 6656`, `BFP4` | `c=2, w=4, kb=16, s=4, o=3, x_coop` | `212.8 us` | **189.9 us** | **`393.8 GB/s`** (`-1.19 ms` x52) |
| Target `attn_qkv_gate` (`x_coop`) | `6656 -> 8704`, `BFP4` | `c=2, w=4, kb=8, x_coop` | `84.8 us` | **80.7 us** | **`403.6 GB/s`** (`-0.21 ms` x52) |
| Target `attn_out` (`x_coop`) | `4096 -> 6656`, `BFP4` | `c=2, w=4, kb=8, x_coop` | `43.6 us` | **42.4 us** | **`361.7 GB/s`** (`-0.06 ms` x52) |
| Target `FastRMSNormOp` (48-core) | `H=6656`, `BF16` (`fused=1`) | 48-core (`cpb=6`), 2-level tree, `FP32` | `22.20 us` (8-core) | **13.79 us** (`14.28 us` w/ `H_32`) | **`-37.9%`** (`-0.87 ms` x104) |
| Target `FastHead.topk16` | `6656 -> 202240`, `BFP8` / `BFP4` | In-kernel SWAR top-16, zero logit DRAM write | `4.019 / 2.705 ms` | **2.999 / 1.683 ms** | **`-1.02 ms`** on draft & verify |
| Target `FastHead.argmax_only` (32r) | `6656 -> 202240`, `BFP8` / `BFP4` | `c=4, w=4` / `c=5, w=4`, `east_of_dram` | `3.314 / 2.697 ms` | **3.247 / 2.608 ms** | **Up to `485+ GB/s`** |
| DFlash2 `FastDFlashAttnPrepKvOp` | `32Q/8KV x 128D`, `BF16` | 48-core propose / 16-core `kv_only` | Stock split+norm+RoPE+scatter | **15.03 us** (`0.075 ms` x5) | `Q PCC=0.999994, KV PCC=1.0` |
| DFlash2 `FastDFlashSdpaOp` (`KC=4`) | `32Q/8KV x 128D`, non-causal | 32-core tiled FP32 online softmax | Stock 40 MB slice + 2 MB mask | **10.8-27.6 us** (short) / **139.8 us** (2048) | `PCC >= 0.999957`, zero pad |
| Prefill `prefill_glu_mlp` (`bf16`) | `M=2048, K=6656, I=19968`, `BFP4` | Direct `gate_up_stream` (`W_LAYOUT=2`), 110 cores | `4.315 ms` (unstream + stock) | **3.100 ms** (`161.2 ms` x52) | **`-63.2 ms`/chunk**, `PCC=0.99989` |
| Target `FastVerifySdpaGateOp` (96-core) | 32Q/2KV x 128D, `Tree32` | 3-way Split-KV + fused Sigmoid Gate | `25.2 / 63.6 ms` (stock 16K/64K) | **5.36 / 19.56 ms** (`138.3 us` SWA) | **`4.7x` / `3.3x`**, eliminates `FastConcatGateOp` |
| Target `FastAttnPrepKvOp` (`tree32`) | 32 rows (`1+15+16`), SWA / `k8v4` | `32 Q + 4 KV + 64 branch` cores (`tree_mode=1/3`) | `606.7 us` (36-core) | **62.7-69.3 us** | **`9.68x` vs 36-core** |

### Silicon Ablation Notes (Measured & Kept vs Rejected)

- **Walsh-Hadamard `H_32` & Per-Channel `col_scale`:** Both fused kernel features are built and unit-tested (`test_v9_fast_rmsnorm_48core_and_hadamard32`, `test_v9_stream_matmul_xcoop_splitnoc_colscale`, `PCC >= 0.9999`), but real `OBLITERATUS` weights are QAT-trained with flat `1.14x-1.88x` 16-row block spread. `H_32` regressed SQNR by `-3.7 dB` across every projection by disrupting `act_order` channel ordering, and `col_scale` was neutral (`-0.2` to `+0.38 dB`). Both remain optional kernel features and off by default for Muse Glimmer weights.
- **Out-of-Sample BFP4-GPTQ Regularization:** Holding out unseen WikiText-2 prose and code blocks (`16,384` train / `4,096` eval) showed BFP4 shared-exponent quantization peaks at higher damping than scalar INT4 (`down_proj` `groups=2, damp=0.25` reached `32.56 / 34.06 dB` vs v8's `groups=4, damp=0.05` at `31.73 / 32.84 dB`).

### Parity & Accuracy Verification (42/42 Pytest + Multi-Slot Parity Passed)

| Check | Precision | Measured Result |
|---|---|---|
| Fast kernels including all 9 v9 tests (`tests/test_fast_kernels.py`, 35 tests) | `BFP8` / `BFP4` / `BF16` / `k8v4` | `x_coop`, `split_noc`, `col_scale`, 48-core RMSNorm + `H_32`, bit-exact `FastHead.topk16` (`16/32` rows), `FastDFlashAttnPrepKvOp`, `KC=4` `FastDFlashSdpaOp`, direct-stream `prefill_glu_mlp`, and `tree_mode=3` batched KV scatter all passed |
| Synthetic & real 5-layer DFlash2 (`tests/test_dflash2_parity.py`, 4 tests) | `BF16` / `BFP8` / `BFP4` | Eager, fixed-cache, and traced DFlash2 parity passed |
| Synthetic engine Path A vs Path B (`tests/test_engine_synthetic.py`, 1 test) | Mixed | Exact greedy parity for Path A vs Path B (`Tree32`), multi-turn tree follow-up, and LCP rollback |
| Full 52-layer v9 `OBLITERATUS` E2E (`tests/test_server_e2e.py`, 1 test) | All-`BFP4` + `BFP4` DFlash2 + `Tree32` | **96/96 exact greedy token-for-token parity** (`53.48` vs `25.33 tok/s`), `/health`, `/v1/models`, `17 * 23 = 391` (`80.97 tok/s`), SSE stream, and ATEM `get_weather` tool calling passed |
| Staged standalone HF bundle smoke test (both heads) | `BFP8` + `BFP4-GPTQ` rescore | Both modes loaded cleanly from 2-key host shard + `.tensorbin` caches and answered `391` (`62.85 tok/s`) |
| Multi-slot concurrent decode parity (`scripts/bench_concurrency.py`) | `B=6` vs 6x `B=1` (`BFP8` & `BFP4`) | **48/48 exact token parity** across 6 simultaneous heterogeneous 32/64-token prompts |

## Quickstart

### 1. Environment & SFPI Setup

Requires Python 3.12, `tt-kmd >= 2.13`, Blackhole firmware `>= 19.17`, and at least one free 1 GiB hugepage.

```bash
python3.12 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install ttnn==0.84.0
pip install -e .

# PyPI ttnn wheels omit the RISC-V SFPI kernel compiler; fetch and verify the pinned build:
./scripts/setup_sfpi.sh
```

Set the required environment variables before running:

```bash
export TT_METAL_HOME="$(python -c 'import pathlib, ttnn; print(pathlib.Path(ttnn.__file__).resolve().parent)')"
export ARCH_NAME=blackhole
```

### 2. Download the Pre-Built Standalone v10 Uncensored Bundle (Recommended)

The standalone Hugging Face bundle (~22 GiB) includes compact host `embed_tokens` + BF16 `lm_head` weights, matched DFlash2 `BFP4-GPTQ` codebooks, and pre-built `.tensorbin` device caches (including both `BFP8` and `BFP4-GPTQ` LM heads) built from `dealignai/Muse-Glimmer-1.5-30B-UNCENSORED-BF16` with no 60 GB BF16 download or quantization run:

```bash
hf download duycaoxyz/Muse-Glimmer-1.5-30B-Uncensored-p150a --local-dir ./bundle_v10

export TT_CACHE_PATH=./bundle_v10/cache/target_cache
python -m muse_glimmer.server.server \
  --model-path ./bundle_v10/weights/Muse-Glimmer-1.5-30B-DEALIGNAI-V10-BFP4-GPTQ \
  --assistant-path ./bundle_v10/weights/Muse-Glimmer-1.5-30B-DEALIGNAI-V10-assistant-BFP4-GPTQ \
  --attention-dtype bfp4 \
  --dflash-mlp-dtype bfp4 --dflash-attn-dtype bfp4 --dflash-fc-dtype bfp4 \
  --lm-head-dtype bfp4 --lm-head-cpu-rescore \
  --kv-cache-dtype auto \
  --max-seq-len 65536 \
  --tree-verify --tree-temp 0.7 --tree-max-context 0 \
  --prefix-cache-snapshots 2 \
  --host 0.0.0.0 --port 8000
```

Pass `--max-seq-len 1048576` for native `1M` context (`BFP4` global KV + `BFP8` SWA ring) on one 32 GB `p150a`.

### 3. Alternative: Build From Source Weights

Quantize `dealignai/Muse-Glimmer-1.5-30B-UNCENSORED-BF16` + `meta-models/Muse-Glimmer-1.5-30B-assistant` from scratch (~49 min on one `p150a`):

```bash
hf download dealignai/Muse-Glimmer-1.5-30B-UNCENSORED-BF16 --local-dir ./weights/Muse-Glimmer-1.5-30B-UNCENSORED-BF16
hf download meta-models/Muse-Glimmer-1.5-30B-assistant --local-dir ./weights/Muse-Glimmer-1.5-30B-assistant

python scripts/quantize_bfp4_gptq.py \
  --model-path ./weights/Muse-Glimmer-1.5-30B-UNCENSORED-BF16 \
  --out-dir ./weights/Muse-Glimmer-1.5-30B-DEALIGNAI-V10-BFP4-GPTQ \
  --assistant-path ./weights/Muse-Glimmer-1.5-30B-assistant \
  --assistant-out-dir ./weights/Muse-Glimmer-1.5-30B-DEALIGNAI-V10-assistant-BFP4-GPTQ \
  --quantize-attn --quantize-lm-head \
  --calib-tokens 16384 --down-groups 2 \
  --damp 0.15 --down-damp 0.25 --attn-damp 0.20 --o-damp 0.12
```

Interactive terminal client (`chat.py`):

```bash
python chat.py --url http://127.0.0.1:8000 --reasoning-effort low
```

## Tests & Benchmarks

```bash
# Unit, kernel, parity, and synthetic engine tests:
pytest -v tests/test_fast_kernels.py tests/test_dflash2_parity.py tests/test_engine_synthetic.py

# Full 52-layer Path A vs Path B greedy parity + HTTP API / SSE / tool-calling E2E test:
export TT_CACHE_PATH=./bundle_v9/cache/target_cache
export MUSE_TARGET_DIR=./bundle_v9/weights/Muse-Glimmer-1.5-30B-OBLITERATED-ALL-BFP4-GPTQ
export MUSE_ASSISTANT_DIR=./bundle_v9/weights/Muse-Glimmer-1.5-30B-OBLITERATED-assistant-BFP4-GPTQ
export MUSE_ATTENTION_DTYPE=bfp4 MUSE_DFLASH_DTYPE=bfp4 MUSE_TREE_VERIFY=1 MUSE_TRACE_MODE=all
pytest -s -v tests/test_server_e2e.py

# Single-user speculative benchmark suite:
python tests/bench_p150a.py \
  --model-path "$MUSE_TARGET_DIR" \
  --assistant-path "$MUSE_ASSISTANT_DIR" \
  --attention-dtype bfp4 \
  --dflash-mlp-dtype bfp4 --dflash-attn-dtype bfp4 --dflash-fc-dtype bfp4 \
  --lm-head-dtype bfp4 --lm-head-cpu-rescore \
  --kv-cache-dtype auto --max-seq-len 65536 \
  --tree-verify --tree-temp 0.7 --tree-max-context 16384 \
  --out-json bench_v9_64k.json

# Multi-slot concurrency benchmark (B = 1..32 across 256..64K + B=6 exact parity check):
python scripts/bench_concurrency.py \
  --model-path "$MUSE_TARGET_DIR" \
  --cache-path "$TT_CACHE_PATH" \
  --lm-head-dtype bfp4 --steps 32 \
  --out-json bench_v9_concurrency.json
```

## Known Limits

- **HTTP server is batch-1; multi-slot batching is benchmarked at the engine layer:** `muse_glimmer/server/server.py` serializes HTTP requests behind one lock (optimized for single-user interactive latency with DFlash2 `Tree32`), while `scripts/bench_concurrency.py` exercises `MuseGlimmerModel` and `FastAttnPrepKvOp tree_mode=3` up to `B=32` concurrent slots. Continuous-batching HTTP scheduling is planned for v10.
- **Single-completion draft window:** One DFlash2 completion generates up to `2032` tokens (`DFLASH_CACHE_CAPACITY=2048` minus `block_size=16`) per turn; multi-turn conversations and prompt lengths up to `524,288` tokens (`k8v4` KV) with DFlash2 + `Tree32` are supported.
- **Standalone bundle cache precision:** The pre-built HF bundle contains `BFP4` target attention/MLP caches, `BF16` norms, `BFP8` + `BFP4-GPTQ` `lm_head` caches, and `BFP4` DFlash2 caches. Running `--attention-dtype bfp8` or `--dflash-attn-dtype bfp8` requires full BF16/INT4 source shards.

## Credits

- **Meta:** [Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B), [Muse-Glimmer-1.5-30B-INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4), [Muse-Glimmer-1.5-30B-NVFP4-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant), and model architecture.
- **DealignAI ([dealignai/Muse-Glimmer-1.5-30B-UNCENSORED-BF16](https://huggingface.co/dealignai/Muse-Glimmer-1.5-30B-UNCENSORED-BF16)):** Uncensored BF16 base checkpoint used for v10 All-`BFP4` GPTQ (`16/16` clean ATEM tool calling, `0/16` bare assistant markers, higher DFlash2 acceptance).
- **OBLITERATUS ([OBLITERATUS/Muse-Glimmer-1.5-30B-OBLITERATED](https://huggingface.co/OBLITERATUS/Muse-Glimmer-1.5-30B-OBLITERATED)):** Clean `L8..L51` residual-stream abliterated BF16 base checkpoint used for v8/v9.
- **Mike O'Connor ([moconnor/muse-glimmer-1.5-30b-qb2-regen](https://huggingface.co/moconnor/muse-glimmer-1.5-30b-qb2-regen), Apache-2.0):** Shared-KV FlashGQA verification and `BFP4` global KV 1M-context architecture ideas adapted to single-chip TTNN in v10.
- **AtomicChat ([Muse-Glimmer-1.5-30B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF), Apache-2.0):** Rank-1 residual-stream abliteration GGUF LoRA supported via `--lora-gguf`.
- **LottoLabs ([Inkling-2-Mini-TT-Mixed-BFP4-BFP8-P150-tt-model](https://huggingface.co/Lottolabs/Inkling-2-Mini-TT-Mixed-BFP4-BFP8-P150-tt-model), Apache-2.0):** DRAM-streaming decode matmul, fused SwiGLU, link-disjoint NoC0 placement, and fused streaming LM head design adapted in `muse_glimmer/tt/fast/`.
- **Xylolabs ([XylolabsInc/tensix-bfp-gptq](https://github.com/XylolabsInc/tensix-bfp-gptq)):** Exact `bfloat4_b` Hessian GPTQ and per-block `(E, E-1)` exponent search algorithm adapted in `scripts/quantize_bfp4_gptq.py`.
- **Cody ([Codys12/MuseGlimmer](https://github.com/Codys12/MuseGlimmer)):** Single-device `p150a` target model architecture, mixed `BFP8`/`BFP4` layout, packed verification attention, and server/ATEM protocol foundation.
- **Tenstorrent ([tenstorrent/tt-metal#68277](https://github.com/tenstorrent/tt-metal/pull/68277)):** DFlash2 PyTorch reference, dynamic causal convolution formulation, `HiFi2 + fp32` numerical guidance, and bigram candidate selector design.
- **DFlash ([z-lab/dflash](https://z-lab/dflash)):** Speculative diffusion drafting method.

## License

Apache 2.0 (see [LICENSE](LICENSE)).
