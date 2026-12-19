# Muse-Glimmer-1.5-30B + Native DFlash2 on a Single Tenstorrent Blackhole p150a

Standalone, single-device TTNN port of Meta's `Muse-Glimmer-1.5-30B` target model and 5-layer `Muse-Glimmer-1.5-30B-assistant` DFlash2 speculative drafter for one Tenstorrent Blackhole `p150a` (32 GB GDDR6).

This package installs directly on top of the PyPI `ttnn==0.84.0` wheel with no `tt-metal` source checkout or C++ build tree required. It ships custom DRAM-streaming decode kernels and an 8-core L1-resident fused Residual+RMSNorm kernel compiled via `ttnn.KernelDescriptor`, ring-buffered sliding-window KV caches (up to 384K context with DFlash2 and 512K target-only), page-aligned LCP prefix caching with host-RAM snapshots, a sequential 52-layer `BFP4-GPTQ` quantizer, an OpenAI-compatible HTTP server (non-streaming, SSE streaming, `reasoning_effort`, and ATEM tool calling), an interactive CLI client, parity tests against CPU PyTorch references, and a reproducible benchmark suite.

## Highlights (v5)

- **8-core bank-striped L1-resident fused Residual+RMSNorm (`muse_glimmer/tt/fast/rms_norm.py` + `rms_norm_fused.cpp`):** Replaces 209 stock `ttnn.rms_norm` calls and 104 `ttnn.add` calls across the 52 target decoder layers with 105 bank-local L1 kernels (`HiFi2 + fp32_dest_acc_en=True`, direct FP32 DEST sum-of-squares, 1-tile BRISC NoC DMA gather/unicast). Runs in **`41.5 us`** per fused `PostNorm + ResidualAdd + PreNorm` step (`4.32 ms` across 104 calls vs `11.35 ms` stock, saving **`-7.03 ms`** per Path A / verify pass).
- **End-to-end DRAM-streaming decode across Target Attention + DFlash2 (`muse_glimmer/tt/fast/`):** Extends bank-contiguous NoC0 link-disjoint streaming beyond MLPs and `FastHead` (`485.4 GB/s`) to fused target `wqkv_gate` (`6656 -> 8704`, `0.161 ms`, `382.5 GB/s`), target `o_proj` (`0.092 ms`, `314.0 GB/s`), and DFlash2 `fc` (`33280 -> 6656`, `0.550 ms`, `428.0 GB/s`), `qkv_proj` (`0.125 ms`, `347.6 GB/s`), `kv_proj` (`0.060 ms`), and `o_proj`, plus pre-roped fixed DFlash2 anchor caches. Drops Path A target-only latency from `57.6 ms/tok` (v4) to **`47.1 ms/tok` (`21.08-21.22 tok/s`, `+22.0%`)**, and steady-state speculative cycles from `82.9 ms` (v4) to **`71.5 ms`** (`70.8 ms` with `BFP4` LM head).
- **Ring-buffered SWA KV + smart `--kv-cache-dtype auto` (384K DFlash2 / 512K target-only):** All 39 sliding-window layers (`window=1024`) share a fixed 128-page (`8,192`-slot) `BF16` ring buffer (**`327 MB` total for all 39 layers at any context length**, down `-96.9%` from `10.5 GB` at 64K), wired into `packed_kv_update.cpp` and modular `swa_page_table`. Under `--kv-cache-dtype auto` (default), `<= 128K` keeps the 13 global layers in full `BF16` (`3.82 GB` total KV at 64K, `7.31 GB` at 128K) for peak speculative acceptance, while `> 128K` switches the 13 global layers to `BFP8` (`hybrid`) to fit **`384K` with DFlash2 (`40.40 tok/s`)** and **`512K` target-only (`20.52 tok/s`)** on one 32 GB `p150a`. Also skips unused `full_attention` NoPE RoPE tables and 26 wasted decode RoPE calls per step.
- **Native chunked SWA prefill + 512-aligned chunking (`chunk=2048`):** Replaces the v4 `0..1024` SWA double-compute with native `chunked_scaled_dot_product_attention(..., sliding_window_size=1024, chunk_start_idx_tensor=...)`, pushing warm prefill to **`2,708.5-2,854.3 tok/s`** at 16K and **`2,459.6-2,495.3 tok/s`** at 64K (`+43%` over v4 `BF16` KV warm 64K prefill).
- **Page-aligned LCP prefix rollback + host-RAM KV snapshots (`--prefix-cache-snapshots`):** Multi-turn and branching agent prompts reuse matching KV prefixes zero-copy in DRAM (down to 64-token page boundaries, or 512-token alignment when `>= 1` full chunk remains) and fall back to an LRU host-RAM KV snapshot cache (capped at 512 MB). On a `17,255`-token prompt with `17,216` shared prefix tokens, TTFT drops from **`6.045 s` to `0.210 s` (`28.8x` faster)** in DRAM and **`0.219 s` (`27.6x` faster)** from host-RAM snapshot with **100% exact greedy token parity** against cold prefill.
- **Zero-duplication 2D prefill + sequential 52-layer `BFP4-GPTQ` + RAM-cached CPU LM-head rescore:** Preserves all v4 capabilities (`StreamUnstreamer` on prefill, `scripts/quantize_bfp4_gptq.py`, `--lm-head-dtype bfp4 --lm-head-cpu-rescore`, chunked `fractional_q4` INT4 loader, and `--spec-min-accept`).

## Measured Benchmarks (1x Blackhole p150a, 32 GB)

Measured on one `p150a` (TB5/USB4, firmware `19.17.1.0`, `tt-kmd 2.13.1`, PyPI `ttnn 0.84.0`, `transformers 5.27.1`, greedy decoding, `reasoning_effort="low"`, `--trace-mode all`, `stream_decode=True`, `--kv-cache-dtype auto`, `PREFILL_CHUNK_SIZE=2048`, `LoFi` BFP4 target MLP, `HiFi2 + FP32` 8-core fused target RMSNorm).

### Decode & Prefill Throughput Across Releases (v1 to v5)

| Workload | Prompt / Out | Path A Target-Only (v1 / v4 / **v5**) | Path B v4 (GPTQ / INT4) | Path B **v5** (BFP4-GPTQ + BF16-asst) | Path B **v5** (INT4 + INT4-asst) | v5 Gain vs v4 |
|---|---:|---:|---:|---:|---:|---:|
| Path A Target-Only (`--no-dflash`) | 168 / 256 | 10.73 / 17.28 / **21.08-21.22 tok/s** | n/a | n/a | n/a | **+22.0%** |
| Structured code (`short_code_256`) | 168 / 256 | **21.08 tok/s** | 31.99 (34.02\*) / 31.04 tok/s | 34.58 tok/s (1.48/15) | 34.48 / **36.95\*** tok/s (1.82 / 1.68/15) | **+8.6% to +19.0%** |
| Technical prose (`short_prose_256`) | 171 / 256 | **21.08 tok/s** | 24.42 (25.17\*) / 27.77 tok/s | **29.92 tok/s** (1.14/15) | 29.37 tok/s (1.14/15) | **+7.7% to +22.5%** |
| Repetitive text (`short_rep_192`) | 159 / 152-159 | **21.22 tok/s** | 88.10 (90.18\*) / 100.07 tok/s | 89.23 / 90.00\* tok/s (5.36/15) | 132.17 / **133.64\*** tok/s (8.50/15) | **+33.5%** |
| Long context 16K (`auto` BF16 ring) | 15,461 / 87-104 | n/a | 30.40 / 31.48 tok/s | 38.81 tok/s (2.59/15) | **45.25 tok/s** (3.35/15) | **+27.7% to +43.7%** |
| Long context 64K (`auto` BF16 ring) | 64,759 / 64 | n/a | 32.05 / 35.01 tok/s | 41.25 tok/s (5.00/15) | **45.29 tok/s** (5.80/15) | **+28.7% to +29.4%** |
| Warm prefill 16K (`chunk=2048`) | 15.5K-17.3K | n/a | 2,302.0 tok/s | **2,854.3 tok/s** (`6.05 s`) | **2,708.5 tok/s** | **+24.0%** |
| Warm prefill 64K (`chunk=2048`) | 64,759 | n/a | 2,185.4 tok/s (`BF16`) | **2,459.6 tok/s** (`26.33 s`) | **2,495.3 tok/s** | **+14.2%** |
| Steady-state speculative cycle (16 tok) | short ctx | 47.1 ms/tok (Path A v5) | 82.0\*-82.9 ms/cycle | **71.5 ms** (`70.8 ms`\*) | **71.5 ms** (`70.8 ms`\*) | **-13.1% (-43.8% vs v1)** |
| Max single-chip native context | 32 GB `p150a` | 256K (`BFP8` KV, v4) | 256K (`BFP8` KV) | **384K** DFlash2 (`40.40 tok/s`) / **512K** target-only (`20.52 tok/s`) | **384K** DFlash2 / **512K** target-only | **1.5x-2.0x context** |

\* With `--lm-head-dtype bfp4 --lm-head-cpu-rescore` (RAM-cached BF16 `lm_head.weight`, `16.8 ms` draft, `70.8 ms` cycle).

### Prefix Caching, Chunk Size A/B, and Adaptive Draft Length Findings

- **16K Prefix LCP Rollback & Host-RAM Snapshot (`--prefix-cache-snapshots 2`, `17,255` tokens, `17,216` shared):**
  - Cold prefill: **`6.045 s`** (`2,854.3 tok/s`); snapshot capture: `0.258 s` (`372.5 MB` host RAM).
  - In-DRAM zero-copy LCP rollback: **`0.210 s`** (**`28.8x` faster TTFT**), **48/48 exact greedy token parity** vs cold prefill.
  - Host-RAM LRU snapshot restore after DRAM eviction: **`0.219 s`** (**`27.6x` faster TTFT**), **48/48 exact greedy token parity** vs cold prefill.
- **Prefill chunk size A/B on 64K (`hybrid` KV):** `chunk=2048` runs at **`2,048.0 tok/s`** (`31.56 s`) vs `chunk=4096` at `1,474.9 tok/s` (`43.82 s`), because `4096 x 26624` MLP activations spill L1/DRAM tiles; `PREFILL_CHUNK_SIZE=2048` is the default, and 512-token LCP alignment keeps `q_chunk=256, k_chunk=512` across long prefills (`2,459.6-2,495.3 tok/s`).
- **Adaptive draft length probe (`real_p = 1` vs `8` vs `16`):** Eager target verify latency measured `47.00 ms` (`real_p=1`), `47.51 ms` (`real_p=8`), and `47.34 ms` (`real_p=16`). Because all streaming kernels run on one 32-row tile at DRAM bandwidth ceiling, shrinking `k=15` to `k=7` saves `0 ms` on single-user `p150a`; fixed `k=15` (with optional `--spec-min-accept` backoff to 1-token Path A when acceptance drops below `0.5/15`) is optimal.

### Standalone Custom Kernel Microbenchmarks (1x p150a, 512 GB/s GDDR6)

| Op | Shape (`K -> N`, dtype) | Preset / Config | Stock TTNN | v5 Custom Kernel | Bandwidth / Gain |
|---|---|---|---:|---:|---:|
| Target `FastRMSNormOp` (fused 3-in-1) | `H=6656`, `BF16` (`rows=16`) | 8-core L1, `HiFi2 + FP32`, NoC DMA | 109.1 us (`11.35 ms` x104) | **41.5 us** (`4.32 ms` x104) | **-62.0% (`-7.03 ms`/step)** |
| Target `attn_qkv_gate` (fused QKV+Gate) | `6656 -> 8704`, `BFP8` | `c=2, w=2, kb=8` | 0.194 ms (fused) | **0.161 ms** (`rows=16`) | **382.5 GB/s** (`-4.37 ms`/step vs 2 ops) |
| Target `attn_out` | `4096 -> 6656`, `BFP8` | `c=2, w=4, kb=8` | 0.106 ms | **0.092 ms** (`rows=16`) | **314.0 GB/s** (-13.2%) |
| Target `FastHead` (`argmax_only`) | `6656 -> 202240`, `BFP8` / `BFP4` | `c=4, w=4` / `c=5, w=4` | 5.883 / 4.777 ms | **2.946 / 1.587 ms** | **485.4 / 477.1 GB/s** (94.8% peak) |
| Target `mlp_gate_up` (fused SwiGLU) | `6656 -> 39936`, `BFP4` | `c=4, w=4, kb=8, glu=1` | 0.549 ms | **0.363 ms** (`rows=16`) | **412.0 GB/s** (-33.9%) |
| Target `mlp_down` | `19968 -> 6656`, `BFP4` | `c=2, w=4, kb=8` | 0.277 ms | **0.212-0.221 ms** | **351.9 GB/s** (-20.2%) |
| DFlash2 `fc` | `33280 -> 6656`, `BFP8` | `c=2, w=2, kb=8` | 0.626 ms | **0.550 ms** (`rows=16`) | **428.0 GB/s** (-12.1%) |
| DFlash2 `qkv_proj` / `kv_proj` | `6656 -> 6144` / `2048`, `BFP8` | `c=2, w=2` / `c=1, w=4` | 0.143 / 0.092 ms | **0.125 / 0.060 ms** | **347.6 / 240.4 GB/s** (-12.8% / -34.2%) |
| DFlash2 `mlp_gate_up` / `mlp_down` | `6656 -> 39936` / `19968 -> 6656`, `BFP8` | `c=3, w=4` / `c=2, w=4` | 0.892 / 0.489 ms | **0.629 / 0.362 ms** | **448.8 / 389.7 GB/s** (-29.5% / -24.5%) |

### Parity & Accuracy Verification (21/21 Pytest Passed)

| Check | Precision | Measured Result |
|---|---|---|
| Fast custom kernels (`tests/test_fast_kernels.py`, 12 tests) | `BFP8` / `BFP4` / `BF16` | `StreamDecodeMatmul` PCC `0.999989-0.999994`, `FastRMSNormOp` standalone+fused+trace PCC `>= 0.9999`, ring-buffered SWA wrap PCC `>= 0.999`, streamed `wqkv_gate`/`o_proj` PCC `>= 0.9999`, exact `FastHead` argmax, cross-page `BFP8` packed KV |
| Target 4-layer vs HF PyTorch (`tests/test_target_parity.py`, 3 tests) | `BF16` / `BFP8` / `BFP4` MLP | Prefill PCC `0.9932` / `0.9871` / `0.8905`; packed decode PCC `0.9836` / `0.9708` / `0.8354` |
| Synthetic & real 5-layer DFlash2 (`tests/test_dflash2_parity.py`, 4 tests) | `BF16` / `BFP8` / `BFP4` MLP | Synthetic PCC `0.999987` / `0.999921`; real 5-layer streamed `fc`+attn+MLP + pre-roped cache all passed |
| Synthetic engine Path A vs Path B + LCP rollback (`tests/test_engine_synthetic.py`) | Mixed | 100% exact greedy parity for Path A vs Path B and branched LCP prefix rollback vs cold prefill |
| Full 52-layer greedy Path A vs Path B + API (`tests/test_server_e2e.py`) | `BFP4-GPTQ` target + `BFP8` DFlash2 | **100% exact token-for-token match** (96/96 tokens), chat (`391`), SSE stream, and tool calling (`get_weather`) green |

## Precision and Cache Layout

- **Target model (`Muse-Glimmer-1.5-30B`, 52 layers, `H=6656`, `V=202048` padded to `202240`):**
  - Attention projections: `BFP8` bank-contiguous stream layout (`wqkv_gate.stream-c2w2`, `o_proj.stream-c2w4`; un-streamed on device during prefill via `StreamUnstreamer`)
  - SwiGLU MLPs: `BFP4` bank-contiguous stream layout (`gate_up_proj.stream-c4w4-glu`, `down_proj.stream-c2w4`; un-streamed on device during prefill)
  - `lm_head`: `BFP8` (`stream-c4w4`, default) or `BFP4` (`stream-c5w4` + RAM-cached CPU BF16 rescore)
  - Layer norms: `BF16` TILE `[1, 1, 1, H]` executed via 8-core L1-resident `FastRMSNormOp` (`HiFi2 + fp32_dest_acc_en=True`)
  - Paged KV cache (`page_size = 64`): 39 SWA layers in a fixed 128-page (`8,192`-slot, `327 MB`) `BF16` ring buffer + 13 global layers in `BF16` (`<= 128K`) or `BFP8` (`> 128K`) under `--kv-cache-dtype auto` (or explicit `hybrid`, `bf16`, `bfp8`)
- **DFlash2 drafter (`Muse-Glimmer-1.5-30B-assistant`, 5 layers, `block_size = 16`, `top_k = 16`):**
  - `fc`, attention `qkv_proj`/`kv_proj`/`o_proj`, and MLPs: `BFP8` bank-contiguous stream layout (`HiFi2 + fp32_dest_acc_en=True`); optional `--dflash-mlp-dtype bfp4` saves ~1 GB DRAM
  - Pre-roped fixed anchor caches (`2048` capacity), dynamic conv projections (`BFP8`), `HiFi4 + fp32` RMSNorm (required for outlier channels up to `~5e3`), and CPU `HostCandidateSelector`
- **Cache reuse across v4 -> v5:** Existing v4 `.tensorbin` MLP, `lm_head`, and norm caches are reused verbatim. On first v5 launch, the loader builds only the new streamed attention (`wqkv_gate`, `o_proj`) and DFlash2 (`fc`, `qkv`, `kv`, `o_proj`) `.stream-*` files (~1-2 min once). Subsequent runs load in ~32-45 seconds.
- **Traced decode by default (`--trace-mode all`, `--no-trace` for eager):** Captures `draft`, `verify`, and `append` Metal traces over fixed DRAM I/O buffers. Use `--no-trace` to reclaim the 256 MB trace region.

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
export TT_CACHE_PATH=/path/to/cache/target_cache
```

### 2. Download Weights (BF16 or Matched INT4)

Public Hugging Face checkpoints:

```bash
# Option A: BF16 base + BF16 assistant (can be quantized to BFP4-GPTQ with scripts/quantize_bfp4_gptq.py)
hf download meta-models/Muse-Glimmer-1.5-30B --local-dir /path/to/weights/Muse-Glimmer-1.5-30B
hf download meta-models/Muse-Glimmer-1.5-30B-assistant --local-dir /path/to/weights/Muse-Glimmer-1.5-30B-assistant

# Option B: Matched INT4 target + INT4 assistant (highest code/64K/repetitive speed, smaller download)
hf download meta-models/Muse-Glimmer-1.5-30B-INT4 --local-dir /path/to/weights/Muse-Glimmer-1.5-30B-INT4
hf download meta-models/Muse-Glimmer-1.5-30B-INT4-assistant --local-dir /path/to/weights/Muse-Glimmer-1.5-30B-INT4-assistant
```

Optional sequential 52-layer `BFP4-GPTQ` quantization from the BF16 checkpoint (~21 min on one `p150a`, outputs a standard HF overlay directory):

```bash
python scripts/quantize_bfp4_gptq.py \
  --model-path /path/to/weights/Muse-Glimmer-1.5-30B \
  --output-dir /path/to/weights/Muse-Glimmer-1.5-30B-BFP4-GPTQ \
  --num-seqs 32 --seq-len 256
```

### 3. Run One-Shot Generation or the OpenAI-Compatible Server

Start the HTTP server (OpenAI `/v1/chat/completions`, `/v1/models`, `/health`, automatic LCP prefix caching + host-RAM snapshots):

```bash
python -m muse_glimmer.server.server \
  --model-path /path/to/weights/Muse-Glimmer-1.5-30B-INT4 \
  --assistant-path /path/to/weights/Muse-Glimmer-1.5-30B-INT4-assistant \
  --max-seq-len 65536 \
  --kv-cache-dtype auto \
  --prefix-cache-snapshots 2 \
  --host 0.0.0.0 --port 8000
```

BFP4 LM head with RAM-cached BF16 CPU rescore (frees ~720 MB DRAM; reaches `36.95 tok/s` on code and `133.64 tok/s` on repetitive text with matched INT4):

```bash
python -m muse_glimmer.server.server \
  --model-path /path/to/weights/Muse-Glimmer-1.5-30B-INT4 \
  --assistant-path /path/to/weights/Muse-Glimmer-1.5-30B-INT4-assistant \
  --max-seq-len 65536 \
  --lm-head-dtype bfp4 --lm-head-cpu-rescore \
  --host 0.0.0.0 --port 8000
```

Ultra-long native context on one 32 GB `p150a` (`384K` with DFlash2, or `512K` with `--no-dflash`; `--kv-cache-dtype auto` selects `hybrid` automatically above 128K):

```bash
# 384K with DFlash2
python -m muse_glimmer.server.server \
  --model-path /path/to/weights/Muse-Glimmer-1.5-30B-BFP4-GPTQ \
  --assistant-path /path/to/weights/Muse-Glimmer-1.5-30B-assistant \
  --max-seq-len 393216 --kv-cache-dtype auto

# 512K target-only (20.5-21.2 tok/s)
python -m muse_glimmer.server.server \
  --model-path /path/to/weights/Muse-Glimmer-1.5-30B-BFP4-GPTQ \
  --no-dflash --max-seq-len 524288 --kv-cache-dtype auto
```

Interactive terminal client (`chat.py`):

```bash
python chat.py --url http://127.0.0.1:8000 --reasoning-effort low
```

## Tests & Benchmarks

Custom kernel, target parity, DFlash2 parity, and synthetic engine + LCP rollback tests (runs on `p150a` in ~40 seconds):

```bash
pytest -v tests/test_fast_kernels.py tests/test_target_parity.py tests/test_dflash2_parity.py
pytest -v tests/test_engine_synthetic.py
```

Full 52-layer Path A vs Path B exact greedy parity + HTTP API / streaming / tool-calling E2E test:

```bash
export MUSE_TARGET_DIR=/path/to/weights/Muse-Glimmer-1.5-30B-BFP4-GPTQ
export MUSE_ASSISTANT_DIR=/path/to/weights/Muse-Glimmer-1.5-30B-assistant
pytest -s -v tests/test_server_e2e.py
```

Reproducible benchmark suite:

```bash
python tests/bench_p150a.py \
  --model-path "$MUSE_TARGET_DIR" \
  --assistant-path "$MUSE_ASSISTANT_DIR" \
  --max-seq-len 65536 \
  --kv-cache-dtype auto \
  --out-json bench_v5_64k.json
```

## Known Limits

- **Batch size 1, greedy decoding:** Built for single-user interactive latency on one 32 GB `p150a`.
- **Single-completion draft window:** One DFlash2 completion generates up to `2032` tokens (`DFLASH_CACHE_CAPACITY=2048` minus `block_size=16`) per turn; multi-turn conversations and prompt lengths up to `393,216` tokens with DFlash2 (`524,288` target-only) are supported.
- **Target MLP quantization:** Fitting 30B weights + 5-layer DFlash2 + 64K-384K KV on one 32 GB card uses `BFP4` target MLPs, which lowers acceptance on open-ended prose (`1.14` accepted drafts per 15) compared to 4-chip `BFP8` deployments, while still delivering `1.4x-6.3x` speedups over v5 target-only decode (`21.1 tok/s`) on prose, code, long-context retrieval, and structured output.

## Credits

- **Meta:** [Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B), [Muse-Glimmer-1.5-30B-INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4), and assistant weights and model architecture.
- **LottoLabs ([Inkling-2-Mini-TT-Mixed-BFP4-BFP8-P150-tt-model](https://huggingface.co/Lottolabs/Inkling-2-Mini-TT-Mixed-BFP4-BFP8-P150-tt-model), Apache-2.0):** DRAM-streaming decode matmul, fused SwiGLU, link-disjoint NoC0 placement, and fused streaming LM head design adapted in `muse_glimmer/tt/fast/`.
- **Xylolabs ([XylolabsInc/tensix-bfp-gptq](https://github.com/XylolabsInc/tensix-bfp-gptq)):** Exact `bfloat4_b` Hessian GPTQ and per-block `(E, E-1)` exponent search algorithm adapted in `scripts/quantize_bfp4_gptq.py`.
- **Cody ([Codys12/MuseGlimmer](https://github.com/Codys12/MuseGlimmer)):** Single-device `p150a` target model architecture, mixed `BFP8`/`BFP4` layout, packed verification attention, and server/ATEM protocol foundation.
- **Tenstorrent ([tenstorrent/tt-metal#68277](https://github.com/tenstorrent/tt-metal/pull/68277)):** DFlash2 PyTorch reference, dynamic causal convolution formulation, `HiFi2 + fp32` numerical guidance, and bigram candidate selector design.
- **DFlash ([z-lab/dflash](https://z-lab/dflash)):** Speculative diffusion drafting method.

## License

Apache 2.0 (see [LICENSE](LICENSE)).
