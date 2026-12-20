# Muse-Glimmer-1.5-30B + Native DFlash2 on a Single Tenstorrent Blackhole p150a

Standalone, single-device TTNN port of Meta's `Muse-Glimmer-1.5-30B` target model and 5-layer `Muse-Glimmer-1.5-30B-assistant` DFlash2 speculative drafter for one Tenstorrent Blackhole `p150a` (32 GB GDDR6).

This package installs directly on top of the PyPI `ttnn==0.84.0` wheel with no `tt-metal` source checkout or C++ build tree required. It ships custom DRAM-streaming decode kernels, an 8-core L1-resident fused Residual+RMSNorm kernel (target `HiFi2` and DFlash2 `HiFi4`), a batched DFlash2 fixed-cache K/V scatter-writer, ring-buffered sliding-window KV caches with asymmetric `k8v4` global KV (`512K` context with DFlash2 on one 32 GB card), page-aligned LCP prefix caching with host-RAM snapshots, a sequential 52-layer `BFP4-GPTQ` quantizer, an OpenAI-compatible HTTP server (non-streaming, SSE streaming, `reasoning_effort`, and ATEM tool calling), an interactive CLI client, parity tests against CPU PyTorch references, and a reproducible benchmark suite.

## Highlights (v6)

- **Batched DFlash2 K/V scatter-writer (`muse_glimmer/tt/dflash2/fixed_kv_update.py` + `fixed_kv_update.cpp`):** Replaces the 16-iteration per-layer `slice + to_memory_config + paged_update_cache` loop (`320` ops/cycle + `32` host-to-device index transfers across `draft` and `commit`) with `10` batched custom kernel calls (`5` in `draft`, `5` in `commit`) and `2` single-tensor `[1, 16]` position transfers (handling `-1` masked slots inside static Metal traces). Cuts `commit` latency from `3.4 ms` to **`1.35 ms`** (`2.5x` faster).
- **8-core fused `Add + RMSNorm` (`HiFi4 + FP32`) in DFlash2 (`muse_glimmer/tt/fast/rms_norm.py` + `rms_norm_fused.cpp`):** Extends `FastRMSNormOp` with mode `fused=2` (`out_x = x + sub; out_norm = RMSNorm(out_x, w2, eps2)`) and `HiFi4 + FP32` math fidelity for DFlash2's outlier channels (verified `PCC >= 0.9999` with `5e3` outliers and trace replay). Together with batched `fixed_kv_update`, cuts `draft` from `18.5 ms` (`16.8 ms` `BFP4` head) down to **`15.3 ms`** (**`13.8 ms`** `BFP4` head), bringing the steady-state speculative cycle down to **`66.0 ms`** (**`64.3 ms`** with `BFP4` LM head + CPU rescore, **`-49.5%` vs v1**).
- **`k8v4` asymmetric global KV cache -> `512K` native context with DFlash2 (`--kv-cache-dtype auto|k8v4`):** Extends [packed_kv_update.cpp](muse_glimmer/tt/attention/kernels/packed_kv_update.cpp) with L1 tile-RMW `BFP4` support and separate K/V cache dtypes so the 13 global layers store `K` in `BFP8` and `V` in `BFP4` (`11.34 GB` at 512K) alongside the `327 MB` 39-layer `BF16` SWA ring buffer. Under `--kv-cache-dtype auto` (default), `<= 128K` uses full `BF16` ring (`3.82 GB` at 64K), `<= 384K` uses `hybrid` (`BFP8` global), and `> 384K` selects `k8v4`, fitting **`512K` (`524,288` tokens) with native 5-layer DFlash2 (`41.37 tok/s`)** on one 32 GB `p150a`.
- **Target 8-core fused Residual+RMSNorm (`41.5 us`) + full DRAM-streaming decode:** Preserves all v5 target kernels (`47.1 ms/tok` Path A = **`21.08-21.22 tok/s`**), `StreamUnstreamer` 2D prefill (**`2,480-2,510 tok/s`** warm 64K, **`2,595-2,854 tok/s`** warm 16K), zero-copy LCP prefix caching + host-RAM snapshots (**`28.8x` faster 16K TTFT**), sequential `BFP4-GPTQ` quantization, and RAM-cached `BFP4` LM-head CPU rescore.

## Measured Benchmarks (1x Blackhole p150a, 32 GB)

Measured on one `p150a` (TB5/USB4, firmware `19.17.1.0`, `tt-kmd 2.13.1`, PyPI `ttnn 0.84.0`, `transformers 5.27.1`, greedy decoding, `reasoning_effort="low"`, `--trace-mode all`, `stream_decode=True`, `--kv-cache-dtype auto`, `PREFILL_CHUNK_SIZE=2048`, `LoFi` BFP4 target MLP, `HiFi2 + FP32` target `FastRMSNormOp`, `HiFi4 + FP32` DFlash2 `FastRMSNormOp`).

### Decode & Prefill Throughput Across Releases (v1 to v6)

| Workload | Prompt / Out | Path A Target-Only (v1 / v4 / **v6**) | Path B v5 Best | Path B **v6** (BFP4-GPTQ + BF16-asst) | Path B **v6** (INT4 + INT4-asst) | v6 Gain vs v1 / v5 |
|---|---:|---:|---:|---:|---:|---:|
| Path A Target-Only (`--no-dflash`) | 168 / 256 | 10.73 / 17.28 / **21.08-21.22 tok/s** | n/a | n/a | n/a | **+97.8%** / flat |
| Structured code (`short_code_256`) | 168 / 256 | **21.08 tok/s** | 36.95\* tok/s (`INT4`) | 36.63 (`BF16`) / 37.20 (`k8v4`) tok/s | **42.75 tok/s** (`2.02/15`) / 40.92\* | **2.06x** / **+15.7%** |
| Technical prose (`short_prose_256`) | 171 / 256 | **21.08 tok/s** | 29.92 tok/s (`GPTQ`) | 31.92 (`BF16`) / 31.21 (`k8v4`) tok/s | **32.35 tok/s** (`1.16/15`) | **2.24x** / **+8.1%** |
| Repetitive text (`short_rep_192`) | 159 / 152-159 | **21.22 tok/s** | 133.64\* tok/s (`INT4`) | 96.68 tok/s (`5.36/15`) | 141.83 / **146.52\*** tok/s (`8.50/15`) | **2.12x** / **+9.6%** |
| Long context 16K decode (`auto` ring) | 15,461 / 85-107 | n/a | 45.25 tok/s (`INT4`) | 44.14 (`BF16`) / 43.38 (`k8v4`) tok/s | **53.77 tok/s** (`3.72/15`) | **2.51x** / **+18.8%** |
| Long context 64K decode (`auto` ring) | 64,759 / 64 | n/a | 45.29 tok/s (`INT4`) | 36.34 (`BF16`) / 36.25 (`k8v4`) tok/s | **46.96 tok/s** (`5.80/15`) | **2.08x** / **+3.7%** |
| Warm prefill 16K (`chunk=2048`) | 15.5K-17.3K | n/a | 2,854.3 tok/s | **2,854.3 tok/s** (`6.05 s`) | **2,594.9-2,708.5 tok/s** | **+61.3%** vs v1 |
| Warm prefill 64K (`chunk=2048`) | 64,759 | n/a | 2,495.3 tok/s | 2,397.4 (`BF16`) / **2,509.5** (`k8v4`) tok/s | **2,480.3-2,495.3 tok/s** | **+41.8%** vs v1 |
| Steady-state speculative cycle (`16 tok`) | short ctx | 47.1 ms/tok (Path A) | 70.8\*-71.5 ms | **66.0 ms** (`draft 15.3`, `verify 48.5`, `commit 1.38`) | **64.3\*-66.0 ms** (`draft 13.8*`, `commit 1.25*`) | **-49.5%** / **-9.2%** |
| Max single-chip native context (32 GB) | 32 GB `p150a` | 512K target-only | 384K DFlash2 / 512K target | **512K DFlash2** (`41.37 tok/s`, `k8v4` + `BFP4` head\*) | **512K DFlash2** (`k8v4`) | **2.0x vs v4** |

\* With `--lm-head-dtype bfp4 --lm-head-cpu-rescore` (RAM-cached BF16 `lm_head.weight`, `13.8 ms` draft, `64.3 ms` cycle).

### Silicon Probes & Architecture Findings

- **16K Prefix LCP Rollback & Host-RAM Snapshot (`--prefix-cache-snapshots 2`, `17,255` tokens, `17,216` shared):**
  - Cold prefill: **`6.045 s`** (`2,854.3 tok/s`); snapshot capture: `0.258 s` (`372.5 MB` host RAM).
  - In-DRAM zero-copy LCP rollback: **`0.210 s`** (**`28.8x` faster TTFT**), **48/48 exact greedy token parity** vs cold prefill.
  - Host-RAM LRU snapshot restore after DRAM eviction: **`0.219 s`** (**`27.6x` faster TTFT**), **48/48 exact greedy token parity** vs cold prefill.
- **Prefill chunk size sweep on warm 64K (`auto` BF16 ring):** `chunk=2048` (`2,459.6-2,509.5 tok/s`), `chunk=2560` (`2,472.0 tok/s`, `+0.5%`), `chunk=3072` (`2,223.6 tok/s`, `-9.6%`), `chunk=4096` (`1,474.9 tok/s`, `-40%` L1/DRAM spill). `PREFILL_CHUNK_SIZE=2048` remains the optimal power-of-2 default.
- **Mixed-precision boundary MLP probe (`--mlp-bfp8-layers 0,1,50,51` on `BFP4-GPTQ`):** Produced identical acceptance on `short_code_256` (`1.43/15`, `150/105`) and `short_prose_256` (`1.12/15`, `135/120`) while adding `+1.3 ms/cycle` (`36.63 -> 36.05 tok/s`) and `~400 MB` DRAM. Keeping all 52 target MLPs in `BFP4` is strictly faster.
- **Adaptive draft length probe (`real_p = 1` vs `8` vs `16`):** Eager target verify latency measured `47.00 ms` (`real_p=1`), `47.51 ms` (`real_p=8`), and `47.34 ms` (`real_p=16`). Single-tile streaming kernels sit at the DRAM bandwidth ceiling from 1 to 32 rows, so fixed `k=15` is optimal.

### Standalone Custom Kernel Microbenchmarks (1x p150a, 512 GB/s GDDR6)

| Op | Shape (`K -> N`, dtype) | Preset / Config | Stock TTNN | Custom Kernel | Bandwidth / Gain |
|---|---|---|---:|---:|---:|
| Target `FastRMSNormOp` (`fused=1`, 3-in-1) | `H=6656`, `BF16` (`rows=16`) | 8-core L1, `HiFi2 + FP32`, NoC DMA | 109.1 us (`11.35 ms` x104) | **41.5 us** (`4.32 ms` x104) | **-62.0% (`-7.03 ms`/step)** |
| DFlash2 `fixed_kv_update` + `FastRMSNormOp` (`fused=2`) | 5 layers (`H=6656`, `8x2048x128`) | Batched K/V (10 vs 320 ops) + `HiFi4 + FP32` | `draft 18.5 ms`, `commit 3.4 ms` | **`draft 15.3 ms`**, **`commit 1.35 ms`** | **`-5.25 ms`/cycle (`-2.5x` commit)** |
| Target `attn_qkv_gate` (fused QKV+Gate) | `6656 -> 8704`, `BFP8` | `c=2, w=2, kb=8` | 0.194 ms (fused) | **0.161 ms** (`rows=16`) | **382.5 GB/s** (`-4.37 ms`/step vs 2 ops) |
| Target `attn_out` | `4096 -> 6656`, `BFP8` | `c=2, w=4, kb=8` | 0.106 ms | **0.092 ms** (`rows=16`) | **314.0 GB/s** (-13.2%) |
| Target `FastHead` (`argmax_only`) | `6656 -> 202240`, `BFP8` / `BFP4` | `c=4, w=4` / `c=5, w=4` | 5.883 / 4.777 ms | **2.946 / 1.587 ms** | **485.4 / 477.1 GB/s** (94.8% peak) |
| Target `mlp_gate_up` (fused SwiGLU) | `6656 -> 39936`, `BFP4` | `c=4, w=4, kb=8, glu=1` | 0.549 ms | **0.363 ms** (`rows=16`) | **412.0 GB/s** (-33.9%) |
| Target `mlp_down` | `19968 -> 6656`, `BFP4` | `c=2, w=4, kb=8` | 0.277 ms | **0.212-0.221 ms** | **351.9 GB/s** (-20.2%) |
| DFlash2 `fc` | `33280 -> 6656`, `BFP8` | `c=2, w=2, kb=8` | 0.626 ms | **0.550 ms** (`rows=16`) | **428.0 GB/s** (-12.1%) |
| DFlash2 `qkv_proj` / `kv_proj` | `6656 -> 6144` / `2048`, `BFP8` | `c=2, w=2` / `c=1, w=4` | 0.143 / 0.092 ms | **0.125 / 0.060 ms** | **347.6 / 240.4 GB/s** (-12.8% / -34.2%) |
| DFlash2 `mlp_gate_up` / `mlp_down` | `6656 -> 39936` / `19968 -> 6656`, `BFP8` | `c=3, w=4` / `c=2, w=4` | 0.892 / 0.489 ms | **0.629 / 0.362 ms** | **448.8 / 389.7 GB/s** (-29.5% / -24.5%) |

### Parity & Accuracy Verification (24/24 Pytest Passed)

| Check | Precision | Measured Result |
|---|---|---|
| Fast custom kernels (`tests/test_fast_kernels.py`, 15 tests) | `BFP8` / `BFP4` / `BF16` / `k8v4` | `StreamDecodeMatmul` PCC `0.999989-0.999994`, `FastRMSNormOp` modes 0/1/2 (`HiFi2` & `HiFi4` 5e3 outliers + trace) PCC `>= 0.9999`, bit-exact batched/masked `fixed_kv_update` + trace, cross-page `k8v4` (`BFP8` K / `BFP4` V) + chunked & decode SDPA, ring-buffered SWA wrap PCC `>= 0.999` |
| Target 4-layer vs HF PyTorch (`tests/test_target_parity.py`, 3 tests) | `BF16` / `BFP8` / `BFP4` MLP | Prefill PCC `0.9932` / `0.9871` / `0.8905`; packed decode PCC `0.9836` / `0.9708` / `0.8354` |
| Synthetic & real 5-layer DFlash2 (`tests/test_dflash2_parity.py`, 4 tests) | `BF16` / `BFP8` / `BFP4` MLP | Synthetic PCC `0.999987` / `0.999921`; real 5-layer streamed `fc`+attn+MLP + pre-roped cache + `FastRMSNormOp` `HiFi4` all passed |
| Synthetic engine Path A vs Path B + LCP rollback (`tests/test_engine_synthetic.py`) | Mixed | 100% exact greedy parity for Path A vs Path B and branched LCP prefix rollback vs cold prefill |
| Full 52-layer greedy Path A vs Path B + API (`tests/test_server_e2e.py`) | `BFP4-GPTQ` target + `BFP8` DFlash2 | **100% exact token-for-token match** (96/96 tokens), chat (`391`, `68.25 tok/s` eager), SSE stream, and tool calling (`get_weather`) green |

## Precision and Cache Layout

- **Target model (`Muse-Glimmer-1.5-30B`, 52 layers, `H=6656`, `V=202048` padded to `202240`):**
  - Attention projections: `BFP8` bank-contiguous stream layout (`wqkv_gate.stream-c2w2`, `o_proj.stream-c2w4`; un-streamed on device during prefill via `StreamUnstreamer`)
  - SwiGLU MLPs: `BFP4` bank-contiguous stream layout (`gate_up_proj.stream-c4w4-glu`, `down_proj.stream-c2w4`; un-streamed on device during prefill)
  - `lm_head`: `BFP8` (`stream-c4w4`, default) or `BFP4` (`stream-c5w4` + RAM-cached CPU BF16 rescore)
  - Layer norms: `BF16` TILE `[1, 1, 1, H]` executed via 8-core L1-resident `FastRMSNormOp` (`HiFi2 + fp32_dest_acc_en=True`)
  - Paged KV cache (`page_size = 64`): 39 SWA layers in a fixed 128-page (`8,192`-slot, `327 MB`) `BF16` ring buffer + 13 global layers selected by `--kv-cache-dtype auto`: `BF16` (`<= 128K`), `BFP8` (`<= 384K`, `hybrid`), or `BFP8` K / `BFP4` V (`> 384K`, `k8v4`)
- **DFlash2 drafter (`Muse-Glimmer-1.5-30B-assistant`, 5 layers, `block_size = 16`, `top_k = 16`):**
  - `fc`, attention `qkv_proj`/`kv_proj`/`o_proj`, and MLPs: `BFP8` bank-contiguous stream layout (`HiFi2 + fp32_dest_acc_en=True`); optional `--dflash-mlp-dtype bfp4` saves ~1 GB DRAM
  - Pre-roped fixed anchor caches (`2048` capacity) updated by batched `fixed_kv_update`, 8-core `FastRMSNormOp` (`fused=2`, `HiFi4 + FP32`), dynamic conv projections (`BFP8`), and CPU `HostCandidateSelector`
- **Cache reuse across v5 -> v6:** 100% compatible with existing v5 `.tensorbin` caches (zero cache rebuild required; loads in ~39-45 seconds).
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

# Option B: Matched INT4 target + INT4 assistant (highest code/prose/16K/64K/repetitive speed, smaller download)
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

### 3. Run the OpenAI-Compatible Server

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

BFP4 LM head with RAM-cached BF16 CPU rescore (frees ~720 MB DRAM; reaches `146.52 tok/s` on repetitive text and fits `512K` context with DFlash2):

```bash
python -m muse_glimmer.server.server \
  --model-path /path/to/weights/Muse-Glimmer-1.5-30B-INT4 \
  --assistant-path /path/to/weights/Muse-Glimmer-1.5-30B-INT4-assistant \
  --max-seq-len 65536 \
  --lm-head-dtype bfp4 --lm-head-cpu-rescore \
  --host 0.0.0.0 --port 8000
```

512K native context with DFlash2 on one 32 GB `p150a` (`--kv-cache-dtype auto` automatically selects `k8v4` above 384K):

```bash
python -m muse_glimmer.server.server \
  --model-path /path/to/weights/Muse-Glimmer-1.5-30B-BFP4-GPTQ \
  --assistant-path /path/to/weights/Muse-Glimmer-1.5-30B-assistant \
  --max-seq-len 524288 --kv-cache-dtype auto \
  --lm-head-dtype bfp4 --lm-head-cpu-rescore
```

Interactive terminal client (`chat.py`):

```bash
python chat.py --url http://127.0.0.1:8000 --reasoning-effort low
```

## Tests & Benchmarks

Custom kernel, target parity, DFlash2 parity, and synthetic engine + LCP rollback tests (runs on `p150a` in ~30 seconds):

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
  --out-json bench_v6_64k.json
```

## Known Limits

- **Batch size 1, greedy decoding:** Built for single-user interactive latency on one 32 GB `p150a`.
- **Single-completion draft window:** One DFlash2 completion generates up to `2032` tokens (`DFLASH_CACHE_CAPACITY=2048` minus `block_size=16`) per turn; multi-turn conversations and prompt lengths up to `524,288` tokens (`k8v4` KV) with DFlash2 are supported.
- **Target MLP quantization:** Fitting 30B weights + 5-layer DFlash2 + 64K-512K KV on one 32 GB card uses `BFP4` target MLPs, which lowers acceptance on open-ended prose (`1.16` accepted drafts per 15) compared to 4-chip `BFP8` deployments, while delivering `1.5x-6.9x` speedups over v6 target-only decode (`21.1 tok/s`) across prose, code, long-context retrieval, and structured output.

## Credits

- **Meta:** [Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B), [Muse-Glimmer-1.5-30B-INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4), and assistant weights and model architecture.
- **LottoLabs ([Inkling-2-Mini-TT-Mixed-BFP4-BFP8-P150-tt-model](https://huggingface.co/Lottolabs/Inkling-2-Mini-TT-Mixed-BFP4-BFP8-P150-tt-model), Apache-2.0):** DRAM-streaming decode matmul, fused SwiGLU, link-disjoint NoC0 placement, and fused streaming LM head design adapted in `muse_glimmer/tt/fast/`.
- **Xylolabs ([XylolabsInc/tensix-bfp-gptq](https://github.com/XylolabsInc/tensix-bfp-gptq)):** Exact `bfloat4_b` Hessian GPTQ and per-block `(E, E-1)` exponent search algorithm adapted in `scripts/quantize_bfp4_gptq.py`.
- **Cody ([Codys12/MuseGlimmer](https://github.com/Codys12/MuseGlimmer)):** Single-device `p150a` target model architecture, mixed `BFP8`/`BFP4` layout, packed verification attention, and server/ATEM protocol foundation.
- **Tenstorrent ([tenstorrent/tt-metal#68277](https://github.com/tenstorrent/tt-metal/pull/68277)):** DFlash2 PyTorch reference, dynamic causal convolution formulation, `HiFi2 + fp32` numerical guidance, and bigram candidate selector design.
- **DFlash ([z-lab/dflash](https://z-lab/dflash)):** Speculative diffusion drafting method.

## License

Apache 2.0 (see [LICENSE](LICENSE)).
