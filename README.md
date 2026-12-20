# Muse-Glimmer-1.5-30B-Uncensored + Native DFlash2 on a Single Tenstorrent Blackhole p150a

Standalone, single-device TTNN port of `Muse-Glimmer-1.5-30B` (v8 Uncensored built on `OBLITERATUS/Muse-Glimmer-1.5-30B-OBLITERATED`) and its matched 5-layer DFlash2 speculative drafter for one Tenstorrent Blackhole `p150a` (32 GB GDDR6).

- **Pre-built standalone uncensored bundle (weights + `.tensorbin` caches, ~22.0 GiB, ~7 s warm load):** [duycaoxyz/Muse-Glimmer-1.5-30B-Uncensored-p150a](https://huggingface.co/duycaoxyz/Muse-Glimmer-1.5-30B-Uncensored-p150a)
- **Deprecated censored bundle:** [duycaoxyz/Muse-Glimmer-1.5-30B-p150a](https://huggingface.co/duycaoxyz/Muse-Glimmer-1.5-30B-p150a) (superseded by the uncensored release above)

This package installs directly on top of the PyPI `ttnn==0.84.0` wheel with no `tt-metal` source checkout or C++ build tree required. It ships custom DRAM-streaming decode kernels, a 100-core L1-to-L1 fused attention prep + paged KV writer (`FastAttnPrepKvOp`) supporting both 16-row linear and 32-row speculative tree verification, 64-core `FastConcatGateOp`, 104-core `FastDynamicConvOp`, 8-core L1-resident fused Residual+RMSNorm, batched DFlash2 fixed-cache K/V updates, ring-buffered sliding-window KV caches with asymmetric `k8v4` global KV (`512K` native context with DFlash2 on one 32 GB card), page-aligned LCP prefix caching with host-RAM snapshots, sequential 52-layer All-`BFP4` GPTQ target + matched DFlash2 GPTQ quantization, pure-Python GGUF LoRA loading (`--lora-gguf`), an OpenAI-compatible HTTP server, an interactive CLI client, parity tests, and a reproducible benchmark suite.

## Highlights (v8 Uncensored)

- **Uncensored Primary Release (`OBLITERATUS` BF16 -> All-`BFP4` GPTQ + Matched `DFlash-BFP4-GPTQ`):** Built on `OBLITERATUS/Muse-Glimmer-1.5-30B-OBLITERATED` (`L8..L51` residual-stream abliterated; `L0..L7`, `embed_tokens`, and `lm_head` untouched stock). Extended `scripts/quantize_bfp4_gptq.py` with `--quantize-attn` (`8,192` calibration tokens, `--damp 0.05 --attn-damp 0.1`) to quantize all 52 target attention + MLP layers and all 5 DFlash2 drafter layers (calibrated on quantized target taps `[1, 13, 25, 37, 49]`). Verified **`99.0%`** abliteration delta preservation after quantization (`proj_ratio = 0.9893-0.9920` on `L08`, `L32`, `L51` `o_proj`/`down_proj`), **`16.5 GB`** total model weight footprint on device, **`24.36-24.60 tok/s`** Path A target-only decode (**`2.29x` vs v1**), and **`3,070.4 tok/s`** warm 16K prefill (`2,823.2 tok/s` at 64K).
- **32-Row Speculative Tree Verification (`--tree-verify`, default on):** Expands the 15-token DFlash2 draft into a 32-node tree (`1` anchor + `15` main path + `16` top-probability branch alternates at `--tree-temp 0.7`), verifies all 32 nodes in a single target pass (`+0.35 ms` on 32-row `FastHead` `BFP8` argmax), and gathers the winning path into DFlash2's 16-row `stream_fc` via a 1-tile `[32, 32]` one-hot `HiFi4 + FP32` matmul (`9 us`, `1.06 MB` L1, trace-safe). Lifts `OBLITERATUS` All-`BFP4` `short_code_256` from `34.30` to **`41.49 tok/s`** (`+21.0%`), `short_prose_256` from `28.86` to **`35.40-36.31 tok/s`** (`+22.7%` to `+25.8%`), and `INT4` + AtomicChat LoRA `short_code_256` to **`46.72 tok/s`** (`short_prose_256` to **`39.56 tok/s`**, `64K` to **`41.75 tok/s`**). Always-on `--tree-max-context 0` beat linear verify even at `64K` (`31.56` vs `26.51 tok/s`, `+19.0%`).
- **100-Core L1-to-L1 Fused `FastAttnPrepKvOp` (`muse_glimmer/tt/fast/attn_prep_kv.py` + `kernels/attn_prep_kv.cpp`):** Fuses QKV split, unweighted Q/K per-head RMSNorm, optional RoPE, Q permute, and paged KV cache scatter (both `BF16` SWA ring and asymmetric `k8v4` global KV, plus 16-slot tree branch scratch promotion) into one 100-core launch (`32 Q + 4 K/V parents + 64 parallel branch workers`, parent-to-child L1 NoC broadcast with semaphore barriers). Runs `tree32` in **`62.7-69.3 us`** (`3.26-3.60 ms` x52), **`9.68x` faster** than an initial 36-core implementation and **`3.58x` faster** than v7's 16-row linear KV update path.
- **`BFP4 LoFi` Attention Streaming & Prefill + Opt-In Fused `prefill_glu`:** Switching target `wqkv_gate` and `o_proj` to `BFP4 LoFi` (`--attention-dtype bfp4`) cuts decode `wqkv_gate` from `140.6 us` to **`84.8 us`** (`p=16`) / **`90.1 us`** (`p=32`) and prefill `wqkv_gate` from `1.055 ms` to **`0.626 ms`** (`1.69x`), pushing 16K prefill to **`3,070.4 tok/s`** (`+19.6%` vs v7). A fused `prefill_glu` kernel (`muse_glimmer/tt/fast/prefill_glu.py`) is included behind `MUSE_PREFILL_GLU=1` (`4.035 ms` `FP32` DEST vs `3.402 ms` stock 2D BF16-acc SwiGLU at `320 TFLOPS`; opt-in off by default).
- **Zero-Overhead GGUF LoRA Support Retained (`--lora-gguf`):** Pure-Python GGUF v2/v3 rank-r LoRA loader (`muse_glimmer/utils/lora_gguf.py`) still supports `AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf` (`8.3 MB`) on top of `meta-models/Muse-Glimmer-1.5-30B-INT4` + `INT4-assistant` with selective `.lora_<sha8>_s<scale>` cache reuse and zero runtime overhead.

## Measured Benchmarks (1x Blackhole p150a, 32 GB)

Measured on one `p150a` (TB5/USB4, firmware `19.17.1.0`, `tt-kmd 2.13.1`, PyPI `ttnn 0.84.0`, `transformers 5.27.1`, greedy decoding, `reasoning_effort="low"`, `--trace-mode all`, `stream_decode=True`, `--kv-cache-dtype k8v4`, `--tree-verify --tree-temp 0.7`, `PREFILL_CHUNK_SIZE=2048`).

### Decode & Prefill Throughput Across Releases (v1 -> v7 -> v8)

| Workload | Prompt / Out | Path A Target-Only (v1 / v7 / **v8**) | Path B v7 Best | Path B **v8** `OBLITERATUS` All-`BFP4` GPTQ + `Tree32` | Path B **v8** `INT4` + LoRA + `Tree32` | v8 Gain vs v1 |
|---|---:|---:|---:|---:|---:|---:|
| Path A Target-Only (`--no-dflash`) | 168 / 256 | 10.73 / 21.98 / **24.36-24.60 tok/s** | n/a | **24.36 tok/s** (4K) | n/a | **2.29x (+129.3%)** |
| Structured code (`short_code_256`) | 168 / 256 | **24.36 tok/s** | 44.41 tok/s | **41.49 tok/s** (`1.60/15`, vs `34.30` linear) | **46.72 tok/s** (`2.36/15`) | **2.25x** |
| Technical prose (`short_prose_256`) | 171 / 256 | **24.36 tok/s** | 32.71 tok/s | **35.40 / 36.31 tok/s** (`1.24/15`, vs `28.86` linear) | **39.56\* tok/s** (`1.74/15`) | **2.74x** |
| Repetitive text (`short_rep_192`) | 159 / 153-154 | **24.36 tok/s** | 156.47\* tok/s | **121.60\* tok/s** (`6.65/15`, `116.95` BFP8) | **122.87\* tok/s** (`7.44/15`) | **1.78x** (`EOS@153`) |
| Long context 16K decode (`k8v4`) | 15,461 / 59-107 | n/a | 57.97 tok/s | **49.40\* tok/s** (`3.14/15`, `46.36` BFP8) | **53.95\* tok/s** (`3.82/15`) | **2.52x** |
| Long context 64K decode (`k8v4`) | 64,759 / 64 | n/a | 39.69 tok/s (`GPTQ`) | **31.56 tok/s** (`3.20/15`, `29.82*` rescore) | **41.75\* tok/s** (`4.73/15`) | **1.85x** |
| Warm prefill 16K (`chunk=2048`) | 15,461 | n/a | 2,854.3 tok/s | **3,070.4 tok/s** (`5.04 s`) | **2,795.0 tok/s** (`5.53 s`) | **+73.5%** |
| Warm prefill 64K (`chunk=2048`) | 64,759 | n/a | 2,509.5 tok/s | **2,823.2 tok/s** (`22.94 s`) | **2,629.9 tok/s** (`24.62 s`) | **+59.5%** |
| Steady-state speculative cycle | short ctx | **41.0 ms/tok** (Path A) | 64.2 ms (16-row) | **58.5 ms** (linear) / **61.3 ms** (`Tree32`) | **~66 ms** (`Tree32`, BFP8 attn) | **-51.8%** (`Tree32`) |
| Max single-chip native context | 32 GB `p150a` | 512K target-only | 512K DFlash2 | **512K DFlash2 + `Tree32`** (`38.12 tok/s`, `30.9 s` load) | **512K DFlash2 + `Tree32`** | **2.0x vs v4** |

\* With `--lm-head-dtype bfp4 --lm-head-cpu-rescore` (RAM-cached BF16 `lm_head.weight`).
Note: `OBLITERATUS` All-`BFP4` hybrid `BFP8`-attention variant (`--attention-dtype bfp8 --lm-head-dtype bfp4 --lm-head-cpu-rescore`) also measured `43.08 tok/s` (`short_code_256`), `36.01 tok/s` (`short_prose_256`), and `130.56 tok/s` (`short_rep_192`, `7.56/15`) at 4K (`bench_v8_cand2_oblit_bfp8attn_bfp4head_tree32.json`).

### Silicon Probes & Architecture Findings

- **32-Row Tree Verify Breakdown (`OBLITERATUS` All-`BFP4` GPTQ, `61.3 ms` cycle):** `draft 11.8 ms` + `select 1.1 ms` + `verify 47.1 ms` + `readback 0.19 ms` + `commit 1.09 ms`. Skipping redundant `262 KB` page-table H2D copies when `pg == self._tree_last_pg` recovered `~2.5 ms/cycle` at 64K.
- **Abliteration Fidelity Under All-`BFP4` GPTQ:** Comparing `(OBLITERATED - stock)` vs `(OBLITERATED_ALL_BFP4_GPTQ - stock)` across `L08`, `L32`, and `L51` `o_proj` and `down_proj` confirmed `proj_ratio = 0.9893-0.9920` (**`99.0%`** abliteration direction preserved after quantization).
- **Matched Drafter Comparison on `OBLITERATUS` All-`BFP4`:** Calibrating the 5-layer DFlash2 drafter on quantized `OBLITERATUS` target taps (`OBLITERATED-assistant-BFP4-GPTQ`, `BFP4` attention/MLP/FC) outperformed both stock `BF16` assistant and Meta `INT4-assistant` (`41.49` vs `38.11 tok/s` on `short_code_256`, `116.95` vs `109.95 tok/s` on `short_rep_192`, while cutting drafter DRAM to `1.6 GB`).
- **Fused `prefill_glu` vs Stock 2D BF16-Acc `SharedMLP` (`M=2048`):** `prefill_glu` with `obh=8, pw=12` measured `4.035 ms` (`fp32_dest_acc_en=True`, `sh*sw=4`) vs stock 2D BF16-acc SwiGLU at `3.402 ms` (`320 TFLOPS`, `sh*sw=6`). Kept opt-in via `MUSE_PREFILL_GLU=1`; stock 2D prefill stays default.
- **16K Prefix LCP Rollback & Host-RAM Snapshot (`--prefix-cache-snapshots 2`, `17,255` tokens, `17,216` shared):** In-DRAM LCP rollback (`0.210 s`, **`28.8x` faster TTFT**) and host-RAM LRU snapshot restore (`0.219 s`, **`27.6x` faster TTFT**) both hold **48/48 exact greedy parity** vs cold prefill.

### Standalone Custom Kernel Microbenchmarks (1x p150a, 512 GB/s GDDR6)

| Op | Shape (`K -> N`, dtype) | Preset / Config | Baseline | Custom Kernel | Gain / Bandwidth |
|---|---|---|---:|---:|---:|
| Target `FastAttnPrepKvOp` (`linear p=16`) | `32Q/2KV x 128D`, `BF16` SWA / `k8v4` Global | 100-core L1-to-L1, `HiFi4 + FP32` | `159.7 us` SWA / `226.7 us` Global (v7) | **61.5 us** SWA / **53.5 us** Global | **`2.60x` / `4.24x` faster** (`3.20 / 2.78 ms` x52) |
| Target `FastAttnPrepKvOp` (`tree32`) | 32 rows (`1+15+16`), SWA / `k8v4` Global | `32 Q + 4 KV + 64 branch` cores | `606.7 us` (36-core v8 prototype) | **62.7-69.3 us** SWA / **63.4-68.0 us** Global | **`9.68x` vs 36-core; `3.58x` vs v7 linear** |
| Target `attn_qkv_gate` (`BFP4 LoFi`) | `6656 -> 8704`, `BFP4` | `c=2, w=2, kb=8`, `LoFi` | `140.6 us` (`BFP8 HiFi2`), `1.055 ms` prefill | **84.8 us** (`p=16`) / **90.1 us** (`p=32`), **0.626 ms** prefill | **`1.66x` decode / `1.69x` prefill** |
| Target `FastConcatGateOp` | `32Q x 128D`, `BF16` (`p=16/32`) | 64-core L1, `64B` GDDR6 aligned, `FP32` sigmoid | 208 stock ops across 52 layers | **20.6 us** (`1.07 ms` x52) | **25% lower FP32 error vs stock** |
| Target `FastHead` (`argmax_only`, 32-row) | `6656 -> 202240`, `BFP8` / `BFP4` | `c=4, w=4` / `c=5, w=4` | `5.883 / 4.777 ms` stock (`p=16`) | **3.346 / 2.725 ms** (`p=32`), **2.946 / 1.587 ms** (`p=16`) | **Up to `485.4 GB/s`** (94.8% peak) |
| DFlash2 `FastDynamicConvOp` | `H=6656`, `BF16` (`rows=32`) | 104-core L1, `HiFi4 + FP32` DEST | 200 ops + 221 MB reads (`1.42 ms` x20) | **22.3 us** (`0.45 ms` x20) | **`-68%` (`2.74x` vs 26-core)** |
| Target `FastRMSNormOp` (`fused=1`, 3-in-1) | `H=6656`, `BF16` (`rows=16`) | 8-core L1, `HiFi2 + FP32`, NoC DMA | `109.1 us` (`11.35 ms` x104) | **41.5 us** (`4.32 ms` x104) | **`-62.0%` (`-7.03 ms`/step)** |
| Target `mlp_gate_up` / `mlp_down` | `6656 -> 39936` / `19968 -> 6656`, `BFP4` | `c=4, w=4, glu=1` / `c=2, w=4` | `0.549 / 0.277 ms` | **0.363 / 0.212 ms** | **`412.0 / 351.9 GB/s`** |

### Parity & Accuracy Verification (35/35 Pytest Passed)

| Check | Precision | Measured Result |
|---|---|---|
| Fast kernels, `FastAttnPrepKvOp` (`linear` + `tree32`), `prefill_glu`, 32-row `FastHead`, GGUF LoRA (`tests/test_fast_kernels.py`, 26 tests) | `BFP8` / `BFP4` / `BF16` / `k8v4` | All kernel, cross-page `k8v4`, ring SWA, 100-core tree scratch promotion, `prefill_glu`, and GGUF LoRA unit tests passed |
| Target 4-layer vs HF PyTorch (`tests/test_target_parity.py`, 3 tests) | `BF16` / `BFP8` / `BFP4` | Prefill & packed decode parity passed across all 3 precisions |
| Synthetic & real 5-layer DFlash2 (`tests/test_dflash2_parity.py`, 4 tests) | `BF16` / `BFP8` / `BFP4` | 104-core `FastDynamicConvOp` + `FastRMSNormOp` `HiFi4` + Metal trace replay passed |
| Synthetic engine Path A vs Path B (`Tree32` + LCP rollback, `tests/test_engine_synthetic.py`, 1 test) | Mixed | Exact greedy parity for Path A vs Path B (`Tree32`), multi-turn tree follow-up, and branched LCP rollback |
| Full 52-layer `OBLITERATUS` All-`BFP4` GPTQ E2E (`tests/test_server_e2e.py`, 1 test) | All-`BFP4` target + `BFP4` DFlash2 + `Tree32` | **96/96 exact greedy token-for-token parity** (Path A vs Path B), `/health`, `/v1/models`, `/v1/chat/completions` (`391` at `66.67 tok/s`), SSE stream, and ATEM tool calling (`get_weather`) passed |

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

### 2. Download the Pre-Built Standalone v8 Uncensored Bundle (Recommended)

The standalone Hugging Face bundle (~22.0 GiB, 535 files) includes compact `embed_tokens` + `lm_head` weights, matched DFlash2 `BFP4-GPTQ` codebooks, and pre-built `.tensorbin` caches for immediate ~7 s startup with no 60 GB BF16 download or quantization run:

```bash
hf download duycaoxyz/Muse-Glimmer-1.5-30B-Uncensored-p150a --local-dir ./bundle_v8

export TT_CACHE_PATH=./bundle_v8/cache/target_cache
python -m muse_glimmer.server.server \
  --model-path ./bundle_v8/weights/Muse-Glimmer-1.5-30B-OBLITERATED-ALL-BFP4-GPTQ \
  --assistant-path ./bundle_v8/weights/Muse-Glimmer-1.5-30B-OBLITERATED-assistant-BFP4-GPTQ \
  --attention-dtype bfp4 \
  --dflash-mlp-dtype bfp4 --dflash-attn-dtype bfp4 --dflash-fc-dtype bfp4 \
  --kv-cache-dtype k8v4 \
  --max-seq-len 65536 \
  --tree-verify --tree-temp 0.7 \
  --prefix-cache-snapshots 2 \
  --host 0.0.0.0 --port 8000
```

Add `--lm-head-dtype bfp4 --lm-head-cpu-rescore` to free `~720 MB` device DRAM and lift 16K/repetitive speed (`49.40 tok/s` at 16K, `121.60 tok/s` repetitive), or pass `--max-seq-len 524288` for native 512K context on one 32 GB `p150a`.

### 3. Alternative: Build From Source Weights or Run Matched `INT4` + AtomicChat LoRA

Quantize `OBLITERATUS/Muse-Glimmer-1.5-30B-OBLITERATED` + `meta-models/Muse-Glimmer-1.5-30B-assistant` from scratch (~30 min on one `p150a`):

```bash
hf download OBLITERATUS/Muse-Glimmer-1.5-30B-OBLITERATED --local-dir ./weights/Muse-Glimmer-1.5-30B-OBLITERATED
hf download meta-models/Muse-Glimmer-1.5-30B-assistant --local-dir ./weights/Muse-Glimmer-1.5-30B-assistant

python scripts/quantize_bfp4_gptq.py \
  --model-path ./weights/Muse-Glimmer-1.5-30B-OBLITERATED \
  --output-dir ./weights/Muse-Glimmer-1.5-30B-OBLITERATED-ALL-BFP4-GPTQ \
  --assistant-path ./weights/Muse-Glimmer-1.5-30B-assistant \
  --assistant-output-dir ./weights/Muse-Glimmer-1.5-30B-OBLITERATED-assistant-BFP4-GPTQ \
  --quantize-attn --calib-tokens 8192 --damp 0.05 --attn-damp 0.1
```

Or run Meta's matched `INT4` checkpoints with AtomicChat's `8.3 MB` rank-1 abliteration LoRA (highest `short_code_256` `46.72 tok/s`, `short_prose_256` `39.56 tok/s`, and `64K` `41.75 tok/s`):

```bash
hf download meta-models/Muse-Glimmer-1.5-30B-INT4 --local-dir ./weights/Muse-Glimmer-1.5-30B-INT4
hf download meta-models/Muse-Glimmer-1.5-30B-INT4-assistant --local-dir ./weights/Muse-Glimmer-1.5-30B-INT4-assistant
hf download AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf --local-dir ./weights

python -m muse_glimmer.server.server \
  --model-path ./weights/Muse-Glimmer-1.5-30B-INT4 \
  --assistant-path ./weights/Muse-Glimmer-1.5-30B-INT4-assistant \
  --lora-gguf ./weights/Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf \
  --lora-scale 1.0 \
  --dflash-mlp-dtype bfp4 \
  --kv-cache-dtype k8v4 --max-seq-len 65536 \
  --tree-verify --tree-temp 0.7 \
  --lm-head-dtype bfp4 --lm-head-cpu-rescore \
  --host 0.0.0.0 --port 8000
```

Interactive terminal client (`chat.py`):

```bash
python chat.py --url http://127.0.0.1:8000 --reasoning-effort low
```

## Tests & Benchmarks

```bash
# Unit, kernel, parity, and synthetic engine tests:
pytest -v tests/test_fast_kernels.py tests/test_target_parity.py tests/test_dflash2_parity.py tests/test_engine_synthetic.py

# Full 52-layer Path A vs Path B greedy parity + HTTP API / SSE / tool-calling E2E test:
export MUSE_TARGET_DIR=./bundle_v8/weights/Muse-Glimmer-1.5-30B-OBLITERATED-ALL-BFP4-GPTQ
export MUSE_ASSISTANT_DIR=./bundle_v8/weights/Muse-Glimmer-1.5-30B-OBLITERATED-assistant-BFP4-GPTQ
export MUSE_ATTENTION_DTYPE=bfp4 MUSE_DFLASH_DTYPE=bfp4 MUSE_TREE_VERIFY=1 MUSE_TRACE_MODE=all
pytest -s -v tests/test_server_e2e.py

# Reproducible benchmark suite:
python tests/bench_p150a.py \
  --model-path "$MUSE_TARGET_DIR" \
  --assistant-path "$MUSE_ASSISTANT_DIR" \
  --attention-dtype bfp4 \
  --dflash-mlp-dtype bfp4 --dflash-attn-dtype bfp4 --dflash-fc-dtype bfp4 \
  --kv-cache-dtype k8v4 --max-seq-len 65536 \
  --tree-verify --tree-temp 0.7 \
  --out-json bench_v8_64k.json
```

## Known Limits

- **Batch size 1, greedy decoding:** Built for single-user interactive latency on one 32 GB `p150a`.
- **Single-completion draft window:** One DFlash2 completion generates up to `2032` tokens (`DFLASH_CACHE_CAPACITY=2048` minus `block_size=16`) per turn; multi-turn conversations and prompt lengths up to `524,288` tokens (`k8v4` KV) with DFlash2 + `Tree32` are supported.
- **Standalone bundle cache precision:** The pre-built HF bundle contains `BFP4` target attention/MLP caches, `BF16` norms, `BFP8` + `BFP4` `lm_head` caches, and `BFP4` DFlash2 caches. Running `--attention-dtype bfp8` or `--dflash-attn-dtype bfp8` requires full BF16/INT4 source shards.

## Credits

- **Meta:** [Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B), [Muse-Glimmer-1.5-30B-INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4), and assistant weights and model architecture.
- **OBLITERATUS ([OBLITERATUS/Muse-Glimmer-1.5-30B-OBLITERATED](https://huggingface.co/OBLITERATUS/Muse-Glimmer-1.5-30B-OBLITERATED)):** Clean `L8..L51` residual-stream abliterated BF16 base checkpoint used for v8 All-`BFP4` GPTQ.
- **AtomicChat ([Muse-Glimmer-1.5-30B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF), Apache-2.0):** Rank-1 residual-stream abliteration GGUF LoRA supported via `--lora-gguf`.
- **LottoLabs ([Inkling-2-Mini-TT-Mixed-BFP4-BFP8-P150-tt-model](https://huggingface.co/Lottolabs/Inkling-2-Mini-TT-Mixed-BFP4-BFP8-P150-tt-model), Apache-2.0):** DRAM-streaming decode matmul, fused SwiGLU, link-disjoint NoC0 placement, and fused streaming LM head design adapted in `muse_glimmer/tt/fast/`.
- **Xylolabs ([XylolabsInc/tensix-bfp-gptq](https://github.com/XylolabsInc/tensix-bfp-gptq)):** Exact `bfloat4_b` Hessian GPTQ and per-block `(E, E-1)` exponent search algorithm adapted in `scripts/quantize_bfp4_gptq.py`.
- **Cody ([Codys12/MuseGlimmer](https://github.com/Codys12/MuseGlimmer)):** Single-device `p150a` target model architecture, mixed `BFP8`/`BFP4` layout, packed verification attention, and server/ATEM protocol foundation.
- **Tenstorrent ([tenstorrent/tt-metal#68277](https://github.com/tenstorrent/tt-metal/pull/68277)):** DFlash2 PyTorch reference, dynamic causal convolution formulation, `HiFi2 + fp32` numerical guidance, and bigram candidate selector design.
- **DFlash ([z-lab/dflash](https://z-lab/dflash)):** Speculative diffusion drafting method.

## License

Apache 2.0 (see [LICENSE](LICENSE)).
