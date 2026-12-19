# Muse-Glimmer-1.5-30B + Native DFlash2 on a Single Tenstorrent Blackhole p150a

Standalone, single-device TTNN port of Meta's `Muse-Glimmer-1.5-30B` target model and 5-layer `Muse-Glimmer-1.5-30B-assistant` DFlash2 speculative drafter for one Tenstorrent Blackhole `p150a` (32 GB GDDR6).

This package installs directly on top of the PyPI `ttnn==0.84.0` wheel with no `tt-metal` source checkout or C++ build tree required. It ships custom DRAM-streaming decode kernels compiled via `ttnn.KernelDescriptor`, a sequential 52-layer `BFP4-GPTQ` quantizer, an OpenAI-compatible HTTP server (non-streaming, SSE streaming, `reasoning_effort`, and ATEM tool calling), an interactive CLI client, parity tests against CPU PyTorch references, and a reproducible benchmark suite.

## Highlights (v4)

- **Custom DRAM-streaming decode kernels (`muse_glimmer/tt/fast/`):** Bank-contiguous weights with link-disjoint NoC0 worker placement, half-tile (`th=16`) L1 activations/outputs, fused SwiGLU (`glu=True` in FP32 DEST), and fused streaming LM head (`FastHead`) with `output_multiplier`, `tanh` softcap (`20.0`), and on-device `argmax_only` (skipping the 13 MB logit DRAM write). `FastHead BFP8` reaches **`485.4 GB/s`** (94.8% of the `p150a`'s 512 GB/s DRAM bandwidth); target `mlp_gate_up` reaches `412.0 GB/s`.
- **Zero-duplication 2D prefill (`StreamUnstreamer` + 2D `11x10`):** Prefill un-streams bank-contiguous MLP weights on device into standard tile tensors with zero persistent DRAM duplication, then runs L1-checked 2D `(11, 10)` `transpose_mcast=True` matmuls for **`2,302 tok/s`** at 15.5K prompt tokens and **`2,288 tok/s`** at 64.8K prompt tokens.
- **Sequential 52-layer `BFP4-GPTQ` quantizer (`scripts/quantize_bfp4_gptq.py`):** Quantizes all 52 target MLP layers from the BF16 checkpoint onto Tenstorrent's exact `bfloat4_b` grid using single-layer BF16 `p150a` calibration activations and a C++ OpenMP + AVX-512 block solver (bit-exact with `XylolabsInc/tensix-bfp-gptq`), finishing all 52 layers in ~21 minutes under 3 GB peak host RAM.
- **RAM-cached BF16 CPU LM-head rescore (`--lm-head-dtype bfp4 --lm-head-cpu-rescore`):** Streams a `BFP4` LM head on device (`1.59-1.65 ms`, saving ~720 MB DRAM) and rescores the top-K candidates against a host-RAM-cached BF16 `lm_head.weight` in **`1.67 ms/cycle`**, pushing `short_code_256` to **`34.02 tok/s`** with exact BF16 LM-head quality.
- **Single-chip 32 GB fit up to 256K native context:** Target weights plus 5-layer DFlash2 weights fit on one `p150a` with 64K-128K paged `BF16` KV cache or up to **256K** paged `BFP8` KV cache (`--kv-cache-dtype bfp8`) via the standalone [packed_kv_update.cpp](muse_glimmer/tt/attention/kernels/packed_kv_update.cpp) kernel.
- **Lossless greedy speculative decoding:** Verified 100% token-for-token exact greedy match (96/96 tokens) between target-only (`--no-dflash`) and native 16-token block DFlash2 on the full 52-layer model.
- **Matched INT4 target + INT4 assistant & optional prose backoff:** Chunked `fractional_q4` loader (<3 GB peak RAM) supports Meta's `Muse-Glimmer-1.5-30B-INT4` + `INT4-assistant` pair. Rolling-acceptance backoff (`--spec-min-accept`, default `0.0` disabled) is available for workloads that drop below the `0.45` accepted-tokens/cycle break-even point.

## Measured Benchmarks (1x Blackhole p150a, 32 GB)

Measured on one `p150a` (TB5/USB4, firmware `19.17.1.0`, `tt-kmd 2.13.1`, PyPI `ttnn 0.84.0`, `transformers 5.27.1`, greedy decoding, `reasoning_effort="low"`, `--trace-mode all`, `stream_decode=True`, `LoFi` BFP4 target MLP, `HiFi2` target RMSNorm).

### Decode Throughput Across Releases (v1 to v4)

| Workload | Prompt / Out | Path A Target-Only (v1 / v3 / **v4**) | Path B v3 (INT4 + INT4-asst) | Path B **v4** (BFP4-GPTQ + BF16-asst) | Path B **v4** (INT4 + INT4-asst) | v4 Peak Speedup vs v4 Path A |
|---|---:|---:|---:|---:|---:|---:|
| Structured code (`short_code_256`) | 168 / 256 | 10.73 / 13.62 / **17.28 tok/s** | 28.70 tok/s (1.90/15) | **31.99 tok/s** (1.66/15) / **34.02 tok/s**\* (1.80/15) | 31.04 tok/s (1.60/15) | **1.97x** |
| Technical prose (`short_prose_256`) | 171 / 256 | 10.73 / 13.62 / **17.25 tok/s** | 21.18 tok/s (1.14/15) | 24.42 / 25.17\* tok/s (1.07/15) | **27.77 tok/s** (1.32/15) | **1.61x** |
| Repetitive text (`short_rep_192`) | 159 / 141-159 | 10.73 / 13.66 / **17.35 tok/s** | 76.83 tok/s (6.83/15) | 88.10 / 90.18\* tok/s (6.57/15) | **100.07 tok/s** (7.29/15) | **5.77x** |
| Long context 16K (`BF16` / `BFP8` KV) | 15,461 / 105 | n/a | 26.14 / 28.98 tok/s | 30.54 / **32.58 tok/s** (2.15 / 2.39/15) | 31.48 tok/s (`BF16` KV, 2.28/15) | **~1.9x** |
| Long context 64K (`BF16` KV) | 64,759 / 64 | n/a | 34.09 tok/s (5.18/15) | 32.35 tok/s (4.23/15) | **35.01 tok/s** (4.42/15) | **~2.0x** |
| Steady-state speculative cycle (16 tok) | short ctx | 57.6 ms/tok (Path A v4) | 99.3 ms/cycle | **82.0\*-82.9 ms/cycle** | **83.3-83.5 ms/cycle** | **-35.6% vs v1** |

\* With `--lm-head-dtype bfp4 --lm-head-cpu-rescore` (RAM-cached BF16 `lm_head.weight`: `1.67 ms/cycle` readback + rescore, `82.0 ms` total cycle).

- **Warm prefill throughput (chunk size 2048, 2D `11x10` + `StreamUnstreamer`):** **`2,302.0 tok/s`** at 15.5K prompt tokens (`6.72 s`, `+8.0%` vs v3 `2,131.7 tok/s`), **`2,185.4 tok/s`** at 64.8K tokens with `BF16` KV (`29.63 s`), and **`2,287.6 tok/s`** at 64.8K tokens with `BFP8` KV (`28.31 s`, `+13.2%` vs v3 `2,020.1 tok/s`, `+29.3%` vs v1 `1,769.3 tok/s`).
- **128K and 256K native context (`--kv-cache-dtype bfp8`):** Verified end-to-end on one 32 GB `p150a` at **`25.60 tok/s`** (`128K` cache, `long_ctx_64k_64`, `3.12/15` acc) and **`27.83 tok/s`** (`256K` cache, `short_code_256`, `1.38/15` acc, 100% JIT hit). Only 13 of 52 layers use full attention (`~6.5 KB/token` in `BFP8` KV = `~1.7 GB` at 256K); the other 39 layers use 1,024-token sliding windows.
- **Rolling backoff finding (`--spec-min-accept`):** At `83.3 ms/cycle` vs `57.6 ms/tok` Path A, speculative decoding breaks even at `0.45` accepted drafts per cycle. Testing `--spec-min-accept 1.2` on `short_prose_256` dropped throughput from `27.77` to `21.00 tok/s`, so backoff remains off (`0.0`) by default.

### Standalone Streaming Kernel Microbenchmarks (1x p150a, 512 GB/s GDDR6)

| Op | Shape (`K -> N`, dtype) | Preset | Stock TTNN | v4 Stream Kernel | Bandwidth / Gain |
|---|---|---|---:|---:|---:|
| Target `FastHead` (`argmax_only`) | `6656 -> 202240`, `BFP8` | `c=4, w=4, kb=4` | 5.883 ms | **2.946 ms** (`rows=1`) / **2.978 ms** (`rows=16`) | **485.4 GB/s** (94.8% peak, -49.4%) |
| Target `FastHead` (`BFP4`) | `6656 -> 202240`, `BFP4` | `c=5, w=4, kb=8` | 4.777 ms | **1.587 ms** (`rows=1`) / **1.649 ms** (`rows=16`) | **477.1 GB/s** (-65.5%) |
| Target `mlp_gate_up` (fused SwiGLU) | `6656 -> 39936`, `BFP4` | `c=4, w=4, kb=8, glu=1` | 0.549 ms | **0.363 ms** (`rows=16`) | **412.0 GB/s** (-33.9%) |
| Target `mlp_down` | `19968 -> 6656`, `BFP4` | `c=2, w=4, kb=8` | 0.277 ms | **0.212 ms** (`rows=1`) / **0.221 ms** (`rows=16`) | **351.9 GB/s** (-20.2%) |
| DFlash2 `mlp_gate_up` (fused SwiGLU) | `6656 -> 39936`, `BFP8` | `c=3, w=4, kb=8, glu=1` | 0.892 ms | **0.629 ms** (`rows=16`) | **448.8 GB/s** (-29.5%) |
| DFlash2 `mlp_down` | `19968 -> 6656`, `BFP8` | `c=2, w=4, kb=8` | 0.489 ms | **0.362-0.369 ms** (`rows=16`) | **389.7 GB/s** (-24.5%) |

### Parity & Accuracy Verification (18/18 Pytest Passed)

| Check | Precision | Measured Result |
|---|---|---|
| Fast stream kernels (`tests/test_fast_kernels.py`, 9 tests) | `BFP8` / `BFP4` | `StreamDecodeMatmul` PCC `0.999990-0.999994`, bit-exact `StreamUnstreamer`, 100% exact `FastHead` argmax + trace replay, cross-page `BFP8` packed KV |
| Target 2-layer vs HF PyTorch | `BF16` | Prefill PCC `0.9933`, packed decode PCC `0.9851` |
| Target 2-layer vs HF PyTorch | `BFP8` | Prefill PCC `0.9867`, packed decode PCC `0.9729` |
| Target 2-layer vs HF PyTorch | `BFP8` attn + `BFP4` stream MLP | Prefill PCC `0.8885`, packed decode PCC `0.8326` |
| Real 5-layer DFlash2 vs PyTorch | `BFP8` stream MLP (default) | 5-layer hidden PCC **`0.9962`**, `hidden_proj` PCC **`0.9967`**, exact trace replay |
| Real 5-layer DFlash2 vs PyTorch | `BFP4` stream MLP | 5-layer hidden PCC `0.9526`, `hidden_proj` PCC `0.9688` |
| Full 52-layer greedy Path A vs Path B (`test_server_e2e.py`) | `BFP4-GPTQ` target + `BFP8` DFlash2 | **100% exact token-for-token match** (96/96 tokens), tool calls & SSE green |

## Precision and Cache Layout

- **Target model (`Muse-Glimmer-1.5-30B`, 52 layers, `H=6656`, `V=202048` padded to `202240`):**
  - Attention QKV/O/gate projections: `BFP8` (standard tile layout; 2D `11x10` prefill, 1D `11x10` decode)
  - SwiGLU MLPs: `BFP4` bank-contiguous stream layout (`gate_up_proj.stream-c4w4-glu`, `down_proj.stream-c2w4`; un-streamed on device during prefill via `StreamUnstreamer`)
  - `lm_head`: `BFP8` (`stream-c4w4`, default) or `BFP4` (`stream-c5w4` + RAM-cached CPU BF16 rescore)
  - Layer norms: `BF16` TILE `[1, 1, 1, H]` (`HiFi2` on target)
  - Paged KV cache: `BF16` (default) or `BFP8` (`--kv-cache-dtype bfp8`, `page_size = 64`)
- **DFlash2 drafter (`Muse-Glimmer-1.5-30B-assistant`, 5 layers, `block_size = 16`, `top_k = 16`):**
  - `fc`, attention QKV/O, dynamic conv projections: `BFP8` (`HiFi2 + fp32_dest_acc_en=True`)
  - MLPs: `BFP8` stream layout (`stream-c3w4-glu`, `stream-c2w4`, `2.7 GB`, default) or `BFP4` (`1.8 GB`, `--dflash-mlp-dtype bfp4`)
  - RMSNorm: `BF16` TILE `[1, 1, 1, H]` with `HiFi4 + fp32_dest_acc_en=True` (required for outlier channels up to `~5e3` without L1 overflow)
  - Candidate selector codebooks (`202048 x 256` x2): kept on host CPU (`HostCandidateSelector`)
- **v1/v2/v3 `.tensorbin` cache compatibility:** Existing v1/v2/v3 caches work unchanged with `--no-stream-decode`. Under v4's default `stream_decode=True`, existing attention and layer-norm `.tensorbin` files are reused verbatim; v4 builds only the new `.stream-*` MLP and `lm_head` `.tensorbin` files on first launch (building `lm_head` bank-by-bank in <15s under ~3 GB peak host RAM).
- **Traced decode by default (`--trace-mode all`, `--no-trace` for eager):** Captures `draft`, `verify`, and `append` Metal traces over pre-allocated fixed DRAM I/O buffers. Use `--no-trace` to reclaim the 256 MB trace region.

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

# Option B: Matched INT4 target + INT4 assistant (higher prose/64K/repetitive acceptance, smaller download)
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

The first engine run builds quantized `.tensorbin` caches under `TT_CACHE_PATH` (target) and `<assistant-path>/tensor_cache_*` (DFlash2). Subsequent runs load directly from cache in ~47-55 seconds.

### 3. Run One-Shot Generation or the OpenAI-Compatible Server

One-shot CLI prompt:

```bash
python -m muse_glimmer.server.server \
  --model-path /path/to/weights/Muse-Glimmer-1.5-30B-INT4 \
  --assistant-path /path/to/weights/Muse-Glimmer-1.5-30B-INT4-assistant \
  --max-seq-len 65536 \
  --dflash-mlp-dtype bfp8 \
  --max-new-tokens 128 \
  --prompt "What is 17 * 23? Reply briefly."
```

Start the HTTP server (OpenAI `/v1/chat/completions`, `/v1/models`, `/health`):

```bash
python -m muse_glimmer.server.server \
  --model-path /path/to/weights/Muse-Glimmer-1.5-30B-INT4 \
  --assistant-path /path/to/weights/Muse-Glimmer-1.5-30B-INT4-assistant \
  --max-seq-len 65536 \
  --host 0.0.0.0 --port 8000
```

BFP4 LM head with RAM-cached BF16 CPU rescore (frees ~720 MB DRAM and reaches 34.0 tok/s on code with `BFP4-GPTQ`):

```bash
python -m muse_glimmer.server.server \
  --model-path /path/to/weights/Muse-Glimmer-1.5-30B-BFP4-GPTQ \
  --assistant-path /path/to/weights/Muse-Glimmer-1.5-30B-assistant \
  --max-seq-len 65536 \
  --lm-head-dtype bfp4 --lm-head-cpu-rescore \
  --host 0.0.0.0 --port 8000
```

Target-only mode (Path A, no assistant weights needed, `17.3 tok/s`):

```bash
python -m muse_glimmer.server.server \
  --model-path /path/to/weights/Muse-Glimmer-1.5-30B-INT4 \
  --no-dflash \
  --max-seq-len 65536
```

Interactive terminal client (`chat.py`):

```bash
python chat.py --url http://127.0.0.1:8000 --reasoning-effort low
```

## Tests & Benchmarks

Fast streaming kernel, target parity, and DFlash2 parity tests (runs on `p150a` in ~45 seconds; real DFlash2 tests skip automatically if weights are absent):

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
  --dflash-mlp-dtype bfp8 \
  --out-json bench_v4_64k.json
```

## Known Limits

- **Batch size 1, greedy decoding:** Built for single-user interactive latency on one 32 GB `p150a`.
- **Single-completion draft window:** One DFlash2 completion generates up to `2032` tokens (`DFLASH_CACHE_CAPACITY=2048` minus `block_size=16`) per turn; multi-turn conversations and prompt lengths up to `262,144` tokens (`BFP8` KV) are supported.
- **Target MLP quantization:** Fitting 30B weights + 5-layer DFlash2 + 64K-256K KV on one 32 GB card uses `BFP4` target MLPs, which lowers acceptance on open-ended prose (`1.07-1.32` accepted drafts per 15) compared to 4-chip `BFP8` deployments, while still delivering `1.6x-5.8x` speedups over v4 target-only decode (`17.3 tok/s`) on prose, code, long-context retrieval, and structured output.

## Credits

- **Meta:** [Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B), [Muse-Glimmer-1.5-30B-INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4), and assistant weights and model architecture.
- **LottoLabs ([Inkling-2-Mini-TT-Mixed-BFP4-BFP8-P150-tt-model](https://huggingface.co/Lottolabs/Inkling-2-Mini-TT-Mixed-BFP4-BFP8-P150-tt-model), Apache-2.0):** DRAM-streaming decode matmul, fused SwiGLU, link-disjoint NoC0 placement, and fused streaming LM head design adapted in `muse_glimmer/tt/fast/`.
- **Xylolabs ([XylolabsInc/tensix-bfp-gptq](https://github.com/XylolabsInc/tensix-bfp-gptq)):** Exact `bfloat4_b` Hessian GPTQ and per-block `(E, E-1)` exponent search algorithm adapted in `scripts/quantize_bfp4_gptq.py`.
- **Cody ([Codys12/MuseGlimmer](https://github.com/Codys12/MuseGlimmer)):** Single-device `p150a` target model architecture, mixed `BFP8`/`BFP4` layout, packed verification attention, and server/ATEM protocol foundation.
- **Tenstorrent ([tenstorrent/tt-metal#68277](https://github.com/tenstorrent/tt-metal/pull/68277)):** DFlash2 PyTorch reference, dynamic causal convolution formulation, `HiFi2 + fp32` numerical guidance, and bigram candidate selector design.
- **DFlash ([z-lab/dflash](https://github.com/z-lab/dflash)):** Speculative diffusion drafting method.

## License

Apache 2.0 (see [LICENSE](LICENSE)).
