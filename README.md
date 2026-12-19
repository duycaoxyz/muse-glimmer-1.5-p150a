# Muse-Glimmer-1.5-30B + Native DFlash2 on a Single Tenstorrent Blackhole p150a

Standalone, single-device TTNN port of Meta's `Muse-Glimmer-1.5-30B` target model and 5-layer `Muse-Glimmer-1.5-30B-assistant` DFlash2 speculative drafter for one Tenstorrent Blackhole `p150a` (32 GB DRAM).

This package installs directly on top of the PyPI `ttnn==0.84.0` wheel with no `tt-metal` source checkout or C++ build tree required. It ships a standalone OpenAI-compatible HTTP server (non-streaming, SSE streaming, `reasoning_effort`, and ATEM tool calling), an interactive CLI client, parity tests against CPU PyTorch references, and a reproducible benchmark script.

## Highlights

- **Single-chip 32 GB fit up to 256K context:** Target weights (`~17.0 GB`) plus 5-layer DFlash2 weights (`2.7 GB` BFP8 MLP or `1.8 GB` BFP4 MLP) fit on one `p150a` with 64K-128K paged `BF16` KV cache or up to **256K** paged `BFP8` KV cache (`--kv-cache-dtype bfp8`).
- **Lossless greedy speculative decoding:** Verified 100% token-for-token exact greedy match between target-only (`--no-dflash`) and native 16-token block DFlash2 on the full 52-layer model.
- **Single-device DFlash2 de-sharding:** De-sharded from 4-chip tensor parallelism (`tenstorrent/tt-metal#68277`) with single-chip dynamic causal convolutions, 4-chunk tile-aligned device Top-K over the 202,048 vocabulary (avoiding `uint16` index overflow above 65,535), logit scaling + softcapping (`20.0`), and CPU `HostCandidateSelector` (keeping the 200 MB bigram codebooks off device DRAM).
- **Standalone BF16 & BFP8 packed KV kernel:** Compiles [packed_kv_update.cpp](muse_glimmer/tt/attention/kernels/packed_kv_update.cpp) via `ttnn.KernelDescriptor` with zero external repository dependencies (64-byte aligned exponent RMW for `BFP8`).
- **Matched INT4 target + INT4 assistant & VRAM-saving LM head:** Chunked `fractional_q4` loader (<3 GB peak RAM) supports Meta's `Muse-Glimmer-1.5-30B-INT4` + `INT4-assistant` pair, and `--lm-head-dtype bfp4 --lm-head-cpu-rescore` frees ~720 MB DRAM while keeping exact BF16 greedy argmax.
- **Muse Glimmer 1.5 chat template & tools:** Supports `reasoning_effort` (`low`, `medium`, `high`, `xhigh`), `cutoff_date`, streaming reasoning + content deltas, and ATEM function calling.

## Measured Benchmarks (1x Blackhole p150a, 32 GB)

Measured on one `p150a` (TB5/USB4, firmware `19.17.1.0`, `tt-kmd 2.13.1`, PyPI `ttnn 0.84.0`, `transformers 5.27.1`, greedy decoding, `reasoning_effort="low"`, `--trace-mode all`, `1D 11x10` matmul configs, `LoFi` BFP4 target MLP, `HiFi2` target RMSNorm).

### Decode Throughput & Speedup (v3)

| Workload | Prompt / Out | Path A: Target-Only (`--no-dflash`) | Path B (v2 BF16 target + DFlash2) | Path B (v3 INT4 target + INT4-assistant) | Speedup vs Target-Only |
|---|---:|---:|---:|---:|---:|
| Structured code (Python LRU) | 168 / 256 | 13.62 tok/s | 24.65 tok/s (1.45/15 acc) | **28.60-28.70 tok/s** (1.90/15 acc) | **2.11x** |
| Technical prose (Blackhole) | 171 / 256 | 13.62 tok/s | 19.94 tok/s (0.98/15 acc) | **21.13-21.18 tok/s** (1.14/15 acc) | **1.55x** |
| Repetitive text (10x sentence) | 159 / 168 | 13.66 tok/s | **84.16 tok/s** (7.35/15 acc) | 71.16-76.83 tok/s (6.22-6.83/15 acc) | **5.2-6.16x** |
| Long context 16K needle (`BF16` / `BFP8` KV) | 15,461 / 105 | n/a | 25.40 tok/s (2.07/15 acc) | **26.14 / 28.98 tok/s** (2.18 / 2.57/15 acc) | **~2.1x** |
| Long context 64K needle | 64,759 / 64 | n/a | 26.86 tok/s (3.86/15 acc) | **34.09 tok/s** (5.18/15 acc) | **~2.5x** |

- **Warm prefill throughput (chunk size 2048, `LoFi` BFP4 MLP):** **`2,131.7 tok/s`** at 15.5K prompt tokens (`+6.8%` vs v2) and **`2,020.1 tok/s`** at 64.8K prompt tokens (`+11.0%` vs v2; `-3.53 s`).
- **256K native context (`--max-seq-len 262144 --kv-cache-dtype bfp8`):** Verified end-to-end on one 32 GB `p150a` (`24.89 tok/s` on `short_code_256`, zero hangs) because only 13 of 52 layers use full attention (`~6.5 KB/token` in `BFP8` KV = `~1.7 GB` at 256K; the other 39 layers use 1,024-token sliding windows).
- **128K context (`--max-seq-len 131072`):** Fits with either `BF16` or `BFP8` paged KV cache.
- **BFP4 LM head + CPU BF16 top-K re-score (`--lm-head-dtype bfp4 --lm-head-cpu-rescore`):** Cuts device LM head latency by `~2.3 ms/cycle` and frees `~720 MB` DRAM while matching `BFP8` greedy output character-for-character (opt-in for VRAM-constrained runs; `BFP8` stays the fast default).

### Parity & Accuracy Verification

| Check | Precision | Measured Result |
|---|---|---|
| Target 2-layer vs HF PyTorch | `BF16` | Prefill PCC `0.9944`, packed decode PCC `0.9859` |
| Target 2-layer vs HF PyTorch | `BFP8` | Prefill PCC `0.9856`, packed decode PCC `0.9720` |
| Target 2-layer vs HF PyTorch | `BFP8` attn + `BFP4` MLP (prod) | Prefill PCC `0.8905`, packed decode PCC `0.8376` |
| Real 5-layer DFlash2 vs PyTorch | `BFP8` MLP (default) | 5-layer hidden PCC **`0.9962`**, `hidden_proj` PCC **`0.9960`** |
| Real 5-layer DFlash2 vs PyTorch | `BFP4` MLP | 5-layer hidden PCC `0.9526`, `hidden_proj` PCC `0.9673` |
| Full 52-layer greedy Path A vs Path B | Prod target + `BFP8` DFlash2 | **100% exact token-for-token match** (96/96 tokens) |
| DFlash2 `fixed_append_forward` vs dynamic cache | `BFP8` | **1.000000 PCC** (`max_diff = 0.0000`) across all 5 layers |

## Precision & Memory Layout

- **Target model (`Muse-Glimmer-1.5-30B`, 52 layers, `H=6656`, `V=202048`):**
  - Attention QKV/O/gate projections & `lm_head`: `BFP8`
  - SwiGLU MLPs: `BFP4` (`MathFidelity.LoFi`, `packer_l1_acc=True`)
  - Layer norms: `BF16` TILE `[1, 1, 1, H]`
  - Paged KV cache: `BF16` (default) or `BFP8` (`--kv-cache-dtype bfp8`, `page_size = 64`)
  - Tensor cache on disk: `~17 GB` (reloads in `~28–32 s`)
- **DFlash2 drafter (`Muse-Glimmer-1.5-30B-assistant`, 5 layers, `block_size = 16`, `top_k = 16`):**
  - `fc`, attention QKV/O, dynamic conv projections: `BFP8` (`HiFi2 + fp32_dest_acc_en=True`)
  - MLPs: `BFP8` (`2.7 GB`, default for higher acceptance) or `BFP4` (`1.8 GB`, via `--dflash-mlp-dtype bfp4`)
  - RMSNorm: `BF16` TILE `[1, 1, 1, H]` with `HiFi4 + fp32_dest_acc_en=True` (required for outlier channels up to `~5e3` without L1 overflow)
  - Candidate selector codebooks (`202048 x 256` x2): kept on host CPU (`HostCandidateSelector`)
- **Traced decode by default (`--trace-mode all`, `--no-trace` for eager):** Captures `draft`, `verify`, and `append` Metal traces over pre-allocated fixed DRAM I/O buffers (`99.3 ms/cycle` vs `107.6 ms/cycle` eager). Use `--no-trace` to reclaim the 256 MB trace region.
- **Automatic `fractional_q4` loading & per-layer `BFP8` MLP promotion:** `LazyStateDict` transparently dequantizes Meta's packed `fractional_q4` checkpoints (`Muse-Glimmer-1.5-30B-INT4` / `INT4-assistant`), and `Engine` supports selective `mlp_bfp8_layers` / `mlp_down_bfp8_layers` overrides.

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

### 2. Download Weights

Both checkpoints are public on Hugging Face:

```bash
hf download meta-models/Muse-Glimmer-1.5-30B --local-dir /path/to/weights/Muse-Glimmer-1.5-30B
hf download meta-models/Muse-Glimmer-1.5-30B-assistant --local-dir /path/to/weights/Muse-Glimmer-1.5-30B-assistant
```

The first run builds quantized `.tensorbin` caches under `TT_CACHE_PATH` (target) and `<assistant-path>/tensor_cache_*` (DFlash2). Subsequent runs load directly from cache in ~30 seconds.

### 3. Run One-Shot Generation or the OpenAI-Compatible Server

One-shot CLI prompt:

```bash
python -m muse_glimmer.server.server \
  --model-path /path/to/weights/Muse-Glimmer-1.5-30B \
  --assistant-path /path/to/weights/Muse-Glimmer-1.5-30B-assistant \
  --max-seq-len 65536 \
  --dflash-mlp-dtype bfp8 \
  --max-new-tokens 128 \
  --prompt "What is 17 * 23? Reply briefly."
```

Start the HTTP server (OpenAI `/v1/chat/completions`, `/v1/models`, `/health`):

```bash
python -m muse_glimmer.server.server \
  --model-path /path/to/weights/Muse-Glimmer-1.5-30B \
  --assistant-path /path/to/weights/Muse-Glimmer-1.5-30B-assistant \
  --max-seq-len 65536 \
  --host 0.0.0.0 --port 8000
```

Target-only mode (Path A, no assistant weights needed):

```bash
python -m muse_glimmer.server.server \
  --model-path /path/to/weights/Muse-Glimmer-1.5-30B \
  --no-dflash \
  --max-seq-len 65536
```

Interactive terminal client (`chat.py`):

```bash
python chat.py --url http://127.0.0.1:8000 --reasoning-effort low
```

Example `curl` request:

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "meta-models/Muse-Glimmer-1.5-30B",
    "messages": [{"role": "user", "content": "What is 17 * 23? Reply briefly."}],
    "max_tokens": 128,
    "reasoning_effort": "low"
  }'
```

## Tests & Benchmarks

Unit and PCC parity tests (runs on `p150a` in ~30 seconds; real DFlash2 tests skip automatically if weights are absent):

```bash
pytest -v tests/test_target_parity.py tests/test_dflash2_parity.py tests/test_engine_synthetic.py
```

Full 52-layer Path A vs Path B exact greedy parity + HTTP API / streaming / tool-calling E2E test:

```bash
export MUSE_TARGET_DIR=/path/to/weights/Muse-Glimmer-1.5-30B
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
  --out-json bench_bfp8_64k.json
```

## Known Limits

- **Batch size 1, greedy decoding:** Designed for single-user interactive latency on one 32 GB `p150a`.
- **Single-completion draft window:** One DFlash2 completion generates up to `2032` tokens (`DFLASH_CACHE_CAPACITY=2048` minus `block_size=16`) per turn; multi-turn conversations and prompt lengths up to `131,072` tokens are supported.
- **Target MLP quantization:** Fitting 30B weights + 5-layer DFlash2 + 128K KV on one 32 GB card uses `BFP4` target MLPs, which lowers acceptance on open-ended prose (`0.9–1.7` accepted drafts per 15) compared to 4-chip `BFP8` deployments, while still delivering `1.9x–6.4x` speedups on code, math, structured output, and long-context retrieval.

## Credits

- **Meta:** [Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) and [Muse-Glimmer-1.5-30B-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant) weights and model architecture.
- **Cody ([Codys12/MuseGlimmer](https://github.com/Codys12/MuseGlimmer)):** Single-device `p150a` target model architecture, mixed `BFP8`/`BFP4` layout, packed verification attention, and server/ATEM protocol foundation.
- **Tenstorrent ([tenstorrent/tt-metal#68277](https://github.com/tenstorrent/tt-metal/pull/68277)):** DFlash2 PyTorch reference, dynamic causal convolution formulation, `HiFi2 + fp32` numerical guidance, and bigram candidate selector design.
- **DFlash ([z-lab/dflash](https://github.com/z-lab/dflash)):** Speculative diffusion drafting method.

## License

Apache 2.0 (see [LICENSE](LICENSE)).
