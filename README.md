# Muse-Glimmer-1.5-30B-Uncensored + Native DFlash2 on a Single Tenstorrent Blackhole p150a

Standalone, single-device TTNN port of `Muse-Glimmer-1.5-30B` (v9 Uncensored built on `OBLITERATUS/Muse-Glimmer-1.5-30B-OBLITERATED`) and its matched 5-layer DFlash2 speculative drafter for one Tenstorrent Blackhole `p150a` (32 GB GDDR6).

- **Pre-built standalone uncensored bundle (weights + `.tensorbin` caches, ~22.1 GiB, 535 files):** [duycaoxyz/Muse-Glimmer-1.5-30B-Uncensored-p150a](https://huggingface.co/duycaoxyz/Muse-Glimmer-1.5-30B-Uncensored-p150a)
- **Deprecated censored bundle:** [duycaoxyz/Muse-Glimmer-1.5-30B-p150a](https://huggingface.co/duycaoxyz/Muse-Glimmer-1.5-30B-p150a) (superseded by the uncensored release above)

This package installs directly on top of the PyPI `ttnn==0.84.0` wheel with no `tt-metal` source checkout or C++ build tree required. It ships custom DRAM-streaming decode kernels with cooperative L1 activation ring gather (`x_coop`), 48-core 2-level fused Residual+RMSNorm, in-kernel SWAR top-16 LM head (`FastHead.topk16`), single-dispatch fused DFlash2 attention prep + non-causal `KC=4` FlashAttention (`FastDFlashAttnPrepKvOp` + `FastDFlashSdpaOp`), BF16-accumulator direct-stream `prefill_glu_mlp` (zero unstream copy), 100-core L1-to-L1 fused target attention prep + paged/ring/tree/batched KV writer (`FastAttnPrepKvOp`), 64-core `FastConcatGateOp`, 104-core `FastDynamicConvOp`, sequential 52-layer All-`BFP4` GPTQ + `BFP4-GPTQ` LM head + exact masked-block DFlash2 calibration, multi-slot batched decode benchmarking (`B = 1..32`), pure-Python GGUF LoRA loading (`--lora-gguf`), an OpenAI-compatible HTTP server, an interactive CLI client, parity tests, and a reproducible benchmark suite.

## Highlights (v9 Uncensored)

- **Cooperative L1 Activation Gather (`x_coop`) & East-of-DRAM Placement (`StreamDecodeMatmul`):** Cooperative 1.0x DRAM read of input `x` across workers with dual-NoC ring L1 gather and `east_of_dram=True` fixes Blackhole `11x10` harvested-grid Bank `4..7` anchor placement. Cuts the 4 verify matmuls across 52 layers from `35.50 ms` to **`33.11 ms`** (`-2.39 ms`), pushing `mlp_gate_up` to **`461.6 GB/s`** (`323.9 us`) and `mlp_down` to **`393.8 GB/s`** (`189.9 us`).
- **48-Core 2-Level Fused `FastRMSNormOp`:** Scales bank-striped Residual+RMSNorm from 8 cores to 48 cores (`cpb=6`) with fixed 4-tile streaming CBs and optional online `H_32` Walsh-Hadamard support. Cuts traced latency from `22.20 us` to **`13.79 us`** (`1.43 ms` x104, `-0.87 ms` per verify pass).
- **In-Kernel `FastHead.topk16` & Fused DFlash2 Attention (`FastDFlashAttnPrepKvOp` + `FastDFlashSdpaOp`):** Emits exact descending BF16 top-16 candidates directly from BRISC L1 with zero `12.94 MB` logit DRAM write and zero `device_chunked_topk`, cutting both draft and `--lm-head-cpu-rescore` verify heads by **`-1.02 ms`** (`2.999 ms` `BFP8`, `1.683 ms` `BFP4`). Fused DFlash2 attention prep (`15.03 us`) and `KC=4` non-causal FlashAttention (`10.8-27.6 us` short ctx, `139.8 us` at `2048` ctx) replace stock KV slices and mask repeats across all 5 drafter layers, bringing steady-state `Tree32` cycle time down to **`54.4-56.7 ms`** (`-57.1%` vs v1).
- **Direct-Stream BF16-Acc `prefill_glu_mlp` (Default On):** Reads `gate_up_stream` directly from DRAM banks (`W_LAYOUT == 2`) with BF16 accumulation (`SH*SW <= 8`), streaming 8-tile `cb_h`, and `11x10` transposed multicast (`3.100 ms/layer`, `-63.2 ms` per 2048-token chunk vs v8). Lifts warm 16K prefill to **`3,334.0 tok/s`** and 64K prefill to **`2,871.0 tok/s`**.
- **Balanced 16K Multi-Domain BFP4-GPTQ + Standalone `BFP4-GPTQ` LM Head + Exact Masked-Block DFlash2:** Re-quantized `OBLITERATUS/Muse-Glimmer-1.5-30B-OBLITERATED` on `16,384` balanced tokens (`35%` WikiText-2 prose, `35%` UltraChat SFT dialogue, `30%` Python/C++/Rust/SQL code) using out-of-sample-tuned regularization (`down_groups=2, down_damp=0.25, damp=0.15, attn_damp=0.20, o_damp=0.12`, `+0.83 dB` prose / `+1.22 dB` code on `down_proj`), standalone `lm_head-bfp4-gptq.safetensors` (leaving BF16 `lm_head.weight` untouched for `--lm-head-dtype bfp8` and `--lm-head-cpu-rescore`), and exact 5-layer masked-block DFlash2 forward calibration (`496` sliding windows with real `mask_token_id` embeddings, `attention_conv`, `mlp_conv`, and cross-attention). Preserves **`98.99%`** mean abliteration delta across `L08..L51` `o_proj`/`down_proj` (`98.91-99.07%`).
- **Multi-Slot Batched Decode Verified on Silicon (`B = 1..32`, `scripts/bench_concurrency.py`):** Added `FastAttnPrepKvOp` `tree_mode=3` multi-slot physical-page KV scatter across `BF16`, `BFP8`, and `k8v4`. Proved **`48/48` exact token parity** for `B=6` simultaneous heterogeneous-length prompts (`32`/`64` tokens) vs isolated `B=1` runs, scaling to **`743.9 tok/s`** device (`717.9 tok/s` e2e) at `B=32, ctx=256`, **`616.5 tok/s`** at `B=32, ctx=4K`, **`269.4 tok/s`** at `B=16, ctx=16K`, and **`56.7 tok/s`** at `B=6, ctx=64K` (`393,216` live KV tokens on one 32 GB card).

## Measured Benchmarks (1x Blackhole p150a, 32 GB)

Measured on one `p150a` (TB5/USB4, firmware `19.17.1.0`, `tt-kmd 2.13.1`, PyPI `ttnn 0.84.0`, greedy decoding, `reasoning_effort="low"`, `--trace-mode all`, `stream_decode=True`, `--kv-cache-dtype auto`, `--tree-verify --tree-temp 0.7`, `PREFILL_CHUNK_SIZE=2048`).

### Single-User Decode & Prefill Throughput (v1 -> v7 -> v8 -> v9)

| Workload | Prompt / Out | Path A Target-Only (v1 / v8 / **v9**) | v8 `OBLITERATUS` All-`BFP4` (`BFP8` / `BFP4*`) | **v9** `OBLITERATUS` All-`BFP4` (`BFP8` head) | **v9** `OBLITERATUS` All-`BFP4` (`BFP4-GPTQ*`) | v9 Gain vs v1 / v8 |
|---|---:|---:|---:|---:|---:|---:|
| Path A Target-Only (`--no-dflash`) | 168 / 256 | 10.73 / 24.36 / **25.16-25.33 tok/s** | 24.36 tok/s | **25.16-25.33 tok/s** | **26.91 tok/s** (dev BFP4) | **2.36x** / **+4.0%** |
| Structured code (`short_code_256`) | 168 / 256 | **25.16 tok/s** | 41.49 / 40.60 tok/s | **45.24 tok/s** (`1.55/15`) | **45.66\* tok/s** (`4K`, `44.50*` 64K) | **2.20x** / **+12.5%** |
| Technical prose (`short_prose_256`) | 171 / 256 | **25.08 tok/s** | 35.40 / 33.69 tok/s | **41.27 tok/s** (`1.34/15`) | **41.59\* tok/s** (`4K`, `40.30*` 64K) | **2.88x** / **+23.4%** |
| Repetitive text (`short_rep_192`) | 159 / 120 | **25.16 tok/s** | 116.95 / 121.60\* tok/s | **163.62 tok/s** (`8.15/15`) | **182.08\* tok/s** (`4K`, `8.92/15`, `178.03*` 64K) | **2.64x** / **+49.7%** |
| Long context 16K decode (`k8v4`) | 15,461 / 84 | n/a | 46.36 / 49.40\* tok/s | **51.68 tok/s** (`3.15/15`) | **55.21\* tok/s** (`3.37/15`) | **2.57x** / **+11.8%** |
| Long context 64K decode (`k8v4`) | 64,759 / 64 | n/a | 31.56 / 29.82\* tok/s | **29.22 tok/s** (`2.50/15`, auto `Linear16`) | **29.67\* tok/s** (`2.50/15`, auto `Linear16`) | **1.32x** / -0.5% |
| Warm prefill 16K (`chunk=2048`) | 15,461 | n/a | 3,070.4 / 3,066.5 tok/s | **3,297.0 tok/s** (`4.69 s`) | **3,334.0 tok/s** (`4.64 s`) | **+88.5%** / **+8.7%** |
| Warm prefill 64K (`chunk=2048`) | 64,759 | n/a | 2,818.9 / 2,823.2 tok/s | **2,865.3 tok/s** (`22.60 s`) | **2,871.0 tok/s** (`22.56 s`) | **+62.2%** / **+1.7%** |
| Steady-state speculative cycle | short ctx | **39.7 ms/tok** (Path A) | 61.3 ms (`Tree32`) | **56.0-56.7 ms** (`Tree32`) | **54.4-54.7 ms** (`Tree32`) | **-57.1%** / **-11.3%** |
| Max single-chip native context | 32 GB `p150a` | 512K target-only | 512K (`38.12 tok/s`) | **512K DFlash2 + `Tree32`** | **512K DFlash2 + `Tree32`** (`43.92 tok/s`, `34.5 s` load) | **2.0x vs v4** |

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

### 2. Download the Pre-Built Standalone v9 Uncensored Bundle (Recommended)

The standalone Hugging Face bundle (~22.1 GiB, 535 files) includes compact host `embed_tokens` + BF16 `lm_head` weights, matched DFlash2 `BFP4-GPTQ` codebooks, and pre-built `.tensorbin` device caches (including both `BFP8` and `BFP4-GPTQ` LM heads) with no 60 GB BF16 download or quantization run:

```bash
hf download duycaoxyz/Muse-Glimmer-1.5-30B-Uncensored-p150a --local-dir ./bundle_v9

export TT_CACHE_PATH=./bundle_v9/cache/target_cache
python -m muse_glimmer.server.server \
  --model-path ./bundle_v9/weights/Muse-Glimmer-1.5-30B-OBLITERATED-ALL-BFP4-GPTQ \
  --assistant-path ./bundle_v9/weights/Muse-Glimmer-1.5-30B-OBLITERATED-assistant-BFP4-GPTQ \
  --attention-dtype bfp4 \
  --dflash-mlp-dtype bfp4 --dflash-attn-dtype bfp4 --dflash-fc-dtype bfp4 \
  --kv-cache-dtype auto \
  --max-seq-len 65536 \
  --tree-verify --tree-temp 0.7 \
  --prefix-cache-snapshots 2 \
  --host 0.0.0.0 --port 8000
```

Add `--lm-head-dtype bfp4 --lm-head-cpu-rescore` to free `~720 MB` device DRAM and lift speed (`55.21 tok/s` at 16K, `182.08 tok/s` repetitive), or pass `--max-seq-len 524288` for native 512K context on one 32 GB `p150a`.

### 3. Alternative: Build From Source Weights or Run Matched `INT4` + AtomicChat LoRA

Quantize `OBLITERATUS/Muse-Glimmer-1.5-30B-OBLITERATED` + `meta-models/Muse-Glimmer-1.5-30B-assistant` from scratch (~47 min on one `p150a`):

```bash
hf download OBLITERATUS/Muse-Glimmer-1.5-30B-OBLITERATED --local-dir ./weights/Muse-Glimmer-1.5-30B-OBLITERATED
hf download meta-models/Muse-Glimmer-1.5-30B-assistant --local-dir ./weights/Muse-Glimmer-1.5-30B-assistant

python scripts/quantize_bfp4_gptq.py \
  --model-path ./weights/Muse-Glimmer-1.5-30B-OBLITERATED \
  --out-dir ./weights/Muse-Glimmer-1.5-30B-OBLITERATED-ALL-BFP4-GPTQ \
  --assistant-path ./weights/Muse-Glimmer-1.5-30B-assistant \
  --assistant-out-dir ./weights/Muse-Glimmer-1.5-30B-OBLITERATED-assistant-BFP4-GPTQ \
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

- **Meta:** [Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B), [Muse-Glimmer-1.5-30B-INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4), and assistant weights and model architecture.
- **OBLITERATUS ([OBLITERATUS/Muse-Glimmer-1.5-30B-OBLITERATED](https://huggingface.co/OBLITERATUS/Muse-Glimmer-1.5-30B-OBLITERATED)):** Clean `L8..L51` residual-stream abliterated BF16 base checkpoint used for v9 All-`BFP4` GPTQ.
- **AtomicChat ([Muse-Glimmer-1.5-30B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF), Apache-2.0):** Rank-1 residual-stream abliteration GGUF LoRA supported via `--lora-gguf`.
- **LottoLabs ([Inkling-2-Mini-TT-Mixed-BFP4-BFP8-P150-tt-model](https://huggingface.co/Lottolabs/Inkling-2-Mini-TT-Mixed-BFP4-BFP8-P150-tt-model), Apache-2.0):** DRAM-streaming decode matmul, fused SwiGLU, link-disjoint NoC0 placement, and fused streaming LM head design adapted in `muse_glimmer/tt/fast/`.
- **Xylolabs ([XylolabsInc/tensix-bfp-gptq](https://github.com/XylolabsInc/tensix-bfp-gptq)):** Exact `bfloat4_b` Hessian GPTQ and per-block `(E, E-1)` exponent search algorithm adapted in `scripts/quantize_bfp4_gptq.py`.
- **Cody ([Codys12/MuseGlimmer](https://github.com/Codys12/MuseGlimmer)):** Single-device `p150a` target model architecture, mixed `BFP8`/`BFP4` layout, packed verification attention, and server/ATEM protocol foundation.
- **Tenstorrent ([tenstorrent/tt-metal#68277](https://github.com/tenstorrent/tt-metal/pull/68277)):** DFlash2 PyTorch reference, dynamic causal convolution formulation, `HiFi2 + fp32` numerical guidance, and bigram candidate selector design.
- **DFlash ([z-lab/dflash](https://z-lab/dflash)):** Speculative diffusion drafting method.

## License

Apache 2.0 (see [LICENSE](LICENSE)).
