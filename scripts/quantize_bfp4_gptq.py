#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Sequential layer-by-layer BFP4-GPTQ + exponent search for Muse-Glimmer-1.5-30B on Blackhole p150a.

Quantizes all 52 target MLP layers (gate_proj, up_proj, down_proj) directly from the BF16
checkpoint onto Tenstorrent's exact bfloat4_b grid using:
  1. Exact BF16 single-layer forward on Blackhole p150a (~1.1 GB VRAM peak, 2048 balanced
     multi-domain calibration tokens: code + systems/math + prose/chat).
  2. Full 6656x6656 Hessian GPTQ + per-block (E, E-1) exponent search for gate_proj & up_proj.
  3. Act-order-sorted block-diagonal Hessian GPTQ + exponent search for down_proj (19968 cols).
  4. Fast C++ OpenMP + AVX-512 inner block solver (bit-exact with XylolabsInc/tensix-bfp-gptq).

Outputs a standard Hugging Face model directory (symlinking non-MLP shards & metadata from
--model-path, writing BFP4-grid-exact BF16 MLP shards, and generating model.safetensors.index.json).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer

import ttnn
from muse_glimmer.tt.attention import MuseGlimmerAttention, MuseGlimmerAttentionConfig
from muse_glimmer.tt.model import create_rope_caches
from muse_glimmer.tt.model_config import MuseGlimmerModelArgs
from muse_glimmer.tt.rms_norm import RMSNorm
from muse_glimmer.utils.substate import substate

_CPP_SOURCE = r"""
#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <omp.h>

static inline uint32_t f2u(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

static inline float copysign_fast(float mag, float sgn_src) {
    uint32_t um = f2u(mag);
    uint32_t us = f2u(sgn_src) & 0x80000000u;
    uint32_t out = (um & 0x7FFFFFFFu) | us;
    float r;
    std::memcpy(&r, &out, sizeof(r));
    return r;
}

// Exact Tensix bfloat4_b (mant_bits=3, block=16) exponent search with cands = (-1, 0).
// Tie-breaks to -1 first (matching XylolabsInc/tensix-bfp-gptq EXP_OFFSETS = (-1, 0)).
static inline void bfp4_search_16(const float v[16], float out[16]) {
    uint32_t u[16];
    uint32_t exp[16];
    uint32_t shared = 0;
    for (int k = 0; k < 16; ++k) {
        u[k] = f2u(v[k]);
        exp[k] = (u[k] >> 23) & 0xFFu;
        if (exp[k] > shared) shared = exp[k];
    }

    float q_m1[16];
    float err_m1 = 0.0f;
    if (shared <= 1u) {
        for (int k = 0; k < 16; ++k) {
            q_m1[k] = 0.0f;
            err_m1 += v[k] * v[k];
        }
    } else {
        const float step = std::ldexp(1.0f, static_cast<int>(shared) - 130);
        const float inv_step = std::ldexp(1.0f, 130 - static_cast<int>(shared));
        for (int k = 0; k < 16; ++k) {
            float q = 0.0f;
            if (exp[k] != 0u) {
                float a = std::fabs(v[k]) * inv_step;
                float m = std::nearbyintf(a);  // round-to-nearest-even (FE_TONEAREST default)
                if (m > 7.0f) m = 7.0f;
                if (m != 0.0f) {
                    q = copysign_fast(m * step, v[k]);
                }
            }
            q_m1[k] = q;
            float d = q - v[k];
            err_m1 += d * d;
        }
    }

    float q_0[16];
    float err_0 = 0.0f;
    const float scale0 = std::ldexp(1.0f, static_cast<int>(shared) - 129);
    for (int k = 0; k < 16; ++k) {
        float q = 0.0f;
        if (exp[k] != 0u) {
            uint32_t mant = (u[k] & 0x7FFFFFu) | 0x800000u;
            uint32_t diff = shared - exp[k];
            if (diff > 31u) diff = 31u;
            uint32_t m = mant >> diff;
            uint32_t rnd = m & ((1u << 21) - 1u);
            m >>= 21;
            constexpr uint32_t tie = 1u << 20;
            if (rnd > tie || (rnd == tie && (m & 1u))) {
                m += 1u;
            }
            if (m > 7u) m = 7u;
            if (m != 0u) {
                q = copysign_fast(static_cast<float>(m) * scale0, v[k]);
            }
        }
        q_0[k] = q;
        float d = q - v[k];
        err_0 += d * d;
    }

    const float* pick = (err_0 < err_m1) ? q_0 : q_m1;
    for (int k = 0; k < 16; ++k) {
        out[k] = pick[k];
    }
}

extern "C" void bfp4_gptq_search_block(
    float* __restrict__ w1,
    float* __restrict__ q1,
    float* __restrict__ err1,
    const float* __restrict__ hinv1,
    int rows,
    int b,
    int num_threads
) {
    const int nblocks = rows / 16;
    #pragma omp parallel for schedule(static) num_threads(num_threads)
    for (int blk = 0; blk < nblocks; ++blk) {
        const int r0 = blk * 16;
        float col[16];
        float qc[16];
        float e[16];
        for (int i = 0; i < b; ++i) {
            for (int k = 0; k < 16; ++k) {
                col[k] = w1[(r0 + k) * b + i];
            }
            bfp4_search_16(col, qc);
            const float inv_d = 1.0f / hinv1[i * b + i];
            for (int k = 0; k < 16; ++k) {
                q1[(r0 + k) * b + i] = qc[k];
                const float ek = (col[k] - qc[k]) * inv_d;
                e[k] = ek;
                err1[(r0 + k) * b + i] = ek;
            }
            const float* hi = hinv1 + i * b;
            for (int k = 0; k < 16; ++k) {
                float* row_ptr = w1 + (r0 + k) * b;
                const float ek = e[k];
                #pragma omp simd
                for (int j = i; j < b; ++j) {
                    row_ptr[j] -= ek * hi[j];
                }
            }
        }
    }
}

extern "C" void bfp4_exp_search_weight(
    const float* __restrict__ w_in,
    float* __restrict__ q_out,
    int rows,
    int cols,
    int num_threads
) {
    // w_in is [rows, cols] row-major; BFP4 blocks are 16 consecutive rows along each column.
    const int nblocks = rows / 16;
    #pragma omp parallel for schedule(static) num_threads(num_threads)
    for (int blk = 0; blk < nblocks; ++blk) {
        const int r0 = blk * 16;
        float col[16];
        float qc[16];
        for (int c = 0; c < cols; ++c) {
            for (int k = 0; k < 16; ++k) {
                col[k] = w_in[(r0 + k) * cols + c];
            }
            bfp4_search_16(col, qc);
            for (int k = 0; k < 16; ++k) {
                q_out[(r0 + k) * cols + c] = qc[k];
            }
        }
    }
}
"""

_LIB = None


def _load_cpp_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    so_path = Path(tempfile.gettempdir()) / "muse_bfp4_gptq_fast.so"
    src_path = Path(tempfile.gettempdir()) / "muse_bfp4_gptq_fast.cpp"
    if not so_path.is_file() or src_path.read_text(encoding="utf-8") != _CPP_SOURCE if src_path.is_file() else True:
        src_path.write_text(_CPP_SOURCE, encoding="utf-8")
        cmd = [
            "g++",
            "-O3",
            "-march=native",
            "-fopenmp",
            "-shared",
            "-fPIC",
            str(src_path),
            "-o",
            str(so_path),
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(so_path))
    f_ptr = ctypes.POINTER(ctypes.c_float)
    lib.bfp4_gptq_search_block.argtypes = [f_ptr, f_ptr, f_ptr, f_ptr, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.bfp4_gptq_search_block.restype = None
    lib.bfp4_exp_search_weight.argtypes = [f_ptr, f_ptr, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.bfp4_exp_search_weight.restype = None
    _LIB = lib
    return lib


def gptq_prep_fast(h: torch.Tensor, *, act_order: bool = True, damp: float = 0.01):
    h = h.float().clone()
    dead = torch.diag(h) == 0
    h[dead, dead] = 1.0
    perm = None
    if act_order:
        perm = torch.argsort(torch.diag(h), descending=True)
        h = h[perm][:, perm]
    mean = torch.mean(torch.diag(h))
    h.diagonal().add_(damp * mean)
    lo = torch.linalg.cholesky(h.flip(0, 1))
    del h
    eye = torch.eye(len(lo), dtype=lo.dtype)
    hinv = torch.linalg.solve_triangular(lo, eye, upper=False).flip(0, 1).contiguous()
    return perm, hinv, dead


def gptq_search_fast(w: torch.Tensor, prep, *, block: int = 128, num_threads: int = 12) -> torch.Tensor:
    lib = _load_cpp_lib()
    perm, hinv, dead = prep
    w = w.float().clone()
    rows, cols = w.shape
    assert rows % 16 == 0, f"rows={rows} must be a multiple of 16 for Tensix BFP4"
    w[:, dead] = 0.0
    if perm is not None:
        w = w[:, perm].contiguous()
    else:
        w = w.contiguous()
    q = torch.empty_like(w)
    f_ptr = ctypes.POINTER(ctypes.c_float)
    for i1 in range(0, cols, block):
        i2 = min(i1 + block, cols)
        b = i2 - i1
        w1 = w[:, i1:i2].contiguous()
        q1 = torch.empty_like(w1)
        err1 = torch.empty_like(w1)
        hinv1 = hinv[i1:i2, i1:i2].contiguous()
        lib.bfp4_gptq_search_block(
            w1.data_ptr() and ctypes.cast(w1.data_ptr(), f_ptr),
            ctypes.cast(q1.data_ptr(), f_ptr),
            ctypes.cast(err1.data_ptr(), f_ptr),
            ctypes.cast(hinv1.data_ptr(), f_ptr),
            rows,
            b,
            num_threads,
        )
        q[:, i1:i2] = q1
        if i2 < cols:
            w[:, i2:] -= err1 @ hinv[i1:i2, i2:]
    if perm is not None:
        q = q[:, torch.argsort(perm)].contiguous()
    return q


def gptq_search_blockdiag(
    w: torch.Tensor,
    x_act: torch.Tensor,
    *,
    num_groups: int = 4,
    block: int = 128,
    damp: float = 0.01,
    num_threads: int = 12,
) -> torch.Tensor:
    """Act-order-sorted block-diagonal BFP4-GPTQ for wide projections (e.g. down_proj K=19968)."""
    x_f = x_act.float()
    n_tok, cols = x_f.shape
    diag = (x_f * x_f).mean(dim=0)
    global_perm = torch.argsort(diag, descending=True)
    inv_perm = torch.argsort(global_perm)

    w_perm = w.float()[:, global_perm].contiguous()
    x_perm = x_f[:, global_perm].contiguous()
    q_perm = torch.empty_like(w_perm)
    gsize = (cols + num_groups - 1) // num_groups
    for g in range(num_groups):
        c0 = g * gsize
        c1 = min(cols, c0 + gsize)
        xg = x_perm[:, c0:c1]
        hg = (xg.T @ xg) / max(n_tok, 1)
        prep = gptq_prep_fast(hg, act_order=False, damp=damp)  # already act-order sorted!
        q_perm[:, c0:c1] = gptq_search_fast(w_perm[:, c0:c1], prep, block=block, num_threads=num_threads)
        del xg, hg, prep
    return q_perm[:, inv_perm].contiguous()


def exp_search_fast(w: torch.Tensor, *, num_threads: int = 12) -> torch.Tensor:
    lib = _load_cpp_lib()
    wf = w.float().contiguous()
    q = torch.empty_like(wf)
    f_ptr = ctypes.POINTER(ctypes.c_float)
    lib.bfp4_exp_search_weight(
        ctypes.cast(wf.data_ptr(), f_ptr),
        ctypes.cast(q.data_ptr(), f_ptr),
        wf.shape[0],
        wf.shape[1],
        num_threads,
    )
    return q


# Balanced multi-domain calibration corpus: ~40% code, ~30% systems/math, ~30% prose/chat/JSON.
CALIBRATION_SAMPLES = [
    # Python data structures & algorithms
    """```python
from __future__ import annotations
from dataclasses import dataclass
from typing import Generic, Optional, TypeVar

K = TypeVar("K")
V = TypeVar("V")

@dataclass
class _Node(Generic[K, V]):
    key: K
    value: V
    prev: Optional[_Node[K, V]] = None
    next: Optional[_Node[K, V]] = None

class LRUCache(Generic[K, V]):
    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self._cap = capacity
        self._map: dict[K, _Node[K, V]] = {}
        self._head: _Node[K, V] = _Node(None, None)  # type: ignore[arg-type]
        self._tail: _Node[K, V] = _Node(None, None)  # type: ignore[arg-type]
        self._head.next = self._tail
        self._tail.prev = self._head

    def _remove(self, node: _Node[K, V]) -> None:
        assert node.prev is not None and node.next is not None
        node.prev.next = node.next
        node.next.prev = node.prev

    def _insert_front(self, node: _Node[K, V]) -> None:
        nxt = self._head.next
        assert nxt is not None
        node.prev = self._head
        node.next = nxt
        self._head.next = node
        nxt.prev = node

    def get(self, key: K) -> Optional[V]:
        node = self._map.get(key)
        if node is None:
            return None
        self._remove(node)
        self._insert_front(node)
        return node.value

    def put(self, key: K, value: V) -> None:
        node = self._map.get(key)
        if node is not None:
            node.value = value
            self._remove(node)
            self._insert_front(node)
            return
        if len(self._map) >= self._cap:
            evict = self._tail.prev
            assert evict is not None and evict is not self._head
            self._remove(evict)
            del self._map[evict.key]
        fresh = _Node(key, value)
        self._map[key] = fresh
        self._insert_front(fresh)
```""",
    # C++ lock-free ring buffer & systems code
    """```cpp
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

template <typename T>
class SpscRingBuffer {
public:
    explicit SpscRingBuffer(size_t pow2_cap)
        : mask_(pow2_cap - 1), buf_(pow2_cap) {}

    bool try_push(const T& item) noexcept {
        const size_t head = head_.load(std::memory_order_relaxed);
        const size_t next = (head + 1) & mask_;
        if (next == tail_.load(std::memory_order_acquire)) {
            return false;
        }
        buf_[head] = item;
        head_.store(next, std::memory_order_release);
        return true;
    }

    bool try_pop(T& out) noexcept {
        const size_t tail = tail_.load(std::memory_order_relaxed);
        if (tail == head_.load(std::memory_order_acquire)) {
            return false;
        }
        out = buf_[tail];
        tail_.store((tail + 1) & mask_, std::memory_order_release);
        return true;
    }

private:
    size_t mask_;
    std::vector<T> buf_;
    alignas(64) std::atomic<size_t> head_{0};
    alignas(64) std::atomic<size_t> tail_{0};
};
```""",
    # Rust / SQL / CLI engineering
    """```rust
use std::collections::HashMap;

pub fn merge_intervals(mut intervals: Vec<(i64, i64)>) -> Vec<(i64, i64)> {
    if intervals.is_empty() {
        return intervals;
    }
    intervals.sort_unstable_by_key(|&(start, end)| (start, end));
    let mut merged = Vec::with_capacity(intervals.len());
    let mut current = intervals[0];
    for &(s, e) in &intervals[1..] {
        if s <= current.1 {
            current.1 = current.1.max(e);
        } else {
            merged.push(current);
            current = (s, e);
        }
    }
    merged.push(current);
    merged
}
```
```sql
WITH daily_revenue AS (
    SELECT
        account_id,
        date_trunc('day', created_at) AS day,
        SUM(amount_cents) / 100.0 AS rev_usd
    FROM invoices
    WHERE status = 'paid' AND created_at >= CURRENT_DATE - INTERVAL '90 days'
    GROUP BY 1, 2
)
SELECT
    account_id,
    day,
    rev_usd,
    AVG(rev_usd) OVER (
        PARTITION BY account_id
        ORDER BY day
        ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
    ) AS rolling_7d_avg
FROM daily_revenue
ORDER BY account_id, day;
```""",
    # Systems architecture & quantitative analysis
    """Single-user autoregressive LLM decode is bounded by memory bandwidth rather than floating-point throughput.
For a dense 30B parameter model where MLP weights occupy 11.7 GB in BFP4, attention weights occupy 4.7 GB in BFP8,
and the 202,048-vocabulary LM head occupies 1.43 GB in BFP8, every forward pass streams roughly 17.8 GB from GDDR6.
On a Tenstorrent Blackhole p150a accelerator with 8 GDDR6 banks rated at 512 GB/s aggregate bandwidth, the roofline
time per step is 17.8 / 512 = 34.8 ms, corresponding to 28.7 tokens per second for batch-1 target-only decode.
Speculative decoding with a 5-layer DFlash2 block-diffusion drafter amortizes the target model's DRAM reads across
16 candidate positions in a single packed verification pass. Because all 16 rows fit inside a single 16x32 half-tile
in L1 SRAM, the FPU compute stays hidden behind DRAM streaming, keeping verify latency nearly identical to 1-token
decode while multiplying throughput by (1 + mean_accepted).

In block floating-point quantization (bfloat4_b), 16 consecutive weights along an output column share a single 8-bit
exponent and store 3-bit signed mantissas. When one weight in a 16-element block is an outlier, round-to-nearest
sets the shared exponent E to match the outlier, forcing the remaining 15 weights onto a coarse grid. Evaluating
the candidate exponent E - 1 clips the single outlier at 7/8 * 2^E while doubling mantissa resolution for the other
15 elements. Combined with second-order Hessian error compensation (GPTQ), rounding error from early columns is
projected onto remaining columns through the upper Cholesky factor U of the damped inverse Hessian H^{-1} = U^T U.""",
    # Linear algebra & probability math
    """Problem: Let A be a symmetric positive-definite n x n matrix with Cholesky factorization A = L L^T.
Show how to compute the upper-triangular Cholesky factor U of A^{-1} satisfying U^T U = A^{-1} using a single
Cholesky factorization and triangular solve without forming A^{-1} explicitly.

Solution: Let J be the n x n reversal permutation matrix (J_{i, n-1-i} = 1, J = J^T = J^{-1}).
Define B = J A J, which remains symmetric positive-definite. Compute its lower-triangular Cholesky factor:
    B = L_B L_B^T  =>  B^{-1} = L_B^{-T} L_B^{-1}.
Since A^{-1} = J B^{-1} J = (J L_B^{-T} J)(J L_B^{-1} J), define U = J L_B^{-1} J.
Because L_B^{-1} is lower-triangular, conjugating by the reversal matrix J flips both rows and columns,
making U upper-triangular with positive diagonal entries, and U^T U = (J L_B^{-T} J)(J L_B^{-1} J) = A^{-1}.
For numerical stability when H = (1/N) X^T X is rank-deficient, add diagonal damping lambda = 0.01 * mean(diag(H))
after marking zero-variance dead columns so the damped Hessian is strictly positive-definite.""",
    # Conversational Q&A, structured reasoning & tool JSON
    """User: Summarize the tradeoffs between BF16 and BFP8 paged KV caches for long-context inference at 128K tokens.
Assistant: Switching the paged KV cache from BF16 to BFP8 cuts KV memory footprint and long-context attention
DRAM bandwidth in half:
1. Capacity: At 128K context across 52 layers (2 KV heads, head_dim 128), BF16 KV requires 6.87 GB while BFP8
   requires 3.65 GB, unlocking 256K context within 32 GB GDDR6 alongside the 30B weights and DFlash2 drafter.
2. Bandwidth: During 64K-128K decode, full-attention layers read 1/4 of the total layers across the entire sequence;
   BFP8 halves the bytes transferred per paged SDPA call.
3. Alignment: Updating individual rows inside a 64-token BFP8 page requires 64-byte DRAM-aligned read-modify-write
   on the shared exponent section in L1 to avoid corrupting adjacent blocks, achieving 0.99997 PCC against BF16.

Tool call example:
{"tool": "run_benchmark", "arguments": {"max_seq_len": 65536, "kv_cache_dtype": "bfp8", "trace_mode": "all", "workloads": ["short_code_256", "short_prose_256", "long_ctx_64k_64"]}}""",
]


def build_calibration_chunks(
    tokenizer,
    *,
    num_chunks: int = 8,
    chunk_len: int = 2048,
    calib_dir: Path | None = None,
) -> list[torch.Tensor]:
    """Build `num_chunks` distinct `chunk_len`-token sequences (~35% prose, ~35% chat/Q&A, ~30% code).

    Uses WikiText-2 + UltraChat SFT text files from `calib_dir` when present alongside real
    Python/C++/Rust/SQL code so H = X^T X is full rank and balanced across prose, chat, and code.
    """
    import inspect
    import asyncio, collections, dataclasses, heapq, http.client, json as _json, pathlib, re, sqlite3, statistics

    repo_root = Path(__file__).resolve().parent.parent
    code_texts: list[str] = []
    for p in sorted(list((repo_root / "muse_glimmer").rglob("*.py")) + list((repo_root / "muse_glimmer").rglob("*.cpp"))):
        try:
            txt = p.read_text(encoding="utf-8")
            if len(txt) > 200:
                code_texts.append(f"# File: {p.name}\n{txt}\n")
        except Exception:
            pass
    for mod in (heapq, statistics, dataclasses, pathlib, _json, collections, re, http.client, sqlite3, asyncio):
        try:
            src = inspect.getsource(mod)
            code_texts.append(src[:12000])
        except Exception:
            pass

    wt_texts: list[str] = []
    chat_texts: list[str] = []
    if calib_dir is not None:
        wt_file = Path(calib_dir) / "wikitext2_train.txt"
        uc_file = Path(calib_dir) / "ultrachat_sft.txt"
        if wt_file.is_file():
            wt_texts.append(wt_file.read_text(encoding="utf-8"))
        if uc_file.is_file():
            chat_texts.append(uc_file.read_text(encoding="utf-8"))

    prose_texts: list[str] = list(wt_texts) + list(CALIBRATION_SAMPLES)
    if not wt_texts:
        for doc_path in sorted(repo_root.glob("*.md")):
            try:
                prose_texts.append(doc_path.read_text(encoding="utf-8"))
            except Exception:
                pass

    target_per_pool = num_chunks * chunk_len

    def _encode_pool(texts: list[str]) -> list[int]:
        ids: list[int] = []
        for txt in texts:
            ids.extend(tokenizer.encode(txt, add_special_tokens=False))
            if len(ids) >= target_per_pool:
                break
        return ids

    code_ids = _encode_pool(code_texts)
    prose_ids = _encode_pool(prose_texts)
    chat_ids = _encode_pool(chat_texts) if chat_texts else prose_ids

    def take(pool: list[int], start: int, count: int) -> list[int]:
        out = []
        n = len(pool)
        while len(out) < count:
            idx = (start + len(out)) % n
            take_n = min(count - len(out), n - idx)
            out.extend(pool[idx : idx + take_n])
        return out

    bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
    chunks = []
    if chat_texts:
        n_prose = int(chunk_len * 0.35)
        n_chat = int(chunk_len * 0.35)
        n_code = chunk_len - n_prose - n_chat
        for c in range(num_chunks):
            seq = (
                bos
                + take(prose_ids, c * n_prose, n_prose)
                + take(chat_ids, c * n_chat, n_chat)
                + take(code_ids, c * n_code, n_code)
            )[:chunk_len]
            chunks.append(torch.tensor(seq, dtype=torch.long).reshape(1, chunk_len))
    else:
        half = chunk_len // 2
        for c in range(num_chunks):
            seq = (bos + take(code_ids, c * half, half) + take(prose_ids, c * half, chunk_len - half))[:chunk_len]
            chunks.append(torch.tensor(seq, dtype=torch.long).reshape(1, chunk_len))
    return chunks


def verify_cpp_parity():
    """Verify bit-exact parity of C++ OpenMP bfp4_gptq_search_block vs tensix_bfp.gptq.gptq_search."""
    import sys

    sys.path.insert(0, "/mnt/t7-hot/muse-glimmer-1.5/repos/tensix-bfp-gptq")
    from tensix_bfp.bfp import bfp_search_weight, bfp_weight
    from tensix_bfp.gptq import gptq_prep, gptq_search

    torch.manual_seed(0)
    w = torch.randn(512, 256, dtype=torch.float32) * 0.05
    x = torch.randn(128, 256, dtype=torch.float32)
    h = (x.T @ x) / len(x)
    prep = gptq_prep(h, act_order=True, damp=0.01)
    q_ref = gptq_search(w, prep, block=64)
    q_cpp = gptq_search_fast(w, prep, block=64, num_threads=4)
    max_diff = (q_ref - q_cpp).abs().max().item()
    on_grid_cpp = torch.equal(bfp_weight(q_cpp, 3), q_cpp)
    on_grid_bf16 = torch.equal(bfp_weight(q_cpp.to(torch.bfloat16).float(), 3), q_cpp.to(torch.bfloat16).float())
    q_exp_ref = bfp_search_weight(w, 3, cands=(-1, 0))
    q_exp_cpp = exp_search_fast(w, num_threads=4)
    exp_diff = (q_exp_ref - q_exp_cpp).abs().max().item()
    print(
        f"[parity] gptq max_diff={max_diff:.2e} | exp_search max_diff={exp_diff:.2e} | "
        f"on_grid(f32)={on_grid_cpp} | on_grid(bf16)={on_grid_bf16}",
        flush=True,
    )
    assert max_diff < 1e-6, f"C++ GPTQ diverged from tensix-bfp-gptq: max_diff={max_diff}"
    assert exp_diff == 0.0, f"C++ exp_search diverged: exp_diff={exp_diff}"
    assert on_grid_cpp and on_grid_bf16, "Quantized weights must lie strictly on Tensix bfloat4_b grid"


def write_hf_overlay_directory(
    src_model_dir: Path,
    out_dir: Path,
    layer_files: dict[int, str],
    num_layers: int,
    *,
    quantize_attn: bool = False,
):
    """Create a standard HF checkpoint directory combining symlinked untouched shards + new GPTQ shards."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for item in src_model_dir.iterdir():
        if item.name == "model.safetensors.index.json" or item.name.startswith("tensor_cache"):
            continue
        dst = out_dir / item.name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        dst.symlink_to(item.resolve())

    src_index = json.loads((src_model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map = dict(src_index["weight_map"])
    for layer_idx in range(num_layers):
        fname = layer_files[layer_idx]
        for proj in ("gate_proj", "up_proj", "down_proj"):
            key = f"model.language_model.layers.{layer_idx}.mlp.{proj}.weight"
            weight_map[key] = fname
        if quantize_attn:
            for proj in ("q_proj", "k_proj", "v_proj", "gate_proj", "o_proj"):
                key = f"model.language_model.layers.{layer_idx}.self_attn.{proj}.weight"
                weight_map[key] = fname
    out_index = {
        "metadata": {
            **src_index.get("metadata", {}),
            "quantization": "tensix-all-bfp4-gptq-exp-search" if quantize_attn else "tensix-bfp4-gptq-exp-search",
        },
        "weight_map": weight_map,
    }
    (out_dir / "model.safetensors.index.json").write_text(json.dumps(out_index, indent=2), encoding="utf-8")


def _quantize_dflash2_assistant(
    assistant_path: Path,
    out_dir: Path,
    tap_hiddens_cpu: dict[int, list[torch.Tensor]],
    calib_chunks: list[torch.Tensor],
    target_state_dict,
    target_rms_eps: float,
    *,
    damp: float = 0.15,
    o_damp: float = 0.12,
    down_damp: float = 0.25,
    down_groups: int = 2,
    num_threads: int = 12,
):
    """Quantize 5-layer DFlash2 BF16 assistant onto bfloat4_b using EXACT masked-block DFlash2 forward.

    Runs real DFlash2 cross-attention, mask_token_id embeddings, attention_conv.prepare/finish,
    and mlp_conv.prepare/finish on sliding (ctx=48, block=16) windows carved from the calibration
    chunks so every projection (fc, q/k/v/o, gate/up/down) receives its true inference activations.
    """
    from muse_glimmer.reference.dflash2 import (
        _grouped_dynamic_convolve,
        rope_cos_sin,
        rotate_half,
    )
    from muse_glimmer.tt.dflash2.config import DFlash2Config
    from muse_glimmer.utils.lazy_state_dict import LazyStateDict

    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    for item in assistant_path.iterdir():
        if item.name == "model.safetensors" or item.name.startswith("tensor_cache"):
            continue
        dst = out_dir / item.name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        dst.symlink_to(item.resolve())

    cfg = DFlash2Config.from_hf_path(assistant_path)
    sd = LazyStateDict(assistant_path)
    try:
        all_keys = list(sd.keys())
        out_tensors: dict[str, torch.Tensor] = {}

        # 1. Quantize fc.weight on all concatenated target tap hidden states: [N_tok, 5 * H]
        num_chunks = len(next(iter(tap_hiddens_cpu.values())))
        aux_chunks = [
            torch.cat([tap_hiddens_cpu[l_idx][c][0, 0] for l_idx in cfg.target_layer_ids], dim=-1)
            for c in range(num_chunks)
        ]
        x_fc = torch.cat(aux_chunks, dim=0)
        print(f"[dflash2] Quantizing fc {tuple(sd['fc.weight'].shape)} on {x_fc.shape[0]} target tap tokens...", flush=True)
        q_fc = gptq_search_blockdiag(
            sd["fc.weight"].float(),
            x_fc,
            num_groups=len(cfg.target_layer_ids),
            block=128,
            damp=damp,
            num_threads=num_threads,
        )
        q_fc_bf16 = q_fc.to(torch.bfloat16).contiguous()
        out_tensors["fc.weight"] = q_fc_bf16
        del x_fc, q_fc

        # Project each chunk's target taps through quantized fc + hidden_norm -> [num_chunks, seq_len, H]
        hn_w = sd["hidden_norm.weight"].float()
        ctx_chunks = []
        for aux_c in aux_chunks:
            cc = aux_c.float() @ q_fc_bf16.float().T
            cc = cc * torch.rsqrt(cc.square().mean(dim=-1, keepdim=True) + cfg.rms_norm_eps) * hn_w
            ctx_chunks.append(cc.to(torch.bfloat16).contiguous())
        del aux_chunks

        # 2. Carve sliding (ctx_len=48, block_size=16) draft windows across all calibration chunks.
        #    Total windows = num_chunks * 64 -> up to 512 windows = 8192 exact masked draft tokens!
        ctx_len = 48
        blk = int(cfg.block_size)
        stride = 32
        mask_emb = target_state_dict.get_tensor_rows(
            "model.language_model.embed_tokens.weight",
            torch.tensor([int(cfg.mask_token_id)], dtype=torch.long),
        ).float()
        mask_emb = mask_emb * torch.rsqrt(mask_emb.square().mean(dim=-1, keepdim=True) + target_rms_eps)

        win_ctx_list: list[torch.Tensor] = []
        win_noise_list: list[torch.Tensor] = []
        for c, ids_chunk in enumerate(calib_chunks):
            ids_1d = ids_chunk.reshape(-1)
            seq_len = int(ids_1d.shape[0])
            anchor_positions = list(range(ctx_len, seq_len - blk, stride))
            if not anchor_positions:
                continue
            anchor_ids = ids_1d[anchor_positions]
            a_emb = target_state_dict.get_tensor_rows("model.language_model.embed_tokens.weight", anchor_ids).float()
            a_emb = a_emb * torch.rsqrt(a_emb.square().mean(dim=-1, keepdim=True) + target_rms_eps)
            cc = ctx_chunks[c]
            for i, pos in enumerate(anchor_positions):
                win_ctx_list.append(cc[pos - ctx_len : pos])  # [ctx_len, H]
                noise = torch.empty((blk, cfg.hidden_size), dtype=torch.bfloat16)
                noise[0] = a_emb[i].to(torch.bfloat16)
                noise[1:] = mask_emb[0].to(torch.bfloat16)
                win_noise_list.append(noise)

        win_ctx = torch.stack(win_ctx_list, dim=0)  # [W, ctx_len, H]
        cur = torch.stack(win_noise_list, dim=0)  # [W, blk, H]
        del win_ctx_list, win_noise_list
        num_win = int(cur.shape[0])
        ctx_flat = torch.cat(ctx_chunks, dim=0).float()  # [N_ctx, H]
        h_ctx_sum = (ctx_flat.T @ ctx_flat).double()
        n_ctx = len(ctx_flat)
        del ctx_flat, ctx_chunks

        pos_ids = torch.arange(ctx_len + blk, dtype=torch.long).unsqueeze(0)  # [1, 64]
        cos_1, sin_1 = rope_cos_sin(pos_ids, cfg.head_dim, cfg.rope_theta, torch.float32)
        cos_q, sin_q = cos_1[:, -blk:, :].unsqueeze(1), sin_1[:, -blk:, :].unsqueeze(1)  # [1, 1, blk, D]
        cos_k, sin_k = cos_1.unsqueeze(1), sin_1.unsqueeze(1)  # [1, 1, ctx+blk, D]
        groups = cfg.num_attention_heads // cfg.num_key_value_heads
        scale = cfg.head_dim**-0.5

        def _rmsnorm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            return xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + cfg.rms_norm_eps) * w.float()

        print(f"[dflash2] Exact 5-layer calibration on {num_win} windows ({num_win * blk} draft tokens + {n_ctx} ctx tokens)...", flush=True)

        for l_idx in range(cfg.num_hidden_layers):
            tl = time.perf_counter()
            pfx = f"layers.{l_idx}"

            # 1) input_layernorm -> attention_conv.prepare (exact q_proj/k_proj/v_proj input!)
            x_norm = _rmsnorm(cur, sd[f"{pfx}.input_layernorm.weight"])  # [W, blk, H]
            ac_base = sd[f"{pfx}.attention_conv.base_kernel"].float()  # [2, K, H]
            ac_proj = sd[f"{pfx}.attention_conv.kernel_projection.weight"].float()
            ac_dyn = (x_norm @ ac_proj.T).view(num_win, blk, 2, cfg.conv_kernel_size, cfg.hidden_size // cfg.conv_group_size)
            q_in = _grouped_dynamic_convolve(x_norm, ac_dyn[..., 0, :, :].contiguous(), ac_base[0], cfg.conv_group_size)
            ac_finish_dyn = ac_dyn[..., 1, :, :].contiguous()
            del x_norm, ac_dyn

            q_flat = q_in.reshape(-1, cfg.hidden_size)
            h_q = ((q_flat.T @ q_flat).double() / len(q_flat)).float()
            prep_q = gptq_prep_fast(h_q, act_order=True, damp=damp)
            h_kv = (((q_flat.T @ q_flat).double() + h_ctx_sum) / (len(q_flat) + n_ctx)).float()
            prep_kv = gptq_prep_fast(h_kv, act_order=True, damp=damp)
            del h_q, h_kv, q_flat

            qq = gptq_search_fast(sd[f"{pfx}.self_attn.q_proj.weight"].float(), prep_q, block=128, num_threads=num_threads)
            qk = gptq_search_fast(sd[f"{pfx}.self_attn.k_proj.weight"].float(), prep_kv, block=128, num_threads=num_threads)
            qv = gptq_search_fast(sd[f"{pfx}.self_attn.v_proj.weight"].float(), prep_kv, block=128, num_threads=num_threads)
            out_tensors[f"{pfx}.self_attn.q_proj.weight"] = qq.to(torch.bfloat16).contiguous()
            out_tensors[f"{pfx}.self_attn.k_proj.weight"] = qk.to(torch.bfloat16).contiguous()
            out_tensors[f"{pfx}.self_attn.v_proj.weight"] = qv.to(torch.bfloat16).contiguous()
            del prep_q, prep_kv

            # 2) Exact non-causal DFlash2Attention in chunks -> true pre-o_proj activations!
            qn_w = sd[f"{pfx}.self_attn.q_norm.weight"].float()
            kn_w = sd[f"{pfx}.self_attn.k_norm.weight"].float()
            o_in_chunks = []
            batch_w = 32
            for w0 in range(0, num_win, batch_w):
                w1 = min(num_win, w0 + batch_w)
                qi = q_in[w0:w1]  # [B, blk, H]
                ci = win_ctx[w0:w1].float()  # [B, ctx_len, H]
                bsz = w1 - w0
                q_t = _rmsnorm((qi @ qq.T).view(bsz, blk, cfg.num_attention_heads, cfg.head_dim), qn_w).transpose(1, 2)
                k_all = torch.cat([ci @ qk.T, qi @ qk.T], dim=1)
                v_all = torch.cat([ci @ qv.T, qi @ qv.T], dim=1)
                k_t = _rmsnorm(k_all.view(bsz, ctx_len + blk, cfg.num_key_value_heads, cfg.head_dim), kn_w).transpose(1, 2)
                v_t = v_all.view(bsz, ctx_len + blk, cfg.num_key_value_heads, cfg.head_dim).transpose(1, 2)
                q_t = q_t * cos_q + rotate_half(q_t) * sin_q
                k_t = k_t * cos_k + rotate_half(k_t) * sin_k
                k_t = k_t.repeat_interleave(groups, dim=1)
                v_t = v_t.repeat_interleave(groups, dim=1)
                probs = torch.softmax(torch.matmul(q_t, k_t.transpose(-1, -2)) * scale, dim=-1)
                o_in_chunks.append(torch.matmul(probs, v_t).transpose(1, 2).reshape(bsz, blk, -1).contiguous())
            o_in = torch.cat(o_in_chunks, dim=0)  # [W, blk, 4096]
            del o_in_chunks, q_in, qq, qk, qv

            o_flat = o_in.reshape(-1, o_in.shape[-1])
            h_o = ((o_flat.T @ o_flat).double() / len(o_flat)).float()
            prep_o = gptq_prep_fast(h_o, act_order=True, damp=o_damp)
            del h_o, o_flat
            qo = gptq_search_fast(sd[f"{pfx}.self_attn.o_proj.weight"].float(), prep_o, block=128, num_threads=num_threads)
            out_tensors[f"{pfx}.self_attn.o_proj.weight"] = qo.to(torch.bfloat16).contiguous()
            del prep_o

            # 3) attention_conv.finish + residual -> post_attention_layernorm -> mlp_conv.prepare
            attn_out = _grouped_dynamic_convolve(o_in @ qo.T, ac_finish_dyn, ac_base[1], cfg.conv_group_size)
            del o_in, qo, ac_finish_dyn
            post_attn = cur.float() + attn_out
            del attn_out

            m_norm = _rmsnorm(post_attn, sd[f"{pfx}.post_attention_layernorm.weight"])
            mc_base = sd[f"{pfx}.mlp_conv.base_kernel"].float()
            mc_proj = sd[f"{pfx}.mlp_conv.kernel_projection.weight"].float()
            mc_dyn = (m_norm @ mc_proj.T).view(num_win, blk, 2, cfg.conv_kernel_size, cfg.hidden_size // cfg.conv_group_size)
            m_in = _grouped_dynamic_convolve(m_norm, mc_dyn[..., 0, :, :].contiguous(), mc_base[0], cfg.conv_group_size)
            mc_finish_dyn = mc_dyn[..., 1, :, :].contiguous()
            del m_norm, mc_dyn

            m_flat = m_in.reshape(-1, cfg.hidden_size)
            h_m = ((m_flat.T @ m_flat).double() / len(m_flat)).float()
            prep_m = gptq_prep_fast(h_m, act_order=True, damp=damp)
            del h_m, m_flat

            qg = gptq_search_fast(sd[f"{pfx}.mlp.gate_proj.weight"].float(), prep_m, block=128, num_threads=num_threads)
            qu = gptq_search_fast(sd[f"{pfx}.mlp.up_proj.weight"].float(), prep_m, block=128, num_threads=num_threads)
            out_tensors[f"{pfx}.mlp.gate_proj.weight"] = qg.to(torch.bfloat16).contiguous()
            out_tensors[f"{pfx}.mlp.up_proj.weight"] = qu.to(torch.bfloat16).contiguous()
            del prep_m

            # 4) Exact SwiGLU intermediate -> down_proj GPTQ -> mlp_conv.finish + residual
            inter = torch.nn.functional.silu(m_in @ qg.T) * (m_in @ qu.T)
            del m_in, qg, qu
            qd = gptq_search_blockdiag(
                sd[f"{pfx}.mlp.down_proj.weight"].float(),
                inter.reshape(-1, inter.shape[-1]),
                num_groups=down_groups,
                block=128,
                damp=down_damp,
                num_threads=num_threads,
            )
            out_tensors[f"{pfx}.mlp.down_proj.weight"] = qd.to(torch.bfloat16).contiguous()
            mlp_out = _grouped_dynamic_convolve(inter @ qd.T, mc_finish_dyn, mc_base[1], cfg.conv_group_size)
            cur = (post_attn + mlp_out).to(torch.bfloat16).contiguous()
            del inter, qd, mc_finish_dyn, post_attn, mlp_out
            print(f"[dflash2 layer {l_idx}/{cfg.num_hidden_layers}] EXACT BFP4-GPTQ done in {time.perf_counter()-tl:.2f}s", flush=True)

        # Copy all untouched BF16 tensors (norms, dynamic conv, selector codebooks/proj) verbatim
        for k in all_keys:
            if k not in out_tensors:
                out_tensors[k] = sd[k].contiguous()
        save_file(out_tensors, str(out_dir / "model.safetensors"))
        print(f"[dflash2] Saved EXACT BFP4-GPTQ assistant ({len(out_tensors)} tensors) in {time.perf_counter()-t0:.1f}s -> {out_dir}", flush=True)
    finally:
        sd.close()


def _quantize_lm_head_bfp4(
    state_dict,
    model_args: MuseGlimmerModelArgs,
    hiddens_cpu: list[torch.Tensor],
    out_dir: Path,
    *,
    damp: float = 0.15,
    num_threads: int = 12,
):
    """BFP4-GPTQ quantize lm_head.weight [202048, 6656] into standalone lm_head-bfp4-gptq.safetensors.

    Leaves the BF16 lm_head.weight shard in model.safetensors.index.json untouched so
    --lm-head-dtype bfp8 and --lm-head-cpu-rescore keep exact BF16 precision.
    """
    t0 = time.perf_counter()
    fpath = out_dir / "lm_head-bfp4-gptq.safetensors"
    if fpath.is_file():
        print(f"[lm_head] cached at {fpath.name}", flush=True)
        return
    norm_w = state_dict["model.language_model.norm.weight"].float()  # uncentered final RMSNorm
    h_final = torch.zeros(model_args.hidden_size, model_args.hidden_size, dtype=torch.float64)
    n_tok = 0
    for h_cpu in hiddens_cpu:
        hf = h_cpu[0, 0].float()
        xf = hf * torch.rsqrt(hf.square().mean(dim=-1, keepdim=True) + model_args.rms_norm_eps) * norm_w
        h_final += (xf.T @ xf).double()
        n_tok += len(xf)
    h_final = (h_final / max(n_tok, 1)).float()
    prep = gptq_prep_fast(h_final, act_order=True, damp=damp)
    del h_final

    # Process lm_head in 40960-row chunks (~1.08 GB FP32 peak) so RAM stays low on CT104
    vocab = int(model_args.vocab_size)
    chunk_rows = 40960  # multiple of 16 for Tensix BFP4
    q_parts = []
    for r0 in range(0, vocab, chunk_rows):
        r1 = min(vocab, r0 + chunk_rows)
        row_ids = torch.arange(r0, r1, dtype=torch.long)
        w_chunk = state_dict.get_tensor_rows("lm_head.weight", row_ids).float()
        q_chunk = gptq_search_fast(w_chunk, prep, block=128, num_threads=num_threads)
        q_parts.append(q_chunk.to(torch.bfloat16).contiguous())
        del w_chunk, q_chunk
    q_all = torch.cat(q_parts, dim=0).contiguous()
    del q_parts, prep
    save_file({"lm_head.weight": q_all}, str(fpath))
    print(f"[lm_head] Saved BFP4-GPTQ lm_head {tuple(q_all.shape)} in {time.perf_counter()-t0:.1f}s -> {fpath}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("gptq", "exp-search"), default="gptq")
    parser.add_argument("--quantize-attn", action="store_true", help="Also BFP4-GPTQ all 52 target attention projections")
    parser.add_argument("--quantize-lm-head", action="store_true", help="Also BFP4-GPTQ lm_head into lm_head-bfp4-gptq.safetensors")
    parser.add_argument("--assistant-path", type=Path, default=None, help="Optional BF16 DFlash2 assistant path to BFP4-GPTQ using quantized target taps")
    parser.add_argument("--assistant-out-dir", type=Path, default=None, help="Output dir for BFP4-GPTQ DFlash2 assistant")
    parser.add_argument("--calib-dir", type=Path, default=None, help="Optional dir with wikitext2_train.txt and ultrachat_sft.txt")
    parser.add_argument("--calib-tokens", type=int, default=16384, help="Total calibration tokens (multiple of 2048)")
    parser.add_argument("--chunk-len", type=int, default=2048)
    parser.add_argument("--down-groups", type=int, default=2, help="Block-diagonal groups for down_proj (19968 cols)")
    parser.add_argument("--damp", type=float, default=0.15)
    parser.add_argument("--down-damp", type=float, default=0.25)
    parser.add_argument("--attn-damp", type=float, default=0.20)
    parser.add_argument("--o-damp", type=float, default=0.12)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--max-layers", type=int, default=None, help="Limit layers for quick testing")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    verify_cpp_parity()
    if args.verify_only:
        return

    model_args = MuseGlimmerModelArgs.from_hf_path(args.model_path)
    state_dict = MuseGlimmerModelArgs.load_state_dict(args.model_path)
    num_layers = args.max_layers or model_args.num_hidden_layers
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "exp-search":
        t_all = time.perf_counter()
        layer_files = {}
        for layer_idx in range(num_layers):
            fname = f"mlp-bfp4-exp-layer-{layer_idx:02d}.safetensors"
            fpath = args.out_dir / fname
            layer_files[layer_idx] = fname
            if fpath.is_file():
                print(f"[layer {layer_idx:02d}] cached at {fname}", flush=True)
                continue
            t0 = time.perf_counter()
            out_tensors = {}
            for proj in ("gate_proj", "up_proj", "down_proj"):
                key = f"model.language_model.layers.{layer_idx}.mlp.{proj}.weight"
                w = state_dict[key].float()
                q = exp_search_fast(w, num_threads=args.threads)
                out_tensors[key] = q.to(torch.bfloat16).contiguous()
            save_file(out_tensors, str(fpath))
            print(f"[layer {layer_idx:02d}/{num_layers}] exp-search saved in {time.perf_counter()-t0:.2f}s", flush=True)
        if num_layers == model_args.num_hidden_layers:
            write_hf_overlay_directory(args.model_path, args.out_dir, layer_files, num_layers)
        print(f"Done exp-search in {time.perf_counter()-t_all:.1f}s -> {args.out_dir}", flush=True)
        return

    # Sequential layer-by-layer BF16 p150a forward + BFP4-GPTQ over full-rank multi-chunk corpus
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_path))
    seq_len = int(args.chunk_len)
    assert seq_len % 64 == 0, "chunk_len must be a multiple of 64"
    num_chunks = max(1, (args.calib_tokens + seq_len - 1) // seq_len)
    calib_chunks = build_calibration_chunks(tokenizer, num_chunks=num_chunks, chunk_len=seq_len, calib_dir=args.calib_dir)
    print(f"Prepared {num_chunks} calibration chunks x {seq_len} tokens = {num_chunks * seq_len} total tokens (calib_dir={args.calib_dir})", flush=True)

    dev = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), trace_region_size=0)
    t_all = time.perf_counter()
    try:
        rope_prefill, _ = create_rope_caches(dev, model_args, seq_len)
        ck_lofi = ttnn.init_device_compute_kernel_config(
            dev.arch(),
            math_fidelity=ttnn.MathFidelity.LoFi,
            math_approx_mode=False,
            fp32_dest_acc_en=False,
            packer_l1_acc=True,
        )

        # Keep hidden states of each chunk in host BF16 (~27 MB/chunk -> 108 MB for 4 chunks)
        hiddens_cpu: list[torch.Tensor] = []
        for calib_ids in calib_chunks:
            emb = state_dict.get_tensor_rows("model.language_model.embed_tokens.weight", calib_ids.reshape(-1)).float()
            emb *= torch.rsqrt(emb.square().mean(dim=-1, keepdim=True) + model_args.rms_norm_eps)
            hiddens_cpu.append(emb.to(torch.bfloat16).reshape(1, 1, seq_len, model_args.hidden_size).contiguous())

        layer_files = {}
        tap_layer_set = {1, 13, 25, 37, 49} if args.assistant_path else set()
        tap_hiddens_cpu: dict[int, list[torch.Tensor]] = {}
        ck_hifi2 = ttnn.init_device_compute_kernel_config(
            dev.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=False,
            packer_l1_acc=True,
        )
        for layer_idx in range(num_layers):
            t_layer = time.perf_counter()
            fname = (
                f"all-bfp4-gptq-layer-{layer_idx:02d}.safetensors"
                if args.quantize_attn
                else f"mlp-bfp4-gptq-layer-{layer_idx:02d}.safetensors"
            )
            fpath = args.out_dir / fname
            layer_files[layer_idx] = fname

            layer_state = substate(state_dict, f"model.language_model.layers.{layer_idx}")
            in_ln = RMSNorm(dev, model_args.hidden_size, substate(layer_state, "input_layernorm"), model_args.rms_norm_eps, centered=True)
            post_attn_ln = RMSNorm(dev, model_args.hidden_size, substate(layer_state, "post_attention_layernorm"), model_args.post_norm_eps, centered=True)
            pre_ffn_ln = RMSNorm(dev, model_args.hidden_size, substate(layer_state, "pre_feedforward_layernorm"), model_args.rms_norm_eps, centered=True)
            post_ffn_ln = RMSNorm(dev, model_args.hidden_size, substate(layer_state, "post_feedforward_layernorm"), model_args.post_norm_eps, centered=True)

            layer_type = model_args.layer_types[layer_idx]
            cos, sin = rope_prefill[layer_type] if layer_type in rope_prefill else (None, None)
            attn_cfg = MuseGlimmerAttentionConfig(model_args, layer_idx)
            attn_cfg.device = dev

            k_q = f"model.language_model.layers.{layer_idx}.self_attn.q_proj.weight"
            k_k = f"model.language_model.layers.{layer_idx}.self_attn.k_proj.weight"
            k_v = f"model.language_model.layers.{layer_idx}.self_attn.v_proj.weight"
            k_ag = f"model.language_model.layers.{layer_idx}.self_attn.gate_proj.weight"
            k_o = f"model.language_model.layers.{layer_idx}.self_attn.o_proj.weight"
            k_gate = f"model.language_model.layers.{layer_idx}.mlp.gate_proj.weight"
            k_up = f"model.language_model.layers.{layer_idx}.mlp.up_proj.weight"
            k_down = f"model.language_model.layers.{layer_idx}.mlp.down_proj.weight"

            saved_dict = load_file(str(fpath)) if fpath.is_file() else None
            attn_out_tensors: dict[str, torch.Tensor] = {}

            if args.quantize_attn:
                from muse_glimmer.tt.attention.operations import (
                    apply_per_head_norm,
                    apply_rope,
                    concat_heads,
                    split_qkv_heads_prefill,
                )

                # 1. Capture normalized attention input across all chunks
                attn_in_cpu: list[torch.Tensor] = []
                for h_cpu in hiddens_cpu:
                    h_tt = ttnn.from_torch(h_cpu, device=dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                    normed = in_ln.forward(h_tt)
                    attn_in_cpu.append(ttnn.to_torch(normed)[0, 0].to(torch.bfloat16).contiguous())
                    h_tt.deallocate(True)
                    normed.deallocate(True)

                if saved_dict is not None:
                    qq_bf16 = saved_dict[k_q]
                    qk_bf16 = saved_dict[k_k]
                    qv_bf16 = saved_dict[k_v]
                    qag_bf16 = saved_dict[k_ag]
                    qo_bf16 = saved_dict[k_o]
                else:
                    h_att = torch.zeros(model_args.hidden_size, model_args.hidden_size, dtype=torch.float64)
                    n_tok = 0
                    for xa in attn_in_cpu:
                        xaf = xa.float()
                        h_att += (xaf.T @ xaf).double()
                        n_tok += len(xaf)
                    h_att = (h_att / max(n_tok, 1)).float()
                    prep_att = gptq_prep_fast(h_att, act_order=True, damp=args.attn_damp)
                    del h_att

                    qq_bf16 = gptq_search_fast(state_dict[k_q].float(), prep_att, block=128, num_threads=args.threads).to(torch.bfloat16).contiguous()
                    qk_bf16 = gptq_search_fast(state_dict[k_k].float(), prep_att, block=128, num_threads=args.threads).to(torch.bfloat16).contiguous()
                    qv_bf16 = gptq_search_fast(state_dict[k_v].float(), prep_att, block=128, num_threads=args.threads).to(torch.bfloat16).contiguous()
                    qag_bf16 = gptq_search_fast(state_dict[k_ag].float(), prep_att, block=128, num_threads=args.threads).to(torch.bfloat16).contiguous()
                    del prep_att
                    attn_out_tensors.update({k_q: qq_bf16, k_k: qk_bf16, k_v: qv_bf16, k_ag: qag_bf16})

                # 2. Forward quantized Q/K/V/Gate + SDPA + sigmoid gate on p150a to get exact o_proj inputs!
                wqkv_host = torch.cat([qq_bf16.T, qk_bf16.T, qv_bf16.T], dim=-1).unsqueeze(0).unsqueeze(0).contiguous()
                wqkv_tt = ttnn.from_torch(wqkv_host, device=dev, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                wag_tt = ttnn.from_torch(qag_bf16.T.unsqueeze(0).unsqueeze(0).contiguous(), device=dev, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                del wqkv_host

                o_in_cpu: list[torch.Tensor] = []
                for xa in attn_in_cpu:
                    xa_tt = ttnn.from_torch(xa.reshape(1, 1, seq_len, -1).contiguous(), device=dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                    qkv_tt = ttnn.linear(xa_tt, wqkv_tt, compute_kernel_config=ck_hifi2)
                    g_tt = ttnn.linear(xa_tt, wag_tt, compute_kernel_config=ck_hifi2)
                    xa_tt.deallocate(True)
                    q_t, k_t, v_t = split_qkv_heads_prefill(qkv_tt, attn_cfg)
                    qkv_tt.deallocate(True)
                    q_t = apply_per_head_norm(q_t, None, attn_cfg.rms_norm_eps, with_scale=False)
                    k_t = apply_per_head_norm(k_t, None, attn_cfg.rms_norm_eps, with_scale=False)
                    if attn_cfg.has_rope:
                        q_t = apply_rope(q_t, cos, sin)
                        k_t = apply_rope(k_t, cos, sin)
                    sdpa_t = ttnn.transformer.scaled_dot_product_attention(
                        q_t,
                        k_t,
                        v_t,
                        is_causal=True,
                        scale=attn_cfg.attention_scale,
                        sliding_window_size=attn_cfg.sliding_window if attn_cfg.is_sliding else None,
                    )
                    for t in (q_t, k_t, v_t):
                        t.deallocate(True)
                    cat_t = concat_heads(sdpa_t, is_decode_mode=False)
                    sdpa_t.deallocate(True)
                    gated_t = ttnn.multiply(cat_t, g_tt, input_tensor_b_activations=[ttnn.UnaryOpType.SIGMOID])
                    cat_t.deallocate(True)
                    g_tt.deallocate(True)
                    o_in_cpu.append(ttnn.to_torch(gated_t)[0, 0].to(torch.bfloat16).contiguous())
                    gated_t.deallocate(True)
                wqkv_tt.deallocate(True)
                wag_tt.deallocate(True)
                del attn_in_cpu

                if saved_dict is None:
                    h_o = torch.zeros(o_in_cpu[0].shape[-1], o_in_cpu[0].shape[-1], dtype=torch.float64)
                    n_tok = 0
                    for xo in o_in_cpu:
                        xof = xo.float()
                        h_o += (xof.T @ xof).double()
                        n_tok += len(xof)
                    h_o = (h_o / max(n_tok, 1)).float()
                    prep_o = gptq_prep_fast(h_o, act_order=True, damp=args.o_damp)
                    del h_o
                    qo_bf16 = gptq_search_fast(state_dict[k_o].float(), prep_o, block=128, num_threads=args.threads).to(torch.bfloat16).contiguous()
                    del prep_o
                    attn_out_tensors[k_o] = qo_bf16

                wo_tt = ttnn.from_torch(qo_bf16.T.unsqueeze(0).unsqueeze(0).contiguous(), device=dev, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                post_attn_cpu: list[torch.Tensor] = []
                mlp_in_cpu: list[torch.Tensor] = []
                for h_cpu, xo in zip(hiddens_cpu, o_in_cpu):
                    h_tt = ttnn.from_torch(h_cpu, device=dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                    xo_tt = ttnn.from_torch(xo.reshape(1, 1, seq_len, -1).contiguous(), device=dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                    attn_out = ttnn.linear(xo_tt, wo_tt, compute_kernel_config=ck_hifi2)
                    xo_tt.deallocate(True)
                    attn_out = post_attn_ln.forward(attn_out)
                    post_tt = ttnn.add(h_tt, attn_out)
                    h_tt.deallocate(True)
                    attn_out.deallocate(True)
                    mlp_in_tt = pre_ffn_ln.forward(post_tt)
                    post_attn_cpu.append(ttnn.to_torch(post_tt).to(torch.bfloat16).contiguous())
                    mlp_in_cpu.append(ttnn.to_torch(mlp_in_tt)[0, 0].to(torch.bfloat16).contiguous())
                    post_tt.deallocate(True)
                    mlp_in_tt.deallocate(True)
                wo_tt.deallocate(True)
                del o_in_cpu
                for t in (in_ln.weight, post_attn_ln.weight, pre_ffn_ln.weight):
                    ttnn.deallocate(t)
            else:
                # Exact BF16 attention on p150a (create_kv_cache=False -> pure causal SDPA)
                attn = MuseGlimmerAttention(
                    dev,
                    attn_cfg,
                    substate(layer_state, "self_attn"),
                    tensor_cache_path=None,
                    max_seq_len=seq_len,
                    create_kv_cache=False,
                    weight_dtype=ttnn.bfloat16,
                )
                post_attn_cpu = []
                mlp_in_cpu = []
                for h_cpu in hiddens_cpu:
                    h_tt = ttnn.from_torch(h_cpu, device=dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                    normed = in_ln.forward(h_tt)
                    attn_out = attn(normed, (cos, sin) if cos is not None else None, is_decode=False, kv_cache=None)
                    normed.deallocate(True)
                    attn_out = post_attn_ln.forward(attn_out)
                    post_tt = ttnn.add(h_tt, attn_out)
                    h_tt.deallocate(True)
                    attn_out.deallocate(True)
                    mlp_in_tt = pre_ffn_ln.forward(post_tt)
                    post_attn_cpu.append(ttnn.to_torch(post_tt).to(torch.bfloat16).contiguous())
                    mlp_in_cpu.append(ttnn.to_torch(mlp_in_tt)[0, 0].to(torch.bfloat16).contiguous())
                    post_tt.deallocate(True)
                    mlp_in_tt.deallocate(True)

                for t in (attn.weights.wqkv, attn.weights.gate_proj, attn.weights.o_proj, attn.page_table, in_ln.weight, post_attn_ln.weight, pre_ffn_ln.weight):
                    ttnn.deallocate(t)

            if saved_dict is not None:
                qg_bf16 = saved_dict[k_gate]
                qu_bf16 = saved_dict[k_up]
                qd_bf16 = saved_dict[k_down]
                tag = "cached"
            else:
                h_gu = torch.zeros(model_args.hidden_size, model_args.hidden_size, dtype=torch.float64)
                n_total = 0
                for xm in mlp_in_cpu:
                    xmf = xm.float()
                    h_gu += (xmf.T @ xmf).double()
                    n_total += len(xmf)
                h_gu = (h_gu / max(n_total, 1)).float()
                prep_gu = gptq_prep_fast(h_gu, act_order=True, damp=args.damp)
                del h_gu

                wg_f = state_dict[k_gate].float()
                wu_f = state_dict[k_up].float()
                qg_f = gptq_search_fast(wg_f, prep_gu, block=128, num_threads=args.threads)
                qu_f = gptq_search_fast(wu_f, prep_gu, block=128, num_threads=args.threads)
                del wg_f, wu_f, prep_gu
                qg_bf16 = qg_f.to(torch.bfloat16).contiguous()
                qu_bf16 = qu_f.to(torch.bfloat16).contiguous()
                del qg_f, qu_f

                # Compute true post-quantization down_proj inputs across all chunks on p150a
                wg_tt = ttnn.from_torch(qg_bf16.T.unsqueeze(0).unsqueeze(0).contiguous(), device=dev, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                wu_tt = ttnn.from_torch(qu_bf16.T.unsqueeze(0).unsqueeze(0).contiguous(), device=dev, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                down_in_list: list[torch.Tensor] = []
                for xm in mlp_in_cpu:
                    xm_tt = ttnn.from_torch(xm.reshape(1, 1, seq_len, -1).contiguous(), device=dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                    g_out = ttnn.linear(xm_tt, wg_tt, compute_kernel_config=ck_lofi)
                    u_out = ttnn.linear(xm_tt, wu_tt, compute_kernel_config=ck_lofi)
                    inter_tt = ttnn.multiply(g_out, u_out, input_tensor_a_activations=[ttnn.UnaryOpType.SILU])
                    down_in_list.append(ttnn.to_torch(inter_tt)[0, 0].to(torch.bfloat16).contiguous())
                    for t in (xm_tt, g_out, u_out, inter_tt):
                        t.deallocate(True)
                wg_tt.deallocate(True)
                wu_tt.deallocate(True)

                x_down_all = torch.cat(down_in_list, dim=0)
                wd_f = state_dict[k_down].float()
                qd_f = gptq_search_blockdiag(
                    wd_f,
                    x_down_all,
                    num_groups=args.down_groups,
                    block=128,
                    damp=args.down_damp,
                    num_threads=args.threads,
                )
                del wd_f, x_down_all
                qd_bf16 = qd_f.to(torch.bfloat16).contiguous()
                del qd_f
                save_payload = {**attn_out_tensors, k_gate: qg_bf16, k_up: qu_bf16, k_down: qd_bf16}
                save_file(save_payload, str(fpath))

                # Advance hidden states using down_in_list + qd_bf16
                wd_tt = ttnn.from_torch(qd_bf16.T.unsqueeze(0).unsqueeze(0).contiguous(), device=dev, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                new_hiddens = []
                for post_cpu, din in zip(post_attn_cpu, down_in_list):
                    din_tt = ttnn.from_torch(din.reshape(1, 1, seq_len, -1).contiguous(), device=dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                    ffn_out = ttnn.linear(din_tt, wd_tt, compute_kernel_config=ck_lofi)
                    din_tt.deallocate(True)
                    ffn_out = post_ffn_ln.forward(ffn_out)
                    res_tt = ttnn.from_torch(post_cpu, device=dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                    nxt_tt = ttnn.add(res_tt, ffn_out)
                    new_hiddens.append(ttnn.to_torch(nxt_tt).to(torch.bfloat16).contiguous())
                    for t in (ffn_out, res_tt, nxt_tt):
                        t.deallocate(True)
                wd_tt.deallocate(True)
                post_ffn_ln.weight.deallocate(True)
                hiddens_cpu = new_hiddens
                if layer_idx in tap_layer_set:
                    tap_hiddens_cpu[layer_idx] = [t.clone() for t in hiddens_cpu]
                print(
                    f"[layer {layer_idx:02d}/{num_layers}] {'ALL-BFP4' if args.quantize_attn else 'MLP-BFP4'} GPTQ done in {time.perf_counter()-t_layer:.2f}s "
                    f"(elapsed {(time.perf_counter()-t_all)/60:.1f}m)",
                    flush=True,
                )
                continue

            # Cached path: forward through quantized MLP
            wg_tt = ttnn.from_torch(qg_bf16.T.unsqueeze(0).unsqueeze(0).contiguous(), device=dev, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            wu_tt = ttnn.from_torch(qu_bf16.T.unsqueeze(0).unsqueeze(0).contiguous(), device=dev, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            wd_tt = ttnn.from_torch(qd_bf16.T.unsqueeze(0).unsqueeze(0).contiguous(), device=dev, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            new_hiddens = []
            for post_cpu, xm in zip(post_attn_cpu, mlp_in_cpu):
                xm_tt = ttnn.from_torch(xm.reshape(1, 1, seq_len, -1).contiguous(), device=dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                g_out = ttnn.linear(xm_tt, wg_tt, compute_kernel_config=ck_lofi)
                u_out = ttnn.linear(xm_tt, wu_tt, compute_kernel_config=ck_lofi)
                inter_tt = ttnn.multiply(g_out, u_out, input_tensor_a_activations=[ttnn.UnaryOpType.SILU])
                ffn_out = ttnn.linear(inter_tt, wd_tt, compute_kernel_config=ck_lofi)
                ffn_out = post_ffn_ln.forward(ffn_out)
                res_tt = ttnn.from_torch(post_cpu, device=dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                nxt_tt = ttnn.add(res_tt, ffn_out)
                new_hiddens.append(ttnn.to_torch(nxt_tt).to(torch.bfloat16).contiguous())
                for t in (xm_tt, g_out, u_out, inter_tt, ffn_out, res_tt, nxt_tt):
                    t.deallocate(True)
            for t in (wg_tt, wu_tt, wd_tt, post_ffn_ln.weight):
                t.deallocate(True)
            hiddens_cpu = new_hiddens
            if layer_idx in tap_layer_set:
                tap_hiddens_cpu[layer_idx] = [t.clone() for t in hiddens_cpu]
            print(f"[layer {layer_idx:02d}/{num_layers}] {tag} forwarded in {time.perf_counter()-t_layer:.2f}s", flush=True)

        if num_layers == model_args.num_hidden_layers:
            write_hf_overlay_directory(
                args.model_path,
                args.out_dir,
                layer_files,
                num_layers,
                quantize_attn=args.quantize_attn,
            )
        print(f"ALL {num_layers} LAYERS BFP4-GPTQ COMPLETE in {(time.perf_counter()-t_all)/60:.1f}m -> {args.out_dir}", flush=True)
    finally:
        ttnn.close_mesh_device(dev)

    if args.quantize_lm_head and num_layers == model_args.num_hidden_layers:
        _quantize_lm_head_bfp4(
            state_dict,
            model_args,
            hiddens_cpu,
            args.out_dir,
            damp=args.damp,
            num_threads=args.threads,
        )

    if args.assistant_path and args.assistant_out_dir and len(tap_hiddens_cpu) == 5:
        _quantize_dflash2_assistant(
            args.assistant_path,
            args.assistant_out_dir,
            tap_hiddens_cpu,
            calib_chunks,
            state_dict,
            model_args.rms_norm_eps,
            damp=args.damp,
            o_damp=args.o_damp,
            down_damp=args.down_damp,
            down_groups=args.down_groups,
            num_threads=args.threads,
        )


if __name__ == "__main__":
    main()
