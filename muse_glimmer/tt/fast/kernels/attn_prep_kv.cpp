// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Single-dispatch fused target decode Attention Prep + Paged/Tree KV Cache Update for Blackhole p150a:
// Merges QKV split + unweighted Q/K RMSNorm + optional half-split RoPE + Q permute + hardware
// BF16/BFP8/BFP4 KV packing + L1-first paged/ring/tree KV cache writes into ONE kernel.
//
// Modes (compile-time `tree_mode`):
//   0 = linear packed update (`real_p` consecutive rows starting at `meta[0]`) on 36 cores
//   1 = 32-row tree verification (`real_p == 32`):
//         - When `tree_parallel == 1` (100 cores = 32 Q + 4 K/V parents + 64 branch workers):
//           each parent K/V core promotes any previous winning branch, snapshots canonical page `cp0`
//           into L1, signals its 16 dedicated branch workers to fetch `src + cp0 + meta` over on-chip L1
//           NoC and write their 16 private scratch branches in parallel while the parent updates `cp0/cp1`.
//         - When `tree_parallel == 0` (small grids): serial fallback on the 4 K/V cores.
//   2 = promote-only (`winner >= 16` canonicalization on generation exit; skips Q/qg/TRISC work)
//   3 = multi-slot batched scatter (`real_p` independent users: row `r` -> `phys_page=meta[2*r]`, `slot=meta[2*r+1]`)
//
// Formats (`k_fmt`, `v_fmt`): 0 = BF16 (2048B), 1 = BFP8 (1088B), 2 = BFP4 (576B).

#include <cstdint>
#include "read_vc.hpp"
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "api/dataflow/dataflow_api.h"
#else
#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/pack.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#endif

namespace {
constexpr uint32_t num_q_heads = get_named_compile_time_arg_val("num_q_heads");
constexpr uint32_t num_kv_heads = get_named_compile_time_arg_val("num_kv_heads");
constexpr uint32_t wt = get_named_compile_time_arg_val("wt");
constexpr uint32_t half_wt = wt / 2;
constexpr uint32_t has_rope = get_named_compile_time_arg_val("has_rope");
constexpr uint32_t grid_width = get_named_compile_time_arg_val("grid_width");
constexpr uint32_t inv_hd_bits = get_named_compile_time_arg_val("inv_hd_bits");
constexpr uint32_t eps_bits = get_named_compile_time_arg_val("eps_bits");
constexpr uint32_t real_p = get_named_compile_time_arg_val("real_p");
constexpr uint32_t k_fmt = get_named_compile_time_arg_val("k_fmt");
constexpr uint32_t v_fmt = get_named_compile_time_arg_val("v_fmt");
constexpr uint32_t ring_pages = get_named_compile_time_arg_val("ring_pages");
constexpr uint32_t scratch_base = get_named_compile_time_arg_val("scratch_base");
constexpr uint32_t tree_mode = get_named_compile_time_arg_val("tree_mode");          // 0=linear, 1=tree, 2=promote_only
constexpr uint32_t tree_parallel = get_named_compile_time_arg_val("tree_parallel");  // 1=100-core branch fanout
constexpr uint32_t q_head_major = get_named_compile_time_arg_val("q_head_major");    // 1=[1,H,32,D] contiguous
constexpr uint32_t emit_cand_kv = get_named_compile_time_arg_val("emit_cand_kv");    // 1=also write k_cand/v_cand

constexpr uint32_t cb_in = 0;          // [wt]   BF16: head input tiles from qg
constexpr uint32_t cb_cos = 1;         // [wt]   BF16: cos tiles
constexpr uint32_t cb_sin = 2;         // [wt]   BF16: sin tiles
constexpr uint32_t cb_scaler = 3;      // [1]    BF16: 1.0f tile for REDUCE_ROW
constexpr uint32_t cb_sq = 4;          // [1]    FP32: sum of squares across wt tiles
constexpr uint32_t cb_inv = 5;         // [1]    BF16: inv_rms in col 0
constexpr uint32_t cb_norm = 6;        // [wt]   BF16: RMS-normalized head tiles
constexpr uint32_t cb_kv_scratch = 7;  // [9]    raw: meta[1] + work_a[4] + work_b[4]
constexpr uint32_t cb_canon = 8;       // [2*wt] raw: full cp0 snapshot across all wt width tiles
constexpr uint32_t cb_out_q = 16;      // [wt]   BF16: Q output tiles
constexpr uint32_t cb_out_k = 17;      // [wt]   k_cache.dtype: packed K tiles
constexpr uint32_t cb_out_v = 18;      // [wt]   v_cache.dtype: packed V tiles

#if defined(COMPILE_FOR_BRISC)
constexpr uint32_t fmt_tile_bytes(uint32_t fmt) {
    return (fmt == 0) ? 2048u : ((fmt == 1) ? 1088u : 576u);
}

FORCE_INLINE uint32_t canon_page(uint32_t logical_page) {
    if constexpr (ring_pages != 0) {
        return logical_page & (ring_pages - 1u);
    }
    return logical_page;
}

FORCE_INLINE uint32_t cache_tile_id(uint32_t phys_page, uint32_t head, uint32_t half_idx, uint32_t w) {
    return ((phys_page * num_kv_heads + head) * 2u + half_idx) * wt + w;
}

FORCE_INLINE void copy_words_l1(uint32_t dst, uint32_t src, uint32_t n_words) {
    uint32_t* d = reinterpret_cast<uint32_t*>(dst);
    const uint32_t* s = reinterpret_cast<const uint32_t*>(src);
    uint32_t i = 0;
    for (; i + 4u <= n_words; i += 4u) {
        const uint32_t a = s[i];
        const uint32_t b = s[i + 1u];
        const uint32_t c = s[i + 2u];
        const uint32_t e = s[i + 3u];
        d[i] = a;
        d[i + 1u] = b;
        d[i + 2u] = c;
        d[i + 3u] = e;
    }
    for (; i < n_words; ++i) {
        d[i] = s[i];
    }
}

FORCE_INLINE void zero_words_l1(uint32_t dst, uint32_t n_words) {
    uint32_t* d = reinterpret_cast<uint32_t*>(dst);
    uint32_t i = 0;
    for (; i + 4u <= n_words; i += 4u) {
        d[i] = 0u;
        d[i + 1u] = 0u;
        d[i + 2u] = 0u;
        d[i + 3u] = 0u;
    }
    for (; i < n_words; ++i) {
        d[i] = 0u;
    }
}

template <uint32_t fmt>
FORCE_INLINE void copy_row_in_l1(uint32_t dst_tile_base, uint32_t dst_row, uint32_t src_tile_base, uint32_t src_row) {
    constexpr uint32_t exp_bytes = (fmt == 0) ? 0u : 64u;
    constexpr uint32_t line_bytes = (fmt == 0) ? 32u : ((fmt == 1) ? 16u : 8u);
    constexpr uint32_t line_words = line_bytes / 4u;
    constexpr uint32_t face_bytes = 16u * line_bytes;

    const uint32_t sfy = src_row / 16u;
    const uint32_t sl = src_row % 16u;
    const uint32_t dfy = dst_row / 16u;
    const uint32_t dl = dst_row % 16u;

    for (uint32_t fx = 0; fx < 2u; ++fx) {
        const uint32_t sf = sfy * 2u + fx;
        const uint32_t df = dfy * 2u + fx;
        if constexpr (fmt != 0) {
            reinterpret_cast<uint8_t*>(dst_tile_base)[df * 16u + dl] =
                reinterpret_cast<const uint8_t*>(src_tile_base)[sf * 16u + sl];
        }
        const uint32_t s_off = exp_bytes + sf * face_bytes + sl * line_bytes;
        const uint32_t d_off = exp_bytes + df * face_bytes + dl * line_bytes;
        const uint32_t* s = reinterpret_cast<const uint32_t*>(src_tile_base + s_off);
        uint32_t* d = reinterpret_cast<uint32_t*>(dst_tile_base + d_off);
        for (uint32_t i = 0; i < line_words; ++i) {
            d[i] = s[i];
        }
    }
}

template <uint32_t fmt, typename CacheAcc, typename MetaAcc>
FORCE_INLINE void update_kv_cache(
    const CacheAcc& cache_acc,
    const MetaAcc& meta_acc,
    uint32_t src_base,
    uint32_t head,
    uint32_t scratch_slot_stride) {
    constexpr uint32_t tb = fmt_tile_bytes(fmt);
    constexpr uint32_t tile_words = tb / 4u;

    cb_reserve_back(cb_kv_scratch, 9);
    const uint32_t scratch_base_ptr = get_write_ptr(cb_kv_scratch);
    const uint32_t meta_buf = scratch_base_ptr;                             // 1 tile (>= 576B)
    const uint32_t work_a = scratch_base_ptr + 1u * scratch_slot_stride;    // 4 tiles
    const uint32_t work_b = scratch_base_ptr + 5u * scratch_slot_stride;    // 4 tiles

    // Read metadata page into meta_buf.
    noc_async_read_page(0, meta_acc, meta_buf);
    noc_async_read_barrier();
    const volatile tt_l1_ptr uint32_t* meta = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(meta_buf);
    const uint32_t start = meta[0];

    if constexpr (tree_mode == 2) {
        // Promote-only mode: copy winning alternate branch scratch pages into canonical pages.
        const uint32_t prev = meta[1];
        const uint32_t winner = meta[2];
        if (winner >= 16u && start > prev) {
            const uint32_t prev_pg = prev / 64u;
            const uint32_t end_pg = (start - 1u) / 64u;
            const uint32_t npages = 1u + (end_pg - prev_pg);
            const uint32_t win_scratch = scratch_base + 2u * (winner - 16u);
            for (uint32_t w = 0; w < wt; ++w) {
                for (uint32_t p = 0; p < npages; ++p) {
                    noc_async_read_page(cache_tile_id(win_scratch + p, head, 0, w), cache_acc, work_a + (2u * p) * tb);
                    noc_async_read_page(
                        cache_tile_id(win_scratch + p, head, 1, w), cache_acc, work_a + (2u * p + 1u) * tb);
                }
                noc_async_read_barrier();
                for (uint32_t p = 0; p < npages; ++p) {
                    const uint32_t cp = canon_page(prev_pg + p);
                    noc_async_write_page(cache_tile_id(cp, head, 0, w), cache_acc, work_a + (2u * p) * tb);
                    noc_async_write_page(cache_tile_id(cp, head, 1, w), cache_acc, work_a + (2u * p + 1u) * tb);
                }
                noc_async_write_barrier();
            }
        }
        cb_push_back(cb_kv_scratch, 9);
        cb_pop_front(cb_kv_scratch, 9);
        return;
    }

    if constexpr (tree_mode == 0) {
        // Linear packed update: real_p consecutive rows starting at `start`.
        const uint32_t pg0 = start / 64u;
        const uint32_t off0 = start % 64u;
        const bool crosses = (off0 + real_p) > 64u;
        const uint32_t cp0 = canon_page(pg0);
        const uint32_t cp1 = canon_page(pg0 + 1u);

        for (uint32_t w = 0; w < wt; ++w) {
            const uint32_t buf = (w & 1u) ? work_b : work_a;
            const uint32_t src_tile = src_base + w * tb;
            noc_async_read_page(cache_tile_id(cp0, head, 0, w), cache_acc, buf);
            noc_async_read_page(cache_tile_id(cp0, head, 1, w), cache_acc, buf + tb);
            if (crosses) {
                noc_async_read_page(cache_tile_id(cp1, head, 0, w), cache_acc, buf + 2u * tb);
                noc_async_read_page(cache_tile_id(cp1, head, 1, w), cache_acc, buf + 3u * tb);
            }
            noc_async_read_barrier();

            for (uint32_t r = 0; r < real_p; ++r) {
                const uint32_t off = off0 + r;
                copy_row_in_l1<fmt>(buf + (off / 32u) * tb, off % 32u, src_tile, r);
            }

            noc_async_write_page(cache_tile_id(cp0, head, 0, w), cache_acc, buf);
            noc_async_write_page(cache_tile_id(cp0, head, 1, w), cache_acc, buf + tb);
            if (crosses) {
                noc_async_write_page(cache_tile_id(cp1, head, 0, w), cache_acc, buf + 2u * tb);
                noc_async_write_page(cache_tile_id(cp1, head, 1, w), cache_acc, buf + 3u * tb);
            }
            noc_async_writes_flushed();
        }
        noc_async_write_barrier();
        cb_push_back(cb_kv_scratch, 9);
        cb_pop_front(cb_kv_scratch, 9);
        return;
    }

    if constexpr (tree_mode == 3) {
        // Multi-slot batched decode update: each row r in 0..real_p-1 writes to an
        // independent physical page `meta[2*r]` and token slot `meta[2*r + 1]` (0..63).
        // Slots with phys_page == 0xFFFFFFFFu are skipped (inactive batch slot).
        uint32_t flip = 0;
        for (uint32_t r = 0; r < real_p; ++r) {
            const uint32_t pg = meta[2u * r];
            if (pg == 0xFFFFFFFFu) {
                continue;
            }
            const uint32_t slot = meta[2u * r + 1u];
            const uint32_t half = slot >> 5;
            const uint32_t row = slot & 31u;
            for (uint32_t w0 = 0; w0 < wt; w0 += 4u) {
                const uint32_t wn = (w0 + 4u <= wt) ? 4u : (wt - w0);
                const uint32_t buf = (flip++ & 1u) ? work_b : work_a;
                for (uint32_t j = 0; j < wn; ++j) {
                    noc_async_read_page(cache_tile_id(pg, head, half, w0 + j), cache_acc, buf + j * tb);
                }
                noc_async_read_barrier();
                for (uint32_t j = 0; j < wn; ++j) {
                    copy_row_in_l1<fmt>(buf + j * tb, row, src_base + (w0 + j) * tb, r);
                }
                for (uint32_t j = 0; j < wn; ++j) {
                    noc_async_write_page(cache_tile_id(pg, head, half, w0 + j), cache_acc, buf + j * tb);
                }
                noc_async_writes_flushed();
            }
        }
        noc_async_write_barrier();
        cb_push_back(cb_kv_scratch, 9);
        cb_pop_front(cb_kv_scratch, 9);
        return;
    }

    // tree_mode == 1: 32-row tree verification update (16 main + 16 alternate branches).
    const uint32_t prev = meta[1];
    const uint32_t winner = meta[2];
    uint32_t depth[32];
    uint32_t parent[32];
    for (uint32_t i = 0; i < 32u; ++i) {
        depth[i] = meta[3u + i];
        parent[i] = meta[35u + i];
    }

    const uint32_t pg0 = start / 64u;
    const uint32_t off0 = start % 64u;
    const bool main_crosses = (off0 + 16u) > 64u;
    const uint32_t cp0 = canon_page(pg0);
    const uint32_t cp1 = canon_page(pg0 + 1u);

    // 1. Promote previous winning alternate branch into canonical pages before snapshotting cp0.
    if (winner >= 16u && start > prev) {
        const uint32_t prev_pg = prev / 64u;
        const uint32_t end_pg = (start - 1u) / 64u;
        const uint32_t npages = 1u + (end_pg - prev_pg);
        const uint32_t win_scratch = scratch_base + 2u * (winner - 16u);
        for (uint32_t w = 0; w < wt; ++w) {
            for (uint32_t p = 0; p < npages; ++p) {
                noc_async_read_page(cache_tile_id(win_scratch + p, head, 0, w), cache_acc, work_a + (2u * p) * tb);
                noc_async_read_page(
                    cache_tile_id(win_scratch + p, head, 1, w), cache_acc, work_a + (2u * p + 1u) * tb);
            }
            noc_async_read_barrier();
            for (uint32_t p = 0; p < npages; ++p) {
                const uint32_t cp = canon_page(prev_pg + p);
                noc_async_write_page(cache_tile_id(cp, head, 0, w), cache_acc, work_a + (2u * p) * tb);
                noc_async_write_page(cache_tile_id(cp, head, 1, w), cache_acc, work_a + (2u * p + 1u) * tb);
            }
            noc_async_write_barrier();
        }
    }

    // 2. Snapshot ALL wt width tiles of canonical page cp0 into cb_canon in one pipelined burst.
    cb_reserve_back(cb_canon, 2u * wt);
    const uint32_t canon_l1 = get_write_ptr(cb_canon);
    for (uint32_t w = 0; w < wt; ++w) {
        noc_async_read_page(cache_tile_id(cp0, head, 0, w), cache_acc, canon_l1 + (2u * w) * tb);
        noc_async_read_page(cache_tile_id(cp0, head, 1, w), cache_acc, canon_l1 + (2u * w + 1u) * tb);
    }
    noc_async_read_barrier();

    // 3. In parallel mode, immediately release all 16 branch workers to fetch (meta, src, canon_l1) from our L1!
    if constexpr (tree_parallel != 0) {
        const uint32_t sem_ready = get_semaphore(0);
        for (uint32_t j = 0; j < 16u; ++j) {
            const uint32_t cx = get_arg_val<uint32_t>(2u * j);
            const uint32_t cy = get_arg_val<uint32_t>(2u * j + 1u);
            noc_semaphore_inc(get_noc_addr(cx, cy, sem_ready), 1);
        }
        noc_async_atomic_barrier();
    }

    // 4. Build & write canonical main chain (rows 0..15) into cp0 (and cp1 if crossing), double-buffered.
    for (uint32_t w = 0; w < wt; ++w) {
        const uint32_t buf = (w & 1u) ? work_b : work_a;
        const uint32_t src_tile = src_base + w * tb;
        copy_words_l1(buf, canon_l1 + (2u * w) * tb, 2u * tile_words);
        if (main_crosses) {
            zero_words_l1(buf + 2u * tb, 2u * tile_words);
        }
        for (uint32_t i = 0; i < 16u; ++i) {
            const uint32_t off = off0 + depth[i];
            copy_row_in_l1<fmt>(buf + (off / 32u) * tb, off % 32u, src_tile, i);
        }
        noc_async_write_page(cache_tile_id(cp0, head, 0, w), cache_acc, buf);
        noc_async_write_page(cache_tile_id(cp0, head, 1, w), cache_acc, buf + tb);
        if (main_crosses) {
            noc_async_write_page(cache_tile_id(cp1, head, 0, w), cache_acc, buf + 2u * tb);
            noc_async_write_page(cache_tile_id(cp1, head, 1, w), cache_acc, buf + 3u * tb);
        }
        noc_async_writes_flushed();
    }
    noc_async_write_barrier();

    if constexpr (tree_parallel != 0) {
        // Wait until all 16 branch workers finish reading our L1 before releasing CBs / exiting.
        volatile tt_l1_ptr uint32_t* done_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
        noc_semaphore_wait(done_sem, 16u);
        noc_semaphore_set(done_sem, 0u);
        noc_async_atomic_barrier();
    } else {
        // Serial fallback for small grids: write all 16 alternate branches locally.
        for (uint32_t w = 0; w < wt; ++w) {
            const uint32_t src_tile = src_base + w * tb;
            for (uint32_t b = 16u; b < 32u; ++b) {
                const uint32_t buf = (b & 1u) ? work_a : work_b;
                const bool b_crosses = (off0 + depth[b]) >= 64u;
                copy_words_l1(buf, canon_l1 + (2u * w) * tb, 2u * tile_words);
                if (b_crosses) {
                    zero_words_l1(buf + 2u * tb, 2u * tile_words);
                }
                uint32_t cur = b;
                for (uint32_t step = 0; step <= depth[b]; ++step) {
                    const uint32_t off = off0 + depth[cur];
                    copy_row_in_l1<fmt>(buf + (off / 32u) * tb, off % 32u, src_tile, cur);
                    if (cur == 0u) {
                        break;
                    }
                    cur = parent[cur];
                }
                const uint32_t sp = scratch_base + 2u * (b - 16u);
                noc_async_write_page(cache_tile_id(sp, head, 0, w), cache_acc, buf);
                noc_async_write_page(cache_tile_id(sp, head, 1, w), cache_acc, buf + tb);
                if (b_crosses) {
                    noc_async_write_page(cache_tile_id(sp + 1u, head, 0, w), cache_acc, buf + 2u * tb);
                    noc_async_write_page(cache_tile_id(sp + 1u, head, 1, w), cache_acc, buf + 3u * tb);
                }
                noc_async_writes_flushed();
            }
        }
        noc_async_write_barrier();
    }

    cb_push_back(cb_canon, 2u * wt);
    cb_pop_front(cb_canon, 2u * wt);
    cb_push_back(cb_kv_scratch, 9);
    cb_pop_front(cb_kv_scratch, 9);
}

template <uint32_t fmt, uint32_t src_cb, typename CacheAcc>
FORCE_INLINE void run_tree_branch_worker(
    const CacheAcc& cache_acc,
    uint32_t parent_x,
    uint32_t parent_y,
    uint32_t head,
    uint32_t branch_b,
    uint32_t scratch_slot_stride) {
    constexpr uint32_t tb = fmt_tile_bytes(fmt);
    constexpr uint32_t tile_words = tb / 4u;

    cb_reserve_back(cb_kv_scratch, 9);
    cb_reserve_back(cb_canon, 2u * wt);
    cb_reserve_back(src_cb, wt);
    const uint32_t scratch_base_ptr = get_write_ptr(cb_kv_scratch);
    const uint32_t meta_buf = scratch_base_ptr;
    const uint32_t work_a = scratch_base_ptr + 1u * scratch_slot_stride;
    const uint32_t work_b = scratch_base_ptr + 5u * scratch_slot_stride;
    const uint32_t canon_l1 = get_write_ptr(cb_canon);
    const uint32_t src_l1 = get_write_ptr(src_cb);

    // Wait for parent K/V core to finish TRISC pack + prev-winner promote + cp0 snapshot.
    volatile tt_l1_ptr uint32_t* ready_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    noc_semaphore_wait(ready_sem, 1u);
    noc_semaphore_set(ready_sem, 0u);

    // Pull meta + packed K/V tiles + canonical cp0 snapshot directly from parent's L1 (zero DRAM read!).
    noc_async_read(get_noc_addr(parent_x, parent_y, meta_buf), meta_buf, 320u);
    noc_async_read(get_noc_addr(parent_x, parent_y, src_l1), src_l1, wt * tb);
    noc_async_read(get_noc_addr(parent_x, parent_y, canon_l1), canon_l1, 2u * wt * tb);
    noc_async_read_barrier();

    // Release parent K/V core as soon as its L1 has been copied.
    noc_semaphore_inc(get_noc_addr(parent_x, parent_y, get_semaphore(1)), 1);

    const volatile tt_l1_ptr uint32_t* meta = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(meta_buf);
    const uint32_t start = meta[0];
    const uint32_t off0 = start % 64u;
    const uint32_t b_depth = meta[3u + branch_b];
    const bool b_crosses = (off0 + b_depth) >= 64u;
    const uint32_t sp = scratch_base + 2u * (branch_b - 16u);

    // Pre-walk ancestor chain once (at most 16 entries) to avoid repeated meta reads across w=0..wt-1.
    uint32_t chain_node[16];
    uint32_t chain_off[16];
    uint32_t chain_len = 0u;
    uint32_t cur = branch_b;
    for (uint32_t step = 0; step <= b_depth; ++step) {
        chain_node[chain_len] = cur;
        chain_off[chain_len] = off0 + meta[3u + cur];
        ++chain_len;
        if (cur == 0u) {
            break;
        }
        cur = meta[35u + cur];
    }

    for (uint32_t w = 0; w < wt; ++w) {
        const uint32_t buf = (w & 1u) ? work_b : work_a;
        const uint32_t src_tile = src_l1 + w * tb;
        copy_words_l1(buf, canon_l1 + (2u * w) * tb, 2u * tile_words);
        if (b_crosses) {
            zero_words_l1(buf + 2u * tb, 2u * tile_words);
        }
        for (uint32_t k = 0; k < chain_len; ++k) {
            const uint32_t off = chain_off[k];
            copy_row_in_l1<fmt>(buf + (off / 32u) * tb, off % 32u, src_tile, chain_node[k]);
        }
        noc_async_write_page(cache_tile_id(sp, head, 0, w), cache_acc, buf);
        noc_async_write_page(cache_tile_id(sp, head, 1, w), cache_acc, buf + tb);
        if (b_crosses) {
            noc_async_write_page(cache_tile_id(sp + 1u, head, 0, w), cache_acc, buf + 2u * tb);
            noc_async_write_page(cache_tile_id(sp + 1u, head, 1, w), cache_acc, buf + 3u * tb);
        }
        noc_async_writes_flushed();
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();

    cb_push_back(src_cb, wt);
    cb_pop_front(src_cb, wt);
    cb_push_back(cb_canon, 2u * wt);
    cb_pop_front(cb_canon, 2u * wt);
    cb_push_back(cb_kv_scratch, 9);
    cb_pop_front(cb_kv_scratch, 9);
}
#endif
}  // namespace

void kernel_main() {
    ink_set_read_vc();
    const uint32_t core_id = get_absolute_logical_y() * grid_width + get_absolute_logical_x();
    const uint32_t total_heads = num_q_heads + 2u * num_kv_heads;

    if constexpr (tree_mode == 1 && tree_parallel != 0) {
        const uint32_t max_cores = total_heads + 32u * num_kv_heads;
        if (core_id >= total_heads) {
            if (core_id >= max_cores) {
                return;
            }
#if defined(COMPILE_FOR_BRISC)
            constexpr uint32_t scratch_slot_stride = get_named_compile_time_arg_val("scratch_slot_stride");
            constexpr auto q_args = TensorAccessorArgs<0>();
            constexpr auto kc_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
            constexpr auto vc_args = TensorAccessorArgs<kc_args.next_compile_time_args_offset()>();
            const auto kc_acc = TensorAccessor(kc_args, get_common_arg_val<uint32_t>(4));
            const auto vc_acc = TensorAccessor(vc_args, get_common_arg_val<uint32_t>(5));
            const uint32_t parent_x = get_arg_val<uint32_t>(0);
            const uint32_t parent_y = get_arg_val<uint32_t>(1);
            const uint32_t is_k_child = get_arg_val<uint32_t>(2);
            const uint32_t local_h = get_arg_val<uint32_t>(3);
            const uint32_t branch_b = get_arg_val<uint32_t>(4);
            if (is_k_child != 0u) {
                run_tree_branch_worker<k_fmt, cb_out_k>(kc_acc, parent_x, parent_y, local_h, branch_b, scratch_slot_stride);
            } else {
                run_tree_branch_worker<v_fmt, cb_out_v>(vc_acc, parent_x, parent_y, local_h, branch_b, scratch_slot_stride);
            }
#endif
            return;
        }
    } else if (core_id >= total_heads) {
        return;
    }

    const bool is_q = core_id < num_q_heads;
    const bool is_k = (!is_q) && (core_id < num_q_heads + num_kv_heads);
    const bool is_v = (!is_q) && (!is_k);
    const uint32_t local_h = is_q ? core_id : (is_k ? (core_id - num_q_heads) : (core_id - num_q_heads - num_kv_heads));
    const uint32_t src_tile_base = core_id * wt;

    if constexpr (tree_mode == 2) {
        // Promote-only mode: only BRISC on K/V cores runs.
#if defined(COMPILE_FOR_BRISC)
        if (is_q) {
            return;
        }
        constexpr uint32_t scratch_slot_stride = get_named_compile_time_arg_val("scratch_slot_stride");
        constexpr auto q_args = TensorAccessorArgs<0>();
        constexpr auto kc_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
        constexpr auto vc_args = TensorAccessorArgs<kc_args.next_compile_time_args_offset()>();
        constexpr auto meta_args = TensorAccessorArgs<vc_args.next_compile_time_args_offset()>();
        const auto kc_acc = TensorAccessor(kc_args, get_common_arg_val<uint32_t>(4));
        const auto vc_acc = TensorAccessor(vc_args, get_common_arg_val<uint32_t>(5));
        const auto meta_acc = TensorAccessor(meta_args, get_common_arg_val<uint32_t>(6));
        if (is_k) {
            update_kv_cache<k_fmt>(kc_acc, meta_acc, 0u, local_h, scratch_slot_stride);
        } else {
            update_kv_cache<v_fmt>(vc_acc, meta_acc, 0u, local_h, scratch_slot_stride);
        }
#endif
        return;
    }

#if defined(COMPILE_FOR_NCRISC)
    constexpr auto qg_args = TensorAccessorArgs<0>();
    constexpr auto cos_args = TensorAccessorArgs<qg_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
    const auto qg_acc = TensorAccessor(qg_args, get_common_arg_val<uint32_t>(0));
    const auto cos_acc = TensorAccessor(cos_args, get_common_arg_val<uint32_t>(1));
    const auto sin_acc = TensorAccessor(sin_args, get_common_arg_val<uint32_t>(2));

    if (is_v) {
        // If V cache is BF16, bypass TRISC directly into cb_out_v; otherwise read into cb_in for HW pack.
        constexpr uint32_t v_dst_cb = (v_fmt == 0) ? cb_out_v : cb_in;
        cb_reserve_back(v_dst_cb, wt);
        const uint32_t dst = get_write_ptr(v_dst_cb);
        for (uint32_t t = 0; t < wt; ++t) {
            noc_async_read_page(src_tile_base + t, qg_acc, dst + t * 2048u);
        }
        noc_async_read_barrier();
        cb_push_back(v_dst_cb, wt);
        return;
    }

    // Fill 1.0f BF16 scaler tile in L1
    cb_reserve_back(cb_scaler, 1);
    uint32_t* sc = reinterpret_cast<uint32_t*>(get_write_ptr(cb_scaler));
    for (uint32_t i = 0; i < 512u; ++i) {
        sc[i] = 0x3f803f80u;
    }
    cb_push_back(cb_scaler, 1);

    cb_reserve_back(cb_in, wt);
    const uint32_t in_ptr = get_write_ptr(cb_in);
    for (uint32_t t = 0; t < wt; ++t) {
        noc_async_read_page(src_tile_base + t, qg_acc, in_ptr + t * 2048u);
    }
    if constexpr (has_rope != 0) {
        cb_reserve_back(cb_cos, wt);
        cb_reserve_back(cb_sin, wt);
        const uint32_t cos_ptr = get_write_ptr(cb_cos);
        const uint32_t sin_ptr = get_write_ptr(cb_sin);
        for (uint32_t t = 0; t < wt; ++t) {
            noc_async_read_page(t, cos_acc, cos_ptr + t * 2048u);
            noc_async_read_page(t, sin_acc, sin_ptr + t * 2048u);
        }
    }
    noc_async_read_barrier();
    cb_push_back(cb_in, wt);
    if constexpr (has_rope != 0) {
        cb_push_back(cb_cos, wt);
        cb_push_back(cb_sin, wt);
    }

#elif defined(COMPILE_FOR_BRISC)
    constexpr uint32_t scratch_slot_stride = get_named_compile_time_arg_val("scratch_slot_stride");
    constexpr auto q_args = TensorAccessorArgs<0>();
    constexpr auto kc_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto vc_args = TensorAccessorArgs<kc_args.next_compile_time_args_offset()>();
    constexpr auto meta_args = TensorAccessorArgs<vc_args.next_compile_time_args_offset()>();
    constexpr auto kcand_args = TensorAccessorArgs<meta_args.next_compile_time_args_offset()>();
    constexpr auto vcand_args = TensorAccessorArgs<kcand_args.next_compile_time_args_offset()>();
    const auto q_acc = TensorAccessor(q_args, get_common_arg_val<uint32_t>(3));
    const auto kc_acc = TensorAccessor(kc_args, get_common_arg_val<uint32_t>(4));
    const auto vc_acc = TensorAccessor(vc_args, get_common_arg_val<uint32_t>(5));
    const auto meta_acc = TensorAccessor(meta_args, get_common_arg_val<uint32_t>(6));
    const auto kcand_acc = TensorAccessor(kcand_args, get_common_arg_val<uint32_t>(7));
    const auto vcand_acc = TensorAccessor(vcand_args, get_common_arg_val<uint32_t>(8));

    if (is_q) {
        cb_wait_front(cb_out_q, wt);
        const uint32_t out_ptr = get_read_ptr(cb_out_q);
        if constexpr (q_head_major != 0) {
            for (uint32_t w = 0; w < wt; ++w) {
                noc_async_write_page(local_h * wt + w, q_acc, out_ptr + w * 2048u);
            }
        } else {
            const uint32_t dst_face_y = local_h / 16u;
            const uint32_t dst_line = local_h % 16u;
            for (uint32_t p = 0; p < real_p; ++p) {
                const uint32_t src_face_y = p / 16u;
                const uint32_t src_line = p % 16u;
                for (uint32_t w = 0; w < wt; ++w) {
                    const uint32_t dst_tile = p * wt + w;
                    const uint32_t tile_base = out_ptr + w * 2048u;
                    for (uint32_t fx = 0; fx < 2u; ++fx) {
                        const uint32_t src_off = (src_face_y * 2u + fx) * 512u + src_line * 32u;
                        const uint32_t dst_off = (dst_face_y * 2u + fx) * 512u + dst_line * 32u;
                        noc_async_write(tile_base + src_off, q_acc.get_noc_addr(dst_tile, dst_off), 32u);
                    }
                }
            }
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out_q, wt);
    } else if (is_k) {
        cb_wait_front(cb_out_k, wt);
        const uint32_t k_ptr = get_read_ptr(cb_out_k);
        if constexpr (emit_cand_kv != 0) {
            constexpr uint32_t tb = fmt_tile_bytes(k_fmt);
            for (uint32_t w = 0; w < wt; ++w) {
                noc_async_write_page(local_h * wt + w, kcand_acc, k_ptr + w * tb);
            }
            noc_async_write_barrier();
        }
        update_kv_cache<k_fmt>(kc_acc, meta_acc, k_ptr, local_h, scratch_slot_stride);
        cb_pop_front(cb_out_k, wt);
    } else {
        cb_wait_front(cb_out_v, wt);
        const uint32_t v_ptr = get_read_ptr(cb_out_v);
        if constexpr (emit_cand_kv != 0) {
            constexpr uint32_t tb = fmt_tile_bytes(v_fmt);
            for (uint32_t w = 0; w < wt; ++w) {
                noc_async_write_page(local_h * wt + w, vcand_acc, v_ptr + w * tb);
            }
            noc_async_write_barrier();
        }
        update_kv_cache<v_fmt>(vc_acc, meta_acc, v_ptr, local_h, scratch_slot_stride);
        cb_pop_front(cb_out_v, wt);
    }

#else  // TRISC
    if (is_v) {
        if constexpr (v_fmt == 0) {
            return;
        } else {
            // Hardware pack BF16 V tiles directly to BFP8 or BFP4 in cb_out_v.
            compute_kernel_hw_startup(cb_in, cb_in, cb_out_v);
            cb_wait_front(cb_in, wt);
            cb_reserve_back(cb_out_v, wt);
            reconfig_data_format_srca(cb_in);
            pack_reconfig_data_format(cb_out_v);
            copy_init(cb_in);
            for (uint32_t t = 0; t < wt; ++t) {
                tile_regs_acquire();
                copy_tile(cb_in, t, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_out_v);
                tile_regs_release();
            }
            cb_push_back(cb_out_v, wt);
            cb_pop_front(cb_in, wt);
            return;
        }
    }

    const uint32_t final_out_cb = is_q ? cb_out_q : cb_out_k;
    compute_kernel_hw_startup(cb_in, cb_in, cb_sq);
    cb_wait_front(cb_scaler, 1);
    cb_wait_front(cb_in, wt);

    // 1. Per-head unweighted RMSNorm (full FP32 sum of squares in DST[0])
    reconfig_data_format(cb_in, cb_in);
    pack_reconfig_data_format(cb_sq);
    mul_init(cb_in, cb_in, /*acc_to_dest=*/true);
    cb_reserve_back(cb_sq, 1);
    tile_regs_acquire();
    for (uint32_t t = 0; t < wt; ++t) {
        mul_tiles(cb_in, cb_in, t, t, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_sq);
    tile_regs_release();
    cb_push_back(cb_sq, 1);

    cb_wait_front(cb_sq, 1);
    cb_reserve_back(cb_inv, 1);
    reconfig_data_format(cb_scaler, cb_sq);
    pack_reconfig_data_format(cb_inv);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_sq, cb_scaler, cb_inv);
    tile_regs_acquire();
    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_sq, cb_scaler, 0, 0, 0);
    binop_with_scalar_tile_init();
    mul_unary_tile(0, inv_hd_bits);
    add_unary_tile(0, eps_bits);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_inv);
    tile_regs_release();
    reduce_uninit();
    cb_pop_front(cb_sq, 1);
    cb_push_back(cb_inv, 1);

    const uint32_t norm_dst_cb = (has_rope != 0) ? cb_norm : final_out_cb;
    cb_wait_front(cb_inv, 1);
    reconfig_data_format(cb_in, cb_inv);
    pack_reconfig_data_format(norm_dst_cb);
    mul_bcast_cols_init(cb_in, cb_inv);
    cb_reserve_back(norm_dst_cb, wt);
    for (uint32_t t = 0; t < wt; t += 4u) {
        const uint32_t b = (wt - t >= 4u) ? 4u : (wt - t);
        tile_regs_acquire();
        for (uint32_t i = 0; i < b; ++i) {
            mul_tiles_bcast_cols(cb_in, cb_inv, t + i, 0, i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < b; ++i) {
            pack_tile(i, norm_dst_cb);
        }
        tile_regs_release();
    }
    cb_push_back(norm_dst_cb, wt);
    cb_pop_front(cb_in, wt);
    cb_pop_front(cb_inv, 1);

    // 2. Half-split RoPE (if has_rope != 0)
    if constexpr (has_rope != 0) {
        cb_wait_front(cb_norm, wt);
        cb_wait_front(cb_cos, wt);
        cb_wait_front(cb_sin, wt);
        reconfig_data_format(cb_norm, cb_cos);
        pack_reconfig_data_format(final_out_cb);
        cb_reserve_back(final_out_cb, wt);

        for (uint32_t t = 0; t < half_wt; ++t) {
            mul_init(cb_norm, cb_cos, /*acc_to_dest=*/false);
            tile_regs_acquire();
            mul_tiles(cb_norm, cb_cos, t, t, 0);
            mul_tiles(cb_norm, cb_sin, t + half_wt, t, 1);
            sub_binary_tile_init();
            sub_binary_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, final_out_cb);
            tile_regs_release();
        }
        mul_init(cb_norm, cb_cos, /*acc_to_dest=*/true);
        for (uint32_t t = half_wt; t < wt; ++t) {
            tile_regs_acquire();
            mul_tiles(cb_norm, cb_cos, t, t, 0);
            mul_tiles(cb_norm, cb_sin, t - half_wt, t, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, final_out_cb);
            tile_regs_release();
        }
        cb_push_back(final_out_cb, wt);
        cb_pop_front(cb_norm, wt);
        cb_pop_front(cb_cos, wt);
        cb_pop_front(cb_sin, wt);
    }

    cb_pop_front(cb_scaler, 1);
#endif
}
