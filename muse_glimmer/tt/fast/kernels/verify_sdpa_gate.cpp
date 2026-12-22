// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Single-dispatch 3-Way Split-KV Shared-KV FlashGQA + Sigmoid Gate + Head Concat for
// Muse-Glimmer-1.5-30B target speculative verification (Linear16 and Tree32) on Blackhole p150a:
//   - 96 cores (32 Q heads x 3 KV splits) when grid >= 96, else 32 cores (1 split).
//   - Below 24 prefix tiles (<768 tokens), splits 1..2 exit immediately with zero sync overhead.
//   - At >=768 tokens (SWA 2048, 16K, 64K, 1M), all 3 splits stream disjoint prefix KV ranges
//     in parallel (native BF16/BFP8/BFP4 HW unpack) and merge exact FP32 (O, m, l) on leader
//     split 0 over on-chip L1 NoC before fusing o * sigmoid(gate) -> [1, 1, 32, H].

#include <cstdint>
#include "read_vc.hpp"
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "api/dataflow/dataflow_api.h"
#else
#include "api/compute/bcast.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#endif

namespace {
constexpr uint32_t num_q_heads = get_named_compile_time_arg_val("num_q_heads");
constexpr uint32_t num_kv_heads = get_named_compile_time_arg_val("num_kv_heads");
constexpr uint32_t wt = get_named_compile_time_arg_val("wt");                        // head_dim / 32 (4)
constexpr uint32_t real_p = get_named_compile_time_arg_val("real_p");                // 16 or 32
constexpr uint32_t ring_pages = get_named_compile_time_arg_val("ring_pages");        // 0 or power-of-2
constexpr uint32_t sliding_window = get_named_compile_time_arg_val("sliding_window");// 0 or 2048
constexpr uint32_t tree_mode = get_named_compile_time_arg_val("tree_mode");          // 0=linear, 1=tree
constexpr uint32_t gate_tile_offset = get_named_compile_time_arg_val("gate_tile_offset");
constexpr uint32_t grid_width = get_named_compile_time_arg_val("grid_width");
constexpr uint32_t scale_bits = get_named_compile_time_arg_val("scale_bits");
constexpr uint32_t k_tile_bytes = get_named_compile_time_arg_val("k_tile_bytes");
constexpr uint32_t v_tile_bytes = get_named_compile_time_arg_val("v_tile_bytes");
constexpr uint32_t num_splits = get_named_compile_time_arg_val("num_splits");        // 1 or 3
constexpr uint32_t q_per_kv = num_q_heads / num_kv_heads;
constexpr uint32_t KC = 4;
constexpr uint32_t SPLIT_MIN_CHUNKS = 6;  // >= 24 tiles (>= 768 tokens) activates multi-split

constexpr uint32_t sem_ready_id = 0;
constexpr uint32_t sem_done_id = 1;

constexpr uint32_t cb_q = 0;           // [wt] BF16
constexpr uint32_t cb_k = 1;           // [2*KC*wt] k_dtype
constexpr uint32_t cb_v = 2;           // [2*KC*wt] v_dtype
constexpr uint32_t cb_meta = 3;        // [1] raw (512B)
constexpr uint32_t cb_scaler = 4;      // [1] BF16
constexpr uint32_t cb_tail_mask = 5;   // [1] FP32
constexpr uint32_t cb_s = 6;           // [KC] FP32
constexpr uint32_t cb_m0 = 7;          // [1] FP32
constexpr uint32_t cb_m1 = 8;          // [1] FP32
constexpr uint32_t cb_alpha = 9;       // [1] FP32
constexpr uint32_t cb_p = 10;          // [KC] BF16
constexpr uint32_t cb_l0 = 11;         // [1] FP32
constexpr uint32_t cb_l1 = 12;         // [1] FP32
constexpr uint32_t cb_l_cur = 13;      // [1] FP32
constexpr uint32_t cb_o0 = 14;         // [wt] FP32
constexpr uint32_t cb_pv = 15;         // [wt] FP32
constexpr uint32_t cb_out = 16;        // [wt] BF16 (leader) or unused (child)
constexpr uint32_t cb_o1 = 17;         // [wt] FP32
constexpr uint32_t cb_inv_l = 18;      // [1] FP32 (also reused as scratch / beta)
constexpr uint32_t cb_cand_mask = 19;  // [1] FP32
constexpr uint32_t cb_swa_mask = 20;   // [2] FP32
constexpr uint32_t cb_gate = 21;       // [wt] BF16
constexpr uint32_t cb_split_o = 22;    // [2*wt] FP32: child splits' O tiles received on leader
constexpr uint32_t cb_split_m = 23;    // [2] FP32: child splits' m tiles received on leader
constexpr uint32_t cb_split_l = 24;    // [2] FP32: child splits' l tiles received on leader
constexpr uint32_t cb_beta = 25;       // [1] FP32: exp(m_sp - m_new) during split merge

#if defined(COMPILE_FOR_NCRISC)
FORCE_INLINE uint32_t canon_page(uint32_t logical_page) {
    if constexpr (ring_pages != 0) {
        return logical_page & (ring_pages - 1u);
    }
    return logical_page;
}

FORCE_INLINE uint32_t cache_tile_id(uint32_t phys_page, uint32_t head, uint32_t half_idx, uint32_t w) {
    return ((phys_page * num_kv_heads + head) * 2u + half_idx) * wt + w;
}

FORCE_INLINE void fill_swa_left_tile(volatile tt_l1_ptr uint32_t* mp, uint32_t tile_base_pos, uint32_t start_pos,
                                     const uint32_t* depths) {
    constexpr uint32_t NEG_INF_F32 = 0xc61c4000u;
    for (uint32_t f = 0; f < 4; ++f) {
        const uint32_t r0 = (f >> 1) * 16u;
        const uint32_t c0 = (f & 1u) * 16u;
        volatile tt_l1_ptr uint32_t* fp = mp + f * 256u;
        for (uint32_t r = 0; r < 16; ++r) {
            const uint32_t row = r0 + r;
            const uint32_t qpos = start_pos + (row < real_p ? depths[row] : 0u);
            const uint32_t min_k = (qpos + 1u > sliding_window) ? (qpos + 1u - sliding_window) : 0u;
            for (uint32_t c = 0; c < 16; ++c) {
                const uint32_t kpos = tile_base_pos + c0 + c;
                fp[r * 16u + c] = (kpos >= min_k) ? 0x00000000u : NEG_INF_F32;
            }
        }
    }
}
#endif
}  // namespace

void kernel_main() {
    ink_set_read_vc();
    const uint32_t core_id = get_absolute_logical_y() * grid_width + get_absolute_logical_x();
    if (core_id >= num_q_heads * num_splits) {
        return;
    }
    const uint32_t qh = core_id % num_q_heads;
    const uint32_t sp = core_id / num_q_heads;
    const uint32_t kvh = qh / q_per_kv;

#if defined(COMPILE_FOR_NCRISC)
    constexpr auto q_args = TensorAccessorArgs<0>();
    constexpr auto kc_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto vc_args = TensorAccessorArgs<kc_args.next_compile_time_args_offset()>();
    constexpr auto kcand_args = TensorAccessorArgs<vc_args.next_compile_time_args_offset()>();
    constexpr auto vcand_args = TensorAccessorArgs<kcand_args.next_compile_time_args_offset()>();
    constexpr auto qg_args = TensorAccessorArgs<vcand_args.next_compile_time_args_offset()>();
    constexpr auto meta_args = TensorAccessorArgs<qg_args.next_compile_time_args_offset()>();
    constexpr auto cmask_args = TensorAccessorArgs<meta_args.next_compile_time_args_offset()>();

    const auto q_acc = TensorAccessor(q_args, get_common_arg_val<uint32_t>(0));
    const auto kc_acc = TensorAccessor(kc_args, get_common_arg_val<uint32_t>(1));
    const auto vc_acc = TensorAccessor(vc_args, get_common_arg_val<uint32_t>(2));
    const auto kcand_acc = TensorAccessor(kcand_args, get_common_arg_val<uint32_t>(3));
    const auto vcand_acc = TensorAccessor(vcand_args, get_common_arg_val<uint32_t>(4));
    const auto qg_acc = TensorAccessor(qg_args, get_common_arg_val<uint32_t>(5));
    const auto meta_acc = TensorAccessor(meta_args, get_common_arg_val<uint32_t>(6));
    const auto cmask_acc = TensorAccessor(cmask_args, get_common_arg_val<uint32_t>(7));

    cb_reserve_back(cb_meta, 1);
    const uint32_t meta_ptr = get_write_ptr(cb_meta);
    noc_async_read_page(0, meta_acc, meta_ptr);
    noc_async_read_barrier();

    volatile tt_l1_ptr uint32_t* meta_u32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta_ptr);
    const uint32_t start_pos = meta_u32[0];
    uint32_t depths[32];
    uint32_t max_depth = 0;
    for (uint32_t r = 0; r < real_p; ++r) {
        const uint32_t d = (tree_mode == 1) ? meta_u32[3u + r] : r;
        depths[r] = d;
        if (d > max_depth) {
            max_depth = d;
        }
    }

    const uint32_t min_win =
        (sliding_window > 0 && start_pos + 1u > sliding_window) ? (start_pos + 1u - sliding_window) : 0u;
    const uint32_t kt_start = (start_pos > 0) ? (min_win / 32u) : 0u;
    const uint32_t kt_end = (start_pos > 0) ? ((start_pos + 31u) / 32u) : 0u;
    const uint32_t num_prefix_tiles = kt_end - kt_start;
    const uint32_t num_prefix_chunks = (num_prefix_tiles + KC - 1u) / KC;
    const uint32_t active_splits = (num_splits > 1u && num_prefix_chunks >= SPLIT_MIN_CHUNKS) ? num_splits : 1u;

    if (sp >= active_splits) {
        // Inactive child split on short context: signal TRISC & BRISC to exit immediately.
        meta_u32[0] = 0u;  // active = 0
        cb_push_back(cb_meta, 1);
        return;
    }

    // Partition prefix chunks across active_splits
    const uint32_t q_ch = num_prefix_chunks / active_splits;
    const uint32_t r_ch = num_prefix_chunks % active_splits;
    const uint32_t ch_begin = sp * q_ch + (sp < r_ch ? sp : r_ch);
    const uint32_t ch_count = q_ch + (sp < r_ch ? 1u : 0u);
    const uint32_t ch_end = ch_begin + ch_count;

    const uint32_t tail = start_pos & 31u;
    const bool has_tail = (tail != 0u) && (ch_end == num_prefix_chunks) && (ch_count > 0u);
    const bool has_left_mask =
        (sp == 0u) && (sliding_window > 0) && (start_pos > 0) && (start_pos + max_depth + 1u > sliding_window);
    uint32_t left_mask_tiles = 0u;
    if (has_left_mask) {
        const uint32_t max_min_k = start_pos + max_depth + 1u - sliding_window;
        left_mask_tiles = (max_min_k > (kt_start + 1u) * 32u) ? 2u : 1u;
        const uint32_t my_first_tiles = (ch_count > 0u) ? ((num_prefix_tiles >= KC) ? KC : num_prefix_tiles) : 0u;
        if (left_mask_tiles > my_first_tiles) {
            left_mask_tiles = my_first_tiles;
        }
    }

    // Leader signals children that cb_split_* buffers are ready for writes (race-free across traces)
    if constexpr (num_splits > 1u) {
        if (active_splits > 1u) {
            if (sp == 0u) {
                cb_reserve_back(cb_split_o, (num_splits - 1u) * wt);
                cb_reserve_back(cb_split_m, num_splits - 1u);
                cb_reserve_back(cb_split_l, num_splits - 1u);
                volatile tt_l1_ptr uint32_t* done_sem =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_done_id));
                noc_semaphore_set(done_sem, 0u);
                const uint32_t ready_sem_addr = get_semaphore(sem_ready_id);
                for (uint32_t cs = 0; cs < num_splits - 1u; ++cs) {
                    const uint32_t cx = get_arg_val<uint32_t>(2u * cs);
                    const uint32_t cy = get_arg_val<uint32_t>(2u * cs + 1u);
                    noc_semaphore_inc(get_noc_addr(cx, cy, ready_sem_addr), 1u);
                }
            }
        }
    }

    // Read Q (+ cand_mask & gate on leader sp == 0)
    cb_reserve_back(cb_q, wt);
    const uint32_t q_ptr = get_write_ptr(cb_q);
    for (uint32_t w = 0; w < wt; ++w) {
        noc_async_read_page(qh * wt + w, q_acc, q_ptr + w * 2048u);
    }
    if (sp == 0u) {
        cb_reserve_back(cb_cand_mask, 1);
        cb_reserve_back(cb_gate, wt);
        noc_async_read_page(0, cmask_acc, get_write_ptr(cb_cand_mask));
        const uint32_t gate_ptr = get_write_ptr(cb_gate);
        for (uint32_t w = 0; w < wt; ++w) {
            noc_async_read_page(gate_tile_offset + qh * wt + w, qg_acc, gate_ptr + w * 2048u);
        }
    }

    cb_reserve_back(cb_scaler, 1);
    volatile tt_l1_ptr uint32_t* sc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_scaler));
    for (uint32_t i = 0; i < 512u; ++i) {
        sc[i] = 0x3f803f80u;
    }
    cb_push_back(cb_scaler, 1);
    noc_async_read_barrier();

    // Header for TRISC: [0]=active, [1]=ch_begin, [2]=ch_count, [3]=num_prefix_tiles, [4]=has_tail, [5]=left_mask_tiles, [6]=active_splits
    meta_u32[0] = 1u;
    meta_u32[1] = ch_begin;
    meta_u32[2] = ch_count;
    meta_u32[3] = num_prefix_tiles;
    meta_u32[4] = has_tail ? 1u : 0u;
    meta_u32[5] = left_mask_tiles;
    meta_u32[6] = active_splits;
    cb_push_back(cb_meta, 1);
    cb_push_back(cb_q, wt);
    if (sp == 0u) {
        cb_push_back(cb_cand_mask, 1);
        cb_push_back(cb_gate, wt);
    }

    if (has_tail) {
        cb_reserve_back(cb_tail_mask, 1);
        volatile tt_l1_ptr uint32_t* mp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_tail_mask));
        constexpr uint32_t NEG_INF_F32 = 0xc61c4000u;
        for (uint32_t f = 0; f < 4; ++f) {
            const uint32_t c0 = (f & 1u) * 16u;
            volatile tt_l1_ptr uint32_t* fp = mp + f * 256u;
            for (uint32_t r = 0; r < 16; ++r) {
                for (uint32_t c = 0; c < 16; ++c) {
                    fp[r * 16u + c] = ((c0 + c) < tail) ? 0x00000000u : NEG_INF_F32;
                }
            }
        }
        cb_push_back(cb_tail_mask, 1);
    }

    if (left_mask_tiles > 0u) {
        cb_reserve_back(cb_swa_mask, 2);
        const uint32_t swa_ptr = get_write_ptr(cb_swa_mask);
        fill_swa_left_tile(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(swa_ptr), kt_start * 32u, start_pos, depths);
        if (left_mask_tiles > 1u) {
            fill_swa_left_tile(
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(swa_ptr + 4096u),
                (kt_start + 1u) * 32u,
                start_pos,
                depths);
        }
        cb_push_back(cb_swa_mask, 2);
    }

    // Stream assigned prefix chunks [ch_begin .. ch_end)
    for (uint32_t ci = ch_begin; ci < ch_end; ++ci) {
        const uint32_t kb = ci * KC;
        const uint32_t c = (num_prefix_tiles - kb >= KC) ? KC : (num_prefix_tiles - kb);
        cb_reserve_back(cb_k, KC * wt);
        cb_reserve_back(cb_v, KC * wt);
        const uint32_t k_ptr = get_write_ptr(cb_k);
        const uint32_t v_ptr = get_write_ptr(cb_v);
        for (uint32_t j = 0; j < c; ++j) {
            const uint32_t kt = kt_start + kb + j;
            const uint32_t phys_pg = canon_page(kt >> 1u);
            const uint32_t half_idx = kt & 1u;
            const uint32_t k_off = j * wt * k_tile_bytes;
            const uint32_t v_off = j * wt * v_tile_bytes;
            for (uint32_t w = 0; w < wt; ++w) {
                const uint32_t tid = cache_tile_id(phys_pg, kvh, half_idx, w);
                noc_async_read_page(tid, kc_acc, k_ptr + k_off + w * k_tile_bytes);
                noc_async_read_page(tid, vc_acc, v_ptr + v_off + w * v_tile_bytes);
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_k, KC * wt);
        cb_push_back(cb_v, KC * wt);
    }

    // Leader streams candidate chunk, then waits for child splits to deliver (O, m, l)
    if (sp == 0u) {
        cb_reserve_back(cb_k, KC * wt);
        cb_reserve_back(cb_v, KC * wt);
        const uint32_t k_ptr = get_write_ptr(cb_k);
        const uint32_t v_ptr = get_write_ptr(cb_v);
        for (uint32_t w = 0; w < wt; ++w) {
            noc_async_read_page(kvh * wt + w, kcand_acc, k_ptr + w * k_tile_bytes);
            noc_async_read_page(kvh * wt + w, vcand_acc, v_ptr + w * v_tile_bytes);
        }
        noc_async_read_barrier();
        cb_push_back(cb_k, KC * wt);
        cb_push_back(cb_v, KC * wt);

        if constexpr (num_splits > 1u) {
            if (active_splits > 1u) {
                volatile tt_l1_ptr uint32_t* done_sem =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_done_id));
                noc_semaphore_wait(done_sem, num_splits - 1u);
                noc_semaphore_set(done_sem, 0u);
                cb_push_back(cb_split_o, (num_splits - 1u) * wt);
                cb_push_back(cb_split_m, num_splits - 1u);
                cb_push_back(cb_split_l, num_splits - 1u);
            }
        }
    }

#elif defined(COMPILE_FOR_BRISC)
    if (sp == 0u) {
        constexpr auto out_args = TensorAccessorArgs<0>();
        const auto out_acc = TensorAccessor(out_args, get_common_arg_val<uint32_t>(8));

        cb_wait_front(cb_out, wt);
        const uint32_t out_ptr = get_read_ptr(cb_out);
        for (uint32_t w = 0; w < wt; ++w) {
            const uint32_t t = out_ptr + w * 2048u;
            const uint64_t dst = out_acc.get_noc_addr(qh * wt + w);
            if constexpr (real_p <= 16) {
                if constexpr (real_p < 16) {
                    volatile tt_l1_ptr uint32_t* f0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(t + real_p * 32u);
                    volatile tt_l1_ptr uint32_t* f1 =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(t + 512u + real_p * 32u);
                    constexpr uint32_t zwords = (16u - real_p) * 8u;
                    for (uint32_t k = 0; k < zwords; ++k) {
                        f0[k] = 0;
                        f1[k] = 0;
                    }
                }
                noc_async_write(t, dst, 1024u);
                noc_async_write(MEM_ZEROS_BASE, dst + 1024u, 512u);
                noc_async_write(MEM_ZEROS_BASE, dst + 1536u, 512u);
            } else {
                if constexpr (real_p < 32) {
                    const uint32_t rem = real_p - 16u;
                    volatile tt_l1_ptr uint32_t* f2 =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(t + 1024u + rem * 32u);
                    volatile tt_l1_ptr uint32_t* f3 =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(t + 1536u + rem * 32u);
                    const uint32_t zwords = (16u - rem) * 8u;
                    for (uint32_t k = 0; k < zwords; ++k) {
                        f2[k] = 0;
                        f3[k] = 0;
                    }
                }
                noc_async_write(t, dst, 2048u);
            }
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out, wt);
    } else if constexpr (num_splits > 1u) {
        // Child split: check whether active via cb_split_o/m/l populated by TRISC, or exit if inactive.
        // Wait for TRISC to push (o, m, l) into local cb_split_o[0..wt-1], cb_split_m[0], cb_split_l[0].
        // Note: TRISC signals inactivity by pushing 1 tile to cb_split_l with 0xFFFFFFFF in word 0?
        // Simpler: BRISC reads meta directly from DRAM to check active_splits (1 page = 64B, overlaps NCRISC).
        constexpr auto out_args = TensorAccessorArgs<0>();
        constexpr auto meta_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
        const auto meta_acc = TensorAccessor(meta_args, get_common_arg_val<uint32_t>(6));
        const uint32_t scratch_addr = get_write_ptr(cb_inv_l);
        noc_async_read_page(0, meta_acc, scratch_addr);
        noc_async_read_barrier();
        const uint32_t start_pos = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch_addr);
        const uint32_t min_win =
            (sliding_window > 0 && start_pos + 1u > sliding_window) ? (start_pos + 1u - sliding_window) : 0u;
        const uint32_t kt_start = (start_pos > 0) ? (min_win / 32u) : 0u;
        const uint32_t kt_end = (start_pos > 0) ? ((start_pos + 31u) / 32u) : 0u;
        const uint32_t num_prefix_chunks = ((kt_end - kt_start) + KC - 1u) / KC;
        if (num_prefix_chunks < SPLIT_MIN_CHUNKS) {
            return;
        }
        const uint32_t leader_x = get_arg_val<uint32_t>(0);
        const uint32_t leader_y = get_arg_val<uint32_t>(1);
        const uint32_t slot = sp - 1u;

        // Wait for leader ready semaphore AND local TRISC partial results
        volatile tt_l1_ptr uint32_t* ready_sem =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_ready_id));
        noc_semaphore_wait(ready_sem, 1u);
        noc_semaphore_set(ready_sem, 0u);

        cb_wait_front(cb_split_o, wt);
        cb_wait_front(cb_split_m, 1);
        cb_wait_front(cb_split_l, 1);
        const uint32_t o_src = get_read_ptr(cb_split_o);
        const uint32_t m_src = get_read_ptr(cb_split_m);
        const uint32_t l_src = get_read_ptr(cb_split_l);

        // Identical CB layout across all cores: leader's cb_split_* base addresses match local write ptrs at reset
        const uint32_t dst_o_base = o_src;
        const uint32_t dst_m_base = m_src;
        const uint32_t dst_l_base = l_src;
        noc_async_write(o_src, get_noc_addr(leader_x, leader_y, dst_o_base + slot * wt * 4096u), wt * 4096u);
        noc_async_write(m_src, get_noc_addr(leader_x, leader_y, dst_m_base + slot * 4096u), 4096u);
        noc_async_write(l_src, get_noc_addr(leader_x, leader_y, dst_l_base + slot * 4096u), 4096u);
        noc_async_write_barrier();

        const uint32_t done_sem_addr = get_semaphore(sem_done_id);
        noc_semaphore_inc(get_noc_addr(leader_x, leader_y, done_sem_addr), 1u);

        cb_pop_front(cb_split_o, wt);
        cb_pop_front(cb_split_m, 1);
        cb_pop_front(cb_split_l, 1);
    }

#else  // TRISC
    compute_kernel_hw_startup(cb_q, cb_k, cb_s);
    cb_wait_front(cb_meta, 1);
    const uint32_t active = read_tile_value(cb_meta, 0, 0);
    if (active == 0u) {
        cb_pop_front(cb_meta, 1);
        return;
    }
    const uint32_t ch_begin = read_tile_value(cb_meta, 0, 1);
    const uint32_t ch_count = read_tile_value(cb_meta, 0, 2);
    const uint32_t num_prefix_tiles = read_tile_value(cb_meta, 0, 3);
    const uint32_t has_tail = read_tile_value(cb_meta, 0, 4);
    const uint32_t left_mask_tiles = read_tile_value(cb_meta, 0, 5);
    const uint32_t active_splits = read_tile_value(cb_meta, 0, 6);
    cb_pop_front(cb_meta, 1);

    cb_wait_front(cb_scaler, 1);
    cb_wait_front(cb_q, wt);
    if (sp == 0u) {
        cb_wait_front(cb_cand_mask, 1);
        cb_wait_front(cb_gate, wt);
    }
    if (has_tail != 0u) {
        cb_wait_front(cb_tail_mask, 1);
    }
    if (left_mask_tiles > 0u) {
        cb_wait_front(cb_swa_mask, 2);
    }

    uint32_t m_cur = cb_m0, m_nxt = cb_m1;
    uint32_t l_cur = cb_l0, l_nxt = cb_l1;
    uint32_t o_cur = cb_o0, o_nxt = cb_o1;

    const uint32_t total_local_chunks = ch_count + (sp == 0u ? 1u : 0u);
    for (uint32_t local_idx = 0; local_idx < total_local_chunks; ++local_idx) {
        const bool is_cand = (sp == 0u) && (local_idx == ch_count);
        const uint32_t ci = ch_begin + local_idx;
        const uint32_t kb = ci * KC;
        const uint32_t c = is_cand ? 1u : ((num_prefix_tiles - kb >= KC) ? KC : (num_prefix_tiles - kb));
        const bool is_last_local_prefix = (!is_cand) && (local_idx + 1u == ch_count);

        // 1. S = (Q @ K^T) * scale -> cb_s
        cb_wait_front(cb_k, KC * wt);
        reconfig_data_format(cb_k, cb_q);
        pack_reconfig_data_format(cb_s);
        matmul_init(cb_q, cb_k, /*transpose=*/1);
        cb_reserve_back(cb_s, KC);
        tile_regs_acquire();
        for (uint32_t j = 0; j < c; ++j) {
            for (uint32_t w = 0; w < wt; ++w) {
                matmul_tiles(cb_q, cb_k, w, j * wt + w, j);
            }
        }
        binop_with_scalar_tile_init();
        for (uint32_t j = 0; j < c; ++j) {
            mul_unary_tile(j, scale_bits);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < KC; ++j) {
            pack_tile(j < c ? j : 0, cb_s);
        }
        tile_regs_release();
        cb_push_back(cb_s, KC);
        cb_pop_front(cb_k, KC * wt);

        auto add_mask_to_s = [&](uint32_t mask_cb, uint32_t mask_tile_idx, uint32_t target_j) {
            cb_wait_front(cb_s, KC);
            reconfig_data_format(cb_s, mask_cb);
            pack_reconfig_data_format(cb_inv_l);
            add_init(cb_s, mask_cb, /*acc_to_dest=*/false);
            cb_reserve_back(cb_inv_l, 1);
            tile_regs_acquire();
            add_tiles(cb_s, mask_cb, target_j, mask_tile_idx, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_inv_l);
            tile_regs_release();
            cb_push_back(cb_inv_l, 1);

            cb_wait_front(cb_inv_l, 1);
            reconfig_data_format(cb_s, cb_s);
            pack_reconfig_data_format(cb_s);
            copy_init(cb_s);
            tile_regs_acquire();
            for (uint32_t j = 0; j < c; ++j) {
                if (j == target_j) {
                    copy_tile(cb_inv_l, 0, j);
                } else {
                    copy_tile(cb_s, j, j);
                }
            }
            tile_regs_commit();
            cb_pop_front(cb_s, KC);
            cb_pop_front(cb_inv_l, 1);
            cb_reserve_back(cb_s, KC);
            tile_regs_wait();
            for (uint32_t j = 0; j < KC; ++j) {
                pack_tile(j < c ? j : 0, cb_s);
            }
            tile_regs_release();
            cb_push_back(cb_s, KC);
        };

        if (is_cand) {
            add_mask_to_s(cb_cand_mask, 0, 0);
        } else {
            if (sp == 0u && local_idx == 0u && left_mask_tiles > 0u) {
                add_mask_to_s(cb_swa_mask, 0, 0);
                if (left_mask_tiles > 1u && c > 1u) {
                    add_mask_to_s(cb_swa_mask, 1, 1);
                }
            }
            if (is_last_local_prefix && has_tail != 0u) {
                add_mask_to_s(cb_tail_mask, 0, c - 1u);
            }
        }

        // 2. Row-max + alpha
        cb_wait_front(cb_s, KC);
        if (local_idx == 0u) {
            reconfig_data_format(cb_s, cb_scaler);
            pack_reconfig_data_format(m_cur);
            reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW, true>(cb_s, cb_scaler, m_cur);
            cb_reserve_back(m_cur, 1);
            tile_regs_acquire();
            for (uint32_t j = 0; j < c; ++j) {
                reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW, true>(cb_s, cb_scaler, j, 0, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, m_cur);
            tile_regs_release();
            reduce_uninit();
            cb_push_back(m_cur, 1);
        } else {
            cb_wait_front(m_cur, 1);
            reconfig_data_format(cb_s, cb_scaler);
            pack_reconfig_data_format(m_nxt);
            reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW, true>(cb_s, cb_scaler, m_nxt);
            cb_reserve_back(m_nxt, 1);
            cb_reserve_back(cb_alpha, 1);
            tile_regs_acquire();
            for (uint32_t j = 0; j < c; ++j) {
                reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW, true>(cb_s, cb_scaler, j, 0, 0);
            }
            reduce_uninit();
            reconfig_data_format_srca(m_cur);
            copy_init(m_cur);
            copy_tile(m_cur, 0, 1);
            binary_max_tile_init();
            binary_max_tile(0, 1, 0, VectorMode::C);
            sub_binary_tile_init();
            sub_binary_tile(1, 0, 1);
            exp_tile_init();
            exp_tile(1, VectorMode::C);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, m_nxt);
            pack_tile(1, cb_alpha);
            tile_regs_release();
            cb_push_back(m_nxt, 1);
            cb_push_back(cb_alpha, 1);
            cb_pop_front(m_cur, 1);
            uint32_t tmp = m_cur; m_cur = m_nxt; m_nxt = tmp;
        }

        // 3. P = exp(S - m_cur) -> cb_p
        cb_wait_front(m_cur, 1);
        reconfig_data_format(cb_s, m_cur);
        pack_reconfig_data_format(cb_p);
        sub_bcast_cols_init(cb_s, m_cur);
        exp_tile_init();
        cb_reserve_back(cb_p, KC);
        tile_regs_acquire();
        for (uint32_t j = 0; j < c; ++j) {
            sub_tiles_bcast_cols(cb_s, m_cur, j, 0, j);
            exp_tile(j);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < KC; ++j) {
            pack_tile(j < c ? j : 0, cb_p);
        }
        tile_regs_release();
        cb_push_back(cb_p, KC);
        cb_pop_front(cb_s, KC);

        // 4. l_chunk
        cb_wait_front(cb_p, KC);
        const uint32_t l_dst = (local_idx == 0u) ? l_cur : cb_l_cur;
        reconfig_data_format(cb_p, cb_scaler);
        pack_reconfig_data_format(l_dst);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_p, cb_scaler, l_dst);
        cb_reserve_back(l_dst, 1);
        tile_regs_acquire();
        for (uint32_t j = 0; j < c; ++j) {
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_p, cb_scaler, j, 0, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, l_dst);
        tile_regs_release();
        reduce_uninit();
        cb_push_back(l_dst, 1);

        if (local_idx > 0u) {
            cb_wait_front(l_cur, 1);
            cb_wait_front(cb_alpha, 1);
            cb_wait_front(cb_l_cur, 1);
            reconfig_data_format(l_cur, cb_alpha);
            pack_reconfig_data_format(l_nxt);
            mul_init(l_cur, cb_alpha, /*acc_to_dest=*/false);
            cb_reserve_back(l_nxt, 1);
            tile_regs_acquire();
            mul_tiles(l_cur, cb_alpha, 0, 0, 0);
            copy_init(cb_l_cur);
            copy_tile(cb_l_cur, 0, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, l_nxt);
            tile_regs_release();
            cb_push_back(l_nxt, 1);
            cb_pop_front(l_cur, 1);
            cb_pop_front(cb_l_cur, 1);
            uint32_t tmp = l_cur; l_cur = l_nxt; l_nxt = tmp;
        }

        // 5. PV = P @ V
        cb_wait_front(cb_v, KC * wt);
        const uint32_t pv_dst = (local_idx == 0u) ? o_cur : cb_pv;
        reconfig_data_format(cb_v, cb_p);
        pack_reconfig_data_format(pv_dst);
        matmul_init(cb_p, cb_v, /*transpose=*/0);
        cb_reserve_back(pv_dst, wt);
        tile_regs_acquire();
        for (uint32_t j = 0; j < c; ++j) {
            for (uint32_t w = 0; w < wt; ++w) {
                matmul_tiles(cb_p, cb_v, j, j * wt + w, w);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t w = 0; w < wt; ++w) {
            pack_tile(w, pv_dst);
        }
        tile_regs_release();
        cb_push_back(pv_dst, wt);
        cb_pop_front(cb_p, KC);
        cb_pop_front(cb_v, KC * wt);

        if (local_idx > 0u) {
            cb_wait_front(o_cur, wt);
            cb_wait_front(cb_pv, wt);
            reconfig_data_format(o_cur, cb_alpha);
            pack_reconfig_data_format(o_nxt);
            cb_reserve_back(o_nxt, wt);
            for (uint32_t w0 = 0; w0 < wt; w0 += 2u) {
                const uint32_t bw = (wt - w0 >= 2u) ? 2u : 1u;
                mul_bcast_cols_init(o_cur, cb_alpha);
                tile_regs_acquire();
                for (uint32_t i = 0; i < bw; ++i) {
                    mul_tiles_bcast_cols(o_cur, cb_alpha, w0 + i, 0, i);
                }
                copy_init(cb_pv);
                for (uint32_t i = 0; i < bw; ++i) {
                    copy_tile(cb_pv, w0 + i, 2u + i);
                }
                add_binary_tile_init();
                for (uint32_t i = 0; i < bw; ++i) {
                    add_binary_tile(i, 2u + i, i);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < bw; ++i) {
                    pack_tile(i, o_nxt);
                }
                tile_regs_release();
            }
            cb_push_back(o_nxt, wt);
            cb_pop_front(o_cur, wt);
            cb_pop_front(cb_pv, wt);
            cb_pop_front(cb_alpha, 1);
            uint32_t tmp = o_cur; o_cur = o_nxt; o_nxt = tmp;
        }
    }

    if (sp > 0u) {
        // Child split: copy (o_cur, m_cur, l_cur) -> (cb_split_o, cb_split_m, cb_split_l) for BRISC send!
        cb_wait_front(o_cur, wt);
        cb_wait_front(m_cur, 1);
        cb_wait_front(l_cur, 1);
        reconfig_data_format(o_cur, o_cur);
        pack_reconfig_data_format(cb_split_o);
        copy_init(o_cur);
        cb_reserve_back(cb_split_o, wt);
        tile_regs_acquire();
        for (uint32_t w = 0; w < wt; ++w) {
            copy_tile(o_cur, w, w);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t w = 0; w < wt; ++w) {
            pack_tile(w, cb_split_o);
        }
        tile_regs_release();
        cb_push_back(cb_split_o, wt);

        cb_reserve_back(cb_split_m, 1);
        cb_reserve_back(cb_split_l, 1);
        tile_regs_acquire();
        copy_tile(m_cur, 0, 0);
        copy_tile(l_cur, 0, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_split_m);
        pack_tile(1, cb_split_l);
        tile_regs_release();
        cb_push_back(cb_split_m, 1);
        cb_push_back(cb_split_l, 1);

        cb_pop_front(o_cur, wt);
        cb_pop_front(m_cur, 1);
        cb_pop_front(l_cur, 1);
        cb_pop_front(cb_q, wt);
        if (has_tail != 0u) {
            cb_pop_front(cb_tail_mask, 1);
        }
        cb_pop_front(cb_scaler, 1);
        return;
    }

    // Leader: merge child splits 1 .. active_splits-1 into (o_cur, m_cur, l_cur)
    if constexpr (num_splits > 1u) {
        if (active_splits > 1u) {
            cb_wait_front(cb_split_o, (num_splits - 1u) * wt);
            cb_wait_front(cb_split_m, num_splits - 1u);
            cb_wait_front(cb_split_l, num_splits - 1u);
            for (uint32_t s = 0; s < num_splits - 1u; ++s) {
                cb_wait_front(m_cur, 1);
                cb_wait_front(l_cur, 1);
                cb_wait_front(o_cur, wt);

                // m_new = max(m_cur, m_s); alpha = exp(m_cur - m_new); beta = exp(m_s - m_new)
                reconfig_data_format(m_cur, cb_split_m);
                pack_reconfig_data_format(m_nxt);
                copy_init(m_cur);
                cb_reserve_back(m_nxt, 1);
                cb_reserve_back(cb_alpha, 1);
                cb_reserve_back(cb_beta, 1);
                tile_regs_acquire();
                copy_tile(m_cur, 0, 1);             // DST[1] = m_cur
                copy_init(cb_split_m);
                copy_tile(cb_split_m, s, 2);        // DST[2] = m_s
                binary_max_tile_init();
                binary_max_tile(1, 2, 0, VectorMode::C);  // DST[0] = m_new
                sub_binary_tile_init();
                sub_binary_tile(1, 0, 1);           // DST[1] = m_cur - m_new
                sub_binary_tile(2, 0, 2);           // DST[2] = m_s - m_new
                exp_tile_init();
                exp_tile(1, VectorMode::C);         // DST[1] = alpha
                exp_tile(2, VectorMode::C);         // DST[2] = beta
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, m_nxt);
                pack_tile(1, cb_alpha);
                pack_tile(2, cb_beta);
                tile_regs_release();
                cb_push_back(m_nxt, 1);
                cb_push_back(cb_alpha, 1);
                cb_push_back(cb_beta, 1);
                cb_pop_front(m_cur, 1);
                uint32_t tmp_m = m_cur; m_cur = m_nxt; m_nxt = tmp_m;

                // l_nxt = l_cur * alpha + l_s * beta
                cb_wait_front(cb_alpha, 1);
                cb_wait_front(cb_beta, 1);
                reconfig_data_format(l_cur, cb_alpha);
                pack_reconfig_data_format(l_nxt);
                cb_reserve_back(l_nxt, 1);
                tile_regs_acquire();
                mul_init(l_cur, cb_alpha, /*acc_to_dest=*/false);
                mul_tiles(l_cur, cb_alpha, 0, 0, 0);
                mul_init(cb_split_l, cb_beta, /*acc_to_dest=*/false);
                mul_tiles(cb_split_l, cb_beta, s, 0, 1);
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, l_nxt);
                tile_regs_release();
                cb_push_back(l_nxt, 1);
                cb_pop_front(l_cur, 1);
                uint32_t tmp_l = l_cur; l_cur = l_nxt; l_nxt = tmp_l;

                // o_nxt[w] = o_cur[w] * alpha + o_s[w] * beta
                reconfig_data_format(o_cur, cb_alpha);
                pack_reconfig_data_format(o_nxt);
                cb_reserve_back(o_nxt, wt);
                for (uint32_t w = 0; w < wt; ++w) {
                    tile_regs_acquire();
                    mul_bcast_cols_init(o_cur, cb_alpha);
                    mul_tiles_bcast_cols(o_cur, cb_alpha, w, 0, 0);
                    mul_bcast_cols_init(cb_split_o, cb_beta);
                    mul_tiles_bcast_cols(cb_split_o, cb_beta, s * wt + w, 0, 1);
                    add_binary_tile_init();
                    add_binary_tile(0, 1, 0);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile(0, o_nxt);
                    tile_regs_release();
                }
                cb_push_back(o_nxt, wt);
                cb_pop_front(o_cur, wt);
                cb_pop_front(cb_alpha, 1);
                cb_pop_front(cb_beta, 1);
                uint32_t tmp_o = o_cur; o_cur = o_nxt; o_nxt = tmp_o;
            }
            cb_pop_front(cb_split_o, (num_splits - 1u) * wt);
            cb_pop_front(cb_split_m, num_splits - 1u);
            cb_pop_front(cb_split_l, num_splits - 1u);
        }
    }

    // 6. Final normalize + fused Sigmoid Gate: out[w] = (o_cur[w] * (1 / l_cur)) * sigmoid(gate[w])
    cb_wait_front(l_cur, 1);
    cb_wait_front(o_cur, wt);
    reconfig_data_format(l_cur, l_cur);
    pack_reconfig_data_format(cb_inv_l);
    copy_init(l_cur);
    cb_reserve_back(cb_inv_l, 1);
    tile_regs_acquire();
    copy_tile(l_cur, 0, 0);
    recip_tile_init();
    recip_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_inv_l);
    tile_regs_release();
    cb_push_back(cb_inv_l, 1);
    cb_pop_front(l_cur, 1);

    cb_wait_front(cb_inv_l, 1);
    pack_reconfig_data_format(cb_out);
    cb_reserve_back(cb_out, wt);
    for (uint32_t w = 0; w < wt; ++w) {
        reconfig_data_format(o_cur, cb_inv_l);
        mul_bcast_cols_init(o_cur, cb_inv_l);
        tile_regs_acquire();
        mul_tiles_bcast_cols(o_cur, cb_inv_l, w, 0, 1);
        reconfig_data_format_srca(cb_gate);
        copy_init(cb_gate);
        copy_tile(cb_gate, w, 0);
        sigmoid_tile_init();
        sigmoid_tile(0);
        mul_binary_tile_init();
        mul_binary_tile(1, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
    }
    cb_push_back(cb_out, wt);

    cb_pop_front(o_cur, wt);
    cb_pop_front(cb_gate, wt);
    cb_pop_front(cb_inv_l, 1);
    cb_pop_front(m_cur, 1);
    cb_pop_front(cb_q, wt);
    cb_pop_front(cb_cand_mask, 1);
    if (has_tail != 0u) {
        cb_pop_front(cb_tail_mask, 1);
    }
    if (left_mask_tiles > 0u) {
        cb_pop_front(cb_swa_mask, 2);
    }
    cb_pop_front(cb_scaler, 1);
#endif
}
