// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Single-dispatch non-causal GQA FlashAttention + Head Concat + 32-row Zero-Pad
// for DFlash2 drafter on Blackhole p150a (KC=4 / 128-key tiled online softmax):
//   Replaces 4x (slice q/k/v/mask + sdpa_decode) + concat + reshape + concat_heads + pad
//   (24 stock ops + 40 MB KV slice copies per layer = 120 ops across 5 layers) with ONE
//   32-core (1 core/Q head) trace-safe kernel that scans ONLY [0 .. valid_len).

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
constexpr uint32_t wt = get_named_compile_time_arg_val("wt");                    // head_dim / 32 (4)
constexpr uint32_t height_tiles = get_named_compile_time_arg_val("height_tiles");// capacity / 32
constexpr uint32_t block = get_named_compile_time_arg_val("block");              // valid Q rows (<=16 or <=32)
constexpr uint32_t grid_width = get_named_compile_time_arg_val("grid_width");
constexpr uint32_t scale_bits = get_named_compile_time_arg_val("scale_bits");    // FP32 bits of 1/sqrt(head_dim)
constexpr uint32_t q_per_kv = num_q_heads / num_kv_heads;
constexpr uint32_t KC = 4;  // 4 K/V tiles (128 keys) per softmax block (fits 4 FP32 DST regs!)

constexpr uint32_t cb_q = 0;         // [wt] BF16: Q head tiles
constexpr uint32_t cb_k = 1;         // [2*KC*wt] BF16: double-buffered K chunk tiles
constexpr uint32_t cb_v = 2;         // [2*KC*wt] BF16: double-buffered V chunk tiles
constexpr uint32_t cb_meta = 3;      // [1] uint32[0]=valid_len
constexpr uint32_t cb_scaler = 4;    // [1] BF16: 1.0f tile
constexpr uint32_t cb_mask = 5;      // [1] FP32: tail mask tile
constexpr uint32_t cb_s = 6;         // [KC] FP32: Q @ K^T * scale (fixed 4-tile CB, push/pop 4)
constexpr uint32_t cb_m0 = 7;        // [1] FP32: running max ping
constexpr uint32_t cb_m1 = 8;        // [1] FP32: running max pong
constexpr uint32_t cb_alpha = 9;     // [1] FP32: exp(m_prev - m_new)
constexpr uint32_t cb_p = 10;        // [KC] BF16: exp(S - m) (fixed 4-tile CB, push/pop 4)
constexpr uint32_t cb_l0 = 11;       // [1] FP32: running sum ping
constexpr uint32_t cb_l1 = 12;       // [1] FP32: running sum pong
constexpr uint32_t cb_l_cur = 13;    // [1] FP32: chunk row sum
constexpr uint32_t cb_o0 = 14;       // [wt] FP32: output accum ping
constexpr uint32_t cb_pv = 15;       // [wt] FP32: P @ V
constexpr uint32_t cb_out = 16;      // [wt] BF16: final normalized output
constexpr uint32_t cb_o1 = 17;       // [wt] FP32: output accum pong
constexpr uint32_t cb_inv_l = 18;    // [1] FP32: 1 / l_final (also reused as 1-tile FP32 scratch)
}  // namespace

void kernel_main() {
    ink_set_read_vc();
    const uint32_t core_id = get_absolute_logical_y() * grid_width + get_absolute_logical_x();
    if (core_id >= num_q_heads) {
        return;
    }
    const uint32_t qh = core_id;
    const uint32_t kvh = qh / q_per_kv;

#if defined(COMPILE_FOR_NCRISC)
    constexpr auto q_args = TensorAccessorArgs<0>();
    constexpr auto kc_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto vc_args = TensorAccessorArgs<kc_args.next_compile_time_args_offset()>();
    constexpr auto vlen_args = TensorAccessorArgs<vc_args.next_compile_time_args_offset()>();
    const auto q_acc = TensorAccessor(q_args, get_common_arg_val<uint32_t>(0));
    const auto kc_acc = TensorAccessor(kc_args, get_common_arg_val<uint32_t>(1));
    const auto vc_acc = TensorAccessor(vc_args, get_common_arg_val<uint32_t>(2));
    const auto vlen_acc = TensorAccessor(vlen_args, get_common_arg_val<uint32_t>(3));

    cb_reserve_back(cb_meta, 1);
    cb_reserve_back(cb_q, wt);
    const uint32_t meta_ptr = get_write_ptr(cb_meta);
    const uint32_t q_ptr = get_write_ptr(cb_q);
    noc_async_read_page(0, vlen_acc, meta_ptr);
    for (uint32_t w = 0; w < wt; ++w) {
        noc_async_read_page(qh * wt + w, q_acc, q_ptr + w * 2048);
    }

    cb_reserve_back(cb_scaler, 1);
    volatile tt_l1_ptr uint32_t* sc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_scaler));
    for (uint32_t i = 0; i < 512; ++i) {
        sc[i] = 0x3f803f80u;
    }
    cb_push_back(cb_scaler, 1);

    noc_async_read_barrier();
    uint32_t valid_len = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta_ptr);
    const uint32_t max_len = height_tiles * 32;
    if (valid_len == 0) {
        valid_len = 1;
    } else if (valid_len > max_len) {
        valid_len = max_len;
    }
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta_ptr) = valid_len;
    cb_push_back(cb_meta, 1);
    cb_push_back(cb_q, wt);

    const uint32_t num_k_tiles = (valid_len + 31) / 32;
    const uint32_t tail = valid_len & 31;
    if (tail != 0) {
        cb_reserve_back(cb_mask, 1);
        volatile tt_l1_ptr uint32_t* mp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_mask));
        constexpr uint32_t NEG_INF_F32 = 0xc61c4000u;  // -10000.0f
        for (uint32_t f = 0; f < 4; ++f) {
            const uint32_t c0 = (f & 1) * 16;
            volatile tt_l1_ptr uint32_t* fp = mp + f * 256;
            for (uint32_t r = 0; r < 16; ++r) {
                for (uint32_t c = 0; c < 16; ++c) {
                    fp[r * 16 + c] = ((c0 + c) < tail) ? 0x00000000u : NEG_INF_F32;
                }
            }
        }
        cb_push_back(cb_mask, 1);
    }

    // Stream K/V in KC-tile chunks (fixed KC*wt push per chunk so ring pointers never misalign)
    const uint32_t kv_head_tile_base = kvh * height_tiles * wt;
    for (uint32_t kb = 0; kb < num_k_tiles; kb += KC) {
        const uint32_t c = (num_k_tiles - kb >= KC) ? KC : (num_k_tiles - kb);
        cb_reserve_back(cb_k, KC * wt);
        cb_reserve_back(cb_v, KC * wt);
        const uint32_t k_ptr = get_write_ptr(cb_k);
        const uint32_t v_ptr = get_write_ptr(cb_v);
        for (uint32_t j = 0; j < c; ++j) {
            const uint32_t tbase = kv_head_tile_base + (kb + j) * wt;
            const uint32_t off = j * wt * 2048;
            for (uint32_t w = 0; w < wt; ++w) {
                noc_async_read_page(tbase + w, kc_acc, k_ptr + off + w * 2048);
                noc_async_read_page(tbase + w, vc_acc, v_ptr + off + w * 2048);
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_k, KC * wt);
        cb_push_back(cb_v, KC * wt);
    }

#elif defined(COMPILE_FOR_BRISC)
    constexpr auto out_args = TensorAccessorArgs<0>();
    const auto out_acc = TensorAccessor(out_args, get_common_arg_val<uint32_t>(4));

    cb_wait_front(cb_out, wt);
    const uint32_t out_ptr = get_read_ptr(cb_out);
    for (uint32_t w = 0; w < wt; ++w) {
        const uint32_t t = out_ptr + w * 2048;
        const uint64_t dst = out_acc.get_noc_addr(qh * wt + w);
        if constexpr (block <= 16) {
            if constexpr (block < 16) {
                volatile tt_l1_ptr uint32_t* f0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(t + block * 32);
                volatile tt_l1_ptr uint32_t* f1 =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(t + 512 + block * 32);
                constexpr uint32_t zwords = (16 - block) * 8;
                for (uint32_t k = 0; k < zwords; ++k) {
                    f0[k] = 0;
                    f1[k] = 0;
                }
            }
            noc_async_write(t, dst, 1024);
            noc_async_write(MEM_ZEROS_BASE, dst + 1024, 512);
            noc_async_write(MEM_ZEROS_BASE, dst + 1536, 512);
        } else {
            if constexpr (block < 32) {
                const uint32_t rem = block - 16;
                volatile tt_l1_ptr uint32_t* f2 =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(t + 1024 + rem * 32);
                volatile tt_l1_ptr uint32_t* f3 =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(t + 1536 + rem * 32);
                const uint32_t zwords = (16 - rem) * 8;
                for (uint32_t k = 0; k < zwords; ++k) {
                    f2[k] = 0;
                    f3[k] = 0;
                }
            }
            noc_async_write(t, dst, 2048);
        }
    }
    noc_async_write_barrier();
    cb_pop_front(cb_out, wt);

#else  // TRISC
    compute_kernel_hw_startup(cb_q, cb_k, cb_s);
    cb_wait_front(cb_scaler, 1);
    cb_wait_front(cb_meta, 1);
    const uint32_t valid_len = read_tile_value(cb_meta, 0, 0);
    cb_pop_front(cb_meta, 1);
    const uint32_t num_k_tiles = (valid_len + 31) / 32;
    const uint32_t tail = valid_len & 31;
    cb_wait_front(cb_q, wt);
    if (tail != 0) {
        cb_wait_front(cb_mask, 1);
    }

    uint32_t m_cur = cb_m0, m_nxt = cb_m1;
    uint32_t l_cur = cb_l0, l_nxt = cb_l1;
    uint32_t o_cur = cb_o0, o_nxt = cb_o1;

    uint32_t chunk_idx = 0;
    for (uint32_t kb = 0; kb < num_k_tiles; kb += KC, ++chunk_idx) {
        const uint32_t c = (num_k_tiles - kb >= KC) ? KC : (num_k_tiles - kb);
        const bool is_last = (kb + c >= num_k_tiles);

        // 1. S[0..c-1] = (Q @ K[0..c-1]^T) * scale -> cb_s (FP32, fixed push KC)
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

        // Apply tail mask on last valid tile j = c - 1 if valid_len % 32 != 0
        if (tail != 0 && is_last) {
            cb_wait_front(cb_s, KC);
            reconfig_data_format(cb_s, cb_mask);
            pack_reconfig_data_format(cb_inv_l);
            add_init(cb_s, cb_mask, /*acc_to_dest=*/false);
            cb_reserve_back(cb_inv_l, 1);
            tile_regs_acquire();
            add_tiles(cb_s, cb_mask, c - 1, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_inv_l);
            tile_regs_release();
            cb_push_back(cb_inv_l, 1);

            // Rebuild cb_s[0..c-1] with masked last tile in cb_s (via copy into DST -> pack back)
            cb_wait_front(cb_inv_l, 1);
            reconfig_data_format(cb_s, cb_s);
            pack_reconfig_data_format(cb_s);
            copy_init(cb_s);
            tile_regs_acquire();
            for (uint32_t j = 0; j + 1 < c; ++j) {
                copy_tile(cb_s, j, j);
            }
            copy_tile(cb_inv_l, 0, c - 1);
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
        }

        // 2. Fused row-max over all c tiles + (if chunk_idx > 0) m_new = max(m_cur, m_chunk) & alpha = exp(m_cur - m_new)
        cb_wait_front(cb_s, KC);
        if (chunk_idx == 0) {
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
            copy_tile(m_cur, 0, 1);                      // DST[1] = m_prev
            binary_max_tile_init();
            binary_max_tile(0, 1, 0, VectorMode::C);     // DST[0] = m_new = max(m_chunk, m_prev)
            sub_binary_tile_init();
            sub_binary_tile(1, 0, 1);                    // DST[1] = m_prev - m_new
            exp_tile_init();
            exp_tile(1, VectorMode::C);                  // DST[1] = alpha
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

        // 3. P[0..c-1] = exp(S[0..c-1] - m_cur) -> cb_p (BF16, fixed push KC)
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

        // 4. l_chunk = sum_{j=0..c-1} row_sum(P[j]) -> l_cur (chunk 0) or cb_l_cur (chunk > 0)
        cb_wait_front(cb_p, KC);
        const uint32_t l_dst = (chunk_idx == 0) ? l_cur : cb_l_cur;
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

        if (chunk_idx > 0) {
            // l_nxt = l_cur * alpha + cb_l_cur (ping-pong, 1 FPU mul + 1 SFPU add in same DEST!)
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

        // 5. PV[0..wt-1] = sum_{j=0..c-1} P[j] @ V[j]
        cb_wait_front(cb_v, KC * wt);
        const uint32_t pv_dst = (chunk_idx == 0) ? o_cur : cb_pv;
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

        if (chunk_idx > 0) {
            // O_nxt = O_cur * alpha + PV (fused in 1 DST acquire per 2 tiles or 1 FPU+SFPU pass!)
            cb_wait_front(o_cur, wt);
            cb_wait_front(cb_pv, wt);
            reconfig_data_format(o_cur, cb_alpha);
            pack_reconfig_data_format(o_nxt);
            cb_reserve_back(o_nxt, wt);
            // Process 2 tiles at a time so DST[0..1] = O*alpha and DST[2..3] = PV fit in 4 FP32 regs!
            for (uint32_t w0 = 0; w0 < wt; w0 += 2) {
                const uint32_t bw = (wt - w0 >= 2) ? 2 : 1;
                mul_bcast_cols_init(o_cur, cb_alpha);
                tile_regs_acquire();
                for (uint32_t i = 0; i < bw; ++i) {
                    mul_tiles_bcast_cols(o_cur, cb_alpha, w0 + i, 0, i);
                }
                copy_init(cb_pv);
                for (uint32_t i = 0; i < bw; ++i) {
                    copy_tile(cb_pv, w0 + i, 2 + i);
                }
                add_binary_tile_init();
                for (uint32_t i = 0; i < bw; ++i) {
                    add_binary_tile(i, 2 + i, i);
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

    // 6. Final normalize: out = o_cur * (1 / l_cur) -> cb_out (BF16)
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
    reconfig_data_format(o_cur, cb_inv_l);
    pack_reconfig_data_format(cb_out);
    mul_bcast_cols_init(o_cur, cb_inv_l);
    cb_reserve_back(cb_out, wt);
    tile_regs_acquire();
    for (uint32_t w = 0; w < wt; ++w) {
        mul_tiles_bcast_cols(o_cur, cb_inv_l, w, 0, w);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t w = 0; w < wt; ++w) {
        pack_tile(w, cb_out);
    }
    tile_regs_release();
    cb_push_back(cb_out, wt);

    cb_pop_front(o_cur, wt);
    cb_pop_front(cb_inv_l, 1);
    cb_pop_front(m_cur, 1);
    cb_pop_front(cb_q, wt);
    if (tail != 0) {
        cb_pop_front(cb_mask, 1);
    }
    cb_pop_front(cb_scaler, 1);
#endif
}
