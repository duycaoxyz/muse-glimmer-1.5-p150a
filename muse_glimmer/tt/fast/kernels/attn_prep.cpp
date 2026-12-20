// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Fused target decode Attention Prep kernel for Muse-Glimmer-1.5-30B on Blackhole p150a:
// Replaces split_qkv + Q/K per-head RMSNorm + Q/K half-split RoPE + permute(0,2,1,3) + write_k/v slices
// (13+ stock ops/layer = ~650 ops/step across 52 layers) with ONE multi-core L1 kernel.
//
// Input:
//   qg:  [1, 1, 32, (num_q_heads + 2*num_kv_heads)*head_dim + gate_dim] TILE BF16
//   cos: [1, 1, 32, head_dim] TILE BF16 (used when has_rope != 0)
//   sin: [1, 1, 32, head_dim] TILE BF16 (used when has_rope != 0)
// Outputs:
//   q_out: [1, 32, num_q_heads, head_dim] TILE BF16 (already permuted for paged_sdpa_decode!)
//   k_out: [1, num_kv_heads, 32, head_dim] TILE BF16 (ready for packed_kv_update!)
//   v_out: [1, num_kv_heads, 32, head_dim] TILE BF16 (ready for packed_kv_update!)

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
constexpr uint32_t wt = get_named_compile_time_arg_val("wt");            // head_dim / 32 (2 or 4)
constexpr uint32_t half_wt = wt / 2;
constexpr uint32_t has_rope = get_named_compile_time_arg_val("has_rope");
constexpr uint32_t grid_width = get_named_compile_time_arg_val("grid_width");
constexpr uint32_t inv_hd_bits = get_named_compile_time_arg_val("inv_hd_bits");
constexpr uint32_t eps_bits = get_named_compile_time_arg_val("eps_bits");
constexpr uint32_t real_p = get_named_compile_time_arg_val("real_p");

constexpr uint32_t cb_in = 0;       // [wt] BF16: head input tiles from qg
constexpr uint32_t cb_cos = 1;      // [wt] BF16: cos tiles
constexpr uint32_t cb_sin = 2;      // [wt] BF16: sin tiles
constexpr uint32_t cb_scaler = 3;   // [1]  BF16: 1.0f tile for REDUCE_ROW
constexpr uint32_t cb_sq = 4;       // [1]  FP32: sum of squares across wt tiles
constexpr uint32_t cb_inv = 5;      // [1]  BF16: inv_rms in col 0
constexpr uint32_t cb_norm = 6;     // [wt] BF16: RMS-normalized head tiles
constexpr uint32_t cb_out = 16;     // [wt] BF16: final output tiles (norm+rope or raw V)
}  // namespace

void kernel_main() {
    ink_set_read_vc();
    const uint32_t core_id = get_absolute_logical_y() * grid_width + get_absolute_logical_x();
    const uint32_t total_heads = num_q_heads + 2 * num_kv_heads;
    if (core_id >= total_heads) {
        return;
    }
    const bool is_q = core_id < num_q_heads;
    const bool is_k = (!is_q) && (core_id < num_q_heads + num_kv_heads);
    const bool is_v = (!is_q) && (!is_k);
    const uint32_t local_h = is_q ? core_id : (is_k ? (core_id - num_q_heads) : (core_id - num_q_heads - num_kv_heads));
    const uint32_t src_tile_base = core_id * wt;

#if defined(COMPILE_FOR_NCRISC)
    constexpr auto qg_args = TensorAccessorArgs<0>();
    constexpr auto cos_args = TensorAccessorArgs<qg_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
    const auto qg_acc = TensorAccessor(qg_args, get_common_arg_val<uint32_t>(0));
    const auto cos_acc = TensorAccessor(cos_args, get_common_arg_val<uint32_t>(1));
    const auto sin_acc = TensorAccessor(sin_args, get_common_arg_val<uint32_t>(2));

    if (is_v) {
        // V needs neither RMSNorm nor RoPE: read directly into cb_out for BRISC write.
        cb_reserve_back(cb_out, wt);
        const uint32_t dst = get_write_ptr(cb_out);
        for (uint32_t t = 0; t < wt; ++t) {
            noc_async_read_page(src_tile_base + t, qg_acc, dst + t * 2048);
        }
        noc_async_read_barrier();
        cb_push_back(cb_out, wt);
        return;
    }

    // Fill 1.0f BF16 scaler tile in L1
    cb_reserve_back(cb_scaler, 1);
    volatile tt_l1_ptr uint32_t* sc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_scaler));
    for (uint32_t i = 0; i < 512; ++i) {
        sc[i] = 0x3f803f80u;
    }
    cb_push_back(cb_scaler, 1);

    cb_reserve_back(cb_in, wt);
    const uint32_t in_ptr = get_write_ptr(cb_in);
    for (uint32_t t = 0; t < wt; ++t) {
        noc_async_read_page(src_tile_base + t, qg_acc, in_ptr + t * 2048);
    }
    if constexpr (has_rope != 0) {
        cb_reserve_back(cb_cos, wt);
        cb_reserve_back(cb_sin, wt);
        const uint32_t cos_ptr = get_write_ptr(cb_cos);
        const uint32_t sin_ptr = get_write_ptr(cb_sin);
        for (uint32_t t = 0; t < wt; ++t) {
            noc_async_read_page(t, cos_acc, cos_ptr + t * 2048);
            noc_async_read_page(t, sin_acc, sin_ptr + t * 2048);
        }
    }
    noc_async_read_barrier();
    cb_push_back(cb_in, wt);
    if constexpr (has_rope != 0) {
        cb_push_back(cb_cos, wt);
        cb_push_back(cb_sin, wt);
    }

#elif defined(COMPILE_FOR_BRISC)
    constexpr auto q_args = TensorAccessorArgs<0>();
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    const auto q_acc = TensorAccessor(q_args, get_common_arg_val<uint32_t>(3));
    const auto k_acc = TensorAccessor(k_args, get_common_arg_val<uint32_t>(4));
    const auto v_acc = TensorAccessor(v_args, get_common_arg_val<uint32_t>(5));

    cb_wait_front(cb_out, wt);
    const uint32_t out_ptr = get_read_ptr(cb_out);

    if (is_q) {
        // Permute [1, num_q_heads, 32(P), head_dim] -> [1, 32(P), num_q_heads, head_dim]
        // Core local_h writes row local_h of each position tile p*wt + w for p in [0, real_p).
        const uint32_t dst_face_y = local_h / 16;
        const uint32_t dst_line = local_h % 16;
        for (uint32_t p = 0; p < real_p; ++p) {
            const uint32_t src_face_y = p / 16;
            const uint32_t src_line = p % 16;
            for (uint32_t w = 0; w < wt; ++w) {
                const uint32_t dst_tile = p * wt + w;
                const uint32_t tile_base = out_ptr + w * 2048;
                for (uint32_t fx = 0; fx < 2; ++fx) {
                    const uint32_t src_off = (src_face_y * 2 + fx) * 512 + src_line * 32;
                    const uint32_t dst_off = (dst_face_y * 2 + fx) * 512 + dst_line * 32;
                    noc_async_write(tile_base + src_off, q_acc.get_noc_addr(dst_tile, dst_off), 32);
                }
            }
        }
    } else if (is_k) {
        for (uint32_t w = 0; w < wt; ++w) {
            noc_async_write_page(local_h * wt + w, k_acc, out_ptr + w * 2048);
        }
    } else {
        for (uint32_t w = 0; w < wt; ++w) {
            noc_async_write_page(local_h * wt + w, v_acc, out_ptr + w * 2048);
        }
    }
    noc_async_write_barrier();
    cb_pop_front(cb_out, wt);

#else  // TRISC
    if (is_v) {
        return;
    }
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

    // Collapse 32 cols -> col 0, multiply by 1/head_dim, add eps, rsqrt -> cb_inv (BF16)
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

    // Apply inv_rms to all wt tiles (chunked by 4 to fit FP32 DST for any head_dim)
    constexpr uint32_t norm_dst_cb = (has_rope != 0) ? cb_norm : cb_out;
    cb_wait_front(cb_inv, 1);
    reconfig_data_format(cb_in, cb_inv);
    pack_reconfig_data_format(norm_dst_cb);
    mul_bcast_cols_init(cb_in, cb_inv);
    cb_reserve_back(norm_dst_cb, wt);
    for (uint32_t t = 0; t < wt; t += 4) {
        const uint32_t b = (wt - t >= 4) ? 4 : (wt - t);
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

    // 2. Half-split RoPE (if has_rope != 0):
    //    t < half_wt:  out[t] = norm[t]*cos[t] - norm[t+half_wt]*sin[t]
    //    t >= half_wt: out[t] = norm[t]*cos[t] + norm[t-half_wt]*sin[t]
    if constexpr (has_rope != 0) {
        cb_wait_front(cb_norm, wt);
        cb_wait_front(cb_cos, wt);
        cb_wait_front(cb_sin, wt);
        reconfig_data_format(cb_norm, cb_cos);
        pack_reconfig_data_format(cb_out);
        cb_reserve_back(cb_out, wt);

        // First half: subtraction via SFPU sub_binary_tile in FP32 DST
        for (uint32_t t = 0; t < half_wt; ++t) {
            mul_init(cb_norm, cb_cos, /*acc_to_dest=*/false);
            tile_regs_acquire();
            mul_tiles(cb_norm, cb_cos, t, t, 0);
            mul_tiles(cb_norm, cb_sin, t + half_wt, t, 1);
            sub_binary_tile_init();
            sub_binary_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();
        }
        // Second half: direct FP32 DST accumulation (acc_to_dest=true)
        mul_init(cb_norm, cb_cos, /*acc_to_dest=*/true);
        for (uint32_t t = half_wt; t < wt; ++t) {
            tile_regs_acquire();
            mul_tiles(cb_norm, cb_cos, t, t, 0);
            mul_tiles(cb_norm, cb_sin, t - half_wt, t, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();
        }
        cb_push_back(cb_out, wt);
        cb_pop_front(cb_norm, wt);
        cb_pop_front(cb_cos, wt);
        cb_pop_front(cb_sin, wt);
    }

    cb_pop_front(cb_scaler, 1);
#endif
}
