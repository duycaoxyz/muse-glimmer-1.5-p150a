// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Fused DFlash2 Attention Prep + KV Cache Scatter kernel on Blackhole p150a:
// Replaces split_qkv + 3x slice + weighted Q/K per-head RMSNorm + Q/K half-split RoPE +
// layout conversions + fixed_kv_update (~14 stock ops/layer) with ONE multi-core L1 kernel.
//
// Modes:
//   kv_only == 0 (propose):
//     qkv [1, 1, 32, (num_q_heads + 2*num_kv_heads)*head_dim] TILE BF16
//     -> q_out [1, num_q_heads, 32, head_dim] TILE BF16 (normed + roped)
//     -> k_cache, v_cache [1, num_kv_heads, capacity, head_dim] TILE BF16 (in-place scatter at write_pos[0..block-1])
//   kv_only == 1 (append):
//     kv [1, 1, 32, 2*num_kv_heads*head_dim] TILE BF16
//     -> k_cache, v_cache [1, num_kv_heads, capacity, head_dim] TILE BF16 (in-place scatter at write_pos[0..block-1])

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
constexpr uint32_t kv_only = get_named_compile_time_arg_val("kv_only");
constexpr uint32_t num_q_heads = get_named_compile_time_arg_val("num_q_heads");
constexpr uint32_t num_kv_heads = get_named_compile_time_arg_val("num_kv_heads");
constexpr uint32_t wt = get_named_compile_time_arg_val("wt");            // head_dim / 32 (4 for D=128)
constexpr uint32_t half_wt = wt / 2;
constexpr uint32_t height_tiles = get_named_compile_time_arg_val("height_tiles");  // capacity / 32
constexpr uint32_t has_rope = get_named_compile_time_arg_val("has_rope");
constexpr uint32_t block = get_named_compile_time_arg_val("block");      // 1..32
constexpr uint32_t grid_width = get_named_compile_time_arg_val("grid_width");
constexpr uint32_t inv_hd_bits = get_named_compile_time_arg_val("inv_hd_bits");
constexpr uint32_t eps_bits = get_named_compile_time_arg_val("eps_bits");

constexpr uint32_t cb_in = 0;       // [wt] BF16: head input tiles from qkv/kv
constexpr uint32_t cb_w = 1;        // [wt] BF16: q_norm or k_norm weight tiles
constexpr uint32_t cb_cos = 2;      // [wt] BF16: cos tiles
constexpr uint32_t cb_sin = 3;      // [wt] BF16: sin tiles
constexpr uint32_t cb_scaler = 4;   // [1]  BF16: 1.0f tile for REDUCE_ROW
constexpr uint32_t cb_sq = 5;       // [1]  FP32: sum of squares across wt tiles
constexpr uint32_t cb_inv = 6;      // [1]  BF16: inv_rms in col 0
constexpr uint32_t cb_tmp = 7;      // [wt] BF16: in * inv_rms
constexpr uint32_t cb_norm = 8;     // [wt] BF16: (in * inv_rms) * w
constexpr uint32_t cb_pos = 9;      // [1]  BRISC scratch for write_pos
constexpr uint32_t cb_out = 16;     // [wt] BF16: final output tiles (norm+rope or raw V)
}  // namespace

void kernel_main() {
    ink_set_read_vc();
    const uint32_t core_id = get_absolute_logical_y() * grid_width + get_absolute_logical_x();
    const uint32_t total_heads = (kv_only != 0) ? (2 * num_kv_heads) : (num_q_heads + 2 * num_kv_heads);
    if (core_id >= total_heads) {
        return;
    }
    const bool is_q = (kv_only == 0) && (core_id < num_q_heads);
    const uint32_t kv_base = (kv_only != 0) ? 0 : num_q_heads;
    const bool is_k = (!is_q) && (core_id < kv_base + num_kv_heads);
    const bool is_v = (!is_q) && (!is_k);
    const uint32_t local_h = is_q ? core_id : (is_k ? (core_id - kv_base) : (core_id - kv_base - num_kv_heads));
    const uint32_t src_tile_base = core_id * wt;

#if defined(COMPILE_FOR_NCRISC)
    constexpr auto qkv_args = TensorAccessorArgs<0>();
    constexpr auto qn_args = TensorAccessorArgs<qkv_args.next_compile_time_args_offset()>();
    constexpr auto kn_args = TensorAccessorArgs<qn_args.next_compile_time_args_offset()>();
    constexpr auto cos_args = TensorAccessorArgs<kn_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
    const auto qkv_acc = TensorAccessor(qkv_args, get_common_arg_val<uint32_t>(0));
    const auto qn_acc = TensorAccessor(qn_args, get_common_arg_val<uint32_t>(1));
    const auto kn_acc = TensorAccessor(kn_args, get_common_arg_val<uint32_t>(2));
    const auto cos_acc = TensorAccessor(cos_args, get_common_arg_val<uint32_t>(3));
    const auto sin_acc = TensorAccessor(sin_args, get_common_arg_val<uint32_t>(4));

    if (is_v) {
        cb_reserve_back(cb_out, wt);
        const uint32_t dst = get_write_ptr(cb_out);
        for (uint32_t t = 0; t < wt; ++t) {
            noc_async_read_page(src_tile_base + t, qkv_acc, dst + t * 2048);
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
    cb_reserve_back(cb_w, wt);
    const uint32_t in_ptr = get_write_ptr(cb_in);
    const uint32_t w_ptr = get_write_ptr(cb_w);
    for (uint32_t t = 0; t < wt; ++t) {
        noc_async_read_page(src_tile_base + t, qkv_acc, in_ptr + t * 2048);
        if (is_q) {
            noc_async_read_page(t, qn_acc, w_ptr + t * 2048);
        } else {
            noc_async_read_page(t, kn_acc, w_ptr + t * 2048);
        }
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
    cb_push_back(cb_w, wt);
    if constexpr (has_rope != 0) {
        cb_push_back(cb_cos, wt);
        cb_push_back(cb_sin, wt);
    }

#elif defined(COMPILE_FOR_BRISC)
    constexpr auto q_out_args = TensorAccessorArgs<0>();
    constexpr auto kc_args = TensorAccessorArgs<q_out_args.next_compile_time_args_offset()>();
    constexpr auto vc_args = TensorAccessorArgs<kc_args.next_compile_time_args_offset()>();
    constexpr auto pos_args = TensorAccessorArgs<vc_args.next_compile_time_args_offset()>();
    const auto q_out_acc = TensorAccessor(q_out_args, get_common_arg_val<uint32_t>(5));
    const auto kc_acc = TensorAccessor(kc_args, get_common_arg_val<uint32_t>(6));
    const auto vc_acc = TensorAccessor(vc_args, get_common_arg_val<uint32_t>(7));
    const auto pos_acc = TensorAccessor(pos_args, get_common_arg_val<uint32_t>(8));

    int32_t pos[32];
    if (!is_q) {
        // Overlap reading write_pos with TRISC compute
        cb_reserve_back(cb_pos, 1);
        const uint32_t pbuf = get_write_ptr(cb_pos);
        noc_async_read_page(0, pos_acc, pbuf);
        noc_async_read_barrier();
        volatile tt_l1_ptr int32_t* pp = reinterpret_cast<volatile tt_l1_ptr int32_t*>(pbuf);
        for (uint32_t r = 0; r < block; ++r) {
            pos[r] = pp[r];
        }
        cb_push_back(cb_pos, 1);
        cb_pop_front(cb_pos, 1);
    }

    cb_wait_front(cb_out, wt);
    const uint32_t out_ptr = get_read_ptr(cb_out);

    if (is_q) {
        for (uint32_t w = 0; w < wt; ++w) {
            noc_async_write_page(local_h * wt + w, q_out_acc, out_ptr + w * 2048);
        }
    } else {
        // Scatter rows 0..block-1 directly into k_cache / v_cache [1, num_kv_heads, capacity, head_dim]
        const auto& dst_acc = is_k ? kc_acc : vc_acc;
        for (uint32_t source_row = 0; source_row < block; ++source_row) {
            const int32_t dest_row_s = pos[source_row];
            if (dest_row_s < 0) {
                continue;
            }
            const uint32_t dest_row = static_cast<uint32_t>(dest_row_s);
            const uint32_t dest_tile_y = dest_row / 32;
            const uint32_t dest_tile_row = dest_row % 32;
            const uint32_t src_face_y = source_row / 16;
            const uint32_t src_line = source_row % 16;
            const uint32_t dst_face_y = dest_tile_row / 16;
            const uint32_t dst_line = dest_tile_row % 16;

            for (uint32_t w = 0; w < wt; ++w) {
                const uint32_t cache_tile = (local_h * height_tiles + dest_tile_y) * wt + w;
                const uint32_t tile_base = out_ptr + w * 2048;
                for (uint32_t fx = 0; fx < 2; ++fx) {
                    const uint32_t src_off = (src_face_y * 2 + fx) * 512 + src_line * 32;
                    const uint32_t dst_off = (dst_face_y * 2 + fx) * 512 + dst_line * 32;
                    noc_async_write(tile_base + src_off, dst_acc.get_noc_addr(cache_tile, dst_off), 32);
                }
            }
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
    cb_wait_front(cb_w, wt);

    // 1. Per-head weighted RMSNorm: out = (in * rsqrt(mean(in^2) + eps)) * w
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

    // Step 1a: cb_tmp = cb_in * cb_inv (bcast col 0)
    cb_wait_front(cb_inv, 1);
    reconfig_data_format(cb_in, cb_inv);
    pack_reconfig_data_format(cb_tmp);
    mul_bcast_cols_init(cb_in, cb_inv);
    cb_reserve_back(cb_tmp, wt);
    for (uint32_t t = 0; t < wt; t += 4) {
        const uint32_t b = (wt - t >= 4) ? 4 : (wt - t);
        tile_regs_acquire();
        for (uint32_t i = 0; i < b; ++i) {
            mul_tiles_bcast_cols(cb_in, cb_inv, t + i, 0, i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < b; ++i) {
            pack_tile(i, cb_tmp);
        }
        tile_regs_release();
    }
    cb_push_back(cb_tmp, wt);
    cb_pop_front(cb_in, wt);
    cb_pop_front(cb_inv, 1);

    // Step 1b: norm_dst = cb_tmp * cb_w (bcast row 0)
    constexpr uint32_t norm_dst_cb = (has_rope != 0) ? cb_norm : cb_out;
    cb_wait_front(cb_tmp, wt);
    reconfig_data_format(cb_tmp, cb_w);
    pack_reconfig_data_format(norm_dst_cb);
    mul_bcast_rows_init(cb_tmp, cb_w);
    cb_reserve_back(norm_dst_cb, wt);
    for (uint32_t t = 0; t < wt; t += 4) {
        const uint32_t b = (wt - t >= 4) ? 4 : (wt - t);
        tile_regs_acquire();
        for (uint32_t i = 0; i < b; ++i) {
            mul_tiles_bcast_rows(cb_tmp, cb_w, t + i, t + i, i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < b; ++i) {
            pack_tile(i, norm_dst_cb);
        }
        tile_regs_release();
    }
    cb_push_back(norm_dst_cb, wt);
    cb_pop_front(cb_tmp, wt);
    cb_pop_front(cb_w, wt);

    // 2. Half-split RoPE (if has_rope != 0)
    if constexpr (has_rope != 0) {
        cb_wait_front(cb_norm, wt);
        cb_wait_front(cb_cos, wt);
        cb_wait_front(cb_sin, wt);
        reconfig_data_format(cb_norm, cb_cos);
        pack_reconfig_data_format(cb_out);
        cb_reserve_back(cb_out, wt);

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
