// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// 8-core bank-striped L1-resident RMSNorm & Fused PostNorm + ResidualAdd + PreNorm
// for single-device Blackhole p150a decode ([1, 1, 32, H], H divisible by 32):
//   - fused == 0: out_norm = RMSNorm(sub, w1, eps1)
//   - fused == 1: out_x    = x + RMSNorm(sub, w1, eps1)
//                 out_norm = RMSNorm(out_x, w2, eps2)
//   - fused == 2: out_x    = x + sub
//                 out_norm = RMSNorm(out_x, w2, eps2)
//
// Each core b in [0, num_cores) sits adjacent to DRAM bank b and owns tiles
// t = b, b + num_cores, ... so all DRAM reads/writes stay local to bank b on NOC0.
// Full FP32 accumulation in DEST and L1 partial sums.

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
constexpr uint32_t fused = get_named_compile_time_arg_val("fused");
constexpr uint32_t num_cores = get_named_compile_time_arg_val("num_cores");
constexpr uint32_t inv_h_bits = get_named_compile_time_arg_val("inv_h_bits");
constexpr uint32_t eps1_bits = get_named_compile_time_arg_val("eps1_bits");
constexpr uint32_t eps2_bits = get_named_compile_time_arg_val("eps2_bits");
constexpr uint32_t sem_gather_id = 0;
constexpr uint32_t sem_bcast_id = 1;

constexpr uint32_t cb_sub = 0;        // [ntiles] BF16: sublayer output (or x if fused==0)
constexpr uint32_t cb_x = 1;          // [ntiles] BF16: residual x (fused==1)
constexpr uint32_t cb_w1 = 2;         // [ntiles] BF16: w1 (post_norm or standalone)
constexpr uint32_t cb_w2 = 3;         // [ntiles] BF16: w2 (next pre_norm, fused==1)
constexpr uint32_t cb_scaler = 4;     // [1] BF16: 1.0f tile for REDUCE_ROW
constexpr uint32_t cb_sq = 5;         // [1] FP32: accumulated sum of squares tile
constexpr uint32_t cb_partial = 6;    // [1] FP32: local REDUCE_ROW partial sum tile
constexpr uint32_t cb_gather = 7;     // [num_cores] FP32: core 0 gather buffer
constexpr uint32_t cb_inv = 8;        // [1] BF16: broadcast inv_rms (col 0), BRISC -> TRISC
constexpr uint32_t cb_inv_local = 9;  // [1] BF16: core 0 TRISC -> core 0 BRISC
constexpr uint32_t cb_tmp = 10;       // [ntiles] BF16: intermediate (in * inv_rms)
constexpr uint32_t cb_tmp2 = 11;      // [ntiles] BF16: intermediate ((in * inv_rms) * w1) for fused add
constexpr uint32_t cb_xnew = 16;      // [ntiles] BF16: x_new = x + norm(sub, w1)
constexpr uint32_t cb_out = 17;       // [ntiles] BF16: out_norm
}  // namespace

void kernel_main() {
    ink_set_read_vc();
    // Per-core runtime args: [rank, ntiles, start_tile, stride]
    const uint32_t rank = get_arg_val<uint32_t>(0);
    const uint32_t ntiles = get_arg_val<uint32_t>(1);
    const uint32_t start_tile = get_arg_val<uint32_t>(2);
    const uint32_t stride = get_arg_val<uint32_t>(3);

#if defined(COMPILE_FOR_NCRISC)
    constexpr auto sub_args = TensorAccessorArgs<0>();
    constexpr auto x_args = TensorAccessorArgs<sub_args.next_compile_time_args_offset()>();
    constexpr auto w1_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto w2_args = TensorAccessorArgs<w1_args.next_compile_time_args_offset()>();
    const auto sub_acc = TensorAccessor(sub_args, get_common_arg_val<uint32_t>(0));
    const auto x_acc = TensorAccessor(x_args, get_common_arg_val<uint32_t>(1));
    const auto w1_acc = TensorAccessor(w1_args, get_common_arg_val<uint32_t>(2));
    const auto w2_acc = TensorAccessor(w2_args, get_common_arg_val<uint32_t>(3));

    // Fill 1.0f BF16 scaler tile in L1 (zero DRAM read)
    cb_reserve_back(cb_scaler, 1);
    volatile tt_l1_ptr uint32_t* sc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_scaler));
    for (uint32_t i = 0; i < 512; ++i) {
        sc[i] = 0x3f803f80u;
    }
    cb_push_back(cb_scaler, 1);

    // Read sub tiles first so TRISC can start Pass 1 immediately
    cb_reserve_back(cb_sub, ntiles);
    uint32_t sub_ptr = get_write_ptr(cb_sub);
    for (uint32_t i = 0; i < ntiles; ++i) {
        noc_async_read_page(start_tile + i * stride, sub_acc, sub_ptr + i * 2048);
    }
    noc_async_read_barrier();
    cb_push_back(cb_sub, ntiles);

    // Read w1 (and x, w2 if fused) while Pass 1 computes
    if constexpr (fused != 2) {
        cb_reserve_back(cb_w1, ntiles);
        uint32_t w1_ptr = get_write_ptr(cb_w1);
        for (uint32_t i = 0; i < ntiles; ++i) {
            noc_async_read_page(start_tile + i * stride, w1_acc, w1_ptr + i * 2048);
        }
    }
    if constexpr (fused != 0) {
        cb_reserve_back(cb_x, ntiles);
        uint32_t x_ptr = get_write_ptr(cb_x);
        for (uint32_t i = 0; i < ntiles; ++i) {
            noc_async_read_page(start_tile + i * stride, x_acc, x_ptr + i * 2048);
        }
        cb_reserve_back(cb_w2, ntiles);
        uint32_t w2_ptr = get_write_ptr(cb_w2);
        for (uint32_t i = 0; i < ntiles; ++i) {
            noc_async_read_page(start_tile + i * stride, w2_acc, w2_ptr + i * 2048);
        }
    }
    noc_async_read_barrier();
    if constexpr (fused != 2) {
        cb_push_back(cb_w1, ntiles);
    }
    if constexpr (fused != 0) {
        cb_push_back(cb_x, ntiles);
        cb_push_back(cb_w2, ntiles);
    }

#elif defined(COMPILE_FOR_BRISC)
    constexpr auto out_x_args = TensorAccessorArgs<0>();
    constexpr auto out_norm_args = TensorAccessorArgs<out_x_args.next_compile_time_args_offset()>();
    const auto out_x_acc = TensorAccessor(out_x_args, get_common_arg_val<uint32_t>(4));
    const auto out_norm_acc = TensorAccessor(out_norm_args, get_common_arg_val<uint32_t>(5));

    const uint32_t sem_gather_addr = get_semaphore(sem_gather_id);
    const uint32_t sem_bcast_addr = get_semaphore(sem_bcast_id);
    volatile tt_l1_ptr uint32_t* sem_gather_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_gather_addr);
    volatile tt_l1_ptr uint32_t* sem_bcast_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_bcast_addr);
    const uint32_t c0_x = get_common_arg_val<uint32_t>(6);
    const uint32_t c0_y = get_common_arg_val<uint32_t>(7);
    const uint32_t gather_base = get_write_ptr(cb_gather);
    const uint32_t inv_base = get_write_ptr(cb_inv);

    auto exchange_inv_rms = [&]() {
        cb_wait_front(cb_partial, 1);
        const uint32_t part_ptr = get_read_ptr(cb_partial);
        if (rank == 0) {
            cb_reserve_back(cb_gather, num_cores);
            const uint32_t g_ptr = get_write_ptr(cb_gather);
            noc_async_write(part_ptr, get_noc_addr(c0_x, c0_y, g_ptr), 4096);
            noc_async_write_barrier();
            if constexpr (num_cores > 1) {
                noc_semaphore_wait(sem_gather_ptr, num_cores - 1);
                noc_semaphore_set(sem_gather_ptr, 0);
            }
            cb_push_back(cb_gather, num_cores);
            cb_pop_front(cb_partial, 1);

            // Wait for core 0 TRISC to compute inv_rms into cb_inv_local (and pop cb_gather)
            cb_wait_front(cb_inv_local, 1);
            const uint32_t inv_src = get_read_ptr(cb_inv_local);
            cb_reserve_back(cb_inv, 1);
            const uint32_t inv_dst = get_write_ptr(cb_inv);
            noc_async_write(inv_src, get_noc_addr(c0_x, c0_y, inv_dst), 2048);
            if constexpr (num_cores > 1) {
                for (uint32_t w = 1; w < num_cores; ++w) {
                    const uint32_t wx = get_common_arg_val<uint32_t>(6 + 2 * w);
                    const uint32_t wy = get_common_arg_val<uint32_t>(7 + 2 * w);
                    noc_async_write(inv_src, get_noc_addr(wx, wy, inv_base), 2048);
                    noc_semaphore_inc(get_noc_addr(wx, wy, sem_bcast_addr), 1);
                }
            }
            noc_async_write_barrier();
            cb_pop_front(cb_inv_local, 1);
            cb_push_back(cb_inv, 1);
        } else {
            const uint64_t dst_addr = get_noc_addr(c0_x, c0_y, gather_base + rank * 4096);
            noc_async_write(part_ptr, dst_addr, 4096);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(c0_x, c0_y, sem_gather_addr), 1);
            cb_pop_front(cb_partial, 1);

            cb_reserve_back(cb_inv, 1);
            noc_semaphore_wait(sem_bcast_ptr, 1);
            noc_semaphore_set(sem_bcast_ptr, 0);
            cb_push_back(cb_inv, 1);
        }
    };

    // Pass 1 reduction (skipped in fused == 2 Add+PreNorm mode)
    if constexpr (fused != 2) {
        exchange_inv_rms();
    }

    if constexpr (fused != 0) {
        // Wait for x_new and issue DRAM writes asynchronously while Pass 2 reduction runs
        cb_wait_front(cb_xnew, ntiles);
        const uint32_t xnew_ptr = get_read_ptr(cb_xnew);
        for (uint32_t i = 0; i < ntiles; ++i) {
            noc_async_write_page(start_tile + i * stride, out_x_acc, xnew_ptr + i * 2048);
        }
        // Pass 2 reduction
        exchange_inv_rms();
    }

    // Write final out_norm tiles to DRAM
    cb_wait_front(cb_out, ntiles);
    const uint32_t out_ptr = get_read_ptr(cb_out);
    for (uint32_t i = 0; i < ntiles; ++i) {
        noc_async_write_page(start_tile + i * stride, out_norm_acc, out_ptr + i * 2048);
    }
    noc_async_write_barrier();
    if constexpr (fused != 0) {
        cb_pop_front(cb_xnew, ntiles);
    }
    cb_pop_front(cb_out, ntiles);

#else  // TRISC
    compute_kernel_hw_startup(cb_sub, cb_sub, cb_sq);
    cb_wait_front(cb_scaler, 1);

    auto compute_partial_sum_sq = [&](uint32_t in_cb) {
        // Accumulate sum_{t=0..ntiles-1} in_cb[t]^2 directly into FP32 DST[0]
        reconfig_data_format(in_cb, in_cb);
        pack_reconfig_data_format(cb_sq);
        mul_init(in_cb, in_cb, /*acc_to_dest=*/true);

        cb_reserve_back(cb_sq, 1);
        tile_regs_acquire();
        for (uint32_t t = 0; t < ntiles; ++t) {
            mul_tiles(in_cb, in_cb, t, t, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_sq);
        tile_regs_release();
        cb_push_back(cb_sq, 1);

        // Collapse 32 columns of cb_sq[0] into col 0 of cb_partial[0] (FP32)
        cb_wait_front(cb_sq, 1);
        cb_reserve_back(cb_partial, 1);
        reconfig_data_format(cb_scaler, cb_sq);
        pack_reconfig_data_format(cb_partial);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_sq, cb_scaler, cb_partial);
        tile_regs_acquire();
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_sq, cb_scaler, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_partial);
        tile_regs_release();
        reduce_uninit();
        cb_pop_front(cb_sq, 1);
        cb_push_back(cb_partial, 1);
    };

    auto finalize_inv_rms_core0 = [&](uint32_t eps_bits_val) {
        if (rank != 0) {
            return;
        }
        cb_wait_front(cb_gather, num_cores);
        cb_reserve_back(cb_inv_local, 1);

        reconfig_data_format(cb_gather, cb_gather);
        pack_reconfig_data_format(cb_inv_local);
        tile_regs_acquire();
        if constexpr (num_cores == 1) {
            copy_init(cb_gather);
            copy_tile(cb_gather, 0, 0);
        } else {
            add_init(cb_gather, cb_gather, /*acc_to_dest=*/true);
            for (uint32_t w = 0; w + 1 < num_cores; w += 2) {
                add_tiles(cb_gather, cb_gather, w, w + 1, 0);
            }
            if constexpr (num_cores % 2 == 1) {
                copy_init(cb_gather);
                copy_tile(cb_gather, num_cores - 1, 1);
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
            }
        }
        binop_with_scalar_tile_init();
        mul_unary_tile(0, inv_h_bits);
        add_unary_tile(0, eps_bits_val);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();

        tile_regs_wait();
        pack_tile(0, cb_inv_local);
        tile_regs_release();
        cb_pop_front(cb_gather, num_cores);
        cb_push_back(cb_inv_local, 1);
    };

    auto apply_norm = [&](uint32_t in_cb, uint32_t w_cb, uint32_t dst_cb) {
        // Step A: cb_tmp[t] = in_cb[t] * cb_inv[0] (bcast col 0)
        reconfig_data_format(in_cb, cb_inv);
        pack_reconfig_data_format(cb_tmp);
        mul_bcast_cols_init(in_cb, cb_inv);
        cb_reserve_back(cb_tmp, ntiles);
        for (uint32_t t = 0; t < ntiles; t += 4) {
            const uint32_t b = (ntiles - t >= 4) ? 4 : (ntiles - t);
            tile_regs_acquire();
            for (uint32_t i = 0; i < b; ++i) {
                mul_tiles_bcast_cols(in_cb, cb_inv, t + i, 0, i);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < b; ++i) {
                pack_tile(i, cb_tmp);
            }
            tile_regs_release();
        }
        cb_push_back(cb_tmp, ntiles);

        // Step B: dst_cb[t] = cb_tmp[t] * w_cb[t] (bcast row 0)
        cb_wait_front(cb_tmp, ntiles);
        reconfig_data_format(cb_tmp, w_cb);
        pack_reconfig_data_format(dst_cb);
        mul_bcast_rows_init(cb_tmp, w_cb);
        cb_reserve_back(dst_cb, ntiles);
        for (uint32_t t = 0; t < ntiles; t += 4) {
            const uint32_t b = (ntiles - t >= 4) ? 4 : (ntiles - t);
            tile_regs_acquire();
            for (uint32_t i = 0; i < b; ++i) {
                mul_tiles_bcast_rows(cb_tmp, w_cb, t + i, t + i, i);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < b; ++i) {
                pack_tile(i, dst_cb);
            }
            tile_regs_release();
        }
        cb_push_back(dst_cb, ntiles);
        cb_pop_front(cb_tmp, ntiles);
    };

    auto add_to_xnew = [&](uint32_t a_cb, uint32_t b_cb) {
        reconfig_data_format(a_cb, b_cb);
        pack_reconfig_data_format(cb_xnew);
        add_init(a_cb, b_cb, /*acc_to_dest=*/false);
        cb_reserve_back(cb_xnew, ntiles);
        for (uint32_t t = 0; t < ntiles; t += 4) {
            const uint32_t b = (ntiles - t >= 4) ? 4 : (ntiles - t);
            tile_regs_acquire();
            for (uint32_t i = 0; i < b; ++i) {
                add_tiles(a_cb, b_cb, t + i, t + i, i);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < b; ++i) {
                pack_tile(i, cb_xnew);
            }
            tile_regs_release();
        }
        cb_push_back(cb_xnew, ntiles);
        cb_pop_front(a_cb, ntiles);
        cb_pop_front(b_cb, ntiles);
    };

    if constexpr (fused == 0) {
        cb_wait_front(cb_sub, ntiles);
        compute_partial_sum_sq(cb_sub);
        finalize_inv_rms_core0(eps1_bits);
        cb_wait_front(cb_inv, 1);
        cb_wait_front(cb_w1, ntiles);
        apply_norm(cb_sub, cb_w1, cb_out);
        cb_pop_front(cb_inv, 1);
        cb_pop_front(cb_sub, ntiles);
        cb_pop_front(cb_w1, ntiles);
    } else if constexpr (fused == 1) {
        // Pass 1: RMSNorm(sub, w1, eps1) -> cb_tmp2
        cb_wait_front(cb_sub, ntiles);
        compute_partial_sum_sq(cb_sub);
        finalize_inv_rms_core0(eps1_bits);
        cb_wait_front(cb_inv, 1);
        cb_wait_front(cb_w1, ntiles);
        apply_norm(cb_sub, cb_w1, cb_tmp2);
        cb_pop_front(cb_inv, 1);
        cb_pop_front(cb_sub, ntiles);
        cb_pop_front(cb_w1, ntiles);

        // Residual add: cb_xnew = x + cb_tmp2
        cb_wait_front(cb_x, ntiles);
        cb_wait_front(cb_tmp2, ntiles);
        add_to_xnew(cb_x, cb_tmp2);

        // Pass 2: RMSNorm(x_new, w2, eps2) -> cb_out
        cb_wait_front(cb_xnew, ntiles);
        compute_partial_sum_sq(cb_xnew);
        finalize_inv_rms_core0(eps2_bits);
        cb_wait_front(cb_inv, 1);
        cb_wait_front(cb_w2, ntiles);
        apply_norm(cb_xnew, cb_w2, cb_out);
        cb_pop_front(cb_inv, 1);
        cb_pop_front(cb_w2, ntiles);
    } else {
        // fused == 2: Add + PreNorm (cb_xnew = x + sub, out_norm = RMSNorm(x_new, w2, eps2))
        cb_wait_front(cb_sub, ntiles);
        cb_wait_front(cb_x, ntiles);
        add_to_xnew(cb_x, cb_sub);

        cb_wait_front(cb_xnew, ntiles);
        compute_partial_sum_sq(cb_xnew);
        finalize_inv_rms_core0(eps2_bits);
        cb_wait_front(cb_inv, 1);
        cb_wait_front(cb_w2, ntiles);
        apply_norm(cb_xnew, cb_w2, cb_out);
        cb_pop_front(cb_inv, 1);
        cb_pop_front(cb_w2, ntiles);
    }
    cb_pop_front(cb_scaler, 1);
#endif
}
