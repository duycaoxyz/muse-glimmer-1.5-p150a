// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Multi-core 2-level bank-striped L1-resident RMSNorm & Fused PostNorm + ResidualAdd + PreNorm
// for single-device Blackhole p150a decode ([1, 1, 32, H], H divisible by 32):
//   - fused == 0: out_norm = RMSNorm(sub, w1, eps1)
//   - fused == 1: out_x    = x + RMSNorm(sub, w1, eps1)
//                 out_norm = RMSNorm(out_x, w2, eps2)
//   - fused == 2: out_x    = x + sub
//                 out_norm = RMSNorm(out_x, w2, eps2)
// Optional fused online H32 Walsh-Hadamard rotation on out_norm (hadamard_32 == 1):
//   out_norm_rot[..., 32k:32(k+1)] = out_norm[..., 32k:32(k+1)] @ H_32
//
// Layout: `num_banks` (<=8) DRAM banks x `cpb` cores/bank = `num_cores`.
// Core (bank b, sub c) owns bank-local tiles t = (b + c * num_banks) + i * (num_banks * cpb),
// so 100% of DRAM reads and writes stay local to DRAM bank b.
// 2-level L1 tree reduction: sub-workers -> bank leader (b, 0) -> global leader (0, 0),
// then 2-level inv_rms broadcast: (0, 0) -> bank leaders -> sub-workers.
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
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#endif

namespace {
constexpr uint32_t fused = get_named_compile_time_arg_val("fused");
constexpr uint32_t num_banks = get_named_compile_time_arg_val("num_banks");
constexpr uint32_t cpb = get_named_compile_time_arg_val("cpb");
constexpr uint32_t hadamard_32 = get_named_compile_time_arg_val("hadamard_32");
constexpr uint32_t inv_h_bits = get_named_compile_time_arg_val("inv_h_bits");
constexpr uint32_t eps1_bits = get_named_compile_time_arg_val("eps1_bits");
constexpr uint32_t eps2_bits = get_named_compile_time_arg_val("eps2_bits");
constexpr uint32_t sem_bank_gather_id = 0;
constexpr uint32_t sem_global_gather_id = 1;
constexpr uint32_t sem_bcast_id = 2;

constexpr uint32_t cb_sub = 0;          // [ntiles] BF16: sublayer output (or x if fused==0)
constexpr uint32_t cb_x = 1;            // [ntiles] BF16: residual x (fused!=0)
constexpr uint32_t cb_w1 = 2;           // [ntiles] BF16: w1 (post_norm or standalone)
constexpr uint32_t cb_w2 = 3;           // [ntiles] BF16: w2 (next pre_norm, fused!=0)
constexpr uint32_t cb_scaler = 4;       // [1] BF16: 1.0f tile for REDUCE_ROW
constexpr uint32_t cb_sq = 5;           // [1] FP32: accumulated sum of squares tile
constexpr uint32_t cb_partial = 6;      // [1] FP32: local REDUCE_ROW partial sum tile
constexpr uint32_t cb_bank_gather = 7;  // [cpb] FP32: bank leader gather buffer
constexpr uint32_t cb_bank_part = 8;    // [1] FP32: bank leader summed partial -> global leader
constexpr uint32_t cb_glob_gather = 9;  // [num_banks] FP32: global leader gather buffer
constexpr uint32_t cb_inv = 10;         // [1] BF16: broadcast inv_rms (col 0), BRISC -> TRISC
constexpr uint32_t cb_inv_local = 11;   // [1] BF16: global leader TRISC -> BRISC
constexpr uint32_t cb_tmp = 12;         // [4] BF16: streaming intermediate (in * inv_rms)
constexpr uint32_t cb_tmp2 = 13;        // [4] BF16: streaming intermediate ((in * inv_rms) * w)
constexpr uint32_t cb_had = 14;         // [1] BF16: normalized H_32 Sylvester tile (hadamard_32==1)
constexpr uint32_t cb_xnew = 16;        // [ntiles] BF16: x_new = x + norm(sub, w1)
constexpr uint32_t cb_out = 17;         // [ntiles] BF16: out_norm (or rotated out_norm)
}  // namespace

void kernel_main() {
    ink_set_read_vc();
    // Per-core runtime args:
    // [bank_id, sub_id, ntiles, start_tile, stride, bank_leader_x, bank_leader_y, peer0_x, peer0_y, ...]
    const uint32_t bank_id = get_arg_val<uint32_t>(0);
    const uint32_t sub_id = get_arg_val<uint32_t>(1);
    const uint32_t ntiles = get_arg_val<uint32_t>(2);
    const uint32_t start_tile = get_arg_val<uint32_t>(3);
    const uint32_t stride = get_arg_val<uint32_t>(4);

#if defined(COMPILE_FOR_NCRISC)
    constexpr auto sub_args = TensorAccessorArgs<0>();
    constexpr auto x_args = TensorAccessorArgs<sub_args.next_compile_time_args_offset()>();
    constexpr auto w1_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto w2_args = TensorAccessorArgs<w1_args.next_compile_time_args_offset()>();
    constexpr auto had_args = TensorAccessorArgs<w2_args.next_compile_time_args_offset()>();
    const auto sub_acc = TensorAccessor(sub_args, get_common_arg_val<uint32_t>(0));
    const auto x_acc = TensorAccessor(x_args, get_common_arg_val<uint32_t>(1));
    const auto w1_acc = TensorAccessor(w1_args, get_common_arg_val<uint32_t>(2));
    const auto w2_acc = TensorAccessor(w2_args, get_common_arg_val<uint32_t>(3));
    const auto had_acc = TensorAccessor(had_args, get_common_arg_val<uint32_t>(6));

    // Fill 1.0f BF16 scaler tile in L1 (zero DRAM read)
    cb_reserve_back(cb_scaler, 1);
    uint32_t* sc = reinterpret_cast<uint32_t*>(get_write_ptr(cb_scaler));
    for (uint32_t i = 0; i < 512; i += 4) {
        sc[i] = 0x3f803f80u;
        sc[i + 1] = 0x3f803f80u;
        sc[i + 2] = 0x3f803f80u;
        sc[i + 3] = 0x3f803f80u;
    }
    cb_push_back(cb_scaler, 1);

    // Read sub tiles first so TRISC can start Pass 1 immediately
    if (ntiles > 0) {
        cb_reserve_back(cb_sub, ntiles);
        const uint32_t sub_ptr = get_write_ptr(cb_sub);
        for (uint32_t i = 0; i < ntiles; ++i) {
            noc_async_read_page(start_tile + i * stride, sub_acc, sub_ptr + i * 2048);
        }
        noc_async_read_barrier();
        cb_push_back(cb_sub, ntiles);
    }

    // Issue w1 (and x, w2 if fused) while Pass 1 computes
    if (ntiles > 0) {
        if constexpr (fused != 2) {
            cb_reserve_back(cb_w1, ntiles);
            const uint32_t w1_ptr = get_write_ptr(cb_w1);
            for (uint32_t i = 0; i < ntiles; ++i) {
                noc_async_read_page(start_tile + i * stride, w1_acc, w1_ptr + i * 2048);
            }
        }
        if constexpr (fused != 0) {
            cb_reserve_back(cb_x, ntiles);
            const uint32_t x_ptr = get_write_ptr(cb_x);
            for (uint32_t i = 0; i < ntiles; ++i) {
                noc_async_read_page(start_tile + i * stride, x_acc, x_ptr + i * 2048);
            }
            cb_reserve_back(cb_w2, ntiles);
            const uint32_t w2_ptr = get_write_ptr(cb_w2);
            for (uint32_t i = 0; i < ntiles; ++i) {
                noc_async_read_page(start_tile + i * stride, w2_acc, w2_ptr + i * 2048);
            }
        }
    }
    if constexpr (hadamard_32 == 1) {
        cb_reserve_back(cb_had, 1);
        noc_async_read_page(0, had_acc, get_write_ptr(cb_had));
    }
    if (ntiles > 0 || hadamard_32 == 1) {
        noc_async_read_barrier();
    }
    if constexpr (hadamard_32 == 1) {
        cb_push_back(cb_had, 1);
    }
    if (ntiles > 0) {
        if constexpr (fused != 2) {
            cb_push_back(cb_w1, ntiles);
        }
        if constexpr (fused != 0) {
            cb_push_back(cb_x, ntiles);
            cb_push_back(cb_w2, ntiles);
        }
    }

#elif defined(COMPILE_FOR_BRISC)
    constexpr auto out_x_args = TensorAccessorArgs<0>();
    constexpr auto out_norm_args = TensorAccessorArgs<out_x_args.next_compile_time_args_offset()>();
    const auto out_x_acc = TensorAccessor(out_x_args, get_common_arg_val<uint32_t>(4));
    const auto out_norm_acc = TensorAccessor(out_norm_args, get_common_arg_val<uint32_t>(5));

    const uint32_t sem_bank_addr = get_semaphore(sem_bank_gather_id);
    const uint32_t sem_glob_addr = get_semaphore(sem_global_gather_id);
    const uint32_t sem_bcast_addr = get_semaphore(sem_bcast_id);
    volatile tt_l1_ptr uint32_t* sem_bank_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_bank_addr);
    volatile tt_l1_ptr uint32_t* sem_glob_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_glob_addr);
    volatile tt_l1_ptr uint32_t* sem_bcast_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_bcast_addr);

    // Common RT args [7..7+2*num_banks): physical (x, y) of each bank leader (b, 0)
    const uint32_t g0_x = get_common_arg_val<uint32_t>(7);
    const uint32_t g0_y = get_common_arg_val<uint32_t>(8);
    const uint32_t bl_x = get_arg_val<uint32_t>(5);
    const uint32_t bl_y = get_arg_val<uint32_t>(6);

    const uint32_t bank_gather_base = get_write_ptr(cb_bank_gather);
    const uint32_t glob_gather_base = get_write_ptr(cb_glob_gather);
    const uint32_t inv_base = get_write_ptr(cb_inv);

    auto exchange_inv_rms = [&]() {
        // Level 1: Gather cpb partial sums at bank leader (bank_id, 0)
        cb_wait_front(cb_partial, 1);
        const uint32_t part_ptr = get_read_ptr(cb_partial);
        if constexpr (cpb > 1) {
            if (sub_id == 0) {
                cb_reserve_back(cb_bank_gather, cpb);
                const uint32_t bg_ptr = get_write_ptr(cb_bank_gather);
                noc_async_write(part_ptr, get_noc_addr(bl_x, bl_y, bg_ptr), 4096);
                noc_async_write_barrier();
                noc_semaphore_wait(sem_bank_ptr, cpb - 1);
                noc_semaphore_set(sem_bank_ptr, 0);
                cb_push_back(cb_bank_gather, cpb);
                cb_pop_front(cb_partial, 1);
                // Wait for TRISC to reduce bank partial into cb_bank_part
                cb_wait_front(cb_bank_part, 1);
            } else {
                noc_async_write(part_ptr, get_noc_addr(bl_x, bl_y, bank_gather_base + sub_id * 4096), 4096);
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(bl_x, bl_y, sem_bank_addr), 1);
                cb_pop_front(cb_partial, 1);

                // Wait for bank leader to fan out inv_rms
                cb_reserve_back(cb_inv, 1);
                noc_semaphore_wait(sem_bcast_ptr, 1);
                noc_semaphore_set(sem_bcast_ptr, 0);
                cb_push_back(cb_inv, 1);
                return;
            }
        }

        // Level 2: Bank leaders (sub_id == 0) gather at global leader (0, 0)
        const uint32_t bpart_cb = (cpb > 1) ? cb_bank_part : cb_partial;
        const uint32_t bpart_ptr = get_read_ptr(bpart_cb);
        if (bank_id == 0) {
            cb_reserve_back(cb_glob_gather, num_banks);
            const uint32_t gg_ptr = get_write_ptr(cb_glob_gather);
            noc_async_write(bpart_ptr, get_noc_addr(g0_x, g0_y, gg_ptr), 4096);
            noc_async_write_barrier();
            if constexpr (num_banks > 1) {
                noc_semaphore_wait(sem_glob_ptr, num_banks - 1);
                noc_semaphore_set(sem_glob_ptr, 0);
            }
            cb_push_back(cb_glob_gather, num_banks);
            cb_pop_front(bpart_cb, 1);

            // Wait for global leader TRISC to compute inv_rms into cb_inv_local
            cb_wait_front(cb_inv_local, 1);
            const uint32_t inv_src = get_read_ptr(cb_inv_local);
            cb_reserve_back(cb_inv, 1);
            const uint32_t inv_dst = get_write_ptr(cb_inv);
            noc_async_write(inv_src, get_noc_addr(g0_x, g0_y, inv_dst), 2048);
            // Send to other bank leaders
            if constexpr (num_banks > 1) {
                for (uint32_t b = 1; b < num_banks; ++b) {
                    const uint32_t bx = get_common_arg_val<uint32_t>(7 + 2 * b);
                    const uint32_t by = get_common_arg_val<uint32_t>(8 + 2 * b);
                    noc_async_write(inv_src, get_noc_addr(bx, by, inv_base), 2048);
                    noc_semaphore_inc(get_noc_addr(bx, by, sem_bcast_addr), 1);
                }
            }
            // Fan out to bank 0 sub-workers
            if constexpr (cpb > 1) {
                for (uint32_t c = 1; c < cpb; ++c) {
                    const uint32_t px = get_arg_val<uint32_t>(7 + 2 * (c - 1));
                    const uint32_t py = get_arg_val<uint32_t>(8 + 2 * (c - 1));
                    noc_async_write(inv_src, get_noc_addr(px, py, inv_base), 2048);
                    noc_semaphore_inc(get_noc_addr(px, py, sem_bcast_addr), 1);
                }
            }
            noc_async_write_barrier();
            cb_pop_front(cb_inv_local, 1);
            cb_push_back(cb_inv, 1);
        } else {
            noc_async_write(bpart_ptr, get_noc_addr(g0_x, g0_y, glob_gather_base + bank_id * 4096), 4096);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(g0_x, g0_y, sem_glob_addr), 1);
            cb_pop_front(bpart_cb, 1);

            cb_reserve_back(cb_inv, 1);
            noc_semaphore_wait(sem_bcast_ptr, 1);
            noc_semaphore_set(sem_bcast_ptr, 0);
            if constexpr (cpb > 1) {
                const uint32_t inv_dst = get_write_ptr(cb_inv);
                for (uint32_t c = 1; c < cpb; ++c) {
                    const uint32_t px = get_arg_val<uint32_t>(7 + 2 * (c - 1));
                    const uint32_t py = get_arg_val<uint32_t>(8 + 2 * (c - 1));
                    noc_async_write(inv_dst, get_noc_addr(px, py, inv_base), 2048);
                    noc_semaphore_inc(get_noc_addr(px, py, sem_bcast_addr), 1);
                }
                noc_async_write_barrier();
            }
            cb_push_back(cb_inv, 1);
        }
    };

    if constexpr (fused != 2) {
        exchange_inv_rms();
    }

    if constexpr (fused != 0) {
        if (ntiles > 0) {
            cb_wait_front(cb_xnew, ntiles);
            const uint32_t xnew_ptr = get_read_ptr(cb_xnew);
            for (uint32_t i = 0; i < ntiles; ++i) {
                noc_async_write_page(start_tile + i * stride, out_x_acc, xnew_ptr + i * 2048);
            }
        }
        exchange_inv_rms();
    }

    if (ntiles > 0) {
        cb_wait_front(cb_out, ntiles);
        const uint32_t out_ptr = get_read_ptr(cb_out);
        for (uint32_t i = 0; i < ntiles; ++i) {
            noc_async_write_page(start_tile + i * stride, out_norm_acc, out_ptr + i * 2048);
        }
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    if (ntiles > 0) {
        if constexpr (fused != 0) {
            cb_pop_front(cb_xnew, ntiles);
        }
        cb_pop_front(cb_out, ntiles);
    }

#else  // TRISC
    compute_kernel_hw_startup(cb_sub, cb_sub, cb_sq);
    cb_wait_front(cb_scaler, 1);

    auto compute_partial_sum_sq = [&](uint32_t in_cb) {
        if (ntiles == 0) {
            // Emit zero partial tile
            reconfig_data_format(cb_scaler, cb_scaler);
            pack_reconfig_data_format(cb_partial);
            cb_reserve_back(cb_partial, 1);
            tile_regs_acquire();
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_partial);
            tile_regs_release();
            cb_push_back(cb_partial, 1);
            return;
        }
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

    auto sum_gather_into_dest0 = [&](uint32_t g_cb, uint32_t count) {
        reconfig_data_format(g_cb, g_cb);
        if (count == 1) {
            copy_init(g_cb);
            copy_tile(g_cb, 0, 0);
        } else {
            add_init(g_cb, g_cb, /*acc_to_dest=*/true);
            for (uint32_t w = 0; w + 1 < count; w += 2) {
                add_tiles(g_cb, g_cb, w, w + 1, 0);
            }
            if (count & 1u) {
                copy_init(g_cb);
                copy_tile(g_cb, count - 1, 1);
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
            }
        }
    };

    auto reduce_levels = [&](uint32_t eps_bits_val) {
        // Level 1: bank leader sums cpb partial tiles -> cb_bank_part
        if constexpr (cpb > 1) {
            if (sub_id == 0) {
                cb_wait_front(cb_bank_gather, cpb);
                cb_reserve_back(cb_bank_part, 1);
                pack_reconfig_data_format(cb_bank_part);
                tile_regs_acquire();
                sum_gather_into_dest0(cb_bank_gather, cpb);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_bank_part);
                tile_regs_release();
                cb_pop_front(cb_bank_gather, cpb);
                cb_push_back(cb_bank_part, 1);
            }
        }
        // Level 2: global leader (0, 0) sums num_banks bank partials -> inv_rms
        if (bank_id == 0 && sub_id == 0) {
            cb_wait_front(cb_glob_gather, num_banks);
            cb_reserve_back(cb_inv_local, 1);
            pack_reconfig_data_format(cb_inv_local);
            tile_regs_acquire();
            sum_gather_into_dest0(cb_glob_gather, num_banks);
            binop_with_scalar_tile_init();
            mul_unary_tile(0, inv_h_bits);
            add_unary_tile(0, eps_bits_val);
            rsqrt_tile_init();
            rsqrt_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_inv_local);
            tile_regs_release();
            cb_pop_front(cb_glob_gather, num_banks);
            cb_push_back(cb_inv_local, 1);
        }
    };

    // Streaming 4-tile-chunk norm: cb_tmp and cb_tmp2 are fixed 4-tile CBs that always
    // push/pop 4 tiles per chunk (wr_ptr/rd_ptr wrap cleanly to 0 every iteration for any ntiles).
    auto apply_norm = [&](uint32_t in_cb, uint32_t w_cb, uint32_t dst_cb, uint32_t add_cb, bool do_had) {
        if (ntiles == 0) {
            if (do_had) {
                cb_wait_front(cb_had, 1);
                cb_pop_front(cb_had, 1);
            }
            return;
        }
        if (do_had) {
            cb_wait_front(cb_had, 1);
        }
        const bool use_mid = (add_cb != 0) || do_had;
        cb_reserve_back(dst_cb, ntiles);
        for (uint32_t t = 0; t < ntiles; t += 4) {
            const uint32_t b = (ntiles - t >= 4) ? 4 : (ntiles - t);

            // Step A: cb_tmp[0..b-1] = in_cb[t..t+b-1] * cb_inv[0] (bcast col 0)
            reconfig_data_format(in_cb, cb_inv);
            pack_reconfig_data_format(cb_tmp);
            mul_bcast_cols_init(in_cb, cb_inv);
            cb_reserve_back(cb_tmp, 4);
            tile_regs_acquire();
            for (uint32_t i = 0; i < b; ++i) {
                mul_tiles_bcast_cols(in_cb, cb_inv, t + i, 0, i);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < 4; ++i) {
                pack_tile(i < b ? i : 0, cb_tmp);
            }
            tile_regs_release();
            cb_push_back(cb_tmp, 4);

            // Step B: mid_cb[0..b-1] = cb_tmp[0..b-1] * w_cb[t..t+b-1] (bcast row 0)
            const uint32_t mid_cb = use_mid ? cb_tmp2 : dst_cb;
            cb_wait_front(cb_tmp, 4);
            reconfig_data_format(cb_tmp, w_cb);
            pack_reconfig_data_format(mid_cb);
            mul_bcast_rows_init(cb_tmp, w_cb);
            if (use_mid) {
                cb_reserve_back(cb_tmp2, 4);
            }
            tile_regs_acquire();
            for (uint32_t i = 0; i < b; ++i) {
                mul_tiles_bcast_rows(cb_tmp, w_cb, i, t + i, i);
            }
            tile_regs_commit();
            tile_regs_wait();
            if (use_mid) {
                for (uint32_t i = 0; i < 4; ++i) {
                    pack_tile(i < b ? i : 0, cb_tmp2);
                }
            } else {
                for (uint32_t i = 0; i < b; ++i) {
                    pack_tile(i, dst_cb);
                }
            }
            tile_regs_release();
            if (use_mid) {
                cb_push_back(cb_tmp2, 4);
            }
            cb_pop_front(cb_tmp, 4);

            // Optional Step C1: dst_cb += add_cb + cb_tmp2 (fused PostNorm + ResidualAdd)
            if (add_cb != 0) {
                cb_wait_front(cb_tmp2, 4);
                reconfig_data_format(add_cb, cb_tmp2);
                pack_reconfig_data_format(dst_cb);
                add_init(add_cb, cb_tmp2, /*acc_to_dest=*/false);
                tile_regs_acquire();
                for (uint32_t i = 0; i < b; ++i) {
                    add_tiles(add_cb, cb_tmp2, t + i, i, i);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < b; ++i) {
                    pack_tile(i, dst_cb);
                }
                tile_regs_release();
                cb_pop_front(cb_tmp2, 4);
            } else if (do_had) {
                // Optional Step C2: dst_cb = cb_tmp2 @ H_32 (online 32-element Walsh-Hadamard)
                cb_wait_front(cb_tmp2, 4);
                reconfig_data_format(cb_had, cb_tmp2);
                pack_reconfig_data_format(dst_cb);
                matmul_init(cb_tmp2, cb_had);
                tile_regs_acquire();
                for (uint32_t i = 0; i < b; ++i) {
                    matmul_tiles(cb_tmp2, cb_had, i, 0, i);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < b; ++i) {
                    pack_tile(i, dst_cb);
                }
                tile_regs_release();
                cb_pop_front(cb_tmp2, 4);
            }
        }
        cb_push_back(dst_cb, ntiles);
        if (do_had) {
            cb_pop_front(cb_had, 1);
        }
    };

    auto add_to_xnew = [&](uint32_t a_cb, uint32_t b_cb) {
        if (ntiles == 0) {
            return;
        }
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
        if (ntiles > 0) {
            cb_wait_front(cb_sub, ntiles);
        }
        compute_partial_sum_sq(cb_sub);
        reduce_levels(eps1_bits);
        cb_wait_front(cb_inv, 1);
        if (ntiles > 0) {
            cb_wait_front(cb_w1, ntiles);
        }
        apply_norm(cb_sub, cb_w1, cb_out, 0, hadamard_32 == 1);
        cb_pop_front(cb_inv, 1);
        if (ntiles > 0) {
            cb_pop_front(cb_sub, ntiles);
            cb_pop_front(cb_w1, ntiles);
        }
    } else if constexpr (fused == 1) {
        if (ntiles > 0) {
            cb_wait_front(cb_sub, ntiles);
        }
        compute_partial_sum_sq(cb_sub);
        reduce_levels(eps1_bits);
        cb_wait_front(cb_inv, 1);
        if (ntiles > 0) {
            cb_wait_front(cb_w1, ntiles);
            cb_wait_front(cb_x, ntiles);
        }
        apply_norm(cb_sub, cb_w1, cb_xnew, cb_x, false);
        cb_pop_front(cb_inv, 1);
        if (ntiles > 0) {
            cb_pop_front(cb_sub, ntiles);
            cb_pop_front(cb_w1, ntiles);
            cb_pop_front(cb_x, ntiles);
            cb_wait_front(cb_xnew, ntiles);
        }

        compute_partial_sum_sq(cb_xnew);
        reduce_levels(eps2_bits);
        cb_wait_front(cb_inv, 1);
        if (ntiles > 0) {
            cb_wait_front(cb_w2, ntiles);
        }
        apply_norm(cb_xnew, cb_w2, cb_out, 0, hadamard_32 == 1);
        cb_pop_front(cb_inv, 1);
        if (ntiles > 0) {
            cb_pop_front(cb_w2, ntiles);
        }
    } else {
        if (ntiles > 0) {
            cb_wait_front(cb_sub, ntiles);
            cb_wait_front(cb_x, ntiles);
        }
        add_to_xnew(cb_x, cb_sub);

        if (ntiles > 0) {
            cb_wait_front(cb_xnew, ntiles);
        }
        compute_partial_sum_sq(cb_xnew);
        reduce_levels(eps2_bits);
        cb_wait_front(cb_inv, 1);
        if (ntiles > 0) {
            cb_wait_front(cb_w2, ntiles);
        }
        apply_norm(cb_xnew, cb_w2, cb_out, 0, hadamard_32 == 1);
        cb_pop_front(cb_inv, 1);
        if (ntiles > 0) {
            cb_pop_front(cb_w2, ntiles);
        }
    }
    cb_pop_front(cb_scaler, 1);
#endif
}
