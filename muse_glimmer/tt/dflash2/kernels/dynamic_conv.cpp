// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Fused 104-core L1 grouped dynamic causal convolution (kernel_size=2, group_size=16, block_rows=16)
// for Muse-Glimmer-1.5 DFlash2 on Blackhole p150a.
//
// Each core handles 2 width tiles (64 channels = 4 groups = 1/8 of one dyn tile),
// fitting 104 cores cleanly on the 11x10 Blackhole grid with HiFi4 + FP32 DEST accumulation.
//
// Inputs:
//   v:     [1, 1, 32, H]         TILE BF16 (H divisible by 512)
//   dyn:   [1, 1, 32, 4*(H/16)]  TILE BF16
//   base0: [1, 1, 1, H]          TILE BF16 (row 0 = base_kernel[stage, 0])
//   base1: [1, 1, 1, H]          TILE BF16 (row 0 = base_kernel[stage, 1])
// Output:
//   out:   [1, 1, 32, H]         TILE BF16

#include <cstdint>
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "api/dataflow/dataflow_api.h"
#else
#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/pack.h"
#endif

namespace {
constexpr uint32_t num_cores = get_named_compile_time_arg_val("num_cores");            // H / 64 (104 for H=6656)
constexpr uint32_t grid_width = get_named_compile_time_arg_val("grid_width");
constexpr uint32_t dyn_o0_tile_base = get_named_compile_time_arg_val("dyn_o0_tile_base");
constexpr uint32_t dyn_o1_tile_base = get_named_compile_time_arg_val("dyn_o1_tile_base");
constexpr uint32_t tiles_per_core = 2;  // 4 groups * 16 channels / 32 = 2 tiles = 64 channels

constexpr uint32_t cb_v = 0;        // [2] BF16: v tiles
constexpr uint32_t cb_vs = 1;       // [2] BF16: causally shifted v tiles (block_rows=16)
constexpr uint32_t cb_d0 = 2;       // [2] BF16: expanded dyn offset 0
constexpr uint32_t cb_d1 = 3;       // [2] BF16: expanded dyn offset 1
constexpr uint32_t cb_b0 = 4;       // [2] BF16: base_kernel[stage, 0]
constexpr uint32_t cb_b1 = 5;       // [2] BF16: base_kernel[stage, 1]
constexpr uint32_t cb_raw_dyn = 6;  // [2] BF16: scratch for raw dyn tiles (o=0, o=1)
constexpr uint32_t cb_c0 = 7;       // [2] BF16: cb_d0 + bcast_row0(cb_b0)
constexpr uint32_t cb_c1 = 8;       // [2] BF16: cb_d1 + bcast_row0(cb_b1)
constexpr uint32_t cb_out = 16;     // [2] BF16: c0 * v + c1 * vs
}  // namespace

void kernel_main() {
    const uint32_t cid = get_absolute_logical_y() * grid_width + get_absolute_logical_x();
    if (cid >= num_cores) {
        return;
    }
    const uint32_t dt = cid >> 3;
    const uint32_t slice_idx = cid & 7u;
    const uint32_t half = slice_idx >> 2;
    const uint32_t group_base = (slice_idx & 3u) * 4u;
    const uint32_t tile_base = cid * tiles_per_core;

#if defined(COMPILE_FOR_NCRISC)
    constexpr auto v_args = TensorAccessorArgs<0>();
    constexpr auto dyn_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
    constexpr auto b0_args = TensorAccessorArgs<dyn_args.next_compile_time_args_offset()>();
    constexpr auto b1_args = TensorAccessorArgs<b0_args.next_compile_time_args_offset()>();
    const auto v_acc = TensorAccessor(v_args, get_common_arg_val<uint32_t>(0));
    const auto dyn_acc = TensorAccessor(dyn_args, get_common_arg_val<uint32_t>(1));
    const auto b0_acc = TensorAccessor(b0_args, get_common_arg_val<uint32_t>(2));
    const auto b1_acc = TensorAccessor(b1_args, get_common_arg_val<uint32_t>(3));

    cb_reserve_back(cb_raw_dyn, 2);
    cb_reserve_back(cb_v, tiles_per_core);
    cb_reserve_back(cb_b0, tiles_per_core);
    cb_reserve_back(cb_b1, tiles_per_core);
    const uint32_t raw_dyn_ptr = get_write_ptr(cb_raw_dyn);
    const uint32_t v_ptr = get_write_ptr(cb_v);
    const uint32_t b0_ptr = get_write_ptr(cb_b0);
    const uint32_t b1_ptr = get_write_ptr(cb_b1);

    noc_async_read_page(dyn_o0_tile_base + dt, dyn_acc, raw_dyn_ptr);
    noc_async_read_page(dyn_o1_tile_base + dt, dyn_acc, raw_dyn_ptr + 2048);
    for (uint32_t k = 0; k < tiles_per_core; ++k) {
        const uint32_t t = tile_base + k;
        noc_async_read_page(t, v_acc, v_ptr + k * 2048);
        noc_async_read_page(t, b0_acc, b0_ptr + k * 2048);
        noc_async_read_page(t, b1_acc, b1_ptr + k * 2048);
    }
    noc_async_read_barrier();
    cb_push_back(cb_v, tiles_per_core);
    cb_push_back(cb_b0, tiles_per_core);
    cb_push_back(cb_b1, tiles_per_core);

    auto expand_quad = [&](const volatile tt_l1_ptr uint16_t* src_u16, volatile tt_l1_ptr uint32_t* dst_u32) {
        for (uint32_t fy = 0; fy < 2; ++fy) {
            const uint32_t src_face_off = (fy * 2 + half) * 256 + group_base;
            for (uint32_t line = 0; line < 16; ++line) {
                const uint32_t src_row_off = src_face_off + line * 16;
                for (uint32_t k = 0; k < tiles_per_core; ++k) {
                    const uint32_t dst_tile_off = k * 512;
                    for (uint32_t fx = 0; fx < 2; ++fx) {
                        const uint32_t val = static_cast<uint32_t>(src_u16[src_row_off + (k * 2 + fx)]);
                        const uint32_t pair = (val << 16) | val;
                        volatile tt_l1_ptr uint32_t* out_line = dst_u32 + dst_tile_off + (fy * 2 + fx) * 128 + line * 8;
                        out_line[0] = pair;
                        out_line[1] = pair;
                        out_line[2] = pair;
                        out_line[3] = pair;
                        out_line[4] = pair;
                        out_line[5] = pair;
                        out_line[6] = pair;
                        out_line[7] = pair;
                    }
                }
            }
        }
    };

    // Expand dyn[o=0] -> cb_d0 first so TRISC immediately begins c0 = d0 + b0
    cb_reserve_back(cb_d0, tiles_per_core);
    expand_quad(
        reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(raw_dyn_ptr),
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_d0)));
    cb_push_back(cb_d0, tiles_per_core);

    // Expand dyn[o=1] -> cb_d1
    cb_reserve_back(cb_d1, tiles_per_core);
    expand_quad(
        reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(raw_dyn_ptr + 2048),
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_d1)));
    cb_push_back(cb_d1, tiles_per_core);

    cb_push_back(cb_raw_dyn, 2);
    cb_pop_front(cb_raw_dyn, 2);

    // Causal shift within each 16-row block (= within each 16x16 face!)
    cb_reserve_back(cb_vs, tiles_per_core);
    const volatile tt_l1_ptr uint32_t* v_u32 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(v_ptr);
    volatile tt_l1_ptr uint32_t* vs_u32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_vs));
    for (uint32_t k = 0; k < tiles_per_core; ++k) {
        for (uint32_t f = 0; f < 4; ++f) {
            const uint32_t base = k * 512 + f * 128;
            for (uint32_t j = 0; j < 8; ++j) {
                vs_u32[base + j] = 0;
            }
            for (uint32_t j = 0; j < 120; ++j) {
                vs_u32[base + 8 + j] = v_u32[base + j];
            }
        }
    }
    cb_push_back(cb_vs, tiles_per_core);

#elif defined(COMPILE_FOR_BRISC)
    constexpr auto out_args = TensorAccessorArgs<0>();
    const auto out_acc = TensorAccessor(out_args, get_common_arg_val<uint32_t>(4));

    cb_wait_front(cb_out, tiles_per_core);
    const uint32_t out_ptr = get_read_ptr(cb_out);
    for (uint32_t k = 0; k < tiles_per_core; ++k) {
        noc_async_write_page(tile_base + k, out_acc, out_ptr + k * 2048);
    }
    noc_async_write_barrier();
    cb_pop_front(cb_out, tiles_per_core);

#else  // TRISC (HiFi4 + FP32 DEST)
    compute_kernel_hw_startup(cb_d0, cb_b0, cb_c0);

    // Stage A: c0 = d0 + bcast_row0(b0) (all 2 tiles in one DST acquire)
    cb_wait_front(cb_d0, tiles_per_core);
    cb_wait_front(cb_b0, tiles_per_core);
    reconfig_data_format(cb_d0, cb_b0);
    pack_reconfig_data_format(cb_c0);
    add_bcast_rows_init(cb_d0, cb_b0);
    cb_reserve_back(cb_c0, tiles_per_core);
    tile_regs_acquire();
    for (uint32_t i = 0; i < tiles_per_core; ++i) {
        add_tiles_bcast<BroadcastType::ROW>(cb_d0, cb_b0, i, i, i);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < tiles_per_core; ++i) {
        pack_tile(i, cb_c0);
    }
    tile_regs_release();
    cb_push_back(cb_c0, tiles_per_core);
    cb_pop_front(cb_d0, tiles_per_core);
    cb_pop_front(cb_b0, tiles_per_core);

    // Stage B: c1 = d1 + bcast_row0(b1)
    cb_wait_front(cb_d1, tiles_per_core);
    cb_wait_front(cb_b1, tiles_per_core);
    reconfig_data_format(cb_d1, cb_b1);
    pack_reconfig_data_format(cb_c1);
    add_bcast_rows_init(cb_d1, cb_b1);
    cb_reserve_back(cb_c1, tiles_per_core);
    tile_regs_acquire();
    for (uint32_t i = 0; i < tiles_per_core; ++i) {
        add_tiles_bcast<BroadcastType::ROW>(cb_d1, cb_b1, i, i, i);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < tiles_per_core; ++i) {
        pack_tile(i, cb_c1);
    }
    tile_regs_release();
    cb_push_back(cb_c1, tiles_per_core);
    cb_pop_front(cb_d1, tiles_per_core);
    cb_pop_front(cb_b1, tiles_per_core);

    // Stage C: out = c0 * v + c1 * vs (fused FP32 DEST accumulation!)
    cb_wait_front(cb_c0, tiles_per_core);
    cb_wait_front(cb_c1, tiles_per_core);
    cb_wait_front(cb_v, tiles_per_core);
    cb_wait_front(cb_vs, tiles_per_core);
    reconfig_data_format(cb_c0, cb_v);
    pack_reconfig_data_format(cb_out);
    mul_init(cb_c0, cb_v, /*acc_to_dest=*/true);
    cb_reserve_back(cb_out, tiles_per_core);
    tile_regs_acquire();
    for (uint32_t i = 0; i < tiles_per_core; ++i) {
        mul_tiles(cb_c0, cb_v, i, i, i);
        mul_tiles(cb_c1, cb_vs, i, i, i);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < tiles_per_core; ++i) {
        pack_tile(i, cb_out);
    }
    tile_regs_release();
    cb_push_back(cb_out, tiles_per_core);
    cb_pop_front(cb_c0, tiles_per_core);
    cb_pop_front(cb_c1, tiles_per_core);
    cb_pop_front(cb_v, tiles_per_core);
    cb_pop_front(cb_vs, tiles_per_core);
#endif
}
