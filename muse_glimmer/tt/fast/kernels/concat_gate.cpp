// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Fused 64-core target decode ConcatHeads + SigmoidGate kernel for Muse-Glimmer-1.5-30B on Blackhole p150a:
// Replaces slice(qg->gate) + transpose(1,2) + nlp_concat_heads + multiply(sigmoid(gate))
// (4 stock ops/layer = 208 ops/step across 52 layers) with ONE 64-core L1 kernel
// (2 cores per Q head, wt/2 = 2 tiles per core).
//
// Inputs:
//   sdpa_out: [1, 32(P), num_q_heads, head_dim] TILE BF16
//   qg:       [1, 1, 32, qkv_dim + num_q_heads*head_dim] TILE BF16 (reads gate directly at gate_tile_offset!)
// Output:
//   gated:    [1, 1, 32, num_q_heads*head_dim] TILE BF16 (feeds straight into stream_o_proj)

#include <cstdint>
#include "read_vc.hpp"
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "api/dataflow/dataflow_api.h"
#else
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#endif

namespace {
constexpr uint32_t num_q_heads = get_named_compile_time_arg_val("num_q_heads");
constexpr uint32_t wt = get_named_compile_time_arg_val("wt");
constexpr uint32_t tiles_per_core = get_named_compile_time_arg_val("tiles_per_core");  // wt / 2 (2 for head_dim=128)
constexpr uint32_t gate_tile_offset = get_named_compile_time_arg_val("gate_tile_offset");
constexpr uint32_t grid_width = get_named_compile_time_arg_val("grid_width");
constexpr uint32_t real_p = get_named_compile_time_arg_val("real_p");
constexpr uint32_t scratch_tiles = get_named_compile_time_arg_val("scratch_tiles");

constexpr uint32_t cb_sdpa = 0;     // [tiles_per_core] BF16: gathered head output [32(P), tiles_per_core*32]
constexpr uint32_t cb_gate = 1;     // [tiles_per_core] BF16: gate slice from qg
constexpr uint32_t cb_scratch = 2;  // [scratch_tiles]  BF16: 64B-aligned DRAM read staging
constexpr uint32_t cb_out = 16;     // [tiles_per_core] BF16: sdpa * sigmoid(gate)
}  // namespace

void kernel_main() {
    ink_set_read_vc();
    const uint32_t cid = get_absolute_logical_y() * grid_width + get_absolute_logical_x();
    const uint32_t splits = wt / tiles_per_core;
    if (cid >= num_q_heads * splits) {
        return;
    }
    const uint32_t h = cid / splits;
    const uint32_t w_base = (cid % splits) * tiles_per_core;

#if defined(COMPILE_FOR_NCRISC)
    constexpr auto sdpa_args = TensorAccessorArgs<0>();
    constexpr auto qg_args = TensorAccessorArgs<sdpa_args.next_compile_time_args_offset()>();
    const auto sdpa_acc = TensorAccessor(sdpa_args, get_common_arg_val<uint32_t>(0));
    const auto qg_acc = TensorAccessor(qg_args, get_common_arg_val<uint32_t>(1));

    cb_reserve_back(cb_sdpa, tiles_per_core);
    cb_reserve_back(cb_gate, tiles_per_core);
    cb_reserve_back(cb_scratch, scratch_tiles);
    const uint32_t sdpa_ptr = get_write_ptr(cb_sdpa);
    const uint32_t gate_ptr = get_write_ptr(cb_gate);
    const uint32_t scratch_ptr = get_write_ptr(cb_scratch);

    // Zero cb_sdpa so unused padding rows [real_p..31] are clean zeros.
    volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sdpa_ptr);
    for (uint32_t i = 0; i < tiles_per_core * 512; ++i) {
        z[i] = 0;
    }

    // Blackhole GDDR6 DRAM reads require 64B-aligned source offsets.
    const uint32_t src_face_y = h / 16;
    const uint32_t src_line = h % 16;
    const uint32_t aligned_line = src_line & ~1u;
    const uint32_t half_word_off = (src_line & 1u) * 8u;

    uint32_t slot = 0;
    for (uint32_t p = 0; p < real_p; ++p) {
        for (uint32_t wl = 0; wl < tiles_per_core; ++wl) {
            const uint32_t src_tile = p * wt + w_base + wl;
            for (uint32_t fx = 0; fx < 2; ++fx) {
                const uint32_t src_off = (src_face_y * 2 + fx) * 512 + aligned_line * 32;
                noc_async_read(sdpa_acc.get_noc_addr(src_tile, src_off), scratch_ptr + slot * 64, 64);
                ++slot;
            }
        }
    }

    // Read gate tiles directly from qg at gate_tile_offset + h*wt + w_base + wl
    for (uint32_t wl = 0; wl < tiles_per_core; ++wl) {
        noc_async_read_page(gate_tile_offset + h * wt + w_base + wl, qg_acc, gate_ptr + wl * 2048);
    }
    noc_async_read_barrier();

    // Unpack exact 32B row h from 64B scratch slots into tiled cb_sdpa
    slot = 0;
    for (uint32_t p = 0; p < real_p; ++p) {
        const uint32_t dst_face_y = p / 16;
        const uint32_t dst_line = p % 16;
        for (uint32_t wl = 0; wl < tiles_per_core; ++wl) {
            const uint32_t dst_base = sdpa_ptr + wl * 2048;
            for (uint32_t fx = 0; fx < 2; ++fx) {
                const uint32_t dst_off = (dst_face_y * 2 + fx) * 512 + dst_line * 32;
                const volatile tt_l1_ptr uint32_t* s =
                    reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(scratch_ptr + slot * 64) + half_word_off;
                volatile tt_l1_ptr uint32_t* d =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_base + dst_off);
                d[0] = s[0];
                d[1] = s[1];
                d[2] = s[2];
                d[3] = s[3];
                d[4] = s[4];
                d[5] = s[5];
                d[6] = s[6];
                d[7] = s[7];
                ++slot;
            }
        }
    }

    cb_push_back(cb_scratch, scratch_tiles);
    cb_pop_front(cb_scratch, scratch_tiles);
    cb_push_back(cb_sdpa, tiles_per_core);
    cb_push_back(cb_gate, tiles_per_core);

#elif defined(COMPILE_FOR_BRISC)
    constexpr auto out_args = TensorAccessorArgs<0>();
    const auto out_acc = TensorAccessor(out_args, get_common_arg_val<uint32_t>(2));

    cb_wait_front(cb_out, tiles_per_core);
    const uint32_t out_ptr = get_read_ptr(cb_out);
    for (uint32_t wl = 0; wl < tiles_per_core; ++wl) {
        noc_async_write_page(h * wt + w_base + wl, out_acc, out_ptr + wl * 2048);
    }
    noc_async_write_barrier();
    cb_pop_front(cb_out, tiles_per_core);

#else  // TRISC
    compute_kernel_hw_startup(cb_sdpa, cb_gate, cb_out);
    cb_wait_front(cb_sdpa, tiles_per_core);
    cb_wait_front(cb_gate, tiles_per_core);
    cb_reserve_back(cb_out, tiles_per_core);

    for (uint32_t wl = 0; wl < tiles_per_core; ++wl) {
        tile_regs_acquire();
        copy_init(cb_gate);
        copy_tile(cb_gate, wl, 0);
        copy_init(cb_sdpa);
        copy_tile(cb_sdpa, wl, 1);
        sigmoid_tile_init();
        sigmoid_tile(0);
        mul_binary_tile_init();
        mul_binary_tile(1, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
    }

    cb_push_back(cb_out, tiles_per_core);
    cb_pop_front(cb_sdpa, tiles_per_core);
    cb_pop_front(cb_gate, tiles_per_core);
#endif
}
