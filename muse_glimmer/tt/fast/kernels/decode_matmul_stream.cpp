// SPDX-FileCopyrightText: © 2026 Lottolabs
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Standalone DRAM-streaming decode matmul for single-device Blackhole p150a:
//   out[1, 1, rows<=32, N] = x[1, 1, rows, K] @ W[K, N]
// Adapted from Lottolabs/Inkling-2-Mini-TT-Mixed-BFP4-BFP8-P150-tt-model
// with optional half-tile L1 activations/outputs (th=16 for rows<=16) and
// 64B-aligned zero padding of rows [rows, 32).

#include <cstdint>
#include "read_vc.hpp"
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "api/dataflow/dataflow_api.h"
#else
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#endif

namespace {
constexpr uint32_t kt = get_named_compile_time_arg_val("kt");      // K tiles
constexpr uint32_t wmax = get_named_compile_time_arg_val("w");     // subblock width (weight tiles)
constexpr uint32_t kb = get_named_compile_time_arg_val("kb");      // K tiles per streamed block
constexpr uint32_t rows = get_named_compile_time_arg_val("rows");  // valid activation rows (1..32)
constexpr uint32_t th = get_named_compile_time_arg_val("th");      // L1 tile height: 16 (rows<=16) or 32
constexpr bool glu = get_named_compile_time_arg_val("glu") == 1;
constexpr bool x_first = get_named_compile_time_arg_val("x_first") == 1;
constexpr uint32_t cb_in0 = 0;
constexpr uint32_t cb_in1 = 1;
constexpr uint32_t cb_xdone = 3;
constexpr uint32_t cb_out = 16;
constexpr uint32_t blk_tiles = kb * wmax;
static_assert(kt % kb == 0);
static_assert(rows >= 1 && rows <= 32 && (th == 16 || th == 32) && th >= rows);
static_assert(!glu || (wmax % 2 == 0));

#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
constexpr uint32_t l1_x_tile_bytes = th * 32 * 2;  // BF16: 1024 (th=16) or 2048 (th=32)
// Dual-RISC DRAM input gather: BRISC gathers even tiles, NCRISC gathers odd tiles.
FORCE_INLINE void x_gather(uint32_t xaddr, uint32_t in0, uint32_t rot, uint32_t part) {
    constexpr uint32_t top = rows < 16 ? rows : 16;
    constexpr uint32_t bottom = rows > 16 ? rows - 16 : 0;
    constexpr uint32_t x_top = (top * 32 + 63) / 64 * 64;
    constexpr uint32_t x_bottom = (bottom * 32 + 63) / 64 * 64;
    for (uint32_t i = part; i < kt; i += 2) {
        const uint32_t t = (i + rot) % kt;
        const uint64_t src = get_noc_addr_from_bank_id<true>(t % 8, xaddr + (t / 8) * 2048);
        const uint32_t dst = in0 + t * l1_x_tile_bytes;
        if constexpr (bottom == 0 && top >= 8) {
            noc_async_read(src, dst, 1024);
        } else if constexpr (bottom >= 8) {
            noc_async_read(src, dst, 2048);
        } else {
            noc_async_read(src, dst, x_top);
            noc_async_read(src + 512, dst + 512, x_top);
            if constexpr (bottom > 0) {
                noc_async_read(src + 1024, dst + 1024, x_bottom);
                noc_async_read(src + 1536, dst + 1536, x_bottom);
            }
        }
    }
}
#endif
}  // namespace

void kernel_main() {
    ink_set_read_vc();
    // Per-core runtime args: [bank, run_bytes, ncols, first_out_col]
    const uint32_t ncols = get_arg_val<uint32_t>(2);
    const uint32_t nsub = (ncols + wmax - 1) / wmax;
    const uint32_t rem = ncols - (nsub - 1) * wmax;

#if defined(COMPILE_FOR_NCRISC)
    constexpr uint32_t tile_bytes = get_named_compile_time_arg_val("in1_tile_bytes");
    constexpr uint32_t slots = get_named_compile_time_arg_val("slots");
    constexpr uint32_t outstanding = get_named_compile_time_arg_val("outstanding");
    static_assert(outstanding >= 1 && outstanding < slots && outstanding <= 8);
    constexpr uint32_t slot_bytes = blk_tiles * tile_bytes;

    const uint32_t w_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t bank = get_arg_val<uint32_t>(0);
    const uint32_t run = get_arg_val<uint32_t>(1);
    const uint64_t src_base = get_noc_addr_from_bank_id<true>(bank, w_addr + run);
    const uint32_t ring_base = get_write_ptr(cb_in1);
    const uint32_t ring_end = ring_base + slots * slot_bytes;

    if constexpr (x_first) {
        cb_reserve_back(cb_xdone, 1);
        x_gather(get_common_arg_val<uint32_t>(2), get_write_ptr(cb_in0), bank, 1);
        noc_async_read_barrier();
        cb_push_back(cb_xdone, 1);
        cb_wait_front(cb_in0, kt);
    }

    uint32_t src_off = 0;
    uint32_t pending = 0, issue_trid = 1, wait_trid = 1;
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
    for (uint32_t s = 0; s < nsub; ++s) {
        const uint32_t bytes = kb * (s == nsub - 1 ? rem : wmax) * tile_bytes;
        for (uint32_t b = 0; b < kt / kb; ++b) {
            cb_reserve_back(cb_in1, blk_tiles * (pending + 1));
            uint32_t dst = get_write_ptr(cb_in1) + pending * slot_bytes;
            if (dst >= ring_end) {
                dst -= slots * slot_bytes;
            }
            noc_async_read_set_trid(issue_trid);
            noc_async_read(src_base + src_off, dst, bytes);
            src_off += bytes;
            issue_trid = issue_trid == outstanding ? 1 : issue_trid + 1;
            if (++pending == outstanding) {
                if constexpr (outstanding == 1) {
                    noc_async_read_barrier();
                } else {
                    noc_async_read_barrier_with_trid(wait_trid);
                }
                cb_push_back(cb_in1, blk_tiles);
                wait_trid = wait_trid == outstanding ? 1 : wait_trid + 1;
                --pending;
            }
        }
    }
    noc_async_read_barrier();
    for (; pending > 0; --pending) {
        cb_push_back(cb_in1, blk_tiles);
    }
    noc_async_read_set_trid(0);
    noc_async_read_barrier();

#elif defined(COMPILE_FOR_BRISC)
    constexpr uint32_t dram_out_tile_bytes = get_named_compile_time_arg_val("out_tile_bytes");
    constexpr uint32_t out_elem_bytes = dram_out_tile_bytes / 1024;
    constexpr uint32_t l1_out_tile_bytes = th * 32 * out_elem_bytes;
    constexpr uint32_t out_face_bytes = 256 * out_elem_bytes;
    constexpr uint32_t out_row_bytes = 16 * out_elem_bytes;
    constexpr bool pad_zero = get_named_compile_time_arg_val("pad_zero") == 1;
    static_assert(!pad_zero || (rows <= 16 && dram_out_tile_bytes == 2048 && MEM_ZEROS_SIZE >= 512));

    constexpr uint32_t dram_x_tile_bytes = 2048;  // BF16 32x32 in DRAM/L1
    constexpr uint32_t x_face_bytes = 512;
    constexpr uint32_t x_row_bytes = 32;
    constexpr uint32_t top = rows < 16 ? rows : 16;
    constexpr uint32_t bottom = rows > 16 ? rows - 16 : 0;
    constexpr uint32_t x_top = (top * x_row_bytes + 63) / 64 * 64;
    constexpr uint32_t x_bottom = (bottom * x_row_bytes + 63) / 64 * 64;
    constexpr uint32_t o_top = (top * out_row_bytes + 63) / 64 * 64;
    constexpr uint32_t o_bottom = (bottom * out_row_bytes + 63) / 64 * 64;

    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto out_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    const auto out = TensorAccessor(out_args, get_common_arg_val<uint32_t>(1), dram_out_tile_bytes);
    const auto x = TensorAccessor(x_args, get_common_arg_val<uint32_t>(2), dram_x_tile_bytes);
    const uint32_t first_col = get_arg_val<uint32_t>(3);

    cb_reserve_back(cb_in0, kt);
    const uint32_t in0 = get_write_ptr(cb_in0);
    if constexpr (x_first) {
        x_gather(get_common_arg_val<uint32_t>(2), in0, get_arg_val<uint32_t>(0), 0);
    } else {
        for (uint32_t t = 0; t < kt; ++t) {
            const uint64_t src = x.get_noc_addr(t);
            const uint32_t dst = in0 + t * l1_x_tile_bytes;
            noc_async_read(src, dst, x_top);
            noc_async_read(src + x_face_bytes, dst + x_face_bytes, x_top);
            if constexpr (bottom > 0) {
                noc_async_read(src + 2 * x_face_bytes, dst + 2 * x_face_bytes, x_bottom);
                noc_async_read(src + 3 * x_face_bytes, dst + 3 * x_face_bytes, x_bottom);
            }
        }
    }
    noc_async_read_barrier();
    if constexpr (x_first) {
        cb_wait_front(cb_xdone, 1);
        cb_pop_front(cb_xdone, 1);
    }
    cb_push_back(cb_in0, kt);

    uint32_t col = first_col;
    for (uint32_t s = 0; s < nsub; ++s) {
        const uint32_t wid = glu ? (wmax / 2) : (s == nsub - 1 ? rem : wmax);
        cb_wait_front(cb_out, wmax);
        const uint32_t src = get_read_ptr(cb_out);
        for (uint32_t j = 0; j < wid; ++j) {
            const uint32_t t = src + j * l1_out_tile_bytes;
            const uint64_t dst = out.get_noc_addr(col + j);
            if constexpr (pad_zero) {
                if constexpr (rows < 16) {
                    volatile tt_l1_ptr uint32_t* f0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(t + rows * 32);
                    volatile tt_l1_ptr uint32_t* f1 =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(t + out_face_bytes + rows * 32);
                    constexpr uint32_t zwords = (16 - rows) * 8;
                    for (uint32_t k = 0; k < zwords; ++k) {
                        f0[k] = 0;
                        f1[k] = 0;
                    }
                }
                noc_async_write(t, dst, out_face_bytes);
                noc_async_write(t + out_face_bytes, dst + out_face_bytes, out_face_bytes);
                noc_async_write(MEM_ZEROS_BASE, dst + 2 * out_face_bytes, out_face_bytes);
                noc_async_write(MEM_ZEROS_BASE, dst + 3 * out_face_bytes, out_face_bytes);
            } else {
                noc_async_write(t, dst, o_top);
                noc_async_write(t + out_face_bytes, dst + out_face_bytes, o_top);
                if constexpr (bottom > 0) {
                    noc_async_write(t + 2 * out_face_bytes, dst + 2 * out_face_bytes, o_bottom);
                    noc_async_write(t + 3 * out_face_bytes, dst + 3 * out_face_bytes, o_bottom);
                }
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, wmax);
        col += wid;
    }
    noc_async_write_barrier();

#else
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_in0, cb_in1, cb_out);
    uint32_t cur = wmax;
    matmul_block_init(cb_in0, cb_in1, 0, wmax, 1, kt);
    cb_wait_front(cb_in0, kt);
    for (uint32_t s = 0; s < nsub; ++s) {
        const uint32_t wid = s == nsub - 1 ? rem : wmax;
        if (glu || wid != cur) {
            matmul_block_init(cb_in0, cb_in1, 0, wid, 1, kt);
            cur = wid;
        }
        tile_regs_acquire();
        for (uint32_t b = 0; b < kt / kb; ++b) {
            cb_wait_front(cb_in1, blk_tiles);
            for (uint32_t i = 0; i < kb; ++i) {
                matmul_block(cb_in0, cb_in1, b * kb + i, i * wid, 0, 0, wid, 1, kt);
            }
            cb_pop_front(cb_in1, blk_tiles);
        }
        constexpr uint32_t h = wmax / 2;
        if constexpr (glu) {
            silu_tile_init();
            for (uint32_t j = 0; j < h; ++j) {
                silu_tile(j);
            }
            mul_binary_tile_init();
            for (uint32_t j = 0; j < h; ++j) {
                mul_binary_tile(j, h + j, j);
            }
        }
        tile_regs_commit();
        cb_reserve_back(cb_out, wmax);
        tile_regs_wait();
        for (uint32_t j = 0; j < (glu ? h : wid); ++j) {
            pack_tile(j, cb_out, j);
        }
        tile_regs_release();
        cb_push_back(cb_out, wmax);
    }
    cb_pop_front(cb_in0, kt);
#endif
}
