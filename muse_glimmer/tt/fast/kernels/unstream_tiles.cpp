// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Bit-exact DRAM tile un-streamer for prefill:
//   Converts a bank-contiguous stream_layout weight [K, N_pad] into standard row-major
//   TILE_LAYOUT DRAM tensor(s) (1 output for standard weights, 2 outputs for fused GLU [gate|up])
//   without unpacking BFP4/BFP8 tiles. Zero persistent weight duplication in DRAM.

#include <cstdint>
#include "read_vc.hpp"
#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t kt = get_named_compile_time_arg_val("kt");
constexpr uint32_t wmax = get_named_compile_time_arg_val("w");
constexpr uint32_t kb = get_named_compile_time_arg_val("kb");
constexpr bool glu = get_named_compile_time_arg_val("glu") == 1;
constexpr uint32_t tile_bytes = get_named_compile_time_arg_val("tile_bytes");
constexpr uint32_t cb_buf = 0;
constexpr uint32_t blk_tiles = kb * wmax;
static_assert(kt % kb == 0);
static_assert(!glu || (wmax % 2 == 0));
}  // namespace

void kernel_main() {
    ink_set_read_vc();
    // Per-core runtime args: [bank, run_bytes, ncols, first_col]
    const uint32_t ncols = get_arg_val<uint32_t>(2);
    const uint32_t nsub = (ncols + wmax - 1) / wmax;
    const uint32_t rem = ncols - (nsub - 1) * wmax;

#if defined(COMPILE_FOR_NCRISC)
    constexpr uint32_t slots = get_named_compile_time_arg_val("slots");
    constexpr uint32_t outstanding = get_named_compile_time_arg_val("outstanding");
    static_assert(outstanding >= 1 && outstanding < slots && outstanding <= 8);
    constexpr uint32_t slot_bytes = blk_tiles * tile_bytes;

    const uint64_t src_base = get_noc_addr_from_bank_id<true>(
        get_arg_val<uint32_t>(0), get_common_arg_val<uint32_t>(0) + get_arg_val<uint32_t>(1));
    const uint32_t ring_base = get_write_ptr(cb_buf);
    const uint32_t ring_end = ring_base + slots * slot_bytes;
    uint32_t src_off = 0;
    uint32_t pending = 0, issue_trid = 1, wait_trid = 1;
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
    for (uint32_t s = 0; s < nsub; ++s) {
        const uint32_t wid = s == nsub - 1 ? rem : wmax;
        const uint32_t bytes = kb * wid * tile_bytes;
        for (uint32_t b = 0; b < kt / kb; ++b) {
            cb_reserve_back(cb_buf, blk_tiles * (pending + 1));
            uint32_t dst = get_write_ptr(cb_buf) + pending * slot_bytes;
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
                cb_push_back(cb_buf, blk_tiles);
                wait_trid = wait_trid == outstanding ? 1 : wait_trid + 1;
                --pending;
            }
        }
    }
    noc_async_read_barrier();
    for (; pending > 0; --pending) {
        cb_push_back(cb_buf, blk_tiles);
    }
    noc_async_read_set_trid(0);
    noc_async_read_barrier();

#elif defined(COMPILE_FOR_BRISC)
    constexpr uint32_t n_out_tiles = get_named_compile_time_arg_val("n_out_tiles");
    const uint32_t first_col = get_arg_val<uint32_t>(3);
    const uint32_t out0_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t out1_addr = get_common_arg_val<uint32_t>(2);
    auto dram_addr = [](uint32_t base, uint32_t page) __attribute__((always_inline)) {
        return get_noc_addr_from_bank_id<true>(page & 7u, base + (page >> 3) * tile_bytes);
    };

    if constexpr (glu) {
        constexpr uint32_t h = wmax / 2;
        for (uint32_t s = 0; s < nsub; ++s) {
            const uint32_t out_col_base = first_col / 2 + s * h;
            for (uint32_t b = 0; b < kt / kb; ++b) {
                cb_wait_front(cb_buf, blk_tiles);
                const uint32_t src = get_read_ptr(cb_buf);
                for (uint32_t i = 0; i < kb; ++i) {
                    const uint32_t row_base = (b * kb + i) * n_out_tiles + out_col_base;
                    const uint32_t row_src = src + i * wmax * tile_bytes;
                    for (uint32_t j = 0; j < h; ++j) {
                        const uint32_t page = row_base + j;
                        noc_async_write(row_src + j * tile_bytes, dram_addr(out0_addr, page), tile_bytes);
                        noc_async_write(row_src + (h + j) * tile_bytes, dram_addr(out1_addr, page), tile_bytes);
                    }
                }
                noc_async_writes_flushed();
                cb_pop_front(cb_buf, blk_tiles);
            }
        }
    } else {
        for (uint32_t s = 0; s < nsub; ++s) {
            const uint32_t wid = s == nsub - 1 ? rem : wmax;
            const uint32_t col_base = first_col + s * wmax;
            for (uint32_t b = 0; b < kt / kb; ++b) {
                cb_wait_front(cb_buf, blk_tiles);
                const uint32_t src = get_read_ptr(cb_buf);
                for (uint32_t i = 0; i < kb; ++i) {
                    const uint32_t row_base = (b * kb + i) * n_out_tiles + col_base;
                    const uint32_t row_src = src + i * wid * tile_bytes;
                    for (uint32_t j = 0; j < wid; ++j) {
                        noc_async_write(row_src + j * tile_bytes, dram_addr(out0_addr, row_base + j), tile_bytes);
                    }
                }
                noc_async_writes_flushed();
                cb_pop_front(cb_buf, blk_tiles);
            }
        }
    }
    noc_async_write_barrier();
#endif
}
