// SPDX-FileCopyrightText: © 2026 Lottolabs
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Standalone DRAM-streaming decode matmul for single-device Blackhole p150a (v9):
//   out[1, 1, rows<=32, N] = (x[1, 1, rows, K] @ W[K, N]) [* col_scale[1, 1, 1, N]]
// Features:
//   - Optional half-tile L1 activations/outputs (th=16 for rows<=16) + 64B-aligned zero padding
//   - Rotated full-tile (2048B/1024B) DRAM and L1 x gather (eliminating 4x 512B L1 hot-spots)
//   - Optional dual-NoC split weight loader (split=1: NCRISC NOC0 even K-blocks + BRISC NOC1 odd K-blocks)
//   - Optional fused per-output-column BF16 scale epilogue (has_col_scale=1, <1 us overhead)

#include <cstdint>
#include "read_vc.hpp"
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "api/dataflow/dataflow_api.h"
#else
#include "api/compute/bcast.h"
#include "api/compute/common.h"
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
constexpr bool x_is_dram = get_named_compile_time_arg_val("x_is_dram") == 1;
constexpr bool x_coop = get_named_compile_time_arg_val("x_coop") == 1;
constexpr uint32_t num_cores = get_named_compile_time_arg_val("num_cores");
constexpr bool split_noc = get_named_compile_time_arg_val("split_noc") == 1;
constexpr bool has_col_scale = get_named_compile_time_arg_val("has_col_scale") == 1;

constexpr uint32_t cb_in0 = 0;
constexpr uint32_t cb_in1 = 1;
constexpr uint32_t cb_in1_b = 2;
constexpr uint32_t cb_xdone = 3;
constexpr uint32_t cb_scale = 4;
constexpr uint32_t cb_pre = 5;
constexpr uint32_t cb_xgo = 6;
constexpr uint32_t cb_out = 16;

constexpr uint32_t sem_xready_id = 0;
constexpr uint32_t sem_xgo_id = 1;

constexpr uint32_t blk_tiles = kb * wmax;
constexpr uint32_t kblocks = kt / kb;
static_assert(kt % kb == 0);
static_assert(rows >= 1 && rows <= 32 && (th == 16 || th == 32) && th >= rows);
static_assert(!glu || (wmax % 2 == 0));

#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
constexpr uint32_t l1_x_tile_bytes = th * 32 * 2;  // BF16: 1024 (th=16) or 2048 (th=32)

FORCE_INLINE void slice_of(uint32_t idx, uint32_t& start, uint32_t& cnt) {
    constexpr uint32_t q = kt / num_cores;
    constexpr uint32_t r = kt % num_cores;
    cnt = q + (idx < r ? 1 : 0);
    start = idx * q + (idx < r ? idx : r);
}

FORCE_INLINE void read_x_tile(uint64_t src, uint32_t dst) {
    constexpr uint32_t top = rows < 16 ? rows : 16;
    constexpr uint32_t bottom = rows > 16 ? rows - 16 : 0;
    constexpr uint32_t x_top = (top * 32 + 63) / 64 * 64;
    constexpr uint32_t x_bottom = (bottom * 32 + 63) / 64 * 64;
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

// Fast rotated DRAM x gather (strided by step=1 or 2 for single/dual RISC).
FORCE_INLINE void x_gather_dram(uint32_t xaddr, uint32_t in0, uint32_t rot, uint32_t start, uint32_t step) {
    for (uint32_t i = start; i < kt; i += step) {
        const uint32_t t = (i + rot) % kt;
        const uint64_t src = get_noc_addr_from_bank_id<true>(t % 8, xaddr + (t / 8) * 2048);
        read_x_tile(src, in0 + t * l1_x_tile_bytes);
    }
}

// Fast rotated generic (L1 or DRAM) x gather via TensorAccessor.
template <typename Acc>
FORCE_INLINE void x_gather_acc(const Acc& x, uint32_t in0, uint32_t rot, uint32_t start, uint32_t step) {
    for (uint32_t i = start; i < kt; i += step) {
        const uint32_t t = (i + rot) % kt;
        read_x_tile(x.get_noc_addr(t), in0 + t * l1_x_tile_bytes);
    }
}
#endif
}  // namespace

void kernel_main() {
    ink_set_read_vc();
    // Per-core runtime args: [bank, run_bytes, ncols, first_out_col, core_idx]
    const uint32_t bank = get_arg_val<uint32_t>(0);
    const uint32_t run = get_arg_val<uint32_t>(1);
    const uint32_t ncols = get_arg_val<uint32_t>(2);
    const uint32_t first_col = get_arg_val<uint32_t>(3);
    const uint32_t core_idx = get_arg_val<uint32_t>(4);
    const uint32_t nsub = (ncols + wmax - 1) / wmax;
    const uint32_t rem = ncols - (nsub - 1) * wmax;
    const uint32_t rot = (core_idx * 7) % kt;

#if defined(COMPILE_FOR_NCRISC)
    constexpr uint32_t tile_bytes = get_named_compile_time_arg_val("in1_tile_bytes");
    constexpr uint32_t slots = get_named_compile_time_arg_val("slots");
    constexpr uint32_t outstanding = get_named_compile_time_arg_val("outstanding");
    static_assert(outstanding >= 1 && outstanding < slots && outstanding <= 8);
    constexpr uint32_t slot_bytes = blk_tiles * tile_bytes;

    constexpr auto x_args = TensorAccessorArgs<0>();
    const auto x_acc = TensorAccessor(x_args, get_common_arg_val<uint32_t>(2), 2048);

    const uint32_t w_addr = get_common_arg_val<uint32_t>(0);
    const uint64_t src_base = get_noc_addr_from_bank_id<true>(bank, w_addr + run);
    const uint32_t ring_base = get_write_ptr(cb_in1);
    const uint32_t ring_end = ring_base + slots * slot_bytes;

    if constexpr (x_coop) {
        // Step 1: NCRISC reads odd tiles of core_idx's contiguous DRAM slice
        uint32_t my_start = 0, my_cnt = 0;
        slice_of(core_idx, my_start, my_cnt);
        const uint32_t in0 = get_write_ptr(cb_in0);
        const uint32_t xaddr = get_common_arg_val<uint32_t>(2);
        cb_reserve_back(cb_xdone, 1);
        for (uint32_t k = 1; k < my_cnt; k += 2) {
            const uint32_t t = my_start + k;
            const uint64_t src = get_noc_addr_from_bank_id<true>(t % 8, xaddr + (t / 8) * 2048);
            read_x_tile(src, in0 + t * l1_x_tile_bytes);
        }
        noc_async_read_barrier();
        cb_push_back(cb_xdone, 1);

        // Wait for BRISC global barrier -> all peers' slices ready in L1
        cb_wait_front(cb_xgo, 1);
        cb_pop_front(cb_xgo, 1);

        // Step 3: NCRISC gathers odd ring steps from peers' L1 on NOC0
        for (uint32_t step = 1; step < num_cores; step += 2) {
            const uint32_t peer = (core_idx + step) % num_cores;
            uint32_t p_start = 0, p_cnt = 0;
            slice_of(peer, p_start, p_cnt);
            if (p_cnt > 0) {
                const uint32_t px = get_common_arg_val<uint32_t>(4 + 2 * peer);
                const uint32_t py = get_common_arg_val<uint32_t>(5 + 2 * peer);
                const uint32_t off = p_start * l1_x_tile_bytes;
                noc_async_read(get_noc_addr(px, py, in0 + off), in0 + off, p_cnt * l1_x_tile_bytes);
            }
        }
        noc_async_read_barrier();
        cb_reserve_back(cb_xdone, 1);
        cb_push_back(cb_xdone, 1);
        cb_wait_front(cb_in0, kt);
    } else if constexpr (x_first) {
        cb_reserve_back(cb_xdone, 1);
        if constexpr (x_is_dram) {
            x_gather_dram(get_common_arg_val<uint32_t>(2), get_write_ptr(cb_in0), bank, 1, 2);
        } else {
            x_gather_acc(x_acc, get_write_ptr(cb_in0), rot, 1, 2);
        }
        noc_async_read_barrier();
        cb_push_back(cb_xdone, 1);
        cb_wait_front(cb_in0, kt);
    }

    uint32_t sub_off = 0;
    uint32_t pending = 0, issue_trid = 1, wait_trid = 1;
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
    for (uint32_t s = 0; s < nsub; ++s) {
        const uint32_t bytes = kb * (s == nsub - 1 ? rem : wmax) * tile_bytes;
        constexpr uint32_t b_step = split_noc ? 2 : 1;
        for (uint32_t b = 0; b < kblocks; b += b_step) {
            cb_reserve_back(cb_in1, blk_tiles * (pending + 1));
            uint32_t dst = get_write_ptr(cb_in1) + pending * slot_bytes;
            if (dst >= ring_end) {
                dst -= slots * slot_bytes;
            }
            noc_async_read_set_trid(issue_trid);
            noc_async_read(src_base + sub_off + b * bytes, dst, bytes);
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
        sub_off += kblocks * bytes;
    }
    noc_async_read_barrier();
    for (; pending > 0; --pending) {
        cb_push_back(cb_in1, blk_tiles);
    }
    noc_async_read_set_trid(0);
    noc_async_read_barrier();

#elif defined(COMPILE_FOR_BRISC)
    constexpr uint32_t tile_bytes = get_named_compile_time_arg_val("in1_tile_bytes");
    constexpr uint32_t slots = get_named_compile_time_arg_val("slots");
    constexpr uint32_t outstanding = get_named_compile_time_arg_val("outstanding");
    constexpr uint32_t slot_bytes = blk_tiles * tile_bytes;

    constexpr uint32_t dram_out_tile_bytes = get_named_compile_time_arg_val("out_tile_bytes");
    constexpr uint32_t out_elem_bytes = dram_out_tile_bytes / 1024;
    constexpr uint32_t l1_out_tile_bytes = th * 32 * out_elem_bytes;
    constexpr uint32_t out_face_bytes = 256 * out_elem_bytes;
    constexpr uint32_t out_row_bytes = 16 * out_elem_bytes;
    constexpr bool pad_zero = get_named_compile_time_arg_val("pad_zero") == 1;
    static_assert(!pad_zero || (rows <= 16 && dram_out_tile_bytes == 2048 && MEM_ZEROS_SIZE >= 512));

    constexpr uint32_t dram_x_tile_bytes = 2048;
    constexpr uint32_t top = rows < 16 ? rows : 16;
    constexpr uint32_t bottom = rows > 16 ? rows - 16 : 0;
    constexpr uint32_t o_top = (top * out_row_bytes + 63) / 64 * 64;
    constexpr uint32_t o_bottom = (bottom * out_row_bytes + 63) / 64 * 64;

    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto out_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto scale_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    const auto x_acc = TensorAccessor(x_args, get_common_arg_val<uint32_t>(2), dram_x_tile_bytes);
    const auto out_acc = TensorAccessor(out_args, get_common_arg_val<uint32_t>(1), dram_out_tile_bytes);
    const auto scale_acc = TensorAccessor(scale_args, get_common_arg_val<uint32_t>(3), 2048);

    // Optional per-column BF16 scale tiles (read in parallel with x gather, matching tile height th)
    constexpr uint32_t l1_scale_tile_bytes = th * 32 * 2;
    const uint32_t ncols_out = glu ? (ncols / 2) : ncols;
    if constexpr (has_col_scale) {
        cb_reserve_back(cb_scale, ncols_out);
        const uint32_t sc_ptr = get_write_ptr(cb_scale);
        for (uint32_t j = 0; j < ncols_out; ++j) {
            noc_async_read(scale_acc.get_noc_addr(first_col + j), sc_ptr + j * l1_scale_tile_bytes, l1_scale_tile_bytes);
        }
    }

    // Gather x tiles
    cb_reserve_back(cb_in0, kt);
    const uint32_t in0 = get_write_ptr(cb_in0);
    if constexpr (x_coop) {
        // Step 1: BRISC reads even tiles of core_idx's contiguous DRAM slice
        uint32_t my_start = 0, my_cnt = 0;
        slice_of(core_idx, my_start, my_cnt);
        const uint32_t xaddr = get_common_arg_val<uint32_t>(2);
        for (uint32_t k = 0; k < my_cnt; k += 2) {
            const uint32_t t = my_start + k;
            const uint64_t src = get_noc_addr_from_bank_id<true>(t % 8, xaddr + (t / 8) * 2048);
            read_x_tile(src, in0 + t * l1_x_tile_bytes);
        }
        noc_async_read_barrier();
        if constexpr (has_col_scale) {
            cb_push_back(cb_scale, ncols_out);
        }
        // Wait for NCRISC Step 1 half
        cb_wait_front(cb_xdone, 1);
        cb_pop_front(cb_xdone, 1);

        // Step 2: Global barrier across num_cores
        const uint32_t sem_ready_addr = get_semaphore(sem_xready_id);
        const uint32_t sem_go_addr = get_semaphore(sem_xgo_id);
        volatile tt_l1_ptr uint32_t* sem_ready_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_ready_addr);
        volatile tt_l1_ptr uint32_t* sem_go_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_go_addr);
        if (core_idx == 0) {
            if constexpr (num_cores > 1) {
                noc_semaphore_wait(sem_ready_ptr, num_cores - 1);
                noc_semaphore_set(sem_ready_ptr, 0);
                for (uint32_t p = 1; p < num_cores; ++p) {
                    const uint32_t px = get_common_arg_val<uint32_t>(4 + 2 * p);
                    const uint32_t py = get_common_arg_val<uint32_t>(5 + 2 * p);
                    noc_semaphore_inc(get_noc_addr(px, py, sem_go_addr), 1);
                }
                noc_async_atomic_barrier();
            }
        } else {
            const uint32_t c0x = get_common_arg_val<uint32_t>(4);
            const uint32_t c0y = get_common_arg_val<uint32_t>(5);
            noc_semaphore_inc(get_noc_addr(c0x, c0y, sem_ready_addr), 1);
            noc_semaphore_wait(sem_go_ptr, 1);
            noc_semaphore_set(sem_go_ptr, 0);
        }
        // Release NCRISC for Step 3
        cb_reserve_back(cb_xgo, 1);
        cb_push_back(cb_xgo, 1);

        // Step 3: BRISC gathers even ring steps from peers' L1 on NOC1
        for (uint32_t step = 2; step < num_cores; step += 2) {
            const uint32_t peer = (core_idx + step) % num_cores;
            uint32_t p_start = 0, p_cnt = 0;
            slice_of(peer, p_start, p_cnt);
            if (p_cnt > 0) {
                const uint32_t px = get_common_arg_val<uint32_t>(4 + 2 * peer);
                const uint32_t py = get_common_arg_val<uint32_t>(5 + 2 * peer);
                const uint32_t off = p_start * l1_x_tile_bytes;
                noc_async_read(get_noc_addr(px, py, in0 + off), in0 + off, p_cnt * l1_x_tile_bytes);
            }
        }
        noc_async_read_barrier();
        cb_wait_front(cb_xdone, 1);
        cb_pop_front(cb_xdone, 1);
        cb_push_back(cb_in0, kt);
    } else {
        if constexpr (x_first) {
            if constexpr (x_is_dram) {
                x_gather_dram(get_common_arg_val<uint32_t>(2), in0, bank, 0, 2);
            } else {
                x_gather_acc(x_acc, in0, rot, 0, 2);
            }
        } else {
            if constexpr (x_is_dram) {
                x_gather_dram(get_common_arg_val<uint32_t>(2), in0, bank, 0, 1);
            } else {
                x_gather_acc(x_acc, in0, rot, 0, 1);
            }
        }
        noc_async_read_barrier();
        if constexpr (has_col_scale) {
            cb_push_back(cb_scale, ncols_out);
        }
        if constexpr (x_first) {
            cb_wait_front(cb_xdone, 1);
            cb_pop_front(cb_xdone, 1);
        }
        cb_push_back(cb_in0, kt);
    }

    auto write_subblock = [&](uint32_t s_idx, uint32_t col_start) {
        const uint32_t wid = glu ? (wmax / 2) : (s_idx == nsub - 1 ? rem : wmax);
        cb_wait_front(cb_out, wmax);
        const uint32_t src = get_read_ptr(cb_out);
        for (uint32_t j = 0; j < wid; ++j) {
            const uint32_t t = src + j * l1_out_tile_bytes;
            const uint64_t dst = out_acc.get_noc_addr(col_start + j);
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
            } else if constexpr (bottom == 0 && top >= 8 && out_elem_bytes == 2) {
                noc_async_write(t, dst, 1024);
            } else if constexpr (bottom >= 8 && out_elem_bytes == 2) {
                noc_async_write(t, dst, 2048);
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
    };

    if constexpr (split_noc) {
        // Dual-NoC weight streaming: BRISC streams odd K-blocks on NOC1 into cb_in1_b
        // while draining completed cb_out subblocks between subblocks.
        const uint32_t w_addr = get_common_arg_val<uint32_t>(0);
        const uint64_t src_base = get_noc_addr_from_bank_id<true>(bank, w_addr + run);
        const uint32_t ring_base = get_write_ptr(cb_in1_b);
        const uint32_t ring_end = ring_base + slots * slot_bytes;
        uint32_t sub_off = 0;
        uint32_t pending = 0, issue_trid = 1, wait_trid = 1;
        uint32_t wrote_s = 0, col = first_col;
        reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
        for (uint32_t s = 0; s < nsub; ++s) {
            // Guarantee at least 1 free cb_out slot (cb_out holds 2 subblocks) before starting subblock s
            while (wrote_s + 2 <= s) {
                write_subblock(wrote_s, col);
                col += glu ? (wmax / 2) : (wrote_s == nsub - 1 ? rem : wmax);
                ++wrote_s;
            }
            const uint32_t bytes = kb * (s == nsub - 1 ? rem : wmax) * tile_bytes;
            for (uint32_t b = 1; b < kblocks; b += 2) {
                // Opportunistically drain any finished output subblock so TRISC never stalls on cb_out
                if (wrote_s < s && cb_pages_available_at_front(cb_out, wmax)) {
                    write_subblock(wrote_s, col);
                    col += glu ? (wmax / 2) : (wrote_s == nsub - 1 ? rem : wmax);
                    ++wrote_s;
                }
                cb_reserve_back(cb_in1_b, blk_tiles * (pending + 1));
                uint32_t dst = get_write_ptr(cb_in1_b) + pending * slot_bytes;
                if (dst >= ring_end) {
                    dst -= slots * slot_bytes;
                }
                noc_async_read_set_trid(issue_trid);
                noc_async_read(src_base + sub_off + b * bytes, dst, bytes);
                issue_trid = issue_trid == outstanding ? 1 : issue_trid + 1;
                if (++pending == outstanding) {
                    if constexpr (outstanding == 1) {
                        noc_async_read_barrier();
                    } else {
                        noc_async_read_barrier_with_trid(wait_trid);
                    }
                    cb_push_back(cb_in1_b, blk_tiles);
                    wait_trid = wait_trid == outstanding ? 1 : wait_trid + 1;
                    --pending;
                }
            }
            sub_off += kblocks * bytes;
        }
        noc_async_read_barrier();
        for (; pending > 0; --pending) {
            cb_push_back(cb_in1_b, blk_tiles);
        }
        noc_async_read_set_trid(0);
        noc_async_read_barrier();
        while (wrote_s < nsub) {
            write_subblock(wrote_s, col);
            col += glu ? (wmax / 2) : (wrote_s == nsub - 1 ? rem : wmax);
            ++wrote_s;
        }
    } else {
        uint32_t col = first_col;
        for (uint32_t s = 0; s < nsub; ++s) {
            write_subblock(s, col);
            col += glu ? (wmax / 2) : (s == nsub - 1 ? rem : wmax);
        }
    }
    noc_async_write_barrier();

#else  // TRISC
    const uint32_t ncols_out = glu ? (ncols / 2) : ncols;
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_in0, cb_in1, cb_out);
    uint32_t cur = wmax;
    matmul_block_init(cb_in0, cb_in1, 0, wmax, 1, kt);
    cb_wait_front(cb_in0, kt);
    if constexpr (has_col_scale) {
        cb_wait_front(cb_scale, ncols_out);
    }
    uint32_t out_col_off = 0;
    for (uint32_t s = 0; s < nsub; ++s) {
        const uint32_t wid = s == nsub - 1 ? rem : wmax;
        const uint32_t out_w = glu ? (wmax / 2) : wid;
        if (glu || has_col_scale || wid != cur) {
            if constexpr (has_col_scale) {
                reconfig_data_format(cb_in1, cb_in0);
                pack_reconfig_data_format(cb_pre);
            }
            matmul_block_init(cb_in0, cb_in1, 0, wid, 1, kt);
            cur = wid;
        }
        tile_regs_acquire();
        for (uint32_t b = 0; b < kblocks; ++b) {
            const uint32_t src_cb = (split_noc && (b & 1)) ? cb_in1_b : cb_in1;
            cb_wait_front(src_cb, blk_tiles);
            for (uint32_t i = 0; i < kb; ++i) {
                matmul_block(cb_in0, src_cb, b * kb + i, i * wid, 0, 0, wid, 1, kt);
            }
            cb_pop_front(src_cb, blk_tiles);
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

        if constexpr (has_col_scale) {
            cb_reserve_back(cb_pre, wmax);
            tile_regs_wait();
            for (uint32_t j = 0; j < out_w; ++j) {
                pack_tile(j, cb_pre, j);
            }
            tile_regs_release();
            cb_push_back(cb_pre, wmax);

            cb_wait_front(cb_pre, wmax);
            reconfig_data_format(cb_pre, cb_scale);
            pack_reconfig_data_format(cb_out);
            mul_bcast_rows_init(cb_pre, cb_scale);
            tile_regs_acquire();
            for (uint32_t j = 0; j < out_w; ++j) {
                mul_tiles_bcast_rows(cb_pre, cb_scale, j, out_col_off + j, j);
            }
            tile_regs_commit();
            cb_reserve_back(cb_out, wmax);
            tile_regs_wait();
            for (uint32_t j = 0; j < out_w; ++j) {
                pack_tile(j, cb_out, j);
            }
            tile_regs_release();
            cb_push_back(cb_out, wmax);
            cb_pop_front(cb_pre, wmax);
        } else {
            cb_reserve_back(cb_out, wmax);
            tile_regs_wait();
            for (uint32_t j = 0; j < out_w; ++j) {
                pack_tile(j, cb_out, j);
            }
            tile_regs_release();
            cb_push_back(cb_out, wmax);
        }
        out_col_off += out_w;
    }
    if constexpr (has_col_scale) {
        cb_pop_front(cb_scale, ncols_out);
    }
    cb_pop_front(cb_in0, kt);
#endif
}
