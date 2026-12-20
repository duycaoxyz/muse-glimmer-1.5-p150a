// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// Modified for Muse-Glimmer-1.5-30B Blackhole p150a v9: adds STREAM_LAYOUT (SHARDED == 2)
//   reading fused [gate|up] stream_layout weights DIRECTLY from DRAM banks (zero unstream_gate_up!).
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t cb_w = 1, cb_gu = 16, cb_h = 17;
constexpr uint32_t FLAG_INVALID = 0, FLAG_VALID = 1;

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t IBW = get_compile_time_arg_val(1);
    constexpr uint32_t PW = get_compile_time_arg_val(2);
    constexpr uint32_t NP = get_compile_time_arg_val(3);
    constexpr uint32_t NB = get_compile_time_arg_val(4);
    constexpr uint32_t NRB = get_compile_time_arg_val(5);
    constexpr uint32_t OBH = get_compile_time_arg_val(6);
    constexpr uint32_t PN = get_compile_time_arg_val(7);
    constexpr uint32_t MODE = get_compile_time_arg_val(8);     // 0 exact, 1 fp32, 2 raw, 3 bf16
    constexpr uint32_t W_LAYOUT = get_compile_time_arg_val(9); // 0 interleaved, 1 width-sharded, 2 stream-glu
    constexpr uint32_t TBW = get_compile_time_arg_val(10);     // weight tile bytes
    constexpr uint32_t SEGMAX = get_compile_time_arg_val(11);
    constexpr uint32_t SH = get_compile_time_arg_val(12);
    constexpr uint32_t SW = get_compile_time_arg_val(13);
    constexpr uint32_t NWT = get_compile_time_arg_val(14);     // interleaved pitch (or stream group half-width h)
    constexpr uint32_t NOUTT = get_compile_time_arg_val(15);   // out's tile columns
    constexpr uint32_t SWT = get_compile_time_arg_val(16);     // sharded pitch (or stream out tiles per bank)
    constexpr auto g_args = TensorAccessorArgs<17>();
    constexpr auto u_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    constexpr auto o_args = TensorAccessorArgs<u_args.next_compile_time_args_offset()>();
    constexpr uint32_t W2 = 2 * PW;
    constexpr uint32_t BLK = IBW * W2;
    static_assert(W2 % SW == 0, "glu: passes of whole subblocks");

    uint32_t i = 0;
    const uint32_t g_addr = get_arg_val<uint32_t>(i++);
    const uint32_t u_addr = get_arg_val<uint32_t>(i++);
    const uint32_t o_addr = get_arg_val<uint32_t>(i++);
    const bool sender = get_arg_val<uint32_t>(i++) != 0;
    const uint32_t ndest = get_arg_val<uint32_t>(i++);
    const uint32_t mx0 = get_arg_val<uint32_t>(i++);
    const uint32_t my0 = get_arg_val<uint32_t>(i++);
    const uint32_t mx1 = get_arg_val<uint32_t>(i++);
    const uint32_t my1 = get_arg_val<uint32_t>(i++);
    const uint32_t sx = get_arg_val<uint32_t>(i++);
    const uint32_t sy = get_arg_val<uint32_t>(i++);
    i++;  // (the core's first weight column: in the segments)
    const uint32_t oc0 = get_arg_val<uint32_t>(i++);    // the core's first out column tile
    const uint32_t vcols = get_arg_val<uint32_t>(i++);  // the core's valid block columns
    const uint32_t r0 = get_arg_val<uint32_t>(i++);
    const uint32_t mt = get_arg_val<uint32_t>(i++);
    const uint32_t nbt = get_arg_val<uint32_t>(i++);
    const uint32_t seg0 = i;

    const auto g_acc = TensorAccessor(g_args, g_addr, TBW);
    const auto u_acc = TensorAccessor(u_args, u_addr, TBW);
    const auto o_acc = TensorAccessor(o_args, o_addr, 2048);
    const uint32_t sem_s = get_semaphore(2), sem_r = get_semaphore(3);
    volatile tt_l1_ptr uint32_t* sender_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_s);
    volatile tt_l1_ptr uint32_t* recv_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_r);
    if (sender) {
        *recv_sem = FLAG_VALID;
    }

    // Issue pass p's K block kb into c_1
    auto issue = [&](uint32_t p, uint32_t kb) {
        const uint32_t sp = seg0 + p * (1 + 4 * SEGMAX);
        const uint32_t nseg = get_arg_val<uint32_t>(sp);
        cb_reserve_back(cb_w, BLK);
        const uint32_t dst = get_write_ptr(cb_w);
        if constexpr (W_LAYOUT == 2) {
            // Direct bank-contiguous stream_layout GLU read:
            // In bank b, each group grp (covering h = NWT output tiles) stores KT rows of
            // [h gate tiles, h up tiles] contiguously at bank byte offset ((grp * KT + row) * 2*h) * TBW.
            constexpr uint32_t H_GRP = NWT;
            constexpr uint32_t W_STRM = 2 * H_GRP;
            for (uint32_t s = 0; s < nseg; ++s) {
                const uint32_t b = get_arg_val<uint32_t>(sp + 1 + 4 * s);
                const uint32_t c_loc = get_arg_val<uint32_t>(sp + 2 + 4 * s);  // bank-local output col start
                const uint32_t n = get_arg_val<uint32_t>(sp + 3 + 4 * s);      // count of output cols in this bank
                const uint32_t j0 = get_arg_val<uint32_t>(sp + 4 + 4 * s);     // offset in pass [0..PW)
                uint32_t off_col = 0;
                while (off_col < n) {
                    const uint32_t cur_c = c_loc + off_col;
                    const uint32_t grp = cur_c / H_GRP;
                    const uint32_t in_g = cur_c % H_GRP;
                    const uint32_t take = (n - off_col < H_GRP - in_g) ? (n - off_col) : (H_GRP - in_g);
                    const uint32_t grp_base_tiles = grp * KT * W_STRM;
                    const uint32_t take_bytes = take * TBW;
                    for (uint32_t k = 0; k < IBW; ++k) {
                        const uint32_t row = kb * IBW + k;
                        const uint32_t row_tile = grp_base_tiles + row * W_STRM;
                        const uint32_t g_off = (row_tile + in_g) * TBW;
                        const uint32_t u_off = (row_tile + H_GRP + in_g) * TBW;
                        const uint32_t gd = dst + (k * W2 + j0 + off_col) * TBW;
                        const uint32_t ud = dst + (k * W2 + PW + j0 + off_col) * TBW;
                        noc_async_read(get_noc_addr_from_bank_id<true>(b, g_addr + g_off), gd, take_bytes);
                        noc_async_read(get_noc_addr_from_bank_id<true>(b, g_addr + u_off), ud, take_bytes);
                    }
                    off_col += take;
                }
            }
        } else {
            for (uint32_t k = 0; k < IBW; ++k) {
                const uint32_t row = kb * IBW + k;
                for (uint32_t s = 0; s < nseg; ++s) {
                    const uint32_t b = get_arg_val<uint32_t>(sp + 1 + 4 * s);
                    const uint32_t c = get_arg_val<uint32_t>(sp + 2 + 4 * s);
                    const uint32_t n = get_arg_val<uint32_t>(sp + 3 + 4 * s);
                    const uint32_t j = get_arg_val<uint32_t>(sp + 4 + 4 * s);
                    const uint32_t gd = dst + (k * W2 + j) * TBW, ud = dst + (k * W2 + PW + j) * TBW;
                    if constexpr (W_LAYOUT == 1) {
                        const uint32_t off = (row * SWT + c) * TBW;
                        noc_async_read(get_noc_addr_from_bank_id<true>(b, g_addr + off), gd, n * TBW);
                        noc_async_read(get_noc_addr_from_bank_id<true>(b, u_addr + off), ud, n * TBW);
                    } else {
                        for (uint32_t t = 0; t < n; ++t) {
                            noc_async_read_page(row * NWT + c + t, g_acc, gd + t * TBW);
                            noc_async_read_page(row * NWT + c + t, u_acc, ud + t * TBW);
                        }
                    }
                }
            }
        }
    };
    bool issued = false;
    for (uint32_t rb = 0; rb < NRB; ++rb) {
        for (uint32_t p = 0; p < NP; ++p) {
            for (uint32_t kb = 0; kb < NB; ++kb) {
                if (sender) {
                    if (!issued) {
                        issue(p, kb);
                    }
                    issued = false;
                    const uint32_t dst = get_write_ptr(cb_w);
                    noc_async_read_barrier();
                    if (ndest > 0) {
                        noc_semaphore_wait(sender_sem, ndest);
                        noc_semaphore_set(sender_sem, 0);
                        noc_async_write_multicast(
                            dst, get_noc_multicast_addr(mx0, my0, mx1, my1, dst), BLK * TBW, ndest, true);
#ifdef ARCH_BLACKHOLE
                        noc_async_writes_flushed();
#endif
                        noc_semaphore_set_multicast(sem_r, get_noc_multicast_addr(mx0, my0, mx1, my1, sem_r), ndest);
                    }
                } else {
                    cb_reserve_back(cb_w, BLK);
                    noc_semaphore_set(recv_sem, FLAG_INVALID);
                    noc_semaphore_inc(get_noc_addr(sx, sy, sem_s), 1);
                    noc_semaphore_wait(recv_sem, FLAG_VALID);
                }
                cb_push_back(cb_w, BLK);
            }
            if (sender && (p + 1 < NP || rb + 1 < NRB)) {
                issue(p + 1 < NP ? p + 1 : 0, 0);
                issued = true;
            }

            const uint32_t rbase = r0 + rb * OBH;
            if constexpr (MODE == 2) {
                cb_wait_front(cb_gu, OBH * W2);
                const uint32_t rd = get_read_ptr(cb_gu);
                constexpr uint32_t NSBW = W2 / SW;
                for (uint32_t q = 0; q < OBH * W2; ++q) {
                    const uint32_t sb = q / (SH * SW), in = q % (SH * SW);
                    const uint32_t m = (sb / NSBW) * SH + in / SW;
                    const uint32_t cc = (sb % NSBW) * SW + in % SW;
                    const uint32_t j = cc < PW ? cc : cc - PW;
                    if (rbase + m >= mt || p * PW + j >= vcols) {
                        continue;
                    }
                    const uint32_t col = oc0 + p * PW + j + (cc < PW ? 0 : nbt);
                    noc_async_write_page((rbase + m) * NOUTT + col, o_acc, rd + q * 2048);
                }
                noc_async_write_barrier();
                cb_pop_front(cb_gu, OBH * W2);
            } else if constexpr (MODE == 3) {
                const uint32_t total_pairs = OBH * PW;
                for (uint32_t idx = 0; idx < total_pairs; idx += 4) {
                    const uint32_t batch = (total_pairs - idx >= 4) ? 4 : (total_pairs - idx);
                    cb_wait_front(cb_h, 4);
                    const uint32_t rd = get_read_ptr(cb_h);
                    for (uint32_t q = 0; q < batch; ++q) {
                        const uint32_t cur = idx + q;
                        const uint32_t m = cur / PW;
                        const uint32_t j = cur % PW;
                        if (rbase + m < mt && p * PW + j < vcols) {
                            noc_async_write_page((rbase + m) * NOUTT + oc0 + p * PW + j, o_acc, rd + q * 2048);
                        }
                    }
                    noc_async_writes_flushed();
                    cb_pop_front(cb_h, 4);
                }
                noc_async_write_barrier();
            } else {
                cb_wait_front(cb_h, OBH * PW);
                const uint32_t rd = get_read_ptr(cb_h);
                for (uint32_t m = 0; m < OBH; ++m) {
                    if (rbase + m >= mt) {
                        break;
                    }
                    for (uint32_t j = 0; j < PW && p * PW + j < vcols; ++j) {
                        noc_async_write_page((rbase + m) * NOUTT + oc0 + p * PW + j, o_acc, rd + (m * PW + j) * 2048);
                    }
                }
                noc_async_write_barrier();
                cb_pop_front(cb_h, OBH * PW);
            }
        }
    }
    noc_async_atomic_barrier();
}
