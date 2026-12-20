// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// Modified by Xylolabs, 2026: the in1 sender and receiver of the 2-D multicast matmul in one kernel, reading the gate
// and up columns of a pass side by side, with the output writer of the GLU program. Adapted from tenstorrent/tt-metal
// v0.81.1, ttnn/cpp/ttnn/operations/matmul/device/kernels/dataflow/reader_bmm_tile_layout_in1_sender_writer_padding.cpp
// and reader_bmm_tile_layout_in1_receiver_writer_padding.cpp.
// SPDX-License-Identifier: Apache-2.0
//
// The weight path and the writes of glu_matmul (glu_matmul.py; glu_compute.cpp). For every (row block, pass) and K
// block, an IBW x 2 PW block of weight tiles into c_1, row by row: the gate's PW columns of the pass, then the up's
// same PW columns. The first core of a core column (SENDER) reads it (columns past the core's valid width are not
// read) and multicasts it down its column with the handshake of glu_x.cpp (semaphores 2 and 3). Interleaved weights
// are read page by page; width-sharded weights as runs inside each DRAM bank's shard, a pass's columns cut at shard
// boundaries into at most SEGMAX segments (runtime arguments: bank, first column in the shard, tiles, first column of
// the run in the pass), one read per segment and weight row.
// After a (row block, pass): its h tiles (c_17, row-major; raw: its g and u tiles of c_16, in subblock order) to out's
// pages, row tile R, column tile oc0 + p x PW + j (raw: g there, u at + NBT); tiles past Mt or the valid width dropped.
// The sender issues the next (row block, pass)'s first weight block before these writes, so its reads are in flight
// while they go out.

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
    constexpr uint32_t MODE = get_compile_time_arg_val(8);  // 0 exact, 1 fp32, 2 raw
    constexpr bool SHARDED = get_compile_time_arg_val(9) != 0;
    constexpr uint32_t TBW = get_compile_time_arg_val(10);  // a weight tile's bytes
    constexpr uint32_t SEGMAX = get_compile_time_arg_val(11);
    constexpr uint32_t SH = get_compile_time_arg_val(12);
    constexpr uint32_t SW = get_compile_time_arg_val(13);
    constexpr uint32_t NWT = get_compile_time_arg_val(14);   // the weight's tile columns (interleaved pitch)
    constexpr uint32_t NOUTT = get_compile_time_arg_val(15);  // out's tile columns
    constexpr uint32_t SWT = get_compile_time_arg_val(16);   // a shard's tile columns (sharded pitch)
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
    const uint32_t seg0 = i;  // per pass: the segment count, then SEGMAX x (bank, column, tiles, first)

    const auto g_acc = TensorAccessor(g_args, g_addr, TBW);
    const auto u_acc = TensorAccessor(u_args, u_addr, TBW);
    const auto o_acc = TensorAccessor(o_args, o_addr, 2048);
    const uint32_t sem_s = get_semaphore(2), sem_r = get_semaphore(3);
    volatile tt_l1_ptr uint32_t* sender_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_s);
    volatile tt_l1_ptr uint32_t* recv_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_r);
    if (sender) {
        *recv_sem = FLAG_VALID;
    }

    // the sender's reads of pass p's K block kb into the next free block of c_1 (reserved here)
    auto issue = [&](uint32_t p, uint32_t kb) {
        const uint32_t sp = seg0 + p * (1 + 4 * SEGMAX);
        const uint32_t nseg = get_arg_val<uint32_t>(sp);
        cb_reserve_back(cb_w, BLK);
        const uint32_t dst = get_write_ptr(cb_w);
        for (uint32_t k = 0; k < IBW; ++k) {
            const uint32_t row = kb * IBW + k;
            for (uint32_t s = 0; s < nseg; ++s) {
                const uint32_t b = get_arg_val<uint32_t>(sp + 1 + 4 * s);
                const uint32_t c = get_arg_val<uint32_t>(sp + 2 + 4 * s);
                const uint32_t n = get_arg_val<uint32_t>(sp + 3 + 4 * s);
                const uint32_t j = get_arg_val<uint32_t>(sp + 4 + 4 * s);
                const uint32_t gd = dst + (k * W2 + j) * TBW, ud = dst + (k * W2 + PW + j) * TBW;
                if constexpr (SHARDED) {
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
    };
    bool issued = false;  // the sender: the next block's reads are already in flight (issued before the writes)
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
            // the sender issues the next (row block, pass)'s first block before this one's writes
            if (sender && (p + 1 < NP || rb + 1 < NRB)) {
                issue(p + 1 < NP ? p + 1 : 0, 0);
                issued = true;
            }

            // the (row block, pass)'s output tiles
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
