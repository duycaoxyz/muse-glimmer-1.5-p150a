// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// Modified by Xylolabs, 2026: the in0 sender and receiver of the 2-D multicast matmul in one kernel, for the GLU
// program's row blocks and passes. Adapted from tenstorrent/tt-metal v0.81.1,
// ttnn/cpp/ttnn/operations/matmul/device/kernels/dataflow/reader_bmm_tile_layout_in0_sender_padding.cpp and
// reader_bmm_tile_layout_in0_receiver.cpp.
// SPDX-License-Identifier: Apache-2.0
//
// The x path of glu_matmul (glu_matmul.py; glu_compute.cpp): for every (row block, pass) and K block, an
// OBH x IBW block of x tiles into c_0. The first core of a core row (SENDER) reads it from DRAM (row tiles past Mt are
// not read) and multicasts it along its row: each receiver reserves its buffer, marks its flag (semaphore 1) invalid
// and counts itself in at the sender (semaphore 0); the sender waits for every receiver, multicasts the tiles to the
// same address on all of them, then multicasts the valid flag.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t cb_x = 0;
constexpr uint32_t FLAG_INVALID = 0, FLAG_VALID = 1;

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t IBW = get_compile_time_arg_val(1);
    constexpr uint32_t OBH = get_compile_time_arg_val(2);
    constexpr uint32_t NRB = get_compile_time_arg_val(3);
    constexpr uint32_t NP = get_compile_time_arg_val(4);
    constexpr uint32_t NB = get_compile_time_arg_val(5);
    constexpr auto x_args = TensorAccessorArgs<6>();
    constexpr uint32_t BLK = OBH * IBW;

    uint32_t i = 0;
    const uint32_t x_addr = get_arg_val<uint32_t>(i++);
    const bool sender = get_arg_val<uint32_t>(i++) != 0;
    const uint32_t r0 = get_arg_val<uint32_t>(i++);  // the core row's first row tile
    const uint32_t mt = get_arg_val<uint32_t>(i++);
    const uint32_t ndest = get_arg_val<uint32_t>(i++);  // receivers in the row
    const uint32_t mx0 = get_arg_val<uint32_t>(i++);
    const uint32_t my0 = get_arg_val<uint32_t>(i++);
    const uint32_t mx1 = get_arg_val<uint32_t>(i++);
    const uint32_t my1 = get_arg_val<uint32_t>(i++);
    const uint32_t sx = get_arg_val<uint32_t>(i++);  // the sender's NoC coordinates
    const uint32_t sy = get_arg_val<uint32_t>(i++);

    const auto x_acc = TensorAccessor(x_args, x_addr, 2048);
    const uint32_t sem_s = get_semaphore(0), sem_r = get_semaphore(1);
    volatile tt_l1_ptr uint32_t* sender_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_s);
    volatile tt_l1_ptr uint32_t* recv_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_r);
    if (sender) {
        *recv_sem = FLAG_VALID;  // the value multicast to the receivers' flags
    }

    for (uint32_t rb = 0; rb < NRB; ++rb) {
        for (uint32_t p = 0; p < NP; ++p) {
            for (uint32_t kb = 0; kb < NB; ++kb) {
                cb_reserve_back(cb_x, BLK);
                const uint32_t dst = get_write_ptr(cb_x);
                if (sender) {
                    for (uint32_t m = 0; m < OBH; ++m) {
                        const uint32_t row = r0 + rb * OBH + m;
                        if (row >= mt) {
                            break;
                        }
                        for (uint32_t k = 0; k < IBW; ++k) {
                            noc_async_read_page(row * KT + kb * IBW + k, x_acc, dst + (m * IBW + k) * 2048);
                        }
                    }
                    noc_async_read_barrier();
                    if (ndest > 0) {
                        noc_semaphore_wait(sender_sem, ndest);
                        noc_semaphore_set(sender_sem, 0);
                        noc_async_write_multicast(
                            dst, get_noc_multicast_addr(mx0, my0, mx1, my1, dst), BLK * 2048, ndest, true);
#ifdef ARCH_BLACKHOLE
                        noc_async_writes_flushed();
#endif
                        noc_semaphore_set_multicast(sem_r, get_noc_multicast_addr(mx0, my0, mx1, my1, sem_r), ndest);
                    }
                } else {
                    noc_semaphore_set(recv_sem, FLAG_INVALID);
                    noc_semaphore_inc(get_noc_addr(sx, sy, sem_s), 1);
                    noc_semaphore_wait(recv_sem, FLAG_VALID);
                }
                cb_push_back(cb_x, BLK);
            }
        }
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
