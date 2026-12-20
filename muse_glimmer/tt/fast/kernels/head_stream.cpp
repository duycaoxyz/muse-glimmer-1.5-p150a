// SPDX-FileCopyrightText: © 2026 Lottolabs
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Fused DRAM-streaming decode LM head for Muse-Glimmer-1.5-30B on Blackhole p150a (v9):
//   logits = cap * tanh((x @ W) * (output_multiplier / cap))
// Supports:
//   - argmax=1, write_logits=0: target verify fast path (skips 13 MB logit DRAM write, writes uint32 ids)
//   - topk=16, write_logits=0, out_bf16=1: DFlash2 drafter fast path (in-kernel BF16 SWAR top-16,
//     skips 13 MB logit DRAM write AND 1.1 ms device_chunked_topk, writes [rows*16] BF16 vals + uint32 ids)
//   - write_logits=1, out_bf16=1: BF16 softcapped logits (CPU rescore / eager parity)
//   - write_logits=1, out_bf16=0: FP32 logits + optional argmax (parity reference)

#include <cstdint>
#include "read_vc.hpp"
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "api/dataflow/dataflow_api.h"
#else
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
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
constexpr uint32_t cb_in0 = 0;
constexpr uint32_t cb_in1 = 1;
constexpr uint32_t cb_xdone = 3;
constexpr uint32_t cb_slots = 4;  // argmax / topk gather slots on worker 0
constexpr uint32_t cb_mine = 5;   // this worker's per-row (key, col)
constexpr uint32_t cb_out = 16;
constexpr uint32_t blk_tiles = kb * wmax;
static_assert(kt % kb == 0 && rows >= 1 && rows <= 32 && (th == 16 || th == 32) && th >= rows);

#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
constexpr uint32_t x_tile_bytes = th * 32 * 2;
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

FORCE_INLINE void x_gather_dram(uint32_t xaddr, uint32_t in0, uint32_t rot, uint32_t start, uint32_t step) {
    for (uint32_t i = start; i < kt; i += step) {
        const uint32_t t = (i + rot) % kt;
        const uint64_t src = get_noc_addr_from_bank_id<true>(t % 8, xaddr + (t / 8) * 2048);
        read_x_tile(src, in0 + t * x_tile_bytes);
    }
}

FORCE_INLINE uint16_t bf16_to_key(uint16_t v) {
    const uint16_t u = (v == 0x8000u) ? 0u : v;
    return static_cast<uint16_t>(u ^ (static_cast<uint16_t>(static_cast<int16_t>(u) >> 15) | 0x8000u));
}

FORCE_INLINE uint16_t key_to_bf16(uint16_t k) {
    return static_cast<uint16_t>(k ^ ((k & 0x8000u) ? 0x8000u : 0xFFFFu));
}
#endif
}  // namespace

void kernel_main() {
    ink_set_read_vc();
    // Per-core runtime args: [bank, run_bytes, ncols, first_col, worker_idx]
    const uint32_t bank = get_arg_val<uint32_t>(0);
    const uint32_t ncols = get_arg_val<uint32_t>(2);
    const uint32_t nsub = (ncols + wmax - 1) / wmax;
    const uint32_t rem = ncols - (nsub - 1) * wmax;

#if defined(COMPILE_FOR_NCRISC)
    constexpr uint32_t tile_bytes = get_named_compile_time_arg_val("in1_tile_bytes");
    constexpr uint32_t slots = get_named_compile_time_arg_val("slots");
    constexpr uint32_t outstanding = get_named_compile_time_arg_val("outstanding");
    constexpr bool x_is_dram = get_named_compile_time_arg_val("x_is_dram") == 1;
    static_assert(outstanding >= 1 && outstanding < slots && outstanding <= 8);
    constexpr uint32_t slot_bytes = blk_tiles * tile_bytes;

    if constexpr (x_is_dram) {
        cb_reserve_back(cb_xdone, 1);
        x_gather_dram(get_common_arg_val<uint32_t>(2), get_write_ptr(cb_in0), bank, 1, 2);
        noc_async_read_barrier();
        cb_push_back(cb_xdone, 1);
        cb_wait_front(cb_in0, kt);
    }

    const uint64_t src_base =
        get_noc_addr_from_bank_id<true>(bank, get_common_arg_val<uint32_t>(0) + get_arg_val<uint32_t>(1));
    const uint32_t ring_base = get_write_ptr(cb_in1);
    const uint32_t ring_end = ring_base + slots * slot_bytes;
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
    constexpr uint32_t valid = get_named_compile_time_arg_val("valid");
    constexpr bool argmax = get_named_compile_time_arg_val("argmax") == 1;
    constexpr uint32_t topk = get_named_compile_time_arg_val("topk");  // 0 or 16
    constexpr bool write_logits = get_named_compile_time_arg_val("write_logits") == 1;
    constexpr bool out_bf16 = get_named_compile_time_arg_val("out_bf16") == 1;
    constexpr bool pad_zero = get_named_compile_time_arg_val("pad_zero") == 1;
    constexpr bool x_is_dram = get_named_compile_time_arg_val("x_is_dram") == 1;
    constexpr uint32_t neg_cap_bits = get_named_compile_time_arg_val("neg_cap_bits");
    constexpr uint32_t workers = get_named_compile_time_arg_val("workers");
    constexpr uint32_t gather_x = get_named_compile_time_arg_val("gather_x");
    constexpr uint32_t gather_y = get_named_compile_time_arg_val("gather_y");
    constexpr uint32_t ids_page = get_named_compile_time_arg_val("ids_page");
    constexpr uint32_t vals_page = get_named_compile_time_arg_val("vals_page");
    static_assert(!argmax || (rows <= 32 && !out_bf16 && topk == 0));
    static_assert(topk == 0 || (topk == 16 && out_bf16 && !argmax && !write_logits && rows <= 32));

    constexpr uint32_t out_elem_bytes = out_bf16 ? 2 : 4;
    constexpr uint32_t out_row_bytes = 16 * out_elem_bytes;
    constexpr uint32_t out_face_bytes = 16 * out_row_bytes;       // 512 (BF16) or 1024 (FP32)
    constexpr uint32_t out_tile_bytes = th * 32 * out_elem_bytes; // 1024/2048 (BF16) or 2048/4096 (FP32)
    constexpr uint32_t dram_out_tile_bytes = 1024 * out_elem_bytes;

    constexpr uint32_t top = rows < 16 ? rows : 16;
    constexpr uint32_t bottom = rows > 16 ? rows - 16 : 0;
    constexpr uint32_t o_top = (top * out_row_bytes + 63) / 64 * 64;
    constexpr uint32_t o_bottom = (bottom * out_row_bytes + 63) / 64 * 64;
    constexpr uint32_t slot_bytes =
        (topk > 0) ? (((rows * topk * 8 + 15) / 16) * 16) : (((rows * 8 + 15) / 16) * 16);
    constexpr uint32_t slot_words = slot_bytes / 4;

    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto out_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto ids_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr auto vals_args = TensorAccessorArgs<ids_args.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(x_args, get_common_arg_val<uint32_t>(2), 2048);
    const auto out = TensorAccessor(out_args, get_common_arg_val<uint32_t>(1), dram_out_tile_bytes);
    const uint32_t first_col = get_arg_val<uint32_t>(3);
    const uint32_t widx = get_arg_val<uint32_t>(4);

    // Gather input rows 0..rows-1 into cb_in0 (dual-RISC full-tile reads for DRAM x)
    cb_reserve_back(cb_in0, kt);
    const uint32_t in0 = get_write_ptr(cb_in0);
    if constexpr (x_is_dram) {
        x_gather_dram(get_common_arg_val<uint32_t>(2), in0, bank, 0, 2);
    } else {
        for (uint32_t t = 0; t < kt; ++t) {
            read_x_tile(x.get_noc_addr(t), in0 + t * x_tile_bytes);
        }
    }
    noc_async_read_barrier();
    if constexpr (x_is_dram) {
        cb_wait_front(cb_xdone, 1);
        cb_pop_front(cb_xdone, 1);
    }
    cb_push_back(cb_in0, kt);

    uint32_t best_key[argmax ? rows : 1];
    uint32_t best_idx[argmax ? rows : 1];
    if constexpr (argmax) {
        for (uint32_t r = 0; r < rows; ++r) {
            best_key[r] = 0;
            best_idx[r] = first_col * 32;
        }
    }

    constexpr uint32_t TK_R = (topk > 0) ? rows : 1;
    constexpr uint32_t TK_K = (topk > 0) ? topk : 1;
    uint16_t tk_key[TK_R][TK_K];
    uint32_t tk_idx[TK_R][TK_K];
    uint16_t tk_min[TK_R];
    uint8_t tk_mpos[TK_R];
    if constexpr (topk > 0) {
        for (uint32_t r = 0; r < rows; ++r) {
            tk_min[r] = 0;
            tk_mpos[r] = 0;
            for (uint32_t i = 0; i < topk; ++i) {
                tk_key[r][i] = 0;
                tk_idx[r][i] = 0;
            }
        }
    }

    uint32_t col = first_col;
    for (uint32_t s = 0; s < nsub; ++s) {
        const uint32_t wid = s == nsub - 1 ? rem : wmax;
        cb_wait_front(cb_out, wmax);
        const uint32_t src = get_read_ptr(cb_out);
        for (uint32_t j = 0; j < wid; ++j) {
            const uint32_t t = src + j * out_tile_bytes;
            const uint32_t c0 = (col + j) * 32;
            if constexpr (write_logits) {
                if (c0 + 32 > valid) {
                    const uint32_t c_start = valid > c0 ? valid - c0 : 0;
                    for (uint32_t r = 0; r < rows; ++r) {
                        const uint32_t rb =
                            t + (r >= 16 ? 2 * out_face_bytes + (r - 16) * out_row_bytes : r * out_row_bytes);
                        for (uint32_t c = c_start; c < 32; ++c) {
                            const uint32_t off = (c >= 16 ? out_face_bytes : 0) + (c & 15) * out_elem_bytes;
                            if constexpr (out_bf16) {
                                *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(rb + off) =
                                    static_cast<uint16_t>(neg_cap_bits);
                            } else {
                                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rb + off) = neg_cap_bits;
                            }
                        }
                    }
                }
            }
            if constexpr (argmax) {
                const uint32_t n = c0 + 32 > valid ? (valid > c0 ? valid - c0 : 0) : 32;
                for (uint32_t r = 0; r < rows; ++r) {
                    const uint32_t rb =
                        t + (r >= 16 ? 2 * out_face_bytes + (r - 16) * out_row_bytes : r * out_row_bytes);
                    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rb);
                    uint32_t bk = best_key[r], bi = best_idx[r];
                    for (uint32_t c = 0; c < n; ++c) {
                        const uint32_t v = p[(c >> 4) * (out_face_bytes / 4) + (c & 15)];
                        const uint32_t u = v == 0x80000000u ? 0u : v;
                        const uint32_t key = u ^ ((uint32_t)((int32_t)u >> 31) | 0x80000000u);
                        if (key > bk) {
                            bk = key;
                            bi = c0 + c;
                        }
                    }
                    best_key[r] = bk;
                    best_idx[r] = bi;
                }
            }
            if constexpr (topk > 0) {
                const uint32_t n = c0 + 32 > valid ? (valid > c0 ? valid - c0 : 0) : 32;
                if (n > 0) {
                    const uint32_t n0 = (n < 16) ? n : 16;
                    const uint32_t n1 = (n > 16) ? (n - 16) : 0;
                    for (uint32_t r = 0; r < rows; ++r) {
                        uint16_t mk = tk_min[r];
                        uint8_t mp = tk_mpos[r];
                        auto consider = [&](uint16_t raw_v, uint32_t idx_v) __attribute__((always_inline)) {
                            const uint16_t k = bf16_to_key(raw_v);
                            if (__builtin_expect(k > mk, 0)) {
                                tk_key[r][mp] = k;
                                tk_idx[r][mp] = idx_v;
                                uint16_t nm = tk_key[r][0];
                                uint8_t np = 0;
                                for (uint32_t i = 1; i < topk; ++i) {
                                    if (tk_key[r][i] < nm) {
                                        nm = tk_key[r][i];
                                        np = static_cast<uint8_t>(i);
                                    }
                                }
                                mk = nm;
                                mp = np;
                            }
                        };
                        // Face 0 (cols 0..15) or Face 2 (r >= 16): 8 x 32-bit SWAR loads
                        const uint32_t f_row_base = (r >= 16) ? (1024 + (r - 16) * 32) : (r * 32);
                        const uint32_t f0_addr = t + f_row_base;
                        volatile tt_l1_ptr uint32_t* p0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(f0_addr);
                        const uint32_t pairs0 = n0 >> 1;
                        for (uint32_t w = 0; w < pairs0; ++w) {
                            const uint32_t word = p0[w];
                            consider(static_cast<uint16_t>(word & 0xFFFFu), c0 + (w << 1));
                            consider(static_cast<uint16_t>(word >> 16), c0 + (w << 1) + 1);
                        }
                        if (n0 & 1) {
                            const uint32_t word = p0[pairs0];
                            consider(static_cast<uint16_t>(word & 0xFFFFu), c0 + n0 - 1);
                        }
                        // Face 1 (cols 16..31) or Face 3 (r >= 16)
                        if (n1 > 0) {
                            const uint32_t f1_addr = t + 512 + f_row_base;
                            volatile tt_l1_ptr uint32_t* p1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(f1_addr);
                            const uint32_t pairs1 = n1 >> 1;
                            for (uint32_t w = 0; w < pairs1; ++w) {
                                const uint32_t word = p1[w];
                                consider(static_cast<uint16_t>(word & 0xFFFFu), c0 + 16 + (w << 1));
                                consider(static_cast<uint16_t>(word >> 16), c0 + 16 + (w << 1) + 1);
                            }
                            if (n1 & 1) {
                                const uint32_t word = p1[pairs1];
                                consider(static_cast<uint16_t>(word & 0xFFFFu), c0 + 16 + n1 - 1);
                            }
                        }
                        tk_min[r] = mk;
                        tk_mpos[r] = mp;
                    }
                }
            }
            if constexpr (write_logits) {
                const uint64_t dst = out.get_noc_addr(col + j);
                if constexpr (pad_zero && out_bf16 && rows <= 16) {
                    if constexpr (rows < 16) {
                        volatile tt_l1_ptr uint32_t* f0 =
                            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(t + rows * 32);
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
        }
        if constexpr (write_logits) {
            noc_async_writes_flushed();
        }
        cb_pop_front(cb_out, wmax);
        col += wid;
    }
    if constexpr (write_logits) {
        noc_async_write_barrier();
    }
    if constexpr (argmax) {
        const uint32_t mine = get_write_ptr(cb_mine);
        volatile tt_l1_ptr uint32_t* m = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mine);
        for (uint32_t r = 0; r < rows; ++r) {
            m[2 * r] = best_key[r];
            m[2 * r + 1] = best_idx[r];
        }
        const uint32_t slots_base = get_write_ptr(cb_slots);
        const uint32_t sem = get_semaphore(0);
        noc_async_write(mine, get_noc_addr(gather_x, gather_y, slots_base + widx * slot_bytes), slot_bytes);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(gather_x, gather_y, sem), 1);
        noc_async_atomic_barrier();
        if (widx == 0) {
            volatile tt_l1_ptr uint32_t* count = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem);
            noc_semaphore_wait(count, workers);
            noc_semaphore_set(count, 0);
            volatile tt_l1_ptr uint32_t* sl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slots_base);
            for (uint32_t r = 0; r < rows; ++r) {
                uint32_t key = 0, idx = 0;
                for (uint32_t w = 0; w < workers; ++w) {
                    const uint32_t k = sl[w * slot_words + 2 * r];
                    if (k > key) {
                        key = k;
                        idx = sl[w * slot_words + 2 * r + 1];
                    }
                }
                m[r] = idx;
            }
            const auto ids = TensorAccessor(ids_args, get_common_arg_val<uint32_t>(3), ids_page);
            noc_async_write(mine, ids.get_noc_addr(0), rows * 4);
            noc_async_write_barrier();
        }
    }
    if constexpr (topk > 0) {
        // Pack this worker's [rows, topk] (uint32 key, uint32 idx) into cb_mine and send to worker 0
        const uint32_t mine = get_write_ptr(cb_mine);
        volatile tt_l1_ptr uint32_t* m = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mine);
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t i = 0; i < topk; ++i) {
                const uint32_t off = (r * topk + i) * 2;
                m[off] = static_cast<uint32_t>(tk_key[r][i]);
                m[off + 1] = tk_idx[r][i];
            }
        }
        const uint32_t slots_base = get_write_ptr(cb_slots);
        const uint32_t sem = get_semaphore(0);
        noc_async_write(mine, get_noc_addr(gather_x, gather_y, slots_base + widx * slot_bytes), slot_bytes);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(gather_x, gather_y, sem), 1);
        noc_async_atomic_barrier();
        if (widx == 0) {
            volatile tt_l1_ptr uint32_t* count = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem);
            noc_semaphore_wait(count, workers);
            noc_semaphore_set(count, 0);
            volatile tt_l1_ptr uint32_t* sl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slots_base);
            // Output buffers carved inside cb_mine (slot_bytes >= rows*topk*8 >= rows*topk*6):
            // [0 .. rows*topk*2): BF16 vals, [rows*topk*2 .. +rows*topk*4): uint32 ids (64B-aligned offset)
            const uint32_t vals_l1 = mine;
            const uint32_t ids_l1 = mine + ((rows * topk * 2 + 63) / 64) * 64;
            volatile tt_l1_ptr uint16_t* v_out = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(vals_l1);
            volatile tt_l1_ptr uint32_t* i_out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ids_l1);
            for (uint32_t r = 0; r < rows; ++r) {
                uint16_t g_key[topk];
                uint32_t g_idx[topk];
                for (uint32_t i = 0; i < topk; ++i) {
                    g_key[i] = 0;
                    g_idx[i] = 0;
                }
                uint16_t mk = 0;
                uint8_t mp = 0;
                for (uint32_t w = 0; w < workers; ++w) {
                    const uint32_t base = w * slot_words + r * topk * 2;
                    for (uint32_t i = 0; i < topk; ++i) {
                        const uint16_t k = static_cast<uint16_t>(sl[base + 2 * i]);
                        if (k > mk) {
                            g_key[mp] = k;
                            g_idx[mp] = sl[base + 2 * i + 1];
                            uint16_t nm = g_key[0];
                            uint8_t np = 0;
                            for (uint32_t q = 1; q < topk; ++q) {
                                if (g_key[q] < nm) {
                                    nm = g_key[q];
                                    np = static_cast<uint8_t>(q);
                                }
                            }
                            mk = nm;
                            mp = np;
                        }
                    }
                }
                // Insertion sort descending (16 elements, tie-break by smaller vocab index)
                for (uint32_t i = 1; i < topk; ++i) {
                    const uint16_t kk = g_key[i];
                    const uint32_t ii = g_idx[i];
                    uint32_t j = i;
                    while (j > 0 && (g_key[j - 1] < kk || (g_key[j - 1] == kk && g_idx[j - 1] > ii))) {
                        g_key[j] = g_key[j - 1];
                        g_idx[j] = g_idx[j - 1];
                        --j;
                    }
                    g_key[j] = kk;
                    g_idx[j] = ii;
                }
                for (uint32_t i = 0; i < topk; ++i) {
                    v_out[r * topk + i] = key_to_bf16(g_key[i]);
                    i_out[r * topk + i] = g_idx[i];
                }
            }
            const auto ids = TensorAccessor(ids_args, get_common_arg_val<uint32_t>(3), ids_page);
            const auto vals = TensorAccessor(vals_args, get_common_arg_val<uint32_t>(4), vals_page);
            noc_async_write(vals_l1, vals.get_noc_addr(0), rows * topk * 2);
            noc_async_write(ids_l1, ids.get_noc_addr(0), rows * topk * 4);
            noc_async_write_barrier();
        }
    }

#else
    constexpr uint32_t inv_cap = get_named_compile_time_arg_val("inv_cap");  // FP32 bits of output_multiplier / cap
    constexpr uint32_t cap = get_named_compile_time_arg_val("cap");          // FP32 bits of cap
    constexpr bool has_softcap = get_named_compile_time_arg_val("has_softcap") == 1;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_in0, cb_in1, cb_out);
    cb_wait_front(cb_in0, kt);
    for (uint32_t s = 0; s < nsub; ++s) {
        const uint32_t wid = s == nsub - 1 ? rem : wmax;
        matmul_block_init(cb_in0, cb_in1, 0, wid, 1, kt);
        tile_regs_acquire();
        for (uint32_t b = 0; b < kt / kb; ++b) {
            cb_wait_front(cb_in1, blk_tiles);
            for (uint32_t i = 0; i < kb; ++i) {
                matmul_block(cb_in0, cb_in1, b * kb + i, i * wid, 0, 0, wid, 1, kt);
            }
            cb_pop_front(cb_in1, blk_tiles);
        }
        binop_with_scalar_tile_init();
        for (uint32_t j = 0; j < wid; ++j) {
            mul_unary_tile(j, inv_cap);
        }
        if constexpr (has_softcap) {
            tanh_tile_init();
            for (uint32_t j = 0; j < wid; ++j) {
                tanh_tile(j);
            }
            binop_with_scalar_tile_init();
            for (uint32_t j = 0; j < wid; ++j) {
                mul_unary_tile(j, cap);
            }
        }
        tile_regs_commit();
        cb_reserve_back(cb_out, wmax);
        tile_regs_wait();
        for (uint32_t j = 0; j < wid; ++j) {
            pack_tile(j, cb_out, j);
        }
        tile_regs_release();
        cb_push_back(cb_out, wmax);
    }
    cb_pop_front(cb_in0, kt);
#endif
}
