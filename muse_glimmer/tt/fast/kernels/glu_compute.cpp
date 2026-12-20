// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// Modified by Xylolabs, 2026: the blocked matmul's K loop over a pass's gate and up columns side by side, followed
// by the GLU epilogue of each mode. Adapted from tenstorrent/tt-metal v0.81.1,
// ttnn/cpp/ttnn/operations/matmul/device/kernels/compute/bmm_large_block_zm_fused_bias_activation.cpp.
// SPDX-License-Identifier: Apache-2.0
//
// Compute of glu_matmul (glu_matmul.py). For each (row block, pass): the K loop of the stock blocked matmul on the
// OBH x 2 PW block (the gate's PW columns, then the up's) in subblocks of SH x SW, in subblock order, under float32
// dest: each K block's subblock accumulated in dest over IBW K tiles; with more than one K block the partials packed
// to c_24 (float32) with the packer's L1 accumulation (block 0 without, the later ones with), and the last block
// reloading them into dest (UnpackToDestFp32 on c_24) before its own K tiles, as the stock factory configures it.
// - MODE 0 (exact) and 2 (raw): the last block packs g and u to bf16 (c_16) as the stock matmul packs its output.
//   Exact then copies each (g, u) tile pair back into dest and computes h with the SFPU functions the stock ops run on
//   bf16 tensors, at their 16-bit-dest parameters (each step rounds to bf16 where the stock op rounds): silu then the
//   binary multiply (ttnn.mul with a SILU pre-activation), gelu (accurate) then the multiply, or the tanh gelu then
//   the multiply; h into c_17. Raw leaves g and u to the writer.
// - MODE 1 (fp32): no reload; every K block's partials accumulate in c_24, the sums are unpacked to dest in float32,
//   act and the multiply run at float32, and h is rounded to bf16 once, at the pack into c_17.

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/gelu.h"

constexpr uint32_t cb_x = 0, cb_w = 1, cb_gu = 16, cb_h = 17, cb_part = 24;

// h = act(dest 0) * dest 1 into dest 0, with the 16-bit-dest (FP false) or float32 (FP true) forms
template <uint32_t ACT, bool FP>
inline void glu_pair() {
    if constexpr (ACT == 0) {
        silu_tile_init();
        silu_tile<FP>(0);
    } else if constexpr (ACT == 1) {
        gelu_tile_init<false, FP>();
        gelu_tile<false, FP>(0);
    } else {
        gelu_tanh_tile_init<false>();
        gelu_tanh_tile<FP, false>(0);
    }
    mul_binary_tile_init();
    mul_binary_tile<FP>(0, 1, 0);
}

void kernel_main() {
    constexpr uint32_t IBW = get_compile_time_arg_val(0);
    constexpr uint32_t SH = get_compile_time_arg_val(1);
    constexpr uint32_t SW = get_compile_time_arg_val(2);
    constexpr uint32_t OBH = get_compile_time_arg_val(3);
    constexpr uint32_t PW = get_compile_time_arg_val(4);
    constexpr uint32_t NB = get_compile_time_arg_val(5);
    constexpr uint32_t NRB = get_compile_time_arg_val(6);
    constexpr uint32_t NP = get_compile_time_arg_val(7);
    constexpr uint32_t MODE = get_compile_time_arg_val(8);  // 0 exact, 1 fp32, 2 raw
    constexpr uint32_t ACT = get_compile_time_arg_val(9);   // 0 silu, 1 gelu, 2 gelu_tanh
    static_assert(MODE <= 2 && ACT <= 2 && SH * SW <= 4, "glu: mode, act, subblock");
    constexpr uint32_t W2 = 2 * PW;
    constexpr uint32_t IN0_NSB = OBH / SH, IN1_NSB = W2 / SW;
    constexpr uint32_t SBT = SH * SW, BLKT = OBH * W2;
    constexpr uint32_t IN0_BLK = OBH * IBW, IN1_BLK = IBW * W2;
    constexpr bool FP32 = MODE == 1;
    // the packer's L1 accumulation: with more than one K block (the stock factory's condition), and always in fp32 mode
    constexpr bool L1ACC = FP32 || NB > 1;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_w, cb_part);
    matmul_block_init(cb_x, cb_w, 0, SW, SH, IBW);
    for (uint32_t rb = 0; rb < NRB; ++rb) {
        for (uint32_t p = 0; p < NP; ++p) {
            bool reload = false;
            pack_reconfig_data_format(cb_part);
            for (uint32_t b = 0; b < NB; ++b) {
                const bool last = b == NB - 1;
                cb_wait_front(cb_x, IN0_BLK);
                cb_wait_front(cb_w, IN1_BLK);
                uint32_t in0_off = 0;
                for (uint32_t s0 = 0; s0 < IN0_NSB; ++s0) {
                    uint32_t in1_off = 0;
                    for (uint32_t s1 = 0; s1 < IN1_NSB; ++s1) {
                        tile_regs_acquire();
                        if (reload) {
                            reconfig_data_format_srca(cb_w, cb_part);
                            copy_init(cb_part);
                            cb_wait_front(cb_part, SBT);
                            copy_block(cb_part, 0, 0, SBT);
                            cb_pop_front(cb_part, SBT);
                            reconfig_data_format_srca(cb_part, cb_w);
                            matmul_block_init(cb_x, cb_w, 0, SW, SH, IBW);
                        }
                        uint32_t in0_i = in0_off, in1_i = in1_off;
                        for (uint32_t k = 0; k < IBW; ++k) {
                            matmul_block(cb_x, cb_w, in0_i, in1_i, 0, false, SW, SH, IBW);
                            ++in0_i;
                            in1_i += W2;
                        }
                        if (last && !FP32) {
                            tile_regs_commit();
                            cb_reserve_back(cb_gu, SBT);
                            tile_regs_wait();
                            pack_reconfig_data_format(cb_gu);
                            if constexpr (L1ACC) {
                                pack_reconfig_l1_acc(0);
                            }
                            pack_block(0, cb_gu, SBT);
                            tile_regs_release();
                            cb_push_back(cb_gu, SBT);
                        } else {
                            tile_regs_commit();
                            cb_reserve_back(cb_part, SBT);
                            tile_regs_wait();
                            if constexpr (L1ACC) {
                                if (b == 0) {
                                    pack_reconfig_l1_acc(0);
                                } else if (b == 1) {
                                    pack_reconfig_l1_acc(1);
                                }
                            }
                            pack_block(0, cb_part, SBT);
                            tile_regs_release();
                            cb_push_back(cb_part, SBT);
                        }
                        in1_off += SW;
                    }
                    in0_off += SH * IBW;
                }
                if constexpr (FP32) {
                    // every block but the last: the partials go back to the start of c_24 for the next one to add to
                    if (!last) {
                        for (uint32_t s = 0; s < BLKT; s += SBT) {
                            cb_wait_front(cb_part, SBT);
                            cb_pop_front(cb_part, SBT);
                        }
                    }
                } else if constexpr (L1ACC) {
                    if (b + 2 < NB) {
                        for (uint32_t s = 0; s < BLKT; s += SBT) {
                            cb_wait_front(cb_part, SBT);
                            cb_pop_front(cb_part, SBT);
                        }
                    }
                    if (b + 2 == NB) {
                        reload = true;  // the last block reloads the partials
                    }
                }
                cb_pop_front(cb_x, IN0_BLK);
                cb_pop_front(cb_w, IN1_BLK);
            }

            if constexpr (MODE != 2) {
                // the epilogue: h tile (m, j) from g tile (m, j) and u tile (m, PW + j) of the block, subblock order
                constexpr uint32_t src = FP32 ? cb_part : cb_gu;
                cb_wait_front(src, BLKT);
                cb_reserve_back(cb_h, OBH * PW);
                if constexpr (FP32) {
                    pack_reconfig_l1_acc(0);
                }
                pack_reconfig_data_format(cb_h);
                reconfig_data_format_srca(cb_w, src);
                for (uint32_t m = 0; m < OBH; ++m) {
                    for (uint32_t j = 0; j < PW; ++j) {
                        const uint32_t sbr = m / SH, rm = m % SH;
                        const uint32_t ig = (sbr * IN1_NSB + j / SW) * SBT + rm * SW + j % SW;
                        const uint32_t iu = (sbr * IN1_NSB + (PW + j) / SW) * SBT + rm * SW + (PW + j) % SW;
                        tile_regs_acquire();
                        copy_init(src);
                        copy_tile(src, ig, 0);
                        copy_tile(src, iu, 1);
                        glu_pair<ACT, FP32>();
                        tile_regs_commit();
                        tile_regs_wait();
                        pack_tile(0, cb_h);
                        tile_regs_release();
                    }
                }
                cb_push_back(cb_h, OBH * PW);
                cb_pop_front(src, BLKT);
                reconfig_data_format_srca(src, cb_w);
                matmul_block_init(cb_x, cb_w, 0, SW, SH, IBW);
            }
        }
    }
}
