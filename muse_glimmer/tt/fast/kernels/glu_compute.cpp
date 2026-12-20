// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// Modified for Muse-Glimmer-1.5-30B Blackhole p150a v9: adds MODE 3 ("bf16"):
//   fp32_dest_acc_en=False, BF16 cb_part (2048 B/tile), SH*SW <= 8 (2x FPU subblock area,
//   half L1 cb_part, zero reload pass, 4-pair batched SFPU SiLU*mul epilogue).
// SPDX-License-Identifier: Apache-2.0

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

template <uint32_t ACT, bool FP>
inline void glu_pair(uint32_t dg = 0, uint32_t du = 1) {
    if constexpr (ACT == 0) {
        silu_tile_init();
        silu_tile<FP>(dg);
    } else if constexpr (ACT == 1) {
        gelu_tile_init<false, FP>();
        gelu_tile<false, FP>(dg);
    } else {
        gelu_tanh_tile_init<false>();
        gelu_tanh_tile<FP, false>(dg);
    }
    mul_binary_tile_init();
    mul_binary_tile<FP>(dg, du, dg);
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
    constexpr uint32_t MODE = get_compile_time_arg_val(8);  // 0 exact, 1 fp32, 2 raw, 3 bf16
    constexpr uint32_t ACT = get_compile_time_arg_val(9);   // 0 silu, 1 gelu, 2 gelu_tanh
    constexpr bool FP32 = MODE == 1;
    constexpr bool BF16 = MODE == 3;
    constexpr bool DIRECT_PART = FP32 || BF16;
    static_assert(MODE <= 3 && ACT <= 2 && (BF16 ? (SH * SW <= 8) : (SH * SW <= 4)), "glu: mode, act, subblock");
    constexpr uint32_t W2 = 2 * PW;
    constexpr uint32_t IN0_NSB = OBH / SH, IN1_NSB = W2 / SW;
    constexpr uint32_t SBT = SH * SW, BLKT = OBH * W2;
    constexpr uint32_t IN0_BLK = OBH * IBW, IN1_BLK = IBW * W2;
    constexpr bool L1ACC = DIRECT_PART || NB > 1;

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
                        if (last && !DIRECT_PART) {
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
                if constexpr (DIRECT_PART) {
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
                        reload = true;
                    }
                }
                cb_pop_front(cb_x, IN0_BLK);
                cb_pop_front(cb_w, IN1_BLK);
            }

            if constexpr (MODE != 2) {
                constexpr uint32_t src = DIRECT_PART ? cb_part : cb_gu;
                cb_wait_front(src, BLKT);
                if constexpr (DIRECT_PART) {
                    pack_reconfig_l1_acc(0);
                }
                pack_reconfig_data_format(cb_h);
                reconfig_data_format_srca(cb_w, src);
                if constexpr (BF16) {
                    // 8 BF16 DST regs -> stream 4 (gate, up) pairs at a time into 8-tile cb_h
                    copy_init(src);
                    const uint32_t total_pairs = OBH * PW;
                    for (uint32_t idx = 0; idx < total_pairs; idx += 4) {
                        const uint32_t batch = (total_pairs - idx >= 4) ? 4 : (total_pairs - idx);
                        tile_regs_acquire();
                        for (uint32_t q = 0; q < batch; ++q) {
                            const uint32_t cur = idx + q;
                            const uint32_t m = cur / PW;
                            const uint32_t j = cur % PW;
                            const uint32_t sbr = m / SH, rm = m % SH;
                            const uint32_t ig = (sbr * IN1_NSB + j / SW) * SBT + rm * SW + j % SW;
                            const uint32_t iu = (sbr * IN1_NSB + (PW + j) / SW) * SBT + rm * SW + (PW + j) % SW;
                            copy_tile(src, ig, q);
                            copy_tile(src, iu, batch + q);
                        }
                        if constexpr (ACT == 0) {
                            silu_tile_init();
                            for (uint32_t q = 0; q < batch; ++q) {
                                silu_tile<false>(q);
                            }
                        } else if constexpr (ACT == 1) {
                            gelu_tile_init<false, false>();
                            for (uint32_t q = 0; q < batch; ++q) {
                                gelu_tile<false, false>(q);
                            }
                        } else {
                            gelu_tanh_tile_init<false>();
                            for (uint32_t q = 0; q < batch; ++q) {
                                gelu_tanh_tile<false, false>(q);
                            }
                        }
                        mul_binary_tile_init();
                        for (uint32_t q = 0; q < batch; ++q) {
                            mul_binary_tile<false>(q, batch + q, q);
                        }
                        tile_regs_commit();
                        cb_reserve_back(cb_h, 4);
                        tile_regs_wait();
                        for (uint32_t q = 0; q < 4; ++q) {
                            pack_tile(q < batch ? q : 0, cb_h);
                        }
                        tile_regs_release();
                        cb_push_back(cb_h, 4);
                    }
                } else {
                    cb_reserve_back(cb_h, OBH * PW);
                    for (uint32_t m = 0; m < OBH; ++m) {
                        for (uint32_t j = 0; j < PW; ++j) {
                            const uint32_t sbr = m / SH, rm = m % SH;
                            const uint32_t ig = (sbr * IN1_NSB + j / SW) * SBT + rm * SW + j % SW;
                            const uint32_t iu = (sbr * IN1_NSB + (PW + j) / SW) * SBT + rm * SW + (PW + j) % SW;
                            tile_regs_acquire();
                            copy_init(src);
                            copy_tile(src, ig, 0);
                            copy_tile(src, iu, 1);
                            glu_pair<ACT, FP32>(0, 1);
                            tile_regs_commit();
                            tile_regs_wait();
                            pack_tile(0, cb_h);
                            tile_regs_release();
                        }
                    }
                    cb_push_back(cb_h, OBH * PW);
                }
                cb_pop_front(src, BLKT);
                reconfig_data_format_srca(src, cb_w);
                matmul_block_init(cb_x, cb_w, 0, SW, SH, IBW);
            }
        }
    }
}
