// SPDX-FileCopyrightText: © 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Lottolabs/Inkling-2-Mini-TT-Mixed-BFP4-BFP8-P150-tt-model
// for single-device Blackhole p150a decode streaming kernels.

#pragma once

#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "api/dataflow/dataflow_api.h"

FORCE_INLINE void ink_write_read_vc(uint32_t vc) {
    for (uint32_t noc = 0; noc < NUM_NOCS; ++noc) {
        while (!noc_cmd_buf_ready(noc, read_cmd_buf)) {
        }
        NOC_CMD_BUF_WRITE_REG(noc, read_cmd_buf, NOC_CTRL,
                              NOC_CMD_CPY | NOC_CMD_RD | NOC_CMD_RESP_MARKED | NOC_CMD_VC_STATIC | NOC_CMD_STATIC_VC(vc));
    }
}

FORCE_INLINE void ink_set_read_vc() { ink_write_read_vc(get_absolute_logical_y() & 3); }
#else
inline void ink_set_read_vc() {}
#endif
