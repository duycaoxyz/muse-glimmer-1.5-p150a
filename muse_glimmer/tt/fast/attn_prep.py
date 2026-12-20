# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Fused multi-core target decode Attention Prep (split QKV + QK RMSNorm + RoPE + permute Q)."""

from __future__ import annotations

import ttnn

from .common import (
    DRAM,
    KERNELS,
    TILE_BYTES,
    CachedProgram,
    build_stream_kernels,
    f32_bits,
)

_KERNEL = str(KERNELS / "attn_prep.cpp")
_TILE = ttnn.Tile((32, 32))


def _cb(buf_idx: int, dtype, ntiles: int, core_ranges: ttnn.CoreRangeSet) -> ttnn.CBDescriptor:
    tb = TILE_BYTES[dtype]
    return ttnn.CBDescriptor(
        total_size=max(1, int(ntiles)) * tb,
        core_ranges=core_ranges,
        format_descriptors=[
            ttnn.CBFormatDescriptor(
                buffer_index=buf_idx,
                data_format=dtype,
                page_size=tb,
                tile=ttnn.TileDescriptor(_TILE),
            )
        ],
    )


class FastAttnPrepOp:
    """Fused QKV split + unweighted Q/K RMSNorm + optional half-split RoPE + Q permute for SDPA decode."""

    def __init__(
        self,
        device,
        *,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        eps: float,
        has_rope: bool,
    ):
        if head_dim % 64 != 0 or num_q_heads > 32:
            raise ValueError(
                f"FastAttnPrepOp requires head_dim % 64 == 0 and num_q_heads <= 32, got {num_q_heads}x{head_dim}"
            )
        self.device = device
        self.num_q_heads = int(num_q_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.wt = self.head_dim // 32
        self.eps = float(eps)
        self.has_rope = bool(has_rope)

        total_heads = self.num_q_heads + 2 * self.num_kv_heads
        grid = device.compute_with_storage_grid_size()
        self.gx = min(int(grid.x), total_heads)
        self.gy = (total_heads + self.gx - 1) // self.gx
        if self.gy > int(grid.y):
            raise ValueError(f"FastAttnPrepOp needs {total_heads} cores, exceeds {self.gx}x{grid.y}")
        self.core_ranges = ttnn.CoreRangeSet(
            [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.gx - 1, self.gy - 1))]
        )
        self._caches: dict[int, CachedProgram] = {}

    def _build_program(self, qg, cos, sin, q_out, k_out, v_out, real_p: int):
        named_ct = [
            ("num_q_heads", self.num_q_heads),
            ("num_kv_heads", self.num_kv_heads),
            ("wt", self.wt),
            ("has_rope", int(self.has_rope)),
            ("grid_width", self.gx),
            ("inv_hd_bits", f32_bits(1.0 / float(self.head_dim))),
            ("eps_bits", f32_bits(self.eps)),
            ("real_p", int(real_p)),
        ]
        ncrisc_ct = (
            ttnn.TensorAccessorArgs(qg).get_compile_time_args()
            + ttnn.TensorAccessorArgs(cos).get_compile_time_args()
            + ttnn.TensorAccessorArgs(sin).get_compile_time_args()
        )
        brisc_ct = (
            ttnn.TensorAccessorArgs(q_out).get_compile_time_args()
            + ttnn.TensorAccessorArgs(k_out).get_compile_time_args()
            + ttnn.TensorAccessorArgs(v_out).get_compile_time_args()
        )
        common_rt = [
            int(qg.buffer_address()),
            int(cos.buffer_address()),
            int(sin.buffer_address()),
            int(q_out.buffer_address()),
            int(k_out.buffer_address()),
            int(v_out.buffer_address()),
        ]
        compute_cfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            fp32_dest_acc_en=True,
            dst_full_sync_en=False,
            math_approx_mode=False,
        )
        kernels = build_stream_kernels(
            _KERNEL,
            self.core_ranges,
            ncrisc_named_ct=named_ct,
            brisc_named_ct=named_ct,
            trisc_named_ct=named_ct,
            ncrisc_ct=ncrisc_ct,
            brisc_ct=brisc_ct,
            ncrisc_common_rt=common_rt,
            brisc_common_rt=common_rt,
            compute_config=compute_cfg,
        )
        wt = self.wt
        cbs = [
            _cb(0, ttnn.bfloat16, wt, self.core_ranges),
            _cb(1, ttnn.bfloat16, wt if self.has_rope else 1, self.core_ranges),
            _cb(2, ttnn.bfloat16, wt if self.has_rope else 1, self.core_ranges),
            _cb(3, ttnn.bfloat16, 1, self.core_ranges),
            _cb(4, ttnn.float32, 1, self.core_ranges),
            _cb(5, ttnn.bfloat16, 1, self.core_ranges),
            _cb(6, ttnn.bfloat16, wt if self.has_rope else 1, self.core_ranges),
            _cb(16, ttnn.bfloat16, wt, self.core_ranges),
        ]
        return ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[])

    def __call__(self, qg, cos=None, sin=None, *, real_p: int = 16):
        if int(qg.shape[2]) != 32:
            raise ValueError(f"FastAttnPrepOp expects 32-row qg tile, got {tuple(qg.shape)}")
        if self.has_rope and (cos is None or sin is None):
            raise ValueError("FastAttnPrepOp(has_rope=True) requires cos and sin")
        cos_t = cos if self.has_rope else qg
        sin_t = sin if self.has_rope else qg
        q_out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 32, self.num_q_heads, self.head_dim]),
            ttnn.bfloat16,
            ttnn.TILE_LAYOUT,
            self.device,
            DRAM,
        )
        k_out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, self.num_kv_heads, 32, self.head_dim]),
            ttnn.bfloat16,
            ttnn.TILE_LAYOUT,
            self.device,
            DRAM,
        )
        v_out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, self.num_kv_heads, 32, self.head_dim]),
            ttnn.bfloat16,
            ttnn.TILE_LAYOUT,
            self.device,
            DRAM,
        )
        rp = int(real_p)
        cache = self._caches.setdefault(rp, CachedProgram())
        tensors = [qg, cos_t, sin_t, q_out, k_out, v_out]
        cache.run(tensors, lambda: self._build_program(qg, cos_t, sin_t, q_out, k_out, v_out, rp))
        return q_out, k_out, v_out
