# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Fused multi-core target decode ConcatHeads + SigmoidGate kernel."""

from __future__ import annotations

import ttnn

from .common import (
    DRAM,
    KERNELS,
    TILE_BYTES,
    CachedProgram,
    build_stream_kernels,
)

_KERNEL = str(KERNELS / "concat_gate.cpp")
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


class FastConcatGateOp:
    """Gather permuted SDPA decode output [1, 32, Hq, D] and apply sigmoid(gate) from fused qg."""

    def __init__(self, device, *, num_q_heads: int, head_dim: int, qkv_dim: int):
        if head_dim % 32 != 0 or qkv_dim % 32 != 0 or num_q_heads > 32:
            raise ValueError(f"FastConcatGateOp invalid geometry: {num_q_heads}x{head_dim}, qkv={qkv_dim}")
        self.device = device
        self.num_q_heads = int(num_q_heads)
        self.head_dim = int(head_dim)
        self.wt = self.head_dim // 32
        self.gate_tile_offset = int(qkv_dim) // 32

        grid = device.compute_with_storage_grid_size()
        max_cores = int(grid.x) * int(grid.y)
        splits = 2 if (self.wt % 2 == 0 and self.num_q_heads * 2 <= max_cores) else 1
        self.tiles_per_core = self.wt // splits
        total_cores = self.num_q_heads * splits
        self.gx = min(int(grid.x), total_cores)
        self.gy = (total_cores + self.gx - 1) // self.gx
        if self.gy > int(grid.y):
            raise ValueError(f"FastConcatGateOp needs {total_cores} cores, exceeds {self.gx}x{grid.y}")
        self.core_ranges = ttnn.CoreRangeSet(
            [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.gx - 1, self.gy - 1))]
        )
        self._caches: dict[int, CachedProgram] = {}

    def _build_program(self, sdpa_out, qg, gated_out, real_p: int):
        tpc = self.tiles_per_core
        scratch_tiles = max(2, (int(real_p) * tpc * 2 * 64 + 2047) // 2048)
        named_ct = [
            ("num_q_heads", self.num_q_heads),
            ("wt", self.wt),
            ("tiles_per_core", tpc),
            ("gate_tile_offset", self.gate_tile_offset),
            ("grid_width", self.gx),
            ("real_p", int(real_p)),
            ("scratch_tiles", scratch_tiles),
        ]
        ncrisc_ct = (
            ttnn.TensorAccessorArgs(sdpa_out).get_compile_time_args()
            + ttnn.TensorAccessorArgs(qg).get_compile_time_args()
        )
        brisc_ct = ttnn.TensorAccessorArgs(gated_out).get_compile_time_args()
        common_rt = [
            int(sdpa_out.buffer_address()),
            int(qg.buffer_address()),
            int(gated_out.buffer_address()),
        ]
        compute_cfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi2,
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
        cbs = [
            _cb(0, ttnn.bfloat16, tpc, self.core_ranges),
            _cb(1, ttnn.bfloat16, tpc, self.core_ranges),
            _cb(2, ttnn.bfloat16, scratch_tiles, self.core_ranges),
            _cb(16, ttnn.bfloat16, tpc, self.core_ranges),
        ]
        return ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[])

    def __call__(self, sdpa_out, qg, *, real_p: int = 16):
        gated_out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, 32, self.num_q_heads * self.head_dim]),
            ttnn.bfloat16,
            ttnn.TILE_LAYOUT,
            self.device,
            DRAM,
        )
        rp = int(real_p)
        cache = self._caches.setdefault(rp, CachedProgram())
        tensors = [sdpa_out, qg, gated_out]
        cache.run(tensors, lambda: self._build_program(sdpa_out, qg, gated_out, rp))
        return gated_out
