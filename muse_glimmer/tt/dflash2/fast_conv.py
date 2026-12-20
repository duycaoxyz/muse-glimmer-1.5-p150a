# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Fused 26-core L1 grouped dynamic causal convolution for DFlash2 (rows=32, group_size=16, block_rows=16)."""

from __future__ import annotations

from pathlib import Path

import ttnn

from muse_glimmer.tt.fast.common import (
    DRAM,
    TILE_BYTES,
    CachedProgram,
    build_stream_kernels,
)

_KERNEL = str(Path(__file__).resolve().parent / "kernels" / "dynamic_conv.cpp")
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


class FastDynamicConvOp:
    """Fused L1 dynamic causal conv (kernel_size=2, group_size=16, block_rows=16, rows=32) with HiFi4+FP32."""

    def __init__(self, device, *, hidden_size: int, group_size: int = 16, block_rows: int = 16):
        if hidden_size % 512 != 0 or group_size != 16 or block_rows != 16:
            raise ValueError(
                f"FastDynamicConvOp requires hidden_size % 512 == 0, group_size=16, block_rows=16; "
                f"got H={hidden_size}, G={group_size}, block={block_rows}"
            )
        self.device = device
        self.hidden_size = int(hidden_size)
        self.groups = self.hidden_size // 16
        self.dyn_tiles = self.groups // 32
        self.num_cores = self.hidden_size // 64
        grid = device.compute_with_storage_grid_size()
        self.gx = min(int(grid.x), self.num_cores)
        self.gy = (self.num_cores + self.gx - 1) // self.gx
        if self.gy > int(grid.y):
            raise ValueError(f"FastDynamicConvOp needs {self.num_cores} cores, exceeds {self.gx}x{self.gy}")
        self.core_ranges = ttnn.CoreRangeSet(
            [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.gx - 1, self.gy - 1))]
        )
        self._caches: dict[int, CachedProgram] = {0: CachedProgram(), 1: CachedProgram()}

    def _build_program(self, v, dyn, base0, base1, out, stage: int):
        dyn_o0 = stage * 2 * self.dyn_tiles
        dyn_o1 = dyn_o0 + self.dyn_tiles
        named_ct = [
            ("num_cores", self.num_cores),
            ("grid_width", self.gx),
            ("dyn_o0_tile_base", dyn_o0),
            ("dyn_o1_tile_base", dyn_o1),
        ]
        ncrisc_ct = (
            ttnn.TensorAccessorArgs(v).get_compile_time_args()
            + ttnn.TensorAccessorArgs(dyn).get_compile_time_args()
            + ttnn.TensorAccessorArgs(base0).get_compile_time_args()
            + ttnn.TensorAccessorArgs(base1).get_compile_time_args()
        )
        brisc_ct = ttnn.TensorAccessorArgs(out).get_compile_time_args()
        common_rt = [
            int(v.buffer_address()),
            int(dyn.buffer_address()),
            int(base0.buffer_address()),
            int(base1.buffer_address()),
            int(out.buffer_address()),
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
        cbs = [
            _cb(0, ttnn.bfloat16, 2, self.core_ranges),
            _cb(1, ttnn.bfloat16, 2, self.core_ranges),
            _cb(2, ttnn.bfloat16, 2, self.core_ranges),
            _cb(3, ttnn.bfloat16, 2, self.core_ranges),
            _cb(4, ttnn.bfloat16, 2, self.core_ranges),
            _cb(5, ttnn.bfloat16, 2, self.core_ranges),
            _cb(6, ttnn.bfloat16, 2, self.core_ranges),
            _cb(7, ttnn.bfloat16, 2, self.core_ranges),
            _cb(8, ttnn.bfloat16, 2, self.core_ranges),
            _cb(16, ttnn.bfloat16, 2, self.core_ranges),
        ]
        return ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[])

    def __call__(self, v, dyn, base0, base1, *, stage: int, out=None):
        if int(v.shape[2]) != 32 or int(v.shape[3]) != self.hidden_size:
            raise ValueError(f"FastDynamicConvOp expects [1,1,32,{self.hidden_size}], got {tuple(v.shape)}")
        if stage not in (0, 1):
            raise ValueError(f"FastDynamicConvOp stage must be 0 or 1, got {stage}")
        if out is None:
            out = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, 32, self.hidden_size]),
                ttnn.bfloat16,
                ttnn.TILE_LAYOUT,
                self.device,
                DRAM,
            )
        tensors = [v, dyn, base0, base1, out]
        self._caches[stage].run(tensors, lambda: self._build_program(v, dyn, base0, base1, out, stage))
        return out
