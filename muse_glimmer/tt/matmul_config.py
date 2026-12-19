# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Blackhole 1D multicast matmul program configs for M=32 decode/verify tiles."""

from __future__ import annotations

import math

import ttnn


_PC_CACHE: dict[tuple[int, int, int, int, int], ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig | None] = {}


def decode_1d_program_config(
    device,
    k_dim: int,
    n_dim: int,
    *,
    in0_block_w: int = 4,
) -> ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig | None:
    """Build a 1D multicast config covering the full Blackhole core grid for [1,1,32,K] x [1,1,K,N]."""
    grid = device.compute_with_storage_grid_size()
    gx, gy = int(grid.x), int(grid.y)
    key = (gx, gy, int(k_dim), int(n_dim), int(in0_block_w))
    if key in _PC_CACHE:
        return _PC_CACHE[key]

    if k_dim % ttnn.TILE_SIZE or n_dim % ttnn.TILE_SIZE or k_dim < 1024 or n_dim < 1024 or n_dim > 32768:
        _PC_CACHE[key] = None
        return None

    kt = k_dim // ttnn.TILE_SIZE
    nt = n_dim // ttnn.TILE_SIZE
    bw = int(in0_block_w)
    while bw > 1 and kt % bw != 0:
        bw //= 2
    if kt % bw != 0:
        _PC_CACHE[key] = None
        return None

    ncores = gx * gy
    per_core_n = math.ceil(nt / ncores)
    out_subblock_w = min(4, per_core_n)
    while out_subblock_w > 1 and per_core_n % out_subblock_w != 0:
        out_subblock_w -= 1

    pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=(gx, gy),
        in0_block_w=bw,
        out_subblock_h=1,
        out_subblock_w=out_subblock_w,
        per_core_M=1,
        per_core_N=per_core_n,
        fuse_batch=False,
        fused_activation=None,
        mcast_in0=True,
    )
    _PC_CACHE[key] = pc
    return pc
