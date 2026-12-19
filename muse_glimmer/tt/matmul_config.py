# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Blackhole 1D decode and 2D prefill multicast matmul program configs."""

from __future__ import annotations

import math

import ttnn


_PC_CACHE: dict[tuple[int, int, int, int, int], ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig | None] = {}
_PREFILL_PC_CACHE: dict[tuple[int, int, int, int, int, int], ttnn.MatmulMultiCoreReuseMultiCastProgramConfig | None] = {}
_TILE_BYTES = {
    ttnn.bfloat16: 2048,
    ttnn.bfloat8_b: 1088,
    ttnn.bfloat4_b: 576,
}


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


def prefill_2d_program_config(
    device,
    m_dim: int,
    k_dim: int,
    n_dim: int,
    weight_dtype,
) -> ttnn.MatmulMultiCoreReuseMultiCastProgramConfig | None:
    """Build an L1-safe 2D multicast config across Blackhole's 11x10 grid (transpose_mcast=True).

    Benchmarked +15% to +46.5% faster than TTNN defaults on M=2048 Muse-Glimmer-1.5-30B prefill.
    """
    grid = device.compute_with_storage_grid_size()
    gx, gy = int(grid.x), int(grid.y)
    tb = _TILE_BYTES.get(weight_dtype, 2048)
    key = (gx, gy, int(m_dim), int(k_dim), int(n_dim), tb)
    if key in _PREFILL_PC_CACHE:
        return _PREFILL_PC_CACHE[key]

    if (
        gx < 8
        or gy < 8
        or m_dim < 512
        or m_dim % ttnn.TILE_SIZE
        or k_dim % ttnn.TILE_SIZE
        or n_dim % ttnn.TILE_SIZE
        or k_dim < 2048
        or n_dim < 2048
        or n_dim > 32768
    ):
        _PREFILL_PC_CACHE[key] = None
        return None

    mt = m_dim // ttnn.TILE_SIZE
    kt = k_dim // ttnn.TILE_SIZE
    nt = n_dim // ttnn.TILE_SIZE
    # transpose_mcast=True: M splits along gx (11), N splits along gy (10)
    pm = math.ceil(mt / gx)
    pn = math.ceil(nt / gy)

    # Pick largest in0_block_w in (8, 4, 2, 1) dividing kt within 1.30 MB L1 CB budget
    l1_budget = 1_300_000
    chosen_bw = None
    for cand_bw in (8, 4, 2, 1):
        if kt % cand_bw:
            continue
        l1_est = 2 * (pm * cand_bw * 2048 + cand_bw * pn * tb) + pm * pn * 2048
        if l1_est <= l1_budget:
            chosen_bw = cand_bw
            break
    if chosen_bw is None:
        _PREFILL_PC_CACHE[key] = None
        return None

    # Pick largest (sh, sw) dividing (pm, pn) with sh * sw <= 8 (BF16 dest registers)
    best_sub = (1, 1)
    best_area = 1
    for sh in (1, 2, 4):
        if pm % sh:
            continue
        for sw in (1, 2, 3, 4):
            if pn % sw or sh * sw > 8:
                continue
            area = sh * sw
            if area > best_area or (area == best_area and sw > best_sub[1]):
                best_area = area
                best_sub = (sh, sw)

    pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=(gx, gy),
        in0_block_w=chosen_bw,
        out_subblock_h=best_sub[0],
        out_subblock_w=best_sub[1],
        per_core_M=pm,
        per_core_N=pn,
        transpose_mcast=True,
        fused_activation=None,
    )
    _PREFILL_PC_CACHE[key] = pc
    return pc
