# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Batched BF16 K/V scatter-writer for DFlash2 fixed anchor caches."""

from __future__ import annotations

from pathlib import Path

import ttnn


_KERNEL_PATH = str(Path(__file__).resolve().parent / "kernels" / "fixed_kv_update.cpp")
_TILE = ttnn.Tile((32, 32))
_SCRATCH_CB = 0


def fixed_kv_update(k_cache, v_cache, k_new, v_new, write_positions, *, block: int | None = None):
    """Write up to 32 K/V rows directly into [1, num_heads, capacity, head_dim] BF16 fixed caches.

    write_positions: [block] ROW_MAJOR int32 tensor on device (negative values skip masked rows).
    Replaces 2 * block separate slice + to_memory_config + paged_update_cache ops per layer with 1 op.
    """
    if k_cache.dtype != ttnn.bfloat16 or v_cache.dtype != ttnn.bfloat16:
        raise ValueError("fixed_kv_update supports BF16 fixed caches only")
    if k_new.dtype != ttnn.bfloat16 or v_new.dtype != ttnn.bfloat16:
        raise ValueError("fixed_kv_update requires BF16 K/V inputs")
    if write_positions.dtype != ttnn.int32 or write_positions.layout != ttnn.ROW_MAJOR_LAYOUT:
        raise ValueError("fixed_kv_update requires a row-major int32 position tensor")

    num_heads = int(k_cache.shape[1])
    capacity = int(k_cache.shape[2])
    head_dim = int(k_cache.shape[3])
    n_rows = int(block) if block is not None else int(k_new.shape[2])
    if capacity % 32 or head_dim % 32:
        raise ValueError(f"fixed_kv_update requires tile-aligned cache shape, got {tuple(k_cache.shape)}")
    if not 1 <= n_rows <= 32:
        raise ValueError(f"fixed_kv_update supports 1..32 rows, got {n_rows}")

    height_tiles = capacity // 32
    width_tiles = head_dim // 32
    total_cores = num_heads * width_tiles
    grid = k_cache.device().compute_with_storage_grid_size()
    gx = min(int(grid.x), total_cores)
    gy = (total_cores + gx - 1) // gx
    if gy > int(grid.y):
        raise ValueError(f"fixed_kv_update needs {total_cores} cores, exceeds grid {gx}x{grid.y}")
    core_grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])

    compile_time_args = (
        ttnn.TensorAccessorArgs(k_cache).get_compile_time_args()
        + ttnn.TensorAccessorArgs(v_cache).get_compile_time_args()
        + ttnn.TensorAccessorArgs(k_new).get_compile_time_args()
        + ttnn.TensorAccessorArgs(v_new).get_compile_time_args()
        + ttnn.TensorAccessorArgs(write_positions).get_compile_time_args()
    )
    runtime_args = [
        int(k_cache.buffer_address()),
        int(v_cache.buffer_address()),
        int(k_new.buffer_address()),
        int(v_new.buffer_address()),
        int(write_positions.buffer_address()),
    ]
    kernel = ttnn.KernelDescriptor(
        kernel_source=_KERNEL_PATH,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_grid,
        compile_time_args=compile_time_args,
        named_compile_time_args=[
            ("scratch_cb", _SCRATCH_CB),
            ("grid_width", gx),
            ("num_heads", num_heads),
            ("height_tiles", height_tiles),
            ("width_tiles", width_tiles),
            ("block", n_rows),
        ],
        common_runtime_args=runtime_args,
        config=ttnn.ReaderConfigDescriptor(),
    )
    tile_bytes = _TILE.get_tile_size(ttnn.bfloat16)
    scratch = ttnn.CBDescriptor(
        total_size=tile_bytes,
        core_ranges=core_grid,
        format_descriptors=[
            ttnn.CBFormatDescriptor(
                buffer_index=_SCRATCH_CB,
                data_format=ttnn.bfloat16,
                page_size=tile_bytes,
                tile=ttnn.TileDescriptor(_TILE),
            )
        ],
    )
    program = ttnn.ProgramDescriptor(kernels=[kernel], cbs=[scratch])
    return ttnn.generic_op([k_cache, v_cache, k_new, v_new, write_positions, k_cache], program)
