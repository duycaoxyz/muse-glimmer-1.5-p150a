# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Direct batch-1 BF16 / BFP8 / BFP4 (including k8v4) writes for a packed block in the paged KV cache."""

from pathlib import Path

import ttnn


_KERNEL_PATH = str(Path(__file__).resolve().parent / "kernels" / "packed_kv_update.cpp")
_TILE = ttnn.Tile((32, 32))
_SCRATCH_CB = 0
_DTYPE_FMT = {
    ttnn.bfloat16: 0,
    ttnn.bfloat8_b: 1,
    ttnn.bfloat4_b: 2,
}


def packed_kv_update(k_cache, v_cache, k_new, v_new, position_idx, *, count, ring_pages: int = 0):
    """Write consecutive K/V rows directly into paged BF16/BFP8/BFP4 caches without cloning pages."""
    if k_cache.dtype not in _DTYPE_FMT or v_cache.dtype not in _DTYPE_FMT:
        raise ValueError(
            f"packed_kv_update supports BF16, BFP8, or BFP4 caches, got K={k_cache.dtype} V={v_cache.dtype}"
        )
    if k_new.dtype != k_cache.dtype or v_new.dtype != v_cache.dtype:
        raise ValueError(
            f"packed_kv_update requires matching cache/input dtypes, got K=({k_cache.dtype},{k_new.dtype}) V=({v_cache.dtype},{v_new.dtype})"
        )
    ring_pages = int(ring_pages)
    if ring_pages < 0 or (ring_pages and (ring_pages & (ring_pages - 1)) != 0):
        raise ValueError(f"ring_pages must be 0 or a power of 2, got {ring_pages}")
    k_fmt = _DTYPE_FMT[k_cache.dtype]
    v_fmt = _DTYPE_FMT[v_cache.dtype]
    num_heads = int(k_cache.shape[1])
    page_size = int(k_cache.shape[2])
    head_dim = int(k_cache.shape[3])
    if num_heads != 2 or page_size != 64 or head_dim % 32 or head_dim > 128:
        raise ValueError(f"Unexpected Muse Glimmer cache shape {k_cache.shape}")
    if int(k_new.shape[1]) != num_heads or int(k_new.shape[3]) != head_dim:
        raise ValueError(f"Unexpected Muse Glimmer packed K/V shape {k_new.shape}")
    if position_idx.dtype != ttnn.uint32 or position_idx.layout != ttnn.ROW_MAJOR_LAYOUT:
        raise ValueError("packed_kv_update requires a row-major uint32 position tensor")
    if not 1 <= count <= 32:
        raise ValueError(f"Invalid packed cache count={count}")

    width_tiles = head_dim // 32
    last_core_x = num_heads * width_tiles - 1
    core_grid = ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(last_core_x, 0))]
    )
    compile_time_args = (
        ttnn.TensorAccessorArgs(k_cache).get_compile_time_args()
        + ttnn.TensorAccessorArgs(v_cache).get_compile_time_args()
        + ttnn.TensorAccessorArgs(k_new).get_compile_time_args()
        + ttnn.TensorAccessorArgs(v_new).get_compile_time_args()
        + ttnn.TensorAccessorArgs(position_idx).get_compile_time_args()
    )
    runtime_args = [
        k_cache.buffer_address(),
        v_cache.buffer_address(),
        k_new.buffer_address(),
        v_new.buffer_address(),
        position_idx.buffer_address(),
        int(count),
    ]
    # Pick the larger tile size as CB page stride so both K and V fit cleanly.
    cb_dtype = k_cache.dtype if _TILE.get_tile_size(k_cache.dtype) >= _TILE.get_tile_size(v_cache.dtype) else v_cache.dtype
    slot_stride = _TILE.get_tile_size(cb_dtype)
    need_pages = 2 if (k_fmt != 0 or v_fmt != 0) else 1

    kernel = ttnn.KernelDescriptor(
        kernel_source=_KERNEL_PATH,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_grid,
        compile_time_args=compile_time_args,
        named_compile_time_args=[
            ("scratch_cb", _SCRATCH_CB),
            ("grid_start_x", 0),
            ("grid_start_y", 0),
            ("grid_end_x", last_core_x),
            ("num_heads", num_heads),
            ("width_tiles", width_tiles),
            ("k_fmt", k_fmt),
            ("v_fmt", v_fmt),
            ("ring_pages", ring_pages),
            ("slot_stride", slot_stride),
        ],
        common_runtime_args=runtime_args,
        config=ttnn.ReaderConfigDescriptor(),
    )
    scratch = ttnn.CBDescriptor(
        total_size=slot_stride * need_pages,
        core_ranges=core_grid,
        format_descriptors=[
            ttnn.CBFormatDescriptor(
                buffer_index=_SCRATCH_CB,
                data_format=cb_dtype,
                page_size=slot_stride,
                tile=ttnn.TileDescriptor(_TILE),
            )
        ],
    )
    program = ttnn.ProgramDescriptor(
        kernels=[kernel],
        cbs=[scratch],
    )
    return ttnn.generic_op([k_cache, v_cache, k_new, v_new, position_idx, k_cache], program)
