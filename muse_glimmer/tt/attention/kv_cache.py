# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Paged KV cache (linear global + ring-buffered sliding-window) for batch-1 Muse Glimmer."""

import ttnn


PAGE_BLOCK_SIZE = 64
TREE_SCRATCH_PAGES = 32


def swa_ring_page_count(
    sliding_window: int | None,
    max_seq_len: int,
    *,
    min_chunk_tokens: int = 4096,
    block_size: int = PAGE_BLOCK_SIZE,
) -> int:
    """Power-of-2 physical page count for a ring-buffered SWA KV cache, or 0 if linear fits."""
    if not sliding_window or sliding_window <= 0:
        return 0
    total_pages = max_seq_len // block_size
    needed = (int(sliding_window) + int(min_chunk_tokens) + block_size - 1) // block_size
    ring_pages = 1 << (max(2, needed) - 1).bit_length()
    if total_pages <= ring_pages:
        return 0
    return ring_pages


def init_kv_cache(
    device,
    config,
    max_seq_len,
    cache_dtype=ttnn.bfloat16,
    block_size=PAGE_BLOCK_SIZE,
    num_pages: int | None = None,
    extra_pages: int = 0,
):
    if device.get_num_devices() != 1:
        raise ValueError("Muse Glimmer supports one device only")
    if max_seq_len % block_size:
        raise ValueError(f"max_seq_len must be divisible by the KV page size ({block_size})")
    if isinstance(cache_dtype, tuple):
        k_dtype, v_dtype = cache_dtype
    else:
        k_dtype = v_dtype = cache_dtype
    pages = (int(num_pages) if num_pages else (max_seq_len // block_size)) + int(extra_pages)
    shape = [pages, config.num_key_value_heads, block_size, config.head_dim]

    def allocate(dtype):
        tensor = ttnn.allocate_tensor_on_device(
            ttnn.Shape(shape),
            dtype,
            ttnn.TILE_LAYOUT,
            device,
            ttnn.DRAM_MEMORY_CONFIG,
        )
        ttnn.fill(tensor, 0.0, output_tensor=tensor)
        return tensor

    return [allocate(k_dtype), allocate(v_dtype)]
