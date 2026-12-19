# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Single-device chunked Top-K over large vocabularies (avoids uint16 index overflow > 65,535)."""

from __future__ import annotations

import torch
import ttnn


TOPK_PER_CHUNK = 32
MAX_CHUNK_WIDTH = 50528  # 1579 * 32; tile-aligned and strictly < 65,536 (uint16 max)


def vocab_chunk_ranges(vocab_size: int, max_chunk: int = MAX_CHUNK_WIDTH) -> list[tuple[int, int]]:
    """Split [0, vocab_size) into tile-aligned chunks each < 65,536 elements."""
    if vocab_size <= max_chunk:
        return [(0, vocab_size)]
    ranges = []
    start = 0
    while start < vocab_size:
        end = min(start + max_chunk, vocab_size)
        ranges.append((start, end))
        start = end
    return ranges


def device_chunked_topk(logits: ttnn.Tensor, vocab_size: int, k_chunk: int = TOPK_PER_CHUNK):
    """Run traceable per-chunk ttnn.topk on a single device.

    logits: [1, 1, rows, vocab_size] TILE BF16 in DRAM (not freed).
    Returns:
        vals_tt: [1, 1, rows, num_chunks * k_chunk] BF16
        ids_tt:  [1, 1, rows, num_chunks * k_chunk] uint16/uint32 (chunk-local indices)
        offsets: list[int] chunk start offsets
    """
    rows = int(logits.shape[2])
    chunks = vocab_chunk_ranges(vocab_size)
    offsets = [start for start, _ in chunks]
    if len(chunks) == 1:
        vals, ids = ttnn.topk(logits, k=k_chunk, dim=-1)
        return vals, ids, offsets

    val_parts = []
    id_parts = []
    for start, end in chunks:
        sub = ttnn.slice(logits, [0, 0, 0, start], [1, 1, rows, end], memory_config=ttnn.DRAM_MEMORY_CONFIG)
        v, idx = ttnn.topk(sub, k=k_chunk, dim=-1)
        ttnn.deallocate(sub)
        val_parts.append(v)
        id_parts.append(idx)

    vals = ttnn.concat(val_parts, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ids = ttnn.concat(id_parts, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    for t in val_parts + id_parts:
        ttnn.deallocate(t)
    return vals, ids, offsets


def merge_chunked_topk(
    vals_torch: torch.Tensor,
    ids_torch: torch.Tensor,
    offsets: list[int],
    *,
    vocab_size: int,
    k: int = 16,
    k_chunk: int = TOPK_PER_CHUNK,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge chunk-local top-k [rows, num_chunks * k_chunk] -> global (scores [rows, k], ids [rows, k])."""
    vals = torch.as_tensor(vals_torch).float()
    ids = torch.as_tensor(ids_torch).to(torch.int64)
    # Guard against signed int16 interpretation of uint16 indices >= 32768
    ids = torch.where(ids < 0, ids + 65536, ids)
    rows = vals.shape[0]
    num_chunks = len(offsets)
    vals = vals.reshape(rows, num_chunks, k_chunk)
    ids = ids.reshape(rows, num_chunks, k_chunk)
    off = torch.tensor(offsets, dtype=torch.int64).view(1, num_chunks, 1)
    global_ids = ids + off
    vals = vals.masked_fill(global_ids >= vocab_size, float("-inf"))
    flat_vals = vals.reshape(rows, num_chunks * k_chunk)
    flat_ids = global_ids.reshape(rows, num_chunks * k_chunk)
    scores, idx = torch.topk(flat_vals, k, dim=-1)
    return scores, flat_ids.gather(-1, idx)
