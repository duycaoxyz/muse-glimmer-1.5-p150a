# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Exact chunked prefill into Muse Glimmer's paged target KV cache (global + ring-buffered SWA)."""

import math

import torch
import ttnn

from .kv_cache import PAGE_BLOCK_SIZE
from .operations import (
    apply_output_projection,
    apply_per_head_norm,
    apply_qkv_and_gate_projection,
    apply_rope,
    concat_heads,
    split_qkv_heads_prefill,
)


PREFILL_Q_CHUNK_SIZE = 256
PREFILL_K_CHUNK_SIZE = 512
_SLIDING_MASKS = {}


def _query_chunk_size(chunk_start, logical_length):
    """Largest supported query tile aligned to both position and length."""
    for candidate in (PREFILL_Q_CHUNK_SIZE, 128, PAGE_BLOCK_SIZE):
        if chunk_start % candidate == 0 and logical_length % candidate == 0:
            return candidate
    raise ValueError("Chunked prefill requires a 64-token aligned query tile")


def _key_chunk_size(chunk_start, logical_length):
    """Use the largest L1-safe key tile compatible with the cache offset."""
    for candidate in (PREFILL_K_CHUNK_SIZE, 256, 128, PAGE_BLOCK_SIZE):
        if candidate <= logical_length and chunk_start % candidate == 0:
            return candidate
    raise ValueError("Chunked prefill requires a 64-token aligned key tile")


def _sliding_mask(device, query_length, tail_length, window):
    """Mask current queries against the retained tail and current K/V (sub-page fallback only)."""
    key = (id(device), query_length, tail_length, window)
    cached = _SLIDING_MASKS.get(key)
    if cached is not None:
        return cached
    query_positions = torch.arange(query_length).unsqueeze(1) + tail_length
    key_positions = torch.arange(tail_length + query_length).unsqueeze(0)
    allowed = (key_positions <= query_positions) & (key_positions >= query_positions - window + 1)
    mask = torch.where(allowed, 0.0, -1e9).to(torch.bfloat16).reshape(1, 1, query_length, tail_length + query_length)
    cached = ttnn.from_torch(
        mask,
        device=device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    _SLIDING_MASKS[key] = cached
    return cached


def _paged_fill(cache, values, page_table, chunk_start, logical_length):
    first_page = chunk_start // PAGE_BLOCK_SIZE
    page_count = (logical_length + PAGE_BLOCK_SIZE - 1) // PAGE_BLOCK_SIZE
    chunk_page_table = ttnn.slice(page_table, [0, first_page], [1, first_page + page_count])
    ttnn.experimental.paged_fill_cache(cache, values, chunk_page_table, batch_idx=0)
    ttnn.deallocate(chunk_page_table)


def prefill_forward(
    hidden_states,
    cos,
    sin,
    weights,
    kv_cache,
    config,
    *,
    page_table,
    chunk_start,
    logical_length,
    previous_tail,
    chunk_start_tensor=None,
    ring_pages: int = 0,
):
    if kv_cache is not None and (logical_length % ttnn.TILE_SIZE or chunk_start % PAGE_BLOCK_SIZE):
        raise ValueError("Chunked prefill starts must be page aligned and lengths must be tile aligned")
    if logical_length != int(hidden_states.shape[2]):
        raise ValueError("Chunked prefill input must not contain logical padding")

    qkv, precomputed_gate = apply_qkv_and_gate_projection(
        hidden_states,
        weights,
        is_decode=False,
    )
    q, k, v = split_qkv_heads_prefill(qkv, config)
    qkv.deallocate(True)
    q = apply_per_head_norm(q, None, config.rms_norm_eps, with_scale=False)
    k = apply_per_head_norm(k, None, config.rms_norm_eps, with_scale=False)
    if config.has_rope:
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

    if kv_cache is None:
        output = ttnn.transformer.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=True,
            scale=config.attention_scale,
            sliding_window_size=config.sliding_window if config.is_sliding else None,
        )
        for tensor in (q, k, v):
            ttnn.deallocate(tensor)
        output = concat_heads(output, is_decode_mode=False)
        return apply_output_projection(output, weights, hidden_states, gate=precomputed_gate, is_decode=False), None

    cache_k, cache_v = kv_cache
    if ring_pages > 0 and logical_length > ring_pages * PAGE_BLOCK_SIZE:
        raise ValueError(
            f"Prefill chunk length {logical_length} exceeds SWA ring capacity {ring_pages * PAGE_BLOCK_SIZE}"
        )
    if k.dtype != cache_k.dtype:
        k_fill = ttnn.typecast(k, cache_k.dtype)
        _paged_fill(cache_k, k_fill, page_table, chunk_start, logical_length)
        k_fill.deallocate(True)
    else:
        _paged_fill(cache_k, k, page_table, chunk_start, logical_length)
    if v.dtype != cache_v.dtype:
        v_fill = ttnn.typecast(v, cache_v.dtype)
        _paged_fill(cache_v, v_fill, page_table, chunk_start, logical_length)
        v_fill.deallocate(True)
    else:
        _paged_fill(cache_v, v, page_table, chunk_start, logical_length)

    next_tail = None
    if logical_length < PAGE_BLOCK_SIZE:
        if config.is_sliding and previous_tail is not None:
            tail_length = int(previous_tail[0].shape[2])
            context_k = ttnn.concat([previous_tail[0], k], dim=2)
            context_v = ttnn.concat([previous_tail[1], v], dim=2)
            mask = _sliding_mask(config.device, logical_length, tail_length, config.sliding_window)
            output = ttnn.transformer.scaled_dot_product_attention(
                q,
                context_k,
                context_v,
                attn_mask=mask,
                is_causal=False,
                scale=config.attention_scale,
            )
            ttnn.deallocate(context_k)
            ttnn.deallocate(context_v)
        else:
            output = ttnn.transformer.scaled_dot_product_attention(
                q,
                k,
                v,
                is_causal=True,
                scale=config.attention_scale,
                sliding_window_size=config.sliding_window if config.is_sliding else None,
            )
    elif chunk_start == 0:
        # First chunk has no prior context: native FlashAttention-2 directly on
        # contiguous Q/K/V without paged indirection (both SWA and global layers).
        output = ttnn.transformer.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=True,
            scale=config.attention_scale,
            sliding_window_size=config.sliding_window if config.is_sliding else None,
        )
    else:
        # Unified native chunked FlashAttention-2 directly over the paged KV cache
        # (including sliding_window_size for SWA layers and chunk_start_idx_tensor to
        # compile once across all chunk offsets with zero 0..1024 double-compute).
        q_chunk = _query_chunk_size(chunk_start, logical_length)
        k_chunk = _key_chunk_size(chunk_start, logical_length)
        program_config = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=config.device.compute_with_storage_grid_size(),
            q_chunk_size=q_chunk,
            k_chunk_size=k_chunk,
            exp_approx_mode=False,
        )
        sdpa_kwargs = {
            "scale": config.attention_scale,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "program_config": program_config,
        }
        if config.is_sliding:
            sdpa_kwargs["sliding_window_size"] = config.sliding_window
        if chunk_start_tensor is not None:
            sdpa_kwargs["chunk_start_idx_tensor"] = chunk_start_tensor
        else:
            sdpa_kwargs["chunk_start_idx"] = chunk_start
        output = ttnn.transformer.chunked_scaled_dot_product_attention(
            q,
            cache_k,
            cache_v,
            page_table,
            **sdpa_kwargs,
        )

    for tensor in previous_tail or ():
        ttnn.deallocate(tensor)
    for tensor in (q, k, v):
        ttnn.deallocate(tensor)
    output = concat_heads(output, is_decode_mode=False)
    return apply_output_projection(output, weights, hidden_states, gate=precomputed_gate, is_decode=False), next_tail
