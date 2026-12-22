# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Paged batch-1 packed verification attention for Muse Glimmer."""

import ttnn

from .packed_cache import packed_kv_update

from .operations import (
    apply_output_projection,
    apply_per_head_norm,
    apply_qkv_and_gate_projection,
    apply_rope,
    concat_heads,
    split_qkv_heads_prefill,
)
from .weights import AttentionWeights


PACKED_SDPA_SHORT_MAX_CORES = 16
PACKED_SDPA_LONG_MAX_CORES = 64
PACKED_SDPA_LONG_CONTEXT = 2048


def packed_decode_forward(
    hidden_states,
    cos_cache,
    sin_cache,
    weights: AttentionWeights,
    kv_cache,
    config,
    mesh_device,
    position_idx,
    cur_pos,
    page_table,
    page_index,
    page_offset,
    packed_p,
    real_p,
    rope_packed=None,
    retain_tail=True,
    ring_pages: int = 0,
    fast_attn_prep=None,
    fast_attn_prep_kv=None,
    fast_concat_gate=None,
    fast_verify_sdpa_gate=None,
    tree_meta=None,
    packed_batch_meta=None,
    cand_mask=None,
):
    """Verify a physical packed block while every query shares one paged cache."""
    if kv_cache is None:
        raise ValueError("Packed verification requires a KV cache")
    if int(hidden_states.shape[2]) != packed_p:
        raise ValueError("Packed verification metadata does not match its input")

    num_kv_heads = config.num_key_value_heads
    head_dim = config.head_dim
    l1 = ttnn.L1_MEMORY_CONFIG
    k_cache, v_cache = kv_cache

    use_fast_fused = (
        (fast_attn_prep_kv is not None or fast_attn_prep is not None)
        and fast_concat_gate is not None
        and weights.stream_wqkv_gate is not None
        and weights.stream_o_proj is not None
        and packed_p == ttnn.TILE_SIZE
        and not retain_tail
    )
    if use_fast_fused:
        qg = weights.stream_wqkv_gate(hidden_states, rows=real_p, x_first=True)
        cos = sin = None
        owns_rope = False
        if config.has_rope:
            if rope_packed is None:
                cos = ttnn.unsqueeze_to_4D(ttnn.embedding(position_idx, cos_cache, layout=ttnn.TILE_LAYOUT))
                sin = ttnn.unsqueeze_to_4D(ttnn.embedding(position_idx, sin_cache, layout=ttnn.TILE_LAYOUT))
                owns_rope = True
            else:
                cos, sin = rope_packed
        if fast_attn_prep_kv is not None:
            is_batch = packed_batch_meta is not None
            is_tree = (tree_meta is not None) and not is_batch
            meta_tensor = packed_batch_meta if is_batch else (tree_meta if is_tree else position_idx)
            t_mode = 3 if is_batch else (1 if is_tree else 0)
            use_shared_sdpa = (
                fast_verify_sdpa_gate is not None
                and cand_mask is not None
                and not is_batch
                and real_p <= 32
            )
            if use_shared_sdpa:
                q, k_cand, v_cand = fast_attn_prep_kv(
                    qg,
                    k_cache,
                    v_cache,
                    meta_tensor,
                    cos,
                    sin,
                    real_p=real_p,
                    tree_mode=t_mode,
                    q_head_major=True,
                    emit_cand_kv=True,
                )
                if owns_rope:
                    ttnn.deallocate(cos)
                    ttnn.deallocate(sin)
                gated = fast_verify_sdpa_gate(
                    q,
                    k_cache,
                    v_cache,
                    k_cand,
                    v_cand,
                    qg,
                    meta_tensor,
                    cand_mask,
                    real_p=real_p,
                    tree_mode=t_mode,
                )
                ttnn.deallocate(q)
                ttnn.deallocate(k_cand)
                ttnn.deallocate(v_cand)
                ttnn.deallocate(qg)
                output = weights.stream_o_proj(gated, rows=real_p, x_first=True)
                ttnn.deallocate(gated)
                return output, None
            q = fast_attn_prep_kv(
                qg,
                k_cache,
                v_cache,
                meta_tensor,
                cos,
                sin,
                real_p=real_p,
                tree_mode=t_mode,
            )
            if owns_rope:
                ttnn.deallocate(cos)
                ttnn.deallocate(sin)
        else:
            q, k, v = fast_attn_prep(qg, cos, sin, real_p=real_p)
            if owns_rope:
                ttnn.deallocate(cos)
                ttnn.deallocate(sin)

            write_k, write_v = k, v
            if write_k.dtype != k_cache.dtype:
                write_k = ttnn.typecast(k, k_cache.dtype)
                ttnn.deallocate(k)
            if write_v.dtype != v_cache.dtype:
                write_v = ttnn.typecast(v, v_cache.dtype)
                ttnn.deallocate(v)
            packed_kv_update(
                k_cache,
                v_cache,
                write_k,
                write_v,
                position_idx,
                count=real_p,
                ring_pages=ring_pages,
            )
            ttnn.deallocate(write_k)
            ttnn.deallocate(write_v)

        program_config = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=mesh_device.compute_with_storage_grid_size(),
            q_chunk_size=32,
            k_chunk_size=64,
            exp_approx_mode=False,
            max_cores_per_head_batch=(
                PACKED_SDPA_LONG_MAX_CORES
                if page_index * 64 >= PACKED_SDPA_LONG_CONTEXT
                else PACKED_SDPA_SHORT_MAX_CORES
            ),
        )
        sdpa_out = ttnn.transformer.paged_scaled_dot_product_attention_decode(
            q,
            k_cache,
            v_cache,
            page_table,
            cur_pos_tensor=cur_pos,
            scale=config.attention_scale,
            sliding_window_size=config.sliding_window if config.is_sliding else None,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            program_config=program_config,
        )
        ttnn.deallocate(q)
        gated = fast_concat_gate(sdpa_out, qg, real_p=real_p)
        ttnn.deallocate(sdpa_out)
        ttnn.deallocate(qg)
        output = weights.stream_o_proj(gated, rows=real_p, x_first=True)
        ttnn.deallocate(gated)
        return output, None

    xqkv, precomputed_gate = apply_qkv_and_gate_projection(
        hidden_states,
        weights,
        is_decode=True,
        decode_rows=real_p,
        qkv_memory_config=l1,
    )

    q, k, v = split_qkv_heads_prefill(xqkv, config, memory_config=l1)
    ttnn.deallocate(xqkv)
    q = apply_per_head_norm(q, None, config.rms_norm_eps, with_scale=False, memory_config=l1)
    k = apply_per_head_norm(k, None, config.rms_norm_eps, with_scale=False, memory_config=l1)

    if config.has_rope:
        if rope_packed is None:
            cos = ttnn.unsqueeze_to_4D(ttnn.embedding(position_idx, cos_cache, layout=ttnn.TILE_LAYOUT))
            sin = ttnn.unsqueeze_to_4D(ttnn.embedding(position_idx, sin_cache, layout=ttnn.TILE_LAYOUT))
            owns_rope = True
        else:
            cos, sin = rope_packed
            owns_rope = False
        q = apply_rope(q, cos, sin, memory_config=l1)
        k = apply_rope(k, cos, sin, memory_config=l1)
        if owns_rope:
            ttnn.deallocate(cos)
            ttnn.deallocate(sin)

    write_k = ttnn.slice(
        k,
        [0, 0, 0, 0],
        [1, num_kv_heads, real_p, head_dim],
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    write_v = ttnn.slice(
        v,
        [0, 0, 0, 0],
        [1, num_kv_heads, real_p, head_dim],
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    if write_k.dtype != k_cache.dtype:
        old_write_k = write_k
        write_k = ttnn.typecast(write_k, k_cache.dtype)
        ttnn.deallocate(old_write_k)
    if write_v.dtype != v_cache.dtype:
        old_write_v = write_v
        write_v = ttnn.typecast(write_v, v_cache.dtype)
        ttnn.deallocate(old_write_v)
    packed_kv_update(
        k_cache,
        v_cache,
        write_k,
        write_v,
        position_idx,
        count=real_p,
        ring_pages=ring_pages,
    )
    pending_tail = (write_k, write_v) if config.is_sliding and retain_tail else None
    if pending_tail is None:
        ttnn.deallocate(write_k)
        ttnn.deallocate(write_v)

    q = ttnn.to_memory_config(q, ttnn.DRAM_MEMORY_CONFIG)
    ttnn.deallocate(k)
    ttnn.deallocate(v)

    # Treat packed positions as decode users which all map to the same physical
    # pages. Their individual cur_pos values supply exact causal/sliding masks,
    # eliminating the O(P * heads * max_seq_len) additive mask.
    q = ttnn.permute(q, (0, 2, 1, 3), memory_config=ttnn.DRAM_MEMORY_CONFIG)
    program_config = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=mesh_device.compute_with_storage_grid_size(),
        q_chunk_size=32,
        k_chunk_size=64,
        exp_approx_mode=False,
        max_cores_per_head_batch=(
            PACKED_SDPA_LONG_MAX_CORES if page_index * 64 >= PACKED_SDPA_LONG_CONTEXT else PACKED_SDPA_SHORT_MAX_CORES
        ),
    )
    output = ttnn.transformer.paged_scaled_dot_product_attention_decode(
        q,
        k_cache,
        v_cache,
        page_table,
        cur_pos_tensor=cur_pos,
        scale=config.attention_scale,
        sliding_window_size=config.sliding_window if config.is_sliding else None,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        program_config=program_config,
    )
    ttnn.deallocate(q)
    output = concat_heads(output, is_decode_mode=True, memory_config=l1)
    return (
        apply_output_projection(
            output,
            weights,
            hidden_states,
            gate=precomputed_gate,
            is_decode=True,
            decode_rows=real_p,
        ),
        pending_tail,
    )
