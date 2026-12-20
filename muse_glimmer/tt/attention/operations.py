# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Core single-device Muse Glimmer attention operations."""

import ttnn

from muse_glimmer.tt.matmul_config import decode_1d_program_config, prefill_2d_program_config


_ATTN_CK_CACHE = {}


def _attn_compute_config(device, weight_dtype=ttnn.bfloat8_b):
    fid = ttnn.MathFidelity.LoFi if weight_dtype == ttnn.bfloat4_b else ttnn.MathFidelity.HiFi2
    key = (device.arch(), fid)
    cfg = _ATTN_CK_CACHE.get(key)
    if cfg is None:
        cfg = ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=fid,
            math_approx_mode=False,
            fp32_dest_acc_en=False,
            packer_l1_acc=True,
        )
        _ATTN_CK_CACHE[key] = cfg
    return cfg


def _attn_linear(x, weight, *, memory_config=None):
    dev = weight.device()
    m_dim = int(x.shape[2])
    k_dim = int(weight.shape[-2])
    n_dim = int(weight.shape[-1])
    if m_dim == ttnn.TILE_SIZE:
        pc = decode_1d_program_config(dev, k_dim, n_dim)
    else:
        pc = prefill_2d_program_config(dev, m_dim, k_dim, n_dim, weight.dtype)
    return ttnn.linear(
        x,
        weight,
        memory_config=memory_config,
        program_config=pc,
        compute_kernel_config=_attn_compute_config(dev, weight.dtype),
    )


def apply_qkv_projection(hidden_states, weights, memory_config=None):
    return _attn_linear(hidden_states, weights.wqkv, memory_config=memory_config)


def apply_qkv_and_gate_projection(
    hidden_states,
    weights,
    *,
    is_decode: bool,
    decode_rows: int | None = None,
    qkv_memory_config=None,
):
    """Compute (xqkv, gate) in a single fused matmul when stream_wqkv_gate is available."""
    if weights.stream_wqkv_gate is not None:
        m_dim = int(hidden_states.shape[2])
        if is_decode and m_dim <= ttnn.TILE_SIZE:
            rows = int(decode_rows) if decode_rows is not None else m_dim
            qg = weights.stream_wqkv_gate(hidden_states, rows=rows, x_first=True)
        else:
            qg_w = weights.unstream_wqkv_gate()
            qg = _attn_linear(hidden_states, qg_w, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            qg_w.deallocate(True)
        qkv_dim = weights.qkv_dim
        gate_dim = weights.gate_dim
        rows_out = int(qg.shape[2])
        qkv_mem = qkv_memory_config or ttnn.DRAM_MEMORY_CONFIG
        xqkv = ttnn.slice(qg, [0, 0, 0, 0], [1, 1, rows_out, qkv_dim], memory_config=qkv_mem)
        gate = ttnn.slice(
            qg, [0, 0, 0, qkv_dim], [1, 1, rows_out, qkv_dim + gate_dim], memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        qg.deallocate(True)
        return xqkv, gate
    return apply_qkv_projection(hidden_states, weights, memory_config=qkv_memory_config), None


def split_qkv_heads_decode(xqkv, config):
    if xqkv.memory_config().buffer_type == ttnn.BufferType.DRAM:
        xqkv = ttnn.to_memory_config(xqkv, ttnn.L1_MEMORY_CONFIG)
    return ttnn.experimental.nlp_create_qkv_heads_decode(
        xqkv,
        num_heads=config.num_attention_heads,
        num_kv_heads=config.num_key_value_heads,
        memory_config=ttnn.L1_HEIGHT_SHARDED_MEMORY_CONFIG,
    )


def split_qkv_heads_prefill(xqkv, config, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    return ttnn.experimental.nlp_create_qkv_heads(
        xqkv,
        num_heads=config.num_attention_heads,
        num_kv_heads=config.num_key_value_heads,
        transpose_k_heads=False,
        memory_config=memory_config,
    )


def apply_per_head_norm(tensor, weight, eps, with_scale=True, memory_config=None, compute_kernel_config=None):
    shape = tensor.shape
    flat = ttnn.reshape(tensor, (1, 1, shape[1] * shape[2], shape[3]))
    normed = ttnn.rms_norm(
        flat,
        weight=weight if with_scale else None,
        epsilon=eps,
        memory_config=memory_config,
        compute_kernel_config=compute_kernel_config,
    )
    return ttnn.reshape(normed, shape)


def apply_rope(tensor, cos, sin, memory_config=None):
    return ttnn.experimental.rotary_embedding(tensor, cos, sin, None, memory_config=memory_config)


def concat_heads(tensor, is_decode_mode, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    if is_decode_mode:
        tensor = ttnn.transpose(tensor, 1, 2)
    return ttnn.experimental.nlp_concat_heads(tensor, memory_config=memory_config)


def apply_output_projection(
    tensor,
    weights,
    normalized_hidden_states,
    *,
    gate=None,
    is_decode: bool = False,
    decode_rows: int | None = None,
):
    if gate is None:
        gate = _attn_linear(normalized_hidden_states, weights.gate_proj)
    gated = ttnn.multiply(tensor, gate, input_tensor_b_activations=[ttnn.UnaryOpType.SIGMOID])
    tensor.deallocate(True)
    gate.deallocate(True)
    if weights.stream_o_proj is not None:
        m_dim = int(gated.shape[2])
        if is_decode and m_dim <= ttnn.TILE_SIZE:
            rows = int(decode_rows) if decode_rows is not None else m_dim
            output = weights.stream_o_proj(gated, rows=rows, x_first=True)
        else:
            o_w = weights.unstream_o_proj()
            output = _attn_linear(gated, o_w)
            o_w.deallocate(True)
    else:
        output = _attn_linear(gated, weights.o_proj)
    gated.deallocate(True)
    return output
