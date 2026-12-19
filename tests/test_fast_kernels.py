# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for standalone Blackhole p150a DRAM-streaming decode kernels (v4b)."""

from __future__ import annotations

import pytest
import torch
import ttnn

from muse_glimmer.tt.fast import (
    FastHead,
    Preset,
    StreamDecodeMatmul,
    StreamUnstreamer,
    choose_head_preset,
    choose_preset_for_shape,
    head_weight_torch,
    pad_vocab_for_stream,
    stream_weight_torch,
)
from muse_glimmer.utils.pcc import comp_pcc


@pytest.fixture(scope="module")
def mesh_device():
    dev = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), trace_region_size=64_000_000)
    yield dev
    ttnn.close_mesh_device(dev)


@pytest.mark.parametrize("rows", [1, 16])
@pytest.mark.parametrize("dtype", [ttnn.bfloat8_b, ttnn.bfloat4_b], ids=["bfp8", "bfp4"])
def test_stream_decode_matmul_standard_and_glu(mesh_device, rows, dtype):
    torch.manual_seed(42)
    k_dim, n_dim = 512, 1024
    x_valid = torch.randn(rows, k_dim, dtype=torch.bfloat16) * 0.5
    x_pad = torch.nn.functional.pad(x_valid, (0, 0, 0, 32 - rows))
    x_tt = ttnn.from_torch(
        x_pad.reshape(1, 1, 32, k_dim),
        device=mesh_device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    # 1) Standard matmul + trace safety + pad_zero
    w = torch.randn(k_dim, n_dim, dtype=torch.bfloat16) * 0.1
    preset = choose_preset_for_shape(k_dim, n_dim, glu=False)
    w_stream_tt = ttnn.from_torch(
        stream_weight_torch(w, preset),
        device=mesh_device,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    op = StreamDecodeMatmul(mesh_device, w_stream_tt, preset, pad_zero=True)
    print(f"  [std {dtype.name} rows={rows}] calling op...", flush=True)
    y_tt = op(x_tt, rows=rows)
    y = ttnn.to_torch(y_tt)[0, 0].float()
    print(f"  [std {dtype.name} rows={rows}] op done, unstreaming...", flush=True)

    # Exact quantized weight reference via unstream
    unstream = StreamUnstreamer(mesh_device, w_stream_tt, preset)
    w_std_tt = unstream()
    w_q = ttnn.to_torch(w_std_tt)[0, 0].float()
    ref = x_valid.float() @ w_q
    ok, pcc = comp_pcc(ref, y[:rows], 0.999)
    print(f"  [std {dtype.name} rows={rows}] PCC={pcc:.6f}", flush=True)
    assert ok, f"StreamDecodeMatmul standard PCC={pcc:.6f}"
    assert torch.all(y[rows:] == 0.0), "pad_zero must zero rows >= rows"

    # Verify bit-exact unstream vs direct ttnn.from_torch
    w_direct_tt = ttnn.from_torch(
        w.reshape(1, 1, k_dim, n_dim),
        device=mesh_device,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    assert torch.equal(ttnn.to_torch(w_std_tt), ttnn.to_torch(w_direct_tt)), "unstream must be bit-exact"

    # 2) Fused GLU (SwiGLU) matmul + unstream split
    w_up = torch.randn(k_dim, n_dim, dtype=torch.bfloat16) * 0.1
    glu_preset = choose_preset_for_shape(k_dim, n_dim, glu=True)
    w_glu_tt = ttnn.from_torch(
        stream_weight_torch(w, glu_preset, w3=w_up),
        device=mesh_device,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    glu_op = StreamDecodeMatmul(mesh_device, w_glu_tt, glu_preset, pad_zero=True)
    print(f"  [glu {dtype.name} rows={rows}] calling glu_op...", flush=True)
    y_glu_tt = glu_op(x_tt, rows=rows)
    y_glu = ttnn.to_torch(y_glu_tt)[0, 0].float()

    unstream_glu = StreamUnstreamer(mesh_device, w_glu_tt, glu_preset)
    wg_tt, wu_tt = unstream_glu()
    wg_q = ttnn.to_torch(wg_tt)[0, 0].float()
    wu_q = ttnn.to_torch(wu_tt)[0, 0].float()
    ref_glu = torch.nn.functional.silu(x_valid.float() @ wg_q) * (x_valid.float() @ wu_q)
    ok_g, pcc_g = comp_pcc(ref_glu, y_glu[:rows], 0.999)
    print(f"  [glu {dtype.name} rows={rows}] PCC={pcc_g:.6f}", flush=True)
    assert ok_g, f"StreamDecodeMatmul GLU PCC={pcc_g:.6f}"
    assert torch.all(y_glu[rows:] == 0.0), "GLU pad_zero must zero rows >= rows"

    # Verify trace capture + replay matches eager output identically
    print(f"  [glu {dtype.name} rows={rows}] tracing...", flush=True)
    out_buf = ttnn.clone(y_glu_tt, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    glu_op(x_tt, rows=rows, out=out_buf)
    ttnn.synchronize_device(mesh_device)
    tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    glu_op(x_tt, rows=rows, out=out_buf)
    ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
    ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
    traced = ttnn.to_torch(out_buf)[0, 0].float()
    ttnn.release_trace(mesh_device, tid)
    assert torch.equal(y_glu, traced), "Traced StreamDecodeMatmul must match eager bit-for-bit"

    for t in (x_tt, w_stream_tt, y_tt, w_std_tt, w_direct_tt, w_glu_tt, y_glu_tt, wg_tt, wu_tt, out_buf):
        ttnn.deallocate(t)


@pytest.mark.parametrize("rows", [1, 16])
@pytest.mark.parametrize("dtype", [ttnn.bfloat8_b, ttnn.bfloat4_b], ids=["bfp8", "bfp4"])
def test_fast_head_softcap_and_argmax(mesh_device, rows, dtype):
    torch.manual_seed(7)
    k_dim = 512
    vocab_size = 320  # unaligned to 256 -> padded to 512
    mult = 0.19611613513818404
    cap = 20.0

    x_valid = torch.randn(rows, k_dim, dtype=torch.bfloat16) * 0.8
    x_pad = torch.nn.functional.pad(x_valid, (0, 0, 0, 32 - rows))
    w_vh = torch.randn(vocab_size, k_dim, dtype=torch.bfloat16) * 0.25

    preset = choose_head_preset(k_dim, vocab_size, dtype)
    w_stream_tt = ttnn.from_torch(
        head_weight_torch(w_vh, preset),
        device=mesh_device,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    x_tt = ttnn.from_torch(
        x_pad.reshape(1, 1, 32, k_dim),
        device=mesh_device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    head = FastHead(
        mesh_device,
        w_stream_tt,
        preset,
        vocab_size=vocab_size,
        output_multiplier=mult,
        logit_softcap=cap,
    )

    # Reference from exact quantized weight
    unstream = StreamUnstreamer(mesh_device, w_stream_tt, preset)
    w_q_tt = unstream()
    w_q = ttnn.to_torch(w_q_tt)[0, 0, :, :vocab_size].float()
    ref_logits = cap * torch.tanh((x_valid.float() @ w_q) * (mult / cap))
    ref_ids = ref_logits.argmax(dim=-1)

    # 1) argmax_only (zero logit DRAM write)
    ids_tt = ttnn.from_torch(
        torch.zeros(1, 1, 1, 32, dtype=torch.int32),
        device=mesh_device,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    head.argmax_only(x_tt, ids_tt, rows=rows)
    got_ids = ttnn.to_torch(ids_tt).reshape(-1)[:rows].to(torch.int64)
    assert torch.equal(got_ids, ref_ids), f"FastHead argmax_only mismatch: {got_ids} vs {ref_ids}"

    # 2) BF16 logits (DFlash2 mode) + padding check
    lg_bf16_tt = head.logits(x_tt, rows=rows, out_dtype=ttnn.bfloat16, pad_zero=True)
    lg_bf16 = ttnn.to_torch(lg_bf16_tt)[0, 0].float()
    ok, pcc = comp_pcc(ref_logits, lg_bf16[:rows, :vocab_size], 0.999)
    assert ok, f"FastHead BF16 logits PCC={pcc:.6f}"
    assert torch.allclose(lg_bf16[:rows, vocab_size:], torch.full((rows, pad_vocab_for_stream(vocab_size) - vocab_size), -cap))
    assert torch.all(lg_bf16[rows:] == 0.0)

    # 3) FP32 logits + fused argmax + trace replay
    ids_traced_tt = ttnn.from_torch(
        torch.zeros(1, 1, 1, 32, dtype=torch.int32),
        device=mesh_device,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    head.argmax_only(x_tt, ids_traced_tt, rows=rows)
    ttnn.synchronize_device(mesh_device)
    tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    head.argmax_only(x_tt, ids_traced_tt, rows=rows)
    ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
    ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
    traced_ids = ttnn.to_torch(ids_traced_tt).reshape(-1)[:rows].to(torch.int64)
    ttnn.release_trace(mesh_device, tid)
    assert torch.equal(traced_ids, ref_ids), "Traced FastHead argmax mismatch"

    for t in (w_stream_tt, x_tt, w_q_tt, ids_tt, lg_bf16_tt, ids_traced_tt):
        ttnn.deallocate(t)


def test_packed_kv_update_bfp8_cross_page(mesh_device):
    """Verify native 64B-aligned BFP8 packed_kv_update across a 64-token page boundary."""
    from muse_glimmer.tt.attention.packed_cache import packed_kv_update

    torch.manual_seed(11)
    num_pages, heads, page_size, head_dim = 4, 2, 64, 128
    k_cache_ref = torch.randn(num_pages, heads, page_size, head_dim, dtype=torch.bfloat16) * 0.5
    v_cache_ref = torch.randn(num_pages, heads, page_size, head_dim, dtype=torch.bfloat16) * 0.5
    k_cache = ttnn.from_torch(
        k_cache_ref, device=mesh_device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    v_cache = ttnn.from_torch(
        v_cache_ref, device=mesh_device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    k_before = ttnn.to_torch(k_cache).float()
    v_before = ttnn.to_torch(v_cache).float()

    # Cross page 0 -> page 1 boundary (positions 56..71, 16 tokens)
    start_pos, count = 56, 16
    k_new_ref = torch.randn(1, heads, count, head_dim, dtype=torch.bfloat16) * 0.8
    v_new_ref = torch.randn(1, heads, count, head_dim, dtype=torch.bfloat16) * 0.8
    k_new = ttnn.from_torch(
        k_new_ref, device=mesh_device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    v_new = ttnn.from_torch(
        v_new_ref, device=mesh_device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    positions = torch.zeros(1, 32, dtype=torch.int32)
    positions[0, :count] = torch.arange(start_pos, start_pos + count, dtype=torch.int32)
    pos_tt = ttnn.from_torch(
        positions, device=mesh_device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    packed_kv_update(k_cache, v_cache, k_new, v_new, pos_tt, count=count)
    k_after = ttnn.to_torch(k_cache).float()
    v_after = ttnn.to_torch(v_cache).float()

    k_exp = k_before.clone()
    v_exp = v_before.clone()
    for i in range(count):
        pos = start_pos + i
        k_exp[pos // page_size, :, pos % page_size, :] = k_new_ref[0, :, i, :].float()
        v_exp[pos // page_size, :, pos % page_size, :] = v_new_ref[0, :, i, :].float()

    ok_k, pcc_k = comp_pcc(k_exp, k_after, 0.9999)
    ok_v, pcc_v = comp_pcc(v_exp, v_after, 0.9999)
    assert ok_k and ok_v, f"BFP8 packed_kv_update PCC too low: K={pcc_k:.6f}, V={pcc_v:.6f}"
    for t in (k_cache, v_cache, k_new, v_new, pos_tt):
        ttnn.deallocate(t)
