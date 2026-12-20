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


def test_fast_rmsnorm_standalone_and_fused(mesh_device):
    """Verify 8-core bank-striped FastRMSNormOp (standalone and fused PostNorm+Add+PreNorm) + trace."""
    from muse_glimmer.tt.fast import FastRMSNormOp

    torch.manual_seed(29)
    H = 6656
    eps1, eps2 = 1e-5, 1e-5
    sub = torch.randn(1, 1, 32, H, dtype=torch.bfloat16) * 2.5
    x = torch.randn(1, 1, 32, H, dtype=torch.bfloat16) * 1.5
    w1 = (torch.randn(1, 1, 1, H, dtype=torch.bfloat16) * 0.2 + 1.0).contiguous()
    w2 = (torch.randn(1, 1, 1, H, dtype=torch.bfloat16) * 0.2 + 1.0).contiguous()

    def ref_rms(t, w, eps):
        tf = t.float()
        return tf * torch.rsqrt(tf.pow(2).mean(dim=-1, keepdim=True) + eps) * w.float()

    ref_standalone = ref_rms(sub, w1, eps1)
    ref_xnew = x.float() + ref_standalone
    ref_next = ref_rms(ref_xnew, w2, eps2)

    sub_tt = ttnn.from_torch(sub, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    x_tt = ttnn.from_torch(x, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    w1_tt = ttnn.from_torch(w1, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    w2_tt = ttnn.from_torch(w2, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    op_standalone = FastRMSNormOp(mesh_device, H, eps1, fused=False)
    out_std_tt = op_standalone(sub_tt, w1_tt)
    out_std = ttnn.to_torch(out_std_tt).float()
    ok_s, pcc_s = comp_pcc(ref_standalone, out_std, 0.9999)
    assert ok_s, f"FastRMSNormOp standalone PCC={pcc_s:.6f}"

    op_fused = FastRMSNormOp(mesh_device, H, eps1, eps2, fused=True)
    out_x_tt, out_n_tt = op_fused(sub_tt, w1_tt, x=x_tt, w2=w2_tt)
    out_x = ttnn.to_torch(out_x_tt).float()
    out_n = ttnn.to_torch(out_n_tt).float()
    ok_x, pcc_x = comp_pcc(ref_xnew, out_x, 0.9999)
    ok_n, pcc_n = comp_pcc(ref_next, out_n, 0.9999)
    assert ok_x and ok_n, f"FastRMSNormOp fused PCC too low: x={pcc_x:.6f}, norm={pcc_n:.6f}"

    # Verify Metal trace capture & replay
    ttnn.synchronize_device(mesh_device)
    tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    op_fused(sub_tt, w1_tt, x=x_tt, w2=w2_tt, out_x=out_x_tt, out_norm=out_n_tt)
    ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
    ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
    traced_x = ttnn.to_torch(out_x_tt).float()
    traced_n = ttnn.to_torch(out_n_tt).float()
    ttnn.release_trace(mesh_device, tid)
    assert torch.equal(traced_x, out_x) and torch.equal(traced_n, out_n), "Traced FastRMSNormOp mismatch"

    for t in (sub_tt, x_tt, w1_tt, w2_tt, out_std_tt, out_x_tt, out_n_tt):
        ttnn.deallocate(t)


def test_ring_buffered_swa_kv_prefill_and_decode(mesh_device):
    """Verify ring-buffered SWA KV cache across wrap boundary (> ring_pages*64) in prefill and decode."""
    from types import SimpleNamespace
    from muse_glimmer.tt.attention.kv_cache import PAGE_BLOCK_SIZE, init_kv_cache, swa_ring_page_count
    from muse_glimmer.tt.attention.packed_cache import packed_kv_update

    torch.manual_seed(37)
    # Use small sliding_window=128, min_chunk=128 -> ring_pages=4 (256 slots), max_seq_len=512 (wraps 2x!)
    window = 128
    max_seq = 512
    chunk = 128
    ring_pages = swa_ring_page_count(window, max_seq, min_chunk_tokens=chunk)
    assert ring_pages == 4, f"Expected ring_pages=4, got {ring_pages}"
    n_q, n_kv, hd = 16, 2, 128
    cfg = SimpleNamespace(num_key_value_heads=n_kv, head_dim=hd)
    k_cache, v_cache = init_kv_cache(mesh_device, cfg, max_seq, ttnn.bfloat16, num_pages=ring_pages)
    total_pages = max_seq // PAGE_BLOCK_SIZE
    swa_pt_1d = torch.arange(total_pages, dtype=torch.int32) % ring_pages
    pt_tt = ttnn.from_torch(swa_pt_1d.reshape(1, -1), device=mesh_device, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    dec_pt_tt = ttnn.from_torch(swa_pt_1d.reshape(1, -1).repeat(32, 1), device=mesh_device, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    cs_tt = ttnn.from_torch(torch.zeros(1, dtype=torch.int32), device=mesh_device, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    q_all = torch.randn(1, n_q, 384, hd, dtype=torch.bfloat16) * 0.5
    k_all = torch.randn(1, n_kv, 384, hd, dtype=torch.bfloat16) * 0.5
    v_all = torch.randn(1, n_kv, 384, hd, dtype=torch.bfloat16) * 0.5
    scale = 1.0 / (hd ** 0.5)

    # Prefill 3 chunks of 128 tokens (0..128, 128..256, 256..384 — chunk 2 wraps physical pages 0..1!)
    outs = []
    for c_start in (0, 128, 256):
        qc = ttnn.from_torch(q_all[:, :, c_start : c_start + chunk], device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        kc = ttnn.from_torch(k_all[:, :, c_start : c_start + chunk], device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        vc = ttnn.from_torch(v_all[:, :, c_start : c_start + chunk], device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        fp = c_start // PAGE_BLOCK_SIZE
        pc_cnt = chunk // PAGE_BLOCK_SIZE
        cpt = ttnn.slice(pt_tt, [0, fp], [1, fp + pc_cnt])
        ttnn.experimental.paged_fill_cache(k_cache, kc, cpt, batch_idx=0)
        ttnn.experimental.paged_fill_cache(v_cache, vc, cpt, batch_idx=0)
        ttnn.deallocate(cpt)
        if c_start == 0:
            out_tt = ttnn.transformer.scaled_dot_product_attention(
                qc, kc, vc, is_causal=True, scale=scale, sliding_window_size=window
            )
        else:
            cs_host = ttnn.from_torch(torch.tensor([c_start], dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)
            ttnn.copy_host_to_device_tensor(cs_host, cs_tt)
            ttnn.synchronize_device(mesh_device)
            pcfg = ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=mesh_device.compute_with_storage_grid_size(),
                q_chunk_size=64,
                k_chunk_size=64,
                exp_approx_mode=False,
            )
            out_tt = ttnn.transformer.chunked_scaled_dot_product_attention(
                qc,
                k_cache,
                v_cache,
                pt_tt,
                chunk_start_idx_tensor=cs_tt,
                scale=scale,
                sliding_window_size=window,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                program_config=pcfg,
            )
        outs.append(ttnn.to_torch(out_tt).float())
        for t in (qc, kc, vc, out_tt):
            ttnn.deallocate(t)

    # PyTorch reference for chunk 2 (positions 256..383, wrapped across ring boundary!)
    k_rep = k_all.repeat_interleave(n_q // n_kv, dim=1).float()
    v_rep = v_all.repeat_interleave(n_q // n_kv, dim=1).float()
    q_c2 = q_all[:, :, 256:384].float()
    scores = torch.matmul(q_c2, k_rep.transpose(-2, -1)) * scale
    q_pos = torch.arange(256, 384).unsqueeze(1)
    k_pos = torch.arange(0, 384).unsqueeze(0)
    mask = (k_pos <= q_pos) & (k_pos > q_pos - window)
    scores = scores.masked_fill(~mask, -1e9)
    ref_c2 = torch.matmul(torch.softmax(scores, dim=-1), v_rep)
    ok_pre, pcc_pre = comp_pcc(ref_c2, outs[2], 0.999)
    assert ok_pre, f"Ring-buffered chunked SWA prefill PCC={pcc_pre:.6f}"

    # Decode 16 tokens at positions 384..399 (physical page 6 % 4 = 2) using packed_kv_update(..., ring_pages=4)
    q_dec = torch.randn(1, n_q, 16, hd, dtype=torch.bfloat16) * 0.5
    k_dec = torch.randn(1, n_kv, 16, hd, dtype=torch.bfloat16) * 0.5
    v_dec = torch.randn(1, n_kv, 16, hd, dtype=torch.bfloat16) * 0.5
    pos = torch.zeros(1, 32, dtype=torch.int32)
    pos[0, :16] = torch.arange(384, 400, dtype=torch.int32)
    cur_pos = torch.full((32,), -1, dtype=torch.int32)
    cur_pos[:16] = torch.arange(384, 400, dtype=torch.int32)
    pos_tt = ttnn.from_torch(pos, device=mesh_device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    cur_tt = ttnn.from_torch(cur_pos, device=mesh_device, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    kd_tt = ttnn.from_torch(k_dec, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    vd_tt = ttnn.from_torch(v_dec, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    packed_kv_update(k_cache, v_cache, kd_tt, vd_tt, pos_tt, count=16, ring_pages=ring_pages)

    q_pad = torch.nn.functional.pad(q_dec, (0, 0, 0, 16))  # [1, n_q, 32, hd]
    qd_tt = ttnn.from_torch(q_pad.permute(0, 2, 1, 3).contiguous(), device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    dec_pc = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=mesh_device.compute_with_storage_grid_size(),
        q_chunk_size=32,
        k_chunk_size=64,
        exp_approx_mode=False,
        max_cores_per_head_batch=16,
    )
    dec_out_tt = ttnn.transformer.paged_scaled_dot_product_attention_decode(
        qd_tt, k_cache, v_cache, dec_pt_tt, cur_pos_tensor=cur_tt, scale=scale, sliding_window_size=window,
        memory_config=ttnn.DRAM_MEMORY_CONFIG, program_config=dec_pc,
    )
    dec_out = ttnn.to_torch(dec_out_tt)[0, :16].permute(1, 0, 2).unsqueeze(0).float()

    k_tot = torch.cat([k_all, k_dec], dim=2).repeat_interleave(n_q // n_kv, dim=1).float()
    v_tot = torch.cat([v_all, v_dec], dim=2).repeat_interleave(n_q // n_kv, dim=1).float()
    sd = torch.matmul(q_dec.float(), k_tot.transpose(-2, -1)) * scale
    qp = torch.arange(384, 400).unsqueeze(1)
    kp = torch.arange(0, 400).unsqueeze(0)
    md = (kp <= qp) & (kp > qp - window)
    ref_dec = torch.matmul(torch.softmax(sd.masked_fill(~md, -1e9), dim=-1), v_tot)
    ok_dec, pcc_dec = comp_pcc(ref_dec, dec_out, 0.999)
    assert ok_dec, f"Ring-buffered SWA decode PCC={pcc_dec:.6f}"

    for t in (k_cache, v_cache, pt_tt, dec_pt_tt, cs_tt, pos_tt, cur_tt, kd_tt, vd_tt, qd_tt, dec_out_tt):
        ttnn.deallocate(t)


def test_stream_attention_qkv_gate_and_o_proj(mesh_device):
    """Verify fused wqkv_gate (6656->8704) and o_proj (4096->6656) streaming + unstreaming."""
    from muse_glimmer.tt.fast import PRESETS, StreamDecodeMatmul, StreamUnstreamer, stream_weight_torch

    torch.manual_seed(43)
    for k_dim, n_dim, preset_name in [(6656, 8704, "attn_qkv_gate"), (4096, 6656, "attn_out")]:
        preset = PRESETS[preset_name]
        x = torch.randn(1, 1, 16, k_dim, dtype=torch.bfloat16) * 0.5
        w = torch.randn(k_dim, n_dim, dtype=torch.bfloat16) * 0.1
        w_stream = stream_weight_torch(w, preset)
        w_tt = ttnn.from_torch(
            w_stream, device=mesh_device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        unstreamer = StreamUnstreamer(mesh_device, w_tt, preset)
        w_std_tt = unstreamer()
        w_std = ttnn.to_torch(w_std_tt)[0, 0].float()
        ref = x[0, 0].float() @ w_std

        x_pad = torch.nn.functional.pad(x, (0, 0, 0, 16))
        x_tt = ttnn.from_torch(
            x_pad, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        op = StreamDecodeMatmul(mesh_device, w_tt, preset, math_fidelity=ttnn.MathFidelity.HiFi2, pad_zero=True)
        out_tt = op(x_tt, rows=16, x_first=True)
        out = ttnn.to_torch(out_tt)[0, 0, :16].float()
        ok, pcc = comp_pcc(ref, out, 0.9999)
        assert ok, f"{preset_name} stream PCC={pcc:.6f}"
        for t in (w_tt, w_std_tt, x_tt, out_tt):
            ttnn.deallocate(t)


def test_fast_rmsnorm_add_prenorm_hifi4_outliers(mesh_device):
    """Verify FastRMSNormOp fused=2 (Add+PreNorm) HiFi4+FP32 with DFlash2 5e3 outlier channels + trace."""
    from muse_glimmer.tt.fast import FastRMSNormOp

    torch.manual_seed(61)
    h = 6656
    eps = 1e-5
    sub = torch.randn(1, 1, 32, h, dtype=torch.bfloat16) * 2.0
    x = torch.randn(1, 1, 32, h, dtype=torch.bfloat16) * 2.0
    # Inject DFlash2-style outlier channels (~5e3 magnitude)
    sub[..., [0, 31, 128, 1024, 4095, 6655]] = 4500.0
    x[..., [0, 31, 128, 1024, 4095, 6655]] = -1200.0
    w2 = (torch.randn(1, 1, 1, h, dtype=torch.bfloat16) * 0.25 + 1.0).contiguous()

    sub_tt = ttnn.from_torch(sub, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    x_tt = ttnn.from_torch(x, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    w2_tt = ttnn.from_torch(w2, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    op = FastRMSNormOp(mesh_device, h, eps, eps, fused=2, math_fidelity=ttnn.MathFidelity.HiFi4)
    ox_tt, on_tt = op(sub_tt, x=x_tt, w2=w2_tt)

    ref_x = (x.float() + sub.float())
    ref_n = ref_x * torch.rsqrt(ref_x.pow(2).mean(dim=-1, keepdim=True) + eps) * w2.float()
    ok_x, pcc_x = comp_pcc(ref_x, ttnn.to_torch(ox_tt).float(), 0.9999)
    ok_n, pcc_n = comp_pcc(ref_n, ttnn.to_torch(on_tt).float(), 0.9999)
    assert ok_x, f"FastRMSNorm fused=2 x PCC={pcc_x:.6f}"
    assert ok_n, f"FastRMSNorm fused=2 norm PCC={pcc_n:.6f}"

    # Trace replay check with fresh inputs
    ox_tr = ttnn.allocate_tensor_on_device(sub_tt.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device, ttnn.DRAM_MEMORY_CONFIG)
    on_tr = ttnn.allocate_tensor_on_device(sub_tt.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device, ttnn.DRAM_MEMORY_CONFIG)
    op(sub_tt, x=x_tt, w2=w2_tt, out_x=ox_tr, out_norm=on_tr)
    ttnn.synchronize_device(mesh_device)
    tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    op(sub_tt, x=x_tt, w2=w2_tt, out_x=ox_tr, out_norm=on_tr)
    ttnn.end_trace_capture(mesh_device, tid, cq_id=0)

    sub2 = torch.randn(1, 1, 32, h, dtype=torch.bfloat16) * 1.5
    sub2[..., [7, 512, 3333]] = -4800.0
    ttnn.copy_host_to_device_tensor(ttnn.from_torch(sub2, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), sub_tt)
    ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
    ttnn.release_trace(mesh_device, tid)

    ref_x2 = x.float() + sub2.float()
    ref_n2 = ref_x2 * torch.rsqrt(ref_x2.pow(2).mean(dim=-1, keepdim=True) + eps) * w2.float()
    ok_n2, pcc_n2 = comp_pcc(ref_n2, ttnn.to_torch(on_tr).float(), 0.9999)
    assert ok_n2, f"FastRMSNorm fused=2 trace PCC={pcc_n2:.6f}"

    for t in (sub_tt, x_tt, w2_tt, ox_tt, on_tt, ox_tr, on_tr):
        ttnn.deallocate(t)


def test_fixed_kv_update_batched_and_masked(mesh_device):
    """Verify batched DFlash2 fixed_kv_update across tile boundaries, masked -1 slots, and trace replay."""
    from muse_glimmer.tt.dflash2.fixed_kv_update import fixed_kv_update

    torch.manual_seed(62)
    heads, cap, hd, block = 8, 256, 128, 16
    k_init = torch.randn(1, heads, cap, hd, dtype=torch.bfloat16) * 0.25
    v_init = torch.randn(1, heads, cap, hd, dtype=torch.bfloat16) * 0.25
    k_cache = ttnn.from_torch(k_init, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    v_cache = ttnn.from_torch(v_init, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    k_new = torch.randn(1, heads, block, hd, dtype=torch.bfloat16) * 1.5
    v_new = torch.randn(1, heads, block, hd, dtype=torch.bfloat16) * 1.5
    k_tt = ttnn.from_torch(k_new, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG)
    v_tt = ttnn.from_torch(v_new, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG)

    # Cross-tile write: rows 24..39 (straddles tile 0 -> tile 1)
    pos = torch.arange(24, 24 + block, dtype=torch.int32).reshape(1, block)
    pos_tt = ttnn.from_torch(pos, device=mesh_device, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    fixed_kv_update(k_cache, v_cache, k_tt, v_tt, pos_tt, block=block)

    k_exp = k_init.clone()
    v_exp = v_init.clone()
    k_exp[:, :, 24 : 24 + block, :] = k_new
    v_exp[:, :, 24 : 24 + block, :] = v_new
    assert torch.equal(ttnn.to_torch(k_cache), k_exp), "fixed_kv_update K mismatch on cross-tile write"
    assert torch.equal(ttnn.to_torch(v_cache), v_exp), "fixed_kv_update V mismatch on cross-tile write"

    # Trace replay with masked -1 slots (commit only 5 rows at 61..65, straddling tile 1 -> tile 2)
    tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    fixed_kv_update(k_cache, v_cache, k_tt, v_tt, pos_tt, block=block)
    ttnn.end_trace_capture(mesh_device, tid, cq_id=0)

    k_new2 = torch.randn(1, heads, block, hd, dtype=torch.bfloat16) * 2.0
    v_new2 = torch.randn(1, heads, block, hd, dtype=torch.bfloat16) * 2.0
    pos2 = torch.full((1, block), -1, dtype=torch.int32)
    pos2[0, :5] = torch.arange(61, 66, dtype=torch.int32)
    ttnn.copy_host_to_device_tensor(ttnn.from_torch(k_new2, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), k_tt)
    ttnn.copy_host_to_device_tensor(ttnn.from_torch(v_new2, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), v_tt)
    ttnn.copy_host_to_device_tensor(ttnn.from_torch(pos2, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT), pos_tt)
    ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
    ttnn.release_trace(mesh_device, tid)

    k_exp[:, :, 61:66, :] = k_new2[:, :, :5, :]
    v_exp[:, :, 61:66, :] = v_new2[:, :, :5, :]
    assert torch.equal(ttnn.to_torch(k_cache), k_exp), "fixed_kv_update K mismatch on masked trace replay"
    assert torch.equal(ttnn.to_torch(v_cache), v_exp), "fixed_kv_update V mismatch on masked trace replay"

    for t in (k_cache, v_cache, k_tt, v_tt, pos_tt):
        ttnn.deallocate(t)


def test_packed_kv_update_k8v4_and_sdpa(mesh_device):
    """Verify k8v4 (BFP8 K, BFP4 V) packed_kv_update across page boundary + paged SDPA decode & chunked prefill."""
    from types import SimpleNamespace
    from muse_glimmer.tt.attention.kv_cache import PAGE_BLOCK_SIZE, init_kv_cache
    from muse_glimmer.tt.attention.packed_cache import packed_kv_update

    torch.manual_seed(63)
    n_q, n_kv, hd = 8, 2, 128
    max_seq = 512
    cfg = SimpleNamespace(num_key_value_heads=n_kv, head_dim=hd)
    k_cache, v_cache = init_kv_cache(mesh_device, cfg, max_seq, (ttnn.bfloat8_b, ttnn.bfloat4_b))
    assert k_cache.dtype == ttnn.bfloat8_b and v_cache.dtype == ttnn.bfloat4_b

    # Prefill first 64 tokens via paged_fill_cache
    q0 = torch.randn(1, n_q, 64, hd, dtype=torch.bfloat16) * 0.5
    k0 = torch.randn(1, n_kv, 64, hd, dtype=torch.bfloat16) * 0.5
    v0 = torch.randn(1, n_kv, 64, hd, dtype=torch.bfloat16) * 0.5
    pt_ids = torch.arange(max_seq // PAGE_BLOCK_SIZE, dtype=torch.int32).reshape(1, -1)
    pt_tt = ttnn.from_torch(pt_ids, device=mesh_device, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    dec_pt_tt = ttnn.from_torch(pt_ids.repeat(32, 1), device=mesh_device, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    k0_tt = ttnn.from_torch(k0, device=mesh_device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    v0_tt = ttnn.from_torch(v0, device=mesh_device, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    pt0 = ttnn.slice(pt_tt, [0, 0], [1, 1])
    ttnn.experimental.paged_fill_cache(k_cache, k0_tt, pt0, batch_idx=0)
    ttnn.experimental.paged_fill_cache(v_cache, v0_tt, pt0, batch_idx=0)
    ttnn.deallocate(pt0)

    # Chunk 1 (positions 64..127) via chunked_scaled_dot_product_attention with BFP8 K / BFP4 V
    q1 = torch.randn(1, n_q, 64, hd, dtype=torch.bfloat16) * 0.5
    k1 = torch.randn(1, n_kv, 64, hd, dtype=torch.bfloat16) * 0.5
    v1 = torch.randn(1, n_kv, 64, hd, dtype=torch.bfloat16) * 0.5
    q1_tt = ttnn.from_torch(q1, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    k1_tt = ttnn.from_torch(k1, device=mesh_device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    v1_tt = ttnn.from_torch(v1, device=mesh_device, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    pt1 = ttnn.slice(pt_tt, [0, 1], [1, 2])
    ttnn.experimental.paged_fill_cache(k_cache, k1_tt, pt1, batch_idx=0)
    ttnn.experimental.paged_fill_cache(v_cache, v1_tt, pt1, batch_idx=0)
    ttnn.deallocate(pt1)
    scale = hd**-0.5
    cs_tt = ttnn.from_torch(torch.tensor([64], dtype=torch.int32), device=mesh_device, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    pre_pc = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=mesh_device.compute_with_storage_grid_size(),
        q_chunk_size=64,
        k_chunk_size=64,
        exp_approx_mode=False,
    )
    pre_out_tt = ttnn.transformer.chunked_scaled_dot_product_attention(
        q1_tt, k_cache, v_cache, pt_tt, chunk_start_idx_tensor=cs_tt, scale=scale,
        memory_config=ttnn.DRAM_MEMORY_CONFIG, program_config=pre_pc,
    )
    k_all_ref = torch.cat([k0, k1], dim=2).repeat_interleave(n_q // n_kv, dim=1).float()
    v_all_ref = torch.cat([v0, v1], dim=2).repeat_interleave(n_q // n_kv, dim=1).float()
    s_pre = torch.matmul(q1.float(), k_all_ref.transpose(-2, -1)) * scale
    qp = torch.arange(64, 128).unsqueeze(1)
    kp = torch.arange(0, 128).unsqueeze(0)
    ref_pre = torch.matmul(torch.softmax(s_pre.masked_fill(kp > qp, -1e9), dim=-1), v_all_ref)
    ok_pre, pcc_pre = comp_pcc(ref_pre, ttnn.to_torch(pre_out_tt).float(), 0.96)
    assert ok_pre, f"k8v4 chunked SDPA prefill PCC={pcc_pre:.6f}"

    # Write 8 tokens across page boundary (positions 124..131, straddling page 1 -> page 2)
    kd = torch.randn(1, n_kv, 8, hd, dtype=torch.bfloat16) * 0.5
    vd = torch.randn(1, n_kv, 8, hd, dtype=torch.bfloat16) * 0.5
    kd_tt = ttnn.from_torch(kd, device=mesh_device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    vd_tt = ttnn.from_torch(vd, device=mesh_device, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    kd_q = ttnn.to_torch(kd_tt).float()
    vd_q = ttnn.to_torch(vd_tt).float()
    pos = torch.zeros(1, 32, dtype=torch.int32)
    pos[0, :8] = torch.arange(124, 132, dtype=torch.int32)
    pos_tt = ttnn.from_torch(pos, device=mesh_device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    packed_kv_update(k_cache, v_cache, kd_tt, vd_tt, pos_tt, count=8)

    k_rb = ttnn.to_torch(k_cache).float()
    v_rb = ttnn.to_torch(v_cache).float()
    k_written = torch.cat([k_rb[1, :, 60:64, :], k_rb[2, :, 0:4, :]], dim=1).unsqueeze(0)
    v_written = torch.cat([v_rb[1, :, 60:64, :], v_rb[2, :, 0:4, :]], dim=1).unsqueeze(0)
    assert torch.allclose(k_written, kd_q, atol=1e-3, rtol=1e-3), "k8v4 K cross-page packed_kv_update mismatch"
    assert torch.allclose(v_written, vd_q, atol=1e-3, rtol=1e-3), "k8v4 V (BFP4) cross-page packed_kv_update mismatch"

    # Verify paged_scaled_dot_product_attention_decode over the k8v4 cache at positions 124..131
    qd = torch.randn(1, n_q, 8, hd, dtype=torch.bfloat16) * 0.5
    qd_pad = torch.nn.functional.pad(qd, (0, 0, 0, 24)).permute(0, 2, 1, 3).contiguous()
    qd_tt = ttnn.from_torch(qd_pad, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    cur_pos = torch.full((32,), -1, dtype=torch.int32)
    cur_pos[:8] = torch.arange(124, 132, dtype=torch.int32)
    cur_tt = ttnn.from_torch(cur_pos, device=mesh_device, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    dec_pc = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=mesh_device.compute_with_storage_grid_size(),
        q_chunk_size=32,
        k_chunk_size=64,
        exp_approx_mode=False,
        max_cores_per_head_batch=16,
    )
    dec_out_tt = ttnn.transformer.paged_scaled_dot_product_attention_decode(
        qd_tt, k_cache, v_cache, dec_pt_tt, cur_pos_tensor=cur_tt, scale=scale,
        memory_config=ttnn.DRAM_MEMORY_CONFIG, program_config=dec_pc,
    )
    dec_out = ttnn.to_torch(dec_out_tt)[0, :8].permute(1, 0, 2).unsqueeze(0).float()

    k_tot = torch.cat([k0, k1[:, :, :60, :], kd], dim=2).repeat_interleave(n_q // n_kv, dim=1).float()
    v_tot = torch.cat([v0, v1[:, :, :60, :], vd], dim=2).repeat_interleave(n_q // n_kv, dim=1).float()
    sd = torch.matmul(qd.float(), k_tot.transpose(-2, -1)) * scale
    qpd = torch.arange(124, 132).unsqueeze(1)
    kpd = torch.arange(0, 132).unsqueeze(0)
    ref_dec = torch.matmul(torch.softmax(sd.masked_fill(kpd > qpd, -1e9), dim=-1), v_tot)
    ok_dec, pcc_dec = comp_pcc(ref_dec, dec_out, 0.96)
    assert ok_dec, f"k8v4 paged SDPA decode PCC={pcc_dec:.6f}"

    for t in (k_cache, v_cache, pt_tt, dec_pt_tt, k0_tt, v0_tt, q1_tt, k1_tt, v1_tt, cs_tt, pre_out_tt, kd_tt, vd_tt, pos_tt, qd_tt, cur_tt, dec_out_tt):
        ttnn.deallocate(t)
