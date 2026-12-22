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


@pytest.mark.parametrize("has_rope", [True, False], ids=["rope", "nope"])
@pytest.mark.parametrize("real_p", [1, 16], ids=["p1", "p16"])
def test_fast_attn_prep_and_concat_gate(mesh_device, has_rope, real_p):
    """Verify fused FastAttnPrepOp (QKV split + QK RMSNorm + RoPE + Q permute) and FastConcatGateOp + trace."""
    from muse_glimmer.tt.fast import FastAttnPrepOp, FastConcatGateOp

    torch.manual_seed(71 + real_p + (10 if has_rope else 0))
    hq, hkv, hd = 32, 2, 128
    eps = 1e-5
    q_dim = hq * hd
    kv_dim = hkv * hd
    qkv_dim = q_dim + 2 * kv_dim
    gate_dim = hq * hd

    qg = torch.randn(1, 1, 32, qkv_dim + gate_dim, dtype=torch.bfloat16) * 0.8
    angles = torch.randn(32, hd // 2, dtype=torch.float32)
    angles_full = torch.cat([angles, angles], dim=-1)
    cos = torch.cos(angles_full).to(torch.bfloat16).reshape(1, 1, 32, hd)
    sin = torch.sin(angles_full).to(torch.bfloat16).reshape(1, 1, 32, hd)

    qg_tt = ttnn.from_torch(qg, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    cos_tt = ttnn.from_torch(cos, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    sin_tt = ttnn.from_torch(sin, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    prep = FastAttnPrepOp(mesh_device, num_q_heads=hq, num_kv_heads=hkv, head_dim=hd, eps=eps, has_rope=has_rope)
    q_tt, k_tt, v_tt = prep(qg_tt, cos_tt if has_rope else None, sin_tt if has_rope else None, real_p=real_p)

    # PyTorch reference
    def rms_unweighted(x):
        xf = x.float()
        return xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)

    def apply_rope_ref(x, c, s):
        x1, x2 = x[..., : hd // 2], x[..., hd // 2 :]
        rot = torch.cat([-x2, x1], dim=-1)
        return x * c.float() + rot * s.float()

    q_ref = rms_unweighted(qg[:, :, :, :q_dim].reshape(1, 32, hq, hd).permute(0, 2, 1, 3))
    k_ref = rms_unweighted(qg[:, :, :, q_dim : q_dim + kv_dim].reshape(1, 32, hkv, hd).permute(0, 2, 1, 3))
    v_ref = qg[:, :, :, q_dim + kv_dim : qkv_dim].reshape(1, 32, hkv, hd).permute(0, 2, 1, 3).float()
    if has_rope:
        q_ref = apply_rope_ref(q_ref, cos, sin)
        k_ref = apply_rope_ref(k_ref, cos, sin)
    q_perm_ref = q_ref.permute(0, 2, 1, 3)[:, :real_p]  # [1, real_p, hq, hd]

    q_got = ttnn.to_torch(q_tt)[:, :real_p].float()
    k_got = ttnn.to_torch(k_tt).float()
    v_got = ttnn.to_torch(v_tt).float()
    ok_q, pcc_q = comp_pcc(q_perm_ref, q_got, 0.9999)
    ok_k, pcc_k = comp_pcc(k_ref, k_got, 0.9999)
    ok_v, pcc_v = comp_pcc(v_ref, v_got, 0.9999)
    assert ok_q, f"FastAttnPrepOp Q PCC={pcc_q:.6f}"
    assert ok_k, f"FastAttnPrepOp K PCC={pcc_k:.6f}"
    assert ok_v, f"FastAttnPrepOp V PCC={pcc_v:.6f}"

    # Verify FastConcatGateOp against sigmoid(gate) * sdpa_out
    sdpa_in = torch.randn(1, 32, hq, hd, dtype=torch.bfloat16) * 0.6
    sdpa_tt = ttnn.from_torch(sdpa_in, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    cg = FastConcatGateOp(mesh_device, num_q_heads=hq, head_dim=hd, qkv_dim=qkv_dim)
    gated_tt = cg(sdpa_tt, qg_tt, real_p=real_p)
    gated_got = ttnn.to_torch(gated_tt)[0, 0].float()

    gate_ref = qg[0, 0, :real_p, qkv_dim:].float()
    sdpa_concat_ref = sdpa_in[0, :real_p].reshape(real_p, gate_dim).float()
    gated_ref = sdpa_concat_ref * torch.sigmoid(gate_ref)
    ok_g, pcc_g = comp_pcc(gated_ref, gated_got[:real_p], 0.999)
    assert ok_g, f"FastConcatGateOp PCC={pcc_g:.6f}"
    assert torch.all(gated_got[real_p:] == 0.0), "FastConcatGateOp must zero padding rows >= real_p"

    # Metal trace capture & replay for both ops
    ttnn.synchronize_device(mesh_device)
    tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    q_tr, k_tr, v_tr = prep(qg_tt, cos_tt if has_rope else None, sin_tt if has_rope else None, real_p=real_p)
    g_tr = cg(sdpa_tt, qg_tt, real_p=real_p)
    ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
    ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
    ttnn.release_trace(mesh_device, tid)
    assert torch.equal(ttnn.to_torch(q_tr)[:, :real_p], ttnn.to_torch(q_tt)[:, :real_p]), "Traced FastAttnPrepOp Q mismatch"
    assert torch.equal(ttnn.to_torch(g_tr), ttnn.to_torch(gated_tt)), "Traced FastConcatGateOp mismatch"

    for t in (qg_tt, cos_tt, sin_tt, q_tt, k_tt, v_tt, sdpa_tt, gated_tt, q_tr, k_tr, v_tr, g_tr):
        ttnn.deallocate(t)


def test_fast_dynamic_conv_hifi4_outliers(mesh_device):
    """Verify 26-core FastDynamicConvOp (H=6656, group_size=16, block_rows=16) with 5e3 outliers + trace."""
    from muse_glimmer.tt.dflash2.fast_conv import FastDynamicConvOp

    torch.manual_seed(73)
    h = 6656
    group_size = 16
    block_rows = 16
    groups = h // group_size
    v = torch.randn(1, 1, 32, h, dtype=torch.bfloat16) * 2.0
    v[..., [0, 15, 16, 255, 256, 4095, 6655]] = 4600.0
    v[..., [1, 31, 512, 3333]] = -3900.0
    dyn = torch.randn(1, 1, 32, 4 * groups, dtype=torch.bfloat16) * 0.2
    base = torch.randn(2, 2, h, dtype=torch.bfloat16) * 0.5

    v_tt = ttnn.from_torch(v, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    dyn_tt = ttnn.from_torch(dyn, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG)
    op = FastDynamicConvOp(mesh_device, hidden_size=h, group_size=group_size, block_rows=block_rows)

    shifted_ref = torch.zeros_like(v, dtype=torch.float32)
    for r in range(1, 32):
        if r % block_rows != 0:
            shifted_ref[:, :, r, :] = v[:, :, r - 1, :].float()

    for stage in (0, 1):
        b0_tt = ttnn.from_torch(base[stage, 0].reshape(1, 1, 1, h).contiguous(), device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        b1_tt = ttnn.from_torch(base[stage, 1].reshape(1, 1, 1, h).contiguous(), device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        out_tt = op(v_tt, dyn_tt, b0_tt, b1_tt, stage=stage)
        got = ttnn.to_torch(out_tt).float()

        d0 = dyn[:, :, :, stage * 2 * groups : (stage * 2 + 1) * groups].float().repeat_interleave(group_size, dim=-1)
        d1 = dyn[:, :, :, (stage * 2 + 1) * groups : (stage * 2 + 2) * groups].float().repeat_interleave(group_size, dim=-1)
        c0 = d0 + base[stage, 0].float().reshape(1, 1, 1, h)
        c1 = d1 + base[stage, 1].float().reshape(1, 1, 1, h)
        ref = c0 * v.float() + c1 * shifted_ref
        ok, pcc = comp_pcc(ref, got, 0.9999)
        assert ok, f"FastDynamicConvOp stage={stage} PCC={pcc:.6f}"

        if stage == 0:
            out_tr = ttnn.allocate_tensor_on_device(v_tt.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device, ttnn.DRAM_MEMORY_CONFIG)
            op(v_tt, dyn_tt, b0_tt, b1_tt, stage=0, out=out_tr)
            ttnn.synchronize_device(mesh_device)
            tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
            op(v_tt, dyn_tt, b0_tt, b1_tt, stage=0, out=out_tr)
            ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
            ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
            ttnn.release_trace(mesh_device, tid)
            assert torch.equal(ttnn.to_torch(out_tr), ttnn.to_torch(out_tt)), "Traced FastDynamicConvOp mismatch"
            ttnn.deallocate(out_tr)
        for t in (b0_tt, b1_tt, out_tt):
            ttnn.deallocate(t)

    for t in (v_tt, dyn_tt):
        ttnn.deallocate(t)


def test_lora_gguf_rank1_merge(tmp_path):
    """Verify pure-Python GGUF v3 rank-1 LoRA loading, in-place merge, sparse row apply, and cache tagging."""
    import json
    import struct
    from muse_glimmer.utils.lazy_state_dict import LazyStateDict

    torch.manual_seed(79)
    # Build minimal synthetic safetensors checkpoint
    w_o = torch.randn(64, 32, dtype=torch.bfloat16)
    w_q = torch.randn(32, 64, dtype=torch.bfloat16)
    w_e = torch.randn(128, 64, dtype=torch.bfloat16)
    tensors = {
        "model.language_model.layers.0.self_attn.o_proj.weight": w_o,
        "model.language_model.layers.0.self_attn.q_proj.weight": w_q,
        "model.language_model.embed_tokens.weight": w_e,
    }
    header = {}
    body = bytearray()
    for name, t in tensors.items():
        raw = t.contiguous().view(torch.uint16).numpy().tobytes()
        start = len(body)
        body.extend(raw)
        header[name] = {"dtype": "BF16", "shape": list(t.shape), "data_offsets": [start, len(body)]}
    hbytes = json.dumps(header).encode("utf-8")
    (tmp_path / "model.safetensors").write_bytes(struct.pack("<Q", len(hbytes)) + hbytes + bytes(body))

    # Build synthetic GGUF v3 rank-1 LoRA targeting o_proj + embed_tokens (leaving q_proj untouched)
    la_o = torch.randn(1, 32, dtype=torch.float32) * 0.2
    lb_o = torch.randn(64, 1, dtype=torch.float32) * 0.2
    la_e = torch.randn(128, 1, dtype=torch.float32) * 0.2
    lb_e = torch.randn(64, 1, dtype=torch.float32) * 0.2
    gguf_tensors = [
        ("blk.0.attn_output.weight.lora_a", (32, 1), la_o),
        ("blk.0.attn_output.weight.lora_b", (1, 64), lb_o),
        ("token_embd.weight.lora_a", (1, 128), la_e),
        ("token_embd.weight.lora_b", (1, 64), lb_e),
    ]
    def gstr(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    hdr = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(gguf_tensors), 1))
    hdr.extend(gstr("adapter.lora_alpha") + struct.pack("<If", 6, 1.0))
    data = bytearray()
    for name, dims, tensor in gguf_tensors:
        raw = tensor.contiguous().numpy().tobytes()
        while len(data) % 32 != 0:
            data.append(0)
        toff = len(data)
        data.extend(raw)
        hdr.extend(gstr(name) + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims) + struct.pack("<IQ", 0, toff))
    while len(hdr) % 32 != 0:
        hdr.append(0)
    lora_path = tmp_path / "test_ablit.gguf"
    lora_path.write_bytes(bytes(hdr) + bytes(data))

    scale = 1.1
    sd = LazyStateDict(tmp_path, lora_gguf=lora_path, lora_scale=scale)
    try:
        sub_attn = sd.substate("model.language_model.layers.0.self_attn")
        assert sub_attn.cache_tag_for("o_proj.weight") is not None
        assert sub_attn.cache_tag_for("q_proj.weight") is None

        got_o = sub_attn["o_proj.weight"].float()
        exp_o = (w_o.float() + scale * (lb_o @ la_o)).to(torch.bfloat16).float()
        assert torch.allclose(got_o, exp_o, atol=1e-2, rtol=1e-2)
        assert torch.equal(sub_attn["q_proj.weight"], w_q)

        idx = torch.tensor([3, 17, 127], dtype=torch.long)
        got_e = sd.get_tensor_rows("model.language_model.embed_tokens.weight", idx).float()
        exp_e = (w_e[idx].float() + scale * (la_e[idx] @ lb_e.T)).to(torch.bfloat16).float()
        assert torch.allclose(got_e, exp_e, atol=1e-2, rtol=1e-2)
    finally:
        sd.close()


def test_tree_selector_and_accept_cpu():
    """Verify 32-node tree construction preserves greedy primary chain and accepts alternate branches."""
    from muse_glimmer.tt.dflash2.selector import HostCandidateSelector, accept_tree

    torch.manual_seed(91)
    vocab, rank, L, K = 64, 16, 15, 16
    sel = HostCandidateSelector(torch.randn(vocab, rank) * 0.2, torch.randn(vocab, rank) * 0.2)
    scores = torch.randn(L, K)
    candidates = torch.stack([torch.randperm(vocab)[:K] for _ in range(L)], dim=0)
    hp = torch.randn(L, rank) * 0.5
    anchor = 7

    linear_drafts = sel.select(scores, candidates, hp, anchor)
    tree = sel.build_tree(scores, candidates, hp, anchor, temp=1.5, tree_size=32)
    y, parent, depth = tree
    assert len(y) == 32 and len(parent) == 32 and len(depth) == 32
    assert y[0] == anchor and parent[0] == -1 and depth[0] == 0
    assert y[1:16] == linear_drafts, "Primary chain nodes 1..15 must match greedy HostCandidateSelector.select()"
    assert depth[:16] == list(range(16))
    assert all(0 <= parent[i] < i and depth[i] == depth[parent[i]] + 1 <= 15 for i in range(1, 32))

    # Pick an alternate node b >= 16 and verify accept_tree walks the exact ancestor chain through b
    alt_node = 16
    chain = []
    cur = alt_node
    while cur != 0:
        chain.append(cur)
        cur = parent[cur]
    chain.reverse()
    pred = [0] * 32
    prev_n = 0
    for n in chain:
        pred[prev_n] = y[n]
        prev_n = n
    bonus_tok = 63
    pred[alt_node] = bonus_tok

    emitted, visited = accept_tree(tree, pred, limit=16, eos=())
    assert visited == [0] + chain
    assert emitted == [y[n] for n in chain] + [bonus_tok]


@pytest.mark.parametrize(
    "has_rope,kv_dtypes,ring_pages",
    [
        (True, (ttnn.bfloat16, ttnn.bfloat16), 4),
        (False, (ttnn.bfloat8_b, ttnn.bfloat4_b), 0),
    ],
)
def test_fast_attn_prep_kv_linear_and_tree(mesh_device, has_rope, kv_dtypes, ring_pages):
    """Verify single-dispatch FastAttnPrepKvOp across BF16 SWA ring and k8v4 global in linear + 32-row tree modes."""
    from muse_glimmer.tt.fast import FastAttnPrepKvOp

    torch.manual_seed(101 if has_rope else 102)
    hq, hkv, hd, eps = 32, 2, 128, 1e-5
    qkv_dim = (hq + 2 * hkv) * hd
    gate_dim = hq * hd
    data_pages = ring_pages if ring_pages > 0 else 4
    total_pages = data_pages + 32
    scratch_base = data_pages

    qg_host = torch.randn(1, 1, 32, qkv_dim + gate_dim, dtype=torch.bfloat16) * 0.4
    angles = torch.randn(1, 1, 32, hd, dtype=torch.float32) * 0.5
    cos_host = torch.cos(angles).to(torch.bfloat16)
    sin_host = torch.sin(angles).to(torch.bfloat16)

    qg_tt = ttnn.from_torch(qg_host, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    cos_tt = ttnn.from_torch(cos_host, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    sin_tt = ttnn.from_torch(sin_host, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    k_dt, v_dt = kv_dtypes
    k_cache = ttnn.from_torch(torch.zeros(total_pages, hkv, 64, hd, dtype=torch.bfloat16), device=mesh_device, dtype=k_dt, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    v_cache = ttnn.from_torch(torch.zeros(total_pages, hkv, 64, hd, dtype=torch.bfloat16), device=mesh_device, dtype=v_dt, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    # Pre-seed canonical page 0 with sentinel values to verify snapshot/preservation of prefix < start
    seed_k = torch.randn(1, hkv, 64, hd, dtype=torch.bfloat16) * 0.3
    seed_v = torch.randn(1, hkv, 64, hd, dtype=torch.bfloat16) * 0.3
    pt0 = ttnn.from_torch(torch.tensor([[0]], dtype=torch.int32), device=mesh_device, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)
    sk_tt = ttnn.from_torch(seed_k, device=mesh_device, dtype=k_dt, layout=ttnn.TILE_LAYOUT)
    sv_tt = ttnn.from_torch(seed_v, device=mesh_device, dtype=v_dt, layout=ttnn.TILE_LAYOUT)
    ttnn.experimental.paged_fill_cache(k_cache, sk_tt, pt0, batch_idx=0)
    ttnn.experimental.paged_fill_cache(v_cache, sv_tt, pt0, batch_idx=0)
    ttnn.deallocate(pt0)
    ttnn.deallocate(sk_tt)
    ttnn.deallocate(sv_tt)

    op = FastAttnPrepKvOp(
        mesh_device,
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim=hd,
        eps=eps,
        has_rope=has_rope,
        ring_pages=ring_pages,
        scratch_base=scratch_base,
    )

    # Reference Q, K, V in FP32
    def rms(x):
        xf = x.float()
        return xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)

    def rope(x, c, s):
        h = x.shape[-1] // 2
        x1, x2 = x[..., :h], x[..., h:]
        rot = torch.cat([-x2, x1], dim=-1)
        return x * c.float() + rot * s.float()

    q_ref = rms(qg_host[0, 0, :, : hq * hd].reshape(32, hq, hd).transpose(0, 1))
    k_ref = rms(qg_host[0, 0, :, hq * hd : (hq + hkv) * hd].reshape(32, hkv, hd).transpose(0, 1))
    v_ref = qg_host[0, 0, :, (hq + hkv) * hd : qkv_dim].reshape(32, hkv, hd).transpose(0, 1).float()
    if has_rope:
        q_ref = rope(q_ref, cos_host[0, 0].unsqueeze(0), sin_host[0, 0].unsqueeze(0))
        k_ref = rope(k_ref, cos_host[0, 0].unsqueeze(0), sin_host[0, 0].unsqueeze(0))
    q_ref_perm = q_ref.transpose(0, 1)  # [32, hq, hd]

    # 1. Tree mode across page boundary (start=58: crosses page 0 -> page 1!)
    start = 58
    depth = list(range(16)) + [1, 2, 3, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
    parent = [-1] + list(range(15)) + [0, 16, 17, 1, 19, 20, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
    meta_vals = [start, 0, 0] + depth + [0] + parent[1:] + [0] * 29
    meta_tt = ttnn.from_torch(torch.tensor([meta_vals], dtype=torch.int32), device=mesh_device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)

    q_out = op(qg_tt, k_cache, v_cache, meta_tt, cos_tt if has_rope else None, sin_tt if has_rope else None, real_p=32, tree_mode=1)
    q_got = ttnn.to_torch(q_out)[0].float()
    ok_q, pcc_q = comp_pcc(q_ref_perm, q_got, 0.999)
    assert ok_q, f"FastAttnPrepKvOp Q PCC={pcc_q:.6f}"

    kc_host = ttnn.to_torch(k_cache).float()
    vc_host = ttnn.to_torch(v_cache).float()
    k_tol = 0.999 if k_dt == ttnn.bfloat16 else 0.995
    v_tol = 0.999 if v_dt == ttnn.bfloat16 else 0.96

    # Check canonical prefix rows 0..57 preserved and main chain rows 58..73 (pages 0 & 1) match k_ref/v_ref[0..15]
    ok_pre, pcc_pre = comp_pcc(seed_k[0, :, :58].float(), kc_host[0, :, :58], k_tol)
    assert ok_pre, f"Canonical prefix corrupted PCC={pcc_pre:.6f}"
    got_main_k = torch.cat([kc_host[0, :, 58:64], kc_host[1, :, 0:10]], dim=1)
    got_main_v = torch.cat([vc_host[0, :, 58:64], vc_host[1, :, 0:10]], dim=1)
    assert comp_pcc(k_ref[:, :16], got_main_k, k_tol)[0], "Main chain K mismatch"
    assert comp_pcc(v_ref[:, :16], got_main_v, v_tol)[0], "Main chain V mismatch"

    # Check alternate branch b=22 (depth=5, parent=4 -> chain [0,1,2,3,4,22] crossing page 0->1? No, 58+5=63)
    # and b=31 (depth=14, parent=13 -> chain [0..13, 31], crosses into scratch page 1 at pos 72!)
    for b, chain in [(18, [0, 16, 17, 18]), (31, list(range(14)) + [31])]:
        sp = scratch_base + 2 * (b - 16)
        combined_k = torch.cat([kc_host[sp], kc_host[sp + 1]], dim=1)
        combined_v = torch.cat([vc_host[sp], vc_host[sp + 1]], dim=1)
        assert comp_pcc(seed_k[0, :, :58].float(), combined_k[:, :58], k_tol)[0], f"Branch {b} prefix mismatch"
        exp_k = k_ref[:, chain]
        exp_v = v_ref[:, chain]
        got_k = combined_k[:, start : start + len(chain)]
        got_v = combined_v[:, start : start + len(chain)]
        assert comp_pcc(exp_k, got_k, k_tol)[0], f"Branch {b} K mismatch"
        assert comp_pcc(exp_v, got_v, v_tol)[0], f"Branch {b} V mismatch"

    # 2. Promote winning alternate branch b=31 into canonical pages 0 & 1 via promote_winner (tree_mode=2)
    promo_meta = [start + 15, start, 31] + [0] * 93
    promo_tt = ttnn.from_torch(torch.tensor([promo_meta], dtype=torch.int32), device=mesh_device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
    op.promote_winner(k_cache, v_cache, promo_tt)
    kc_after = ttnn.to_torch(k_cache).float()
    got_promo_k = torch.cat([kc_after[0, :, 58:64], kc_after[1, :, 0:9]], dim=1)
    assert comp_pcc(k_ref[:, list(range(14)) + [31]], got_promo_k, k_tol)[0], "promote_winner canonical K mismatch"

    for t in (qg_tt, cos_tt, sin_tt, k_cache, v_cache, meta_tt, promo_tt, q_out):
        ttnn.deallocate(t)


def test_fast_head_argmax_32_rows(mesh_device):
    """Verify FastHead.argmax_only handles all 32 rows (specifically faces 2 & 3 rows 16..31)."""
    from muse_glimmer.tt.fast import FastHead, choose_head_preset, head_weight_torch

    torch.manual_seed(111)
    h_dim, vocab = 512, 1024
    x_host = torch.randn(1, 1, 32, h_dim, dtype=torch.bfloat16) * 0.5
    w_host = torch.randn(vocab, h_dim, dtype=torch.bfloat16) * 0.2
    preset = choose_head_preset(h_dim, vocab, ttnn.bfloat8_b)
    w_stream = head_weight_torch(w_host, preset)
    w_tt = ttnn.from_torch(w_stream, device=mesh_device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    x_tt = ttnn.from_torch(x_host, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ids_tt = ttnn.from_torch(torch.zeros(1, 1, 1, 32, dtype=torch.int32), device=mesh_device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)

    head = FastHead(mesh_device, w_tt, preset, vocab_size=vocab, output_multiplier=1.0, logit_softcap=30.0)
    head.argmax_only(x_tt, ids_tt, rows=32)
    got_ids = ttnn.to_torch(ids_tt).reshape(-1)[:32].to(torch.int64)
    ref_logits = 30.0 * torch.tanh((x_host[0, 0].float() @ w_host.float().T) / 30.0)
    ref_ids = ref_logits.argmax(dim=-1)
    matches = int((got_ids == ref_ids).sum().item())
    assert matches >= 30, f"FastHead 32-row argmax matched only {matches}/32 (rows 16..31={int((got_ids[16:] == ref_ids[16:]).sum().item())}/16)"
    for t in (w_tt, x_tt, ids_tt):
        ttnn.deallocate(t)


def test_prefill_glu_mlp_parity(mesh_device):
    """Verify fused 2D multicast prefill_glu_mlp matches stock linear + SwiGLU on BFP4 weights."""
    from muse_glimmer.tt.fast import prefill_glu_mlp

    torch.manual_seed(123)
    M, K, N = 512, 512, 1024
    x_host = torch.randn(1, 1, M, K, dtype=torch.bfloat16) * 0.2
    wg_host = torch.randn(1, 1, K, N, dtype=torch.bfloat16) * 0.1
    wu_host = torch.randn(1, 1, K, N, dtype=torch.bfloat16) * 0.1
    x_tt = ttnn.from_torch(x_host, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    wg_tt = ttnn.from_torch(wg_host, device=mesh_device, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    wu_tt = ttnn.from_torch(wu_host, device=mesh_device, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    fused_tt = prefill_glu_mlp(x_tt, wg_tt, wu_tt, math_fidelity=ttnn.MathFidelity.LoFi, mode="exact")
    assert fused_tt is not None, "prefill_glu_mlp returned None for valid shape"
    ck = ttnn.init_device_compute_kernel_config(
        mesh_device.arch(),
        math_fidelity=ttnn.MathFidelity.LoFi,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )
    g_tt = ttnn.linear(x_tt, wg_tt, compute_kernel_config=ck)
    u_tt = ttnn.linear(x_tt, wu_tt, compute_kernel_config=ck)
    ref_tt = ttnn.multiply(g_tt, u_tt, input_tensor_a_activations=[ttnn.UnaryOpType.SILU])

    ok, pcc = comp_pcc(ttnn.to_torch(ref_tt).float(), ttnn.to_torch(fused_tt).float(), 0.999)
    assert ok, f"prefill_glu_mlp PCC={pcc:.6f}"
    for t in (x_tt, wg_tt, wu_tt, fused_tt, g_tt, u_tt, ref_tt):
        ttnn.deallocate(t)


def test_v9_stream_matmul_xcoop_splitnoc_colscale(mesh_device):
    """Verify v9 StreamDecodeMatmul upgrades: x_coop=True, split_noc=True, east_of_dram, and fused col_scale."""
    torch.manual_seed(201)
    k_dim, n_dim, rows = 512, 1024, 16
    x_valid = torch.randn(rows, k_dim, dtype=torch.bfloat16) * 0.5
    x_pad = torch.nn.functional.pad(x_valid, (0, 0, 0, 32 - rows))
    w = torch.randn(k_dim, n_dim, dtype=torch.bfloat16) * 0.1
    scale = (torch.rand(1, 1, 1, n_dim, dtype=torch.bfloat16) * 1.5 + 0.25).contiguous()

    preset_coop = Preset(cores_per_bank=2, w=4, kb=8, slots=3, outstanding=2, x_coop=True)
    preset_split = Preset(cores_per_bank=2, w=4, kb=8, slots=3, outstanding=2, x_coop=True, split_noc=True)

    x_tt = ttnn.from_torch(
        x_pad.reshape(1, 1, 32, k_dim),
        device=mesh_device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    scale_tt = ttnn.from_torch(
        scale,
        device=mesh_device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    w_tt = ttnn.from_torch(
        stream_weight_torch(w, preset_coop),
        device=mesh_device,
        dtype=ttnn.bfloat4_b,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    w_std_tt = StreamUnstreamer(mesh_device, w_tt, preset_coop)()
    w_q = ttnn.to_torch(w_std_tt)[0, 0].float()
    ref = x_valid.float() @ w_q
    ref_scaled = ref * scale[0, 0, 0].float()

    op_coop = StreamDecodeMatmul(mesh_device, w_tt, preset_coop, pad_zero=True)
    y_coop = op_coop(x_tt, rows=rows)
    ok_c, pcc_c = comp_pcc(ref, ttnn.to_torch(y_coop)[0, 0, :rows].float(), 0.999)
    assert ok_c, f"x_coop PCC={pcc_c:.6f}"

    op_split = StreamDecodeMatmul(mesh_device, w_tt, preset_split, pad_zero=True)
    y_split = op_split(x_tt, rows=rows)
    ok_s, pcc_s = comp_pcc(ref, ttnn.to_torch(y_split)[0, 0, :rows].float(), 0.999)
    assert ok_s, f"split_noc PCC={pcc_s:.6f}"

    op_scaled = StreamDecodeMatmul(mesh_device, w_tt, preset_coop, pad_zero=True, col_scale=scale_tt)
    y_scaled = op_scaled(x_tt, rows=rows)
    ok_sc, pcc_sc = comp_pcc(ref_scaled, ttnn.to_torch(y_scaled)[0, 0, :rows].float(), 0.999)
    assert ok_sc, f"col_scale PCC={pcc_sc:.6f}"

    for t in (x_tt, scale_tt, w_tt, w_std_tt, y_coop, y_split, y_scaled):
        ttnn.deallocate(t)


def test_v9_fast_rmsnorm_48core_and_hadamard32(mesh_device):
    """Verify 48-core (cpb=6) 2-level FastRMSNormOp + fused online H_32 Walsh-Hadamard transform."""
    from muse_glimmer.tt.fast import FastRMSNormOp

    torch.manual_seed(202)
    h = 6656
    eps = 1e-5
    sub = torch.randn(1, 1, 32, h, dtype=torch.bfloat16) * 1.2
    x = torch.randn(1, 1, 32, h, dtype=torch.bfloat16) * 0.9
    w1 = (torch.randn(1, 1, 1, h, dtype=torch.bfloat16) * 0.2 + 1.0).contiguous()
    w2 = (torch.randn(1, 1, 1, h, dtype=torch.bfloat16) * 0.2 + 1.0).contiguous()

    # Exact H_32 / sqrt(32) orthogonal matrix
    h_mat = torch.tensor([[1.0]], dtype=torch.float32)
    for _ in range(5):
        h_mat = torch.cat([torch.cat([h_mat, h_mat], dim=1), torch.cat([h_mat, -h_mat], dim=1)], dim=0)
    h_mat = h_mat / (32.0**0.5)

    def rms(t, w):
        tf = t.float()
        return tf * torch.rsqrt(tf.square().mean(dim=-1, keepdim=True) + eps) * w.float()

    ref_x = x.float() + rms(sub, w1)
    ref_n = rms(ref_x, w2)
    ref_n_had = (ref_n.reshape(1, 1, 32, h // 32, 32) @ h_mat).reshape(1, 1, 32, h)

    sub_tt = ttnn.from_torch(sub, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    x_tt = ttnn.from_torch(x, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    w1_tt = ttnn.from_torch(w1, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    w2_tt = ttnn.from_torch(w2, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    op = FastRMSNormOp(mesh_device, h, eps, eps, fused=True, cores_per_bank=6, hadamard_32=True)
    ox_tt, on_tt = op(sub_tt, w1_tt, x=x_tt, w2=w2_tt)
    ok_x, pcc_x = comp_pcc(ref_x, ttnn.to_torch(ox_tt).float(), 0.9999)
    ok_n, pcc_n = comp_pcc(ref_n_had, ttnn.to_torch(on_tt).float(), 0.9999)
    assert ok_x, f"48-core FastRMSNorm x PCC={pcc_x:.6f}"
    assert ok_n, f"48-core FastRMSNorm H_32 norm PCC={pcc_n:.6f}"

    for t in (sub_tt, x_tt, w1_tt, w2_tt, ox_tt, on_tt):
        ttnn.deallocate(t)


@pytest.mark.parametrize("rows", [16, 32], ids=["r16", "r32"])
@pytest.mark.parametrize("dtype", [ttnn.bfloat8_b, ttnn.bfloat4_b], ids=["bfp8", "bfp4"])
def test_v9_fast_head_topk16_bit_exact(mesh_device, rows, dtype):
    """Verify in-kernel FastHead.topk16 exact values & indices against FastHead.logits + torch.topk."""
    torch.manual_seed(203 + rows)
    k_dim, vocab = 512, 1029  # unaligned vocab to verify boundary clamp
    x_valid = torch.randn(rows, k_dim, dtype=torch.bfloat16) * 0.7
    x_pad = torch.nn.functional.pad(x_valid, (0, 0, 0, 32 - rows))
    w_vh = torch.randn(vocab, k_dim, dtype=torch.bfloat16) * 0.2

    preset = choose_head_preset(k_dim, vocab, dtype)
    w_tt = ttnn.from_torch(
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
    head = FastHead(mesh_device, w_tt, preset, vocab_size=vocab, output_multiplier=0.196, logit_softcap=20.0)

    vals_tt = ttnn.from_torch(torch.zeros(1, 1, 1, 512, dtype=torch.bfloat16), device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
    ids_tt = ttnn.from_torch(torch.zeros(1, 1, 1, 512, dtype=torch.int32), device=mesh_device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
    head.topk16(x_tt, rows=rows, vals=vals_tt, ids=ids_tt)

    lg_tt = head.logits(x_tt, rows=rows, out_dtype=ttnn.bfloat16)
    lg = ttnn.to_torch(lg_tt)[0, 0, :rows, :vocab].float()
    ref_vals, _ = torch.topk(lg, 16, dim=-1, largest=True, sorted=True)

    got_vals = ttnn.to_torch(vals_tt).reshape(-1)[: rows * 16].reshape(rows, 16).float()
    got_ids = ttnn.to_torch(ids_tt).reshape(-1)[: rows * 16].reshape(rows, 16).to(torch.int64)
    assert (got_ids >= 0).all() and (got_ids < vocab).all()
    assert (got_vals - ref_vals).abs().max().item() == 0.0, "FastHead.topk16 values diverged from exact BF16 topk"
    gathered = torch.gather(lg, 1, got_ids)
    assert (gathered - got_vals).abs().max().item() == 0.0, "FastHead.topk16 indices do not match values"

    for t in (w_tt, x_tt, vals_tt, ids_tt, lg_tt):
        ttnn.deallocate(t)


def test_v9_dflash_attn_prep_kv_and_sdpa(mesh_device):
    """Verify fused FastDFlashAttnPrepKvOp and KC=4 FastDFlashSdpaOp across dynamic valid_len values."""
    from muse_glimmer.tt.dflash2.rope import build_rope_cache
    from muse_glimmer.tt.fast import FastDFlashAttnPrepKvOp, FastDFlashSdpaOp

    torch.manual_seed(204)
    hq, hkv, hd, cap, blk, eps = 32, 8, 128, 256, 16, 1e-5
    qkv_dim = (hq + 2 * hkv) * hd
    k_cache = ttnn.from_torch(torch.randn(1, hkv, cap, hd, dtype=torch.bfloat16) * 0.25, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    v_cache = ttnn.from_torch(torch.randn(1, hkv, cap, hd, dtype=torch.bfloat16) * 0.25, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    qn_w = (torch.randn(1, 1, 1, hd, dtype=torch.bfloat16) * 0.2 + 1.0).contiguous()
    kn_w = (torch.randn(1, 1, 1, hd, dtype=torch.bfloat16) * 0.2 + 1.0).contiguous()
    qn_tt = ttnn.from_torch(qn_w, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    kn_tt = ttnn.from_torch(kn_w, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)

    cos_full, sin_full = build_rope_cache(torch.arange(cap).unsqueeze(0), hd, 500000.0)
    cos_tt = ttnn.from_torch(cos_full[:, :32].unsqueeze(0).contiguous(), device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    sin_tt = ttnn.from_torch(sin_full[:, :32].unsqueeze(0).contiguous(), device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)

    prep = FastDFlashAttnPrepKvOp(
        mesh_device, num_q_heads=hq, num_kv_heads=hkv, head_dim=hd, capacity=cap, eps=eps, block=blk, kv_only=False
    )
    sdpa = FastDFlashSdpaOp(mesh_device, num_q_heads=hq, num_kv_heads=hkv, head_dim=hd, capacity=cap, block=blk)

    valid_len = 145
    qkv_host = torch.randn(1, 1, 32, qkv_dim, dtype=torch.bfloat16) * 0.4
    qkv_tt = ttnn.from_torch(qkv_host, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    pos = torch.arange(valid_len - blk, valid_len, dtype=torch.int32).reshape(1, blk)
    pos_tt = ttnn.from_torch(pos, device=mesh_device, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)
    meta_tt = ttnn.from_torch(torch.tensor([[valid_len] + [0] * 15], dtype=torch.int32), device=mesh_device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)

    q_tt = prep(qkv_tt, kn_tt, k_cache, v_cache, pos_tt, q_norm=qn_tt, cos_q=cos_tt, sin_q=sin_tt)
    out_tt = sdpa(q_tt, k_cache, v_cache, meta_tt)

    # PyTorch reference against updated k_cache/v_cache
    q_got = ttnn.to_torch(q_tt)[:, :, :blk, :].float()
    k_ref = ttnn.to_torch(k_cache)[:, :, :valid_len, :].float().repeat_interleave(hq // hkv, dim=1)
    v_ref = ttnn.to_torch(v_cache)[:, :, :valid_len, :].float().repeat_interleave(hq // hkv, dim=1)
    scores = torch.matmul(q_got, k_ref.transpose(-2, -1)) * (hd**-0.5)
    ref_out = torch.matmul(torch.softmax(scores, dim=-1), v_ref).transpose(1, 2).reshape(blk, hq * hd)

    got_out = ttnn.to_torch(out_tt)[0, 0].float()
    ok, pcc = comp_pcc(ref_out, got_out[:blk], 0.9995)
    assert ok, f"FastDFlashSdpaOp vlen={valid_len} PCC={pcc:.6f}"
    assert torch.all(got_out[blk:] == 0.0), "FastDFlashSdpaOp must zero rows >= block_rows"

    for t in (k_cache, v_cache, qn_tt, kn_tt, cos_tt, sin_tt, qkv_tt, pos_tt, meta_tt, q_tt, out_tt):
        ttnn.deallocate(t)


def test_v9_prefill_glu_direct_stream_bf16(mesh_device):
    """Verify v9 BF16-acc prefill_glu_mlp reading gate_up_stream directly (W_LAYOUT == 2, zero unstream)."""
    from muse_glimmer.tt.fast import prefill_glu_mlp

    torch.manual_seed(205)
    M, K, N = 512, 512, 1024
    x_host = torch.randn(1, 1, M, K, dtype=torch.bfloat16) * 0.25
    wg_host = torch.randn(K, N, dtype=torch.bfloat16) * 0.1
    wu_host = torch.randn(K, N, dtype=torch.bfloat16) * 0.1

    preset = choose_preset_for_shape(K, N, glu=True)
    w_stream_tt = ttnn.from_torch(
        stream_weight_torch(wg_host, preset, w3=wu_host),
        device=mesh_device,
        dtype=ttnn.bfloat4_b,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    x_tt = ttnn.from_torch(
        x_host, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    fused_tt = prefill_glu_mlp(
        x_tt, w_stream_tt, None, math_fidelity=ttnn.MathFidelity.LoFi, mode="bf16", stream_group_w=preset.w
    )
    assert fused_tt is not None, "Direct-stream BF16 prefill_glu_mlp returned None"

    wg_tt, wu_tt = StreamUnstreamer(mesh_device, w_stream_tt, preset)()
    ref = torch.nn.functional.silu(x_host[0, 0].float() @ ttnn.to_torch(wg_tt)[0, 0].float()) * (
        x_host[0, 0].float() @ ttnn.to_torch(wu_tt)[0, 0].float()
    )
    ok, pcc = comp_pcc(ref, ttnn.to_torch(fused_tt)[0, 0].float(), 0.999)
    assert ok, f"Direct-stream BF16 prefill_glu_mlp PCC={pcc:.6f}"

    for t in (w_stream_tt, x_tt, fused_tt, wg_tt, wu_tt):
        ttnn.deallocate(t)


def test_v9_fast_attn_prep_kv_batched_scatter(mesh_device):
    """Verify FastAttnPrepKvOp tree_mode=3 (multi-slot independent physical page KV scatter for B=6 users)."""
    from muse_glimmer.tt.fast import FastAttnPrepKvOp

    torch.manual_seed(206)
    hq, hkv, hd, eps = 32, 2, 128, 1e-5
    qkv_dim = (hq + 2 * hkv) * hd
    gate_dim = hq * hd
    num_pages = 16
    B = 6

    qg_host = torch.randn(1, 1, 32, qkv_dim + gate_dim, dtype=torch.bfloat16) * 0.4
    qg_tt = ttnn.from_torch(qg_host, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    k_cache = ttnn.from_torch(torch.zeros(num_pages, hkv, 64, hd, dtype=torch.bfloat16), device=mesh_device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    v_cache = ttnn.from_torch(torch.zeros(num_pages, hkv, 64, hd, dtype=torch.bfloat16), device=mesh_device, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    op = FastAttnPrepKvOp(mesh_device, num_q_heads=hq, num_kv_heads=hkv, head_dim=hd, eps=eps, has_rope=False)

    # Scatter 6 users to 6 disjoint (phys_page, slot_in_page) locations spanning both half-tiles (0..31 and 32..63)
    targets = [(1, 5), (3, 37), (6, 0), (8, 63), (11, 31), (14, 32)]
    meta = [0xFFFFFFFF] * 64
    for r, (pg, slot) in enumerate(targets):
        meta[2 * r] = pg
        meta[2 * r + 1] = slot
    meta_tt = ttnn.from_torch(torch.tensor([meta], dtype=torch.int64).to(torch.int32), device=mesh_device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)

    q_out = op(qg_tt, k_cache, v_cache, meta_tt, real_p=B, tree_mode=3)
    kc_host = ttnn.to_torch(k_cache).float()
    vc_host = ttnn.to_torch(v_cache).float()

    def rms(x):
        xf = x.float()
        return xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)

    k_ref = rms(qg_host[0, 0, :B, hq * hd : (hq + hkv) * hd].reshape(B, hkv, hd))
    v_ref = qg_host[0, 0, :B, (hq + hkv) * hd : qkv_dim].reshape(B, hkv, hd).float()
    for r, (pg, slot) in enumerate(targets):
        ok_k, pcc_k = comp_pcc(k_ref[r], kc_host[pg, :, slot, :], 0.995)
        ok_v, pcc_v = comp_pcc(v_ref[r], vc_host[pg, :, slot, :], 0.96)
        assert ok_k, f"Batched scatter slot {r} (pg={pg}, slot={slot}) K PCC={pcc_k:.6f}"
        assert ok_v, f"Batched scatter slot {r} (pg={pg}, slot={slot}) V PCC={pcc_v:.6f}"

    for t in (qg_tt, k_cache, v_cache, meta_tt, q_out):
        ttnn.deallocate(t)


@pytest.mark.parametrize(
    "tree_mode,real_p,start_pos,sliding_window,ring_pages,kv_dtypes",
    [
        (0, 16, 0, 0, 0, (ttnn.bfloat16, ttnn.bfloat16)),
        (0, 16, 145, 0, 0, (ttnn.bfloat8_b, ttnn.bfloat4_b)),
        (1, 32, 145, 0, 0, (ttnn.bfloat4_b, ttnn.bfloat4_b)),
        (1, 32, 2100, 2048, 64, (ttnn.bfloat16, ttnn.bfloat16)),
    ],
)
def test_v10_fast_verify_sdpa_gate(mesh_device, tree_mode, real_p, start_pos, sliding_window, ring_pages, kv_dtypes):
    """Verify FastVerifySdpaGateOp (Linear16 + Tree32, global BF16/k8v4/BFP4 + SWA ring boundary) vs PyTorch FP32."""
    import math
    from muse_glimmer.tt.fast import FastVerifySdpaGateOp, build_linear_cand_mask, build_tree_cand_mask

    torch.manual_seed(2026 + start_pos + tree_mode)
    hq, hkv, hd = 32, 2, 128
    qkv_dim = (hq + 2 * hkv) * hd
    gate_dim = hq * hd
    scale = 3.87 / math.sqrt(hd)
    k_dt, v_dt = kv_dtypes

    q_host = torch.randn(1, hq, 32, hd, dtype=torch.bfloat16) * 0.3
    k_cand_host = torch.randn(1, hkv, 32, hd, dtype=torch.bfloat16) * 0.3
    v_cand_host = torch.randn(1, hkv, 32, hd, dtype=torch.bfloat16) * 0.3
    qg_host = torch.randn(1, 1, 32, qkv_dim + gate_dim, dtype=torch.bfloat16) * 0.3

    num_pages = ring_pages if ring_pages > 0 else max(8, (start_pos + 63) // 64 + 2)
    k_cache_host = torch.randn(num_pages, hkv, 64, hd, dtype=torch.bfloat16) * 0.3
    v_cache_host = torch.randn(num_pages, hkv, 64, hd, dtype=torch.bfloat16) * 0.3

    q_tt = ttnn.from_torch(q_host, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    kc_tt = ttnn.from_torch(k_cache_host, device=mesh_device, dtype=k_dt, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    vc_tt = ttnn.from_torch(v_cache_host, device=mesh_device, dtype=v_dt, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    kcand_tt = ttnn.from_torch(k_cand_host, device=mesh_device, dtype=k_dt, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    vcand_tt = ttnn.from_torch(v_cand_host, device=mesh_device, dtype=v_dt, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    qg_tt = ttnn.from_torch(qg_host, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    if tree_mode == 1:
        parent = [-1] + list(range(15)) + [0, 1, 1, 2, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
        depth = [0] * 32
        for i in range(1, 32):
            depth[i] = depth[parent[i]] + 1
        meta_vals = [start_pos, 0, -1] + depth + [0] + parent[1:]
        meta_vals.extend([0] * (96 - len(meta_vals)))
        meta_tt = ttnn.from_torch(torch.tensor([meta_vals], dtype=torch.int32), device=mesh_device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
        cmask_host = build_tree_cand_mask(parent, real_p)
    else:
        depth = list(range(real_p)) + [0] * (32 - real_p)
        pos = [start_pos + i if i < real_p else 0 for i in range(32)]
        meta_tt = ttnn.from_torch(torch.tensor([pos], dtype=torch.int32), device=mesh_device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
        cmask_host = build_linear_cand_mask(real_p)
    cmask_tt = ttnn.from_torch(cmask_host, device=mesh_device, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    op = FastVerifySdpaGateOp(
        mesh_device,
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim=hd,
        scale=scale,
        ring_pages=ring_pages,
        sliding_window=sliding_window,
    )
    out_tt = op(q_tt, kc_tt, vc_tt, kcand_tt, vcand_tt, qg_tt, meta_tt, cmask_tt, real_p=real_p, tree_mode=tree_mode)
    got = ttnn.to_torch(out_tt).float()[0, 0, :real_p]

    # Exact PyTorch FP32 reference using the exact quantized cache/candidate tensors
    kc_q = ttnn.to_torch(kc_tt).float()
    vc_q = ttnn.to_torch(vc_tt).float()
    kcand_q = ttnn.to_torch(kcand_tt).float()[0]  # [hkv, 32, hd]
    vcand_q = ttnn.to_torch(vcand_tt).float()[0]
    qf = q_host[0, :, :real_p, :].float()  # [hq, real_p, hd]
    gate = qg_host[0, 0, :real_p, qkv_dim:].float()

    # Build physical prefix [hkv, start_pos, hd]
    if start_pos > 0:
        min_pos = max(0, start_pos - sliding_window) if sliding_window > 0 else 0
        pos_list = list(range(min_pos, start_pos))
        kp_list, vp_list = [], []
        for t in pos_list:
            pg = (t // 64) % ring_pages if ring_pages > 0 else (t // 64)
            kp_list.append(kc_q[pg, :, t % 64, :])
            vp_list.append(vc_q[pg, :, t % 64, :])
        k_pref = torch.stack(kp_list, dim=1)  # [hkv, P, hd]
        v_pref = torch.stack(vp_list, dim=1)
        k_all = torch.cat([k_pref, kcand_q], dim=1)
        v_all = torch.cat([v_pref, vcand_q], dim=1)
        n_pref = len(pos_list)
    else:
        pos_list = []
        k_all = kcand_q
        v_all = vcand_q
        n_pref = 0

    # Exact attention mask [real_p, n_pref + 32]
    attn_mask = torch.full((real_p, n_pref + 32), -1e9, dtype=torch.float32)
    for r in range(real_p):
        qpos = start_pos + depth[r]
        min_k = max(0, qpos + 1 - sliding_window) if sliding_window > 0 else 0
        for ci, kpos in enumerate(pos_list):
            if kpos >= min_k:
                attn_mask[r, ci] = 0.0
        attn_mask[r, n_pref:] = cmask_host[0, 0, r, :]

    q_per_kv = hq // hkv
    k_rep = k_all.repeat_interleave(q_per_kv, dim=0)
    v_rep = v_all.repeat_interleave(q_per_kv, dim=0)
    scores = torch.matmul(qf, k_rep.transpose(-2, -1)) * scale + attn_mask.unsqueeze(0)
    probs = torch.softmax(scores, dim=-1)
    ctx = torch.matmul(probs, v_rep).transpose(0, 1).reshape(real_p, hq * hd)
    ref = ctx * torch.sigmoid(gate)

    ok, pcc = comp_pcc(ref, got, 0.998)
    assert ok, f"FastVerifySdpaGateOp failed (tree={tree_mode}, p={real_p}, start={start_pos}, swa={sliding_window}): PCC={pcc:.6f}"
    for t in (q_tt, kc_tt, vc_tt, kcand_tt, vcand_tt, qg_tt, meta_tt, cmask_tt, out_tt):
        ttnn.deallocate(t)
