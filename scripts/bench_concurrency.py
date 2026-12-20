#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Real-silicon multi-slot batched decode concurrency benchmark on Blackhole p150a.

Proves and benchmarks concurrent multi-user serving (B = 1, 2, 4, 6, 8, 16, 32 independent slots)
packed into Blackhole's 32-row Tensix tile using MuseGlimmerModel's fused 52-layer decode path:
  - FastAttnPrepKvOp tree_mode=3 (multi-slot independent physical page KV scatter)
  - paged_scaled_dot_product_attention_decode with B-row disjoint page_table + cur_pos
  - StreamDecodeMatmul (x_coop) + 48-core FastRMSNormOp + FastHead.argmax_only
  - Single Metal trace per batch size B, with live host-to-device token/meta updates per step

Includes a token-for-token numerical independence proof (B=6 concurrent prompts vs 6 isolated
B=1 runs) before sweeping (B, context_len) throughput across 256, 4K, 16K, and 64K contexts.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
import ttnn
from transformers import AutoTokenizer

from muse_glimmer.tt.attention.kv_cache import PAGE_BLOCK_SIZE
from muse_glimmer.tt.model import MuseGlimmerModel
from muse_glimmer.tt.model_config import MuseGlimmerModelArgs

PARITY_PROMPTS = [
    "Write a concise Python function to compute the nth Fibonacci number iteratively, then explain its time and space complexity in clear engineering prose:\n```python\ndef fib(n: int) -> int:\n    a, b = 0, 1\n    for _ in range(n):\n",
    "Explain in clear technical detail why GDDR6 memory bandwidth limits single-user batch-1 autoregressive LLM decoding on discrete accelerators, and why packing multiple independent user slots into a single 32-row Tensix tile multiplies aggregate throughput almost linearly without reading model weights again:",
    "List the first ten prime numbers in ascending order, prove briefly why 1 is not considered a prime number under the Fundamental Theorem of Arithmetic, and describe how the Sieve of Eratosthenes eliminates composite numbers:",
    "Translate the following short travel paragraph into natural French and keep every time and place exact: The express train leaves the central station at eight o'clock every morning and arrives near the harbor before noon after crossing two stone bridges over the river.\nFrench:",
    "Compute the product of 17 and 23 step by step using partial products, verify the answer by expanding (20 - 3) * (20 + 3), and check whether the resulting integer is divisible by 3, 7, or 13:",
    "Summarize the architectural differences between TCP and UDP for real-time audio and video streaming, covering connection setup, congestion control, packet ordering, head-of-line blocking, and retransmission overhead in modern networks:",
]


def _make_batch_tensors(
    device,
    model: MuseGlimmerModel,
    batch_size: int,
    slot_positions: list[int],
    pages_per_slot: int,
    max_slot_pages: int,
):
    """Build B-row disjoint page_table, cur_pos, batch_kv_meta, and per-slot RoPE tensors."""
    pt_cols = ((max_slot_pages + 7) // 8) * 8
    pt = torch.zeros((32, pt_cols), dtype=torch.int32)
    cur = torch.full((32,), -1, dtype=torch.int32)
    meta = torch.full((1, 64), -1, dtype=torch.int32)
    pos_idx = torch.zeros((1, 32), dtype=torch.int32)

    for b in range(batch_size):
        base_pg = b * pages_per_slot
        p_end = min(pages_per_slot, max_slot_pages)
        pt[b, :p_end] = torch.arange(base_pg, base_pg + p_end, dtype=torch.int32)
        if p_end < pt_cols:
            pt[b, p_end:] = base_pg + p_end - 1
        pos = int(slot_positions[b])
        cur[b] = pos
        pos_idx[0, b] = pos
        meta[0, 2 * b] = base_pg + (pos // PAGE_BLOCK_SIZE)
        meta[0, 2 * b + 1] = pos % PAGE_BLOCK_SIZE

    pt_tt = ttnn.from_torch(pt, device=device, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    cur_tt = ttnn.from_torch(cur, device=device, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    meta_tt = ttnn.from_torch(meta, device=device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    pos_tt = ttnn.from_torch(pos_idx, device=device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    return pt_tt, cur_tt, meta_tt, pos_tt


def _build_rope_packed_host(rope_cpu: dict, slot_positions: list[int], batch_size: int) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Gather per-slot [1, 1, 32, head_dim] RoPE cos/sin host tensors for active batch slots."""
    out = {}
    idx = torch.zeros(32, dtype=torch.long)
    for b in range(batch_size):
        idx[b] = int(slot_positions[b])
    for lt, (cos_2d, sin_2d) in rope_cpu.items():
        c = cos_2d.index_select(0, idx).reshape(1, 1, 32, -1).contiguous()
        s = sin_2d.index_select(0, idx).reshape(1, 1, 32, -1).contiguous()
        out[lt] = (c, s)
    return out


def _embed_padded_batch(model: MuseGlimmerModel, token_ids: list[int]) -> torch.Tensor:
    """Embed B token IDs into a [1, 1, 32, hidden_size] BF16 host tensor (zero-padded rows >= B)."""
    b = len(token_ids)
    emb = model._embedding_rows(torch.tensor(token_ids, dtype=torch.long)).float()
    emb *= torch.rsqrt(emb.square().mean(dim=-1, keepdim=True) + model.embed_norm_eps)
    out = torch.zeros((1, 1, 32, model.hidden_size), dtype=torch.bfloat16)
    out[0, 0, :b] = emb.to(torch.bfloat16)
    return out


def verify_multislot_parity(
    device,
    model: MuseGlimmerModel,
    tokenizer,
    rope_cpu: dict,
    *,
    batch_size: int = 6,
    decode_steps: int = 8,
    pages_per_slot: int = 8,
) -> dict:
    """Prove B=6 simultaneous slots (with heterogeneous 32/64-token lengths) produce exact parity vs 6 isolated B=1 runs."""
    prompts = PARITY_PROMPTS[:batch_size]
    prompt_ids = []
    for b, p in enumerate(prompts):
        target_len = 32 if (b % 2 == 0) else 64
        ids = tokenizer.encode(p, add_special_tokens=True)
        while len(ids) < target_len:
            ids = ids + ids
        prompt_ids.append(ids[:target_len])

    # 1) Reference: run each prompt isolated at B=1 using slot 0 (pages 0..pages_per_slot-1)
    ref_tokens: list[list[int]] = []
    ids_out_tt = ttnn.from_torch(
        torch.zeros(1, 1, 1, 32, dtype=torch.int32),
        device=device,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    for idx, pids in enumerate(prompt_ids):
        # Prefill prompt token-by-token through exact decode path (or chunked prefill into slot 0)
        # Prefill via model.prefill at slot 0 pages 0..pages_per_slot-1:
        seq_len = len(pids)
        h_pre = model.embed_input_ids(torch.tensor([pids], dtype=torch.long))
        pt_1 = ttnn.from_torch(
            torch.arange(pages_per_slot, dtype=torch.int32).reshape(1, -1),
            device=device,
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        model.reset_prefill_state()
        logits_pre = model(
            h_pre,
            is_decode=False,
            packed={"page_table": pt_1, "swa_page_table": pt_1, "chunk_start": 0, "logical_length": seq_len},
            last_token_only=True,
            argmax_ids_out=ids_out_tt,
        )
        ttnn.deallocate(h_pre)
        ttnn.deallocate(pt_1)
        first_tok = int(ttnn.to_torch(ids_out_tt).reshape(-1)[0].item())
        gen = [first_tok]
        pos = seq_len
        for _ in range(decode_steps - 1):
            pt_tt, cur_tt, meta_tt, pos_tt = _make_batch_tensors(device, model, 1, [pos], pages_per_slot, pages_per_slot)
            rp_host = _build_rope_packed_host(rope_cpu, [pos], 1)
            rp_tt = {
                lt: (
                    ttnn.from_torch(c, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
                    ttnn.from_torch(s, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
                )
                for lt, (c, s) in rp_host.items()
            }
            h_tt = ttnn.from_torch(_embed_padded_batch(model, [gen[-1]]), device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
            packed = {
                "position_idx": pos_tt,
                "cur_pos": cur_tt,
                "page_table": pt_tt,
                "swa_page_table": pt_tt,
                "batch_kv_meta": meta_tt,
                "swa_batch_kv_meta": meta_tt,
                "page_index": pos // PAGE_BLOCK_SIZE,
                "page_offset": pos % PAGE_BLOCK_SIZE,
                "p": 32,
                "real_p": 1,
                "rope_packed": rp_tt,
                "retain_tail": False,
            }
            model(h_tt, is_decode=True, packed=packed, argmax_ids_out=ids_out_tt)
            nxt = int(ttnn.to_torch(ids_out_tt).reshape(-1)[0].item())
            gen.append(nxt)
            pos += 1
            for t in (h_tt, pt_tt, cur_tt, meta_tt, pos_tt):
                ttnn.deallocate(t)
            for c, s in rp_tt.values():
                ttnn.deallocate(c)
                ttnn.deallocate(s)
        ref_tokens.append(gen)

    # 2) Concurrent B=6: prefill each prompt into its OWN disjoint slice [b*pages_per_slot .. (b+1)*pages_per_slot)
    #    then decode ALL 6 slots simultaneously in lockstep!
    slot_pos = []
    cur_toks = []
    for b, pids in enumerate(prompt_ids):
        seq_len = len(pids)
        base_pg = b * pages_per_slot
        h_pre = model.embed_input_ids(torch.tensor([pids], dtype=torch.long))
        pt_b = ttnn.from_torch(
            torch.arange(base_pg, base_pg + pages_per_slot, dtype=torch.int32).reshape(1, -1),
            device=device,
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        model.reset_prefill_state()
        model(
            h_pre,
            is_decode=False,
            packed={"page_table": pt_b, "swa_page_table": pt_b, "chunk_start": 0, "logical_length": seq_len},
            last_token_only=True,
            argmax_ids_out=ids_out_tt,
        )
        ttnn.deallocate(h_pre)
        ttnn.deallocate(pt_b)
        cur_toks.append(int(ttnn.to_torch(ids_out_tt).reshape(-1)[0].item()))
        slot_pos.append(seq_len)

    batched_tokens = [[t] for t in cur_toks]
    for _ in range(decode_steps - 1):
        pt_tt, cur_tt, meta_tt, pos_tt = _make_batch_tensors(device, model, batch_size, slot_pos, pages_per_slot, pages_per_slot)
        rp_host = _build_rope_packed_host(rope_cpu, slot_pos, batch_size)
        rp_tt = {
            lt: (
                ttnn.from_torch(c, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
                ttnn.from_torch(s, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            )
            for lt, (c, s) in rp_host.items()
        }
        h_tt = ttnn.from_torch(_embed_padded_batch(model, cur_toks), device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        packed = {
            "position_idx": pos_tt,
            "cur_pos": cur_tt,
            "page_table": pt_tt,
            "swa_page_table": pt_tt,
            "batch_kv_meta": meta_tt,
            "swa_batch_kv_meta": meta_tt,
            "page_index": max(slot_pos) // PAGE_BLOCK_SIZE,
            "page_offset": 0,
            "p": 32,
            "real_p": batch_size,
            "rope_packed": rp_tt,
            "retain_tail": False,
        }
        model(h_tt, is_decode=True, packed=packed, argmax_ids_out=ids_out_tt)
        got = ttnn.to_torch(ids_out_tt).reshape(-1)[:batch_size].tolist()
        cur_toks = [int(x) for x in got]
        for b in range(batch_size):
            batched_tokens[b].append(cur_toks[b])
            slot_pos[b] += 1
        for t in (h_tt, pt_tt, cur_tt, meta_tt, pos_tt):
            ttnn.deallocate(t)
        for c, s in rp_tt.values():
            ttnn.deallocate(c)
            ttnn.deallocate(s)

    ttnn.deallocate(ids_out_tt)
    exact_matches = sum(int(r == g) for r, g in zip(ref_tokens, batched_tokens))
    tok_matches = sum(sum(int(a == c) for a, c in zip(r, g)) for r, g in zip(ref_tokens, batched_tokens))
    tok_total = batch_size * decode_steps
    print(
        f"[parity] B={batch_size} concurrent vs isolated B=1: "
        f"{exact_matches}/{batch_size} sequences exact, {tok_matches}/{tok_total} tokens identical",
        flush=True,
    )
    for b in range(batch_size):
        if ref_tokens[b] != batched_tokens[b]:
            print(f"  slot {b} DIFF: ref={ref_tokens[b]} vs batch={batched_tokens[b]}", flush=True)
    return {
        "batch_size": batch_size,
        "decode_steps": decode_steps,
        "exact_sequences": exact_matches,
        "token_matches": tok_matches,
        "token_total": tok_total,
    }


def bench_point(
    device,
    model: MuseGlimmerModel,
    rope_cpu: dict,
    *,
    batch_size: int,
    ctx_len: int,
    pages_per_slot: int,
    steps: int = 32,
) -> dict:
    """Measure traced device-only AND full end-to-end multi-slot decode speed for (B, ctx_len)."""
    max_slot_pages = max(pages_per_slot, (ctx_len + steps + PAGE_BLOCK_SIZE) // PAGE_BLOCK_SIZE)
    assert max_slot_pages <= pages_per_slot, f"ctx={ctx_len}+{steps} exceeds pages_per_slot={pages_per_slot}"
    slot_pos = [ctx_len + (b % 7) for b in range(batch_size)]
    cur_toks = [100 + b * 17 for b in range(batch_size)]

    pt_tt, cur_tt, meta_tt, pos_tt = _make_batch_tensors(device, model, batch_size, slot_pos, pages_per_slot, pages_per_slot)
    rp_host = _build_rope_packed_host(rope_cpu, slot_pos, batch_size)
    rp_tt = {
        lt: (
            ttnn.from_torch(c, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            ttnn.from_torch(s, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
        )
        for lt, (c, s) in rp_host.items()
    }
    h_tt = ttnn.from_torch(_embed_padded_batch(model, cur_toks), device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    ids_out_tt = ttnn.from_torch(
        torch.zeros(1, 1, 1, 32, dtype=torch.int32),
        device=device,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    packed = {
        "position_idx": pos_tt,
        "cur_pos": cur_tt,
        "page_table": pt_tt,
        "swa_page_table": pt_tt,
        "batch_kv_meta": meta_tt,
        "swa_batch_kv_meta": meta_tt,
        "page_index": ctx_len // PAGE_BLOCK_SIZE,
        "page_offset": 0,
        "p": 32,
        "real_p": batch_size,
        "rope_packed": rp_tt,
        "retain_tail": False,
    }

    # Warmup compile before trace capture (clone h_tt because MuseGlimmerModel consumes its input tensor)
    model(ttnn.clone(h_tt, memory_config=ttnn.DRAM_MEMORY_CONFIG), is_decode=True, packed=packed, argmax_ids_out=ids_out_tt)
    ttnn.synchronize_device(device)

    tid = ttnn.begin_trace_capture(device, cq_id=0)
    model(ttnn.clone(h_tt, memory_config=ttnn.DRAM_MEMORY_CONFIG), is_decode=True, packed=packed, argmax_ids_out=ids_out_tt)
    ttnn.end_trace_capture(device, tid, cq_id=0)
    ttnn.execute_trace(device, tid, cq_id=0, blocking=True)

    # 1) Pure traced device latency (no H2D/D2H)
    t0 = time.perf_counter()
    for _ in range(steps):
        ttnn.execute_trace(device, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(device)
    dev_ms = (time.perf_counter() - t0) * 1000.0 / steps

    # 2) Full end-to-end serving step latency (host embed + RoPE/meta H2D + trace replay + argmax D2H)
    cur_host = torch.full((32,), -1, dtype=torch.int32)
    meta_host = torch.full((1, 64), -1, dtype=torch.int32)
    t1 = time.perf_counter()
    for step in range(steps):
        for b in range(batch_size):
            pos = slot_pos[b] + step
            cur_host[b] = pos
            meta_host[0, 2 * b] = b * pages_per_slot + (pos // PAGE_BLOCK_SIZE)
            meta_host[0, 2 * b + 1] = pos % PAGE_BLOCK_SIZE
        h_step = ttnn.from_torch(_embed_padded_batch(model, cur_toks), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        ttnn.copy_host_to_device_tensor(h_step, h_tt)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(cur_host, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT), cur_tt)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(meta_host, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT), meta_tt)
        rp_step = _build_rope_packed_host(rope_cpu, [slot_pos[b] + step for b in range(batch_size)], batch_size)
        for lt, (c_h, s_h) in rp_step.items():
            c_dev, s_dev = rp_tt[lt]
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(c_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), c_dev)
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(s_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), s_dev)
        ttnn.execute_trace(device, tid, cq_id=0, blocking=True)
        got = ttnn.to_torch(ids_out_tt).reshape(-1)[:batch_size].tolist()
        cur_toks = [int(x) for x in got]
    e2e_ms = (time.perf_counter() - t1) * 1000.0 / steps

    ttnn.release_trace(device, tid)
    for t in (h_tt, pt_tt, cur_tt, meta_tt, pos_tt, ids_out_tt):
        ttnn.deallocate(t)
    for c, s in rp_tt.values():
        ttnn.deallocate(c)
        ttnn.deallocate(s)

    per_slot_dev = 1000.0 / dev_ms
    agg_dev = batch_size * per_slot_dev
    per_slot_e2e = 1000.0 / e2e_ms
    agg_e2e = batch_size * per_slot_e2e
    print(
        f"  ctx={ctx_len:5d} | B={batch_size:2d} | dev={dev_ms:6.2f} ms ({per_slot_dev:5.2f}/slot, {agg_dev:6.1f} agg tok/s) "
        f"| e2e={e2e_ms:6.2f} ms ({per_slot_e2e:5.2f}/slot, {agg_e2e:6.1f} agg tok/s)",
        flush=True,
    )
    return {
        "ctx_len": ctx_len,
        "batch_size": batch_size,
        "dev_ms": round(dev_ms, 3),
        "e2e_ms": round(e2e_ms, 3),
        "per_slot_dev_tps": round(per_slot_dev, 2),
        "agg_dev_tps": round(agg_dev, 2),
        "per_slot_e2e_tps": round(per_slot_e2e, 2),
        "agg_e2e_tps": round(agg_e2e, 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--cache-path", type=Path, required=True)
    parser.add_argument("--lm-head-dtype", choices=("bfp8", "bfp4"), default="bfp8")
    parser.add_argument("--pool-tokens", type=int, default=409600, help="Total shared KV pool tokens (default 409600 = 6400 pages, fits 6x64K+steps)")
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    os.environ["TT_CACHE_PATH"] = str(args.cache_path)
    bfp8_cache = args.cache_path / "tensor_cache_muse_glimmer_15_single_device_bfp8"
    bfp4_cache = args.cache_path / "tensor_cache_muse_glimmer_15_single_device_bfp4"
    tensor_cache_dir = str(bfp8_cache if bfp8_cache.is_dir() else args.cache_path)
    mlp_cache_dir = str(bfp4_cache if bfp4_cache.is_dir() else tensor_cache_dir)
    model_args = MuseGlimmerModelArgs.from_hf_path(args.model_path)
    state_dict = MuseGlimmerModelArgs.load_state_dict(args.model_path)
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_path))

    lm_dt = ttnn.bfloat4_b if args.lm_head_dtype == "bfp4" else ttnn.bfloat8_b
    k8v4 = (ttnn.bfloat8_b, ttnn.bfloat4_b)
    total_pages = args.pool_tokens // PAGE_BLOCK_SIZE

    dev = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), trace_region_size=128_000_000)
    try:
        model = MuseGlimmerModel(
            dev,
            model_args,
            state_dict,
            attention_dtype=ttnn.bfloat4_b,
            mlp_dtype=ttnn.bfloat4_b,
            lm_head_dtype=lm_dt,
            tensor_cache_path=tensor_cache_dir,
            mlp_cache_path=mlp_cache_dir,
            max_seq_len=args.pool_tokens,
            create_kv_cache=True,
            kv_cache_dtype=k8v4,
            global_kv_cache_dtype=k8v4,
            stream_decode=True,
            swa_ring_buffer=False,
            tree_verify=False,
        )
        # Keep host copies of 2D RoPE caches for fast per-slot gather during serving steps
        rope_cpu = {
            lt: (ttnn.to_torch(c).to(torch.bfloat16).contiguous(), ttnn.to_torch(s).to(torch.bfloat16).contiguous())
            for lt, (c, s) in model.rope_caches_2d.items()
        }

        parity = verify_multislot_parity(dev, model, tokenizer, rope_cpu, batch_size=6, decode_steps=8, pages_per_slot=8)
        assert parity["token_matches"] == parity["token_total"], f"Multi-slot parity failed: {parity}"

        sweep_plan = [
            (256, [1, 2, 4, 6, 8, 16, 32]),
            (4096, [1, 2, 4, 6, 8, 16, 32]),
            (16384, [1, 2, 4, 6, 8, 16]),
            (65536, [1, 2, 4, 6]),
        ]
        results = []
        print(f"\n=== Blackhole p150a Multi-Slot Concurrency Sweep (All-BFP4, lm_head={args.lm_head_dtype}, KV=k8v4, pool={args.pool_tokens} tok) ===", flush=True)
        for ctx_len, batches in sweep_plan:
            for b in batches:
                pps = total_pages // b
                if pps * PAGE_BLOCK_SIZE < ctx_len + args.steps + 64:
                    continue
                res = bench_point(dev, model, rope_cpu, batch_size=b, ctx_len=ctx_len, pages_per_slot=pps, steps=args.steps)
                results.append(res)

        payload = {
            "model_path": str(args.model_path),
            "lm_head_dtype": args.lm_head_dtype,
            "pool_tokens": args.pool_tokens,
            "kv_dtype": "k8v4",
            "parity": parity,
            "results": results,
        }
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(f"Saved concurrency results -> {args.out_json}", flush=True)
    finally:
        ttnn.close_mesh_device(dev)
        state_dict.close()


if __name__ == "__main__":
    main()
