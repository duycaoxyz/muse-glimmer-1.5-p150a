# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DFlash2 parity tests (synthetic + real Muse-Glimmer-1.5-30B-assistant checkpoint) on p150a."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch
import ttnn
from safetensors.torch import save_file

from muse_glimmer.reference.dflash2 import (
    DFlash2Config as RefDFlash2Config,
    DFlash2Drafter as RefDFlash2Drafter,
    load_dflash2,
)
from muse_glimmer.tt.dflash2 import DFlash2Config, DFlash2Drafter
from muse_glimmer.tt.dflash2.conv import clear_conv_caches
from muse_glimmer.tt.dflash2.rope import build_rope_cache
from muse_glimmer.utils.pcc import comp_pcc


REAL_ASSISTANT_DIR = Path(
    os.getenv("MUSE_ASSISTANT_DIR", "./weights/Muse-Glimmer-1.5-30B-assistant")
)


@pytest.fixture(scope="module")
def mesh_device():
    dev = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), trace_region_size=128_000_000)
    yield dev
    clear_conv_caches()
    ttnn.close_mesh_device(dev)


@pytest.mark.parametrize(
    "attention_dtype,mlp_dtype,fc_dtype,min_pcc",
    [
        (ttnn.bfloat16, ttnn.bfloat16, ttnn.bfloat16, 0.999),
        (ttnn.bfloat8_b, ttnn.bfloat4_b, ttnn.bfloat8_b, 0.995),
    ],
    ids=["bf16-reference", "production-mixed"],
)
def test_synthetic_dflash2_eager_and_fixed_pcc(mesh_device, tmp_path, attention_dtype, mlp_dtype, fc_dtype, min_pcc):
    torch.manual_seed(0)
    ref_cfg = RefDFlash2Config(
        vocab_size=320,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        rms_norm_eps=1e-5,
        rope_theta=500000.0,
        sliding_window=128,
        block_size=16,
        mask_token_id=318,
        target_layer_ids=[0, 1],
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=64,
        selector_top_k=16,
        output_multiplier=0.19611613513818404,
        final_logit_softcapping=20.0,
    )
    reference = RefDFlash2Drafter(ref_cfg).eval().to(torch.bfloat16)
    with torch.no_grad():
        for layer in reference.layers:
            torch.nn.init.normal_(layer.attention_conv.base_kernel, std=0.05)
            torch.nn.init.normal_(layer.mlp_conv.base_kernel, std=0.05)
    raw_sd = {}
    for k, v in reference.state_dict().items():
        if k == "candidate_selector.predecessor_codebook.weight":
            raw_sd["candidate_selector.predecessor_codebook"] = v.contiguous()
        elif k == "candidate_selector.successor_codebook.weight":
            raw_sd["candidate_selector.successor_codebook"] = v.contiguous()
        else:
            raw_sd[k] = v.contiguous()
    save_file(raw_sd, tmp_path / "model.safetensors")

    cfg = DFlash2Config(
        block_size=16,
        mask_token_id=318,
        target_layer_ids=(0, 1),
        hidden_size=256,
        intermediate_size=512,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        num_hidden_layers=2,
        rms_norm_eps=1e-5,
        hidden_act="silu",
        max_position_embeddings=128,
        rope_theta=500000.0,
        rope_type="default",
        sliding_window=128,
        vocab_size=320,
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=64,
        selector_top_k=16,
        output_multiplier=0.19611613513818404,
        final_logit_softcapping=20.0,
    )

    context = torch.randn(1, 17, cfg.fc_in_features, dtype=torch.bfloat16)
    noise = torch.randn(1, cfg.block_size, cfg.hidden_size, dtype=torch.bfloat16)
    positions = torch.arange(context.shape[1] + cfg.block_size).unsqueeze(0)
    lm_head_w = torch.randn(cfg.vocab_size, cfg.hidden_size, dtype=torch.bfloat16) * 0.05
    anchor_id = 42

    with torch.no_grad():
        ref_hidden = reference(noise, context, positions)
        ref_logits = reference.compute_logits(ref_hidden[:, 1:], lm_head_w)
        ref_path, _ = reference.propose_greedy(
            ref_hidden[:, 1:], ref_logits, torch.tensor([anchor_id], dtype=torch.long)
        )
        ref_drafts = ref_path[0].tolist()

    target_lm_head = ttnn.from_torch(
        lm_head_w.transpose(-2, -1).unsqueeze(0).unsqueeze(0).contiguous(),
        device=mesh_device,
        layout=ttnn.TILE_LAYOUT,
        dtype=ttnn.bfloat16,
    )
    drafter = DFlash2Drafter(
        mesh_device=mesh_device,
        config=cfg,
        safetensors_dir=str(tmp_path),
        cache_dir=str(tmp_path / "tt_cache"),
        target_lm_head=target_lm_head,
        attention_dtype=attention_dtype,
        mlp_dtype=mlp_dtype,
        fc_dtype=fc_dtype,
    )

    def to_tt(t):
        return ttnn.from_torch(t.unsqueeze(0).contiguous(), device=mesh_device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)

    cos, sin = build_rope_cache(positions, cfg.head_dim, cfg.rope_theta)
    cache = drafter.init_anchor_cache()
    drafter.append_anchors(cache, to_tt(context))

    # 1) Eager decode_step parity
    eager_h_tt, eager_logits_tt, eager_hp_tt = drafter.decode_step(cache, to_tt(noise), to_tt(cos), to_tt(sin))
    eager_h = ttnn.to_torch(eager_h_tt)[0, 0].float()
    eager_logits = ttnn.to_torch(eager_logits_tt)[0, 0].float()
    ok_h, pcc_h = comp_pcc(ref_hidden[0, 1:].float(), eager_h, min_pcc)
    ok_l, pcc_l = comp_pcc(ref_logits[0].float(), eager_logits, min_pcc)
    print(f"[{mlp_dtype}] synthetic eager hidden PCC={pcc_h:.6f}, logits PCC={pcc_l:.6f}")
    assert ok_h, f"Eager hidden PCC {pcc_h}"
    assert ok_l, f"Eager logits PCC {pcc_l}"

    # 2) Fixed-cache traced-path propose parity + HostCandidateSelector
    fixed_cache = drafter.alloc_fixed_anchor_caches(64)
    valid, _ = drafter.prepare_fixed_anchor_caches(cache, fixed_cache, max_new_tokens=16)
    assert valid == 17
    fixed_cos, fixed_sin = build_rope_cache(torch.arange(64).unsqueeze(0), cfg.head_dim, cfg.rope_theta)
    write_idxs = [
        ttnn.from_torch(torch.tensor([valid + p], dtype=torch.int32), device=mesh_device, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)
        for p in range(cfg.block_size)
    ]
    mask = torch.full((1, 1, cfg.num_attention_heads * cfg.block_size, 64), -1e9)
    mask[..., : valid + cfg.block_size] = 0
    noise_padded = torch.nn.functional.pad(noise, (0, 0, 0, 32 - cfg.block_size))
    vals_tt, ids_tt, hp_tt = drafter.fixed_propose_forward(
        to_tt(noise_padded),
        fixed_cache,
        write_idxs,
        to_tt(cos[:, context.shape[1] :]),
        to_tt(sin[:, context.shape[1] :]),
        to_tt(fixed_cos),
        to_tt(fixed_sin),
        to_tt(mask.to(torch.bfloat16).squeeze(0)),
    )
    tt_drafts = drafter.select_draft_tokens(vals_tt, ids_tt, hp_tt, anchor_id)
    matches = sum(a == b for a, b in zip(ref_drafts, tt_drafts))
    print(f"[{mlp_dtype}] synthetic fixed-cache selector agreement: {matches}/{len(ref_drafts)} (ref={ref_drafts[:6]}, tt={tt_drafts[:6]})")
    if mlp_dtype == ttnn.bfloat16:
        assert matches >= len(ref_drafts) - 1, f"BF16 selector mismatch: {ref_drafts} vs {tt_drafts}"
    else:
        assert matches >= len(ref_drafts) - 3, f"Mixed selector mismatch: {ref_drafts} vs {tt_drafts}"


@pytest.mark.skipif(not (REAL_ASSISTANT_DIR / "model.safetensors").is_file(), reason="Real assistant weights not present")
@pytest.mark.parametrize(
    "mlp_dtype,min_pcc",
    [
        (ttnn.bfloat8_b, 0.99),
        (ttnn.bfloat4_b, 0.94),
    ],
    ids=["real-dflash2-bfp8-mlp", "real-dflash2-bfp4-mlp"],
)
def test_real_dflash2_checkpoint_pcc(mesh_device, tmp_path, mlp_dtype, min_pcc):
    """Compare real 5-layer Muse-Glimmer-1.5-30B-assistant on p150a against CPU PyTorch reference."""
    torch.manual_seed(123)
    ref_model, ref_cfg = load_dflash2(str(REAL_ASSISTANT_DIR), dtype=torch.bfloat16)
    cfg = DFlash2Config.from_hf_path(REAL_ASSISTANT_DIR)

    # Realistic embedding-scale noise ([anchor, mask*15]) + context taps matching PR #68277 test_dflash2_drafter.py
    ctx_len = 48
    context = torch.randn(1, ctx_len, cfg.fc_in_features, dtype=torch.bfloat16) * 0.5
    anchor_vec = torch.randn(1, 1, cfg.hidden_size, dtype=torch.bfloat16) * 0.02
    mask_vec = torch.randn(1, 1, cfg.hidden_size, dtype=torch.bfloat16) * 0.02
    noise = torch.cat([anchor_vec, mask_vec.repeat(1, cfg.block_size - 1, 1)], dim=1)
    positions = torch.arange(ctx_len + cfg.block_size).unsqueeze(0)
    with torch.no_grad():
        ref_hidden = ref_model(noise, context, positions)
        ref_hp = ref_model.candidate_selector.hidden_projection(ref_hidden[:, 1:])
    del ref_model

    # Dummy small vocab lm_head just to exercise the full pipeline without loading 55GB target yet
    dummy_lm_head = ttnn.from_torch(
        torch.randn(1, 1, cfg.hidden_size, 202048, dtype=torch.bfloat16) * 0.02,
        device=mesh_device,
        layout=ttnn.TILE_LAYOUT,
        dtype=ttnn.bfloat8_b,
    )
    dtype_tag = "bfp8" if mlp_dtype == ttnn.bfloat8_b else "bfp4"
    cache_root = Path(os.getenv("MUSE_TEST_CACHE_DIR", str(REAL_ASSISTANT_DIR)))
    cache_dir = cache_root / f"tensor_cache_muse_glimmer_15_dflash2_attn_bfp8_mlp_{dtype_tag}"
    drafter = DFlash2Drafter(
        mesh_device=mesh_device,
        config=cfg,
        safetensors_dir=str(REAL_ASSISTANT_DIR),
        cache_dir=str(cache_dir),
        target_lm_head=dummy_lm_head,
        attention_dtype=ttnn.bfloat8_b,
        mlp_dtype=mlp_dtype,
        fc_dtype=ttnn.bfloat8_b,
    )

    def to_tt(t):
        return ttnn.from_torch(t.unsqueeze(0).contiguous(), device=mesh_device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)

    cos, sin = build_rope_cache(positions, cfg.head_dim, cfg.rope_theta)
    cache = drafter.init_anchor_cache()
    drafter.append_anchors(cache, to_tt(context))

    # Check eager decode_step hidden + hidden_proj PCC
    eager_h_tt, eager_logits_tt, eager_hp_tt = drafter.decode_step(cache, to_tt(noise), to_tt(cos), to_tt(sin))
    eager_h = ttnn.to_torch(eager_h_tt)[0, 0].float()
    eager_hp = ttnn.to_torch(eager_hp_tt)[0, 0].float()
    ttnn.deallocate(eager_h_tt)
    ttnn.deallocate(eager_logits_tt)
    ttnn.deallocate(eager_hp_tt)

    ok_h, pcc_h = comp_pcc(ref_hidden[0, 1:].float(), eager_h, min_pcc)
    ok_hp, pcc_hp = comp_pcc(ref_hp[0].float(), eager_hp, min_pcc)
    print(f"[REAL {dtype_tag}] 5-layer hidden PCC={pcc_h:.6f}, selector hidden_proj PCC={pcc_hp:.6f}")

    # Also test fixed_propose_forward + chunked topk over full 202,048 vocab + HostCandidateSelector!
    fixed_cache = drafter.alloc_fixed_anchor_caches(256)
    valid, _ = drafter.prepare_fixed_anchor_caches(cache, fixed_cache, max_new_tokens=32)
    fixed_cos, fixed_sin = build_rope_cache(torch.arange(256).unsqueeze(0), cfg.head_dim, cfg.rope_theta)
    write_idxs = [
        ttnn.from_torch(torch.tensor([valid + p], dtype=torch.int32), device=mesh_device, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)
        for p in range(cfg.block_size)
    ]
    mask = torch.full((1, 1, cfg.num_attention_heads * cfg.block_size, 256), -1e9)
    mask[..., : valid + cfg.block_size] = 0
    noise_padded = torch.nn.functional.pad(noise, (0, 0, 0, 32 - cfg.block_size))
    vals_tt, ids_tt, hp_tt = drafter.fixed_propose_forward(
        to_tt(noise_padded),
        fixed_cache,
        write_idxs,
        to_tt(cos[:, ctx_len:]),
        to_tt(sin[:, ctx_len:]),
        to_tt(fixed_cos),
        to_tt(fixed_sin),
        to_tt(mask.to(torch.bfloat16).squeeze(0)),
    )
    fixed_hp = ttnn.to_torch(hp_tt)[0, 0, 1 : cfg.block_size].float()
    ok_fhp, pcc_fhp = comp_pcc(ref_hp[0].float(), fixed_hp, min_pcc)
    drafts = drafter.select_draft_tokens(vals_tt, ids_tt, hp_tt, anchor_id=100)
    print(f"[REAL {dtype_tag}] fixed_propose hidden_proj PCC={pcc_fhp:.6f}, 202K-vocab topk drafts={drafts[:6]}")
    assert len(drafts) == cfg.block_size - 1
    assert all(0 <= d < cfg.vocab_size for d in drafts)
    assert ok_h, f"Real DFlash2 hidden PCC {pcc_h} < {min_pcc}"
    assert ok_hp, f"Real DFlash2 hidden_proj PCC {pcc_hp} < {min_pcc}"
    assert ok_fhp, f"Real DFlash2 fixed_propose hidden_proj PCC {pcc_fhp} < {min_pcc}"

    # Verify trace capture & replay on real 5-layer DFlash2 (catches any trace-unsafe ops early!)
    if mlp_dtype == ttnn.bfloat8_b:
        out_vals = ttnn.clone(vals_tt, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        out_ids = ttnn.clone(ids_tt, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        out_hp = ttnn.clone(hp_tt, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(vals_tt)
        ttnn.deallocate(ids_tt)
        ttnn.deallocate(hp_tt)
        noise_tt = to_tt(noise_padded)
        cos_q_tt = to_tt(cos[:, ctx_len:])
        sin_q_tt = to_tt(sin[:, ctx_len:])
        fcos_tt = to_tt(fixed_cos)
        fsin_tt = to_tt(fixed_sin)
        mask_tt = to_tt(mask.to(torch.bfloat16).squeeze(0))

        def trace_body():
            v, i, h = drafter.fixed_propose_forward(
                noise_tt, fixed_cache, write_idxs, cos_q_tt, sin_q_tt, fcos_tt, fsin_tt, mask_tt
            )
            ttnn.copy(v, out_vals)
            ttnn.copy(i, out_ids)
            ttnn.copy(h, out_hp)
            ttnn.deallocate(v)
            ttnn.deallocate(i)
            ttnn.deallocate(h)

        trace_body()
        ttnn.synchronize_device(mesh_device)
        tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
        trace_body()
        ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
        ttnn.synchronize_device(mesh_device)
        ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
        traced_drafts = drafter.select_draft_tokens(out_vals, out_ids, out_hp, anchor_id=100)
        ttnn.release_trace(mesh_device, tid)
        print(f"[REAL {dtype_tag}] trace replay drafts={traced_drafts[:6]} (matches eager fixed={traced_drafts == drafts})")
        assert traced_drafts == drafts, f"Traced DFlash2 mismatch: {traced_drafts} vs {drafts}"
