# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Target model prefill + packed decode + custom packed_kv_update parity tests on p150a."""

from __future__ import annotations

import pytest
import torch
import ttnn
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextModel

from muse_glimmer.tt.model import MuseGlimmerModel
from muse_glimmer.tt.model_config import MuseGlimmerModelArgs
from muse_glimmer.utils.pcc import comp_pcc


@pytest.fixture(scope="module")
def mesh_device():
    dev = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), trace_region_size=64_000_000)
    yield dev
    ttnn.close_mesh_device(dev)


@pytest.mark.parametrize(
    "attention_dtype,mlp_dtype,min_prefill_pcc,min_decode_pcc,min_top1",
    [
        (ttnn.bfloat16, ttnn.bfloat16, 0.99, 0.98, 0.75),
        (ttnn.bfloat8_b, ttnn.bfloat8_b, 0.98, 0.97, 0.70),
        (ttnn.bfloat8_b, ttnn.bfloat4_b, 0.87, 0.82, 0.35),
    ],
    ids=["bf16-reference", "bfp8-correctness", "production-bfp4-mlp"],
)
def test_target_model_prefill_and_packed_decode_pcc(
    mesh_device, tmp_path, attention_dtype, mlp_dtype, min_prefill_pcc, min_decode_pcc, min_top1
):
    torch.manual_seed(0)
    config = MuseGlimmerTextConfig(
        vocab_size=320,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        max_position_embeddings=256,
        sliding_window=128,
        layer_types=["sliding_attention"] * 3 + ["full_attention"],
        layer_rope_theta=[500000.0] * 3 + [0.0],
        rope_parameters={"rope_type": "default", "rope_theta": 500000.0},
        bos_token_id=1,
        eos_token_id=2,
    )
    reference = MuseGlimmerTextModel(config).eval().to(torch.bfloat16)
    lm_head = torch.nn.Linear(config.hidden_size, config.vocab_size, bias=False).to(torch.bfloat16)
    state_dict = {f"model.language_model.{k}": v for k, v in reference.state_dict().items()}
    state_dict["lm_head.weight"] = lm_head.weight

    tt_config = MuseGlimmerModelArgs.from_hf_config(config)
    model = MuseGlimmerModel(
        device=mesh_device,
        hf_config=tt_config,
        state_dict=state_dict,
        attention_dtype=attention_dtype,
        mlp_dtype=mlp_dtype,
        lm_head_dtype=attention_dtype,
        tensor_cache_path=str(tmp_path / "target_cache"),
        mlp_cache_path=str(tmp_path / "target_mlp_cache"),
        max_seq_len=256,
        create_kv_cache=True,
    )

    prompt_len = 64
    verify_len = 16
    all_ids = torch.randint(0, config.vocab_size, (1, prompt_len + verify_len), dtype=torch.int64)
    with torch.no_grad():
        expected_hidden = reference(input_ids=all_ids, use_cache=False).last_hidden_state
        expected_logits = lm_head(expected_hidden) * config.output_multiplier
        expected_logits = config.final_logit_softcapping * torch.tanh(expected_logits / config.final_logit_softcapping)

    # 1) Prefill first 64 tokens
    prefill_logits_tt = model(
        model.embed_input_ids(all_ids[:, :prompt_len]),
        is_decode=False,
        packed={"page_table": model.page_table, "chunk_start": 0, "logical_length": prompt_len},
    )
    prefill_logits = ttnn.to_torch(prefill_logits_tt).squeeze(0).float()
    ttnn.deallocate(prefill_logits_tt)
    ok, pcc = comp_pcc(expected_logits[:, :prompt_len].float(), prefill_logits, min_prefill_pcc)
    top1 = (expected_logits[:, :prompt_len].argmax(-1) == prefill_logits.argmax(-1)).float().mean().item()
    print(f"[{mlp_dtype}] prefill PCC={pcc:.6f} top1={top1:.2%}")
    assert ok, f"Prefill PCC too low: {pcc}"
    assert top1 >= min_top1

    # 2) Packed decode verify for next 16 tokens (exercises custom packed_kv_update.cpp kernel!)
    physical_p = 32
    verify_ids = all_ids[:, prompt_len:]
    emb = model.raw_token_embeddings(verify_ids).float()
    emb *= torch.rsqrt(emb.square().mean(dim=-1, keepdim=True) + model.embed_norm_eps)
    emb = torch.nn.functional.pad(emb.to(torch.bfloat16), (0, 0, 0, physical_p - verify_len))
    hidden_tt = ttnn.from_torch(emb.unsqueeze(0), device=mesh_device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)

    positions = torch.zeros(1, physical_p, dtype=torch.int32)
    positions[0, :verify_len] = torch.arange(prompt_len, prompt_len + verify_len, dtype=torch.int32)
    position_idx = ttnn.from_torch(positions, device=mesh_device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
    cur_positions = torch.full((physical_p,), -1, dtype=torch.int32)
    cur_positions[:verify_len] = positions[0, :verify_len]
    cur_pos = ttnn.from_torch(cur_positions, device=mesh_device, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)
    decode_page_table = ttnn.from_torch(
        torch.arange(256 // 64, dtype=torch.int32).reshape(1, -1).repeat(physical_p, 1),
        device=mesh_device,
        dtype=ttnn.int32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
    )
    rope_packed = {}
    for layer_type, (cos_c, sin_c) in model.rope_caches_2d.items():
        rope_packed[layer_type] = (
            ttnn.unsqueeze_to_4D(ttnn.embedding(position_idx, cos_c, layout=ttnn.TILE_LAYOUT)),
            ttnn.unsqueeze_to_4D(ttnn.embedding(position_idx, sin_c, layout=ttnn.TILE_LAYOUT)),
        )

    verify_logits_tt = model(
        hidden_tt,
        is_decode=True,
        packed={
            "p": physical_p,
            "real_p": verify_len,
            "position_idx": position_idx,
            "cur_pos": cur_pos,
            "page_index": prompt_len // 64,
            "page_offset": prompt_len % 64,
            "rope_packed": rope_packed,
            "page_table": decode_page_table,
            "retain_tail": False,
        },
    )
    verify_logits = ttnn.to_torch(verify_logits_tt)[0, 0, :verify_len].float()
    ttnn.deallocate(verify_logits_tt)
    ok2, pcc2 = comp_pcc(expected_logits[0, prompt_len:].float(), verify_logits, min_decode_pcc)
    top1_2 = (expected_logits[0, prompt_len:].argmax(-1) == verify_logits.argmax(-1)).float().mean().item()
    print(f"[{mlp_dtype}] packed decode PCC={pcc2:.6f} top1={top1_2:.2%}")
    assert ok2, f"Packed decode PCC too low: {pcc2}"
    assert top1_2 >= min_top1
