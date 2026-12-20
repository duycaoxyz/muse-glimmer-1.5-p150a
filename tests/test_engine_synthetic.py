# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Full Engine + 3-trace capture + Path A vs Path B greedy parity + HTTP API test (synthetic weights)."""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest
import torch
import ttnn
from fastapi.testclient import TestClient
from safetensors.torch import save_file
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextModel

from muse_glimmer.reference.dflash2 import (
    DFlash2Config as RefDFlash2Config,
    DFlash2Drafter as RefDFlash2Drafter,
)
from muse_glimmer.server.server import Engine, build_app
from muse_glimmer.tt.dflash2.conv import clear_conv_caches


class _DummyTokenizer:
    def apply_chat_template(self, messages, **_kwargs):
        # Prefix-preserving synthetic tokenizer (turn 1 = 73 tokens -> 64 chunked + 9 packed; turn 2 extends turn 1)
        tokens: list[int] = []
        for idx, m in enumerate(messages):
            chunk_text = f"{m.get('role')}:{m.get('content', '')}"
            chunk = [((ord(ch) * 7 + i * 13) % 250) + 10 for i, ch in enumerate(chunk_text)]
            if idx == 0:
                while len(chunk) < 73:
                    chunk.append((len(chunk) * 17 + 5) % 250 + 10)
            tokens.extend(chunk)
        return torch.tensor([tokens], dtype=torch.long)

    def decode(self, token_ids, **_kwargs):
        return " ".join(f"tok{int(t)}" for t in token_ids)

    def parse_response(self, response, **_kwargs):
        if isinstance(response, list):
            text = self.decode(response)
        else:
            text = str(response)
        return {"role": "assistant", "content": text}


class _DummyGenConfig:
    eos_token_id = [200001, 200008]


def _make_synthetic_checkpoints(tmp_path):
    torch.manual_seed(7)
    target_dir = tmp_path / "target"
    asst_dir = tmp_path / "assistant"
    target_dir.mkdir()
    asst_dir.mkdir()

    t_cfg = MuseGlimmerTextConfig(
        vocab_size=320,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        max_position_embeddings=512,
        sliding_window=128,
        layer_types=["sliding_attention"] * 3 + ["full_attention"],
        layer_rope_theta=[500000.0] * 3 + [0.0],
        rope_parameters={"rope_type": "default", "rope_theta": 500000.0},
        bos_token_id=1,
        eos_token_id=2,
    )
    target_ref = MuseGlimmerTextModel(t_cfg).eval().to(torch.bfloat16)
    lm_head = torch.nn.Linear(256, 320, bias=False).to(torch.bfloat16)
    t_sd = {f"model.language_model.{k}": v.contiguous() for k, v in target_ref.state_dict().items()}
    t_sd["lm_head.weight"] = lm_head.weight.contiguous()
    save_file(t_sd, target_dir / "model.safetensors")
    (target_dir / "config.json").write_text(json.dumps({"text_config": t_cfg.to_dict()}), encoding="utf-8")

    a_cfg = RefDFlash2Config(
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
        target_layer_ids=[0, 2],
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=64,
        selector_top_k=16,
        output_multiplier=t_cfg.output_multiplier,
        final_logit_softcapping=t_cfg.final_logit_softcapping,
    )
    asst_ref = RefDFlash2Drafter(a_cfg).eval().to(torch.bfloat16)
    with torch.no_grad():
        for layer in asst_ref.layers:
            torch.nn.init.normal_(layer.attention_conv.base_kernel, std=0.05)
            torch.nn.init.normal_(layer.mlp_conv.base_kernel, std=0.05)
    a_sd = {}
    for k, v in asst_ref.state_dict().items():
        if k == "candidate_selector.predecessor_codebook.weight":
            a_sd["candidate_selector.predecessor_codebook"] = v.contiguous()
        elif k == "candidate_selector.successor_codebook.weight":
            a_sd["candidate_selector.successor_codebook"] = v.contiguous()
        else:
            a_sd[k] = v.contiguous()
    save_file(a_sd, asst_dir / "model.safetensors")
    (asst_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["DFlash2DraftModel"],
                "hidden_size": 256,
                "intermediate_size": 512,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 64,
                "rms_norm_eps": 1e-5,
                "hidden_act": "silu",
                "max_position_embeddings": 512,
                "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
                "sliding_window": 128,
                "vocab_size": 320,
                "dflash_config": {
                    "block_size": 16,
                    "mask_token_id": 318,
                    "target_layer_ids": [0, 2],
                    "conv_kernel_size": 2,
                    "conv_group_size": 16,
                    "selector_rank": 64,
                    "selector_top_k": 16,
                },
            }
        ),
        encoding="utf-8",
    )
    return target_dir, asst_dir


def test_engine_path_a_vs_path_b_traces_and_api(tmp_path, monkeypatch):
    monkeypatch.setenv("TT_CACHE_PATH", str(tmp_path / "target_cache"))
    target_dir, asst_dir = _make_synthetic_checkpoints(tmp_path)
    dev = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), trace_region_size=128_000_000)
    try:
        with (
            patch("muse_glimmer.server.server.AutoTokenizer.from_pretrained", return_value=_DummyTokenizer()),
            patch("muse_glimmer.server.server.GenerationConfig.from_pretrained", return_value=_DummyGenConfig()),
        ):
            eng_a = Engine(dev, str(target_dir), None, max_seq_len=512, use_dflash=False)
            res_a = eng_a.generate("Hello synthetic Muse Glimmer 1.5", max_new_tokens=24, reasoning_strength="low")
            assert len(res_a.token_ids) == 24
            assert res_a.chunked_prefill_tokens == 64
            assert res_a.packed_prefill_tokens == 9

            eng_b = Engine(
                dev,
                str(target_dir),
                str(asst_dir),
                max_seq_len=512,
                use_dflash=True,
                dflash_mlp_dtype=ttnn.bfloat8_b,
                tree_verify=False,
            )
            res_b = eng_b.generate("Hello synthetic Muse Glimmer 1.5", max_new_tokens=24, reasoning_strength="low")
            print(f"[synthetic Engine] Path A={res_a.token_ids[:10]} Path B={res_b.token_ids[:10]} accepted={res_b.accepted_drafts}")
            assert res_b.token_ids == res_a.token_ids, f"Greedy mismatch: A={res_a.token_ids} vs B={res_b.token_ids}"

            # 32-row Tree Verification + all-BFP4 attention/DFlash2 + Metal traces parity test
            eng_tree = Engine(
                dev,
                str(target_dir),
                str(asst_dir),
                max_seq_len=512,
                use_dflash=True,
                attention_dtype=ttnn.bfloat8_b,
                dflash_mlp_dtype=ttnn.bfloat4_b,
                dflash_attention_dtype=ttnn.bfloat4_b,
                dflash_fc_dtype=ttnn.bfloat4_b,
                tree_verify=True,
                trace_mode="all",
            )
            res_tree = eng_tree.generate("Hello synthetic Muse Glimmer 1.5", max_new_tokens=24, reasoning_strength="low")
            print(f"[synthetic Tree] Path A={res_a.token_ids[:10]} Tree={res_tree.token_ids[:10]} accepted={res_tree.accepted_drafts}")
            assert res_tree.token_ids == res_a.token_ids, f"Tree greedy mismatch: A={res_a.token_ids} vs Tree={res_tree.token_ids}"

            # Multi-turn follow-up after tree generation confirms promote_tree_winner left canonical KV intact
            tree_turn2 = eng_tree.generate(
                [
                    {"role": "user", "content": "Hello synthetic Muse Glimmer 1.5"},
                    {"role": "assistant", "content": "Follow up turn"},
                ],
                max_new_tokens=16,
                reasoning_strength="low",
            )
            assert tree_turn2.cached_prompt_tokens > 0 and len(tree_turn2.token_ids) == 16

            # Multi-turn prefix cache reuse test
            res_b2 = eng_b.generate(
                [
                    {"role": "user", "content": "Hello synthetic Muse Glimmer 1.5"},
                    {"role": "assistant", "content": "Follow up turn"},
                ],
                max_new_tokens=16,
                reasoning_strength="low",
            )
            assert res_b2.cached_prompt_tokens > 0
            assert len(res_b2.token_ids) == 16

            # Branched LCP prefix rollback test: shares first >= 64 tokens with res_b2, diverges in tail
            branched_msgs = [
                {"role": "user", "content": "Hello synthetic Muse Glimmer 1.5"},
                {"role": "assistant", "content": "Different branch reply"},
            ]
            res_b_branch = eng_b.generate(branched_msgs, max_new_tokens=16, reasoning_strength="low")
            assert res_b_branch.cached_prompt_tokens >= 64, f"Expected LCP reuse >=64, got {res_b_branch.cached_prompt_tokens}"
            eng_a._reset_session_cache()
            res_a_branch = eng_a.generate(branched_msgs, max_new_tokens=16, reasoning_strength="low")
            assert res_b_branch.token_ids == res_a_branch.token_ids, "Branched LCP rollback diverged from cold prefill"

            # FastAPI endpoints test
            client = TestClient(build_app(eng_b))
            assert client.get("/health").json()["speculator"] == "native-dflash2"
            assert client.get("/v1/models").json()["data"][0]["id"] == "meta-models/Muse-Glimmer-1.5-30B"
            r = client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "Hello synthetic Muse Glimmer 1.5"}], "max_tokens": 16},
            )
            assert r.status_code == 200
            assert r.json()["usage"]["completion_tokens"] == 16
            with client.stream(
                "POST",
                "/v1/chat/completions",
                json={
                    "messages": [{"role": "user", "content": "Hello synthetic Muse Glimmer 1.5"}],
                    "max_tokens": 16,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                },
            ) as sr:
                assert sr.status_code == 200
                lines = [l for l in sr.iter_lines() if l.startswith("data:")]
                assert lines[-1] == "data: [DONE]"
    finally:
        clear_conv_caches()
        ttnn.close_mesh_device(dev)
