# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""End-to-end Path A vs Path B greedy parity + OpenAI API tests on p150a."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import ttnn
from fastapi.testclient import TestClient

from muse_glimmer.server.server import Engine, build_app


TARGET_DIR = Path(os.getenv("MUSE_TARGET_DIR", "./weights/Muse-Glimmer-1.5-30B"))
ASSISTANT_DIR = Path(
    os.getenv("MUSE_ASSISTANT_DIR", "./weights/Muse-Glimmer-1.5-30B-assistant")
)


@pytest.mark.skipif(
    not (TARGET_DIR / "model.safetensors.index.json").is_file() or not (ASSISTANT_DIR / "model.safetensors").is_file(),
    reason="Full Muse-Glimmer-1.5 target and assistant weights not present",
)
def test_path_a_vs_path_b_greedy_exact_parity_and_api():
    """Verify target-only (Path A) and DFlash2 (Path B) produce identical greedy tokens on p150a."""
    prompt = "Explain why a paged KV cache reduces memory fragmentation in LLM inference in 3 short sentences."
    max_new_tokens = 96

    attn_dtype = ttnn.bfloat4_b if os.getenv("MUSE_ATTENTION_DTYPE", "bfp8") == "bfp4" else ttnn.bfloat8_b
    df_dtype = ttnn.bfloat4_b if os.getenv("MUSE_DFLASH_DTYPE", "bfp8") == "bfp4" else ttnn.bfloat8_b
    use_tree = os.getenv("MUSE_TREE_VERIFY", "1") != "0"
    trace_mode = os.getenv("MUSE_TRACE_MODE", "all")
    trace_region = 128_000_000 if trace_mode != "none" else 0

    # 1) Path A: target-only
    dev = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), trace_region_size=trace_region)
    try:
        eng_a = Engine(
            dev,
            str(TARGET_DIR),
            None,
            max_seq_len=4096,
            use_dflash=False,
            attention_dtype=attn_dtype,
            kv_cache_dtype="k8v4",
            trace_mode=trace_mode,
        )
        res_a = eng_a.generate(prompt, max_new_tokens=max_new_tokens, reasoning_strength="low")
        print(
            f"\n[Path A target-only] tokens={len(res_a.token_ids)} prefill={res_a.prefill_tokens_per_second:.1f} tok/s "
            f"AR_decode={res_a.ar_decode_tokens_per_second:.2f} tok/s"
        )
        print(f"[Path A reasoning]: {(res_a.reasoning_content or '')[:160]!r}")
        print(f"[Path A text]: {res_a.text[:240]!r}")
    finally:
        ttnn.close_mesh_device(dev)

    # 2) Path B: target + DFlash2 (with 32-row Tree Verify when MUSE_TREE_VERIFY=1)
    dev = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), trace_region_size=trace_region)
    try:
        eng_b = Engine(
            dev,
            str(TARGET_DIR),
            str(ASSISTANT_DIR),
            max_seq_len=4096,
            use_dflash=True,
            attention_dtype=attn_dtype,
            dflash_mlp_dtype=ttnn.bfloat4_b,
            dflash_attention_dtype=df_dtype,
            dflash_fc_dtype=df_dtype,
            kv_cache_dtype="k8v4",
            tree_verify=use_tree,
            trace_mode=trace_mode,
        )
        res_b = eng_b.generate(prompt, max_new_tokens=max_new_tokens, reasoning_strength="low")
        mean_acc = sum(res_b.accepted_drafts) / max(1, len(res_b.accepted_drafts))
        print(
            f"\n[Path B DFlash2] tokens={len(res_b.token_ids)} prefill={res_b.prefill_tokens_per_second:.1f} tok/s "
            f"AR_decode={res_b.ar_decode_tokens_per_second:.2f} tok/s mean_accepted={mean_acc:.2f}/15 "
            f"accepted={res_b.accepted_drafts}"
        )
        print(f"[Path B text]: {res_b.text[:240]!r}")

        # Exact token-for-token greedy parity
        assert res_b.token_ids == res_a.token_ids, (
            f"Greedy token mismatch between Path A and Path B!\n"
            f"Path A ({len(res_a.token_ids)}): {res_a.token_ids[:32]}\n"
            f"Path B ({len(res_b.token_ids)}): {res_b.token_ids[:32]}"
        )
        assert len(res_b.accepted_drafts) > 0
        assert mean_acc >= 1.0, f"Unexpectedly low DFlash2 acceptance: {mean_acc:.2f}"

        # 3) Verify OpenAI-compatible HTTP endpoints (health, models, chat non-stream, chat stream, tool call)
        client = TestClient(build_app(eng_b))
        h = client.get("/health")
        assert h.status_code == 200 and h.json()["speculator"] == "native-dflash2"
        m = client.get("/v1/models")
        assert m.status_code == 200 and m.json()["data"][0]["id"] == "meta-models/Muse-Glimmer-1.5-30B"

        r = client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}],
                "max_tokens": 128,
                "reasoning_effort": "low",
            },
        )
        assert r.status_code == 200
        body = r.json()
        print(f"[API chat] content={body['choices'][0]['message'].get('content')!r} dflash={body['dflash']}")
        assert "391" in (body["choices"][0]["message"].get("content") or "")

        # Stream check
        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "Count from 1 to 5 separated by commas."}],
                "max_tokens": 96,
                "reasoning_effort": "low",
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        ) as sr:
            assert sr.status_code == 200
            lines = [line for line in sr.iter_lines() if line.startswith("data:")]
            assert lines[-1] == "data: [DONE]"
            assert len(lines) >= 3

        # Tool call check
        tr = client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "Use get_weather to check Melbourne right now."}],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "description": "Return current weather for a city.",
                            "parameters": {
                                "type": "object",
                                "properties": {"city": {"type": "string"}},
                                "required": ["city"],
                            },
                        },
                    }
                ],
                "max_tokens": 128,
                "reasoning_effort": "low",
            },
        )
        assert tr.status_code == 200
        tbody = tr.json()
        tmsg = tbody["choices"][0]["message"]
        print(f"[API tool] finish={tbody['choices'][0]['finish_reason']} tool_calls={tmsg.get('tool_calls')!r}")
        assert tmsg.get("tool_calls") and tmsg["tool_calls"][0]["function"]["name"] == "get_weather"
    finally:
        ttnn.close_mesh_device(dev)
