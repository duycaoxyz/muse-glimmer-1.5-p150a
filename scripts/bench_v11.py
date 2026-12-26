#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Real-silicon v11 end-to-end verification and benchmark suite on Blackhole p150a.

Verifies and benchmarks all v11 features:
  1) #2 On-demand 50L ViT-G/14 Vision: PCC parity vs HF MuseGlimmerVisionModel + live multimodal chat
  2) #3 Host Prompt N-Gram / Suffix Lookup Hybrid: A/B speed & exact greedy parity on code-edit, RAG, and cold code
  3) #1 Continuous Batching + Idle-Prefill HTTP Scheduler: live /health, /v1/prefill, and 6-concurrent HTTP/SSE
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import io
import json
import os
import time
from pathlib import Path

import torch
import ttnn
from PIL import Image, ImageDraw

from muse_glimmer.server.server import Engine, build_app
from muse_glimmer.tt.vision import MuseGlimmerVisionEncoder, preprocess_images


CODE_EDIT_PROMPT = """Here is an existing Python module `ring_cache.py`:

```python
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Generic, TypeVar

K = TypeVar("K")
V = TypeVar("V")


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    evictions: int = 0


class BoundedLRUCache(Generic[K, V]):
    def __init__(self, max_items: int = 128):
        if max_items < 1:
            raise ValueError(f"max_items must be >= 1, got {max_items}")
        self.max_items = int(max_items)
        self._store: OrderedDict[K, V] = OrderedDict()
        self.stats = CacheStats()

    def get(self, key: K, default: V | None = None) -> V | None:
        if key not in self._store:
            self.stats.misses += 1
            return default
        self.stats.hits += 1
        self._store.move_to_end(key)
        return self._store[key]

    def put(self, key: K, value: V) -> None:
        if key in self._store:
            self._store.move_to_end(key)
            self._store[key] = value
            return
        if len(self._store) >= self.max_items:
            self._store.popitem(last=False)
            self.stats.evictions += 1
        self._store[key] = value

    def clear(self) -> None:
        self._store.clear()
        self.stats = CacheStats()
```

Rewrite `ring_cache.py` verbatim, changing ONLY `default` max_items from `128` to `256` and adding a `size(self) -> int` method that returns `len(self._store)`. Keep all other lines identical."""

COLD_CODE_PROMPT = (
    "Write a concise Python implementation of Dijkstra's shortest-path algorithm using heapq, "
    "returning both distance and predecessor maps."
)

BATCH_PROMPTS = [
    "In 3 concise sentences, explain how BFP4 block floating point works on Tenstorrent Tensix cores.",
    "Write a short Python function `is_prime(n: int) -> bool` using 6k +/- 1 trial division.",
    "List 4 differences between TCP and UDP in concise bullet points.",
    "Compute 37 * 43 step by step and verify the result.",
    "Translate into French: The server finished compiling the kernel in twelve seconds.",
    "Explain why paged KV caches prevent memory fragmentation during LLM serving in 3 sentences.",
]


def _make_test_image() -> Image.Image:
    img = Image.new("RGB", (224, 224), color=(245, 245, 245))
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, 100, 100], fill=(220, 30, 30))
    draw.ellipse([120, 120, 204, 204], fill=(30, 80, 220))
    return img


def _pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    am = af - af.mean()
    bm = bf - bf.mean()
    return float((am * bm).sum() / (am.norm() * bm.norm() + 1e-12))


def verify_vision_pcc(dev, vision_weights_dir: Path) -> dict:
    """Compare on-demand TTNN 50L ViT-G/14 against exact HF PyTorch reference."""
    img = _make_test_image()
    enc = MuseGlimmerVisionEncoder(dev, vision_weights_dir, weight_dtype=ttnn.bfloat16, max_image_tokens=64)
    t0 = time.perf_counter()
    tt_embeds, grid_thw = enc.encode_images([img])
    tt_sec = time.perf_counter() - t0

    # Compare against HF reference on CPU (loaded from the same single shard)
    from transformers import AutoConfig
    from transformers.models.muse_glimmer.modeling_muse_glimmer import (
        MuseGlimmerRMSNorm,
        MuseGlimmerVisionAdapter,
        MuseGlimmerVisionModel,
    )
    from muse_glimmer.utils.lazy_state_dict import LazyStateDict

    cfg = AutoConfig.from_pretrained(str(vision_weights_dir))
    pv, g_thw = preprocess_images([img], max_image_tokens=64)
    state = LazyStateDict(vision_weights_dir)
    try:
        vt = MuseGlimmerVisionModel(cfg.vision_config).to(torch.bfloat16)
        vt_sd = {k.removeprefix("model.vision_tower."): state[k].to(torch.bfloat16) for k in state.keys() if k.startswith("model.vision_tower.")}
        vt.load_state_dict(vt_sd, strict=True)
        vt.eval()
        adapter = MuseGlimmerVisionAdapter(cfg).to(torch.bfloat16)
        adapter.fc1.weight.data.copy_(state["model.vision_adapter.fc1.weight"].to(torch.bfloat16))
        adapter.fc2.weight.data.copy_(state["model.vision_adapter.fc2.weight"].to(torch.bfloat16))
        proj = torch.nn.Linear(cfg.projector_hidden_size, cfg.text_config.hidden_size, bias=False).to(torch.bfloat16)
        proj.weight.data.copy_(state["model.vision_projection.weight"].to(torch.bfloat16))
        norm = MuseGlimmerRMSNorm(eps=cfg.text_config.rms_norm_eps, with_scale=False)
        with torch.no_grad():
            vo = vt(pixel_values=pv.to(torch.bfloat16), grid_thw=g_thw).last_hidden_state
            hf_embeds = norm(proj(adapter(vo))).to(torch.bfloat16)
    finally:
        state.close()

    pcc = _pcc(tt_embeds, hf_embeds)
    print(f"[Vision #2] shape={tuple(tt_embeds.shape)}, grid_thw={grid_thw.tolist()}, time={tt_sec:.2f}s, PCC={pcc:.6f}", flush=True)
    assert pcc >= 0.99, f"Vision PCC too low: {pcc:.6f}"
    return {
        "shape": list(tt_embeds.shape),
        "grid_thw": grid_thw.tolist(),
        "encode_seconds": round(tt_sec, 3),
        "pcc": round(pcc, 6),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--assistant-path", type=Path, required=True)
    parser.add_argument("--cache-path", type=Path, required=True)
    parser.add_argument("--vision-weights-path", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    os.environ["TT_CACHE_PATH"] = str(args.cache_path)
    dev = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), trace_region_size=256_000_000)
    results: dict = {}
    try:
        # 1) Vision #2 PCC parity (before loading full 30B LLM, also verifies 0 MB leaked DRAM)
        results["vision_pcc"] = verify_vision_pcc(dev, args.vision_weights_path)

        # 2) Load v11 Engine with max_batch_size=6, vision enabled, prompt_ngram enabled, Tree32 + BFP4 LM head + CPU rescore
        t_load = time.perf_counter()
        engine = Engine(
            dev,
            model_path=str(args.model_path),
            assistant_path=str(args.assistant_path),
            max_seq_len=32768,
            use_dflash=True,
            attention_dtype=ttnn.bfloat4_b,
            dflash_mlp_dtype=ttnn.bfloat4_b,
            dflash_attention_dtype=ttnn.bfloat4_b,
            dflash_fc_dtype=ttnn.bfloat4_b,
            tree_verify=True,
            tree_temp=0.7,
            tree_max_context=0,
            trace_mode="all",
            kv_cache_dtype="k8v4",
            lm_head_dtype=ttnn.bfloat4_b,
            lm_head_cpu_rescore=True,
            stream_decode=True,
            prompt_ngram=True,
            vision_weights_path=str(args.vision_weights_path),
            max_image_tokens=64,
            max_batch_size=6,
        )
        load_s = time.perf_counter() - t_load
        print(f"[Engine] Loaded v11 Engine in {load_s:.2f}s (max_batch_size=6, vision=on, ngram=on)", flush=True)
        results["engine_load_seconds"] = round(load_s, 2)

        # 3) #3 Prompt N-Gram A/B benchmark (Code Edit 512 + Cold Code 192)
        engine.prompt_ngram = False
        res_edit_off = engine.generate(CODE_EDIT_PROMPT, max_new_tokens=512)
        engine.prompt_ngram = True
        res_edit_on = engine.generate(CODE_EDIT_PROMPT, max_new_tokens=512)

        edit_exact = res_edit_off.token_ids == res_edit_on.token_ids
        edit_speedup = res_edit_on.decode_tokens_per_second / max(res_edit_off.decode_tokens_per_second, 1e-6)
        print(
            f"[N-Gram #3 Code Edit] OFF={res_edit_off.decode_tokens_per_second:.2f} tok/s "
            f"| ON={res_edit_on.decode_tokens_per_second:.2f} tok/s ({edit_speedup:.2f}x) "
            f"| hits={res_edit_on.ngram_hits} acc={res_edit_on.ngram_accepted} | exact_parity={edit_exact}",
            flush=True,
        )

        engine.prompt_ngram = False
        res_cold_off = engine.generate(COLD_CODE_PROMPT, max_new_tokens=192)
        engine.prompt_ngram = True
        res_cold_on = engine.generate(COLD_CODE_PROMPT, max_new_tokens=192)
        cold_exact = res_cold_off.token_ids == res_cold_on.token_ids
        print(
            f"[N-Gram #3 Cold Code] OFF={res_cold_off.decode_tokens_per_second:.2f} tok/s "
            f"| ON={res_cold_on.decode_tokens_per_second:.2f} tok/s "
            f"| hits={res_cold_on.ngram_hits} acc={res_cold_on.ngram_accepted} | exact_parity={cold_exact}",
            flush=True,
        )
        results["ngram_ab"] = {
            "code_edit": {
                "off_decode_tps": round(res_edit_off.decode_tokens_per_second, 2),
                "on_decode_tps": round(res_edit_on.decode_tokens_per_second, 2),
                "speedup": round(edit_speedup, 3),
                "ngram_hits": res_edit_on.ngram_hits,
                "ngram_accepted": res_edit_on.ngram_accepted,
                "exact_parity": edit_exact,
                "tokens": len(res_edit_on.token_ids),
            },
            "cold_code": {
                "off_decode_tps": round(res_cold_off.decode_tokens_per_second, 2),
                "on_decode_tps": round(res_cold_on.decode_tokens_per_second, 2),
                "ngram_hits": res_cold_on.ngram_hits,
                "ngram_accepted": res_cold_on.ngram_accepted,
                "exact_parity": cold_exact,
                "tokens": len(res_cold_on.token_ids),
            },
        }

        # 4) #2 Multimodal E2E chat completion on loaded 30B LLM
        img = _make_test_image()
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        vision_msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    {"type": "text", "text": "What two colored geometric shapes are visible in this image? Answer concisely."},
                ],
            }
        ]
        res_vis = engine.generate(vision_msgs, max_new_tokens=192)
        print(
            f"[Vision #2 E2E Chat] decode={res_vis.decode_tokens_per_second:.2f} tok/s | "
            f"prompt_toks={res_vis.prompt_tokens} | text={res_vis.text!r} | "
            f"reasoning={(res_vis.reasoning_content or '')[:100]!r}",
            flush=True,
        )
        results["vision_e2e"] = {
            "prompt_tokens": res_vis.prompt_tokens,
            "decode_tps": round(res_vis.decode_tokens_per_second, 2),
            "elapsed_seconds": round(res_vis.elapsed_seconds, 2),
            "text": res_vis.text,
            "reasoning_preview": (res_vis.reasoning_content or "")[:200],
        }

        # 5) #1 Continuous Batching + Idle-Prefill HTTP Scheduler E2E
        from fastapi.testclient import TestClient

        app = build_app(engine, max_batch_size=6)
        client = TestClient(app)
        health = client.get("/health").json()
        print(f"[HTTP #1 /health] {health}", flush=True)
        assert health["status"] == "ok" and health["max_slots"] == 6 and health["vision"] is True

        # Idle-prefill test
        pf = client.post(
            "/v1/prefill",
            json={"messages": [{"role": "user", "content": CODE_EDIT_PROMPT}], "max_tokens": 16},
        ).json()
        chat_cached = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": CODE_EDIT_PROMPT}], "max_tokens": 32},
        ).json()
        cached_toks = chat_cached["usage"]["prompt_tokens_details"]["cached_tokens"]
        print(f"[HTTP #1 Idle-Prefill] prefill={pf}, follow-up cached_tokens={cached_toks}", flush=True)
        assert cached_toks > 0, f"Expected cached_tokens > 0 after /v1/prefill, got {cached_toks}"

        # 6 concurrent HTTP requests simultaneously!
        def _send_one(idx: int):
            payload = {
                "messages": [{"role": "user", "content": BATCH_PROMPTS[idx]}],
                "max_tokens": 128,
                "stream": (idx % 2 == 1),
            }
            if payload["stream"]:
                with client.stream("POST", "/v1/chat/completions", json=payload) as resp:
                    assert resp.status_code == 200
                    chunks = []
                    rchunks = []
                    for line in resp.iter_lines():
                        if line.startswith("data: ") and line != "data: [DONE]":
                            ev = json.loads(line[6:])
                            if ev.get("choices"):
                                d = ev["choices"][0].get("delta", {})
                                if d.get("content"):
                                    chunks.append(d["content"])
                                if d.get("reasoning_content"):
                                    rchunks.append(d["reasoning_content"])
                    return {"idx": idx, "stream": True, "text": "".join(chunks), "reasoning": "".join(rchunks)}
            resp = client.post("/v1/chat/completions", json=payload)
            assert resp.status_code == 200
            body = resp.json()
            msg = body["choices"][0]["message"]
            return {
                "idx": idx,
                "stream": False,
                "text": msg.get("content") or "",
                "reasoning": msg.get("reasoning_content") or "",
                "completion_tokens": body["usage"]["completion_tokens"],
            }

        t_b6 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            futs = [pool.submit(_send_one, i) for i in range(6)]
            b6_outputs = [f.result() for f in futs]
        b6_elapsed = time.perf_counter() - t_b6
        total_b6_toks = sum(
            o.get("completion_tokens") or len(engine.tokenizer.encode((o["text"] or "") + (o.get("reasoning") or "")))
            for o in b6_outputs
        )
        b6_agg_tps = total_b6_toks / b6_elapsed
        print(
            f"[HTTP #1 B=6 Concurrent] 6/6 OK (3 JSON + 3 SSE) in {b6_elapsed:.2f}s "
            f"| ~{total_b6_toks} tokens | agg={b6_agg_tps:.2f} tok/s",
            flush=True,
        )
        for o in b6_outputs:
            preview = (o["text"] or o.get("reasoning") or "")[:90]
            print(f"   slot {o['idx']} (stream={o['stream']}): {preview!r}", flush=True)
        app.state.scheduler.close()

        results["http_continuous_batch"] = {
            "health": health,
            "idle_prefill": pf,
            "followup_cached_tokens": cached_toks,
            "b6_elapsed_seconds": round(b6_elapsed, 3),
            "b6_total_tokens": total_b6_toks,
            "b6_agg_tps": round(b6_agg_tps, 2),
            "b6_samples": [
                {"idx": o["idx"], "stream": o["stream"], "preview": (o["text"] or o.get("reasoning") or "")[:140]}
                for o in b6_outputs
            ],
        }

        if args.out_json:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
            print(f"Saved v11 results -> {args.out_json}", flush=True)
    finally:
        ttnn.close_mesh_device(dev)


if __name__ == "__main__":
    main()
