# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Reproducible single-chip Blackhole p150a benchmark suite for Muse-Glimmer-1.5-30B + DFlash2."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import ttnn

from muse_glimmer.server.server import Engine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path",
        default=os.getenv("MUSE_TARGET_DIR", "./weights/Muse-Glimmer-1.5-30B"),
    )
    parser.add_argument(
        "--assistant-path",
        default=os.getenv("MUSE_ASSISTANT_DIR", "./weights/Muse-Glimmer-1.5-30B-assistant"),
    )
    parser.add_argument("--max-seq-len", type=int, default=65536)
    parser.add_argument("--attention-dtype", choices=("bfp4", "bfp8"), default="bfp8")
    parser.add_argument("--dflash-mlp-dtype", choices=("bfp4", "bfp8"), default="bfp8")
    parser.add_argument("--dflash-attn-dtype", choices=("bfp4", "bfp8"), default="bfp8")
    parser.add_argument("--dflash-fc-dtype", choices=("bfp4", "bfp8"), default="bfp8")
    parser.add_argument("--tree-verify", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--tree-temp", type=float, default=0.7)
    parser.add_argument("--tree-max-context", type=int, default=0)
    parser.add_argument("--kv-cache-dtype", choices=("auto", "hybrid", "k8v4", "bfp4", "bf16", "bfp8"), default="auto")
    parser.add_argument("--prefill-chunk-size", type=int, default=2048)
    parser.add_argument("--prefix-cache-snapshots", type=int, default=0)
    parser.add_argument("--mlp-bfp8-layers", default="", help="Comma-separated target layer indices to keep in BFP8 MLP")
    parser.add_argument("--lm-head-dtype", choices=("bfp8", "bfp4"), default="bfp8")
    parser.add_argument("--lm-head-cpu-rescore", action="store_true")
    parser.add_argument("--no-stream-decode", action="store_true")
    parser.add_argument("--spec-min-accept", type=float, default=0.0)
    parser.add_argument("--lora-gguf", default=None)
    parser.add_argument("--lora-scale", type=float, default=1.0)
    parser.add_argument("--no-dflash", action="store_true")
    parser.add_argument("--trace-mode", choices=("all", "verify", "none"), default="all")
    parser.add_argument("--no-trace", action="store_true")
    parser.add_argument("--use-trace", action="store_true")
    parser.add_argument("--only", default=None, help="Comma-separated workload names to run")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    trace_mode = "none" if args.no_trace else ("all" if args.use_trace else args.trace_mode)
    attention_dtype = ttnn.bfloat4_b if args.attention_dtype == "bfp4" else ttnn.bfloat8_b
    mlp_dtype = ttnn.bfloat8_b if args.dflash_mlp_dtype == "bfp8" else ttnn.bfloat4_b
    dflash_attn_dtype = ttnn.bfloat8_b if args.dflash_attn_dtype == "bfp8" else ttnn.bfloat4_b
    dflash_fc_dtype = ttnn.bfloat8_b if args.dflash_fc_dtype == "bfp8" else ttnn.bfloat4_b
    kv_cache_dtype = args.kv_cache_dtype
    lm_head_dtype = ttnn.bfloat4_b if args.lm_head_dtype == "bfp4" else ttnn.bfloat8_b
    t_load0 = time.perf_counter()
    dev = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 1),
        trace_region_size=256_000_000 if trace_mode != "none" else 0,
    )
    mlp_bfp8_layers = tuple(int(x.strip()) for x in args.mlp_bfp8_layers.split(",") if x.strip()) or None
    results = {
        "max_seq_len": args.max_seq_len,
        "use_dflash": not args.no_dflash,
        "attention_dtype": args.attention_dtype,
        "dflash_mlp_dtype": args.dflash_mlp_dtype,
        "dflash_attn_dtype": args.dflash_attn_dtype,
        "dflash_fc_dtype": args.dflash_fc_dtype,
        "tree_verify": bool(args.tree_verify and not args.no_dflash),
        "tree_temp": args.tree_temp,
        "kv_cache_dtype": args.kv_cache_dtype,
        "prefill_chunk_size": args.prefill_chunk_size,
        "mlp_bfp8_layers": list(mlp_bfp8_layers) if mlp_bfp8_layers else [],
        "lm_head_dtype": args.lm_head_dtype,
        "lm_head_cpu_rescore": args.lm_head_cpu_rescore,
        "stream_decode": not args.no_stream_decode,
        "spec_min_accept": args.spec_min_accept,
        "lora_gguf": str(args.lora_gguf) if args.lora_gguf else None,
        "lora_scale": args.lora_scale if args.lora_gguf else None,
        "trace_mode": trace_mode,
        "use_trace": trace_mode != "none",
        "runs": [],
    }
    try:
        engine = Engine(
            dev,
            args.model_path,
            args.assistant_path,
            max_seq_len=args.max_seq_len,
            use_dflash=not args.no_dflash,
            attention_dtype=attention_dtype,
            dflash_mlp_dtype=mlp_dtype,
            dflash_attention_dtype=dflash_attn_dtype,
            dflash_fc_dtype=dflash_fc_dtype,
            tree_verify=args.tree_verify,
            tree_temp=args.tree_temp,
            tree_max_context=args.tree_max_context,
            trace_mode=trace_mode,
            kv_cache_dtype=kv_cache_dtype,
            lm_head_dtype=lm_head_dtype,
            lm_head_cpu_rescore=args.lm_head_cpu_rescore,
            stream_decode=not args.no_stream_decode,
            prefill_chunk_size=args.prefill_chunk_size,
            prefix_cache_snapshots=args.prefix_cache_snapshots,
            mlp_bfp8_layers=mlp_bfp8_layers,
            spec_min_accept=args.spec_min_accept,
            lora_gguf=args.lora_gguf,
            lora_scale=args.lora_scale,
        )
        load_s = time.perf_counter() - t_load0
        results["load_seconds"] = round(load_s, 2)
        print(
            f"Engine loaded in {load_s:.2f}s (max_seq_len={args.max_seq_len}, dflash={not args.no_dflash}, "
            f"mlp={args.dflash_mlp_dtype}, trace_mode={trace_mode})",
            flush=True,
        )

        # Short warmup so program cache warm-in does not skew the first timed workload
        _ = engine.generate("Say OK.", max_new_tokens=16, reasoning_strength="low")

        workloads = [
            (
                "short_code_256",
                "Write a complete, well-commented Python implementation of an LRU cache using a doubly linked list and hash map, with unit tests.",
                256,
            ),
            (
                "short_prose_256",
                "Explain how Tenstorrent Blackhole tensix cores, NoC, and SRAM/DRAM banking enable fast batched and single-user LLM inference.",
                256,
            ),
            (
                "short_rep_192",
                "Repeat the following sentence exactly ten times: The quick brown fox jumps over the lazy dog.",
                192,
            ),
        ]
        # Add long-context prefill+decode workload if max_seq_len allows
        if args.max_seq_len >= 16384:
            filler = "The quick brown fox jumps over the lazy dog while auditing paged KV cache blocks. " * 900
            workloads.append(
                (
                    "long_ctx_16k_128",
                    filler + "\n\nQuestion: What animal jumped over the lazy dog, and what was it auditing? Answer briefly.",
                    128,
                )
            )
        if args.max_seq_len >= 65536:
            filler64 = "Paged attention stores fixed-size KV blocks in DRAM and maps logical positions via a page table. " * 3400
            workloads.append(
                (
                    "long_ctx_64k_64",
                    filler64 + "\n\nQuestion: Where does paged attention store fixed-size KV blocks? Answer in one sentence.",
                    64,
                )
            )

        only_set = {x.strip() for x in args.only.split(",") if x.strip()} if args.only else None
        for name, prompt, max_new in workloads:
            if only_set is not None and name not in only_set:
                continue
            res = engine.generate(prompt, max_new_tokens=max_new, reasoning_strength="low")
            acc = res.accepted_drafts
            mean_acc = sum(acc) / len(acc) if acc else 0.0
            row = {
                "name": name,
                "prompt_tokens": res.prompt_tokens,
                "cached_prompt_tokens": res.cached_prompt_tokens,
                "prefilled_prompt_tokens": res.prefilled_prompt_tokens,
                "completion_tokens": len(res.token_ids),
                "ar_decode_tokens": res.ar_decode_tokens,
                "prefill_seconds": round(res.prefill_seconds, 3),
                "prefill_tok_s": round(res.prefill_tokens_per_second, 2),
                "decode_seconds": round(res.decode_seconds, 3),
                "ar_decode_tok_s": round(res.ar_decode_tokens_per_second, 2),
                "e2e_tok_s": round(res.tokens_per_second, 2),
                "verify_cycles": len(acc),
                "total_accepted_drafts": sum(acc),
                "mean_accepted_per_15": round(mean_acc, 2),
                "sample_text": res.text[:200],
            }
            results["runs"].append(row)
            print(
                f"[{name}] prompt={row['prompt_tokens']} out={row['completion_tokens']} "
                f"prefill={row['prefill_tok_s']:.1f} tok/s | AR_decode={row['ar_decode_tok_s']:.2f} tok/s "
                f"| mean_acc={row['mean_accepted_per_15']:.2f}/15 ({row['total_accepted_drafts']} in {row['verify_cycles']} cycles)",
                flush=True,
            )
            print(f"  preview: {row['sample_text']!r}", flush=True)
    finally:
        ttnn.close_mesh_device(dev)

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Wrote benchmark JSON to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
