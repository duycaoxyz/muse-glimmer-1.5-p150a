#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Low-RAM streaming dequantizer: meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant -> sharded BF16 safetensors."""

from __future__ import annotations

import argparse
import gc
import json
import shutil
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

_FP4_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def dequantize_nvfp4(weight_u8: torch.Tensor, scale_fp8: torch.Tensor, scale2_f32: torch.Tensor) -> torch.Tensor:
    out_dim, half_in = weight_u8.shape
    scales = (scale_fp8.to(torch.float32) * scale2_f32.to(torch.float32)).contiguous()
    out = torch.empty((out_dim, half_in * 2), dtype=torch.bfloat16)
    chunk = 1024
    for r0 in range(0, out_dim, chunk):
        r1 = min(out_dim, r0 + chunk)
        w = weight_u8[r0:r1]
        lo = (w & 0x0F).to(torch.long)
        hi = ((w >> 4) & 0x0F).to(torch.long)
        buf = torch.empty((r1 - r0, half_in * 2), dtype=torch.float32)
        buf[:, 0::2] = _FP4_LUT[lo]
        buf[:, 1::2] = _FP4_LUT[hi]
        buf = buf.view(r1 - r0, -1, 16) * scales[r0:r1].unsqueeze(-1)
        out[r0:r1] = buf.view(r1 - r0, half_in * 2).to(torch.bfloat16)
    return out


def _shard_bucket(key: str) -> str:
    if key.startswith("layers."):
        parts = key.split(".")
        return f"layer_{parts[1]}"
    return "shared"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("config.json", "LICENSE", "README.md", "USAGE_POLICY.md"):
        src = in_dir / fname
        if src.is_file():
            shutil.copy2(src, out_dir / fname)

    with safe_open(str(in_dir / "model.safetensors"), framework="pt") as f:
        all_keys = set(f.keys())
        buckets: dict[str, list[str]] = defaultdict(list)
        for k in sorted(all_keys):
            if k.endswith(".weight_scale") or k.endswith(".weight_scale_2"):
                continue
            buckets[_shard_bucket(k)].append(k)

        weight_map: dict[str, str] = {}
        total_size = 0
        shard_names = sorted(buckets.keys())
        for idx, bname in enumerate(shard_names, start=1):
            shard_file = f"model-{idx:05d}-of-{len(shard_names):05d}.safetensors"
            shard_tensors: dict[str, torch.Tensor] = {}
            for k in buckets[bname]:
                scale_k = k + "_scale"
                scale2_k = k + "_scale_2"
                if scale_k in all_keys and scale2_k in all_keys:
                    w = dequantize_nvfp4(f.get_tensor(k), f.get_tensor(scale_k), f.get_tensor(scale2_k))
                else:
                    w = f.get_tensor(k).contiguous()
                shard_tensors[k] = w
                weight_map[k] = shard_file
                total_size += w.numel() * w.element_size()
            save_file(shard_tensors, str(out_dir / shard_file))
            print(f"  wrote {shard_file} ({len(shard_tensors)} tensors)", flush=True)
            del shard_tensors
            gc.collect()

    index = {"metadata": {"total_size": total_size}, "weight_map": weight_map}
    (out_dir / "model.safetensors.index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    print(f"Done: {len(weight_map)} tensors across {len(shard_names)} shards ({total_size / 1e9:.2f} GB)", flush=True)


if __name__ == "__main__":
    main()
