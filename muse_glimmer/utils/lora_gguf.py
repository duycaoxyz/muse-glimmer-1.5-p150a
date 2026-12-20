# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Pure-Python GGUF v2/v3 LoRA adapter reader and low-RAM merger for Muse-Glimmer-1.5-30B.

Supports standard llama.cpp-compatible GGUF LoRA files (including AtomicChat's rank-1
abliteration LoRA `Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf`, Apache-2.0) with zero
extra dependencies and <100 MB peak RAM during weight merge or sparse embedding lookup.
"""

from __future__ import annotations

import hashlib
import re
import struct
from pathlib import Path

import numpy as np
import torch
from loguru import logger

_GGUF_SCALAR_FMTS: dict[int, str] = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<?",
    10: "<Q",
    11: "<q",
    12: "<d",
}

_GGUF_BLOCK_MAP: dict[str, str] = {
    "attn_q.weight": "self_attn.q_proj.weight",
    "attn_k.weight": "self_attn.k_proj.weight",
    "attn_v.weight": "self_attn.v_proj.weight",
    "attn_output.weight": "self_attn.o_proj.weight",
    "attn_gate.weight": "self_attn.gate_proj.weight",
    "ffn_gate.weight": "mlp.gate_proj.weight",
    "ffn_up.weight": "mlp.up_proj.weight",
    "ffn_down.weight": "mlp.down_proj.weight",
}

_BLK_RE = re.compile(r"^blk\.(\d+)\.(.+)$")


def _gguf_base_to_hf_key(gguf_base: str) -> str | None:
    if gguf_base == "token_embd.weight":
        return "model.language_model.embed_tokens.weight"
    if gguf_base == "output.weight":
        return "lm_head.weight"
    m = _BLK_RE.match(gguf_base)
    if m is not None:
        layer_idx, suffix = m.group(1), m.group(2)
        hf_suffix = _GGUF_BLOCK_MAP.get(suffix)
        if hf_suffix is not None:
            return f"model.language_model.layers.{layer_idx}.{hf_suffix}"
    return None


def _decode_gguf_tensor(buf: bytes, offset: int, dims: tuple[int, ...], ttype: int) -> torch.Tensor:
    count = int(np.prod(dims))
    shape = tuple(reversed(dims))  # GGUF stores dimensions reversed relative to PyTorch
    if ttype == 0:  # F32
        arr = np.frombuffer(buf, dtype=np.float32, count=count, offset=offset).copy()
        return torch.from_numpy(arr.reshape(shape))
    if ttype == 1:  # F16
        arr = np.frombuffer(buf, dtype=np.float16, count=count, offset=offset).copy()
        return torch.from_numpy(arr.reshape(shape)).float()
    if ttype == 30:  # BF16
        arr = np.frombuffer(buf, dtype=np.uint16, count=count, offset=offset).copy()
        return torch.from_numpy(arr.reshape(shape)).view(torch.bfloat16).float()
    raise ValueError(f"Unsupported GGUF LoRA tensor type {ttype} (expected F32=0, F16=1, or BF16=30)")


class GgufLoraAdapter:
    """In-memory rank-r GGUF LoRA adapter mapped onto HuggingFace Muse-Glimmer keys."""

    def __init__(self, path: str | Path, *, scale: float = 1.0):
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"LoRA GGUF file not found: {self.path}")
        self.scale = float(scale)
        buf = self.path.read_bytes()
        self.sha256 = hashlib.sha256(buf).hexdigest()

        if len(buf) < 24 or buf[:4] != b"GGUF":
            raise ValueError(f"Invalid GGUF header in {self.path}")
        _magic, version, n_tensors, n_kv = struct.unpack_from("<4sIQQ", buf, 0)
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version} in {self.path}")

        off = 24

        def read_str() -> str:
            nonlocal off
            (n,) = struct.unpack_from("<Q", buf, off)
            off += 8
            s = buf[off : off + n].decode("utf-8")
            off += n
            return s

        def read_val(vtype: int):
            nonlocal off
            if vtype == 8:
                return read_str()
            fmt = _GGUF_SCALAR_FMTS.get(vtype)
            if fmt is not None:
                (val,) = struct.unpack_from(fmt, buf, off)
                off += struct.calcsize(fmt)
                return val
            if vtype == 9:
                etype, cnt = struct.unpack_from("<IQ", buf, off)
                off += 12
                return [read_val(etype) for _ in range(cnt)]
            raise ValueError(f"Unsupported GGUF metadata type {vtype}")

        self.metadata: dict[str, object] = {}
        for _ in range(n_kv):
            k = read_str()
            (vt,) = struct.unpack_from("<I", buf, off)
            off += 4
            self.metadata[k] = read_val(vt)

        alignment = int(self.metadata.get("general.alignment", 32))
        raw_tensors: dict[str, tuple[tuple[int, ...], int, int]] = {}
        for _ in range(n_tensors):
            name = read_str()
            (ndims,) = struct.unpack_from("<I", buf, off)
            off += 4
            dims = struct.unpack_from(f"<{ndims}Q", buf, off)
            off += 8 * ndims
            ttype, toff = struct.unpack_from("<IQ", buf, off)
            off += 12
            raw_tensors[name] = (dims, ttype, toff)

        data_off = ((off + alignment - 1) // alignment) * alignment
        self.lora_alpha = float(self.metadata.get("adapter.lora_alpha", 1.0))

        # Pair .lora_a / .lora_b tensors and map to HF keys
        bases = sorted(
            {
                name[: -len(".lora_a")]
                for name in raw_tensors
                if name.endswith(".lora_a") and f"{name[: -len('.lora_a')]}.lora_b" in raw_tensors
            }
        )
        self.pairs: dict[str, tuple[torch.Tensor, torch.Tensor, float]] = {}
        unmapped: list[str] = []
        for base in bases:
            hf_key = _gguf_base_to_hf_key(base)
            if hf_key is None:
                unmapped.append(base)
                continue
            da, ta, oa = raw_tensors[f"{base}.lora_a"]
            db, tb, ob = raw_tensors[f"{base}.lora_b"]
            la = _decode_gguf_tensor(buf, data_off + oa, da, ta)
            lb = _decode_gguf_tensor(buf, data_off + ob, db, tb)
            if la.ndim != 2 or lb.ndim != 2:
                raise ValueError(f"Expected 2-D LoRA factors for {base}, got {tuple(la.shape)}, {tuple(lb.shape)}")
            rank = min(int(la.shape[0]), int(la.shape[1]), int(lb.shape[0]), int(lb.shape[1]))
            eff_scale = self.scale * (self.lora_alpha / float(max(rank, 1)))
            self.pairs[hf_key] = (la.contiguous(), lb.contiguous(), eff_scale)

        if not self.pairs:
            raise ValueError(f"No Muse-Glimmer LoRA tensor pairs found in {self.path} (unmapped={unmapped[:5]})")

        scale_tag = f"{self.scale:g}".replace("-", "m").replace(".", "p")
        self.cache_tag = f"lora_{self.sha256[:8]}_s{scale_tag}"
        self.affected_keys: frozenset[str] = frozenset(self.pairs.keys())
        logger.info(
            f"Loaded GGUF LoRA {self.path.name}: {len(self.pairs)} sites, "
            f"alpha={self.lora_alpha:g}, scale={self.scale:g}, tag={self.cache_tag}"
            + (f" ({len(unmapped)} unmapped)" if unmapped else "")
        )

    def has_key(self, full_key: str) -> bool:
        return full_key in self.pairs

    def apply_to_tensor(self, full_key: str, tensor: torch.Tensor) -> torch.Tensor:
        """Apply rank-r LoRA delta in row chunks so peak extra RAM stays <100 MB."""
        entry = self.pairs.get(full_key)
        if entry is None:
            return tensor
        la, lb, eff_scale = entry
        if eff_scale == 0.0:
            return tensor
        rows, cols = int(tensor.shape[0]), int(tensor.shape[1])
        out = tensor.clone() if not tensor.is_contiguous() else tensor

        # Orientation A (linear weights [out_dim, in_dim]): lb [out, r] @ la [r, in]
        if lb.shape[0] == rows and la.shape[1] == cols and lb.shape[1] == la.shape[0]:
            left, right = lb, la
        # Orientation B (token_embd [vocab, hidden]): la [vocab, r] @ lb.T [r, hidden]
        elif la.shape[0] == rows and lb.shape[0] == cols and la.shape[1] == lb.shape[1]:
            left, right = la, lb.T.contiguous()
        else:
            raise ValueError(
                f"LoRA shape mismatch for {full_key}: weight={tuple(tensor.shape)}, "
                f"lora_a={tuple(la.shape)}, lora_b={tuple(lb.shape)}"
            )

        chunk = 1024
        for start in range(0, rows, chunk):
            end = min(start + chunk, rows)
            block = out[start:end].float()
            block.addmm_(left[start:end], right, alpha=eff_scale)
            out[start:end] = block.to(out.dtype)
        return out

    def apply_to_rows(self, full_key: str, rows_tensor: torch.Tensor, row_indices: torch.Tensor) -> torch.Tensor:
        """Apply rank-r LoRA delta lazily to a sparse subset of rows (e.g. embed_tokens lookup)."""
        entry = self.pairs.get(full_key)
        if entry is None:
            return rows_tensor
        la, lb, eff_scale = entry
        if eff_scale == 0.0:
            return rows_tensor
        cols = int(rows_tensor.shape[1])
        idx = row_indices.to(torch.long)
        if la.shape[1] == lb.shape[1] and lb.shape[0] == cols:
            left_rows = la.index_select(0, idx)
            right = lb.T
        elif lb.shape[1] == la.shape[0] and la.shape[1] == cols:
            left_rows = lb.index_select(0, idx)
            right = la
        else:
            raise ValueError(
                f"LoRA row shape mismatch for {full_key}: rows={tuple(rows_tensor.shape)}, "
                f"lora_a={tuple(la.shape)}, lora_b={tuple(lb.shape)}"
            )
        out = rows_tensor.float()
        out.addmm_(left_rows, right, alpha=eff_scale)
        return out.to(rows_tensor.dtype)
