# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Construction helper for the single-device Muse Glimmer 1.5 text model."""

from __future__ import annotations

import os

import ttnn

from muse_glimmer.tt.model import MuseGlimmerModel
from muse_glimmer.tt.model_config import MuseGlimmerModelArgs


DEFAULT_MODEL_PATH = os.getenv("MUSE_TARGET_DIR", "./weights/Muse-Glimmer-1.5-30B")


def resolve_kv_cache_dtypes(kv_cache_dtype, max_seq_len: int | None = None):
    """Return (swa_dtype, global_dtype) from 'auto'|'hybrid'|'k8v4'|'bfp4'|'bf16'|'bfp8' or a TTNN dtype.

    Each returned entry is either a single ttnn.DataType or a (k_dtype, v_dtype) tuple.
    With ring-buffered SWA KV (39 layers = 327 MB constant), 'auto' uses:
      - <= 128K: full BF16 on all layers (3.8 GB at 64K, 7.3 GB at 128K)
      - <= 384K: hybrid (BF16 SWA ring + BFP8 global)
      - <= 512K: k8v4 (BF16 SWA ring + BFP8 K / BFP4 V global -> fits 512K with DFlash2!)
      - >  512K: bfp4 (BFP8 SWA ring + BFP4 global -> fits 1M native context on 1x 32 GB p150a!)
    """
    if isinstance(kv_cache_dtype, str):
        key = kv_cache_dtype.strip().lower()
        if key == "auto":
            if max_seq_len is not None and max_seq_len > 524288:
                return ttnn.bfloat8_b, ttnn.bfloat4_b
            if max_seq_len is not None and max_seq_len > 393216:
                return ttnn.bfloat16, (ttnn.bfloat8_b, ttnn.bfloat4_b)
            if max_seq_len is not None and max_seq_len > 131072:
                return ttnn.bfloat16, ttnn.bfloat8_b
            return ttnn.bfloat16, ttnn.bfloat16
        if key == "hybrid":
            return ttnn.bfloat16, ttnn.bfloat8_b
        if key == "k8v4":
            return ttnn.bfloat16, (ttnn.bfloat8_b, ttnn.bfloat4_b)
        if key == "bfp4":
            return ttnn.bfloat8_b, ttnn.bfloat4_b
        if key == "bf16":
            return ttnn.bfloat16, ttnn.bfloat16
        if key == "bfp8":
            return ttnn.bfloat8_b, ttnn.bfloat8_b
        raise ValueError(
            f"Unsupported kv_cache_dtype={kv_cache_dtype!r}; expected 'auto', 'hybrid', 'k8v4', 'bfp4', 'bf16', or 'bfp8'"
        )
    return kv_cache_dtype, kv_cache_dtype


def create_tt_model(
    mesh_device,
    max_seq_len=2048,
    model_path=None,
    attention_dtype=ttnn.bfloat8_b,
    mlp_dtype=ttnn.bfloat4_b,
    lm_head_dtype=ttnn.bfloat8_b,
    kv_cache_dtype="auto",
    global_kv_cache_dtype=None,
    mlp_bfp8_layers=None,
    mlp_down_bfp8_layers=None,
    stream_decode: bool = True,
    swa_ring_buffer: bool = True,
    tree_verify: bool = False,
    lora_gguf=None,
    lora_scale: float = 1.0,
):
    if mesh_device.get_num_devices() != 1:
        raise ValueError(f"Muse Glimmer supports one device only, got {mesh_device.get_num_devices()}")

    swa_kv_dtype, resolved_global = resolve_kv_cache_dtypes(kv_cache_dtype, max_seq_len=max_seq_len)
    if global_kv_cache_dtype is not None:
        resolved_global = global_kv_cache_dtype

    model_path = model_path or os.getenv("HF_MODEL") or os.getenv("MUSE_GLIMMER_MODEL_PATH") or DEFAULT_MODEL_PATH
    model_args = MuseGlimmerModelArgs.from_hf_path(model_path)
    state_dict = MuseGlimmerModelArgs.load_state_dict(model_path, lora_gguf=lora_gguf, lora_scale=lora_scale)

    # Keep shared norms / BFP8 lm_head in the BFP8 cache dir; MuseGlimmerModel routes BFP4 attention to mlp_cache_path.
    base_cache_dtype = ttnn.bfloat8_b if attention_dtype == ttnn.bfloat4_b else attention_dtype
    model = MuseGlimmerModel(
        device=mesh_device,
        hf_config=model_args,
        state_dict=state_dict,
        attention_dtype=attention_dtype,
        mlp_dtype=mlp_dtype,
        lm_head_dtype=lm_head_dtype,
        tensor_cache_path=str(model_args.weight_cache_path(model_path, base_cache_dtype)),
        mlp_cache_path=str(model_args.weight_cache_path(model_path, mlp_dtype)),
        max_seq_len=max_seq_len,
        create_kv_cache=True,
        kv_cache_dtype=swa_kv_dtype,
        global_kv_cache_dtype=resolved_global,
        mlp_bfp8_layers=mlp_bfp8_layers,
        mlp_down_bfp8_layers=mlp_down_bfp8_layers,
        stream_decode=stream_decode,
        swa_ring_buffer=swa_ring_buffer,
        tree_verify=tree_verify,
    )
    return model_args, model, model.tt_kv_cache, state_dict
