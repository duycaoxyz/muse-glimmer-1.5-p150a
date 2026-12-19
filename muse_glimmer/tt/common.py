# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Construction helper for the single-device Muse Glimmer 1.5 text model."""

from __future__ import annotations

import os

import ttnn

from muse_glimmer.tt.model import MuseGlimmerModel
from muse_glimmer.tt.model_config import MuseGlimmerModelArgs


DEFAULT_MODEL_PATH = os.getenv("MUSE_TARGET_DIR", "./weights/Muse-Glimmer-1.5-30B")


def create_tt_model(
    mesh_device,
    max_seq_len=2048,
    model_path=None,
    attention_dtype=ttnn.bfloat8_b,
    mlp_dtype=ttnn.bfloat4_b,
    lm_head_dtype=ttnn.bfloat8_b,
    kv_cache_dtype=ttnn.bfloat16,
    mlp_bfp8_layers=None,
    mlp_down_bfp8_layers=None,
    stream_decode: bool = True,
):
    if mesh_device.get_num_devices() != 1:
        raise ValueError(f"Muse Glimmer supports one device only, got {mesh_device.get_num_devices()}")

    model_path = model_path or os.getenv("HF_MODEL") or os.getenv("MUSE_GLIMMER_MODEL_PATH") or DEFAULT_MODEL_PATH
    model_args = MuseGlimmerModelArgs.from_hf_path(model_path)
    state_dict = MuseGlimmerModelArgs.load_state_dict(model_path)

    model = MuseGlimmerModel(
        device=mesh_device,
        hf_config=model_args,
        state_dict=state_dict,
        attention_dtype=attention_dtype,
        mlp_dtype=mlp_dtype,
        lm_head_dtype=lm_head_dtype,
        tensor_cache_path=str(model_args.weight_cache_path(model_path, attention_dtype)),
        mlp_cache_path=str(model_args.weight_cache_path(model_path, mlp_dtype)),
        max_seq_len=max_seq_len,
        create_kv_cache=True,
        kv_cache_dtype=kv_cache_dtype,
        mlp_bfp8_layers=mlp_bfp8_layers,
        mlp_down_bfp8_layers=mlp_down_bfp8_layers,
        stream_decode=stream_decode,
    )
    return model_args, model, model.tt_kv_cache, state_dict
