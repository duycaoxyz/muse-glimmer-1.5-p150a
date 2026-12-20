# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Muse Glimmer attention weight loading (standard or DRAM-streaming decode)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import ttnn

from muse_glimmer.tt.fast import (
    PRESETS,
    StreamDecodeMatmul,
    StreamUnstreamer,
    choose_preset_for_shape,
    stream_weight_torch,
)
from muse_glimmer.utils.general_utils import cached_tensor_placeholder, get_cache_file_name


@dataclass(frozen=True)
class AttentionWeights:
    wqkv: ttnn.Tensor | None
    gate_proj: ttnn.Tensor | None
    o_proj: ttnn.Tensor | None
    qkv_dim: int = 0
    gate_dim: int = 0
    stream_wqkv_gate: StreamDecodeMatmul | None = None
    stream_o_proj: StreamDecodeMatmul | None = None
    unstream_wqkv_gate: StreamUnstreamer | None = None
    unstream_o_proj: StreamUnstreamer | None = None


def load_attention_weights(
    device,
    state_dict,
    weight_dtype=ttnn.bfloat8_b,
    tensor_cache_path=None,
    *,
    stream_decode: bool = False,
    hidden_size: int | None = None,
    qkv_dim: int | None = None,
    gate_dim: int | None = None,
):
    use_stream = bool(stream_decode) and hidden_size is not None and qkv_dim is not None and gate_dim is not None
    qkv_gate_preset = None
    out_preset = None
    if use_stream:
        try:
            qkv_gate_preset = choose_preset_for_shape(
                int(hidden_size),
                int(qkv_dim) + int(gate_dim),
                glu=False,
                base=PRESETS["attn_qkv_gate"],
            )
            out_preset = choose_preset_for_shape(
                int(gate_dim),
                int(hidden_size),
                glu=False,
                base=PRESETS["attn_out"],
            )
        except ValueError:
            use_stream = False

    def _suffix(*keys: str) -> str:
        fn = getattr(state_dict, "cache_tag_for", None)
        tag = fn(*keys) if callable(fn) else None
        return f".{tag}" if tag else ""

    if use_stream:
        qg_sfx = _suffix("q_proj.weight", "k_proj.weight", "v_proj.weight", "gate_proj.weight")
        o_sfx = _suffix("o_proj.weight")
        qg_cache = get_cache_file_name(tensor_cache_path, f"wqkv_gate.{qkv_gate_preset.tag}{qg_sfx}")
        o_cache = get_cache_file_name(tensor_cache_path, f"o_proj.{out_preset.tag}{o_sfx}")
        qg_host = cached_tensor_placeholder(qg_cache, weight_dtype, ttnn.TILE_LAYOUT)
        if qg_host is None:
            raw_qg = torch.cat(
                [
                    state_dict["q_proj.weight"].transpose(-2, -1),
                    state_dict["k_proj.weight"].transpose(-2, -1),
                    state_dict["v_proj.weight"].transpose(-2, -1),
                    state_dict["gate_proj.weight"].transpose(-2, -1),
                ],
                dim=-1,
            )
            qg_host = stream_weight_torch(raw_qg, qkv_gate_preset)
            del raw_qg
        qg_w = ttnn.as_tensor(
            qg_host,
            device=device,
            dtype=weight_dtype,
            layout=ttnn.TILE_LAYOUT,
            cache_file_name=qg_cache,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        del qg_host

        o_host = cached_tensor_placeholder(o_cache, weight_dtype, ttnn.TILE_LAYOUT)
        if o_host is None:
            raw_o = state_dict["o_proj.weight"].transpose(-2, -1)
            o_host = stream_weight_torch(raw_o, out_preset)
            del raw_o
        o_w = ttnn.as_tensor(
            o_host,
            device=device,
            dtype=weight_dtype,
            layout=ttnn.TILE_LAYOUT,
            cache_file_name=o_cache,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        del o_host

        fidelity = ttnn.MathFidelity.LoFi if weight_dtype == ttnn.bfloat4_b else ttnn.MathFidelity.HiFi2
        return AttentionWeights(
            wqkv=None,
            gate_proj=None,
            o_proj=None,
            qkv_dim=int(qkv_dim),
            gate_dim=int(gate_dim),
            stream_wqkv_gate=StreamDecodeMatmul(device, qg_w, qkv_gate_preset, math_fidelity=fidelity, pad_zero=True),
            stream_o_proj=StreamDecodeMatmul(device, o_w, out_preset, math_fidelity=fidelity, pad_zero=True),
            unstream_wqkv_gate=StreamUnstreamer(device, qg_w, qkv_gate_preset),
            unstream_o_proj=StreamUnstreamer(device, o_w, out_preset),
        )

    qkv_cache = get_cache_file_name(
        tensor_cache_path, f"wqkv{_suffix('q_proj.weight', 'k_proj.weight', 'v_proj.weight')}"
    )
    gate_cache = get_cache_file_name(tensor_cache_path, f"gate_proj{_suffix('gate_proj.weight')}")
    output_cache = get_cache_file_name(tensor_cache_path, f"o_proj{_suffix('o_proj.weight')}")
    qkv = cached_tensor_placeholder(qkv_cache, weight_dtype, ttnn.TILE_LAYOUT)
    gate = cached_tensor_placeholder(gate_cache, weight_dtype, ttnn.TILE_LAYOUT)
    output = cached_tensor_placeholder(output_cache, weight_dtype, ttnn.TILE_LAYOUT)
    if qkv is None:
        qkv = (
            torch.cat(
                [
                    state_dict["q_proj.weight"].transpose(-2, -1),
                    state_dict["k_proj.weight"].transpose(-2, -1),
                    state_dict["v_proj.weight"].transpose(-2, -1),
                ],
                dim=-1,
            )
            .unsqueeze(0)
            .unsqueeze(0)
        )
    if gate is None:
        gate = state_dict["gate_proj.weight"].transpose(-2, -1).unsqueeze(0).unsqueeze(0)
    if output is None:
        output = state_dict["o_proj.weight"].transpose(-2, -1).unsqueeze(0).unsqueeze(0)

    def as_weight(tensor, cache_name):
        return ttnn.as_tensor(
            tensor,
            device=device,
            dtype=weight_dtype,
            layout=ttnn.TILE_LAYOUT,
            cache_file_name=cache_name,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    return AttentionWeights(
        wqkv=as_weight(qkv, qkv_cache),
        gate_proj=as_weight(gate, gate_cache),
        o_proj=as_weight(output, output_cache),
        qkv_dim=int(qkv_dim or 0),
        gate_dim=int(gate_dim or 0),
    )
