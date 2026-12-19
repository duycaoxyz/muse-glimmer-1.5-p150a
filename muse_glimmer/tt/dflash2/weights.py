# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Muse Glimmer 1.5 DFlash2 weight loading."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import ttnn

from muse_glimmer.utils.general_utils import cached_tensor_placeholder, get_cache_file_name
from muse_glimmer.utils.lazy_state_dict import LazyStateDict

from .conv import TtDynamicCausalConv


@dataclass(frozen=True)
class DFlash2LayerWeights:
    input_layernorm: ttnn.Tensor
    post_attention_layernorm: ttnn.Tensor
    qkv_proj: ttnn.Tensor
    kv_proj: ttnn.Tensor
    o_proj: ttnn.Tensor
    q_norm: ttnn.Tensor
    k_norm: ttnn.Tensor
    mlp_gate: ttnn.Tensor
    mlp_up: ttnn.Tensor
    mlp_down: ttnn.Tensor
    attention_conv: TtDynamicCausalConv
    mlp_conv: TtDynamicCausalConv


@dataclass(frozen=True)
class DFlash2Weights:
    fc: ttnn.Tensor
    hidden_norm: ttnn.Tensor
    final_norm: ttnn.Tensor
    selector_hidden_proj: ttnn.Tensor
    layers: list[DFlash2LayerWeights]


def load_dflash2_weights(
    mesh_device,
    config,
    cache_dir: str | Path | None = None,
    attention_dtype=ttnn.bfloat8_b,
    mlp_dtype=ttnn.bfloat4_b,
    fc_dtype=ttnn.bfloat8_b,
    *,
    safetensors_dir: str | Path | None = None,
    proj_cfg=None,
) -> DFlash2Weights:
    if mesh_device.get_num_devices() != 1:
        raise ValueError("Muse Glimmer DFlash2 supports one device only")
    if safetensors_dir is None:
        raise ValueError("safetensors_dir must point at meta-models/Muse-Glimmer-1.5-30B-assistant")

    source = LazyStateDict(Path(safetensors_dir))
    cache_root = Path(cache_dir or Path(safetensors_dir) / "tensor_cache_dflash2_p150a")
    cache_root.mkdir(parents=True, exist_ok=True)

    def matmul(key: str, dtype, cache_key: str | None = None):
        stem = get_cache_file_name(cache_root, cache_key or key)
        host = cached_tensor_placeholder(stem, dtype, ttnn.TILE_LAYOUT)
        if host is None:
            host = source[key].transpose(-2, -1).unsqueeze(0).unsqueeze(0).contiguous()
        return ttnn.as_tensor(
            host,
            device=mesh_device,
            dtype=dtype,
            layout=ttnn.TILE_LAYOUT,
            cache_file_name=stem,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def norm(key: str, cache_key: str | None = None):
        stem = get_cache_file_name(cache_root, cache_key or key)
        host = cached_tensor_placeholder(stem, ttnn.bfloat16, ttnn.TILE_LAYOUT)
        if host is None:
            # TILE [1, 1, 1, dim] enables TTNN's large-tensor RMSNorm path so fp32 intermediates stay within L1.
            host = source[key].to(torch.bfloat16).reshape(1, 1, 1, -1).contiguous()
        return ttnn.as_tensor(
            host,
            device=mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            cache_file_name=stem,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def load_conv(prefix: str) -> TtDynamicCausalConv:
        proj_w = matmul(f"{prefix}.kernel_projection.weight", attention_dtype)
        base_key = f"{prefix}.base_kernel"
        base_raw = None
        base_tensors: list[list[ttnn.Tensor]] = []
        for s in range(2):
            stage_list = []
            for o in range(config.conv_kernel_size):
                stem = get_cache_file_name(cache_root, f"{base_key}.s{s}.o{o}")
                host = cached_tensor_placeholder(stem, ttnn.bfloat16, ttnn.TILE_LAYOUT)
                if host is None:
                    if base_raw is None:
                        base_raw = source[base_key].to(torch.bfloat16)
                    host = base_raw[s, o].reshape(1, 1, 1, config.hidden_size).contiguous()
                stage_list.append(
                    ttnn.as_tensor(
                        host,
                        device=mesh_device,
                        dtype=ttnn.bfloat16,
                        layout=ttnn.TILE_LAYOUT,
                        cache_file_name=stem,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    )
                )
            base_tensors.append(stage_list)
        return TtDynamicCausalConv(
            mesh_device,
            base_tensors,
            proj_w,
            hidden_size=config.hidden_size,
            group_size=config.conv_group_size,
            block_rows=config.block_size,
            proj_cfg=proj_cfg,
        )

    layers = []
    for layer_idx in range(config.num_hidden_layers):
        prefix = f"layers.{layer_idx}"
        q_proj = matmul(f"{prefix}.self_attn.q_proj.weight", attention_dtype)
        k_proj = matmul(f"{prefix}.self_attn.k_proj.weight", attention_dtype)
        v_proj = matmul(f"{prefix}.self_attn.v_proj.weight", attention_dtype)
        qkv_proj = ttnn.concat([q_proj, k_proj, v_proj], dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        kv_proj = ttnn.concat([k_proj, v_proj], dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(q_proj)
        ttnn.deallocate(k_proj)
        ttnn.deallocate(v_proj)
        layers.append(
            DFlash2LayerWeights(
                input_layernorm=norm(f"{prefix}.input_layernorm.weight"),
                post_attention_layernorm=norm(f"{prefix}.post_attention_layernorm.weight"),
                qkv_proj=qkv_proj,
                kv_proj=kv_proj,
                o_proj=matmul(f"{prefix}.self_attn.o_proj.weight", attention_dtype),
                q_norm=norm(f"{prefix}.self_attn.q_norm.weight"),
                k_norm=norm(f"{prefix}.self_attn.k_norm.weight"),
                mlp_gate=matmul(f"{prefix}.mlp.gate_proj.weight", mlp_dtype),
                mlp_up=matmul(f"{prefix}.mlp.up_proj.weight", mlp_dtype),
                mlp_down=matmul(f"{prefix}.mlp.down_proj.weight", mlp_dtype),
                attention_conv=load_conv(f"{prefix}.attention_conv"),
                mlp_conv=load_conv(f"{prefix}.mlp_conv"),
            )
        )

    fc_key = "fc.weight" if "fc.weight" in source else "encoder.fc.weight"
    hidden_norm_key = "hidden_norm.weight" if "hidden_norm.weight" in source else "encoder.output_norm_enc.weight"

    weights = DFlash2Weights(
        fc=matmul(fc_key, fc_dtype, "fc.weight"),
        hidden_norm=norm(hidden_norm_key, "hidden_norm.weight"),
        final_norm=norm("norm.weight"),
        selector_hidden_proj=matmul("candidate_selector.hidden_projection.weight", ttnn.bfloat16),
        layers=layers,
    )
    source.close()
    return weights
