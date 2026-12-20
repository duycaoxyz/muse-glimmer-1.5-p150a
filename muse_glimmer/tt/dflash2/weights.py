# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Muse Glimmer 1.5 DFlash2 weight loading (standard or DRAM-streaming MLP, attention & fc)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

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
from muse_glimmer.utils.lazy_state_dict import LazyStateDict

from .conv import TtDynamicCausalConv


@dataclass(frozen=True)
class DFlash2LayerWeights:
    input_layernorm: ttnn.Tensor
    post_attention_layernorm: ttnn.Tensor
    qkv_proj: ttnn.Tensor | None
    kv_proj: ttnn.Tensor | None
    o_proj: ttnn.Tensor | None
    q_norm: ttnn.Tensor
    k_norm: ttnn.Tensor
    mlp_gate: ttnn.Tensor | None
    mlp_up: ttnn.Tensor | None
    mlp_down: ttnn.Tensor | None
    attention_conv: TtDynamicCausalConv
    mlp_conv: TtDynamicCausalConv
    stream_mlp_gate_up: StreamDecodeMatmul | None = None
    stream_mlp_down: StreamDecodeMatmul | None = None
    unstream_mlp_gate_up: StreamUnstreamer | None = None
    unstream_mlp_down: StreamUnstreamer | None = None
    stream_qkv: StreamDecodeMatmul | None = None
    unstream_qkv: StreamUnstreamer | None = None
    stream_kv: StreamDecodeMatmul | None = None
    unstream_kv: StreamUnstreamer | None = None
    stream_out: StreamDecodeMatmul | None = None
    unstream_out: StreamUnstreamer | None = None


@dataclass(frozen=True)
class DFlash2Weights:
    fc: ttnn.Tensor | None
    hidden_norm: ttnn.Tensor
    final_norm: ttnn.Tensor
    selector_hidden_proj: ttnn.Tensor
    layers: list[DFlash2LayerWeights]
    stream_fc: StreamDecodeMatmul | None = None
    unstream_fc: StreamUnstreamer | None = None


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
    stream_decode: bool = True,
) -> DFlash2Weights:
    if mesh_device.get_num_devices() != 1:
        raise ValueError("Muse Glimmer DFlash2 supports one device only")
    if safetensors_dir is None:
        raise ValueError("safetensors_dir must point at meta-models/Muse-Glimmer-1.5-30B-assistant")

    source = LazyStateDict(Path(safetensors_dir))
    cache_root = Path(cache_dir or Path(safetensors_dir) / "tensor_cache_dflash2_p150a")
    cache_root.mkdir(parents=True, exist_ok=True)

    use_stream_mlp = bool(stream_decode)
    gu_preset = dn_preset = None
    if use_stream_mlp:
        try:
            gu_preset = choose_preset_for_shape(
                config.hidden_size, config.intermediate_size, glu=True, base=PRESETS["dflash_mlp_gate_up"]
            )
            dn_preset = choose_preset_for_shape(
                config.intermediate_size, config.hidden_size, glu=False, base=PRESETS["dflash_mlp_down"]
            )
        except ValueError:
            use_stream_mlp = False

    q_dim = config.num_attention_heads * config.head_dim
    kv_dim = config.num_key_value_heads * config.head_dim
    qkv_dim = q_dim + 2 * kv_dim
    use_stream_attn = bool(stream_decode)
    qkv_preset = kv_preset = out_preset = None
    if use_stream_attn:
        try:
            qkv_preset = choose_preset_for_shape(config.hidden_size, qkv_dim, glu=False, base=PRESETS["dflash_qkv"])
            kv_preset = choose_preset_for_shape(config.hidden_size, 2 * kv_dim, glu=False, base=PRESETS["dflash_kv"])
            out_preset = choose_preset_for_shape(q_dim, config.hidden_size, glu=False, base=PRESETS["dflash_out"])
        except ValueError:
            use_stream_attn = False

    fc_in_dim = len(config.target_layer_ids) * config.hidden_size
    use_stream_fc = bool(stream_decode)
    fc_preset = None
    if use_stream_fc:
        try:
            fc_preset = choose_preset_for_shape(fc_in_dim, config.hidden_size, glu=False, base=PRESETS["dflash_fc"])
        except ValueError:
            use_stream_fc = False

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
        # Keep tiny [6656, 416] dynamic-conv projection in BFP8 even when attention is BFP4.
        proj_w = matmul(f"{prefix}.kernel_projection.weight", ttnn.bfloat8_b)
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

    stream_fidelity = ttnn.MathFidelity.HiFi2  # DFlash2 outlier channels need HiFi2 + FP32 DEST

    layers = []
    for layer_idx in range(config.num_hidden_layers):
        prefix = f"layers.{layer_idx}"
        if use_stream_attn:
            qkv_stem = get_cache_file_name(cache_root, f"{prefix}.self_attn.qkv_proj.{qkv_preset.tag}")
            kv_stem = get_cache_file_name(cache_root, f"{prefix}.self_attn.kv_proj.{kv_preset.tag}")
            o_stem = get_cache_file_name(cache_root, f"{prefix}.self_attn.o_proj.{out_preset.tag}")

            qkv_host = cached_tensor_placeholder(qkv_stem, attention_dtype, ttnn.TILE_LAYOUT)
            kv_host = cached_tensor_placeholder(kv_stem, attention_dtype, ttnn.TILE_LAYOUT)
            if qkv_host is None or kv_host is None:
                wq_t = source[f"{prefix}.self_attn.q_proj.weight"].transpose(-2, -1)
                wk_t = source[f"{prefix}.self_attn.k_proj.weight"].transpose(-2, -1)
                wv_t = source[f"{prefix}.self_attn.v_proj.weight"].transpose(-2, -1)
                if qkv_host is None:
                    qkv_host = stream_weight_torch(torch.cat([wq_t, wk_t, wv_t], dim=-1), qkv_preset)
                if kv_host is None:
                    kv_host = stream_weight_torch(torch.cat([wk_t, wv_t], dim=-1), kv_preset)
                del wq_t, wk_t, wv_t

            qkv_w = ttnn.as_tensor(
                qkv_host,
                device=mesh_device,
                dtype=attention_dtype,
                layout=ttnn.TILE_LAYOUT,
                cache_file_name=qkv_stem,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            kv_w = ttnn.as_tensor(
                kv_host,
                device=mesh_device,
                dtype=attention_dtype,
                layout=ttnn.TILE_LAYOUT,
                cache_file_name=kv_stem,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            del qkv_host, kv_host

            o_host = cached_tensor_placeholder(o_stem, attention_dtype, ttnn.TILE_LAYOUT)
            if o_host is None:
                o_host = stream_weight_torch(source[f"{prefix}.self_attn.o_proj.weight"].transpose(-2, -1), out_preset)
            o_w = ttnn.as_tensor(
                o_host,
                device=mesh_device,
                dtype=attention_dtype,
                layout=ttnn.TILE_LAYOUT,
                cache_file_name=o_stem,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            del o_host

            qkv_proj = kv_proj = o_proj = None
            stream_qkv = StreamDecodeMatmul(mesh_device, qkv_w, qkv_preset, math_fidelity=stream_fidelity, pad_zero=True)
            unstream_qkv = StreamUnstreamer(mesh_device, qkv_w, qkv_preset)
            stream_kv = StreamDecodeMatmul(mesh_device, kv_w, kv_preset, math_fidelity=stream_fidelity, pad_zero=True)
            unstream_kv = StreamUnstreamer(mesh_device, kv_w, kv_preset)
            stream_out = StreamDecodeMatmul(mesh_device, o_w, out_preset, math_fidelity=stream_fidelity, pad_zero=True)
            unstream_out = StreamUnstreamer(mesh_device, o_w, out_preset)
        else:
            q_proj = matmul(f"{prefix}.self_attn.q_proj.weight", attention_dtype)
            k_proj = matmul(f"{prefix}.self_attn.k_proj.weight", attention_dtype)
            v_proj = matmul(f"{prefix}.self_attn.v_proj.weight", attention_dtype)
            qkv_proj = ttnn.concat([q_proj, k_proj, v_proj], dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            kv_proj = ttnn.concat([k_proj, v_proj], dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(q_proj)
            ttnn.deallocate(k_proj)
            ttnn.deallocate(v_proj)
            o_proj = matmul(f"{prefix}.self_attn.o_proj.weight", attention_dtype)
            stream_qkv = unstream_qkv = stream_kv = unstream_kv = stream_out = unstream_out = None

        if use_stream_mlp:
            gu_stem = get_cache_file_name(cache_root, f"{prefix}.mlp.gate_up_proj.{gu_preset.tag}")
            gu_host = cached_tensor_placeholder(gu_stem, mlp_dtype, ttnn.TILE_LAYOUT)
            if gu_host is None:
                wg_t = source[f"{prefix}.mlp.gate_proj.weight"].transpose(-2, -1)
                wu_t = source[f"{prefix}.mlp.up_proj.weight"].transpose(-2, -1)
                gu_host = stream_weight_torch(wg_t, gu_preset, w3=wu_t)
            gu_w = ttnn.as_tensor(
                gu_host,
                device=mesh_device,
                dtype=mlp_dtype,
                layout=ttnn.TILE_LAYOUT,
                cache_file_name=gu_stem,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

            dn_stem = get_cache_file_name(cache_root, f"{prefix}.mlp.down_proj.{dn_preset.tag}")
            dn_host = cached_tensor_placeholder(dn_stem, mlp_dtype, ttnn.TILE_LAYOUT)
            if dn_host is None:
                wd_t = source[f"{prefix}.mlp.down_proj.weight"].transpose(-2, -1)
                dn_host = stream_weight_torch(wd_t, dn_preset)
            dn_w = ttnn.as_tensor(
                dn_host,
                device=mesh_device,
                dtype=mlp_dtype,
                layout=ttnn.TILE_LAYOUT,
                cache_file_name=dn_stem,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            mlp_gate = mlp_up = mlp_down = None
            stream_gu = StreamDecodeMatmul(mesh_device, gu_w, gu_preset, math_fidelity=stream_fidelity, pad_zero=True)
            stream_dn = StreamDecodeMatmul(mesh_device, dn_w, dn_preset, math_fidelity=stream_fidelity, pad_zero=True)
            unstream_gu = StreamUnstreamer(mesh_device, gu_w, gu_preset)
            unstream_dn = StreamUnstreamer(mesh_device, dn_w, dn_preset)
        else:
            mlp_gate = matmul(f"{prefix}.mlp.gate_proj.weight", mlp_dtype)
            mlp_up = matmul(f"{prefix}.mlp.up_proj.weight", mlp_dtype)
            mlp_down = matmul(f"{prefix}.mlp.down_proj.weight", mlp_dtype)
            stream_gu = stream_dn = unstream_gu = unstream_dn = None

        layers.append(
            DFlash2LayerWeights(
                input_layernorm=norm(f"{prefix}.input_layernorm.weight"),
                post_attention_layernorm=norm(f"{prefix}.post_attention_layernorm.weight"),
                qkv_proj=qkv_proj,
                kv_proj=kv_proj,
                o_proj=o_proj,
                q_norm=norm(f"{prefix}.self_attn.q_norm.weight"),
                k_norm=norm(f"{prefix}.self_attn.k_norm.weight"),
                mlp_gate=mlp_gate,
                mlp_up=mlp_up,
                mlp_down=mlp_down,
                attention_conv=load_conv(f"{prefix}.attention_conv"),
                mlp_conv=load_conv(f"{prefix}.mlp_conv"),
                stream_mlp_gate_up=stream_gu,
                stream_mlp_down=stream_dn,
                unstream_mlp_gate_up=unstream_gu,
                unstream_mlp_down=unstream_dn,
                stream_qkv=stream_qkv,
                unstream_qkv=unstream_qkv,
                stream_kv=stream_kv,
                unstream_kv=unstream_kv,
                stream_out=stream_out,
                unstream_out=unstream_out,
            )
        )

    fc_key = "fc.weight" if "fc.weight" in source else "encoder.fc.weight"
    hidden_norm_key = "hidden_norm.weight" if "hidden_norm.weight" in source else "encoder.output_norm_enc.weight"

    if use_stream_fc:
        fc_stem = get_cache_file_name(cache_root, f"fc.weight.{fc_preset.tag}")
        fc_host = cached_tensor_placeholder(fc_stem, fc_dtype, ttnn.TILE_LAYOUT)
        if fc_host is None:
            fc_host = stream_weight_torch(source[fc_key].transpose(-2, -1), fc_preset)
        fc_w = ttnn.as_tensor(
            fc_host,
            device=mesh_device,
            dtype=fc_dtype,
            layout=ttnn.TILE_LAYOUT,
            cache_file_name=fc_stem,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        del fc_host
        fc_tensor = None
        stream_fc = StreamDecodeMatmul(mesh_device, fc_w, fc_preset, math_fidelity=stream_fidelity, pad_zero=True)
        unstream_fc = StreamUnstreamer(mesh_device, fc_w, fc_preset)
    else:
        fc_tensor = matmul(fc_key, fc_dtype, "fc.weight")
        stream_fc = unstream_fc = None

    weights = DFlash2Weights(
        fc=fc_tensor,
        hidden_norm=norm(hidden_norm_key, "hidden_norm.weight"),
        final_norm=norm("norm.weight"),
        selector_hidden_proj=matmul("candidate_selector.hidden_projection.weight", ttnn.bfloat16),
        layers=layers,
        stream_fc=stream_fc,
        unstream_fc=unstream_fc,
    )
    source.close()
    return weights
