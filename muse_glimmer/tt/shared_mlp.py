# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Muse Glimmer's dense SwiGLU feed-forward block (standard or DRAM-streaming decode)."""

from __future__ import annotations

import os

import ttnn

from muse_glimmer.tt.fast import (
    PRESETS,
    StreamDecodeMatmul,
    StreamUnstreamer,
    choose_preset_for_shape,
    prefill_glu_mlp,
    stream_weight_torch,
)
from muse_glimmer.tt.matmul_config import decode_1d_program_config, prefill_2d_program_config
from muse_glimmer.utils.general_utils import cached_tensor_placeholder, get_cache_file_name


def _mlp_compute_config(device, weight_dtype):
    fid = ttnn.MathFidelity.LoFi if weight_dtype == ttnn.bfloat4_b else ttnn.MathFidelity.HiFi2
    return ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=fid,
        math_approx_mode=False,
        fp32_dest_acc_en=False,
        packer_l1_acc=True,
    )


class SharedMLP:
    def __init__(
        self,
        device,
        state_dict,
        dtype=ttnn.bfloat4_b,
        tensor_cache_path=None,
        *,
        down_dtype=None,
        down_cache_path=None,
        stream_decode: bool = True,
        hidden_size: int | None = None,
        intermediate_size: int | None = None,
    ):
        down_dtype = down_dtype or dtype
        down_cache_path = down_cache_path or tensor_cache_path
        self.device = device
        self.stream_decode = bool(stream_decode)
        self.compute_kernel_config = _mlp_compute_config(device, dtype)
        self.down_compute_kernel_config = (
            self.compute_kernel_config if down_dtype == dtype else _mlp_compute_config(device, down_dtype)
        )

        # Infer dimensions without forcing full tensor loads on cache hits when dimensions are provided
        if hidden_size is None or intermediate_size is None:
            w_g = state_dict["gate_proj.weight"]
            intermediate_size, hidden_size = int(w_g.shape[0]), int(w_g.shape[1])
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)

        if self.stream_decode:
            try:
                gu_preset = choose_preset_for_shape(
                    self.hidden_size, self.intermediate_size, glu=True, base=PRESETS["mlp_gate_up"]
                )
                dn_preset = choose_preset_for_shape(
                    self.intermediate_size, self.hidden_size, glu=False, base=PRESETS["mlp_down"]
                )
            except ValueError:
                self.stream_decode = False

        def _suffix(*keys: str) -> str:
            fn = getattr(state_dict, "cache_tag_for", None)
            tag = fn(*keys) if callable(fn) else None
            return f".{tag}" if tag else ""

        if self.stream_decode:
            gu_sfx = _suffix("gate_proj.weight", "up_proj.weight")
            dn_sfx = _suffix("down_proj.weight")
            gu_cache = get_cache_file_name(tensor_cache_path, f"gate_up_proj.{gu_preset.tag}{gu_sfx}")
            gu_host = cached_tensor_placeholder(gu_cache, dtype, ttnn.TILE_LAYOUT)
            if gu_host is None:
                w_gate_t = state_dict["gate_proj.weight"].transpose(-2, -1)
                w_up_t = state_dict["up_proj.weight"].transpose(-2, -1)
                gu_host = stream_weight_torch(w_gate_t, gu_preset, w3=w_up_t)
                del w_gate_t, w_up_t
            self.gate_up_stream = ttnn.as_tensor(
                gu_host,
                device=device,
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                cache_file_name=gu_cache,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            del gu_host

            dn_cache = get_cache_file_name(down_cache_path, f"down_proj.{dn_preset.tag}{dn_sfx}")
            dn_host = cached_tensor_placeholder(dn_cache, down_dtype, ttnn.TILE_LAYOUT)
            if dn_host is None:
                w_down_t = state_dict["down_proj.weight"].transpose(-2, -1)
                dn_host = stream_weight_torch(w_down_t, dn_preset)
                del w_down_t
            self.down_stream = ttnn.as_tensor(
                dn_host,
                device=device,
                dtype=down_dtype,
                layout=ttnn.TILE_LAYOUT,
                cache_file_name=dn_cache,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            del dn_host

            self.stream_gate_up = StreamDecodeMatmul(
                device,
                self.gate_up_stream,
                gu_preset,
                math_fidelity=self.compute_kernel_config.math_fidelity,
                pad_zero=True,
            )
            self.stream_down = StreamDecodeMatmul(
                device,
                self.down_stream,
                dn_preset,
                math_fidelity=self.down_compute_kernel_config.math_fidelity,
                pad_zero=True,
            )
            self.unstream_gate_up = StreamUnstreamer(device, self.gate_up_stream, gu_preset)
            self.unstream_down = StreamUnstreamer(device, self.down_stream, dn_preset)
            self.gate_proj = None
            self.up_proj = None
            self.down_proj = None
            return

        def load(name, weight_dtype, cache_root):
            cache_name = get_cache_file_name(cache_root, f"{name}.weight{_suffix(f'{name}.weight')}")
            tensor = cached_tensor_placeholder(cache_name, weight_dtype, ttnn.TILE_LAYOUT)
            if tensor is None:
                tensor = state_dict[f"{name}.weight"].transpose(-2, -1).unsqueeze(0).unsqueeze(0)
            return ttnn.as_tensor(
                tensor,
                device=device,
                dtype=weight_dtype,
                layout=ttnn.TILE_LAYOUT,
                cache_file_name=cache_name,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        self.gate_proj = load("gate_proj", dtype, tensor_cache_path)
        self.up_proj = load("up_proj", dtype, tensor_cache_path)
        self.down_proj = load("down_proj", down_dtype, down_cache_path)
        self.decode_gate_up_program_config = decode_1d_program_config(
            device, int(self.gate_proj.shape[-2]), int(self.gate_proj.shape[-1]), in0_block_w=4
        )
        self.decode_down_program_config = decode_1d_program_config(
            device, int(self.down_proj.shape[-2]), int(self.down_proj.shape[-1]), in0_block_w=4
        )

    def __call__(self, hidden_states, *, decode_rows: int | None = None):
        m_dim = int(hidden_states.shape[2])
        is_tile_decode = m_dim == ttnn.TILE_SIZE

        if self.stream_decode:
            if is_tile_decode:
                rows = int(decode_rows) if decode_rows is not None else m_dim
                intermediate = self.stream_gate_up(hidden_states, rows=rows, x_first=True)
                output = self.stream_down(intermediate, rows=rows, x_first=True)
                intermediate.deallocate(True)
                return output
            # Prefill path: bit-exact on-device tile unstream -> stock 2D multicast SwiGLU (3.40 ms/layer on p150a)
            # or opt-in fused FP32-acc prefill_glu (MUSE_PREFILL_GLU=1) -> immediate free.
            gate_w, up_w = self.unstream_gate_up()
            use_prefill_glu = os.getenv("MUSE_PREFILL_GLU", "0") == "1" and m_dim >= 256
            intermediate = None
            if use_prefill_glu:
                intermediate = prefill_glu_mlp(
                    hidden_states,
                    gate_w,
                    up_w,
                    math_fidelity=self.compute_kernel_config.math_fidelity,
                    mode=os.getenv("MUSE_PREFILL_GLU_MODE", "exact"),
                )
            if intermediate is not None:
                gate_w.deallocate(True)
                up_w.deallocate(True)
            else:
                gate_up_pc = prefill_2d_program_config(
                    self.device, m_dim, self.hidden_size, self.intermediate_size, gate_w.dtype
                )
                gate = ttnn.linear(
                    hidden_states,
                    gate_w,
                    program_config=gate_up_pc,
                    compute_kernel_config=self.compute_kernel_config,
                )
                gate_w.deallocate(True)
                up = ttnn.linear(
                    hidden_states,
                    up_w,
                    program_config=gate_up_pc,
                    compute_kernel_config=self.compute_kernel_config,
                )
                up_w.deallocate(True)
                intermediate = ttnn.multiply(gate, up, input_tensor_a_activations=[ttnn.UnaryOpType.SILU])
                gate.deallocate(True)
                up.deallocate(True)
            down_w = self.unstream_down()
            down_pc = prefill_2d_program_config(
                self.device, m_dim, self.intermediate_size, self.hidden_size, down_w.dtype
            )
            output = ttnn.linear(
                intermediate,
                down_w,
                program_config=down_pc,
                compute_kernel_config=self.down_compute_kernel_config,
            )
            down_w.deallocate(True)
            intermediate.deallocate(True)
            return output

        gate_up_pc = (
            self.decode_gate_up_program_config
            if is_tile_decode
            else prefill_2d_program_config(
                self.device, m_dim, self.hidden_size, self.intermediate_size, self.gate_proj.dtype
            )
        )
        gate = ttnn.linear(
            hidden_states,
            self.gate_proj,
            program_config=gate_up_pc,
            compute_kernel_config=self.compute_kernel_config,
        )
        up = ttnn.linear(
            hidden_states,
            self.up_proj,
            program_config=gate_up_pc,
            compute_kernel_config=self.compute_kernel_config,
        )
        intermediate = ttnn.multiply(gate, up, input_tensor_a_activations=[ttnn.UnaryOpType.SILU])
        gate.deallocate(True)
        up.deallocate(True)
        down_pc = (
            self.decode_down_program_config
            if is_tile_decode
            else prefill_2d_program_config(
                self.device, m_dim, self.intermediate_size, self.hidden_size, self.down_proj.dtype
            )
        )
        output = ttnn.linear(
            intermediate,
            self.down_proj,
            program_config=down_pc,
            compute_kernel_config=self.down_compute_kernel_config,
        )
        intermediate.deallocate(True)
        return output
