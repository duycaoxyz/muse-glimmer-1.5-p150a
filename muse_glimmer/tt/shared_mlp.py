# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Muse Glimmer's dense SwiGLU feed-forward block."""

import ttnn

from muse_glimmer.tt.matmul_config import decode_1d_program_config
from muse_glimmer.utils.general_utils import cached_tensor_placeholder, get_cache_file_name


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
    ):
        down_dtype = down_dtype or dtype
        down_cache_path = down_cache_path or tensor_cache_path

        def load(name, weight_dtype, cache_root):
            cache_name = get_cache_file_name(cache_root, f"{name}.weight")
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
        def _mlp_ck(w_dtype):
            fid = ttnn.MathFidelity.LoFi if w_dtype == ttnn.bfloat4_b else ttnn.MathFidelity.HiFi2
            return ttnn.init_device_compute_kernel_config(
                device.arch(),
                math_fidelity=fid,
                math_approx_mode=False,
                fp32_dest_acc_en=False,
                packer_l1_acc=True,
            )

        self.compute_kernel_config = _mlp_ck(dtype)
        self.down_compute_kernel_config = self.compute_kernel_config if down_dtype == dtype else _mlp_ck(down_dtype)
        self.decode_gate_up_program_config = decode_1d_program_config(
            device, int(self.gate_proj.shape[-2]), int(self.gate_proj.shape[-1]), in0_block_w=4
        )
        self.decode_down_program_config = decode_1d_program_config(
            device, int(self.down_proj.shape[-2]), int(self.down_proj.shape[-1]), in0_block_w=4
        )

    def __call__(self, hidden_states):
        is_tile_decode = int(hidden_states.shape[2]) == ttnn.TILE_SIZE
        gate_up_pc = self.decode_gate_up_program_config if is_tile_decode else None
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
        down_program_config = self.decode_down_program_config if is_tile_decode else None
        output = ttnn.linear(
            intermediate,
            self.down_proj,
            program_config=down_program_config,
            compute_kernel_config=self.down_compute_kernel_config,
        )
        intermediate.deallocate(True)
        return output
