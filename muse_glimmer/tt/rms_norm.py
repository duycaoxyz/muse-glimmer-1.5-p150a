# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Muse Glimmer RMSNorm weight loading and execution."""

import torch
import ttnn

from muse_glimmer.utils.general_utils import cached_tensor_placeholder


class RMSNorm:
    def __init__(self, device, hidden_size, state_dict, eps, tensor_cache_path=None, centered=False):
        self.eps = eps
        self.compute_kernel_config = ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=False,
            packer_l1_acc=False,
        )
        cache_name = f"{tensor_cache_path}.weight" if tensor_cache_path else None
        weight = cached_tensor_placeholder(cache_name, ttnn.bfloat16, ttnn.TILE_LAYOUT)
        if weight is None:
            weight = state_dict["weight"].float()
            if centered:
                weight = weight + 1.0
            # TILE [1, 1, 1, H] enables TTNN's large-tensor RMSNorm path so fp32 intermediates fit in L1 at H=6656.
            weight = weight.to(torch.bfloat16).reshape(1, 1, 1, -1).contiguous()
        self.weight = ttnn.as_tensor(
            weight,
            device=device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            cache_file_name=cache_name,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def forward(self, hidden_states):
        return ttnn.rms_norm(
            hidden_states,
            weight=self.weight,
            epsilon=self.eps,
            compute_kernel_config=self.compute_kernel_config,
        )
