# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Single-device DFlash2 grouped dynamic causal convolution (kernel_size=2) on a 32-row tile."""

from __future__ import annotations

import torch
import ttnn

from muse_glimmer.tt.matmul_config import decode_1d_program_config

from .fast_conv import FastDynamicConvOp


_EXPAND_CACHE: dict[tuple[int, int, int], ttnn.Tensor] = {}
_SHIFT_CACHE: dict[tuple[int, int, int], ttnn.Tensor] = {}


def _exact_config(device):
    return ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )


def _expand_matrix(device, hidden: int, group_size: int) -> ttnn.Tensor:
    """0/1 matrix [1, 1, groups, hidden]: E[g, c] = 1 iff c // group_size == g."""
    key = (id(device), hidden, group_size)
    if key not in _EXPAND_CACHE:
        groups = hidden // group_size
        e = (torch.arange(hidden)[None, :] // group_size == torch.arange(groups)[:, None]).to(torch.bfloat16)
        _EXPAND_CACHE[key] = ttnn.from_torch(
            e.view(1, 1, groups, hidden).contiguous(),
            device=device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
    return _EXPAND_CACHE[key]


def block_shift_matrix(block_rows: int, rows: int = 32) -> torch.Tensor:
    """0/1 matrix [rows, rows] for causal shift of block_rows-sized blocks inside a rows-row tile."""
    s = torch.zeros(rows, rows, dtype=torch.bfloat16)
    for t in range(1, rows):
        if t % block_rows:
            s[t, t - 1] = 1.0
    return s


def _shift_matrix(device, block_rows: int, rows: int = 32) -> ttnn.Tensor:
    key = (id(device), block_rows, rows)
    if key not in _SHIFT_CACHE:
        s = block_shift_matrix(block_rows, rows)
        _SHIFT_CACHE[key] = ttnn.from_torch(
            s.view(1, 1, rows, rows).contiguous(),
            device=device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
    return _SHIFT_CACHE[key]


def clear_conv_caches() -> None:
    """Deallocate cached expand/shift matrices (useful across test device lifecycles)."""
    for cache in (_EXPAND_CACHE, _SHIFT_CACHE):
        for tensor in cache.values():
            try:
                ttnn.deallocate(tensor)
            except Exception:
                pass
        cache.clear()


class TtDynamicCausalConv:
    """Single-device DFlash2 grouped dynamic causal convolution on [1, 1, rows, H] BF16 tensors.

    Supports rows = 32 (traced path) or any multiple of 32 (e.g. 64 in eager path).
    """

    def __init__(
        self,
        device,
        base_kernel: list[list[ttnn.Tensor]],
        proj_w: ttnn.Tensor,
        *,
        hidden_size: int,
        group_size: int = 16,
        block_rows: int = 16,
        proj_cfg=None,
    ):
        self.device = device
        self.hidden = hidden_size
        self.group_size = group_size
        self.groups = hidden_size // group_size
        self.kernel_size = 2
        self.per_stage = self.kernel_size * self.groups
        self.block_rows = block_rows
        self.proj_w = proj_w
        self.base = base_kernel
        self._expand = None
        self.proj_cfg = proj_cfg or ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        self.exact_cfg = _exact_config(device)
        self.proj_pc = decode_1d_program_config(
            device, int(proj_w.shape[-2]), int(proj_w.shape[-1]), in0_block_w=4
        )
        self.fast_conv = (
            FastDynamicConvOp(device, hidden_size=hidden_size, group_size=group_size, block_rows=block_rows)
            if (hidden_size % 512 == 0 and group_size == 16 and block_rows == 16)
            else None
        )

    def _convolve(self, v: ttnn.Tensor, dyn: ttnn.Tensor, stage: int) -> ttnn.Tensor:
        rows = int(v.shape[2])
        if v.memory_config().is_sharded():
            v = ttnn.sharded_to_interleaved(v, ttnn.L1_MEMORY_CONFIG)
        if self.fast_conv is not None and rows == ttnn.TILE_SIZE:
            return self.fast_conv(v, dyn, self.base[stage][0], self.base[stage][1], stage=stage)
        if self._expand is None:
            self._expand = _expand_matrix(self.device, self.hidden, self.group_size)
        shift = _shift_matrix(self.device, self.block_rows, rows)
        mem = ttnn.L1_MEMORY_CONFIG
        coefs = []
        for o in range(2):
            c0 = stage * self.per_stage + o * self.groups
            d = ttnn.slice(dyn, [0, 0, 0, c0], [1, 1, rows, c0 + self.groups])
            c = ttnn.linear(d, self._expand, compute_kernel_config=self.exact_cfg, memory_config=mem)
            ttnn.deallocate(d)
            c2 = ttnn.add(c, self.base[stage][o], memory_config=mem)
            ttnn.deallocate(c)
            coefs.append(c2)
        shifted = ttnn.matmul(shift, v, compute_kernel_config=self.exact_cfg, memory_config=mem)
        t0 = ttnn.mul(coefs[0], v, memory_config=mem)
        t1 = ttnn.mul(coefs[1], shifted, memory_config=mem)
        out = ttnn.add(t0, t1, memory_config=mem)
        for tensor in (*coefs, shifted, t0, t1):
            ttnn.deallocate(tensor)
        return out

    def prepare(self, h: ttnn.Tensor) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """h [1, 1, rows, H] -> (out [1, 1, rows, H], dyn [1, 1, rows, 4*groups])."""
        if h.memory_config().is_sharded():
            h = ttnn.sharded_to_interleaved(h, ttnn.L1_MEMORY_CONFIG)
        pc = self.proj_pc if int(h.shape[2]) == ttnn.TILE_SIZE else None
        dyn = ttnn.linear(
            h,
            self.proj_w,
            program_config=pc,
            compute_kernel_config=self.proj_cfg,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        return self._convolve(h, dyn, 0), dyn

    def finish(self, x: ttnn.Tensor, dyn: ttnn.Tensor) -> ttnn.Tensor:
        """x [1, 1, rows, H], dyn from prepare -> out [1, 1, rows, H]."""
        return self._convolve(x, dyn, 1)
