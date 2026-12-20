# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""8-core bank-striped L1-resident RMSNorm & Fused PostNorm + ResidualAdd + PreNorm."""

from __future__ import annotations

import ttnn

from .common import (
    DRAM,
    KERNELS,
    TILE_BYTES,
    CachedProgram,
    build_stream_kernels,
    f32_bits,
    row_ranges,
    stream_workers,
)

_KERNEL = str(KERNELS / "rms_norm_fused.cpp")
_TILE = ttnn.Tile((32, 32))


def _cb(buf_idx: int, dtype, ntiles: int, core_ranges: ttnn.CoreRangeSet) -> ttnn.CBDescriptor:
    tb = TILE_BYTES[dtype]
    return ttnn.CBDescriptor(
        total_size=max(1, int(ntiles)) * tb,
        core_ranges=core_ranges,
        format_descriptors=[
            ttnn.CBFormatDescriptor(
                buffer_index=buf_idx,
                data_format=dtype,
                page_size=tb,
                tile=ttnn.TileDescriptor(_TILE),
            )
        ],
    )


class FastRMSNormOp:
    """Trace-safe 8-core bank-striped RMSNorm (fused=0), PostNorm+Add+PreNorm (fused=1),
    or ResidualAdd+PreNorm (fused=2).

    Works on [1, 1, 32, H] TILE BF16 activations (rows 1..32) and existing [1, 1, 1, H] TILE BF16
    RMSNorm weights with zero cache rebuild and full FP32 accumulation.
    """

    def __init__(
        self,
        device,
        hidden_size: int,
        eps1: float,
        eps2: float = 1e-5,
        *,
        fused: bool | int = False,
        math_fidelity=ttnn.MathFidelity.HiFi2,
    ):
        if hidden_size % 32 != 0:
            raise ValueError(f"FastRMSNormOp requires hidden_size divisible by 32, got {hidden_size}")
        self.device = device
        self.hidden_size = int(hidden_size)
        self.ht = self.hidden_size // 32
        self.eps1 = float(eps1)
        self.eps2 = float(eps2)
        self.mode = int(fused)
        if self.mode not in (0, 1, 2):
            raise ValueError(f"FastRMSNormOp fused mode must be 0, 1, or 2, got {fused}")
        self.fused = self.mode != 0
        self.math_fidelity = math_fidelity
        # Pick 1 worker right next to each DRAM bank (up to min(8, ht) cores).
        bank_workers = [row[0] for row in stream_workers(device, 1)]
        self.num_cores = min(len(bank_workers), self.ht)
        self.cores = bank_workers[: self.num_cores]
        self.core_ranges = row_ranges(self.cores)
        # Physical NOC coordinates of each worker (for BRISC gather/unicast).
        self.noc_coords: list[int] = []
        for c in self.cores:
            phys = device.worker_core_from_logical_core(c)
            self.noc_coords.extend((int(phys.x), int(phys.y)))
        # Bank-striped tile assignment: core r owns tiles r, r + num_cores, ...
        # When num_cores == 8, core b owns ONLY tiles in DRAM bank b (100% bank-local!).
        self.per_core_rt = []
        self.max_ntiles = 0
        for rank, c in enumerate(self.cores):
            nt = (self.ht - rank + self.num_cores - 1) // self.num_cores
            self.max_ntiles = max(self.max_ntiles, nt)
            self.per_core_rt.append((c, [rank, nt, rank, self.num_cores]))
        self._cache = CachedProgram()

    def _build_program(self, sub, x, w1, w2, out_x, out_norm):
        nt = self.max_ntiles
        inv_h = 1.0 / float(self.hidden_size)
        named_ct = [
            ("fused", self.mode),
            ("num_cores", self.num_cores),
            ("inv_h_bits", f32_bits(inv_h)),
            ("eps1_bits", f32_bits(self.eps1)),
            ("eps2_bits", f32_bits(self.eps2)),
        ]
        ncrisc_ct = (
            ttnn.TensorAccessorArgs(sub).get_compile_time_args()
            + ttnn.TensorAccessorArgs(x).get_compile_time_args()
            + ttnn.TensorAccessorArgs(w1).get_compile_time_args()
            + ttnn.TensorAccessorArgs(w2).get_compile_time_args()
        )
        brisc_ct = (
            ttnn.TensorAccessorArgs(out_x).get_compile_time_args()
            + ttnn.TensorAccessorArgs(out_norm).get_compile_time_args()
        )
        common_rt = [
            int(sub.buffer_address()),
            int(x.buffer_address()),
            int(w1.buffer_address()),
            int(w2.buffer_address()),
            int(out_x.buffer_address()),
            int(out_norm.buffer_address()),
        ] + self.noc_coords

        compute_cfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=self.math_fidelity,
            fp32_dest_acc_en=True,
            dst_full_sync_en=False,
            math_approx_mode=False,
        )
        kernels = build_stream_kernels(
            _KERNEL,
            self.core_ranges,
            ncrisc_named_ct=named_ct,
            brisc_named_ct=named_ct,
            trisc_named_ct=named_ct,
            ncrisc_ct=ncrisc_ct,
            brisc_ct=brisc_ct,
            ncrisc_common_rt=common_rt,
            brisc_common_rt=common_rt,
            ncrisc_per_core=self.per_core_rt,
            brisc_per_core=self.per_core_rt,
            trisc_per_core=self.per_core_rt,
            compute_config=compute_cfg,
        )
        cbs = [
            _cb(0, ttnn.bfloat16, nt, self.core_ranges),                                        # cb_sub
            _cb(1, ttnn.bfloat16, nt if self.mode != 0 else 1, self.core_ranges),               # cb_x
            _cb(2, ttnn.bfloat16, nt if self.mode != 2 else 1, self.core_ranges),               # cb_w1
            _cb(3, ttnn.bfloat16, nt if self.mode != 0 else 1, self.core_ranges),               # cb_w2
            _cb(4, ttnn.bfloat16, 1, self.core_ranges),                                         # cb_scaler
            _cb(5, ttnn.float32, 1, self.core_ranges),                                          # cb_sq
            _cb(6, ttnn.float32, 1, self.core_ranges),                                          # cb_partial
            _cb(7, ttnn.float32, self.num_cores, self.core_ranges),                             # cb_gather
            _cb(8, ttnn.bfloat16, 1, self.core_ranges),                                         # cb_inv
            _cb(9, ttnn.bfloat16, 1, self.core_ranges),                                         # cb_inv_local
            _cb(10, ttnn.bfloat16, nt, self.core_ranges),                                       # cb_tmp
            _cb(11, ttnn.bfloat16, nt if self.mode == 1 else 1, self.core_ranges),              # cb_tmp2
            _cb(16, ttnn.bfloat16, nt if self.mode != 0 else 1, self.core_ranges),              # cb_xnew
            _cb(17, ttnn.bfloat16, nt, self.core_ranges),                                       # cb_out
        ]
        sems = [
            ttnn.SemaphoreDescriptor(id=0, core_ranges=self.core_ranges, initial_value=0),
            ttnn.SemaphoreDescriptor(id=1, core_ranges=self.core_ranges, initial_value=0),
        ]
        return ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)

    def __call__(self, sub, w1=None, *, x=None, w2=None, out_x=None, out_norm=None):
        """Run standalone RMSNorm (mode=0), PostNorm+Add+PreNorm (mode=1), or Add+PreNorm (mode=2)."""
        shape = sub.shape
        if int(shape[2]) != 32 or int(shape[3]) != self.hidden_size:
            raise ValueError(f"FastRMSNormOp expects [1,1,32,{self.hidden_size}], got {tuple(shape)}")
        if self.mode == 1:
            if w1 is None or x is None or w2 is None:
                raise ValueError("fused=1 requires w1, x, and w2")
            if out_x is None:
                out_x = ttnn.allocate_tensor_on_device(shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device, DRAM)
            if out_norm is None:
                out_norm = ttnn.allocate_tensor_on_device(shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device, DRAM)
            tensors = [sub, x, w1, w2, out_x, out_norm]
            self._cache.run(tensors, lambda: self._build_program(sub, x, w1, w2, out_x, out_norm))
            return out_x, out_norm
        if self.mode == 2:
            if x is None or w2 is None:
                raise ValueError("fused=2 (Add+PreNorm) requires x and w2")
            if out_x is None:
                out_x = ttnn.allocate_tensor_on_device(shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device, DRAM)
            if out_norm is None:
                out_norm = ttnn.allocate_tensor_on_device(shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device, DRAM)
            tensors = [sub, x, w2, w2, out_x, out_norm]
            self._cache.run(tensors, lambda: self._build_program(sub, x, w2, w2, out_x, out_norm))
            return out_x, out_norm
        if w1 is None:
            raise ValueError("fused=0 requires w1")
        if out_norm is None:
            out_norm = ttnn.allocate_tensor_on_device(shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device, DRAM)
        # Pass dummy tensors for unused compile-time TensorAccessorArgs slots
        tensors = [sub, sub, w1, w1, out_norm, out_norm]
        self._cache.run(tensors, lambda: self._build_program(sub, sub, w1, w1, out_norm, out_norm))
        return out_norm
