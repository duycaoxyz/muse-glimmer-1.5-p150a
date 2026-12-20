# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Multi-core 2-level bank-striped L1-resident RMSNorm & Fused PostNorm + ResidualAdd + PreNorm
with optional fused online H32 Walsh-Hadamard rotation."""

from __future__ import annotations

import math

import torch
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
_H32_CACHE: dict[int, object] = {}


def _get_h32_tensor(device):
    key = id(device)
    t = _H32_CACHE.get(key)
    if t is None:
        h = torch.tensor([[1.0]], dtype=torch.float32)
        for _ in range(5):
            h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
        h = (h / math.sqrt(32.0)).to(torch.bfloat16).view(1, 1, 32, 32).contiguous()
        t = ttnn.from_torch(h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=DRAM)
        _H32_CACHE[key] = t
    return t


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
    """Trace-safe multi-core bank-striped RMSNorm (fused=0), PostNorm+Add+PreNorm (fused=1),
    or ResidualAdd+PreNorm (fused=2), with optional fused online H32 Walsh-Hadamard rotation.

    Uses `num_banks * cores_per_bank` link-disjoint workers (default 48 cores on Blackhole p150a
    for H=6656, falling back to 8 cores for small synthetic hidden sizes) with 2-level bank-local
    FP32 L1 tree reduction and full FP32 accumulation.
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
        cores_per_bank: int | None = None,
        hadamard_32: bool = False,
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
        self.hadamard_32 = bool(hadamard_32)

        # Pick cpb cores per DRAM bank (up to 6 cores/bank = 48 cores for H=6656, 4-5 tiles/core).
        grid = device.compute_with_storage_grid_size()
        max_banks = len(device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0))
        self.num_banks = min(max_banks, self.ht)
        if cores_per_bank is None:
            tiles_per_bank = self.ht // self.num_banks
            if tiles_per_bank >= 24 and int(grid.x) * int(grid.y) >= 64:
                cpb = 6
            elif tiles_per_bank >= 12 and int(grid.x) * int(grid.y) >= 32:
                cpb = 4
            else:
                cpb = 1
        else:
            cpb = max(1, min(int(cores_per_bank), max(1, self.ht // self.num_banks)))
        self.cpb = cpb
        self.num_cores = self.num_banks * self.cpb

        bank_rows = stream_workers(device, self.cpb)[: self.num_banks]
        self.cores = [c for row in bank_rows for c in row]
        self.core_ranges = row_ranges(self.cores)

        # Physical coords of each bank leader (b, 0) for Level-2 global gather/bcast
        self.leader_noc_coords: list[int] = []
        bank_phys = []
        for row in bank_rows:
            rphys = []
            for c in row:
                p = device.worker_core_from_logical_core(c)
                rphys.append((int(p.x), int(p.y)))
            bank_phys.append(rphys)
            self.leader_noc_coords.extend(rphys[0])

        # Bank-local striped tile assignment: core (b, c) owns tiles (b + c*num_banks) + i*num_cores
        self.per_core_rt = []
        self.max_ntiles = 0
        for b, (row, rphys) in enumerate(zip(bank_rows, bank_phys)):
            bl_x, bl_y = rphys[0]
            peer_coords = [v for xy in rphys[1:] for v in xy]
            for c, core in enumerate(row):
                start = b + c * self.num_banks
                nt = (self.ht - start + self.num_cores - 1) // self.num_cores if start < self.ht else 0
                self.max_ntiles = max(self.max_ntiles, nt)
                rt = [b, c, nt, start, self.num_cores, bl_x, bl_y]
                if c == 0:
                    rt.extend(peer_coords)
                self.per_core_rt.append((core, rt))
        self._had_tensor = _get_h32_tensor(device) if self.hadamard_32 else None
        self._cache = CachedProgram()

    def _build_program(self, sub, x, w1, w2, out_x, out_norm, had):
        nt = max(1, self.max_ntiles)
        inv_h = 1.0 / float(self.hidden_size)
        named_ct = [
            ("fused", self.mode),
            ("num_banks", self.num_banks),
            ("cpb", self.cpb),
            ("hadamard_32", int(self.hadamard_32)),
            ("inv_h_bits", f32_bits(inv_h)),
            ("eps1_bits", f32_bits(self.eps1)),
            ("eps2_bits", f32_bits(self.eps2)),
        ]
        ncrisc_ct = (
            ttnn.TensorAccessorArgs(sub).get_compile_time_args()
            + ttnn.TensorAccessorArgs(x).get_compile_time_args()
            + ttnn.TensorAccessorArgs(w1).get_compile_time_args()
            + ttnn.TensorAccessorArgs(w2).get_compile_time_args()
            + ttnn.TensorAccessorArgs(had).get_compile_time_args()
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
            int(had.buffer_address()),
        ] + self.leader_noc_coords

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
        need_tmp2 = self.mode == 1 or self.hadamard_32
        cbs = [
            _cb(0, ttnn.bfloat16, nt, self.core_ranges),                                        # cb_sub
            _cb(1, ttnn.bfloat16, nt if self.mode != 0 else 1, self.core_ranges),               # cb_x
            _cb(2, ttnn.bfloat16, nt if self.mode != 2 else 1, self.core_ranges),               # cb_w1
            _cb(3, ttnn.bfloat16, nt if self.mode != 0 else 1, self.core_ranges),               # cb_w2
            _cb(4, ttnn.bfloat16, 1, self.core_ranges),                                         # cb_scaler
            _cb(5, ttnn.float32, 1, self.core_ranges),                                          # cb_sq
            _cb(6, ttnn.float32, 1, self.core_ranges),                                          # cb_partial
            _cb(7, ttnn.float32, self.cpb, self.core_ranges),                                   # cb_bank_gather
            _cb(8, ttnn.float32, 1, self.core_ranges),                                          # cb_bank_part
            _cb(9, ttnn.float32, self.num_banks, self.core_ranges),                             # cb_glob_gather
            _cb(10, ttnn.bfloat16, 1, self.core_ranges),                                        # cb_inv
            _cb(11, ttnn.bfloat16, 1, self.core_ranges),                                        # cb_inv_local
            _cb(12, ttnn.bfloat16, 4, self.core_ranges),                                        # cb_tmp
            _cb(13, ttnn.bfloat16, 4 if need_tmp2 else 1, self.core_ranges),                    # cb_tmp2
            _cb(14, ttnn.bfloat16, 1, self.core_ranges),                                        # cb_had
            _cb(16, ttnn.bfloat16, nt if self.mode != 0 else 1, self.core_ranges),              # cb_xnew
            _cb(17, ttnn.bfloat16, nt, self.core_ranges),                                       # cb_out
        ]
        sems = [
            ttnn.SemaphoreDescriptor(id=0, core_ranges=self.core_ranges, initial_value=0),
            ttnn.SemaphoreDescriptor(id=1, core_ranges=self.core_ranges, initial_value=0),
            ttnn.SemaphoreDescriptor(id=2, core_ranges=self.core_ranges, initial_value=0),
        ]
        return ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)

    def __call__(
        self,
        sub,
        w1=None,
        *,
        x=None,
        w2=None,
        out_x=None,
        out_norm=None,
        output_memory_config=DRAM,
    ):
        """Run standalone RMSNorm (mode=0), PostNorm+Add+PreNorm (mode=1), or Add+PreNorm (mode=2)."""
        shape = sub.shape
        if int(shape[2]) != 32 or int(shape[3]) != self.hidden_size:
            raise ValueError(f"FastRMSNormOp expects [1,1,32,{self.hidden_size}], got {tuple(shape)}")
        mc = output_memory_config or DRAM
        if self.mode == 1:
            if w1 is None or x is None or w2 is None:
                raise ValueError("fused=1 requires w1, x, and w2")
            if out_x is None:
                out_x = ttnn.allocate_tensor_on_device(shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device, mc)
            if out_norm is None:
                out_norm = ttnn.allocate_tensor_on_device(shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device, mc)
            had = self._had_tensor if self._had_tensor is not None else w1
            tensors = [sub, x, w1, w2, out_x, out_norm, had]
            self._cache.run(tensors, lambda: self._build_program(sub, x, w1, w2, out_x, out_norm, had))
            return out_x, out_norm
        if self.mode == 2:
            if x is None or w2 is None:
                raise ValueError("fused=2 (Add+PreNorm) requires x and w2")
            if out_x is None:
                out_x = ttnn.allocate_tensor_on_device(shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device, mc)
            if out_norm is None:
                out_norm = ttnn.allocate_tensor_on_device(shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device, mc)
            had = self._had_tensor if self._had_tensor is not None else w2
            tensors = [sub, x, w2, w2, out_x, out_norm, had]
            self._cache.run(tensors, lambda: self._build_program(sub, x, w2, w2, out_x, out_norm, had))
            return out_x, out_norm
        if w1 is None:
            raise ValueError("fused=0 requires w1")
        if out_norm is None:
            out_norm = ttnn.allocate_tensor_on_device(shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device, mc)
        had = self._had_tensor if self._had_tensor is not None else w1
        tensors = [sub, sub, w1, w1, out_norm, out_norm, had]
        self._cache.run(tensors, lambda: self._build_program(sub, sub, w1, w1, out_norm, out_norm, had))
        return out_norm
