# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Single-dispatch 3-Way Split-KV Shared-KV FlashGQA + Sigmoid Gate + Head Concat for target verification."""

from __future__ import annotations

import torch
import ttnn

from .common import (
    DRAM,
    KERNELS,
    TILE_BYTES,
    CachedProgram,
    build_stream_kernels,
    f32_bits,
)

_KERNEL = str(KERNELS / "verify_sdpa_gate.cpp")
_TILE = ttnn.Tile((32, 32))


def _cb(buf_idx: int, dtype, ntiles: int, core_ranges: ttnn.CoreRangeSet, *, page_bytes: int | None = None):
    tb = page_bytes if page_bytes is not None else TILE_BYTES[dtype]
    fmt = (
        ttnn.CBFormatDescriptor(buffer_index=buf_idx, data_format=dtype, page_size=tb)
        if page_bytes is not None
        else ttnn.CBFormatDescriptor(
            buffer_index=buf_idx, data_format=dtype, page_size=tb, tile=ttnn.TileDescriptor(_TILE)
        )
    )
    return ttnn.CBDescriptor(
        total_size=max(1, int(ntiles)) * tb,
        core_ranges=core_ranges,
        format_descriptors=[fmt],
    )


def build_linear_cand_mask(real_p: int) -> torch.Tensor:
    """Build [1, 1, 32, 32] FP32 lower-triangular causal mask for linear verification."""
    mask = torch.full((32, 32), -10000.0, dtype=torch.float32)
    for r in range(min(32, int(real_p))):
        mask[r, : r + 1] = 0.0
    for r in range(min(32, int(real_p)), 32):
        mask[r, 0] = 0.0
    return mask.reshape(1, 1, 32, 32)


def build_tree_cand_mask(parent: list[int], real_p: int = 32) -> torch.Tensor:
    """Build [1, 1, 32, 32] FP32 ancestor mask for tree verification (node attends to self + ancestors)."""
    mask = torch.full((32, 32), -10000.0, dtype=torch.float32)
    n = min(32, int(real_p), len(parent))
    for r in range(n):
        cur = r
        while cur >= 0:
            mask[r, cur] = 0.0
            if cur == 0:
                break
            cur = int(parent[cur])
    for r in range(n, 32):
        mask[r, 0] = 0.0
    return mask.reshape(1, 1, 32, 32)


class FastVerifySdpaGateOp:
    """Single-dispatch 3-Way Split-KV Shared-KV FlashGQA + Sigmoid Gate + Head Concat."""

    def __init__(
        self,
        device,
        *,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        scale: float,
        ring_pages: int = 0,
        sliding_window: int = 0,
        num_splits: int = 3,
    ):
        if head_dim % 32 != 0 or num_q_heads % num_kv_heads != 0:
            raise ValueError("Invalid FastVerifySdpaGateOp geometry")
        self.device = device
        self.num_q_heads = int(num_q_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.wt = self.head_dim // 32
        self.scale = float(scale)
        self.ring_pages = int(ring_pages)
        self.sliding_window = int(sliding_window)
        self.gate_tile_offset = (self.num_q_heads + 2 * self.num_kv_heads) * self.wt

        grid = device.compute_with_storage_grid_size()
        max_cores = int(grid.x) * int(grid.y)
        self.num_splits = int(num_splits) if (int(num_splits) > 1 and self.num_q_heads * int(num_splits) <= max_cores) else 1
        total_cores = self.num_q_heads * self.num_splits
        self.gx = min(int(grid.x), total_cores)
        self.gy = (total_cores + self.gx - 1) // self.gx
        if self.gy > int(grid.y):
            raise ValueError(f"FastVerifySdpaGateOp needs {total_cores} cores, exceeds {self.gx}x{self.gy}")
        self.core_ranges = ttnn.CoreRangeSet(
            [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.gx - 1, self.gy - 1))]
        )
        self._caches: dict[tuple, CachedProgram] = {}

    def _build_program(
        self,
        q,
        k_cache,
        v_cache,
        k_cand,
        v_cand,
        qg,
        kv_meta,
        cand_mask,
        out,
        *,
        real_p: int,
        tree_mode: int,
    ):
        named_ct = [
            ("num_q_heads", self.num_q_heads),
            ("num_kv_heads", self.num_kv_heads),
            ("wt", self.wt),
            ("real_p", int(real_p)),
            ("ring_pages", self.ring_pages),
            ("sliding_window", self.sliding_window),
            ("tree_mode", int(tree_mode)),
            ("gate_tile_offset", self.gate_tile_offset),
            ("grid_width", self.gx),
            ("scale_bits", f32_bits(self.scale)),
            ("k_tile_bytes", TILE_BYTES[k_cache.dtype]),
            ("v_tile_bytes", TILE_BYTES[v_cache.dtype]),
            ("num_splits", self.num_splits),
        ]
        ncrisc_ct = (
            ttnn.TensorAccessorArgs(q).get_compile_time_args()
            + ttnn.TensorAccessorArgs(k_cache).get_compile_time_args()
            + ttnn.TensorAccessorArgs(v_cache).get_compile_time_args()
            + ttnn.TensorAccessorArgs(k_cand).get_compile_time_args()
            + ttnn.TensorAccessorArgs(v_cand).get_compile_time_args()
            + ttnn.TensorAccessorArgs(qg).get_compile_time_args()
            + ttnn.TensorAccessorArgs(kv_meta).get_compile_time_args()
            + ttnn.TensorAccessorArgs(cand_mask).get_compile_time_args()
        )
        brisc_ct = (
            ttnn.TensorAccessorArgs(out).get_compile_time_args()
            + ttnn.TensorAccessorArgs(kv_meta).get_compile_time_args()
        )
        common_rt = [
            int(q.buffer_address()),
            int(k_cache.buffer_address()),
            int(v_cache.buffer_address()),
            int(k_cand.buffer_address()),
            int(v_cand.buffer_address()),
            int(qg.buffer_address()),
            int(kv_meta.buffer_address()),
            int(cand_mask.buffer_address()),
            int(out.buffer_address()),
        ]

        ncrisc_per_core = None
        brisc_per_core = None
        sems = []
        if self.num_splits > 1:
            sems = [
                ttnn.SemaphoreDescriptor(
                    id=i, core_type=ttnn.CoreType.WORKER, core_ranges=self.core_ranges, initial_value=0
                )
                for i in range(2)
            ]

            def _coord(cid: int):
                return ttnn.CoreCoord(cid % self.gx, cid // self.gx)

            def _phys(cid: int):
                p = self.device.worker_core_from_logical_core(_coord(cid))
                return int(p.x), int(p.y)

            ncrisc_per_core = []
            brisc_per_core = []
            for qh in range(self.num_q_heads):
                lx, ly = _phys(qh)
                child_coords: list[int] = []
                for sp in range(1, self.num_splits):
                    child_cid = sp * self.num_q_heads + qh
                    cx, cy = _phys(child_cid)
                    child_coords.extend((cx, cy))
                    brisc_per_core.append((_coord(child_cid), [lx, ly]))
                ncrisc_per_core.append((_coord(qh), child_coords))

        compute_cfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi2,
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
            ncrisc_per_core=ncrisc_per_core,
            brisc_per_core=brisc_per_core,
            compute_config=compute_cfg,
        )
        wt = self.wt
        kc = 4
        split_slots = max(1, self.num_splits - 1)
        cbs = [
            _cb(0, ttnn.bfloat16, wt, self.core_ranges),
            _cb(1, k_cache.dtype, 2 * kc * wt, self.core_ranges),
            _cb(2, v_cache.dtype, 2 * kc * wt, self.core_ranges),
            _cb(3, ttnn.uint32, 1, self.core_ranges, page_bytes=512),
            _cb(4, ttnn.bfloat16, 1, self.core_ranges),
            _cb(5, ttnn.float32, 1, self.core_ranges),
            _cb(6, ttnn.float32, 2 * kc, self.core_ranges),
            _cb(7, ttnn.float32, 1, self.core_ranges),
            _cb(8, ttnn.float32, 1, self.core_ranges),
            _cb(9, ttnn.float32, 1, self.core_ranges),
            _cb(10, ttnn.bfloat16, kc, self.core_ranges),
            _cb(11, ttnn.float32, 1, self.core_ranges),
            _cb(12, ttnn.float32, 1, self.core_ranges),
            _cb(13, ttnn.float32, 1, self.core_ranges),
            _cb(14, ttnn.float32, wt, self.core_ranges),
            _cb(15, ttnn.float32, wt, self.core_ranges),
            _cb(16, ttnn.bfloat16, wt, self.core_ranges),
            _cb(17, ttnn.float32, wt, self.core_ranges),
            _cb(18, ttnn.float32, 1, self.core_ranges),
            _cb(19, ttnn.float32, 1, self.core_ranges),
            _cb(20, ttnn.float32, 2, self.core_ranges),
            _cb(21, ttnn.bfloat16, wt, self.core_ranges),
            _cb(22, ttnn.float32, split_slots * wt, self.core_ranges),
            _cb(23, ttnn.float32, split_slots, self.core_ranges),
            _cb(24, ttnn.float32, split_slots, self.core_ranges),
            _cb(25, ttnn.float32, 1, self.core_ranges),
        ]
        return ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems)

    def __call__(
        self,
        q,
        k_cache,
        v_cache,
        k_cand,
        v_cand,
        qg,
        kv_meta,
        cand_mask,
        *,
        real_p: int = 16,
        tree_mode: int = 0,
        out=None,
    ):
        if out is None:
            out = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, 32, self.num_q_heads * self.head_dim]),
                ttnn.bfloat16,
                ttnn.TILE_LAYOUT,
                self.device,
                DRAM,
            )
        key = (int(real_p), int(tree_mode), k_cache.dtype, v_cache.dtype)
        cache = self._caches.setdefault(key, CachedProgram())
        tensors = [q, k_cache, v_cache, k_cand, v_cand, qg, kv_meta, cand_mask, out]
        cache.run(
            tensors,
            lambda: self._build_program(
                q,
                k_cache,
                v_cache,
                k_cand,
                v_cand,
                qg,
                kv_meta,
                cand_mask,
                out,
                real_p=int(real_p),
                tree_mode=int(tree_mode),
            ),
        )
        return out
