# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Single-dispatch fused target decode Attention Prep + Paged/Ring/Tree KV Cache Update."""

from __future__ import annotations

import ttnn

from .common import (
    DRAM,
    KERNELS,
    TILE_BYTES,
    CachedProgram,
    build_stream_kernels,
    f32_bits,
)

_KERNEL = str(KERNELS / "attn_prep_kv.cpp")
_TILE = ttnn.Tile((32, 32))
_FMT_CODE = {
    ttnn.bfloat16: 0,
    ttnn.bfloat8_b: 1,
    ttnn.bfloat4_b: 2,
}


def _cb(buf_idx: int, dtype, ntiles: int, core_ranges: ttnn.CoreRangeSet, *, page_size: int | None = None):
    tb = int(page_size) if page_size is not None else TILE_BYTES[dtype]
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


class FastAttnPrepKvOp:
    """Single-dispatch QKV split + QK RMSNorm + RoPE + Q permute + direct paged/ring/tree KV update."""

    def __init__(
        self,
        device,
        *,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        eps: float,
        has_rope: bool,
        ring_pages: int = 0,
        scratch_base: int = 0,
    ):
        if head_dim % 64 != 0 or num_q_heads > 32:
            raise ValueError(
                f"FastAttnPrepKvOp requires head_dim % 64 == 0 and num_q_heads <= 32, got {num_q_heads}x{head_dim}"
            )
        if ring_pages != 0 and (ring_pages & (ring_pages - 1)) != 0:
            raise ValueError(f"FastAttnPrepKvOp requires power-of-2 ring_pages, got {ring_pages}")
        self.device = device
        self.num_q_heads = int(num_q_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.wt = self.head_dim // 32
        self.eps = float(eps)
        self.has_rope = bool(has_rope)
        self.ring_pages = int(ring_pages)
        self.scratch_base = int(scratch_base)

        grid = device.compute_with_storage_grid_size()
        self.grid_x = int(grid.x)
        self.grid_y = int(grid.y)
        total_heads = self.num_q_heads + 2 * self.num_kv_heads
        if total_heads > self.grid_x * self.grid_y:
            raise ValueError(f"FastAttnPrepKvOp needs {total_heads} cores, exceeds {self.grid_x}x{self.grid_y}")
        self._caches: dict[tuple, CachedProgram] = {}

    def _build_program(
        self,
        qg,
        cos,
        sin,
        q_out,
        k_cache,
        v_cache,
        kv_meta,
        k_cand,
        v_cand,
        *,
        real_p: int,
        tree_mode: int,
        scratch_base: int,
        q_head_major: bool = False,
        emit_cand_kv: bool = False,
    ):
        k_fmt = _FMT_CODE[k_cache.dtype]
        v_fmt = _FMT_CODE[v_cache.dtype]
        scratch_slot_stride = max(TILE_BYTES[k_cache.dtype], TILE_BYTES[v_cache.dtype])
        total_heads = self.num_q_heads + 2 * self.num_kv_heads
        tree_workers = 16 * 2 * self.num_kv_heads
        tree_parallel = int(tree_mode == 1 and (total_heads + tree_workers) <= self.grid_x * self.grid_y)
        n_cores = (total_heads + tree_workers) if tree_parallel else total_heads
        gx = min(self.grid_x, n_cores)
        gy = (n_cores + gx - 1) // gx
        core_ranges = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])

        named_ct = [
            ("num_q_heads", self.num_q_heads),
            ("num_kv_heads", self.num_kv_heads),
            ("wt", self.wt),
            ("has_rope", int(self.has_rope)),
            ("grid_width", gx),
            ("inv_hd_bits", f32_bits(1.0 / float(self.head_dim))),
            ("eps_bits", f32_bits(self.eps)),
            ("real_p", int(real_p)),
            ("k_fmt", k_fmt),
            ("v_fmt", v_fmt),
            ("ring_pages", self.ring_pages),
            ("scratch_base", int(scratch_base)),
            ("tree_mode", int(tree_mode)),
            ("tree_parallel", tree_parallel),
            ("q_head_major", int(q_head_major)),
            ("emit_cand_kv", int(emit_cand_kv)),
        ]
        ncrisc_ct = (
            ttnn.TensorAccessorArgs(qg).get_compile_time_args()
            + ttnn.TensorAccessorArgs(cos).get_compile_time_args()
            + ttnn.TensorAccessorArgs(sin).get_compile_time_args()
        )
        brisc_ct = (
            ttnn.TensorAccessorArgs(q_out).get_compile_time_args()
            + ttnn.TensorAccessorArgs(k_cache).get_compile_time_args()
            + ttnn.TensorAccessorArgs(v_cache).get_compile_time_args()
            + ttnn.TensorAccessorArgs(kv_meta).get_compile_time_args()
            + ttnn.TensorAccessorArgs(k_cand).get_compile_time_args()
            + ttnn.TensorAccessorArgs(v_cand).get_compile_time_args()
        )
        common_rt = [
            int(qg.buffer_address()),
            int(cos.buffer_address()),
            int(sin.buffer_address()),
            int(q_out.buffer_address()),
            int(k_cache.buffer_address()),
            int(v_cache.buffer_address()),
            int(kv_meta.buffer_address()),
            int(k_cand.buffer_address()),
            int(v_cand.buffer_address()),
        ]

        brisc_per_core = None
        sems = []
        if tree_parallel:
            sems = [
                ttnn.SemaphoreDescriptor(
                    id=i, core_type=ttnn.CoreType.WORKER, core_ranges=core_ranges, initial_value=0
                )
                for i in range(2)
            ]

            def _coord(cid: int):
                return ttnn.CoreCoord(cid % gx, cid // gx)

            def _phys(cid: int):
                p = self.device.worker_core_from_logical_core(_coord(cid))
                return int(p.x), int(p.y)

            brisc_per_core = []
            for kv_slot in range(2 * self.num_kv_heads):
                parent_cid = self.num_q_heads + kv_slot
                px, py = _phys(parent_cid)
                is_k = 1 if kv_slot < self.num_kv_heads else 0
                local_h = kv_slot if is_k else (kv_slot - self.num_kv_heads)
                parent_args: list[int] = []
                for b_idx in range(16):
                    child_cid = total_heads + kv_slot * 16 + b_idx
                    cx, cy = _phys(child_cid)
                    parent_args.extend((cx, cy))
                    brisc_per_core.append((_coord(child_cid), [px, py, is_k, local_h, 16 + b_idx]))
                brisc_per_core.append((_coord(parent_cid), parent_args))

        compute_cfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            fp32_dest_acc_en=True,
            dst_full_sync_en=False,
            math_approx_mode=False,
        )
        kernels = build_stream_kernels(
            _KERNEL,
            core_ranges,
            ncrisc_named_ct=named_ct,
            brisc_named_ct=named_ct + [("scratch_slot_stride", scratch_slot_stride)],
            trisc_named_ct=named_ct,
            ncrisc_ct=ncrisc_ct,
            brisc_ct=brisc_ct,
            ncrisc_common_rt=common_rt,
            brisc_common_rt=common_rt,
            brisc_per_core=brisc_per_core,
            compute_config=compute_cfg,
        )
        wt = self.wt
        scratch_dtype = k_cache.dtype if TILE_BYTES[k_cache.dtype] >= TILE_BYTES[v_cache.dtype] else v_cache.dtype
        cbs = [
            _cb(0, ttnn.bfloat16, wt, core_ranges),
            _cb(1, ttnn.bfloat16, wt if self.has_rope else 1, core_ranges),
            _cb(2, ttnn.bfloat16, wt if self.has_rope else 1, core_ranges),
            _cb(3, ttnn.bfloat16, 1, core_ranges),
            _cb(4, ttnn.float32, 1, core_ranges),
            _cb(5, ttnn.bfloat16, 1, core_ranges),
            _cb(6, ttnn.bfloat16, wt if self.has_rope else 1, core_ranges),
            _cb(7, scratch_dtype, 9, core_ranges, page_size=scratch_slot_stride),
            _cb(8, scratch_dtype, 2 * wt if tree_mode == 1 else 1, core_ranges, page_size=scratch_slot_stride),
            _cb(16, ttnn.bfloat16, wt, core_ranges),
            _cb(17, k_cache.dtype, wt, core_ranges),
            _cb(18, v_cache.dtype, wt, core_ranges),
        ]
        return ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems)

    def __call__(
        self,
        qg,
        k_cache,
        v_cache,
        kv_meta,
        cos=None,
        sin=None,
        *,
        real_p: int = 16,
        tree_mode: int = 0,
        scratch_base: int | None = None,
        q_head_major: bool = False,
        emit_cand_kv: bool = False,
    ):
        if int(qg.shape[2]) != 32:
            raise ValueError(f"FastAttnPrepKvOp expects 32-row qg tile, got {tuple(qg.shape)}")
        if self.has_rope and (cos is None or sin is None):
            raise ValueError("FastAttnPrepKvOp(has_rope=True) requires cos and sin")
        if kv_meta.dtype != ttnn.uint32 or kv_meta.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise ValueError("FastAttnPrepKvOp requires ROW_MAJOR uint32 kv_meta / position_idx tensor")
        if tree_mode == 1 and int(real_p) != 32:
            raise ValueError(f"FastAttnPrepKvOp tree_mode=1 requires real_p=32, got {real_p}")
        sb = self.scratch_base if scratch_base is None else int(scratch_base)
        if tree_mode == 1 and sb + 32 > int(k_cache.shape[0]):
            raise ValueError(
                f"FastAttnPrepKvOp tree scratch pages [{sb}, {sb + 32}) exceed cache pages {int(k_cache.shape[0])}"
            )
        cos_t = cos if self.has_rope else qg
        sin_t = sin if self.has_rope else qg
        q_shape = [1, self.num_q_heads, 32, self.head_dim] if q_head_major else [1, 32, self.num_q_heads, self.head_dim]
        q_out = ttnn.allocate_tensor_on_device(
            ttnn.Shape(q_shape),
            ttnn.bfloat16,
            ttnn.TILE_LAYOUT,
            self.device,
            DRAM,
        )
        if emit_cand_kv:
            k_cand = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, self.num_kv_heads, 32, self.head_dim]),
                k_cache.dtype,
                ttnn.TILE_LAYOUT,
                self.device,
                DRAM,
            )
            v_cand = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, self.num_kv_heads, 32, self.head_dim]),
                v_cache.dtype,
                ttnn.TILE_LAYOUT,
                self.device,
                DRAM,
            )
        else:
            k_cand = k_cache
            v_cand = v_cache
        key = (int(real_p), int(tree_mode), k_cache.dtype, v_cache.dtype, sb, bool(q_head_major), bool(emit_cand_kv))
        cache = self._caches.setdefault(key, CachedProgram())
        tensors = [qg, cos_t, sin_t, q_out, k_cache, v_cache, kv_meta, k_cand, v_cand]
        cache.run(
            tensors,
            lambda: self._build_program(
                qg,
                cos_t,
                sin_t,
                q_out,
                k_cache,
                v_cache,
                kv_meta,
                k_cand,
                v_cand,
                real_p=int(real_p),
                tree_mode=int(tree_mode),
                scratch_base=sb,
                q_head_major=bool(q_head_major),
                emit_cand_kv=bool(emit_cand_kv),
            ),
        )
        if emit_cand_kv:
            return q_out, k_cand, v_cand
        return q_out

    def promote_winner(self, k_cache, v_cache, kv_meta, *, scratch_base: int | None = None) -> None:
        """Promote a winning alternate tree branch into canonical KV pages without running Q/qg compute."""
        sb = self.scratch_base if scratch_base is None else int(scratch_base)
        if sb + 32 > int(k_cache.shape[0]):
            raise ValueError(f"promote_winner scratch [{sb}, {sb + 32}) exceeds cache pages {int(k_cache.shape[0])}")
        key = (0, 2, k_cache.dtype, v_cache.dtype, sb, False, False)
        cache = self._caches.setdefault(key, CachedProgram())
        # Pass k_cache as dummy for unused qg/cos/sin/q_out/cand slots so zero extra buffers are allocated.
        tensors = [k_cache, k_cache, k_cache, k_cache, k_cache, v_cache, kv_meta, k_cache, v_cache]
        cache.run(
            tensors,
            lambda: self._build_program(
                k_cache,
                k_cache,
                k_cache,
                k_cache,
                k_cache,
                v_cache,
                kv_meta,
                k_cache,
                v_cache,
                real_p=1,
                tree_mode=2,
                scratch_base=sb,
            ),
        )
