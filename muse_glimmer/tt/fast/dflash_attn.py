# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Fused DFlash2 Attention Prep + KV Scatter and Single-Dispatch Non-Causal FlashAttention."""

from __future__ import annotations

import math

import ttnn

from .common import (
    DRAM,
    KERNELS,
    TILE_BYTES,
    CachedProgram,
    build_stream_kernels,
    f32_bits,
)

_PREP_KERNEL = str(KERNELS / "dflash_attn_prep_kv.cpp")
_SDPA_KERNEL = str(KERNELS / "dflash_sdpa.cpp")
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


def _rect_grid(device, total_cores: int):
    grid = device.compute_with_storage_grid_size()
    gx = min(int(grid.x), total_cores)
    gy = (total_cores + gx - 1) // gx
    if gy > int(grid.y):
        raise ValueError(f"Need {total_cores} cores, exceeds grid {gx}x{grid.y}")
    return gx, ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])


class FastDFlashAttnPrepKvOp:
    """Fused DFlash2 QKV/KV split + weighted Q/K RMSNorm + half-split RoPE + fixed KV cache scatter."""

    def __init__(
        self,
        device,
        *,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        capacity: int,
        eps: float,
        block: int = 16,
        kv_only: bool = False,
        has_rope: bool = True,
    ):
        if head_dim % 64 != 0 or capacity % 32 != 0:
            raise ValueError(f"Unsupported head_dim={head_dim} or capacity={capacity}")
        self.device = device
        self.num_q_heads = int(num_q_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.wt = self.head_dim // 32
        self.height_tiles = int(capacity) // 32
        self.eps = float(eps)
        self.block = int(block)
        self.kv_only = bool(kv_only)
        self.has_rope = bool(has_rope)
        total = (2 * self.num_kv_heads) if self.kv_only else (self.num_q_heads + 2 * self.num_kv_heads)
        self.grid_width, self.core_ranges = _rect_grid(device, total)
        self._dummy_q = ttnn.empty(
            [1, 1, 32, 32], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=DRAM
        )
        self._cache = CachedProgram()

    def _build_program(self, qkv, q_norm, k_norm, cos_q, sin_q, q_out, k_cache, v_cache, write_pos):
        named_ct = [
            ("kv_only", int(self.kv_only)),
            ("num_q_heads", self.num_q_heads),
            ("num_kv_heads", self.num_kv_heads),
            ("wt", self.wt),
            ("height_tiles", self.height_tiles),
            ("has_rope", int(self.has_rope)),
            ("block", self.block),
            ("grid_width", self.grid_width),
            ("inv_hd_bits", f32_bits(1.0 / float(self.head_dim))),
            ("eps_bits", f32_bits(self.eps)),
        ]
        ncrisc_ct = (
            ttnn.TensorAccessorArgs(qkv).get_compile_time_args()
            + ttnn.TensorAccessorArgs(q_norm).get_compile_time_args()
            + ttnn.TensorAccessorArgs(k_norm).get_compile_time_args()
            + ttnn.TensorAccessorArgs(cos_q).get_compile_time_args()
            + ttnn.TensorAccessorArgs(sin_q).get_compile_time_args()
        )
        brisc_ct = (
            ttnn.TensorAccessorArgs(q_out).get_compile_time_args()
            + ttnn.TensorAccessorArgs(k_cache).get_compile_time_args()
            + ttnn.TensorAccessorArgs(v_cache).get_compile_time_args()
            + ttnn.TensorAccessorArgs(write_pos).get_compile_time_args()
        )
        common_rt = [
            int(qkv.buffer_address()),
            int(q_norm.buffer_address()),
            int(k_norm.buffer_address()),
            int(cos_q.buffer_address()),
            int(sin_q.buffer_address()),
            int(q_out.buffer_address()),
            int(k_cache.buffer_address()),
            int(v_cache.buffer_address()),
            int(write_pos.buffer_address()),
        ]
        compute_cfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            fp32_dest_acc_en=True,
            dst_full_sync_en=False,
            math_approx_mode=False,
        )
        kernels = build_stream_kernels(
            _PREP_KERNEL,
            self.core_ranges,
            ncrisc_named_ct=named_ct,
            brisc_named_ct=named_ct,
            trisc_named_ct=named_ct,
            ncrisc_ct=ncrisc_ct,
            brisc_ct=brisc_ct,
            ncrisc_common_rt=common_rt,
            brisc_common_rt=common_rt,
            compute_config=compute_cfg,
        )
        wt = self.wt
        cbs = [
            _cb(0, ttnn.bfloat16, wt, self.core_ranges),
            _cb(1, ttnn.bfloat16, wt, self.core_ranges),
            _cb(2, ttnn.bfloat16, wt if self.has_rope else 1, self.core_ranges),
            _cb(3, ttnn.bfloat16, wt if self.has_rope else 1, self.core_ranges),
            _cb(4, ttnn.bfloat16, 1, self.core_ranges),
            _cb(5, ttnn.float32, 1, self.core_ranges),
            _cb(6, ttnn.bfloat16, 1, self.core_ranges),
            _cb(7, ttnn.bfloat16, wt, self.core_ranges),
            _cb(8, ttnn.bfloat16, wt if self.has_rope else 1, self.core_ranges),
            _cb(9, ttnn.bfloat16, 1, self.core_ranges),
            _cb(16, ttnn.bfloat16, wt, self.core_ranges),
        ]
        return ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[])

    def __call__(
        self,
        qkv,
        k_norm,
        k_cache,
        v_cache,
        write_pos,
        *,
        q_norm=None,
        cos_q=None,
        sin_q=None,
        q_out=None,
    ):
        qn = q_norm if q_norm is not None else k_norm
        cq = cos_q if cos_q is not None else k_norm
        sq = sin_q if sin_q is not None else k_norm
        if self.kv_only:
            qo = self._dummy_q
        else:
            if q_out is None:
                q_out = ttnn.allocate_tensor_on_device(
                    (1, self.num_q_heads, 32, self.head_dim), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device, DRAM
                )
            qo = q_out
        tensors = [qkv, qn, k_norm, cq, sq, qo, k_cache, v_cache, write_pos]
        self._cache.run(tensors, lambda: self._build_program(qkv, qn, k_norm, cq, sq, qo, k_cache, v_cache, write_pos))
        return None if self.kv_only else qo


class FastDFlashSdpaOp:
    """Single-dispatch non-causal GQA FlashAttention + Head Concat + 32-row Zero-Pad for DFlash2."""

    def __init__(
        self,
        device,
        *,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        capacity: int,
        block: int = 16,
    ):
        if head_dim % 32 != 0 or capacity % 32 != 0 or num_q_heads % num_kv_heads != 0:
            raise ValueError("Invalid FastDFlashSdpaOp geometry")
        self.device = device
        self.num_q_heads = int(num_q_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.wt = self.head_dim // 32
        self.height_tiles = int(capacity) // 32
        self.block = int(block)
        self.scale = 1.0 / math.sqrt(float(self.head_dim))
        self.grid_width, self.core_ranges = _rect_grid(device, self.num_q_heads)
        self._cache = CachedProgram()

    def _build_program(self, q, k_cache, v_cache, valid_len, out):
        named_ct = [
            ("num_q_heads", self.num_q_heads),
            ("num_kv_heads", self.num_kv_heads),
            ("wt", self.wt),
            ("height_tiles", self.height_tiles),
            ("block", self.block),
            ("grid_width", self.grid_width),
            ("scale_bits", f32_bits(self.scale)),
        ]
        ncrisc_ct = (
            ttnn.TensorAccessorArgs(q).get_compile_time_args()
            + ttnn.TensorAccessorArgs(k_cache).get_compile_time_args()
            + ttnn.TensorAccessorArgs(v_cache).get_compile_time_args()
            + ttnn.TensorAccessorArgs(valid_len).get_compile_time_args()
        )
        brisc_ct = ttnn.TensorAccessorArgs(out).get_compile_time_args()
        common_rt = [
            int(q.buffer_address()),
            int(k_cache.buffer_address()),
            int(v_cache.buffer_address()),
            int(valid_len.buffer_address()),
            int(out.buffer_address()),
        ]
        compute_cfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi2,
            fp32_dest_acc_en=True,
            dst_full_sync_en=False,
            math_approx_mode=False,
        )
        kernels = build_stream_kernels(
            _SDPA_KERNEL,
            self.core_ranges,
            ncrisc_named_ct=named_ct,
            brisc_named_ct=named_ct,
            trisc_named_ct=named_ct,
            ncrisc_ct=ncrisc_ct,
            brisc_ct=brisc_ct,
            ncrisc_common_rt=common_rt,
            brisc_common_rt=common_rt,
            compute_config=compute_cfg,
        )
        wt = self.wt
        kc = 4
        cbs = [
            _cb(0, ttnn.bfloat16, wt, self.core_ranges),              # cb_q
            _cb(1, ttnn.bfloat16, 2 * kc * wt, self.core_ranges),     # cb_k (double-buffered KC=4)
            _cb(2, ttnn.bfloat16, 2 * kc * wt, self.core_ranges),     # cb_v (double-buffered KC=4)
            _cb(3, ttnn.uint32, 1, self.core_ranges, page_bytes=64),  # cb_meta
            _cb(4, ttnn.bfloat16, 1, self.core_ranges),               # cb_scaler
            _cb(5, ttnn.float32, 1, self.core_ranges),                # cb_mask
            _cb(6, ttnn.float32, kc, self.core_ranges),               # cb_s
            _cb(7, ttnn.float32, 1, self.core_ranges),                # cb_m0
            _cb(8, ttnn.float32, 1, self.core_ranges),                # cb_m1
            _cb(9, ttnn.float32, 1, self.core_ranges),                # cb_alpha
            _cb(10, ttnn.bfloat16, kc, self.core_ranges),             # cb_p
            _cb(11, ttnn.float32, 1, self.core_ranges),               # cb_l0
            _cb(12, ttnn.float32, 1, self.core_ranges),               # cb_l1
            _cb(13, ttnn.float32, 1, self.core_ranges),               # cb_l_cur
            _cb(14, ttnn.float32, wt, self.core_ranges),              # cb_o0
            _cb(15, ttnn.float32, wt, self.core_ranges),              # cb_pv
            _cb(16, ttnn.bfloat16, wt, self.core_ranges),             # cb_out
            _cb(17, ttnn.float32, wt, self.core_ranges),              # cb_o1
            _cb(18, ttnn.float32, 1, self.core_ranges),               # cb_inv_l
        ]
        return ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[])

    def __call__(self, q, k_cache, v_cache, valid_len, *, out=None):
        if out is None:
            out = ttnn.allocate_tensor_on_device(
                (1, 1, 32, self.num_q_heads * self.head_dim), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device, DRAM
            )
        tensors = [q, k_cache, v_cache, valid_len, out]
        self._cache.run(tensors, lambda: self._build_program(q, k_cache, v_cache, valid_len, out))
        return out
