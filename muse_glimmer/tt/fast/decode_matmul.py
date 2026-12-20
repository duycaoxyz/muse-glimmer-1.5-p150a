# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""DRAM-streaming decode matmuls with bank-contiguous weights and link-disjoint worker placement.

Adapted from Lottolabs/Inkling-2-Mini-TT-Mixed-BFP4-BFP8-P150-tt-model (Apache-2.0)
for Muse-Glimmer-1.5-30B on single-device Blackhole p150a (PyPI ttnn 0.84.0).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import ttnn

from .common import (
    DRAM,
    KERNELS,
    TILE_BYTES,
    CachedProgram,
    build_stream_kernels,
    row_ranges,
    stream_workers,
)

_KERNEL = str(KERNELS / "decode_matmul_stream.cpp")
_BANKS = 8  # Blackhole p150a DRAM banks


@dataclass(frozen=True)
class Preset:
    """Streaming geometry: banks * cores_per_bank workers, subblocks of w weight columns,
    kb-row K blocks streamed through a `slots`-entry ring with `outstanding` reads in flight."""

    cores_per_bank: int
    w: int
    kb: int
    slots: int = 3
    outstanding: int = 2
    glu: bool = False
    split_noc: bool = False
    fp32_acc: bool = True
    east_of_dram: bool = False
    x_coop: bool = False

    @property
    def tag(self) -> str:
        return f"stream-c{self.cores_per_bank}w{self.w}" + ("-glu" if self.glu else "")


# Microbenchmarked Blackhole p150a v9 presets for Muse-Glimmer-1.5-30B
# (H=6656 kt=208, I=19968 kt=624, QKV+Gate=8704, AttnOut=6656, DFlash FC=33280->6656).
# Uses east_of_dram=True (eliminating Bank 4..7 NOC0 wrap collision) and x_coop=True
# (1.0x cooperative DRAM x read + dual-NoC ring L1 gather, saving 2.39 ms/verify).
PRESETS = {
    "mlp_gate_up": Preset(cores_per_bank=2, w=4, kb=16, slots=4, outstanding=3, glu=True, east_of_dram=True, x_coop=True),
    "mlp_down": Preset(cores_per_bank=2, w=4, kb=16, slots=4, outstanding=3, glu=False, east_of_dram=True, x_coop=True),
    "dflash_mlp_gate_up": Preset(cores_per_bank=2, w=4, kb=16, slots=4, outstanding=3, glu=True, east_of_dram=True, x_coop=True),
    "dflash_mlp_down": Preset(cores_per_bank=2, w=4, kb=16, slots=4, outstanding=3, glu=False, east_of_dram=True, x_coop=True),
    "attn_qkv_gate": Preset(cores_per_bank=2, w=4, kb=8, slots=3, outstanding=2, glu=False, east_of_dram=True, x_coop=True),
    "attn_qkv": Preset(cores_per_bank=2, w=4, kb=8, slots=3, outstanding=2, glu=False, east_of_dram=True, x_coop=True),
    "attn_gate": Preset(cores_per_bank=2, w=4, kb=8, slots=3, outstanding=2, glu=False, east_of_dram=True, x_coop=True),
    "attn_out": Preset(cores_per_bank=2, w=4, kb=8, slots=3, outstanding=2, glu=False, east_of_dram=True, x_coop=True),
    "dflash_fc": Preset(cores_per_bank=2, w=4, kb=16, slots=4, outstanding=3, glu=False, east_of_dram=True, x_coop=True),
    "dflash_qkv": Preset(cores_per_bank=2, w=4, kb=8, slots=3, outstanding=2, glu=False, east_of_dram=True, x_coop=True),
    "dflash_kv": Preset(cores_per_bank=1, w=4, kb=8, slots=3, outstanding=2, glu=False, east_of_dram=True, x_coop=False),
    "dflash_out": Preset(cores_per_bank=2, w=4, kb=8, slots=3, outstanding=2, glu=False, east_of_dram=True, x_coop=True),
}


def stream_columns(n_tiles: int, cores_per_bank: int, banks: int = _BANKS, unit: int = 1):
    """Per bank, list of (first_col, ncols) assigned to each worker core."""
    if n_tiles % (banks * unit):
        raise ValueError(f"stream layout needs N tiles divisible by {banks * unit}, got {n_tiles}")
    per_bank = n_tiles // banks // unit
    if not 1 <= cores_per_bank <= per_bank:
        raise ValueError(f"cores_per_bank must be in [1, {per_bank}], got {cores_per_bank}")
    q, r = divmod(per_bank, cores_per_bank)
    out = []
    for b in range(banks):
        first = b * per_bank * unit
        cols = []
        for c in range(cores_per_bank):
            n = (q + (c < r)) * unit
            cols.append((first, n))
            first += n
        out.append(cols)
    return out


def stream_layout(
    weight: torch.Tensor,
    cores_per_bank: int,
    w: int,
    unit: int = 1,
    banks: int = _BANKS,
    n_valid: int | None = None,
) -> torch.Tensor:
    """Permute [K, N] W^T tiles into bank-contiguous worker runs (exact tile permutation)."""
    k_tiles, n_tiles = weight.shape[-2] // 32, weight.shape[-1] // 32
    n_valid = n_tiles if n_valid is None else n_valid
    src = []
    for cols in stream_columns(n_tiles, cores_per_bank, banks, unit):
        seq = []
        for first, n in cols:
            nv = max(0, min(n, n_valid - first))
            for a, b in ((0, nv), (nv, n)):
                for s0 in range(a, b, w):
                    j = torch.arange(first + s0, first + min(b, s0 + w)).reshape(1, -1)
                    k = torch.arange(k_tiles).reshape(-1, 1)
                    seq.append((k * n_tiles + j).reshape(-1))
        src.append(torch.cat(seq))
    target_to_source = torch.stack(src, dim=1).reshape(-1)
    tiles = weight.reshape(k_tiles, 32, n_tiles, 32).permute(0, 2, 1, 3).reshape(k_tiles * n_tiles, 32, 32)
    return tiles[target_to_source].reshape(k_tiles, n_tiles, 32, 32).permute(0, 2, 1, 3).reshape(weight.shape)


def glu_weight(w1: torch.Tensor, w3: torch.Tensor, w: int) -> torch.Tensor:
    """Interleave [K, I] W_gate^T and W_up^T into [K, 2I] in groups of w tiles (w/2 gate, w/2 up)."""
    k, i = w1.shape
    h = w // 2
    if i % (32 * h):
        raise ValueError(f"intermediate {i} must split into groups of {h} tiles")
    g = w1.reshape(k, i // (32 * h), 1, h * 32)
    u = w3.reshape(k, i // (32 * h), 1, h * 32)
    return torch.cat([g, u], dim=2).reshape(k, 2 * i)


def _as_torch_2d(t) -> torch.Tensor:
    t = t if isinstance(t, torch.Tensor) else ttnn.to_torch(t)
    return t.reshape(t.shape[-2], t.shape[-1]).to(torch.bfloat16)


def stream_weight_torch(weight, preset: Preset, w3=None) -> torch.Tensor:
    """Convert [K, N] W^T (or pair for glu=True) to [1, 1, K, N_pad] BF16 in stream layout."""
    w = _as_torch_2d(weight)
    if preset.glu:
        if w3 is None:
            raise ValueError("glu=True requires both gate (weight) and up (w3)")
        w = glu_weight(w, _as_torch_2d(w3), preset.w)
    unit = preset.w if preset.glu else 1
    n_valid = -(-w.shape[1] // 32)
    pad = -w.shape[1] % (32 * _BANKS * unit)
    if pad:
        w = torch.nn.functional.pad(w, (0, pad))
    return stream_layout(w, preset.cores_per_bank, preset.w, unit, n_valid=n_valid).unsqueeze(0).unsqueeze(0).contiguous()


def choose_preset_for_shape(k_dim: int, n_dim: int, *, glu: bool = False, base: Preset | None = None) -> Preset:
    """Return a valid Preset for arbitrary [K, N] shapes (handles small synthetic test models cleanly)."""
    kt = k_dim // 32
    nt = (2 * n_dim if glu else n_dim) // 32
    w = base.w if base is not None else (4 if glu else 2)
    if glu:
        while w > 2 and (nt % (_BANKS * w) != 0):
            w -= 2
        unit = w
    else:
        unit = 1
    if nt % (_BANKS * unit) != 0:
        raise ValueError(f"StreamDecodeMatmul needs N tiles ({nt}) divisible by {_BANKS * unit}")
    per_bank = nt // _BANKS // unit
    cpb = min(base.cores_per_bank if base is not None else 4, per_bank)
    if not glu:
        w = min(w, max(1, per_bank // cpb))
    kb = base.kb if base is not None else 8
    while kb > 1 and kt % kb != 0:
        kb -= 1
    slots = base.slots if base is not None else 3
    outstanding = base.outstanding if base is not None else 2
    return Preset(
        cores_per_bank=cpb,
        w=w,
        kb=kb,
        slots=slots,
        outstanding=outstanding,
        glu=glu,
        split_noc=base.split_noc if base is not None else False,
        fp32_acc=base.fp32_acc if base is not None else True,
        east_of_dram=base.east_of_dram if base is not None else True,
        x_coop=base.x_coop if base is not None else True,
    )


class StreamDecodeMatmul:
    """Trace-safe single-launch DRAM-streaming decode matmul for rows <= 32."""

    def __init__(
        self,
        device,
        weight: ttnn.Tensor,
        preset: Preset,
        *,
        math_fidelity=None,
        out_dtype=ttnn.bfloat16,
        output_memory_config=DRAM,
        n_out: int | None = None,
        pad_zero: bool = True,
        use_half_tile: bool = True,
        col_scale: ttnn.Tensor | None = None,
    ):
        p = preset
        self.device = device
        self.preset = p
        self.weight = weight
        self.col_scale = col_scale
        self.k_tiles = int(weight.padded_shape[-2]) // 32
        self.n_tiles = int(weight.padded_shape[-1]) // 32
        max_w = 4 if p.fp32_acc else 8
        if (
            weight.dtype not in TILE_BYTES
            or weight.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
            or weight.memory_config().buffer_type != ttnn.BufferType.DRAM
        ):
            raise ValueError("StreamDecodeMatmul: weight must be DRAM-interleaved BFP8/BFP4/BF16")
        if (
            self.k_tiles % p.kb
            or not 1 <= p.w <= max_w
            or not 1 <= p.outstanding < p.slots
            or (p.glu and p.w % 2)
        ):
            raise ValueError(f"StreamDecodeMatmul: bad preset {p} for K tiles {self.k_tiles}")

        self.out_dtype = out_dtype
        self.output_memory_config = output_memory_config
        self.fidelity = math_fidelity or (
            ttnn.MathFidelity.LoFi if weight.dtype == ttnn.bfloat4_b else ttnn.MathFidelity.HiFi2
        )
        n_valid = self.n_tiles if p.glu else (n_out or self.n_tiles * 32) // 32
        self.n_out_tiles = self.n_tiles // 2 if p.glu else n_valid
        self.tile_bytes = TILE_BYTES[weight.dtype]
        self.pad_zero = bool(pad_zero)
        self.use_half_tile = bool(use_half_tile)

        columns = stream_columns(self.n_tiles, p.cores_per_bank, unit=p.w if p.glu else 1)
        cores = stream_workers(device, p.cores_per_bank, east_of_dram=p.east_of_dram)
        self.core_args = []
        self.max_ncols_out = 1
        core_idx = 0
        for b, (cols, bank_cores) in enumerate(zip(columns, cores)):
            run = 0
            for (first, n), core in zip(cols, bank_cores):
                nv = min(n, n_valid - first)
                if nv > 0:
                    ncols_out = nv // 2 if p.glu else nv
                    self.max_ncols_out = max(self.max_ncols_out, ncols_out)
                    self.core_args.append(
                        (core, [b, run * self.tile_bytes, nv, first // 2 if p.glu else first, core_idx])
                    )
                    core_idx += 1
                run += n * self.k_tiles
        self.core_set = row_ranges([c for c, _ in self.core_args])
        self.peer_coords: list[int] = []
        for core, _ in self.core_args:
            p_coord = device.worker_core_from_logical_core(core)
            self.peer_coords.extend([int(p_coord.x), int(p_coord.y)])
        self._progs: dict[tuple, CachedProgram] = {}

    def _build_program(self, x: ttnn.Tensor, out: ttnn.Tensor, rows: int, x_first: bool) -> ttnn.ProgramDescriptor:
        p = self.preset
        th = 16 if (self.use_half_tile and rows <= 16) else 32
        pad_zero = self.pad_zero and rows <= 16 and self.out_dtype == ttnn.bfloat16
        out_tile_bytes = TILE_BYTES[self.out_dtype]
        out_elem_bytes = out_tile_bytes // 1024
        x_is_dram = x.memory_config().buffer_type == ttnn.BufferType.DRAM
        has_scale = self.col_scale is not None
        scale_t = self.col_scale if has_scale else x
        use_split = bool(p.split_noc and (self.k_tiles // p.kb) >= 2)
        num_cores = len(self.core_args)
        use_x_coop = bool(p.x_coop and x_is_dram and num_cores > 1 and self.k_tiles >= num_cores)

        common = [
            ("kt", self.k_tiles),
            ("w", p.w),
            ("kb", p.kb),
            ("rows", rows),
            ("th", th),
            ("glu", int(p.glu)),
            ("x_first", int(x_first)),
            ("x_is_dram", int(x_is_dram)),
            ("x_coop", int(use_x_coop)),
            ("num_cores", num_cores),
            ("split_noc", int(use_split)),
            ("has_col_scale", int(has_scale)),
        ]
        x_acc = list(ttnn.TensorAccessorArgs(x).get_compile_time_args())
        brisc_acc = (
            x_acc
            + list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(scale_t).get_compile_time_args())
        )
        addrs = [
            int(self.weight.buffer_address()),
            int(out.buffer_address()),
            int(x.buffer_address()),
            int(scale_t.buffer_address()),
        ] + (self.peer_coords if use_x_coop else [])
        compute = ttnn.ComputeConfigDescriptor(
            math_fidelity=self.fidelity,
            fp32_dest_acc_en=p.fp32_acc,
            math_approx_mode=False,
        )
        in1_ct = [
            ("in1_tile_bytes", self.tile_bytes),
            ("slots", p.slots),
            ("outstanding", p.outstanding),
        ]
        kernels = build_stream_kernels(
            _KERNEL,
            self.core_set,
            ncrisc_named_ct=common + in1_ct,
            brisc_named_ct=common
            + in1_ct
            + [
                ("out_tile_bytes", out_tile_bytes),
                ("pad_zero", int(pad_zero)),
            ],
            trisc_named_ct=common,
            ncrisc_ct=x_acc,
            brisc_ct=brisc_acc,
            ncrisc_common_rt=addrs,
            brisc_common_rt=addrs,
            trisc_common_rt=addrs,
            ncrisc_per_core=self.core_args,
            brisc_per_core=self.core_args,
            trisc_per_core=self.core_args,
            compute_config=compute,
        )

        def cb(index, dtype, page, pages, h=32):
            return ttnn.CBDescriptor(
                total_size=page * pages,
                core_ranges=self.core_set,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(index, dtype, page, ttnn.TileDescriptor(ttnn.Tile([h, 32])))
                ],
            )

        cbs = [
            cb(0, ttnn.bfloat16, th * 64, self.k_tiles, th),
            cb(1, self.weight.dtype, self.tile_bytes, p.slots * p.kb * p.w, 32),
            cb(16, self.out_dtype, th * 32 * out_elem_bytes, 2 * p.w, th),
        ]
        if use_split:
            cbs.append(cb(2, self.weight.dtype, self.tile_bytes, p.slots * p.kb * p.w, 32))
        if x_first or use_x_coop:
            cbs.append(cb(3, ttnn.bfloat16, th * 64, 1, th))
        if use_x_coop:
            cbs.append(cb(6, ttnn.bfloat16, th * 64, 1, th))
        if has_scale:
            cbs.append(cb(4, ttnn.bfloat16, th * 64, self.max_ncols_out, th))
            cbs.append(cb(5, ttnn.bfloat16, th * 64, p.w, th))
        sems = (
            [
                ttnn.SemaphoreDescriptor(id=0, core_ranges=self.core_set, initial_value=0),
                ttnn.SemaphoreDescriptor(id=1, core_ranges=self.core_set, initial_value=0),
            ]
            if use_x_coop
            else []
        )
        return ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems)

    def __call__(
        self,
        x: ttnn.Tensor,
        *,
        rows: int | None = None,
        output_memory_config=None,
        out: ttnn.Tensor | None = None,
        x_first: bool = True,
    ) -> ttnn.Tensor:
        if x.memory_config().is_sharded():
            x = ttnn.sharded_to_interleaved(x, DRAM)
        x_rows = int(x.shape[-2])
        rows = int(rows if rows is not None else x_rows)
        if not 1 <= rows <= min(32, x_rows):
            raise ValueError(f"StreamDecodeMatmul: invalid rows={rows} for input shape {x.shape}")
        use_x_first = bool(x_first)
        mc = output_memory_config or self.output_memory_config
        if out is None:
            out_rows = x_rows if (self.pad_zero and rows <= 16) else rows
            out = ttnn.empty(
                [1, 1, out_rows, self.n_out_tiles * 32],
                dtype=self.out_dtype,
                layout=ttnn.TILE_LAYOUT,
                device=self.device,
                memory_config=mc,
            )
        tensors = [x, self.weight, out] + ([self.col_scale] if self.col_scale is not None else [])
        key = (rows, use_x_first, str(x.memory_config()), str(out.memory_config()), self.col_scale is not None)
        self._progs.setdefault(key, CachedProgram()).run(
            tensors,
            lambda: self._build_program(x, out, rows, use_x_first),
        )
        return out
