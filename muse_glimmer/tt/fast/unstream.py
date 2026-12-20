# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""On-device bit-exact tile un-streamer for prefill on stream-layout weights."""

from __future__ import annotations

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
from .decode_matmul import Preset, stream_columns

_KERNEL = str(KERNELS / "unstream_tiles.cpp")


class StreamUnstreamer:
    """Bit-exact un-permutation of a stream-layout weight into temporary standard DRAM tile buffer(s)."""

    def __init__(self, device, weight: ttnn.Tensor, preset: Preset, *, n_out: int | None = None):
        p = preset
        self.device = device
        self.weight = weight
        self.preset = p
        self.k_tiles = int(weight.padded_shape[-2]) // 32
        self.n_tiles = int(weight.padded_shape[-1]) // 32
        self.tile_bytes = TILE_BYTES[weight.dtype]
        self.n_valid = self.n_tiles if p.glu else (n_out or self.n_tiles * 32) // 32
        self.n_out_tiles = self.n_tiles // 2 if p.glu else self.n_valid

        columns = stream_columns(self.n_tiles, p.cores_per_bank, unit=p.w if p.glu else 1)
        cores = stream_workers(device, p.cores_per_bank, east_of_dram=True)
        self.core_args = []
        for b, (cols, bank_cores) in enumerate(zip(columns, cores)):
            run = 0
            for (first, n), core in zip(cols, bank_cores):
                nv = min(n, self.n_valid - first)
                if nv > 0:
                    self.core_args.append((core, [b, run * self.tile_bytes, nv, first]))
                run += n * self.k_tiles
        self.core_set = row_ranges([c for c, _ in self.core_args])
        self._prog = CachedProgram()

    def _build_program(self, out0: ttnn.Tensor, out1: ttnn.Tensor | None) -> ttnn.ProgramDescriptor:
        p = self.preset
        slots = max(3, p.slots)
        outstanding = min(p.outstanding, slots - 1)
        common = [
            ("kt", self.k_tiles),
            ("w", p.w),
            ("kb", p.kb),
            ("glu", int(p.glu)),
            ("tile_bytes", self.tile_bytes),
        ]
        brisc_ct = list(ttnn.TensorAccessorArgs(out0).get_compile_time_args()) + list(
            ttnn.TensorAccessorArgs(out1 if out1 is not None else out0).get_compile_time_args()
        )
        addrs = [
            int(self.weight.buffer_address()),
            int(out0.buffer_address()),
            int(out1.buffer_address()) if out1 is not None else 0,
        ]
        kernels = build_stream_kernels(
            _KERNEL,
            self.core_set,
            ncrisc_named_ct=common + [("slots", slots), ("outstanding", outstanding)],
            brisc_named_ct=common + [("n_out_tiles", self.n_out_tiles)],
            brisc_ct=brisc_ct,
            ncrisc_common_rt=addrs,
            brisc_common_rt=addrs,
            ncrisc_per_core=self.core_args,
            brisc_per_core=self.core_args,
            compute_config=None,
        )
        cb = ttnn.CBDescriptor(
            total_size=slots * p.kb * p.w * self.tile_bytes,
            core_ranges=self.core_set,
            format_descriptors=[
                ttnn.CBFormatDescriptor(
                    0,
                    self.weight.dtype,
                    self.tile_bytes,
                    ttnn.TileDescriptor(ttnn.Tile([32, 32])),
                )
            ],
        )
        return ttnn.ProgramDescriptor(kernels=kernels, cbs=[cb], semaphores=[])

    def __call__(self):
        """Return standard-layout DRAM tensor (or `(gate, up)` pair if `preset.glu`)."""
        shape = [1, 1, self.k_tiles * 32, self.n_out_tiles * 32]
        out0 = ttnn.empty(shape, dtype=self.weight.dtype, layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=DRAM)
        if self.preset.glu:
            out1 = ttnn.empty(
                shape, dtype=self.weight.dtype, layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=DRAM
            )
            self._prog.run([self.weight, out0, out1], lambda: self._build_program(out0, out1))
            return out0, out1
        self._prog.run([self.weight, out0], lambda: self._build_program(out0, None))
        return out0
