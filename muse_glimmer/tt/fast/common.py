# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Shared helpers for standalone Blackhole p150a DRAM-streaming decode kernels.

Adapted from Lottolabs/Inkling-2-Mini-TT-Mixed-BFP4-BFP8-P150-tt-model (Apache-2.0)
with zero dependency on tt-metal's source tree (uses PyPI ttnn.KernelDescriptor directly).
"""
from __future__ import annotations

import struct
from pathlib import Path

import ttnn

KERNELS = Path(__file__).resolve().parent / "kernels"
DRAM = ttnn.DRAM_MEMORY_CONFIG
L1 = ttnn.L1_MEMORY_CONFIG
TILE_BYTES = {
    ttnn.bfloat8_b: 1088,
    ttnn.bfloat4_b: 576,
    ttnn.bfloat16: 2048,
    ttnn.float32: 4096,
}


class CachedProgram:
    """generic_op program rebuilt only when a tensor's address / shape / memory config changes (trace-safe)."""

    def __init__(self):
        self.program = None
        self.signature = None

    def run(self, tensors, build):
        sig = tuple(
            (int(t.buffer_address()), tuple(t.shape), tuple(t.padded_shape), str(t.memory_config()))
            for t in tensors
        )
        if self.program is None or sig != self.signature:
            self.program, self.signature = build(), sig
        return ttnn.generic_op(tensors, self.program)


def row_ranges(cores) -> ttnn.CoreRangeSet:
    """Group logical cores into row-contiguous CoreRanges to minimize dispatch overhead."""
    ranges = []
    for c in sorted(cores, key=lambda c: (c.y, c.x)):
        if ranges and ranges[-1][1] == c.y and ranges[-1][2] + 1 == c.x:
            ranges[-1][2] = c.x
        else:
            ranges.append([c.x, c.y, c.x])
    return ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(x0, y), ttnn.CoreCoord(x1, y)) for x0, y, x1 in ranges]
    )


def noc0_flow_links(anchor: tuple[int, int], core: tuple[int, int], half: tuple[int, int], rows: int, south: int = 10):
    """NOC0 links of DRAM read responses from bank at `anchor` row to `core`."""
    ax, ay = anchor
    x, y = core
    links = {("E", ay, c) for c in range(half[0], x + 1)}
    dy = (y - ay) % rows
    links |= {("S", x, (ay + i + 1) % rows) for i in range(dy)}
    wrap = 2 if dy and y < ay else 0
    return links, (x - half[0] + 1) + south * (dy + wrap)


def plan_noc0_workers(grid: tuple[int, int], anchors: list[tuple[int, int]], per_bank: int, south: int = 10):
    """Place `per_bank` workers per DRAM bank with link-disjoint NOC0 response paths."""
    gx, gy = grid
    starts = sorted({a[0] for a in anchors})
    half_of = {s: (s, ([t for t in starts if t > s] or [gx])[0]) for s in starts}
    free = {(x, y) for x in range(gx) for y in range(gy)}
    used: dict = {}
    out = [[] for _ in anchors]
    for _ in range(per_bank):
        for b, anchor in enumerate(anchors):
            half = half_of[anchor[0]]
            best = None
            for c in sorted(free):
                if not half[0] <= c[0] < half[1]:
                    continue
                links, hops = noc0_flow_links(anchor, c, half, gy, south)
                key = (sum(1 for k in links if used.get(k, b) != b), hops, c[1], c[0])
                if best is None or key < best[0]:
                    best = (key, c, links)
            if best is None:
                raise ValueError(f"No free worker left for DRAM bank {b} with per_bank={per_bank} on grid {grid}")
            free.discard(best[1])
            for k in best[2]:
                used.setdefault(k, b)
            out[b].append(best[1])
    return out


def stream_workers(device, per_bank: int, *, east_of_dram: bool = False) -> list[list[ttnn.CoreCoord]]:
    """Per DRAM bank, `per_bank` decode streaming workers with link-disjoint NOC0 response paths.

    When `east_of_dram=True` on Blackhole p150a (11x10 harvested grid where DRAM col 1 sits at
    phys x=9 between logical x=6 [phys 7] and logical x=7 [phys 10]), shifts right-half bank
    anchors (banks 4..7) to logical x=7 (phys x=10, immediately east of DRAM col 1) so NOC0
    read responses never wrap around the chip onto banks 0..3's horizontal links.
    """
    grid = device.compute_with_storage_grid_size()
    gx, gy = int(grid.x), int(grid.y)
    anchors = [(int(c.x), int(c.y)) for c in device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0)]
    if east_of_dram and len(anchors) == 8 and gx >= 11:
        # Detect if bank 4..7 anchors sit physically west of the DRAM column gap (phys x jump >= 3)
        phys_xs = [int(device.worker_core_from_logical_core(ttnn.CoreCoord(x, 0)).x) for x in range(gx)]
        gap_x = next((x + 1 for x in range(gx - 1) if phys_xs[x + 1] - phys_xs[x] >= 3), None)
        if gap_x is not None and (gx - gap_x) >= per_bank:
            anchors = [
                (gap_x, y) if (b >= 4 and x == gap_x - 1) else (x, y)
                for b, (x, y) in enumerate(anchors)
            ]
    return [
        [ttnn.CoreCoord(*c) for c in row]
        for row in plan_noc0_workers((gx, gy), anchors, per_bank)
    ]


def _make_runtime_args(per_core):
    r = ttnn.RuntimeArgs()
    for core, args in per_core:
        r[core.x][core.y] = [int(v) for v in args]
    return r


def build_stream_kernels(
    source: str | Path,
    core_ranges: ttnn.CoreRangeSet,
    *,
    ncrisc_named_ct: list[tuple[str, int]] = (),
    brisc_named_ct: list[tuple[str, int]] = (),
    trisc_named_ct: list[tuple[str, int]] = (),
    ncrisc_ct: list[int] = (),
    brisc_ct: list[int] = (),
    trisc_ct: list[int] = (),
    ncrisc_common_rt: list[int] = (),
    brisc_common_rt: list[int] = (),
    trisc_common_rt: list[int] = (),
    ncrisc_per_core=None,
    brisc_per_core=None,
    trisc_per_core=None,
    compute_config: ttnn.ComputeConfigDescriptor | None = None,
    defines: list[tuple[str, str]] = (),
) -> list[ttnn.KernelDescriptor]:
    """Build NCRISC (NOC0 reader) + BRISC (NOC1 writer) + optional TRISC (compute) KernelDescriptors."""
    src = str(source)
    src_type = ttnn.KernelDescriptor.SourceType.FILE_PATH
    defs = list(defines)

    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=src,
            source_type=src_type,
            core_ranges=core_ranges,
            compile_time_args=list(ncrisc_ct),
            named_compile_time_args=list(ncrisc_named_ct),
            defines=defs,
            runtime_args=_make_runtime_args(ncrisc_per_core) if ncrisc_per_core is not None else ttnn.RuntimeArgs(),
            common_runtime_args=[int(v) for v in ncrisc_common_rt],
            config=ttnn.DataMovementConfigDescriptor(
                processor=ttnn.DataMovementProcessor.RISCV_1,
                noc=ttnn.NOC.RISCV_0_default,
            ),
        ),
        ttnn.KernelDescriptor(
            kernel_source=src,
            source_type=src_type,
            core_ranges=core_ranges,
            compile_time_args=list(brisc_ct),
            named_compile_time_args=list(brisc_named_ct),
            defines=defs,
            runtime_args=_make_runtime_args(brisc_per_core) if brisc_per_core is not None else ttnn.RuntimeArgs(),
            common_runtime_args=[int(v) for v in brisc_common_rt],
            config=ttnn.DataMovementConfigDescriptor(
                processor=ttnn.DataMovementProcessor.RISCV_0,
                noc=ttnn.NOC.RISCV_1_default,
            ),
        ),
    ]
    if compute_config is not None:
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=src,
                source_type=src_type,
                core_ranges=core_ranges,
                compile_time_args=list(trisc_ct),
                named_compile_time_args=list(trisc_named_ct),
                defines=defs,
                runtime_args=_make_runtime_args(trisc_per_core) if trisc_per_core is not None else ttnn.RuntimeArgs(),
                common_runtime_args=[int(v) for v in trisc_common_rt],
                config=compute_config,
            )
        )
    return kernels


def f32_bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


def bf16_bits(value: float) -> int:
    """High 16 bits of round-to-nearest-even BF16 representation."""
    u = f32_bits(value)
    # Round to nearest even
    lsb = (u >> 16) & 1
    u = (u + 0x7FFF + lsb) & 0xFFFFFFFF
    return (u >> 16) & 0xFFFF
