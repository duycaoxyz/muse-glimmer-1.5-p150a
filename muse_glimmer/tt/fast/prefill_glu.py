# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
# Adapted for Muse-Glimmer-1.5-30B single-device Blackhole p150a prefill.
"""Fused 2-D multicast SwiGLU/GeGLU prefill matmul: h = act(x @ W_gate) * (x @ W_up)."""

from __future__ import annotations

import math

import ttnn

from .common import DRAM, KERNELS, TILE_BYTES

TILE = 32
MODES = {"exact": 0, "fp32": 1, "raw": 2, "bf16": 3}
ACTS = {"silu": 0, "gelu": 1, "gelu_tanh": 2}
SEG_MAX = 4
L1_MARGIN = 64 * 1024
CB_SLOTS = 64

_PROGRAMS: dict[tuple, ttnn.ProgramDescriptor] = {}
_SRC_CACHE: dict[str, str] = {}


def _source(name: str) -> str:
    txt = _SRC_CACHE.get(name)
    if txt is None:
        txt = (KERNELS / name).read_text(encoding="utf-8")
        _SRC_CACHE[name] = txt
    return txt


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


def _l1_free(device) -> int:
    try:
        return int(device.get_l1_size_per_core())
    except Exception:
        return 1_400_000


def _shape2(t) -> tuple[int, int]:
    s = tuple(t.shape)
    if len(s) == 2:
        return int(s[0]), int(s[1])
    if len(s) == 4 and s[0] == 1 and s[1] == 1:
        return int(s[2]), int(s[3])
    raise ValueError(f"glu_matmul: expected [M, K] or [1, 1, M, K], got {s}")


def _segments(c0: int, n: int, swt: int):
    out, j = [], 0
    while j < n:
        c = c0 + j
        b, lc = divmod(c, swt)
        cnt = min(n - j, swt - lc)
        out.append((b, lc, cnt, j))
        j += cnt
    return out


def _specs(ibw: int, pw: int, obh: int, wdtype, tb: int, *, mode: str = "exact"):
    bf = ttnn.bfloat16
    direct_part = mode in ("fp32", "bf16")
    gu_pages = 1 if direct_part else (obh * 2 * pw)
    h_pages = 8 if mode == "bf16" else (obh * pw)
    part_dt = bf if mode == "bf16" else ttnn.float32
    part_tb = 2048 if mode == "bf16" else 4096
    return [
        (0, bf, 2048, obh * ibw * 2),
        (1, wdtype, tb, ibw * 2 * pw * 2),
        (16, bf, 2048, gu_pages),
        (17, bf, 2048, h_pages),
        (24, part_dt, part_tb, obh * 2 * pw),
    ]


def _row_block(device, *, ibw: int, sh: int, obh_init: int, pM: int, pw: int, wdtype, tb: int, mode: str = "exact") -> int:
    free = _l1_free(device)
    cands = [obh_init] + [h for h in range(obh_init - 1, 0, -1) if h % sh == 0 and pM % h == 0]
    for obh in cands:
        total = sum(page * pages for _, _, page, pages in _specs(ibw, pw, obh, wdtype, tb, mode=mode))
        if total <= free - L1_MARGIN:
            return obh
    raise ValueError(f"glu_matmul: circular buffers exceed free L1 ({free} B)")


def _mcast_rect(device, a, b, noc: int):
    pa, pb = device.worker_core_from_logical_core(a), device.worker_core_from_logical_core(b)
    lo = (min(pa.x, pb.x), min(pa.y, pb.y))
    hi = (max(pa.x, pb.x), max(pa.y, pb.y))
    return (lo[0], lo[1], hi[0], hi[1]) if noc == 0 else (hi[0], hi[1], lo[0], lo[1])


def glu_matmul(
    x: ttnn.Tensor,
    gate: ttnn.Tensor,
    up: ttnn.Tensor | None,
    out: ttnn.Tensor,
    col0: int = 0,
    *,
    act: str = "silu",
    mode: str = "exact",
    wcol0: int = 0,
    nb: int | None = None,
    stream_group_w: int | None = None,
    stream_banks: int = 8,
    program_config: ttnn.MatmulMultiCoreReuseMultiCastProgramConfig,
    compute_kernel_config,
) -> ttnn.Tensor:
    """Compute h = act(x @ gate) * (x @ up) into out[:, col0 : col0 + nb] in one 2-D multicast program.

    When `stream_group_w` is set (and `up is None`), reads fused [gate|up] stream_layout weights
    directly from `gate` in DRAM with zero unstream_gate_up copy.
    """
    M, K = _shape2(x)
    Kg, Nw_raw = _shape2(gate)
    is_stream_glu = stream_group_w is not None
    if is_stream_glu:
        if Nw_raw % 2 != 0 or Kg != K or stream_group_w % 2 != 0:
            raise ValueError(f"glu_matmul stream_glu shape mismatch: x=({M},{K}), gate_up=({Kg},{Nw_raw}), w={stream_group_w}")
        Nw = Nw_raw // 2
        up_t = gate
    else:
        if up is None or _shape2(up) != (Kg, Nw_raw) or Kg != K:
            raise ValueError(f"glu_matmul shape mismatch: x=({M},{K}), gate=({Kg},{Nw_raw}), up={None if up is None else _shape2(up)}")
        Nw = Nw_raw
        up_t = up
    nb = Nw - wcol0 if nb is None else int(nb)
    Mo, Nout = _shape2(out)
    if Mo != M or Nout < col0 + (2 * nb if mode == "raw" else nb):
        raise ValueError(f"glu_matmul out shape ({Mo},{Nout}) incompatible with col0={col0}, nb={nb}")

    g = program_config.compute_with_storage_grid_size
    gx, gy = int(g.x), int(g.y)
    ibw = int(program_config.in0_block_w)
    sh = int(program_config.out_subblock_h)
    sw = int(program_config.out_subblock_w)
    pM = int(program_config.per_core_M)
    pN = int(program_config.per_core_N)
    obh_init = int(program_config.out_block_h)
    obw_init = int(program_config.out_block_w)
    tmcast = bool(program_config.transpose_mcast)
    max_sb = 8 if mode == "bf16" else 4
    if program_config.fused_activation is not None:
        raise ValueError("glu_matmul requires fused_activation=None")
    if sh * sw > max_sb or pN % sw != 0 or obh_init % sh != 0 or pM % obh_init != 0:
        raise ValueError(f"glu_matmul invalid subblock geometry: pM={pM}, pN={pN}, obh={obh_init}, sh={sh}, sw={sw}")

    Mt, Kt, Nbt = _cdiv(M, TILE), K // TILE, nb // TILE
    ncol, nrow = _cdiv(Nbt, pN), _cdiv(Mt, pM)
    grid_x_used, grid_y_used = (nrow, ncol) if tmcast else (ncol, nrow)
    if grid_x_used > gx or grid_y_used > gy:
        raise ValueError(f"glu_matmul grid {gx}x{gy} too small for {grid_x_used}x{grid_y_used} (tmcast={tmcast})")
    if 0 < obw_init < pN and obw_init % sw == 0:
        pw = obw_init
    else:
        pw = _cdiv(_cdiv(pN, 2), sw) * sw
    npass = _cdiv(pN, pw)

    device = x.device()
    tb = TILE_BYTES[gate.dtype]
    obh = _row_block(device, ibw=ibw, sh=sh, obh_init=obh_init, pM=pM, pw=pw, wdtype=gate.dtype, tb=tb, mode=mode)
    nrb = pM // obh
    nblocks = Kt // ibw
    if is_stream_glu:
        w_layout = 2
        swt = (Nw // TILE) // stream_banks
        nwt_arg = stream_group_w // 2
    else:
        sharded = (
            gate.memory_config().memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED
            and gate.memory_config().buffer_type == ttnn.BufferType.DRAM
        )
        w_layout = 1 if sharded else 0
        swt = (gate.memory_config().shard_spec.shape[1] // TILE) if sharded else 0
        nwt_arg = Nw // TILE
    fidelity = compute_kernel_config.math_fidelity
    full_sync = bool(getattr(compute_kernel_config, "dst_full_sync_en", False))

    key = (
        "glu",
        id(device),
        M,
        K,
        Nw,
        nb,
        Nout,
        col0,
        wcol0,
        str(gate.dtype),
        w_layout,
        nwt_arg,
        swt,
        act,
        mode,
        gx,
        gy,
        ibw,
        sh,
        sw,
        pM,
        pN,
        obh,
        tmcast,
        str(fidelity),
        full_sync,
    )
    addrs = [
        int(x.buffer_address()),
        int(gate.buffer_address()),
        int(up_t.buffer_address()),
        int(out.buffer_address()),
    ]
    prog = _PROGRAMS.get(key)
    # Logical (col_idx cx, row_idx cy) maps to core (cy, cx) when tmcast=True else (cx, cy)
    cores = [(cx, cy, (cy, cx) if tmcast else (cx, cy)) for cy in range(nrow) for cx in range(ncol)]
    if prog is None:
        crs = ttnn.CoreRangeSet(
            [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid_x_used - 1, grid_y_used - 1))]
        )
        specs = _specs(ibw, pw, obh, gate.dtype, tb, mode=mode)
        cbs = [
            ttnn.CBDescriptor(
                total_size=page * pages,
                core_ranges=crs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=page)],
            )
            for idx, dt, page, pages in specs
        ]
        sems = [
            ttnn.SemaphoreDescriptor(id=i, core_type=ttnn.CoreType.WORKER, core_ranges=crs, initial_value=0)
            for i in range(4)
        ]
        x_ct = [Kt, ibw, obh, nrb, npass, nblocks, *ttnn.TensorAccessorArgs(x).get_compile_time_args()]
        w_ct = [
            Kt,
            ibw,
            pw,
            npass,
            nblocks,
            nrb,
            obh,
            pN,
            MODES[mode],
            w_layout,
            tb,
            SEG_MAX,
            sh,
            sw,
            nwt_arg,
            Nout // TILE,
            swt,
        ]
        for t in (gate, up_t, out):
            w_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        cp_ct = [ibw, sh, sw, obh, pw, nblocks, nrb, npass, MODES[mode], ACTS[act]]
        xr, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for cx, cy, (lx, ly) in cores:
            if tmcast:
                sx = device.worker_core_from_logical_core(ttnn.CoreCoord(cy, 0))
                rx = _mcast_rect(device, ttnn.CoreCoord(cy, 1), ttnn.CoreCoord(cy, ncol - 1), 0) if ncol > 1 else (0,) * 4
                sw_ = device.worker_core_from_logical_core(ttnn.CoreCoord(0, cx))
                rw = _mcast_rect(device, ttnn.CoreCoord(1, cx), ttnn.CoreCoord(nrow - 1, cx), 1) if nrow > 1 else (0,) * 4
            else:
                sx = device.worker_core_from_logical_core(ttnn.CoreCoord(0, cy))
                rx = _mcast_rect(device, ttnn.CoreCoord(1, cy), ttnn.CoreCoord(ncol - 1, cy), 0) if ncol > 1 else (0,) * 4
                sw_ = device.worker_core_from_logical_core(ttnn.CoreCoord(cx, 0))
                rw = _mcast_rect(device, ttnn.CoreCoord(cx, 1), ttnn.CoreCoord(cx, nrow - 1), 1) if nrow > 1 else (0,) * 4
            xr[lx][ly] = [addrs[0], int(cx == 0), cy * pM, Mt, ncol - 1, *rx, sx.x, sx.y]
            vcols = min(pN, Nbt - cx * pN)
            args = [addrs[1], addrs[2], addrs[3], int(cy == 0), nrow - 1, *rw]
            args += [sw_.x, sw_.y, wcol0 // TILE + cx * pN, col0 // TILE + cx * pN, vcols]
            args += [cy * pM, Mt, Nbt]
            for p in range(npass):
                vn = max(0, min(pw, vcols - p * pw))
                first = wcol0 // TILE + cx * pN + p * pw
                segs = _segments(first, vn, swt) if (w_layout in (1, 2) and vn) else ([(0, first, vn, 0)] if vn else [])
                segs = segs + [(0, 0, 0, 0)] * (SEG_MAX - len(segs))
                args += [len([s for s in segs if s[2]])] + [v for s in segs for v in s]
            wr[lx][ly] = args
        use_fp32_dest = mode != "bf16"
        ccfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=fidelity,
            math_approx_mode=False,
            fp32_dest_acc_en=use_fp32_dest,
            dst_full_sync_en=full_sync,
        )
        modes = [ttnn.UnpackToDestMode.Default] * CB_SLOTS
        if use_fp32_dest:
            modes[24] = ttnn.UnpackToDestMode.UnpackToDestFp32
        ccfg.unpack_to_dest_mode = modes
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_source("glu_x.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
                    compile_time_args=x_ct,
                    runtime_args=xr,
                    config=ttnn.DataMovementConfigDescriptor(
                        processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0
                    ),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_source("glu_w.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
                    compile_time_args=w_ct,
                    runtime_args=wr,
                    config=ttnn.DataMovementConfigDescriptor(
                        processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1
                    ),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_source("glu_compute.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
                    compile_time_args=cp_ct,
                    runtime_args=ttnn.RuntimeArgs(),
                    config=ccfg,
                ),
            ],
            semaphores=sems,
            cbs=cbs,
        )
        _PROGRAMS[key] = prog
    else:
        xr, wr = prog.kernels[0].runtime_args, prog.kernels[1].runtime_args
        for _, _, (lx, ly) in cores:
            xr[lx][ly][0] = addrs[0]
            for i in range(3):
                wr[lx][ly][i] = addrs[1 + i]
    ttnn.generic_op([x, gate, up_t, out], prog)
    return out


def _choose_glu_plan(device, m_dim: int, k_dim: int, n_dim: int, wdtype, *, mode: str = "bf16"):
    """Build an L1-safe 2D multicast program config minimizing weight+activation DRAM re-reads."""
    grid = device.compute_with_storage_grid_size()
    gx, gy = int(grid.x), int(grid.y)
    mt, kt, nt = _cdiv(m_dim, TILE), k_dim // TILE, n_dim // TILE
    if mt < 2 or gx < 2 or gy < 2:
        return None
    tb = TILE_BYTES[wdtype]
    free = _l1_free(device)
    x_bytes = mt * kt * 2048.0
    w_bytes = 2.0 * kt * nt * tb

    sb_cands = (
        ((1, 8), (2, 4), (4, 2), (8, 1), (2, 3), (3, 2), (1, 6), (2, 2), (1, 4), (4, 1), (1, 2), (2, 1), (1, 1))
        if mode == "bf16"
        else ((2, 2), (1, 4), (4, 1), (1, 2), (2, 1), (1, 1))
    )
    max_sb_area = 8.0 if mode == "bf16" else 4.0

    best = None
    best_cost = float("inf")
    for tmcast in (True, False):
        max_rows, max_cols = (gx, gy) if tmcast else (gy, gx)
        cand_pMs = sorted({p for r in range(max(1, max_rows - 3), max_rows + 1) for p in (_cdiv(mt, r),) if _cdiv(mt, p) <= max_rows})
        for pM in cand_pMs:
            nrow = _cdiv(mt, pM)
            for sh, sw in sb_cands:
                if pM % sh != 0:
                    continue
                pN = _cdiv(_cdiv(nt, max_cols), sw) * sw
                ncol = _cdiv(nt, pN)
                if ncol > max_cols:
                    continue
                obh_cands = [h for h in range(pM, 0, -1) if h % sh == 0 and pM % h == 0]
                pw_cands = sorted({w for d in (1, 2, 3, 4, 5, 6, 8) for w in (_cdiv(_cdiv(pN, d), sw) * sw,) if w <= pN})
                for obh in obh_cands:
                    nrb = pM // obh
                    for pw in pw_cands:
                        npass = _cdiv(pN, pw)
                        for ibw in (4, 8, 2, 1):
                            if kt % ibw != 0:
                                continue
                            total = sum(page * pages for _, _, page, pages in _specs(ibw, pw, obh, wdtype, tb, mode=mode))
                            if total <= free - L1_MARGIN:
                                # Strongly prefer nrb=1 (zero weight reload), minimal npass, full core utilization, sb=8, ibw=4
                                dram_cost = nrb * w_bytes * 1.5 + npass * x_bytes
                                util_penalty = (gx * gy) / max(1, nrow * ncol)
                                subblock_penalty = max_sb_area / (sh * sw)
                                ibw_penalty = 1.0 if ibw == 4 else (1.03 if ibw == 2 else 1.08)
                                cost = dram_cost * (0.55 + 0.45 * util_penalty) * (0.8 + 0.2 * subblock_penalty) * ibw_penalty
                                if cost < best_cost:
                                    best_cost = cost
                                    best = (gx, gy, ibw, sh, sw, obh, pw, pM, pN, tmcast)
                                break
    if best is None:
        return None
    gx, gy, ibw, sh, sw, obh, pw, pM, pN, tmcast = best
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=(gx, gy),
        in0_block_w=ibw,
        out_subblock_h=sh,
        out_subblock_w=sw,
        out_block_h=obh,
        out_block_w=pw,
        per_core_M=pM,
        per_core_N=pN,
        transpose_mcast=tmcast,
        fused_activation=None,
    )


def prefill_glu_mlp(
    x: ttnn.Tensor,
    gate: ttnn.Tensor,
    up: ttnn.Tensor | None = None,
    *,
    math_fidelity=None,
    mode: str = "bf16",
    stream_group_w: int | None = None,
    stream_banks: int = 8,
) -> ttnn.Tensor | None:
    """Fused 2D multicast SwiGLU prefill (`silu(x @ gate) * (x @ up)`).

    When `stream_group_w` is provided (and `up is None`), reads `gate_up_stream` directly from
    DRAM banks with zero unstream_gate_up copy. Returns None if shape unsupported.
    """
    M, K = _shape2(x)
    _, Nw_raw = _shape2(gate)
    if stream_group_w is not None:
        N = Nw_raw // 2
        nt = N // TILE
        h_grp = stream_group_w // 2
        if Nw_raw % 2 or N % TILE or nt % stream_banks or (nt // stream_banks) % h_grp:
            return None
    else:
        N = Nw_raw
    if M <= TILE or K % TILE or N % TILE:
        return None
    device = x.device()
    pc = _choose_glu_plan(device, M, K, N, gate.dtype, mode=mode)
    if pc is None:
        return None
    fid = math_fidelity or (ttnn.MathFidelity.LoFi if gate.dtype == ttnn.bfloat4_b else ttnn.MathFidelity.HiFi2)
    cc = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=fid,
        math_approx_mode=False,
        fp32_dest_acc_en=(mode != "bf16"),
        packer_l1_acc=True,
    )
    out = ttnn.empty(
        [1, 1, M, N],
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=DRAM,
    )
    return glu_matmul(
        x,
        gate,
        up,
        out,
        act="silu",
        mode=mode,
        stream_group_w=stream_group_w,
        stream_banks=stream_banks,
        program_config=pc,
        compute_kernel_config=cc,
    )
