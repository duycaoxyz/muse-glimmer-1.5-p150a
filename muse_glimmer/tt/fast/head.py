# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Fused DRAM-streaming decode LM head (softcap + optional fused argmax, zero logit DRAM write).

Adapted from Lottolabs/Inkling-2-Mini-TT-Mixed-BFP4-BFP8-P150-tt-model (Apache-2.0)
for Muse-Glimmer-1.5-30B (V=202048 -> 202240 padded, H=6656, cap=20.0).
"""
from __future__ import annotations

import torch
import ttnn

from .common import (
    DRAM,
    KERNELS,
    TILE_BYTES,
    CachedProgram,
    bf16_bits,
    build_stream_kernels,
    f32_bits,
    row_ranges,
    stream_workers,
)
from .decode_matmul import Preset, stream_columns, stream_layout

_KERNEL = str(KERNELS / "head_stream.cpp")
_BANKS = 8

# Microbenchmarked Blackhole p150a presets (480-485 GB/s BFP8, 459-477 GB/s BFP4)
HEAD_PRESET_BFP8 = Preset(cores_per_bank=4, w=4, kb=4, slots=3, outstanding=2)
HEAD_PRESET_BFP4 = Preset(cores_per_bank=5, w=4, kb=8, slots=3, outstanding=2)


def pad_vocab_for_stream(vocab_size: int, banks: int = _BANKS) -> int:
    """Pad vocab_size up to a multiple of banks * 32 (256 for Blackhole p150a)."""
    align = banks * 32
    return ((vocab_size + align - 1) // align) * align


def choose_head_preset(k_dim: int, vocab_size: int, dtype) -> Preset:
    kt = k_dim // 32
    v_pad = pad_vocab_for_stream(vocab_size)
    per_bank = (v_pad // 32) // _BANKS
    base = HEAD_PRESET_BFP4 if dtype == ttnn.bfloat4_b else HEAD_PRESET_BFP8
    cpb = min(base.cores_per_bank, per_bank)
    kb = base.kb
    while kb > 1 and kt % kb != 0:
        kb -= 1
    w = min(base.w, max(1, per_bank // cpb))
    return Preset(cores_per_bank=cpb, w=w, kb=kb, slots=base.slots, outstanding=base.outstanding)


def head_weight_torch(weight_vh: torch.Tensor, preset: Preset) -> torch.Tensor:
    """Convert [V, H] lm_head.weight into [1, 1, H, V_pad] BF16 in stream layout."""
    wt = weight_vh.transpose(0, 1).to(torch.bfloat16).contiguous()  # [H, V]
    v = wt.shape[1]
    v_pad = pad_vocab_for_stream(v)
    if v_pad > v:
        wt = torch.nn.functional.pad(wt, (0, v_pad - v))
    return stream_layout(wt, preset.cores_per_bank, preset.w, n_valid=v_pad // 32).unsqueeze(0).unsqueeze(0).contiguous()


def head_weight_from_state_dict(
    state_dict,
    key: str,
    preset: Preset,
    *,
    hidden_size: int,
    vocab_size: int,
) -> torch.Tensor:
    """Low-memory bank-by-bank stream_layout builder for large lm_head weights (peak ~3.3 GB vs ~11 GB).

    Bit-identical to `head_weight_torch(state_dict[key], preset)`.
    """
    if not hasattr(state_dict, "get_tensor_rows"):
        return head_weight_torch(state_dict[key], preset)

    v_pad = pad_vocab_for_stream(vocab_size)
    k_tiles = hidden_size // 32
    n_tiles = v_pad // 32
    cols_per_bank = stream_columns(n_tiles, preset.cores_per_bank, banks=_BANKS, unit=1)
    per_bank_tiles = n_tiles // _BANKS
    bank_tiles_total = k_tiles * per_bank_tiles

    # Pre-allocate ONE [H, V_pad] BF16 output buffer (~2.69 GB for V=202240, H=6656);
    # zero extra full-size copies. Because n_tiles = 8 * per_bank_tiles, bank b's linear
    # tile p = b + 8 * (dk * per_bank_tiles + dn_local) lands directly at [dk, :, b + 8*dn_local, :].
    out = torch.empty((k_tiles, 32, n_tiles, 32), dtype=torch.bfloat16)

    k_idx_col = torch.arange(k_tiles, dtype=torch.long).reshape(-1, 1)
    for b, cols in enumerate(cols_per_bank):
        col_start = b * per_bank_tiles
        row_start = col_start * 32
        row_end = min(vocab_size, (col_start + per_bank_tiles) * 32)
        bank_wt = torch.zeros((hidden_size, per_bank_tiles * 32), dtype=torch.bfloat16)
        if row_start < row_end:
            row_ids = torch.arange(row_start, row_end, dtype=torch.long)
            chunk = state_dict.get_tensor_rows(key, row_ids).to(torch.bfloat16)
            bank_wt[:, : row_end - row_start] = chunk.T
            del chunk

        seq = []
        for first, n in cols:
            local_first = first - col_start
            for s0 in range(0, n, preset.w):
                j = torch.arange(local_first + s0, local_first + min(n, s0 + preset.w), dtype=torch.long).reshape(1, -1)
                seq.append((k_idx_col * per_bank_tiles + j).reshape(-1))
        src_local = torch.cat(seq)
        assert len(src_local) == bank_tiles_total

        src_tiles = (
            bank_wt.reshape(k_tiles, 32, per_bank_tiles, 32)
            .permute(0, 2, 1, 3)
            .reshape(bank_tiles_total, 32, 32)
        )
        ordered = src_tiles[src_local]
        del src_tiles, bank_wt
        out[:, :, b::_BANKS, :] = ordered.view(k_tiles, per_bank_tiles, 32, 32).permute(0, 2, 1, 3)
        del ordered

    return out.reshape(1, 1, hidden_size, v_pad)


class FastHead:
    """Fused streaming LM head: matmul + output_multiplier + tanh softcap + optional fused argmax."""

    def __init__(
        self,
        device,
        weight: ttnn.Tensor,
        preset: Preset,
        *,
        vocab_size: int,
        output_multiplier: float,
        logit_softcap: float,
        math_fidelity=None,
    ):
        p = preset
        self.device = device
        self.preset = p
        self.weight = weight
        self.vocab_size = int(vocab_size)
        self.padded_vocab = int(weight.padded_shape[-1])
        self.k_tiles = int(weight.padded_shape[-2]) // 32
        self.output_multiplier = float(output_multiplier)
        self.logit_softcap = float(logit_softcap)
        self.tile_bytes = TILE_BYTES[weight.dtype]
        self.fidelity = math_fidelity or (
            ttnn.MathFidelity.LoFi if weight.dtype == ttnn.bfloat4_b else ttnn.MathFidelity.HiFi2
        )
        if self.k_tiles % p.kb:
            raise ValueError(f"FastHead: kb={p.kb} does not divide k_tiles={self.k_tiles}")

        n_tiles = self.padded_vocab // 32
        columns = stream_columns(n_tiles, p.cores_per_bank)
        cores = stream_workers(device, p.cores_per_bank, east_of_dram=True)
        self.workers = []
        for b, (cols, bank_cores) in enumerate(zip(columns, cores)):
            run = 0
            for (first, n), core in zip(cols, bank_cores):
                if n > 0:
                    self.workers.append((first, core, [b, run * self.tile_bytes, n, first]))
                run += n * self.k_tiles
        self.workers.sort(key=lambda item: item[0])
        self.core_set = row_ranges([c for _, c, _ in self.workers])
        self._progs: dict[tuple, CachedProgram] = {}
        # Tiny dummy tensors used when write_logits=False / argmax=False / topk=0
        self._dummy_out = ttnn.empty(
            [1, 1, 32, 32], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device, memory_config=DRAM
        )
        self._dummy_ids = ttnn.empty(
            [1, 1, 1, 32], dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=DRAM
        )
        self._dummy_vals = ttnn.empty(
            [1, 1, 1, 32], dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=DRAM
        )

    def _build_program(
        self,
        x: ttnn.Tensor,
        out: ttnn.Tensor,
        ids: ttnn.Tensor | None,
        vals: ttnn.Tensor | None,
        *,
        rows: int,
        write_logits: bool,
        out_bf16: bool,
        pad_zero: bool,
        topk: int = 0,
    ) -> ttnn.ProgramDescriptor:
        p = self.preset
        cs = self.core_set
        n_workers = len(self.workers)
        gather = self.device.worker_core_from_logical_core(self.workers[0][1])
        argmax = ids is not None and topk == 0
        x_is_dram = x.memory_config().buffer_type == ttnn.BufferType.DRAM
        th = 16 if rows <= 16 else 32
        slot_bytes = (((rows * topk * 8 + 15) // 16) * 16) if topk > 0 else (((rows * 8 + 15) // 16) * 16)
        has_softcap = self.logit_softcap > 0.0
        inv_cap_val = (self.output_multiplier / self.logit_softcap) if has_softcap else self.output_multiplier
        cap_val = self.logit_softcap if has_softcap else 1.0
        neg_cap_val = -self.logit_softcap if has_softcap else -1e9
        neg_cap_bits = bf16_bits(neg_cap_val) if out_bf16 else f32_bits(neg_cap_val)

        ids_t = ids if ids is not None else self._dummy_ids
        vals_t = vals if vals is not None else self._dummy_vals

        common = [
            ("kt", self.k_tiles),
            ("w", p.w),
            ("kb", p.kb),
            ("rows", rows),
            ("th", th),
        ]
        per_core = [(c, a + [i]) for i, (_, c, a) in enumerate(self.workers)]
        addrs = [
            int(self.weight.buffer_address()),
            int(out.buffer_address()),
            int(x.buffer_address()),
            int(ids_t.buffer_address()),
            int(vals_t.buffer_address()),
        ]
        brisc_ct = (
            list(ttnn.TensorAccessorArgs(x).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(ids_t).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(vals_t).get_compile_time_args())
        )

        compute = ttnn.ComputeConfigDescriptor(
            math_fidelity=self.fidelity,
            fp32_dest_acc_en=True,
            math_approx_mode=False,
        )
        kernels = build_stream_kernels(
            _KERNEL,
            cs,
            ncrisc_named_ct=common
            + [
                ("in1_tile_bytes", self.tile_bytes),
                ("slots", p.slots),
                ("outstanding", p.outstanding),
                ("x_is_dram", int(x_is_dram)),
            ],
            brisc_named_ct=common
            + [
                ("valid", self.vocab_size),
                ("argmax", int(argmax)),
                ("topk", int(topk)),
                ("write_logits", int(write_logits)),
                ("out_bf16", int(out_bf16)),
                ("pad_zero", int(pad_zero)),
                ("x_is_dram", int(x_is_dram)),
                ("neg_cap_bits", neg_cap_bits),
                ("workers", n_workers),
                ("gather_x", int(gather.x)),
                ("gather_y", int(gather.y)),
                ("ids_page", int(ids_t.padded_shape[-1]) * 4),
                ("vals_page", int(vals_t.padded_shape[-1]) * 2),
            ],
            trisc_named_ct=common
            + [
                ("inv_cap", f32_bits(inv_cap_val)),
                ("cap", f32_bits(cap_val)),
                ("has_softcap", int(has_softcap)),
            ],
            brisc_ct=brisc_ct,
            ncrisc_common_rt=addrs,
            brisc_common_rt=addrs,
            trisc_common_rt=addrs,
            ncrisc_per_core=per_core,
            brisc_per_core=per_core,
            trisc_per_core=per_core,
            compute_config=compute,
        )

        def cb(index, dtype, page, pages, h=None):
            fmt = (
                ttnn.CBFormatDescriptor(index, dtype, page, ttnn.TileDescriptor(ttnn.Tile([h, 32])))
                if h
                else ttnn.CBFormatDescriptor(index, dtype, page)
            )
            return ttnn.CBDescriptor(total_size=page * pages, core_ranges=cs, format_descriptors=[fmt])

        out_dtype = ttnn.bfloat16 if out_bf16 else ttnn.float32
        out_page = th * 32 * (2 if out_bf16 else 4)
        cbs = [
            cb(0, ttnn.bfloat16, th * 64, self.k_tiles, th),
            cb(1, self.weight.dtype, self.tile_bytes, p.slots * p.kb * p.w, 32),
            cb(16, out_dtype, out_page, 2 * p.w, th),
        ]
        if x_is_dram:
            cbs.append(cb(3, ttnn.bfloat16, th * 64, 1, th))
        sems = []
        if argmax or topk > 0:
            cbs.append(cb(4, ttnn.uint32, slot_bytes * n_workers, 1))
            cbs.append(cb(5, ttnn.uint32, slot_bytes, 1))
            sems.append(ttnn.SemaphoreDescriptor(id=0, core_ranges=cs, initial_value=0))
        return ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems)

    def argmax_only(self, x: ttnn.Tensor, ids: ttnn.Tensor, *, rows: int) -> ttnn.Tensor:
        """Compute softcapped logits in L1 and write per-row uint32 argmax into `ids` (zero logit DRAM write)."""
        if not 1 <= rows <= 32:
            raise ValueError(f"FastHead.argmax_only supports 1 <= rows <= 32, got {rows}")
        key = (rows, True, 0, False, False, False, str(x.memory_config()))
        self._progs.setdefault(key, CachedProgram()).run(
            [x, self.weight, self._dummy_out, ids, self._dummy_vals],
            lambda: self._build_program(
                x, self._dummy_out, ids, None, rows=rows, write_logits=False, out_bf16=False, pad_zero=False, topk=0
            ),
        )
        return ids

    def topk16(
        self,
        x: ttnn.Tensor,
        *,
        rows: int = 16,
        vals: ttnn.Tensor | None = None,
        ids: ttnn.Tensor | None = None,
    ) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """Compute softcapped BF16 logits in L1 and emit exact per-row global top-16 (vals, ids)
        directly from BRISC with zero 13 MB logit DRAM write and zero device_chunked_topk.

        Returns:
            vals: [1, 1, 1, rows * 16] ROW_MAJOR BF16 (descending per row)
            ids:  [1, 1, 1, rows * 16] ROW_MAJOR uint32 (vocab indices)
        """
        if not 1 <= rows <= 32:
            raise ValueError(f"FastHead.topk16 supports 1 <= rows <= 32, got {rows}")
        if vals is None:
            vals = ttnn.empty(
                [1, 1, 1, rows * 16], dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM
            )
        if ids is None:
            ids = ttnn.empty(
                [1, 1, 1, rows * 16], dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM
            )
        key = (rows, False, 16, False, True, False, str(x.memory_config()))
        self._progs.setdefault(key, CachedProgram()).run(
            [x, self.weight, self._dummy_out, ids, vals],
            lambda: self._build_program(
                x, self._dummy_out, ids, vals, rows=rows, write_logits=False, out_bf16=True, pad_zero=False, topk=16
            ),
        )
        return vals, ids

    def logits(
        self,
        x: ttnn.Tensor,
        *,
        rows: int | None = None,
        out_dtype=ttnn.bfloat16,
        pad_zero: bool = True,
        ids: ttnn.Tensor | None = None,
        out: ttnn.Tensor | None = None,
    ) -> ttnn.Tensor:
        """Stream softcapped logits [1, 1, out_rows, V_pad] to DRAM (BF16 or FP32) + optional argmax (FP32)."""
        x_rows = int(x.shape[-2])
        rows = int(rows if rows is not None else x_rows)
        out_bf16 = out_dtype == ttnn.bfloat16
        if ids is not None and out_bf16:
            raise ValueError("FastHead: combined logits + argmax requires out_dtype=ttnn.float32")
        do_pad_zero = bool(pad_zero and out_bf16 and rows <= 16)
        if out is None:
            out_rows = x_rows if do_pad_zero else rows
            out = ttnn.empty(
                [1, 1, out_rows, self.padded_vocab],
                dtype=out_dtype,
                layout=ttnn.TILE_LAYOUT,
                device=self.device,
                memory_config=DRAM,
            )
        tensors = [x, self.weight, out] + ([ids] if ids is not None else [self._dummy_ids]) + [self._dummy_vals]
        key = (rows, ids is not None, 0, True, out_bf16, do_pad_zero, str(x.memory_config()))
        self._progs.setdefault(key, CachedProgram()).run(
            tensors,
            lambda: self._build_program(
                x, out, ids, None, rows=rows, write_logits=True, out_bf16=out_bf16, pad_zero=do_pad_zero, topk=0
            ),
        )
        return out
