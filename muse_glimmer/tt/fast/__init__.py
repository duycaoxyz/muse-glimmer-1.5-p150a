# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Standalone Blackhole p150a DRAM-streaming decode kernels for Muse-Glimmer-1.5-30B."""

from .attn_prep import FastAttnPrepOp
from .attn_prep_kv import FastAttnPrepKvOp
from .common import CachedProgram, TILE_BYTES, plan_noc0_workers, row_ranges, stream_workers
from .concat_gate import FastConcatGateOp
from .dflash_attn import FastDFlashAttnPrepKvOp, FastDFlashSdpaOp
from .verify_sdpa import FastVerifySdpaGateOp, build_linear_cand_mask, build_tree_cand_mask
from .decode_matmul import (
    PRESETS,
    Preset,
    StreamDecodeMatmul,
    choose_preset_for_shape,
    glu_weight,
    stream_columns,
    stream_layout,
    stream_weight_torch,
)
from .head import (
    HEAD_PRESET_BFP4,
    HEAD_PRESET_BFP8,
    FastHead,
    choose_head_preset,
    head_weight_from_state_dict,
    head_weight_torch,
    pad_vocab_for_stream,
)
from .prefill_glu import glu_matmul, prefill_glu_mlp
from .rms_norm import FastRMSNormOp
from .unstream import StreamUnstreamer

__all__ = [
    "CachedProgram",
    "FastAttnPrepKvOp",
    "FastAttnPrepOp",
    "FastConcatGateOp",
    "FastDFlashAttnPrepKvOp",
    "FastDFlashSdpaOp",
    "FastHead",
    "FastRMSNormOp",
    "HEAD_PRESET_BFP4",
    "HEAD_PRESET_BFP8",
    "PRESETS",
    "Preset",
    "StreamDecodeMatmul",
    "StreamUnstreamer",
    "TILE_BYTES",
    "choose_head_preset",
    "choose_preset_for_shape",
    "glu_matmul",
    "glu_weight",
    "head_weight_from_state_dict",
    "head_weight_torch",
    "pad_vocab_for_stream",
    "plan_noc0_workers",
    "prefill_glu_mlp",
    "row_ranges",
    "stream_columns",
    "stream_layout",
    "stream_weight_torch",
    "stream_workers",
]
