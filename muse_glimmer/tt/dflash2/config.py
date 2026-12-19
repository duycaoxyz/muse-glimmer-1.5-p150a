# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Configuration for the Muse Glimmer 1.5 native DFlash2 assistant."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DFlash2Config:
    block_size: int = 16
    mask_token_id: int = 201818
    target_layer_ids: tuple[int, ...] = (1, 13, 25, 37, 49)
    hidden_size: int = 6656
    intermediate_size: int = 19968
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    num_hidden_layers: int = 5
    rms_norm_eps: float = 1e-5
    hidden_act: str = "silu"
    max_position_embeddings: int = 1048576
    rope_theta: float = 500000.0
    rope_type: str = "default"
    sliding_window: int = 2048
    vocab_size: int = 202048
    conv_kernel_size: int = 2
    conv_group_size: int = 16
    selector_rank: int = 256
    selector_top_k: int = 16
    output_multiplier: float = 0.19611613513818404
    final_logit_softcapping: float = 20.0

    @classmethod
    def from_hf_path(cls, path: str | Path, *, target_args=None) -> "DFlash2Config":
        raw = json.loads(Path(path, "config.json").read_text(encoding="utf-8"))
        dflash = raw.get("dflash_config") or {}
        rope = raw.get("rope_parameters") or {}
        if not dflash and raw.get("architectures") != ["DFlash2DraftModel"]:
            raise ValueError(
                f"Expected DFlash2DraftModel config with dflash_config, got architectures={raw.get('architectures')!r}"
            )
        output_multiplier = (
            float(target_args.output_multiplier)
            if target_args is not None
            else float(raw.get("output_multiplier", 0.19611613513818404))
        )
        softcap = (
            float(target_args.final_logit_softcapping)
            if target_args is not None
            else float(raw.get("final_logit_softcapping", 20.0))
        )
        return cls(
            block_size=int(dflash.get("block_size", raw.get("block_size", 16))),
            mask_token_id=int(dflash.get("mask_token_id", raw.get("mask_token_id", 201818))),
            target_layer_ids=tuple(int(i) for i in dflash.get("target_layer_ids", raw.get("target_layer_ids", [1, 13, 25, 37, 49]))),
            hidden_size=int(raw["hidden_size"]),
            intermediate_size=int(raw["intermediate_size"]),
            num_attention_heads=int(raw["num_attention_heads"]),
            num_key_value_heads=int(raw["num_key_value_heads"]),
            head_dim=int(raw["head_dim"]),
            num_hidden_layers=int(raw["num_hidden_layers"]),
            rms_norm_eps=float(raw["rms_norm_eps"]),
            hidden_act=str(raw.get("hidden_act", "silu")),
            max_position_embeddings=int(raw.get("max_position_embeddings", 1048576)),
            rope_theta=float(rope.get("rope_theta", raw.get("rope_theta", 500000.0))),
            rope_type=str(rope.get("rope_type", "default")),
            sliding_window=int(raw.get("sliding_window", 2048)),
            vocab_size=int(raw.get("vocab_size", 202048)),
            conv_kernel_size=int(dflash.get("conv_kernel_size", 2)),
            conv_group_size=int(dflash.get("conv_group_size", 16)),
            selector_rank=int(dflash.get("selector_rank", 256)),
            selector_top_k=int(dflash.get("selector_top_k", 16)),
            output_multiplier=output_multiplier,
            final_logit_softcapping=softcap,
        )

    @property
    def num_aux_layers(self) -> int:
        return len(self.target_layer_ids)

    @property
    def fc_in_features(self) -> int:
        return self.num_aux_layers * self.hidden_size
