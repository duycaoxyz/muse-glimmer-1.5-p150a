# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Muse Glimmer target attention: causal prefill and packed verification."""

import math

import torch
import ttnn

from muse_glimmer.tt.fast import FastAttnPrepKvOp, FastAttnPrepOp, FastConcatGateOp, FastVerifySdpaGateOp

from .decode import packed_decode_forward
from .kv_cache import PAGE_BLOCK_SIZE, TREE_SCRATCH_PAGES, init_kv_cache, swa_ring_page_count
from .prefill import prefill_forward
from .weights import load_attention_weights


class MuseGlimmerAttentionConfig:
    def __init__(self, model_config, layer_idx):
        self.layer_type = model_config.layer_types[layer_idx]
        self.hidden_size = model_config.hidden_size
        self.num_attention_heads = model_config.num_attention_heads
        self.num_key_value_heads = model_config.num_key_value_heads
        self.head_dim = model_config.head_dim
        self.rms_norm_eps = model_config.rms_norm_eps
        self.is_sliding = self.layer_type == "sliding_attention"
        self.sliding_window = model_config.sliding_window if self.is_sliding else None
        self.has_rope = bool(model_config.layer_rope_theta[layer_idx])
        self.attention_scale = model_config.qk_scale_factor / math.sqrt(self.head_dim)


class MuseGlimmerAttention:
    def __init__(
        self,
        device,
        config,
        state_dict,
        tensor_cache_path=None,
        max_seq_len=2048,
        create_kv_cache=False,
        kv_cache_dtype=ttnn.bfloat16,
        weight_dtype=ttnn.bfloat8_b,
        *,
        stream_decode: bool = False,
        swa_ring_buffer: bool = True,
        tree_verify: bool = False,
    ):
        if device.get_num_devices() != 1:
            raise ValueError("Muse Glimmer attention supports one device only")
        self.device = device
        self.config = config
        self.config.device = device
        qkv_dim = (config.num_attention_heads + 2 * config.num_key_value_heads) * config.head_dim
        gate_dim = config.num_attention_heads * config.head_dim
        self.weights = load_attention_weights(
            device,
            state_dict,
            weight_dtype,
            tensor_cache_path,
            stream_decode=stream_decode,
            hidden_size=config.hidden_size,
            qkv_dim=qkv_dim,
            gate_dim=gate_dim,
        )
        self.ring_pages = (
            swa_ring_page_count(config.sliding_window, max_seq_len)
            if (swa_ring_buffer and config.is_sliding)
            else 0
        )
        total_pages = max_seq_len // PAGE_BLOCK_SIZE
        self.tree_verify = bool(tree_verify)
        self.tree_scratch_base = (self.ring_pages or total_pages) if self.tree_verify else 0
        self.kv_cache = (
            init_kv_cache(
                device,
                config,
                max_seq_len,
                kv_cache_dtype,
                num_pages=self.ring_pages or None,
                extra_pages=TREE_SCRATCH_PAGES if self.tree_verify else 0,
            )
            if create_kv_cache
            else None
        )
        page_ids = torch.arange(total_pages, dtype=torch.int32)
        if self.ring_pages > 0:
            page_ids = page_ids % self.ring_pages
        self.page_table = ttnn.from_torch(
            page_ids.reshape(1, -1),
            device=device,
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self.prefill_tail = None
        self.pending_tail = None
        if (
            stream_decode
            and self.weights.stream_wqkv_gate is not None
            and self.weights.stream_o_proj is not None
            and config.head_dim % 64 == 0
            and config.num_attention_heads <= 32
        ):
            self.fast_attn_prep = FastAttnPrepOp(
                device,
                num_q_heads=config.num_attention_heads,
                num_kv_heads=config.num_key_value_heads,
                head_dim=config.head_dim,
                eps=config.rms_norm_eps,
                has_rope=config.has_rope,
            )
            self.fast_attn_prep_kv = FastAttnPrepKvOp(
                device,
                num_q_heads=config.num_attention_heads,
                num_kv_heads=config.num_key_value_heads,
                head_dim=config.head_dim,
                eps=config.rms_norm_eps,
                has_rope=config.has_rope,
                ring_pages=self.ring_pages,
                scratch_base=self.tree_scratch_base,
            )
            self.fast_concat_gate = FastConcatGateOp(
                device,
                num_q_heads=config.num_attention_heads,
                head_dim=config.head_dim,
                qkv_dim=qkv_dim,
            )
            self.fast_verify_sdpa_gate = FastVerifySdpaGateOp(
                device,
                num_q_heads=config.num_attention_heads,
                num_kv_heads=config.num_key_value_heads,
                head_dim=config.head_dim,
                scale=config.attention_scale,
                ring_pages=self.ring_pages,
                sliding_window=config.sliding_window or 0,
            )
        else:
            self.fast_attn_prep = None
            self.fast_attn_prep_kv = None
            self.fast_concat_gate = None
            self.fast_verify_sdpa_gate = None

    def promote_tree_winner(self, kv_meta, kv_cache=None):
        cache = kv_cache or self.kv_cache
        if cache is None or self.fast_attn_prep_kv is None or not self.tree_verify:
            return
        k_cache, v_cache = cache
        self.fast_attn_prep_kv.promote_winner(k_cache, v_cache, kv_meta)

    def reset_prefill_state(self):
        for pair in (self.prefill_tail, self.pending_tail):
            if pair is not None:
                for tensor in pair:
                    ttnn.deallocate(tensor)
        self.prefill_tail = None
        self.pending_tail = None

    def commit_pending_tail(self, count):
        if self.pending_tail is None:
            return
        for tensor in self.pending_tail:
            ttnn.deallocate(tensor)
        self.pending_tail = None

    def __call__(self, hidden_states, rope_mats, *, is_decode, kv_cache=None, packed=None):
        cache = kv_cache or self.kv_cache
        cos, sin = rope_mats if rope_mats is not None else (None, None)
        if not is_decode:
            if packed is None:
                packed = {
                    "page_table": self.page_table,
                    "chunk_start": 0,
                    "logical_length": int(hidden_states.shape[2]),
                }
            pt = packed.get("swa_page_table", packed["page_table"]) if self.ring_pages > 0 else packed["page_table"]
            output, self.prefill_tail = prefill_forward(
                hidden_states,
                cos,
                sin,
                self.weights,
                cache,
                self.config,
                page_table=pt,
                chunk_start=packed["chunk_start"],
                logical_length=packed["logical_length"],
                previous_tail=self.prefill_tail,
                chunk_start_tensor=packed.get("chunk_start_tensor"),
                ring_pages=self.ring_pages,
            )
            return output
        if packed is None:
            raise ValueError("Muse Glimmer decode requires a packed verification block")
        rope_packed = packed.get("rope_packed", {}).get(self.config.layer_type)
        pt = packed.get("swa_page_table", packed["page_table"]) if self.ring_pages > 0 else packed["page_table"]
        b_meta = (
            packed.get("swa_batch_kv_meta", packed.get("batch_kv_meta"))
            if self.ring_pages > 0
            else packed.get("batch_kv_meta")
        )
        output, self.pending_tail = packed_decode_forward(
            hidden_states,
            cos,
            sin,
            self.weights,
            cache,
            self.config,
            self.device,
            packed["position_idx"],
            packed["cur_pos"],
            pt,
            packed["page_index"],
            packed["page_offset"],
            packed["p"],
            packed["real_p"],
            rope_packed,
            packed.get("retain_tail", False),
            ring_pages=self.ring_pages,
            fast_attn_prep=self.fast_attn_prep,
            fast_attn_prep_kv=self.fast_attn_prep_kv,
            fast_concat_gate=self.fast_concat_gate,
            fast_verify_sdpa_gate=self.fast_verify_sdpa_gate,
            tree_meta=packed.get("tree_meta"),
            packed_batch_meta=b_meta,
            cand_mask=packed.get("cand_mask"),
        )
        return output


__all__ = [
    "MuseGlimmerAttention",
    "MuseGlimmerAttentionConfig",
    "PAGE_BLOCK_SIZE",
    "TREE_SCRATCH_PAGES",
    "swa_ring_page_count",
]
