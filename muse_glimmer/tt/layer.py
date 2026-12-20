# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Muse Glimmer dense decoder layer."""

import ttnn

from muse_glimmer.tt.attention import MuseGlimmerAttention, MuseGlimmerAttentionConfig
from muse_glimmer.tt.fast import FastRMSNormOp
from muse_glimmer.tt.rms_norm import RMSNorm
from muse_glimmer.tt.shared_mlp import SharedMLP
from muse_glimmer.utils.substate import substate


class MuseGlimmerDecoderLayer:
    def __init__(
        self,
        device,
        hf_config,
        state_dict,
        layer_idx,
        attention_dtype,
        mlp_dtype,
        tensor_cache_path,
        mlp_cache_path,
        max_seq_len,
        create_kv_cache=False,
        kv_cache_dtype=ttnn.bfloat16,
        mlp_down_dtype=None,
        mlp_down_cache_path=None,
        attn_cache_path=None,
        stream_decode: bool = True,
        swa_ring_buffer: bool = True,
        tree_verify: bool = False,
    ):
        layer_state = substate(state_dict, f"model.language_model.layers.{layer_idx}")

        def norm(name, eps):
            cache = f"{tensor_cache_path}/layer_{layer_idx}/{name}" if tensor_cache_path else None
            return RMSNorm(
                device,
                hf_config.hidden_size,
                substate(layer_state, name),
                eps,
                cache,
                centered=True,
            )

        self.input_layernorm = norm("input_layernorm", hf_config.rms_norm_eps)
        self.post_attention_layernorm = norm("post_attention_layernorm", hf_config.post_norm_eps)
        self.pre_feedforward_layernorm = norm("pre_feedforward_layernorm", hf_config.rms_norm_eps)
        self.post_feedforward_layernorm = norm("post_feedforward_layernorm", hf_config.post_norm_eps)

        attn_cache_root = attn_cache_path or tensor_cache_path
        attention_cache = f"{attn_cache_root}/layer_{layer_idx}/self_attn" if attn_cache_root else None
        self.self_attn = MuseGlimmerAttention(
            device,
            MuseGlimmerAttentionConfig(hf_config, layer_idx),
            substate(layer_state, "self_attn"),
            attention_cache,
            max_seq_len,
            create_kv_cache,
            kv_cache_dtype,
            attention_dtype,
            stream_decode=stream_decode,
            swa_ring_buffer=swa_ring_buffer,
            tree_verify=tree_verify,
        )
        mlp_cache = f"{mlp_cache_path}/layer_{layer_idx}/mlp" if mlp_cache_path else None
        down_cache = f"{mlp_down_cache_path}/layer_{layer_idx}/mlp" if mlp_down_cache_path else mlp_cache
        self.mlp = SharedMLP(
            device,
            substate(layer_state, "mlp"),
            mlp_dtype,
            mlp_cache,
            down_dtype=mlp_down_dtype,
            down_cache_path=down_cache,
            stream_decode=stream_decode,
            hidden_size=hf_config.hidden_size,
            intermediate_size=hf_config.intermediate_size,
        )
        self.fast_post_attn_norm_add_pre_mlp = None
        self.fast_post_mlp_norm_add_next = None
        if stream_decode and hf_config.hidden_size % 32 == 0:
            self.fast_post_attn_norm_add_pre_mlp = FastRMSNormOp(
                device,
                hf_config.hidden_size,
                hf_config.post_norm_eps,
                hf_config.rms_norm_eps,
                fused=True,
            )
            self.fast_post_mlp_norm_add_next = FastRMSNormOp(
                device,
                hf_config.hidden_size,
                hf_config.post_norm_eps,
                hf_config.rms_norm_eps,
                fused=True,
            )

    def forward_fused_decode(
        self,
        hidden_states,
        normalized_in,
        rope_mats,
        next_norm_weight,
        *,
        kv_cache=None,
        packed=None,
    ):
        """Decode fast path: fuses (post_attn_norm + add + pre_mlp_norm) and (post_mlp_norm + add + next_norm)."""
        attention = self.self_attn(
            normalized_in,
            rope_mats,
            is_decode=True,
            kv_cache=kv_cache,
            packed=packed,
        )
        normalized_in.deallocate(True)

        residual_mid, normalized_mlp = self.fast_post_attn_norm_add_pre_mlp(
            attention,
            self.post_attention_layernorm.weight,
            x=hidden_states,
            w2=self.pre_feedforward_layernorm.weight,
        )
        hidden_states.deallocate(True)
        attention.deallocate(True)

        decode_rows = int(packed["real_p"]) if (packed is not None and "real_p" in packed) else None
        feed_forward = self.mlp(normalized_mlp, decode_rows=decode_rows)
        normalized_mlp.deallocate(True)

        hidden_out, next_normalized = self.fast_post_mlp_norm_add_next(
            feed_forward,
            self.post_feedforward_layernorm.weight,
            x=residual_mid,
            w2=next_norm_weight,
        )
        residual_mid.deallocate(True)
        feed_forward.deallocate(True)
        return hidden_out, next_normalized

    def __call__(self, hidden_states, rope_mats, *, kv_cache=None, is_decode=False, packed=None):
        residual = hidden_states
        normalized = self.input_layernorm.forward(hidden_states)
        attention = self.self_attn(
            normalized,
            rope_mats,
            is_decode=is_decode,
            kv_cache=kv_cache,
            packed=packed,
        )
        normalized.deallocate(True)
        attention = self.post_attention_layernorm.forward(attention)
        hidden_states = ttnn.add(residual, attention)
        residual.deallocate(True)
        attention.deallocate(True)

        residual = hidden_states
        normalized = self.pre_feedforward_layernorm.forward(hidden_states)
        decode_rows = int(packed["real_p"]) if (is_decode and packed is not None and "real_p" in packed) else None
        feed_forward = self.mlp(normalized, decode_rows=decode_rows)
        normalized.deallocate(True)
        feed_forward = self.post_feedforward_layernorm.forward(feed_forward)
        hidden_states = ttnn.add(residual, feed_forward)
        residual.deallocate(True)
        feed_forward.deallocate(True)
        return hidden_states
