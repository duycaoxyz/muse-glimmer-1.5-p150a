# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Batch-1, single-device native DFlash2 drafter for Muse Glimmer 1.5.

Combines five target hidden-state taps, grouped dynamic causal convolutions
before and after both attention and MLP, non-causal sliding-window attention
over cached committed anchors + noise block, target LM head with logit scaling
and softcapping, chunked on-device top-k, and host-side bigram candidate
selection.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os

import torch
import ttnn

from muse_glimmer.tt.attention.operations import (
    apply_per_head_norm,
    apply_rope,
    concat_heads,
    split_qkv_heads_decode,
    split_qkv_heads_prefill,
)

from muse_glimmer.tt.fast import FastDFlashAttnPrepKvOp, FastDFlashSdpaOp, FastRMSNormOp
from muse_glimmer.tt.matmul_config import decode_1d_program_config

from .config import DFlash2Config
from .fixed_kv_update import fixed_kv_update
from .selector import HostCandidateSelector
from .topk import TOPK_PER_CHUNK, device_chunked_topk, merge_chunked_topk, vocab_chunk_ranges
from .weights import DFlash2Weights, load_dflash2_weights


@dataclass
class DFlash2AnchorCache:
    """Per-layer K/V for committed target-token anchors."""

    k: list[ttnn.Tensor | None] = field(default_factory=list)
    v: list[ttnn.Tensor | None] = field(default_factory=list)
    length: int = 0
    physical_length: int = 0
    chunks: list[tuple[int, int]] = field(default_factory=list)

    @property
    def cached_length(self):
        return sum(logical for logical, _ in self.chunks)

    @property
    def start_position(self):
        return self.length - self.cached_length


class DFlash2Drafter:
    """Muse Glimmer 1.5's five-layer, single-device DFlash2 block-diffusion drafter."""

    _SEQ_PAD_MULTIPLE = 64

    def __init__(
        self,
        mesh_device,
        config: DFlash2Config,
        cache_dir: str | None = None,
        attention_dtype=ttnn.bfloat8_b,
        mlp_dtype=ttnn.bfloat4_b,
        fc_dtype=ttnn.bfloat8_b,
        *,
        safetensors_dir: str | None = None,
        target_lm_head,
        target_fast_head=None,
        stream_decode: bool = True,
    ):
        if mesh_device.get_num_devices() != 1:
            raise ValueError("Muse Glimmer DFlash2 supports one device only")
        self.mesh_device = mesh_device
        self.config = config
        # DFlash2 hidden states carry large outlier channels; HiFi2 + fp32 dest
        # accumulation prevents 5-layer PCC collapse.
        self._ck = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        self._ck_mlp = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        self._norm_ck = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        self.weights: DFlash2Weights = load_dflash2_weights(
            mesh_device=mesh_device,
            config=config,
            cache_dir=cache_dir,
            attention_dtype=attention_dtype,
            mlp_dtype=mlp_dtype,
            fc_dtype=fc_dtype,
            safetensors_dir=safetensors_dir,
            proj_cfg=self._ck,
            stream_decode=stream_decode,
        )
        self.selector = HostCandidateSelector.from_checkpoint(safetensors_dir)
        self.target_lm_head = target_lm_head
        self.target_fast_head = target_fast_head
        self._q_sharded_mem_cache = {}
        self.topk_chunks = vocab_chunk_ranges(config.vocab_size)
        self.topk_offsets = [start for start, _ in self.topk_chunks]
        self.topk_total_width = len(self.topk_chunks) * TOPK_PER_CHUNK
        if stream_decode and config.hidden_size % 32 == 0:
            self.fast_norm = FastRMSNormOp(
                mesh_device,
                config.hidden_size,
                config.rms_norm_eps,
                fused=0,
                math_fidelity=ttnn.MathFidelity.HiFi4,
            )
            self.fast_add_norm = FastRMSNormOp(
                mesh_device,
                config.hidden_size,
                config.rms_norm_eps,
                config.rms_norm_eps,
                fused=2,
                math_fidelity=ttnn.MathFidelity.HiFi4,
            )
        else:
            self.fast_norm = None
            self.fast_add_norm = None
        self._stream_decode = bool(stream_decode)
        self._fast_dflash_prep: dict[tuple, FastDFlashAttnPrepKvOp] = {}
        self._fast_dflash_sdpa: dict[tuple, FastDFlashSdpaOp] = {}

    def supports_fast_dflash_attn(self) -> bool:
        cfg = self.config
        return bool(
            self._stream_decode
            and cfg.head_dim % 64 == 0
            and cfg.num_attention_heads % cfg.num_key_value_heads == 0
        )

    def _get_fast_prep(self, capacity: int, block: int, *, kv_only: bool, has_rope: bool) -> FastDFlashAttnPrepKvOp:
        key = (int(capacity), int(block), bool(kv_only), bool(has_rope))
        op = self._fast_dflash_prep.get(key)
        if op is None:
            cfg = self.config
            op = FastDFlashAttnPrepKvOp(
                self.mesh_device,
                num_q_heads=cfg.num_attention_heads,
                num_kv_heads=cfg.num_key_value_heads,
                head_dim=cfg.head_dim,
                capacity=int(capacity),
                eps=cfg.rms_norm_eps,
                block=int(block),
                kv_only=bool(kv_only),
                has_rope=bool(has_rope),
            )
            self._fast_dflash_prep[key] = op
        return op

    def _get_fast_sdpa(self, capacity: int, block: int) -> FastDFlashSdpaOp:
        key = (int(capacity), int(block))
        op = self._fast_dflash_sdpa.get(key)
        if op is None:
            cfg = self.config
            op = FastDFlashSdpaOp(
                self.mesh_device,
                num_q_heads=cfg.num_attention_heads,
                num_kv_heads=cfg.num_key_value_heads,
                head_dim=cfg.head_dim,
                capacity=int(capacity),
                block=int(block),
            )
            self._fast_dflash_sdpa[key] = op
        return op

    @staticmethod
    def _linear(x, w, kcfg, memory_config=ttnn.DRAM_MEMORY_CONFIG):
        pc = (
            decode_1d_program_config(w.device(), int(w.shape[-2]), int(w.shape[-1]), in0_block_w=4)
            if int(x.shape[2]) == ttnn.TILE_SIZE
            else None
        )
        return ttnn.linear(x, w, program_config=pc, memory_config=memory_config, compute_kernel_config=kcfg)

    def _head_weight(self):
        if self.target_lm_head is None:
            raise RuntimeError("target_lm_head is required by the native Muse Glimmer DFlash2 assistant")
        return self.target_lm_head

    def _apply_logit_scaling_and_softcap(self, logits: ttnn.Tensor) -> ttnn.Tensor:
        cfg = self.config
        softcap = float(cfg.final_logit_softcapping)
        if softcap > 0.0:
            x = ttnn.mul(logits, float(cfg.output_multiplier) / softcap)
            ttnn.deallocate(logits)
            t = ttnn.tanh(x, fast_and_approximate_mode=False)
            ttnn.deallocate(x)
            out = ttnn.mul(t, softcap)
            ttnn.deallocate(t)
            return out
        out = ttnn.mul(logits, float(cfg.output_multiplier))
        ttnn.deallocate(logits)
        return out

    @staticmethod
    def _pad_seq_to_tile(t, multiple=64):
        cur = int(t.shape[2])
        if cur % multiple == 0:
            return t, 0
        pad_amount = multiple - (cur % multiple)
        padded = ttnn.pad(t, [(0, 0), (0, 0), (0, pad_amount), (0, 0)], value=0.0)
        return padded, pad_amount

    @staticmethod
    def _pad_seq_to_length(t, length):
        cur = int(t.shape[2])
        if cur == length:
            return t
        if cur > length:
            raise ValueError(f"Cannot pad sequence from {cur} down to {length}")
        return ttnn.pad(t, [(0, 0), (0, 0), (0, length - cur), (0, 0)], value=0.0)

    def _build_physical_rope(self, cos, sin, chunks, real_noise, physical_noise, sk):
        def expand(table):
            pieces = []
            logical_offset = 0
            for logical_rows, physical_rows in chunks:
                piece = table[:, :, logical_offset : logical_offset + logical_rows, :]
                pieces.append(self._pad_seq_to_length(piece, physical_rows))
                logical_offset += logical_rows
            noise = table[:, :, logical_offset : logical_offset + real_noise, :]
            pieces.append(self._pad_seq_to_length(noise, physical_noise))
            physical = pieces[0] if len(pieces) == 1 else ttnn.concat(pieces, dim=2)
            return self._pad_seq_to_length(physical, sk)

        return expand(cos), expand(sin)

    def init_anchor_cache(self) -> DFlash2AnchorCache:
        cfg = self.config
        return DFlash2AnchorCache(
            k=[None] * cfg.num_hidden_layers,
            v=[None] * cfg.num_hidden_layers,
            length=0,
        )

    @staticmethod
    def clone_anchor_cache(cache: DFlash2AnchorCache) -> DFlash2AnchorCache:
        return DFlash2AnchorCache(
            k=[
                None if tensor is None else ttnn.clone(tensor, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                for tensor in cache.k
            ],
            v=[
                None if tensor is None else ttnn.clone(tensor, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                for tensor in cache.v
            ],
            length=cache.length,
            physical_length=cache.physical_length,
            chunks=list(cache.chunks),
        )

    @staticmethod
    def clear_anchor_cache(cache: DFlash2AnchorCache | None):
        if cache is None:
            return
        for tensor in cache.k + cache.v:
            if tensor is not None:
                ttnn.deallocate(tensor)
        cache.k = [None] * len(cache.k)
        cache.v = [None] * len(cache.v)
        cache.length = 0
        cache.physical_length = 0
        cache.chunks.clear()

    def rewind_anchor_cache(self, cache: DFlash2AnchorCache, target_len: int) -> bool:
        """Rewind a dynamic anchor cache to target_len in place if covered by retained chunks."""
        if target_len < 0 or target_len > cache.length:
            return False
        if target_len == cache.length:
            return True
        if target_len == 0:
            self.clear_anchor_cache(cache)
            return True
        if target_len < cache.start_position:
            return False
        keep_logical = target_len - cache.start_position
        if keep_logical == 0:
            self.clear_anchor_cache(cache)
            return False
        new_chunks: list[tuple[int, int]] = []
        new_phys = 0
        rem = keep_logical
        for logical_rows, physical_rows in cache.chunks:
            if rem <= 0:
                break
            if logical_rows <= rem:
                new_chunks.append((logical_rows, physical_rows))
                new_phys += physical_rows
                rem -= logical_rows
            else:
                new_chunks.append((rem, rem))
                new_phys += rem
                rem = 0
        if new_phys < cache.physical_length:
            for i in range(self.config.num_hidden_layers):
                if cache.k[i] is None:
                    continue
                k_view = ttnn.slice(
                    cache.k[i],
                    [0, 0, 0, 0],
                    [1, self.config.num_key_value_heads, new_phys, self.config.head_dim],
                )
                v_view = ttnn.slice(
                    cache.v[i],
                    [0, 0, 0, 0],
                    [1, self.config.num_key_value_heads, new_phys, self.config.head_dim],
                )
                new_k = ttnn.clone(k_view, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                new_v = ttnn.clone(v_view, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                ttnn.deallocate(cache.k[i])
                ttnn.deallocate(cache.v[i])
                cache.k[i], cache.v[i] = new_k, new_v
        cache.length = target_len
        cache.physical_length = new_phys
        cache.chunks = new_chunks
        return True

    def snapshot_anchor_cache_to_host(self, cache: DFlash2AnchorCache) -> dict:
        """Compact and copy the active sliding anchor cache (<= 2048 tokens) to host RAM."""
        layers_host = []
        for layer in range(self.config.num_hidden_layers):
            ck = self._compact_dynamic_cache(cache, cache.k[layer])
            cv = self._compact_dynamic_cache(cache, cache.v[layer])
            if ck is None or cv is None:
                layers_host.append(None)
            else:
                layers_host.append(
                    (ttnn.to_torch(ck).to(torch.bfloat16).contiguous(), ttnn.to_torch(cv).to(torch.bfloat16).contiguous())
                )
                ttnn.deallocate(ck)
                ttnn.deallocate(cv)
        return {
            "length": int(cache.length),
            "cached_length": int(cache.cached_length),
            "layers": layers_host,
        }

    def restore_anchor_cache_from_host(self, snap: dict) -> DFlash2AnchorCache:
        """Restore a compacted host-RAM DFlash2 anchor cache snapshot onto device DRAM."""
        k_list = []
        v_list = []
        cached_len = int(snap["cached_length"])
        for pair in snap["layers"]:
            if pair is None:
                k_list.append(None)
                v_list.append(None)
            else:
                kh, vh = pair
                k_list.append(
                    ttnn.from_torch(
                        kh,
                        device=self.mesh_device,
                        dtype=ttnn.bfloat16,
                        layout=ttnn.TILE_LAYOUT,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    )
                )
                v_list.append(
                    ttnn.from_torch(
                        vh,
                        device=self.mesh_device,
                        dtype=ttnn.bfloat16,
                        layout=ttnn.TILE_LAYOUT,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    )
                )
        chunks = [(cached_len, cached_len)] if cached_len > 0 else []
        return DFlash2AnchorCache(
            k=k_list,
            v=v_list,
            length=int(snap["length"]),
            physical_length=cached_len,
            chunks=chunks,
        )

    def _project_anchor_hidden(self, aux_hiddens_concat, *, decode_rows: int | None = None):
        cfg = self.config
        m_dim = int(aux_hiddens_concat.shape[2])
        if self.weights.stream_fc is not None:
            if m_dim <= ttnn.TILE_SIZE:
                rows = int(decode_rows) if decode_rows is not None else m_dim
                anchor_h = self.weights.stream_fc(aux_hiddens_concat, rows=rows, x_first=True)
            else:
                fc_w = self.weights.unstream_fc()
                anchor_h = self._linear(aux_hiddens_concat, fc_w, self._ck)
                fc_w.deallocate(True)
        else:
            anchor_h = self._linear(aux_hiddens_concat, self.weights.fc, self._ck)
        if self.fast_norm is not None and int(anchor_h.shape[2]) == ttnn.TILE_SIZE:
            normed = self.fast_norm(anchor_h, self.weights.hidden_norm)
        else:
            normed = ttnn.rms_norm(
                anchor_h,
                weight=self.weights.hidden_norm,
                epsilon=cfg.rms_norm_eps,
                compute_kernel_config=self._norm_ck,
            )
        ttnn.deallocate(anchor_h)
        return normed

    def _run_kv_proj(self, anchor_h, layer_w, *, decode_rows: int | None = None):
        m_dim = int(anchor_h.shape[2])
        if layer_w.stream_kv is not None:
            if m_dim <= ttnn.TILE_SIZE:
                rows = int(decode_rows) if decode_rows is not None else m_dim
                return layer_w.stream_kv(anchor_h, rows=rows, x_first=True)
            kv_w = layer_w.unstream_kv()
            kv = ttnn.linear(anchor_h, kv_w, memory_config=ttnn.DRAM_MEMORY_CONFIG, compute_kernel_config=self._ck)
            kv_w.deallocate(True)
            return kv
        return self._linear(anchor_h, layer_w.kv_proj, self._ck)

    def _run_qkv_proj(self, attn_in, layer_w, *, decode_rows: int, memory_config=ttnn.DRAM_MEMORY_CONFIG):
        if layer_w.stream_qkv is not None:
            if int(attn_in.shape[2]) <= ttnn.TILE_SIZE:
                out = layer_w.stream_qkv(attn_in, rows=decode_rows, x_first=True)
                if memory_config != ttnn.DRAM_MEMORY_CONFIG:
                    moved = ttnn.to_memory_config(out, memory_config)
                    ttnn.deallocate(out)
                    return moved
                return out
            qkv_w = layer_w.unstream_qkv()
            out = ttnn.linear(attn_in, qkv_w, memory_config=memory_config, compute_kernel_config=self._ck)
            qkv_w.deallocate(True)
            return out
        return self._linear(attn_in, layer_w.qkv_proj, self._ck, memory_config=memory_config)

    def _run_o_proj(self, attn_out, layer_w, *, decode_rows: int):
        if layer_w.stream_out is not None:
            if int(attn_out.shape[2]) <= ttnn.TILE_SIZE:
                return layer_w.stream_out(attn_out, rows=decode_rows, x_first=True)
            o_w = layer_w.unstream_out()
            out = ttnn.linear(attn_out, o_w, memory_config=ttnn.DRAM_MEMORY_CONFIG, compute_kernel_config=self._ck)
            o_w.deallocate(True)
            return out
        return self._linear(attn_out, layer_w.o_proj, self._ck, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def append_anchors(self, cache: DFlash2AnchorCache, aux_hiddens_concat):
        cfg = self.config
        eps = cfg.rms_norm_eps
        head_dim = cfg.head_dim
        num_kv_local = cfg.num_key_value_heads
        n_new = int(aux_hiddens_concat.shape[2])

        anchor_h = self._project_anchor_hidden(aux_hiddens_concat)
        n_physical = int(anchor_h.shape[2])

        for i in range(cfg.num_hidden_layers):
            layer_w = self.weights.layers[i]
            kv = self._run_kv_proj(anchor_h, layer_w)
            kv_width = num_kv_local * head_dim
            k = ttnn.slice(kv, [0, 0, 0, 0], [1, 1, n_physical, kv_width])
            v = ttnn.slice(kv, [0, 0, 0, kv_width], [1, 1, n_physical, 2 * kv_width])
            k = ttnn.reshape(k, (1, n_physical, num_kv_local, head_dim))
            v = ttnn.reshape(v, (1, n_physical, num_kv_local, head_dim))
            k = apply_per_head_norm(k, layer_w.k_norm, eps, with_scale=True)
            k = ttnn.transpose(k, 1, 2)
            v = ttnn.transpose(v, 1, 2)
            ttnn.deallocate(kv)
            if cache.k[i] is None:
                cache.k[i] = k
                cache.v[i] = v
            else:
                new_k = ttnn.concat([cache.k[i], k], dim=2)
                new_v = ttnn.concat([cache.v[i], v], dim=2)
                ttnn.deallocate(cache.k[i])
                ttnn.deallocate(cache.v[i])
                ttnn.deallocate(k)
                ttnn.deallocate(v)
                cache.k[i] = new_k
                cache.v[i] = new_v

        ttnn.deallocate(anchor_h)
        cache.length += n_new
        cache.physical_length += n_physical
        cache.chunks.append((n_new, n_physical))
        self._trim_anchor_cache(cache)

    def _trim_anchor_cache(self, cache: DFlash2AnchorCache):
        keep = self.config.sliding_window - 1
        remove_physical = 0
        while len(cache.chunks) > 1 and cache.cached_length - cache.chunks[0][0] >= keep:
            _, physical = cache.chunks.pop(0)
            remove_physical += physical
        if not remove_physical:
            return
        old_physical = cache.physical_length
        for i in range(self.config.num_hidden_layers):
            new_k_view = ttnn.slice(
                cache.k[i],
                [0, 0, remove_physical, 0],
                [1, self.config.num_key_value_heads, old_physical, self.config.head_dim],
            )
            new_v_view = ttnn.slice(
                cache.v[i],
                [0, 0, remove_physical, 0],
                [1, self.config.num_key_value_heads, old_physical, self.config.head_dim],
            )
            new_k = ttnn.clone(new_k_view, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            new_v = ttnn.clone(new_v_view, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(cache.k[i])
            ttnn.deallocate(cache.v[i])
            cache.k[i], cache.v[i] = new_k, new_v
        cache.physical_length -= remove_physical

    def _build_layout_mask(self, cache, real_block: int, block_padded: int, sk: int):
        mask = torch.full((1, 1, block_padded, sk), -1e9, dtype=torch.float32)
        physical_offset = 0
        absolute_offset = cache.start_position
        window = self.config.sliding_window
        for logical_rows, physical_rows in cache.chunks:
            key_positions = torch.arange(absolute_offset, absolute_offset + logical_rows)
            for query in range(real_block):
                query_position = cache.length + query
                allowed = (query_position - key_positions).abs() < window
                mask[:, :, query, physical_offset : physical_offset + logical_rows][..., allowed] = 0
            physical_offset += physical_rows
            absolute_offset += logical_rows
        mask[:, :, :, physical_offset : physical_offset + real_block] = 0
        return ttnn.from_torch(
            mask.to(torch.bfloat16),
            device=self.mesh_device,
            layout=ttnn.TILE_LAYOUT,
            dtype=ttnn.bfloat16,
        )

    def _decode_layer_forward(self, layer_idx, hidden, cache_k, cache_v, cos_full, sin_full, cos_q, sin_q, attn_mask):
        cfg = self.config
        layer_w = self.weights.layers[layer_idx]
        eps = cfg.rms_norm_eps
        head_dim = cfg.head_dim
        num_heads_local = cfg.num_attention_heads
        num_kv_local = cfg.num_key_value_heads
        block = int(hidden.shape[2])

        residual = hidden
        normed = ttnn.rms_norm(
            hidden, weight=layer_w.input_layernorm, epsilon=eps, compute_kernel_config=self._norm_ck
        )
        attn_in, attn_dyn = layer_w.attention_conv.prepare(normed)
        ttnn.deallocate(normed)

        qkv = self._run_qkv_proj(attn_in, layer_w, decode_rows=block, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(attn_in)

        q_width = num_heads_local * head_dim
        kv_width = num_kv_local * head_dim
        q = ttnn.slice(qkv, [0, 0, 0, 0], [1, 1, block, q_width])
        k_noise = ttnn.slice(qkv, [0, 0, 0, q_width], [1, 1, block, q_width + kv_width])
        v_noise = ttnn.slice(qkv, [0, 0, 0, q_width + kv_width], [1, 1, block, q_width + 2 * kv_width])

        q = ttnn.reshape(q, (1, block, num_heads_local, head_dim))
        k_noise = ttnn.reshape(k_noise, (1, block, num_kv_local, head_dim))
        v_noise = ttnn.reshape(v_noise, (1, block, num_kv_local, head_dim))
        q = apply_per_head_norm(q, layer_w.q_norm, eps, with_scale=True)
        k_noise = apply_per_head_norm(k_noise, layer_w.k_norm, eps, with_scale=True)
        q = ttnn.transpose(q, 1, 2)
        k_noise = ttnn.transpose(k_noise, 1, 2)
        v_noise = ttnn.transpose(v_noise, 1, 2)
        ttnn.deallocate(qkv)
        q = ttnn.experimental.rotary_embedding(q, cos_q, sin_q, None)

        if cache_k is not None:
            k = ttnn.concat([cache_k, k_noise], dim=2)
            v = ttnn.concat([cache_v, v_noise], dim=2)
            ttnn.deallocate(k_noise)
            ttnn.deallocate(v_noise)
        else:
            k, v = k_noise, v_noise

        sk = int(cos_full.shape[2])
        cur_kv = int(k.shape[2])
        if cur_kv < sk:
            pad = sk - cur_kv
            k = ttnn.pad(k, [(0, 0), (0, 0), (0, pad), (0, 0)], value=0.0)
            v = ttnn.pad(v, [(0, 0), (0, 0), (0, pad), (0, 0)], value=0.0)
        k = ttnn.experimental.rotary_embedding(k, cos_full, sin_full, None)

        scale = head_dim**-0.5
        sdpa_out = ttnn.transformer.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, is_causal=False, scale=scale, compute_kernel_config=self._norm_ck
        )
        ttnn.deallocate(q)
        ttnn.deallocate(k)
        ttnn.deallocate(v)

        sdpa_out = ttnn.experimental.nlp_concat_heads(sdpa_out, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        attn_out = self._run_o_proj(sdpa_out, layer_w, decode_rows=block)
        ttnn.deallocate(sdpa_out)
        attn_conv_out = layer_w.attention_conv.finish(attn_out, attn_dyn)
        ttnn.deallocate(attn_out)
        ttnn.deallocate(attn_dyn)
        post_attn = ttnn.add(residual, attn_conv_out, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(residual)
        ttnn.deallocate(attn_conv_out)

        residual2 = post_attn
        mlp_norm = ttnn.rms_norm(
            residual2, weight=layer_w.post_attention_layernorm, epsilon=eps, compute_kernel_config=self._norm_ck
        )
        mlp_in, mlp_dyn = layer_w.mlp_conv.prepare(mlp_norm)
        ttnn.deallocate(mlp_norm)
        if layer_w.unstream_mlp_gate_up is not None:
            w_gate, w_up = layer_w.unstream_mlp_gate_up()
            gate = ttnn.linear(mlp_in, w_gate, memory_config=ttnn.DRAM_MEMORY_CONFIG, compute_kernel_config=self._ck_mlp)
            ttnn.deallocate(w_gate)
            up = ttnn.linear(mlp_in, w_up, memory_config=ttnn.DRAM_MEMORY_CONFIG, compute_kernel_config=self._ck_mlp)
            ttnn.deallocate(w_up)
            ttnn.deallocate(mlp_in)
            mlp_intermediate = ttnn.multiply(gate, up, input_tensor_a_activations=[ttnn.UnaryOpType.SILU])
            ttnn.deallocate(gate)
            ttnn.deallocate(up)
            w_down = layer_w.unstream_mlp_down()
            mlp_out = ttnn.linear(
                mlp_intermediate,
                w_down,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                compute_kernel_config=self._ck_mlp,
            )
            ttnn.deallocate(w_down)
        else:
            gate = ttnn.linear(
                mlp_in, layer_w.mlp_gate, memory_config=ttnn.DRAM_MEMORY_CONFIG, compute_kernel_config=self._ck_mlp
            )
            up = ttnn.linear(
                mlp_in, layer_w.mlp_up, memory_config=ttnn.DRAM_MEMORY_CONFIG, compute_kernel_config=self._ck_mlp
            )
            ttnn.deallocate(mlp_in)
            mlp_intermediate = ttnn.multiply(gate, up, input_tensor_a_activations=[ttnn.UnaryOpType.SILU])
            ttnn.deallocate(gate)
            ttnn.deallocate(up)
            mlp_out = ttnn.linear(
                mlp_intermediate,
                layer_w.mlp_down,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                compute_kernel_config=self._ck_mlp,
            )
        ttnn.deallocate(mlp_intermediate)
        mlp_conv_out = layer_w.mlp_conv.finish(mlp_out, mlp_dyn)
        ttnn.deallocate(mlp_out)
        ttnn.deallocate(mlp_dyn)
        out = ttnn.add(residual2, mlp_conv_out, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(residual2)
        ttnn.deallocate(mlp_conv_out)
        return out

    def decode_step(self, cache: DFlash2AnchorCache, noise_embeddings, cos_full, sin_full):
        """Eager PCC oracle. Returns (draft_hidden [1,1,L-1,H], draft_logits [1,1,L-1,V], hidden_proj [1,1,L-1,R])."""
        cfg = self.config
        eps = cfg.rms_norm_eps
        original_block_size = int(noise_embeddings.shape[2])
        noise, noise_pad = self._pad_seq_to_tile(noise_embeddings)
        noise = ttnn.to_layout(noise, ttnn.TILE_LAYOUT)
        block_padded = int(noise.shape[2])

        key_len = cache.physical_length + block_padded
        sk = ((key_len + self._SEQ_PAD_MULTIPLE - 1) // self._SEQ_PAD_MULTIPLE) * self._SEQ_PAD_MULTIPLE
        cos_full_p, sin_full_p = self._build_physical_rope(
            cos_full,
            sin_full,
            cache.chunks,
            original_block_size,
            block_padded,
            sk,
        )
        cos_q = cos_full_p[:, :, cache.physical_length : cache.physical_length + block_padded, :]
        sin_q = sin_full_p[:, :, cache.physical_length : cache.physical_length + block_padded, :]
        attn_mask = self._build_layout_mask(cache, original_block_size, block_padded, sk)

        hidden = noise
        for i in range(cfg.num_hidden_layers):
            hidden = self._decode_layer_forward(
                i, hidden, cache.k[i], cache.v[i], cos_full_p, sin_full_p, cos_q, sin_q, attn_mask
            )
        ttnn.deallocate(attn_mask)

        draft_hidden = ttnn.rms_norm(
            hidden, weight=self.weights.final_norm, epsilon=eps, compute_kernel_config=self._norm_ck
        )
        ttnn.deallocate(hidden)
        if noise_pad > 0:
            trimmed = draft_hidden[:, :, :original_block_size, :]
            ttnn.deallocate(draft_hidden)
            draft_hidden = trimmed
        draft_hidden_for_head = draft_hidden[:, :, 1:, :]
        if self.target_fast_head is not None:
            draft_logits = self.target_fast_head.logits(
                draft_hidden_for_head,
                rows=int(draft_hidden_for_head.shape[2]),
                out_dtype=ttnn.bfloat16,
                pad_zero=False,
            )
            if self.target_fast_head.padded_vocab != cfg.vocab_size:
                trimmed = ttnn.slice(
                    draft_logits,
                    [0, 0, 0, 0],
                    [1, 1, int(draft_logits.shape[2]), cfg.vocab_size],
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                ttnn.deallocate(draft_logits)
                draft_logits = trimmed
        else:
            raw_logits = ttnn.linear(
                draft_hidden_for_head,
                self._head_weight(),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                compute_kernel_config=self._ck,
            )
            draft_logits = self._apply_logit_scaling_and_softcap(raw_logits)
        hidden_proj = ttnn.linear(
            draft_hidden_for_head,
            self.weights.selector_hidden_proj,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self._ck,
        )
        ttnn.deallocate(draft_hidden)
        return draft_hidden_for_head, draft_logits, hidden_proj

    # Static-shape fixed-cache path for traced batch-1 AR decode.

    def alloc_fixed_anchor_caches(self, capacity: int):
        if capacity % 64:
            raise ValueError("DFlash2 fixed cache capacity must be a multiple of 64")
        shape = ttnn.Shape([1, self.config.num_key_value_heads, capacity, self.config.head_dim])

        def allocate():
            tensor = ttnn.allocate_tensor_on_device(
                shape,
                ttnn.bfloat16,
                ttnn.TILE_LAYOUT,
                self.mesh_device,
                ttnn.DRAM_MEMORY_CONFIG,
            )
            ttnn.fill(tensor, 0.0, output_tensor=tensor)
            return tensor

        return [(allocate(), allocate()) for _ in range(self.config.num_hidden_layers)]

    @staticmethod
    def _compact_dynamic_cache(cache: DFlash2AnchorCache, tensor):
        pieces = []
        physical_offset = 0
        for logical_rows, physical_rows in cache.chunks:
            pieces.append(
                ttnn.slice(
                    tensor,
                    [0, 0, physical_offset, 0],
                    [1, int(tensor.shape[1]), physical_offset + logical_rows, int(tensor.shape[3])],
                )
            )
            physical_offset += physical_rows
        if not pieces:
            return None
        return (
            ttnn.clone(pieces[0], memory_config=ttnn.DRAM_MEMORY_CONFIG)
            if len(pieces) == 1
            else ttnn.concat(pieces, dim=2)
        )

    def prepare_fixed_anchor_caches(
        self,
        dynamic_cache,
        fixed_caches,
        *,
        max_new_tokens: int,
        rope_cos=None,
        rope_sin=None,
    ):
        capacity = int(fixed_caches[0][0].shape[2])
        room = min(max_new_tokens, capacity - self.config.block_size)
        retain = max(0, min(dynamic_cache.cached_length, capacity - self.config.block_size - room))
        logical_start = dynamic_cache.cached_length - retain
        for layer, (fixed_k, fixed_v) in enumerate(fixed_caches):
            compact_k = self._compact_dynamic_cache(dynamic_cache, dynamic_cache.k[layer])
            compact_v = self._compact_dynamic_cache(dynamic_cache, dynamic_cache.v[layer])
            if retain:
                if logical_start:
                    k_view = ttnn.slice(
                        compact_k,
                        [0, 0, logical_start, 0],
                        [1, self.config.num_key_value_heads, logical_start + retain, self.config.head_dim],
                    )
                    v_view = ttnn.slice(
                        compact_v,
                        [0, 0, logical_start, 0],
                        [1, self.config.num_key_value_heads, logical_start + retain, self.config.head_dim],
                    )
                else:
                    k_view, v_view = compact_k, compact_v
                ttnn.fill_cache(fixed_k, k_view, batch_idx=0)
                ttnn.fill_cache(fixed_v, v_view, batch_idx=0)
                if rope_cos is not None and rope_sin is not None:
                    roped_fixed_k = apply_rope(fixed_k, rope_cos, rope_sin)
                    ttnn.copy(roped_fixed_k, fixed_k)
                    ttnn.deallocate(roped_fixed_k)
            if compact_k is not None:
                ttnn.deallocate(compact_k)
                ttnn.deallocate(compact_v)
        absolute_start = dynamic_cache.length - retain
        return retain, absolute_start

    def _q_sharded_mem(self, xqkv, qkv_dim):
        cfg = self.config
        key = (qkv_dim, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim)
        spec = self._q_sharded_mem_cache.get(key)
        if spec is None:
            probe = ttnn.slice(xqkv, [0, 0, 0, 0], [1, 1, 1, qkv_dim])
            qp, kp, vp = split_qkv_heads_decode(probe, cfg)
            spec = qp.memory_config()
            self._q_sharded_mem_cache[key] = spec
            for tensor in (probe, qp, kp, vp):
                ttnn.deallocate(tensor)
        return spec

    @staticmethod
    def _write_fixed_kv(k_cache, v_cache, k, v, write_idxs, q_sharded_mem, config):
        block = len(write_idxs)
        heads, head_dim = config.num_key_value_heads, config.head_dim
        k_bp = ttnn.permute(k, (0, 2, 1, 3), memory_config=ttnn.DRAM_MEMORY_CONFIG)
        v_bp = ttnn.permute(v, (0, 2, 1, 3), memory_config=ttnn.DRAM_MEMORY_CONFIG)
        k_view = ttnn.reshape(k_bp, (1, 1, block, heads, head_dim))
        v_view = ttnn.reshape(v_bp, (1, 1, block, heads, head_dim))
        for position in range(block):
            k_p = ttnn.reshape(
                ttnn.slice(k_view, [0, 0, position, 0, 0], [1, 1, position + 1, heads, head_dim]),
                (1, 1, heads, head_dim),
            )
            v_p = ttnn.reshape(
                ttnn.slice(v_view, [0, 0, position, 0, 0], [1, 1, position + 1, heads, head_dim]),
                (1, 1, heads, head_dim),
            )
            k_p = ttnn.to_memory_config(k_p, q_sharded_mem)
            v_p = ttnn.to_memory_config(v_p, q_sharded_mem)
            ttnn.experimental.paged_update_cache(k_cache, k_p, update_idxs_tensor=write_idxs[position])
            ttnn.experimental.paged_update_cache(v_cache, v_p, update_idxs_tensor=write_idxs[position])
            ttnn.deallocate(k_p)
            ttnn.deallocate(v_p)
        ttnn.deallocate(k_bp)
        ttnn.deallocate(v_bp)

    def fixed_propose_forward(
        self,
        noise,
        caches,
        write_idxs,
        cos_q,
        sin_q,
        fixed_cos,
        fixed_sin,
        attn_mask,
        *,
        valid_len=None,
        topk_vals_out=None,
        topk_ids_out=None,
    ):
        """Static-shape DFlash2 propose suitable for trace capture and replay.

        noise: [1, 1, 32, H] TILE BF16 (rows 0..15 valid, rows 16..31 zeros).
        Returns (topk_vals, topk_ids, hidden_proj [1,1,32,R]).
        """
        cfg = self.config
        block = cfg.block_size
        heads, kv_heads, head_dim = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        qkv_dim = (heads + 2 * kv_heads) * head_dim
        capacity = int(caches[0][0].shape[2])
        if int(noise.shape[2]) != 32:
            raise ValueError(f"fixed_propose_forward expects 32-row padded noise tile, got {noise.shape}")

        preroped_cache = fixed_cos is None or fixed_sin is None
        use_batched_kv = isinstance(write_idxs, ttnn.Tensor)
        use_fast_dflash_attn = bool(
            self.supports_fast_dflash_attn()
            and preroped_cache
            and use_batched_kv
            and valid_len is not None
            and capacity % 32 == 0
        )
        fast_prep = (
            self._get_fast_prep(capacity, block, kv_only=False, has_rope=True) if use_fast_dflash_attn else None
        )
        fast_sdpa = self._get_fast_sdpa(capacity, block) if use_fast_dflash_attn else None
        sdpa_pc = (
            None
            if use_fast_dflash_attn
            else ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=self.mesh_device.compute_with_storage_grid_size(),
                q_chunk_size=32,
                k_chunk_size=32,
                exp_approx_mode=False,
                max_cores_per_head_batch=16,
            )
        )
        use_fast_norm = self.fast_norm is not None and self.fast_add_norm is not None
        stream = ttnn.clone(noise, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        normed = self.fast_norm(stream, self.weights.layers[0].input_layernorm) if use_fast_norm else None
        for layer, (k_cache, v_cache) in enumerate(caches):
            weights = self.weights.layers[layer]
            residual = stream
            if not use_fast_norm:
                normed = ttnn.rms_norm(
                    stream,
                    weight=weights.input_layernorm,
                    epsilon=cfg.rms_norm_eps,
                    compute_kernel_config=self._norm_ck,
                )
            attn_in, attn_dyn = weights.attention_conv.prepare(normed)
            ttnn.deallocate(normed)

            if use_fast_dflash_attn:
                qkv = self._run_qkv_proj(attn_in, weights, decode_rows=block, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                ttnn.deallocate(attn_in)
                q = fast_prep(
                    qkv,
                    weights.k_norm,
                    k_cache,
                    v_cache,
                    write_idxs,
                    q_norm=weights.q_norm,
                    cos_q=cos_q,
                    sin_q=sin_q,
                )
                ttnn.deallocate(qkv)
                attn_out_pad = fast_sdpa(q, k_cache, v_cache, valid_len)
                ttnn.deallocate(q)
            else:
                qkv = self._run_qkv_proj(attn_in, weights, decode_rows=block, memory_config=ttnn.L1_MEMORY_CONFIG)
                ttnn.deallocate(attn_in)
                q_sharded_mem = None if use_batched_kv else self._q_sharded_mem(qkv, qkv_dim)
                q, k, v = split_qkv_heads_prefill(qkv, cfg, memory_config=ttnn.L1_MEMORY_CONFIG)
                ttnn.deallocate(qkv)
                q = ttnn.slice(q, [0, 0, 0, 0], [1, heads, block, head_dim])
                k = ttnn.slice(k, [0, 0, 0, 0], [1, kv_heads, block, head_dim])
                v = ttnn.slice(v, [0, 0, 0, 0], [1, kv_heads, block, head_dim])
                q = apply_per_head_norm(
                    q, weights.q_norm, cfg.rms_norm_eps, with_scale=True, memory_config=ttnn.L1_MEMORY_CONFIG
                )
                k = apply_per_head_norm(
                    k, weights.k_norm, cfg.rms_norm_eps, with_scale=True, memory_config=ttnn.L1_MEMORY_CONFIG
                )
                q = apply_rope(q, cos_q, sin_q, memory_config=ttnn.L1_MEMORY_CONFIG)
                if preroped_cache:
                    k = apply_rope(k, cos_q, sin_q, memory_config=ttnn.L1_MEMORY_CONFIG)
                q = ttnn.to_layout(q, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                q = ttnn.slice(q, [0, 0, 0, 0], [1, heads, block, head_dim])
                if use_batched_kv:
                    fixed_kv_update(k_cache, v_cache, k, v, write_idxs, block=block)
                else:
                    self._write_fixed_kv(k_cache, v_cache, k, v, write_idxs, q_sharded_mem, cfg)
                ttnn.deallocate(k)
                ttnn.deallocate(v)

                roped_k = k_cache if preroped_cache else apply_rope(k_cache, fixed_cos, fixed_sin)
                q_packed = ttnn.reshape(q, (1, 1, heads * block, head_dim))
                q_packed = ttnn.to_layout(q_packed, ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                ttnn.deallocate(q)

                default_parts = 4 if kv_heads >= 8 else (2 if kv_heads >= 2 else 1)
                env_parts = os.getenv("MUSE_DFLASH_SDPA_PARTS")
                num_parts = int(env_parts) if env_parts else default_parts
                if num_parts < 1 or kv_heads % num_parts != 0 or heads % num_parts != 0:
                    num_parts = default_parts
                if num_parts == 1:
                    sdpa = ttnn.transformer.scaled_dot_product_attention_decode(
                        q_packed,
                        roped_k,
                        v_cache,
                        is_causal=False,
                        attn_mask=attn_mask,
                        scale=head_dim**-0.5,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        program_config=sdpa_pc,
                    )
                else:
                    parts = []
                    heads_per_part = heads // num_parts
                    kv_per_part = kv_heads // num_parts
                    rows_per_part = heads_per_part * block
                    for part in range(num_parts):
                        row_start = part * rows_per_part
                        kv_start = part * kv_per_part
                        q_part = ttnn.slice(q_packed, [0, 0, row_start, 0], [1, 1, row_start + rows_per_part, head_dim])
                        k_part = ttnn.slice(roped_k, [0, kv_start, 0, 0], [1, kv_start + kv_per_part, capacity, head_dim])
                        v_part = ttnn.slice(v_cache, [0, kv_start, 0, 0], [1, kv_start + kv_per_part, capacity, head_dim])
                        mask_part = ttnn.slice(attn_mask, [0, 0, row_start, 0], [1, 1, row_start + rows_per_part, capacity])
                        parts.append(
                            ttnn.transformer.scaled_dot_product_attention_decode(
                                q_part,
                                k_part,
                                v_part,
                                is_causal=False,
                                attn_mask=mask_part,
                                scale=head_dim**-0.5,
                                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                program_config=sdpa_pc,
                            )
                        )
                        for tensor in (q_part, k_part, v_part, mask_part):
                            ttnn.deallocate(tensor)
                    sdpa = ttnn.concat(parts, dim=2)
                    for tensor in parts:
                        ttnn.deallocate(tensor)
                ttnn.deallocate(q_packed)
                if not preroped_cache:
                    ttnn.deallocate(roped_k)
                sdpa = ttnn.reshape(sdpa, (1, heads, block, head_dim))
                attn_out = concat_heads(sdpa, is_decode_mode=False, memory_config=ttnn.L1_MEMORY_CONFIG)
                ttnn.deallocate(sdpa)
                attn_out_pad = ttnn.pad(attn_out, [(0, 0), (0, 0), (0, 32 - block), (0, 0)], value=0.0)
                ttnn.deallocate(attn_out)
            attn_proj = self._run_o_proj(attn_out_pad, weights, decode_rows=block)
            ttnn.deallocate(attn_out_pad)
            attn_conv_out = weights.attention_conv.finish(attn_proj, attn_dyn)
            ttnn.deallocate(attn_proj)
            ttnn.deallocate(attn_dyn)
            if use_fast_norm:
                stream, mlp_norm = self.fast_add_norm(
                    attn_conv_out, x=residual, w2=weights.post_attention_layernorm
                )
                ttnn.deallocate(residual)
                ttnn.deallocate(attn_conv_out)
                residual = stream
            else:
                stream = ttnn.add(residual, attn_conv_out, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                ttnn.deallocate(residual)
                ttnn.deallocate(attn_conv_out)
                residual = stream
                mlp_norm = ttnn.rms_norm(
                    stream,
                    weight=weights.post_attention_layernorm,
                    epsilon=cfg.rms_norm_eps,
                    compute_kernel_config=self._norm_ck,
                )
            mlp_in, mlp_dyn = weights.mlp_conv.prepare(mlp_norm)
            ttnn.deallocate(mlp_norm)
            if weights.stream_mlp_gate_up is not None:
                intermediate = weights.stream_mlp_gate_up(mlp_in, rows=block, x_first=True)
                ttnn.deallocate(mlp_in)
                down = weights.stream_mlp_down(intermediate, rows=block, x_first=True)
                ttnn.deallocate(intermediate)
            else:
                gate = self._linear(mlp_in, weights.mlp_gate, self._ck_mlp)
                up = self._linear(mlp_in, weights.mlp_up, self._ck_mlp)
                ttnn.deallocate(mlp_in)
                intermediate = ttnn.multiply(gate, up, input_tensor_a_activations=[ttnn.UnaryOpType.SILU])
                ttnn.deallocate(gate)
                ttnn.deallocate(up)
                down = self._linear(intermediate, weights.mlp_down, self._ck_mlp)
                ttnn.deallocate(intermediate)
            down_conv = weights.mlp_conv.finish(down, mlp_dyn)
            ttnn.deallocate(down)
            ttnn.deallocate(mlp_dyn)
            if use_fast_norm:
                next_w = (
                    self.weights.layers[layer + 1].input_layernorm
                    if layer + 1 < len(caches)
                    else self.weights.final_norm
                )
                stream, normed = self.fast_add_norm(down_conv, x=residual, w2=next_w)
                ttnn.deallocate(residual)
                ttnn.deallocate(down_conv)
            else:
                stream = ttnn.add(residual, down_conv, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                ttnn.deallocate(residual)
                ttnn.deallocate(down_conv)

        if use_fast_norm:
            hidden = normed
            ttnn.deallocate(stream)
        else:
            hidden = ttnn.rms_norm(
                stream, weight=self.weights.final_norm, epsilon=cfg.rms_norm_eps, compute_kernel_config=self._norm_ck
            )
            ttnn.deallocate(stream)
        if self.target_fast_head is not None and cfg.selector_top_k <= 16 and block <= 16:
            topk_vals, topk_ids = self.target_fast_head.topk16(
                hidden, rows=block, vals=topk_vals_out, ids=topk_ids_out
            )
        elif self.target_fast_head is not None:
            logits = self.target_fast_head.logits(hidden, rows=block, out_dtype=ttnn.bfloat16, pad_zero=True)
            topk_vals, topk_ids, _ = device_chunked_topk(logits, cfg.vocab_size)
            ttnn.deallocate(logits)
        else:
            raw_logits = ttnn.linear(
                hidden,
                self._head_weight(),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                compute_kernel_config=self._ck,
            )
            logits = self._apply_logit_scaling_and_softcap(raw_logits)
            topk_vals, topk_ids, _ = device_chunked_topk(logits, cfg.vocab_size)
            ttnn.deallocate(logits)
        hidden_proj = ttnn.linear(
            hidden,
            self.weights.selector_hidden_proj,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self._ck,
        )
        ttnn.deallocate(hidden)
        return topk_vals, topk_ids, hidden_proj

    def _read_topk_and_proj(self, topk_vals_tt, topk_ids_tt, hidden_proj_tt):
        """Read compact top-k + hidden_proj tensors to host (supports both direct topk16 and chunked topk)."""
        block = self.config.block_size
        rows = slice(1, block)
        hp_host = ttnn.to_torch(hidden_proj_tt)[0, 0, rows]
        if tuple(topk_vals_tt.shape) == (1, 1, 1, block * 16):
            vals_host = ttnn.to_torch(topk_vals_tt).reshape(block, 16)[rows].float()
            ids_host = ttnn.to_torch(topk_ids_tt).reshape(block, 16)[rows].to(torch.int64)
            k = self.config.selector_top_k
            return vals_host[:, :k], ids_host[:, :k], hp_host
        # Legacy chunked top-k path: read BF16 before UINT16 to avoid Blackhole readback stall.
        vals_host = ttnn.to_torch(topk_vals_tt)[0, 0, rows]
        ids_host = ttnn.to_torch(topk_ids_tt)[0, 0, rows]
        scores, candidates = merge_chunked_topk(
            vals_host,
            ids_host,
            self.topk_offsets,
            vocab_size=self.config.vocab_size,
            k=self.config.selector_top_k,
        )
        return scores, candidates, hp_host

    def select_draft_tokens(self, topk_vals_tt, topk_ids_tt, hidden_proj_tt, anchor_id: int) -> list[int]:
        """Read tiny top-k + hidden_proj buffers to host and run bigram CandidateSelector."""
        scores, candidates, hp_host = self._read_topk_and_proj(topk_vals_tt, topk_ids_tt, hidden_proj_tt)
        return self.selector.select(scores, candidates, hp_host, anchor_id)

    def select_draft_tree(
        self,
        topk_vals_tt,
        topk_ids_tt,
        hidden_proj_tt,
        anchor_id: int,
        *,
        temp: float = 1.5,
        tree_size: int = 32,
    ) -> tuple[list[int], list[int], list[int]]:
        """Read tiny top-k + hidden_proj buffers and build a 32-node speculative verification tree."""
        scores, candidates, hp_host = self._read_topk_and_proj(topk_vals_tt, topk_ids_tt, hidden_proj_tt)
        return self.selector.build_tree(scores, candidates, hp_host, anchor_id, temp=temp, tree_size=tree_size)

    def fixed_append_forward(self, caches, aux_concat, write_idxs, *, cos_a=None, sin_a=None, block: int | None = None):
        """Project and append accepted target taps into fixed caches (supports 16-row linear or 32-row tree)."""
        cfg = self.config
        n_rows = int(block) if block is not None else cfg.block_size
        capacity = int(caches[0][0].shape[2])
        anchor_h = self._project_anchor_hidden(aux_concat, decode_rows=n_rows)
        q_sharded_mem = None
        use_batched_kv = isinstance(write_idxs, ttnn.Tensor)
        has_rope = cos_a is not None and sin_a is not None
        use_fast_kv_prep = bool(
            self.supports_fast_dflash_attn()
            and use_batched_kv
            and int(anchor_h.shape[2]) == 32
            and capacity % 32 == 0
        )
        fast_kv_prep = (
            self._get_fast_prep(capacity, n_rows, kv_only=True, has_rope=has_rope) if use_fast_kv_prep else None
        )
        for layer, (k_cache, v_cache) in enumerate(caches):
            weights = self.weights.layers[layer]
            kv = self._run_kv_proj(anchor_h, weights, decode_rows=n_rows)
            if use_fast_kv_prep:
                fast_kv_prep(kv, weights.k_norm, k_cache, v_cache, write_idxs, cos_q=cos_a, sin_q=sin_a)
                ttnn.deallocate(kv)
                continue
            kv_width = cfg.num_key_value_heads * cfg.head_dim
            k = ttnn.slice(kv, [0, 0, 0, 0], [1, 1, n_rows, kv_width])
            v = ttnn.slice(kv, [0, 0, 0, kv_width], [1, 1, n_rows, 2 * kv_width])
            k = ttnn.reshape(k, (1, n_rows, cfg.num_key_value_heads, cfg.head_dim))
            v = ttnn.reshape(v, (1, n_rows, cfg.num_key_value_heads, cfg.head_dim))
            k = apply_per_head_norm(k, weights.k_norm, cfg.rms_norm_eps, with_scale=True)
            k = ttnn.transpose(k, 1, 2)
            v = ttnn.transpose(v, 1, 2)
            if has_rope:
                k = apply_rope(k, cos_a, sin_a)
            ttnn.deallocate(kv)
            if use_batched_kv:
                fixed_kv_update(k_cache, v_cache, k, v, write_idxs, block=n_rows)
            else:
                if q_sharded_mem is None:
                    q_sharded_mem = next(iter(self._q_sharded_mem_cache.values()))
                self._write_fixed_kv(k_cache, v_cache, k, v, write_idxs, q_sharded_mem, cfg)
            ttnn.deallocate(k)
            ttnn.deallocate(v)
        ttnn.deallocate(anchor_h)
