# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Batch-1, single-device Muse Glimmer 1.5 target model."""

import numpy as np
import torch
from loguru import logger

import ttnn
from muse_glimmer.tt.attention.kv_cache import PAGE_BLOCK_SIZE, swa_ring_page_count
from muse_glimmer.tt.fast import (
    FastHead,
    FastRMSNormOp,
    StreamUnstreamer,
    choose_head_preset,
    head_weight_from_state_dict,
)
from muse_glimmer.tt.layer import MuseGlimmerDecoderLayer
from muse_glimmer.tt.rms_norm import RMSNorm
from muse_glimmer.utils.general_utils import cached_tensor_placeholder, get_cache_file_name
from muse_glimmer.utils.substate import substate


def _default_rope_inv_freq(head_dim, theta):
    exponent = np.arange(0, head_dim, 2, dtype=np.float32) / np.float32(head_dim)
    return (1.0 / (np.float32(theta) ** exponent)).astype(np.float32, copy=False)


def _create_rope_cache_tensors(config, max_seq_len, layer_type):
    """Create RoPE cos/sin tables for rotary layer types (None for NoPE global layers)."""
    layer_idx = list(config.layer_types).index(layer_type)
    theta = float(config.layer_rope_theta[layer_idx])
    if theta == 0.0:
        return None
    positions = np.arange(max_seq_len, dtype=np.float32)
    frequencies = np.outer(positions, _default_rope_inv_freq(config.head_dim, theta))
    angles = np.concatenate((frequencies, frequencies), axis=-1).astype(np.float32, copy=False)
    return torch.from_numpy(np.cos(angles)[None].copy()), torch.from_numpy(np.sin(angles)[None].copy())


def create_rope_caches(device, config, max_seq_len):
    prefill = {}
    decode = {}
    for layer_type in dict.fromkeys(config.layer_types):
        pair = _create_rope_cache_tensors(config, max_seq_len, layer_type)
        if pair is None:
            continue
        cos, sin = pair
        prefill[layer_type] = (
            ttnn.from_torch(cos.unsqueeze(0), device=device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16),
            ttnn.from_torch(sin.unsqueeze(0), device=device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16),
        )
        decode[layer_type] = (
            ttnn.from_torch(cos.squeeze(0), device=device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16),
            ttnn.from_torch(sin.squeeze(0), device=device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16),
        )
    return prefill, decode


class MuseGlimmerModel:
    def __init__(
        self,
        device,
        hf_config,
        state_dict,
        attention_dtype=ttnn.bfloat8_b,
        mlp_dtype=ttnn.bfloat4_b,
        lm_head_dtype=ttnn.bfloat8_b,
        tensor_cache_path=None,
        mlp_cache_path=None,
        max_seq_len=2048,
        create_kv_cache=True,
        kv_cache_dtype=ttnn.bfloat16,
        global_kv_cache_dtype=None,
        mlp_bfp8_layers=None,
        mlp_down_bfp8_layers=None,
        stream_decode: bool = True,
        swa_ring_buffer: bool = True,
        tree_verify: bool = False,
    ):
        if device.get_num_devices() != 1:
            raise ValueError("Muse Glimmer supports one device only")
        self.device = device
        self.hf_config = hf_config
        self.hidden_size = hf_config.hidden_size
        self.vocab_size = hf_config.vocab_size
        self.output_multiplier = hf_config.output_multiplier
        self.final_logit_softcapping = hf_config.final_logit_softcapping
        self.embed_norm_eps = hf_config.rms_norm_eps
        self.max_seq_len = max_seq_len
        self.page_block_size = PAGE_BLOCK_SIZE
        self.stream_decode = bool(stream_decode)
        self.swa_ring_buffer = bool(swa_ring_buffer)
        self.tree_verify = bool(tree_verify)
        self._state_dict = state_dict
        self._embed_key = "model.language_model.embed_tokens.weight"
        self._embed_weight_cpu = None

        self.rope_caches, self.rope_caches_2d = create_rope_caches(device, hf_config, max_seq_len)
        total_pages = max_seq_len // self.page_block_size
        self.total_pages = total_pages
        # SDPA requires page_table stick width to be a multiple of 32 bytes (8 int32 entries).
        page_table_cols = ((total_pages + 7) // 8) * 8
        page_ids = (
            torch.arange(page_table_cols, dtype=torch.int32)
            .clamp(max=max(total_pages - 1, 0))
            .reshape(1, -1)
        )
        self.page_table = ttnn.from_torch(
            page_ids,
            device=device,
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self.swa_ring_pages = (
            swa_ring_page_count(hf_config.sliding_window, max_seq_len) if self.swa_ring_buffer else 0
        )
        self.global_tree_scratch_base = total_pages if self.tree_verify else 0
        self.swa_tree_scratch_base = (self.swa_ring_pages or total_pages) if self.tree_verify else 0
        if self.swa_ring_pages > 0:
            swa_page_ids = (page_ids % self.swa_ring_pages).to(torch.int32)
            self.swa_page_table = ttnn.from_torch(
                swa_page_ids,
                device=device,
                dtype=ttnn.int32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        else:
            self.swa_page_table = self.page_table

        self._chunk_start_tensor = ttnn.from_torch(
            torch.zeros(1, dtype=torch.int32),
            device=device,
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

        if not hasattr(state_dict, "get_tensor_rows"):
            self._embed_weight_cpu = state_dict[self._embed_key]

        lm_sfx = ""
        if hasattr(state_dict, "cache_tag_for"):
            lm_tag = state_dict.cache_tag_for("lm_head.weight")
            if lm_tag:
                lm_sfx = f".{lm_tag}"

        self.lm_head_preset = None
        self.fast_head = None
        self.unstream_lm_head = None
        if self.stream_decode:
            self.lm_head_preset = choose_head_preset(hf_config.hidden_size, hf_config.vocab_size, lm_head_dtype)
            lm_head_cache = get_cache_file_name(tensor_cache_path, f"lm_head.weight.{self.lm_head_preset.tag}{lm_sfx}")
            lm_head = cached_tensor_placeholder(lm_head_cache, lm_head_dtype, ttnn.TILE_LAYOUT)
            if lm_head is None:
                lm_head_src = state_dict
                lm_bfp4_reader = None
                if lm_head_dtype == ttnn.bfloat4_b and not lm_sfx:
                    model_dir = getattr(state_dict, "_model_path", None)
                    bfp4_head_file = (model_dir / "lm_head-bfp4-gptq.safetensors") if model_dir is not None else None
                    if bfp4_head_file is not None and bfp4_head_file.is_file():
                        from muse_glimmer.utils.lazy_state_dict import _ShardReader

                        lm_bfp4_reader = _ShardReader(bfp4_head_file)
                        lm_head_src = lm_bfp4_reader
                        logger.info(f"Loading BFP4-GPTQ lm_head from {bfp4_head_file.name}")
                try:
                    lm_head = head_weight_from_state_dict(
                        lm_head_src,
                        "lm_head.weight",
                        self.lm_head_preset,
                        hidden_size=hf_config.hidden_size,
                        vocab_size=hf_config.vocab_size,
                    )
                finally:
                    if lm_bfp4_reader is not None:
                        lm_bfp4_reader.close()
            self.lm_head_weight = ttnn.as_tensor(
                lm_head,
                device=device,
                dtype=lm_head_dtype,
                layout=ttnn.TILE_LAYOUT,
                cache_file_name=lm_head_cache,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            del lm_head
            self.fast_head = FastHead(
                device,
                self.lm_head_weight,
                self.lm_head_preset,
                vocab_size=hf_config.vocab_size,
                output_multiplier=hf_config.output_multiplier,
                logit_softcap=hf_config.final_logit_softcapping,
            )
            self.unstream_lm_head = StreamUnstreamer(device, self.lm_head_weight, self.lm_head_preset)
        else:
            lm_head_cache = get_cache_file_name(tensor_cache_path, "lm_head.weight")
            lm_head = cached_tensor_placeholder(lm_head_cache, lm_head_dtype, ttnn.TILE_LAYOUT)
            if lm_head is None:
                lm_head = state_dict["lm_head.weight"].transpose(0, 1).unsqueeze(0).unsqueeze(0)
            self.lm_head_weight = ttnn.as_tensor(
                lm_head,
                device=device,
                dtype=lm_head_dtype,
                layout=ttnn.TILE_LAYOUT,
                cache_file_name=lm_head_cache,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        resolved_global_kv_dtype = global_kv_cache_dtype if global_kv_cache_dtype is not None else kv_cache_dtype
        layer_count = hf_config.num_hidden_layers
        full_bfp8_set = set(mlp_bfp8_layers or ())
        down_bfp8_set = set(mlp_down_bfp8_layers or ()) | full_bfp8_set
        self.layers = []
        attn_cache_root = (
            (mlp_cache_path or tensor_cache_path) if attention_dtype == ttnn.bfloat4_b else tensor_cache_path
        )
        for layer_idx in range(layer_count):
            logger.info(f"Loading Muse Glimmer decoder layer {layer_idx + 1}/{layer_count}")
            is_sliding = hf_config.layer_types[layer_idx] == "sliding_attention"
            layer_kv_dtype = kv_cache_dtype if is_sliding else resolved_global_kv_dtype
            layer_mlp_dtype = ttnn.bfloat8_b if layer_idx in full_bfp8_set else mlp_dtype
            layer_mlp_cache = tensor_cache_path if layer_idx in full_bfp8_set else (mlp_cache_path or tensor_cache_path)
            layer_down_dtype = ttnn.bfloat8_b if layer_idx in down_bfp8_set else layer_mlp_dtype
            layer_down_cache = tensor_cache_path if layer_idx in down_bfp8_set else layer_mlp_cache
            self.layers.append(
                MuseGlimmerDecoderLayer(
                    device,
                    hf_config,
                    state_dict,
                    layer_idx,
                    attention_dtype,
                    layer_mlp_dtype,
                    tensor_cache_path,
                    layer_mlp_cache,
                    max_seq_len,
                    create_kv_cache,
                    layer_kv_dtype,
                    mlp_down_dtype=layer_down_dtype,
                    mlp_down_cache_path=layer_down_cache,
                    attn_cache_path=attn_cache_root,
                    stream_decode=self.stream_decode,
                    swa_ring_buffer=self.swa_ring_buffer,
                    tree_verify=self.tree_verify,
                )
            )
        self.tt_kv_cache = [layer.self_attn.kv_cache for layer in self.layers]

        norm_key = "model.language_model.norm"
        norm_cache = f"{tensor_cache_path}/final_norm" if tensor_cache_path else None
        self.norm = RMSNorm(
            device,
            hf_config.hidden_size,
            substate(state_dict, norm_key),
            hf_config.rms_norm_eps,
            norm_cache,
        )
        self.fast_input_norm = (
            FastRMSNormOp(device, hf_config.hidden_size, hf_config.rms_norm_eps, fused=False)
            if (self.stream_decode and hf_config.hidden_size % 32 == 0)
            else None
        )
        self.lm_head_compute_kernel_config = ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=False,
            packer_l1_acc=True,
        )
        self._aux_tap_layers = ()

    def configure_aux_taps(self, layer_indices):
        taps = tuple(int(layer_idx) for layer_idx in layer_indices)
        if any(layer_idx < 0 or layer_idx >= len(self.layers) for layer_idx in taps):
            raise ValueError(f"Auxiliary layer taps must be in [0, {len(self.layers)})")
        self._aux_tap_layers = taps

    def reset_prefill_state(self):
        for layer in self.layers:
            layer.self_attn.reset_prefill_state()

    def clone_prefill_state(self):
        """Take an owning snapshot of any active sliding tails at a request boundary."""
        snapshot = []
        for layer in self.layers:
            tail = layer.self_attn.prefill_tail
            snapshot.append(
                None
                if tail is None
                else tuple(ttnn.clone(tensor, memory_config=ttnn.DRAM_MEMORY_CONFIG) for tensor in tail)
            )
        return snapshot

    def restore_prefill_state(self, snapshot):
        if len(snapshot) != len(self.layers):
            raise ValueError("Invalid Muse Glimmer prefill-state snapshot")
        self.reset_prefill_state()
        for layer, tail in zip(self.layers, snapshot):
            layer.self_attn.prefill_tail = tail

    def commit_decode_tails(self, count):
        for layer in self.layers:
            layer.self_attn.commit_pending_tail(count)

    def promote_tree_winner(self, kv_meta):
        """Promote the last winning alternate tree branch into canonical KV pages across all layers."""
        if not self.tree_verify:
            return
        for layer in self.layers:
            layer.self_attn.promote_tree_winner(kv_meta)

    def snapshot_kv_to_host(self, token_count: int) -> dict:
        """Snapshot live KV pages (13 global layers up to token_count + 39 SWA ring tails) to host RAM."""
        pages_needed = (token_count + self.page_block_size - 1) // self.page_block_size
        global_pages: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        swa_pages: dict[int, tuple[list[int], torch.Tensor, torch.Tensor]] = {}
        swa_window_pages = (
            (int(self.hf_config.sliding_window) + self.page_block_size - 1) // self.page_block_size
            if self.hf_config.sliding_window
            else 0
        )
        for layer_idx, layer in enumerate(self.layers):
            kv = layer.self_attn.kv_cache
            if kv is None:
                continue
            k_cache, v_cache = kv
            if not layer.self_attn.config.is_sliding:
                if pages_needed > 0:
                    ks = ttnn.slice(k_cache, [0, 0, 0, 0], [pages_needed, int(k_cache.shape[1]), self.page_block_size, int(k_cache.shape[3])])
                    vs = ttnn.slice(v_cache, [0, 0, 0, 0], [pages_needed, int(v_cache.shape[1]), self.page_block_size, int(v_cache.shape[3])])
                    global_pages[layer_idx] = (ttnn.to_torch(ks).to(torch.bfloat16), ttnn.to_torch(vs).to(torch.bfloat16))
                    ttnn.deallocate(ks)
                    ttnn.deallocate(vs)
            else:
                # Save only the active sliding-window pages (<= 17 pages = 1,088 tokens -> ~41 MB across all 39 layers!)
                keep_pages = min(pages_needed, swa_window_pages + 1)
                if keep_pages > 0:
                    ring = layer.self_attn.ring_pages
                    logical_start = pages_needed - keep_pages
                    phys_indices = [(p % ring) if ring > 0 else p for p in range(logical_start, pages_needed)]
                    k_parts = []
                    v_parts = []
                    for phys in phys_indices:
                        ks = ttnn.slice(k_cache, [phys, 0, 0, 0], [phys + 1, int(k_cache.shape[1]), self.page_block_size, int(k_cache.shape[3])])
                        vs = ttnn.slice(v_cache, [phys, 0, 0, 0], [phys + 1, int(v_cache.shape[1]), self.page_block_size, int(v_cache.shape[3])])
                        k_parts.append(ttnn.to_torch(ks).to(torch.bfloat16))
                        v_parts.append(ttnn.to_torch(vs).to(torch.bfloat16))
                        ttnn.deallocate(ks)
                        ttnn.deallocate(vs)
                    swa_pages[layer_idx] = (phys_indices, torch.cat(k_parts, dim=0), torch.cat(v_parts, dim=0))
        return {"token_count": int(token_count), "global_pages": global_pages, "swa_pages": swa_pages}

    def restore_kv_from_host(self, snap: dict, *, restore_global: bool = True):
        """Restore SWA (and optionally global) KV pages from a host-RAM snapshot into device DRAM."""
        if restore_global:
            for layer_idx, (k_host, v_host) in snap["global_pages"].items():
                k_cache, v_cache = self.layers[layer_idx].self_attn.kv_cache
                n_pages = int(k_host.shape[0])
                pt = ttnn.slice(self.page_table, [0, 0], [1, n_pages])
                # Reshape [pages, nkv, 64, hd] -> [1, nkv, pages*64, hd] for paged_fill_cache
                k_flat = k_host.permute(1, 0, 2, 3).reshape(1, k_host.shape[1], n_pages * self.page_block_size, k_host.shape[3]).contiguous()
                v_flat = v_host.permute(1, 0, 2, 3).reshape(1, v_host.shape[1], n_pages * self.page_block_size, v_host.shape[3]).contiguous()
                kt = ttnn.from_torch(k_flat, device=self.device, dtype=k_cache.dtype, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                vt = ttnn.from_torch(v_flat, device=self.device, dtype=v_cache.dtype, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                ttnn.experimental.paged_fill_cache(k_cache, kt, pt, batch_idx=0)
                ttnn.experimental.paged_fill_cache(v_cache, vt, pt, batch_idx=0)
                ttnn.deallocate(kt)
                ttnn.deallocate(vt)
                ttnn.deallocate(pt)
        for layer_idx, (phys_indices, k_host, v_host) in snap["swa_pages"].items():
            k_cache, v_cache = self.layers[layer_idx].self_attn.kv_cache
            n_pages = len(phys_indices)
            pt = ttnn.from_torch(
                torch.tensor(phys_indices, dtype=torch.int32).reshape(1, n_pages),
                device=self.device,
                dtype=ttnn.int32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            k_flat = k_host.permute(1, 0, 2, 3).reshape(1, k_host.shape[1], n_pages * self.page_block_size, k_host.shape[3]).contiguous()
            v_flat = v_host.permute(1, 0, 2, 3).reshape(1, v_host.shape[1], n_pages * self.page_block_size, v_host.shape[3]).contiguous()
            kt = ttnn.from_torch(k_flat, device=self.device, dtype=k_cache.dtype, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            vt = ttnn.from_torch(v_flat, device=self.device, dtype=v_cache.dtype, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.experimental.paged_fill_cache(k_cache, kt, pt, batch_idx=0)
            ttnn.experimental.paged_fill_cache(v_cache, vt, pt, batch_idx=0)
            ttnn.deallocate(kt)
            ttnn.deallocate(vt)
            ttnn.deallocate(pt)

    def _rope_for_layer(self, layer_idx, seq_len, is_decode, start_position=0):
        layer_type = self.hf_config.layer_types[layer_idx]
        if is_decode:
            return self.rope_caches_2d.get(layer_type)
        pair = self.rope_caches.get(layer_type)
        if pair is None:
            return None
        cos, sin = pair
        return (
            cos[:, :, start_position : start_position + seq_len, :],
            sin[:, :, start_position : start_position + seq_len, :],
        )

    def __call__(
        self,
        hidden_states,
        *,
        is_decode=False,
        packed=None,
        return_aux_hidden=False,
        last_token_only=False,
        compute_logits=True,
        apply_softcap=True,
        return_final_hidden=False,
        argmax_ids_out=None,
        topk_out=None,
    ):
        logical_seq_len = int(hidden_states.shape[2])
        if not is_decode:
            if packed is None:
                packed = {
                    "page_table": self.page_table,
                    "swa_page_table": self.swa_page_table,
                    "chunk_start": 0,
                    "logical_length": logical_seq_len,
                }
            else:
                packed = dict(packed)
                packed.setdefault("swa_page_table", self.swa_page_table)
            if "chunk_start_tensor" not in packed:
                cs_host = ttnn.from_torch(
                    torch.tensor([int(packed["chunk_start"])], dtype=torch.int32),
                    dtype=ttnn.int32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                )
                ttnn.copy_host_to_device_tensor(cs_host, self._chunk_start_tensor)
                self._last_chunk_start_host = cs_host
                packed["chunk_start_tensor"] = self._chunk_start_tensor
        if not is_decode and logical_seq_len % ttnn.TILE_SIZE:
            padded = ((logical_seq_len + ttnn.TILE_SIZE - 1) // ttnn.TILE_SIZE) * ttnn.TILE_SIZE
            hidden_states = ttnn.pad(
                hidden_states,
                [(0, 0), (0, 0), (0, padded - logical_seq_len), (0, 0)],
                value=0.0,
            )
        seq_len = int(hidden_states.shape[2])
        tap_set = set(self._aux_tap_layers) if return_aux_hidden else set()
        taps = {}

        use_fused_norm = (
            is_decode
            and self.fast_input_norm is not None
            and seq_len == ttnn.TILE_SIZE
            and len(self.layers) > 0
            and self.layers[0].fast_post_attn_norm_add_pre_mlp is not None
        )
        normed_final = None
        if use_fused_norm:
            normalized = self.fast_input_norm(hidden_states, self.layers[0].input_layernorm.weight)
            last_layer_idx = len(self.layers) - 1
            for layer_idx, layer in enumerate(self.layers):
                next_w = (
                    self.layers[layer_idx + 1].input_layernorm.weight
                    if layer_idx < last_layer_idx
                    else self.norm.weight
                )
                hidden_states, normalized = layer.forward_fused_decode(
                    hidden_states,
                    normalized,
                    self._rope_for_layer(layer_idx, seq_len, True, 0),
                    next_w,
                    kv_cache=self.tt_kv_cache[layer_idx],
                    packed=packed,
                )
                if layer_idx in tap_set:
                    taps[layer_idx] = ttnn.clone(hidden_states)
            hidden_states.deallocate(True)
            normed_final = normalized
        else:
            for layer_idx, layer in enumerate(self.layers):
                start_position = 0 if is_decode else int(packed["chunk_start"])
                hidden_states = layer(
                    hidden_states,
                    self._rope_for_layer(layer_idx, seq_len, is_decode, start_position),
                    kv_cache=self.tt_kv_cache[layer_idx],
                    is_decode=is_decode,
                    packed=packed,
                )
                if layer_idx in tap_set:
                    taps[layer_idx] = ttnn.clone(hidden_states)

        if not compute_logits:
            if normed_final is not None:
                normed_final.deallocate(True)
            else:
                hidden_states.deallocate(True)
            if return_aux_hidden:
                return None, None, [taps[layer_idx] for layer_idx in self._aux_tap_layers]
            return None

        if normed_final is not None:
            hidden_states = normed_final
            if last_token_only:
                last_index = int(packed["real_p"]) - 1 if is_decode else logical_seq_len - 1
                last = ttnn.slice(
                    hidden_states,
                    [0, 0, last_index, 0],
                    [1, 1, last_index + 1, self.hidden_size],
                )
                hidden_states.deallocate(True)
                hidden_states = last
        else:
            if last_token_only:
                last_index = int(packed["real_p"]) - 1 if is_decode else logical_seq_len - 1
                last = ttnn.slice(
                    hidden_states,
                    [0, 0, last_index, 0],
                    [1, 1, last_index + 1, self.hidden_size],
                )
                hidden_states.deallocate(True)
                hidden_states = last
            hidden_states = self.norm.forward(hidden_states)

        final_hidden = ttnn.clone(hidden_states, memory_config=ttnn.DRAM_MEMORY_CONFIG) if return_final_hidden else None

        head_rows = int(hidden_states.shape[2])
        if self.fast_head is not None and topk_out is not None and apply_softcap:
            rows = 1 if last_token_only else (int(packed["real_p"]) if (is_decode and packed is not None) else head_rows)
            vals_out, ids_out = topk_out
            self.fast_head.topk16(hidden_states, rows=rows, vals=vals_out, ids=ids_out)
            hidden_states.deallocate(True)
            logits = vals_out
        elif self.fast_head is not None and argmax_ids_out is not None and apply_softcap:
            rows = 1 if last_token_only else (int(packed["real_p"]) if (is_decode and packed is not None) else head_rows)
            self.fast_head.argmax_only(hidden_states, argmax_ids_out, rows=rows)
            hidden_states.deallocate(True)
            logits = argmax_ids_out
        elif self.fast_head is not None and head_rows <= 32 and apply_softcap:
            rows = 1 if last_token_only else (int(packed["real_p"]) if (is_decode and packed is not None) else head_rows)
            logits = self.fast_head.logits(
                hidden_states,
                rows=rows,
                out_dtype=ttnn.bfloat16,
                pad_zero=(head_rows == 32 and rows <= 16),
            )
            hidden_states.deallocate(True)
            if self.fast_head.padded_vocab != self.vocab_size:
                trimmed = ttnn.slice(
                    logits,
                    [0, 0, 0, 0],
                    [1, 1, int(logits.shape[2]), self.vocab_size],
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                ttnn.deallocate(logits)
                logits = trimmed
        else:
            if self.unstream_lm_head is not None:
                lm_w = self.unstream_lm_head()
                logits = ttnn.linear(
                    hidden_states,
                    lm_w,
                    compute_kernel_config=self.lm_head_compute_kernel_config,
                )
                lm_w.deallocate(True)
                if int(logits.shape[-1]) != self.vocab_size:
                    trimmed = ttnn.slice(
                        logits,
                        [0, 0, 0, 0],
                        [1, 1, int(logits.shape[2]), self.vocab_size],
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    )
                    ttnn.deallocate(logits)
                    logits = trimmed
            else:
                logits = ttnn.linear(
                    hidden_states,
                    self.lm_head_weight,
                    compute_kernel_config=self.lm_head_compute_kernel_config,
                )
            hidden_states.deallocate(True)
            if apply_softcap:
                if self.final_logit_softcapping > 0:
                    cap = self.final_logit_softcapping
                    scaled = ttnn.mul(logits, self.output_multiplier / cap)
                    ttnn.deallocate(logits)
                    t = ttnn.tanh(scaled)
                    ttnn.deallocate(scaled)
                    logits = ttnn.mul(t, cap)
                    ttnn.deallocate(t)
                else:
                    scaled = ttnn.mul(logits, self.output_multiplier)
                    ttnn.deallocate(logits)
                    logits = scaled
        if return_aux_hidden:
            return logits, final_hidden, [taps[layer_idx] for layer_idx in self._aux_tap_layers]
        if return_final_hidden:
            return logits, final_hidden
        return logits

    def _embedding_rows(self, input_ids):
        input_ids = torch.as_tensor(input_ids, dtype=torch.long)
        flat = input_ids.reshape(-1)
        if self._embed_weight_cpu is not None:
            rows = self._embed_weight_cpu.index_select(0, flat)
        else:
            rows = self._state_dict.get_tensor_rows(self._embed_key, flat)
        return rows.reshape(*input_ids.shape, self.hidden_size)

    def embed_input_ids(self, input_ids):
        embeddings = self._embedding_rows(input_ids).float()
        embeddings *= torch.rsqrt(embeddings.square().mean(dim=-1, keepdim=True) + self.embed_norm_eps)
        return ttnn.from_torch(
            embeddings.to(torch.bfloat16).unsqueeze(0),
            device=self.device,
            layout=ttnn.TILE_LAYOUT,
            dtype=ttnn.bfloat16,
        )

    def raw_token_embeddings(self, input_ids):
        return self._embedding_rows(input_ids).to(torch.bfloat16)
