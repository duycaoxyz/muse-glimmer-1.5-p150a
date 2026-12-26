# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Batch-1, single-device Muse-Glimmer-1.5-30B server with native DFlash2 decoding."""

from __future__ import annotations

import argparse
import json
import os
import queue
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
from pydantic import BaseModel

import ttnn
from muse_glimmer.server.ngram import PromptNgramDrafter
from muse_glimmer.server.protocol import (
    IncrementalMuseResponse,
    extract_messages_and_images,
    normalize_messages,
    parse_tokenizer_response,
    validate_reasoning_strength,
)
from muse_glimmer.server.scheduler import ContinuousBatchScheduler, ScheduledRequest
from muse_glimmer.tt.common import DEFAULT_MODEL_PATH, create_tt_model
from muse_glimmer.tt.vision import (
    IMAGE_END_TOKEN_ID,
    IMAGE_PATCH_TOKEN_ID,
    IMAGE_START_TOKEN_ID,
    MuseGlimmerVisionEncoder,
    expand_image_placeholder_tokens,
)
from muse_glimmer.tt.fast import build_linear_cand_mask, build_tree_cand_mask
from muse_glimmer.tt.dflash2 import DFlash2Config, DFlash2Drafter
from muse_glimmer.tt.dflash2.rope import build_rope_cache
from muse_glimmer.tt.dflash2.selector import accept_tree
from muse_glimmer.tt.dflash2.topk import TOPK_PER_CHUNK, device_chunked_topk, merge_chunked_topk, vocab_chunk_ranges
from transformers import AutoTokenizer, GenerationConfig


DEFAULT_ASSISTANT_PATH = os.getenv(
    "MUSE_ASSISTANT_DIR",
    "./weights/Muse-Glimmer-1.5-30B-assistant",
)
MODEL_NAME = "meta-models/Muse-Glimmer-1.5-30B"
PHYSICAL_VERIFY_TOKENS = 32
KV_PAGE_SIZE = 64
PREFILL_ALIGNMENT = KV_PAGE_SIZE
PREFILL_CHUNK_SIZE = 2048
DFLASH_CACHE_CAPACITY = 2048
DEFAULT_TRACE_REGION_SIZE = 256_000_000
DEFAULT_PREFIX_SNAPSHOT_BUDGET_BYTES = 512 * 1024 * 1024


@dataclass(frozen=True)
class GenerationResult:
    text: str
    token_ids: list[int]
    accepted_drafts: list[int]
    elapsed_seconds: float
    reasoning_content: str | None = None
    tool_calls: list[dict] | None = None
    recipient: str | None = None
    finish_reason: str = "stop"
    prompt_tokens: int = 0
    cached_prompt_tokens: int = 0
    prefilled_prompt_tokens: int = 0
    chunked_prefill_tokens: int = 0
    packed_prefill_tokens: int = 0
    tokenization_seconds: float = 0.0
    prefill_seconds: float = 0.0
    cache_snapshot_seconds: float = 0.0
    decode_seconds: float = 0.0
    ngram_hits: int = 0
    ngram_accepted: int = 0

    @property
    def tokens_per_second(self) -> float:
        return len(self.token_ids) / self.elapsed_seconds if self.elapsed_seconds else 0.0

    @property
    def prefill_tokens_per_second(self) -> float:
        return self.prefilled_prompt_tokens / self.prefill_seconds if self.prefill_seconds else 0.0

    @property
    def decode_tokens_per_second(self) -> float:
        return self.ar_decode_tokens / self.decode_seconds if self.decode_seconds else 0.0

    @property
    def ar_decode_tokens(self) -> int:
        return max(0, len(self.token_ids) - 1)

    @property
    def ar_decode_tokens_per_second(self) -> float:
        return self.decode_tokens_per_second


class ChatRequest(BaseModel):
    model: str | None = None
    messages: list[dict]
    max_tokens: int = 256
    tools: list[dict] | None = None
    tool_choice: str | dict | None = None
    reasoning_effort: str | None = None
    reasoning_strength: str | None = None
    tool_namespace_descriptions: dict[str, str] | None = None
    current_date: str | None = None
    cutoff_date: str | None = None
    knowledge_cutoff: str | None = None
    stream: bool = False
    stream_options: dict | None = None
    chat_template_kwargs: dict | None = None


class Engine:
    """Single-device p150a engine: greedy decoding, target-only or DFlash2 speculative."""

    def __init__(
        self,
        mesh_device,
        model_path: str = DEFAULT_MODEL_PATH,
        assistant_path: str | None = DEFAULT_ASSISTANT_PATH,
        max_seq_len: int = 8192,
        assistant_cache_path: str | None = None,
        *,
        use_dflash: bool = True,
        attention_dtype=ttnn.bfloat8_b,
        dflash_mlp_dtype=ttnn.bfloat8_b,
        dflash_attention_dtype=ttnn.bfloat8_b,
        dflash_fc_dtype=ttnn.bfloat8_b,
        tree_verify: bool = False,
        tree_temp: float = 0.7,
        tree_max_context: int = 0,
        use_trace: bool = False,
        trace_mode: str | None = None,
        kv_cache_dtype="auto",
        lm_head_dtype=ttnn.bfloat8_b,
        lm_head_cpu_rescore: bool = False,
        lm_head_rescore_k: int = 8,
        mlp_bfp8_layers=None,
        mlp_down_bfp8_layers=None,
        stream_decode: bool = True,
        swa_ring_buffer: bool = True,
        prefill_chunk_size: int = PREFILL_CHUNK_SIZE,
        prefix_cache_snapshots: int = 2,
        spec_min_accept: float = 0.0,
        spec_backoff_window: int = 8,
        lora_gguf: str | Path | None = None,
        lora_scale: float = 1.0,
        prompt_ngram: bool = True,
        vision_weights_path: str | Path | None = None,
        max_image_tokens: int = 1024,
        max_batch_size: int = 1,
    ):
        if mesh_device.get_num_devices() != 1:
            raise ValueError("Muse Glimmer supports exactly one device")
        if max_seq_len % KV_PAGE_SIZE:
            raise ValueError(f"max_seq_len must be divisible by {KV_PAGE_SIZE}")
        if prefill_chunk_size % PREFILL_ALIGNMENT != 0 or prefill_chunk_size < PREFILL_ALIGNMENT:
            raise ValueError(f"prefill_chunk_size must be a multiple of {PREFILL_ALIGNMENT}")
        self.mesh_device = mesh_device
        self.model_path = str(model_path)
        self.assistant_path = str(assistant_path) if assistant_path else None
        self.use_dflash = bool(use_dflash)
        self.stream_decode = bool(stream_decode)
        self.max_batch_size = max(1, int(max_batch_size))
        # Multi-slot continuous batching requires full disjoint SWA + global page pools.
        self.swa_ring_buffer = bool(swa_ring_buffer and self.max_batch_size <= 1)
        self.tree_verify = bool(tree_verify and self.use_dflash and self.stream_decode)
        self.tree_temp = float(tree_temp)
        self.tree_max_context = int(tree_max_context)
        self._active_tree_verify = self.tree_verify
        self.prefill_chunk_size = int(prefill_chunk_size)
        self.prefix_cache_snapshots = max(0, int(prefix_cache_snapshots))
        self._prefix_snapshots: OrderedDict[tuple[int, ...], dict] = OrderedDict()
        self._prefix_snapshot_bytes = 0
        self.spec_min_accept = float(spec_min_accept)
        self.spec_backoff_window = max(1, int(spec_backoff_window))
        self.prompt_ngram = bool(prompt_ngram and self.use_dflash)
        self.vision_encoder: MuseGlimmerVisionEncoder | None = None
        if vision_weights_path:
            self.vision_encoder = MuseGlimmerVisionEncoder(
                mesh_device,
                vision_weights_path,
                max_image_tokens=max_image_tokens,
            )
        elif MuseGlimmerVisionEncoder.has_vision_weights(self.model_path):
            self.vision_encoder = MuseGlimmerVisionEncoder(
                mesh_device,
                self.model_path,
                max_image_tokens=max_image_tokens,
            )
        if trace_mode is None:
            self.trace_mode = "all" if use_trace else "none"
        else:
            if trace_mode not in ("none", "verify", "all"):
                raise ValueError(f"Unsupported trace_mode={trace_mode!r}; expected 'none', 'verify', or 'all'")
            self.trace_mode = trace_mode
        self.use_trace = self.trace_mode != "none"
        self.max_seq_len = max_seq_len
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        generation_config = GenerationConfig.from_pretrained(self.model_path)
        eos = generation_config.eos_token_id
        self.eos_token_ids = {int(eos)} if isinstance(eos, int) else {int(token) for token in (eos or [])}

        self.model_args, self.model, _, _ = create_tt_model(
            mesh_device,
            max_seq_len=max_seq_len,
            model_path=self.model_path,
            attention_dtype=attention_dtype,
            lm_head_dtype=lm_head_dtype,
            kv_cache_dtype=kv_cache_dtype,
            mlp_bfp8_layers=mlp_bfp8_layers,
            mlp_down_bfp8_layers=mlp_down_bfp8_layers,
            stream_decode=self.stream_decode,
            swa_ring_buffer=self.swa_ring_buffer,
            tree_verify=self.tree_verify,
            lora_gguf=lora_gguf,
            lora_scale=lora_scale,
        )
        total_pages = max_seq_len // KV_PAGE_SIZE
        page_table_cols = ((total_pages + 7) // 8) * 8
        decode_page_ids = (
            torch.arange(page_table_cols, dtype=torch.int32).clamp(max=max(total_pages - 1, 0)).reshape(1, -1)
        )
        self._decode_page_table_base = decode_page_ids.repeat(PHYSICAL_VERIFY_TOKENS, 1).contiguous()
        self._decode_page_table_cpu = self._decode_page_table_base.clone()
        self.decode_page_table = self._to_tt(
            self._decode_page_table_cpu,
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        if self.model.swa_ring_pages > 0:
            swa_decode_page_ids = (decode_page_ids % self.model.swa_ring_pages).to(torch.int32)
            self._swa_decode_page_table_base = swa_decode_page_ids.repeat(PHYSICAL_VERIFY_TOKENS, 1).contiguous()
            self._swa_decode_page_table_cpu = self._swa_decode_page_table_base.clone()
            self.swa_decode_page_table = self._to_tt(
                self._swa_decode_page_table_cpu,
                dtype=ttnn.int32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
            )
        else:
            self._swa_decode_page_table_base = self._decode_page_table_base
            self._swa_decode_page_table_cpu = self._decode_page_table_cpu
            self.swa_decode_page_table = self.decode_page_table

        self._tree_meta = (
            self._to_tt(
                torch.zeros(1, 96, dtype=torch.int32),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
            )
            if self.tree_verify
            else None
        )
        self._tree_prev = 0
        self._tree_winner = 0
        self._tree_last_pg = -1

        self._verify_hidden = self._to_tt(
            torch.zeros(1, 1, PHYSICAL_VERIFY_TOKENS, self.model.hidden_size, dtype=torch.bfloat16)
        )
        self._verify_position_idx = self._to_tt(
            torch.zeros(1, PHYSICAL_VERIFY_TOKENS, dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        self._verify_cur_pos = self._to_tt(
            torch.zeros(PHYSICAL_VERIFY_TOKENS, dtype=torch.int32),
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        verify_ids_shape = (
            (1, 1, 1, PHYSICAL_VERIFY_TOKENS)
            if self.model.fast_head is not None
            else (1, 1, PHYSICAL_VERIFY_TOKENS, 1)
        )
        self._verify_ids = self._to_tt(
            torch.zeros(*verify_ids_shape, dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        self.lm_head_cpu_rescore = bool(lm_head_cpu_rescore)
        self.lm_head_rescore_k = int(lm_head_rescore_k)
        self._verify_topk_offsets = [start for start, _ in vocab_chunk_ranges(self.model.vocab_size)]
        self._verify_final_hidden = (
            self._to_tt(torch.zeros(1, 1, PHYSICAL_VERIFY_TOKENS, self.model.hidden_size, dtype=torch.bfloat16))
            if self.lm_head_cpu_rescore
            else None
        )
        # Keep BF16 lm_head.weight (~2.69 GB) resident in host RAM when CPU rescore is active
        # so top-K rescoring takes ~0.3 ms instead of ~9 ms of disk preads.
        self._lm_head_weight_cpu = (
            self.model._state_dict["lm_head.weight"].to(torch.bfloat16).contiguous()
            if self.lm_head_cpu_rescore
            else None
        )
        self._verify_topk_vals = None
        self._verify_topk_ids = None

        self.dflash_config: DFlash2Config | None = None
        self.drafter: DFlash2Drafter | None = None
        self.anchor_cache = None
        self.fixed_anchor_caches = None
        self._verify_taps = ()
        self._draft_topk_vals = None
        self._draft_topk_ids = None
        self._draft_hidden_proj = None

        if self.use_dflash:
            if not self.assistant_path:
                raise ValueError("assistant_path is required when use_dflash=True")
            self.dflash_config = DFlash2Config.from_hf_path(self.assistant_path, target_args=self.model_args)
            if self.dflash_config.block_size != 16:
                raise ValueError(f"Expected native DFlash2 block_size=16, got {self.dflash_config.block_size}")
            self.model.configure_aux_taps(self.dflash_config.target_layer_ids)
            mlp_tag = "bfp8" if dflash_mlp_dtype == ttnn.bfloat8_b else "bfp4"
            attn_tag = "bfp8" if dflash_attention_dtype == ttnn.bfloat8_b else "bfp4"
            fc_tag = "bfp8" if dflash_fc_dtype == ttnn.bfloat8_b else "bfp4"
            if attn_tag == "bfp8" and fc_tag == "bfp8":
                default_cache_name = f"tensor_cache_muse_glimmer_15_dflash2_attn_bfp8_mlp_{mlp_tag}"
            else:
                default_cache_name = f"tensor_cache_muse_glimmer_15_dflash2_attn_{attn_tag}_mlp_{mlp_tag}_fc_{fc_tag}"
            cache_dir = Path(assistant_cache_path) if assistant_cache_path else (Path(self.assistant_path) / default_cache_name)
            self.drafter = DFlash2Drafter(
                mesh_device=mesh_device,
                config=self.dflash_config,
                cache_dir=str(cache_dir),
                attention_dtype=dflash_attention_dtype,
                mlp_dtype=dflash_mlp_dtype,
                fc_dtype=dflash_fc_dtype,
                safetensors_dir=self.assistant_path,
                target_lm_head=self.model.lm_head_weight,
                target_fast_head=self.model.fast_head,
                stream_decode=self.stream_decode,
            )
            self.anchor_cache = self.drafter.init_anchor_cache()
            self.fixed_anchor_caches = self.drafter.alloc_fixed_anchor_caches(DFLASH_CACHE_CAPACITY)
            # Explicitly 32 rows for DFlash2 grouped dynamic causal conv tile.
            self._draft_noise = self._to_tt(
                torch.zeros(1, 1, PHYSICAL_VERIFY_TOKENS, self.dflash_config.hidden_size, dtype=torch.bfloat16)
            )
            self._draft_position_idx = self._to_tt(
                torch.zeros(1, self.dflash_config.block_size, dtype=torch.int32),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
            )
            self._draft_valid_len = self._to_tt(
                torch.zeros(1, 1, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT
            )
            self._draft_write_pos = self._to_tt(
                torch.full((1, self.dflash_config.block_size), -1, dtype=torch.int32),
                dtype=ttnn.int32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
            )
            self._anchor_write_pos = self._to_tt(
                torch.full((1, self.dflash_config.block_size), -1, dtype=torch.int32),
                dtype=ttnn.int32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
            )
            self._tree_gather = (
                self._to_tt(torch.eye(PHYSICAL_VERIFY_TOKENS, dtype=torch.bfloat16).reshape(1, 1, PHYSICAL_VERIFY_TOKENS, PHYSICAL_VERIFY_TOKENS))
                if self.tree_verify
                else None
            )
            self._tree_gather_ck = (
                ttnn.init_device_compute_kernel_config(
                    mesh_device.arch(),
                    math_fidelity=ttnn.MathFidelity.HiFi4,
                    math_approx_mode=False,
                    fp32_dest_acc_en=True,
                    packer_l1_acc=False,
                )
                if self.tree_verify
                else None
            )
            mask_columns = torch.arange(DFLASH_CACHE_CAPACITY).unsqueeze(0)
            mask_lengths = torch.arange(DFLASH_CACHE_CAPACITY + 1).unsqueeze(1)
            self._draft_mask_table = self._to_tt(
                torch.where(mask_columns < mask_lengths, 0.0, -1e9).to(torch.bfloat16)
            )
            self._draft_fixed_cos = self._to_tt(
                torch.zeros(1, 1, DFLASH_CACHE_CAPACITY, self.dflash_config.head_dim, dtype=torch.bfloat16)
            )
            self._draft_fixed_sin = self._to_tt(
                torch.zeros(1, 1, DFLASH_CACHE_CAPACITY, self.dflash_config.head_dim, dtype=torch.bfloat16)
            )
            self._draft_hidden_proj = self._to_tt(
                torch.zeros(1, 1, PHYSICAL_VERIFY_TOKENS, self.dflash_config.selector_rank, dtype=torch.bfloat16)
            )
            self._verify_taps = tuple(
                self._to_tt(
                    torch.zeros(1, 1, PHYSICAL_VERIFY_TOKENS, self.model.hidden_size, dtype=torch.bfloat16)
                )
                for _ in self.dflash_config.target_layer_ids
            )

        self._linear_cand_mask_cpu = build_linear_cand_mask(PHYSICAL_VERIFY_TOKENS)
        self._verify_cand_mask = self._to_tt(self._linear_cand_mask_cpu, dtype=ttnn.float32)
        self._verify_cand_mask_mode: int | None = PHYSICAL_VERIFY_TOKENS
        self._decode_trace_ids: dict[str, int] = {}
        self._pending_host_tensors: list = []
        self._fixed_anchor_length = 0
        self._fixed_anchor_start = 0
        self._decode_absolute_position = 0
        self.cached_token_ids: list[int] = []
        self.cached_next_token: int | None = None

    def _to_tt(self, tensor, *, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
        return ttnn.from_torch(tensor, device=self.mesh_device, dtype=dtype, layout=layout)

    def _copy_to_device(self, destination, tensor, *, dtype, layout):
        host = ttnn.from_torch(tensor, dtype=dtype, layout=layout)
        ttnn.copy_host_to_device_tensor(host, destination)
        self._pending_host_tensors.append(host)

    def _flush_host_copies(self):
        if self._pending_host_tensors:
            ttnn.synchronize_device(self.mesh_device)
            self._pending_host_tensors.clear()

    def _reset_session_cache(self):
        self.model.reset_prefill_state()
        if self.use_dflash and self.drafter is not None:
            self.drafter.clear_anchor_cache(self.anchor_cache)
            self.anchor_cache = self.drafter.init_anchor_cache()
        self.cached_token_ids.clear()
        self.cached_next_token = None
        if self.tree_verify:
            self._tree_prev = 0
            self._tree_winner = 0
            self._restore_canonical_tree_pages()

    def _restore_canonical_tree_pages(self):
        if not self.tree_verify or self._tree_last_pg < 0:
            return
        pg = self._tree_last_pg
        cols = int(self._decode_page_table_cpu.shape[1])
        end = min(pg + 2, cols)
        self._decode_page_table_cpu[16:, pg:end] = self._decode_page_table_base[16:, pg:end]
        self._copy_to_device(
            self.decode_page_table,
            self._decode_page_table_cpu,
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        if self.model.swa_ring_pages > 0:
            self._swa_decode_page_table_cpu[16:, pg:end] = self._swa_decode_page_table_base[16:, pg:end]
            self._copy_to_device(
                self.swa_decode_page_table,
                self._swa_decode_page_table_cpu,
                dtype=ttnn.int32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
            )
        self._tree_last_pg = -1

    def _finalize_tree_state(self):
        if not self.tree_verify:
            return
        if self._tree_winner >= 16 and self._decode_absolute_position > self._tree_prev:
            meta = torch.zeros(1, 96, dtype=torch.int32)
            meta[0, 0] = int(self._decode_absolute_position)
            meta[0, 1] = int(self._tree_prev)
            meta[0, 2] = int(self._tree_winner)
            self._copy_to_device(self._tree_meta, meta, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
            self._flush_host_copies()
            self.model.promote_tree_winner(self._tree_meta)
            ttnn.synchronize_device(self.mesh_device)
        self._tree_prev = 0
        self._tree_winner = 0
        self._restore_canonical_tree_pages()
        self._flush_host_copies()

    def _tokenize(
        self,
        prompt: str | list[dict],
        *,
        tools: list[dict] | None = None,
        reasoning_strength: str = "low",
        tool_namespace_descriptions: dict[str, str] | None = None,
        current_date: str | None = None,
        knowledge_cutoff: str | None = None,
        allow_images: bool = False,
    ) -> torch.Tensor:
        messages = prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]
        messages, _ = extract_messages_and_images(messages, allow_images=allow_images)
        effort = validate_reasoning_strength(reasoning_strength)
        kwargs = {
            "tokenize": True,
            "add_generation_prompt": True,
            "return_tensors": "pt",
            "return_dict": False,
            "tools": tools,
            "reasoning_effort": effort,
            "reasoning_strength": effort,
            "tool_namespace_descriptions": tool_namespace_descriptions or {},
            "current_date": current_date,
        }
        if knowledge_cutoff is not None:
            kwargs["cutoff_date"] = knowledge_cutoff
            kwargs["knowledge_cutoff"] = knowledge_cutoff
        out = self.tokenizer.apply_chat_template(messages, **kwargs)
        # transformers >=5.20 may return a BatchEncoding even with return_dict=False
        if hasattr(out, "input_ids"):
            return out["input_ids"]
        return out

    def _tokenize_and_encode(
        self,
        prompt: str | list[dict],
        *,
        tools: list[dict] | None = None,
        reasoning_strength: str = "low",
        tool_namespace_descriptions: dict[str, str] | None = None,
        current_date: str | None = None,
        knowledge_cutoff: str | None = None,
        images: list | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        messages = prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]
        has_vision = self.vision_encoder is not None
        normalized, msg_images = extract_messages_and_images(messages, allow_images=has_vision)
        all_images = list(images or []) + msg_images
        if all_images and self.vision_encoder is None:
            raise ValueError("Vision weights are not configured; pass --vision-weights-path to enable images")

        effort = validate_reasoning_strength(reasoning_strength)
        kwargs = {
            "tokenize": True,
            "add_generation_prompt": True,
            "return_tensors": "pt",
            "return_dict": False,
            "tools": tools,
            "reasoning_effort": effort,
            "reasoning_strength": effort,
            "tool_namespace_descriptions": tool_namespace_descriptions or {},
            "current_date": current_date,
        }
        if knowledge_cutoff is not None:
            kwargs["cutoff_date"] = knowledge_cutoff
            kwargs["knowledge_cutoff"] = knowledge_cutoff
        out = self.tokenizer.apply_chat_template(normalized, **kwargs)
        input_ids = out["input_ids"] if hasattr(out, "input_ids") else out
        if not all_images:
            return input_ids, None

        vision_embeds, grid_thw = self.vision_encoder.encode_images(all_images)
        expanded = expand_image_placeholder_tokens(
            [int(t) for t in input_ids[0].tolist()],
            grid_thw,
            merge_size=self.vision_encoder.merge_size,
            patch_token_id=self.vision_encoder.image_token_id,
            start_token_id=IMAGE_START_TOKEN_ID,
            end_token_id=IMAGE_END_TOKEN_ID,
        )
        return torch.tensor([expanded], dtype=torch.long), vision_embeds

    def _embed_with_vision(
        self,
        token_ids: torch.Tensor,
        vision_embeds: torch.Tensor | None = None,
        vision_offset: int = 0,
    ) -> tuple[torch.Tensor, int]:
        """Return normalized BF16 embeddings [1, S, H] with image_token_id rows replaced by vision_embeds."""
        emb = self._normalized_embeddings(token_ids)
        if vision_embeds is None:
            return emb, vision_offset
        patch_id = self.vision_encoder.image_token_id if self.vision_encoder is not None else IMAGE_PATCH_TOKEN_ID
        mask = token_ids == patch_id
        count = int(mask.sum().item())
        if count > 0:
            emb[mask] = vision_embeds[vision_offset : vision_offset + count].to(emb.dtype)
            vision_offset += count
        return emb, vision_offset

    def _normalized_embeddings(self, token_ids: torch.Tensor) -> torch.Tensor:
        embeddings = self.model.raw_token_embeddings(token_ids).float()
        embeddings *= torch.rsqrt(embeddings.square().mean(dim=-1, keepdim=True) + self.model.embed_norm_eps)
        return embeddings.to(torch.bfloat16)

    def _packed_verify_inputs(
        self,
        token_ids: torch.Tensor,
        current_position: int,
        *,
        precomputed_embeddings: torch.Tensor | None = None,
        page_table=None,
        swa_page_table=None,
    ):
        real_p = int(token_ids.numel())
        physical_p = PHYSICAL_VERIFY_TOKENS
        if real_p > physical_p:
            raise ValueError(f"Packed verify supports at most {physical_p} tokens")

        embeddings = (
            precomputed_embeddings
            if precomputed_embeddings is not None
            else self._normalized_embeddings(token_ids.reshape(1, real_p))
        )
        embeddings = torch.nn.functional.pad(embeddings, (0, 0, 0, physical_p - real_p))
        hidden = self._to_tt(embeddings.unsqueeze(0))

        positions = torch.zeros(1, physical_p, dtype=torch.int32)
        positions[0, :real_p] = torch.arange(current_position, current_position + real_p, dtype=torch.int32)
        position_idx = self._to_tt(positions, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
        cur_positions = torch.full((physical_p,), -1, dtype=torch.int32)
        cur_positions[:real_p] = torch.arange(current_position, current_position + real_p, dtype=torch.int32)
        cur_pos = self._to_tt(cur_positions, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)
        page_index = current_position // KV_PAGE_SIZE
        page_offset = current_position % KV_PAGE_SIZE

        rope_packed = {}
        for layer_type, (cos_cache, sin_cache) in self.model.rope_caches_2d.items():
            cos = ttnn.unsqueeze_to_4D(ttnn.embedding(position_idx, cos_cache, layout=ttnn.TILE_LAYOUT))
            sin = ttnn.unsqueeze_to_4D(ttnn.embedding(position_idx, sin_cache, layout=ttnn.TILE_LAYOUT))
            rope_packed[layer_type] = (cos, sin)

        self._ensure_linear_cand_mask()
        packed = {
            "p": physical_p,
            "real_p": real_p,
            "position_idx": position_idx,
            "cur_pos": cur_pos,
            "page_index": page_index,
            "page_offset": page_offset,
            "rope_packed": rope_packed,
            "page_table": page_table if page_table is not None else self.decode_page_table,
            "swa_page_table": swa_page_table if swa_page_table is not None else self.swa_decode_page_table,
            "retain_tail": False,
            "cand_mask": self._verify_cand_mask,
        }
        return hidden, packed

    def _ensure_linear_cand_mask(self):
        if self._verify_cand_mask_mode != PHYSICAL_VERIFY_TOKENS:
            self._copy_to_device(
                self._verify_cand_mask,
                self._linear_cand_mask_cpu,
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
            )
            self._verify_cand_mask_mode = PHYSICAL_VERIFY_TOKENS

    @staticmethod
    def _slice_and_concat_taps(taps, count: int):
        sliced = [ttnn.slice(tap, [0, 0, 0, 0], [1, 1, count, int(tap.shape[-1])]) for tap in taps]
        combined = ttnn.concat(sliced, dim=3)
        for tensor in taps + sliced:
            ttnn.deallocate(tensor)
        return combined

    @staticmethod
    def _top1_ids(logits_tt) -> torch.Tensor:
        logits_rm = ttnn.untilize(logits_tt, use_multicore=True)
        ttnn.deallocate(logits_tt)
        token_ids = ttnn.argmax(logits_rm, dim=-1, keepdim=True)
        ttnn.deallocate(logits_rm)
        token_ids_torch = ttnn.to_torch(token_ids)
        ttnn.deallocate(token_ids)
        return token_ids_torch[0, 0, :, 0].to(torch.int64)

    @classmethod
    def _top1_at(cls, logits_tt, row: int) -> int:
        return int(cls._top1_ids(logits_tt)[row])

    @staticmethod
    def _release_packed_inputs(packed):
        for name in ("position_idx", "cur_pos"):
            ttnn.deallocate(packed[name])
        for cos, sin in packed["rope_packed"].values():
            ttnn.deallocate(cos)
            ttnn.deallocate(sin)

    def _prepare_fixed_decode(self, max_new_tokens: int):
        self._decode_absolute_position = len(self.cached_token_ids)
        if not self.use_dflash:
            ttnn.synchronize_device(self.mesh_device)
            return
        capacity = DFLASH_CACHE_CAPACITY
        room = min(max_new_tokens, capacity - self.dflash_config.block_size)
        retain = max(0, min(self.anchor_cache.cached_length, capacity - self.dflash_config.block_size - room))
        abs_start = self.anchor_cache.length - retain
        positions = torch.arange(abs_start, abs_start + capacity, dtype=torch.int64).unsqueeze(0)
        cos, sin = build_rope_cache(positions, self.dflash_config.head_dim, self.dflash_config.rope_theta)
        self._copy_to_device(
            self._draft_fixed_cos, cos.unsqueeze(0).to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT
        )
        self._copy_to_device(
            self._draft_fixed_sin, sin.unsqueeze(0).to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT
        )
        self._flush_host_copies()
        self._fixed_anchor_length, self._fixed_anchor_start = self.drafter.prepare_fixed_anchor_caches(
            self.anchor_cache,
            self.fixed_anchor_caches,
            max_new_tokens=max_new_tokens,
            rope_cos=self._draft_fixed_cos,
            rope_sin=self._draft_fixed_sin,
        )
        self._decode_absolute_position = self.anchor_cache.length
        ttnn.synchronize_device(self.mesh_device)

    def _refresh_fixed_draft(self, bonus: int):
        block = self.dflash_config.block_size
        noise_ids = torch.tensor(
            [[bonus] + [self.dflash_config.mask_token_id] * (block - 1)],
            dtype=torch.long,
        )
        noise = self.model.raw_token_embeddings(noise_ids)  # [1, 16, H]
        noise = torch.nn.functional.pad(noise, (0, 0, 0, PHYSICAL_VERIFY_TOKENS - block))  # [1, 32, H]
        self._copy_to_device(self._draft_noise, noise.unsqueeze(0), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        positions = torch.arange(
            self._decode_absolute_position,
            self._decode_absolute_position + block,
            dtype=torch.int32,
        ).reshape(1, -1)
        self._copy_to_device(
            self._draft_position_idx, positions, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT
        )
        self._copy_to_device(
            self._draft_valid_len,
            torch.tensor([[self._fixed_anchor_length + block]], dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        write_pos = torch.arange(
            self._fixed_anchor_length,
            self._fixed_anchor_length + block,
            dtype=torch.int32,
        ).reshape(1, block)
        self._copy_to_device(
            self._draft_write_pos,
            write_pos,
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
        )

    def _fixed_draft_forward(self, *, topk_vals_out=None, topk_ids_out=None):
        rope_cos, rope_sin = self.model.rope_caches_2d["sliding_attention"]
        cos_q = ttnn.unsqueeze_to_4D(
            ttnn.embedding(self._draft_position_idx, rope_cos, layout=ttnn.TILE_LAYOUT)
        )
        sin_q = ttnn.unsqueeze_to_4D(
            ttnn.embedding(self._draft_position_idx, rope_sin, layout=ttnn.TILE_LAYOUT)
        )
        if self.drafter.supports_fast_dflash_attn():
            mask = None
        else:
            mask = ttnn.embedding(self._draft_valid_len, self._draft_mask_table, layout=ttnn.TILE_LAYOUT)
            mask = ttnn.reshape(mask, (1, 1, 1, DFLASH_CACHE_CAPACITY))
            mask = ttnn.repeat(
                mask,
                [1, 1, self.dflash_config.num_attention_heads * self.dflash_config.block_size, 1],
            )
        topk_vals, topk_ids, hidden_proj = self.drafter.fixed_propose_forward(
            self._draft_noise,
            self.fixed_anchor_caches,
            self._draft_write_pos,
            cos_q,
            sin_q,
            None,
            None,
            mask,
            valid_len=self._draft_valid_len,
            topk_vals_out=topk_vals_out,
            topk_ids_out=topk_ids_out,
        )
        ttnn.deallocate(cos_q)
        ttnn.deallocate(sin_q)
        if mask is not None:
            ttnn.deallocate(mask)
        return topk_vals, topk_ids, hidden_proj

    def _draft_trace_forward(self):
        """DFlash2 proposal + in-kernel top-16 + selector hidden_proj, entirely on device."""
        use_direct_topk = (
            self.drafter.target_fast_head is not None
            and self.dflash_config.selector_top_k <= 16
            and self.dflash_config.block_size <= 16
        )
        if use_direct_topk:
            if self._draft_topk_vals is None:
                n = self.dflash_config.block_size * 16
                self._draft_topk_vals = ttnn.empty(
                    [1, 1, 1, n],
                    dtype=ttnn.bfloat16,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=self.mesh_device,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                self._draft_topk_ids = ttnn.empty(
                    [1, 1, 1, n],
                    dtype=ttnn.uint32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=self.mesh_device,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
            _, _, hidden_proj = self._fixed_draft_forward(
                topk_vals_out=self._draft_topk_vals,
                topk_ids_out=self._draft_topk_ids,
            )
            ttnn.copy(hidden_proj, self._draft_hidden_proj)
            ttnn.deallocate(hidden_proj)
            return
        topk_vals, topk_ids, hidden_proj = self._fixed_draft_forward()
        if self._draft_topk_vals is None:
            self._draft_topk_vals = ttnn.clone(topk_vals, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            self._draft_topk_ids = ttnn.clone(topk_ids, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.copy(topk_vals, self._draft_topk_vals)
        ttnn.copy(topk_ids, self._draft_topk_ids)
        ttnn.copy(hidden_proj, self._draft_hidden_proj)
        ttnn.deallocate(topk_vals)
        ttnn.deallocate(topk_ids)
        ttnn.deallocate(hidden_proj)

    def _refresh_verify(self, token_ids: torch.Tensor, *, force_single: bool = False):
        real_p = 1 if (force_single or not self.use_dflash) else self.dflash_config.block_size
        if int(token_ids.numel()) != real_p:
            raise ValueError(f"Traced verify requires exactly {real_p} input tokens")
        embeddings = self._normalized_embeddings(token_ids.reshape(1, real_p))
        embeddings = torch.nn.functional.pad(embeddings, (0, 0, 0, PHYSICAL_VERIFY_TOKENS - real_p))
        self._copy_to_device(
            self._verify_hidden,
            embeddings.unsqueeze(0),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
        )
        positions = torch.zeros(1, PHYSICAL_VERIFY_TOKENS, dtype=torch.int32)
        positions[0, :real_p] = torch.arange(
            self._decode_absolute_position,
            self._decode_absolute_position + real_p,
            dtype=torch.int32,
        )
        self._copy_to_device(
            self._verify_position_idx,
            positions,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        cur_pos = torch.full((PHYSICAL_VERIFY_TOKENS,), -1, dtype=torch.int32)
        cur_pos[:real_p] = positions[0, :real_p]
        self._copy_to_device(
            self._verify_cur_pos,
            cur_pos,
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        self._ensure_linear_cand_mask()

    def _refresh_verify_tree(self, tree: tuple[list[int], list[int], list[int]], start: int):
        y, parent, depth = tree
        if len(y) != PHYSICAL_VERIFY_TOKENS:
            raise ValueError(f"Tree verify requires {PHYSICAL_VERIFY_TOKENS} nodes, got {len(y)}")
        embeddings = self._normalized_embeddings(torch.tensor(y, dtype=torch.long).reshape(1, PHYSICAL_VERIFY_TOKENS))
        self._copy_to_device(
            self._verify_hidden,
            embeddings.unsqueeze(0),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
        )
        pos = torch.tensor(depth, dtype=torch.int32) + int(start)
        self._copy_to_device(
            self._verify_position_idx,
            pos.reshape(1, PHYSICAL_VERIFY_TOKENS),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        self._copy_to_device(
            self._verify_cur_pos,
            pos,
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        meta_vals = [int(start), int(self._tree_prev), int(self._tree_winner)] + list(depth) + [0] + list(parent[1:])
        meta_vals.extend([0] * (96 - len(meta_vals)))
        meta = torch.tensor([meta_vals], dtype=torch.int32)
        self._copy_to_device(self._tree_meta, meta, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
        self._copy_to_device(
            self._verify_cand_mask,
            build_tree_cand_mask(parent, PHYSICAL_VERIFY_TOKENS),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
        )
        self._verify_cand_mask_mode = -1

        pg = int(start) // KV_PAGE_SIZE
        if pg != self._tree_last_pg:
            cols = int(self._decode_page_table_cpu.shape[1])
            if self._tree_last_pg >= 0:
                old_end = min(self._tree_last_pg + 2, cols)
                self._decode_page_table_cpu[16:, self._tree_last_pg : old_end] = self._decode_page_table_base[
                    16:, self._tree_last_pg : old_end
                ]
                if self.model.swa_ring_pages > 0:
                    self._swa_decode_page_table_cpu[16:, self._tree_last_pg : old_end] = self._swa_decode_page_table_base[
                        16:, self._tree_last_pg : old_end
                    ]
            g_base = self.model.global_tree_scratch_base
            g_scratch = torch.arange(g_base, g_base + 32, dtype=torch.int32).reshape(16, 2)
            end = min(pg + 2, cols)
            self._decode_page_table_cpu[16:, pg:end] = g_scratch[:, : end - pg]
            self._copy_to_device(
                self.decode_page_table,
                self._decode_page_table_cpu,
                dtype=ttnn.int32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
            )
            if self.model.swa_ring_pages > 0:
                s_base = self.model.swa_tree_scratch_base
                s_scratch = torch.arange(s_base, s_base + 32, dtype=torch.int32).reshape(16, 2)
                self._swa_decode_page_table_cpu[16:, pg:end] = s_scratch[:, : end - pg]
                self._copy_to_device(
                    self.swa_decode_page_table,
                    self._swa_decode_page_table_cpu,
                    dtype=ttnn.int32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                )
            self._tree_last_pg = pg

    def _verify_trace_forward(self, *, force_single: bool = False):
        use_aux = self.use_dflash and not force_single
        use_tree = bool(use_aux and self._active_tree_verify)
        real_p = PHYSICAL_VERIFY_TOKENS if use_tree else (self.dflash_config.block_size if use_aux else 1)
        use_fast_argmax = self.model.fast_head is not None and not self.lm_head_cpu_rescore
        rope_packed = {}
        for layer_type, (cos_cache, sin_cache) in self.model.rope_caches_2d.items():
            cos = ttnn.unsqueeze_to_4D(
                ttnn.embedding(self._verify_position_idx, cos_cache, layout=ttnn.TILE_LAYOUT)
            )
            sin = ttnn.unsqueeze_to_4D(
                ttnn.embedding(self._verify_position_idx, sin_cache, layout=ttnn.TILE_LAYOUT)
            )
            rope_packed[layer_type] = (cos, sin)
        hidden = ttnn.clone(self._verify_hidden, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        packed = {
            "p": PHYSICAL_VERIFY_TOKENS,
            "real_p": real_p,
            "position_idx": self._verify_position_idx,
            "cur_pos": self._verify_cur_pos,
            "page_index": self._decode_absolute_position // KV_PAGE_SIZE,
            "page_offset": self._decode_absolute_position % KV_PAGE_SIZE,
            "rope_packed": rope_packed,
            "page_table": self.decode_page_table,
            "swa_page_table": self.swa_decode_page_table,
            "retain_tail": False,
            "cand_mask": self._verify_cand_mask,
        }
        if use_tree:
            packed["tree_meta"] = self._tree_meta
        use_fast_topk_rescore = (
            self.lm_head_cpu_rescore
            and self.model.fast_head is not None
            and self.lm_head_rescore_k <= 16
            and real_p <= 32
        )
        if use_fast_topk_rescore and self._verify_topk_vals is None:
            n = PHYSICAL_VERIFY_TOKENS * 16
            self._verify_topk_vals = ttnn.empty(
                [1, 1, 1, n],
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.mesh_device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            self._verify_topk_ids = ttnn.empty(
                [1, 1, 1, n],
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.mesh_device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        out = self.model(
            hidden,
            is_decode=True,
            packed=packed,
            return_aux_hidden=use_aux,
            return_final_hidden=self.lm_head_cpu_rescore,
            argmax_ids_out=self._verify_ids if use_fast_argmax else None,
            topk_out=(self._verify_topk_vals, self._verify_topk_ids) if use_fast_topk_rescore else None,
        )
        if use_aux:
            logits, final_hidden, taps = out
        elif self.lm_head_cpu_rescore:
            logits, final_hidden = out
            taps = ()
        else:
            logits = out
            final_hidden = None
            taps = ()
        if use_fast_topk_rescore:
            ttnn.copy(final_hidden, self._verify_final_hidden)
            ttnn.deallocate(final_hidden)
        elif self.lm_head_cpu_rescore:
            topk_vals, topk_ids, _ = device_chunked_topk(logits, self.model.vocab_size)
            ttnn.deallocate(logits)
            if self._verify_topk_vals is None:
                self._verify_topk_vals = ttnn.clone(topk_vals, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                self._verify_topk_ids = ttnn.clone(topk_ids, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.copy(topk_vals, self._verify_topk_vals)
            ttnn.copy(topk_ids, self._verify_topk_ids)
            ttnn.copy(final_hidden, self._verify_final_hidden)
            ttnn.deallocate(topk_vals)
            ttnn.deallocate(topk_ids)
            ttnn.deallocate(final_hidden)
        elif not use_fast_argmax:
            logits_rm = ttnn.untilize(logits, use_multicore=True)
            ttnn.deallocate(logits)
            ids = ttnn.argmax(logits_rm, dim=-1, keepdim=True)
            ttnn.deallocate(logits_rm)
            ttnn.assign(ids, self._verify_ids)
            ttnn.deallocate(ids)
        for tap, destination in zip(taps, self._verify_taps):
            ttnn.assign(tap, destination)
            ttnn.deallocate(tap)
        for cos, sin in rope_packed.values():
            ttnn.deallocate(cos)
            ttnn.deallocate(sin)

    def _append_trace_forward(self):
        # Keep 16-row `th=16` streaming layout for DFlash2 fc (33280->6656, 1.06 MB L1) and kv_proj.
        # In tree mode, multiply by the 1-tile one-hot gather matrix `_tree_gather` [32,32] so the
        # <=16 winning tree nodes land in rows 0..len(visited)-1 at consecutive positions `_draft_position_idx`.
        rope_cos, rope_sin = self.model.rope_caches_2d["sliding_attention"]
        cos_a = ttnn.unsqueeze_to_4D(ttnn.embedding(self._draft_position_idx, rope_cos, layout=ttnn.TILE_LAYOUT))
        sin_a = ttnn.unsqueeze_to_4D(ttnn.embedding(self._draft_position_idx, rope_sin, layout=ttnn.TILE_LAYOUT))
        combined = ttnn.concat(list(self._verify_taps), dim=3)
        if self._active_tree_verify:
            gathered = ttnn.matmul(
                self._tree_gather,
                combined,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                compute_kernel_config=self._tree_gather_ck,
            )
            ttnn.deallocate(combined)
            combined = gathered
        self.drafter.fixed_append_forward(
            self.fixed_anchor_caches,
            combined,
            self._anchor_write_pos,
            cos_a=cos_a,
            sin_a=sin_a,
            block=self.dflash_config.block_size,
        )
        ttnn.deallocate(combined)
        ttnn.deallocate(cos_a)
        ttnn.deallocate(sin_a)

    def _capture_decode_traces(self):
        if not self.use_trace:
            return
        if self._decode_trace_ids:
            raise RuntimeError("Decode traces are already active")
        if self.use_dflash:
            masked_draft = torch.full((1, self.dflash_config.block_size), -1, dtype=torch.int32)
            masked_anchor = torch.full((1, self.dflash_config.block_size), -1, dtype=torch.int32)
            self._copy_to_device(self._draft_write_pos, masked_draft, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)
            self._copy_to_device(self._anchor_write_pos, masked_anchor, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)
            if self._active_tree_verify:
                self._tree_prev = 0
                self._tree_winner = 0
                dummy_y = [0] * PHYSICAL_VERIFY_TOKENS
                dummy_par = [-1] + list(range(15)) + [0] * 16
                dummy_dep = list(range(16)) + [1] * 16
                self._refresh_verify_tree((dummy_y, dummy_par, dummy_dep), self._decode_absolute_position)
            else:
                empty_verify = torch.zeros(self.dflash_config.block_size, dtype=torch.long)
                self._refresh_verify(empty_verify)
            self._flush_host_copies()
            ttnn.synchronize_device(self.mesh_device)
            if self.trace_mode == "verify":
                forwards = [("verify", self._verify_trace_forward)]
            else:
                forwards = [
                    ("draft", self._draft_trace_forward),
                    ("verify", self._verify_trace_forward),
                    ("append", self._append_trace_forward),
                ]
            if self.spec_min_accept > 0.0:
                forwards.append(("verify_1", lambda: self._verify_trace_forward(force_single=True)))
        else:
            empty_verify = torch.zeros(1, dtype=torch.long)
            self._refresh_verify(empty_verify)
            self._flush_host_copies()
            ttnn.synchronize_device(self.mesh_device)
            forwards = (("verify", self._verify_trace_forward),)

        for _, forward in forwards:
            forward()
            ttnn.synchronize_device(self.mesh_device)
        trace_ids: dict[str, int] = {}
        for name, forward in forwards:
            trace_id = ttnn.begin_trace_capture(self.mesh_device, cq_id=0)
            try:
                forward()
            except Exception:
                ttnn.end_trace_capture(self.mesh_device, trace_id, cq_id=0)
                ttnn.release_trace(self.mesh_device, trace_id)
                for captured_id in trace_ids.values():
                    ttnn.release_trace(self.mesh_device, captured_id)
                raise
            ttnn.end_trace_capture(self.mesh_device, trace_id, cq_id=0)
            trace_ids[name] = trace_id
        ttnn.synchronize_device(self.mesh_device)
        if self.tree_verify:
            self._tree_prev = 0
            self._tree_winner = 0
        self._decode_trace_ids = trace_ids

    def _release_decode_traces(self):
        for trace_id in self._decode_trace_ids.values():
            ttnn.release_trace(self.mesh_device, trace_id)
        self._decode_trace_ids = {}

    def _read_ids(self, tensor, count: int) -> list[int]:
        host = ttnn.to_torch(tensor)
        return host.reshape(-1)[:count].to(torch.int64).tolist()

    def _read_verify_top1(self, count: int) -> list[int]:
        if not self.lm_head_cpu_rescore:
            return self._read_ids(self._verify_ids, count)
        hidden_host = ttnn.to_torch(self._verify_final_hidden)[0, 0, :count].float()
        if int(self._verify_topk_ids.shape[2]) == 1 and int(self._verify_topk_ids.shape[3]) % 16 == 0:
            n_rows = int(self._verify_topk_ids.shape[3]) // 16
            cand_ids = ttnn.to_torch(self._verify_topk_ids).reshape(n_rows, 16)[:count, : self.lm_head_rescore_k].to(
                torch.int64
            )
        else:
            # Read BF16 tensors before UINT16 top-k indices (Blackhole ttnn 0.84.0 readback rule).
            vals_host = ttnn.to_torch(self._verify_topk_vals)[0, 0, :count]
            ids_host = ttnn.to_torch(self._verify_topk_ids)[0, 0, :count]
            _, cand_ids = merge_chunked_topk(
                vals_host,
                ids_host,
                self._verify_topk_offsets,
                vocab_size=self.model.vocab_size,
                k=self.lm_head_rescore_k,
                k_chunk=TOPK_PER_CHUNK,
            )
        unique_ids, inv = torch.unique(cand_ids.reshape(-1), return_inverse=True)
        if self._lm_head_weight_cpu is not None:
            cand_w = self._lm_head_weight_cpu.index_select(0, unique_ids).float()
        elif hasattr(self.model._state_dict, "get_tensor_rows"):
            cand_w = self.model._state_dict.get_tensor_rows("lm_head.weight", unique_ids).float()
        else:
            cand_w = self.model._state_dict["lm_head.weight"].index_select(0, unique_ids).float()
        inv_2d = inv.reshape(count, self.lm_head_rescore_k)
        row_w = cand_w[inv_2d]  # [count, K, H]
        scores = torch.einsum("bh,bkh->bk", hidden_host, row_w)
        best_idx = scores.argmax(dim=-1)
        return cand_ids.gather(-1, best_idx.unsqueeze(-1)).squeeze(-1).tolist()

    def _append_fixed_anchors(self, committed_count: int, *, tree_nodes: list[int] | None = None):
        block = self.dflash_config.block_size
        if tree_nodes is not None:
            committed_count = len(tree_nodes)
            gather = torch.zeros(1, 1, PHYSICAL_VERIFY_TOKENS, PHYSICAL_VERIFY_TOKENS, dtype=torch.bfloat16)
            for step_k, row_idx in enumerate(tree_nodes):
                gather[0, 0, step_k, int(row_idx)] = 1.0
            self._copy_to_device(self._tree_gather, gather, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        write_pos = torch.full((1, block), -1, dtype=torch.int32)
        if committed_count > 0:
            write_pos[0, :committed_count] = torch.arange(
                self._fixed_anchor_length,
                self._fixed_anchor_length + committed_count,
                dtype=torch.int32,
            )
        self._copy_to_device(
            self._anchor_write_pos,
            write_pos,
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        self._flush_host_copies()
        if "append" in self._decode_trace_ids:
            ttnn.execute_trace(self.mesh_device, self._decode_trace_ids["append"], cq_id=0, blocking=True)
        else:
            self._append_trace_forward()
        self._fixed_anchor_length += committed_count
        self._decode_absolute_position += committed_count

    def _append_prompt_tokens(
        self,
        token_ids: list[int],
        *,
        vision_embeds: torch.Tensor | None = None,
    ) -> tuple[int, int, int]:
        offset = 0
        vision_offset = 0
        next_token = self.cached_next_token
        chunked_tokens = 0
        packed_tokens = 0
        packed_block = self.dflash_config.block_size if self.use_dflash else 16
        while offset < len(token_ids):
            position = len(self.cached_token_ids)
            remaining = len(token_ids) - offset
            if position % PREFILL_ALIGNMENT == 0 and remaining >= PREFILL_ALIGNMENT:
                chunk_len = min(self.prefill_chunk_size, (remaining // PREFILL_ALIGNMENT) * PREFILL_ALIGNMENT)
                processed = token_ids[offset : offset + chunk_len]
                chunk_ids = torch.tensor(processed, dtype=torch.long).reshape(1, -1)
                needs_next_token = offset + chunk_len == len(token_ids)
                use_fast_id = needs_next_token and self.model.fast_head is not None
                if vision_embeds is not None:
                    emb_host, vision_offset = self._embed_with_vision(chunk_ids, vision_embeds, vision_offset)
                    chunk_hidden = self._to_tt(emb_host.unsqueeze(0))
                else:
                    chunk_hidden = self.model.embed_input_ids(chunk_ids)
                out = self.model(
                    chunk_hidden,
                    is_decode=False,
                    packed={
                        "page_table": self.model.page_table,
                        "swa_page_table": self.model.swa_page_table,
                        "chunk_start": position,
                        "logical_length": chunk_len,
                    },
                    return_aux_hidden=self.use_dflash,
                    last_token_only=needs_next_token,
                    compute_logits=needs_next_token,
                    argmax_ids_out=self._verify_ids if use_fast_id else None,
                )
                if self.use_dflash:
                    logits_tt, _, taps = out
                    prompt_aux = self._slice_and_concat_taps(taps, chunk_len)
                    self.drafter.append_anchors(self.anchor_cache, prompt_aux)
                    ttnn.deallocate(prompt_aux)
                else:
                    logits_tt = out
                if needs_next_token:
                    next_token = self._read_ids(self._verify_ids, 1)[0] if use_fast_id else self._top1_at(logits_tt, 0)
                chunked_tokens += chunk_len
            else:
                until_aligned = PREFILL_ALIGNMENT - (position % PREFILL_ALIGNMENT)
                use_wide_pack = (not self.model.stream_decode) and (
                    (position % PREFILL_ALIGNMENT != 0 and remaining >= until_aligned)
                    or (position >= self.prefill_chunk_size and remaining <= PHYSICAL_VERIFY_TOKENS)
                )
                packed_capacity = PHYSICAL_VERIFY_TOKENS if use_wide_pack else packed_block
                append_len = min(packed_capacity, remaining, until_aligned)
                processed = token_ids[offset : offset + append_len]
                chunk_ids = torch.tensor(processed, dtype=torch.long)
                pre_emb = None
                if vision_embeds is not None:
                    pre_emb, vision_offset = self._embed_with_vision(
                        chunk_ids.reshape(1, append_len), vision_embeds, vision_offset
                    )
                hidden, packed = self._packed_verify_inputs(chunk_ids, position, precomputed_embeddings=pre_emb)
                needs_next_token = offset + append_len == len(token_ids)
                use_fast_id = needs_next_token and self.model.fast_head is not None
                out = self.model(
                    hidden,
                    is_decode=True,
                    packed=packed,
                    return_aux_hidden=self.use_dflash,
                    last_token_only=needs_next_token,
                    compute_logits=needs_next_token,
                    argmax_ids_out=self._verify_ids if use_fast_id else None,
                )
                self.model.commit_decode_tails(append_len)
                if self.use_dflash:
                    logits_tt, _, taps = out
                    prompt_aux = self._slice_and_concat_taps(taps, append_len)
                    self.drafter.append_anchors(self.anchor_cache, prompt_aux)
                    ttnn.deallocate(prompt_aux)
                else:
                    logits_tt = out
                if needs_next_token:
                    next_token = self._read_ids(self._verify_ids, 1)[0] if use_fast_id else self._top1_at(logits_tt, 0)
                self._release_packed_inputs(packed)
                packed_tokens += append_len

            self.cached_token_ids.extend(processed)
            offset += len(processed)

        if self.use_dflash and self.anchor_cache.length != len(self.cached_token_ids):
            raise RuntimeError("Target and DFlash2 cache positions diverged during prefill")
        if next_token is None:
            raise RuntimeError("Cannot generate from an empty prompt cache")
        self.cached_next_token = next_token
        return next_token, chunked_tokens, packed_tokens

    def prefill_into_pages(
        self,
        token_ids: list[int],
        pages: list[int],
        *,
        ids_out_tt,
        vision_embeds: torch.Tensor | None = None,
    ) -> tuple[int | None, int, list[int]]:
        """Prefill 64-aligned prefix chunks into disjoint physical KV pages.

        Returns `(first_tok_or_None, chunked_tokens, remaining_tail_tokens)`.
        Any unaligned `< 64` tail is returned for parallel stepping inside the
        `tree_mode=3` continuous-batch trace (100% exact KV page isolation).
        """
        if not token_ids:
            raise ValueError("Cannot prefill empty prompt")
        aligned_len = (len(token_ids) // PREFILL_ALIGNMENT) * PREFILL_ALIGNMENT
        if aligned_len == 0:
            return None, 0, list(token_ids)

        pt_1_host = torch.tensor(pages, dtype=torch.int32).reshape(1, -1)
        pt_1_tt = self._to_tt(pt_1_host, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)
        self.model.reset_prefill_state()
        offset = 0
        vision_offset = 0
        next_token: int | None = None
        try:
            while offset < aligned_len:
                chunk_len = min(self.prefill_chunk_size, aligned_len - offset)
                processed = token_ids[offset : offset + chunk_len]
                chunk_ids = torch.tensor(processed, dtype=torch.long).reshape(1, -1)
                needs_next = (offset + chunk_len == len(token_ids))
                use_fast_id = needs_next and self.model.fast_head is not None
                if vision_embeds is not None:
                    emb_host, vision_offset = self._embed_with_vision(chunk_ids, vision_embeds, vision_offset)
                    chunk_hidden = self._to_tt(emb_host.unsqueeze(0))
                else:
                    chunk_hidden = self.model.embed_input_ids(chunk_ids)
                logits_tt = self.model(
                    chunk_hidden,
                    is_decode=False,
                    packed={
                        "page_table": pt_1_tt,
                        "swa_page_table": pt_1_tt,
                        "chunk_start": offset,
                        "logical_length": chunk_len,
                    },
                    return_aux_hidden=False,
                    last_token_only=needs_next,
                    compute_logits=needs_next,
                    argmax_ids_out=ids_out_tt if use_fast_id else None,
                )
                if needs_next:
                    next_token = self._read_ids(ids_out_tt, 1)[0] if use_fast_id else self._top1_at(logits_tt, 0)
                offset += chunk_len
            ttnn.synchronize_device(self.mesh_device)
        finally:
            ttnn.deallocate(pt_1_tt)
        return next_token, aligned_len, list(token_ids[aligned_len:])

    def prefill_only(
        self,
        prompt: str | list[dict],
        *,
        tools: list[dict] | None = None,
        reasoning_strength: str = "low",
        tool_namespace_descriptions: dict[str, str] | None = None,
        current_date: str | None = None,
        knowledge_cutoff: str | None = None,
        images: list | None = None,
    ) -> dict:
        """Warm the prefix KV cache and host LRU snapshot without running decode."""
        started = time.perf_counter()
        input_ids, vision_embeds = self._tokenize_and_encode(
            prompt,
            tools=tools,
            reasoning_strength=reasoning_strength,
            tool_namespace_descriptions=tool_namespace_descriptions,
            current_date=current_date,
            knowledge_cutoff=knowledge_cutoff,
            images=images,
        )
        prompt_tokens = [int(t) for t in input_ids[0].tolist()]
        if len(prompt_tokens) + 32 > self.max_seq_len:
            raise ValueError("Prompt exceeds max_seq_len")
        if vision_embeds is not None:
            self._reset_session_cache()
            prefix_reused = 0
        else:
            prefix_reused = self._reuse_or_reset_prefix(prompt_tokens)
        suffix = prompt_tokens[prefix_reused:]
        prefill_started = time.perf_counter()
        if suffix:
            self._append_prompt_tokens(suffix, vision_embeds=vision_embeds)
            ttnn.synchronize_device(self.mesh_device)
        prefill_seconds = time.perf_counter() - prefill_started if suffix else 0.0
        if vision_embeds is None:
            self._maybe_save_prefix_snapshot(prompt_tokens)
        return {
            "prompt_tokens": len(prompt_tokens),
            "cached_tokens": prefix_reused,
            "prefilled_tokens": len(suffix),
            "prefill_seconds": round(prefill_seconds, 4),
            "elapsed_seconds": round(time.perf_counter() - started, 4),
        }

    def _target_only_decode(
        self,
        bonus: int,
        max_new_tokens: int,
        on_token_ids: Callable[[list[int]], None] | None = None,
    ):
        generated = [bonus]
        if on_token_ids:
            on_token_ids(list(generated))
        eos_ids = self.eos_token_ids
        while len(generated) < max_new_tokens and generated[-1] not in eos_ids:
            verify_ids = torch.tensor([bonus], dtype=torch.long)
            self._refresh_verify(verify_ids)
            self._flush_host_copies()
            if "verify" in self._decode_trace_ids:
                ttnn.execute_trace(self.mesh_device, self._decode_trace_ids["verify"], cq_id=0, blocking=True)
            else:
                self._verify_trace_forward()
            target_top1 = self._read_verify_top1(1)
            self._decode_absolute_position += 1
            self.cached_token_ids.append(bonus)
            bonus = int(target_top1[0])
            self.cached_next_token = bonus
            generated.append(bonus)
            if on_token_ids:
                on_token_ids(list(generated))
        return generated[:max_new_tokens], []

    def _speculative_decode(
        self,
        bonus: int,
        max_new_tokens: int,
        on_token_ids: Callable[[list[int]], None] | None = None,
    ):
        generated = [bonus]
        if on_token_ids:
            on_token_ids(list(generated))
        accepted_counts = []
        eos_ids = self.eos_token_ids
        profile_breakdown = os.getenv("MUSE_DECODE_BREAKDOWN") == "1"
        breakdown = {"draft": 0.0, "select": 0.0, "verify": 0.0, "readback": 0.0, "commit": 0.0}
        if self.use_trace and "verify" not in self._decode_trace_ids:
            raise RuntimeError("Traced AR decode requires captured verify trace")

        def stage_start():
            if not profile_breakdown:
                return 0.0
            ttnn.synchronize_device(self.mesh_device)
            return time.perf_counter()

        def stage_end(name, started):
            if profile_breakdown:
                ttnn.synchronize_device(self.mesh_device)
                breakdown[name] += time.perf_counter() - started

        self._tree_prev = 0
        self._tree_winner = 0
        ngram = (
            PromptNgramDrafter(block_size=self.dflash_config.block_size)
            if self.prompt_ngram
            else None
        )
        if ngram is not None:
            ngram.reset(self.cached_token_ids)
        ngram_hits = 0
        ngram_accepted = 0
        while len(generated) < max_new_tokens and generated[-1] not in eos_ids:
            used_ngram = False
            ngram_match_idx: int | None = None
            if ngram is not None:
                if self._active_tree_verify:
                    hit = ngram.propose_tree(bonus, tree_size=PHYSICAL_VERIFY_TOKENS)
                    if hit is not None:
                        tree, ngram_match_idx = hit
                        used_ngram = True
                else:
                    hit = ngram.propose_linear(bonus)
                    if hit is not None:
                        drafts, ngram_match_idx = hit
                        used_ngram = True

            if used_ngram:
                ngram_hits += 1
            else:
                draft_started = stage_start()
                self._refresh_fixed_draft(bonus)
                self._flush_host_copies()
                if "draft" in self._decode_trace_ids:
                    ttnn.execute_trace(self.mesh_device, self._decode_trace_ids["draft"], cq_id=0, blocking=True)
                    topk_vals, topk_ids, hidden_proj = (
                        self._draft_topk_vals,
                        self._draft_topk_ids,
                        self._draft_hidden_proj,
                    )
                else:
                    topk_vals, topk_ids, hidden_proj = self._fixed_draft_forward()
                stage_end("draft", draft_started)

                select_started = stage_start()
                if self._active_tree_verify:
                    tree = self.drafter.select_draft_tree(
                        topk_vals, topk_ids, hidden_proj, bonus, temp=self.tree_temp, tree_size=PHYSICAL_VERIFY_TOKENS
                    )
                else:
                    drafts = self.drafter.select_draft_tokens(topk_vals, topk_ids, hidden_proj, bonus)
                if "draft" not in self._decode_trace_ids:
                    ttnn.deallocate(topk_vals)
                    ttnn.deallocate(topk_ids)
                    ttnn.deallocate(hidden_proj)
                stage_end("select", select_started)

            verify_started = stage_start()
            start_pos = self._decode_absolute_position
            if self._active_tree_verify:
                self._refresh_verify_tree(tree, start_pos)
            else:
                verify_ids = torch.tensor([bonus] + drafts, dtype=torch.long)
                self._refresh_verify(verify_ids)
            self._flush_host_copies()
            if "verify" in self._decode_trace_ids:
                ttnn.execute_trace(self.mesh_device, self._decode_trace_ids["verify"], cq_id=0, blocking=True)
            else:
                self._verify_trace_forward()
            stage_end("verify", verify_started)

            readback_started = stage_start()
            target_top1 = self._read_verify_top1(
                PHYSICAL_VERIFY_TOKENS if self._active_tree_verify else self.dflash_config.block_size
            )
            stage_end("readback", readback_started)

            room = max_new_tokens - len(generated)
            if self._active_tree_verify:
                emitted, visited = accept_tree(tree, target_top1, limit=room, eos=eos_ids)
                matches = len(visited) - 1
                accepted_counts.append(matches)
                if used_ngram:
                    if matches > 0:
                        ngram_accepted += matches
                    if ngram is not None:
                        ngram.mark_outcome(ngram_match_idx, matches)
                self._tree_prev = start_pos
                self._tree_winner = int(visited[-1])
                commit_started = stage_start()
                self._append_fixed_anchors(len(visited), tree_nodes=visited)
                stage_end("commit", commit_started)
                committed_ids = [tree[0][idx] for idx in visited]
                self.cached_token_ids.extend(committed_ids)
                if ngram is not None:
                    ngram.feed(committed_ids)
                self.cached_next_token = int(emitted[-1])
                generated.extend(emitted)
                if len(generated) >= max_new_tokens or generated[-1] in eos_ids:
                    if on_token_ids:
                        on_token_ids(list(generated[:max_new_tokens]))
                    break
                bonus = int(emitted[-1])
                if on_token_ids:
                    on_token_ids(list(generated))
            else:
                matches = 0
                while matches < len(drafts) and drafts[matches] == target_top1[matches]:
                    matches += 1
                accepted_counts.append(matches)
                if used_ngram:
                    if matches > 0:
                        ngram_accepted += matches
                    if ngram is not None:
                        ngram.mark_outcome(ngram_match_idx, matches)

                accepted_count = min(matches, room)
                for index, token in enumerate(drafts[:accepted_count]):
                    if token in eos_ids:
                        accepted_count = index + 1
                        break
                committed_inputs = accepted_count + 1
                commit_started = stage_start()
                self._append_fixed_anchors(committed_inputs)
                stage_end("commit", commit_started)
                committed_ids = [bonus] + drafts[:accepted_count]
                self.cached_token_ids.extend(committed_ids)
                if ngram is not None:
                    ngram.feed(committed_ids)
                self.cached_next_token = int(target_top1[committed_inputs - 1])

                accepted = drafts[:accepted_count]
                generated.extend(accepted)
                if len(generated) >= max_new_tokens or any(token in eos_ids for token in accepted):
                    if on_token_ids:
                        on_token_ids(list(generated[:max_new_tokens]))
                    break
                bonus = int(target_top1[matches])
                generated.append(bonus)
                if on_token_ids:
                    on_token_ids(list(generated))

            # Optional prose auto-backoff: if rolling acceptance drops below spec_min_accept,
            # switch to traced 1-token target-only decode for the remainder of this completion.
            if (
                self.spec_min_accept > 0.0
                and len(accepted_counts) >= self.spec_backoff_window
                and (sum(accepted_counts[-self.spec_backoff_window :]) / self.spec_backoff_window) < self.spec_min_accept
            ):
                self._finalize_tree_state()
                while len(generated) < max_new_tokens and generated[-1] not in eos_ids:
                    verify_ids = torch.tensor([bonus], dtype=torch.long)
                    self._refresh_verify(verify_ids, force_single=True)
                    self._flush_host_copies()
                    if "verify_1" in self._decode_trace_ids:
                        ttnn.execute_trace(self.mesh_device, self._decode_trace_ids["verify_1"], cq_id=0, blocking=True)
                    else:
                        self._verify_trace_forward(force_single=True)
                    target_top1 = self._read_verify_top1(1)
                    self._decode_absolute_position += 1
                    self.cached_token_ids.append(bonus)
                    bonus = int(target_top1[0])
                    self.cached_next_token = bonus
                    generated.append(bonus)
                    if on_token_ids:
                        on_token_ids(list(generated))
                break

        # Tree canonical promotion runs in generate()'s finally block after traces are released
        # (only run inline here when backing off mid-generation to 1-token verify_1).

        generated = generated[:max_new_tokens]
        for index, token in enumerate(generated):
            if token in eos_ids:
                generated = generated[: index + 1]
                break
        if profile_breakdown:
            cycles = len(accepted_counts)
            total = sum(breakdown.values())
            print(
                "decode breakdown: "
                + "; ".join(f"{name}={seconds:.6f}s" for name, seconds in breakdown.items())
                + f"; total={total:.6f}s; cycles={cycles}; generated={len(generated)}; "
                + f"accepted={sum(accepted_counts)}",
                flush=True,
            )
        return generated, accepted_counts, ngram_hits, ngram_accepted

    @staticmethod
    def _common_prefix_len(a: list[int], b: list[int]) -> int:
        n = min(len(a), len(b))
        i = 0
        while i < n and a[i] == b[i]:
            i += 1
        return i

    @staticmethod
    def _snapshot_nbytes(entry: dict) -> int:
        total = 0
        kv = entry["kv"]
        for k, v in kv["global_pages"].values():
            total += k.numel() * k.element_size() + v.numel() * v.element_size()
        for _, k, v in kv["swa_pages"].values():
            total += k.numel() * k.element_size() + v.numel() * v.element_size()
        df = entry.get("dflash")
        if df:
            for pair in df["layers"]:
                if pair is not None:
                    total += pair[0].numel() * pair[0].element_size() + pair[1].numel() * pair[1].element_size()
        return total

    def _maybe_save_prefix_snapshot(self, prompt_tokens: list[int]):
        if self.prefix_cache_snapshots <= 0:
            return
        snap_len = (len(prompt_tokens) // PREFILL_ALIGNMENT) * PREFILL_ALIGNMENT
        if snap_len < 256:
            return
        key = tuple(prompt_tokens[:snap_len])
        if key in self._prefix_snapshots:
            self._prefix_snapshots.move_to_end(key)
            return
        kv_snap = self.model.snapshot_kv_to_host(snap_len)
        df_snap = None
        if self.use_dflash:
            # Snapshot anchor cache at snap_len if exact; if prompt_tokens had unaligned tail,
            # clone & rewind to snap_len so restored anchor cache aligns cleanly with snap_len.
            if self.anchor_cache.length == snap_len:
                df_snap = self.drafter.snapshot_anchor_cache_to_host(self.anchor_cache)
            else:
                tmp = self.drafter.clone_anchor_cache(self.anchor_cache)
                if self.drafter.rewind_anchor_cache(tmp, snap_len):
                    df_snap = self.drafter.snapshot_anchor_cache_to_host(tmp)
                self.drafter.clear_anchor_cache(tmp)
                if df_snap is None:
                    return
        entry = {"tokens": key, "kv": kv_snap, "dflash": df_snap}
        nbytes = self._snapshot_nbytes(entry)
        if nbytes > DEFAULT_PREFIX_SNAPSHOT_BUDGET_BYTES:
            return
        while (
            len(self._prefix_snapshots) >= self.prefix_cache_snapshots
            or self._prefix_snapshot_bytes + nbytes > DEFAULT_PREFIX_SNAPSHOT_BUDGET_BYTES
        ) and self._prefix_snapshots:
            _, evicted = self._prefix_snapshots.popitem(last=False)
            self._prefix_snapshot_bytes -= evicted["nbytes"]
        entry["nbytes"] = nbytes
        self._prefix_snapshots[key] = entry
        self._prefix_snapshot_bytes += nbytes

    def _reuse_or_reset_prefix(self, prompt_tokens: list[int]) -> int:
        cur_len = len(self.cached_token_ids)
        lcp = self._common_prefix_len(self.cached_token_ids, prompt_tokens)
        # Case A: exact full continuation of current device cache
        if cur_len > 0 and lcp == cur_len:
            return cur_len

        # Case B: in-DRAM page-aligned LCP rollback (zero host copy!)
        max_rewind = max(0, len(prompt_tokens) - 1)
        raw_lcp = min(lcp, max_rewind)
        # When >=1 full chunk remains to prefill, align rollback to 512 tokens so chunked
        # SDPA keeps maximum tile sizes (q_chunk=256, k_chunk=512) and avoids cold JIT variants.
        align = 512 if (len(prompt_tokens) - raw_lcp) >= self.prefill_chunk_size else PREFILL_ALIGNMENT
        aligned_lcp = (raw_lcp // align) * align
        swa_window = int(self.model_args.sliding_window or 0)
        ring_tokens = self.model.swa_ring_pages * KV_PAGE_SIZE
        in_dram_ok = aligned_lcp > 0 and (
            ring_tokens == 0 or (cur_len - max(0, aligned_lcp - swa_window)) <= ring_tokens
        )
        if in_dram_ok and self.use_dflash:
            in_dram_ok = aligned_lcp >= self.anchor_cache.start_position

        # Case C: check host-RAM LRU snapshots for a strictly longer page-aligned match
        best_snap_key = None
        best_snap_len = aligned_lcp if in_dram_ok else 0
        for key, entry in self._prefix_snapshots.items():
            slen = len(key)
            if slen <= best_snap_len or slen > max_rewind:
                continue
            if prompt_tokens[:slen] == list(key):
                best_snap_len = slen
                best_snap_key = key

        if best_snap_key is not None:
            entry = self._prefix_snapshots[best_snap_key]
            self._prefix_snapshots.move_to_end(best_snap_key)
            global_already_matches = lcp >= best_snap_len
            self.model.reset_prefill_state()
            self.model.restore_kv_from_host(entry["kv"], restore_global=not global_already_matches)
            if self.use_dflash:
                self.drafter.clear_anchor_cache(self.anchor_cache)
                self.anchor_cache = self.drafter.restore_anchor_cache_from_host(entry["dflash"])
            self.cached_token_ids = list(best_snap_key)
            self.cached_next_token = None
            return best_snap_len

        if in_dram_ok:
            if self.use_dflash and not self.drafter.rewind_anchor_cache(self.anchor_cache, aligned_lcp):
                self._reset_session_cache()
                return 0
            self.model.reset_prefill_state()
            self.cached_token_ids = self.cached_token_ids[:aligned_lcp]
            self.cached_next_token = None
            return aligned_lcp

        self._reset_session_cache()
        return 0

    def generate(
        self,
        prompt: str | list[dict],
        max_new_tokens: int = 32,
        *,
        tools: list[dict] | None = None,
        reasoning_strength: str = "low",
        tool_namespace_descriptions: dict[str, str] | None = None,
        current_date: str | None = None,
        knowledge_cutoff: str | None = None,
        on_token_ids: Callable[[list[int]], None] | None = None,
        images: list | None = None,
    ) -> GenerationResult:
        if max_new_tokens < 1:
            return GenerationResult("", [], [], 0.0, finish_reason="length")
        started = time.perf_counter()
        tokenization_started = time.perf_counter()
        input_ids, vision_embeds = self._tokenize_and_encode(
            prompt,
            tools=tools,
            reasoning_strength=reasoning_strength,
            tool_namespace_descriptions=tool_namespace_descriptions,
            current_date=current_date,
            knowledge_cutoff=knowledge_cutoff,
            images=images,
        )
        tokenization_seconds = time.perf_counter() - tokenization_started
        prompt_tokens = [int(token) for token in input_ids[0].tolist()]
        prompt_len = len(prompt_tokens)
        block_margin = self.dflash_config.block_size if self.use_dflash else 1
        if prompt_len + max_new_tokens + block_margin > self.max_seq_len:
            raise ValueError("Prompt plus generation exceeds max_seq_len")
        if self.use_dflash and max_new_tokens > DFLASH_CACHE_CAPACITY - self.dflash_config.block_size:
            raise ValueError(
                f"One DFlash2 completion supports at most {DFLASH_CACHE_CAPACITY - self.dflash_config.block_size} tokens"
            )
        if vision_embeds is not None:
            self._reset_session_cache()
            prefix_reused = 0
        else:
            prefix_reused = self._reuse_or_reset_prefix(prompt_tokens)
        suffix = prompt_tokens[prefix_reused:]
        prefill_started = time.perf_counter()
        if suffix:
            bonus, chunked_prefill_tokens, packed_prefill_tokens = self._append_prompt_tokens(
                suffix, vision_embeds=vision_embeds
            )
            ttnn.synchronize_device(self.mesh_device)
        else:
            bonus = self.cached_next_token
            chunked_prefill_tokens = 0
            packed_prefill_tokens = 0
        prefill_seconds = time.perf_counter() - prefill_started if suffix else 0.0
        if bonus is None:
            raise RuntimeError("Cached prompt is missing its next-token prediction")
        if vision_embeds is None:
            self._maybe_save_prefix_snapshot(prompt_tokens)

        snapshot_started = time.perf_counter()
        target_prompt_state = self.model.clone_prefill_state()
        dflash_prompt_state = self.drafter.clone_anchor_cache(self.anchor_cache) if self.use_dflash else None
        cache_snapshot_seconds = 0.0
        decode_seconds = 0.0
        self._active_tree_verify = bool(
            self.tree_verify and (self.tree_max_context <= 0 or prompt_len < self.tree_max_context)
        )
        try:
            self._prepare_fixed_decode(max_new_tokens)
            self._capture_decode_traces()
            ttnn.synchronize_device(self.mesh_device)
            cache_snapshot_seconds = time.perf_counter() - snapshot_started
            decode_started = time.perf_counter()
            ngram_hits = 0
            ngram_accepted = 0
            if self.use_dflash:
                generated, accepted_counts, ngram_hits, ngram_accepted = self._speculative_decode(
                    bonus,
                    max_new_tokens,
                    on_token_ids=on_token_ids,
                )
            else:
                generated, accepted_counts = self._target_only_decode(
                    bonus,
                    max_new_tokens,
                    on_token_ids=on_token_ids,
                )
            ttnn.synchronize_device(self.mesh_device)
            decode_seconds = time.perf_counter() - decode_started
        finally:
            if self._decode_trace_ids:
                self._release_decode_traces()
            if self.tree_verify:
                self._finalize_tree_state()
            restore_started = time.perf_counter()
            self.model.restore_prefill_state(target_prompt_state)
            if self.use_dflash:
                self.drafter.clear_anchor_cache(self.anchor_cache)
                self.anchor_cache = dflash_prompt_state
            self.cached_token_ids = list(prompt_tokens)
            self.cached_next_token = bonus
            ttnn.synchronize_device(self.mesh_device)
            cache_snapshot_seconds += time.perf_counter() - restore_started

        parsed = parse_tokenizer_response(
            self.tokenizer,
            generated,
            tools=tools,
            reached_stop_token=bool(generated and generated[-1] in self.eos_token_ids),
        )
        return GenerationResult(
            text=parsed.content or "",
            token_ids=generated,
            accepted_drafts=accepted_counts,
            elapsed_seconds=time.perf_counter() - started,
            reasoning_content=parsed.reasoning_content,
            tool_calls=parsed.tool_calls,
            recipient=parsed.recipient,
            finish_reason=parsed.finish_reason,
            prompt_tokens=prompt_len,
            cached_prompt_tokens=prefix_reused,
            prefilled_prompt_tokens=len(suffix),
            chunked_prefill_tokens=chunked_prefill_tokens,
            packed_prefill_tokens=packed_prefill_tokens,
            tokenization_seconds=tokenization_seconds,
            prefill_seconds=prefill_seconds,
            cache_snapshot_seconds=cache_snapshot_seconds,
            decode_seconds=decode_seconds,
            ngram_hits=ngram_hits,
            ngram_accepted=ngram_accepted,
        )


def _usage(result: GenerationResult) -> dict:
    return {
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": len(result.token_ids),
        "total_tokens": result.prompt_tokens + len(result.token_ids),
        "prompt_tokens_details": {"cached_tokens": result.cached_prompt_tokens},
    }


def _dflash_metrics(result: GenerationResult) -> dict:
    return {
        "accepted_drafts": result.accepted_drafts,
        "mean_accepted": (
            sum(result.accepted_drafts) / len(result.accepted_drafts) if result.accepted_drafts else 0.0
        ),
        "elapsed_seconds": result.elapsed_seconds,
        "tokens_per_second": result.tokens_per_second,
        "prefilled_prompt_tokens": result.prefilled_prompt_tokens,
        "chunked_prefill_tokens": result.chunked_prefill_tokens,
        "packed_prefill_tokens": result.packed_prefill_tokens,
        "prefill_seconds": result.prefill_seconds,
        "prefill_tokens_per_second": result.prefill_tokens_per_second,
        "decode_seconds": result.decode_seconds,
        "decode_tokens_per_second": result.decode_tokens_per_second,
        "ar_decode_tokens": result.ar_decode_tokens,
        "ar_decode_tokens_per_second": result.ar_decode_tokens_per_second,
        "tokenization_seconds": result.tokenization_seconds,
        "cache_snapshot_seconds": result.cache_snapshot_seconds,
        "ngram_hits": result.ngram_hits,
        "ngram_accepted": result.ngram_accepted,
    }


def build_app(engine: Engine, *, max_batch_size: int | None = None):
    from fastapi import FastAPI
    from fastapi.responses import StreamingResponse

    app = FastAPI(title="Muse Glimmer 1.5 p150a (v11: DFlash2 + N-Gram + Batching + Vision)")
    effective_batch = int(max_batch_size) if max_batch_size is not None else int(getattr(engine, "max_batch_size", 1))
    scheduler = ContinuousBatchScheduler(engine, max_batch_size=effective_batch)
    app.state.scheduler = scheduler

    @app.get("/health")
    def health():
        st = scheduler.status()
        return {
            "status": "ok",
            "model": MODEL_NAME,
            "speculator": "native-dflash2" if engine.use_dflash else "none",
            "prompt_ngram": engine.prompt_ngram,
            "vision": engine.vision_encoder is not None,
            "max_seq_len": engine.max_seq_len,
            "context": engine.max_seq_len,
            **st,
        }

    @app.get("/v1/models")
    def list_models():
        return {
            "object": "list",
            "data": [
                {
                    "id": MODEL_NAME,
                    "object": "model",
                    "owned_by": "meta-models",
                    "capabilities": {
                        "vision": engine.vision_encoder is not None,
                        "tools": True,
                        "continuous_batching": effective_batch > 1,
                    },
                }
            ],
        }

    def _make_scheduled_request(request: ChatRequest, active_tools, *, on_token_ids=None) -> ScheduledRequest:
        ctk = request.chat_template_kwargs or {}
        effort = (
            request.reasoning_effort
            or ctk.get("reasoning_effort")
            or request.reasoning_strength
            or ctk.get("reasoning_strength")
            or "low"
        )
        cutoff = request.cutoff_date or request.knowledge_cutoff
        return ScheduledRequest(
            prompt=request.messages,
            max_new_tokens=request.max_tokens,
            tools=active_tools,
            reasoning_strength=effort,
            tool_namespace_descriptions=request.tool_namespace_descriptions,
            current_date=request.current_date,
            knowledge_cutoff=cutoff,
            on_token_ids=on_token_ids,
        )

    @app.post("/v1/prefill")
    def prefill_endpoint(request: ChatRequest):
        from fastapi import HTTPException

        try:
            active_tools = None if request.tool_choice == "none" else request.tools
            req = _make_scheduled_request(request, active_tools)
            return scheduler.submit_idle_prefill(req).result()
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

    def stream_completion(request: ChatRequest, active_tools):
        completion_id = f"chatcmpl-{uuid.uuid4().hex}"
        created = int(time.time())
        base = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": MODEL_NAME,
        }
        if (request.stream_options or {}).get("include_usage"):
            base["usage"] = None
        output = queue.Queue()

        req = _make_scheduled_request(
            request,
            active_tools,
            on_token_ids=lambda ids: output.put(("tokens", ids)),
        )
        fut = scheduler.submit(req)

        def _on_done(done_fut):
            try:
                output.put(("result", done_fut.result()))
            except Exception as error:
                output.put(("error", error))

        fut.add_done_callback(_on_done)
        decoder = IncrementalMuseResponse(engine.tokenizer)

        def event(payload):
            return f"data: {json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}\n\n"

        yield event(
            {
                **base,
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
            }
        )
        while True:
            kind, payload = output.get()
            if kind == "tokens":
                for delta_kind, text in decoder.update(payload):
                    key = "reasoning_content" if delta_kind == "reasoning" else "content"
                    yield event({**base, "choices": [{"index": 0, "delta": {key: text}, "finish_reason": None}]})
                continue
            if kind == "error":
                error_type = "invalid_request_error" if isinstance(payload, ValueError) else "server_error"
                yield event({"error": {"message": str(payload), "type": error_type}})
                yield "data: [DONE]\n\n"
                return

            result = payload
            for delta_kind, text in decoder.finish(result):
                key = "reasoning_content" if delta_kind == "reasoning" else "content"
                yield event({**base, "choices": [{"index": 0, "delta": {key: text}, "finish_reason": None}]})
            for index, tool_call in enumerate(result.tool_calls or []):
                yield event(
                    {
                        **base,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"tool_calls": [{"index": index, **tool_call}]},
                                "finish_reason": None,
                            }
                        ],
                    }
                )
            yield event(
                {
                    **base,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": result.finish_reason}],
                }
            )
            if (request.stream_options or {}).get("include_usage"):
                yield event({**base, "choices": [], "usage": _usage(result), "dflash": _dflash_metrics(result)})
            yield "data: [DONE]\n\n"
            return

    @app.post("/v1/chat/completions")
    def chat(request: ChatRequest):
        from fastapi import HTTPException

        try:
            if request.tool_choice not in (None, "auto", "none"):
                raise ValueError("tool_choice supports only 'auto' or 'none'")
            active_tools = None if request.tool_choice == "none" else request.tools
            if request.stream:
                return StreamingResponse(
                    stream_completion(request, active_tools),
                    media_type="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
                )
            req = _make_scheduled_request(request, active_tools)
            result = scheduler.submit(req).result()
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        message = {"role": "assistant", "content": result.text or None}
        if result.reasoning_content:
            message["reasoning_content"] = result.reasoning_content
        if result.tool_calls:
            message["tool_calls"] = result.tool_calls
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": MODEL_NAME,
            "choices": [{"index": 0, "message": message, "finish_reason": result.finish_reason}],
            "usage": _usage(result),
            "dflash": _dflash_metrics(result),
        }

    return app


def run_server(args=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--assistant-path", default=DEFAULT_ASSISTANT_PATH)
    parser.add_argument("--assistant-cache-path")
    parser.add_argument("--no-dflash", action="store_true", help="Disable DFlash2 speculative decoding (target-only)")
    parser.add_argument(
        "--attention-dtype",
        choices=("bfp4", "bfp8"),
        default="bfp8",
        help="Target 52-layer attention projection precision (bfp4 cuts ~4.6 ms verify + 2.2 GB DRAM on GPTQ weights)",
    )
    parser.add_argument(
        "--dflash-mlp-dtype",
        choices=("bfp4", "bfp8"),
        default="bfp8",
        help="DFlash2 MLP weight precision on device (bfp4 saves ~1 GB VRAM and ~1.5 ms draft)",
    )
    parser.add_argument(
        "--dflash-attn-dtype",
        choices=("bfp4", "bfp8"),
        default="bfp8",
        help="DFlash2 5-layer attention projection precision on device",
    )
    parser.add_argument(
        "--dflash-fc-dtype",
        choices=("bfp4", "bfp8"),
        default="bfp8",
        help="DFlash2 target-tap fc projection precision on device",
    )
    parser.add_argument(
        "--tree-verify",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable 32-row speculative tree verification (1 anchor + 15 main + 16 alternates; default: on)",
    )
    parser.add_argument(
        "--tree-temp",
        type=float,
        default=0.7,
        help="Proposal temperature for 32-row DFlash2 tree branch expansion (default: 0.7)",
    )
    parser.add_argument(
        "--tree-max-context",
        type=int,
        default=0,
        help="Auto-switch from 32-row tree verify to 16-row linear verify at prompts >= N tokens (0=always tree, default: 0)",
    )
    parser.add_argument("--max-seq-len", type=int, default=8192)
    parser.add_argument(
        "--kv-cache-dtype",
        choices=("auto", "hybrid", "k8v4", "bfp4", "bf16", "bfp8"),
        default="auto",
        help="Target paged KV precision: auto (BF16 <=128K, hybrid <=384K, k8v4 <=512K, bfp4 >512K), hybrid, k8v4, bfp4, bf16, or bfp8",
    )
    parser.add_argument(
        "--prefill-chunk-size",
        type=int,
        default=PREFILL_CHUNK_SIZE,
        help="Chunked prefill block size in tokens (multiple of 64; default: 2048)",
    )
    parser.add_argument(
        "--prefix-cache-snapshots",
        type=int,
        default=2,
        help="Host-RAM LRU prefix KV snapshots for branching agent sessions (0=disabled, capped at 512 MB)",
    )
    parser.add_argument(
        "--lm-head-dtype",
        choices=("bfp8", "bfp4"),
        default="bfp8",
        help="Target & DFlash2 LM head weight precision on device",
    )
    parser.add_argument(
        "--lm-head-cpu-rescore",
        action="store_true",
        help="Re-score top-K target verify candidates in exact BF16 on CPU (pairs with --lm-head-dtype bfp4)",
    )
    parser.add_argument(
        "--no-stream-decode",
        action="store_true",
        help="Disable v4b DRAM-streaming decode kernels (use stock 1D multicast linear + separate softcap/argmax)",
    )
    parser.add_argument(
        "--spec-min-accept",
        type=float,
        default=0.0,
        help="Rolling mean accepted-draft threshold below which DFlash2 falls back to target-only verify (0=disabled)",
    )
    parser.add_argument(
        "--trace-mode",
        choices=("all", "verify", "none"),
        default="all",
        help="TTNN Metal decode trace capture mode (default: all)",
    )
    parser.add_argument(
        "--no-trace",
        action="store_true",
        help="Disable TTNN Metal decode trace capture (alias for --trace-mode none)",
    )
    parser.add_argument(
        "--use-trace",
        action="store_true",
        help="Enable TTNN Metal decode trace capture (alias for --trace-mode all)",
    )
    parser.add_argument("--trace-region-size", type=int, default=DEFAULT_TRACE_REGION_SIZE)
    parser.add_argument(
        "--lora-gguf",
        default=os.getenv("MUSE_LORA_GGUF") or None,
        help="Optional GGUF LoRA adapter path (e.g. AtomicChat's rank-1 abliteration LoRA)",
    )
    parser.add_argument(
        "--lora-scale",
        type=float,
        default=1.0,
        help="Multiplier for --lora-gguf adapter weights (default: 1.0)",
    )
    parser.add_argument(
        "--prompt-ngram",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable host-side prompt n-gram / suffix lookup before DFlash2 (default: on)",
    )
    parser.add_argument(
        "--max-batch-size",
        type=int,
        default=1,
        help="Continuous-batching HTTP concurrency slots (1=single-slot 1M ring, 2..32=multi-slot dynamic KV pool)",
    )
    parser.add_argument(
        "--vision-weights-path",
        default=os.getenv("MUSE_VISION_WEIGHTS_DIR") or None,
        help="Optional directory with BF16 ViT-G/14 vision safetensors for on-demand multimodal inputs",
    )
    parser.add_argument(
        "--max-image-tokens",
        type=int,
        default=1024,
        help="Maximum merged vision tokens per image (default: 1024)",
    )
    parser.add_argument("--prompt")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    opts = parser.parse_args(args)

    trace_mode = "none" if opts.no_trace else ("all" if opts.use_trace else opts.trace_mode)
    attention_dtype = ttnn.bfloat4_b if opts.attention_dtype == "bfp4" else ttnn.bfloat8_b
    dflash_mlp_dtype = ttnn.bfloat8_b if opts.dflash_mlp_dtype == "bfp8" else ttnn.bfloat4_b
    dflash_attn_dtype = ttnn.bfloat8_b if opts.dflash_attn_dtype == "bfp8" else ttnn.bfloat4_b
    dflash_fc_dtype = ttnn.bfloat8_b if opts.dflash_fc_dtype == "bfp8" else ttnn.bfloat4_b
    kv_cache_dtype = opts.kv_cache_dtype
    lm_head_dtype = ttnn.bfloat4_b if opts.lm_head_dtype == "bfp4" else ttnn.bfloat8_b
    mesh_device = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 1),
        trace_region_size=opts.trace_region_size if trace_mode != "none" else 0,
    )
    engine = Engine(
        mesh_device,
        opts.model_path,
        opts.assistant_path,
        opts.max_seq_len,
        assistant_cache_path=opts.assistant_cache_path,
        use_dflash=not opts.no_dflash,
        attention_dtype=attention_dtype,
        dflash_mlp_dtype=dflash_mlp_dtype,
        dflash_attention_dtype=dflash_attn_dtype,
        dflash_fc_dtype=dflash_fc_dtype,
        tree_verify=opts.tree_verify,
        tree_temp=opts.tree_temp,
        tree_max_context=opts.tree_max_context,
        trace_mode=trace_mode,
        kv_cache_dtype=kv_cache_dtype,
        lm_head_dtype=lm_head_dtype,
        lm_head_cpu_rescore=opts.lm_head_cpu_rescore,
        stream_decode=not opts.no_stream_decode,
        prefill_chunk_size=opts.prefill_chunk_size,
        prefix_cache_snapshots=opts.prefix_cache_snapshots,
        spec_min_accept=opts.spec_min_accept,
        lora_gguf=opts.lora_gguf,
        lora_scale=opts.lora_scale,
        prompt_ngram=opts.prompt_ngram,
        vision_weights_path=opts.vision_weights_path,
        max_image_tokens=opts.max_image_tokens,
        max_batch_size=opts.max_batch_size,
    )
    if opts.prompt is not None:
        try:
            result = engine.generate(opts.prompt, opts.max_new_tokens)
            if result.reasoning_content:
                print(f"<reasoning>\n{result.reasoning_content}\n</reasoning>", flush=True)
            print(result.text, flush=True)
            print(
                f"DFlash2 accepted drafts per verify: {result.accepted_drafts}; "
                f"elapsed={result.elapsed_seconds:.2f}s; end-to-end tok/s={result.tokens_per_second:.2f}; "
                f"prefill tok/s={result.prefill_tokens_per_second:.2f}; "
                f"AR decode tokens={result.ar_decode_tokens}; "
                f"AR decode tok/s={result.ar_decode_tokens_per_second:.2f}",
                flush=True,
            )
        finally:
            ttnn.close_mesh_device(mesh_device)
        return

    import uvicorn

    try:
        uvicorn.run(build_app(engine), host=opts.host, port=opts.port)
    finally:
        ttnn.close_mesh_device(mesh_device)


if __name__ == "__main__":
    run_server()
