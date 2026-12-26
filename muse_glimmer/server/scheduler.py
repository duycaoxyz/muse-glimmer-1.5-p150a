# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Continuous-batching + idle-prefill HTTP scheduler for single-device Blackhole p150a.

Design:
- B == 1 (single request, no queued peers): runs Engine's full DFlash2 + Tree32 +
  Prompt N-Gram fast path (57-85 tok/s single-user) with prefix cache reuse.
- B >= 2 (concurrent requests): partitions the shared paged KV cache dynamically via
  PageAllocator and decodes up to `max_batch_size` (<= 32) independent slots in
  lockstep using FastAttnPrepKvOp tree_mode=3 + paged SDPA decode inside a single
  captured Metal trace, admitting newly arrived requests as slots free up.
- Idle-prefill: warms the prefix cache + host LRU snapshots via POST /v1/prefill.
"""

from __future__ import annotations

import concurrent.futures
import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

import torch
import ttnn

from muse_glimmer.server.protocol import parse_tokenizer_response
from muse_glimmer.tt.attention.kv_cache import PAGE_BLOCK_SIZE

PHYSICAL_BATCH_ROWS = 32


class PageAllocator:
    """Dynamic physical KV page allocator for multi-slot continuous batching."""

    def __init__(self, total_pages: int):
        if total_pages < 1:
            raise ValueError(f"total_pages must be >= 1, got {total_pages}")
        self.total_pages = int(total_pages)
        self._free: deque[int] = deque(range(self.total_pages))

    @property
    def num_free(self) -> int:
        return len(self._free)

    def allocate(self, count: int) -> list[int]:
        if count > len(self._free):
            raise MemoryError(f"Requested {count} KV pages, only {len(self._free)} free")
        return [self._free.popleft() for _ in range(count)]

    def free(self, pages: list[int]) -> None:
        self._free.extend(pages)

    def reset(self) -> None:
        self._free = deque(range(self.total_pages))


@dataclass
class ScheduledRequest:
    prompt: str | list[dict]
    max_new_tokens: int
    tools: list[dict] | None = None
    reasoning_strength: str = "low"
    tool_namespace_descriptions: dict[str, str] | None = None
    current_date: str | None = None
    knowledge_cutoff: str | None = None
    on_token_ids: Callable[[list[int]], None] | None = None
    images: list[Any] | None = None
    created_at: float = field(default_factory=time.perf_counter)
    future: concurrent.futures.Future = field(default_factory=concurrent.futures.Future)


@dataclass
class _ActiveSlot:
    slot_idx: int
    req: ScheduledRequest
    prompt_tokens: list[int]
    pages: list[int]
    pos: int
    generated: list[int]
    pending_tail: deque[int]
    tokenization_seconds: float
    prefill_seconds: float
    decode_started: float
    chunked_prefill_tokens: int = 0
    packed_prefill_tokens: int = 0


class ContinuousBatchScheduler:
    """Thread-safe continuous-batching scheduler around a single-device Engine."""

    def __init__(self, engine, *, max_batch_size: int = 8, batch_wait_ms: float = 15.0):
        if not 1 <= max_batch_size <= PHYSICAL_BATCH_ROWS:
            raise ValueError(f"max_batch_size must be in [1, {PHYSICAL_BATCH_ROWS}], got {max_batch_size}")
        self.engine = engine
        self.max_batch_size = int(max_batch_size)
        self.batch_wait_s = max(0.0, float(batch_wait_ms) / 1000.0)
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._pending: deque[ScheduledRequest] = deque()
        self._idle_prefills: deque[tuple[ScheduledRequest, concurrent.futures.Future]] = deque()
        self._active_slots: int = 0
        self._prefilling: int = 0
        self._batch_mode: str = "idle"
        self._stopped = False
        self._rope_cpu: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None

        self._total_pages = engine.max_seq_len // PAGE_BLOCK_SIZE
        self._pt_cols = ((self._total_pages + 7) // 8) * 8
        self._worker = threading.Thread(target=self._run_loop, daemon=True, name="muse-glimmer-scheduler")
        self._worker.start()

    def close(self) -> None:
        with self._cv:
            self._stopped = True
            self._cv.notify_all()
        self._worker.join(timeout=5.0)

    def status(self) -> dict[str, Any]:
        with self._lock:
            queued = len(self._pending)
            active = self._active_slots
            prefilling = self._prefilling
            mode = self._batch_mode
        return {
            "busy": active > 0 or prefilling > 0,
            "active_slots": active,
            "queued": queued,
            "max_slots": self.max_batch_size,
            "prefilling": prefilling,
            "batch_mode": mode,
        }

    def submit(self, req: ScheduledRequest) -> concurrent.futures.Future:
        with self._cv:
            if self._stopped:
                req.future.set_exception(RuntimeError("Scheduler is stopped"))
                return req.future
            self._pending.append(req)
            self._cv.notify_all()
        return req.future

    def submit_idle_prefill(self, req: ScheduledRequest) -> concurrent.futures.Future:
        fut: concurrent.futures.Future = concurrent.futures.Future()
        with self._cv:
            if self._stopped:
                fut.set_exception(RuntimeError("Scheduler is stopped"))
                return fut
            self._idle_prefills.append((req, fut))
            self._cv.notify_all()
        return fut

    def _ensure_rope_cpu(self) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        if self._rope_cpu is None:
            self._rope_cpu = {
                lt: (
                    ttnn.to_torch(c).to(torch.bfloat16).contiguous(),
                    ttnn.to_torch(s).to(torch.bfloat16).contiguous(),
                )
                for lt, (c, s) in self.engine.model.rope_caches_2d.items()
            }
        return self._rope_cpu

    def _build_rope_packed_host(
        self,
        slot_positions: list[int],
    ) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        rope_cpu = self._ensure_rope_cpu()
        idx = torch.zeros(PHYSICAL_BATCH_ROWS, dtype=torch.long)
        for b, pos in enumerate(slot_positions):
            if pos >= 0:
                idx[b] = pos
        out = {}
        for lt, (cos_2d, sin_2d) in rope_cpu.items():
            c = cos_2d.index_select(0, idx).reshape(1, 1, PHYSICAL_BATCH_ROWS, -1).contiguous()
            s = sin_2d.index_select(0, idx).reshape(1, 1, PHYSICAL_BATCH_ROWS, -1).contiguous()
            out[lt] = (c, s)
        return out

    def _embed_batch_tokens(self, slot_tokens: list[int | None]) -> torch.Tensor:
        out = torch.zeros((1, 1, PHYSICAL_BATCH_ROWS, self.engine.model.hidden_size), dtype=torch.bfloat16)
        active_indices = [b for b, tok in enumerate(slot_tokens) if tok is not None]
        if not active_indices:
            return out
        toks = torch.tensor([slot_tokens[b] for b in active_indices], dtype=torch.long)
        emb = self.engine.model._embedding_rows(toks).float()
        emb *= torch.rsqrt(emb.square().mean(dim=-1, keepdim=True) + self.engine.model.embed_norm_eps)
        emb_bf16 = emb.to(torch.bfloat16)
        for row_i, b in enumerate(active_indices):
            out[0, 0, b] = emb_bf16[row_i]
        return out

    def _run_idle_prefill(self, req: ScheduledRequest, fut: concurrent.futures.Future) -> None:
        with self._lock:
            self._prefilling = 1
            self._batch_mode = "idle-prefill"
        try:
            res = self.engine.prefill_only(
                req.prompt,
                tools=req.tools,
                reasoning_strength=req.reasoning_strength,
                tool_namespace_descriptions=req.tool_namespace_descriptions,
                current_date=req.current_date,
                knowledge_cutoff=req.knowledge_cutoff,
                images=req.images,
            )
            fut.set_result(res)
        except Exception as exc:
            fut.set_exception(exc)
        finally:
            with self._lock:
                self._prefilling = 0
                self._batch_mode = "idle"

    def _run_single(self, req: ScheduledRequest) -> None:
        with self._lock:
            self._active_slots = 1
            self._batch_mode = "dflash-b1" if self.engine.use_dflash else "target-b1"
        try:
            result = self.engine.generate(
                req.prompt,
                req.max_new_tokens,
                tools=req.tools,
                reasoning_strength=req.reasoning_strength,
                tool_namespace_descriptions=req.tool_namespace_descriptions,
                current_date=req.current_date,
                knowledge_cutoff=req.knowledge_cutoff,
                on_token_ids=req.on_token_ids,
                images=req.images,
            )
            req.future.set_result(result)
        except Exception as exc:
            req.future.set_exception(exc)
        finally:
            with self._lock:
                self._active_slots = 0
                self._batch_mode = "idle"

    def _prefill_slot(
        self,
        slot_idx: int,
        req: ScheduledRequest,
        allocator: PageAllocator,
        ids_out_tt,
    ) -> _ActiveSlot | None:
        """Tokenize, allocate KV pages, and prefill one request into its disjoint page slice."""
        tok_t0 = time.perf_counter()
        input_ids, vision_embeds = self.engine._tokenize_and_encode(
            req.prompt,
            tools=req.tools,
            reasoning_strength=req.reasoning_strength,
            tool_namespace_descriptions=req.tool_namespace_descriptions,
            current_date=req.current_date,
            knowledge_cutoff=req.knowledge_cutoff,
            images=req.images,
        )
        tok_s = time.perf_counter() - tok_t0
        prompt_tokens = [int(t) for t in input_ids[0].tolist()]
        prompt_len = len(prompt_tokens)
        if prompt_len + req.max_new_tokens + 2 > self.engine.max_seq_len:
            raise ValueError("Prompt plus generation exceeds max_seq_len")

        # Allocate enough pages for prompt + initial decode headroom (at least 1 spare page).
        needed_pages = math.ceil((prompt_len + 1) / PAGE_BLOCK_SIZE)
        if needed_pages > allocator.num_free:
            return None
        pages = allocator.allocate(needed_pages)

        prefill_t0 = time.perf_counter()
        with self._lock:
            self._prefilling += 1
        try:
            first_tok, chunked_toks, remaining_tail = self.engine.prefill_into_pages(
                prompt_tokens,
                pages,
                ids_out_tt=ids_out_tt,
                vision_embeds=vision_embeds,
            )
        except Exception:
            allocator.free(pages)
            raise
        finally:
            with self._lock:
                self._prefilling = max(0, self._prefilling - 1)
        prefill_s = time.perf_counter() - prefill_t0

        generated = [first_tok] if first_tok is not None else []
        if generated and req.on_token_ids:
            req.on_token_ids(list(generated))
        return _ActiveSlot(
            slot_idx=slot_idx,
            req=req,
            prompt_tokens=prompt_tokens,
            pages=pages,
            pos=chunked_toks,
            generated=generated,
            pending_tail=deque(remaining_tail),
            tokenization_seconds=tok_s,
            prefill_seconds=prefill_s,
            decode_started=time.perf_counter(),
            chunked_prefill_tokens=chunked_toks,
            packed_prefill_tokens=len(remaining_tail),
        )

    def _finish_slot(self, slot: _ActiveSlot, allocator: PageAllocator) -> None:
        from muse_glimmer.server.server import GenerationResult

        allocator.free(slot.pages)
        eos_ids = self.engine.eos_token_ids
        generated = slot.generated[: slot.req.max_new_tokens]
        reached_eos = bool(generated and generated[-1] in eos_ids)
        parsed = parse_tokenizer_response(
            self.engine.tokenizer,
            generated,
            tools=slot.req.tools,
            reached_stop_token=reached_eos,
        )
        now = time.perf_counter()
        result = GenerationResult(
            text=parsed.content or "",
            token_ids=generated,
            accepted_drafts=[],
            elapsed_seconds=now - slot.req.created_at,
            reasoning_content=parsed.reasoning_content,
            tool_calls=parsed.tool_calls,
            recipient=parsed.recipient,
            finish_reason=parsed.finish_reason,
            prompt_tokens=len(slot.prompt_tokens),
            cached_prompt_tokens=0,
            prefilled_prompt_tokens=len(slot.prompt_tokens),
            chunked_prefill_tokens=slot.chunked_prefill_tokens,
            packed_prefill_tokens=slot.packed_prefill_tokens,
            tokenization_seconds=slot.tokenization_seconds,
            prefill_seconds=slot.prefill_seconds,
            cache_snapshot_seconds=0.0,
            decode_seconds=max(0.0, now - slot.decode_started),
        )
        if not slot.req.future.done():
            slot.req.future.set_result(result)

    def _run_continuous_batch(self, initial_reqs: list[ScheduledRequest]) -> None:
        """Continuous-batching multi-slot decode loop (B <= max_batch_size)."""
        engine = self.engine
        device = engine.mesh_device
        # Clear single-user prefix cache so all KV pages belong to the batch allocator.
        engine._reset_session_cache()
        allocator = PageAllocator(self._total_pages)

        # Allocate reusable device buffers for the batch decode trace.
        pt_host = torch.zeros((PHYSICAL_BATCH_ROWS, self._pt_cols), dtype=torch.int32)
        cur_host = torch.full((PHYSICAL_BATCH_ROWS,), -1, dtype=torch.int32)
        meta_host = torch.full((1, 64), -1, dtype=torch.int32)
        pos_host = torch.zeros((1, PHYSICAL_BATCH_ROWS), dtype=torch.int32)

        h_tt = ttnn.from_torch(
            torch.zeros((1, 1, PHYSICAL_BATCH_ROWS, engine.model.hidden_size), dtype=torch.bfloat16),
            device=device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
        )
        pt_tt = ttnn.from_torch(pt_host, device=device, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)
        cur_tt = ttnn.from_torch(cur_host, device=device, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)
        meta_tt = ttnn.from_torch(meta_host, device=device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
        pos_tt = ttnn.from_torch(pos_host, device=device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
        ids_out_tt = ttnn.from_torch(
            torch.zeros((1, 1, 1, PHYSICAL_BATCH_ROWS), dtype=torch.int32),
            device=device,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        rp_init = self._build_rope_packed_host([0] * PHYSICAL_BATCH_ROWS)
        rp_tt = {
            lt: (
                ttnn.from_torch(c, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
                ttnn.from_torch(s, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            )
            for lt, (c, s) in rp_init.items()
        }

        slots: list[_ActiveSlot | None] = [None] * self.max_batch_size
        backlog: deque[ScheduledRequest] = deque(initial_reqs)
        trace_id: int | None = None

        def release_trace():
            nonlocal trace_id
            if trace_id is not None:
                ttnn.release_trace(device, trace_id)
                trace_id = None

        def admit_waiting() -> bool:
            """Admit pending requests into free slots if pages are available. Returns True if any admitted."""
            admitted_any = False
            with self._lock:
                while self._pending and len(backlog) < self.max_batch_size * 2:
                    backlog.append(self._pending.popleft())

            free_indices = [i for i, s in enumerate(slots) if s is None]
            if not free_indices or not backlog:
                return False

            # Release trace before running non-traced prefill.
            release_trace()
            deferred: list[ScheduledRequest] = []
            for idx in free_indices:
                if not backlog:
                    break
                req = backlog.popleft()
                if req.max_new_tokens < 1:
                    from muse_glimmer.server.server import GenerationResult

                    req.future.set_result(GenerationResult("", [], [], 0.0, finish_reason="length"))
                    continue
                try:
                    slot = self._prefill_slot(idx, req, allocator, ids_out_tt)
                except Exception as exc:
                    if not req.future.done():
                        req.future.set_exception(exc)
                    continue
                if slot is None:
                    # Not enough free KV pages right now; put back in backlog and try later.
                    deferred.append(req)
                    break
                # Check if 1-token completion already finished on prefill!
                if not slot.pending_tail and (
                    len(slot.generated) >= req.max_new_tokens or slot.generated[-1] in engine.eos_token_ids
                ):
                    self._finish_slot(slot, allocator)
                else:
                    slots[idx] = slot
                    admitted_any = True
            for req in reversed(deferred):
                backlog.appendleft(req)
            return admitted_any

        def sync_and_step():
            nonlocal trace_id
            active = [s for s in slots if s is not None]
            if not active:
                return
            with self._lock:
                self._active_slots = len(active)
                self._batch_mode = f"continuous-b{len(active)}"

            pt_host.zero_()
            cur_host.fill_(-1)
            meta_host.fill_(-1)
            pos_host.zero_()
            slot_positions = [-1] * PHYSICAL_BATCH_ROWS
            slot_tokens: list[int | None] = [None] * PHYSICAL_BATCH_ROWS

            for s in active:
                b = s.slot_idx
                # Ensure a physical page exists for s.pos.
                logical_pg = s.pos // PAGE_BLOCK_SIZE
                if logical_pg >= len(s.pages):
                    if allocator.num_free < 1:
                        # Out of KV pool pages: finish this slot gracefully with length reason.
                        slots[b] = None
                        self._finish_slot(s, allocator)
                        continue
                    s.pages.extend(allocator.allocate(1))
                n_pg = len(s.pages)
                pg_tensor = torch.tensor(s.pages, dtype=torch.int32)
                pt_host[b, :n_pg] = pg_tensor
                if n_pg < self._pt_cols:
                    pt_host[b, n_pg:] = s.pages[-1]
                cur_host[b] = s.pos
                pos_host[0, b] = s.pos
                meta_host[0, 2 * b] = s.pages[logical_pg]
                meta_host[0, 2 * b + 1] = s.pos % PAGE_BLOCK_SIZE
                slot_positions[b] = s.pos
                slot_tokens[b] = s.pending_tail[0] if s.pending_tail else s.generated[-1]

            active = [s for s in slots if s is not None]
            if not active:
                return

            h_host = self._embed_batch_tokens(slot_tokens)
            rp_host = self._build_rope_packed_host(slot_positions)
            host_refs = [
                ttnn.from_torch(h_host, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
                ttnn.from_torch(pt_host, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT),
                ttnn.from_torch(cur_host, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT),
                ttnn.from_torch(meta_host, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT),
                ttnn.from_torch(pos_host, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT),
            ]
            ttnn.copy_host_to_device_tensor(host_refs[0], h_tt)
            ttnn.copy_host_to_device_tensor(host_refs[1], pt_tt)
            ttnn.copy_host_to_device_tensor(host_refs[2], cur_tt)
            ttnn.copy_host_to_device_tensor(host_refs[3], meta_tt)
            ttnn.copy_host_to_device_tensor(host_refs[4], pos_tt)
            for lt, (c_h, s_h) in rp_host.items():
                c_dev, s_dev = rp_tt[lt]
                ch_t = ttnn.from_torch(c_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
                sh_t = ttnn.from_torch(s_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
                host_refs.extend((ch_t, sh_t))
                ttnn.copy_host_to_device_tensor(ch_t, c_dev)
                ttnn.copy_host_to_device_tensor(sh_t, s_dev)
            ttnn.synchronize_device(device)
            host_refs.clear()

            packed = {
                "position_idx": pos_tt,
                "cur_pos": cur_tt,
                "page_table": pt_tt,
                "swa_page_table": pt_tt,
                "batch_kv_meta": meta_tt,
                "swa_batch_kv_meta": meta_tt,
                "page_index": max(s.pos for s in active) // PAGE_BLOCK_SIZE,
                "page_offset": 0,
                "p": PHYSICAL_BATCH_ROWS,
                "real_p": self.max_batch_size,
                "rope_packed": rp_tt,
                "retain_tail": False,
            }

            if engine.use_trace:
                if trace_id is None:
                    # Warmup + capture one reusable trace for all active/inactive slot combinations.
                    h_clone = ttnn.clone(h_tt, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                    engine.model(h_clone, is_decode=True, packed=packed, argmax_ids_out=ids_out_tt)
                    ttnn.synchronize_device(device)
                    tid = ttnn.begin_trace_capture(device, cq_id=0)
                    try:
                        h_c = ttnn.clone(h_tt, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                        engine.model(h_c, is_decode=True, packed=packed, argmax_ids_out=ids_out_tt)
                    except Exception:
                        ttnn.end_trace_capture(device, tid, cq_id=0)
                        ttnn.release_trace(device, tid)
                        raise
                    ttnn.end_trace_capture(device, tid, cq_id=0)
                    ttnn.synchronize_device(device)
                    trace_id = tid
                else:
                    ttnn.execute_trace(device, trace_id, cq_id=0, blocking=True)
            else:
                h_clone = ttnn.clone(h_tt, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                engine.model(h_clone, is_decode=True, packed=packed, argmax_ids_out=ids_out_tt)
                ttnn.synchronize_device(device)

            got = ttnn.to_torch(ids_out_tt).reshape(-1)[: self.max_batch_size].tolist()
            eos_ids = engine.eos_token_ids
            for s in list(active):
                nxt = int(got[s.slot_idx])
                s.pos += 1
                if s.pending_tail:
                    s.pending_tail.popleft()
                    if s.pending_tail:
                        continue
                    # Final tail token just completed: `nxt` is the first generated token!
                    s.decode_started = time.perf_counter()
                s.generated.append(nxt)
                if s.req.on_token_ids:
                    s.req.on_token_ids(list(s.generated))
                if nxt in eos_ids or len(s.generated) >= s.req.max_new_tokens:
                    slots[s.slot_idx] = None
                    self._finish_slot(s, allocator)

        try:
            admit_waiting()
            while any(s is not None for s in slots) or backlog:
                if any(s is None for s in slots):
                    admit_waiting()
                if not any(s is not None for s in slots):
                    if backlog:
                        # Avoid tight spin if a huge request couldn't fit even on empty allocator.
                        req = backlog.popleft()
                        if not req.future.done():
                            req.future.set_exception(MemoryError("Request exceeds total KV page pool"))
                    break
                sync_and_step()
        finally:
            release_trace()
            for t in (h_tt, pt_tt, cur_tt, meta_tt, pos_tt, ids_out_tt):
                ttnn.deallocate(t)
            for c, s in rp_tt.values():
                ttnn.deallocate(c)
                ttnn.deallocate(s)
            engine._reset_session_cache()
            with self._lock:
                self._active_slots = 0
                self._batch_mode = "idle"

    def _run_loop(self) -> None:
        while True:
            with self._cv:
                while not self._stopped and not self._pending and not self._idle_prefills:
                    self._cv.wait()
                if self._stopped:
                    return
                if not self._pending and self._idle_prefills:
                    idle_item = self._idle_prefills.popleft()
                    req_batch = None
                else:
                    idle_item = None
                    # Brief coalesce window so simultaneous multi-agent requests batch together cleanly.
                    if self.max_batch_size > 1 and len(self._pending) == 1 and self.batch_wait_s > 0:
                        self._cv.wait(timeout=self.batch_wait_s)
                    if self.max_batch_size > 1 and len(self._pending) >= 2:
                        req_batch = []
                        while self._pending and len(req_batch) < self.max_batch_size:
                            req_batch.append(self._pending.popleft())
                    else:
                        req_batch = [self._pending.popleft()]

            if idle_item is not None:
                self._run_idle_prefill(*idle_item)
            elif len(req_batch) == 1:
                self._run_single(req_batch[0])
            else:
                self._run_continuous_batch(req_batch)
