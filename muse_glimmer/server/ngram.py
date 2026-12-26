# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-side prompt n-gram / suffix lookup drafter for speculative decoding.

Runs in <0.2 ms on CPU with zero device VRAM. When the current decode suffix
matches a span in the prompt or prior generation (common in code edits, diffs,
RAG quotes, and structured tool output), it proposes up to 15 continuation
tokens directly to the target verifier, skipping the 5-layer DFlash2 forward
pass (~13.4 ms/cycle). Falls back seamlessly to DFlash2 on misses.
"""

from __future__ import annotations

from collections import deque


class PromptNgramDrafter:
    """Incremental hash-indexed suffix matcher for prompt + generation history."""

    def __init__(
        self,
        *,
        min_n: int = 6,
        max_n: int = 16,
        min_draft: int = 5,
        block_size: int = 16,
        max_positions_per_key: int = 12,
        max_history: int = 131072,
    ):
        if min_n < 2:
            raise ValueError(f"min_n must be >= 2, got {min_n}")
        if max_n < min_n:
            raise ValueError(f"max_n ({max_n}) must be >= min_n ({min_n})")
        self.min_n = int(min_n)
        self.max_n = int(max_n)
        self.min_draft = int(min_draft)
        self.block_size = int(block_size)
        self.draft_len = self.block_size - 1
        self.max_positions_per_key = int(max_positions_per_key)
        self.max_history = int(max_history)
        self.history: list[int] = []
        self._index: dict[int, deque[int]] = {}
        self._cooldown_offsets: set[int] = set()
        self._backoff_cycles: int = 0

    def reset(self, tokens: list[int] | None = None) -> None:
        self.history = []
        self._index = {}
        self._cooldown_offsets.clear()
        self._backoff_cycles = 0
        if tokens:
            self.feed(tokens)

    @staticmethod
    def _pack_key(buf: list[int], end_idx: int, n: int) -> int:
        key = 0
        start = end_idx - n + 1
        for i in range(start, end_idx + 1):
            key = (key << 20) | (buf[i] & 0xFFFFF)
        return key

    def feed(self, tokens: list[int]) -> None:
        if not tokens:
            return
        if len(self.history) + len(tokens) > self.max_history:
            # Keep the most recent max_history tokens and rebuild index cleanly.
            combined = (self.history + list(tokens))[-self.max_history :]
            self.history = []
            self._index = {}
            self._cooldown_offsets.clear()
            tokens = combined
        start_len = len(self.history)
        self.history.extend(int(t) for t in tokens)
        n = self.min_n
        first_end = max(n - 1, start_len)
        max_pos = self.max_positions_per_key
        index = self._index
        hist = self.history
        for end_idx in range(first_end, len(hist)):
            key = self._pack_key(hist, end_idx, n)
            bucket = index.get(key)
            if bucket is None:
                bucket = deque(maxlen=max_pos)
                index[key] = bucket
            bucket.append(end_idx)

    def mark_outcome(self, match_end_idx: int | None, accepted: int) -> None:
        """Suppress stale match offsets and back off briefly on low-acceptance hits."""
        if accepted < 3:
            self._backoff_cycles = 2
            if match_end_idx is not None and accepted == 0:
                self._cooldown_offsets.add(int(match_end_idx))

    def mark_rejected(self, match_end_idx: int | None) -> None:
        """Suppress a match offset that yielded 0 accepted tokens until history advances."""
        if match_end_idx is not None:
            self._cooldown_offsets.add(int(match_end_idx))

    def _find_candidates(self, bonus: int) -> list[tuple[int, int, list[int]]]:
        """Return candidate continuations sorted by (match_len desc, recency desc).

        Each entry is `(match_len, match_end_idx, continuation_tokens)` where
        `continuation_tokens` has length `self.draft_len` (`15`).
        """
        if self._backoff_cycles > 0:
            self._backoff_cycles -= 1
            return []
        hist = self.history
        n = self.min_n
        if len(hist) < n:
            return []
        # Build the trailing min_n-gram ending at `bonus`:
        # `hist` contains committed tokens up to (not including) `bonus`.
        # If the caller already fed `bonus`, handle both cleanly by checking tail.
        tail_prefix = hist[-(n - 1) :]
        key = 0
        for tok in tail_prefix:
            key = (key << 20) | (tok & 0xFFFFF)
        key = (key << 20) | (int(bonus) & 0xFFFFF)
        bucket = self._index.get(key)
        if not bucket:
            return []

        hist_len = len(hist)
        max_n = min(self.max_n, hist_len + 1)
        candidates: list[tuple[int, int, list[int]]] = []
        seen_first: set[int] = set()
        for end_idx in reversed(bucket):
            if end_idx in self._cooldown_offsets:
                continue
            avail = hist_len - 1 - end_idx
            if avail < self.min_draft:
                continue
            # Measure exact suffix match length up to max_n.
            # `end_idx` matched `bonus`, `end_idx - 1` matched `hist[-1]`, etc.
            match_len = n
            while match_len < max_n and (end_idx - match_len) >= 0:
                if hist[end_idx - match_len] != hist[hist_len - match_len]:
                    break
                match_len += 1
            cont = hist[end_idx + 1 : end_idx + 1 + self.draft_len]
            if not cont or cont[0] in seen_first:
                continue
            seen_first.add(cont[0])
            if len(cont) < self.draft_len:
                cont = cont + [cont[-1]] * (self.draft_len - len(cont))
            candidates.append((match_len, end_idx, cont))
            if len(candidates) >= 3:
                break
        candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return candidates

    def propose_linear(self, bonus: int) -> tuple[list[int], int] | None:
        """Return `(drafts_15, match_end_idx)` or `None` on miss."""
        cands = self._find_candidates(bonus)
        if not cands:
            return None
        _, end_idx, cont = cands[0]
        return cont, end_idx

    def propose_tree(
        self,
        bonus: int,
        *,
        tree_size: int = 32,
    ) -> tuple[tuple[list[int], list[int], list[int]], int] | None:
        """Build a 32-node tree from top-1..3 n-gram continuations (max depth <= 15).

        Node 0 = `bonus` (root).
        Nodes 1..15 = primary continuation chain (depth 1..15).
        Nodes 16..30 = secondary continuation chain if a distinct match exists (depth 1..15),
                       else harmless root-children padding.
        Node 31 = tertiary first token (depth 1) if available, else padding.
        """
        cands = self._find_candidates(bonus)
        if not cands:
            return None
        _, primary_end_idx, primary = cands[0]
        y = [int(bonus)] + [int(t) for t in primary[:15]]
        parent = [-1] + list(range(15))
        depth = list(range(16))

        used_root_toks = {int(primary[0])}
        if len(cands) >= 2:
            alt = cands[1][2]
            used_root_toks.add(int(alt[0]))
            y.append(int(alt[0]))
            parent.append(0)
            depth.append(1)
            for k in range(1, min(15, tree_size - 17)):
                y.append(int(alt[k]))
                parent.append(16 + k - 1)
                depth.append(k + 1)
        if len(cands) >= 3 and len(y) < tree_size and int(cands[2][2][0]) not in used_root_toks:
            tok3 = int(cands[2][2][0])
            used_root_toks.add(tok3)
            y.append(tok3)
            parent.append(0)
            depth.append(1)
        # Never collide with `(0, primary[0])` in `accept_tree`'s children dict!
        pad_tok = 0
        while pad_tok in used_root_toks:
            pad_tok += 1
        while len(y) < tree_size:
            y.append(pad_tok)
            parent.append(0)
            depth.append(1)

        return (y[:tree_size], parent[:tree_size], depth[:tree_size]), primary_end_idx
