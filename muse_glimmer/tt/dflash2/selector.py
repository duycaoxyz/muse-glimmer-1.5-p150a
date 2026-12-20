# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Host-side candidate selection for DFlash2 (keeps 200 MB codebooks off device DRAM)."""

from __future__ import annotations

import heapq
import math
from pathlib import Path

import torch

from muse_glimmer.utils.lazy_state_dict import LazyStateDict


def accept_tree(
    tree: tuple[list[int], list[int], list[int]],
    pred: list[int],
    *,
    limit: int,
    eos: set[int] | tuple[int, ...] = (),
) -> tuple[list[int], list[int]]:
    """Walk the verified 32-node tree using target argmax predictions `pred`.

    Returns `(next_tokens, visited_nodes)`:
      - `visited_nodes` starts at `[0]` (anchor) and appends each accepted draft node index.
      - `next_tokens[i] = int(pred[visited_nodes[i]])`, so `next_tokens[:-1]` are the accepted
        draft tokens (matching `y[visited_nodes[1:]]`) and `next_tokens[-1]` is the next bonus token.
    """
    y, parent, _ = tree
    children = {(parent[i], y[i]): i for i in range(1, len(y))}
    node: int | None = 0
    visited: list[int] = []
    emitted: list[int] = []
    while node is not None and len(emitted) < limit:
        visited.append(node)
        tok = int(pred[node])
        emitted.append(tok)
        if tok in eos:
            break
        node = children.get((node, tok))
    return emitted, visited


class HostCandidateSelector:
    """DFlash2 bigram candidate selector on CPU (greedy select, tree expansion, and temperature sample)."""

    def __init__(self, predecessor_codebook: torch.Tensor, successor_codebook: torch.Tensor):
        self.pred = predecessor_codebook.float().contiguous()
        self.succ = successor_codebook.float().contiguous()

    @classmethod
    def from_checkpoint(cls, ckpt_dir: str | Path) -> "HostCandidateSelector":
        source = LazyStateDict(Path(ckpt_dir))
        try:
            pred_key = (
                "candidate_selector.predecessor_codebook"
                if "candidate_selector.predecessor_codebook" in source
                else "candidate_selector.predecessor_codebook.weight"
            )
            succ_key = (
                "candidate_selector.successor_codebook"
                if "candidate_selector.successor_codebook" in source
                else "candidate_selector.successor_codebook.weight"
            )
            pred = source[pred_key]
            succ = source[succ_key]
        finally:
            source.close()
        return cls(pred, succ)

    def _walk(self, scores, candidates, hidden_proj, anchor_id, pick):
        scores = torch.as_tensor(scores).float()
        candidates = torch.as_tensor(candidates).long()
        hidden_proj = torch.as_tensor(hidden_proj).float()
        succ_rows = self.succ[candidates]  # [L, k, R]
        prev = int(anchor_id)
        path = []
        for p in range(candidates.shape[0]):
            query = self.pred[prev] * hidden_proj[p]  # [R]
            total = scores[p] + succ_rows[p] @ query  # [k]
            prev = int(candidates[p, pick(total)])
            path.append(prev)
        return path

    def select(self, scores, candidates, hidden_proj, anchor_id: int) -> list[int]:
        return self._walk(scores, candidates, hidden_proj, anchor_id, lambda total: int(torch.argmax(total)))

    def build_tree(
        self,
        scores,
        candidates,
        hidden_proj,
        anchor_id: int,
        *,
        temp: float = 1.5,
        tree_size: int = 32,
    ) -> tuple[list[int], list[int], list[int]]:
        """Build a `tree_size`-node draft tree: node 0=anchor, 1..L=primary greedy chain, L+1..tree_size-1=alternates.

        Uses DFlash2's exact bigram transition scores via best-first expansion over log-probabilities,
        filling the unused rows of Blackhole's 32-row Tensix tile at zero extra target weight bandwidth.
        """
        if not math.isfinite(temp) or not 0.1 <= temp <= 10.0:
            raise ValueError(f"Invalid tree proposal temperature={temp}")
        scores_t = torch.as_tensor(scores).float()  # [L, K]
        cand_t = torch.as_tensor(candidates).long()  # [L, K]
        hp_t = torch.as_tensor(hidden_proj).float()  # [L, R]
        draft_len, k_width = int(cand_t.shape[0]), int(cand_t.shape[1])
        if tree_size < draft_len + 1:
            raise ValueError(f"tree_size={tree_size} must be >= {draft_len + 1}")

        pre = self.pred[cand_t]  # [L, K, R]
        succ = self.succ[cand_t]  # [L, K, R]
        anchor_pre = self.pred[int(anchor_id)].expand(1, k_width, -1)
        prevs = torch.cat([anchor_pre, pre[:-1]], dim=0)  # [L, K, R]
        # transition[i, prev_k, next_k] = (prevs[i, prev_k] * hp[i]) . succ[i, next_k] + scores[i, next_k]
        trans = torch.bmm(prevs * hp_t[:, None, :], succ.transpose(1, 2)) + scores_t[:, None, :]
        logp = torch.log_softmax(trans / float(temp), dim=-1)
        order = torch.argsort(logp, dim=-1, descending=True, stable=True)
        weight = logp.gather(-1, order).tolist()
        order_l = order.tolist()
        cand_l = cand_t.tolist()

        y: list[int] = [int(anchor_id)]
        parent: list[int] = [-1]
        depth: list[int] = [0]
        seen_edges: set[tuple[int, int]] = set()
        pq: list[tuple[float, int, int, int]] = []

        def push_children(pos: int, prev_slot: int, base_cost: float, parent_node: int, start_rank: int):
            if pos >= draft_len:
                return
            w_row = weight[pos][prev_slot]
            o_row = order_l[pos][prev_slot]
            for r in range(start_rank, k_width):
                heapq.heappush(pq, (base_cost - w_row[r], parent_node, pos, o_row[r]))

        # Primary greedy chain occupies nodes 1..draft_len (exact match to `select()`).
        cost = 0.0
        slot = 0
        for pos in range(draft_len):
            push_children(pos, slot, cost, pos, 1)
            cost -= weight[pos][slot][0]
            slot = order_l[pos][slot][0]
            tok = cand_l[pos][slot]
            y.append(tok)
            parent.append(pos)
            depth.append(pos + 1)
            seen_edges.add((pos, tok))

        # Best-first expansion for remaining alternate branch nodes.
        while len(y) < tree_size and pq:
            node_cost, par_idx, pos, cand_slot = heapq.heappop(pq)
            tok = cand_l[pos][cand_slot]
            if (par_idx, tok) in seen_edges:
                continue
            seen_edges.add((par_idx, tok))
            node_idx = len(y)
            y.append(tok)
            parent.append(par_idx)
            depth.append(pos + 1)
            push_children(pos + 1, cand_slot, node_cost, node_idx, 0)

        # Pad deterministically if K was tiny (only possible in synthetic tests with small vocab).
        while len(y) < tree_size:
            y.append(int(anchor_id))
            parent.append(0)
            depth.append(1)

        return y, parent, depth

    def sample(self, scores, candidates, hidden_proj, anchor_id: int, temperature: float, generator=None):
        rows = []

        def pick(total):
            q = torch.softmax(total.float() / temperature, dim=-1)
            rows.append(q)
            return int(torch.multinomial(q, 1, generator=generator))

        path = self._walk(scores, candidates, hidden_proj, anchor_id, pick)
        return path, torch.stack(rows)
