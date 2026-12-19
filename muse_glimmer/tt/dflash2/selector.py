# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Host-side candidate selection for DFlash2 (keeps 200 MB codebooks off device DRAM)."""

from __future__ import annotations

from pathlib import Path

import torch

from muse_glimmer.utils.lazy_state_dict import LazyStateDict


class HostCandidateSelector:
    """DFlash2 bigram candidate selector on CPU (greedy select and temperature sample)."""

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

    def sample(self, scores, candidates, hidden_proj, anchor_id: int, temperature: float, generator=None):
        rows = []

        def pick(total):
            q = torch.softmax(total.float() / temperature, dim=-1)
            rows.append(q)
            return int(torch.multinomial(q, 1, generator=generator))

        path = self._walk(scores, candidates, hidden_proj, anchor_id, pick)
        return path, torch.stack(rows)
