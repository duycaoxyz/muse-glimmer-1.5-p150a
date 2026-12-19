# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Standalone Pearson correlation coefficient (PCC) helper."""

from __future__ import annotations

import torch


def comp_pcc(golden: torch.Tensor, calculated: torch.Tensor, pcc: float = 0.99) -> tuple[bool, float]:
    golden = golden.detach().float().reshape(-1)
    calculated = calculated.detach().float().reshape(-1)
    if golden.shape != calculated.shape:
        raise ValueError(f"Shape mismatch: {golden.shape} vs {calculated.shape}")
    if torch.isnan(calculated).any() or torch.isinf(calculated).any():
        return False, float("nan")
    if torch.allclose(golden, calculated, atol=1e-5, rtol=1e-5):
        return True, 1.0
    g_mean = golden.mean()
    c_mean = calculated.mean()
    g_diff = golden - g_mean
    c_diff = calculated - c_mean
    denom = torch.linalg.norm(g_diff) * torch.linalg.norm(c_diff)
    if denom.item() == 0.0:
        return False, 0.0
    val = float((torch.dot(g_diff, c_diff) / denom).item())
    return val >= pcc, val
