# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for v11 features: PromptNgramDrafter (#3), PageAllocator (#1), Vision helpers (#2)."""

from __future__ import annotations

import base64
import io
import time

import torch
from PIL import Image

from muse_glimmer.server.ngram import PromptNgramDrafter
from muse_glimmer.server.protocol import extract_messages_and_images
from muse_glimmer.server.scheduler import PageAllocator
from muse_glimmer.tt.dflash2.selector import accept_tree
from muse_glimmer.tt.vision import (
    IMAGE_END_TOKEN_ID,
    IMAGE_PATCH_TOKEN_ID,
    IMAGE_START_TOKEN_ID,
    expand_image_placeholder_tokens,
    preprocess_images,
    smart_resize,
)


def test_ngram_linear_and_tree_propose():
    d = PromptNgramDrafter(min_n=3, max_n=6, min_draft=3, block_size=16)
    prompt = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 10, 20, 30, 41, 51, 61, 71, 81, 10, 20]
    d.reset(prompt)
    hit = d.propose_linear(30)
    assert hit is not None
    drafts, idx = hit
    assert len(drafts) == 15
    # Most recent match for [10, 20, 30] is at idx=14 -> continuation starts with [41, 51, 61, 71, 81]
    assert drafts[:5] == [41, 51, 61, 71, 81]

    # Cooldown suppresses that match and falls back to earlier match [40, 50, 60...]
    d.mark_rejected(idx)
    hit2 = d.propose_linear(30)
    assert hit2 is not None
    assert hit2[0][:4] == [40, 50, 60, 70]

    # Tree mode includes both distinct matches with depth <= 15
    d.reset(prompt)
    tree_hit = d.propose_tree(30, tree_size=32)
    assert tree_hit is not None
    (y, parent, depth), _ = tree_hit
    assert len(y) == 32 and len(parent) == 32 and len(depth) == 32
    assert y[0] == 30 and parent[0] == -1 and depth[0] == 0
    assert max(depth) <= 15
    assert y[1] == 41 and y[16] == 40
    # Verify accept_tree walks the alternate branch cleanly if target predicts 40 -> 50 -> 60
    pred = [0] * 32
    pred[0] = 40
    pred[16] = 50
    pred[17] = 60
    pred[18] = 999
    emitted, visited = accept_tree((y, parent, depth), pred, limit=16)
    assert visited == [0, 16, 17, 18]
    assert emitted == [40, 50, 60, 999]

    # Single-match tree MUST NOT overwrite children[(0, primary[0])] with padding!
    single = list(range(100, 140)) + [100, 101, 102, 103, 104]
    d2 = PromptNgramDrafter(min_n=6, max_n=12, block_size=16)
    d2.reset(single)
    th = d2.propose_tree(105, tree_size=32)
    assert th is not None
    (sy, sp, sd), _ = th
    spred = [0] * 32
    for i in range(15):
        spred[i] = sy[i + 1]
    spred[15] = 777
    semitted, svisited = accept_tree((sy, sp, sd), spred, limit=16)
    assert svisited == list(range(16)), f"Expected full 16-node chain, got {svisited}"
    assert semitted[-1] == 777


def test_ngram_64k_latency():
    d = PromptNgramDrafter(min_n=6, max_n=16, block_size=16)
    seq = [(i * 37) % 50000 for i in range(65536)]
    seq[-6:] = [101, 102, 103, 104, 105, 106]
    seq[1000:1023] = [101, 102, 103, 104, 105, 106] + list(range(200, 217))
    d.reset(seq[:-1])
    t0 = time.perf_counter()
    hit = d.propose_tree(106)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert hit is not None
    assert hit[0][0][1:16] == list(range(200, 215))
    assert dt_ms < 2.0, f"N-gram lookup took {dt_ms:.2f} ms (expected <2 ms)"


def test_page_allocator():
    alloc = PageAllocator(4)
    assert alloc.num_free == 4
    p1 = alloc.allocate(2)
    p2 = alloc.allocate(2)
    assert set(p1).isdisjoint(p2)
    assert alloc.num_free == 0
    alloc.free(p1)
    assert alloc.num_free == 2
    p3 = alloc.allocate(2)
    assert len(p3) == 2


def test_vision_protocol_and_preprocess():
    img = Image.new("RGB", (320, 200), color=(40, 120, 200))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    msgs = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                {"type": "text", "text": "Describe this image."},
            ],
        }
    ]
    norm, imgs = extract_messages_and_images(msgs, allow_images=True)
    assert len(imgs) == 1
    assert norm[0]["content"][0] == {"type": "image"}

    th, tw = smart_resize(200, 320, patch_size=28, max_tokens=256)
    assert th % 28 == 0 and tw % 28 == 0
    pv, grid_thw = preprocess_images(imgs, max_image_tokens=256)
    t, gh, gw = grid_thw[0].tolist()
    assert t == 1 and gh == th // 14 and gw == tw // 14
    assert pv.shape == (gh * gw, 2 * 3 * 14 * 14)

    expanded = expand_image_placeholder_tokens([1, IMAGE_PATCH_TOKEN_ID, 2], grid_thw)
    expected_n = (gh * gw) // 4
    assert expanded[0] == 1
    assert expanded[1] == IMAGE_START_TOKEN_ID
    assert expanded[2 : 2 + expected_n] == [IMAGE_PATCH_TOKEN_ID] * expected_n
    assert expanded[2 + expected_n] == IMAGE_END_TOKEN_ID
    assert expanded[-1] == 2


if __name__ == "__main__":
    test_ngram_linear_and_tree_propose()
    test_ngram_64k_latency()
    test_page_allocator()
    test_vision_protocol_and_preprocess()
    print("ALL v11 unit tests PASSED!")
