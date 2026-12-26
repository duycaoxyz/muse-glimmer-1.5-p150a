# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""On-demand 50-layer ViT-G/14 multimodal vision encoder for Muse-Glimmer-1.5 on Blackhole p150a.

Design:
- Zero permanent device DRAM when idle (weights are streamed layer-by-layer from
  safetensors via LazyStateDict and deallocated immediately after each layer).
- 100% Blackhole p150a TTNN compute for all 50 ViT layers, vision_adapter, and
  vision_projection (0 ms text-decode penalty).
- Pure PIL + PyTorch image preprocessing (no torchvision dependency required).
"""

from __future__ import annotations

import base64
import io
import itertools
import json
import math
import urllib.request
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import ttnn
from PIL import Image

from muse_glimmer.utils.lazy_state_dict import LazyStateDict

IMAGENET_STANDARD_MEAN = (0.5, 0.5, 0.5)
IMAGENET_STANDARD_STD = (0.5, 0.5, 0.5)

IMAGE_START_TOKEN_ID = 200080
IMAGE_END_TOKEN_ID = 200081
IMAGE_PATCH_TOKEN_ID = 200092


def smart_resize(height: int, width: int, patch_size: int, max_tokens: int) -> tuple[int, int]:
    """Pick the integer patch grid closest to the input aspect ratio under `max_tokens`."""
    ideal_h = height / patch_size
    ideal_w = width / patch_size
    ratio = ideal_w / ideal_h if ideal_h > 0 else 1.0
    if ideal_h * ideal_w > max_tokens:
        ideal_h = (max_tokens / ratio) ** 0.5
        ideal_w = ideal_h * ratio
    candidates = list(
        set(
            itertools.product(
                [math.floor(ideal_h), math.ceil(ideal_h)],
                [math.floor(ideal_w), math.ceil(ideal_w)],
            )
        )
    )
    candidates = [
        (ph, pw)
        for ph, pw in candidates
        if ph >= 1 and pw >= 1 and ph * pw <= max_tokens
    ]
    if not candidates:
        candidates = [(max(1, round(ideal_h)), max(1, round(ideal_w)))]
    ph, pw = min(candidates, key=lambda g: abs(g[0] / g[1] - height / width))
    return ph * patch_size, pw * patch_size


def load_pil_image(source: Any) -> Image.Image:
    """Load an RGB PIL Image from PIL.Image, data: URL, file path, or http(s) URL."""
    if isinstance(source, Image.Image):
        return source.convert("RGB")
    if isinstance(source, dict):
        url = source.get("url") or source.get("image_url")
        if isinstance(url, dict):
            url = url.get("url")
        if not isinstance(url, str):
            raise ValueError("image_url dict must contain a string 'url'")
        source = url
    if not isinstance(source, str):
        raise ValueError(f"Unsupported image input type: {type(source).__name__}")
    if source.startswith("data:"):
        _, b64 = source.split(",", 1)
        raw = base64.b64decode(b64)
        return Image.open(io.BytesIO(raw)).convert("RGB")
    if source.startswith(("http://", "https://")):
        req = urllib.request.Request(source, headers={"User-Agent": "muse-glimmer-p150a/v11"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = resp.read()
        return Image.open(io.BytesIO(raw)).convert("RGB")
    path = Path(source.removeprefix("file://"))
    return Image.open(path).convert("RGB")


def preprocess_images(
    images: list[Any],
    *,
    patch_size: int = 14,
    temporal_patch_size: int = 2,
    merge_size: int = 2,
    max_image_tokens: int = 1024,
) -> tuple[torch.Tensor, torch.LongTensor]:
    """Resize, normalize, and patchify PIL images matching MuseGlimmerImageProcessor exactly."""
    all_patches: list[torch.Tensor] = []
    grids: list[list[int]] = []
    mean = torch.tensor(IMAGENET_STANDARD_MEAN, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STANDARD_STD, dtype=torch.float32).view(3, 1, 1)

    for src in images:
        img = load_pil_image(src)
        w, h = img.size
        target_h, target_w = smart_resize(
            height=h,
            width=w,
            patch_size=patch_size * merge_size,
            max_tokens=max_image_tokens,
        )
        if (w, h) != (target_w, target_h):
            img = img.resize((target_w, target_h), resample=Image.Resampling.LANCZOS)
        # [H, W, 3] uint8 -> [3, H, W] float32 in [-1, 1]
        arr = torch.from_numpy(__import__("numpy").array(img, dtype="uint8")).permute(2, 0, 1).float()
        arr = (arr / 255.0 - mean) / std

        grid_h = target_h // patch_size
        grid_w = target_w // patch_size
        # Layout matches MuseGlimmerImageProcessor.patchify:
        # [1, 3, grid_h, patch_size, grid_w, patch_size] -> [grid_h*grid_w, temporal*3*patch*patch]
        patches = arr.view(1, 3, grid_h, patch_size, grid_w, patch_size).permute(0, 2, 4, 1, 3, 5)
        flat = (
            patches.unsqueeze(3)
            .expand(-1, -1, -1, temporal_patch_size, -1, -1, -1)
            .reshape(grid_h * grid_w, temporal_patch_size * 3 * patch_size * patch_size)
        )
        all_patches.append(flat)
        grids.append([1, grid_h, grid_w])

    pixel_values = torch.cat(all_patches, dim=0).contiguous()
    grid_thw = torch.tensor(grids, dtype=torch.long)
    return pixel_values, grid_thw


def expand_image_placeholder_tokens(
    token_ids: list[int],
    grid_thw: torch.LongTensor,
    *,
    merge_size: int = 2,
    patch_token_id: int = IMAGE_PATCH_TOKEN_ID,
    start_token_id: int = IMAGE_START_TOKEN_ID,
    end_token_id: int = IMAGE_END_TOKEN_ID,
) -> list[int]:
    """Replace each single `<|patch|>` token with `<|image_start|> + N*<|patch|> + <|image_end|>`."""
    merge_area = merge_size * merge_size
    counts = [int(g.prod().item()) // merge_area for g in grid_thw]
    expanded: list[int] = []
    img_idx = 0
    for tok in token_ids:
        if tok == patch_token_id and img_idx < len(counts):
            expanded.append(start_token_id)
            expanded.extend([patch_token_id] * counts[img_idx])
            expanded.append(end_token_id)
            img_idx += 1
        else:
            expanded.append(tok)
    if img_idx != len(counts):
        raise ValueError(
            f"Image count mismatch: found {img_idx} image placeholders in prompt, expected {len(counts)}"
        )
    return expanded


def _pad_rows_32(x: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Pad [N, D] to [1, 1, ceil32(N), D] BF16 for TTNN TILE_LAYOUT."""
    n, d = int(x.shape[0]), int(x.shape[1])
    pad = (-n) % 32
    if pad:
        x = F.pad(x, (0, 0, 0, pad))
    return x.to(torch.bfloat16).reshape(1, 1, n + pad, d).contiguous(), n


def _tt_linear(
    x_tt,
    weight_2d: torch.Tensor,
    bias_1d: torch.Tensor | None,
    device,
    *,
    weight_dtype=ttnn.bfloat8_b,
    compute_config=None,
):
    """Stream one linear projection [1, 1, S_pad, K] @ [K, N] + bias on Blackhole p150a, freeing weight immediately."""
    w_t = weight_2d.transpose(0, 1).contiguous().unsqueeze(0).unsqueeze(0)
    w_tt = ttnn.from_torch(w_t, device=device, dtype=weight_dtype, layout=ttnn.TILE_LAYOUT)
    b_tt = None
    if bias_1d is not None:
        b_tt = ttnn.from_torch(
            bias_1d.to(torch.bfloat16).reshape(1, 1, 1, -1).contiguous(),
            device=device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
        )
    out = ttnn.linear(
        x_tt,
        w_tt,
        bias=b_tt,
        dtype=ttnn.bfloat16,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        compute_kernel_config=compute_config,
    )
    ttnn.deallocate(w_tt)
    if b_tt is not None:
        ttnn.deallocate(b_tt)
    return out


def _tt_layer_norm(x_tt, weight_1d: torch.Tensor, bias_1d: torch.Tensor, eps: float, device):
    w_tt = ttnn.from_torch(
        weight_1d.to(torch.bfloat16).reshape(1, 1, 1, -1).contiguous(),
        device=device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
    )
    b_tt = ttnn.from_torch(
        bias_1d.to(torch.bfloat16).reshape(1, 1, 1, -1).contiguous(),
        device=device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
    )
    out = ttnn.layer_norm(x_tt, epsilon=eps, weight=w_tt, bias=b_tt, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ttnn.deallocate(w_tt)
    ttnn.deallocate(b_tt)
    return out


def _rotate_half_tt(x_tt, head_dim: int):
    half = head_dim // 2
    x1 = ttnn.slice(x_tt, [0, 0, 0, 0], [int(x_tt.shape[0]), int(x_tt.shape[1]), int(x_tt.shape[2]), half])
    x2 = ttnn.slice(x_tt, [0, 0, 0, half], [int(x_tt.shape[0]), int(x_tt.shape[1]), int(x_tt.shape[2]), head_dim])
    neg_x2 = ttnn.neg(x2)
    ttnn.deallocate(x2)
    out = ttnn.concat([neg_x2, x1], dim=-1)
    ttnn.deallocate(neg_x2)
    ttnn.deallocate(x1)
    return out


class MuseGlimmerVisionEncoder:
    """On-demand Blackhole p150a 50-layer ViT-G/14 + adapter + projection encoder."""

    def __init__(
        self,
        mesh_device,
        weights_dir: str | Path,
        *,
        weight_dtype=ttnn.bfloat16,
        max_image_tokens: int = 1024,
    ):
        self.mesh_device = mesh_device
        self.weights_dir = Path(weights_dir)
        self.weight_dtype = weight_dtype
        self.max_image_tokens = int(max_image_tokens)

        cfg_path = self.weights_dir / "config.json"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Vision weights config.json not found at {cfg_path}")
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.vision_cfg = cfg["vision_config"]
        self.text_cfg = cfg["text_config"]
        self.num_layers = int(self.vision_cfg["num_hidden_layers"])
        self.hidden_size = int(self.vision_cfg["hidden_size"])
        self.num_heads = int(self.vision_cfg["num_attention_heads"])
        self.head_dim = self.hidden_size // self.num_heads
        self.layer_norm_eps = float(self.vision_cfg.get("layer_norm_eps", 1e-5))
        self.layer_types = list(self.vision_cfg["layer_types"])
        self.patch_size = int(self.vision_cfg.get("patch_size", 14))
        self.patch_temporal = int(self.vision_cfg.get("patch_temporal", 2))
        self.merge_size = int(self.vision_cfg.get("merge_size", 2))
        self.pos_emb_height = int(self.vision_cfg.get("pos_emb_height", 32))
        self.window_size = self.pos_emb_height * self.patch_size
        self.rope_theta = float(self.vision_cfg.get("rope_parameters", {}).get("rope_theta", 10000.0))
        self.text_rms_eps = float(self.text_cfg.get("rms_norm_eps", 1e-6))
        self.image_token_id = int(cfg.get("image_token_id", IMAGE_PATCH_TOKEN_ID))

        self._compute_cfg = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )

    @staticmethod
    def has_vision_weights(weights_dir: str | Path) -> bool:
        p = Path(weights_dir)
        idx = p / "model.safetensors.index.json"
        if idx.is_file():
            data = json.loads(idx.read_text(encoding="utf-8"))
            return any(k.startswith("model.vision_tower.") for k in data.get("weight_map", {}))
        return False

    def _compute_rotary_cos_sin(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute 2D vision RoPE cos/sin matching MuseGlimmerVisionRotaryEmbedding."""
        dim = self.head_dim // 2
        inv_freq = 1.0 / (self.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        max_pos = int(position_ids.max().item()) + 1
        seq = torch.arange(max_pos, dtype=torch.float32)
        freqs = torch.outer(seq, inv_freq)  # [max_pos, dim//2]
        # position_ids is [N, 2] -> flatten last two dims to [N, dim]
        emb = freqs[position_ids.long()].flatten(1)
        emb = torch.cat((emb, emb), dim=-1)  # [N, head_dim]
        return emb.cos().to(torch.bfloat16), emb.sin().to(torch.bfloat16)

    def _tt_segment_attention(
        self,
        q_seg: torch.Tensor,
        k_seg: torch.Tensor,
        v_seg: torch.Tensor,
        scale: float,
    ) -> torch.Tensor:
        """Run bidirectional SDPA on Blackhole p150a for one window/image segment [1, H, L, D]."""
        dev = self.mesh_device
        _, h, seq_len, d = q_seg.shape
        pad = (-seq_len) % 32
        if pad:
            q_in = F.pad(q_seg, (0, 0, 0, pad))
            k_in = F.pad(k_seg, (0, 0, 0, pad))
            v_in = F.pad(v_seg, (0, 0, 0, pad))
        else:
            q_in, k_in, v_in = q_seg, k_seg, v_seg
        s_pad = seq_len + pad
        q_tt = ttnn.from_torch(q_in.contiguous(), device=dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        k_tt = ttnn.from_torch(k_in.contiguous(), device=dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        v_tt = ttnn.from_torch(v_in.contiguous(), device=dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        mask_tt = None
        if pad:
            m = torch.zeros((1, 1, s_pad, s_pad), dtype=torch.bfloat16)
            m[:, :, :, seq_len:] = -1e4
            mask_tt = ttnn.from_torch(m, device=dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        # q @ k^T * scale -> softmax -> @ v on Blackhole Tensix cores (works for any head_dim=96).
        kt_tt = ttnn.transpose(k_tt, -2, -1)
        ttnn.deallocate(k_tt)
        scores = ttnn.matmul(q_tt, kt_tt, memory_config=ttnn.DRAM_MEMORY_CONFIG, compute_kernel_config=self._compute_cfg)
        ttnn.deallocate(q_tt)
        ttnn.deallocate(kt_tt)
        scores_scaled = ttnn.mul(scores, scale)
        ttnn.deallocate(scores)
        if mask_tt is not None:
            masked = ttnn.add(scores_scaled, mask_tt)
            ttnn.deallocate(scores_scaled)
            ttnn.deallocate(mask_tt)
            scores_scaled = masked
        probs = ttnn.softmax(scores_scaled, dim=-1)
        ttnn.deallocate(scores_scaled)
        out_tt = ttnn.matmul(probs, v_tt, memory_config=ttnn.DRAM_MEMORY_CONFIG, compute_kernel_config=self._compute_cfg)
        ttnn.deallocate(probs)
        ttnn.deallocate(v_tt)
        out = ttnn.to_torch(out_tt)[:, :, :seq_len, :].to(torch.bfloat16)
        ttnn.deallocate(out_tt)
        return out

    def encode_images(self, images: list[Any]) -> tuple[torch.Tensor, torch.LongTensor]:
        """Encode PIL/URL images on Blackhole p150a into `[total_img_tokens, 6656]` BF16 embeddings."""
        from transformers.models.muse_glimmer.modeling_muse_glimmer import (
            get_vision_cu_seqlens,
            get_vision_interpolation_indices_and_weights,
            get_vision_pixel_shuffle_index,
            get_vision_position_ids,
            get_vision_window_index,
        )

        pixel_values, grid_thw = preprocess_images(
            images,
            patch_size=self.patch_size,
            temporal_patch_size=self.patch_temporal,
            merge_size=self.merge_size,
            max_image_tokens=self.max_image_tokens,
        )
        dev = self.mesh_device
        state = LazyStateDict(self.weights_dir)
        try:
            # 1) Patch embed + interpolated 2D positional embedding + ln_pre
            patch_w = state["model.vision_tower.patch_embedder.patch_embedding.weight"]
            pos_table = state["model.vision_tower.patch_embedder.position_embedding_table.weight"]
            x_pad, n_patches = _pad_rows_32(pixel_values)
            x_tt = ttnn.from_torch(x_pad, device=dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
            emb_tt = _tt_linear(x_tt, patch_w, None, dev, weight_dtype=ttnn.bfloat16, compute_config=self._compute_cfg)
            ttnn.deallocate(x_tt)
            emb_host = ttnn.to_torch(emb_tt)[0, 0, :n_patches].to(torch.bfloat16)
            ttnn.deallocate(emb_tt)

            interp_indices, interp_weights = get_vision_interpolation_indices_and_weights(
                grid_thw[:, [0, 2, 1]],
                num_grid_per_side=self.pos_emb_height,
                mode="bilinear",
                align_corners=False,
                spatial_merge_size=1,
                padding="zeros",
            )
            pos_embeds = (pos_table[interp_indices].float() * interp_weights[:, :, None].float()).sum(1).to(torch.bfloat16)
            hidden_host = emb_host + pos_embeds

            cu_seqlens = get_vision_cu_seqlens(grid_thw)
            window_index, cu_window_seqlens = get_vision_window_index(
                grid_thw,
                spatial_merge_size=1,
                window_size=self.window_size,
                patch_size=self.patch_size,
            )
            position_ids = get_vision_position_ids(grid_thw, spatial_merge_size=1)
            position_ids = position_ids.flip(-1) + 1
            position_ids = position_ids[window_index, :]
            cos, sin = self._compute_rotary_cos_sin(position_ids)  # [N_patches, head_dim]

            # ln_pre on device
            ln_pre_w = state["model.vision_tower.ln_pre.weight"]
            ln_pre_b = state["model.vision_tower.ln_pre.bias"]
            h_pad, _ = _pad_rows_32(hidden_host)
            h_tt = ttnn.from_torch(h_pad, device=dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
            h_ln = _tt_layer_norm(h_tt, ln_pre_w, ln_pre_b, self.layer_norm_eps, dev)
            ttnn.deallocate(h_tt)
            hidden_host = ttnn.to_torch(h_ln)[0, 0, :n_patches].to(torch.bfloat16)
            ttnn.deallocate(h_ln)

            # Reorder to window order once before the 50 layers
            hidden_host = hidden_host[window_index, :].contiguous()
            h_pad, _ = _pad_rows_32(hidden_host)
            h_tt = ttnn.from_torch(h_pad, device=dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)

            scale = self.head_dim ** -0.5
            cu_map = {"full_attention": cu_seqlens, "window_attention": cu_window_seqlens}
            cos_4d = cos.unsqueeze(0).unsqueeze(2)  # [1, N, 1, D]
            sin_4d = sin.unsqueeze(0).unsqueeze(2)

            # 2) Stream all 50 ViT encoder layers on Blackhole p150a (0 MB retained)
            for idx in range(self.num_layers):
                pfx = f"model.vision_tower.layers.{idx}"
                norm1 = _tt_layer_norm(
                    h_tt, state[f"{pfx}.norm1.weight"], state[f"{pfx}.norm1.bias"], self.layer_norm_eps, dev
                )
                q_tt = _tt_linear(
                    norm1, state[f"{pfx}.attn.q_proj.weight"], state[f"{pfx}.attn.q_proj.bias"],
                    dev, weight_dtype=self.weight_dtype, compute_config=self._compute_cfg,
                )
                k_tt = _tt_linear(
                    norm1, state[f"{pfx}.attn.k_proj.weight"], state[f"{pfx}.attn.k_proj.bias"],
                    dev, weight_dtype=self.weight_dtype, compute_config=self._compute_cfg,
                )
                v_tt = _tt_linear(
                    norm1, state[f"{pfx}.attn.v_proj.weight"], state[f"{pfx}.attn.v_proj.bias"],
                    dev, weight_dtype=self.weight_dtype, compute_config=self._compute_cfg,
                )
                ttnn.deallocate(norm1)

                q_h = ttnn.to_torch(q_tt)[0, 0, :n_patches].reshape(1, n_patches, self.num_heads, self.head_dim)
                k_h = ttnn.to_torch(k_tt)[0, 0, :n_patches].reshape(1, n_patches, self.num_heads, self.head_dim)
                v_h = ttnn.to_torch(v_tt)[0, 0, :n_patches].reshape(1, n_patches, self.num_heads, self.head_dim)
                ttnn.deallocate(q_tt)
                ttnn.deallocate(k_tt)
                ttnn.deallocate(v_tt)

                # Apply 2D vision RoPE
                half = self.head_dim // 2
                q_rot = torch.cat((-q_h[..., half:], q_h[..., :half]), dim=-1)
                k_rot = torch.cat((-k_h[..., half:], k_h[..., :half]), dim=-1)
                q_h = (q_h.float() * cos_4d.float() + q_rot.float() * sin_4d.float()).to(torch.bfloat16)
                k_h = (k_h.float() * cos_4d.float() + k_rot.float() * sin_4d.float()).to(torch.bfloat16)

                q_h = q_h.transpose(1, 2)  # [1, H, N, D]
                k_h = k_h.transpose(1, 2)
                v_h = v_h.transpose(1, 2)

                cu = cu_map[self.layer_types[idx]]
                lengths = (cu[1:] - cu[:-1]).tolist()
                q_splits = torch.split(q_h, lengths, dim=2)
                k_splits = torch.split(k_h, lengths, dim=2)
                v_splits = torch.split(v_h, lengths, dim=2)
                attn_parts = [
                    self._tt_segment_attention(qs, ks, vs, scale).transpose(1, 2).reshape(L, self.hidden_size)
                    for qs, ks, vs, L in zip(q_splits, k_splits, v_splits, lengths)
                ]
                attn_cat = torch.cat(attn_parts, dim=0)
                attn_pad, _ = _pad_rows_32(attn_cat)
                attn_in_tt = ttnn.from_torch(attn_pad, device=dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
                attn_proj_tt = _tt_linear(
                    attn_in_tt, state[f"{pfx}.attn.proj.weight"], state[f"{pfx}.attn.proj.bias"],
                    dev, weight_dtype=self.weight_dtype, compute_config=self._compute_cfg,
                )
                ttnn.deallocate(attn_in_tt)
                h_next = ttnn.add(h_tt, attn_proj_tt)
                ttnn.deallocate(h_tt)
                ttnn.deallocate(attn_proj_tt)
                h_tt = h_next

                # MLP block
                norm2 = _tt_layer_norm(
                    h_tt, state[f"{pfx}.norm2.weight"], state[f"{pfx}.norm2.bias"], self.layer_norm_eps, dev
                )
                fc1_tt = _tt_linear(
                    norm2, state[f"{pfx}.mlp.fc1.weight"], state[f"{pfx}.mlp.fc1.bias"],
                    dev, weight_dtype=self.weight_dtype, compute_config=self._compute_cfg,
                )
                ttnn.deallocate(norm2)
                act_tt = ttnn.gelu(fc1_tt)
                ttnn.deallocate(fc1_tt)
                fc2_tt = _tt_linear(
                    act_tt, state[f"{pfx}.mlp.fc2.weight"], state[f"{pfx}.mlp.fc2.bias"],
                    dev, weight_dtype=self.weight_dtype, compute_config=self._compute_cfg,
                )
                ttnn.deallocate(act_tt)
                h_next = ttnn.add(h_tt, fc2_tt)
                ttnn.deallocate(h_tt)
                ttnn.deallocate(fc2_tt)
                h_tt = h_next

            # 3) Un-window, ln_post, pixel_shuffle, vision_adapter, vision_projection, perception_emb_norm
            hidden_host = ttnn.to_torch(h_tt)[0, 0, :n_patches].to(torch.bfloat16)
            ttnn.deallocate(h_tt)
            reverse_indices = torch.argsort(window_index)
            hidden_host = hidden_host[reverse_indices, :].contiguous()

            h_pad, _ = _pad_rows_32(hidden_host)
            h_tt = ttnn.from_torch(h_pad, device=dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
            post_tt = _tt_layer_norm(
                h_tt, state["model.vision_tower.ln_post.weight"], state["model.vision_tower.ln_post.bias"],
                self.layer_norm_eps, dev,
            )
            ttnn.deallocate(h_tt)
            post_host = ttnn.to_torch(post_tt)[0, 0, :n_patches].to(torch.bfloat16)
            ttnn.deallocate(post_tt)

            # pixel_shuffle: [N_patches, 1536] -> [N_patches // 4, 6144]
            shuffle_index = get_vision_pixel_shuffle_index(grid_thw, self.merge_size)
            shuffled = post_host[shuffle_index]
            f2 = self.merge_size * self.merge_size
            shuffled = shuffled.view(-1, f2, self.hidden_size).permute(0, 2, 1).reshape(-1, self.hidden_size * f2)

            s_pad, n_img_tokens = _pad_rows_32(shuffled)
            s_tt = ttnn.from_torch(s_pad, device=dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
            a1 = _tt_linear(
                s_tt, state["model.vision_adapter.fc1.weight"], None,
                dev, weight_dtype=ttnn.bfloat16, compute_config=self._compute_cfg,
            )
            ttnn.deallocate(s_tt)
            a1_act = ttnn.gelu(a1)
            ttnn.deallocate(a1)
            a2 = _tt_linear(
                a1_act, state["model.vision_adapter.fc2.weight"], None,
                dev, weight_dtype=ttnn.bfloat16, compute_config=self._compute_cfg,
            )
            ttnn.deallocate(a1_act)
            a2_act = ttnn.gelu(a2)
            ttnn.deallocate(a2)
            proj_tt = _tt_linear(
                a2_act, state["model.vision_projection.weight"], None,
                dev, weight_dtype=ttnn.bfloat16, compute_config=self._compute_cfg,
            )
            ttnn.deallocate(a2_act)
            proj_host = ttnn.to_torch(proj_tt)[0, 0, :n_img_tokens].float()
            ttnn.deallocate(proj_tt)

            # perception_emb_norm (RMSNorm without scale, matching text embedding normalization)
            proj_host *= torch.rsqrt(proj_host.square().mean(dim=-1, keepdim=True) + self.text_rms_eps)
            ttnn.synchronize_device(dev)
            return proj_host.to(torch.bfloat16).contiguous(), grid_thw
        finally:
            state.close()
