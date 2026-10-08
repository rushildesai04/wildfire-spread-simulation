"""Frozen Prithvi-EO-1.0-100M encoder for scene feature extraction.

Vendored (encoder only) from IBM/NASA ``prithvi_mae.py``,
https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-1.0-100M, revision
f3a9ea7a1723621b0aeceb4de993093704d712c5. Copyright (c) IBM Corp. 2024, licensed under the
Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0). Changes: removed
the MAE decoder, random masking and coordinate encoders; kept PatchEmbed, the 3-D sin-cos
position embedding and the ViT blocks unchanged so the published weights load exactly.

Model facts (from the repo's config.json): ViT-B (embed 768, depth 12, heads 12), patch
(1, 16, 16), 6 input bands = HLS B02 B03 B04 B05 B06 B07 (blue, green, red, narrow NIR,
SWIR1, SWIR2) in HLS surface-reflectance DN (reflectance x 10000), normalised with the
published per-band mean/std below. Pre-trained at 30 m; our scenes may be coarser (the
experiment uses 60 m), which shifts the spatial scale of each 16x16 token.
"""

from __future__ import annotations

import logging
from functools import partial
from pathlib import Path

import numpy as np
import torch
from timm.models.vision_transformer import Block
from torch import nn

log = logging.getLogger(__name__)

HF_REPO = "ibm-nasa-geospatial/Prithvi-EO-1.0-100M"
HF_REVISION = "f3a9ea7a1723621b0aeceb4de993093704d712c5"
HF_WEIGHTS = "Prithvi_EO_V1_100M.pt"
HLS_MEAN = (
    775.2290211032589,
    1080.992780391705,
    1228.5855250417867,
    2497.2022620507532,
    2204.2139147975554,
    1610.8324823273745,
)
HLS_STD = (
    1281.526139861424,
    1270.0297974547493,
    1399.4802505642526,
    1368.3446143747644,
    1291.6764008585435,
    1154.505683480695,
)
OPTICAL_BANDS = ("blue", "green", "red", "nir", "swir16", "swir22")
EMBED_DIM = 768
PATCH = 16
TILE = 224


# ---------------------------------------------------------------- vendored (Apache-2.0)
def get_1d_sincos_pos_embed_from_grid(embed_dim: int, pos: np.ndarray) -> np.ndarray:
    if embed_dim % 2 != 0:
        raise ValueError("embed_dim must be even")
    omega = np.arange(embed_dim // 2, dtype=float)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000**omega
    out = np.einsum("m,d->md", pos.reshape(-1), omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


def get_3d_sincos_pos_embed(
    embed_dim: int, grid_size: tuple[int, int, int], add_cls_token: bool = False
) -> np.ndarray:
    assert embed_dim % 16 == 0
    t_size, h_size, w_size = grid_size
    w_embed_dim = embed_dim // 16 * 6
    h_embed_dim = embed_dim // 16 * 6
    t_embed_dim = embed_dim // 16 * 4
    w_pos = get_1d_sincos_pos_embed_from_grid(w_embed_dim, np.arange(w_size))
    h_pos = get_1d_sincos_pos_embed_from_grid(h_embed_dim, np.arange(h_size))
    t_pos = get_1d_sincos_pos_embed_from_grid(t_embed_dim, np.arange(t_size))
    w_pos = np.tile(w_pos, (t_size * h_size, 1))
    h_pos = np.tile(np.repeat(h_pos, w_size, axis=0), (t_size, 1))
    t_pos = np.repeat(t_pos, h_size * w_size, axis=0)
    pos = np.concatenate((w_pos, h_pos, t_pos), axis=1)
    if add_cls_token:
        pos = np.concatenate([np.zeros([1, embed_dim]), pos], axis=0)
    return pos


class PatchEmbed(nn.Module):
    """3D version of timm's PatchEmbed (vendored)."""

    def __init__(
        self,
        patch_size: tuple[int, int, int] = (1, 16, 16),
        in_chans: int = 6,
        embed_dim: int = 768,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv3d(
            in_chans, embed_dim, kernel_size=patch_size, stride=patch_size, bias=True
        )
        self.norm = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.proj(x).flatten(2).transpose(1, 2))


class PrithviEncoder(nn.Module):
    """Prithvi ViT encoder (vendored; no masking). Input (B, 6, T, H, W) -> tokens (B, 1+N, 768)."""

    def __init__(
        self, embed_dim: int = EMBED_DIM, depth: int = 12, num_heads: int = 12, in_chans: int = 6
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_embed = PatchEmbed((1, PATCH, PATCH), in_chans, embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        norm_layer = partial(nn.LayerNorm, eps=1e-6)
        self.blocks = nn.ModuleList(
            Block(embed_dim, num_heads, 4.0, qkv_bias=True, norm_layer=norm_layer)  # type: ignore[arg-type]
            for _ in range(depth)
        )
        self.norm = norm_layer(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t, h, w = x.shape[-3:]
        pos = (
            torch.from_numpy(
                get_3d_sincos_pos_embed(
                    self.embed_dim, (t, h // PATCH, w // PATCH), add_cls_token=True
                )
            )
            .float()
            .unsqueeze(0)
            .to(x)
        )
        x = self.patch_embed(x) + pos[:, 1:, :]
        cls = (self.cls_token + pos[:, :1, :]).expand(x.shape[0], -1, -1)
        x = torch.cat((cls, x), dim=1)
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)


# ------------------------------------------------------------------------ our code
def load_encoder(weights_path: Path) -> PrithviEncoder:
    """Load published weights (safe ``weights_only`` load) and verify every encoder key."""
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    if "model" in state and isinstance(state["model"], dict):
        state = state["model"]
    enc = {k.removeprefix("encoder."): v for k, v in state.items() if k.startswith("encoder.")}
    enc.pop("pos_embed", None)  # recomputed for each input size (sin-cos, not learned)
    model = PrithviEncoder()
    missing, unexpected = model.load_state_dict(enc, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"Prithvi weights mismatch: missing={missing[:5]} unexpected={unexpected[:5]}"
        )
    return model.eval()


def default_weights_path(cache_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(HF_REPO, HF_WEIGHTS, revision=HF_REVISION, cache_dir=str(cache_dir))
    )


@torch.no_grad()
def scene_tokens(
    encoder: PrithviEncoder, reflectance: np.ndarray, valid: np.ndarray, device: str = "cpu"
) -> tuple[np.ndarray, np.ndarray]:
    """Frozen features for one scene.

    ``reflectance`` (6, H, W) surface reflectance (0-1) in OPTICAL_BANDS order; ``valid``
    (H, W). Returns (tokens (768, ceil(H/16), ceil(W/16)) float16, token_valid bool), where a
    token is valid if >= 50 % of its pixels had valid optical data. Invalid pixels are set to
    the band mean (0 after normalisation) so they carry no signal.
    """
    c, h, w = reflectance.shape
    if c != 6:
        raise ValueError("Prithvi needs the 6 HLS-equivalent bands")
    mean = np.asarray(HLS_MEAN, np.float32)[:, None, None]
    std = np.asarray(HLS_STD, np.float32)[:, None, None]
    x = (reflectance.astype(np.float32) * 10000.0 - mean) / std
    x[:, ~valid] = 0.0
    x = np.nan_to_num(x, nan=0.0)
    th, tw = -(-h // PATCH), -(-w // PATCH)
    ph, pw = -(-h // TILE) * TILE, -(-w // TILE) * TILE
    padded = np.zeros((6, ph, pw), np.float32)
    padded[:, :h, :w] = x
    vpad = np.zeros((ph, pw), np.float32)
    vpad[:h, :w] = valid
    out = np.zeros((EMBED_DIM, ph // PATCH, pw // PATCH), np.float32)
    dev = torch.device(device)
    model = encoder.to(dev)
    for r in range(0, ph, TILE):
        for col in range(0, pw, TILE):
            tile = torch.from_numpy(padded[:, r : r + TILE, col : col + TILE])[None, :, None].to(
                dev
            )
            tok = model(tile)[0, 1:, :].T.reshape(EMBED_DIM, TILE // PATCH, TILE // PATCH)
            out[:, r // PATCH : (r + TILE) // PATCH, col // PATCH : (col + TILE) // PATCH] = (
                tok.cpu().numpy()
            )
    inside = np.zeros((ph, pw), np.float32)
    inside[:h, :w] = 1.0
    # fraction of IN-IMAGE pixels with valid optical data (padding is not "invalid data")
    n_in = inside.reshape(ph // PATCH, PATCH, pw // PATCH, PATCH).sum(axis=(1, 3))
    n_ok = vpad.reshape(ph // PATCH, PATCH, pw // PATCH, PATCH).sum(axis=(1, 3))
    frac = np.divide(n_ok, n_in, out=np.zeros_like(n_ok), where=n_in > 0)
    return out[:, :th, :tw].astype(np.float16), (frac >= 0.5)[:th, :tw]
