"""Multimodal JEPA: self-supervised pretraining of a shared encoder on scene inputs.

A joint-embedding predictive architecture (Assran et al. 2023, I-JEPA) adapted to aligned
multimodal rasters. No labels are used. The ``TensorSpec`` must group its layers into
``modalities``:

* every modality except ``weather`` gets its own patch stem (``patch`` x ``patch`` cells per
  token); tokens carry a 2-D sin-cos position and a learned modality embedding;
* ``weather`` (coarse, near-uniform over a scene) does not form tokens: it conditions every
  token at its location through FiLM, so the encoder can relate fuels and terrain to wind.

A context encoder sees a subset of the valid tokens and a narrow predictor regresses the
target encoder's embeddings (an EMA of the context encoder, layer-normed) of hidden tokens:

* spatial blocks: ``n_blocks`` rectangles of patch positions, hidden in every modality;
* modality drop: with ``modality_drop_prob``, one modality hidden everywhere, so the encoder
  must predict e.g. optical from terrain and fuels.

Tokens with fewer than ``min_valid_fraction`` valid pixels (cloudy optical, absent layers)
are neither context nor target. The loss is averaged within each modality first, then across
modalities (``loss_balance: modality``), so always-valid, smooth layers such as terrain do
not outweigh often-clouded optical just by contributing more tokens.

Leakage guarantees, as in ``train.py``: only FIT scenes are read (train minus validation
fires, carved with the same function, fraction and seed as downstream training), channel
normalisation is fitted on them, and ``run.json`` records them. ``extract_features`` writes
``source.json`` next to the features so downstream training can refuse an encoder that saw
any of its validation or test scenes.

Run directory: ``encoder.pt`` (context encoder state dict), ``norm.json``, ``run.json``.
Pretraining checkpoints every epoch (``checkpoint.py``) and resumes when re-run.
"""

from __future__ import annotations

import copy
import json
import logging
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field, model_validator
from torch import nn
from torch.nn import functional as F

from wildfire import __version__
from wildfire.core.dataset import DatasetEntry, read_index
from wildfire.core.io import load_scene
from wildfire.core.reproducibility import set_global_seed
from wildfire.modeling.learned.checkpoint import (
    clear_checkpoint,
    fingerprint,
    load_checkpoint,
    save_checkpoint,
)
from wildfire.modeling.learned.layout import ModalityLayout
from wildfire.modeling.learned.parallel import ordered_map
from wildfire.modeling.learned.tensor_cache import TensorCache, cache_root, write_entry
from wildfire.modeling.learned.train import (
    LeakageError,
    _device,
    fit_norm_parallel,
    split_train_val,
)
from wildfire.modeling.tensors import (
    NormalizationStats,
    TensorSpec,
    stack_inputs,
)

log = logging.getLogger(__name__)

SOURCE_FILE = "source.json"


TEMPORAL_DEFAULTS: dict[str, object] = {
    "objective": "masked",
    "fire_modality": "fire",
    "current_fire_channel": "active_fire",
    "temporal_front_fraction": 0.5,
    "horizon_h": 24.0,
    "extra_buffer_km": 20.0,
    "vicreg_weight": 0.0,
}
"""Opt-in fields added 2026-11-19 and their defaults (previous behaviour)."""


class JEPAConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    patch: int = Field(default=8, ge=2, le=32)
    """Cells per token side (8 at 60 m = 480 m tokens)."""
    crop: int = Field(default=128, ge=16, le=512)
    dim: int = Field(default=192, ge=16, le=1024)
    depth: int = Field(default=6, ge=1, le=24)
    heads: int = Field(default=6, ge=1, le=16)
    predictor_dim: int = Field(default=96, ge=16, le=1024)
    predictor_depth: int = Field(default=3, ge=1, le=12)
    n_blocks: int = Field(default=4, ge=1, le=16)
    block_scale: tuple[float, float] = (0.1, 0.2)
    """Area of each hidden block as a fraction of the crop."""
    modality_drop_prob: float = Field(default=0.5, ge=0, le=1)
    min_valid_fraction: float = Field(default=0.5, gt=0, le=1)
    epochs: int = Field(default=100, ge=1, le=10_000)
    crops_per_epoch: int = Field(default=512, ge=1, le=100_000)
    batch_size: int = Field(default=16, ge=1, le=512)
    lr: float = Field(default=5e-4, gt=0)
    weight_decay: float = Field(default=0.05, ge=0)
    warmup_fraction: float = Field(default=0.1, ge=0, lt=1)
    ema_start: float = Field(default=0.996, ge=0, le=1)
    """Target-encoder momentum, raised linearly to 1.0 over training."""
    loss_balance: Literal["modality", "token"] = "modality"
    """modality: mean per modality, then across modalities (each counts equally);
    token: mean over all hidden tokens (modalities weighted by how many tokens they have)."""
    val_fire_fraction: float = Field(default=0.2, ge=0, lt=1)
    """Must match the downstream TrainConfig so pretraining never sees its validation fires."""
    # --- Temporal (future-latent) objective, opt-in (review 2026-11-19 M3). The masked
    # objective predicts hidden tokens of the SAME snapshot, so it can only learn land cover;
    # dynamics need a future target (Qu et al., arXiv 2603.13227; V-JEPA 2-AC, 2506.09985).
    objective: Literal["masked", "temporal", "both"] = "masked"
    """masked: I-JEPA on one snapshot (previous behaviour). temporal: from the scene at as_of
    (forecast weather included, the "action"), predict the target-encoder embeddings of the
    fire tokens of the NEXT-DAY state (current fire replaced by the observed next-24 h fire).
    both: sum of the two losses. Temporal targets come from FIT scenes only."""
    fire_modality: str = "fire"
    """Token modality whose current-fire channel is swapped for the future fire."""
    current_fire_channel: str = "active_fire"
    """Channel-name prefix of the current fire mask inside ``fire_modality``."""
    temporal_front_fraction: float = Field(default=0.5, ge=0, le=1)
    """Share of crops centred on a burning cell (now or next day), so fire tokens are not
    almost always empty."""
    horizon_h: float = Field(default=24.0, gt=0)
    """temporal: horizon of the next-day fire target (the downstream task's horizon)."""
    extra_buffer_km: float = Field(default=20.0, ge=0)
    """Extra (unlabeled-pool) scenes closer than this to any val/test scene are refused."""
    vicreg_weight: float = Field(default=0.0, ge=0)
    """Anti-collapse regulariser on context-encoder outputs (VICReg variance + covariance,
    Bardes et al. 2022, 25:1 as in the paper); 0 = off (previous behaviour)."""
    seed: int = 0
    device: Literal["cpu", "mps", "cuda", "auto"] = "cpu"

    @model_validator(mode="after")
    def _shapes(self) -> JEPAConfig:
        if self.crop % self.patch:
            raise ValueError(f"crop {self.crop} must be a multiple of patch {self.patch}")
        if self.dim % self.heads or self.predictor_dim % self.heads:
            raise ValueError("dim and predictor_dim must be multiples of heads")
        lo, hi = self.block_scale
        if not 0 < lo <= hi <= 1:
            raise ValueError(f"block_scale {self.block_scale} must satisfy 0 < lo <= hi <= 1")
        return self


def sincos_2d(h: int, w: int, dim: int) -> torch.Tensor:
    """(h*w, dim) fixed 2-D sin-cos position embedding, row-major."""
    if dim % 4:
        raise ValueError("dim must be a multiple of 4 for a 2-D sin-cos embedding")
    omega = 1.0 / 10000 ** (torch.arange(dim // 4, dtype=torch.float32) / (dim // 4))
    ys, xs = torch.meshgrid(
        torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing="ij"
    )
    parts = []
    for coord in (ys.reshape(-1), xs.reshape(-1)):
        a = coord[:, None] * omega[None]
        parts += [a.sin(), a.cos()]
    return torch.cat(parts, dim=1)


class MultimodalTokenizer(nn.Module):
    """(B, C, H, W) stack -> tokens (B, M, N, D) and token validity (B, M, N)."""

    def __init__(self, layout: ModalityLayout, cfg: JEPAConfig) -> None:
        super().__init__()
        self.layout, self.patch, self.dim = layout, cfg.patch, cfg.dim
        self.min_valid = cfg.min_valid_fraction
        self.stems = nn.ModuleList(
            nn.Conv2d(len(ch), cfg.dim, cfg.patch, stride=cfg.patch) for ch in layout.channels
        )
        self.modality_embed = nn.Parameter(torch.randn(len(layout.names), cfg.dim) * 0.02)
        self.film: nn.Module | None = None
        if layout.weather:
            head = nn.Linear(cfg.dim, 2 * cfg.dim)
            nn.init.zeros_(head.weight)  # start as identity: gamma = beta = 0
            nn.init.zeros_(head.bias)
            self.film = nn.Sequential(nn.Linear(len(layout.weather), cfg.dim), nn.GELU(), head)

    def embedding(self, gh: int, gw: int, device: torch.device) -> torch.Tensor:
        """(M*N, D) position + modality embedding of every token slot."""
        pos = sincos_2d(gh, gw, self.dim).to(device)
        return (self.modality_embed[:, None, :] + pos[None]).reshape(-1, self.dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, _, h, w = x.shape
        gh, gw = h // self.patch, w // self.patch
        tok = torch.stack(
            [
                stem(x[:, list(ch)]).flatten(2).transpose(1, 2)
                for stem, ch in zip(self.stems, self.layout.channels, strict=True)
            ],
            dim=1,
        )  # (B, M, N, D)
        if self.film is not None:
            wx = F.avg_pool2d(x[:, list(self.layout.weather)], self.patch)
            gamma, beta = self.film(wx.flatten(2).transpose(1, 2)).chunk(2, dim=-1)
            tok = tok * (1 + gamma[:, None]) + beta[:, None]
        tok = tok + self.embedding(gh, gw, x.device).reshape(1, -1, gh * gw, self.dim)
        valid = []
        for vidx in self.layout.valid:
            if vidx:
                frac = F.avg_pool2d(x[:, list(vidx)].amax(dim=1, keepdim=True), self.patch)
                valid.append(frac.flatten(1) >= self.min_valid)
            else:
                valid.append(torch.ones(b, gh * gw, dtype=torch.bool, device=x.device))
        return tok, torch.stack(valid, dim=1)


def _transformer(dim: int, heads: int, depth: int) -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(
        dim, heads, 4 * dim, dropout=0.0, activation="gelu", batch_first=True, norm_first=True
    )
    return nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)


def _attend_mask(attend: torch.Tensor) -> torch.Tensor:
    """Key padding mask; a sample with nothing to attend to attends to everything (its
    outputs are never used) so attention never sees an all-masked row (NaN)."""
    empty = ~attend.any(dim=1, keepdim=True)
    return ~(attend | empty)


class JEPAEncoder(nn.Module):
    def __init__(self, layout: ModalityLayout, cfg: JEPAConfig) -> None:
        super().__init__()
        self.tokenizer = MultimodalTokenizer(layout, cfg)
        self.blocks = _transformer(cfg.dim, cfg.heads, cfg.depth)
        self.norm = nn.LayerNorm(cfg.dim)

    def tokens(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Flattened tokens (B, M*N, D) and validity (B, M*N)."""
        tok, valid = self.tokenizer(x)
        b, m, n, d = tok.shape
        return tok.reshape(b, m * n, d), valid.reshape(b, m * n)

    def encode(self, tok: torch.Tensor, attend: torch.Tensor) -> torch.Tensor:
        return self.norm(self.blocks(tok, src_key_padding_mask=_attend_mask(attend)))


class JEPAPredictor(nn.Module):
    def __init__(self, cfg: JEPAConfig) -> None:
        super().__init__()
        self.inp = nn.Linear(cfg.dim, cfg.predictor_dim)
        self.query = nn.Linear(cfg.dim, cfg.predictor_dim)
        self.mask_token = nn.Parameter(torch.zeros(cfg.predictor_dim))
        self.blocks = _transformer(cfg.predictor_dim, cfg.heads, cfg.predictor_depth)
        self.norm = nn.LayerNorm(cfg.predictor_dim)
        self.out = nn.Linear(cfg.predictor_dim, cfg.dim)

    def forward(
        self,
        z: torch.Tensor,
        slot_embed: torch.Tensor,
        context: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """Context outputs ``z`` (B, T, D) + slot embeddings (T, D) -> predictions (B, T, D)."""
        q = self.mask_token + self.query(slot_embed)[None]
        h = torch.where(target[..., None], q, self.inp(z))
        h = self.blocks(h, src_key_padding_mask=_attend_mask(context | target))
        return self.out(self.norm(h))

    def forward_queries(
        self,
        z: torch.Tensor,
        context: torch.Tensor,
        query_embed: torch.Tensor,
        query_valid: torch.Tensor,
    ) -> torch.Tensor:
        """Temporal objective: context outputs ``z`` (B, T, D) attend together with appended
        query tokens (one per slot in ``query_embed`` (Q, D)), so a slot can be context (now)
        and target (next day) at once. Returns predictions (B, Q, D)."""
        b = z.shape[0]
        q = (self.mask_token + self.query(query_embed))[None].expand(b, -1, -1)
        h = torch.cat([self.inp(z), q], dim=1)
        keep = torch.cat([context, query_valid], dim=1)
        h = self.blocks(h, src_key_padding_mask=_attend_mask(keep))
        return self.out(self.norm(h[:, z.shape[1] :]))


def sample_masks(
    valid: np.ndarray, cfg: JEPAConfig, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Context and target masks (B, M, gh, gw) from token validity of the same shape."""
    b, m, gh, gw = valid.shape
    target = np.zeros_like(valid)
    for i in range(b):
        for _ in range(cfg.n_blocks):
            area = rng.uniform(*cfg.block_scale) * gh * gw
            aspect = math.exp(rng.uniform(math.log(0.75), math.log(1.5)))
            bh = int(np.clip(round(math.sqrt(area * aspect)), 1, gh))
            bw = int(np.clip(round(math.sqrt(area / aspect)), 1, gw))
            r, c = int(rng.integers(gh - bh + 1)), int(rng.integers(gw - bw + 1))
            target[i, :, r : r + bh, c : c + bw] = True
        present = [j for j in range(m) if valid[i, j].any()]
        if len(present) > 1 and rng.random() < cfg.modality_drop_prob:
            target[i, int(rng.choice(present))] = True  # another modality stays as context
    target &= valid
    return valid & ~target, target


def masked_prediction_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    selected: torch.Tensor,
    n_modalities: int,
    balance: Literal["modality", "token"] = "modality",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Smooth-L1 between predicted and target embeddings (B, M*N, D) on ``selected``
    tokens (B, M*N), tokens laid out modality-major. Returns the loss and the per-modality
    mean loss (M,), NaN for modalities with no selected token."""
    b, t, _ = pred.shape
    per_token = F.smooth_l1_loss(pred, target, reduction="none").mean(dim=-1)
    sel = selected.reshape(b, n_modalities, t // n_modalities).float()
    sums = (per_token.reshape(sel.shape) * sel).sum(dim=(0, 2))
    counts = sel.sum(dim=(0, 2))
    present = counts > 0
    per_modality = torch.where(present, sums / counts.clamp(min=1), torch.nan)
    if balance == "modality":
        loss = per_modality[present].mean()
    else:
        loss = sums.sum() / counts.sum().clamp(min=1)
    return loss, per_modality.detach()


def embedding_rank(z: np.ndarray, variance: float = 0.99) -> dict[str, float | int]:
    """Dimensional-collapse diagnostics of embeddings ``z`` (N, D), one row per token.

    ``effective_rank``: exp of the entropy of the normalised singular values of the centred
    embeddings (Roy & Vetterli 2007), between 1 (all variance on one axis) and D (isotropic).
    ``dims_for_variance``: fewest principal components holding ``variance`` of the total.
    Per-dimension spread (the training-time monitor) cannot see dimensional collapse: a few
    high-variance directions keep it large while the other dimensions carry nothing.
    """
    if z.ndim != 2 or len(z) < 2:
        raise ValueError(f"need (N >= 2, D) embeddings, got shape {z.shape}")
    x = np.asarray(z, dtype=np.float64)
    x = x - x.mean(axis=0)
    s = np.linalg.svd(x, compute_uv=False)
    if s.sum() <= 0:
        return {"dim": x.shape[1], "effective_rank": 1.0, "dims_for_variance": 0}
    p = s / s.sum()
    p = p[p > 0]
    var = s**2 / (s**2).sum()
    k = int(np.searchsorted(np.cumsum(var), variance - 1e-12) + 1)
    return {
        "dim": x.shape[1],
        "effective_rank": float(np.exp(-(p * np.log(p)).sum())),
        "dims_for_variance": min(k, len(s)),
    }


def vicreg_terms(z: torch.Tensor, max_tokens: int = 4096) -> torch.Tensor:
    """VICReg variance + covariance penalty (Bardes et al. 2022) on token embeddings (N, D):
    hinge on per-dimension std below 1, plus off-diagonal covariance, weighted 25:1."""
    if len(z) > max_tokens:
        z = z[torch.randperm(len(z), device=z.device)[:max_tokens]]
    if len(z) < 2:
        return z.sum() * 0.0
    z = z - z.mean(dim=0)
    std = torch.sqrt(z.var(dim=0) + 1e-4)
    var = F.relu(1.0 - std).mean()
    cov = (z.T @ z) / (len(z) - 1)
    off = cov - torch.diag(torch.diag(cov))
    return 25.0 * var + (off**2).sum() / z.shape[1]


def _paired_crops(
    now: list[np.ndarray],
    future: list[np.ndarray],
    fire_cells: list[np.ndarray],
    n: int,
    size: int,
    front_fraction: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Same windows from the as_of stacks and their next-day counterparts; with probability
    ``front_fraction`` a window is centred on a cell burning now or next day."""
    c = now[0].shape[0]
    a = np.zeros((n, c, size, size), np.float32)
    b = np.zeros((n, c, size, size), np.float32)
    for k in range(n):
        i = int(rng.integers(len(now)))
        h, w = now[i].shape[-2:]
        ph, pw = min(size, h), min(size, w)
        cells = fire_cells[i]
        if len(cells) and rng.random() < front_fraction:
            cr, cc = divmod(int(cells[int(rng.integers(len(cells)))]), w)
            r = int(np.clip(cr - ph // 2, 0, h - ph))
            col = int(np.clip(cc - pw // 2, 0, w - pw))
        else:
            r, col = int(rng.integers(h - ph + 1)), int(rng.integers(w - pw + 1))
        a[k, :, :ph, :pw] = now[i][:, r : r + ph, col : col + pw]
        b[k, :, :ph, :pw] = future[i][:, r : r + ph, col : col + pw]
    return a, b


def future_stack(
    x_raw: np.ndarray, names: Sequence[str], future_fire: np.ndarray, channel_prefix: str
) -> np.ndarray:
    """Copy of an UNnormalised (C, H, W) stack whose current-fire channel(s) hold the
    next-day fire mask instead (validity channels untouched)."""
    idx = [i for i, n in enumerate(names) if n.startswith(channel_prefix) and "__valid__" not in n]
    if not idx:
        raise ValueError(f"no channel starting with {channel_prefix!r} in {list(names)[:8]}...")
    out = x_raw.copy()
    for i in idx:
        out[i] = future_fire.astype(out.dtype)
    return out


def _random_crops(
    stacks: list[np.ndarray], n: int, size: int, rng: np.random.Generator
) -> np.ndarray:
    """(n, C, size, size) crops; scenes smaller than ``size`` are zero-padded (invalid)."""
    out = np.zeros((n, stacks[0].shape[0], size, size), np.float32)
    for k in range(n):
        x = stacks[int(rng.integers(len(stacks)))]
        h, w = x.shape[-2:]
        ph, pw = min(size, h), min(size, w)
        r, c = int(rng.integers(h - ph + 1)), int(rng.integers(w - pw + 1))
        out[k, :, :ph, :pw] = x[:, r : r + ph, c : c + pw]
    return out


def _fit_entries(
    index_path: Path, split_path: Path, fraction: float, seed: int
) -> tuple[list[DatasetEntry], list[DatasetEntry], set[str]]:
    """Fit and validation entries of the split's train side, and the test scene IDs."""
    split = json.loads(Path(split_path).read_text())
    train_ids, test_ids = set(split["train"]), set(split["test"])
    if train_ids & test_ids:
        raise LeakageError(
            f"split lists scenes in both train and test: {sorted(train_ids & test_ids)[:5]}"
        )
    entries = {e.scene_id: e for e in read_index(index_path)}
    missing = train_ids - set(entries)
    if missing:
        raise ValueError(f"split references scenes absent from index: {sorted(missing)[:5]}")
    train_entries = sorted((entries[s] for s in train_ids), key=lambda e: e.scene_id)
    test_fires = {entries[s].fire_id for s in test_ids if s in entries}
    if {e.fire_id for e in train_entries} & test_fires:
        raise LeakageError("a fire appears in both train and test scenes")
    fit, val = split_train_val(train_entries, fraction, seed)
    if not fit:
        raise ValueError("no pretraining scenes left after carving validation fires")
    return fit, val, test_ids


def _temporal_step(
    encoder: JEPAEncoder,
    target_enc: JEPAEncoder,
    predictor: JEPAPredictor,
    x: torch.Tensor,
    fcrops: np.ndarray,
    i: int,
    cfg: JEPAConfig,
    fire_mod: int,
    m: int,
    gh: int,
    gw: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Future-latent loss for one batch: the context encoder sees the scene at as_of (all
    valid tokens; forecast weather enters through FiLM), the predictor queries every fire-token
    slot and regresses the target encoder's embedding of the NEXT-DAY fire tokens."""
    device = x.device
    xf = torch.from_numpy(fcrops[i : i + len(x)]).to(device)
    tok, valid = encoder.tokens(x)
    z = encoder.encode(tok, valid)
    with torch.no_grad():
        ftok, fvalid = target_enc.tokens(xf)
        zt = F.layer_norm(target_enc.encode(ftok, fvalid), (cfg.dim,))
    n = gh * gw
    slots = encoder.tokenizer.embedding(gh, gw, device)[fire_mod * n : (fire_mod + 1) * n]
    qvalid = fvalid.reshape(len(x), m, n)[:, fire_mod]
    pred = predictor.forward_queries(z, valid, slots, qvalid)
    target = zt.reshape(len(x), m, n, -1)[:, fire_mod]
    per_token = F.smooth_l1_loss(pred, target, reduction="none").mean(dim=-1)
    sel = qvalid.float()
    loss = (per_token * sel).sum() / sel.sum().clamp(min=1)
    return loss, zt, fvalid


def _lr_at(step: int, total: int, cfg: JEPAConfig) -> float:
    warm = int(cfg.warmup_fraction * total)
    if step < warm:
        return cfg.lr * (step + 1) / warm
    progress = (step - warm) / max(1, total - warm)
    return cfg.lr * 0.5 * (1 + math.cos(math.pi * progress))


@dataclass(frozen=True)
class _JepaLoadJob:
    root: Path
    spec: TensorSpec
    norm: NormalizationStats
    temporal: bool
    horizon_h: float
    current_fire_channel: str
    cache_root: Path


def _jepa_load_one(job: _JepaLoadJob, e: DatasetEntry) -> tuple[str, np.ndarray | None]:
    """Normalised stack (and, for the temporal objective, the next-day stack) of one fit
    scene, written to the cache; returns the scene id and its fire cells."""
    scene = load_scene(job.root / e.scene_dir)
    t = stack_inputs(scene.inputs(), job.spec)
    names = job.norm.names
    arr = job.norm.apply(t.x, names)
    arr[~t.valid] = job.spec.fill_value
    write_entry(job.cache_root, t.scene_id, arr)
    if not job.temporal:
        return t.scene_id, None
    # Next-day state of a FIT scene (its training label); never val/test.
    next_day = scene.target_for_horizon(job.horizon_h)
    fut_fire = next_day.data[0].astype(bool) & next_day.valid[0]
    fut = job.norm.apply(future_stack(t.x, names, fut_fire, job.current_fire_channel), names)
    fut[~t.valid] = job.spec.fill_value
    write_entry(job.cache_root, f"{t.scene_id}__future", fut)
    cur = scene.inputs().get(job.current_fire_channel)
    now_fire = cur.data[0].astype(bool) & cur.valid[0] if cur is not None else fut_fire * False
    return t.scene_id, np.flatnonzero(now_fire | fut_fire)


def pretrain(
    index_path: Path,
    data_root: Path,
    split_path: Path,
    spec: TensorSpec,
    cfg: JEPAConfig,
    out_dir: Path,
    extra_index: Path | None = None,
) -> Path:
    """Pretrain the JEPA encoder; scene stacks are memory-mapped from ``out_dir/.cache`` or
    under ``$WILDFIRE_CACHE_DIR`` (deleted afterwards), identical to holding them in RAM.

    ``extra_index``: an additional pool of scenes (e.g. the 2020-2024 scale-up pull) used for
    pretraining only. Refused if it contains any val/test scene or fire, or a scene within
    ``extra_buffer_km`` of one (review 2026-11-19 M4: self-supervision pays off only when the
    unlabeled pool is much larger than the labelled set)."""
    cache = TensorCache(cache_root(Path(out_dir)))
    try:
        return _pretrain(
            index_path, data_root, split_path, spec, cfg, Path(out_dir), cache, extra_index
        )
    finally:
        cache.close()


def _box_km(a: Sequence[float], b: Sequence[float]) -> float:
    """Distance between two lon/lat boxes (west, south, east, north) in km (0 if they
    overlap); equirectangular, accurate to a few % at these scales."""
    lat = math.radians((a[1] + a[3] + b[1] + b[3]) / 4)
    dx = max(0.0, max(a[0], b[0]) - min(a[2], b[2])) * 111.32 * math.cos(lat)
    dy = max(0.0, max(a[1], b[1]) - min(a[3], b[3])) * 110.57
    return math.hypot(dx, dy)


def _extra_entries(
    extra_index: Path, held_out: Sequence[DatasetEntry], held_fires: set[str], buffer_km: float
) -> list[DatasetEntry]:
    extra = read_index(extra_index)
    held_ids = {e.scene_id for e in held_out}
    bad = [e.scene_id for e in extra if e.scene_id in held_ids or e.fire_id in held_fires]
    if bad:
        raise LeakageError(f"extra pretraining pool holds val/test scenes or fires: {bad[:5]}")
    boxes = [e.lonlat_bounds for e in held_out if e.lonlat_bounds is not None]
    near = [
        e.scene_id
        for e in extra
        if e.lonlat_bounds is None or any(_box_km(e.lonlat_bounds, b) < buffer_km for b in boxes)
    ]
    if near:
        raise LeakageError(
            f"extra pretraining scenes within {buffer_km} km of a val/test scene (or without "
            f"bounds): {near[:5]} ({len(near)} total); filter the pool first"
        )
    return extra


def _pretrain(
    index_path: Path,
    data_root: Path,
    split_path: Path,
    spec: TensorSpec,
    cfg: JEPAConfig,
    out_dir: Path,
    cache: TensorCache,
    extra_index: Path | None = None,
) -> Path:
    set_global_seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    fit_entries, val_entries, test_ids = _fit_entries(
        index_path, split_path, cfg.val_fire_fraction, cfg.seed
    )
    extra_ids: list[str] = []
    if extra_index is not None:
        by_id = {e.scene_id: e for e in read_index(index_path, only_ok=False)}
        held = [*val_entries, *(by_id[i] for i in test_ids if i in by_id)]
        extra = _extra_entries(extra_index, held, {e.fire_id for e in held}, cfg.extra_buffer_km)
        known = {e.scene_id for e in fit_entries}
        extra = [e for e in extra if e.scene_id not in known]
        extra_ids = [e.scene_id for e in extra]
        fit_entries = [*fit_entries, *extra]
        log.info("jepa pretrain: +%d scene(s) from the extra pool %s", len(extra), extra_index)
    log.info(
        "jepa pretrain: %d fit scene(s) / %d fire(s); excluded %d val + %d test scene(s)",
        len(fit_entries),
        len({e.fire_id for e in fit_entries}),
        len(val_entries),
        len(test_ids),
    )

    # Both passes prepare scenes in parallel (learned/parallel.py), identical to serial.
    norm = fit_norm_parallel(data_root, spec, fit_entries)
    norm.assert_not_fitted_on([e.scene_id for e in val_entries] + sorted(test_ids))
    names = norm.names
    stacks: list[np.ndarray] = []
    futures: list[np.ndarray] = []
    fire_cells: list[np.ndarray] = []
    temporal = cfg.objective in ("temporal", "both")
    job = _JepaLoadJob(
        Path(data_root), spec, norm, temporal, cfg.horizon_h, cfg.current_fire_channel, cache.root
    )
    # second pass: normalise, then keep only a memmap of each stack
    for scene_id, cells in ordered_map(partial(_jepa_load_one, job), fit_entries):
        stacks.append(cache.adopt(scene_id))
        if temporal:
            futures.append(cache.adopt(f"{scene_id}__future"))
            assert cells is not None
            fire_cells.append(cells)
    layout = ModalityLayout.from_spec(spec, names)
    fire_mod = (
        list(layout.names).index(cfg.fire_modality) if cfg.fire_modality in layout.names else -1
    )
    if temporal and fire_mod < 0:
        raise ValueError(f"temporal objective needs a {cfg.fire_modality!r} token modality")

    device = _device(cfg.device)
    encoder = JEPAEncoder(layout, cfg).to(device)
    target_enc = copy.deepcopy(encoder).requires_grad_(False)
    predictor = JEPAPredictor(cfg).to(device)
    params = [*encoder.parameters(), *predictor.parameters()]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    rng = np.random.default_rng(cfg.seed)
    steps_per_epoch = math.ceil(cfg.crops_per_epoch / cfg.batch_size)
    total = cfg.epochs * steps_per_epoch
    gh = gw = cfg.crop // cfg.patch
    m = len(layout.names)

    out_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, float | int]] = []
    step = 0
    elapsed = 0.0
    ema = cfg.ema_start
    cfg_fp = cfg.model_dump(mode="json")
    for key, default in TEMPORAL_DEFAULTS.items():  # fields added 2026-11-19: at their
        if cfg_fp.get(key) == default:  # defaults they stay out, so runs from before resume
            del cfg_fp[key]
    fp = fingerprint(
        cfg_fp,
        spec.model_dump(mode="json"),
        [e.scene_id for e in fit_entries],
        sorted(test_ids),
    )
    modules: dict[str, nn.Module] = {
        "encoder": encoder,
        "target": target_enc,
        "predictor": predictor,
    }
    start = 1
    resumed = load_checkpoint(out_dir, fp, modules, opt, rng)
    if resumed is not None:
        done, st = resumed
        start, history, step, elapsed = done + 1, st["history"], st["step"], st["elapsed"]
    t0 = time.monotonic() - elapsed
    for epoch in range(start, cfg.epochs + 1):
        encoder.train()
        predictor.train()
        if temporal:
            crops, fcrops = _paired_crops(
                stacks,
                futures,
                fire_cells,
                cfg.crops_per_epoch,
                cfg.crop,
                cfg.temporal_front_fraction,
                rng,
            )
        else:
            crops = _random_crops(stacks, cfg.crops_per_epoch, cfg.crop, rng)
        t_losses: list[float] = []
        losses: list[float] = []
        spreads: list[float] = []
        mod_losses: list[np.ndarray] = []
        for i in range(0, len(crops), cfg.batch_size):
            x = torch.from_numpy(crops[i : i + cfg.batch_size]).to(device)
            if cfg.objective == "temporal":
                loss_t, zt, tvalid = _temporal_step(
                    encoder, target_enc, predictor, x, fcrops, i, cfg, fire_mod, m, gh, gw
                )
                if cfg.vicreg_weight > 0:
                    tok_c, val_c = encoder.tokens(x)
                    zc = encoder.encode(tok_c, val_c)
                    loss_t = loss_t + cfg.vicreg_weight * vicreg_terms(zc[val_c])
                for g in opt.param_groups:
                    g["lr"] = _lr_at(step, total, cfg)
                ema = cfg.ema_start + (1.0 - cfg.ema_start) * step / max(1, total - 1)
                step += 1
                opt.zero_grad()
                loss_t.backward()
                opt.step()
                with torch.no_grad():
                    for pt, pc in zip(target_enc.parameters(), encoder.parameters(), strict=True):
                        pt.mul_(ema).add_(pc.detach(), alpha=1 - ema)
                    spreads.append(float(zt[tvalid].std(dim=0).mean().cpu()))
                losses.append(float(loss_t.detach().cpu()))
                t_losses.append(losses[-1])
                continue
            tok, valid = encoder.tokens(x)
            ctx_np, tgt_np = sample_masks(valid.reshape(-1, m, gh, gw).cpu().numpy(), cfg, rng)
            ctx = torch.from_numpy(ctx_np.reshape(len(x), -1)).to(device)
            tgt = torch.from_numpy(tgt_np.reshape(len(x), -1)).to(device)
            usable = ctx.any(dim=1) & tgt.any(dim=1)
            for g in opt.param_groups:
                g["lr"] = _lr_at(step, total, cfg)
            ema = cfg.ema_start + (1.0 - cfg.ema_start) * step / max(1, total - 1)
            step += 1
            if not usable.any():
                continue
            with torch.no_grad():
                ttok, tvalid = target_enc.tokens(x)
                zt = F.layer_norm(target_enc.encode(ttok, tvalid), (cfg.dim,))
            z = encoder.encode(tok, ctx)
            slots = encoder.tokenizer.embedding(gh, gw, device)
            pred = predictor(z, slots, ctx, tgt)
            loss, per_mod = masked_prediction_loss(
                pred, zt, tgt & usable[:, None], m, cfg.loss_balance
            )
            mod_losses.append(per_mod.cpu().numpy())
            if cfg.objective == "both":
                loss_t, _, _ = _temporal_step(
                    encoder, target_enc, predictor, x, fcrops, i, cfg, fire_mod, m, gh, gw
                )
                loss = loss + loss_t
                t_losses.append(float(loss_t.detach().cpu()))
            if cfg.vicreg_weight > 0:
                loss = loss + cfg.vicreg_weight * vicreg_terms(z[ctx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                for pt, pc in zip(target_enc.parameters(), encoder.parameters(), strict=True):
                    pt.mul_(ema).add_(pc.detach(), alpha=1 - ema)
                # Collapse monitor: per-dimension spread of target embeddings across tokens.
                spreads.append(float(zt[tvalid].std(dim=0).mean().cpu()))
            losses.append(float(loss.detach().cpu()))
        rec: dict[str, float | int] = {
            "epoch": epoch,
            "loss": float(np.mean(losses)) if losses else float("nan"),
            "target_std": float(np.mean(spreads)) if spreads else float("nan"),
            "ema": ema,
        }
        if t_losses:
            rec["loss_temporal"] = float(np.mean(t_losses))
        if mod_losses:
            per_epoch = np.nanmean(np.stack(mod_losses), axis=0)  # NaN: never hidden this epoch
            rec.update(
                {f"loss_{n}": float(v) for n, v in zip(layout.names, per_epoch, strict=True)}
            )
        history.append(rec)
        log.info("jepa epoch %d: %s", epoch, {k: v for k, v in rec.items() if k != "epoch"})
        save_checkpoint(
            out_dir,
            fp,
            epoch,
            modules,
            opt,
            rng,
            {"history": history, "step": step, "elapsed": time.monotonic() - t0},
        )

    torch.save(encoder.state_dict(), out_dir / "encoder.pt")
    norm.save(out_dir / "norm.json")
    run = {
        "wildfire_cv_version": __version__,
        "torch_version": torch.__version__,
        "config": cfg.model_dump(mode="json"),
        "tensor_spec": spec.model_dump(mode="json"),
        "channels": list(names),
        "token_modalities": list(layout.names),
        "film_channels": [names[i] for i in layout.weather],
        "pretrain_scenes": [e.scene_id for e in fit_entries],
        "extra_pool_scenes": extra_ids,
        "val_scenes_excluded": [e.scene_id for e in val_entries],
        "test_scenes_excluded": sorted(test_ids),
        "split_file": str(split_path),
        "index_file": str(index_path),
        "history": history,
        "train_seconds": round(time.monotonic() - t0, 2),
    }
    (out_dir / "run.json").write_text(json.dumps(run, indent=2))
    clear_checkpoint(out_dir)
    log.info("jepa run written to %s", out_dir)
    return out_dir


def load_encoder(
    run_dir: Path,
) -> tuple[JEPAEncoder, TensorSpec, NormalizationStats, dict[str, Any]]:
    run = json.loads((run_dir / "run.json").read_text())
    cfg = JEPAConfig.model_validate(run["config"])
    spec = TensorSpec.model_validate(run["tensor_spec"])
    encoder = JEPAEncoder(ModalityLayout.from_spec(spec, run["channels"]), cfg)
    encoder.load_state_dict(
        torch.load(run_dir / "encoder.pt", map_location="cpu", weights_only=True)
    )
    return encoder.eval(), spec, NormalizationStats.load(run_dir / "norm.json"), run


@torch.no_grad()
def scene_features(
    encoder: JEPAEncoder,
    x: np.ndarray,
    cfg: JEPAConfig,
    device: torch.device,
    hide: Sequence[str] = (),
) -> tuple[np.ndarray, np.ndarray]:
    """Per-patch features (D, gh, gw) and validity (gh, gw) for one normalised (C, H, W).

    The scene is tiled into ``crop`` windows (the context size seen in pretraining); each
    patch feature is the mean of its valid modality tokens' encoder outputs. ``hide``: token
    modalities the encoder may not attend to and that are left out of the mean, as in
    pretraining's modality drop (used to probe what the encoder infers about them).
    """
    names = encoder.tokenizer.layout.names
    unknown = set(hide) - set(names)
    if unknown:
        raise ValueError(f"cannot hide {sorted(unknown)}; modalities are {list(names)}")
    shown = torch.tensor([n not in hide for n in names], device=device)
    _, h, w = x.shape
    ph, pw = -h % cfg.crop, -w % cfg.crop
    xp = np.pad(x, ((0, 0), (0, ph), (0, pw)))
    g = cfg.crop // cfg.patch
    gh, gw = xp.shape[1] // cfg.patch, xp.shape[2] // cfg.patch
    feats = np.zeros((cfg.dim, gh, gw), np.float32)
    valid = np.zeros((gh, gw), bool)
    m = len(encoder.tokenizer.layout.names)
    for r in range(0, xp.shape[1], cfg.crop):
        for col in range(0, xp.shape[2], cfg.crop):
            tile = torch.from_numpy(xp[None, :, r : r + cfg.crop, col : col + cfg.crop]).to(device)
            tok, tv = encoder.tokens(tile)
            tv = (tv.reshape(m, g * g) & shown[:, None]).reshape(1, m * g * g)
            z = encoder.encode(tok, tv).reshape(m, g * g, cfg.dim)
            v = tv.reshape(m, g * g)
            mean = (z * v[..., None]).sum(0) / v.sum(0).clamp(min=1)[:, None]
            rr, cc = r // cfg.patch, col // cfg.patch
            feats[:, rr : rr + g, cc : cc + g] = mean.T.reshape(cfg.dim, g, g).cpu().numpy()
            valid[rr : rr + g, cc : cc + g] = v.any(0).reshape(g, g).cpu().numpy()
    return feats, valid


def extract_features(
    run_dir: Path, data_root: Path, entries: Sequence[DatasetEntry], out_dir: Path
) -> Path:
    """Write ``<scene_id>.npz`` (tokens, valid, shape, patch) per scene and ``source.json``.

    Resumable: scenes with features already on disk are skipped.
    """
    encoder, spec, norm, run = load_encoder(run_dir)
    cfg = JEPAConfig.model_validate(run["config"])
    device = _device(cfg.device)
    encoder.to(device)
    out_dir.mkdir(parents=True, exist_ok=True)
    source = {
        "jepa_run": str(run_dir),
        "pretrain_scenes": run["pretrain_scenes"],
        "patch": cfg.patch,
        "dim": cfg.dim,
    }
    src_path = out_dir / SOURCE_FILE
    if src_path.exists() and json.loads(src_path.read_text()) != source:
        raise ValueError(f"{out_dir} holds features of a different JEPA run; use a new directory")
    src_path.write_text(json.dumps(source, indent=2))
    for i, e in enumerate(entries, start=1):
        path = out_dir / f"{e.scene_id}.npz"
        if path.exists():
            continue
        t = stack_inputs(load_scene(data_root / e.scene_dir).inputs(), spec, norm)
        if list(t.names) != run["channels"]:
            raise ValueError(f"{e.scene_id}: channel layout differs from the JEPA run's")
        feats, valid = scene_features(encoder, t.x, cfg, device)
        np.savez_compressed(
            path, tokens=feats, valid=valid, shape=np.array(t.x.shape[1:]), patch=cfg.patch
        )
        log.info("[%d/%d] jepa features %s", i, len(entries), e.scene_id)
    return out_dir
