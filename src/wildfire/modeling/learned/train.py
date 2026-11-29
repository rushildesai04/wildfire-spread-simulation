"""Leakage-safe training of the reference learned models.

Inputs: a dataset index, a split JSON (from ``python -m wildfire.evaluation split``), a
``TensorSpec`` and a ``TrainConfig``. Guarantees, each enforced in code:

* Only scenes listed as ``train`` in the split are read; any overlap with ``test`` aborts.
* Validation fires are carved from the training FIRES (seeded), never scenes, so no fire
  contributes to both fitting and model selection.
* Channel normalisation is fitted on train-minus-validation scenes only and saved with the
  run; ``assert_not_fitted_on`` is checked against validation and test scenes.
* Loss is masked to target-valid pixels; nothing outside the scene grid is fabricated.

Training checkpoints every epoch (``checkpoint.py``); calling ``train`` again on an
interrupted run directory resumes after the last finished epoch, bitwise identical on CPU.

The run directory holds ``model.pt`` (state dict), ``run.json`` (config, channel names,
scene/fire lists, per-epoch metrics, software versions, seed), ``norm.json`` and, when there
are validation fires, ``threshold.json`` (validation-tuned decision threshold, used only by
``LearnedSceneModel(calibrated=True)``; see calibrate.py).
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field
from scipy import ndimage
from torch import nn

from wildfire import __version__
from wildfire.core.dataset import DatasetEntry, read_index
from wildfire.core.io import load_scene
from wildfire.core.reproducibility import set_global_seed
from wildfire.core.scoring import average_precision
from wildfire.modeling.learned.augment import D4Augment
from wildfire.modeling.learned.checkpoint import (
    clear_checkpoint,
    fingerprint,
    load_checkpoint,
    save_checkpoint,
)
from wildfire.modeling.learned.features import (
    FeatureSpec,
    PrithviPCA,
    extra_channels,
    feature_tokens_path,
    jepa_dir,
)
from wildfire.modeling.learned.layout import ModalityLayout
from wildfire.modeling.learned.networks import build_network, pad_to_multiple, required_multiple
from wildfire.modeling.learned.parallel import ordered_map
from wildfire.modeling.learned.tensor_cache import TensorCache, cache_root, write_entry
from wildfire.modeling.tensors import (
    ChannelSums,
    NormalizationStats,
    TensorSpec,
    channel_sums,
    normalization_from_sums,
    stack_inputs,
)

log = logging.getLogger(__name__)


CURRENT_FIRE_LAYER = "active_fire"
SPREAD_DEFAULTS: dict[str, object] = {
    "current_fire_weight": 1.0,
    "loss": "bce",
    "focal_gamma": 2.0,
    "sampling": "uniform",
    "front_fraction": 0.5,
    "front_radius_m": 2000.0,
    "select_metric": "iou",
    "fusion_op": "softmax",
}
"""Opt-in spread-aligned fields and their defaults (previous behaviour)."""


class TrainConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    architecture: Literal["unet", "pixel_logistic", "fusion"] = "unet"
    horizon_h: float = Field(gt=0)
    target_layer: str | None = None
    epochs: int = Field(default=20, ge=1, le=1000)
    patch_size: int = Field(default=128, ge=16, le=1024)
    patches_per_epoch: int = Field(default=256, ge=1, le=100_000)
    batch_size: int = Field(default=8, ge=1, le=256)
    lr: float = Field(default=1e-3, gt=0)
    weight_decay: float = Field(default=1e-4, ge=0)
    unet_base: int = Field(default=32, ge=4, le=256)
    unet_depth: int = Field(default=3, ge=1, le=5)
    val_fire_fraction: float = Field(default=0.2, ge=0, lt=1)
    max_pos_weight: float = Field(default=50.0, ge=1)
    modality_dropout: float = Field(default=0.0, ge=0, lt=1)
    """fusion only: probability of hiding each modality from a training sample."""
    # --- Spread-aligned training (2026-11-19 review M1; all opt-in, defaults = previous
    # behaviour). The headline metric is new-burn IoU, but the default loss and model
    # selection are dominated by cells already burning at as_of (persistence).
    current_fire_weight: float = Field(default=1.0, ge=0, le=1)
    """Loss weight of cells burning at as_of (1 = previous behaviour, 0 = new-burn domain
    only, as scored by the evaluator)."""
    loss: Literal["bce", "focal"] = "bce"
    focal_gamma: float = Field(default=2.0, ge=0, le=10)
    """focal only: (1 - p_t)^gamma modulation on top of the pos_weight-balanced BCE."""
    sampling: Literal["uniform", "front"] = "uniform"
    front_fraction: float = Field(default=0.5, ge=0, le=1)
    """sampling=front: share of patches centred on a cell within ``front_radius_m`` of the
    current fire (the rest uniform), so the spread zone is not starved of gradient."""
    front_radius_m: float = Field(default=2000.0, gt=0)
    select_metric: Literal["iou", "new_iou", "new_ap"] = "iou"
    """Validation metric for keeping the best epoch: pooled IoU@0.5 over all target cells
    (previous behaviour), pooled new-burn IoU@0.5, or new-burn average precision."""
    fusion_op: Literal["softmax", "sum", "gated"] = "softmax"
    """fusion only: how modality features combine (review M2). softmax = per-pixel convex
    weights from each modality alone (previous behaviour); sum = masked sum; gated =
    independent sigmoid gates computed from all modalities jointly."""
    augment: Literal["none", "d4"] = "none"
    """Training patches only: "d4" = random flip/rot90 with wind and aspect vector channels
    rotated to match (learned/augment.py). Never applied to validation or test."""
    seed: int = 0
    device: Literal["cpu", "mps", "cuda", "auto"] = "cpu"
    extra_features: tuple[FeatureSpec, ...] = ()
    """Extra channels (Prithvi PCA, stored physics predictions); see learned/features.py."""
    """cpu is the default for bitwise-reproducible runs; mps/cuda are faster but not."""


@dataclass
class _Sample:
    scene_id: str
    fire_id: str
    x: np.ndarray  # (C, H, W) float32, normalised; a read-only memmap when cached
    y: np.ndarray  # (H, W) float32 0/1
    # m (target valid) follows; cur/front added 2026-11-19 for spread-aligned training
    m: np.ndarray  # (H, W) bool, target valid
    cur: np.ndarray | None = None  # (H, W) bool burning at as_of (current-fire valid & set)
    cur_valid: np.ndarray | None = None  # (H, W) bool current-fire layer valid
    front: np.ndarray | None = None  # flat indices of cells near the current fire


class LeakageError(RuntimeError):
    pass


def _device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def split_train_val(
    entries: list[DatasetEntry], fraction: float, seed: int
) -> tuple[list[DatasetEntry], list[DatasetEntry]]:
    fires = sorted({e.fire_id for e in entries})
    n_val = round(fraction * len(fires)) if len(fires) > 1 else 0
    order = np.random.default_rng(seed).permutation(len(fires))
    val_fires = {fires[i] for i in order[:n_val]}
    return (
        [e for e in entries if e.fire_id not in val_fires],
        [e for e in entries if e.fire_id in val_fires],
    )


@dataclass(frozen=True)
class _LoadJob:
    """Everything a worker needs to prepare one scene (picklable for spawned processes)."""

    root: Path
    spec: TensorSpec
    norm: NormalizationStats | None
    horizon_h: float
    target_layer: str | None
    extras: tuple[FeatureSpec, ...]
    pca: PrithviPCA | None
    cache_root: Path | None
    front_radius_m: float | None


def _norm_sums(root: Path, spec: TensorSpec, e: DatasetEntry) -> ChannelSums:
    """Normalisation sums of one scene's raw stack (worker-side half of the fit pass)."""
    return channel_sums(stack_inputs(load_scene(root / e.scene_dir).inputs(), spec))


def fit_norm_parallel(
    root: Path, spec: TensorSpec, entries: list[DatasetEntry]
) -> NormalizationStats:
    """``fit_normalization`` over these scenes' raw stacks, scenes prepared in parallel;
    bit-identical to the serial fit (sums are added in scene order)."""
    return normalization_from_sums(ordered_map(partial(_norm_sums, root, spec), entries))


def _load_one(job: _LoadJob, e: DatasetEntry) -> _Sample:
    scene = load_scene(job.root / e.scene_dir)
    t = scene.target_for_horizon(job.horizon_h, job.target_layer)
    x = stack_inputs(scene.inputs(), job.spec, job.norm).x
    if job.extras:
        ex, _ = extra_channels(list(job.extras), e.scene_id, job.root, job.horizon_h, job.pca)
        x = np.concatenate([x, ex])
    if job.cache_root is not None:
        write_entry(job.cache_root, e.scene_id, x)
        x = np.empty((0,), np.float32)  # the parent memory-maps the written entry
    cur_layer = scene.inputs().get(CURRENT_FIRE_LAYER)
    if cur_layer is not None:
        cur_valid = cur_layer.valid[0].copy()
        cur = cur_layer.data[0].astype(bool) & cur_valid
    else:
        cur_valid = np.zeros(t.valid[0].shape, bool)
        cur = np.zeros(t.valid[0].shape, bool)
    front = None
    if job.front_radius_m is not None and cur.any():
        res = scene.spec.grid.resolution_m
        near = ndimage.distance_transform_edt(~cur) * res <= job.front_radius_m
        front = np.flatnonzero(near & t.valid[0])
    return _Sample(
        e.scene_id,
        e.fire_id,
        x,
        t.data[0].astype(np.float32),
        t.valid[0].copy(),
        cur,
        cur_valid,
        front,
    )


def _load(
    entries: list[DatasetEntry],
    root: Path,
    spec: TensorSpec,
    norm: NormalizationStats | None,
    horizon_h: float,
    target_layer: str | None,
    extras: tuple[FeatureSpec, ...] = (),
    pca: PrithviPCA | None = None,
    cache: TensorCache | None = None,
    front_radius_m: float | None = None,
) -> list[_Sample]:
    """Normalised input stacks and targets; with ``cache`` the stacks live on disk (memmap).

    Every sample also carries the current-fire mask (the evaluator's new-burn domain is
    target-valid & current-fire-valid & not burning, ``core/scoring.py``); with
    ``front_radius_m`` it carries the flat indices of target-valid cells within that distance
    of the current fire (patch centres for ``sampling=front``). Scenes are prepared in
    parallel (``learned/parallel.py``); the samples are identical to a serial load."""
    job = _LoadJob(
        Path(root),
        spec,
        norm,
        horizon_h,
        target_layer,
        tuple(extras),
        pca,
        cache.root if cache is not None else None,
        front_radius_m,
    )
    out = []
    for sample in ordered_map(partial(_load_one, job), entries):
        if cache is not None:
            sample.x = cache.adopt(sample.scene_id)
        out.append(sample)
    return out


def _patches(
    samples: list[_Sample],
    n: int,
    size: int,
    rng: np.random.Generator,
    augment: D4Augment | None = None,
    current_fire_weight: float = 1.0,
    front_fraction: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``n`` training patches: inputs, targets and the per-cell loss WEIGHT map (target-valid
    cells weigh 1, cells burning at as_of ``current_fire_weight``). With the defaults the
    weights are the target-valid mask and the RNG stream is unchanged from earlier versions,
    so existing runs reproduce exactly."""
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    ms: list[np.ndarray] = []
    while len(xs) < n:
        s = samples[int(rng.integers(len(samples)))]
        h, w = s.y.shape
        ph, pw = min(size, h), min(size, w)
        if (
            front_fraction > 0
            and s.front is not None
            and len(s.front)
            and (rng.random() < front_fraction)
        ):
            centre = int(s.front[int(rng.integers(len(s.front)))])
            cr, cc = divmod(centre, w)
            r = int(np.clip(cr - ph // 2, 0, h - ph))
            c = int(np.clip(cc - pw // 2, 0, w - pw))
        else:
            r, c = int(rng.integers(h - ph + 1)), int(rng.integers(w - pw + 1))
        m = s.m[r : r + ph, c : c + pw]
        if current_fire_weight < 1.0 and s.cur is not None:
            # Same domain as the evaluator's new-burn metrics when the weight is 0.
            cur = s.cur[r : r + ph, c : c + pw]
            wm = np.where(cur, current_fire_weight, 1.0).astype(np.float32) * m
            if current_fire_weight == 0.0 and s.cur_valid is not None:
                wm *= s.cur_valid[r : r + ph, c : c + pw]
        else:
            wm = m.astype(np.float32)
        if not wm.any():
            continue
        x = np.zeros((s.x.shape[0], size, size), np.float32)
        y = np.zeros((size, size), np.float32)
        mm = np.zeros((size, size), np.float32)
        x[:, :ph, :pw] = s.x[:, r : r + ph, c : c + pw]
        y[:ph, :pw] = s.y[r : r + ph, c : c + pw]
        mm[:ph, :pw] = wm
        if augment is not None:
            x, y, mm = augment.random(x, y, mm, rng)
        xs.append(x)
        ys.append(y)
        ms.append(mm)
    return np.stack(xs), np.stack(ys), np.stack(ms)


def _masked_bce(
    logits: torch.Tensor,
    y: torch.Tensor,
    m: torch.Tensor,
    pos_weight: float,
    focal_gamma: float | None = None,
) -> torch.Tensor:
    """pos_weight-balanced BCE weighted per cell by ``m`` (0/1 mask or loss weights). With
    ``focal_gamma`` each term is scaled by (1 - p_t)^gamma (Lin et al. 2017; focal loss is
    the largest single training change in WSTS+, arXiv 2502.12003)."""
    loss = nn.functional.binary_cross_entropy_with_logits(
        logits, y, reduction="none", pos_weight=torch.tensor(pos_weight, device=logits.device)
    )
    if focal_gamma is not None:
        p = torch.sigmoid(logits)
        p_t = p * y + (1 - p) * (1 - y)
        loss = loss * (1 - p_t).pow(focal_gamma)
    return (loss * m).sum() / m.sum().clamp(min=1)


@torch.no_grad()
def predict_full(
    net: nn.Module,
    x: np.ndarray,
    multiple: int,
    device: torch.device,
    drop: tuple[str, ...] = (),
) -> np.ndarray:
    """Probability map (H, W) for one (C, H, W) array; ``drop``: fusion modalities to hide."""
    net.eval()
    t, (h, w) = pad_to_multiple(torch.from_numpy(x)[None].to(device), multiple)
    logits = net(t, drop) if drop else net(t)
    return torch.sigmoid(logits)[0, 0, :h, :w].cpu().numpy().astype(np.float32)


def _evaluate(
    net: nn.Module, samples: list[_Sample], multiple: int, device: torch.device
) -> dict[str, float | None]:
    """Pooled validation metrics. ``val_iou`` (all target cells, @0.5) is the previous
    selection metric; ``val_new_iou`` / ``val_new_ap`` are on the evaluator's new-burn domain
    (target-valid, current-fire valid, not burning)."""
    tp = fp = fn = 0
    ntp = nfp = nfn = 0
    scores: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    for s in samples:
        prob = predict_full(net, np.array(s.x), multiple, device)
        p = prob >= 0.5
        y = s.y.astype(bool)
        tp += int((p & y & s.m).sum())
        fp += int((p & ~y & s.m).sum())
        fn += int((~p & y & s.m).sum())
        if s.cur is not None and s.cur_valid is not None:
            nd = s.m & s.cur_valid & ~s.cur
            ntp += int((p & y & nd).sum())
            nfp += int((p & ~y & nd).sum())
            nfn += int((~p & y & nd).sum())
            scores.append(prob[nd])
            labels.append(y[nd])
    union, nunion = tp + fp + fn, ntp + nfp + nfn
    ap = average_precision(np.concatenate(scores), np.concatenate(labels)) if scores else None
    return {
        "val_iou": tp / union if union else None,
        "val_tp": tp,
        "val_fp": fp,
        "val_fn": fn,
        "val_new_iou": ntp / nunion if nunion else None,
        "val_new_ap": ap,
    }


def train(
    index_path: Path,
    data_root: Path,
    split_path: Path,
    spec: TensorSpec,
    cfg: TrainConfig,
    out_dir: Path,
) -> Path:
    """Train one model into ``out_dir``. Scene stacks are kept out of core in
    ``out_dir/.cache`` or under ``$WILDFIRE_CACHE_DIR`` (memmaps, deleted afterwards), so
    memory does not grow with the number of training scenes; results are identical to holding
    them in RAM."""
    cache = TensorCache(cache_root(Path(out_dir)))
    try:
        return _train(index_path, data_root, split_path, spec, cfg, Path(out_dir), cache)
    finally:
        cache.close()


def _train(
    index_path: Path,
    data_root: Path,
    split_path: Path,
    spec: TensorSpec,
    cfg: TrainConfig,
    out_dir: Path,
    cache: TensorCache | None,
) -> Path:
    set_global_seed(cfg.seed)
    torch.manual_seed(cfg.seed)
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
    fit_entries, val_entries = split_train_val(train_entries, cfg.val_fire_fraction, cfg.seed)
    if not fit_entries:
        raise ValueError("no training scenes left after carving validation fires")
    log.info(
        "train: %d fit scene(s) / %d fire(s); val: %d scene(s) / %d fire(s)",
        len(fit_entries),
        len({e.fire_id for e in fit_entries}),
        len(val_entries),
        len({e.fire_id for e in val_entries}),
    )

    # One scene per worker at a time; same sums in the same order as a serial list.
    norm = fit_norm_parallel(data_root, spec, fit_entries)
    norm.assert_not_fitted_on([e.scene_id for e in val_entries] + sorted(test_ids))
    pca: PrithviPCA | None = None
    pca_specs = [f for f in cfg.extra_features if f.kind in ("prithvi_pca", "jepa_pca")]
    if len(pca_specs) > 1:
        raise ValueError("at most one PCA feature (prithvi_pca or jepa_pca) per run")
    pca_spec = pca_specs[0] if pca_specs else None
    if pca_spec is not None and pca_spec.kind == "jepa_pca":
        # The JEPA encoder must not have been pretrained on any scene we validate or test on.
        assert pca_spec.jepa_features is not None
        src = json.loads((jepa_dir(data_root, pca_spec.jepa_features) / "source.json").read_text())
        seen = set(src["pretrain_scenes"]) & ({e.scene_id for e in val_entries} | test_ids)
        if seen:
            raise LeakageError(
                f"JEPA encoder was pretrained on val/test scenes: {sorted(seen)[:5]}"
            )
    if pca_spec is not None:
        # PCA basis from FIT scenes only (never validation or test).
        pca = PrithviPCA.fit(
            {e.scene_id: feature_tokens_path(data_root, pca_spec, e.scene_id) for e in fit_entries},
            pca_spec.n_components,
            seed=cfg.seed,
        )
    extras = cfg.extra_features
    front_r = cfg.front_radius_m if cfg.sampling == "front" else None
    fit = _load(
        fit_entries,
        data_root,
        spec,
        norm,
        cfg.horizon_h,
        cfg.target_layer,
        extras,
        pca,
        cache,
        front_radius_m=front_r,
    )
    val = _load(
        val_entries, data_root, spec, norm, cfg.horizon_h, cfg.target_layer, extras, pca, cache
    )
    if cache is not None:
        log.info("tensor cache: %.1f GB in %s", cache.nbytes() / 1e9, cache.root)
    extra_names = (
        extra_channels(list(extras), fit_entries[0].scene_id, data_root, cfg.horizon_h, pca)[1]
        if extras
        else []
    )
    augment = (
        D4Augment([*norm.names, *extra_names], norm, spec.fill_value)
        if cfg.augment == "d4"
        else None
    )
    if augment is not None:
        log.info(
            "d4 augmentation; vector channel pairs: %s",
            [(augment.names[p.east], augment.names[p.north]) for p in augment.pairs],
        )

    def _domain(s: _Sample) -> np.ndarray:
        if cfg.current_fire_weight == 0.0 and s.cur is not None and s.cur_valid is not None:
            return s.m & s.cur_valid & ~s.cur  # the class balance of what the loss sees
        return s.m

    pos = sum(float(s.y[_domain(s)].sum()) for s in fit)
    neg = sum(float((~s.y.astype(bool) & _domain(s)).sum()) for s in fit)
    pos_weight = float(np.clip(neg / pos, 1.0, cfg.max_pos_weight)) if pos > 0 else 1.0
    device = _device(cfg.device)
    in_ch = fit[0].x.shape[0]
    layout: ModalityLayout | None = None
    if cfg.architecture == "fusion":
        if not spec.modalities:
            raise ValueError("architecture 'fusion' needs a tensor spec with 'modalities'")
        layout = ModalityLayout.from_spec(spec, norm.names, extra_names)
        log.info("fusion modalities: %s (weather FiLM: %s)", layout.names, bool(layout.weather))
    net = build_network(
        cfg.architecture,
        in_ch,
        cfg.unet_base,
        cfg.unet_depth,
        layout,
        cfg.modality_dropout,
        cfg.fusion_op,
    ).to(device)
    multiple = required_multiple(cfg.architecture, cfg.unet_depth)
    size = cfg.patch_size + (-cfg.patch_size) % multiple
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    rng = np.random.default_rng(cfg.seed)

    out_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, float | int | None]] = []
    best: float | None = None
    elapsed = 0.0
    cfg_fp = cfg.model_dump(mode="json")
    if cfg.augment == "none":  # field added later: keep earlier runs' fingerprints (resume)
        del cfg_fp["augment"]
    for key, default in SPREAD_DEFAULTS.items():  # added 2026-11-19: same rule
        if cfg_fp.get(key) == default:
            del cfg_fp[key]
    fp = fingerprint(
        cfg_fp,
        spec.model_dump(mode="json"),
        sorted(train_ids),
        sorted(test_ids),
        [e.scene_id for e in fit_entries],
    )
    modules: dict[str, nn.Module] = {"net": net}
    start = 1
    resumed = load_checkpoint(out_dir, fp, modules, opt, rng)
    if resumed is not None:
        done, st = resumed
        start, history, best, elapsed = done + 1, st["history"], st["best"], st["elapsed"]
    t0 = time.monotonic() - elapsed
    for epoch in range(start, cfg.epochs + 1):
        net.train()
        x, y, m = _patches(
            fit,
            cfg.patches_per_epoch,
            size,
            rng,
            augment,
            current_fire_weight=cfg.current_fire_weight,
            front_fraction=cfg.front_fraction if cfg.sampling == "front" else 0.0,
        )
        losses = []
        for i in range(0, len(x), cfg.batch_size):
            xb = torch.from_numpy(x[i : i + cfg.batch_size]).to(device)
            yb = torch.from_numpy(y[i : i + cfg.batch_size])[:, None].to(device)
            mb = torch.from_numpy(m[i : i + cfg.batch_size])[:, None].float().to(device)
            loss = _masked_bce(
                net(xb), yb, mb, pos_weight, cfg.focal_gamma if cfg.loss == "focal" else None
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu()))
        rec: dict[str, float | int | None] = {"epoch": epoch, "train_loss": float(np.mean(losses))}
        if val:
            rec.update(_evaluate(net, val, multiple, device))
        history.append(rec)
        score = (
            rec.get(f"val_{cfg.select_metric}") if val else -rec["train_loss"]  # type: ignore[operator]
        )
        if score is not None and (best is None or score > best):
            best = float(score)
            torch.save(net.state_dict(), out_dir / "model.pt")
        log.info("epoch %d: %s", epoch, {k: v for k, v in rec.items() if k != "epoch"})
        save_checkpoint(
            out_dir,
            fp,
            epoch,
            modules,
            opt,
            rng,
            {"history": history, "best": best, "elapsed": time.monotonic() - t0},
        )
    if not (out_dir / "model.pt").exists():  # validation never defined: keep last weights
        torch.save(net.state_dict(), out_dir / "model.pt")

    norm.save(out_dir / "norm.json")
    if pca is not None:
        pca.save(out_dir / "pca.npz")
    run = {
        "wildfire_cv_version": __version__,
        "torch_version": torch.__version__,
        "config": cfg.model_dump(mode="json"),
        "tensor_spec": spec.model_dump(mode="json"),
        "channels": list(norm.names),
        "extra_channels": extra_names,
        "feature_root": str(data_root),
        "in_channels": in_ch,
        "modality_layout": layout.to_dict() if layout is not None else None,
        "pos_weight": pos_weight,
        "fit_scenes": [e.scene_id for e in fit_entries],
        "val_scenes": [e.scene_id for e in val_entries],
        "val_fires": sorted({e.fire_id for e in val_entries}),
        "test_scenes_excluded": sorted(test_ids),
        "split_file": str(split_path),
        "index_file": str(index_path),
        "selection": f"best val_{cfg.select_metric}"
        if val
        else "best train loss (no validation fires)",
        "history": history,
        "train_seconds": round(time.monotonic() - t0, 2),
    }
    (out_dir / "run.json").write_text(json.dumps(run, indent=2))
    clear_checkpoint(out_dir)
    if val_entries:
        # Validation-tuned decision threshold (opt-in at inference: calibrated=True). A
        # failure here must not lose a finished run: log it; `calibrate` can be rerun.
        from wildfire.modeling.learned.calibrate import calibrate_run

        try:
            calibrate_run(out_dir, data_root, Path(index_path))
        except Exception:
            log.exception("threshold calibration of %s failed (run is kept)", out_dir)
    log.info("run written to %s", out_dir)
    return out_dir
