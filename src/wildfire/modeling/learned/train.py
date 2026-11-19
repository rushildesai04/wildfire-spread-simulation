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
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field
from torch import nn

from wildfire import __version__
from wildfire.core.dataset import DatasetEntry, read_index
from wildfire.core.io import load_scene
from wildfire.core.reproducibility import set_global_seed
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
from wildfire.modeling.learned.tensor_cache import TensorCache
from wildfire.modeling.tensors import (
    NormalizationStats,
    TensorSpec,
    fit_normalization,
    stack_inputs,
)

log = logging.getLogger(__name__)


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
    m: np.ndarray  # (H, W) bool, target valid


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
) -> list[_Sample]:
    """Normalised input stacks and targets; with ``cache`` the stacks live on disk (memmap)."""
    out = []
    for e in entries:
        scene = load_scene(root / e.scene_dir)
        t = scene.target_for_horizon(horizon_h, target_layer)
        x = stack_inputs(scene.inputs(), spec, norm).x
        if extras:
            ex, _ = extra_channels(list(extras), e.scene_id, root, horizon_h, pca)
            x = np.concatenate([x, ex])
        if cache is not None:
            x = cache.put(e.scene_id, x)
        out.append(
            _Sample(e.scene_id, e.fire_id, x, t.data[0].astype(np.float32), t.valid[0].copy())
        )
    return out


def _patches(
    samples: list[_Sample],
    n: int,
    size: int,
    rng: np.random.Generator,
    augment: D4Augment | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    ms: list[np.ndarray] = []
    while len(xs) < n:
        s = samples[int(rng.integers(len(samples)))]
        h, w = s.y.shape
        ph, pw = min(size, h), min(size, w)
        r, c = int(rng.integers(h - ph + 1)), int(rng.integers(w - pw + 1))
        m = s.m[r : r + ph, c : c + pw]
        if not m.any():
            continue
        x = np.zeros((s.x.shape[0], size, size), np.float32)
        y = np.zeros((size, size), np.float32)
        mm = np.zeros((size, size), bool)
        x[:, :ph, :pw] = s.x[:, r : r + ph, c : c + pw]
        y[:ph, :pw] = s.y[r : r + ph, c : c + pw]
        mm[:ph, :pw] = m
        if augment is not None:
            x, y, mm = augment.random(x, y, mm, rng)
        xs.append(x)
        ys.append(y)
        ms.append(mm)
    return np.stack(xs), np.stack(ys), np.stack(ms)


def _masked_bce(
    logits: torch.Tensor, y: torch.Tensor, m: torch.Tensor, pos_weight: float
) -> torch.Tensor:
    loss = nn.functional.binary_cross_entropy_with_logits(
        logits, y, reduction="none", pos_weight=torch.tensor(pos_weight, device=logits.device)
    )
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
    tp = fp = fn = 0
    for s in samples:
        p = predict_full(net, np.array(s.x), multiple, device) >= 0.5
        y = s.y.astype(bool)
        tp += int((p & y & s.m).sum())
        fp += int((p & ~y & s.m).sum())
        fn += int((~p & y & s.m).sum())
    union = tp + fp + fn
    return {"val_iou": tp / union if union else None, "val_tp": tp, "val_fp": fp, "val_fn": fn}


def train(
    index_path: Path,
    data_root: Path,
    split_path: Path,
    spec: TensorSpec,
    cfg: TrainConfig,
    out_dir: Path,
) -> Path:
    """Train one model into ``out_dir``. Scene stacks are kept out of core in
    ``out_dir/.cache`` (memmaps, deleted afterwards), so memory does not grow with the number
    of training scenes; results are identical to holding them in RAM."""
    cache = TensorCache(Path(out_dir) / ".cache")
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

    # Streamed (one scene in memory at a time); same sums in the same order as a list.
    norm = fit_normalization(
        stack_inputs(load_scene(data_root / e.scene_dir).inputs(), spec) for e in fit_entries
    )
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
    fit = _load(
        fit_entries, data_root, spec, norm, cfg.horizon_h, cfg.target_layer, extras, pca, cache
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

    pos = sum(float(s.y[s.m].sum()) for s in fit)
    neg = sum(float((~s.y.astype(bool) & s.m).sum()) for s in fit)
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
        cfg.architecture, in_ch, cfg.unet_base, cfg.unet_depth, layout, cfg.modality_dropout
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
        x, y, m = _patches(fit, cfg.patches_per_epoch, size, rng, augment)
        losses = []
        for i in range(0, len(x), cfg.batch_size):
            xb = torch.from_numpy(x[i : i + cfg.batch_size]).to(device)
            yb = torch.from_numpy(y[i : i + cfg.batch_size])[:, None].to(device)
            mb = torch.from_numpy(m[i : i + cfg.batch_size])[:, None].float().to(device)
            loss = _masked_bce(net(xb), yb, mb, pos_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu()))
        rec: dict[str, float | int | None] = {"epoch": epoch, "train_loss": float(np.mean(losses))}
        if val:
            rec.update(_evaluate(net, val, multiple, device))
        history.append(rec)
        score = rec.get("val_iou") if val else -rec["train_loss"]  # type: ignore[operator]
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
        "selection": "best val_iou" if val else "best train loss (no validation fires)",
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
