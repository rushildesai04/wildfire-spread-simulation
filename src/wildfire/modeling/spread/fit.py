"""Fit the spread baselines on the TRAIN scenes of a split; write ``<out>/run.json``.

Leakage rules (hard errors): no fit scene may be a test scene, and no fit fire may be a test
fire. Only train scenes with a current fire are used (the evaluation's spread task scores
only those). Model selection (logistic decision threshold, buffer radius / wind reach) uses
mean-over-fires new-burn IoU on the training fires, the same aggregation as the report.

Added 2026-11-09 (feature/demo-benchmarks).
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from wildfire.core.dataset import DatasetEntry, read_index
from wildfire.core.io import load_scene
from wildfire.core.scene import WildfireScene
from wildfire.modeling.spread.features import (
    current_fire,
    fire_geometry,
    scene_wind,
    spread_features,
)
from wildfire.modeling.spread.models import capsule_dilate, physics_map, sigmoid

log = logging.getLogger(__name__)

NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,63}$")
SAMPLE_RADIUS_KM = 8.0
MAX_NEG_PER_SCENE = 40_000
THRESHOLDS = np.round(np.arange(0.02, 0.91, 0.02), 2)
R0_GRID_M = tuple(float(r) for r in range(0, 1261, 60))
K_GRID = (0.0, 25.0, 50.0, 75.0, 100.0, 150.0, 200.0, 300.0, 400.0)


class SpreadLeakageError(ValueError):
    pass


@dataclass(frozen=True)
class FitData:
    root: Path
    entries: list[DatasetEntry]
    test_ids: frozenset[str]
    split_sha256: str
    horizon_h: float


def load_fit_data(root: Path, index: Path, split_path: Path, horizon_h: float) -> FitData:
    raw = split_path.read_bytes()
    split = json.loads(raw)
    train, test = set(split["train"]), set(split["test"])
    if train & test:
        raise SpreadLeakageError(f"scenes in both train and test: {sorted(train & test)[:5]}")
    by_id = {e.scene_id: e for e in read_index(index)}
    unknown = train - set(by_id)
    if unknown:
        raise SystemExit(f"split references scenes not in index: {sorted(unknown)[:5]}")
    test_fires = {by_id[s].fire_id for s in test if s in by_id}
    entries = sorted((by_id[s] for s in train), key=lambda e: (e.fire_id, e.as_of))
    shared = {e.fire_id for e in entries} & test_fires
    if shared:
        raise SpreadLeakageError(f"fires in both train and test: {sorted(shared)}")
    return FitData(
        root=root,
        entries=entries,
        test_ids=frozenset(test),
        split_sha256=hashlib.sha256(raw).hexdigest(),
        horizon_h=horizon_h,
    )


def _scenes(fd: FitData) -> Iterator[tuple[DatasetEntry, WildfireScene]]:
    for e in fd.entries:
        scene = load_scene(fd.root / e.scene_dir)
        burning, _ = current_fire(scene.inputs())
        if not burning.any():
            continue
        yield e, scene


def _target(scene: WildfireScene, horizon_h: float) -> tuple[np.ndarray, np.ndarray]:
    t = scene.target_for_horizon(horizon_h)
    return t.data[0].astype(bool), t.valid[0].copy()


def _new_iou(truth: np.ndarray, hard: np.ndarray) -> float | None:
    tp = np.count_nonzero(truth & hard)
    den = tp + np.count_nonzero(~truth & hard) + np.count_nonzero(truth & ~hard)
    return None if den == 0 else float(tp) / float(den)


def fire_mean(scores: dict[str, list[float]]) -> float:
    """Mean over fires of each fire's mean scene score (the report's aggregation)."""
    per_fire = [float(np.mean(v)) for v in scores.values() if v]
    return float(np.mean(per_fire)) if per_fire else float("nan")


# ------------------------------------------------------------------------ logistic
class FitNotConverged(RuntimeError):
    pass


def _objective(
    xa: np.ndarray, y: np.ndarray, w: np.ndarray, pen: np.ndarray, b: np.ndarray
) -> float:
    z = xa @ b
    return float(np.sum(w * (np.logaddexp(0.0, z) - y * z)) + 0.5 * np.sum(pen * b * b))


def _irls(
    x: np.ndarray, y: np.ndarray, w: np.ndarray, l2: float, max_iter: int = 100
) -> tuple[np.ndarray, float]:
    """Weighted L2-penalised logistic regression; intercept unpenalised.

    Damped Newton with backtracking on the penalised negative log-likelihood (2026-11-09:
    undamped Newton diverged on the held-out-fire split). Not converging is an error, never
    a silently written model.
    """
    n, f = x.shape
    xa = np.hstack([x, np.ones((n, 1))])
    beta = np.zeros(f + 1)
    base = np.clip(np.average(y, weights=w), 1e-6, 1 - 1e-6)
    beta[-1] = np.log(base / (1 - base))
    pen = np.full(f + 1, l2)
    pen[-1] = 0.0
    obj = _objective(xa, y, w, pen, beta)
    for it in range(max_iter):
        p = sigmoid(xa @ beta)
        g = xa.T @ (w * (y - p)) - pen * beta
        h = (xa * (w * p * (1 - p))[:, None]).T @ xa + np.diag(pen) + 1e-9 * np.eye(f + 1)
        step = np.linalg.solve(h, g)
        decrement = float(g @ step)  # Newton decrement^2; >= 0 for a PD Hessian
        if decrement / 2 < 1e-10 * max(1.0, abs(obj)):
            log.info("IRLS converged in %d iterations (objective %.6g)", it, obj)
            return beta[:-1], float(beta[-1])
        t = 1.0
        while True:
            cand = beta + t * step
            new = _objective(xa, y, w, pen, cand)
            if new <= obj - 0.25 * t * decrement or t < 1e-8:
                break
            t *= 0.5
        if t < 1e-8:
            raise FitNotConverged(f"line search failed at iteration {it} (objective {obj:.6g})")
        beta, obj = cand, new
    raise FitNotConverged(f"IRLS did not converge in {max_iter} iterations (objective {obj:.6g})")


def fit_logistic(
    fd: FitData,
    name: str,
    physics_model: str | None = None,
    l2_rel: float = 1e-4,
    seed: int = 0,
    trajectory: bool = False,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    xs, ys, ws = [], [], []
    names: tuple[str, ...] = ()
    used: list[str] = []
    for e, scene in _scenes(fd):
        inp = scene.inputs()
        phys = (
            physics_map(fd.root, e.scene_id, physics_model, fd.horizon_h) if physics_model else None
        )
        x, names = spread_features(inp, phys, trajectory)
        truth, tvalid = _target(scene, fd.horizon_h)
        burning, fvalid = current_fire(inp)
        dist_km, _, _ = fire_geometry(burning, inp.spec.grid.resolution_m)
        dom = tvalid & fvalid & (dist_km <= SAMPLE_RADIUS_KM)
        pos = dom & truth
        neg = np.flatnonzero((dom & ~truth).ravel())
        q = min(1.0, MAX_NEG_PER_SCENE / max(len(neg), 1))
        keep_neg = neg[rng.random(len(neg)) < q] if q < 1.0 else neg
        idx = np.concatenate([np.flatnonzero(pos.ravel()), keep_neg])
        flat = x.reshape(x.shape[0], -1)
        xs.append(flat[:, idx].T.astype(np.float64))
        ys.append(truth.ravel()[idx].astype(np.float64))
        ws.append(np.concatenate([np.ones(int(pos.sum())), np.full(len(keep_neg), 1.0 / q)]))
        used.append(e.scene_id)
    if not used:
        raise SystemExit("no training scene has a current fire; nothing to fit")
    x, y, w = np.vstack(xs), np.concatenate(ys), np.concatenate(ws)
    mean = np.average(x, axis=0, weights=w)
    std = np.sqrt(np.average((x - mean) ** 2, axis=0, weights=w))
    std[std < 1e-8] = 1.0
    coef, intercept = _irls((x - mean) / std, y, w, l2=l2_rel * float(w.sum()))
    log.info("logistic fitted on %d samples from %d scenes", len(y), len(used))

    params: dict[str, Any] = {
        "feature_names": list(names),
        "mean": mean.tolist(),
        "std": std.tolist(),
        "coef": coef.tolist(),
        "intercept": intercept,
        "physics_model": physics_model,
        "l2_rel": l2_rel,
        **({"trajectory": True} if trajectory else {}),
    }
    # Threshold selection on training fires (second pass: full-scene probabilities).
    per_t: dict[float, dict[str, list[float]]] = {float(t): defaultdict(list) for t in THRESHOLDS}
    for e, scene in _scenes(fd):
        inp = scene.inputs()
        phys = (
            physics_map(fd.root, e.scene_id, physics_model, fd.horizon_h) if physics_model else None
        )
        x, _ = spread_features(inp, phys, trajectory)
        z = np.tensordot(coef / std, x.astype(np.float64), axes=1)
        prob = sigmoid(z + intercept - float(np.dot(coef, mean / std)))
        truth, tvalid = _target(scene, fd.horizon_h)
        burning, fvalid = current_fire(inp)
        nd = tvalid & fvalid & ~burning
        for t in THRESHOLDS:
            s = _new_iou(truth[nd], prob[nd] >= t)
            if s is not None:
                per_t[float(t)][e.fire_id].append(s)
    curve = {t: fire_mean(v) for t, v in per_t.items()}
    best_t = max(curve, key=lambda t: (curve[t], -abs(t - 0.5)))
    params["decision_threshold"] = best_t
    return _run_record(
        "spread_logistic",
        name,
        fd,
        used,
        params,
        train_new_iou=curve[best_t],
        threshold_curve={f"{t:.2f}": round(v, 5) for t, v in curve.items()},
        standardized_coef=dict(
            sorted(
                zip(names, (round(float(c), 4) for c in coef), strict=True),
                key=lambda kv: -abs(kv[1]),
            )
        ),
    )


# -------------------------------------------------------------------------- buffer
def fit_capsule(fd: FitData, name: str, wind: bool) -> dict[str, Any]:
    cached = []
    for e, scene in _scenes(fd):
        inp = scene.inputs()
        burning, fvalid = current_fire(inp)
        truth, tvalid = _target(scene, fd.horizon_h)
        cached.append(
            (
                e,
                burning,
                tvalid & fvalid & ~burning,
                truth,
                scene_wind(inp),
                inp.spec.grid.resolution_m,
            )
        )
    if not cached:
        raise SystemExit("no training scene has a current fire; nothing to fit")
    grid: dict[str, float] = {}
    for k in K_GRID if wind else (0.0,):
        for r0 in R0_GRID_M:
            scores: dict[str, list[float]] = defaultdict(list)
            for e, burning, nd, truth, wd, res in cached:
                hard = capsule_dilate(burning, r0, k * wd.speed_mean, wd.u, wd.v, res)
                s = _new_iou(truth[nd], hard[nd])
                if s is not None:
                    scores[e.fire_id].append(s)
            grid[f"{r0:g}|{k:g}"] = fire_mean(scores)
    best = max(
        grid, key=lambda key: (grid[key], -float(key.split("|")[1]), -float(key.split("|")[0]))
    )
    r0, k = (float(v) for v in best.split("|"))
    log.info(
        "capsule %s: best r0=%g m, k=%g m per m/s, train new-IoU %.4f", name, r0, k, grid[best]
    )
    return _run_record(
        "capsule_buffer",
        name,
        fd,
        [c[0].scene_id for c in cached],
        {"r0_m": r0, "k_m_per_ms": k},
        train_new_iou=grid[best],
        grid_scores={key: round(v, 5) for key, v in grid.items()},
    )


def _run_record(
    kind: str, name: str, fd: FitData, used: list[str], params: dict[str, Any], **extra: Any
) -> dict[str, Any]:
    if not NAME_RE.match(name):
        raise ValueError(f"invalid model name {name!r}")
    leaked = set(used) & fd.test_ids
    if leaked:
        raise SpreadLeakageError(f"fit used test scenes: {sorted(leaked)[:5]}")
    return {
        "kind": kind,
        "name": name,
        "horizon_h": fd.horizon_h,
        "fit_scenes": sorted(used),
        "fit_fires": sorted({e.fire_id for e in fd.entries if e.scene_id in set(used)}),
        "split_sha256": fd.split_sha256,
        "data_root": str(fd.root),
        "params": params,
        "created_at": datetime.now(UTC).isoformat(),
        **extra,
    }


def write_run(run: dict[str, Any], out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    path = out / "run.json"
    path.write_text(json.dumps(run, indent=1))
    return path
