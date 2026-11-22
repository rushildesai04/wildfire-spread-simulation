"""Validation-tuned decision thresholds for trained learned models (opt-in).

Learned models are thresholded at 0.5 by the evaluator unless a prediction carries
``params["decision_threshold"]``; the train-fitted spread baselines carry one chosen on their
training fires. ``calibrate_run`` gives a learned run the same treatment, using only its
VALIDATION fires (carved from the training fires in ``train.py``; never fitted on, never test):

* predict every ``val_scenes`` scene of ``run.json`` exactly as ``LearnedSceneModel`` does;
* score on the evaluator's new-burn domain (``core/scoring.py``: target valid, prediction
  finite, current fire valid and not burning), only on scenes burning at as_of (the
  evaluator's ``--require-current-fire``);
* pool tp/fp/fn over scenes for every threshold of a grid and keep the one with the highest
  pooled new-burn IoU (ties: closest to 0.5). The per-fire mean curve is recorded too.

The result goes to ``<run>/threshold.json`` with the weights hash it belongs to.
``LearnedSceneModel(calibrated=True)`` reads it; without that flag nothing changes.

Added 2026-11-18 (feature/explore-trajectory-calibration).
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from wildfire import __version__
from wildfire.core.dataset import read_index
from wildfire.core.io import load_scene
from wildfire.core.scoring import has_current_fire, scoring_domains

log = logging.getLogger(__name__)

THRESHOLD_FILE = "threshold.json"
THRESHOLD_GRID: tuple[float, ...] = tuple(
    float(t) for t in np.round(np.arange(0.05, 0.951, 0.025), 3)
)
DEFAULT_THRESHOLD = 0.5


class CalibrationLeakageError(RuntimeError):
    pass


def check_validation_scenes(run: dict[str, Any]) -> list[str]:
    """The run's validation scenes, after asserting none is a test or fit scene."""
    val = list(run.get("val_scenes", []))
    test = set(run.get("test_scenes_excluded", []))
    fit = set(run.get("fit_scenes", []))
    if set(val) & test:
        raise CalibrationLeakageError(
            f"validation scenes include TEST scenes: {sorted(set(val) & test)[:5]}"
        )
    if set(val) & fit:
        raise CalibrationLeakageError(
            f"validation scenes include FIT scenes: {sorted(set(val) & fit)[:5]}"
        )
    return val


def _best(curve: dict[float, float | None]) -> float | None:
    ok = {t: v for t, v in curve.items() if v is not None}
    if not ok:
        return None
    return max(ok, key=lambda t: (ok[t], -abs(t - DEFAULT_THRESHOLD), -t))


def calibrate_run(
    run_dir: Path,
    data_root: Path,
    index_path: Path | None = None,
    grid: tuple[float, ...] = THRESHOLD_GRID,
    current_fire_layer: str = "active_fire",
    write: bool = True,
) -> dict[str, Any]:
    """Choose the run's decision threshold on its validation fires; see the module doc.

    ``index_path`` defaults to the index the run was trained on (``run.json``); scene
    directories and extra features (Prithvi/JEPA) are resolved against ``data_root``.
    """
    from wildfire.modeling.learned.model import LearnedSceneModel

    run_dir = Path(run_dir)
    model = LearnedSceneModel(run_dir=run_dir, feature_root=data_root)
    run = model.run
    val = check_validation_scenes(run)
    index = Path(index_path or run["index_file"])
    entries = {e.scene_id: e for e in read_index(index)}
    missing = [s for s in val if s not in entries]
    if missing:
        raise ValueError(f"validation scenes absent from {index}: {missing[:5]}")
    thr = np.asarray(grid, dtype=np.float64)
    tp = np.zeros(len(thr), np.int64)
    fp = np.zeros(len(thr), np.int64)
    fn = np.zeros(len(thr), np.int64)
    per_fire: dict[float, dict[str, list[float]]] = {float(t): defaultdict(list) for t in thr}
    scored: list[str] = []
    skipped: list[str] = []
    for sid in val:
        e = entries[sid]
        scene = load_scene(data_root / e.scene_dir)
        if not has_current_fire(scene, current_fire_layer):
            skipped.append(sid)
            continue
        pred = model.predict(scene.inputs(), model.horizon_h)
        d = scoring_domains(
            scene, model.horizon_h, [pred.values], current_fire_layer=current_fire_layer
        )
        assert d.new is not None
        p = pred.values[d.new].astype(np.float64)
        y = d.truth[d.new]
        hard = p[None, :] >= thr[:, None]  # (T, N)
        s_tp = (hard & y).sum(axis=1)
        s_fp = (hard & ~y).sum(axis=1)
        s_fn = (~hard & y).sum(axis=1)
        tp += s_tp
        fp += s_fp
        fn += s_fn
        for i, t in enumerate(thr):
            den = int(s_tp[i] + s_fp[i] + s_fn[i])
            if den:
                per_fire[float(t)][e.fire_id].append(float(s_tp[i]) / den)
        scored.append(sid)

    def pooled(i: int) -> float | None:
        den = int(tp[i] + fp[i] + fn[i])
        return None if den == 0 else float(tp[i]) / den

    curve = {float(t): pooled(i) for i, t in enumerate(thr)}
    fire_curve = {
        t: (float(np.mean([np.mean(v) for v in f.values()])) if f else None)
        for t, f in per_fire.items()
    }
    best = _best(curve)
    out: dict[str, Any] = {
        "threshold": best if best is not None else DEFAULT_THRESHOLD,
        "selection": (
            "max pooled new-burn IoU on validation fires"
            if best is not None
            else "default 0.5 (no scored validation scene)"
        ),
        "metric": "new_iou_pooled",
        "metric_value": curve[best] if best is not None else None,
        "metric_at_0.5": curve.get(DEFAULT_THRESHOLD),
        "curve": {f"{t:.3f}": v for t, v in curve.items()},
        "fire_mean_curve": {f"{t:.3f}": v for t, v in fire_curve.items()},
        "val_scenes_scored": scored,
        "val_scenes_skipped_no_fire": skipped,
        "val_fires": run.get("val_fires", []),
        "current_fire_layer": current_fire_layer,
        "model_version": model.version,
        "wildfire_cv_version": __version__,
        "index_file": str(index),
        "created_at": datetime.now(UTC).isoformat(),
    }
    if write:
        (run_dir / THRESHOLD_FILE).write_text(json.dumps(out, indent=1))
    log.info(
        "calibrated %s: threshold %.3f (val new-IoU %s vs %s at 0.5; %d scene(s))",
        run_dir.name,
        out["threshold"],
        out["metric_value"],
        out["metric_at_0.5"],
        len(scored),
    )
    return out


def load_threshold(run_dir: Path, model_version: str) -> float:
    """Calibrated threshold of a run; the file must belong to these exact weights."""
    path = Path(run_dir) / THRESHOLD_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run `calibrate` first")
    d = json.loads(path.read_text())
    if d.get("model_version") != model_version:
        raise ValueError(
            f"{path} was calibrated for weights {d.get('model_version')}, not {model_version}"
        )
    t = float(d["threshold"])
    if not 0.0 < t < 1.0:
        raise ValueError(f"{path}: threshold {t} outside (0, 1)")
    return t
