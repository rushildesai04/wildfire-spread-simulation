"""Scoring domains shared by the evaluator and by model calibration.

``evaluation/evaluator.py`` scores a prediction on cells where the target is valid and the
prediction is finite; the new-burn metrics further restrict to cells whose current-fire input
is valid and not burning. Threshold calibration of learned models (``modeling/learned``) must
use exactly the same cells, and modeling may not import evaluation (package boundaries), so
the definition lives here in core and both sides call it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from wildfire.core.scene import WildfireScene

FAR_FROM_FIRE_M = 500.0
"""Cells beyond this distance from the current fire form the far_* (spread-only) domain."""


@dataclass(frozen=True)
class ScoringDomains:
    truth: np.ndarray
    """(H, W) bool target mask."""
    domain: np.ndarray
    """(H, W) bool: target valid and every prediction finite."""
    current: np.ndarray | None
    """(H, W) bool burning cells at as_of; None when new-burn scoring is disabled."""
    new: np.ndarray | None
    """``domain`` & current-fire valid & not burning (new-burn metrics)."""
    far: np.ndarray | None
    """``new`` & farther than FAR_FROM_FIRE_M from the current fire."""
    target_name: str


def scoring_domains(
    scene: WildfireScene,
    horizon_h: float,
    prediction_values: Sequence[np.ndarray],
    target_layer: str | None = None,
    current_fire_layer: str | None = "active_fire",
) -> ScoringDomains:
    """Domains on which ``prediction_values`` (all on the scene grid) are scored together."""
    target = scene.target_for_horizon(horizon_h, target_layer)
    truth = target.data[0].astype(bool)
    domain = target.valid[0].copy()
    for v in prediction_values:
        domain &= np.isfinite(v)
    if current_fire_layer is None:
        return ScoringDomains(truth, domain, None, None, None, target.meta.name)
    layer = scene.inputs().get(current_fire_layer)
    if layer is None:
        raise KeyError(f"current fire layer '{current_fire_layer}' not in scene inputs")
    current = layer.data[0].astype(bool)
    new = domain & layer.valid[0] & ~current
    # Spread-isolating domain (2026-11-09, review F-5): VIIRS footprints are boxes of
    # ~190-400 m half-width, so cells within a footprint of the current fire are "new"
    # mostly through detection geometry. Cells farther than FAR_FROM_FIRE_M need real
    # spread to burn; a fixed buffer of footprint size scores ~0 there.
    dist_m = (
        ndimage.distance_transform_edt(~current) * scene.spec.grid.resolution_m
        if current.any()
        else np.full(current.shape, np.inf)
    )
    far = new & (dist_m > FAR_FROM_FIRE_M)
    return ScoringDomains(truth, domain, current, new, far, target.meta.name)


def has_current_fire(scene: WildfireScene, current_fire_layer: str = "active_fire") -> bool:
    """True if the scene burns at as_of (``--require-current-fire``: the spread task)."""
    cur = scene.inputs().get(current_fire_layer)
    return cur is not None and bool(cur.data[0][cur.valid[0]].any())


def average_precision(scores: np.ndarray, labels: np.ndarray) -> float | None:
    """Average precision (area under the step precision-recall curve, sklearn's definition)
    of ``scores`` for boolean ``labels``; None without positives."""
    labels = labels.astype(bool)
    n_pos = int(labels.sum())
    if n_pos == 0:
        return None
    order = np.argsort(-scores, kind="mergesort")
    s, lab = scores[order], labels[order]
    tp = np.cumsum(lab)
    # one PR point per distinct score (ties form a single step)
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tp, k = tp[last], last + 1
    precision, recall = tp / k, tp / n_pos
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))
