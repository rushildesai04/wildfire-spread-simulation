"""Pixel-level spatial metrics for binary/probabilistic fire forecasts.

All functions take boolean ``truth``/``pred`` arrays already restricted to the evaluation
domain (see evaluator.py). Undefined values are returned as ``None`` rather than a
convenient number: e.g. IoU when both prediction and truth are empty is undefined (the
"correctly predicted nothing" case is reported via the counts, not hidden as 1.0 or 0.0).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import ndimage


@dataclass(frozen=True)
class Confusion:
    tp: int
    fp: int
    fn: int
    tn: int

    @classmethod
    def of(cls, truth: np.ndarray, pred: np.ndarray) -> Confusion:
        if truth.shape != pred.shape:
            raise ValueError(f"shape mismatch {truth.shape} vs {pred.shape}")
        if truth.dtype != np.bool_ or pred.dtype != np.bool_:
            raise TypeError("truth and pred must be boolean arrays")
        tp = int(np.count_nonzero(truth & pred))
        fp = int(np.count_nonzero(~truth & pred))
        fn = int(np.count_nonzero(truth & ~pred))
        tn = int(truth.size - tp - fp - fn)
        return cls(tp, fp, fn, tn)

    def as_dict(self) -> dict[str, int]:
        return asdict(self)


def _ratio(num: int, den: int) -> float | None:
    return None if den == 0 else num / den


def iou(c: Confusion) -> float | None:
    """|P and T| / |P or T|; None when both are empty."""
    return _ratio(c.tp, c.tp + c.fp + c.fn)


def dice(c: Confusion) -> float | None:
    """2|P and T| / (|P| + |T|), identical to F1; None when both are empty."""
    return _ratio(2 * c.tp, 2 * c.tp + c.fp + c.fn)


def precision(c: Confusion) -> float | None:
    return _ratio(c.tp, c.tp + c.fp)


def recall(c: Confusion) -> float | None:
    return _ratio(c.tp, c.tp + c.fn)


def brier(prob: np.ndarray, truth: np.ndarray) -> float | None:
    """Mean squared error between probabilities in [0, 1] and binary outcomes."""
    if prob.shape != truth.shape:
        raise ValueError("shape mismatch")
    if prob.size == 0:
        return None
    if np.any((prob < 0) | (prob > 1)) or not np.all(np.isfinite(prob)):
        raise ValueError("probabilities must be finite and in [0, 1]")
    return float(np.mean((prob.astype(np.float64) - truth.astype(np.float64)) ** 2))


def binary_metrics(
    truth: np.ndarray, pred: np.ndarray, prefix: str = ""
) -> dict[str, float | int | None]:
    c = Confusion.of(truth, pred)
    out: dict[str, float | int | None] = {
        "iou": iou(c),
        "dice": dice(c),
        "precision": precision(c),
        "recall": recall(c),
        **c.as_dict(),
    }
    return {f"{prefix}{k}": v for k, v in out.items()}


# ------------------------------------------------------------------ boundary distance
def _boundary(mask: np.ndarray) -> np.ndarray:
    """Pixels of ``mask`` with a 4-neighbour outside it (the image edge counts as outside)."""
    eroded = ndimage.binary_erosion(
        mask, structure=ndimage.generate_binary_structure(2, 1), border_value=0
    )
    return np.asarray(mask & ~eroded)


def boundary_distances(
    truth: np.ndarray, pred: np.ndarray, pixel_size_m: float
) -> dict[str, float | None]:
    """Perimeter agreement in metres between two 2-D boolean masks.

    * ``assd_m``: average symmetric surface (boundary) distance.
    * ``hd95_m``: 95th percentile of the symmetric boundary distances (robust Hausdorff).
    Both are None when either mask is empty (distance to nothing is undefined).
    Distances are Euclidean between pixel centres on the scene grid.
    """
    if truth.shape != pred.shape or truth.ndim != 2:
        raise ValueError("boundary metrics need equal-shape 2-D masks")
    if not truth.any() or not pred.any():
        return {"assd_m": None, "hd95_m": None}
    bt, bp = _boundary(truth), _boundary(pred)
    dist_to_t = ndimage.distance_transform_edt(~bt) * pixel_size_m
    dist_to_p = ndimage.distance_transform_edt(~bp) * pixel_size_m
    d = np.concatenate([dist_to_t[bp], dist_to_p[bt]])
    return {"assd_m": float(d.mean()), "hd95_m": float(np.percentile(d, 95))}


# ---------------------------------------------------------------------- calibration
def reliability_bins(
    prob: np.ndarray, truth: np.ndarray, n_bins: int = 10
) -> list[tuple[int, float, float]]:
    """Per equal-width bin over [0, 1]: (count, sum of predicted p, sum of outcomes).

    Sums (not means) so bins from many scenes can be pooled exactly before computing ECE.
    The last bin is closed on the right so p == 1.0 is counted.
    """
    if prob.shape != truth.shape:
        raise ValueError("shape mismatch")
    idx = np.clip((prob * n_bins).astype(np.int64), 0, n_bins - 1)
    out = []
    for b in range(n_bins):
        sel = idx == b
        out.append((int(sel.sum()), float(prob[sel].sum()), float(truth[sel].sum())))
    return out


def expected_calibration_error(bins: list[tuple[int, float, float]]) -> float | None:
    """ECE = sum_b (n_b / N) * |mean_p_b - freq_b|; None if there are no samples."""
    n = sum(c for c, _, _ in bins)
    if n == 0:
        return None
    return float(sum(abs(sp - sy) for c, sp, sy in bins if c) / n)
