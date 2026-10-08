"""Metric correctness on hand-computed cases."""

from __future__ import annotations

import numpy as np
import pytest

from wildfire.evaluation.metrics import (
    Confusion,
    binary_metrics,
    boundary_distances,
    brier,
    dice,
    expected_calibration_error,
    iou,
    reliability_bins,
)


def test_iou_hand_computed() -> None:
    truth = np.array([[1, 1, 0, 0], [1, 1, 0, 0]], bool)
    pred = np.array([[0, 1, 1, 0], [0, 1, 1, 0]], bool)
    c = Confusion.of(truth, pred)
    assert (c.tp, c.fp, c.fn, c.tn) == (2, 2, 2, 2)
    assert iou(c) == pytest.approx(2 / 6)
    assert dice(c) == pytest.approx(4 / 8)


def test_perfect_and_disjoint() -> None:
    t = np.array([1, 0, 1, 0], bool)
    assert iou(Confusion.of(t, t)) == 1.0
    assert iou(Confusion.of(t, ~t)) == 0.0


def test_empty_union_is_undefined_not_perfect() -> None:
    z = np.zeros(10, bool)
    m = binary_metrics(z, z)
    assert m["iou"] is None and m["dice"] is None and m["precision"] is None and m["recall"] is None
    assert m["tn"] == 10


def test_dice_equals_f1() -> None:
    rng = np.random.default_rng(1)
    t, p = rng.random(500) > 0.7, rng.random(500) > 0.6
    m = binary_metrics(t, p)
    f1 = 2 * m["precision"] * m["recall"] / (m["precision"] + m["recall"])  # type: ignore[operator]
    assert m["dice"] == pytest.approx(f1)


def test_brier() -> None:
    assert brier(np.array([1.0, 0.0]), np.array([True, False])) == 0.0
    assert brier(np.array([0.5, 0.5]), np.array([True, False])) == pytest.approx(0.25)
    with pytest.raises(ValueError):
        brier(np.array([1.5]), np.array([True]))


def test_type_and_shape_checks() -> None:
    with pytest.raises(TypeError):
        Confusion.of(np.array([1, 0]), np.array([True, False]))
    with pytest.raises(ValueError):
        Confusion.of(np.zeros(2, bool), np.zeros(3, bool))


# --------------------------------------------------------------- boundary / calibration
def test_boundary_distance_of_shifted_square() -> None:
    t = np.zeros((40, 40), bool)
    t[10:20, 10:20] = True
    p = np.roll(t, 3, axis=1)  # shifted 3 px east
    d = boundary_distances(t, p, pixel_size_m=30.0)
    assert d["hd95_m"] == pytest.approx(90.0)
    assert 0 < d["assd_m"] <= 90.0  # type: ignore[operator]
    same = boundary_distances(t, t, 30.0)
    assert same == {"assd_m": 0.0, "hd95_m": 0.0}
    assert boundary_distances(t, np.zeros_like(t), 30.0) == {"assd_m": None, "hd95_m": None}


def test_reliability_and_ece() -> None:
    prob = np.array([0.05, 0.05, 0.95, 0.95, 1.0])
    truth = np.array([False, False, True, True, True])
    bins = reliability_bins(prob, truth, n_bins=10)
    assert bins[0] == (2, pytest.approx(0.1), 0.0)
    assert bins[9][0] == 3  # p == 1.0 lands in the last bin
    ece = expected_calibration_error(bins)
    assert ece == pytest.approx((0.1 + abs(2.9 - 3.0)) / 5)
    assert expected_calibration_error([(0, 0.0, 0.0)]) is None
    perfect = reliability_bins(np.array([0.0, 1.0]), np.array([False, True]))
    assert expected_calibration_error(perfect) == 0.0
