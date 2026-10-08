"""Slope/aspect against analytic planes."""

from __future__ import annotations

import math

import numpy as np
import pytest

from wildfire.data.terrain import slope_aspect


def _plane(dzdx: float, dzdy: float, n: int = 9, res: float = 30.0) -> np.ndarray:
    """z rises dzdx per metre east and dzdy per metre north (rows run north->south)."""
    x = np.arange(n) * res
    y = (n - 1 - np.arange(n)) * res
    xx, yy = np.meshgrid(x, y)
    return (dzdx * xx + dzdy * yy).astype(np.float32)


@pytest.mark.parametrize(
    ("dzdx", "dzdy", "aspect"),
    [(0.1, 0.0, 270.0), (-0.1, 0.0, 90.0), (0.0, 0.1, 180.0), (0.0, -0.1, 0.0), (0.1, 0.1, 225.0)],
)
def test_plane_slope_and_aspect(dzdx: float, dzdy: float, aspect: float) -> None:
    slope, asp = slope_aspect(_plane(dzdx, dzdy), 30.0)
    expected = math.degrees(math.atan(math.hypot(dzdx, dzdy)))
    inner = (slice(1, -1), slice(1, -1))
    np.testing.assert_allclose(slope[inner], expected, atol=1e-4)
    got = asp[inner]
    np.testing.assert_allclose(np.minimum(abs(got - aspect), 360 - abs(got - aspect)), 0, atol=1e-3)


def test_edges_and_nodata_invalid() -> None:
    z = _plane(0.1, 0.0)
    z[4, 4] = np.nan
    slope, _ = slope_aspect(z, 30.0)
    assert np.isnan(slope[0]).all() and np.isnan(slope[:, -1]).all()
    assert np.isnan(slope[3:6, 3:6]).all()  # every window touching the hole
    assert np.isfinite(slope[1, 1])


def test_flat_aspect_undefined() -> None:
    _, asp = slope_aspect(np.zeros((5, 5), np.float32), 30.0)
    assert np.isnan(asp).all()
