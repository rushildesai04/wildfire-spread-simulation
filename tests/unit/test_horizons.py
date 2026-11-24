"""Derived multi-day targets (evaluation/horizons.py): exact unions of daily targets."""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pytest

from tests.conftest import AS_OF, make_layer
from wildfire.core.grid import GridSpec
from wildfire.core.layers import LayerRole, ValueKind
from wildfire.core.scene import SceneSpec, WildfireScene
from wildfire.core.temporal import TemporalInfo
from wildfire.evaluation.horizons import days_for, with_derived_target

H = timedelta(hours=1)


def _day(spec: SceneSpec, k: int, cells: list[tuple[int, int]], invalid=None) -> WildfireScene:
    g = spec.grid
    as_of = AS_OF + k * 24 * H
    s = spec.model_copy(update={"scene_id": f"{spec.scene_id}_{k}", "as_of": as_of})
    fut = np.zeros((1, *g.shape), np.uint8)
    for r, c in cells:
        fut[0, r, c] = 1
    valid = np.ones(fut.shape, bool)
    if invalid is not None:
        valid[0, invalid[0], invalid[1]] = False
    layers = [
        make_layer(
            "active_fire",
            g,
            ValueKind.MASK,
            temporal=TemporalInfo.observed(as_of - 24 * H, as_of - 3 * H, 3 * H),
            data=np.zeros((1, *g.shape), np.uint8),
        ),
        make_layer(
            "fire_mask_future_24h",
            g,
            ValueKind.MASK,
            LayerRole.TARGET,
            TemporalInfo.observed(as_of, as_of + 24 * H, 3 * H),
            data=fut,
            valid=valid,
        ),
    ]
    return WildfireScene(spec=s, layers={x.meta.name: x for x in layers})


def test_days_for() -> None:
    assert days_for(24) == 1 and days_for(48) == 2 and days_for(72) == 3
    with pytest.raises(ValueError):
        days_for(36)


def test_union_of_daily_targets(spec: SceneSpec) -> None:
    d0 = _day(spec, 0, [(1, 1)])
    d1 = _day(spec, 1, [(1, 2)], invalid=(5, 7))
    d2 = _day(spec, 2, [(2, 2)])
    s48 = with_derived_target(d0, [d1], 48.0)
    t48 = s48.target_for_horizon(48.0)
    assert t48.data[0].sum() == 2 and t48.data[0, 1, 1] and t48.data[0, 1, 2]
    assert not t48.valid[0, 5, 7] and t48.valid.sum() == t48.valid.size - 1
    assert t48.meta.temporal.valid_end == AS_OF + 48 * H
    assert s48.spec.target_horizons_h == (24.0, 48.0)
    assert s48.target_for_horizon(24.0).data.sum() == 1  # the daily target is untouched
    t72 = with_derived_target(d0, [d1, d2], 72.0).target_for_horizon(72.0)
    assert t72.data[0].sum() == 3
    # inputs are untouched: models still see only the day-0 scene inputs
    assert set(s48.inputs().layers) == set(d0.inputs().layers)


def test_rejects_gaps_and_other_grids(spec: SceneSpec, small_grid: GridSpec) -> None:
    d0 = _day(spec, 0, [(1, 1)])
    with pytest.raises(ValueError, match="1 day"):
        with_derived_target(d0, [_day(spec, 2, [])], 48.0)
    with pytest.raises(ValueError, match="following"):
        with_derived_target(d0, [], 48.0)
    other = spec.model_copy(update={"grid": small_grid.model_copy(update={"west": 0.0})})
    with pytest.raises(ValueError, match="grid"):
        with_derived_target(d0, [_day(other, 1, [])], 48.0)
    with pytest.raises(ValueError, match="fire"):
        with_derived_target(d0, [_day(spec.model_copy(update={"fire_id": "x"}), 1, [])], 48.0)
