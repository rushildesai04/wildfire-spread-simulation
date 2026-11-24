"""Autoregressive rollout of a 24 h model (modeling/rollout.py)."""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pytest
from scipy import ndimage

from tests.conftest import AS_OF, make_layer
from wildfire.core.layers import BandInfo, Layer, LayerRole, ValueKind
from wildfire.core.prediction import (
    ModelFamily,
    PredictionKind,
    PredictionMeta,
    SpatialPrediction,
)
from wildfire.core.scene import SceneInputs, SceneSpec, WildfireScene
from wildfire.core.temporal import TemporalInfo
from wildfire.modeling.registry import create_model
from wildfire.modeling.rollout import NEWEST_AGE_H, RolloutModel, advance_inputs

H = timedelta(hours=1)
OBS = TemporalInfo.observed(AS_OF - 24 * H, AS_OF - 3 * H, 3 * H)


class GrowOneCell:
    """Toy 24 h model: the current fire dilated by one cell (probability 0.9)."""

    name, version, family = "grow", "1", ModelFamily.BASELINE
    calls: list[float]

    def __init__(self) -> None:
        self.calls = []

    def predict(self, inputs: SceneInputs, horizon_h: float) -> SpatialPrediction:
        assert horizon_h == 24.0
        self.calls.append(horizon_h)
        cur = inputs.layers["active_fire"].data[0].astype(bool)
        grown = ndimage.binary_dilation(cur) & ~cur
        s = inputs.spec
        return SpatialPrediction(
            meta=PredictionMeta(
                scene_id=s.scene_id,
                fire_id=s.fire_id,
                as_of=s.as_of,
                horizon_h=horizon_h,
                kind=PredictionKind.PROBABILITY,
                model_name=self.name,
                model_version=self.version,
                model_family=self.family,
                grid=s.grid,
                inputs_used=("active_fire",),
            ),
            values=np.where(grown, 0.9, 0.05).astype(np.float32),
        )


def _inputs(spec: SceneSpec, with_progression: bool = False) -> SceneInputs:
    g = spec.grid
    cur = np.zeros((1, *g.shape), np.uint8)
    cur[0, 3, 3] = 1
    layers = [make_layer("active_fire", g, ValueKind.MASK, temporal=OBS, data=cur)]
    if with_progression:
        names = [
            "detected_3_24h",
            "detected_24_48h",
            "detected_48_72h",
            "hours_since_last_detection",
            "hours_since_first_detection",
            "no_detection_in_lookback",
        ]
        d = np.zeros((6, *g.shape), np.float32)
        d[0, 3, 3] = 1  # detected yesterday
        d[1, 0, 0] = 1  # detected two days ago only
        d[3:5] = 72.0
        d[3:5, 3, 3] = 10.0
        d[3:5, 0, 0] = 30.0
        d[5] = 1.0
        d[5, 3, 3] = d[5, 0, 0] = 0.0
        base = make_layer("fire_progression", g, ValueKind.CONTINUOUS, temporal=OBS, data=d[:1])
        meta = base.meta.model_copy(
            update={"bands": tuple(BandInfo(name=n, units="x") for n in names)}
        )
        layers.append(Layer(meta=meta, data=d, valid=np.ones(d.shape, bool)))
    target = make_layer(
        "fire_mask_future_24h",
        g,
        ValueKind.MASK,
        LayerRole.TARGET,
        TemporalInfo.observed(AS_OF, AS_OF + 24 * H, 3 * H),
    )
    layers.append(target)
    return WildfireScene(spec=spec, layers={x.meta.name: x for x in layers}).inputs()


def test_rollout_grows_one_cell_per_day(spec: SceneSpec) -> None:
    base = GrowOneCell()
    model = RolloutModel(base=base)
    inputs = _inputs(spec)
    p24 = model.predict(inputs, 24.0)
    p72 = model.predict(inputs, 72.0)
    assert len(base.calls) == 4  # 1 + 3 steps
    assert p72.meta.horizon_h == 72.0 and p72.meta.model_name == "grow-roll"
    assert p72.meta.params["rollout_steps"] == 3
    hard24, hard72 = p24.values >= 0.5, p72.values >= 0.5
    cur = inputs.layers["active_fire"].data[0].astype(bool)
    # day 1 ring; days 2-3 grow from the predicted ring only (the old fire is not re-ignited)
    assert hard24.sum() == 4  # 4-neighbour ring (default dilation structure)
    assert (hard72 >= hard24).all() and hard72.sum() > hard24.sum()
    reach3 = ndimage.binary_dilation(cur, iterations=3)
    assert not (hard72 & ~reach3).any()
    # inputs are never mutated
    assert inputs.layers["active_fire"].data[0].sum() == 1


def test_rollout_rejects_partial_days(spec: SceneSpec) -> None:
    with pytest.raises(ValueError, match="whole number"):
        RolloutModel(base=GrowOneCell()).predict(_inputs(spec), 36.0)


def test_advance_shifts_fire_progression(spec: SceneSpec) -> None:
    inputs = _inputs(spec, with_progression=True)
    burning = np.zeros(spec.grid.shape, bool)
    burning[3, 4] = True
    nxt = advance_inputs(inputs, burning)
    fp = nxt.layers["fire_progression"].data
    assert nxt.layers["active_fire"].data[0, 3, 4] == 1
    assert nxt.layers["active_fire"].data[0].sum() == 1
    assert fp[0, 3, 4] == 1 and fp[0].sum() == 1  # newest window = predicted cells
    assert fp[1, 3, 3] == 1 and fp[1].sum() == 1  # yesterday's detections moved back a day
    assert fp[2, 0, 0] == 1 and fp[2].sum() == 1
    assert fp[3, 3, 4] == NEWEST_AGE_H and fp[3, 3, 3] == 34.0 and fp[3, 0, 0] == 54.0
    assert fp[4, 3, 4] == NEWEST_AGE_H and fp[4, 0, 0] == 54.0 and fp[4, 1, 1] == 72.0
    assert fp[5, 3, 4] == 0 and fp[5, 3, 3] == 0 and fp[5, 1, 1] == 1
    # a third day pushes the oldest detection out of the lookback
    later = advance_inputs(nxt, np.zeros_like(burning))
    assert later.layers["fire_progression"].data[5, 0, 0] == 1


def test_registry_builds_rollout() -> None:
    m = create_model("rollout", base_model="persistence", base_params={"buffer_m": 60.0})
    assert m.name.endswith("-roll")
