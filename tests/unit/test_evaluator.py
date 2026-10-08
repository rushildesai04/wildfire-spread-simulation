"""Evaluator: like-for-like comparison, contract checks, new-burn metrics."""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pytest

from tests.conftest import AS_OF, make_layer
from wildfire.core.layers import LayerRole, ValueKind
from wildfire.core.prediction import ModelFamily, PredictionKind, PredictionMeta, SpatialPrediction
from wildfire.core.scene import SceneSpec, WildfireScene
from wildfire.core.temporal import TemporalInfo
from wildfire.evaluation.evaluator import evaluate

H = timedelta(hours=1)


def _scene(spec: SceneSpec) -> WildfireScene:
    g = spec.grid
    cur = np.zeros((1, *g.shape), np.uint8)
    cur[0, 2:4, 2:4] = 1
    fut = cur.copy()
    fut[0, 2:4, 4:6] = 1  # fire spreads east by two columns
    layers = [
        make_layer(
            "active_fire",
            g,
            ValueKind.MASK,
            temporal=TemporalInfo.observed(AS_OF - 24 * H, AS_OF - 3 * H, 3 * H),
            data=cur,
        ),
        make_layer(
            "fire_mask_future_24h",
            g,
            ValueKind.MASK,
            LayerRole.TARGET,
            TemporalInfo.observed(AS_OF, AS_OF + 24 * H, 3 * H),
            data=fut,
        ),
    ]
    return WildfireScene(spec=spec, layers={x.meta.name: x for x in layers})


def _pred(
    spec: SceneSpec,
    values: np.ndarray,
    name: str,
    family: ModelFamily,
    kind: PredictionKind = PredictionKind.BINARY,
    **kw: object,
) -> SpatialPrediction:
    meta = dict(
        scene_id=spec.scene_id,
        fire_id=spec.fire_id,
        as_of=spec.as_of,
        horizon_h=24.0,
        kind=kind,
        model_name=name,
        model_version="0",
        model_family=family,
        grid=spec.grid,
        inputs_used=("active_fire",),
    )
    meta.update(kw)
    return SpatialPrediction(meta=PredictionMeta(**meta), values=values.astype(np.float32))  # type: ignore[arg-type]


def test_compares_families_on_same_domain(spec: SceneSpec) -> None:
    scene = _scene(spec)
    cur = scene.layers["active_fire"].data[0].astype(np.float32)
    fut = scene.layers["fire_mask_future_24h"].data[0].astype(np.float32)
    abstaining = fut.copy()
    abstaining[0, 0] = np.nan  # one model abstains on one cell -> removed for everyone
    recs = evaluate(
        scene,
        [
            _pred(spec, cur, "persist", ModelFamily.BASELINE),
            _pred(spec, abstaining, "phys", ModelFamily.PHYSICS),
        ],
        experiment_id="t",
    )
    by = {r.model_name: r for r in recs}
    assert (
        by["persist"].n_eval_pixels
        == by["phys"].n_eval_pixels
        == spec.grid.width * spec.grid.height - 1
    )
    assert by["phys"].metrics["iou"] == 1.0
    assert by["persist"].metrics["iou"] == pytest.approx(4 / 8)
    # persistence gets zero credit for spread; the perfect model gets full credit
    assert by["persist"].metrics["new_recall"] == 0.0
    assert by["phys"].metrics["new_iou"] == 1.0
    assert (
        by["phys"].fire_id == "unit_fire" and by["phys"].region == "r1" and by["phys"].year == 2021
    )
    assert by["phys"].model_family is ModelFamily.PHYSICS


def test_probability_threshold_and_brier(spec: SceneSpec) -> None:
    scene = _scene(spec)
    fut = scene.layers["fire_mask_future_24h"].data[0].astype(np.float32)
    (rec,) = evaluate(
        scene,
        [_pred(spec, fut * 0.6, "p", ModelFamily.LEARNED, PredictionKind.PROBABILITY)],
        "t",
        threshold=0.5,
    )
    assert rec.metrics["iou"] == 1.0
    assert rec.metrics["brier"] == pytest.approx(fut.sum() * 0.16 / fut.size)


@pytest.mark.parametrize(
    ("override", "match"),
    [({"scene_id": "other"}, "scene"), ({"as_of": AS_OF + H}, "as_of")],
)
def test_contract_mismatch_rejected(
    spec: SceneSpec, override: dict[str, object], match: str
) -> None:
    scene = _scene(spec)
    p = _pred(spec, np.zeros(spec.grid.shape), "m", ModelFamily.LEARNED, **override)
    with pytest.raises(ValueError, match=match):
        evaluate(scene, [p], "t")


def test_missing_horizon_target(spec: SceneSpec) -> None:
    scene = _scene(spec)
    p = _pred(spec, np.zeros(spec.grid.shape), "m", ModelFamily.LEARNED, horizon_h=12.0)
    with pytest.raises(KeyError, match="fire_mask_future_12h"):
        evaluate(scene, [p], "t")


def test_mixed_horizons_rejected(spec: SceneSpec) -> None:
    scene = _scene(spec)
    a = _pred(spec, np.zeros(spec.grid.shape), "a", ModelFamily.LEARNED)
    b = _pred(spec, np.zeros(spec.grid.shape), "b", ModelFamily.LEARNED, horizon_h=12.0)
    with pytest.raises(ValueError, match="one horizon"):
        evaluate(scene, [a, b], "t")
