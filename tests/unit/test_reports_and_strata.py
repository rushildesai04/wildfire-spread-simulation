"""Report grouping by strata, pooled calibration, scene descriptors."""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pytest

from tests.conftest import AS_OF, make_layer
from wildfire.core.layers import BandInfo, Layer, ValueKind
from wildfire.core.scene import SceneSpec, WildfireScene
from wildfire.core.temporal import AvailabilityBasis, TemporalInfo, TemporalKind
from wildfire.evaluation.evaluator import EvaluationRecord
from wildfire.evaluation.reports import bin_value, pooled_ece, record_key, summarize
from wildfire.evaluation.strata import scene_strata


def _rec(
    model: str, iou: float | None, slope_std: float, bins: list[tuple[int, float, float]]
) -> EvaluationRecord:
    return EvaluationRecord(
        experiment_id="e",
        scene_id="s",
        fire_id="f",
        as_of=AS_OF.isoformat(),
        year=2021,
        region=None,
        ecosystem=None,
        horizon_h=24,
        model_name=model,
        model_version="0",
        model_family="baseline",
        prediction_kind="binary",
        target_layer="t",  # type: ignore[arg-type]
        current_fire_layer=None,
        threshold=0.5,
        n_eval_pixels=10,
        metrics={"iou": iou},
        strata={"slope_std_deg": slope_std},
        reliability=bins,
    )


def test_bin_value() -> None:
    assert bin_value(3, [5, 15]) == "[-inf, 5)"
    assert bin_value(12, [5, 15]) == "[5, 15)"
    assert bin_value(40, [5, 15]) == "[15, inf)"
    assert bin_value(None, [5]) is None


def test_summarize_by_strata_and_undefined_metrics_excluded() -> None:
    recs = [_rec("m", 0.5, 3.0, [(1, 0.9, 1.0)]), _rec("m", None, 3.0, [(1, 0.1, 1.0)])]
    rows = summarize(recs, by=["model_name", "strata.slope_std_deg"], metrics=["iou"])
    assert rows[0]["iou"] == 0.5 and rows[0]["iou_n"] == 1 and rows[0]["n_records"] == 2
    assert record_key(recs[0], "strata.slope_std_deg") == 3.0
    # pooled over pixels: (0 + 1) / 10 = 0.1; averaging per-record ECEs would give 0.5
    recs2 = [_rec("m", 0.5, 3.0, [(9, 9 * 0.5, 9 * 0.5)]), _rec("m", 0.5, 3.0, [(1, 1.0, 0.0)])]
    assert pooled_ece(recs2) == pytest.approx(0.1)


def test_scene_strata(spec: SceneSpec) -> None:
    g = spec.grid
    slope = make_layer("slope", g, data=np.full((1, *g.shape), 10.0, np.float32))
    fuels_data = np.full((1, *g.shape), 102, np.int32)
    fuels_data[0, 0, :3] = 165
    fuels = make_layer("fuels", g, ValueKind.CATEGORICAL, data=fuels_data)
    fc = TemporalInfo(
        kind=TemporalKind.FORECAST,
        issued_at=AS_OF - timedelta(hours=3),
        available_at=AS_OF - timedelta(hours=1),
        valid_start=AS_OF,
        valid_end=AS_OF + timedelta(hours=3),
        availability_basis=AvailabilityBasis.ASSUMED_LATENCY,
    )
    w = Layer(
        meta=slope.meta.model_copy(
            update={
                "name": "weather",
                "temporal": fc,
                "bands": (
                    BandInfo(name="wind_speed_f01", units="m s-1"),
                    BandInfo(name="wind_speed_f02", units="m s-1"),
                ),
            }
        ),
        data=np.stack([np.full(g.shape, 4.0), np.full(g.shape, 8.0)]).astype(np.float32),
        valid=np.ones((2, *g.shape), bool),
    )
    scene = WildfireScene(spec=spec, layers={x.meta.name: x for x in (slope, fuels, w)})
    st = scene_strata(scene.inputs())
    assert st["slope_mean_deg"] == 10.0 and st["slope_std_deg"] == 0.0
    assert st["fuel_majority_class"] == 102
    assert st["wind_speed_mean_ms"] == 6.0 and st["wind_speed_max_ms"] == 8.0
    assert st["elevation_range_m"] is None  # absent layer -> None, not 0


def test_bootstrap_resamples_fires_and_pairs_models() -> None:
    from wildfire.evaluation.reports import bootstrap_by_fire

    def r(model: str, fire: str, scene: str, iou: float) -> EvaluationRecord:
        base = _rec(model, iou, 1.0, [(1, 0.5, 0.5)])
        return base.model_copy(update={"fire_id": fire, "scene_id": scene})

    recs = []
    for i, fire in enumerate(["a", "b", "c", "d"]):
        recs += [r("base", fire, f"{fire}0", 0.2), r("base", fire, f"{fire}1", 0.2)]
        recs += [
            r("better", fire, f"{fire}0", 0.3 + 0.01 * i),
            r("better", fire, f"{fire}1", 0.3 + 0.01 * i),
        ]
    rows = {x["model_name"]: x for x in bootstrap_by_fire(recs, "iou", n_boot=500, baseline="base")}
    assert rows["base"]["n_fires"] == 4 and rows["base"]["mean"] == pytest.approx(0.2)
    b = rows["better"]
    assert b["diff"] == pytest.approx(0.115) and b["diff_ci_low"] > 0 and b["p_diff_gt_0"] == 1.0
    assert b["ci_low"] <= b["mean"] <= b["ci_high"]


def test_results_average_seeds_per_scene() -> None:
    import sys

    from tests.conftest import REPO

    sys.path.insert(0, str(REPO / "scripts"))
    from make_results import average_seeds

    def r(model: str, scene: str, iou: float | None) -> EvaluationRecord:
        base = _rec(model, iou, 1.0, [(2, 1.0, 1.0)])
        return base.model_copy(update={"scene_id": scene})

    recs = [
        r("unet-fire", "a", 0.2),
        r("unet_s1-fire", "a", 0.4),
        r("unet_s2-fire", "a", None),  # undefined for one seed: mean of the others
        r("unet-fire", "b", 0.1),
        r("unet_s1-fire", "b", 0.3),
        r("unet_s2-fire", "b", 0.2),
        r("front_logistic_phys-fire", "a", 0.5),  # no seed suffix: passed through
        r("persistence_buf480m", "a", 0.0),
    ]
    out, seeded = average_seeds(recs)
    got = {(x.model_name, x.scene_id): x for x in out}
    assert set(got) == {
        ("unet-fire", "a"),
        ("unet-fire", "b"),
        ("front_logistic_phys-fire", "a"),
        ("persistence_buf480m", "a"),
    }
    assert got[("unet-fire", "a")].metrics["iou"] == pytest.approx(0.3)
    assert got[("unet-fire", "b")].metrics["iou"] == pytest.approx(0.2)
    assert got[("unet-fire", "a")].reliability == [(6, 3.0, 3.0)]  # bins pooled over seeds
    assert set(seeded) == {"unet-fire"} and sorted(seeded["unet-fire"]) == [0, 1, 2]
    with pytest.raises(ValueError, match="different scenes"):
        average_seeds([*recs, r("unet_s1-fire", "c", 0.1)])
