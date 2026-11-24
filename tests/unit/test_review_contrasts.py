"""make_explore review-contrast table (docs/REVIEW_2026-11-19_JEPA_FUSION.md)."""

from __future__ import annotations

import importlib.util
from datetime import UTC, datetime

from tests.conftest import REPO
from wildfire.evaluation.evaluator import EvaluationRecord

AS_OF = datetime(2021, 8, 1, tzinfo=UTC)


def _explore():  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location("make_explore", REPO / "scripts/make_explore.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rec(model: str, fire: str, new_iou: float) -> EvaluationRecord:
    return EvaluationRecord(
        experiment_id="e",
        scene_id=f"{fire}_s",
        fire_id=fire,
        as_of=AS_OF.isoformat(),
        year=2021,
        region=None,
        ecosystem=None,
        horizon_h=24,
        model_name=model,
        model_version="0",
        model_family="learned",
        prediction_kind="probability",
        target_layer="t",  # type: ignore[arg-type]
        current_fire_layer="active_fire",
        threshold=0.5,
        n_eval_pixels=10,
        metrics={"new_iou": new_iou, "new_ap": new_iou / 2, "far_iou": 0.0},
        strata={},
        reliability=[],
    )


def test_review_contrast_rows_and_direction() -> None:
    mx = _explore()
    fires = [f"f{i}" for i in range(8)]
    recs = [_rec("unet-fire", f, 0.10) for f in fires] + [
        _rec("unet_spread-fire", f, 0.15) for f in fires
    ]
    names = {r.model_name for r in recs}
    means = {m: mx._fire_mean(recs, m) for m in mx.METRICS}
    out = mx._review_contrasts(recs, names, "-fire", means)
    row = next(line for line in out if line.startswith("| unet_spread vs unet (seed avg)"))
    assert "+0.050" in row and "+0.025" in row  # Δ new-burn IoU and Δ AP
    # contrasts whose models are absent produce no rows; none at all -> no table
    assert mx._review_contrasts(recs[:8], {"unet-fire"}, "-fire", means) == []


def test_ours_ca_v2_is_reported_against_v1() -> None:
    mx = _explore()
    assert "ours_ca_v2" in mx.BASELINE_ROWS and mx.BASELINE_REF["ours_ca_v2"] == "ours_ca"


def test_calibrated_contrasts_are_a_separate_exploratory_table() -> None:
    mx = _explore()
    fires = [f"f{i}" for i in range(8)]
    recs = [
        _rec(m, f, v)
        for m, v in (
            ("unet-fire", 0.10),
            ("unet_spread-fire", 0.08),
            ("unet_cal-fire", 0.11),
            ("unet_spread_cal-fire", 0.14),
        )
        for f in fires
    ]
    names = {r.model_name for r in recs}
    means = {m: mx._fire_mean(recs, m) for m in mx.METRICS}
    prereg = mx._review_contrasts(recs, names, "-fire", means)
    assert not any("calibrated" in line for line in prereg)  # pre-registered table unchanged
    cal = mx._review_contrasts(
        recs, names, "-fire", means, variants=mx.CALIBRATED, title=mx.CAL_TITLE
    )
    assert cal[0].startswith("### Review contrasts at validation-tuned thresholds (exploratory")
    row = next(line for line in cal if line.startswith("| unet_spread vs unet (calibrated)"))
    assert "+0.030" in row
