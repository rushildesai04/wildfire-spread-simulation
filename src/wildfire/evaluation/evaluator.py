"""Compare predictions (learned / physics / hybrid / baseline) against a scene's targets.

For one scene and one horizon, every prediction is scored on the *same* evaluation
domain: cells where the target is valid, every prediction under comparison is finite,
and (for new-burn metrics) the current fire mask is valid. Using a shared domain keeps
the comparison fair when one model abstains on some cells.

Metrics per record:
* ``iou, dice, precision, recall, tp/fp/fn/tn``  on the full target mask.
* ``new_*``  restricted to cells NOT burning in the current input mask: measures spread,
  which persistence-style predictions cannot get credit for.
* ``brier``  for probability predictions (also for binary ones, where it equals the
  misclassification rate); ``ece`` plus poolable ``reliability`` bins.
* ``assd_m``, ``hd95_m``  boundary (perimeter) distances in metres.
* ``strata``  input-derived regime descriptors (slope, fuels, wind) for breakdowns.

Metrics as a function of horizon/regime come from grouping records in reports.py.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from wildfire.core.prediction import ModelFamily, PredictionKind, SpatialPrediction
from wildfire.core.scene import WildfireScene
from wildfire.core.scoring import FAR_FROM_FIRE_M, average_precision, scoring_domains
from wildfire.evaluation.metrics import (
    binary_metrics,
    boundary_distances,
    brier,
    expected_calibration_error,
    reliability_bins,
)
from wildfire.evaluation.strata import scene_strata

DEFAULT_THRESHOLD = 0.5


class EvaluationRecord(BaseModel):
    """One (scene, model, horizon) result with all metadata needed for stratified analysis."""

    model_config = ConfigDict(frozen=True, protected_namespaces=())

    experiment_id: str
    scene_id: str
    fire_id: str
    as_of: str
    year: int
    region: str | None
    ecosystem: str | None
    horizon_h: float
    model_name: str
    model_version: str
    model_family: ModelFamily
    prediction_kind: PredictionKind
    target_layer: str
    current_fire_layer: str | None
    threshold: float
    n_eval_pixels: int
    metrics: dict[str, float | int | None]
    input_quality_flags: dict[str, list[str]] = Field(default_factory=dict)
    strata: dict[str, float | int | str | None] = Field(default_factory=dict)
    """Input-derived scene descriptors (terrain, fuels, wind) for regime breakdowns."""
    reliability: list[tuple[int, float, float]] | None = None
    """Calibration bins (count, sum p, sum y); pool across records before computing ECE."""
    """Flags of the inputs each model used (e.g. temporal exemptions) carried for filtering."""


__all__ = ["DEFAULT_THRESHOLD", "FAR_FROM_FIRE_M", "EvaluationRecord", "evaluate"]


def _decision_threshold(p: SpatialPrediction, default: float) -> float:
    raw = p.meta.params.get("decision_threshold")
    if raw is None or p.meta.kind is not PredictionKind.PROBABILITY:
        return default
    thr = float(raw)
    if not 0.0 < thr < 1.0:
        raise ValueError(f"{p.meta.model_name}: decision_threshold {thr} outside (0, 1)")
    return thr


def evaluate(
    scene: WildfireScene,
    predictions: Sequence[SpatialPrediction],
    experiment_id: str,
    target_layer: str | None = None,
    current_fire_layer: str | None = "active_fire",
    threshold: float = DEFAULT_THRESHOLD,
) -> list[EvaluationRecord]:
    if not predictions:
        return []
    horizons = {p.meta.horizon_h for p in predictions}
    if len(horizons) != 1:
        raise ValueError(f"evaluate one horizon at a time; got {sorted(horizons)}")
    (horizon,) = horizons
    spec = scene.spec
    for p in predictions:
        m = p.meta
        if m.scene_id != spec.scene_id or m.fire_id != spec.fire_id:
            raise ValueError(
                f"prediction {m.model_name} is for scene {m.scene_id}, not {spec.scene_id}"
            )
        if m.as_of != spec.as_of:
            raise ValueError(f"prediction {m.model_name} as_of {m.as_of} != scene {spec.as_of}")
        if m.grid != spec.grid:
            raise ValueError(f"prediction {m.model_name} is not on the scene grid")

    # Shared with learned-model threshold calibration (core/scoring.py).
    doms = scoring_domains(
        scene, horizon, [p.values for p in predictions], target_layer, current_fire_layer
    )
    truth, domain, current = doms.truth, doms.domain, doms.current
    new_domain, far_domain = doms.new, doms.far

    records = []
    inputs = scene.inputs()
    strata = scene_strata(inputs)
    for p in predictions:
        prob = p.values
        # A model may carry its own operating point, chosen on TRAINING data only
        # (e.g. modeling/spread logistic); recorded per record so it stays auditable.
        thr = _decision_threshold(p, threshold)
        hard = prob >= thr
        metrics: dict[str, Any] = binary_metrics(truth[domain], hard[domain])
        metrics["brier"] = brier(prob[domain], truth[domain])
        bins = reliability_bins(prob[domain], truth[domain])
        # ECE of a 0/1 forecast equals its Brier score (review F-6): report only for
        # probabilistic predictions so the column is not read as a second assessment.
        metrics["ece"] = (
            expected_calibration_error(bins) if p.meta.kind is PredictionKind.PROBABILITY else None
        )
        metrics.update(boundary_distances(truth & domain, hard & domain, spec.grid.resolution_m))
        if current is not None:
            assert new_domain is not None and far_domain is not None
            metrics.update(binary_metrics(truth[new_domain], hard[new_domain], prefix="new_"))
            metrics["new_n_eval_pixels"] = int(new_domain.sum())
            # Threshold-free spread skill + over/under-prediction (2026-11-19 review): on
            # WildfireSpreadTS the metric choice reorders models and the best-AP model can
            # over-predict area several-fold, so report AP and the area ratio next to IoU.
            nt = truth[new_domain]
            metrics["new_ap"] = average_precision(prob[new_domain], nt)
            metrics["new_area_ratio"] = (
                float(hard[new_domain].sum()) / float(nt.sum()) if nt.any() else None
            )
            metrics.update(binary_metrics(truth[far_domain], hard[far_domain], prefix="far_"))
            metrics["far_n_eval_pixels"] = int(far_domain.sum())
        records.append(
            EvaluationRecord(
                experiment_id=experiment_id,
                scene_id=spec.scene_id,
                fire_id=spec.fire_id,
                as_of=spec.as_of.isoformat(),
                year=spec.year,
                region=spec.region,
                ecosystem=spec.ecosystem,
                horizon_h=horizon,
                model_name=p.meta.model_name,
                model_version=p.meta.model_version,
                model_family=p.meta.model_family,
                prediction_kind=p.meta.kind,
                target_layer=doms.target_name,
                current_fire_layer=current_fire_layer,
                threshold=thr,
                n_eval_pixels=int(domain.sum()),
                metrics=metrics,
                strata=strata,
                reliability=bins,
                input_quality_flags={
                    n: list(inputs.layers[n].meta.quality_flags)
                    for n in p.meta.inputs_used
                    if n in inputs.layers
                },
            )
        )
    return records
