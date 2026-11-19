"""Seed ensemble: the mean probability map of several trained learned runs (opt-in).

``docs/RESULTS.md`` averages each scene's *metrics* over training seeds; this averages the
*predictions* (registry name ``learned_ensemble``). Members must share the tensor spec and
horizon (in practice: one model family trained with seeds 0-4).

Decision threshold (``calibrated``). Seeds carve different validation fires out of the
training fires (``train.split_train_val`` is seeded by the run seed), so one member's
validation fires are another member's training fires: tuning the ensemble's threshold on any
member's validation set would score the ensemble on fires part of it was fitted on. The
leakage-safe rule used instead is the **median of the members' own calibrated thresholds**
(each tuned on fires that member never trained on; ``calibrate.py``). Without ``calibrated``
the evaluator's default 0.5 applies. If every member had the same validation scenes, tuning
on that shared set would be clean; ``shared_validation`` in the params records whether that
was the case.

Added 2026-11-18 (feature/explore-trajectory-calibration).
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from wildfire.core.prediction import ModelFamily, PredictionKind, PredictionMeta, SpatialPrediction
from wildfire.core.scene import SceneInputs
from wildfire.modeling.learned.calibrate import load_threshold
from wildfire.modeling.learned.model import LearnedSceneModel

log = logging.getLogger(__name__)


@dataclass
class LearnedEnsemble:
    run_dirs: tuple[Path, ...]
    name: str = "learned_ensemble"
    calibrated: bool = False
    feature_root: Path | None = None
    family: ModelFamily = ModelFamily.LEARNED
    members: list[LearnedSceneModel] = field(default_factory=list, init=False, repr=False)
    decision_threshold: float | None = field(default=None, init=False)
    member_thresholds: list[float] = field(default_factory=list, init=False)
    shared_validation: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        if len(self.run_dirs) < 2:
            raise ValueError("an ensemble needs at least two run directories")
        self.run_dirs = tuple(Path(r) for r in self.run_dirs)
        self.members = [
            LearnedSceneModel(run_dir=r, feature_root=self.feature_root) for r in self.run_dirs
        ]
        first = self.members[0]
        for m in self.members[1:]:
            if m.run["channels"] != first.run["channels"] or m.run.get(
                "extra_channels"
            ) != first.run.get("extra_channels"):
                raise ValueError(f"{m.run_dir} has a different channel layout than {first.run_dir}")
            if m.horizon_h != first.horizon_h:
                raise ValueError(f"{m.run_dir} horizon {m.horizon_h} != {first.horizon_h}")
        self.horizon_h = first.horizon_h
        vals = {tuple(sorted(m.run.get("val_scenes", []))) for m in self.members}
        self.shared_validation = len(vals) == 1
        self.version = hashlib.sha256(
            "|".join(m.version for m in self.members).encode()
        ).hexdigest()[:12]
        if self.calibrated:
            self.member_thresholds = [load_threshold(m.run_dir, m.version) for m in self.members]
            self.decision_threshold = float(np.median(self.member_thresholds))
            self.version += "-cal"

    def predict(self, inputs: SceneInputs, horizon_h: float) -> SpatialPrediction:
        return self.combine([m.predict(inputs, horizon_h) for m in self.members])

    def combine(self, preds: Sequence[SpatialPrediction]) -> SpatialPrediction:
        """The ensemble prediction from its members' predictions of one scene, in member
        order (fresh or stored: each must come from that member's exact weights)."""
        if len(preds) != len(self.members):
            raise ValueError(f"need {len(self.members)} member predictions, got {len(preds)}")
        for m, p in zip(self.members, preds, strict=True):
            if p.meta.model_version.split("-", 1)[0] != m.weights_version or p.meta.params.get(
                "drop"
            ):
                raise ValueError(f"prediction {p.meta.model_name} is not from {m.run_dir}")
        ref = preds[0].meta
        for p in preds[1:]:
            if (p.meta.scene_id, p.meta.horizon_h, p.meta.grid) != (
                ref.scene_id,
                ref.horizon_h,
                ref.grid,
            ):
                raise ValueError("member predictions are for different scenes/horizons/grids")
        prob = np.mean(np.stack([p.values for p in preds]), axis=0)
        params: dict[str, object] = {
            "run_dirs": [r.name for r in self.run_dirs],
            "architecture": self.members[0].architecture,
            "n_members": len(self.members),
            "shared_validation": self.shared_validation,
        }
        if self.decision_threshold is not None:
            params["decision_threshold"] = self.decision_threshold
            params["threshold_rule"] = "median of member calibrated thresholds"
            params["member_thresholds"] = self.member_thresholds
        return SpatialPrediction(
            meta=PredictionMeta(
                scene_id=ref.scene_id,
                fire_id=ref.fire_id,
                as_of=ref.as_of,
                horizon_h=ref.horizon_h,
                kind=PredictionKind.PROBABILITY,
                model_name=self.name,
                model_version=self.version,
                model_family=self.family,
                grid=ref.grid,
                inputs_used=ref.inputs_used,
                params=params,
            ),
            values=np.clip(prob, 0.0, 1.0).astype(np.float32),
        )
