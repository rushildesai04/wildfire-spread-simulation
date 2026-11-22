"""Train-fitted, deterministic spread baselines as ``WildfireModel`` implementations.

* ``SpreadLogisticModel``: L2 logistic regression on ``spread_features`` (optionally with a
  physics forecast as two extra features: the inference-time hybrid in its most transparent
  form). Emits calibrated probabilities plus the decision threshold chosen on training fires
  (``params.decision_threshold``), which the evaluator honours.
* ``CapsuleBufferModel``: the current fire dilated by a "capsule": a disk of radius ``r0_m``
  swept ``k_m_per_ms * wind speed`` metres downwind. ``k = 0`` is the isotropic buffer, so
  the fixed 480 m reference becomes one point of a grid searched on training fires only.

Both read fitted parameters from a ``run.json`` written by ``spread.fit``; both refuse to
run for a horizon they were not fitted for. Added 2026-11-09 (feature/demo-benchmarks).
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import fftconvolve

from wildfire.core.io import load_prediction
from wildfire.core.prediction import ModelFamily, PredictionKind, PredictionMeta, SpatialPrediction
from wildfire.core.scene import SceneInputs
from wildfire.modeling.spread.features import (
    FIRE_LAYER,
    PROGRESSION_LAYER,
    current_fire,
    scene_wind,
    spread_features,
)

log = logging.getLogger(__name__)

LOGISTIC_INPUTS = (
    FIRE_LAYER,
    "weather",
    "weather_daily",
    "slope",
    "aspect",
    "fbfm40",
    "canopy",
    "fire_history",
    "goes_fire",
)


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * z))  # overflow-free logistic


def physics_map(root: Path, scene_id: str, model_name: str, horizon_h: float) -> np.ndarray:
    """A stored physics prediction for this scene (built from inputs only, so admissible)."""
    path = root / "predictions" / scene_id / f"{model_name}__{horizon_h:g}h.json"
    if not path.exists():
        raise FileNotFoundError(f"physics prediction missing: {path} (predict {model_name} first)")
    pred = load_prediction(path)
    if pred.meta.scene_id != scene_id or pred.meta.horizon_h != horizon_h:
        raise ValueError(f"{path}: prediction does not match scene/horizon")
    if pred.meta.model_family is not ModelFamily.PHYSICS:
        raise ValueError(f"{path}: {pred.meta.model_name} is not a physics model")
    return np.nan_to_num(pred.values, nan=0.0)


def capsule_kernel(r0_m: float, shift_m: float, u: float, v: float, res_m: float) -> np.ndarray:
    """Binary structuring element: points within ``r0_m`` of the segment 0 -> shift * wind_dir."""
    w = float(np.hypot(u, v))
    if w < 1e-3:
        shift_m = 0.0
    ue, vn = (u / w, v / w) if shift_m > 0 else (0.0, 0.0)
    half = int(np.ceil((r0_m + shift_m) / res_m))
    dr, dc = np.mgrid[-half : half + 1, -half : half + 1]
    east, north = dc * res_m, -dr * res_m
    t = np.clip(east * ue + north * vn, 0.0, shift_m) if shift_m > 0 else np.zeros_like(east)
    d = np.hypot(east - t * ue, north - t * vn)
    return (d <= r0_m + 1e-6).astype(np.float32)


def capsule_dilate(
    burning: np.ndarray, r0_m: float, shift_m: float, u: float, v: float, res_m: float
) -> np.ndarray:
    if not burning.any():
        return np.zeros(burning.shape, bool)
    k = capsule_kernel(r0_m, shift_m, u, v, res_m)
    if k.size == 1:
        return burning.copy()
    return fftconvolve(burning.astype(np.float32), k, mode="same") > 0.5


def _run_version(run: dict[str, Any]) -> str:
    payload = json.dumps(run.get("params", {}), sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()[:12]


@dataclass
class _FittedRun:
    run_path: Path
    name: str = ""
    run: dict[str, Any] = field(default_factory=dict, init=False)
    version: str = field(default="", init=False)

    def _load(self, expected_kind: str) -> None:
        self.run_path = Path(self.run_path)
        path = self.run_path / "run.json" if self.run_path.is_dir() else self.run_path
        self.run = json.loads(path.read_text())
        if self.run.get("kind") != expected_kind:
            raise ValueError(f"{path}: kind {self.run.get('kind')!r}, expected {expected_kind!r}")
        self.version = _run_version(self.run)
        if not self.name:
            self.name = str(self.run["name"])
        self._fit_scenes = frozenset(self.run["fit_scenes"])

    def _check(self, inputs: SceneInputs, horizon_h: float) -> None:
        if horizon_h != float(self.run["horizon_h"]):
            raise ValueError(
                f"{self.name} fitted for {self.run['horizon_h']} h, asked {horizon_h} h"
            )
        if inputs.spec.scene_id in self._fit_scenes:
            log.warning("%s: predicting on a TRAINING scene %s", self.name, inputs.spec.scene_id)

    def _meta(
        self,
        inputs: SceneInputs,
        horizon_h: float,
        kind: PredictionKind,
        used: tuple[str, ...],
        family: ModelFamily,
        params: dict[str, Any],
    ) -> PredictionMeta:
        return PredictionMeta(
            scene_id=inputs.spec.scene_id,
            fire_id=inputs.spec.fire_id,
            as_of=inputs.spec.as_of,
            horizon_h=horizon_h,
            kind=kind,
            model_name=self.name,
            model_version=self.version,
            model_family=family,
            grid=inputs.spec.grid,
            inputs_used=tuple(n for n in used if n in inputs.layers),
            params=params,
        )


@dataclass
class SpreadLogisticModel(_FittedRun):
    family: ModelFamily = ModelFamily.LEARNED

    def __post_init__(self) -> None:
        self._load("spread_logistic")
        p = self.run["params"]
        self.names: tuple[str, ...] = tuple(p["feature_names"])
        self.mean = np.asarray(p["mean"], np.float64)
        self.std = np.asarray(p["std"], np.float64)
        self.coef = np.asarray(p["coef"], np.float64)
        self.intercept = float(p["intercept"])
        self.threshold = float(p["decision_threshold"])
        self.physics_model: str | None = p.get("physics_model")
        self.trajectory: bool = bool(p.get("trajectory", False))
        self.root = Path(self.run["data_root"])
        if self.physics_model:
            self.family = ModelFamily.HYBRID

    def probability(self, inputs: SceneInputs, horizon_h: float) -> np.ndarray:
        phys = (
            physics_map(self.root, inputs.spec.scene_id, self.physics_model, horizon_h)
            if self.physics_model
            else None
        )
        x, names = spread_features(inputs, phys, self.trajectory)
        if names != self.names:
            raise ValueError(f"{self.name}: feature layout differs from the fitted model's")
        z = np.tensordot(self.coef / self.std, x.astype(np.float64), axes=1)
        z += self.intercept - float(np.dot(self.coef, self.mean / self.std))
        return sigmoid(z).astype(np.float32)

    def predict(self, inputs: SceneInputs, horizon_h: float) -> SpatialPrediction:
        self._check(inputs, horizon_h)
        prob = self.probability(inputs, horizon_h)
        _, fire_valid = current_fire(inputs)
        prob[~fire_valid] = np.nan
        used = (*LOGISTIC_INPUTS, *((PROGRESSION_LAYER,) if self.trajectory else ()))
        params: dict[str, Any] = {"decision_threshold": self.threshold}
        if self.physics_model:
            params["physics_model"] = self.physics_model
        if self.trajectory:
            params["trajectory"] = True
        meta = self._meta(inputs, horizon_h, PredictionKind.PROBABILITY, used, self.family, params)
        return SpatialPrediction(meta=meta, values=np.clip(prob, 0.0, 1.0).astype(np.float32))


@dataclass
class CapsuleBufferModel(_FittedRun):
    family: ModelFamily = ModelFamily.BASELINE

    def __post_init__(self) -> None:
        self._load("capsule_buffer")
        p = self.run["params"]
        self.r0_m = float(p["r0_m"])
        self.k = float(p["k_m_per_ms"])

    def predict(self, inputs: SceneInputs, horizon_h: float) -> SpatialPrediction:
        self._check(inputs, horizon_h)
        burning, fire_valid = current_fire(inputs)
        wind = scene_wind(inputs)
        shift = self.k * wind.speed_mean
        res = inputs.spec.grid.resolution_m
        pred = capsule_dilate(burning, self.r0_m, shift, wind.u, wind.v, res).astype(np.float32)
        pred[~fire_valid] = np.nan
        used = (FIRE_LAYER, "weather") if self.k > 0 else (FIRE_LAYER,)
        params = {
            "r0_m": self.r0_m,
            "k_m_per_ms": self.k,
            "shift_m": round(shift, 1),
            "wind_source": wind.source,
        }
        meta = self._meta(inputs, horizon_h, PredictionKind.BINARY, used, self.family, params)
        return SpatialPrediction(meta=meta, values=pred)


def load_spread_model(
    run_dir: str, name: str | None = None
) -> SpreadLogisticModel | CapsuleBufferModel:
    path = Path(run_dir)
    run = json.loads((path / "run.json" if path.is_dir() else path).read_text())
    kind = run.get("kind", "")
    if kind == "spread_logistic":
        return SpreadLogisticModel(run_path=path, name=name or "")
    if kind == "capsule_buffer":
        return CapsuleBufferModel(run_path=path, name=name or "")
    if kind == "spread_ca":
        from wildfire.modeling.spread.ca import SpreadCAModel

        return SpreadCAModel(run_path=path, name=name or "")  # type: ignore[return-value]
    raise ValueError(f"{run_dir}: unknown spread run kind {kind!r}")
