"""Multi-day forecasts from a 24 h model by autoregressive rollout (``<base>-roll``).

The learned networks are trained for one horizon (24 h). For ``k * 24 h`` this wrapper runs
the base model ``k`` times. After each step the cells it predicts to burn in that day
(probability >= its decision threshold) become the next step's current fire:

* ``active_fire`` := the predicted cells (VIIRS detections in the last day, as in the data);
* ``fire_progression`` (trajectory models), when present: the detection windows shift one
  day older (``detected_3_24h`` := predicted cells, ``detected_24_48h`` := the previous
  ``detected_3_24h`` ...); ``hours_since_last/first_detection`` age by 24 h, are set to
  the middle of the newest window (13.5 h) where a cell is newly predicted, and are
  censored at the lookback; ``no_detection_in_lookback`` is recomputed.

Every other input stays as observed at ``as_of``: weather (HRRR leads only reach f24, so a
later day keeps the day-t forecast), GOES, fuels, terrain, optical, and any precomputed
feature (Prithvi / JEPA) of the day-t scene. Nothing issued after ``as_of`` enters, so the
rollout is a valid forecast; it is pessimistic about weather by construction.

The output for the horizon is, per cell, the highest probability over the steps: a cell is
predicted burnt within ``k`` days (at the base model's threshold) iff some step predicts it.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from wildfire.core.layers import Layer
from wildfire.core.prediction import ModelFamily, SpatialPrediction
from wildfire.core.scene import SceneInputs
from wildfire.modeling.interfaces import WildfireModel

DAY_H = 24.0
NEWEST_AGE_H = 13.5  # middle of the newest VIIRS window, [3, 24) h before as_of
DEFAULT_THRESHOLD = 0.5


def _replace(inputs: SceneInputs, layer: Layer, data: np.ndarray) -> SceneInputs:
    new = Layer(meta=layer.meta, data=data.astype(layer.data.dtype), valid=layer.valid)
    return SceneInputs(
        spec=inputs.spec,
        layers=MappingProxyType({**inputs.layers, layer.meta.name: new}),
        missing=inputs.missing,
    )


def advance_inputs(inputs: SceneInputs, burning: np.ndarray, step_h: float = DAY_H) -> SceneInputs:
    """Inputs one step later, with ``burning`` (H, W) bool as the newly detected fire."""
    out = inputs
    af = inputs.get("active_fire")
    if af is not None:
        out = _replace(out, af, burning[None].astype(af.data.dtype))
    fp = inputs.get("fire_progression")
    if fp is not None:
        names = [b.name for b in fp.meta.bands]
        d = fp.data.astype(np.float32).copy()
        win = [i for i, n in enumerate(names) if n.startswith("detected_")]
        # windows are ordered newest -> oldest: shift each one day older
        for dst, src in zip(win[::-1][:-1], win[::-1][1:], strict=True):
            d[dst] = d[src]
        d[win[0]] = burning
        lookback = float(names[win[-1]].split("_")[-1].rstrip("h"))
        detected = d[win].max(axis=0) > 0
        if "hours_since_last_detection" in names:
            i = names.index("hours_since_last_detection")
            d[i] = np.where(burning, NEWEST_AGE_H, np.minimum(d[i] + step_h, lookback))
        if "hours_since_first_detection" in names:
            i = names.index("hours_since_first_detection")
            was = (
                fp.data[names.index("no_detection_in_lookback")] == 0
                if ("no_detection_in_lookback" in names)
                else np.ones(burning.shape, bool)
            )
            d[i] = np.where(
                was, np.minimum(d[i] + step_h, lookback), np.where(burning, NEWEST_AGE_H, lookback)
            )
        if "no_detection_in_lookback" in names:
            d[names.index("no_detection_in_lookback")] = ~detected
        out = _replace(out, fp, d)
    return out


@dataclass
class RolloutModel:
    """Wraps a 24 h model; ``predict`` accepts any whole number of days."""

    base: WildfireModel
    step_h: float = DAY_H
    name_suffix: str = "-roll"

    @property
    def name(self) -> str:
        return f"{self.base.name}{self.name_suffix}"

    @property
    def version(self) -> str:
        return f"{self.base.version}-roll"

    @property
    def family(self) -> ModelFamily:
        return self.base.family

    def predict(self, inputs: SceneInputs, horizon_h: float) -> SpatialPrediction:
        steps = horizon_h / self.step_h
        if steps < 1 or steps != int(steps):
            raise ValueError(f"rollout needs a whole number of {self.step_h:g} h steps")
        x = inputs
        best: np.ndarray | None = None
        first: SpatialPrediction | None = None
        for k in range(int(steps)):
            p = self.base.predict(x, self.step_h)
            first = first or p
            thr = float(p.meta.params.get("decision_threshold", DEFAULT_THRESHOLD))
            vals = np.nan_to_num(p.values, nan=0.0)
            best = vals if best is None else np.maximum(best, vals)
            if k + 1 < steps:
                x = advance_inputs(x, vals >= thr, self.step_h)
        assert first is not None and best is not None
        valid = np.isfinite(first.values)
        meta = first.meta.model_copy(
            update={
                "model_name": self.name,
                "model_version": self.version,
                "horizon_h": horizon_h,
                "params": {
                    **first.meta.params,
                    "rollout_steps": int(steps),
                    "rollout_weather": "held at as_of",
                },
            }
        )
        return SpatialPrediction(meta=meta, values=np.where(valid, best, np.nan).astype(np.float32))
