"""Reference baselines. These are NOT research models; they exist to (a) verify the
pipeline end to end and (b) give every experiment a floor that a learned model must beat.

``PersistenceBaseline`` predicts that the cells burning now (current active-fire mask)
are the cells burning over the horizon, optionally dilated by a fixed distance. It uses
no learned parameters and no information beyond the current fire mask.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from wildfire.core.layers import ValueKind
from wildfire.core.prediction import ModelFamily, PredictionKind, PredictionMeta, SpatialPrediction
from wildfire.core.scene import SceneInputs
from wildfire.modeling.interfaces import check_required_inputs


def dilate_disk(mask: np.ndarray, radius_px: int) -> np.ndarray:
    """Binary dilation with a disk structuring element (no SciPy dependency)."""
    if radius_px <= 0:
        return mask.copy()
    h, w = mask.shape
    padded = np.pad(mask, radius_px)
    out = np.zeros_like(mask)
    for dy in range(-radius_px, radius_px + 1):
        for dx in range(-radius_px, radius_px + 1):
            if dx * dx + dy * dy <= radius_px * radius_px:
                out |= padded[
                    radius_px + dy : radius_px + dy + h, radius_px + dx : radius_px + dx + w
                ]
    return out


@dataclass(frozen=True)
class PersistenceBaseline:
    fire_layer: str = "active_fire"
    buffer_m: float = 0.0
    name: str = "persistence"
    version: str = "1"
    family: ModelFamily = ModelFamily.BASELINE

    def __post_init__(self) -> None:
        # The model's name must equal the model_name on its predictions (file names, records).
        if self.buffer_m and self.name == "persistence":
            object.__setattr__(self, "name", f"persistence_buf{self.buffer_m:g}m")

    def predict(self, inputs: SceneInputs, horizon_h: float) -> SpatialPrediction:
        check_required_inputs(inputs, (self.fire_layer,))
        layer = inputs.layers[self.fire_layer]
        if layer.meta.value_kind is not ValueKind.MASK:
            raise TypeError(f"{self.fire_layer} must be a mask layer")
        grid = inputs.spec.grid
        burning = layer.data[0].astype(bool)
        radius_px = round(self.buffer_m / grid.resolution_m)
        pred = dilate_disk(burning, radius_px).astype(np.float32)
        pred[~layer.valid[0]] = np.nan
        return SpatialPrediction(
            meta=PredictionMeta(
                scene_id=inputs.spec.scene_id,
                fire_id=inputs.spec.fire_id,
                as_of=inputs.spec.as_of,
                horizon_h=horizon_h,
                kind=PredictionKind.BINARY,
                model_name=self.name,
                model_version=self.version,
                model_family=self.family,
                grid=grid,
                inputs_used=(self.fire_layer,),
                params={"buffer_m": self.buffer_m, "radius_px": radius_px},
            ),
            values=pred,
        )
