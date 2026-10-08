"""Prediction contract shared by learned, physics, and hybrid models."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from wildfire.core.grid import GridSpec
from wildfire.core.temporal import UTCDatetime


class ModelFamily(StrEnum):
    BASELINE = "baseline"
    LEARNED = "learned"
    PHYSICS = "physics"
    HYBRID = "hybrid"


class PredictionKind(StrEnum):
    PROBABILITY = "probability"  # P(cell burns within (as_of, as_of + horizon]) in [0, 1]
    BINARY = "binary"  # hard {0, 1} burn prediction


class PredictionMeta(BaseModel):
    model_config = ConfigDict(frozen=True, protected_namespaces=())

    scene_id: str
    fire_id: str
    as_of: UTCDatetime
    horizon_h: float = Field(gt=0)
    kind: PredictionKind
    model_name: str
    model_version: str
    model_family: ModelFamily
    grid: GridSpec
    inputs_used: tuple[str, ...]
    """Input layer names the model consumed (for ablation bookkeeping)."""
    params: dict[str, Any] = Field(default_factory=dict)

    @property
    def valid_end(self) -> datetime:
        return self.as_of + timedelta(hours=self.horizon_h)


@dataclass(frozen=True)
class SpatialPrediction:
    """``values`` is (H, W) float32 on ``meta.grid``; NaN = no prediction for that cell."""

    meta: PredictionMeta
    values: np.ndarray

    def __post_init__(self) -> None:
        if self.values.shape != self.meta.grid.shape:
            raise ValueError(f"prediction shape {self.values.shape} != grid {self.meta.grid.shape}")
        if self.values.dtype != np.float32:
            raise ValueError("prediction values must be float32")
        finite = self.values[np.isfinite(self.values)]
        if finite.size and (finite.min() < 0.0 or finite.max() > 1.0):
            raise ValueError("prediction values must lie in [0, 1]")
        if self.meta.kind is PredictionKind.BINARY and not np.all(np.isin(finite, (0.0, 1.0))):
            raise ValueError("binary predictions must be 0/1")
