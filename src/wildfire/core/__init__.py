"""Shared contracts used by ingestion, modeling, and evaluation."""

from wildfire.core.grid import GridSpec, utm_crs_for
from wildfire.core.layers import BandInfo, Layer, LayerMeta, LayerRole, ValueKind
from wildfire.core.prediction import (
    ModelFamily,
    PredictionKind,
    PredictionMeta,
    SpatialPrediction,
)
from wildfire.core.provenance import ProcessingStep, Provenance, SourceArtifact
from wildfire.core.scene import SceneInputs, SceneSpec, WildfireScene, future_fire_mask_name
from wildfire.core.temporal import (
    AvailabilityBasis,
    TemporalInfo,
    TemporalKind,
    TemporalLeakageError,
    TemporalPolicy,
)

__all__ = [
    "AvailabilityBasis",
    "BandInfo",
    "GridSpec",
    "Layer",
    "LayerMeta",
    "LayerRole",
    "ModelFamily",
    "PredictionKind",
    "PredictionMeta",
    "ProcessingStep",
    "Provenance",
    "SceneInputs",
    "SceneSpec",
    "SourceArtifact",
    "SpatialPrediction",
    "TemporalInfo",
    "TemporalKind",
    "TemporalLeakageError",
    "TemporalPolicy",
    "ValueKind",
    "WildfireScene",
    "future_fire_mask_name",
    "utm_crs_for",
]
