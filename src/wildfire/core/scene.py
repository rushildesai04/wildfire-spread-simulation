"""The canonical WildfireScene: the state of a gridded area around a fire at ``as_of``.

Design rules:

* One grid per scene (``SceneSpec.grid``); every layer is already aligned to it.
* Layers are either INPUTS (admissible at as_of) or TARGETS (strictly after as_of).
  Validation runs on construction *and* on load, so a hand-edited manifest cannot
  smuggle future data into the inputs.
* Models receive ``SceneInputs`` (``scene.inputs()``), which has no reference to targets.
  This makes "the model looked at the label" a type error rather than a code-review item.
* Missing modalities are explicit (``missing``), never silently zero-filled.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from types import MappingProxyType
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from wildfire.core.grid import GridSpec
from wildfire.core.layers import Layer, LayerRole
from wildfire.core.temporal import (
    TemporalPolicy,
    UTCDatetime,
    check_input_layer,
    check_target_layer,
)

SceneId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,127}$")]

SCENE_SCHEMA_VERSION = 1


def future_fire_mask_name(horizon_h: float) -> str:
    """Conventional name of the observed future fire mask target for a horizon."""
    return f"fire_mask_future_{horizon_h:g}h".replace(".", "p")


class SceneSpec(BaseModel):
    """Everything that defines a scene request, independent of which data was found."""

    model_config = ConfigDict(frozen=True)

    scene_id: SceneId
    fire_id: str = Field(min_length=1)
    as_of: UTCDatetime
    grid: GridSpec
    target_horizons_h: tuple[float, ...] = ()
    region: str | None = None
    ecosystem: str | None = None
    temporal_policy: TemporalPolicy = TemporalPolicy()

    @property
    def year(self) -> int:
        return self.as_of.year

    def horizon_end(self, horizon_h: float) -> datetime:
        return self.as_of + timedelta(hours=horizon_h)


def _validate_layers(spec: SceneSpec, layers: Mapping[str, Layer]) -> dict[str, Layer]:
    """Check grid conformance and temporal admissibility; return layers with added flags."""
    out: dict[str, Layer] = {}
    for key, layer in layers.items():
        m = layer.meta
        if key != m.name:
            raise ValueError(f"layer key '{key}' != layer name '{m.name}'")
        if layer.shape != spec.grid.shape:
            raise ValueError(f"layer '{m.name}' shape {layer.shape} != grid {spec.grid.shape}")
        if m.role is LayerRole.INPUT:
            flags = check_input_layer(m.name, m.temporal, spec.as_of, spec.temporal_policy)
            if flags:
                layer = Layer(meta=m.with_flags(*flags), data=layer.data, valid=layer.valid)
        else:
            check_target_layer(m.name, m.temporal, spec.as_of)
        out[key] = layer
    return out


@dataclass(frozen=True)
class SceneInputs:
    """Model-facing view: spec + input layers only. Contains no target data."""

    spec: SceneSpec
    layers: Mapping[str, Layer]
    missing: Mapping[str, str]

    def get(self, name: str) -> Layer | None:
        return self.layers.get(name)


@dataclass(frozen=True)
class WildfireScene:
    spec: SceneSpec
    layers: Mapping[str, Layer]
    missing: Mapping[str, str] = field(default_factory=dict)
    """Requested layer name -> reason it is absent (e.g. 'no cloud-free acquisition')."""

    def __post_init__(self) -> None:
        validated = _validate_layers(self.spec, self.layers)
        overlap = set(validated) & set(self.missing)
        if overlap:
            raise ValueError(f"layers both present and missing: {sorted(overlap)}")
        object.__setattr__(self, "layers", MappingProxyType(validated))
        object.__setattr__(self, "missing", MappingProxyType(dict(self.missing)))

    def inputs(self) -> SceneInputs:
        return SceneInputs(
            spec=self.spec,
            layers=MappingProxyType(
                {k: v for k, v in self.layers.items() if v.meta.role is LayerRole.INPUT}
            ),
            missing=self.missing,
        )

    def targets(self) -> Mapping[str, Layer]:
        return MappingProxyType(
            {k: v for k, v in self.layers.items() if v.meta.role is LayerRole.TARGET}
        )

    def target_for_horizon(self, horizon_h: float, name: str | None = None) -> Layer:
        """Return the target layer for a horizon, verifying its window matches exactly."""
        layer_name = name or future_fire_mask_name(horizon_h)
        layer = self.targets().get(layer_name)
        if layer is None:
            raise KeyError(f"scene {self.spec.scene_id} has no target '{layer_name}'")
        expected_end = self.spec.horizon_end(horizon_h)
        if layer.meta.temporal.valid_end != expected_end:
            raise ValueError(
                f"target '{layer_name}' ends {layer.meta.temporal.valid_end}, "
                f"expected as_of + {horizon_h}h = {expected_end}"
            )
        return layer
