"""YAML scene/ingestion configuration (validated; unknown keys are errors)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from wildfire.core.grid import GridSpec
from wildfire.core.layers import LayerName
from wildfire.core.scene import SceneId, SceneSpec
from wildfire.core.temporal import TemporalPolicy, UTCDatetime
from wildfire.data.derived import DerivedConfig

MAX_CONFIG_BYTES = 1_000_000


class SceneConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scene_id: SceneId
    fire_id: str = Field(min_length=1)
    as_of: UTCDatetime
    bbox: tuple[float, float, float, float]
    """WGS84 lon/lat (west, south, east, north)."""
    crs: str = "auto_utm"
    resolution_m: Annotated[float, Field(gt=0)]
    target_horizons_h: tuple[Annotated[float, Field(gt=0)], ...] = ()
    region: str | None = None
    ecosystem: str | None = None


class LayerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: LayerName
    provider: str
    required: bool = False
    params: dict[str, Any] = Field(default_factory=dict)


class IngestConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scene: SceneConfig
    temporal_policy: TemporalPolicy = TemporalPolicy()
    layers: list[LayerConfig] = Field(min_length=1)
    derived: list[DerivedConfig] = Field(default_factory=list)
    config_dir: Path = Path(".")

    @model_validator(mode="after")
    def _unique_names(self) -> IngestConfig:
        names = [lc.name for lc in self.layers]
        dupes = {n for n in names if names.count(n) > 1}
        if dupes:
            raise ValueError(f"duplicate layer names: {sorted(dupes)}")
        return self

    def scene_spec(self) -> SceneSpec:
        s = self.scene
        return SceneSpec(
            scene_id=s.scene_id,
            fire_id=s.fire_id,
            as_of=s.as_of,
            grid=GridSpec.from_bbox(s.bbox, s.crs, s.resolution_m),
            target_horizons_h=s.target_horizons_h,
            region=s.region,
            ecosystem=s.ecosystem,
            temporal_policy=self.temporal_policy,
        )


def load_config(path: str | Path) -> IngestConfig:
    path = Path(path)
    if path.stat().st_size > MAX_CONFIG_BYTES:
        raise ValueError(f"{path} is larger than {MAX_CONFIG_BYTES} bytes")
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    raw["config_dir"] = path.parent.resolve()
    return IngestConfig.model_validate(raw)
