"""Build many scenes (fires x reference times) from one ingestion template.

Config (YAML)::

    dataset: {name: sierra_2021}
    template: ../configs/example_scene.yaml   # an ingest config; its scene block supplies
                                              # crs, resolution_m, target_horizons_h defaults
    fires:
      - fire_id: caldor_2021
        region: sierra_nevada_ca
        ecosystem: mixed_conifer
        bbox: [-120.20, 38.70, -120.10, 38.80]
        as_of:
          start: "2021-08-20T00:00:00Z"
          end:   "2021-08-30T00:00:00Z"
          step_hours: 24
        # or: as_of_list: ["2021-08-25T00:00:00Z", ...]

Scene IDs are ``<fire_id>__<YYYYMMDDTHHMMZ>``. Existing scenes are reused (resume after an
interruption) unless ``--overwrite``. A scene that fails is recorded with its error and the
build continues (``--strict`` stops instead), so one bad day cannot sink a long run.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Annotated, Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from wildfire.core.dataset import DatasetEntry, append_entries, read_index
from wildfire.core.io import load_scene
from wildfire.core.paths import DataPaths
from wildfire.core.scene import WildfireScene
from wildfire.core.temporal import UTCDatetime
from wildfire.data.config import MAX_CONFIG_BYTES, IngestConfig
from wildfire.data.http import HttpClient
from wildfire.data.pipeline import ingest

log = logging.getLogger(__name__)

MAX_SCENES = 5000
FireId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,80}$")]


class TimeRange(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start: UTCDatetime
    end: UTCDatetime
    step_hours: Annotated[float, Field(gt=0)]

    def times(self) -> list[datetime]:
        if self.end < self.start:
            raise ValueError("as_of.end precedes as_of.start")
        out, t = [], self.start
        while t <= self.end:
            out.append(t)
            t += timedelta(hours=self.step_hours)
            if len(out) > MAX_SCENES:
                raise ValueError(f"more than {MAX_SCENES} reference times")
        return out


class FireSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fire_id: FireId
    bbox: tuple[float, float, float, float]
    region: str | None = None
    ecosystem: str | None = None
    as_of: TimeRange | None = None
    as_of_list: list[UTCDatetime] | None = None

    @model_validator(mode="after")
    def _one_time_source(self) -> FireSpec:
        if (self.as_of is None) == (self.as_of_list is None):
            raise ValueError(f"{self.fire_id}: give exactly one of as_of / as_of_list")
        return self

    def times(self) -> list[datetime]:
        return self.as_of.times() if self.as_of else sorted(self.as_of_list or [])


class DatasetMeta(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,80}$")]


class DatasetConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset: DatasetMeta
    template: Path
    fires: list[FireSpec] = Field(min_length=1)
    catalog: dict[str, Any] | None = Field(default=None, alias="_catalog")
    """Selection metadata written by `fire-catalog` (kept for provenance; unused by the build)."""


def scene_id_for(fire_id: str, as_of: datetime) -> str:
    return f"{fire_id}__{as_of:%Y%m%dT%H%MZ}"


def load_dataset_config(path: Path) -> tuple[DatasetConfig, dict[str, Any], Path]:
    """Return (dataset config, raw template mapping, template directory)."""
    path = Path(path)
    if path.stat().st_size > MAX_CONFIG_BYTES:
        raise ValueError(f"{path} too large")
    cfg = DatasetConfig.model_validate(yaml.safe_load(path.read_text()))
    tpath = (path.parent / cfg.template).resolve()
    template = yaml.safe_load(tpath.read_text())
    if not isinstance(template, dict) or "scene" not in template:
        raise ValueError(f"{tpath}: not an ingest config")
    return cfg, template, tpath.parent


def _ingest_config(
    template: dict[str, Any], tdir: Path, fire: FireSpec, t: datetime
) -> IngestConfig:
    raw = {**template, "scene": dict(template["scene"]), "config_dir": tdir}
    raw["scene"].update(
        scene_id=scene_id_for(fire.fire_id, t),
        fire_id=fire.fire_id,
        bbox=list(fire.bbox),
        as_of=t,
        region=fire.region,
        ecosystem=fire.ecosystem,
    )
    return IngestConfig.model_validate(raw)


def _entry(scene: WildfireScene, scene_dir: Path, paths: DataPaths) -> DatasetEntry:
    s = scene.spec
    return DatasetEntry(
        scene_id=s.scene_id,
        fire_id=s.fire_id,
        as_of=s.as_of,
        region=s.region,
        ecosystem=s.ecosystem,
        lonlat_bounds=s.grid.lonlat_bounds(),
        scene_dir=scene_dir.relative_to(paths.root).as_posix(),
        status="ok",
        layers=tuple(scene.layers),
        missing=tuple(scene.missing),
        target_horizons_h=s.target_horizons_h,
    )


def build_dataset(
    config_path: Path,
    paths: DataPaths,
    overwrite: bool = False,
    strict: bool = False,
    http: HttpClient | None = None,
) -> Path:
    cfg, template, tdir = load_dataset_config(config_path)
    index = paths.datasets / cfg.dataset.name / "index.jsonl"
    done = {e.scene_id for e in read_index(index)} if index.exists() and not overwrite else set()
    jobs = [(f, t) for f in cfg.fires for t in f.times()]
    if len(jobs) > MAX_SCENES:
        raise ValueError(f"{len(jobs)} scenes exceeds MAX_SCENES={MAX_SCENES}")
    log.info("dataset %s: %d scene(s), %d already built", cfg.dataset.name, len(jobs), len(done))
    client = http or HttpClient()
    try:
        for n, (fire, t) in enumerate(jobs, start=1):
            sid = scene_id_for(fire.fire_id, t)
            scene_dir = paths.scenes / sid
            if sid in done and scene_dir.exists():
                log.info("[%d/%d] %s: already built", n, len(jobs), sid)
                continue
            log.info("[%d/%d] %s", n, len(jobs), sid)
            try:
                ic = _ingest_config(template, tdir, fire, t)
                out = ingest(ic, paths, http=client, overwrite=True)
                entry = _entry(load_scene(out), out, paths)
            except Exception as exc:  # recorded per scene; re-raised under --strict
                if strict:
                    raise
                log.error("%s FAILED: %s: %s", sid, type(exc).__name__, exc)
                entry = DatasetEntry(
                    scene_id=sid,
                    fire_id=fire.fire_id,
                    as_of=t,
                    region=fire.region,
                    ecosystem=fire.ecosystem,
                    lonlat_bounds=fire.bbox,
                    scene_dir=(paths.scenes / sid).relative_to(paths.root).as_posix(),
                    status="failed",
                    error=f"{type(exc).__name__}: {exc}"[:2000],
                )
            append_entries(index, [entry])
    finally:
        if http is None:
            client.close()
    ok = read_index(index)
    log.info("dataset %s: %d scene(s) ok -> %s", cfg.dataset.name, len(ok), index)
    return index
