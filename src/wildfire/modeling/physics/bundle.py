"""Simulator-agnostic physics input bundle.

Fire-spread simulators (FARSITE/FlamMap, ELMFIRE, pyretechnics, ...) consume roughly the
same gridded inputs: terrain, a fuel-model raster in a named system, canopy fuels,
weather over the forecast window, fuel moisture, and an ignition. ``export_bundle`` writes
those from ``SceneInputs`` onto the scene grid as GeoTIFFs plus ``bundle.json`` describing
units, fuel-model system, forecast lead times and the source provenance, so an adapter for
any simulator only has to translate this one format.

Admissibility: everything comes from ``SceneInputs`` (already as-of validated). In
addition, weather must be a FORECAST issued <= as_of unless ``allow_non_forecast_weather``
is set, because driving the simulator with observed/reanalysis weather over the horizon
uses future information that a forecaster would not have had. That choice is recorded.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict

from wildfire.core.io import write_geotiff
from wildfire.core.layers import CATEGORICAL_NODATA, Layer, ValueKind
from wildfire.core.provenance import sha256_file
from wildfire.core.scene import SceneInputs
from wildfire.core.temporal import TemporalKind

BUNDLE_VERSION = 1


class BandRef(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    layer: str
    band: str


class PhysicsInputMap(BaseModel):
    """Where each simulator input comes from in the scene. Unset optional inputs are omitted."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    elevation: BandRef = BandRef(layer="elevation", band="elevation")
    slope: BandRef = BandRef(layer="slope", band="slope")
    aspect: BandRef = BandRef(layer="aspect", band="aspect")
    fuel_model: BandRef = BandRef(layer="fuels", band="fbfm40")
    fuel_model_system: str = "scott_burgan_40"
    ignition: BandRef = BandRef(layer="active_fire", band="active_fire")
    canopy: tuple[BandRef, ...] = ()
    weather_layer: str | None = "weather"
    """All bands of this layer are exported (e.g. HRRR u10/v10/t2m/rh2m per lead)."""
    moisture: tuple[BandRef, ...] = ()
    allow_non_forecast_weather: bool = False


class BundleError(ValueError):
    pass


@dataclass(frozen=True)
class Bundle:
    path: Path
    manifest: dict[str, object]


def _band(inputs: SceneInputs, ref: BandRef) -> tuple[Layer, int]:
    layer = inputs.get(ref.layer)
    if layer is None:
        reason = inputs.missing.get(ref.layer, "not in scene")
        raise BundleError(f"physics input layer '{ref.layer}' unavailable: {reason}")
    names = [b.name for b in layer.meta.bands]
    if ref.band not in names:
        raise BundleError(f"layer '{ref.layer}' has no band '{ref.band}' (has {names})")
    return layer, names.index(ref.band)


def export_bundle(
    inputs: SceneInputs, horizon_h: float, out_dir: Path, m: PhysicsInputMap
) -> Bundle:
    grid = inputs.spec.grid
    out_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, dict[str, object]] = {}

    def put(key: str, layer: Layer, idx: int) -> None:
        kind = layer.meta.value_kind
        data = layer.data[idx].copy()
        valid = layer.valid[idx]
        if kind is ValueKind.CONTINUOUS:
            arr, nodata = np.where(valid, data, np.nan).astype(np.float32), float("nan")
        elif kind is ValueKind.CATEGORICAL:
            arr, nodata = (
                np.where(valid, data, CATEGORICAL_NODATA).astype(np.int32),
                CATEGORICAL_NODATA,
            )
        else:
            arr, nodata = np.where(valid, data, 255).astype(np.uint8), 255
        path = out_dir / f"{key}.tif"
        write_geotiff(path, arr[None], grid, nodata, [key])
        band = layer.meta.bands[idx]
        files[key] = {
            "file": path.name,
            "sha256": sha256_file(path),
            "units": band.units,
            "value_kind": kind.value,
            "nodata": "nan" if isinstance(nodata, float) else nodata,
            "source_layer": layer.meta.name,
            "source_band": band.name,
            "quality_flags": list(layer.meta.quality_flags),
        }

    for key, ref in (
        ("elevation", m.elevation),
        ("slope", m.slope),
        ("aspect", m.aspect),
        ("fuel_model", m.fuel_model),
        ("ignition", m.ignition),
    ):
        put(key, *_band(inputs, ref))
    ign, ign_i = _band(inputs, m.ignition)
    if not ign.data[ign_i][ign.valid[ign_i]].any():
        raise BundleError("ignition mask is empty: nothing to spread from")
    for ref in (*m.canopy, *m.moisture):
        put(f"{ref.layer}__{ref.band}", *_band(inputs, ref))

    weather: dict[str, object] | None = None
    if m.weather_layer is not None:
        wl = inputs.get(m.weather_layer)
        if wl is None:
            raise BundleError(
                f"weather layer '{m.weather_layer}' unavailable: "
                f"{inputs.missing.get(m.weather_layer, 'not in scene')}"
            )
        t = wl.meta.temporal
        if t.kind is not TemporalKind.FORECAST and not m.allow_non_forecast_weather:
            raise BundleError(
                f"weather layer '{wl.meta.name}' is {t.kind.value}, "
                "not a forecast issued <= as_of; "
                "set allow_non_forecast_weather to run an oracle-weather experiment"
            )
        for i, b in enumerate(wl.meta.bands):
            put(f"weather__{b.name}", wl, i)
        weather = {
            "layer": wl.meta.name,
            "kind": t.kind.value,
            "issued_at": t.issued_at.isoformat() if t.issued_at else None,
            "valid_start": t.valid_start.isoformat() if t.valid_start else None,
            "valid_end": t.valid_end.isoformat() if t.valid_end else None,
            "oracle_weather": t.kind is not TemporalKind.FORECAST,
        }

    manifest: dict[str, object] = {
        "bundle_version": BUNDLE_VERSION,
        "scene_id": inputs.spec.scene_id,
        "fire_id": inputs.spec.fire_id,
        "as_of": inputs.spec.as_of.isoformat(),
        "horizon_h": horizon_h,
        "grid": inputs.spec.grid.model_dump(mode="json"),
        "fuel_model_system": m.fuel_model_system,
        "inputs": files,
        "weather": weather,
        "output_contract": {
            "file": "arrival_time_h.tif",
            "meaning": "hours after as_of at which fire first arrives; NaN = not reached",
            "grid": "identical to the bundle grid",
        },
    }
    (out_dir / "bundle.json").write_text(json.dumps(manifest, indent=2))
    return Bundle(out_dir, manifest)
