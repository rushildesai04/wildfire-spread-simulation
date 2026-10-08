#!/usr/bin/env python3
"""Standalone pyretechnics wrapper: run.py <bundle_dir> <output_tif>.

Executed by the isolated pyretechnics environment created by install.sh. It reads a
physics bundle (GeoTIFFs + bundle.json) written by ``wildfire.modeling.physics``, runs
pyretechnics' Eulerian level-set surface/crown fire spread, and writes
``arrival_time_h.tif`` (float32, hours after as_of, NaN = not reached) on the exact bundle
grid, plus ``pyretechnics_assumptions.json`` (every unit/scenario assumption) in the
bundle directory.

This module must NOT import the ``wildfire`` package; the main repo cannot import
pyretechnics (incompatible NumPy/Python pins). All pure translation lives in
``translate.py`` (importable from the main env for unit tests).

Verified against pyretechnics 2026.8.10:
  pyretechnics/eulerian_level_set.py::spread_fire_with_phi_field
  pyretechnics/space_time_cube.py::SpaceTimeCube
  pyretechnics/load_landfire.py::landfire_array_conversions
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pyretechnics.fuel_models as fm
import rasterio
from numpy.typing import NDArray
from pyretechnics.eulerian_level_set import SpreadState, spread_fire_with_phi_field
from pyretechnics.space_time_cube import SpaceTimeCube

# translate.py sits next to this file (pure helpers, importable from the main env too).
sys.path.insert(0, str(Path(__file__).resolve().parent))
import translate as tr


class WrapperError(RuntimeError):
    """Raised for any malformed bundle or unsatisfiable input contract."""


def _load_manifest(bundle_dir: Path) -> dict[str, Any]:
    manifest_path = bundle_dir / "bundle.json"
    if not manifest_path.is_file():
        raise WrapperError(f"missing bundle.json in {bundle_dir}")
    manifest: dict[str, Any] = json.loads(manifest_path.read_text())
    if manifest.get("fuel_model_system") != "scott_burgan_40":
        raise WrapperError(
            f"pyretechnics requires scott_burgan_40 fuel codes; "
            f"bundle uses {manifest.get('fuel_model_system')!r}"
        )
    return manifest


def _read_tif(bundle_dir: Path, filename: str) -> NDArray[np.float64]:
    """Read band 1 as float64 (nodata -> NaN) and convert to pyretechnics' SOUTH-UP layout.

    pyretechnics treats increasing row index as NORTH. Verified empirically 2026-10-08:
    with flat uniform fuel and wind FROM 270 deg the fire runs toward higher column indices
    (east, correct), and with wind FROM 180 deg it runs toward higher ROW indices, i.e.
    north only if rows increase northward. Bundle GeoTIFFs are north-up, so every input is
    flipped here and the arrival-time output is flipped back before writing (finding F-8).
    """
    with rasterio.open(bundle_dir / filename) as src:
        arr = src.read(1).astype(np.float64)
        nodata = src.nodata
    if nodata is not None and not np.isnan(nodata):
        arr = np.where(arr == nodata, np.nan, arr)
    return tr.to_south_up(arr)


def _input_file(manifest: dict[str, Any], key: str) -> str:
    inputs = manifest["inputs"]
    if key not in inputs:
        raise WrapperError(f"bundle is missing required input '{key}'")
    return str(inputs[key]["file"])


def _find_by_source_band(
    manifest: dict[str, Any], source_band: str, source_layer: str | None = None
) -> str:
    """Locate a bundle input file by its originating scene band (and optional layer)."""
    for entry in manifest["inputs"].values():
        if entry.get("source_band") == source_band and (
            source_layer is None or entry.get("source_layer") == source_layer
        ):
            return str(entry["file"])
    layer_note = f" (layer {source_layer})" if source_layer else ""
    raise WrapperError(f"bundle has no input with source band '{source_band}'{layer_note}")


def _weather_files_by_band(manifest: dict[str, Any]) -> dict[str, str]:
    """Map every exported weather band name -> file (keys like 'wind_speed_f03')."""
    weather_layer = (manifest.get("weather") or {}).get("layer")
    out: dict[str, str] = {}
    for entry in manifest["inputs"].values():
        if weather_layer is not None and entry.get("source_layer") == weather_layer:
            out[str(entry["source_band"])] = str(entry["file"])
    return out


def _build_weather_stack(
    bundle_dir: Path,
    files_by_band: dict[str, str],
    stem: str,
    lead_hours: list[int],
    convert: Any,
) -> NDArray[np.float32]:
    """Stack per-lead 2D weather fields into a (T, H, W) float32 cube and convert units."""
    bands = []
    for lead in lead_hours:
        band_name = f"{stem}{lead:02d}"
        if band_name not in files_by_band:
            raise WrapperError(f"weather band '{band_name}' not found in bundle")
        bands.append(convert(_read_tif(bundle_dir, files_by_band[band_name])))
    return np.stack(bands, axis=0).astype(np.float32)


def _constant_cube(cube_shape: tuple[int, int, int], value: float) -> SpaceTimeCube:
    return SpaceTimeCube(cube_shape, float(value))


def _spatial_cube(cube_shape: tuple[int, int, int], arr: NDArray[np.float32]) -> SpaceTimeCube:
    return SpaceTimeCube(cube_shape, np.ascontiguousarray(arr, dtype=np.float32))


def run(bundle_dir: Path, output_tif: Path) -> dict[str, Any]:
    manifest = _load_manifest(bundle_dir)
    horizon_h = float(manifest["horizon_h"])

    # --- terrain, fuel, canopy (static over the horizon) -----------------------------
    slope = tr.slope_deg_to_ratio(_read_tif(bundle_dir, _input_file(manifest, "slope")))
    aspect = tr.aspect_cw_from_north(_read_tif(bundle_dir, _input_file(manifest, "aspect")))

    valid_codes = frozenset(int(c) for c in fm.list_fuel_model_numbers())
    fuel_raw = _read_tif(bundle_dir, _input_file(manifest, "fuel_model"))
    fuel_int = np.where(np.isfinite(fuel_raw), fuel_raw, tr.NONBURNABLE_FUEL_MODEL).astype(np.int32)
    fuel_model = tr.sanitize_fuel_model(fuel_int, valid_codes).astype(np.float32)

    cover = tr.canopy_cover_pct_to_fraction(
        _read_tif(bundle_dir, _find_by_source_band(manifest, "canopy_cover"))
    )
    height = tr.nonneg_meters(
        _read_tif(bundle_dir, _find_by_source_band(manifest, "canopy_height"))
    )
    base_height = tr.nonneg_meters(
        _read_tif(bundle_dir, _find_by_source_band(manifest, "canopy_base_height"))
    )
    bulk_density = tr.nonneg_meters(
        _read_tif(bundle_dir, _find_by_source_band(manifest, "canopy_bulk_density"))
    )

    rows, cols = slope.shape
    for name, arr in (
        ("aspect", aspect),
        ("fuel_model", fuel_model),
        ("canopy_cover", cover),
        ("canopy_height", height),
        ("canopy_base_height", base_height),
        ("canopy_bulk_density", bulk_density),
    ):
        if arr.shape != (rows, cols):
            raise WrapperError(f"input '{name}' shape {arr.shape} != grid {(rows, cols)}")

    # --- fuel moisture ----------------------------------------------------------------
    scenario = tr.MoistureScenario()
    try:
        fm100_file = _find_by_source_band(manifest, "fm100_dminus1", "weather_daily")
        dead_100hr = tr.moisture_pct_to_ratio(
            _read_tif(bundle_dir, fm100_file), scenario.dead_100hr_fallback
        )
        fm100_source = "gridMET fm100_dminus1"
    except WrapperError:
        dead_100hr = np.full((rows, cols), scenario.dead_100hr_fallback, dtype=np.float32)
        fm100_source = f"fallback {scenario.dead_100hr_fallback}"

    # --- weather leads (time-varying) -------------------------------------------------
    weather_files = _weather_files_by_band(manifest)
    lead_hours = tr.parse_weather_lead_hours(list(weather_files), "wind_speed_f")
    if not lead_hours:
        raise WrapperError("bundle weather layer has no wind_speed_fNN bands")
    timing = tr.plan_timing(horizon_h, lead_hours)
    cube_shape: tuple[int, int, int] = (timing.n_bands, rows, cols)

    wind_speed = tr.pad_time_bands(
        _build_weather_stack(
            bundle_dir, weather_files, "wind_speed_f", lead_hours, tr.wind_mps_to_kmph
        ),
        timing.n_bands,
    )
    upwind = tr.pad_time_bands(
        _build_weather_stack(
            bundle_dir,
            weather_files,
            "wind_from_direction_f",
            lead_hours,
            tr.wind_from_direction_to_upwind,
        ),
        timing.n_bands,
    )

    # --- assemble space-time cubes ----------------------------------------------------
    space_time_cubes: dict[str, SpaceTimeCube] = {
        "slope": _spatial_cube(cube_shape, slope),
        "aspect": _spatial_cube(cube_shape, aspect),
        "fuel_model": _spatial_cube(cube_shape, fuel_model),
        "canopy_cover": _spatial_cube(cube_shape, cover),
        "canopy_height": _spatial_cube(cube_shape, height),
        "canopy_base_height": _spatial_cube(cube_shape, base_height),
        "canopy_bulk_density": _spatial_cube(cube_shape, bulk_density),
        "wind_speed_10m": _spatial_cube(cube_shape, wind_speed),
        "upwind_direction": _spatial_cube(cube_shape, upwind),
        "fuel_moisture_dead_1hr": _constant_cube(cube_shape, scenario.dead_1hr),
        "fuel_moisture_dead_10hr": _constant_cube(cube_shape, scenario.dead_10hr),
        "fuel_moisture_dead_100hr": _spatial_cube(cube_shape, dead_100hr),
        "fuel_moisture_live_herbaceous": _constant_cube(cube_shape, scenario.live_herbaceous),
        "fuel_moisture_live_woody": _constant_cube(cube_shape, scenario.live_woody),
        "foliar_moisture": _constant_cube(cube_shape, scenario.foliar),
    }

    # --- ignition ---------------------------------------------------------------------
    ignition_file = _input_file(manifest, "ignition")
    active_fire = _read_tif(bundle_dir, ignition_file)
    ignition_matrix = tr.ignition_phi_matrix(np.nan_to_num(active_fire, nan=0.0))
    if not np.any(ignition_matrix < 0.0):
        raise WrapperError("no ignition cells (active_fire == 1) in bundle")

    with rasterio.open(bundle_dir / ignition_file) as src:
        profile = src.profile
        transform = src.transform
    cell_width = float(abs(transform.a))
    cell_height = float(abs(transform.e))
    cube_resolution = (timing.band_duration_min, cell_height, cell_width)

    spread_state = SpreadState(cube_shape).ignite_cells(
        (0, 0), np.ascontiguousarray(ignition_matrix, dtype=np.float32)
    )

    # --- run the level-set spread -----------------------------------------------------
    result = spread_fire_with_phi_field(
        space_time_cubes,
        spread_state,
        cube_resolution=cube_resolution,
        start_time=0.0,
        max_duration=timing.max_duration_min,
    )
    final_state: SpreadState = result["spread_state"]
    # time_of_arrival is a private Cython buffer; get_full_matrices exposes it as ndarray.
    toa_min = np.asarray(
        final_state.get_full_matrices(["time_of_arrival"])["time_of_arrival"], dtype=np.float64
    )

    # Cells reached after the horizon are "not reached" within the prediction window.
    toa_min = np.where(toa_min > timing.max_duration_min, np.nan, toa_min)
    arrival_h = tr.to_north_up(tr.time_of_arrival_min_to_hours(toa_min))

    # --- write output on the exact bundle grid ----------------------------------------
    profile.update(count=1, dtype="float32", nodata=float("nan"), compress="deflate")
    output_tif.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(output_tif, "w", **profile) as dst:
        dst.write(arrival_h.astype(np.float32)[None])
        dst.set_band_description(1, "arrival_time_h")

    reached = int(np.count_nonzero(np.isfinite(arrival_h)))
    assumptions = {
        "simulator": "pyretechnics",
        "version": _pyretechnics_version(),
        "method": "eulerian level-set surface+crown spread (spread_fire_with_phi_field)",
        "horizon_h": horizon_h,
        "cube_resolution_min_m_m": list(cube_resolution),
        "temporal": {
            "band_duration_min": timing.band_duration_min,
            "n_bands": timing.n_bands,
            "forecast_lead_hours": timing.lead_hours,
            "note": (
                "HRRR leads applied piecewise-constant per band; last lead held constant "
                "if it ends before the horizon."
            ),
        },
        "unit_conversions": {
            "slope": "degrees -> rise/run (tan)",
            "aspect": "degrees CW from grid north (unchanged; ~= true north under UTM)",
            "canopy_cover": "percent -> fraction",
            "canopy_height/base_height": "metres (unchanged)",
            "canopy_bulk_density": "kg/m^3 (unchanged)",
            "wind_speed_10m": "m/s -> km/hr; pyretechnics reduces 10m->midflame internally",
            "upwind_direction": "wind_from_direction degrees CW from north (unchanged)",
            "fuel_moisture": "percent -> ratio kg/kg",
        },
        "moisture_scenario": scenario.as_dict(),
        "dead_100hr_source": fm100_source,
        "fuel_model": {
            "system": "scott_burgan_40",
            "nonburnable_fallback_code": tr.NONBURNABLE_FUEL_MODEL,
            "note": "codes absent from pyretechnics fuel table (incl. nodata) -> NB1",
        },
        "spotting": "disabled (no temperature cube / spot_config)",
        "grid_orientation": "north-up arrays fed directly, matching pyretechnics load_landfire",
        "results": {
            "stop_condition": result.get("stop_condition"),
            "stop_time_min": result.get("stop_time"),
            "cells_reached_within_horizon": reached,
            "grid_cells": rows * cols,
        },
    }
    (bundle_dir / "pyretechnics_assumptions.json").write_text(json.dumps(assumptions, indent=2))
    return assumptions


def _pyretechnics_version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("pyretechnics")
    except PackageNotFoundError:
        return "unknown"


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(f"usage: {argv[0]} <bundle_dir> <output_tif>", file=sys.stderr)
        return 2
    bundle_dir = Path(argv[1])
    output_tif = Path(argv[2])
    if not bundle_dir.is_dir():
        print(f"bundle dir not found: {bundle_dir}", file=sys.stderr)
        return 2
    try:
        summary = run(bundle_dir, output_tif)
    except WrapperError as exc:
        print(f"pyretechnics wrapper: {exc}", file=sys.stderr)
        return 1
    print(
        "pyretechnics done: "
        f"{summary['results']['cells_reached_within_horizon']} / "
        f"{summary['results']['grid_cells']} cells reached; "
        f"stop={summary['results']['stop_condition']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
