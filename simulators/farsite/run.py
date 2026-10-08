#!/usr/bin/env python3
"""Standalone FARSITE wrapper: run.py <bundle_dir> <output_tif>.

Reads a physics bundle (GeoTIFFs + bundle.json written by ``wildfire.modeling.physics``),
translates it into FARSITE command-line inputs (an LCP landscape file, an ASCII inputs file
with an inline fuel-moisture block and an area-mean RAWS weather stream, and a polygon
ignition shapefile), runs the locally built command-line FARSITE (``TestFARSITE``) as a
subprocess with NO shell, then converts FARSITE's ``*_ArrivalTime.asc`` output into
``arrival_time_h.tif`` (float32, hours after as_of, NaN = not reached) on the exact bundle
grid. It also writes ``farsite_assumptions.json`` (every unit/scenario assumption) next to
the bundle.

This module must NOT import the ``wildfire`` package (install.sh builds an unrelated C++
binary; the wrapper only needs rasterio/numpy/pyproj). All pure translation and binary
file layout lives in ``translate.py`` (importable from the main env for unit tests).

FARSITE source provenance and every verified format fact are documented in translate.py
and README.md.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from numpy.typing import NDArray
from rasterio import features
from rasterio.transform import Affine

sys.path.insert(0, str(Path(__file__).resolve().parent))
import translate as tr

DEFAULT_TIMEOUT_S = float(os.environ.get("WILDFIRE_FARSITE_TIMEOUT_S", "3600"))
WEATHER_LEAD_PREFIX = "wind_speed_f"
# HRRR cloud cover is not in the bundle; a mild constant is used (affects only solar
# pre-heating, not the explicit fuel moisture we pass). Documented in the sidecar.
CLOUD_COVER_DEFAULT_PCT = 25


class WrapperError(RuntimeError):
    """Raised for any malformed bundle or unsatisfiable input contract."""


def _farsite_binary() -> Path:
    override = os.environ.get("WILDFIRE_FARSITE_BIN")
    if override:
        p = Path(override)
        if not p.is_file():
            raise WrapperError(f"WILDFIRE_FARSITE_BIN is not a file: {p}")
        return p
    p = Path(__file__).resolve().parent / "build" / "TestFARSITE"
    if not p.is_file():
        raise WrapperError(
            f"FARSITE binary not found at {p}; run simulators/farsite/install.sh "
            "(or set WILDFIRE_FARSITE_BIN)"
        )
    return p


def _load_manifest(bundle_dir: Path) -> dict[str, Any]:
    manifest_path = bundle_dir / "bundle.json"
    if not manifest_path.is_file():
        raise WrapperError(f"missing bundle.json in {bundle_dir}")
    manifest: dict[str, Any] = json.loads(manifest_path.read_text())
    if manifest.get("fuel_model_system") != "scott_burgan_40":
        raise WrapperError(
            f"FARSITE wrapper requires scott_burgan_40 fuel codes; "
            f"bundle uses {manifest.get('fuel_model_system')!r}"
        )
    return manifest


def _read_tif(bundle_dir: Path, filename: str) -> NDArray[np.float64]:
    with rasterio.open(bundle_dir / filename) as src:
        arr = src.read(1).astype(np.float64)
        nodata = src.nodata
    if nodata is not None and not np.isnan(nodata):
        arr = np.where(arr == nodata, np.nan, arr)
    return arr


def _input_file(manifest: dict[str, Any], key: str) -> str:
    inputs = manifest["inputs"]
    if key not in inputs:
        raise WrapperError(f"bundle is missing required input '{key}'")
    return str(inputs[key]["file"])


def _find_by_source_band(
    manifest: dict[str, Any], source_band: str, source_layer: str | None = None
) -> str:
    for entry in manifest["inputs"].values():
        if entry.get("source_band") == source_band and (
            source_layer is None or entry.get("source_layer") == source_layer
        ):
            return str(entry["file"])
    layer_note = f" (layer {source_layer})" if source_layer else ""
    raise WrapperError(f"bundle has no input with source band '{source_band}'{layer_note}")


def _weather_files_by_band(manifest: dict[str, Any]) -> dict[str, str]:
    weather_layer = (manifest.get("weather") or {}).get("layer")
    out: dict[str, str] = {}
    for entry in manifest["inputs"].values():
        if weather_layer is not None and entry.get("source_layer") == weather_layer:
            out[str(entry["source_band"])] = str(entry["file"])
    return out


def _area_mean(bundle_dir: Path, filename: str) -> float:
    arr = _read_tif(bundle_dir, filename)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        raise WrapperError(f"weather field {filename} has no valid cells")
    return float(finite.mean())


def _center_latitude(crs: str, transform: Affine, width: int, height: int) -> int:
    """Center-cell latitude (integer degrees) for FARSITE solar/foliar calculations."""
    from pyproj import Transformer

    cx = transform.c + transform.a * (width / 2.0)
    cy = transform.f + transform.e * (height / 2.0)
    transformer = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    _lon, lat = transformer.transform(cx, cy)
    return round(lat)


def _lead_hours(weather_files: dict[str, str]) -> list[int]:
    found: set[int] = set()
    for band in weather_files:
        if band.startswith(WEATHER_LEAD_PREFIX):
            tag = band[len(WEATHER_LEAD_PREFIX) :]
            if tag.isdigit():
                found.add(int(tag))
    return sorted(found)


def _build_raws(
    bundle_dir: Path,
    weather_files: dict[str, str],
    as_of: dt.datetime,
    horizon_h: float,
) -> tuple[list[tr.RawsRecord], list[int]]:
    """Area-mean HRRR leads -> an hourly-dated FARSITE RAWS stream (one record per lead)."""
    leads = _lead_hours(weather_files)
    if not leads:
        raise WrapperError("bundle weather layer has no wind_speed_fNN bands")
    # Keep leads up to and including the first lead at/after the horizon, so the stream spans
    # the whole simulation window (FARSITE interpolates between records).
    kept = [h for h in leads if h <= horizon_h]
    for h in leads:
        if h > horizon_h:
            kept.append(h)
            break
    records: list[tr.RawsRecord] = []
    prev_apcp: float | None = None
    for h in kept:
        tag = f"f{h:02d}"

        def wx(stem: str) -> float:
            band = f"{stem}_{tag}"  # noqa: B023
            if band not in weather_files:
                raise WrapperError(f"weather band '{band}' not found in bundle")
            return _area_mean(bundle_dir, weather_files[band])

        apcp_mm = wx("apcp") if f"apcp_{tag}" in weather_files else 0.0
        interval_mm = 0.0 if prev_apcp is None else max(0.0, apcp_mm - prev_apcp)
        prev_apcp = apcp_mm
        records.append(
            tr.build_raws_record(
                as_of + dt.timedelta(hours=h),
                t2m_k=wx("t2m"),
                rh2m_pct=wx("rh2m"),
                wind_speed_mps=wx("wind_speed"),
                wind_from_direction_deg=wx("wind_from_direction"),
                precip_mm=interval_mm,
                cloud_pct=CLOUD_COVER_DEFAULT_PCT,
            )
        )
    return records, kept


def _ignition_rings(
    active_fire: NDArray[np.floating], transform: Affine
) -> list[list[tuple[float, float]]]:
    """Polygonise the active-fire mask into exterior rings in world (UTM) coordinates."""
    mask = (np.nan_to_num(active_fire, nan=0.0) == 1).astype(np.uint8)
    if not mask.any():
        raise WrapperError("no ignition cells (active_fire == 1) in bundle")
    rings: list[list[tuple[float, float]]] = []
    for geom, value in features.shapes(mask, mask=mask.astype(bool), transform=transform):
        if value != 1:
            continue
        coords = geom["coordinates"]
        if coords:
            exterior = [(float(x), float(y)) for x, y in coords[0]]
            rings.append(exterior)
    if not rings:
        raise WrapperError("failed to polygonise ignition mask")
    return rings


def _clean(values: NDArray[np.floating], fill: float) -> NDArray[np.float64]:
    out = np.asarray(values, dtype=np.float64)
    return np.where(np.isfinite(out), out, fill)


def _place_on_grid(
    arrival: tr.ArrivalGrid,
    west: float,
    north: float,
    cellsize: float,
    width: int,
    height: int,
) -> NDArray[np.float64]:
    """Place a FARSITE ASCII arrival block (minutes) onto the full bundle grid by corner.

    FARSITE writes the grid with the LCP extent and north-up rows. We align by the lower-left
    corner so any clipping difference is handled rather than assumed away.
    """
    full = np.full((height, width), np.nan, dtype=np.float64)
    col0 = round((arrival.xllcorner - west) / cellsize)
    asc_top = arrival.yllcorner + arrival.nrows * cellsize
    row0 = round((north - asc_top) / cellsize)
    for r in range(arrival.nrows):
        gr = row0 + r
        if gr < 0 or gr >= height:
            continue
        for c in range(arrival.ncols):
            gc = col0 + c
            if 0 <= gc < width:
                full[gr, gc] = arrival.minutes[r, c]
    return full


def run(bundle_dir: Path, output_tif: Path) -> dict[str, Any]:
    manifest = _load_manifest(bundle_dir)
    horizon_h = float(manifest["horizon_h"])
    grid = manifest["grid"]
    crs = str(grid["crs"])
    cellsize = float(grid["resolution_m"])
    west = float(grid["west"])
    north = float(grid["north"])
    width = int(grid["width"])
    height = int(grid["height"])
    as_of = dt.datetime.fromisoformat(str(manifest["as_of"]))

    # --- terrain, fuel, canopy --------------------------------------------------------
    elevation = _read_tif(bundle_dir, _input_file(manifest, "elevation"))
    slope = _read_tif(bundle_dir, _input_file(manifest, "slope"))
    aspect = _read_tif(bundle_dir, _input_file(manifest, "aspect"))
    fuel = _read_tif(bundle_dir, _input_file(manifest, "fuel_model"))
    cover = _read_tif(bundle_dir, _find_by_source_band(manifest, "canopy_cover"))
    cheight = _read_tif(bundle_dir, _find_by_source_band(manifest, "canopy_height"))
    cbh = _read_tif(bundle_dir, _find_by_source_band(manifest, "canopy_base_height"))
    cbd = _read_tif(bundle_dir, _find_by_source_band(manifest, "canopy_bulk_density"))

    shape = (height, width)
    for name, arr in (
        ("elevation", elevation),
        ("slope", slope),
        ("aspect", aspect),
        ("fuel", fuel),
        ("canopy_cover", cover),
        ("canopy_height", cheight),
        ("canopy_base_height", cbh),
        ("canopy_bulk_density", cbd),
    ):
        if arr.shape != shape:
            raise WrapperError(f"input '{name}' shape {arr.shape} != grid {shape}")

    lcp_inputs = tr.LcpInputs(
        elevation_m=elevation,
        slope_deg=_clean(slope, 0.0),
        aspect_deg=aspect,
        fuel_model=fuel,
        canopy_cover_pct=_clean(cover, 0.0),
        canopy_height_m=_clean(cheight, 0.0),
        canopy_base_height_m=_clean(cbh, 0.0),
        canopy_bulk_density_kgm3=_clean(cbd, 0.0),
    )

    transform = Affine(cellsize, 0.0, west, 0.0, -cellsize, north)
    latitude = _center_latitude(crs, transform, width, height)

    # --- fuel moisture ----------------------------------------------------------------
    scenario = tr.MoistureScenario()
    try:
        fm100_file = _find_by_source_band(manifest, "fm100_dminus1", "weather_daily")
        fm100_mean: float | None = _area_mean(bundle_dir, fm100_file)
        fm100_source = "gridMET fm100_dminus1 (area mean)"
    except WrapperError:
        fm100_mean = None
        fm100_source = f"fallback {scenario.dead_100hr_fallback}"
    dead_100hr = tr.dead_100hr_from_gridmet(fm100_mean, scenario.dead_100hr_fallback)

    # --- weather stream ---------------------------------------------------------------
    weather_files = _weather_files_by_band(manifest)
    records, kept_leads = _build_raws(bundle_dir, weather_files, as_of, horizon_h)

    # --- ignition ---------------------------------------------------------------------
    active_fire = _read_tif(bundle_dir, _input_file(manifest, "ignition"))
    rings = _ignition_rings(active_fire, transform)

    # --- assemble FARSITE inputs in a space-free working dir --------------------------
    bundle_str = str(bundle_dir.resolve())
    work_parent = bundle_dir if " " not in bundle_str else Path(tempfile.mkdtemp(prefix="farsite_"))
    work = work_parent / "farsite_run"
    work.mkdir(parents=True, exist_ok=True)
    if " " in str(work.resolve()):
        work = Path(tempfile.mkdtemp(prefix="farsite_")) / "farsite_run"
        work.mkdir(parents=True, exist_ok=True)

    lcp_path = work / "landscape.lcp"
    input_path = work / "farsite.input"
    ignition_base = work / "ignition"
    out_base = work / "out"
    command_path = work / "run.txt"

    lcp_facts = tr.write_lcp(
        str(lcp_path), lcp_inputs, west=west, north=north, cellsize=cellsize, latitude=latitude
    )
    moisture_block = tr.format_fuel_moisture_block(scenario, dead_100hr)
    raws_block = tr.format_raws_block(
        records, float(np.nanmean(elevation)), CLOUD_COVER_DEFAULT_PCT
    )
    clock = tr.plan_clock(as_of, horizon_h)
    input_path.write_text(
        tr.build_input_file(
            clock=clock,
            cellsize_m=cellsize,
            moisture_block=moisture_block,
            raws_block=raws_block,
            foliar_moisture=scenario.foliar,
        )
    )
    tr.write_polygon_shapefile(str(ignition_base), rings)
    command_path.write_text(
        tr.build_command_file(
            str(lcp_path), str(input_path), str(ignition_base) + ".shp", str(out_base), out_type=1
        )
    )

    # --- run FARSITE ------------------------------------------------------------------
    binary = _farsite_binary()
    argv = [str(binary), str(command_path)]
    try:
        proc = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=DEFAULT_TIMEOUT_S,
            check=False,
            env={"PATH": os.environ.get("PATH", "")},
        )
    except subprocess.TimeoutExpired as exc:
        raise WrapperError(f"FARSITE timed out after {DEFAULT_TIMEOUT_S}s") from exc
    (work / "farsite_stdout.log").write_text(proc.stdout[-8000:])
    (work / "farsite_stderr.log").write_text(proc.stderr[-8000:])
    if proc.returncode != 0:
        raise WrapperError(f"FARSITE exited {proc.returncode}; stderr tail: {proc.stderr[-500:]!r}")

    arrival_asc = Path(str(out_base) + "_ArrivalTime.asc")
    if not arrival_asc.is_file():
        raise WrapperError(f"FARSITE did not write {arrival_asc.name}")
    arrival = tr.parse_arrival_asc(str(arrival_asc))
    minutes_grid = _place_on_grid(arrival, west, north, cellsize, width, height)
    arrival_h = tr.arrival_minutes_to_hours(minutes_grid, arrival.nodata)
    # Cells reached after the horizon are "not reached" within the prediction window.
    arrival_h = np.where(arrival_h > horizon_h, np.nan, arrival_h).astype(np.float32)

    # --- write output on the exact bundle grid ----------------------------------------
    output_tif.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        output_tif,
        "w",
        driver="GTiff",
        width=width,
        height=height,
        count=1,
        dtype="float32",
        crs=crs,
        transform=transform,
        nodata=float("nan"),
        compress="deflate",
    ) as dst:
        dst.write(arrival_h[None])
        dst.set_band_description(1, "arrival_time_h")

    reached = int(np.count_nonzero(np.isfinite(arrival_h)))
    assumptions = {
        "simulator": "farsite",
        "source_repo": "github.com/mbedward/farsite",
        "method": "command-line FARSITE (TestFARSITE) fire-growth simulation",
        "horizon_h": horizon_h,
        "latitude_deg": latitude,
        "lcp": lcp_facts,
        "temporal": {
            "as_of": as_of.isoformat(),
            "farsite_start_time": tr._mmddhhmm(clock.start),
            "farsite_end_time": tr._mmddhhmm(clock.end),
            "weather_lead_hours_used": kept_leads,
            "raws_records": len(records),
            "note": (
                "FARSITE_START_TIME == as_of; arrival minutes measured from as_of. RAWS "
                "timestamps are UTC (as_of is UTC); FARSITE solar/diurnal terms therefore "
                "use UTC clock time -- acceptable for a smoke check, documented limitation."
            ),
        },
        "unit_conversions": {
            "elevation": "metres (LCP EUnits=0)",
            "slope": "degrees (LCP SUnits=0)",
            "aspect": "degrees azimuth CW from north (LCP AUnits=2)",
            "canopy_cover": "percent (LCP CUnits=1)",
            "canopy_height/base": "metres*10 (LCP HUnits/BUnits=1)",
            "canopy_bulk_density": "(kg/m^3)*100 (LCP PUnits=1)",
            "temperature": "Kelvin -> Fahrenheit (RAWS English)",
            "rh": "percent, capped at 99",
            "wind_speed": "10 m m/s -> 20 ft mph (x2.23694 / 1.15 reduction)",
            "wind_direction": "wind_from_direction degrees (azimuth) unchanged",
            "precip": "HRRR apcp mm interval -> inches (x1/25.4)",
            "arrival_time": "FARSITE minutes from start -> hours after as_of",
        },
        "moisture_scenario": scenario.as_dict(),
        "dead_100hr_source": fm100_source,
        "dead_100hr_used_pct": dead_100hr,
        "cloud_cover_pct": CLOUD_COVER_DEFAULT_PCT,
        "ignition": {
            "rings": len(rings),
            "note": "active_fire polygonised to exterior rings; interior holes not emitted "
            "(conservative over-ignition inside the footprint).",
        },
        "fuel_model": {
            "system": "scott_burgan_40",
            "nonburnable_fallback_code": tr.NONBURNABLE_FUEL_MODEL,
            "note": "NaN/invalid fuel codes -> NB (non-burnable); default conversion table "
            "passes 101..204 through unchanged.",
        },
        "grid_orientation": "north-up: LCP row 0 and arrival-ASCII row 0 are the northmost "
        "row; written straight back with no vertical flip.",
        "results": {
            "cells_reached_within_horizon": reached,
            "grid_cells": width * height,
            "farsite_binary": str(binary),
        },
    }
    (bundle_dir / "farsite_assumptions.json").write_text(json.dumps(assumptions, indent=2))
    return assumptions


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
        print(f"farsite wrapper: {exc}", file=sys.stderr)
        return 1
    print(
        "farsite done: "
        f"{summary['results']['cells_reached_within_horizon']} / "
        f"{summary['results']['grid_cells']} cells reached"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
