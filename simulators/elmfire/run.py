#!/usr/bin/env python
"""ELMFIRE adapter: ``run.py <bundle_dir> <output_tif>``.

Reads a physics bundle (GeoTIFFs + ``bundle.json``), translates it into ELMFIRE
inputs and an ``elmfire.data`` namelist, runs the compiled ELMFIRE binary, and
writes ``arrival_time_h.tif`` (hours after as_of; NaN = not reached) on the exact
bundle grid at ``<output_tif>``.

This script runs under the main project ``.venv`` but MUST NOT import the
``wildfire`` package (per the adapter contract); it uses rasterio + numpy only,
plus the pure helpers in ``translate.py``.

ELMFIRE in the pinned commit always shells out to the GDAL command-line tools
(``gdalinfo``/``gdalsrsinfo`` for grid metadata, ``gdal_translate`` for ENVI<->
GeoTIFF, ``gdaltransform`` for the solar sunrise/sunset calc). Those CLIs are not
present in this project's environment, so we materialise a tiny rasterio-backed
shim for them into the run's work directory and point ELMFIRE at it. All five
GDAL call sites were enumerated from the source; see README for citations.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from rasterio.crs import CRS

sys.path.insert(0, str(Path(__file__).resolve().parent))
import translate as T  # local adapter module, not the wildfire package

SIM_DIR = Path(__file__).resolve().parent
DEFAULT_BIN = SIM_DIR / "build" / "elmfire"
# Upper bound on a single deterministic ELMFIRE realisation. The adapter also
# applies its own timeout; this guards the inner invocation.
RUN_TIMEOUT_S = 3600.0


# --------------------------------------------------------------------------- #
# The GDAL CLI shim (rasterio-backed). Kept as source text so run.py is the only
# file needed. Executed with ``python -I`` so it cannot import siblings.
# --------------------------------------------------------------------------- #

_SHIM_SOURCE = r"""
import os, sys
import numpy as np
import rasterio
from rasterio.crs import CRS


def gdalinfo(argv):
    path = [a for a in argv if not a.startswith("-")][0]
    with rasterio.open(path) as ds:
        t = ds.transform
        print(f"Size is {ds.width}, {ds.height}")
        print(f"Origin = ({t.c:.10f}, {t.f:.10f})")
        print(f"Pixel Size = ({t.a:.10f}, {t.e:.10f})")
        crs = ds.crs
        if crs and (crs.linear_units or "").lower() in ("metre", "meter", "m"):
            print("Linear units: metre")
    return 0


def gdalsrsinfo(argv):
    path = [a for a in argv if not a.startswith("-")][-1]
    with rasterio.open(path) as ds:
        epsg = ds.crs.to_epsg() if ds.crs else None
    if epsg:
        print(f"EPSG:{epsg}")
    return 0


def gdal_translate(argv):
    of = ot = a_srs = None
    pos = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "-of":
            of = argv[i + 1]; i += 2; continue
        if a == "-ot":
            ot = argv[i + 1]; i += 2; continue
        if a == "-a_srs":
            a_srs = argv[i + 1]; i += 2; continue
        if a == "-co":
            i += 2; continue
        if a == "-q":
            i += 1; continue
        if a.startswith("-"):
            i += 1; continue
        pos.append(a); i += 1
    src, dst = pos[0], pos[1]
    with rasterio.open(src) as ds:
        data = ds.read()
        prof = ds.profile
        crs = ds.crs
        nodata = ds.nodata
    driver = "ENVI" if (of and of.upper() == "ENVI") else "GTiff"
    dtype = {"Float32": "float32", "Int16": "int16"}.get(ot, prof["dtype"])
    data = data.astype(dtype)
    if a_srs:
        crs = CRS.from_string(a_srs)
    kwargs = dict(driver=driver, width=prof["width"], height=prof["height"],
                  count=prof["count"], dtype=dtype, transform=prof["transform"],
                  crs=crs, nodata=nodata)
    if driver == "ENVI":
        kwargs["interleave"] = "bsq"
    with rasterio.open(dst, "w", **kwargs) as out:
        out.write(data)
    return 0


def gdaltransform(argv):
    from rasterio.warp import transform
    s_srs = t_srs = None
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "-s_srs":
            s_srs = argv[i + 1]; i += 2; continue
        if a == "-t_srs":
            t_srs = argv[i + 1]; i += 2; continue
        i += 1
    src = CRS.from_string(s_srs)
    dst = CRS.from_string(t_srs)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        xs, ys = transform(src, dst, [float(parts[0])], [float(parts[1])])
        print(f"{xs[0]:.10f} {ys[0]:.10f} 0")
    return 0


def main():
    prog = sys.argv[1]
    fn = {"gdalinfo": gdalinfo, "gdalsrsinfo": gdalsrsinfo,
          "gdal_translate": gdal_translate, "gdaltransform": gdaltransform}[prog]
    sys.exit(fn(sys.argv[2:]))


if __name__ == "__main__":
    main()
"""


def _write_gdal_shim(gdalbin: Path) -> None:
    gdalbin.mkdir(parents=True, exist_ok=True)
    shim_py = gdalbin / "_gdal_shim.py"
    shim_py.write_text(_SHIM_SOURCE)
    py = sys.executable
    for tool in ("gdalinfo", "gdalsrsinfo", "gdal_translate", "gdaltransform"):
        wrapper = gdalbin / tool
        wrapper.write_text(f'#!/bin/sh\nexec "{py}" -I "{shim_py}" {tool} "$@"\n')
        wrapper.chmod(0o755)


# --------------------------------------------------------------------------- #
# Bundle reading.
# --------------------------------------------------------------------------- #


def _grid_transform(grid: dict) -> Affine:
    res = float(grid["resolution_m"])
    return Affine(res, 0.0, float(grid["west"]), 0.0, -res, float(grid["north"]))


def _read_band(bundle_dir: Path, filename: str) -> np.ndarray:
    with rasterio.open(bundle_dir / filename) as ds:
        return ds.read(1)


def _read_weather_stack(bundle_dir: Path, manifest: dict, quantity: str) -> np.ndarray:
    """Stack weather bands ``weather__<quantity>fNN`` into (NB, H, W) by lead order."""
    prefix = f"weather__{quantity}"
    leads = T.parse_lead_hours(list(manifest["inputs"].keys()), prefix)
    if not leads:
        raise SimError(f"no weather bands for '{quantity}' in bundle")
    stack = []
    for nn in leads:
        key = f"{prefix}{nn:02d}"
        info = manifest["inputs"].get(key)
        if info is None:
            raise SimError(f"missing weather band '{key}'")
        stack.append(_read_band(bundle_dir, info["file"]))
    return np.stack(stack, axis=0), leads


class SimError(RuntimeError):
    pass


def _envi_writer(crs: CRS, transform: Affine, width: int, height: int):
    def wr(path: Path, arr: np.ndarray, dtype: str, nodata: float) -> None:
        a = np.asarray(arr, dtype=dtype)
        if a.ndim == 2:
            a = a[None]
        with rasterio.open(
            path,
            "w",
            driver="ENVI",
            width=width,
            height=height,
            count=a.shape[0],
            dtype=dtype,
            crs=crs,
            transform=transform,
            nodata=nodata,
            interleave="bsq",
        ) as dst:
            dst.write(a)

    return wr


# --------------------------------------------------------------------------- #
# Main translation + run.
# --------------------------------------------------------------------------- #


def run(bundle_dir: Path, output_tif: Path) -> None:
    manifest = json.loads((bundle_dir / "bundle.json").read_text())
    grid = manifest["grid"]
    width, height = int(grid["width"]), int(grid["height"])
    res = float(grid["resolution_m"])
    crs = CRS.from_string(str(grid["crs"]))
    transform = _grid_transform(grid)
    horizon_h = float(manifest["horizon_h"])
    inputs = manifest["inputs"]

    def need(key: str) -> str:
        info = inputs.get(key)
        if info is None:
            raise SimError(f"bundle is missing required input '{key}'")
        return info["file"]

    work = bundle_dir / "elmfire_work"
    inp = work / "inp"
    out = work / "out"
    gdalbin = work / "gdalbin"
    for d in (inp, out):
        d.mkdir(parents=True, exist_ok=True)
    _write_gdal_shim(gdalbin)
    wr = _envi_writer(crs, transform, width, height)

    # --- terrain -------------------------------------------------------------
    dem = _read_band(bundle_dir, need("elevation"))
    slp = _read_band(bundle_dir, need("slope"))
    asp = _read_band(bundle_dir, need("aspect"))
    # NaN-fill terrain: ELMFIRE needs finite values everywhere inside the domain.
    dem = np.nan_to_num(dem, nan=0.0)
    slp = np.nan_to_num(slp, nan=0.0)
    asp = np.nan_to_num(asp, nan=0.0)
    wr(inp / "dem.bsq", dem, "float32", -9999.0)
    wr(inp / "slp.bsq", slp, "float32", -9999.0)
    wr(inp / "asp.bsq", asp, "float32", -9999.0)

    # --- fuel model ----------------------------------------------------------
    fbfm = _read_band(bundle_dir, need("fuel_model")).astype(np.int32)
    # Categorical nodata in the bundle -> non-burnable so the model does not crash.
    fbfm = np.where(fbfm < 0, T.NONBURNABLE_FBFM, fbfm).astype(np.int16)
    wr(inp / "fbfm40.bsq", fbfm, "int16", -9999)

    # --- canopy (SI bundle units -> raw LANDFIRE integer encoding) -----------
    def canopy(band: str, conv, default: float) -> np.ndarray:
        key = f"canopy__{band}"
        if key in inputs:
            arr = np.nan_to_num(_read_band(bundle_dir, inputs[key]["file"]), nan=default)
        else:
            arr = np.full((height, width), default, np.float32)
        return conv(arr)

    wr(inp / "cc.bsq", canopy("canopy_cover", T.canopy_cover_to_landfire, 0.0), "int16", -9999)
    wr(inp / "ch.bsq", canopy("canopy_height", T.height_m_to_landfire, 0.0), "int16", -9999)
    wr(inp / "cbh.bsq", canopy("canopy_base_height", T.height_m_to_landfire, 0.0), "int16", -9999)
    wr(inp / "cbd.bsq", canopy("canopy_bulk_density", T.cbd_kgm3_to_landfire, 0.0), "int16", -9999)

    # --- spread-rate adjustment factor (neutral) -----------------------------
    wr(inp / "adj.bsq", np.ones((height, width), np.float32), "float32", -9999.0)

    # --- ignition PHI field --------------------------------------------------
    ign = _read_band(bundle_dir, need("ignition"))
    phi = T.phi_from_ignition(ign == 1)
    wr(inp / "phi.bsq", phi, "float32", -9999.0)

    # --- weather -------------------------------------------------------------
    ws_ms, leads = _read_weather_stack(bundle_dir, manifest, "wind_speed_f")
    wd, _ = _read_weather_stack(bundle_dir, manifest, "wind_from_direction_f")
    t2m, _ = _read_weather_stack(bundle_dir, manifest, "t2m_f")
    rh2m, _ = _read_weather_stack(bundle_dir, manifest, "rh2m_f")
    nb = len(leads)
    dt_met = T.meteorology_dt_seconds(leads)

    ws_mph = np.stack(
        [T.wind_speed_10m_ms_to_20ft_mph(np.nan_to_num(ws_ms[i], nan=0.0)) for i in range(nb)]
    )
    wd_clean = np.nan_to_num(wd, nan=0.0).astype(np.float32)
    wr(inp / "ws.bsq", ws_mph, "float32", -9999.0)
    wr(inp / "wd.bsq", wd_clean, "float32", -9999.0)

    fm100 = None
    fm100_key = "weather_daily__fm100_dminus1"
    if fm100_key in inputs:
        fm100 = np.nan_to_num(_read_band(bundle_dir, inputs[fm100_key]["file"]), nan=10.0)
    m1 = np.empty((nb, height, width), np.float32)
    m10 = np.empty_like(m1)
    m100 = np.empty_like(m1)
    for i in range(nb):
        dm = T.dead_fuel_moisture(
            np.nan_to_num(t2m[i], nan=293.15), np.nan_to_num(rh2m[i], nan=20.0), fm100
        )
        m1[i], m10[i], m100[i] = dm.m1, dm.m10, dm.m100
    wr(inp / "m1.bsq", m1, "float32", -9999.0)
    wr(inp / "m10.bsq", m10, "float32", -9999.0)
    wr(inp / "m100.bsq", m100, "float32", -9999.0)
    wr(
        inp / "lh.bsq",
        np.full((nb, height, width), T.LIVE_HERBACEOUS_PCT, np.float32),
        "float32",
        -9999.0,
    )
    wr(
        inp / "lw.bsq",
        np.full((nb, height, width), T.LIVE_WOODY_PCT, np.float32),
        "float32",
        -9999.0,
    )

    # gdalinfo reads grid metadata from asp.tif in the fuels directory.
    with rasterio.open(
        inp / "asp.tif",
        "w",
        driver="GTiff",
        width=width,
        height=height,
        count=1,
        dtype="float32",
        crs=crs,
        transform=transform,
        nodata=-9999.0,
    ) as dst:
        dst.write(asp.astype(np.float32)[None])

    # --- namelist ------------------------------------------------------------
    yllcorner = float(grid["north"]) - res * height
    params = T.NamelistParams(
        cellsize=res,
        xllcorner=float(grid["west"]),
        yllcorner=yllcorner,
        a_srs=f"EPSG:{crs.to_epsg()}",
        simulation_tstop=horizon_h * 3600.0,
        dt_meteorology=dt_met,
        num_meteorology_times=nb,
        path_to_gdal="./gdalbin",
        scratch_dir="./inp/",
        inputs_dir="./inp/",
        outputs_dir="./out",
    )
    (work / "elmfire.data").write_text(T.build_namelist(params))

    _write_assumptions(work, horizon_h, leads, dt_met, nb)

    # --- run -----------------------------------------------------------------
    binary = Path(os.environ.get("ELMFIRE_BIN", str(DEFAULT_BIN)))
    if not binary.is_file():
        raise SimError(
            f"ELMFIRE binary not found at {binary}; build it with "
            "simulators/elmfire/install.sh (or set ELMFIRE_BIN)"
        )
    env = dict(os.environ)
    env["PATH"] = str(gdalbin.resolve()) + os.pathsep + env.get("PATH", "")
    # The physics adapter launches this wrapper with a minimal env (PATH only).
    # Open MPI aborts in MPI_Init without HOME (session directory) and TMPDIR, so
    # restore them from the password database / system temp rather than $HOME.
    env.setdefault("HOME", os.path.expanduser("~"))
    env.setdefault("TMPDIR", tempfile.gettempdir())
    argv: list[str] = []
    mpirun = os.environ.get("ELMFIRE_MPIRUN")  # optional; single rank runs standalone
    if mpirun:
        argv = [mpirun, "-np", "1", str(binary), "elmfire.data"]
    else:
        argv = [str(binary), "elmfire.data"]
        # Inside a Slurm job, Open MPI reads SLURM_* as a direct `srun` launch and aborts in
        # MPI_Init unless built with Slurm/PMI support; a standalone single rank needs neither.
        env = {k: v for k, v in env.items() if not k.startswith("SLURM_")}
    proc = subprocess.run(
        argv,
        cwd=work,
        env=env,
        capture_output=True,
        text=True,
        timeout=RUN_TIMEOUT_S,
        check=False,
    )
    (work / "elmfire_stdout.log").write_text(proc.stdout[-8000:])
    (work / "elmfire_stderr.log").write_text(proc.stderr[-8000:])
    if proc.returncode != 0:
        raise SimError(f"ELMFIRE exited {proc.returncode}; stderr tail: {proc.stderr[-800:]!r}")

    # --- collect output ------------------------------------------------------
    toa_files = sorted(out.glob("time_of_arrival_*.tif"))
    if not toa_files:
        raise SimError(
            f"ELMFIRE produced no time_of_arrival output in {out}; "
            f"stdout tail: {proc.stdout[-800:]!r}"
        )
    with rasterio.open(toa_files[-1]) as ds:
        if (ds.height, ds.width) != (height, width):
            raise SimError(
                f"ELMFIRE output grid {(ds.height, ds.width)} != bundle {(height, width)}"
            )
        toa_seconds = ds.read(1)
        toa_nodata = ds.nodata if ds.nodata is not None else T.ELMFIRE_TOA_NODATA

    arrival_h = T.time_of_arrival_seconds_to_hours(toa_seconds, float(toa_nodata))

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


def _write_assumptions(
    work: Path, horizon_h: float, leads: list[int], dt_met: float, nb: int
) -> None:
    sidecar = {
        "simulator": "elmfire",
        "surface_spread_model": "ROTHERMEL",
        "deterministic": {
            "num_ensemble_members": 1,
            "randomize_random_seed": False,
            "wind_fluctuations": False,
            "spotting": False,
            "perturbation_rasters": 0,
        },
        "horizon_h": horizon_h,
        "weather_leads_h": leads,
        "dt_meteorology_s": dt_met,
        "num_meteorology_times": nb,
        "wind": {
            "input_units": "mph at 20 ft; direction FROM, grid-north relative",
            "reduction_10m_to_20ft": "neutral log profile, z0=0.03 m "
            f"(factor={T.wind_10m_to_20ft_factor():.4f}); Albini & Baughman 1979",
        },
        "canopy_encoding": {
            "cc": "percent (CC_IN_PERCENT)",
            "ch_cbh": "metres x 10 (CH_TIMES_10 / CBH_TIMES_10)",
            "cbd": "kg/m^3 x 100 (CBD_TIMES_100)",
        },
        "dead_fuel_moisture": {
            "m1_percent": "Simard/Fosberg EMC from forecast T and RH",
            "m10_percent": "EMC + 1",
            "m100_percent": "gridMET fm100_dminus1 if present, else EMC + 2",
        },
        "live_fuel_moisture": {
            "live_herbaceous_percent": T.LIVE_HERBACEOUS_PCT,
            "live_woody_percent": T.LIVE_WOODY_PCT,
            "foliar_moisture_content_percent": T.FOLIAR_MOISTURE_CONTENT_PCT,
            "source": "Scott & Burgan 2005 (RMRS-GTR-153) fully-cured/dry scenario; "
            "scene carries no live moisture",
        },
        "ignition": "signed PHI field (+1 unburned, -1 burned) from active_fire mask",
        "output": "time_of_arrival seconds -> hours; ELMFIRE nodata -> NaN",
    }
    (work / "elmfire_assumptions.json").write_text(json.dumps(sidecar, indent=2))


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        print("usage: run.py <bundle_dir> <output_tif>", file=sys.stderr)
        return 2
    try:
        run(Path(args[0]), Path(args[1]))
    except (SimError, ValueError) as exc:
        print(f"elmfire adapter error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
