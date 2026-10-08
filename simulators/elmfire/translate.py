"""Pure input-translation helpers for the ELMFIRE adapter.

This module converts a simulator-agnostic physics *bundle* (see
``src/wildfire/modeling/physics/bundle.py``) into the gridded inputs and the
``elmfire.data`` namelist that the ELMFIRE Fortran binary consumes. Everything
here is pure (NumPy + rasterio only) so it can be unit-tested offline without
the compiled simulator and without importing the ``wildfire`` package.

All verified facts are cited against the pinned ELMFIRE source tree
(simulators/elmfire/src, commit recorded in README.md). Paths below are relative
to that tree's ``build/source`` directory, which is the authoritative copy the
build compiles.

Key conventions established from the source (see README for line references):

* Landscape / fuel-topography band order and units
  (``elmfire_io.f90`` READ_LANDSCAPE_BAND / scaling blocks):
  DEM [m], SLP [deg], ASP [deg, downslope azimuth], FBFM [Scott & Burgan class],
  CC [percent], CH [m x 10], CBH [m x 10], CBD [kg/m^3 x 100].
  The scale flags ``CC_IN_PERCENT``, ``CH_TIMES_10``, ``CBH_TIMES_10`` and
  ``CBD_TIMES_100`` all default ``.TRUE.`` (``elmfire_namelists.f90``), so the
  canopy rasters must carry the raw LANDFIRE integer encoding, not SI units.
* Weather rasters are per-time multiband floats: WS [mph at 20 ft], WD [deg,
  direction the wind blows *from*, grid-north relative], M1/M10/M100 and
  MLH/MLW [percent, because ``DEAD_MC_IN_PERCENT`` / ``LIVE_MC_IN_PERCENT``
  default ``.TRUE.``]. Wind speed is converted mph->m/s inside the model via the
  0.447 factor (``elmfire_spread_rate.f90:454``) and the wind vector is built as
  ``WS*sin(WD+pi), WS*cos(WD+pi)`` (``elmfire_spread_rate.f90:245-246``), i.e. a
  meteorological "from" convention (WD=0 => wind blows toward the south).
* Ignition is supplied as a signed PHI field: unburned cells ``+1``, the initial
  burned area ``<= 0``. ELMFIRE recognises the grid when ``any(PHI0 > 0)`` and
  marks every cell with ``PHI <= 0`` as burned at ``SIMULATION_TSTART``
  (``elmfire_init.f90:259``, ``elmfire_level_set.f90:512,539``).
* Output is ``time_of_arrival_<member>_<tstop>.{bil,tif}`` in **seconds**, with
  unburned cells set to the raster nodata value ``-9999``
  (``elmfire_io.f90:2693-2700``; TIME_OF_ARRIVAL is seconds, initialised -1 in
  ``elmfire_level_set.f90:207``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import pairwise

import numpy as np

# --------------------------------------------------------------------------- #
# Constants verified from the ELMFIRE source.
# --------------------------------------------------------------------------- #

# Non-burnable Scott & Burgan class used to pad the computational border so the
# fire cannot run off the domain edge (Scott & Burgan 2005, NB1/urban = 91).
NONBURNABLE_FBFM = 91

# Output time-of-arrival nodata value written by WRITE_BIL_RASTER / RDUMPME
# (elmfire_io.f90). Cells never reached keep this value.
ELMFIRE_TOA_NODATA = -9999.0

MPS_TO_MPH = 2.2369362920544
KELVIN_TO_C = 273.15

# Reference heights for the log wind-profile reduction.
WIND_OBS_HEIGHT_M = 10.0  # HRRR 10 m wind
WIND_20FT_HEIGHT_M = 6.096  # 20 ft above the vegetation
DEFAULT_ROUGHNESS_Z0_M = 0.03  # open / short-grass terrain (Albini & Baughman 1979)


# --------------------------------------------------------------------------- #
# Wind conversions.
# --------------------------------------------------------------------------- #


def wind_10m_to_20ft_factor(z0_m: float = DEFAULT_ROUGHNESS_Z0_M) -> float:
    """Neutral log wind-profile reduction from a 10 m wind to a 20 ft wind.

    ``U(z) = (u*/k) ln(z/z0)`` gives ``U(6.096)/U(10) = ln(6.096/z0)/ln(10/z0)``
    (Albini & Baughman 1979; the standard fire-weather 20-ft reference). With the
    default open-terrain roughness ``z0 = 0.03 m`` the factor is ~0.915.
    """
    if z0_m <= 0 or z0_m >= WIND_20FT_HEIGHT_M:
        raise ValueError(f"roughness z0 out of range: {z0_m}")
    return math.log(WIND_20FT_HEIGHT_M / z0_m) / math.log(WIND_OBS_HEIGHT_M / z0_m)


def wind_speed_10m_ms_to_20ft_mph(
    speed_10m_ms: np.ndarray, z0_m: float = DEFAULT_ROUGHNESS_Z0_M
) -> np.ndarray:
    """Convert a 10 m wind speed field [m/s] to a 20 ft wind speed field [mph]."""
    arr = np.asarray(speed_10m_ms, dtype=np.float64)
    out = arr * wind_10m_to_20ft_factor(z0_m) * MPS_TO_MPH
    return np.clip(out, 0.0, None).astype(np.float32)


# --------------------------------------------------------------------------- #
# Canopy unit re-encoding (SI bundle units -> raw LANDFIRE integer encoding).
# --------------------------------------------------------------------------- #


def canopy_cover_to_landfire(cc_percent: np.ndarray) -> np.ndarray:
    """Canopy cover is already percent in both the bundle and ELMFIRE (CC_IN_PERCENT)."""
    return np.clip(np.asarray(cc_percent, dtype=np.float64), 0.0, 100.0).round().astype(np.int16)


def height_m_to_landfire(height_m: np.ndarray) -> np.ndarray:
    """CH / CBH are read as metres x 10 (CH_TIMES_10 / CBH_TIMES_10 default TRUE)."""
    arr = np.asarray(height_m, dtype=np.float64)
    return np.clip(arr * 10.0, 0.0, None).round().astype(np.int16)


def cbd_kgm3_to_landfire(cbd_kgm3: np.ndarray) -> np.ndarray:
    """CBD is read as kg/m^3 x 100 (CBD_TIMES_100 default TRUE)."""
    arr = np.asarray(cbd_kgm3, dtype=np.float64)
    return np.clip(arr * 100.0, 0.0, None).round().astype(np.int16)


# --------------------------------------------------------------------------- #
# Dead fuel moisture from temperature + relative humidity.
# --------------------------------------------------------------------------- #


def equilibrium_moisture_content(temp_f: np.ndarray, rh_pct: np.ndarray) -> np.ndarray:
    """Fosberg/Simard (1968) equilibrium moisture content [percent].

    Piecewise in relative humidity, with temperature in degrees Fahrenheit. This
    is the NWCG fine-dead-fuel EMC used to seed 1 h / 10 h dead fuel moisture.
    """
    t = np.asarray(temp_f, dtype=np.float64)
    h = np.clip(np.asarray(rh_pct, dtype=np.float64), 0.0, 100.0)
    emc = np.where(
        h < 10.0,
        0.03229 + 0.281073 * h - 0.000578 * h * t,
        np.where(
            h <= 50.0,
            2.22749 + 0.160107 * h - 0.014784 * t,
            21.0606 + 0.005565 * h * h - 0.00035 * h * t - 0.483199 * h,
        ),
    )
    return np.clip(emc, 1.0, 40.0)


def kelvin_to_fahrenheit(temp_k: np.ndarray) -> np.ndarray:
    return (np.asarray(temp_k, dtype=np.float64) - KELVIN_TO_C) * 9.0 / 5.0 + 32.0


@dataclass(frozen=True)
class DeadMoisture:
    """Percent dead fuel moisture fields (1 h, 10 h, 100 h) on the grid."""

    m1: np.ndarray
    m10: np.ndarray
    m100: np.ndarray


def dead_fuel_moisture(
    temp_k: np.ndarray, rh_pct: np.ndarray, fm100_pct: np.ndarray | None
) -> DeadMoisture:
    """Derive 1/10/100 h dead fuel moisture [percent].

    * 1 h  = EMC(T, RH) from the forecast temperature/humidity.
    * 10 h = EMC + 1 percent (NWCG rule of thumb: larger fuels lag slightly wetter).
    * 100 h = gridMET fm100 if available, else 10 h + 1 percent.

    All bounded to [1, 40] percent.
    """
    emc = equilibrium_moisture_content(kelvin_to_fahrenheit(temp_k), rh_pct)
    m1 = emc.astype(np.float32)
    m10 = np.clip(emc + 1.0, 1.0, 40.0).astype(np.float32)
    if fm100_pct is not None:
        m100 = np.clip(np.asarray(fm100_pct, dtype=np.float64), 1.0, 40.0).astype(np.float32)
    else:
        m100 = np.clip(emc + 2.0, 1.0, 40.0).astype(np.float32)
    return DeadMoisture(m1=m1, m10=m10, m100=m100)


# Live fuel moisture: the scene carries no live moisture, so we use the
# Scott & Burgan (2005, RMRS-GTR-153) fully-cured / very-dry scenario values.
# These are documented assumptions, recorded in the run sidecar.
LIVE_HERBACEOUS_PCT = 30.0
LIVE_WOODY_PCT = 60.0
FOLIAR_MOISTURE_CONTENT_PCT = 100.0


# --------------------------------------------------------------------------- #
# Ignition PHI field.
# --------------------------------------------------------------------------- #


def phi_from_ignition(ignition_mask: np.ndarray) -> np.ndarray:
    """Signed level-set field: +1 unburned, -1 inside the initial burned area.

    ELMFIRE marks ``PHI <= 0`` as burned at tstart and needs ``any(PHI > 0)`` to
    recognise the grid as an ignition source (elmfire_init.f90:259).
    """
    mask = np.asarray(ignition_mask) > 0
    if not mask.any():
        raise ValueError("ignition mask is empty: nothing to spread from")
    return np.where(mask, -1.0, 1.0).astype(np.float32)


# --------------------------------------------------------------------------- #
# Weather lead parsing.
# --------------------------------------------------------------------------- #


def parse_lead_hours(band_names: list[str], prefix: str) -> list[int]:
    """Extract sorted forecast lead hours NN from band names like ``<prefix>fNN``.

    HRRR bundles name bands ``wind_speed_f00``, ``wind_speed_f03``, ... (hours
    after as_of). Returns the integer leads in ascending order.
    """
    leads: list[int] = []
    for name in band_names:
        if name.startswith(prefix) and name[len(prefix) :].isdigit():
            leads.append(int(name[len(prefix) :]))
    return sorted(leads)


def meteorology_dt_seconds(leads_h: list[int]) -> float:
    """Uniform spacing between forecast leads, in seconds. Requires >= 2 leads."""
    if len(leads_h) < 2:
        raise ValueError(f"need at least two weather leads, got {leads_h}")
    deltas = {b - a for a, b in pairwise(leads_h)}
    if len(deltas) != 1:
        raise ValueError(f"non-uniform weather lead spacing: {leads_h}")
    return float(deltas.pop()) * 3600.0


# --------------------------------------------------------------------------- #
# Namelist generation.
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class NamelistParams:
    cellsize: float
    xllcorner: float
    yllcorner: float
    a_srs: str
    simulation_tstop: float
    dt_meteorology: float
    num_meteorology_times: int
    path_to_gdal: str
    scratch_dir: str
    inputs_dir: str
    outputs_dir: str


def build_namelist(p: NamelistParams) -> str:
    """Render a deterministic single-realisation ``elmfire.data`` namelist.

    Determinism (no Monte-Carlo perturbation, no stochastic spotting):
    ``NUM_ENSEMBLE_MEMBERS = 1``, ``RANDOMIZE_RANDOM_SEED = .FALSE.``,
    ``WIND_FLUCTUATIONS = .FALSE.``, ``ENABLE_SPOTTING = .FALSE.`` and no
    perturbation rasters. ``USE_BSQ_XML_HEADER = .FALSE.`` selects the plain ENVI
    ``.hdr`` parser (PARSE_ENVI_HEADER), which matches the rasterio-written
    headers. Surface spread model is the default Rothermel.
    """
    if p.num_meteorology_times < 2:
        raise ValueError("num_meteorology_times must be >= 2")
    return f"""&INPUTS
FUELS_AND_TOPOGRAPHY_DIRECTORY = '{p.inputs_dir}'
ASP_FILENAME                   = 'asp'
CBD_FILENAME                   = 'cbd'
CBH_FILENAME                   = 'cbh'
CC_FILENAME                    = 'cc'
CH_FILENAME                    = 'ch'
DEM_FILENAME                   = 'dem'
FBFM_FILENAME                  = 'fbfm40'
SLP_FILENAME                   = 'slp'
ADJ_FILENAME                   = 'adj'
PHI_FILENAME                   = 'phi'
DT_METEOROLOGY                 = {p.dt_meteorology:.1f}
WEATHER_DIRECTORY              = '{p.inputs_dir}'
WS_FILENAME                    = 'ws'
WD_FILENAME                    = 'wd'
M1_FILENAME                    = 'm1'
M10_FILENAME                   = 'm10'
M100_FILENAME                  = 'm100'
DEAD_MC_IN_PERCENT             = .TRUE.
LIVE_MC_IN_PERCENT             = .TRUE.
USE_CONSTANT_LH                = .FALSE.
MLH_FILENAME                   = 'lh'
USE_CONSTANT_LW                = .FALSE.
MLW_FILENAME                   = 'lw'
USE_CONSTANT_FMC               = .TRUE.
FOLIAR_MOISTURE_CONTENT        = {FOLIAR_MOISTURE_CONTENT_PCT:.1f}
USE_BSQ_XML_HEADER             = .FALSE.
/
&OUTPUTS
OUTPUTS_DIRECTORY              = '{p.outputs_dir}'
CONVERT_TO_GEOTIFF            = .TRUE.
DTDUMP                       = 999999.
DUMP_TIME_OF_ARRIVAL         = .TRUE.
/
&COMPUTATIONAL_DOMAIN
A_SRS                          = '{p.a_srs}'
COMPUTATIONAL_DOMAIN_CELLSIZE  = {p.cellsize:.1f}
COMPUTATIONAL_DOMAIN_XLLCORNER = {p.xllcorner:.4f}
COMPUTATIONAL_DOMAIN_YLLCORNER = {p.yllcorner:.4f}
/
&TIME_CONTROL
SIMULATION_TSTART             = 0.0
SIMULATION_TSTOP              = {p.simulation_tstop:.1f}
SIMULATION_DT                 = 1.0
SIMULATION_DTMAX              = 30.0
TARGET_CFL                    = 0.9
USE_DIURNAL_ADJUSTMENT_FACTOR = .FALSE.
/
&SIMULATOR
CROWN_FIRE_MODEL                 = 2
ALLOW_NONBURNABLE_PIXEL_IGNITION = .FALSE.
BANDTHICKNESS                    = 2
WIND_FLUCTUATIONS                = .FALSE.
RANDOMIZE_RANDOM_SEED            = .FALSE.
/
&MONTE_CARLO
METEOROLOGY_BAND_START = 1
METEOROLOGY_BAND_STOP  = {p.num_meteorology_times}
NUM_METEOROLOGY_TIMES  = {p.num_meteorology_times}
RANDOM_IGNITIONS       = .FALSE.
USE_IGNITION_MASK      = .FALSE.
NUM_ENSEMBLE_MEMBERS   = 1
NUM_RASTERS_TO_PERTURB = 0
SEED                   = 2024
/
&SPOTTING
ENABLE_SPOTTING = .FALSE.
/
&SUPPRESSION
ENABLE_INITIAL_ATTACK  = .FALSE.
ENABLE_EXTENDED_ATTACK = .FALSE.
/
&SMOKE
ENABLE_SMOKE_OUTPUTS = .FALSE.
/
&WUI
USE_BLDG_SPREAD_MODEL = .FALSE.
/
&MISCELLANEOUS
PATH_TO_GDAL = '{p.path_to_gdal}'
SCRATCH      = '{p.scratch_dir}'
/
"""


def time_of_arrival_seconds_to_hours(toa_seconds: np.ndarray, nodata: float) -> np.ndarray:
    """Convert an ELMFIRE time-of-arrival raster [s] to hours, nodata -> NaN.

    ELMFIRE writes unreached cells as ``nodata`` and burned cells as a
    non-negative arrival time in seconds (ignition cells = 0).
    """
    arr = np.asarray(toa_seconds, dtype=np.float64)
    out = np.where(arr == nodata, np.nan, arr / 3600.0)
    # Treat any residual negative sentinel (-1 init) as unreached, defensively.
    out = np.where((out < 0) & np.isfinite(out), np.nan, out)
    return out.astype(np.float32)
