"""HRRR helpers: variable table, cycle/lead selection, strict .idx parsing, and grid-to-earth
wind rotation. Pure functions (no I/O); the provider lives in ``hrrr.py``. Verified facts and
sources are documented in ``hrrr.py``."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np

from wildfire.core.layers import ValueKind
from wildfire.data.providers.base import (
    LayerUnavailable,
)

log = logging.getLogger(__name__)

HRRR_BASE = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"
# Lambert conformal parameters of the HRRR CONUS grid (verified from GRIB2 GDT 3.30).
HRRR_LOV_DEG = -97.5
HRRR_STD_PARALLEL_DEG = 38.5
# Cone constant of a tangent Lambert conformal projection (standard parallels equal).
HRRR_CONE = math.sin(math.radians(HRRR_STD_PARALLEL_DEG))

_CONT = ValueKind.CONTINUOUS

SYNOPTIC_HORIZON_H = 48  # 00/06/12/18 UTC cycles
STANDARD_HORIZON_H = 18  # every other hourly cycle

MAX_IDX_LINES = 50_000
MAX_IDX_LINE_CHARS = 1_000
MAX_MESSAGE_BYTES = 128 * 1024 * 1024
MAX_LEADS = 64
MAX_CYCLE_LOOKBACK_H = 60  # > 48 so a synoptic cycle is always reachable
WINDOW_MARGIN_PX = 4

# variable key -> (level string in the idx, kind, units, short band base name)
VAR_SPECS: dict[str, tuple[str, str, str, str]] = {
    "UGRD": ("10 m above ground", "inst", "m s-1", "u10"),
    "VGRD": ("10 m above ground", "inst", "m s-1", "v10"),
    "TMP": ("2 m above ground", "inst", "K", "t2m"),
    "RH": ("2 m above ground", "inst", "%", "rh2m"),
    "GUST": ("surface", "inst", "m s-1", "gust"),
    "APCP": ("surface", "acc", "kg m-2", "apcp"),
    # Soil moisture (verified 2026-10-08 in wrfprs/wrfsfc .idx files): volumetric SOILW at
    # RUC-LSM levels (m3 m-3) lives in the pressure-level product; MSTAV ("moisture
    # availability", %) is in the surface product. Model state, not an observation.
    "SOILW_0CM": ("0-0 m below ground", "inst", "m3 m-3", "soilw_0cm"),
    "SOILW_10CM": ("0.1-0.1 m below ground", "inst", "m3 m-3", "soilw_10cm"),
    "SOILW_30CM": ("0.3-0.3 m below ground", "inst", "m3 m-3", "soilw_30cm"),
    "MSTAV": ("0 m underground", "inst", "%", "mstav"),
}
# variable key -> (element name in the .idx, file product). Default: (key, "wrfsfc").
VAR_SOURCE: dict[str, tuple[str, str]] = {
    "SOILW_0CM": ("SOILW", "wrfprs"),
    "SOILW_10CM": ("SOILW", "wrfprs"),
    "SOILW_30CM": ("SOILW", "wrfprs"),
}


def var_source(key: str) -> tuple[str, str]:
    return VAR_SOURCE.get(key, (key, "wrfsfc"))


DEFAULT_VARIABLES = ("UGRD", "VGRD", "TMP", "RH", "GUST", "APCP")


class HrrrFormatError(ValueError):
    """The .idx sidecar did not parse as a FIELDS-strict HRRR GRIB index."""


@dataclass(frozen=True)
class HrrrLead:
    """One forecast hour of the chosen cycle and its offset (hours after as_of)."""

    cycle: datetime
    cycle_lead_h: int
    offset_h: int

    @property
    def file_url(self) -> str:
        return self.url_for("wrfsfc")

    def url_for(self, product: str) -> str:
        if product not in ("wrfsfc", "wrfprs"):
            raise ValueError(f"unsupported HRRR product {product}")
        d = self.cycle.strftime("%Y%m%d")
        fname = f"hrrr.t{self.cycle.hour:02d}z.{product}f{self.cycle_lead_h:02d}.grib2"
        return f"{HRRR_BASE}/hrrr.{d}/conus/{fname}"


@dataclass(frozen=True)
class _IdxEntry:
    offset: int
    end: int | None  # exclusive-minus-one byte, None = open-ended (last message)
    element: str
    level: str
    fcst: str


def cycle_horizon_h(cycle: datetime) -> int:
    return SYNOPTIC_HORIZON_H if cycle.hour % 6 == 0 else STANDARD_HORIZON_H


def select_cycle(as_of: datetime, latency_h: float, max_lead_h: int) -> datetime:
    """Latest hourly cycle that is available at as_of and reaches the needed valid time.

    Available means ``cycle + latency <= as_of`` (and therefore ``cycle < as_of``: a cycle
    issued after as_of, or its analysis, can never be used). "Reaches" means the cycle's
    forecast horizon (f18 or f48) extends to ``as_of + max_lead_h``.
    """
    if as_of.minute or as_of.second or as_of.microsecond:
        raise ValueError(f"HRRR requires an on-the-hour as_of, got {as_of.isoformat()}")
    latency = timedelta(hours=latency_h)
    newest = as_of - latency
    # Floor to the top of the hour; HRRR cycles run every whole UTC hour.
    newest = newest.replace(minute=0, second=0, microsecond=0)
    needed_valid_end = as_of + timedelta(hours=max_lead_h)
    for back in range(MAX_CYCLE_LOOKBACK_H + 1):
        cycle = newest - timedelta(hours=back)
        if cycle + latency > as_of:  # not yet available at as_of
            continue
        max_cycle_lead = (needed_valid_end - cycle).total_seconds() / 3600.0
        if max_cycle_lead <= cycle_horizon_h(cycle):
            return cycle
    raise LayerUnavailable(
        f"no HRRR cycle within {MAX_CYCLE_LOOKBACK_H} h covers as_of+{max_lead_h}h at "
        f"latency {latency_h} h (horizon too long for a single run)"
    )


def plan_leads(as_of: datetime, cycle: datetime, step_h: int, max_lead_h: int) -> list[HrrrLead]:
    """Forecast hours of ``cycle`` whose valid times are as_of, as_of+step, ... as_of+max."""
    gap = (as_of - cycle).total_seconds() / 3600.0
    if gap != int(gap) or gap < 0:
        raise ValueError(f"cycle {cycle.isoformat()} is not a whole number of hours before as_of")
    lead_min = int(gap)
    horizon = cycle_horizon_h(cycle)
    leads: list[HrrrLead] = []
    for offset in range(0, max_lead_h + 1, step_h):
        cycle_lead = lead_min + offset
        # Forecast hour 0 (analysis) has no hourly accumulation; require >= 1.
        if 1 <= cycle_lead <= horizon:
            leads.append(HrrrLead(cycle=cycle, cycle_lead_h=cycle_lead, offset_h=offset))
    if not leads:
        raise LayerUnavailable("no admissible HRRR forecast hours for the requested leads")
    if len(leads) > MAX_LEADS:
        raise ValueError(f"{len(leads)} forecast hours exceed MAX_LEADS={MAX_LEADS}")
    return leads


def parse_idx(text: str, file_size: int | None = None) -> list[_IdxEntry]:
    """Parse a HRRR ``.grib2.idx`` strictly. Untrusted bytes: validate every field."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        raise HrrrFormatError("empty .idx")
    if len(lines) > MAX_IDX_LINES:
        raise HrrrFormatError(f"more than {MAX_IDX_LINES} index lines")
    raw: list[tuple[int, str, str, str]] = []
    prev = -1
    for i, line in enumerate(lines, start=1):
        if len(line) > MAX_IDX_LINE_CHARS:
            raise HrrrFormatError(f"line {i}: index line exceeds {MAX_IDX_LINE_CHARS} chars")
        fields = line.split(":")
        if len(fields) < 6:
            raise HrrrFormatError(f"line {i}: expected >=6 ':'-fields, got {len(fields)}")
        if not fields[1].lstrip("-").isdigit():
            raise HrrrFormatError(f"line {i}: byte offset {fields[1]!r} is not an integer")
        offset = int(fields[1])
        # Only the byte offsets are security-critical (they drive Range reads); the element/
        # level/forecast strings are untrusted free text that is matched by equality later,
        # so bound their length but do not reject lines describing variables we ignore.
        element, level, fcst = fields[3].strip(), fields[4].strip(), fields[5].strip()
        if offset < 0:
            raise HrrrFormatError(f"line {i}: negative byte offset {offset}")
        if offset <= prev:
            raise HrrrFormatError(
                f"line {i}: byte offsets must strictly increase ({offset}<={prev})"
            )
        if file_size is not None and offset >= file_size:
            raise HrrrFormatError(f"line {i}: offset {offset} >= file size {file_size}")
        if not element or not level or not fcst:
            raise HrrrFormatError(f"line {i}: empty element/level/forecast field")
        raw.append((offset, element, level, fcst))
        prev = offset
    out: list[_IdxEntry] = []
    for j, (offset, element, level, fcst) in enumerate(raw):
        nxt = raw[j + 1][0] if j + 1 < len(raw) else None
        end = nxt - 1 if nxt is not None else None
        if end is not None and end - offset + 1 > MAX_MESSAGE_BYTES:
            raise HrrrFormatError(f"message at {offset} exceeds MAX_MESSAGE_BYTES")
        out.append(_IdxEntry(offset=offset, end=end, element=element, level=level, fcst=fcst))
    return out


def _descriptor(element: str, cycle_lead: int) -> str:
    kind = VAR_SPECS[element][1]
    if kind == "acc":
        return f"{cycle_lead - 1}-{cycle_lead} hour acc fcst"
    return f"{cycle_lead} hour fcst"


def find_message(entries: list[_IdxEntry], key: str, cycle_lead: int) -> _IdxEntry:
    level = VAR_SPECS[key][0]
    element = var_source(key)[0]
    want = _descriptor(key, cycle_lead)
    for e in entries:
        if e.element == element and e.level == level and e.fcst == want:
            return e
    raise LayerUnavailable(f"HRRR f{cycle_lead:02d}: no message for {element}/{level}/{want!r}")


def rotate_to_earth_relative(
    u_grid: np.ndarray, v_grid: np.ndarray, lon_deg: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate grid-relative (u,v) to earth-relative (east,north) for the HRRR LCC grid.

    Standard NCEP Lambert-conformal rotation (Northern Hemisphere); see the NCEP GRIB FAQ
    "How to convert from grid relative to earth relative winds"
    (https://www.cpc.ncep.noaa.gov/products/wesley/wgrib2/, w3lib w3fi_earth routines):

        angle = cone * (lon - LoV)   [radians]
        u_earth =  cos(angle)*u_grid + sin(angle)*v_grid
        v_earth = -sin(angle)*u_grid + cos(angle)*v_grid

    cone = sin(38.5 deg) for the tangent HRRR projection; LoV = -97.5 deg. Rotation is
    magnitude-preserving. Verified against GRIB2 GDT 3.30 octet-47 bit-5 = grid-relative.
    """
    angle = HRRR_CONE * np.radians(lon_deg - HRRR_LOV_DEG)
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    u_earth = cos_a * u_grid + sin_a * v_grid
    v_earth = -sin_a * u_grid + cos_a * v_grid
    return u_earth, v_earth


def wind_from_direction(u_east: np.ndarray, v_north: np.ndarray) -> np.ndarray:
    """Meteorological wind direction: degrees FROM, measured clockwise from true north."""
    return (270.0 - np.degrees(np.arctan2(v_north, u_east))) % 360.0
