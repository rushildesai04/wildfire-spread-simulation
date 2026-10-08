"""HRRR (High-Resolution Rapid Refresh) 3 km CONUS surface forecast weather.

Source (verified 2026-10-08): the NOAA Open Data public S3 bucket
``noaa-hrrr-bdp-pds`` served anonymously over HTTPS::

    https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.YYYYMMDD/conus/hrrr.tHHz.wrfsfcfFF.grib2

Each ``.grib2`` has a sidecar ``.grib2.idx`` text index whose lines are
``num:byte_offset:d=YYYYMMDDHH:ELEMENT:LEVEL:FORECAST:`` (e.g.
``77:50922944:d=2021082800:UGRD:10 m above ground:1 hour fcst:``). Only the GRIB
messages we need are fetched, via HTTP Range requests on the byte offsets in that index
(message end = next message's start - 1). Verified against the live bucket on 2026-10-08.

Verified facts (live bucket + GRIB2 bytes, 2026-10-08):

* Forecast horizon depends on the cycle: 00/06/12/18 UTC runs reach f48; every other
  hourly cycle reaches f18 (``t01z f19`` and ``t07z f19`` return HTTP 404, ``t00z f48``
  returns 200, ``t00z f49`` returns 404).
* Surface/near-surface elements and levels: UGRD/VGRD ``10 m above ground``,
  TMP/RH ``2 m above ground``, GUST ``surface``, APCP ``surface``. Instantaneous elements
  use the ``N hour fcst`` descriptor (``anl`` at f00); APCP uses accumulation descriptors,
  with the 1-hour bucket ``{N-1}-{N} hour acc fcst`` present for every lead N>=1
  (``0-1 hour acc fcst`` at f01).
* The grid is Lambert conformal (GDAL reads it from the file): sphere R=6371229 m,
  lat_0=38.5, lon_0=-97.5, standard parallels 38.5/38.5, 3 km spacing, 1799x1059.
* HRRR 10 m winds are GRID-RELATIVE: GRIB2 Grid Definition Template 3.30 octet 47
  (resolution-and-component flags) has bit 5 (0x08) set, i.e. "resolved u/v relative to the
  defined grid" (WMO GRIB2 Flag Table 3.3). They are rotated to earth-relative here before
  reprojection using the standard NCEP Lambert rotation (see ``rotate_to_earth_relative``).
* The full f01 file's S3 ``Last-Modified`` for the 2021-08-28 00Z cycle was
  ``Sat, 28 Aug 2021 00:54:03 GMT`` (HEAD). ``Last-Modified`` is recorded as provenance
  evidence only; ``available_at`` is derived from the latency rule because archive objects
  can be rewritten (so their timestamps are not a trustworthy "known-at" time).
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Annotated

import httpx
import numpy as np
import rasterio
from pydantic import Field, model_validator
from rasterio.crs import CRS as RioCRS
from rasterio.transform import xy as transform_xy
from rasterio.warp import transform as warp_transform
from rasterio.windows import Window, from_bounds

from wildfire.core.grid import GridSpec
from wildfire.core.layers import BandInfo, Layer, LayerMeta, LayerRole, ValueKind
from wildfire.core.provenance import Provenance, SourceArtifact
from wildfire.core.temporal import AvailabilityBasis, TemporalInfo, TemporalKind
from wildfire.data.alignment import SourceRaster, align
from wildfire.data.providers.base import (
    Fetched,
    LayerRequest,
    LayerUnavailable,
    Provider,
    ProviderParams,
)
from wildfire.data.providers.raster_io import grid_tag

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

# element -> (level string in the idx, kind, units, short band base name)
VAR_SPECS: dict[str, tuple[str, str, str, str]] = {
    "UGRD": ("10 m above ground", "inst", "m s-1", "u10"),
    "VGRD": ("10 m above ground", "inst", "m s-1", "v10"),
    "TMP": ("2 m above ground", "inst", "K", "t2m"),
    "RH": ("2 m above ground", "inst", "%", "rh2m"),
    "GUST": ("surface", "inst", "m s-1", "gust"),
    "APCP": ("surface", "acc", "kg m-2", "apcp"),
}
DEFAULT_VARIABLES = ("UGRD", "VGRD", "TMP", "RH", "GUST", "APCP")


class HrrrFormatError(ValueError):
    """The .idx sidecar did not parse as a FIELDS-strict HRRR GRIB index."""


class HrrrParams(ProviderParams):
    variables: tuple[str, ...] = DEFAULT_VARIABLES
    lead_hours_step: Annotated[int, Field(ge=1, le=48)] = 3
    max_lead_hours: Annotated[int, Field(ge=1, le=48)] | None = None
    """Forecast reach measured from as_of. Defaults to the scene's longest target horizon."""
    assumed_latency_hours: Annotated[float, Field(ge=0)] = 2.0
    """HRRR operational dissemination: the f01 file is posted ~0.9 h after the cycle and the
    full run (through f48) within ~2 h, so 2 h is a conservative known-at bound for the
    needed leads; being conservative here only ever selects an older, safe cycle."""

    @model_validator(mode="after")
    def _check(self) -> HrrrParams:
        unknown = [v for v in self.variables if v not in VAR_SPECS]
        if unknown:
            raise ValueError(f"unknown HRRR variables {unknown}; known: {sorted(VAR_SPECS)}")
        if not self.variables:
            raise ValueError("at least one variable is required")
        if ("UGRD" in self.variables) != ("VGRD" in self.variables):
            raise ValueError("UGRD and VGRD must be requested together (needed to derive wind)")
        return self


@dataclass(frozen=True)
class HrrrLead:
    """One forecast hour of the chosen cycle and its offset (hours after as_of)."""

    cycle: datetime
    cycle_lead_h: int
    offset_h: int

    @property
    def file_url(self) -> str:
        d = self.cycle.strftime("%Y%m%d")
        fname = f"hrrr.t{self.cycle.hour:02d}z.wrfsfcf{self.cycle_lead_h:02d}.grib2"
        return f"{HRRR_BASE}/hrrr.{d}/conus/{fname}"


@dataclass(frozen=True)
class FetchedMsg:
    lead: HrrrLead
    element: str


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


def find_message(entries: list[_IdxEntry], element: str, cycle_lead: int) -> _IdxEntry:
    level = VAR_SPECS[element][0]
    want = _descriptor(element, cycle_lead)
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


class HrrrAws(Provider[HrrrLead, HrrrParams]):
    name = "hrrr_aws"
    params_model = HrrrParams

    def _max_lead(self, req: LayerRequest, p: HrrrParams) -> int:
        if p.max_lead_hours is not None:
            return p.max_lead_hours
        horizons = req.spec.target_horizons_h
        return math.ceil(max(horizons)) if horizons else 24

    def search(self, req: LayerRequest) -> Sequence[HrrrLead]:
        p = self.parse_params(req)
        as_of = req.spec.as_of
        max_lead = self._max_lead(req, p)
        cycle = select_cycle(as_of, p.assumed_latency_hours, max_lead)
        leads = plan_leads(as_of, cycle, p.lead_hours_step, max_lead)
        log.info(
            "hrrr: cycle %sz, horizon f%d, %d lead(s) f%02d..f%02d",
            cycle.strftime("%Y%m%dT%H"),
            cycle_horizon_h(cycle),
            len(leads),
            leads[0].cycle_lead_h,
            leads[-1].cycle_lead_h,
        )
        return leads

    def _head_last_modified(self, url: str) -> str | None:
        """Best-effort S3 HEAD for evidence only (available_at comes from the latency rule).

        Uses the shared HttpClient's transport (so tests inject it and the live test hits S3)
        via its configured httpx client; failures are logged and ignored, never fatal.
        """
        try:
            headers = self.http.head(url)
            if headers is None:
                log.warning("hrrr HEAD %s failed (evidence skipped)", url)
                return None
            return headers.get("Last-Modified")
        except httpx.HTTPError as exc:  # evidence only; must not break the fetch
            log.warning("hrrr HEAD %s failed: %s (evidence skipped)", url, type(exc).__name__)
            return None

    def fetch(self, req: LayerRequest, items: Sequence[HrrrLead]) -> list[Fetched]:
        p = self.parse_params(req)
        tag = grid_tag(req.spec.grid)
        out: list[Fetched] = []
        idx_cache: dict[str, list[_IdxEntry]] = {}
        head_cache: dict[str, str | None] = {}
        for lead in items:
            url = lead.file_url
            if url not in idx_cache:
                body = self.http.get(url + ".idx").decode("utf-8", errors="strict")
                idx_cache[url] = parse_idx(body)
                head_cache[url] = self._head_last_modified(url)
            entries = idx_cache[url]
            for element in p.variables:
                e = find_message(entries, element, lead.cycle_lead_h)
                rng = f"bytes={e.offset}-" + ("" if e.end is None else str(e.end))
                path = self.cache.path_for(
                    "hrrr",
                    lead.cycle.strftime("%Y%m%d_%Hz"),
                    f"f{lead.cycle_lead_h:02d}",
                    f"{VAR_SPECS[element][3]}__{tag}.grib2",
                )
                artifact = SourceArtifact(
                    identifier=f"{lead.cycle.strftime('%Y%m%dT%Hz')}/f{lead.cycle_lead_h:02d}/{element}",
                    url=url,
                    extra={
                        "byte_range": rng,
                        "idx_element": element,
                        "idx_level": e.level,
                        "idx_forecast": e.fcst,
                        "s3_last_modified": head_cache[url],
                        "offset_hours_from_as_of": lead.offset_h,
                    },
                )

                def _write(tmp: Path, url: str = url, rng: str = rng) -> None:
                    data = self.http.get(url, headers={"Range": rng})
                    if not data.startswith((b"GRIB", b"II", b"MM")):
                        raise HrrrFormatError(f"range {rng} of {url} is not a GRIB/raster message")
                    tmp.write_bytes(data)

                art = self.cache.get_or_fetch(path, _write, artifact)
                out.append(
                    Fetched(path=path, artifact=art, item=FetchedMsg(lead=lead, element=element))
                )
        return out

    def build(self, req: LayerRequest, fetched: list[Fetched]) -> list[Layer]:
        p = self.parse_params(req)
        grid = req.spec.grid
        by_key: dict[tuple[int, str], Fetched] = {}
        leads: dict[int, HrrrLead] = {}
        for f in fetched:
            msg: FetchedMsg = f.item
            by_key[(msg.lead.offset_h, msg.element)] = f
            leads[msg.lead.offset_h] = msg.lead
        offsets = sorted(leads)
        cycle = leads[offsets[0]].cycle

        triples: list[tuple[BandInfo, np.ndarray, np.ndarray]] = []
        for off in offsets:
            triples.extend(self._offset_bands(p, off, by_key, grid, req.spec.as_of))
        bands = [t[0] for t in triples]
        data = [t[1] for t in triples]
        valids = [t[2] for t in triples]

        valid_start = req.spec.as_of + timedelta(hours=offsets[0])
        valid_end = req.spec.as_of + timedelta(hours=offsets[-1])
        temporal = TemporalInfo(
            kind=TemporalKind.FORECAST,
            issued_at=cycle,
            valid_start=valid_start,
            valid_end=valid_end,
            available_at=cycle + timedelta(hours=p.assumed_latency_hours),
            availability_basis=AvailabilityBasis.ASSUMED_LATENCY,
            note="available_at = cycle + assumed_latency_hours (S3 Last-Modified kept as "
            "provenance evidence only; archive timestamps can be rewritten)",
        )
        prov = (
            Provenance(
                provider=self.name,
                dataset="hrrr.wrfsfc",
                dataset_version="HRRRv4 (conus wrfsfc) NOAA Open Data on AWS",
                license="U.S. Government work / NOAA open data (public domain)",
                citation="NOAA/NCEP High-Resolution Rapid Refresh (HRRR), noaa-hrrr-bdp-pds",
                sources=tuple(f.artifact for f in fetched),
            )
            .with_step(
                "select_cycle",
                cycle=cycle.isoformat(),
                horizon_h=cycle_horizon_h(cycle),
                assumed_latency_hours=p.assumed_latency_hours,
                leads_f=[leads[o].cycle_lead_h for o in offsets],
            )
            .with_step(
                "rotate_winds_to_earth_relative", reference="NCEP LCC rotation; cone=sin(38.5)"
            )
            .with_step(
                "align", grid_crs=grid.crs, resolution_m=grid.resolution_m, resampling="bilinear"
            )
        )
        flags = ("winds_rotated_to_earth_relative", "coarse_3km_source", "forecast_lead_from_cycle")
        return [
            Layer(
                meta=LayerMeta(
                    name=req.name,
                    role=LayerRole.INPUT,
                    value_kind=ValueKind.CONTINUOUS,
                    bands=tuple(bands),
                    temporal=temporal,
                    provenance=prov,
                    quality_flags=flags,
                ),
                data=np.stack(data).astype(np.float32),
                valid=np.stack(valids),
            )
        ]

    def _offset_bands(
        self,
        p: HrrrParams,
        off: int,
        by_key: dict[tuple[int, str], Fetched],
        grid: GridSpec,
        as_of: datetime,
    ) -> list[tuple[BandInfo, np.ndarray, np.ndarray]]:
        """Align every requested variable at one offset, plus derived wind, onto the grid."""
        suffix = f"f{off:02d}"
        out: list[tuple[BandInfo, np.ndarray, np.ndarray]] = []

        def emit(name: str, units: str, desc: str, arr: np.ndarray, ok: np.ndarray) -> None:
            clean = arr.astype(np.float32).copy()
            clean[~ok] = np.nan
            out.append((BandInfo(name=name, units=units, description=desc), clean, ok))

        def align_var(element: str) -> tuple[np.ndarray, np.ndarray]:
            a, ok, _ = align(self._read_clip(by_key[(off, element)].path, grid), grid, _CONT)
            return a[0], ok[0]

        if "UGRD" in p.variables:  # validator guarantees VGRD is present too
            u_src = self._read_clip(by_key[(off, "UGRD")].path, grid)
            v_src = self._read_clip(by_key[(off, "VGRD")].path, grid)
            ue, ve = rotate_to_earth_relative(u_src.data[0], v_src.data[0], self._lon_grid(u_src))
            ua, u_ok, _ = align(
                SourceRaster(ue[None], u_src.transform, u_src.crs, np.nan), grid, _CONT
            )
            va, v_ok, _ = align(
                SourceRaster(ve[None], v_src.transform, v_src.crs, np.nan), grid, _CONT
            )
            u2, v2, wok = ua[0], va[0], u_ok[0] & v_ok[0]
            emit(
                f"u10_{suffix}",
                "m s-1",
                f"10 m earth-relative eastward wind at as_of+{off}h",
                u2,
                u_ok[0],
            )
            emit(
                f"v10_{suffix}",
                "m s-1",
                f"10 m earth-relative northward wind at as_of+{off}h",
                v2,
                v_ok[0],
            )
            emit(
                f"wind_speed_{suffix}",
                "m s-1",
                f"10 m wind speed at as_of+{off}h",
                np.hypot(u2, v2),
                wok,
            )
            emit(
                f"wind_from_direction_{suffix}",
                "degree",
                f"met wind direction (from, true N) at as_of+{off}h",
                wind_from_direction(u2, v2),
                wok,
            )

        for element in p.variables:
            if element in ("UGRD", "VGRD"):
                continue  # handled (and rotated to earth-relative) above
            base, units, level = VAR_SPECS[element][3], VAR_SPECS[element][2], VAR_SPECS[element][0]
            arr, ok = align_var(element)
            emit(f"{base}_{suffix}", units, f"HRRR {element} {level} at as_of+{off}h", arr, ok)
        return out

    @staticmethod
    def _read_clip(path: Path, grid: GridSpec) -> SourceRaster:
        """Window-read band 1 of a cached GRIB message to the scene footprint (+margin).

        GRIB_NORMALIZE_UNITS=NO keeps GRIB-native units (GDAL otherwise rewrites temperature
        from kelvin to celsius), so TMP stays in K as declared on the output band.
        """
        with rasterio.Env(GRIB_NORMALIZE_UNITS="NO"), rasterio.open(path) as src:
            w, s, e, n = grid.bounds_in(src.crs)
            rx, ry = abs(src.transform.a), abs(src.transform.e)
            w, s, e, n = (
                w - WINDOW_MARGIN_PX * rx,
                s - WINDOW_MARGIN_PX * ry,
                e + WINDOW_MARGIN_PX * rx,
                n + WINDOW_MARGIN_PX * ry,
            )
            sw, ss, se, sn = src.bounds
            if w >= se or e <= sw or s >= sn or n <= ss:
                raise LayerUnavailable(f"HRRR message {path.name} does not cover the scene")
            win = from_bounds(
                max(w, sw), max(s, ss), min(e, se), min(n, sn), transform=src.transform
            )
            win = win.round_offsets(op="floor").round_lengths(op="ceil")
            win = win.intersection(Window(0, 0, src.width, src.height))
            arr = src.read(1, window=win).astype(np.float64)
            transform = src.window_transform(win)
            crs = src.crs
            nodata = src.nodata
        if nodata is not None:
            arr = np.where(arr == nodata, np.nan, arr)
        return SourceRaster(arr[None], transform, crs, np.nan)

    @staticmethod
    def _lon_grid(src: SourceRaster) -> np.ndarray:
        """Longitudes (deg) of every pixel centre of ``src`` in its native CRS."""
        h, w = src.data.shape[1:]
        cols, rows = np.meshgrid(np.arange(w), np.arange(h))
        xs, ys = transform_xy(src.transform, rows.ravel(), cols.ravel(), offset="center")
        lons, _ = warp_transform(src.crs, RioCRS.from_epsg(4326), list(xs), list(ys))
        return np.asarray(lons, dtype=np.float64).reshape(h, w)
