"""gridMET daily surface meteorology and dead fuel moisture (CONUS, ~4 km).

Access (verified 2026-10-08): THREDDS NetCDF Subset Service on
``http://thredds.northwestknowledge.net:8080/thredds/ncss/MET/<var>/<var>_<year>.nc``
with ``var, north, south, east, west, time_start, time_end, accept=netcdf`` (NetCDF-3;
``accept=netcdf4`` returned "HDF error"). No authentication. Variables, units, and packing
(read from the files' DAS, e.g. fm100 uint16 * 0.1 %, tmmx * 0.1 + 220 K) are in VARIABLES;
the provider applies the scale/offset GDAL reports for each file rather than these values.

Temporal semantics (climatologylab.org/gridmet.html): a gridMET "day" is midnight to
midnight Mountain Standard Time, i.e. [D 07:00Z, D+1 07:00Z). gridMET is an analysis
product (observations), so a day is admissible only if ``day_end + assumed_latency <= as_of``.
Using the as_of day's value would leak afternoon weather into a morning forecast. Data
for the last ~60 days is preliminary and the archive has been reprocessed (e.g.
2022-08-01..2024-03-01), so historical values can differ from what was available then:
flagged ``archive_reprocessed_values``.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Annotated
from urllib.parse import urlencode

import numpy as np
import rasterio
from pydantic import Field, field_validator
from rasterio.crs import CRS

from wildfire.core.layers import BandInfo, Layer, LayerMeta, LayerRole, ValueKind
from wildfire.core.provenance import Provenance, SourceArtifact
from wildfire.core.temporal import TemporalInfo
from wildfire.data.alignment import SourceRaster, align
from wildfire.data.cache import bbox_tag
from wildfire.data.providers.base import (
    Fetched,
    LayerRequest,
    LayerUnavailable,
    Provider,
    ProviderParams,
)

log = logging.getLogger(__name__)

NCSS = "http://thredds.northwestknowledge.net:8080/thredds/ncss/MET"
DAY_START_UTC_HOUR = 7  # midnight MST
GRIDMET_EPOCH = date(1900, 1, 1)
FIRST_YEAR = 1979

# short name -> (NetCDF variable, output band name, units)
VARIABLES: dict[str, tuple[str, str, str]] = {
    "fm100": ("dead_fuel_moisture_100hr", "fm100", "%"),
    "fm1000": ("dead_fuel_moisture_1000hr", "fm1000", "%"),
    "vs": ("wind_speed", "wind_speed_10m", "m s-1"),
    "th": ("wind_from_direction", "wind_from_direction", "degree"),
    "tmmx": ("air_temperature", "tmax_2m", "K"),
    "tmmn": ("air_temperature", "tmin_2m", "K"),
    "rmin": ("relative_humidity", "rh_min", "%"),
    "rmax": ("relative_humidity", "rh_max", "%"),
    "pr": ("precipitation_amount", "precip_daily", "mm"),
    "erc": ("energy_release_component-g", "erc_fuel_model_g", "1"),
    "bi": ("burning_index_g", "bi_fuel_model_g", "1"),
    "vpd": ("mean_vapor_pressure_deficit", "vpd_mean", "kPa"),
}


def wind_to_uv(speed: np.ndarray, from_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Meteorological (speed, direction wind blows FROM) -> eastward u, northward v."""
    rad = np.deg2rad(from_deg)
    return -speed * np.sin(rad), -speed * np.cos(rad)


def uv_to_from_deg(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.asarray(np.rad2deg(np.arctan2(-u, -v)) % 360.0)


def day_window(d: date) -> tuple[datetime, datetime]:
    start = datetime(d.year, d.month, d.day, DAY_START_UTC_HOUR, tzinfo=UTC)
    return start, start + timedelta(days=1)


def admissible_days(as_of: datetime, n_days: int, latency: timedelta) -> list[date]:
    """The ``n_days`` most recent gridMET days fully ended and published by as_of (oldest first)."""
    if as_of.year < FIRST_YEAR:
        raise LayerUnavailable(f"gridMET starts in {FIRST_YEAR}")
    d = as_of.date()
    out: list[date] = []
    while len(out) < n_days:
        if day_window(d)[1] + latency <= as_of:
            out.append(d)
        d -= timedelta(days=1)
    return sorted(out)


class GridmetParams(ProviderParams):
    variables: tuple[str, ...] = ("fm100", "fm1000", "vs", "th", "tmmx", "rmin", "pr", "erc")
    days: Annotated[int, Field(ge=1, le=30)] = 3
    """Number of most recent admissible days; bands are named <var>_dminus<k>, k=1 newest."""
    assumed_latency_hours: Annotated[float, Field(ge=0)] = 24.0
    buffer_deg: Annotated[float, Field(ge=0, le=1)] = 0.1
    """Request margin so bilinear resampling at scene edges has 4 km neighbours."""
    ncss_base: str = NCSS

    @field_validator("variables")
    @classmethod
    def _known(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        unknown = set(v) - set(VARIABLES)
        if unknown:
            raise ValueError(
                f"unknown gridMET variables {sorted(unknown)}; known {sorted(VARIABLES)}"
            )
        if len(set(v)) != len(v):
            raise ValueError("duplicate variables")
        if "th" in v and "vs" not in v:
            raise ValueError("'th' (wind direction) requires 'vs': wind is resampled as u/v")
        return v


@dataclass(frozen=True)
class GridmetQuery:
    var: str
    year: int
    days: tuple[date, ...]


class Gridmet(Provider[GridmetQuery, GridmetParams]):
    name = "gridmet"
    params_model = GridmetParams

    def search(self, req: LayerRequest) -> Sequence[GridmetQuery]:
        p = self.parse_params(req)
        days = admissible_days(req.spec.as_of, p.days, timedelta(hours=p.assumed_latency_hours))
        if days[0].year < FIRST_YEAR:
            raise LayerUnavailable(f"gridMET starts in {FIRST_YEAR}")
        w, s, e, n = req.spec.grid.lonlat_bounds()
        if not (w >= -125.1 and e <= -66.9 and s >= 24.0 and n <= 49.5):
            raise LayerUnavailable("scene outside gridMET CONUS coverage")
        by_year: dict[int, list[date]] = {}
        for d in days:
            by_year.setdefault(d.year, []).append(d)
        return [
            GridmetQuery(v, y, tuple(ds)) for v in p.variables for y, ds in sorted(by_year.items())
        ]

    def _url(
        self, p: GridmetParams, q: GridmetQuery, bounds: tuple[float, float, float, float]
    ) -> str:
        w, s, e, n = bounds
        query = urlencode(
            {
                "var": VARIABLES[q.var][0],
                "north": f"{n:.4f}",
                "west": f"{w:.4f}",
                "east": f"{e:.4f}",
                "south": f"{s:.4f}",
                "time_start": f"{q.days[0].isoformat()}T00:00:00Z",
                "time_end": f"{q.days[-1].isoformat()}T00:00:00Z",
                "accept": "netcdf",
            }
        )
        return f"{p.ncss_base}/{q.var}/{q.var}_{q.year}.nc?{query}"

    def fetch(self, req: LayerRequest, items: Sequence[GridmetQuery]) -> list[Fetched]:
        p = self.parse_params(req)
        w, s, e, n = req.spec.grid.lonlat_bounds()
        b = p.buffer_deg
        bounds = (w - b, s - b, e + b, n + b)
        out = []
        for q in items:
            url = self._url(p, q, bounds)
            path = self.cache.path_for(
                "gridmet", q.var, bbox_tag(bounds, 3), f"{q.days[0]}_{q.days[-1]}.nc"
            )

            def _write(tmp: Path, url: str = url) -> None:
                body = self.http.get(url)
                if not body.startswith(b"CDF"):
                    raise ValueError(f"gridMET returned non-NetCDF content: {body[:80]!r}")
                tmp.write_bytes(body)

            art = self.cache.get_or_fetch(
                path,
                _write,
                SourceArtifact(identifier=f"gridmet/{q.var}/{q.days[0]}..{q.days[-1]}", url=url),
            )
            out.append(Fetched(path=path, artifact=art, item=q))
        return out

    def _read(self, f: Fetched) -> dict[date, SourceRaster]:
        q: GridmetQuery = f.item
        with rasterio.open(f.path) as src:
            if src.crs is not None and src.crs != CRS.from_epsg(4326):
                raise ValueError(f"{f.path}: unexpected CRS {src.crs}")
            tags = src.tags(1)
            if "EPSG:4326" not in tags.get("coordinate_system", ""):
                raise ValueError(f"{f.path}: coordinate_system attribute is not WGS84/EPSG:4326")
            out: dict[date, SourceRaster] = {}
            for band in range(1, src.count + 1):
                bt = src.tags(band)
                day = GRIDMET_EPOCH + timedelta(days=int(float(bt["NETCDF_DIM_day"])))
                if day not in q.days:
                    continue
                raw = src.read(band)
                nodata = (
                    src.nodata if src.nodata is not None else float(bt.get("_FillValue", 32767))
                )
                scale = float(bt.get("scale_factor", 1.0))
                offset = float(bt.get("add_offset", 0.0))
                phys = raw.astype(np.float32) * np.float32(scale) + np.float32(offset)
                phys[raw == nodata] = np.nan
                # rows may be south-up in the NetCDF; GDAL exposes a north-up transform
                out[day] = SourceRaster(phys[None], src.transform, CRS.from_epsg(4326), np.nan)
        missing = set(q.days) - set(out)
        if missing:
            raise ValueError(f"{f.path}: days missing from response: {sorted(missing)}")
        return out

    def build(self, req: LayerRequest, fetched: list[Fetched]) -> list[Layer]:
        p = self.parse_params(req)
        grid = req.spec.grid
        per_var: dict[str, dict[date, SourceRaster]] = {}
        for f in fetched:
            per_var.setdefault(f.item.var, {}).update(self._read(f))
        days = sorted({d for f in fetched for d in f.item.days}, reverse=True)
        data, valid, bands, used = [], [], [], set()

        def aligned(src: SourceRaster) -> tuple[np.ndarray, np.ndarray]:
            arr, ok, method = align(src, grid, ValueKind.CONTINUOUS)
            used.add(method.name)
            return arr[0], ok[0]

        for v in p.variables:
            nc, band_name, units = VARIABLES[v]
            for k, d in enumerate(days, start=1):
                if v == "th":
                    # Directions cannot be interpolated directly (350 and 10 deg average to 180):
                    # resample the u/v components of the (vs, th) vector, then recompute.
                    spd, dirn = per_var["vs"][d], per_var["th"][d]
                    u0, v0 = wind_to_uv(spd.data, dirn.data)
                    u_src = SourceRaster(u0, spd.transform, spd.crs, np.nan)
                    v_src = SourceRaster(v0, spd.transform, spd.crs, np.nan)
                    (u, ok_u), (vv, ok_v) = aligned(u_src), aligned(v_src)
                    arr = uv_to_from_deg(u, vv).astype(np.float32)
                    ok = ok_u & ok_v
                    arr[~ok] = np.nan
                else:
                    arr, ok = aligned(per_var[v][d])
                data.append(arr)
                valid.append(ok)
                start, _ = day_window(d)
                bands.append(
                    BandInfo(
                        name=f"{band_name}_dminus{k}",
                        units=units,
                        description=f"gridMET {nc} for day starting {start.isoformat()}",
                    )
                )
        first_start, _ = day_window(days[-1])
        _, last_end = day_window(days[0])
        temporal = TemporalInfo.observed(
            first_start,
            last_end,
            timedelta(hours=p.assumed_latency_hours),
            note="gridMET day = [D 07:00Z, D+1 07:00Z); only days ended + latency before as_of",
        )
        prov = Provenance(
            provider=self.name,
            dataset="gridMET",
            license="CC0 1.0 (climatologylab.org/gridmet.html)",
            citation="Abatzoglou, J.T. (2013) Int. J. Climatol. 33:121-131",
            sources=tuple(f.artifact for f in fetched),
        ).with_step(
            "scale_offset_and_align", resampling=sorted(used), days=[d.isoformat() for d in days]
        )
        return [
            Layer(
                meta=LayerMeta(
                    name=req.name,
                    role=LayerRole.INPUT,
                    value_kind=ValueKind.CONTINUOUS,
                    bands=tuple(bands),
                    temporal=temporal,
                    provenance=prov,
                    quality_flags=(
                        "coarse_4km_source",
                        "archive_reprocessed_values",
                        "wind_direction_resampled_as_uv",
                    ),
                ),
                data=np.stack(data).astype(np.float32),
                valid=np.stack(valid),
            )
        ]
