"""NOAA SMOPS blended surface soil moisture (Climate Data Record, 0.25 deg, daily, global).

Access (verified 2026-10-08): NOAA CoastWatch ERDDAP griddap, dataset ``noaacwSMcdrDaily``
("Soil Moisture, NOAA Soil Moisture Products System (SMOPS) Climate Data Record, 25km,
Global, Daily"). No authentication. A subset is requested as NetCDF-3 via::

    https://coastwatch.noaa.gov/erddap/griddap/noaacwSMcdrDaily.nc?sm[(t0):1:(t1)][(latN):1:(latS)][(lonW):1:(lonE)]

The ``sm`` variable is blended satellite surface soil moisture (SMAP, SMOS, AMSR2, ASCAT,
GMI ...) in m^3 m-3, ``_FillValue`` -9999.0, ``standard_name``
``volume_fraction_of_condensed_water_in_soil``. Coordinates are geographic WGS84
(longitude -179.875..179.875, latitude 89.875..-89.875, both 0.25 deg); GDAL reports no CRS
for the NetCDF, so EPSG:4326 is asserted from the coordinate variables. The CDR time axis is
evenly spaced at 1 day, each step stamped D 00:00:00Z, and covers 2002-07-01..2022-12-31.

Temporal semantics: SMOPS blends all retrievals attributable to a UTC day, so the value
stamped D 00:00:00Z is treated as describing the window [D 00:00Z, D+1 00:00Z) (same leakage
guard as gridMET, but on UTC day boundaries). A day is admissible only if
``day_end + assumed_latency <= as_of``. The product used here is the *reprocessed* CDR
(Yin et al. 2022, doi:10.3390/rs14071700), whose values can differ from what the operational
near-real-time SMOPS would have shown at the time; this is flagged ``cdr_reprocessed_values``
and the assumed latency is a proxy for the NRT availability, not the CDR release date. SMOPS
has retrieval gaps (no overpass, frozen/snow, dense vegetation, RFI); gaps come through as
``_FillValue`` and are never filled.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Annotated
from urllib.parse import quote

import numpy as np
import rasterio
from pydantic import Field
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

ERDDAP_BASE = "https://coastwatch.noaa.gov/erddap/griddap"
DATASET_ID = "noaacwSMcdrDaily"
VARIABLE = "sm"
FILL_VALUE = -9999.0
# Coverage of the reprocessed CDR, read from the dataset's time axis on 2026-10-08.
CDR_START = date(2002, 7, 1)
CDR_END = date(2022, 12, 31)
# Sanity bound on the pixel size GDAL derives from the NetCDF coordinate variables.
EXPECTED_RES_DEG = 0.25
RES_TOLERANCE = 0.02


def day_window(d: date) -> tuple[datetime, datetime]:
    """SMOPS UTC day D spans [D 00:00Z, D+1 00:00Z)."""
    start = datetime(d.year, d.month, d.day, tzinfo=UTC)
    return start, start + timedelta(days=1)


def admissible_days(as_of: datetime, n_days: int, latency: timedelta) -> list[date]:
    """The ``n_days`` most recent SMOPS days whose window ended + latency before as_of.

    Oldest first. Raises ``LayerUnavailable`` if the window reaches outside the CDR coverage.
    """
    d = as_of.date()
    out: list[date] = []
    guard = 0
    while len(out) < n_days:
        guard += 1
        if guard > n_days + 400:  # pragma: no cover - defensive, loop is otherwise bounded
            raise LayerUnavailable("SMOPS: could not find enough admissible days")
        if day_window(d)[1] + latency <= as_of:
            if d < CDR_START:
                raise LayerUnavailable(
                    f"SMOPS CDR coverage starts {CDR_START.isoformat()}; "
                    f"requested day {d.isoformat()} is earlier"
                )
            if d > CDR_END:
                raise LayerUnavailable(
                    f"SMOPS CDR coverage ends {CDR_END.isoformat()} (reprocessed archive); "
                    f"day {d.isoformat()} needs the operational NRT product, which is not wired up"
                )
            out.append(d)
        d -= timedelta(days=1)
    return sorted(out)


class SmopsParams(ProviderParams):
    days: Annotated[int, Field(ge=1, le=30)] = 3
    """Number of most recent admissible days; bands are soil_moisture_dminus<k>, k=1 newest."""
    assumed_latency_hours: Annotated[float, Field(ge=0)] = 24.0
    buffer_deg: Annotated[float, Field(ge=0, le=5)] = 0.5
    """Request margin (>= 2 cells) so resampling at scene edges has 0.25 deg neighbours."""
    erddap_base: str = ERDDAP_BASE
    dataset_id: str = DATASET_ID


@dataclass(frozen=True)
class SmopsQuery:
    days: tuple[date, ...]


class Smops(Provider[SmopsQuery, SmopsParams]):
    name = "smops_soil_moisture"
    params_model = SmopsParams

    def search(self, req: LayerRequest) -> Sequence[SmopsQuery]:
        p = self.parse_params(req)
        days = admissible_days(req.spec.as_of, p.days, timedelta(hours=p.assumed_latency_hours))
        return [SmopsQuery(tuple(days))]

    def _bounds(self, req: LayerRequest, p: SmopsParams) -> tuple[float, float, float, float]:
        w, s, e, n = req.spec.grid.lonlat_bounds()
        b = p.buffer_deg
        return (
            max(w - b, -179.875),
            max(s - b, -89.875),
            min(e + b, 179.875),
            min(n + b, 89.875),
        )

    def _url(self, p: SmopsParams, q: SmopsQuery, bounds: tuple[float, float, float, float]) -> str:
        w, s, e, n = bounds
        t0 = f"{q.days[0].isoformat()}T00:00:00Z"
        t1 = f"{q.days[-1].isoformat()}T00:00:00Z"
        # griddap subset is positional: [time][latitude(desc)][longitude(asc)].
        subset = f"[({t0}):1:({t1})][({n:.4f}):1:({s:.4f})][({w:.4f}):1:({e:.4f})]"
        return f"{p.erddap_base}/{p.dataset_id}.nc?{VARIABLE}{quote(subset)}"

    def fetch(self, req: LayerRequest, items: Sequence[SmopsQuery]) -> list[Fetched]:
        p = self.parse_params(req)
        bounds = self._bounds(req, p)
        out: list[Fetched] = []
        for q in items:
            url = self._url(p, q, bounds)
            path = self.cache.path_for(
                "smops",
                p.dataset_id,
                bbox_tag(bounds, 3),
                f"{q.days[0]}_{q.days[-1]}.nc",
            )

            def _write(tmp: Path, url: str = url) -> None:
                body = self.http.get(url)
                if not body.startswith(b"CDF"):
                    raise ValueError(f"SMOPS returned non-NetCDF content: {body[:80]!r}")
                tmp.write_bytes(body)

            art = self.cache.get_or_fetch(
                path,
                _write,
                SourceArtifact(identifier=f"{p.dataset_id}/{q.days[0]}..{q.days[-1]}", url=url),
            )
            out.append(Fetched(path=path, artifact=art, item=q))
        return out

    def _read(self, f: Fetched) -> dict[date, SourceRaster]:
        q: SmopsQuery = f.item
        out: dict[date, SourceRaster] = {}
        with rasterio.open(f.path) as src:
            if src.crs is not None and src.crs != CRS.from_epsg(4326):
                raise ValueError(f"{f.path}: unexpected CRS {src.crs}")
            rx, ry = abs(src.transform.a), abs(src.transform.e)
            if abs(rx - EXPECTED_RES_DEG) > RES_TOLERANCE or abs(ry - EXPECTED_RES_DEG) > (
                RES_TOLERANCE
            ):
                raise ValueError(
                    f"{f.path}: pixel size {rx:.4f}x{ry:.4f} deg is not SMOPS 0.25 deg"
                )
            w, s, e, n = src.bounds
            if not (-180.1 <= w < e <= 180.1 and -90.1 <= s < n <= 90.1):
                raise ValueError(f"{f.path}: geographic bounds {src.bounds} out of range")
            for band in range(1, src.count + 1):
                bt = src.tags(band)
                epoch = bt.get("NETCDF_DIM_time")
                if epoch is None:
                    raise ValueError(f"{f.path}: band {band} has no NETCDF_DIM_time tag")
                day = datetime.fromtimestamp(int(float(epoch)), UTC).date()
                if day not in q.days:
                    continue
                raw = src.read(band).astype(np.float32)
                nodata = src.nodata if src.nodata is not None else FILL_VALUE
                phys = raw.copy()
                phys[raw == np.float32(nodata)] = np.nan
                if np.isfinite(phys).any():
                    finite = phys[np.isfinite(phys)]
                    if float(finite.min()) < 0.0 or float(finite.max()) > 1.0:
                        raise ValueError(
                            f"{f.path}: soil moisture outside [0,1] m3 m-3 "
                            f"({float(finite.min())}..{float(finite.max())})"
                        )
                out[day] = SourceRaster(phys[None], src.transform, CRS.from_epsg(4326), np.nan)
        missing = set(q.days) - set(out)
        if missing:
            raise ValueError(f"{f.path}: days missing from response: {sorted(missing)}")
        return out

    def build(self, req: LayerRequest, fetched: list[Fetched]) -> list[Layer]:
        p = self.parse_params(req)
        grid = req.spec.grid
        per_day: dict[date, SourceRaster] = {}
        for f in fetched:
            per_day.update(self._read(f))
        days = sorted(per_day, reverse=True)
        data: list[np.ndarray] = []
        valid: list[np.ndarray] = []
        bands: list[BandInfo] = []
        used: set[str] = set()
        for k, d in enumerate(days, start=1):
            arr, ok, method = align(per_day[d], grid, ValueKind.CONTINUOUS)
            used.add(method.name)
            start, _ = day_window(d)
            data.append(arr[0])
            valid.append(ok[0])
            bands.append(
                BandInfo(
                    name=f"soil_moisture_dminus{k}",
                    units="m3 m-3",
                    description=(
                        f"SMOPS blended surface soil moisture for UTC day starting "
                        f"{start.isoformat()}"
                    ),
                )
            )
        first_start, _ = day_window(days[-1])
        _, last_end = day_window(days[0])
        temporal = TemporalInfo.observed(
            first_start,
            last_end,
            timedelta(hours=p.assumed_latency_hours),
            note=(
                "SMOPS day = [D 00:00Z, D+1 00:00Z); only days ended + latency before as_of. "
                "Reprocessed CDR values are a proxy for operational NRT availability."
            ),
        )
        prov = Provenance(
            provider=self.name,
            dataset=p.dataset_id,
            dataset_version="SMOPS CDR (noaacwSMcdrDaily)",
            license="US Government work / NOAA open data (public domain)",
            citation=(
                "Yin, J. et al. (2022) A Long-Term Global Daily Soil Moisture Dataset "
                "Derived from SMOPS (2002-2022). Remote Sens. 14, 1700. "
                "doi:10.3390/rs14071700"
            ),
            sources=tuple(f.artifact for f in fetched),
        ).with_step(
            "mask_fill_and_align",
            resampling=sorted(used),
            days=[d.isoformat() for d in days],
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
                        "coarse_25km_source",
                        "cdr_reprocessed_values",
                        "smops_retrieval_gaps_not_filled",
                    ),
                ),
                data=np.stack(data).astype(np.float32),
                valid=np.stack(valid),
            )
        ]
