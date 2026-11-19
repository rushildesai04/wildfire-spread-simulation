"""GOES-R ABI Fire/Hot Spot Characterization (FDC): high-cadence thermal fire evidence.

Access (verified 2026-10-08): NOAA Open Data public buckets ``noaa-goes16``, ``noaa-goes17``,
``noaa-goes18`` (no auth). CONUS product prefix ``ABI-L2-FDCC/<year>/<doy>/<hour>/``,
listed with ``?list-type=2&prefix=...``. File names encode scan start/end and product
creation time, e.g. ``OR_ABI-L2-FDCC-M6_G17_s20212402301177_e20212402303550_c20212402304151.nc``
(the creation time ``c`` is used as a REPORTED availability time). GDAL reads the
``Mask`` (int16 class codes, fill -99) and ``Power`` (FRP, MW, fill -9) subdatasets with the
geostationary CRS and a 2 km (nadir) geotransform.

Satellite choice: GOES-16 (East) for eastern fires; GOES-17 (West) until early 2023, then
GOES-18. View zenith angles over the West make East-satellite pixels larger and less
sensitive, so choose the satellite for the region explicitly.

Per scan, the CONUS file (~0.4 MB) is downloaded, clipped to the scene in its native
geostationary grid, and only the clip is cached. Outputs (continuous, nearest resampling
so 2-4 km pixel footprints are not smeared into fake gradients):

* ``detections``: number of scans in the window classifying the pixel as fire
* ``frp_max_mw``: maximum fire radiative power over those scans (0 where none)
* ``hours_since_detection``: as_of minus the last detecting scan's end; censored at the
  lookback where never detected (flagged)

Valid = pixel processed (not off-earth / block-out / fill) in at least one scan.
"""

from __future__ import annotations

import logging
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import quote

import numpy as np
import rasterio
from pydantic import Field
from rasterio.enums import Resampling
from rasterio.errors import WindowError
from rasterio.io import MemoryFile
from rasterio.transform import Affine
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

BUCKETS = {"goes16": "noaa-goes16", "goes17": "noaa-goes17", "goes18": "noaa-goes18"}
PRODUCT = "ABI-L2-FDCC"
MAX_LIST_KEYS = 1000
MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_SCANS = 400
_NAME = re.compile(
    r"^OR_ABI-L2-FDCC-M\d_G(?P<sat>\d\d)_s(?P<s>\d{14})_e(?P<e>\d{14})_c(?P<c>\d{14})\.nc$"
)
# Mask codes that are not "processed": unprocessed, off-earth, LZA/SZA block-out.
UNPROCESSED = frozenset({0, 40, 50, 60})


class GoesFormatError(ValueError):
    pass


def parse_goes_time(token: str) -> datetime:
    """``YYYYDDDHHMMSSt`` (t = tenths of a second) -> UTC datetime."""
    if not re.fullmatch(r"\d{14}", token):
        raise GoesFormatError(f"bad GOES time token {token!r}")
    year, doy = int(token[:4]), int(token[4:7])
    hh, mm, ss, tenth = int(token[7:9]), int(token[9:11]), int(token[11:13]), int(token[13])
    if not (1 <= doy <= 366 and hh < 24 and mm < 60 and ss < 61):
        raise GoesFormatError(f"bad GOES time token {token!r}")
    return datetime(year, 1, 1, tzinfo=UTC) + timedelta(
        days=doy - 1, hours=hh, minutes=mm, seconds=ss, milliseconds=100 * tenth
    )


@dataclass(frozen=True)
class Scan:
    key: str
    start: datetime
    end: datetime
    created: datetime


def parse_listing(xml_bytes: bytes) -> tuple[list[Scan], str | None]:
    """Parse an S3 ListObjectsV2 page -> (scans, continuation token)."""
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as exc:
        raise GoesFormatError("listing is not XML") from exc
    ns = {"s3": root.tag.split("}")[0].strip("{")} if root.tag.startswith("{") else {}
    p = "s3:" if ns else ""
    scans = []
    for c in root.findall(f"{p}Contents", ns):
        key = c.findtext(f"{p}Key", default="", namespaces=ns)
        m = _NAME.match(key.rsplit("/", 1)[-1])
        if not m:
            continue
        scans.append(
            Scan(key, parse_goes_time(m["s"]), parse_goes_time(m["e"]), parse_goes_time(m["c"]))
        )
    token = root.findtext(f"{p}NextContinuationToken", default=None, namespaces=ns)
    return scans, token


class GoesFdcParams(ProviderParams):
    satellite: Literal["goes16", "goes17", "goes18"]
    lookback_hours: Annotated[float, Field(gt=0, le=48)] = 6.0
    fire_codes: tuple[int, ...] = (10, 11, 12, 13, 30, 31, 32, 33)
    """Default: good/saturated/cloud-contaminated/high-probability (+ temporally filtered).
    Medium/low probability (14, 15, 34, 35) excluded by default."""
    max_scans: Annotated[int, Field(ge=1, le=MAX_SCANS)] = 96


class GoesFdc(Provider[Scan, GoesFdcParams]):
    name = "goes_fdc"
    params_model = GoesFdcParams

    def _base(self, p: GoesFdcParams) -> str:
        return f"https://{BUCKETS[p.satellite]}.s3.amazonaws.com"

    def search(self, req: LayerRequest) -> Sequence[Scan]:
        p = self.parse_params(req)
        as_of = req.spec.as_of
        start = as_of - timedelta(hours=p.lookback_hours)
        scans: list[Scan] = []
        hour = start.replace(minute=0, second=0, microsecond=0)
        while hour <= as_of:
            prefix = f"{PRODUCT}/{hour:%Y}/{hour.timetuple().tm_yday:03d}/{hour:%H}/"
            token: str | None = None
            while True:
                q = f"?list-type=2&max-keys={MAX_LIST_KEYS}&prefix={prefix}"
                if token:
                    q += f"&continuation-token={quote(token)}"
                page, token = parse_listing(self.http.get(self._base(p) + "/" + q))
                scans += page
                if not token:
                    break
            hour += timedelta(hours=1)
        # admissible: scan started in window and product created by as_of
        ok = sorted(
            {s.key: s for s in scans if start <= s.start and s.created <= as_of}.values(),
            key=lambda s: s.start,
        )
        dropped = sum(1 for s in scans if start <= s.start and s.created > as_of)
        if dropped:
            log.info("goes_fdc: dropped %d scan(s) created after as_of", dropped)
        return ok[-p.max_scans :]

    def fetch(self, req: LayerRequest, items: Sequence[Scan]) -> list[Fetched]:
        p = self.parse_params(req)
        grid = req.spec.grid
        out = []
        for scan in items:
            fname = scan.key.rsplit("/", 1)[-1]
            path = self.cache.path_for(
                "goes",
                f"{p.satellite}-{PRODUCT}",
                fname.removesuffix(".nc"),
                f"{grid_tag(grid)}.tif",
            )
            url = f"{self._base(p)}/{scan.key}"

            def _write(tmp: Path, url: str = url) -> None:
                body = self.http.get(url)
                if len(body) > MAX_FILE_BYTES or not body.startswith(b"\x89HDF"):
                    raise GoesFormatError(f"unexpected FDC file at {url}")
                clip_fdc(body, grid, tmp)

            art = self.cache.get_or_fetch(
                path,
                _write,
                SourceArtifact(
                    identifier=fname,
                    url=url,
                    extra={
                        "scan_start": scan.start.isoformat(),
                        "scan_end": scan.end.isoformat(),
                        "created": scan.created.isoformat(),
                    },
                ),
            )
            out.append(Fetched(path=path, artifact=art, item=scan))
        return out

    def build(self, req: LayerRequest, fetched: list[Fetched]) -> list[Layer]:
        p = self.parse_params(req)
        grid = req.spec.grid
        as_of = req.spec.as_of
        detections = np.zeros(grid.shape, np.float32)
        frp = np.zeros(grid.shape, np.float32)
        last = np.full(grid.shape, np.nan, np.float32)
        processed = np.zeros(grid.shape, bool)
        for f in sorted(fetched, key=lambda f: f.item.start):
            with rasterio.open(f.path) as src:
                mask_src = SourceRaster(
                    src.read(1)[None].astype(np.int32), src.transform, src.crs, -99
                )
                pow_raw = src.read(2)
                pow_src = SourceRaster(pow_raw[None], src.transform, src.crs, None)
            codes, ok, _ = align(mask_src, grid, ValueKind.CATEGORICAL, Resampling.nearest)
            power, _, _ = align(pow_src, grid, ValueKind.CONTINUOUS, Resampling.nearest)
            c, okc = codes[0], ok[0]
            proc = okc & ~np.isin(c, tuple(UNPROCESSED))
            fire = proc & np.isin(c, p.fire_codes)
            processed |= proc
            detections += fire
            pw = np.where(fire & np.isfinite(power[0]) & (power[0] >= 0), power[0], 0.0)
            frp = np.maximum(frp, pw)
            last[fire] = (as_of - f.item.end).total_seconds() / 3600.0
        hours = np.where(np.isnan(last), p.lookback_hours, last).astype(np.float32)
        valid = np.broadcast_to(processed, (3, *grid.shape)).copy()
        data = np.stack([detections, frp, hours]).astype(np.float32)
        data[~valid] = np.nan
        scans = [f.item for f in fetched]
        temporal = TemporalInfo(
            kind=TemporalKind.OBSERVATION,
            valid_start=min(s.start for s in scans),
            valid_end=max(s.end for s in scans),
            available_at=max(s.created for s in scans),
            availability_basis=AvailabilityBasis.REPORTED,
            note="available_at = latest product creation time in file names",
        )
        prov = Provenance(
            provider=self.name,
            dataset=f"{p.satellite} {PRODUCT}",
            license="NOAA Open Data (public domain)",
            citation="GOES-R ABI L2+ Fire/Hot Spot Characterization (FDC), NOAA",
            sources=tuple(f.artifact for f in fetched),
        ).with_step(
            "composite_scans",
            n_scans=len(scans),
            fire_codes=list(p.fire_codes),
            resampling="nearest",
        )
        log.info(
            "goes_fdc: %d scan(s), %d fire pixel(s) on grid",
            len(scans),
            int((detections > 0).sum()),
        )
        return [
            Layer(
                meta=LayerMeta(
                    name=req.name,
                    role=LayerRole.INPUT,
                    value_kind=ValueKind.CONTINUOUS,
                    bands=(
                        BandInfo(name="detections", units="count"),
                        BandInfo(name="frp_max_mw", units="MW"),
                        BandInfo(
                            name="hours_since_detection",
                            units="h",
                            description=f"censored at {p.lookback_hours} h where not detected",
                        ),
                    ),
                    temporal=temporal,
                    provenance=prov,
                    quality_flags=(
                        "coarse_2km_nadir_pixels",
                        "hours_since_detection_right_censored",
                    ),
                ),
                data=data,
                valid=valid,
            )
        ]


def sector_window(
    bounds: tuple[float, float, float, float], transform: Affine, width: int, height: int
) -> Window:
    """Window of the scene bounds (plus a 2-pixel margin) on the sector grid.

    Raises LayerUnavailable when the scene lies entirely outside the sector, e.g. an
    eastern New Mexico box against the GOES-West CONUS sector, so the layer is recorded
    as missing instead of failing the whole scene.
    """
    w, s, e, n = bounds
    res = abs(transform.a)
    win = from_bounds(w - 2 * res, s - 2 * res, e + 2 * res, n + 2 * res, transform=transform)
    win = win.round_offsets(op="floor").round_lengths(op="ceil")
    try:
        return win.intersection(Window(0, 0, width, height))
    except WindowError as exc:
        raise LayerUnavailable(
            f"scene is outside the FDC sector ({width}x{height} pixels): {win}"
        ) from exc


def clip_fdc(body: bytes, grid: GridSpec, out: Path) -> None:
    """Clip Mask and Power from an in-memory FDC NetCDF to the scene (native GOES grid)."""
    with MemoryFile(body, ext=".nc") as mem:
        base = mem.name
        with rasterio.open(f"netcdf:{base}:Mask") as m, rasterio.open(f"netcdf:{base}:Power") as pw:
            if m.crs is None or m.transform.is_identity:
                raise GoesFormatError("FDC Mask has no georeferencing")
            win = sector_window(grid.bounds_in(m.crs), m.transform, m.width, m.height)
            mask = m.read(1, window=win)
            power = pw.read(1, window=win, masked=False).astype(np.float32)
            # Verified 2026-10-08: Power is float32, scale 1, offset 0, fill -9 (true MW).
            # Apply packing anyway if a future product version declares it.
            scale, offset = float(pw.scales[0]), float(pw.offsets[0])
            if (scale, offset) != (1.0, 0.0):
                fill = pw.nodata
                packed = power if fill is None else np.where(power == fill, np.nan, power)
                power = np.where(np.isnan(packed), -9.0, packed * scale + offset).astype(np.float32)
            profile = {
                "driver": "GTiff",
                "width": int(win.width),
                "height": int(win.height),
                "count": 2,
                "dtype": "float32",
                "crs": m.crs,
                "transform": m.window_transform(win),
                "compress": "deflate",
            }
    with rasterio.open(out, "w", **profile) as dst:
        dst.write(np.stack([mask.astype(np.float32), power.astype(np.float32)]))
        dst.set_band_description(1, "Mask")
        dst.set_band_description(2, "Power_MW")
