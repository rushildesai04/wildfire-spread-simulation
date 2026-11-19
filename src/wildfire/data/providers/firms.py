"""NASA FIRMS VIIRS 375 m (and MODIS 1 km) active-fire detections -> current fire mask (input) and
observed future fire masks (targets).

Access (verified 2026-10-08, https://firms.modaps.eosdis.nasa.gov/api/area/):
``/api/area/csv/{MAP_KEY}/{SOURCE}/{west,south,east,north}/{DAY_RANGE}/{DATE}`` returns
detections for [DATE, DATE + DAY_RANGE - 1], DAY_RANGE in 1..5. A free MAP_KEY is
required (env ``FIRMS_MAP_KEY``); limit 5000 transactions / 10 min. ``local_csv`` mode
reads a CSV in the same format (e.g. from the FIRMS archive download tool) and needs no key.

Temporal rules (the core leakage guard for fire labels):
* A detection at time t is an INPUT only if ``as_of - lookback <= t`` and
  ``t + assumed_latency <= as_of`` (NRT data is published up to ~3 h after overpass).
* A detection is a TARGET for horizon h if ``as_of < t <= as_of + h``.
* Detections in (as_of - latency, as_of] are in neither set.

Known approximations, recorded as quality flags:
* Each detection is burned into the grid as an axis-aligned rectangle of
  scan x track km centred on the pixel centre (true footprints are rotated/curved).
* No detection != no fire (cloud, smoke opacity, no overpass).
* ``*_SP`` (standard processing) archives are published months later; using them for
  historical scenes is a proxy for what NRT would have shown at the time.
"""

from __future__ import annotations

import csv
import io
import logging
import os
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from pydantic import Field, model_validator
from rasterio.features import rasterize
from rasterio.warp import transform as warp_transform

from wildfire.core.grid import GridSpec
from wildfire.core.layers import BandInfo, Layer, LayerMeta, LayerRole, ValueKind
from wildfire.core.provenance import Provenance, SourceArtifact, sha256_file
from wildfire.core.scene import future_fire_mask_name
from wildfire.core.temporal import TemporalInfo
from wildfire.data.cache import bbox_tag
from wildfire.data.providers.base import (
    Fetched,
    LayerRequest,
    LayerUnavailable,
    Provider,
    ProviderParams,
)

log = logging.getLogger(__name__)

FIRMS_API = "https://firms.modaps.eosdis.nasa.gov/api/area/csv"
VIIRS_SOURCES = frozenset(
    {
        "VIIRS_SNPP_NRT",
        "VIIRS_SNPP_SP",
        "VIIRS_NOAA20_NRT",
        "VIIRS_NOAA20_SP",
        "VIIRS_NOAA21_NRT",
    }
)
MAX_DAY_RANGE = 5
MAX_ROWS = 2_000_000
MODIS_SOURCES = frozenset({"MODIS_NRT", "MODIS_SP"})
REQUIRED_COLUMNS = ("latitude", "longitude", "acq_date", "acq_time", "confidence", "scan", "track")
_CONF_RANK = {"l": 0, "low": 0, "n": 1, "nominal": 1, "h": 2, "high": 2}
# MODIS C6/C6.1 Active Fire User Guide v1.0 (Giglio et al. 2021), confidence classes:
# 0% <= C < 30% low, 30% <= C < 80% nominal, 80% <= C <= 100% high. Verified 2026-10-08:
# https://www.earthdata.nasa.gov/s3fs-public/2023-09/MODIS_C6_C6.1_Fire_User_Guide_1.0.pdf
MODIS_CONF_THRESHOLDS = (30, 80)

Sensor = Literal["viirs", "modis"]


def sensor_of(source: str) -> Sensor:
    return "modis" if source in MODIS_SOURCES else "viirs"


def _modis_rank(raw: str) -> int:
    c = int(raw)
    if not 0 <= c <= 100:
        raise ValueError(f"MODIS confidence {c} outside 0-100")
    return 0 if c < MODIS_CONF_THRESHOLDS[0] else 1 if c < MODIS_CONF_THRESHOLDS[1] else 2


class FirmsFormatError(ValueError):
    pass


@dataclass(frozen=True)
class Detection:
    lon: float
    lat: float
    time: datetime
    scan_km: float
    track_km: float
    confidence: int  # 0 low, 1 nominal, 2 high
    frp_mw: float | None


def _parse_time(d: str, t: str) -> datetime:
    t = t.strip().replace(":", "")
    if not t.isdigit() or len(t) > 4:
        raise FirmsFormatError(f"bad acq_time {t!r}")
    t = t.zfill(4)
    hh, mm = int(t[:2]), int(t[2:])
    day = date.fromisoformat(d.strip())
    return datetime(day.year, day.month, day.day, hh, mm, tzinfo=UTC)


def parse_firms_csv(text: str, sensor: Sensor | None = None) -> list[Detection]:
    """Parse a FIRMS VIIRS or MODIS CSV strictly; raise FirmsFormatError on anything unexpected.

    The sensor is detected from the brightness column (``bright_ti4`` = VIIRS,
    ``brightness`` = MODIS); if ``sensor`` is given, a mismatch is an error so the two
    sensors' confidence semantics can never be mixed silently.
    """
    reader = csv.DictReader(io.StringIO(text))
    header = reader.fieldnames or []
    absent = [c for c in REQUIRED_COLUMNS if c not in header]
    if absent:
        snippet = text[:120].replace("\n", " ")
        raise FirmsFormatError(f"not a FIRMS CSV (missing {absent}); body starts: {snippet!r}")
    detected: Sensor | None = (
        "viirs" if "bright_ti4" in header else "modis" if "brightness" in header else None
    )
    if detected is None:
        raise FirmsFormatError("cannot tell VIIRS from MODIS (no bright_ti4/brightness column)")
    if sensor is not None and detected != sensor:
        raise FirmsFormatError(f"expected {sensor} CSV, got {detected}")
    out: list[Detection] = []
    for i, row in enumerate(reader, start=2):
        if i > MAX_ROWS:
            raise FirmsFormatError(f"more than {MAX_ROWS} rows")
        try:
            lat, lon = float(row["latitude"]), float(row["longitude"])
            scan, track = float(row["scan"]), float(row["track"])
            conf_raw = row["confidence"].strip().lower()
            frp = float(row["frp"]) if row.get("frp") not in (None, "") else None
            when = _parse_time(row["acq_date"], row["acq_time"])
        except (ValueError, KeyError, AttributeError) as exc:
            raise FirmsFormatError(f"line {i}: {exc}") from exc
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            raise FirmsFormatError(f"line {i}: coordinates out of range")
        # Footprints are 0.375-0.8 km (VIIRS) or 1-4.8 km (MODIS); values outside (0, 5]
        # mean the units are not km and must not be guessed.
        if not (0 < scan <= 5 and 0 < track <= 5):
            raise FirmsFormatError(f"line {i}: scan/track {scan}/{track} not plausible km values")
        if detected == "viirs":
            if conf_raw not in _CONF_RANK:
                raise FirmsFormatError(f"line {i}: VIIRS confidence {conf_raw!r} not l/n/h")
            rank = _CONF_RANK[conf_raw]
        else:
            try:
                rank = _modis_rank(conf_raw)
            except ValueError as exc:
                raise FirmsFormatError(f"line {i}: bad MODIS confidence {conf_raw!r}") from exc
        out.append(Detection(lon, lat, when, scan, track, rank, frp))
    return out


def rasterize_detections(dets: Sequence[Detection], grid: GridSpec) -> np.ndarray:
    """Burn detection footprints into a (H, W) uint8 mask (pixel-centre rule)."""
    mask = np.zeros(grid.shape, dtype=np.uint8)
    if not dets:
        return mask
    xs, ys = warp_transform("EPSG:4326", grid.rio_crs, [d.lon for d in dets], [d.lat for d in dets])
    shapes = []
    for d, x, y in zip(dets, xs, ys, strict=True):
        hx, hy = d.scan_km * 500.0, d.track_km * 500.0
        ring = [
            (x - hx, y - hy),
            (x + hx, y - hy),
            (x + hx, y + hy),
            (x - hx, y + hy),
            (x - hx, y - hy),
        ]
        shapes.append(({"type": "Polygon", "coordinates": [ring]}, 1))
    return rasterize(shapes, out=mask, transform=grid.transform, all_touched=False)


class FirmsParams(ProviderParams):
    mode: Literal["api", "local_csv"] = "api"
    source: str = "VIIRS_SNPP_SP"
    csv_path: str | None = None
    lookback_hours: Annotated[float, Field(gt=0, le=24 * 30)] = 24.0
    assumed_latency_hours: Annotated[float, Field(ge=0)] = 3.0
    min_confidence: Literal["low", "nominal", "high"] = "nominal"
    make_targets: bool = True
    query_buffer_deg: Annotated[float, Field(ge=0, le=1)] = 0.01
    """Expand the API bbox so detections whose footprint overlaps the edge are included."""

    @model_validator(mode="after")
    def _check(self) -> FirmsParams:
        if self.source not in VIIRS_SOURCES | MODIS_SOURCES:
            raise ValueError(
                f"source {self.source} unsupported; known: {sorted(VIIRS_SOURCES | MODIS_SOURCES)}"
            )
        if self.lookback_hours <= self.assumed_latency_hours:
            raise ValueError("lookback_hours must exceed assumed_latency_hours")
        if self.mode == "local_csv" and not self.csv_path:
            raise ValueError("local_csv mode requires csv_path")
        return self


@dataclass(frozen=True)
class FirmsQuery:
    start: date
    day_range: int


class Firms(Provider[FirmsQuery | Path, FirmsParams]):
    name = "firms"
    params_model = FirmsParams

    def _window(self, req: LayerRequest, p: FirmsParams) -> tuple[datetime, datetime]:
        as_of = req.spec.as_of
        start = as_of - timedelta(hours=p.lookback_hours)
        horizons = req.spec.target_horizons_h if p.make_targets else ()
        end = as_of + timedelta(hours=max(horizons, default=0.0))
        return start, end

    def search(self, req: LayerRequest) -> Sequence[FirmsQuery | Path]:
        p = self.parse_params(req)
        if p.mode == "local_csv":
            assert p.csv_path is not None
            path = (req.config_dir / p.csv_path).resolve()
            if not path.is_file():
                raise LayerUnavailable(f"FIRMS CSV not found: {path}")
            return [path]
        start, end = self._window(req, p)
        queries: list[FirmsQuery | Path] = []
        day = start.date()
        while day <= end.date():
            n = min(MAX_DAY_RANGE, (end.date() - day).days + 1)
            queries.append(FirmsQuery(day, n))
            day += timedelta(days=n)
        return queries

    def fetch(self, req: LayerRequest, items: Sequence[FirmsQuery | Path]) -> list[Fetched]:
        p = self.parse_params(req)
        out: list[Fetched] = []
        key = ""
        if any(isinstance(it, FirmsQuery) for it in items):
            key = os.environ.get("FIRMS_MAP_KEY", "").strip()
            if not key:
                raise LayerUnavailable("FIRMS api mode requires FIRMS_MAP_KEY (see .env.example)")
        for it in items:
            if isinstance(it, Path):
                out.append(
                    Fetched(
                        path=it,
                        artifact=SourceArtifact(
                            identifier=f"local:{it.name}",
                            local_path=str(it),
                            sha256=sha256_file(it),
                        ),
                        item=it,
                    )
                )
                continue
            w, s, e, n = req.spec.grid.lonlat_bounds()
            b = p.query_buffer_deg
            area = f"{w - b:.4f},{s - b:.4f},{e + b:.4f},{n + b:.4f}"
            url_tmpl = (
                f"{FIRMS_API}/{{MAP_KEY}}/{p.source}/{area}/{it.day_range}/{it.start.isoformat()}"
            )
            fname = f"{it.start.isoformat()}_{it.day_range}d.csv"
            path = self.cache.path_for(
                "firms", p.source, bbox_tag((w - b, s - b, e + b, n + b)), fname
            )

            def _write(tmp: Path, url_tmpl: str = url_tmpl, key: str = key) -> None:
                body = self.http.get(url_tmpl.replace("{MAP_KEY}", key), redact=key)
                text = body.decode("utf-8", errors="strict")
                # validate before caching; error bodies must not be cached
                parse_firms_csv(text, sensor_of(p.source))
                tmp.write_text(text)

            if p.source.endswith("_NRT"):
                log.warning(
                    "FIRMS NRT data is revised (RT/URT replaced by NRT); cache may be stale"
                )
            art = self.cache.get_or_fetch(
                path,
                _write,
                SourceArtifact(
                    identifier=f"{p.source}/{area}/{it.start}/{it.day_range}d", url=url_tmpl
                ),
            )
            out.append(Fetched(path=path, artifact=art, item=it))
        return out

    @staticmethod
    def _detections(fetched: list[Fetched], p: FirmsParams) -> list[Detection]:
        """Every detection at/above min_confidence in the fetched CSVs, de-duplicated."""
        min_conf = _CONF_RANK[p.min_confidence]
        seen: set[tuple[float, float, datetime]] = set()
        dets: list[Detection] = []
        for f in fetched:
            for d in parse_firms_csv(f.path.read_text(), sensor_of(p.source)):
                k = (d.lon, d.lat, d.time)
                if d.confidence >= min_conf and k not in seen:
                    seen.add(k)
                    dets.append(d)
        return dets

    @staticmethod
    def _quality_flags(p: FirmsParams) -> list[str]:
        flags = [
            "absence_of_detection_is_not_absence_of_fire",
            "footprint_axis_aligned_approximation",
        ]
        if sensor_of(p.source) == "modis":
            flags.append("modis_1km_footprints")
        if p.source.endswith("_SP"):
            flags.append("standard_processing_used_as_nrt_proxy")
        return flags

    def build(self, req: LayerRequest, fetched: list[Fetched]) -> list[Layer]:
        p = self.parse_params(req)
        spec, grid = req.spec, req.spec.grid
        as_of = spec.as_of
        latency = timedelta(hours=p.assumed_latency_hours)
        dets = self._detections(fetched, p)

        start = as_of - timedelta(hours=p.lookback_hours)
        input_end = as_of - latency
        inputs = [d for d in dets if start <= d.time <= input_end]
        log.info(
            "firms: %d detections at/above min_confidence, %d admissible as inputs",
            len(dets),
            len(inputs),
        )

        flags = self._quality_flags(p)
        prov = Provenance(
            provider=self.name,
            dataset=p.source,
            license="NASA EOSDIS open data",
            citation="NASA FIRMS (LANCE / EOSDIS), VIIRS 375 m active fire product",
            sources=tuple(f.artifact for f in fetched),
        )
        full_valid = np.ones((1, *grid.shape), dtype=bool)
        layers = [
            Layer(
                meta=LayerMeta(
                    name=req.name,
                    role=LayerRole.INPUT,
                    value_kind=ValueKind.MASK,
                    bands=(BandInfo(name="active_fire", units="boolean"),),
                    temporal=TemporalInfo.observed(
                        start,
                        input_end,
                        latency,
                        note="detections with time + assumed latency <= as_of",
                    ),
                    provenance=prov.with_step(
                        "filter_and_rasterize",
                        window=[start.isoformat(), input_end.isoformat()],
                        min_confidence=p.min_confidence,
                        n_detections=len(inputs),
                    ),
                    quality_flags=tuple(flags),
                ),
                data=rasterize_detections(inputs, grid)[None],
                valid=full_valid.copy(),
            )
        ]
        if p.make_targets:
            for h in spec.target_horizons_h:
                end = spec.horizon_end(h)
                future = [d for d in dets if as_of < d.time <= end]
                layers.append(
                    Layer(
                        meta=LayerMeta(
                            name=future_fire_mask_name(h),
                            role=LayerRole.TARGET,
                            value_kind=ValueKind.MASK,
                            bands=(BandInfo(name="active_fire", units="boolean"),),
                            temporal=TemporalInfo.observed(as_of, end, latency),
                            provenance=prov.with_step(
                                "filter_and_rasterize",
                                window=[as_of.isoformat(), end.isoformat()],
                                interval="(as_of, as_of + horizon]",
                                min_confidence=p.min_confidence,
                                n_detections=len(future),
                            ),
                            quality_flags=tuple(flags),
                        ),
                        data=rasterize_detections(future, grid)[None],
                        valid=full_valid.copy(),
                    )
                )
        return layers
