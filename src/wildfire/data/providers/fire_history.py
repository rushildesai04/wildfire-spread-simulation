"""Prior fire history (years since last burn, burn count) from NIFC's Interagency Fire
Perimeter History, as an INPUT describing fuel disturbance/recovery.

Access (verified 2026-10-08): ArcGIS FeatureServer
``services3.arcgis.com/T4QMspbfLg3qTGWY/arcgis/rest/services/InterAgencyFirePerimeterHistory_All_Years_View/FeatureServer/0/query``
(no auth; maxRecordCount 2000; fields include FIRE_YEAR_INT, INCIDENT, GIS_ACRES,
FEATURE_CA, DATE_CUR). Geometry is requested as GeoJSON already projected to the scene CRS
(``outSR``) and parsed strictly.

Leakage rule: a perimeter from fire year Y is admissible only if
``Dec 31 of Y + assumed_latency_days <= as_of`` (final perimeters are certified weeks to
months after a season; e.g. the 2019 Caples record has DATE_CUR 2020-01-27). The current
fire is therefore never included, and same-year earlier fires are excluded too because
their perimeter dates are not reliable in this layer.

Bands (continuous, valid everywhere inside the grid):
* ``years_since_burn``: as_of year minus the most recent admissible fire year covering the
  pixel; right-censored at ``lookback_years`` where no fire is recorded (flagged).
* ``burn_count``: number of admissible recorded fires covering the pixel in the lookback.
Record completeness varies by agency and decade (flagged).
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import urlencode

import numpy as np
from pydantic import Field
from pyproj import CRS as ProjCRS
from rasterio.features import rasterize

from wildfire.core.layers import BandInfo, Layer, LayerMeta, LayerRole, ValueKind
from wildfire.core.provenance import Provenance, SourceArtifact
from wildfire.core.temporal import TemporalInfo
from wildfire.data.providers.base import (
    Fetched,
    LayerRequest,
    LayerUnavailable,
    Provider,
    ProviderParams,
)
from wildfire.data.providers.raster_io import grid_tag

log = logging.getLogger(__name__)

HISTORY_URL = (
    "https://services3.arcgis.com/T4QMspbfLg3qTGWY/arcgis/rest/services/"
    "InterAgencyFirePerimeterHistory_All_Years_View/FeatureServer/0/query"
)
PAGE = 1000
MAX_FEATURES = 10_000


class FireHistoryFormatError(ValueError):
    pass


class FireHistoryParams(ProviderParams):
    lookback_years: Annotated[int, Field(ge=1, le=120)] = 40
    assumed_latency_days: Annotated[int, Field(ge=0, le=730)] = 90
    include_prescribed: bool = True
    query_url: str = HISTORY_URL


@dataclass(frozen=True)
class HistoryQuery:
    first_year: int
    last_year: int
    epsg: int


def last_admissible_year(as_of: datetime, latency_days: int) -> int:
    y = as_of.year
    while datetime(y, 12, 31, 23, 59, tzinfo=UTC) + timedelta(days=latency_days) > as_of:
        y -= 1
    return y


def _check_ring(ring: Any) -> list[tuple[float, float]]:
    if not isinstance(ring, list) or len(ring) < 4:
        raise FireHistoryFormatError("ring must be a list of >= 4 positions")
    out = []
    for pt in ring:
        if not (
            isinstance(pt, list)
            and len(pt) >= 2
            and all(isinstance(c, int | float) for c in pt[:2])
        ):
            raise FireHistoryFormatError("malformed coordinate")
        out.append((float(pt[0]), float(pt[1])))
    return out


def parse_features(body: bytes) -> tuple[list[tuple[dict[str, Any], int]], bool]:
    """Strictly parse a GeoJSON page -> ([(geometry, fire_year)], exceeded_transfer_limit)."""
    try:
        doc = json.loads(body)
    except json.JSONDecodeError as exc:
        raise FireHistoryFormatError("response is not JSON") from exc
    if not isinstance(doc, dict) or "error" in doc:
        detail = str(doc.get("error"))[:200] if isinstance(doc, dict) else "non-object"
        raise FireHistoryFormatError(f"service error: {detail}")
    feats = doc.get("features")
    if not isinstance(feats, list):
        raise FireHistoryFormatError("no features list")
    out: list[tuple[dict[str, Any], int]] = []
    for f in feats:
        props = f.get("properties") if isinstance(f, dict) else None
        geom = f.get("geometry") if isinstance(f, dict) else None
        if not isinstance(props, dict) or geom is None:
            continue  # features without geometry cannot be rasterised
        year = props.get("FIRE_YEAR_INT")
        if not isinstance(year, int) or not 1800 <= year <= 2100:
            raise FireHistoryFormatError(f"bad FIRE_YEAR_INT {year!r}")
        gtype = geom.get("type") if isinstance(geom, dict) else None
        coords = geom.get("coordinates") if isinstance(geom, dict) else None
        if gtype == "Polygon" and isinstance(coords, list):
            polys = [coords]
        elif gtype == "MultiPolygon" and isinstance(coords, list):
            polys = coords
        else:
            raise FireHistoryFormatError(f"unsupported geometry {gtype!r}")
        clean = [[_check_ring(r) for r in poly] for poly in polys]
        out.append(({"type": "MultiPolygon", "coordinates": clean}, year))
    exceeded = bool(
        doc.get("exceededTransferLimit")
        or (doc.get("properties") or {}).get("exceededTransferLimit")
    )
    return out, exceeded


class NifcFireHistory(Provider[HistoryQuery, FireHistoryParams]):
    name = "nifc_fire_history"
    params_model = FireHistoryParams

    def search(self, req: LayerRequest) -> Sequence[HistoryQuery]:
        p = self.parse_params(req)
        last = last_admissible_year(req.spec.as_of, p.assumed_latency_days)
        first = req.spec.as_of.year - p.lookback_years
        auth = ProjCRS.from_user_input(req.spec.grid.crs).to_epsg()
        if auth is None:
            raise LayerUnavailable(
                "fire history needs an EPSG-coded scene CRS for server-side projection"
            )
        return [HistoryQuery(first, last, auth)] if last >= first else []

    def _url(self, p: FireHistoryParams, q: HistoryQuery, req: LayerRequest, offset: int) -> str:
        w, s, e, n = req.spec.grid.lonlat_bounds()
        where = f"FIRE_YEAR_INT >= {q.first_year} AND FIRE_YEAR_INT <= {q.last_year}"
        if not p.include_prescribed:
            where += " AND FEATURE_CA NOT LIKE '%Prescribed%'"
        params = {
            "where": where,
            "geometry": f"{w:.5f},{s:.5f},{e:.5f},{n:.5f}",
            "geometryType": "esriGeometryEnvelope",
            "inSR": "4326",
            "outSR": str(q.epsg),
            "spatialRel": "esriSpatialRelIntersects",
            "outFields": "FIRE_YEAR_INT,INCIDENT,GIS_ACRES,FEATURE_CA,DATE_CUR",
            "returnGeometry": "true",
            "orderByFields": "OBJECTID",
            "resultOffset": str(offset),
            "resultRecordCount": str(PAGE),
            "f": "geojson",
        }
        return f"{p.query_url}?{urlencode(params)}"

    def fetch(self, req: LayerRequest, items: Sequence[HistoryQuery]) -> list[Fetched]:
        p = self.parse_params(req)
        out = []
        for q in items:
            path = self.cache.path_for(
                "nifc",
                "fire_history",
                grid_tag(req.spec.grid),  # exact grid identity: no cross-scene collisions
                f"{q.first_year}-{q.last_year}_epsg{q.epsg}_rx{int(p.include_prescribed)}.geojson",
            )

            def _write(tmp: Path, q: HistoryQuery = q) -> None:
                features: list[dict[str, Any]] = []
                offset = 0
                while True:
                    body = self.http.get(self._url(p, q, req, offset))
                    page, more = parse_features(body)
                    features += [{"geometry": g, "year": y} for g, y in page]
                    if len(features) > MAX_FEATURES:
                        raise FireHistoryFormatError(f"more than {MAX_FEATURES} perimeters")
                    if not more:
                        break
                    offset += PAGE
                tmp.write_text(json.dumps({"epsg": q.epsg, "features": features}))

            art = self.cache.get_or_fetch(
                path,
                _write,
                SourceArtifact(
                    identifier=f"nifc_history/{q.first_year}-{q.last_year}",
                    url=self._url(p, q, req, 0),
                ),
            )
            out.append(Fetched(path=path, artifact=art, item=q))
        return out

    def build(self, req: LayerRequest, fetched: list[Fetched]) -> list[Layer]:
        p = self.parse_params(req)
        grid = req.spec.grid
        (f,) = fetched
        q: HistoryQuery = f.item
        doc = json.loads(f.path.read_text())
        if doc.get("epsg") != q.epsg:
            raise FireHistoryFormatError("cached file CRS does not match request")
        last_burn = np.zeros(grid.shape, dtype=np.int32)
        count = np.zeros(grid.shape, dtype=np.int32)
        for feat in doc["features"]:
            m = rasterize(
                [(feat["geometry"], 1)],
                out_shape=grid.shape,
                transform=grid.transform,
                fill=0,
                dtype="uint8",
            )
            count += m
            last_burn = np.where(m == 1, np.maximum(last_burn, feat["year"]), last_burn)
        burned = last_burn > 0
        ysb = np.where(burned, req.spec.as_of.year - last_burn, p.lookback_years).astype(np.float32)
        log.info(
            "fire history: %d perimeter(s), %.1f%% of scene burned since %d",
            len(doc["features"]),
            100 * burned.mean(),
            q.first_year,
        )
        temporal = TemporalInfo.observed(
            datetime(q.first_year, 1, 1, tzinfo=UTC),
            datetime(q.last_year, 12, 31, 23, 59, tzinfo=UTC),
            timedelta(days=p.assumed_latency_days),
            note="fire years <= last admissible year; latency = assumed certification delay",
        )
        prov = Provenance(
            provider=self.name,
            dataset="InterAgencyFirePerimeterHistory_All_Years_View",
            license="Public domain (US Government / NIFC Open Data)",
            sources=(f.artifact,),
        ).with_step(
            "rasterize_perimeters",
            n=len(doc["features"]),
            rule="pixel centre",
            lookback_years=p.lookback_years,
        )
        return [
            Layer(
                meta=LayerMeta(
                    name=req.name,
                    role=LayerRole.INPUT,
                    value_kind=ValueKind.CONTINUOUS,
                    bands=(
                        BandInfo(
                            name="years_since_burn",
                            units="year",
                            description=f"censored at {p.lookback_years} where no recorded fire",
                        ),
                        BandInfo(name="burn_count", units="count"),
                    ),
                    temporal=temporal,
                    provenance=prov,
                    quality_flags=("record_completeness_varies", "years_since_burn_right_censored"),
                ),
                data=np.stack([ysb, count.astype(np.float32)]),
                valid=np.ones((2, *grid.shape), dtype=bool),
            )
        ]
