"""Microsoft Planetary Computer providers (anonymous access, no account/key required).

Verified 2026-10-08 against https://planetarycomputer.microsoft.com :

* STAC API ``/api/stac/v1`` serves collections ``3dep-seamless`` and ``landsat-c2-l2``.
  Pagination is POST-with-body like Earth Search, but the ``next`` link's ``href`` carries
  a query string while the continuation token travels in the body (handled in ``stac.py``).
* Asset hrefs point at ``*.blob.core.windows.net`` and require a short-lived SAS token,
  obtained anonymously from ``GET /api/sas/v1/token/{collection}`` which returns JSON
  ``{"msft:expiry": ISO8601, "token": "st=...&se=...&sig=..."}``. The token is appended to
  the href as a query string only when the asset is read.

SECURITY: the SAS token is a bearer credential. It is appended to the read URL in memory
only; it is NEVER written to provenance, cache sidecars, file names, or logs. Providers
record the *unsigned* href as the artifact URL, and reads log the unsigned href.

This module hosts the shared PC helper (``PlanetaryComputerSigner``), a signed clipped-read
helper (``read_clip_signed``), and the 3DEP elevation provider. The Landsat Collection 2
Level-2 provider lives in ``landsat.py`` and reuses the helpers here.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

import numpy as np
import rasterio

from wildfire.core.layers import BandInfo, Layer, LayerMeta, LayerRole, ValueKind
from wildfire.core.provenance import Provenance, SourceArtifact
from wildfire.core.temporal import AvailabilityBasis, TemporalInfo, TemporalKind
from wildfire.data.cache import RawCache
from wildfire.data.http import HttpClient, rasterio_env
from wildfire.data.providers.base import Fetched, LayerRequest, Provider, ProviderParams
from wildfire.data.providers.raster_io import (
    gdal_path,
    grid_tag,
    mosaic_to_grid,
    window_for,  # shared windowing rules; signed reads must not log the signed URL
)
from wildfire.data.providers.stac import StacClient, StacItem

log = logging.getLogger(__name__)

PC_STAC_API = "https://planetarycomputer.microsoft.com/api/stac/v1"
PC_SAS_ENDPOINT = "https://planetarycomputer.microsoft.com/api/sas/v1/token"
_BLOB_HOST_SUFFIX = ".blob.core.windows.net"
_COLLECTION_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")
_DEFAULT_REFRESH_MARGIN = timedelta(minutes=10)


class PlanetaryComputerError(RuntimeError):
    """A Planetary Computer API response could not be used (bad token, malformed JSON)."""


class PlanetaryComputerSigner:
    """Fetches and caches per-collection SAS tokens and signs Azure Blob asset hrefs.

    Tokens are cached in memory and refreshed early (``refresh_margin`` before expiry).
    ``sign`` only appends a token to ``*.blob.core.windows.net`` HTTPS hrefs; local paths
    and any other URL are returned unchanged, so offline fixtures and non-PC sources pass
    through untouched.
    """

    def __init__(
        self,
        http: HttpClient,
        endpoint: str = PC_SAS_ENDPOINT,
        refresh_margin: timedelta = _DEFAULT_REFRESH_MARGIN,
    ) -> None:
        self._http = http
        self._endpoint = endpoint.rstrip("/")
        self._refresh_margin = refresh_margin
        self._tokens: dict[str, tuple[str, datetime]] = {}

    def token_for(self, collection: str) -> str:
        if not _COLLECTION_RE.match(collection):
            raise ValueError(f"unsafe collection id for SAS request: {collection!r}")
        now = datetime.now(UTC)
        cached = self._tokens.get(collection)
        if cached is not None and now + self._refresh_margin < cached[1]:
            return cached[0]
        raw = self._http.get(f"{self._endpoint}/{collection}")
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise PlanetaryComputerError(f"non-JSON SAS response for {collection}") from exc
        if not isinstance(payload, dict):
            raise PlanetaryComputerError(f"malformed SAS response for {collection}")
        token = payload.get("token")
        expiry = payload.get("msft:expiry")
        if not isinstance(token, str) or not token or not isinstance(expiry, str):
            raise PlanetaryComputerError(f"SAS response for {collection} missing token/expiry")
        try:
            exp = datetime.fromisoformat(expiry.replace("Z", "+00:00"))
        except ValueError as exc:
            raise PlanetaryComputerError(f"bad SAS expiry {expiry!r}") from exc
        if exp.tzinfo is None:
            exp = exp.replace(tzinfo=UTC)
        self._tokens[collection] = (token, exp.astimezone(UTC))
        log.info("obtained SAS token for %s (expires %s)", collection, exp.isoformat())
        return token

    def sign(self, href: str, collection: str) -> str:
        """Return ``href`` with the collection's SAS token appended, if it is a PC blob URL."""
        if not href.lower().startswith(("https://", "http://")):
            return href
        host = urlsplit(href).hostname or ""
        if not host.endswith(_BLOB_HOST_SUFFIX):
            return href
        token = self.token_for(collection)
        sep = "&" if "?" in href else "?"
        return f"{href}{sep}{token}"


def read_clip_signed(
    signer: PlanetaryComputerSigner,
    collection: str,
    href: str,
    grid: object,
    cache: RawCache,
    cache_path: Path,
    artifact: SourceArtifact,
) -> SourceArtifact | None:
    """Clip a (possibly SAS-signed) asset to the scene footprint and cache it.

    Mirrors ``raster_io.fetch_clip`` but signs the href for the read only and never logs or
    records the token: the caller passes the *unsigned* href in ``artifact.url`` and this
    function logs the unsigned href. Returns None if the source does not intersect the grid.
    """
    from wildfire.core.grid import GridSpec  # local import to avoid a cycle at module load

    assert isinstance(grid, GridSpec)
    cached = cache.lookup(cache_path)
    if cached is not None:
        log.info("cache hit: %s", cache_path.relative_to(cache.paths.root))
        return cached

    signed = signer.sign(href, collection)
    with rasterio_env(), rasterio.open(gdal_path(signed)) as src:
        win = window_for(src, grid)
        if win is None:
            return None
        log.info("downloading window %dx%d from %s", win.width, win.height, href)  # unsigned href
        data = src.read(window=win)
        nodata = src.nodata
        # Float sources (e.g. 3DEP) often use the float32-min sentinel as nodata, which
        # rasterio.merge cannot safely represent and silently zeroes the mosaic. Normalise it
        # to NaN here so the cached clip mosaics correctly downstream; integer bands (Landsat)
        # keep their explicit nodata unchanged.
        if (
            nodata is not None
            and np.issubdtype(np.dtype(src.dtypes[0]), np.floating)
            and not np.isnan(nodata)
        ):
            data = data.astype(src.dtypes[0], copy=True)
            data[data == nodata] = np.nan
            nodata = float("nan")
        profile = {
            "driver": "GTiff",
            "width": int(win.width),
            "height": int(win.height),
            "count": src.count,
            "dtype": src.dtypes[0],
            "crs": src.crs,
            "transform": src.window_transform(win),
            "nodata": nodata,
            "compress": "deflate",
        }
        descriptions = src.descriptions
        tags = src.tags()
        res = (abs(src.transform.a), abs(src.transform.e))
        crs_str = src.crs.to_string()
        clip_bounds = rasterio.windows.bounds(win, src.transform)

    def _write(tmp: Path) -> None:
        with rasterio.open(tmp, "w", **profile) as dst:
            dst.write(data)
            dst.update_tags(**tags)
            for i, d in enumerate(descriptions, start=1):
                if d:
                    dst.set_band_description(i, d)

    full = artifact.model_copy(
        update={
            "source_crs": crs_str,
            "source_resolution": res,
            "source_bounds": tuple(clip_bounds),
            "extra": {
                **artifact.extra,
                "window": [win.col_off, win.row_off, win.width, win.height],
            },
        }
    )
    return cache.store(cache_path, _write, full)


# --------------------------------------------------------------------- USGS 3DEP seamless
class Usgs3depParams(ProviderParams):
    collection: str = "3dep-seamless"
    gsd: Literal[10, 30] = 10
    """Ground sample distance to use: 10 (1/3 arc-second) or 30 (1 arc-second). Items of the
    requested gsd are selected; if none exist for the footprint the layer is unavailable."""
    stac_api: str = PC_STAC_API


class Usgs3depPlanetary(Provider[StacItem, Usgs3depParams]):
    """USGS 3DEP seamless bare-earth DEM (CONUS). Elevation in metres, NAVD88 vertical datum.

    Verified 2026-10-08: ``3dep-seamless`` items carry a per-item ``gsd`` property (10 or 30 m)
    and a single ``data`` asset (float32 GeoTIFF, metres). The output contract matches
    ``copernicus_dem`` (layer ``req.name``, band ``elevation``, units ``m``) so the pipeline's
    ``derived: slope_aspect`` block works for either terrain source.
    """

    name = "usgs_3dep_planetary"
    params_model = Usgs3depParams

    def __init__(self, cache: RawCache, http: HttpClient) -> None:
        super().__init__(cache, http)
        self._signer = PlanetaryComputerSigner(http)

    def search(self, req: LayerRequest) -> Sequence[StacItem]:
        p = self.parse_params(req)
        if p.collection != "3dep-seamless":
            raise ValueError("only '3dep-seamless' is verified for this provider")
        items = StacClient(self.http, p.stac_api).search(
            collections=[p.collection], bbox=req.spec.grid.lonlat_bounds()
        )
        chosen = [it for it in items if _as_int(it.properties.get("gsd")) == p.gsd]
        log.info("3dep: %d of %d item(s) at gsd=%dm", len(chosen), len(items), p.gsd)
        return sorted(chosen, key=lambda i: i.id)

    def fetch(self, req: LayerRequest, items: Sequence[StacItem]) -> list[Fetched]:
        p = self.parse_params(req)
        tag = grid_tag(req.spec.grid)
        out: list[Fetched] = []
        for it in items:
            asset = it.assets.get("data")
            if asset is None:
                raise ValueError(f"{it.id} has no 'data' asset")
            path = self.cache.path_for(
                "planetary-computer", p.collection, it.id, f"data__{tag}.tif"
            )
            art = read_clip_signed(
                self._signer,
                p.collection,
                asset.href,
                req.spec.grid,
                self.cache,
                path,
                SourceArtifact(
                    identifier=it.id,
                    url=asset.href,
                    extra={"stac_item": it.self_href, "gsd": p.gsd},
                ),
            )
            if art is not None:
                out.append(Fetched(path=path, artifact=art, item=it))
        return out

    def build(self, req: LayerRequest, fetched: list[Fetched]) -> list[Layer]:
        p = self.parse_params(req)
        grid = req.spec.grid
        dem, valid, used = mosaic_to_grid([f.path for f in fetched], grid, ValueKind.CONTINUOUS)
        temporal = TemporalInfo(
            kind=TemporalKind.STATIC_INVARIANT,
            availability_basis=AvailabilityBasis.NOT_APPLICABLE,
            note="USGS 3DEP seamless DEM; acquisition varies by source tile (lidar/IfSAR)",
        )
        prov = Provenance(
            provider=self.name,
            dataset=p.collection,
            dataset_version=f"3DEP seamless {p.gsd}m",
            license="USGS 3DEP: public domain (U.S. Government work)",
            citation="U.S. Geological Survey 3D Elevation Program (3DEP) seamless DEM; "
            "catalogue: Microsoft Planetary Computer",
            sources=tuple(f.artifact for f in fetched),
        ).with_step(
            "mosaic_and_align", grid_crs=grid.crs, resolution_m=grid.resolution_m, resampling=used
        )
        flags = ("bare_earth_dtm", "vertical_datum_navd88")
        return [
            Layer(
                meta=LayerMeta(
                    name=req.name,
                    role=LayerRole.INPUT,
                    value_kind=ValueKind.CONTINUOUS,
                    bands=(
                        BandInfo(
                            name="elevation", units="m", description="bare-earth height (NAVD88)"
                        ),
                    ),
                    temporal=temporal,
                    provenance=prov,
                    quality_flags=flags,
                ),
                data=dem,
                valid=valid,
            )
        ]


def _as_int(value: object) -> int | None:
    """Parse an untrusted STAC property as an int, returning None if it is not integral."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


__all__ = [
    "PC_SAS_ENDPOINT",
    "PC_STAC_API",
    "PlanetaryComputerError",
    "PlanetaryComputerSigner",
    "Usgs3depParams",
    "Usgs3depPlanetary",
    "read_clip_signed",
]
