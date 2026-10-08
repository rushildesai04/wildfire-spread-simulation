"""Copernicus DEM GLO-30 elevation (+ derived slope/aspect) via Earth Search.

Verified 2026-10-08: collection ``cop-dem-glo-30`` returns 1x1 degree tiles in EPSG:4326
at 1 arc-second; asset ``data`` is a float32 COG (unit: metre) referenced as
``s3://copernicus-dem-30m/...`` in a public, non-requester-pays bucket that is also
served anonymously at ``https://copernicus-dem-30m.s3.amazonaws.com/...``.

Scientific notes:
* Heights are orthometric relative to EGM2008, and it is a *surface* model (TanDEM-X
  radar, acquisitions 2011-2015): canopy height partly contributes. The STAC datetime
  (2021-04-22) is a release date, not an acquisition date.
* This is the globally available substitute for USGS 3DEP (US-only lidar/IfSAR bare-earth
  DTM). It is chosen so that non-US held-out regions use the same terrain source as
  training regions. 3DEP is documented as a planned provider in docs/data_sources.md.
* Slope/aspect are derived in the pipeline (``derived:`` config block), not here, so
  they work for any elevation source.
* Terrain is treated as STATIC_INVARIANT (the DEM pre-dates or post-dates the fire, and
  fire does not materially change elevation at 30 m); this is flagged on the layer.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

from wildfire.core.layers import BandInfo, Layer, LayerMeta, LayerRole, ValueKind
from wildfire.core.provenance import Provenance, SourceArtifact
from wildfire.core.temporal import AvailabilityBasis, TemporalInfo, TemporalKind
from wildfire.data.providers.base import Fetched, LayerRequest, Provider, ProviderParams
from wildfire.data.providers.raster_io import fetch_clip, grid_tag, mosaic_to_grid
from wildfire.data.providers.stac import StacClient, StacItem

log = logging.getLogger(__name__)

# Only buckets verified to be public and anonymously readable over HTTPS.
_PUBLIC_S3_BUCKETS = {"copernicus-dem-30m", "copernicus-dem-90m"}


def s3_to_https(href: str) -> str:
    if href.startswith(("https://", "http://")) or "://" not in href:
        return href
    if not href.startswith("s3://"):
        raise ValueError(f"unsupported href: {href[:60]}")
    bucket, _, key = href[5:].partition("/")
    if bucket not in _PUBLIC_S3_BUCKETS:
        raise ValueError(f"s3 bucket '{bucket}' is not on the verified public list")
    return f"https://{bucket}.s3.amazonaws.com/{key}"


class CopernicusDemParams(ProviderParams):
    collection: str = "cop-dem-glo-30"
    stac_api: str = "https://earth-search.aws.element84.com/v1"


class CopernicusDemEarthSearch(Provider[StacItem, CopernicusDemParams]):
    name = "copernicus_dem_earthsearch"
    params_model = CopernicusDemParams

    def search(self, req: LayerRequest) -> Sequence[StacItem]:
        p = self.parse_params(req)
        if p.collection not in {"cop-dem-glo-30", "cop-dem-glo-90"}:
            raise ValueError(f"unsupported collection {p.collection}")
        return StacClient(self.http, p.stac_api).search(
            collections=[p.collection], bbox=req.spec.grid.lonlat_bounds()
        )

    def fetch(self, req: LayerRequest, items: Sequence[StacItem]) -> list[Fetched]:
        p = self.parse_params(req)
        tag = grid_tag(req.spec.grid)
        out: list[Fetched] = []
        for it in sorted(items, key=lambda i: i.id):
            asset = it.assets.get("data")
            if asset is None:
                raise ValueError(f"{it.id} has no 'data' asset")
            href = s3_to_https(asset.href)
            path = self.cache.path_for("earth-search", p.collection, it.id, f"data__{tag}.tif")
            art = fetch_clip(
                href,
                req.spec.grid,
                self.cache,
                path,
                SourceArtifact(identifier=it.id, url=href, extra={"stac_item": it.self_href}),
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
            note="TanDEM-X acquisitions 2011-2015; product release 2021-04-22",
        )
        prov = Provenance(
            provider=self.name,
            dataset=p.collection,
            dataset_version="GLO-30 public release (2021-04-22)",
            license="Copernicus DEM licence (ESA CSCDA mission-specific annex)",
            citation="Copernicus DEM, (c) DLR e.V. 2010-2014 and (c) Airbus Defence and Space GmbH "
            "2014-2018 provided under COPERNICUS by the European Union and ESA",
            sources=tuple(f.artifact for f in fetched),
        ).with_step(
            "mosaic_and_align", grid_crs=grid.crs, resolution_m=grid.resolution_m, resampling=used
        )
        flags = ("vertical_datum_egm2008", "surface_model_not_bare_earth")
        layers = [
            Layer(
                meta=LayerMeta(
                    name=req.name,
                    role=LayerRole.INPUT,
                    value_kind=ValueKind.CONTINUOUS,
                    bands=(
                        BandInfo(name="elevation", units="m", description="height above EGM2008"),
                    ),
                    temporal=temporal,
                    provenance=prov,
                    quality_flags=flags,
                ),
                data=dem,
                valid=valid,
            )
        ]
        return layers
