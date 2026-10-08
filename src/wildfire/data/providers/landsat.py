"""Landsat Collection 2 Level-2 (surface reflectance + surface temperature) from the
Microsoft Planetary Computer (collection ``landsat-c2-l2``). No account/key required.

Verified 2026-10-08 against the live STAC API and the USGS Landsat Collection 2 Level-2
Science Product Guide (LSDS-1619):

* Surface-reflectance assets ``coastal, blue, green, red, nir08, swir16, swir22`` are uint16
  COGs with ``raster:bands`` ``scale=2.75e-05, offset=-0.2, nodata=0`` (reflectance).
* ``lwir11`` is the Band-10 surface-temperature product (ST_B10): uint16, ``scale=0.00341802,
  offset=149.0, nodata=0``, unit Kelvin.
* ``qa_pixel`` is the uint16 CFMask QA band. Bit meanings (LSDS-1619, Table 6-3):
  bit0 fill, bit1 dilated cloud, bit2 cirrus, bit3 cloud, bit4 cloud shadow, bit5 snow,
  bit6 clear, bit7 water, bits8-15 confidence. We mask bits 0-5 (fill/cloud/shadow/snow);
  water and clear pixels are kept. ``qa_pixel`` has no GeoTIFF nodata, so value 0 and the
  fill bit are both treated as invalid.

Selection (leakage-safe, smoke/cloud aware):
  1. Query acquisitions in ``[as_of - lookback, as_of]`` on the allowed platforms (Landsat
     7 ETM+ is excluded by default: its SLC-off gaps corrupt swaths after 2003-05-31).
  2. Keep only acquisitions with ``acquisition + assumed_latency <= as_of``. The default
     latency (7 days) is a conservative stand-in for Collection 2 Level-2 availability: USGS
     publishes Real-Time Level-1 within hours but final Tier-1 reprocessing (definitive
     geometry/calibration, from which the archived L2 we read is derived) can take ~2-3
     weeks. We use the Tier-1 archive as a proxy for what a real-time forecaster would have
     seen, flagged ``collection2_tier1_used_as_realtime_proxy``; raise ``assumed_latency_hours``
     for strict reconstructions.
  3. Walk acquisition dates newest-first (at most ``max_candidates``); pick the first whose
     in-scene clear fraction (from ``qa_pixel`` clipped to the grid) >= ``min_clear_fraction``.
  4. Mosaic every WRS-2 path/row tile of the chosen date+platform.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Sequence
from datetime import timedelta
from typing import Annotated, Any

import numpy as np
import rasterio
from pydantic import Field, model_validator
from rasterio.enums import Resampling

from wildfire.core.layers import BandInfo, Layer, LayerMeta, LayerRole, ValueKind
from wildfire.core.provenance import Provenance, SourceArtifact
from wildfire.core.temporal import TemporalInfo
from wildfire.data.alignment import SourceRaster, align
from wildfire.data.cache import RawCache
from wildfire.data.http import HttpClient
from wildfire.data.providers.base import Fetched, LayerRequest, Provider, ProviderParams
from wildfire.data.providers.planetary import (
    PC_STAC_API,
    PlanetaryComputerSigner,
    read_clip_signed,
)
from wildfire.data.providers.raster_io import grid_tag, mosaic_to_grid
from wildfire.data.providers.stac import StacClient, StacItem

log = logging.getLogger(__name__)

SR_ASSETS = frozenset({"coastal", "blue", "green", "red", "nir08", "swir16", "swir22"})
LST_ASSET = "lwir11"
QA_ASSET = "qa_pixel"

# QA_PIXEL bit flags (USGS LSDS-1619 Table 6-3).
QA_FILL = 1 << 0
_QA_DILATED_CLOUD = 1 << 1
_QA_CIRRUS = 1 << 2
_QA_CLOUD = 1 << 3
_QA_CLOUD_SHADOW = 1 << 4
_QA_SNOW = 1 << 5
# Bits that make a pixel unusable for surface reflectance / temperature.
QA_CONTAMINATION = _QA_DILATED_CLOUD | _QA_CIRRUS | _QA_CLOUD | _QA_CLOUD_SHADOW | _QA_SNOW


def contamination_mask(qa: np.ndarray) -> np.ndarray:
    """Boolean mask of pixels that are fill/cloud/cirrus/shadow/snow (i.e. not usable)."""
    return ((qa & (QA_FILL | QA_CONTAMINATION)) != 0) | (qa == 0)


class LandsatC2L2Params(ProviderParams):
    collection: str = "landsat-c2-l2"
    bands: tuple[str, ...] = ("blue", "green", "red", "nir08", "swir16", "swir22")
    include_lst: bool = True
    lookback_days: Annotated[int, Field(ge=1, le=180)] = 30
    assumed_latency_hours: Annotated[float, Field(ge=0)] = 24.0 * 7
    min_clear_fraction: Annotated[float, Field(ge=0, le=1)] = 0.5
    max_candidates: Annotated[int, Field(ge=1, le=50)] = 6
    max_cloud_cover: Annotated[float, Field(ge=0, le=100)] = 80.0
    allowed_platforms: tuple[str, ...] = ("landsat-8", "landsat-9")
    stac_api: str = PC_STAC_API

    @model_validator(mode="after")
    def _check(self) -> LandsatC2L2Params:
        if self.collection != "landsat-c2-l2":
            raise ValueError("only 'landsat-c2-l2' is verified for this provider")
        unknown = set(self.bands) - SR_ASSETS
        if unknown:
            raise ValueError(f"unknown Landsat SR bands: {sorted(unknown)}")
        if not self.bands:
            raise ValueError("at least one surface-reflectance band is required")
        plats = {pf.lower() for pf in self.allowed_platforms}
        if not plats:
            raise ValueError("allowed_platforms must not be empty")
        if "landsat-7" in plats:
            log.warning("landsat-7 enabled: ETM+ SLC-off (post-2003) scenes have striped gaps")
        return self


class LandsatC2L2Planetary(Provider[StacItem, LandsatC2L2Params]):
    name = "landsat_c2l2_planetary"
    params_model = LandsatC2L2Params

    def __init__(self, cache: RawCache, http: HttpClient) -> None:
        super().__init__(cache, http)
        self._signer = PlanetaryComputerSigner(http)

    # --------------------------------------------------------------------- selection
    def _qa_clip(self, req: LayerRequest, it: StacItem) -> object:
        """Fetch (cached) the qa_pixel clip for one item; returns its cache Path or None."""
        p = self.parse_params(req)
        asset = it.assets.get(QA_ASSET)
        if asset is None:
            raise ValueError(f"{it.id} has no '{QA_ASSET}' asset")
        path = self.cache.path_for(
            "planetary-computer", p.collection, it.id, f"{QA_ASSET}__{grid_tag(req.spec.grid)}.tif"
        )
        art = read_clip_signed(
            self._signer,
            p.collection,
            asset.href,
            req.spec.grid,
            self.cache,
            path,
            SourceArtifact(
                identifier=f"{it.id}/{QA_ASSET}",
                url=asset.href,
                extra={"stac_item": it.self_href, "asset": QA_ASSET},
            ),
        )
        return path if art is not None else None

    def search(self, req: LayerRequest) -> Sequence[StacItem]:
        p = self.parse_params(req)
        as_of = req.spec.as_of
        latency = timedelta(hours=p.assumed_latency_hours)
        plats = {pf.lower() for pf in p.allowed_platforms}
        items = StacClient(self.http, p.stac_api).search(
            collections=[p.collection],
            bbox=req.spec.grid.lonlat_bounds(),
            datetime_range=(as_of - timedelta(days=p.lookback_days), as_of),
        )
        admissible = [
            it
            for it in items
            if str(it.properties.get("platform", "")).lower() in plats
            and _as_float(it.properties.get("eo:cloud_cover"), default=100.0) <= p.max_cloud_cover
            and it.datetime + latency <= as_of
        ]
        if not admissible:
            log.info("landsat: no admissible acquisition in lookback window")
            return []

        groups: dict[tuple[str, str], list[StacItem]] = defaultdict(list)
        for it in admissible:
            key = (str(it.properties.get("platform", "")), it.datetime.date().isoformat())
            groups[key].append(it)
        ordered = sorted(groups, key=lambda k: max(i.datetime for i in groups[k]), reverse=True)

        for key in ordered[: p.max_candidates]:
            tiles = sorted(groups[key], key=lambda i: i.id)
            qa_paths = [pth for it in tiles if (pth := self._qa_clip(req, it)) is not None]
            if not qa_paths:
                continue
            qa, valid = _read_qa_grid(qa_paths, req.spec.grid)
            covered = int(valid.sum())
            if covered == 0:
                continue
            clear = valid & ~contamination_mask(qa)
            frac = float(clear.sum()) / float(covered)
            log.info(
                "landsat: candidate %s clear_fraction=%.3f (threshold %.3f)",
                key,
                frac,
                p.min_clear_fraction,
            )
            if frac >= p.min_clear_fraction:
                log.info("landsat: chose acquisition %s (%d tile(s))", key, len(tiles))
                return tiles
        log.info("landsat: no acquisition met min_clear_fraction within max_candidates")
        return []

    # --------------------------------------------------------------------- fetch
    def fetch(self, req: LayerRequest, items: Sequence[StacItem]) -> list[Fetched]:
        p = self.parse_params(req)
        assets = [*p.bands, QA_ASSET, *([LST_ASSET] if p.include_lst else [])]
        tag = grid_tag(req.spec.grid)
        out: list[Fetched] = []
        for it in items:
            for key in assets:
                asset = it.assets.get(key)
                if asset is None:
                    raise ValueError(f"{it.id} has no asset '{key}'")
                path = self.cache.path_for(
                    "planetary-computer", p.collection, it.id, f"{key}__{tag}.tif"
                )
                art = read_clip_signed(
                    self._signer,
                    p.collection,
                    asset.href,
                    req.spec.grid,
                    self.cache,
                    path,
                    SourceArtifact(
                        identifier=f"{it.id}/{key}",
                        url=asset.href,
                        extra={
                            "stac_item": it.self_href,
                            "asset": key,
                            "platform": it.properties.get("platform"),
                            "eo:cloud_cover": it.properties.get("eo:cloud_cover"),
                            "landsat:collection_category": it.properties.get(
                                "landsat:collection_category"
                            ),
                        },
                    ),
                )
                if art is not None:
                    out.append(Fetched(path=path, artifact=art, item=(it, asset)))
        return out

    # --------------------------------------------------------------------- build
    def build(self, req: LayerRequest, fetched: list[Fetched]) -> list[Layer]:
        p = self.parse_params(req)
        grid = req.spec.grid
        by_asset: dict[str, list[Fetched]] = defaultdict(list)
        for f in fetched:
            by_asset[f.item[1].key].append(f)
        required = [*p.bands, QA_ASSET, *([LST_ASSET] if p.include_lst else [])]
        missing = [a for a in required if a not in by_asset]
        if missing:
            raise ValueError(f"landsat: assets missing after fetch: {missing}")

        qa, qa_valid = _read_qa_grid([f.path for f in by_asset[QA_ASSET]], grid)
        drop = ~qa_valid | contamination_mask(qa)

        bands: list[np.ndarray] = []
        valids: list[np.ndarray] = []
        steps: list[dict[str, object]] = []
        for b in p.bands:
            scale, offset = _scale_offset(by_asset[b], b)
            paths = [f.path for f in by_asset[b]]
            data, valid, used = mosaic_to_grid(
                paths, grid, ValueKind.CONTINUOUS, scale=scale, offset=offset
            )
            data[0][drop] = np.nan
            valid[0][drop] = False
            bands.append(data[0])
            valids.append(valid[0])
            steps.append({"band": b, "scale": scale, "offset": offset, "resampling": used})

        items = sorted({f.item[0].id: f.item[0] for f in fetched}.values(), key=lambda i: i.id)
        start = min(i.datetime for i in items)
        end = max(i.datetime for i in items)
        latency = timedelta(hours=p.assumed_latency_hours)
        temporal = TemporalInfo.observed(
            start,
            end,
            latency,
            note="available_at = acquisition + assumed_latency_hours (not a reported time)",
        )
        tiers = {str(i.properties.get("landsat:collection_category", "")) for i in items}
        flags = ["qa_pixel_cloud_cirrus_shadow_snow_masked"]
        if tiers & {"T1", "T2"}:
            flags.append("collection2_tier1_used_as_realtime_proxy")
        prov = Provenance(
            provider=self.name,
            dataset=p.collection,
            dataset_version="Collection 2 Level-2",
            license="USGS Landsat Collection 2: public domain (U.S. Government work)",
            citation="USGS Landsat 8/9 Collection 2 Level-2 Science Products; "
            "catalogue: Microsoft Planetary Computer",
            sources=tuple(f.artifact for f in fetched),
        ).with_step(
            "select_acquisition",
            rule="newest admissible with in-scene clear fraction >= min_clear_fraction",
            items=[i.id for i in items],
            min_clear_fraction=p.min_clear_fraction,
        )
        sr_prov = (
            prov.with_step("scale_offset_to_reflectance", bands=steps)
            .with_step("mosaic_and_align", grid_crs=grid.crs, resolution_m=grid.resolution_m)
            .with_step(
                "mask_by_qa_pixel",
                masked_bits="fill|dilated_cloud|cirrus|cloud|cloud_shadow|snow",
                source="USGS LSDS-1619 Table 6-3",
            )
        )
        layers = [
            Layer(
                meta=LayerMeta(
                    name=req.name,
                    role=LayerRole.INPUT,
                    value_kind=ValueKind.CONTINUOUS,
                    bands=tuple(BandInfo(name=b, units="reflectance") for b in p.bands),
                    temporal=temporal,
                    provenance=sr_prov,
                    quality_flags=tuple(flags),
                ),
                data=np.stack(bands).astype(np.float32),
                valid=np.stack(valids),
            )
        ]
        if p.include_lst:
            layers.append(self._lst_layer(req, by_asset[LST_ASSET], drop, temporal, prov, flags))
        return layers

    def _lst_layer(
        self,
        req: LayerRequest,
        lst_fetched: list[Fetched],
        drop: np.ndarray,
        temporal: TemporalInfo,
        prov: Provenance,
        flags: list[str],
    ) -> Layer:
        grid = req.spec.grid
        scale, offset = _scale_offset(lst_fetched, LST_ASSET)
        data, valid, used = mosaic_to_grid(
            [f.path for f in lst_fetched], grid, ValueKind.CONTINUOUS, scale=scale, offset=offset
        )
        data[0][drop] = np.nan
        valid[0][drop] = False
        lst_prov = prov.with_step(
            "scale_offset_to_kelvin", asset=LST_ASSET, scale=scale, offset=offset, unit="K"
        ).with_step(
            "mosaic_and_align", grid_crs=grid.crs, resolution_m=grid.resolution_m, resampling=used
        )
        return Layer(
            meta=LayerMeta(
                name=f"{req.name}_lst",
                role=LayerRole.INPUT,
                value_kind=ValueKind.CONTINUOUS,
                bands=(
                    BandInfo(
                        name="lst", units="K", description="land surface temperature (ST_B10)"
                    ),
                ),
                temporal=temporal,
                provenance=lst_prov,
                quality_flags=tuple(flags),
            ),
            data=data,
            valid=valid,
        )


def _read_qa_grid(paths: list[object], grid: object) -> tuple[np.ndarray, np.ndarray]:
    """Align one or more qa_pixel clips onto the grid (nearest). Returns (qa_int32, valid).

    ``qa_pixel`` COGs have no GeoTIFF nodata, so value 0 is treated as the inter-tile gap /
    outside-swath sentinel; the fill bit is handled separately in ``contamination_mask``.
    """
    from wildfire.core.grid import GridSpec

    assert isinstance(grid, GridSpec)
    out: np.ndarray | None = None
    valid: np.ndarray | None = None
    for p in sorted(paths, key=str):
        with rasterio.open(p) as ds:
            arr = ds.read()
            if arr.shape[0] != 1:
                raise ValueError(f"qa_pixel clip {p} has {arr.shape[0]} bands, expected 1")
            src = SourceRaster(arr.astype(np.int32), ds.transform, ds.crs, 0)
        data, ok, _ = align(src, grid, ValueKind.CATEGORICAL, Resampling.nearest)
        d2, ok2 = data[0], ok[0]
        if out is None or valid is None:
            out, valid = d2, ok2
        else:
            fill = ~valid & ok2
            out[fill] = d2[fill]
            valid |= ok2
    if out is None or valid is None:
        raise ValueError("no qa_pixel clips to align")
    return out, valid


def _scale_offset(fetched: list[Fetched], band: str) -> tuple[float, float]:
    """Extract a single consistent (scale, offset) from the STAC raster:bands of each tile."""
    metas: list[dict[str, Any]] = [(f.item[1].raster_bands or ({},))[0] for f in fetched]
    scales = {float(m.get("scale", 1.0)) for m in metas}
    offsets = {float(m.get("offset", 0.0)) for m in metas}
    if len(scales) != 1 or len(offsets) != 1:
        raise ValueError(f"inconsistent scale/offset across tiles for {band}")
    return scales.pop(), offsets.pop()


def _as_float(value: object, default: float) -> float:
    if isinstance(value, bool):
        return default
    if isinstance(value, int | float):
        return float(value)
    return default
