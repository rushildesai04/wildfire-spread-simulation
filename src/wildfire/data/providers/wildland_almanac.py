"""Wildland Almanac - California (v2026.1) fuels, canopy, and ecosystem layers.

The Wildland Almanac - California is an open, 30 m, Landsat-derived record of California
wildland properties for every *water year* 1985-2025, published on Source Cooperative as
Cloud-Optimised GeoTIFFs in EPSG:5070 (NAD83 / CONUS Albers), masked to the California
wildland extent. This provider reads the fuels and canopy components of the fire-behaviour
landscape (``Fire_LCP/``) plus optional continuous vegetation/hydrology layers.

Verified anonymously 2026-10-08 against
``https://data.source.coop/wildland-almanac/california/v2026.1`` (README, documentation PDF,
and the static STAC catalogue; CC BY 4.0). Citations below are to the documentation PDF.

Facts used here (documentation PDF, pages 1-6; README):

* **Water year** (PDF p.1, "Coverage"): water year ``YYYY`` spans 1 Oct ``YYYY-1`` to
  30 Sep ``YYYY``. STAC items carry ``start_datetime``/``end_datetime`` confirming this
  (e.g. ``FBFM40_2020`` -> 2019-10-01 .. 2020-09-30).
* **Fire_LCP** (PDF p.5-6, §3 band table): eight single-band Int32 COGs. Five per-year
  bands -- ``FBFM40`` (Scott & Burgan FBFM40 fuel model, categorical), ``CC`` (canopy
  cover, percent 0-100), ``CH`` (canopy *stand* height, decimetres -> /10 m), ``CBH``
  (canopy base height, decimetres -> /10 m), ``CBD`` (canopy bulk density, kg/m3 x100
  -> /100) -- and three static topographic bands (not read here; terrain has its own
  provider). **Invalid Fire_LCP pixels are encoded as 0 (the FARSITE v.4 LCP
  convention), NOT -9999** (PDF p.5), and the COGs carry *no* nodata tag, so this
  provider sets nodata=0 on the clip before resampling.
* **Other properties** (PDF p.2-4): Int16, nodata ``-9999``, each its own single-band COG
  named ``WildlandAlmanac_CA_{Collection}_{WaterYear}.tif``. Fractional-cover and
  soil-moisture-fraction layers are ``value x 10,000``; areal-mean canopy height is in
  centimetres; AET/runoff/soil-moisture are mm (/yr).
* **Mask** (README; PDF p.7 §4.4): masked pixels are *missing, not zero*.
* **Release** (README "Releases and versioning"): ``v2026.1`` stabilised 2026-08-29. That
  stabilisation date is the honest ``available_at``: under the default ``release_date``
  temporal policy a pre-2026 fire rejects every water year (correct -- the record did not
  exist yet); a retrospective study using ``condition_date`` admits any water year whose
  period ends before as_of and flags it ``released_after_as_of``.

Leakage (critical): water year WY contains the fire's own disturbance if 30 Sep WY >= as_of.
``water_year="auto"`` therefore selects the most recent *complete* water year strictly
before as_of (``water_year_of(as_of) - 1``), never the water year containing as_of.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import numpy as np
import rasterio
from pydantic import Field, model_validator

from wildfire.core.layers import BandInfo, Layer, LayerMeta, LayerName, LayerRole, ValueKind
from wildfire.core.provenance import Provenance, SourceArtifact
from wildfire.core.temporal import (
    AvailabilityBasis,
    TemporalInfo,
    TemporalKind,
    UTCDatetime,
    parse_utc,
)
from wildfire.data.http import rasterio_env
from wildfire.data.providers.base import (
    Fetched,
    LayerRequest,
    LayerUnavailable,
    Provider,
    ProviderParams,
)
from wildfire.data.providers.landfire_lfps import _categories_for
from wildfire.data.providers.raster_io import (
    gdal_path,
    grid_tag,
    mosaic_to_grid,
    window_for,
)

log = logging.getLogger(__name__)

BASE_URL = "https://data.source.coop/wildland-almanac/california/v2026.1"
DATASET_VERSION = "v2026.1"
MIN_WATER_YEAR = 1985
MAX_WATER_YEAR = 2025
MAX_LAYERS = 21

# README, "Releases and versioning": v2026.1 stabilised on 29 August 2026. This is the
# earliest date the record could have been obtained, so it is the reported availability.
RELEASE_DATE = datetime(2026, 8, 29, 0, 0, 0, tzinfo=UTC)
RELEASE_URL = "https://data.source.coop/wildland-almanac/california/README.md"

# Hosts whose COGs this provider will read. External JSON is hostile: an asset href is only
# followed if it is a local path (offline tests) or one of these verified public hosts.
_ALLOWED_COG_PREFIXES = (
    "https://data.source.coop/",
    "https://us-west-2.opendata.source.coop/",
)

# FARSITE LCP nodata (Fire_LCP) vs the -9999 used for every other property (PDF p.5).
_LCP_NODATA = 0
_OTHER_NODATA = -9999


class WildlandAlmanacFormatError(ValueError):
    """A Source Cooperative STAC item was not in the expected shape (treated as hostile)."""


@dataclass(frozen=True)
class ProductSpec:
    """Static description of one Almanac product (documentation PDF, pages cited inline)."""

    collection: str
    band_token: str | None
    """Fire_LCP sub-band token (item file ``{token}_{wy}.json``); None for standalone
    collections whose item file is ``{wy}.json`` and asset is ``{collection}_{wy}.tif``."""
    kind: ValueKind
    scale: float
    units: str
    description: str
    nodata: int
    group: Literal["fuel", "canopy", "extra"]


# Output-key -> product. Keys here are the *default* config values; a user remaps output
# layer/band names via params.layers. Scales convert stored integers to physical units.
_PRODUCTS: dict[str, ProductSpec] = {
    # --- Fire_LCP per-year fuels + canopy (PDF p.5-6 §3; nodata 0, FARSITE convention) ---
    "FBFM40": ProductSpec(
        "Fire_LCP",
        "FBFM40",
        ValueKind.CATEGORICAL,
        1.0,
        "class",
        "Scott & Burgan (2005) FBFM40 fire behaviour fuel model",
        _LCP_NODATA,
        "fuel",
    ),
    "CC": ProductSpec(
        "Fire_LCP",
        "CC",
        ValueKind.CONTINUOUS,
        1.0,
        "percent",
        "forest canopy cover (0-100%)",
        _LCP_NODATA,
        "canopy",
    ),
    "CH": ProductSpec(
        "Fire_LCP",
        "CH",
        ValueKind.CONTINUOUS,
        0.1,
        "m",
        "forest canopy STAND height (stored decimetres, /10 for m)",
        _LCP_NODATA,
        "canopy",
    ),
    "CBH": ProductSpec(
        "Fire_LCP",
        "CBH",
        ValueKind.CONTINUOUS,
        0.1,
        "m",
        "forest canopy base height (stored decimetres, /10 for m)",
        _LCP_NODATA,
        "canopy",
    ),
    "CBD": ProductSpec(
        "Fire_LCP",
        "CBD",
        ValueKind.CONTINUOUS,
        0.01,
        "kg/m3",
        "forest canopy bulk density (stored kg/m3 x100, /100)",
        _LCP_NODATA,
        "canopy",
    ),
    # --- Optional continuous vegetation / hydrology layers (PDF p.2-4; nodata -9999) ---
    "Veg_TreeFrac": ProductSpec(
        "Veg_TreeFrac",
        None,
        ValueKind.CONTINUOUS,
        1e-4,
        "fraction",
        "fractional tree canopy cover (stored x10000)",
        _OTHER_NODATA,
        "extra",
    ),
    "Veg_ShrubFrac": ProductSpec(
        "Veg_ShrubFrac",
        None,
        ValueKind.CONTINUOUS,
        1e-4,
        "fraction",
        "fractional shrub cover (stored x10000)",
        _OTHER_NODATA,
        "extra",
    ),
    "Veg_HerbFrac": ProductSpec(
        "Veg_HerbFrac",
        None,
        ValueKind.CONTINUOUS,
        1e-4,
        "fraction",
        "fractional herbaceous cover (stored x10000)",
        _OTHER_NODATA,
        "extra",
    ),
    "Veg_BareFrac": ProductSpec(
        "Veg_BareFrac",
        None,
        ValueKind.CONTINUOUS,
        1e-4,
        "fraction",
        "fractional bare/non-vegetated cover (stored x10000)",
        _OTHER_NODATA,
        "extra",
    ),
    "Veg_CanopyHt": ProductSpec(
        "Veg_CanopyHt",
        None,
        ValueKind.CONTINUOUS,
        1e-2,
        "m",
        "areal-mean canopy height incl. gaps (stored centimetres, /100 for m)",
        _OTHER_NODATA,
        "extra",
    ),
    "WaterFlux_SoilmoistureFrac": ProductSpec(
        "WaterFlux_SoilmoistureFrac",
        None,
        ValueKind.CONTINUOUS,
        1e-4,
        "fraction",
        "end-of-water-year rooting-zone water as fraction of storage (stored x10000)",
        _OTHER_NODATA,
        "extra",
    ),
    "WaterFlux_Soilmoisture": ProductSpec(
        "WaterFlux_Soilmoisture",
        None,
        ValueKind.CONTINUOUS,
        1.0,
        "mm",
        "end-of-water-year rooting-zone water-equivalent depth",
        _OTHER_NODATA,
        "extra",
    ),
    "WaterFlux_AET_ObservedPrecip": ProductSpec(
        "WaterFlux_AET_ObservedPrecip",
        None,
        ValueKind.CONTINUOUS,
        1.0,
        "mm/yr",
        "actual evapotranspiration (observed precipitation)",
        _OTHER_NODATA,
        "extra",
    ),
    "WaterFlux_AET_FixedPrecip": ProductSpec(
        "WaterFlux_AET_FixedPrecip",
        None,
        ValueKind.CONTINUOUS,
        1.0,
        "mm/yr",
        "evapotranspiration with precipitation non-limiting",
        _OTHER_NODATA,
        "extra",
    ),
    "WaterFlux_Runoff": ProductSpec(
        "WaterFlux_Runoff",
        None,
        ValueKind.CONTINUOUS,
        1.0,
        "mm/yr",
        "runoff plus deep percolation (observed precipitation)",
        _OTHER_NODATA,
        "extra",
    ),
    "WaterFlux_Runoff_FixedPrecip": ProductSpec(
        "WaterFlux_Runoff_FixedPrecip",
        None,
        ValueKind.CONTINUOUS,
        1.0,
        "mm/yr",
        "runoff in a year of average precipitation (SPI-48=0)",
        _OTHER_NODATA,
        "extra",
    ),
}

# Canonical band names/units for the combined Fire_LCP canopy layer, by product.
_CANOPY_BANDS: dict[str, tuple[str, str]] = {
    "CC": ("canopy_cover", "percent"),
    "CH": ("canopy_height", "m"),
    "CBH": ("canopy_base_height", "m"),
    "CBD": ("canopy_bulk_density", "kg/m3"),
}


def water_year_of(dt: datetime) -> int:
    """Water year containing ``dt``: Oct-Dec belong to the next calendar year's water year."""
    return dt.year + 1 if dt.month >= 10 else dt.year


def resolve_water_year(selection: int | Literal["auto"], as_of: datetime) -> int:
    """Resolve ``water_year`` against as_of.

    For ``"auto"`` this returns the most recent *complete* water year strictly before as_of,
    which is ``water_year_of(as_of) - 1`` -- never the water year containing as_of (whose
    period ends on/after as_of and would encode the fire's own disturbance). The result is
    clamped to the published range; a request with no admissible year raises.
    """
    if selection != "auto":
        return int(selection)
    wy = water_year_of(as_of) - 1
    if wy > MAX_WATER_YEAR:
        wy = MAX_WATER_YEAR
    if wy < MIN_WATER_YEAR:
        raise LayerUnavailable(
            f"no complete Wildland Almanac water year before as_of {as_of.isoformat()} "
            f"(earliest available is {MIN_WATER_YEAR})"
        )
    return wy


@dataclass(frozen=True)
class RequestedProduct:
    out_name: str
    product: str
    spec: ProductSpec
    water_year: int


class WildlandAlmanacParams(ProviderParams):
    layers: Mapping[LayerName, str] = Field(
        default_factory=lambda: {
            "fbfm40": "FBFM40",
            "canopy_cover": "CC",
            "canopy_height": "CH",
            "canopy_base_height": "CBH",
            "canopy_bulk_density": "CBD",
        }
    )
    """Output name -> Almanac product. Canopy products (CC/CH/CBH/CBD) combine into one
    layer named after the request; the FBFM40 fuel model and each vegetation/hydrology
    product are their own layers named by the output key."""
    water_year: int | Literal["auto"] = "auto"
    release_date: UTCDatetime | None = None
    """Override the reported stabilisation date (recorded as DECLARED). Default: the
    v2026.1 stabilisation date (2026-08-29), recorded as REPORTED."""

    @model_validator(mode="after")
    def _check(self) -> WildlandAlmanacParams:
        if not self.layers:
            raise ValueError("at least one layer is required")
        if len(self.layers) > MAX_LAYERS:
            raise ValueError(f"at most {MAX_LAYERS} products per request")
        unknown = sorted(set(self.layers.values()) - set(_PRODUCTS))
        if unknown:
            raise ValueError(f"unsupported product(s) {unknown}; supported: {sorted(_PRODUCTS)}")
        if self.water_year != "auto" and not (
            MIN_WATER_YEAR <= int(self.water_year) <= MAX_WATER_YEAR
        ):
            raise ValueError(
                f"water_year must be in [{MIN_WATER_YEAR}, {MAX_WATER_YEAR}] or 'auto'"
            )
        return self


class WildlandAlmanac(Provider[RequestedProduct, WildlandAlmanacParams]):
    name = "wildland_almanac"
    params_model = WildlandAlmanacParams

    # ------------------------------------------------------------------ search
    def search(self, req: LayerRequest) -> Sequence[RequestedProduct]:
        # No network here: the STAC item is only fetched in fetch() on a cache miss, so a
        # fully cached scene re-ingests without contacting Source Cooperative.
        p = self.parse_params(req)
        wy = resolve_water_year(p.water_year, req.spec.as_of)
        out: list[RequestedProduct] = []
        for out_name, product in p.layers.items():
            out.append(RequestedProduct(out_name, product, _PRODUCTS[product], wy))
        return out

    # ------------------------------------------------------------------ fetch
    def fetch(self, req: LayerRequest, items: Sequence[RequestedProduct]) -> list[Fetched]:
        tag = grid_tag(req.spec.grid)
        out: list[Fetched] = []
        for it in items:
            cache_path = self.cache.path_for(
                "wildland_almanac",
                DATASET_VERSION,
                f"{it.product}_{it.water_year}__{tag}",
                "data.tif",
            )
            cached = self.cache.lookup(cache_path)
            if cached is not None:
                log.info("cache hit: %s", cache_path.relative_to(self.cache.paths.root))
                out.append(Fetched(path=cache_path, artifact=cached, item=it))
                continue
            href, start, end = self._discover(it)
            artifact = self._clip(href, req, cache_path, it, start, end)
            if artifact is not None:
                out.append(Fetched(path=cache_path, artifact=artifact, item=it))
        return out

    def _item_url(self, it: RequestedProduct) -> str:
        stem = f"{it.spec.band_token}_{it.water_year}" if it.spec.band_token else str(it.water_year)
        return f"{BASE_URL}/stac/{it.spec.collection}/items/{stem}.json"

    def _discover(self, it: RequestedProduct) -> tuple[str, datetime, datetime]:
        """Fetch the item's STAC JSON, returning (asset href, valid_start, valid_end).

        The STAC response is untrusted: parsed strictly, the asset host is allow-listed,
        and the item's declared water year must match the requested one.
        """
        url = self._item_url(it)
        try:
            obj = json.loads(self.http.get(url))
        except json.JSONDecodeError as exc:
            raise WildlandAlmanacFormatError(f"STAC item {url} is not JSON") from exc
        if not isinstance(obj, dict):
            raise WildlandAlmanacFormatError(f"STAC item {url} is not an object")
        assets = obj.get("assets")
        props = obj.get("properties")
        if not isinstance(assets, dict) or not isinstance(props, dict):
            raise WildlandAlmanacFormatError(f"STAC item {url} missing assets/properties")
        data = assets.get("data")
        if not isinstance(data, dict) or not isinstance(data.get("href"), str):
            raise WildlandAlmanacFormatError(f"STAC item {url} has no 'data' asset href")
        href = self._safe_href(data["href"], url)
        s, e = props.get("start_datetime"), props.get("end_datetime")
        if not isinstance(s, str) or not isinstance(e, str):
            raise WildlandAlmanacFormatError(f"STAC item {url} missing start/end datetime")
        start, end = parse_utc(s), parse_utc(e)
        if water_year_of(end) != it.water_year:
            raise WildlandAlmanacFormatError(
                f"STAC item {url} declares water year {water_year_of(end)}, expected "
                f"{it.water_year}"
            )
        return href, start, end

    @staticmethod
    def _safe_href(href: str, item_url: str) -> str:
        if "://" not in href:  # local path (offline tests read a tmp GeoTIFF directly)
            return href
        if href.startswith(_ALLOWED_COG_PREFIXES) and href.endswith(".tif"):
            return href
        raise WildlandAlmanacFormatError(
            f"STAC item {item_url} points at a disallowed asset href: {href[:80]}"
        )

    def _clip(
        self,
        href: str,
        req: LayerRequest,
        cache_path: Path,
        it: RequestedProduct,
        start: datetime,
        end: datetime,
    ) -> SourceArtifact | None:
        """Clip the COG to the scene footprint and cache it with the documented nodata.

        Like ``raster_io.fetch_clip`` but forces ``it.spec.nodata`` onto the clip: the
        Fire_LCP COGs encode missing pixels as 0 (FARSITE convention, PDF p.5) yet carry no
        nodata tag, so the value must be stamped *before* resampling or bilinear/average
        would blend 0 into real canopy values at the mask edge.
        """
        grid = req.spec.grid
        with rasterio_env(), rasterio.open(gdal_path(href)) as src:
            win = window_for(src, grid)
            if win is None:
                return None
            log.info("reading %dx%d window from %s", win.width, win.height, href)
            data = src.read(window=win)
            profile = {
                "driver": "GTiff",
                "width": int(win.width),
                "height": int(win.height),
                "count": src.count,
                "dtype": src.dtypes[0],
                "crs": src.crs,
                "transform": src.window_transform(win),
                "nodata": it.spec.nodata,
                "compress": "deflate",
            }
            crs_str = src.crs.to_string()
            res = (abs(src.transform.a), abs(src.transform.e))
            clip_bounds = rasterio.windows.bounds(win, src.transform)
            win_meta = [win.col_off, win.row_off, win.width, win.height]

        def _write(tmp: Path) -> None:
            with rasterio.open(tmp, "w", **profile) as dst:
                dst.write(data)
                dst.set_band_description(1, f"{it.product}_{it.water_year}")

        artifact = SourceArtifact(
            identifier=f"{it.spec.collection}/{it.product}_{it.water_year}",
            url=href if href.startswith("https://") else None,
            source_crs=crs_str,
            source_resolution=res,
            source_bounds=tuple(clip_bounds),
            extra={
                "water_year": it.water_year,
                "valid_start": start.isoformat(),
                "valid_end": end.isoformat(),
                "nodata": it.spec.nodata,
                "window": win_meta,
            },
        )
        return self.cache.store(cache_path, _write, artifact)

    # ------------------------------------------------------------------ build
    def build(self, req: LayerRequest, fetched: list[Fetched]) -> list[Layer]:
        p = self.parse_params(req)
        grid = req.spec.grid
        wy = resolve_water_year(p.water_year, req.spec.as_of)
        temporal = self._temporal(p, wy)
        layers: list[Layer] = []
        any_valid = False
        fuel_valid: np.ndarray | None = None

        for f in fetched:
            it: RequestedProduct = f.item
            if it.spec.group != "fuel":
                continue
            data, valid, used = mosaic_to_grid([f.path], grid, ValueKind.CATEGORICAL)
            any_valid = any_valid or bool(valid.any())
            fuel_valid = valid[0] if fuel_valid is None else fuel_valid | valid[0]
            layers.append(
                self._layer(
                    it.out_name,
                    ValueKind.CATEGORICAL,
                    data,
                    valid,
                    (BandInfo(name=it.out_name, units="class", description=it.spec.description),),
                    temporal,
                    wy,
                    [it],
                    (f.artifact,),
                    used,
                    categories=_categories_for("FBFM40"),
                )
            )

        canopy = [f for f in fetched if f.item.spec.group == "canopy"]
        if canopy:
            bands: list[BandInfo] = []
            arrays: list[np.ndarray] = []
            valids: list[np.ndarray] = []
            used_all: list[str] = []
            for f in canopy:
                it = f.item
                band_name, units = _CANOPY_BANDS[it.product]
                data, valid, used = mosaic_to_grid(
                    [f.path], grid, ValueKind.CONTINUOUS, scale=it.spec.scale
                )
                arrays.append(data[0])
                valids.append(valid[0])
                used_all.append(used[0])
                bands.append(BandInfo(name=band_name, units=units, description=it.spec.description))
            stacked = np.stack(arrays)
            stacked_valid = np.stack(valids)
            if fuel_valid is not None:
                # Fire_LCP stores "no forest canopy" as 0, which the FARSITE convention also uses
                # for nodata. Where the fuel model is valid (mapped wildland) a 0 canopy means
                # non-forest: emit a VALID 0 so grass/shrub pixels are not treated as data gaps
                # by simulators and learned models (flagged below).
                fill = fuel_valid[None] & ~stacked_valid
                stacked[fill] = 0.0
                stacked_valid = stacked_valid | fill
            any_valid = any_valid or bool(stacked_valid.any())
            layers.append(
                self._layer(
                    req.name,
                    ValueKind.CONTINUOUS,
                    stacked.astype(np.float32),
                    stacked_valid,
                    tuple(bands),
                    temporal,
                    wy,
                    [f.item for f in canopy],
                    tuple(f.artifact for f in canopy),
                    used_all,
                    categories=None,
                )
            )

        for f in fetched:
            it = f.item
            if it.spec.group != "extra":
                continue
            data, valid, used = mosaic_to_grid(
                [f.path], grid, ValueKind.CONTINUOUS, scale=it.spec.scale
            )
            any_valid = any_valid or bool(valid.any())
            layers.append(
                self._layer(
                    it.out_name,
                    ValueKind.CONTINUOUS,
                    data,
                    valid,
                    (
                        BandInfo(
                            name=it.out_name, units=it.spec.units, description=it.spec.description
                        ),
                    ),
                    temporal,
                    wy,
                    [it],
                    (f.artifact,),
                    used,
                    categories=None,
                )
            )

        if not any_valid:
            raise LayerUnavailable(
                f"{self.name}: scene has no valid pixels in water year {wy}; it is outside "
                "the California wildland extent (masked pixels are missing, not zero)"
            )
        return layers

    def _temporal(self, p: WildlandAlmanacParams, wy: int) -> TemporalInfo:
        valid_start = datetime(wy - 1, 10, 1, 0, 0, 0, tzinfo=UTC)
        valid_end = datetime(wy, 9, 30, 23, 59, 59, tzinfo=UTC)
        if p.release_date is None:
            available_at = RELEASE_DATE
            basis = AvailabilityBasis.REPORTED
            note = (
                f"Wildland Almanac - California {DATASET_VERSION} water year {wy} "
                f"(1 Oct {wy - 1} - 30 Sep {wy}); release stabilised {RELEASE_URL}"
            )
        else:
            available_at = p.release_date
            basis = AvailabilityBasis.DECLARED
            note = (
                f"Wildland Almanac - California {DATASET_VERSION} water year {wy}; "
                "release date declared in config"
            )
        return TemporalInfo(
            kind=TemporalKind.STATIC_VERSIONED,
            valid_start=valid_start,
            valid_end=valid_end,
            available_at=available_at,
            availability_basis=basis,
            note=note,
        )

    def _layer(
        self,
        name: str,
        kind: ValueKind,
        data: np.ndarray,
        valid: np.ndarray,
        bands: tuple[BandInfo, ...],
        temporal: TemporalInfo,
        wy: int,
        items: Sequence[RequestedProduct],
        sources: tuple[SourceArtifact, ...],
        resampling: list[str],
        categories: dict[int, str] | None,
    ) -> Layer:
        has_lcp = any(it.spec.nodata == _LCP_NODATA for it in items)
        flags = [
            "masked_pixels_are_missing_not_zero",
            "wildland_almanac_water_year_oct_sep",
        ]
        if has_lcp:
            flags.append("fire_lcp_zero_encodes_nodata")
            if any(it.spec.group == "canopy" for it in items):
                flags.append("canopy_zero_where_fuel_valid")
        prov = (
            Provenance(
                provider=self.name,
                dataset="wildland_almanac_california",
                dataset_version=DATASET_VERSION,
                license="CC BY 4.0",
                citation="Goulden, M.L. (2026). The Wildland Almanac - California "
                "(Version v2026.1). Source Cooperative. CC BY.",
                sources=sources,
            )
            .with_step(
                "stac_discover",
                water_year=wy,
                products=[it.product for it in items],
            )
            .with_step("clip", nodata=[it.spec.nodata for it in items])
            .with_step("align", resampling=resampling, scale=[it.spec.scale for it in items])
        )
        return Layer(
            meta=LayerMeta(
                name=name,
                role=LayerRole.INPUT,
                value_kind=kind,
                bands=bands,
                temporal=temporal,
                provenance=prov,
                quality_flags=tuple(flags),
                categories=categories,
            ),
            data=data,
            valid=valid,
        )


__all__ = [
    "BASE_URL",
    "MAX_WATER_YEAR",
    "MIN_WATER_YEAR",
    "RELEASE_DATE",
    "WildlandAlmanac",
    "WildlandAlmanacFormatError",
    "WildlandAlmanacParams",
    "resolve_water_year",
    "water_year_of",
]
