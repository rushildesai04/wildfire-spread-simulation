"""Sentinel-2 L2A surface reflectance from Element 84 Earth Search (collection
``sentinel-2-c1-l2a``), read as windowed COG requests. No credentials required.

Verified 2026-10-08: assets ``blue, green, red, nir, ...`` are uint16 COGs with
``raster:bands`` nodata=0, scale=0.0001, offset=-0.1 (offset harmonised across processing
baselines in Collection 1); ``scl`` is the uint8 Scene Classification Layer at 20 m.

Candidates: items acquired in [as_of - lookback, as_of] with tile cloud cover below the
threshold *and* ``acquisition + assumed_latency <= as_of``, grouped into acquisitions
(same platform, same UTC day; all tiles mosaicked). ``selection`` then chooses by the
clear fraction *inside the scene* (SCL), because tile-level cloud cover says little about
a 10 km box under a smoke plume. See Sentinel2Params.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Sequence
from datetime import timedelta
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import Field

from wildfire.core.layers import (
    CATEGORICAL_NODATA,
    BandInfo,
    Layer,
    LayerMeta,
    LayerRole,
    ValueKind,
)
from wildfire.core.provenance import Provenance, SourceArtifact
from wildfire.core.temporal import TemporalInfo
from wildfire.data.providers.base import (
    Fetched,
    LayerRequest,
    LayerUnavailable,
    Provider,
    ProviderParams,
)
from wildfire.data.providers.raster_io import fetch_clip, grid_tag, mosaic_to_grid
from wildfire.data.providers.stac import StacClient, StacItem

log = logging.getLogger(__name__)

REFLECTANCE_ASSETS = frozenset(
    {
        "coastal",
        "blue",
        "green",
        "red",
        "rededge1",
        "rededge2",
        "rededge3",
        "nir",
        "nir08",
        "nir09",
        "swir16",
        "swir22",
    }
)
SCL_CLASSES = {
    0: "no_data",
    1: "saturated_or_defective",
    2: "cast_shadows",
    3: "cloud_shadows",
    4: "vegetation",
    5: "not_vegetated",
    6: "water",
    7: "unclassified",
    8: "cloud_medium_probability",
    9: "cloud_high_probability",
    10: "thin_cirrus",
    11: "snow_or_ice",
}


AcqKey = tuple[str, str]  # (platform, UTC date)


def _acq_key(it: StacItem) -> AcqKey:
    return (str(it.properties.get("platform", "")), it.datetime.date().isoformat())


class Sentinel2Params(ProviderParams):
    collection: str = "sentinel-2-c1-l2a"
    bands: tuple[str, ...] = ("blue", "green", "red", "nir", "swir16", "swir22")
    max_cloud_cover: Annotated[float, Field(ge=0, le=100)] = 60.0
    lookback_days: Annotated[int, Field(ge=1, le=90)] = 20
    assumed_latency_hours: Annotated[float, Field(ge=0)] = 24.0
    mask_scl_classes: tuple[int, ...] = (1, 3, 8, 9, 10)
    include_scl_layer: bool = True
    selection: Literal["latest", "latest_clear", "composite"] = "latest_clear"
    """latest: newest admissible acquisition regardless of clouds.
    latest_clear: newest acquisition whose IN-SCENE clear fraction >= min_clear_fraction.
    composite: per-pixel most recent clear observation over up to max_candidates
    acquisitions, plus a `<name>_age_h` layer (hours from acquisition to as_of)."""
    min_clear_fraction: Annotated[float, Field(ge=0, le=1)] = 0.5
    max_candidates: Annotated[int, Field(ge=1, le=20)] = 6
    stac_api: str = "https://earth-search.aws.element84.com/v1"


class Sentinel2EarthSearch(Provider[StacItem, Sentinel2Params]):
    name = "sentinel2_earthsearch"
    params_model = Sentinel2Params

    def search(self, req: LayerRequest) -> Sequence[StacItem]:
        """Return admissible items of up to ``max_candidates`` acquisitions, newest first."""
        p = self.parse_params(req)
        if p.collection != "sentinel-2-c1-l2a":
            raise ValueError("only sentinel-2-c1-l2a has been verified for this provider")
        unknown = set(p.bands) - REFLECTANCE_ASSETS
        if unknown:
            raise ValueError(f"unknown Sentinel-2 bands: {sorted(unknown)}")
        as_of = req.spec.as_of
        latency = timedelta(hours=p.assumed_latency_hours)
        items = StacClient(self.http, p.stac_api).search(
            collections=[p.collection],
            bbox=req.spec.grid.lonlat_bounds(),
            datetime_range=(as_of - timedelta(days=p.lookback_days), as_of),
            query={"eo:cloud_cover": {"lt": p.max_cloud_cover}},
        )
        admissible = [it for it in items if it.datetime + latency <= as_of]
        dropped = len(items) - len(admissible)
        if dropped:
            log.info(
                "sentinel2: dropped %d item(s) not available by as_of (latency %s)",
                dropped,
                latency,
            )
        groups: dict[AcqKey, list[StacItem]] = defaultdict(list)
        for it in admissible:
            groups[_acq_key(it)].append(it)
        order = sorted(groups, key=lambda k: max(i.datetime for i in groups[k]), reverse=True)
        keep = order[: 1 if p.selection == "latest" else p.max_candidates]
        return [it for k in keep for it in sorted(groups[k], key=lambda i: i.id)]

    def _fetch_assets(
        self, req: LayerRequest, p: Sentinel2Params, items: Sequence[StacItem], keys: list[str]
    ) -> list[Fetched]:
        out: list[Fetched] = []
        tag = grid_tag(req.spec.grid)
        for it in items:
            for key in keys:
                asset = it.assets.get(key)
                if asset is None:
                    raise ValueError(f"{it.id} has no asset '{key}'")
                path = self.cache.path_for("earth-search", p.collection, it.id, f"{key}__{tag}.tif")
                art = fetch_clip(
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
                            "eo:cloud_cover": it.properties.get("eo:cloud_cover"),
                            "s2:processing_baseline": it.properties.get("s2:processing_baseline"),
                        },
                    ),
                )
                if art is not None:
                    out.append(Fetched(path=path, artifact=art, item=(it, asset)))
        return out

    def _clear(
        self, p: Sentinel2Params, scl_fetched: list[Fetched], req: LayerRequest
    ) -> np.ndarray:
        scl, ok, _ = mosaic_to_grid(
            [f.path for f in scl_fetched], req.spec.grid, ValueKind.CATEGORICAL
        )
        return np.asarray(ok[0] & ~np.isin(scl[0], p.mask_scl_classes))

    def fetch(self, req: LayerRequest, items: Sequence[StacItem]) -> list[Fetched]:
        p = self.parse_params(req)
        groups: dict[AcqKey, list[StacItem]] = defaultdict(list)
        for it in items:  # preserves newest-first order from search()
            groups[_acq_key(it)].append(it)
        if p.selection == "latest":
            return self._fetch_assets(req, p, items, [*p.bands, "scl"])

        out: list[Fetched] = []
        covered = np.zeros(req.spec.grid.shape, dtype=bool)
        report: list[str] = []
        for key, its in groups.items():
            scl_f = self._fetch_assets(req, p, its, ["scl"])
            if not scl_f:
                continue
            clear = self._clear(p, scl_f, req)
            frac = float(clear.mean())
            report.append(f"{key[0]} {key[1]}: clear {frac:.1%}")
            log.info("sentinel2: candidate %s %s in-scene clear fraction %.1f%%", *key, 100 * frac)
            if p.selection == "latest_clear":
                if frac >= p.min_clear_fraction:
                    # record the rejected candidates: they decided the selection
                    scl_f = [
                        Fetched(
                            f.path,
                            f.artifact.model_copy(
                                update={
                                    "extra": {**f.artifact.extra, "selection_candidates": report}
                                }
                            ),
                            f.item,
                        )
                        for f in scl_f
                    ]
                    return scl_f + self._fetch_assets(req, p, its, list(p.bands))
                continue
            # composite: take acquisitions that add clear pixels until coverage is complete
            if (clear & ~covered).any():
                out += scl_f + self._fetch_assets(req, p, its, list(p.bands))
                covered |= clear
            if covered.mean() >= 0.999:
                break
        if p.selection == "latest_clear":
            raise LayerUnavailable(
                f"no acquisition with in-scene clear fraction >= {p.min_clear_fraction:.0%} "
                f"({'; '.join(report) or 'no candidates'})"
            )
        return out

    def build(self, req: LayerRequest, fetched: list[Fetched]) -> list[Layer]:
        p = self.parse_params(req)
        grid = req.spec.grid
        by_acq: dict[AcqKey, dict[str, list[Fetched]]] = defaultdict(lambda: defaultdict(list))
        for f in fetched:
            by_acq[_acq_key(f.item[0])][f.item[1].key].append(f)
        # newest acquisition first: per pixel, the most recent clear observation wins
        order = sorted(
            by_acq,
            key=lambda k: max(f.item[0].datetime for fs in by_acq[k].values() for f in fs),
            reverse=True,
        )
        n_b = len(p.bands)
        refl = np.full((n_b, *grid.shape), np.nan, dtype=np.float32)
        filled = np.zeros(grid.shape, dtype=bool)
        scl_out = np.full((1, *grid.shape), CATEGORICAL_NODATA, dtype=np.int32)
        scl_ok = np.zeros((1, *grid.shape), dtype=bool)
        age_h = np.full(grid.shape, np.nan, dtype=np.float32)
        steps: list[dict[str, object]] = []
        used: list[StacItem] = []
        for key in order:
            assets = by_acq[key]
            missing = [b for b in [*p.bands, "scl"] if b not in assets]
            if missing:
                raise ValueError(f"sentinel2: assets missing for {key}: {missing}")
            scl, scl_valid, _ = mosaic_to_grid(
                [f.path for f in assets["scl"]], grid, ValueKind.CATEGORICAL
            )
            clear = scl_valid[0] & ~np.isin(scl[0], p.mask_scl_classes)
            stack = np.full((n_b, *grid.shape), np.nan, dtype=np.float32)
            joint = clear.copy()
            for i, b in enumerate(p.bands):
                meta: list[dict[str, Any]] = [
                    (f.item[1].raster_bands or ({},))[0] for f in assets[b]
                ]
                scales = {m.get("scale", 1.0) for m in meta}
                offsets = {m.get("offset", 0.0) for m in meta}
                if len(scales) != 1 or len(offsets) != 1:
                    raise ValueError(f"inconsistent scale/offset across tiles for band {b}")
                scale, offset = float(scales.pop()), float(offsets.pop())
                data, valid, rs = mosaic_to_grid(
                    [f.path for f in assets[b]],
                    grid,
                    ValueKind.CONTINUOUS,
                    scale=scale,
                    offset=offset,
                )
                stack[i] = data[0]
                joint &= valid[0]
                steps.append(
                    {
                        "acquisition": list(key),
                        "band": b,
                        "scale": scale,
                        "offset": offset,
                        "resampling": rs,
                    }
                )
            take = joint & ~filled
            if take.any() or not used:
                used += [f.item[0] for f in assets["scl"]]
            refl[:, take] = stack[:, take]
            acq_time = max(f.item[0].datetime for f in assets["scl"])
            age_h[take] = (req.spec.as_of - acq_time).total_seconds() / 3600.0
            # SCL: from the acquisition that supplied the pixel; else the newest one
            scl_take = take | (~scl_ok[0] & scl_valid[0] & ~filled)
            scl_out[0][scl_take] = scl[0][scl_take]
            scl_ok[0] |= scl_take & scl_valid[0]
            filled |= take

        items = sorted({i.id: i for i in used}.values(), key=lambda i: i.datetime)
        temporal = TemporalInfo.observed(
            items[0].datetime,
            items[-1].datetime,
            timedelta(hours=p.assumed_latency_hours),
            note="available_at = newest acquisition + assumed_latency_hours (not a reported time)",
        )
        prov = Provenance(
            provider=self.name,
            dataset=p.collection,
            license="Copernicus Sentinel data terms (free, full and open)",
            citation=(
                "Contains modified Copernicus Sentinel data; catalogue: Element 84 Earth Search v1"
            ),
            sources=tuple(f.artifact for f in fetched),
        )
        refl_prov = (
            prov.with_step(
                "select_acquisitions",
                rule=p.selection,
                min_clear_fraction=p.min_clear_fraction,
                items=[i.id for i in items],
                candidates=next(
                    (
                        f.artifact.extra["selection_candidates"]
                        for f in fetched
                        if "selection_candidates" in f.artifact.extra
                    ),
                    None,
                ),
            )
            .with_step("scale_offset_to_reflectance", bands=steps)
            .with_step("mosaic_and_align", grid_crs=grid.crs, resolution_m=grid.resolution_m)
            .with_step("mask_by_scl", classes=list(p.mask_scl_classes))
        )
        # SCL has no smoke class: smoke may be labelled cloud (8/9) or left unmasked.
        flags = ["scl_smoke_classification_unreliable"]
        if len({_acq_key(i) for i in items}) > 1:
            flags.append("multi_date_composite")
        valid = np.broadcast_to(filled, refl.shape).copy()
        layers = [
            Layer(
                meta=LayerMeta(
                    name=req.name,
                    role=LayerRole.INPUT,
                    value_kind=ValueKind.CONTINUOUS,
                    bands=tuple(BandInfo(name=b, units="reflectance") for b in p.bands),
                    temporal=temporal,
                    provenance=refl_prov,
                    quality_flags=tuple(flags),
                ),
                data=refl,
                valid=valid,
            )
        ]
        if p.selection == "composite":
            layers.append(
                Layer(
                    meta=LayerMeta(
                        name=f"{req.name}_age_h",
                        role=LayerRole.INPUT,
                        value_kind=ValueKind.CONTINUOUS,
                        bands=(
                            BandInfo(
                                name="age_h", units="h", description="as_of minus acquisition time"
                            ),
                        ),
                        temporal=temporal,
                        provenance=refl_prov,
                        quality_flags=tuple(flags),
                    ),
                    data=age_h[None],
                    valid=filled[None].copy(),
                )
            )
        if p.include_scl_layer:
            layers.append(
                Layer(
                    meta=LayerMeta(
                        name=f"{req.name}_scl",
                        role=LayerRole.INPUT,
                        value_kind=ValueKind.CATEGORICAL,
                        bands=(BandInfo(name="scl", units="class"),),
                        temporal=temporal,
                        provenance=prov.with_step(
                            "composite_scl", rule="source acquisition per pixel"
                        ),
                        categories=SCL_CLASSES,
                    ),
                    data=scl_out,
                    valid=scl_ok,
                )
            )
        return layers
