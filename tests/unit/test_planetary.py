"""Planetary Computer providers (3DEP + Landsat C2 L2): SAS token caching/refresh, href
signing, token redaction, PC pagination, QA_PIXEL bit masking, and leakage-safe selection.

All offline. STAC + SAS responses are served by an ``httpx.MockTransport``; asset hrefs point
at tiny GeoTIFFs written into ``tmp_path`` (local paths, so signing is skipped and harmless).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from wildfire.core.grid import GridSpec
from wildfire.core.paths import DataPaths
from wildfire.core.scene import SceneSpec
from wildfire.data.cache import RawCache
from wildfire.data.http import HttpClient
from wildfire.data.providers.base import LayerRequest, LayerUnavailable
from wildfire.data.providers.landsat import (
    LandsatC2L2Planetary,
    contamination_mask,
)
from wildfire.data.providers.planetary import (
    PC_SAS_ENDPOINT,
    PlanetaryComputerError,
    PlanetaryComputerSigner,
    Usgs3depPlanetary,
)
from wildfire.data.providers.stac import StacClient

BBOX = (-120.165, 38.735, -120.135, 38.765)
AS_OF = datetime(2021, 8, 27, tzinfo=UTC)
SECRET_TOKEN = "st=2026-01-01T00%3A00%3A00Z&se=2099-01-01T00%3A00%3A00Z&sp=rl&sig=SECRETSIG123"


def _spec(as_of: datetime = AS_OF) -> SceneSpec:
    return SceneSpec(
        scene_id="pc_unit",
        fire_id="f",
        as_of=as_of,
        grid=GridSpec.from_bbox(BBOX, "auto_utm", 30),
        target_horizons_h=(24.0,),
    )


def _req(name: str, params: dict[str, Any], spec: SceneSpec | None = None) -> LayerRequest:
    return LayerRequest(name=name, spec=spec or _spec(), params=params, config_dir=Path("."))


def _write_tif(
    path: Path,
    grid: GridSpec,
    value: float,
    dtype: str,
    nodata: float | None,
) -> str:
    """Write a single-band GeoTIFF (filled with ``value``) covering the grid + margin."""
    res = grid.resolution_m
    west, north = grid.west - 300.0, grid.north + 300.0
    w, h = grid.width + 20, grid.height + 20
    arr = np.full((1, h, w), value, dtype=np.dtype(dtype))
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=w,
        height=h,
        count=1,
        dtype=np.dtype(dtype).name,
        crs=grid.crs,
        transform=from_origin(west, north, res, res),
        nodata=nodata,
        compress="deflate",
    ) as dst:
        dst.write(arr)
    return str(path)


def _sas_payload(expiry: str = "2099-01-01T00:00:00Z") -> dict[str, str]:
    return {"token": SECRET_TOKEN, "msft:expiry": expiry}


# --------------------------------------------------------------------- SAS token / signing
def test_token_cached_and_refreshed_on_expiry() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return httpx.Response(200, json=_sas_payload())  # far-future expiry

    signer = PlanetaryComputerSigner(HttpClient(transport=httpx.MockTransport(handler)))
    assert signer.token_for("landsat-c2-l2") == SECRET_TOKEN
    assert signer.token_for("landsat-c2-l2") == SECRET_TOKEN
    assert len(calls) == 1  # second call served from cache
    signer.token_for("3dep-seamless")
    assert len(calls) == 2  # different collection -> separate token


def test_token_refetched_before_expiry_margin() -> None:
    calls: list[str] = []
    soon = (datetime.now(UTC) + timedelta(minutes=5)).isoformat().replace("+00:00", "Z")

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return httpx.Response(200, json=_sas_payload(expiry=soon))

    signer = PlanetaryComputerSigner(
        HttpClient(transport=httpx.MockTransport(handler)),
        refresh_margin=timedelta(minutes=10),
    )
    signer.token_for("landsat-c2-l2")
    signer.token_for("landsat-c2-l2")
    assert len(calls) == 2  # expires within the refresh margin -> always refetched


def test_sign_appends_token_only_to_pc_blob_urls() -> None:
    signer = PlanetaryComputerSigner(
        HttpClient(
            transport=httpx.MockTransport(lambda r: httpx.Response(200, json=_sas_payload()))
        )
    )
    blob = "https://landsateuwest.blob.core.windows.net/landsat-c2/x/B4.tif"
    signed = signer.sign(blob, "landsat-c2-l2")
    assert signed == f"{blob}?{SECRET_TOKEN}" and SECRET_TOKEN in signed
    # local paths and foreign hosts pass through unchanged, without fetching a token
    assert signer.sign("/tmp/local.tif", "landsat-c2-l2") == "/tmp/local.tif"
    assert signer.sign("https://example.com/a.tif", "landsat-c2-l2") == "https://example.com/a.tif"


def test_sign_rejects_unsafe_collection() -> None:
    signer = PlanetaryComputerSigner(HttpClient())
    with pytest.raises(ValueError, match="unsafe collection"):
        signer.token_for("../etc/passwd")


def test_bad_sas_response_raises() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"no_token": True})

    signer = PlanetaryComputerSigner(HttpClient(transport=httpx.MockTransport(handler)))
    with pytest.raises(PlanetaryComputerError, match="missing token"):
        signer.token_for("landsat-c2-l2")


# --------------------------------------------------------------------- PC pagination (stac.py)
def test_pc_style_pagination_follows_query_href() -> None:
    """PC returns next.href with a query string while the token rides in the re-POSTed body."""
    base = "https://planetarycomputer.microsoft.com/api/stac/v1"
    bodies: list[dict[str, Any]] = []

    def feature(item_id: str) -> dict[str, Any]:
        return {
            "type": "Feature",
            "id": item_id,
            "collection": "landsat-c2-l2",
            "bbox": [-121, 38, -120, 39],
            "properties": {"datetime": "2021-08-20T00:00:00Z"},
            "assets": {},
            "links": [],
        }

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body)
        if "token" not in body:
            nxt = {
                "rel": "next",
                "method": "POST",
                "href": f"{base}/search?collections=landsat-c2-l2",  # query differs from base
                "body": {**body, "token": "next:landsat-c2-l2:ITEM1"},
            }
            return httpx.Response(200, json={"features": [feature("ITEM1")], "links": [nxt]})
        return httpx.Response(200, json={"features": [feature("ITEM2")], "links": []})

    client = StacClient(HttpClient(transport=httpx.MockTransport(handler)), api_url=base)
    items = client.search(collections=["landsat-c2-l2"], bbox=BBOX)
    assert [it.id for it in items] == ["ITEM1", "ITEM2"]
    assert bodies[1]["token"] == "next:landsat-c2-l2:ITEM1"  # continuation token re-POSTed


# --------------------------------------------------------------------- QA_PIXEL bit masking
def test_qa_contamination_bit_cases() -> None:
    clear = 0b0101010101000000  # bit6 clear + confidence bits, none of bits0-5 -> usable
    cases = {
        clear: False,
        0b0000000000001000: True,  # bit3 cloud
        0b0000000000000010: True,  # bit1 dilated cloud
        0b0000000000000100: True,  # bit2 cirrus
        0b0000000000010000: True,  # bit4 cloud shadow
        0b0000000000100000: True,  # bit5 snow
        0b0000000000000001: True,  # bit0 fill
        0: True,  # no bits set -> outside swath / gap sentinel
        0b0000000010000000 | clear: False,  # bit7 water on a clear pixel stays usable
    }
    qa = np.array([list(cases)], dtype=np.int32)
    expected = np.array([list(cases.values())], dtype=bool)
    assert np.array_equal(contamination_mask(qa), expected)


# --------------------------------------------------------------------- 3DEP end-to-end
def _stac_feature(
    item_id: str, collection: str, dt: str, assets: dict[str, dict[str, Any]], **props: Any
) -> dict[str, Any]:
    return {
        "type": "Feature",
        "id": item_id,
        "collection": collection,
        "bbox": [-121, 38, -120, 39],
        "properties": {"datetime": dt, **props},
        "assets": assets,
        "links": [{"rel": "self", "href": f"https://stac.invalid/{collection}/{item_id}"}],
    }


def test_3dep_selects_requested_gsd_and_builds_elevation(tmp_path: Path) -> None:
    spec = _spec()
    dem10 = _write_tif(tmp_path / "dem10.tif", spec.grid, 1500.0, "float32", None)
    dem30 = _write_tif(tmp_path / "dem30.tif", spec.grid, 500.0, "float32", None)

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["collections"] == ["3dep-seamless"]
        feats = [
            _stac_feature(
                "n39w121-13",
                "3dep-seamless",
                "2021-01-01T00:00:00Z",
                {"data": {"href": dem10}},
                gsd=10,
            ),
            _stac_feature(
                "n39w121-1",
                "3dep-seamless",
                "2021-01-01T00:00:00Z",
                {"data": {"href": dem30}},
                gsd=30,
            ),
        ]
        return httpx.Response(200, json={"features": feats, "links": []})

    paths = DataPaths(tmp_path / "data")
    provider = Usgs3depPlanetary(
        RawCache(paths), HttpClient(transport=httpx.MockTransport(handler))
    )
    layers = provider.ingest(_req("elevation", {"gsd": 10}, spec))
    assert len(layers) == 1
    elev = layers[0]
    assert elev.meta.name == "elevation"
    assert elev.meta.bands[0].name == "elevation" and elev.meta.bands[0].units == "m"
    assert elev.meta.temporal.kind.value == "static_invariant"
    assert "vertical_datum_navd88" in elev.meta.quality_flags
    assert abs(float(np.nanmedian(elev.data[elev.valid])) - 1500.0) < 1e-3  # gsd=10 tile chosen


def test_3dep_no_item_at_requested_gsd_is_unavailable(tmp_path: Path) -> None:
    spec = _spec()
    dem30 = _write_tif(tmp_path / "dem30.tif", spec.grid, 500.0, "float32", None)

    def handler(request: httpx.Request) -> httpx.Response:
        feats = [
            _stac_feature(
                "n39w121-1",
                "3dep-seamless",
                "2021-01-01T00:00:00Z",
                {"data": {"href": dem30}},
                gsd=30,
            )
        ]
        return httpx.Response(200, json={"features": feats, "links": []})

    provider = Usgs3depPlanetary(
        RawCache(DataPaths(tmp_path / "data")), HttpClient(transport=httpx.MockTransport(handler))
    )
    with pytest.raises(LayerUnavailable):
        provider.ingest(_req("elevation", {"gsd": 10}, spec))


# --------------------------------------------------------------------- Landsat end-to-end
SR_RB = [{"scale": 2.75e-05, "offset": -0.2, "nodata": 0, "data_type": "uint16"}]
LST_RB = [{"scale": 0.00341802, "offset": 149.0, "nodata": 0, "unit": "kelvin"}]


class _LandsatFixtures:
    """Shared tiny rasters for Landsat offline tests (SR/LST + clear & cloudy QA)."""

    def __init__(self, tmp_path: Path, grid: GridSpec) -> None:
        self.sr = {
            b: _write_tif(tmp_path / f"sr_{b}.tif", grid, 10000, "uint16", 0)
            for b in ("blue", "green", "red", "nir08", "swir16", "swir22")
        }
        self.lst = _write_tif(tmp_path / "lst.tif", grid, 43631, "uint16", 0)  # ~298 K
        self.qa_clear = _write_tif(tmp_path / "qa_clear.tif", grid, 0b0101010101000000, "uint16", 0)
        self.qa_cloud = _write_tif(tmp_path / "qa_cloud.tif", grid, 0b0000000000001000, "uint16", 0)

    def assets(self, qa_href: str) -> dict[str, dict[str, Any]]:
        a: dict[str, dict[str, Any]] = {
            b: {"href": self.sr[b], "raster:bands": SR_RB} for b in self.sr
        }
        a["lwir11"] = {"href": self.lst, "raster:bands": LST_RB}
        a["qa_pixel"] = {"href": qa_href}
        return a


def test_landsat_selection_latency_and_clear_fraction(tmp_path: Path) -> None:
    """Newest scene is excluded by latency; next is too cloudy; the clear older scene wins."""
    spec = _spec()
    fx = _LandsatFixtures(tmp_path, spec.grid)
    seen_sas: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.startswith(PC_SAS_ENDPOINT):
            seen_sas.append(url)
            return httpx.Response(200, json=_sas_payload())
        feats = [
            # too recent: acquisition + 7d latency > as_of (2021-08-27) -> dropped despite clear
            _stac_feature(
                "LC08_RECENT",
                "landsat-c2-l2",
                "2021-08-26T18:39:40Z",
                fx.assets(fx.qa_clear),
                platform="landsat-8",
                **{"eo:cloud_cover": 1, "landsat:collection_category": "T1"},
            ),
            # admissible but fully cloudy in-scene -> clear_fraction 0 < 0.5 -> skipped
            _stac_feature(
                "LC08_CLOUDY",
                "landsat-c2-l2",
                "2021-08-10T18:39:40Z",
                fx.assets(fx.qa_cloud),
                platform="landsat-8",
                **{"eo:cloud_cover": 1, "landsat:collection_category": "T1"},
            ),
            # admissible and clear -> chosen
            _stac_feature(
                "LC08_CLEAR",
                "landsat-c2-l2",
                "2021-07-28T18:39:40Z",
                fx.assets(fx.qa_clear),
                platform="landsat-8",
                **{"eo:cloud_cover": 1, "landsat:collection_category": "T1"},
            ),
        ]
        return httpx.Response(200, json={"features": feats, "links": []})

    paths = DataPaths(tmp_path / "data")
    provider = LandsatC2L2Planetary(
        RawCache(paths), HttpClient(transport=httpx.MockTransport(handler))
    )
    layers = {la.meta.name: la for la in provider.ingest(_req("optical", {}, spec))}
    assert set(layers) == {"optical", "optical_lst"}
    chosen = {s.identifier.split("/")[0] for s in layers["optical"].meta.provenance.sources}
    assert chosen == {"LC08_CLEAR"}  # latency + clear-fraction selection
    available_at = layers["optical"].meta.temporal.available_at
    assert available_at is not None and available_at <= spec.as_of  # no leakage
    assert not seen_sas  # local hrefs -> signing skipped, SAS endpoint never contacted


def test_landsat_reflectance_lst_and_token_never_recorded(tmp_path: Path) -> None:
    spec = _spec()
    fx = _LandsatFixtures(tmp_path, spec.grid)

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).startswith(PC_SAS_ENDPOINT):
            return httpx.Response(200, json=_sas_payload())
        feats = [
            _stac_feature(
                "LC08_CLEAR",
                "landsat-c2-l2",
                "2021-07-28T18:39:40Z",
                fx.assets(fx.qa_clear),
                platform="landsat-8",
                **{"eo:cloud_cover": 1, "landsat:collection_category": "T1"},
            )
        ]
        return httpx.Response(200, json={"features": feats, "links": []})

    paths = DataPaths(tmp_path / "data")
    provider = LandsatC2L2Planetary(
        RawCache(paths), HttpClient(transport=httpx.MockTransport(handler))
    )
    layers = {la.meta.name: la for la in provider.ingest(_req("optical", {}, spec))}
    opt, lst = layers["optical"], layers["optical_lst"]

    refl = opt.data[opt.valid]
    assert refl.size and abs(float(np.median(refl)) - (10000 * 2.75e-05 - 0.2)) < 1e-4
    lstv = lst.data[lst.valid]
    assert lstv.size and abs(float(np.median(lstv)) - (43631 * 0.00341802 + 149.0)) < 1e-2
    assert lst.meta.bands[0].units == "K"
    steps = {s.operation for s in opt.meta.provenance.steps}
    assert {"mask_by_qa_pixel", "scale_offset_to_reflectance", "select_acquisition"} <= steps

    # SECURITY: the SAS token must never be persisted in metadata or under the data dir.
    for la in layers.values():
        assert SECRET_TOKEN not in la.meta.model_dump_json()
    for f in paths.raw.rglob("*"):
        if f.is_file():
            assert SECRET_TOKEN.encode() not in f.read_bytes(), f


def test_landsat_masks_cloudy_pixels(tmp_path: Path) -> None:
    """A fully cloudy acquisition yields no valid reflectance (all QA-masked)."""
    spec = _spec()
    fx = _LandsatFixtures(tmp_path, spec.grid)

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).startswith(PC_SAS_ENDPOINT):
            return httpx.Response(200, json=_sas_payload())
        feats = [
            _stac_feature(
                "LC08_CLOUDY",
                "landsat-c2-l2",
                "2021-07-28T18:39:40Z",
                fx.assets(fx.qa_cloud),
                platform="landsat-8",
                **{"eo:cloud_cover": 1, "landsat:collection_category": "T1"},
            )
        ]
        return httpx.Response(200, json={"features": feats, "links": []})

    provider = LandsatC2L2Planetary(
        RawCache(DataPaths(tmp_path / "data")),
        HttpClient(transport=httpx.MockTransport(handler)),
    )
    # min_clear_fraction 0 so the cloudy scene is accepted, then every pixel is QA-masked.
    layers = {
        la.meta.name: la
        for la in provider.ingest(_req("optical", {"min_clear_fraction": 0.0}, spec))
    }
    assert not layers["optical"].valid.any()
