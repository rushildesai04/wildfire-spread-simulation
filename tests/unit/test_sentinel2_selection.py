"""Sentinel-2 acquisition selection by in-scene clear fraction, and compositing."""

from __future__ import annotations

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
from wildfire.core.temporal import parse_utc
from wildfire.data.cache import RawCache
from wildfire.data.http import HttpClient
from wildfire.data.providers.base import LayerRequest, LayerUnavailable
from wildfire.data.providers.sentinel2 import Sentinel2EarthSearch

GRID = GridSpec(crs="EPSG:32610", resolution_m=20, west=750000, north=4290000, width=20, height=20)
AS_OF = parse_utc("2021-08-27T00:00:00Z")


def _tif(path: Path, data: np.ndarray, dtype: str) -> str:
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=20,
        height=20,
        count=1,
        dtype=dtype,
        crs="EPSG:32610",
        transform=from_origin(750000, 4290000, 20, 20),
        nodata=0,
    ) as d:
        d.write(data.astype(dtype)[None])
    return str(path)


def _acquisition(tmp: Path, name: str, red_dn: int, scl: np.ndarray) -> dict[str, Any]:
    rb = [{"nodata": 0, "scale": 0.0001, "offset": -0.1}]
    return {
        "red": {
            "href": _tif(tmp / f"{name}_red.tif", np.full((20, 20), red_dn), "uint16"),
            "raster:bands": rb,
        },
        "scl": {
            "href": _tif(tmp / f"{name}_scl.tif", scl, "uint8"),
            "raster:bands": [{"nodata": 0}],
        },
    }


def _provider(
    tmp: Path, acquisitions: list[tuple[str, str, dict[str, Any]]]
) -> Sentinel2EarthSearch:
    feats = [
        {
            "type": "Feature",
            "id": i,
            "collection": "sentinel-2-c1-l2a",
            "bbox": [-121, 38, -120, 39],
            "properties": {"datetime": dt, "platform": "sentinel-2a", "eo:cloud_cover": 10},
            "assets": assets,
            "links": [],
        }
        for i, dt, assets in acquisitions
    ]
    transport = httpx.MockTransport(
        lambda r: httpx.Response(200, json={"features": feats, "links": []})
    )
    return Sentinel2EarthSearch(RawCache(DataPaths(tmp / "data")), HttpClient(transport=transport))


def _req(**params: Any) -> LayerRequest:
    spec = SceneSpec(scene_id="s2sel", fire_id="f", as_of=AS_OF, grid=GRID)
    return LayerRequest(
        name="optical", spec=spec, params={"bands": ["red"], **params}, config_dir=Path(".")
    )


VEG = np.full((20, 20), 4)
CLOUD = np.full((20, 20), 9)
HALF = VEG.copy()
HALF[:, :10] = 9


def test_latest_clear_skips_cloudy_newer_acquisition(tmp_path: Path) -> None:
    p = _provider(
        tmp_path,
        [
            ("NEW", "2021-08-25T19:00:00Z", _acquisition(tmp_path, "new", 3000, CLOUD)),
            ("OLD", "2021-08-20T19:00:00Z", _acquisition(tmp_path, "old", 2000, VEG)),
        ],
    )
    layers = {la.meta.name: la for la in p.ingest(_req(selection="latest_clear"))}
    opt = layers["optical"]
    assert {s.identifier.split("/")[0] for s in opt.meta.provenance.sources} == {"OLD"}
    step = next(s for s in opt.meta.provenance.steps if s.operation == "select_acquisitions")
    assert step.params["candidates"][0].endswith("clear 0.0%")  # rejected NEW recorded
    assert opt.meta.temporal.valid_end == parse_utc("2021-08-20T19:00:00Z")
    np.testing.assert_allclose(opt.data[0], 2000 * 1e-4 - 0.1, atol=1e-6)
    assert opt.valid.all()


def test_latest_clear_unavailable_when_everything_cloudy(tmp_path: Path) -> None:
    p = _provider(
        tmp_path, [("NEW", "2021-08-25T19:00:00Z", _acquisition(tmp_path, "new", 3000, CLOUD))]
    )
    with pytest.raises(LayerUnavailable, match=r"clear 0\.0%"):
        p.ingest(_req(selection="latest_clear"))


def test_latest_ignores_clouds(tmp_path: Path) -> None:
    p = _provider(
        tmp_path,
        [
            ("NEW", "2021-08-25T19:00:00Z", _acquisition(tmp_path, "new", 3000, CLOUD)),
            ("OLD", "2021-08-20T19:00:00Z", _acquisition(tmp_path, "old", 2000, VEG)),
        ],
    )
    opt = p.ingest(_req(selection="latest"))[0]
    assert not opt.valid.any()  # all cloud-masked, nothing silently substituted


def test_composite_fills_from_older_and_reports_age(tmp_path: Path) -> None:
    p = _provider(
        tmp_path,
        [
            ("NEW", "2021-08-25T00:00:00Z", _acquisition(tmp_path, "new", 3000, HALF)),
            ("OLD", "2021-08-20T00:00:00Z", _acquisition(tmp_path, "old", 2000, VEG)),
        ],
    )
    layers = {la.meta.name: la for la in p.ingest(_req(selection="composite"))}
    opt, age = layers["optical"], layers["optical_age_h"]
    np.testing.assert_allclose(opt.data[0][:, 10:], 0.2, atol=1e-6)  # newer, clear half
    np.testing.assert_allclose(opt.data[0][:, :10], 0.1, atol=1e-6)  # filled from older
    assert (age.data[0][:, 10:] == 48).all() and (age.data[0][:, :10] == 168).all()
    assert "multi_date_composite" in opt.meta.quality_flags
    assert opt.meta.temporal.valid_start == parse_utc("2021-08-20T00:00:00Z")
    assert opt.meta.temporal.available_at <= AS_OF
    scl = layers["optical_scl"]
    assert (scl.data[0][:, :10] == 4).all()  # SCL of the acquisition that supplied the pixel


def test_latency_rule_still_applies(tmp_path: Path) -> None:
    p = _provider(
        tmp_path, [("LATE", "2021-08-26T19:00:00Z", _acquisition(tmp_path, "late", 3000, VEG))]
    )
    with pytest.raises(LayerUnavailable):
        p.ingest(_req(selection="latest_clear"))
