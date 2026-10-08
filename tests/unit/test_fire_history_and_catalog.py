"""NIFC fire history provider and WFIGS catalogue (mocked HTTP)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import httpx
import pytest

from wildfire.core.grid import GridSpec
from wildfire.core.paths import DataPaths
from wildfire.core.scene import SceneSpec
from wildfire.core.temporal import parse_utc
from wildfire.data.cache import RawCache
from wildfire.data.fire_catalog import (
    CatalogFire,
    as_of_range,
    box_around,
    dataset_config,
    query_catalog,
)
from wildfire.data.http import HttpClient
from wildfire.data.providers.base import LayerRequest
from wildfire.data.providers.fire_history import (
    FireHistoryFormatError,
    NifcFireHistory,
    last_admissible_year,
    parse_features,
)

GRID = GridSpec(crs="EPSG:32610", resolution_m=30, west=750000, north=4290000, width=20, height=20)


def _square(x0: float, y0: float, size: float) -> list[list[list[float]]]:
    return [[[x0, y0], [x0 + size, y0], [x0 + size, y0 - size], [x0, y0 - size], [x0, y0]]]


def _geojson(feats: list[tuple[int, list[list[list[float]]]]], more: bool = False) -> bytes:
    return json.dumps(
        {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {"FIRE_YEAR_INT": y},
                    "geometry": {"type": "Polygon", "coordinates": c},
                }
                for y, c in feats
            ],
            "properties": {"exceededTransferLimit": more},
        }
    ).encode()


@pytest.mark.parametrize(
    ("as_of", "latency", "year"),
    [
        ("2021-08-29T00:00:00Z", 90, 2020),
        ("2021-03-01T00:00:00Z", 90, 2019),
        ("2021-03-31T00:00:00Z", 89, 2020),
    ],
)
def test_last_admissible_year(as_of: str, latency: int, year: int) -> None:
    assert last_admissible_year(parse_utc(as_of), latency) == year


def test_parse_rejects_hostile_content() -> None:
    with pytest.raises(FireHistoryFormatError):
        parse_features(b'{"error": {"code": 400}}')
    with pytest.raises(FireHistoryFormatError):
        parse_features(_geojson([(2019, [[["x", 1]]])]))  # type: ignore[list-item]
    bad_year = json.dumps({"features": [{"properties": {"FIRE_YEAR_INT": "2019"}, "geometry": {}}]})
    with pytest.raises(FireHistoryFormatError):
        parse_features(bad_year.encode())


def test_history_layer_and_pagination(tmp_path: Path) -> None:
    pages = [
        _geojson([(2019, _square(750000, 4290000, 300))], more=True),  # NW 10x10 px
        _geojson([(2005, _square(750000, 4290000, 150)), (2010, _square(750450, 4289550, 150))]),
    ]
    seen: list[dict[str, list[str]]] = []

    def handler(r: httpx.Request) -> httpx.Response:
        q = parse_qs(urlparse(str(r.url)).query)
        seen.append(q)
        return httpx.Response(200, content=pages[len(seen) - 1])

    spec = SceneSpec(scene_id="h", fire_id="f", as_of=parse_utc("2021-08-29T00:00:00Z"), grid=GRID)
    p = NifcFireHistory(
        RawCache(DataPaths(tmp_path)), HttpClient(transport=httpx.MockTransport(handler))
    )
    [layer] = p.ingest(LayerRequest("fire_history", spec, {"lookback_years": 40}, Path(".")))
    assert len(seen) == 2 and seen[1]["resultOffset"] == ["1000"]
    assert seen[0]["outSR"] == ["32610"] and "FIRE_YEAR_INT <= 2020" in seen[0]["where"][0]
    ysb, cnt = layer.band("years_since_burn"), layer.band("burn_count")
    assert ysb[2, 2] == 2 and cnt[2, 2] == 2  # burned 2005 and 2019 -> most recent 2019
    assert ysb[8, 8] == 2 and cnt[8, 8] == 1
    assert ysb[17, 17] == 11 and cnt[17, 17] == 1  # 2010 square
    assert ysb[12, 12] == 40 and cnt[12, 12] == 0  # censored, never burned in record
    assert layer.meta.temporal.available_at <= spec.as_of
    calls = len(seen)
    p.ingest(LayerRequest("fire_history", spec, {"lookback_years": 40}, Path(".")))
    assert len(seen) == calls  # cached


def test_catalog_query_and_config() -> None:
    body = {
        "features": [
            {
                "attributes": {
                    "attr_UniqueFireIdentifier": "2021-CAENF-024030",
                    "attr_IncidentName": "CALDOR",
                    "attr_InitialLatitude": 38.627166,
                    "attr_InitialLongitude": -120.489286,
                    "attr_FireDiscoveryDateTime": 1628992464000,
                    "attr_ContainmentDateTime": 1633960800000,
                    "attr_GACC": "ONCC",
                    "poly_GISAcres": 221783.9,
                }
            },
            {
                "attributes": {
                    "attr_UniqueFireIdentifier": "no-origin",
                    "attr_FireDiscoveryDateTime": 1,
                }
            },
        ]
    }
    seen: list[str] = []

    def handler(r: httpx.Request) -> httpx.Response:
        seen.append(parse_qs(urlparse(str(r.url)).query)["where"][0])
        return httpx.Response(200, json=body)

    fires = query_catalog(HttpClient(transport=httpx.MockTransport(handler)), "US-CA", 2021, 1e5)
    assert [f.fire_id for f in fires] == ["2021-CAENF-024030"]  # record without origin skipped
    assert "attr_POOState='US-CA'" in seen[0] and "TIMESTAMP '2022-01-01" in seen[0]
    with pytest.raises(ValueError):
        query_catalog(HttpClient(), "CA'; DROP", 2021, 0)  # injection-shaped input rejected

    f = fires[0]
    w, s, e, n = box_around(f.lat, f.lon, 20)
    assert w < f.lon < e and s < f.lat < n
    assert (n - s) * 110.57 == pytest.approx(20, rel=1e-3)
    rng = as_of_range(f, 24, 24, 14)
    assert (
        rng is not None and rng["start"] == "2021-08-17T00:00:00Z"
    )  # discovered 08-15T01:54Z + 24h = 08-16T01:54Z -> next 00Z boundary
    cfg = dataset_config(fires, "x", "t.yaml", 20, 24, 24, 14, {"state": "US-CA"})
    assert cfg["fires"][0]["bbox"] == list((w, s, e, n))
    assert "not on final perimeter" in cfg["_catalog"]["box"]


def test_as_of_range_contained_before_start() -> None:
    f = CatalogFire(
        "a",
        "a",
        38,
        -120,
        datetime(2021, 1, 1, tzinfo=UTC),
        datetime(2021, 1, 1, 5, tzinfo=UTC),
        None,
        1,
    )
    assert as_of_range(f, 24, 24, 14) is None
