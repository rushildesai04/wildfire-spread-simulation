"""SMOPS provider: UTC day-boundary admissibility, CDR coverage, real netCDF parsing."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from urllib.parse import unquote, urlparse

import httpx
import numpy as np
import pytest

from tests.conftest import REPO
from wildfire.core.grid import GridSpec
from wildfire.core.paths import DataPaths
from wildfire.core.scene import SceneSpec
from wildfire.core.temporal import TemporalKind, parse_utc
from wildfire.data.cache import RawCache
from wildfire.data.http import HttpClient
from wildfire.data.providers.base import LayerRequest, LayerUnavailable
from wildfire.data.providers.smops import (
    Smops,
    SmopsParams,
    admissible_days,
    day_window,
)

FIX = REPO / "tests" / "fixtures" / "smops"
AS_OF = parse_utc("2021-08-29T00:00:00Z")


def test_day_window_is_utc_midnight() -> None:
    s, e = day_window(date(2021, 8, 26))
    assert s == parse_utc("2021-08-26T00:00:00Z")
    assert e == parse_utc("2021-08-27T00:00:00Z")


@pytest.mark.parametrize(
    ("as_of", "latency_h", "newest"),
    [
        ("2021-08-29T00:00:00Z", 24, date(2021, 8, 27)),  # 08-28 ends 08-29T00 +24h > as_of
        ("2021-08-29T00:00:00Z", 0, date(2021, 8, 28)),  # window just ended, no latency
        ("2021-08-30T00:00:00Z", 24, date(2021, 8, 28)),
    ],
)
def test_admissible_days_boundary(as_of: str, latency_h: float, newest: date) -> None:
    days = admissible_days(parse_utc(as_of), 3, timedelta(hours=latency_h))
    assert days[-1] == newest and len(days) == 3 and days == sorted(days)
    for d in days:
        assert day_window(d)[1] + timedelta(hours=latency_h) <= parse_utc(as_of)


def test_coverage_bounds() -> None:
    with pytest.raises(LayerUnavailable, match="coverage starts"):
        admissible_days(parse_utc("2002-07-02T12:00:00Z"), 3, timedelta(hours=24))
    with pytest.raises(LayerUnavailable, match="coverage ends"):
        admissible_days(parse_utc("2023-01-02T12:00:00Z"), 1, timedelta(hours=0))


def test_params_reject_unknown_keys() -> None:
    with pytest.raises(ValueError, match="extra"):
        SmopsParams(bogus=1)  # type: ignore[call-arg]


def _provider(tmp: Path, calls: list[str]) -> Smops:
    def handler(r: httpx.Request) -> httpx.Response:
        calls.append(str(r.url))
        q = unquote(urlparse(str(r.url)).query)
        assert q.startswith("sm[(2021-08-25T00:00:00Z):1:(2021-08-27T00:00:00Z)]")
        return httpx.Response(200, content=(FIX / "smops_sm_20210825_20210827.nc").read_bytes())

    return Smops(
        RawCache(DataPaths(tmp / "data")), HttpClient(transport=httpx.MockTransport(handler))
    )


def _req() -> LayerRequest:
    grid = GridSpec.from_bbox((-120.165, 38.735, -120.135, 38.765), "EPSG:32610", 30)
    spec = SceneSpec(scene_id="sm", fire_id="f", as_of=AS_OF, grid=grid)
    return LayerRequest("soil_moisture", spec, {}, Path("."))


def test_build_from_real_response_and_cache(tmp_path: Path) -> None:
    calls: list[str] = []
    [layer] = _provider(tmp_path, calls).ingest(_req())
    assert len(calls) == 1
    names = [b.name for b in layer.meta.bands]
    assert names == ["soil_moisture_dminus1", "soil_moisture_dminus2", "soil_moisture_dminus3"]
    assert layer.meta.bands[0].units == "m3 m-3"
    # dminus1 is the newest admissible day (2021-08-27)
    assert layer.meta.temporal.kind is TemporalKind.OBSERVATION
    assert layer.meta.temporal.valid_end == parse_utc("2021-08-28T00:00:00Z")
    assert layer.meta.temporal.available_at <= AS_OF
    sm = layer.band("soil_moisture_dminus1")
    finite = sm[np.isfinite(sm)]
    assert finite.size > 0
    assert float(finite.min()) >= 0.0 and float(finite.max()) <= 1.0
    assert "cdr_reprocessed_values" in layer.meta.quality_flags
    assert "smops_retrieval_gaps_not_filled" in layer.meta.quality_flags
    # valid mask matches finiteness exactly (gaps never filled)
    assert np.array_equal(layer.valid[0], np.isfinite(sm))
    calls.clear()
    _provider(tmp_path, calls).ingest(_req())
    assert calls == []  # cache hit


def test_url_is_griddap_subset(tmp_path: Path) -> None:
    prov = _provider(tmp_path, [])
    p = SmopsParams()
    q = prov.search(_req())[0]
    bounds = prov._bounds(_req(), p)
    url = prov._url(p, q, bounds)
    assert url.startswith("https://coastwatch.noaa.gov/erddap/griddap/noaacwSMcdrDaily.nc?sm")
    assert "%5B" in url and "%28" in url  # encoded [ and (
