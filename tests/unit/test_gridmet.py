"""gridMET provider: day-boundary admissibility, wind vector resampling, real-format parsing."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import httpx
import numpy as np
import pytest

from tests.conftest import REPO
from wildfire.core.grid import GridSpec
from wildfire.core.paths import DataPaths
from wildfire.core.scene import SceneSpec
from wildfire.core.temporal import parse_utc
from wildfire.data.cache import RawCache
from wildfire.data.http import HttpClient
from wildfire.data.providers.base import LayerRequest, LayerUnavailable
from wildfire.data.providers.gridmet import (
    Gridmet,
    GridmetParams,
    admissible_days,
    day_window,
    uv_to_from_deg,
    wind_to_uv,
)

FIX = REPO / "tests" / "fixtures" / "gridmet"
AS_OF = parse_utc("2021-08-29T00:00:00Z")


def test_day_window_is_mst_midnight() -> None:
    s, e = day_window(date(2021, 8, 26))
    assert s == parse_utc("2021-08-26T07:00:00Z") and e == parse_utc("2021-08-27T07:00:00Z")


@pytest.mark.parametrize(
    ("as_of", "latency_h", "newest"),
    [
        ("2021-08-29T00:00:00Z", 24, date(2021, 8, 26)),  # 08-27 ends 08-28T07 +24h > as_of
        ("2021-08-29T07:00:00Z", 24, date(2021, 8, 27)),  # exactly at the boundary: admissible
        ("2021-08-29T06:59:00Z", 24, date(2021, 8, 26)),
        ("2021-08-29T00:00:00Z", 0, date(2021, 8, 27)),
    ],
)
def test_admissible_days_boundary(as_of: str, latency_h: float, newest: date) -> None:
    days = admissible_days(parse_utc(as_of), 3, timedelta(hours=latency_h))
    assert days[-1] == newest and len(days) == 3
    for d in days:
        assert day_window(d)[1] + timedelta(hours=latency_h) <= parse_utc(as_of)


def test_params_validation() -> None:
    with pytest.raises(ValueError, match="requires 'vs'"):
        GridmetParams(variables=("th",))
    with pytest.raises(ValueError, match="unknown"):
        GridmetParams(variables=("bogus",))


def _provider(tmp: Path, calls: list[str]) -> Gridmet:
    def handler(r: httpx.Request) -> httpx.Response:
        calls.append(str(r.url))
        var = urlparse(str(r.url)).path.split("/")[-2]
        q = parse_qs(urlparse(str(r.url)).query)
        assert q["accept"] == ["netcdf"] and q["time_end"] == ["2021-08-26T00:00:00Z"]
        return httpx.Response(200, content=(FIX / f"{var}_20210824_20210826.nc").read_bytes())

    return Gridmet(
        RawCache(DataPaths(tmp / "data")), HttpClient(transport=httpx.MockTransport(handler))
    )


def _req() -> LayerRequest:
    grid = GridSpec.from_bbox((-120.165, 38.735, -120.135, 38.765), "EPSG:32610", 30)
    spec = SceneSpec(scene_id="gm", fire_id="f", as_of=AS_OF, grid=grid)
    return LayerRequest("gridmet", spec, {"variables": ["fm100", "vs", "th"]}, Path("."))


def test_build_from_real_responses_and_cache(tmp_path: Path) -> None:
    calls: list[str] = []
    [layer] = _provider(tmp_path, calls).ingest(_req())
    assert len(calls) == 3
    names = [b.name for b in layer.meta.bands]
    assert names[:3] == ["fm100_dminus1", "fm100_dminus2", "fm100_dminus3"]
    assert layer.valid.all()
    fm = layer.band("fm100_dminus1")
    assert float(fm.min()) > 2 and float(fm.max()) < 15  # % dead fuel moisture, late-Aug Sierra
    d = layer.band("wind_from_direction_dminus1")
    assert ((d >= 0) & (d < 360)).all()
    assert layer.meta.temporal.available_at <= AS_OF
    assert layer.meta.temporal.valid_end == parse_utc("2021-08-27T07:00:00Z")
    calls.clear()
    _provider(tmp_path, calls).ingest(_req())
    assert calls == []  # cache hit


def test_wind_direction_wraps_correctly() -> None:
    """350 and 10 degrees must average to ~0, not 180 (resampled as u/v)."""
    u, v = wind_to_uv(np.array([5.0, 5.0]), np.array([350.0, 10.0]))
    mean_dir = float(uv_to_from_deg(u.mean(), v.mean()))
    assert min(mean_dir, 360 - mean_dir) < 1e-6
    # westerly wind (from 270) blows toward the east: u > 0
    u, v = wind_to_uv(np.array([5.0]), np.array([270.0]))
    assert u[0] == pytest.approx(5.0) and v[0] == pytest.approx(0.0, abs=1e-9)
    assert float(uv_to_from_deg(u, v)[0]) == pytest.approx(270.0)


def test_outside_conus(tmp_path: Path) -> None:
    grid = GridSpec.from_bbox((150.0, -34.0, 150.1, -33.9), "auto_utm", 30)
    req = LayerRequest(
        "g", SceneSpec(scene_id="x", fire_id="f", as_of=AS_OF, grid=grid), {}, Path(".")
    )
    with pytest.raises(LayerUnavailable, match="CONUS"):
        _provider(tmp_path, []).ingest(req)
