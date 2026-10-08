"""FIRMS parsing, time-window assignment (input vs target), rasterisation, key redaction."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import numpy as np
import pytest

from tests.conftest import FIXTURES
from wildfire.core.grid import GridSpec
from wildfire.core.paths import DataPaths
from wildfire.core.scene import SceneSpec
from wildfire.data.cache import RawCache
from wildfire.data.http import HttpClient
from wildfire.data.providers.base import LayerRequest, LayerUnavailable
from wildfire.data.providers.firms import (
    Detection,
    Firms,
    FirmsFormatError,
    parse_firms_csv,
    rasterize_detections,
)

AS_OF = datetime(2021, 8, 27, tzinfo=UTC)
HEADER = (
    "latitude,longitude,bright_ti4,scan,track,acq_date,acq_time,satellite,instrument,"
    "confidence,version,bright_ti5,frp,daynight"
)


def _spec() -> SceneSpec:
    return SceneSpec(
        scene_id="firms_unit",
        fire_id="f",
        as_of=AS_OF,
        grid=GridSpec.from_bbox((-120.165, 38.735, -120.135, 38.765), "EPSG:32610", 30),
        target_horizons_h=(12.0, 24.0),
    )


def _req(params: dict[str, object], spec: SceneSpec | None = None) -> LayerRequest:
    return LayerRequest(
        name="active_fire", spec=spec or _spec(), params=params, config_dir=FIXTURES
    )


def test_parse_handles_unpadded_times() -> None:
    d = parse_firms_csv(
        HEADER + "\n38.7,-120.1,330,0.4,0.4,2021-08-26,42,N,VIIRS,n,2.0NRT,290,5.0,D\n"
    )
    assert d[0].time == datetime(2021, 8, 26, 0, 42, tzinfo=UTC)


@pytest.mark.parametrize(
    "body",
    [
        "Invalid MAP_KEY.",
        HEADER
        + "\n38.7,-120.1,330,375,375,2021-08-26,0942,N,VIIRS,n,2.0NRT,290,5.0,D\n",  # metres?
        HEADER
        + "\n38.7,-120.1,330,0.4,0.4,2021-08-26,0942,N,VIIRS,85,2.0NRT,290,5.0,D\n",  # MODIS conf
        HEADER + "\n98.7,-120.1,330,0.4,0.4,2021-08-26,0942,N,VIIRS,n,2.0NRT,290,5.0,D\n",
    ],
)
def test_parse_rejects_unexpected_content(body: str) -> None:
    with pytest.raises(FirmsFormatError):
        parse_firms_csv(body)


def test_input_and_target_windows(data_paths: DataPaths) -> None:
    """Fixture rows are designed around as_of=2021-08-27T00Z, latency 3 h (see make_fixtures.py)."""
    p = Firms(RawCache(data_paths), HttpClient())
    req = _req(
        {"mode": "local_csv", "csv_path": "firms_viirs_sample.csv", "source": "VIIRS_SNPP_NRT"}
    )
    layers = {la.meta.name: la for la in p.ingest(req)}
    assert set(layers) == {"active_fire", "fire_mask_future_12h", "fire_mask_future_24h"}
    inp = layers["active_fire"]
    steps = {s.operation: s.params for s in inp.meta.provenance.steps}
    assert (
        steps["filter_and_rasterize"]["n_detections"] == 3
    )  # 2 morning + 20:54; not 22:30, not low-conf
    assert inp.meta.temporal.available_at <= AS_OF
    n12 = layers["fire_mask_future_12h"].meta.provenance.steps[-1].params["n_detections"]
    n24 = layers["fire_mask_future_24h"].meta.provenance.steps[-1].params["n_detections"]
    assert (n12, n24) == (1, 2)
    assert (
        layers["fire_mask_future_24h"].data.sum() >= layers["fire_mask_future_12h"].data.sum() > 0
    )


def test_no_future_detection_reaches_input(tmp_path: Path, data_paths: DataPaths) -> None:
    """A detection 1 minute before as_of must not be an input when latency is 3 h."""
    csv = tmp_path / "f.csv"
    csv.write_text(
        HEADER + "\n38.75,-120.15,330,0.4,0.4,2021-08-26,2359,N,VIIRS,h,2.0NRT,290,5.0,N\n"
    )
    p = Firms(RawCache(data_paths), HttpClient())
    req = LayerRequest(
        name="active_fire",
        spec=_spec(),
        params={"mode": "local_csv", "csv_path": str(csv), "source": "VIIRS_SNPP_NRT"},
        config_dir=tmp_path,
    )
    layers = {la.meta.name: la for la in p.ingest(req)}
    assert layers["active_fire"].data.sum() == 0
    assert layers["fire_mask_future_24h"].data.sum() == 0  # before as_of: not a target either


def test_rasterized_footprint_size() -> None:
    g = GridSpec.from_bbox((-120.165, 38.735, -120.135, 38.765), "EPSG:32610", 30)
    d = Detection(-120.15, 38.75, AS_OF, 0.375, 0.375, 2, 1.0)
    m = rasterize_detections([d], g)
    # 375 m square at 30 m pixels -> ~12.5 x 12.5 pixels by the pixel-centre rule
    assert 12 * 12 <= m.sum() <= 13 * 13
    assert set(np.unique(m)) == {0, 1}


def test_api_mode_requires_key(monkeypatch: pytest.MonkeyPatch, data_paths: DataPaths) -> None:
    monkeypatch.delenv("FIRMS_MAP_KEY", raising=False)
    p = Firms(RawCache(data_paths), HttpClient())
    with pytest.raises(LayerUnavailable, match="FIRMS_MAP_KEY"):
        p.ingest(_req({"mode": "api"}))


def test_api_key_never_recorded(monkeypatch: pytest.MonkeyPatch, data_paths: DataPaths) -> None:
    secret = "SECRETKEY1234567890"
    monkeypatch.setenv("FIRMS_MAP_KEY", secret)
    seen: list[str] = []
    body = (FIXTURES / "firms_viirs_sample.csv").read_text()

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(200, text=body)

    p = Firms(RawCache(data_paths), HttpClient(transport=httpx.MockTransport(handler)))
    layers = p.ingest(_req({"mode": "api", "source": "VIIRS_SNPP_SP"}))
    assert seen and all(secret in u for u in seen)  # key is sent ...
    assert all("/VIIRS_SNPP_SP/" in u and u.count("/") >= 9 for u in seen)
    for la in layers:  # ... but never persisted
        assert secret not in la.meta.model_dump_json()
    for f in data_paths.raw.rglob("*"):
        if f.is_file():
            assert secret.encode() not in f.read_bytes(), f


def test_api_error_body_not_cached(monkeypatch: pytest.MonkeyPatch, data_paths: DataPaths) -> None:
    monkeypatch.setenv("FIRMS_MAP_KEY", "k")
    transport = httpx.MockTransport(lambda r: httpx.Response(200, text="Invalid MAP_KEY."))
    p = Firms(RawCache(data_paths), HttpClient(transport=transport))
    with pytest.raises(FirmsFormatError):
        p.ingest(_req({"mode": "api"}))
    assert not [f for f in data_paths.raw.rglob("*.csv")]


def test_day_chunking_respects_api_limit(data_paths: DataPaths) -> None:
    spec = _spec().model_copy(update={"target_horizons_h": (24.0 * 9,)})
    p = Firms(RawCache(data_paths), HttpClient())
    qs = p.search(_req({"mode": "api", "lookback_hours": 48}, spec))
    assert all(q.day_range <= 5 for q in qs)  # type: ignore[union-attr]
    days = sum(q.day_range for q in qs)  # type: ignore[union-attr]
    assert (
        days
        == (spec.as_of + timedelta(days=9)).date().toordinal()
        - (spec.as_of - timedelta(hours=48)).date().toordinal()
        + 1
    )


MODIS_HEADER = (
    "latitude,longitude,brightness,scan,track,acq_date,acq_time,satellite,instrument,"
    "confidence,version,bright_t31,frp,daynight"
)


@pytest.mark.parametrize(
    ("conf", "rank"), [("0", 0), ("29", 0), ("30", 1), ("79", 1), ("80", 2), ("100", 2)]
)
def test_modis_confidence_thresholds_from_user_guide(conf: str, rank: int) -> None:
    row = f"\n38.7,-120.1,330.1,1.2,1.1,2021-08-26,0942,T,MODIS,{conf},6.1NRT,290,20.0,D\n"
    (d,) = parse_firms_csv(MODIS_HEADER + row, "modis")
    assert d.confidence == rank and d.scan_km == 1.2


def test_sensor_mismatch_and_bad_modis_confidence_rejected() -> None:
    modis = (
        MODIS_HEADER + "\n38.7,-120.1,330.1,1.2,1.1,2021-08-26,0942,T,MODIS,55,6.1NRT,290,20.0,D\n"
    )
    with pytest.raises(FirmsFormatError, match="expected viirs"):
        parse_firms_csv(modis, "viirs")
    with pytest.raises(FirmsFormatError, match="MODIS confidence"):
        parse_firms_csv(modis.replace(",55,", ",n,"), "modis")
    with pytest.raises(FirmsFormatError, match="MODIS confidence"):
        parse_firms_csv(modis.replace(",55,", ",101,"), "modis")
