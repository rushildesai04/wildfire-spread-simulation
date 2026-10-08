"""LANDFIRE LFPS provider: products parsing, version/temporal handling, the async job
lifecycle (submit -> poll -> download -> split), cache reuse, and extraction safety.

No network: the LFPS API is served by an ``httpx.MockTransport`` and the result zip holds a
tiny multi-band GeoTIFF written with rasterio in-process.
"""

from __future__ import annotations

import io
import json
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
import rasterio
from rasterio.transform import Affine

from wildfire.core.grid import GridSpec
from wildfire.core.layers import CATEGORICAL_NODATA, ValueKind
from wildfire.core.paths import DataPaths
from wildfire.core.scene import SceneSpec
from wildfire.core.temporal import AvailabilityBasis, TemporalKind
from wildfire.data.cache import RawCache
from wildfire.data.http import HttpClient
from wildfire.data.providers.base import LayerRequest, LayerUnavailable
from wildfire.data.providers.landfire import LFPS_BASE, Landfire, LandfireFormatError
from wildfire.data.providers.landfire_lfps import _parse_products, _read_single_tif

AS_OF = datetime(2025, 8, 27, tzinfo=UTC)
RELEASE = "2024-03-01T00:00:00Z"
ACRONYMS = ("FBFM40", "CC", "CH", "CBH", "CBD")

PRODUCTS = {
    "products": [
        {"layerName": f"LF2022_{a}", "acronym": a, "version": "LF2022", "conus": True}
        for a in ACRONYMS
    ]
}


def _grid() -> GridSpec:
    return GridSpec.from_bbox((-120.16, 38.74, -120.14, 38.76), "EPSG:32610", 30)


def _spec() -> SceneSpec:
    return SceneSpec(
        scene_id="lf_unit",
        fire_id="f",
        as_of=AS_OF,
        grid=_grid(),
        target_horizons_h=(24.0,),
    )


def _req(params: dict[str, Any] | None = None) -> LayerRequest:
    base: dict[str, Any] = {"version": "LF2022", "release_date": RELEASE, "poll_interval_s": 1}
    if params:
        base.update(params)
    return LayerRequest(name="landfire", spec=_spec(), params=base, config_dir=Path("."))


def _band_values() -> dict[str, np.ndarray]:
    g = _grid()
    h, w = g.shape
    fbfm = np.full((h, w), 165, dtype=np.int16)  # TU5 everywhere ...
    fbfm[0, 0] = 142  # ... one SH2 pixel
    fbfm[-1, -1] = -9999  # ... one nodata pixel
    cc = np.full((h, w), 40, dtype=np.int16)  # 40 percent
    ch = np.full((h, w), 70, dtype=np.int16)  # 7.0 m  (metres x 10)
    cbh = np.full((h, w), 15, dtype=np.int16)  # 1.5 m
    cbd = np.full((h, w), 12, dtype=np.int16)  # 0.12 kg/m3
    return {"FBFM40": fbfm, "CC": cc, "CH": ch, "CBH": cbh, "CBD": cbd}


def _make_zip(members: dict[str, bytes] | None = None) -> bytes:
    """Build an LFPS-style result zip containing one multi-band GeoTIFF (+ optional members)."""
    g = _grid()
    h, w = g.shape
    profile = {
        "driver": "GTiff",
        "height": h,
        "width": w,
        "count": len(ACRONYMS),
        "dtype": "int16",
        "crs": g.rio_crs,
        "transform": g.transform,
        "nodata": -9999,
    }
    vals = _band_values()
    buf = io.BytesIO()
    with rasterio.MemoryFile() as mem:
        with mem.open(**profile) as dst:
            for i, a in enumerate(ACRONYMS, start=1):
                dst.write(vals[a], i)
                dst.set_band_description(i, f"LF2022_{a}_CONUS")
        tif_bytes = mem.read()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("job123.tif", tif_bytes)
        zf.writestr("job123.tfw", b"30\n0\n0\n-30\n0\n0\n")
        zf.writestr("job123.tif.aux.xml", b"<PAMDataset/>")
        for name, data in (members or {}).items():
            zf.writestr(name, data)
    return buf.getvalue()


class LfpsMock:
    """Stateful LFPS API fake routed through httpx.MockTransport."""

    def __init__(
        self,
        zip_bytes: bytes,
        *,
        statuses: tuple[str, ...] = ("Succeeded",),
        products: dict[str, Any] | None = None,
    ) -> None:
        self.zip = zip_bytes
        self.statuses = list(statuses)
        self.products = PRODUCTS if products is None else products
        self.poll = 0
        self.calls: list[str] = []
        self.submit_bodies: list[dict[str, Any]] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(str(request.url))
        path = request.url.path
        if path == "/api/products":
            return httpx.Response(200, json=self.products)
        if path == "/api/job/submit":
            body = json.loads(request.content)
            self.submit_bodies.append(body)
            assert body.get("Email"), "submit must include an Email"
            return httpx.Response(200, json={"jobId": "job-abcd1234", "status": "Pending"})
        if path == "/api/job/status":
            st = self.statuses[min(self.poll, len(self.statuses) - 1)]
            self.poll += 1
            out: dict[str, Any] = {"status": st, "messages": [{"description": st}]}
            if st == "Succeeded":
                out["outputFile"] = f"{LFPS_BASE}/arcgis/directories/scratch/job123.zip"
            return httpx.Response(200, json=out)
        if path.endswith(".zip"):
            return httpx.Response(200, content=self.zip)
        return httpx.Response(404)


def _client(mock: LfpsMock) -> HttpClient:
    return HttpClient(transport=httpx.MockTransport(mock.handler))


def _provider(mock: LfpsMock, paths: DataPaths) -> Landfire:
    return Landfire(RawCache(paths), _client(mock))


@pytest.fixture(autouse=True)
def _email(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANDFIRE_EMAIL", "tester@example.org")


# --------------------------------------------------------------- products parsing
def test_parse_products_good() -> None:
    out = _parse_products(json.dumps(PRODUCTS).encode())
    assert {p["layerName"] for p in out} == {f"LF2022_{a}" for a in ACRONYMS}


@pytest.mark.parametrize(
    "body",
    [
        b"not json",
        b"[]",
        b'{"foo": 1}',
        b'{"products": "x"}',
        b'{"products": []}',
        b'{"products": [{"acronym": "FBFM40"}]}',  # missing layerName/version
    ],
)
def test_parse_products_hostile(body: bytes) -> None:
    with pytest.raises(LandfireFormatError):
        _parse_products(body)


# --------------------------------------------------------------- version validation
def test_unknown_version_is_unavailable(data_paths: DataPaths) -> None:
    mock = LfpsMock(_make_zip())
    p = _provider(mock, data_paths)
    with pytest.raises(LayerUnavailable, match="not offered"):
        p.ingest(_req({"version": "LF9999", "layers": {"fbfm40": "FBFM40"}}))


def test_unsupported_acronym_rejected(data_paths: DataPaths) -> None:
    p = _provider(LfpsMock(_make_zip()), data_paths)
    with pytest.raises(ValueError, match="unsupported acronym"):
        p.ingest(_req({"layers": {"x": "NOPE"}}))


# --------------------------------------------------------------- happy path + temporal
def test_full_job_lifecycle(data_paths: DataPaths) -> None:
    mock = LfpsMock(_make_zip(), statuses=("Pending", "Succeeded"))
    layers = {la.meta.name: la for la in _provider(mock, data_paths).ingest(_req())}
    assert set(layers) == {"fbfm40", "landfire"}

    fuels = layers["fbfm40"]
    assert fuels.meta.value_kind is ValueKind.CATEGORICAL
    present = set(np.unique(fuels.data[fuels.valid]).tolist())
    assert present <= {142, 165}
    assert fuels.meta.categories is not None and fuels.meta.categories[165] == "TU5"
    assert (fuels.data[~fuels.valid] == CATEGORICAL_NODATA).all()
    assert (~fuels.valid).any()  # the injected nodata pixel survived alignment

    canopy = layers["landfire"]
    assert canopy.meta.value_kind is ValueKind.CONTINUOUS
    units = {b.name: b.units for b in canopy.meta.bands}
    assert units == {
        "canopy_cover": "percent",
        "canopy_height": "m",
        "canopy_base_height": "m",
        "canopy_bulk_density": "kg/m3",
    }
    assert np.isclose(np.nanmax(canopy.band("canopy_height")), 7.0)  # 70 * 0.1
    assert np.isclose(np.nanmax(canopy.band("canopy_bulk_density")), 0.12)  # 12 * 0.01
    assert np.isclose(np.nanmax(canopy.band("canopy_cover")), 40.0)  # percent, x1


def test_temporal_fields(data_paths: DataPaths) -> None:
    layers = _provider(LfpsMock(_make_zip()), data_paths).ingest(
        _req({"layers": {"fbfm40": "FBFM40"}})
    )
    t = layers[0].meta.temporal
    assert t.kind is TemporalKind.STATIC_VERSIONED
    assert t.availability_basis is AvailabilityBasis.DECLARED
    assert t.valid_start is not None and t.valid_end is not None and t.available_at is not None
    assert t.valid_start == datetime(2022, 1, 1, tzinfo=UTC)
    assert t.valid_end.year == 2022 and t.valid_start < t.valid_end
    assert t.available_at == datetime(2024, 3, 1, tzinfo=UTC)
    assert t.available_at > t.valid_end  # release postdates the vintage year (the leakage risk)


def test_missing_release_date_requires_config(data_paths: DataPaths) -> None:
    req = LayerRequest(
        name="landfire",
        spec=_spec(),
        params={"version": "LF2022", "layers": {"fbfm40": "FBFM40"}, "poll_interval_s": 1},
        config_dir=Path("."),
    )
    with pytest.raises(LayerUnavailable, match="release_date"):
        _provider(LfpsMock(_make_zip()), data_paths).ingest(req)


# --------------------------------------------------------------- email handling
def test_email_required(monkeypatch: pytest.MonkeyPatch, data_paths: DataPaths) -> None:
    monkeypatch.delenv("LANDFIRE_EMAIL", raising=False)
    with pytest.raises(LayerUnavailable, match="LANDFIRE_EMAIL"):
        _provider(LfpsMock(_make_zip()), data_paths).ingest(_req({"layers": {"fbfm40": "FBFM40"}}))


def test_email_never_persisted(data_paths: DataPaths) -> None:
    secret = "tester@example.org"
    mock = LfpsMock(_make_zip())
    layers = _provider(mock, data_paths).ingest(_req())
    assert mock.submit_bodies and mock.submit_bodies[0]["Email"] == secret  # sent to LFPS ...
    for la in layers:  # ... but never recorded on the layer
        assert secret not in la.meta.model_dump_json()
    for f in data_paths.raw.rglob("*"):  # ... nor in any cached file/sidecar
        if f.is_file():
            assert secret.encode() not in f.read_bytes(), f


# --------------------------------------------------------------- failure + timeout
def test_failed_job_is_unavailable(data_paths: DataPaths) -> None:
    mock = LfpsMock(_make_zip(), statuses=("Executing", "Failed"))
    with pytest.raises(LayerUnavailable, match="Failed"):
        _provider(mock, data_paths).ingest(_req({"layers": {"fbfm40": "FBFM40"}}))


def test_timeout(monkeypatch: pytest.MonkeyPatch, data_paths: DataPaths) -> None:
    import wildfire.data.providers.landfire as mod

    monkeypatch.setattr(mod.time, "sleep", lambda _s: None)
    monkeypatch.setattr(mod.time, "monotonic", iter([0.0, 999.0, 999.0]).__next__)
    mock = LfpsMock(_make_zip(), statuses=("Executing",))
    with pytest.raises(LayerUnavailable, match="did not finish"):
        _provider(mock, data_paths).ingest(_req({"layers": {"fbfm40": "FBFM40"}, "timeout_s": 10}))


# --------------------------------------------------------------- extraction safety
@pytest.mark.parametrize(
    "members",
    [
        {"../evil.tif": b"x"},  # path traversal
        {"sub/evil.tif": b"x"},  # nested path
        {"extra.exe": b"x"},  # unexpected extension
    ],
)
def test_zip_slip_and_bad_members_rejected(members: dict[str, bytes]) -> None:
    with pytest.raises(LandfireFormatError):
        _read_single_tif(_make_zip(members))


def test_zip_requires_exactly_one_tif() -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("a.tfw", b"x")  # no .tif at all
    with pytest.raises(LandfireFormatError, match="exactly one"):
        _read_single_tif(buf.getvalue())


# --------------------------------------------------------------- caching
def test_second_ingest_uses_cache_without_http(data_paths: DataPaths) -> None:
    mock = LfpsMock(_make_zip())
    _provider(mock, data_paths).ingest(_req())
    assert any("/api/job/submit" in c for c in mock.calls)

    def forbid(_request: httpx.Request) -> httpx.Response:
        raise AssertionError("second ingest must not contact LFPS")

    second = Landfire(RawCache(data_paths), HttpClient(transport=httpx.MockTransport(forbid)))
    layers = {la.meta.name: la for la in second.ingest(_req())}
    assert set(layers) == {"fbfm40", "landfire"}
    assert np.isclose(np.nanmax(layers["landfire"].band("canopy_height")), 7.0)


# --------------------------------------------------------------- misc
def test_default_transform_is_valid() -> None:
    # Guards the test helper: the synthetic source really is georeferenced.
    assert isinstance(_grid().transform, Affine)
