"""Wildland Almanac - California provider: water-year leakage selection, STAC asset
discovery, nodata/scaling conventions, and layer assembly.

No network: the static STAC catalogue is served by an ``httpx.MockTransport`` and the COGs
are tiny EPSG:5070 GeoTIFFs written with rasterio into a tmp dir, referenced by the mocked
STAC items as local paths (so GDAL reads them directly, no /vsicurl).
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
import rasterio

from wildfire.core.grid import GridSpec
from wildfire.core.layers import CATEGORICAL_NODATA, ValueKind
from wildfire.core.paths import DataPaths
from wildfire.core.scene import SceneSpec
from wildfire.core.temporal import AvailabilityBasis, TemporalKind
from wildfire.data.cache import RawCache
from wildfire.data.http import HttpClient
from wildfire.data.providers.base import LayerRequest, LayerUnavailable
from wildfire.data.providers.wildland_almanac import (
    WildlandAlmanac,
    WildlandAlmanacFormatError,
    resolve_water_year,
    water_year_of,
)

CALDOR_AS_OF = datetime(2021, 8, 29, 0, 0, tzinfo=UTC)

# product -> (dtype, fill value in STORED integer units)
_FILL: dict[str, tuple[str, int]] = {
    "FBFM40": ("int32", 165),  # TU5
    "CC": ("int32", 40),  # 40 percent
    "CH": ("int32", 70),  # 7.0 m  (decimetres)
    "CBH": ("int32", 15),  # 1.5 m
    "CBD": ("int32", 12),  # 0.12 kg/m3
    "Veg_TreeFrac": ("int16", 9000),  # 0.9 fraction
    "WaterFlux_SoilmoistureFrac": ("int16", 2500),  # 0.25 fraction
}
# Fire_LCP COGs carry NO nodata tag (invalid = 0, FARSITE convention); others tag -9999.
_SRC_NODATA: dict[str, int | None] = {
    "FBFM40": None,
    "CC": None,
    "CH": None,
    "CBH": None,
    "CBD": None,
    "Veg_TreeFrac": -9999,
    "WaterFlux_SoilmoistureFrac": -9999,
}
_INVALID_SENTINEL: dict[str, int] = {
    "FBFM40": 0,
    "CC": 0,
    "CH": 0,
    "CBH": 0,
    "CBD": 0,
    "Veg_TreeFrac": -9999,
    "WaterFlux_SoilmoistureFrac": -9999,
}


def _grid() -> GridSpec:
    return GridSpec.from_bbox((-120.16, 38.74, -120.14, 38.76), "EPSG:5070", 30)


def _spec(as_of: datetime = CALDOR_AS_OF) -> SceneSpec:
    return SceneSpec(
        scene_id="wa_unit", fire_id="f", as_of=as_of, grid=_grid(), target_horizons_h=(24.0,)
    )


def _req(params: dict[str, Any] | None = None, name: str = "canopy") -> LayerRequest:
    return LayerRequest(name=name, spec=_spec(), params=params or {}, config_dir=Path("."))


def _write_cog(path: Path, product: str, *, all_invalid: bool = False) -> None:
    g = _grid()
    h, w = g.shape
    dtype, fill = _FILL[product]
    arr = np.full((h, w), _INVALID_SENTINEL[product] if all_invalid else fill, dtype=dtype)
    if not all_invalid:
        arr[-1, -1] = _INVALID_SENTINEL[product]  # one masked pixel
        if product == "FBFM40":
            arr[0, 0] = 142  # one SH2 pixel to prove categorical codes survive
    profile = {
        "driver": "GTiff",
        "height": h,
        "width": w,
        "count": 1,
        "dtype": dtype,
        "crs": g.rio_crs,
        "transform": g.transform,
        "nodata": _SRC_NODATA[product],
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr, 1)


class AlmanacMock:
    """Serves the static STAC items, pointing each asset at a local tmp COG."""

    def __init__(self, cog_dir: Path, *, all_invalid: bool = False) -> None:
        self.cog_dir = cog_dir
        self.all_invalid = all_invalid
        self.calls: list[str] = []
        self._written: set[str] = set()

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(str(request.url))
        parts = request.url.path.split("/")
        # .../stac/{collection}/items/{stem}.json
        if "stac" not in parts or not parts[-1].endswith(".json"):
            return httpx.Response(404)
        collection = parts[parts.index("stac") + 1]
        stem = parts[-1][: -len(".json")]
        # Fire_LCP items are {band}_{wy}; others are {wy}.
        if "_" in stem and stem.rsplit("_", 1)[1].isdigit():
            band, wy_s = stem.rsplit("_", 1)
            product, cog_name = band, stem
        else:
            wy_s = stem
            product, cog_name = collection, f"{collection}_{stem}"
        wy = int(wy_s)
        cog = self.cog_dir / f"{cog_name}.tif"
        if product not in _FILL:
            return httpx.Response(404)
        if cog_name not in self._written:
            _write_cog(cog, product, all_invalid=self.all_invalid)
            self._written.add(cog_name)
        item = {
            "type": "Feature",
            "id": f"wildland-almanac-ca-{cog_name}",
            "properties": {
                "datetime": None,
                "start_datetime": f"{wy - 1}-10-01T00:00:00Z",
                "end_datetime": f"{wy}-09-30T23:59:59Z",
            },
            "assets": {"data": {"href": str(cog), "type": "image/tiff"}},
        }
        return httpx.Response(200, json=item)


def _provider(mock: AlmanacMock, paths: DataPaths) -> WildlandAlmanac:
    return WildlandAlmanac(RawCache(paths), HttpClient(transport=httpx.MockTransport(mock.handler)))


# --------------------------------------------------------------- water-year leakage
def test_water_year_of() -> None:
    assert water_year_of(datetime(2021, 8, 29, tzinfo=UTC)) == 2021
    assert water_year_of(datetime(2020, 10, 1, tzinfo=UTC)) == 2021
    assert water_year_of(datetime(2020, 9, 30, tzinfo=UTC)) == 2020


def test_auto_never_uses_water_year_containing_as_of() -> None:
    # Caldor fire, August 2021: water year 2021 (ends 2020-10-01..2021-09-30) contains it.
    assert resolve_water_year("auto", CALDOR_AS_OF) == 2020
    for as_of in (
        datetime(2021, 8, 29, tzinfo=UTC),
        datetime(2021, 9, 30, 23, 0, tzinfo=UTC),
        datetime(2021, 10, 1, 1, 0, tzinfo=UTC),
    ):
        wy = resolve_water_year("auto", as_of)
        assert wy != water_year_of(as_of)  # never the WY containing as_of
        assert datetime(wy, 9, 30, 23, 59, 59, tzinfo=UTC) < as_of  # complete before as_of


def test_auto_boundary_at_water_year_rollover() -> None:
    assert resolve_water_year("auto", datetime(2021, 9, 30, 23, 0, tzinfo=UTC)) == 2020
    assert resolve_water_year("auto", datetime(2021, 10, 1, 1, 0, tzinfo=UTC)) == 2021


def test_auto_clamps_to_published_range() -> None:
    assert resolve_water_year("auto", datetime(2030, 1, 1, tzinfo=UTC)) == 2025
    with pytest.raises(LayerUnavailable, match="no complete"):
        resolve_water_year("auto", datetime(1985, 6, 1, tzinfo=UTC))


# --------------------------------------------------------------- params validation
def test_unknown_product_rejected(data_paths: DataPaths, tmp_path: Path) -> None:
    mock = AlmanacMock(tmp_path / "cogs")
    with pytest.raises(ValueError, match="unsupported product"):
        _provider(mock, data_paths).ingest(_req({"layers": {"x": "NOPE"}}))


def test_explicit_water_year_out_of_range_rejected(data_paths: DataPaths, tmp_path: Path) -> None:
    mock = AlmanacMock(tmp_path / "cogs")
    params = {"layers": {"fbfm40": "FBFM40"}, "water_year": 1984}
    with pytest.raises(ValueError, match="water_year must be"):
        _provider(mock, data_paths).ingest(_req(params))


# --------------------------------------------------------------- happy path
def test_full_ingest_fuels_and_canopy(data_paths: DataPaths, tmp_path: Path) -> None:
    (tmp_path / "cogs").mkdir()
    mock = AlmanacMock(tmp_path / "cogs")
    layers = {la.meta.name: la for la in _provider(mock, data_paths).ingest(_req())}
    assert set(layers) == {"fbfm40", "canopy"}

    fuels = layers["fbfm40"]
    assert fuels.meta.value_kind is ValueKind.CATEGORICAL
    present = set(np.unique(fuels.data[fuels.valid]).tolist())
    assert present <= {142, 165} and present  # SB40 codes preserved, no interpolation
    assert fuels.meta.categories is not None
    assert fuels.meta.categories[165] == "TU5" and fuels.meta.categories[142] == "SH2"
    assert (fuels.data[~fuels.valid] == CATEGORICAL_NODATA).all()
    assert (~fuels.valid).any()  # the injected 0 (FARSITE nodata) became invalid

    canopy = layers["canopy"]
    assert canopy.meta.value_kind is ValueKind.CONTINUOUS
    units = {b.name: b.units for b in canopy.meta.bands}
    assert units == {
        "canopy_cover": "percent",
        "canopy_height": "m",
        "canopy_base_height": "m",
        "canopy_bulk_density": "kg/m3",
    }
    assert np.isclose(np.nanmax(canopy.band("canopy_cover")), 40.0)  # percent x1
    assert np.isclose(np.nanmax(canopy.band("canopy_height")), 7.0)  # 70 decimetres /10
    assert np.isclose(np.nanmax(canopy.band("canopy_base_height")), 1.5)  # 15 /10
    assert np.isclose(np.nanmax(canopy.band("canopy_bulk_density")), 0.12)  # 12 /100
    assert "fire_lcp_zero_encodes_nodata" in canopy.meta.quality_flags


def test_extra_layers_are_separate_and_scaled(data_paths: DataPaths, tmp_path: Path) -> None:
    (tmp_path / "cogs").mkdir()
    mock = AlmanacMock(tmp_path / "cogs")
    req = _req(
        {"layers": {"tree_frac": "Veg_TreeFrac", "soil_moisture": "WaterFlux_SoilmoistureFrac"}}
    )
    layers = {la.meta.name: la for la in _provider(mock, data_paths).ingest(req)}
    assert set(layers) == {"tree_frac", "soil_moisture"}
    tf = layers["tree_frac"]
    assert tf.meta.value_kind is ValueKind.CONTINUOUS
    assert tf.meta.bands[0].units == "fraction"
    assert np.isclose(np.nanmax(tf.band("tree_frac")), 0.9)  # 9000 x1e-4
    assert (~tf.valid).any()  # injected -9999 became invalid
    assert np.isclose(np.nanmax(layers["soil_moisture"].band("soil_moisture")), 0.25)
    assert "fire_lcp_zero_encodes_nodata" not in tf.meta.quality_flags


# --------------------------------------------------------------- temporal
def test_temporal_is_versioned_water_year(data_paths: DataPaths, tmp_path: Path) -> None:
    (tmp_path / "cogs").mkdir()
    mock = AlmanacMock(tmp_path / "cogs")
    layers = _provider(mock, data_paths).ingest(_req({"layers": {"fbfm40": "FBFM40"}}))
    t = layers[0].meta.temporal
    assert t.kind is TemporalKind.STATIC_VERSIONED
    assert t.availability_basis is AvailabilityBasis.REPORTED
    assert t.valid_start == datetime(2019, 10, 1, tzinfo=UTC)  # WY2020 = Oct 2019 - Sep 2020
    assert t.valid_end == datetime(2020, 9, 30, 23, 59, 59, tzinfo=UTC)
    assert t.available_at == datetime(2026, 8, 29, tzinfo=UTC)  # release postdates the fire
    assert t.available_at > t.valid_end


def test_declared_release_date_overrides_basis(data_paths: DataPaths, tmp_path: Path) -> None:
    (tmp_path / "cogs").mkdir()
    mock = AlmanacMock(tmp_path / "cogs")
    layers = _provider(mock, data_paths).ingest(
        _req({"layers": {"fbfm40": "FBFM40"}, "release_date": "2026-09-01T00:00:00Z"})
    )
    t = layers[0].meta.temporal
    assert t.availability_basis is AvailabilityBasis.DECLARED
    assert t.available_at == datetime(2026, 9, 1, tzinfo=UTC)


# --------------------------------------------------------------- outside CA / hostile
def test_scene_outside_ca_is_unavailable(data_paths: DataPaths, tmp_path: Path) -> None:
    (tmp_path / "cogs").mkdir()
    mock = AlmanacMock(tmp_path / "cogs", all_invalid=True)
    with pytest.raises(LayerUnavailable, match="California wildland extent"):
        _provider(mock, data_paths).ingest(_req())


def test_disallowed_asset_href_rejected(data_paths: DataPaths, tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "properties": {
                    "start_datetime": "2019-10-01T00:00:00Z",
                    "end_datetime": "2020-09-30T23:59:59Z",
                },
                "assets": {"data": {"href": "https://evil.example.com/x.tif"}},
            },
        )

    prov = WildlandAlmanac(RawCache(data_paths), HttpClient(transport=httpx.MockTransport(handler)))
    with pytest.raises(WildlandAlmanacFormatError, match="disallowed asset href"):
        prov.ingest(_req({"layers": {"fbfm40": "FBFM40"}}))


def test_water_year_mismatch_rejected(data_paths: DataPaths, tmp_path: Path) -> None:
    (tmp_path / "cogs").mkdir()
    cog = tmp_path / "cogs" / "FBFM40_2020.tif"
    _write_cog(cog, "FBFM40")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "properties": {  # claims WY2019, provider asked for WY2020
                    "start_datetime": "2018-10-01T00:00:00Z",
                    "end_datetime": "2019-09-30T23:59:59Z",
                },
                "assets": {"data": {"href": str(cog)}},
            },
        )

    prov = WildlandAlmanac(RawCache(data_paths), HttpClient(transport=httpx.MockTransport(handler)))
    with pytest.raises(WildlandAlmanacFormatError, match="declares water year"):
        prov.ingest(_req({"layers": {"fbfm40": "FBFM40"}}))


# --------------------------------------------------------------- caching
def test_second_ingest_uses_cache_without_http(data_paths: DataPaths, tmp_path: Path) -> None:
    (tmp_path / "cogs").mkdir()
    mock = AlmanacMock(tmp_path / "cogs")
    _provider(mock, data_paths).ingest(_req())
    assert any("items" in c for c in mock.calls)  # first ingest hit the STAC catalogue

    def forbid(_request: httpx.Request) -> httpx.Response:
        raise AssertionError("second ingest must not contact Source Cooperative")

    second = WildlandAlmanac(
        RawCache(data_paths), HttpClient(transport=httpx.MockTransport(forbid))
    )
    layers = {la.meta.name: la for la in second.ingest(_req())}
    assert set(layers) == {"fbfm40", "canopy"}
    assert np.isclose(np.nanmax(layers["canopy"].band("canopy_height")), 7.0)
