"""Raster alignment: resampling choice, categorical safety, nodata preservation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import transform as warp_transform

from wildfire.core.grid import GridSpec
from wildfire.core.layers import CATEGORICAL_NODATA, ValueKind
from wildfire.data.alignment import SourceRaster, align, choose_resampling
from wildfire.data.providers.raster_io import mosaic_to_grid

UTM = CRS.from_epsg(32610)


def _grid(res: float = 30.0, n: int = 20) -> GridSpec:
    return GridSpec(
        crs="EPSG:32610", resolution_m=res, west=750000.0, north=4290000.0, width=n, height=n
    )


def test_identity_alignment_is_exact() -> None:
    g = _grid()
    data = np.arange(400, dtype=np.float32).reshape(1, 20, 20)
    out, valid, method = align(SourceRaster(data, g.transform, UTM, None), g, ValueKind.CONTINUOUS)
    assert method is Resampling.bilinear
    np.testing.assert_allclose(out, data)
    assert valid.all()


def test_cross_crs_alignment_reproduces_linear_field() -> None:
    """A field linear in UTM easting, stored in EPSG:4326, must come back linear in easting."""
    g = _grid(res=30.0, n=20)
    lon0, lat0 = -120.15, 38.75
    res = 1 / 3600 / 2  # ~15 m: finer than target, so 'average' is selected
    n = 720  # 0.1 degree span
    lons = lon0 - 0.05 + (np.arange(n) + 0.5) * res
    lats = lat0 + 0.05 - (np.arange(n) + 0.5) * res
    lo, la = np.meshgrid(lons, lats)
    xs, _ = warp_transform("EPSG:4326", "EPSG:32610", lo.ravel(), la.ravel())
    field = np.asarray(xs, dtype=np.float64).reshape(n, n)
    src = SourceRaster(
        field[None].astype(np.float32),
        from_origin(lon0 - 0.05, lat0 + 0.05, res, res),
        CRS.from_epsg(4326),
        None,
    )
    # place target grid inside the source footprint
    (cx,), (cy,) = warp_transform("EPSG:4326", "EPSG:32610", [lon0], [lat0])
    g = GridSpec(
        crs="EPSG:32610", resolution_m=30, west=round(cx), north=round(cy), width=20, height=20
    )
    out, valid, method = align(src, g, ValueKind.CONTINUOUS)
    assert method is Resampling.average
    assert valid.all()
    expected_x = g.west + (np.arange(20) + 0.5) * 30
    # float32 storage of ~7.5e5 has ~0.06 m precision; pixel-averaging error is sub-metre
    np.testing.assert_allclose(out[0], np.broadcast_to(expected_x, (20, 20)), atol=2.0)


def test_categorical_uses_nearest_and_never_invents_classes() -> None:
    g = _grid(res=30.0, n=20)
    rng = np.random.default_rng(0)
    codes = rng.choice(np.array([101, 121, 165], dtype=np.int16), size=(1, 37, 37))
    # source at 17 m, offset by a non-integer pixel amount -> forces real resampling
    src = SourceRaster(codes, from_origin(g.west - 7.3, g.north + 5.1, 17.0, 17.0), UTM, None)
    out, valid, method = align(src, g, ValueKind.CATEGORICAL)
    assert method is Resampling.nearest
    assert out.dtype == np.int32
    assert set(np.unique(out[valid])) <= {101, 121, 165}


@pytest.mark.parametrize("bad", [Resampling.bilinear, Resampling.cubic, Resampling.average])
def test_interpolating_categorical_is_rejected(bad: Resampling) -> None:
    g = _grid()
    src = SourceRaster(np.ones((1, 20, 20), np.int16), g.transform, UTM, None)
    with pytest.raises(ValueError, match="not permitted"):
        align(src, g, ValueKind.CATEGORICAL, resampling=bad)


def test_mask_rejects_bilinear_and_stays_binary() -> None:
    g = _grid()
    m = np.zeros((1, 20, 20), np.uint8)
    m[0, 5:10, 5:10] = 1
    with pytest.raises(ValueError):
        choose_resampling(
            ValueKind.MASK, SourceRaster(m, g.transform, UTM, None), g, Resampling.bilinear
        )
    src = SourceRaster(m, from_origin(g.west + 20, g.north - 7, 30, 30), UTM, None)
    out, valid, _ = align(src, g, ValueKind.MASK)
    assert set(np.unique(out)) <= {0, 1}
    # source starts 20 m east: target column-0 centres (15 m) are uncovered -> invalid, 0
    assert not valid[0, :, 0].any()
    assert (out[~valid] == 0).all()


def test_continuous_nodata_block_preserved_and_not_blended() -> None:
    g = _grid()
    data = np.full((1, 20, 20), 100.0, np.float32)
    data[0, 6:14, 6:14] = -9999.0
    src = SourceRaster(data, g.transform, UTM, -9999.0)
    out, valid, _ = align(src, g, ValueKind.CONTINUOUS, Resampling.bilinear)
    assert not valid[0, 7:13, 7:13].any()  # interior of nodata block stays invalid
    assert np.isnan(out[0, 7:13, 7:13]).all()
    finite = out[valid]
    assert finite.min() >= 99.999 and finite.max() <= 100.001  # sentinel never blended in


def test_categorical_nodata_preserved() -> None:
    g = _grid()
    data = np.full((1, 20, 20), 102, np.int16)
    data[0, 0:4, 0:4] = -9999
    out, valid, _ = align(SourceRaster(data, g.transform, UTM, -9999), g, ValueKind.CATEGORICAL)
    assert not valid[0, 0:4, 0:4].any()
    assert (out[0, 0:4, 0:4] == CATEGORICAL_NODATA).all()
    assert (out[valid] == 102).all()


def test_outside_source_extent_is_invalid() -> None:
    g = _grid(n=20)
    small = np.ones((1, 5, 5), np.float32)
    out, valid, _ = align(SourceRaster(small, g.transform, UTM, None), g, ValueKind.CONTINUOUS)
    assert valid[0, :5, :5].all()
    assert not valid[0, 10:, 10:].any()
    assert np.isnan(out[0, 10:, 10:]).all()


def test_source_without_crs_rejected() -> None:
    with pytest.raises(ValueError, match="no CRS"):
        SourceRaster(np.ones((1, 2, 2), np.float32), from_origin(0, 0, 1, 1), None, None)  # type: ignore[arg-type]


def test_mask_zeros_survive_alignment_regression() -> None:
    """Regression (F-1, 2026-10-08): with dst_nodata=0 GDAL rewrote source 0 -> 1, turning
    every non-fire pixel into fire. Identity alignment must return the mask unchanged."""
    g = _grid()
    m = np.zeros((1, 20, 20), np.uint8)
    m[0, 3:6, 3:6] = 1
    out, valid, _ = align(SourceRaster(m, g.transform, UTM, None), g, ValueKind.MASK)
    np.testing.assert_array_equal(out, m)
    assert valid.all()


def test_mask_with_non_binary_values_rejected() -> None:
    g = _grid()
    with pytest.raises(ValueError, match="0/1"):
        align(
            SourceRaster(np.full((1, 20, 20), 7, np.uint8), g.transform, UTM, None),
            g,
            ValueKind.MASK,
        )


def test_mosaic_gap_between_float_clips_is_invalid_not_zero(tmp_path: Path) -> None:
    """Regression (F-3): two float clips without nodata leaving a gap in their union must not
    produce valid 0-valued pixels in the gap."""
    g = _grid(res=30.0, n=20)
    a, b = tmp_path / "a.tif", tmp_path / "b.tif"
    ones = np.full((1, 20, 8), 500.0, np.float32)
    for path, west in ((a, g.west), (b, g.west + 12 * 30)):
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            width=8,
            height=20,
            count=1,
            dtype="float32",
            crs=UTM,
            transform=from_origin(west, g.north, 30, 30),
        ) as dst:
            dst.write(ones)
    out, valid, _ = mosaic_to_grid([a, b], g, ValueKind.CONTINUOUS)
    assert not valid[0, :, 8:12].any()  # the gap
    assert valid[0, :, :8].all() and (out[0, :, :8] == 500).all()


@pytest.mark.parametrize("n_files", [1, 2])
def test_float32_min_nodata_is_not_zeroed_regression(tmp_path: Path, n_files: int) -> None:
    """Regression (F-6): float rasters with nodata = float32-min (USGS/LANDFIRE convention)
    came out of the mosaic as all-zero *valid* pixels because merge() rejected the sentinel."""
    g = _grid(res=30.0, n=20)
    nd = float(np.finfo(np.float32).min)
    paths = []
    for i, (west, val) in enumerate(((g.west, 500.0), (g.west + 12 * 30, 700.0))[:n_files]):
        a = np.full((1, 20, 8), val, np.float32)
        a[0, :2, :] = nd
        p = tmp_path / f"{i}.tif"
        with rasterio.open(
            p,
            "w",
            driver="GTiff",
            width=8,
            height=20,
            count=1,
            dtype="float32",
            crs=UTM,
            transform=from_origin(west, g.north, 30, 30),
            nodata=nd,
        ) as dst:
            dst.write(a)
        paths.append(p)
    out, valid, _ = mosaic_to_grid(paths, g, ValueKind.CONTINUOUS)
    assert not valid[0, :2, :].any()  # sentinel rows stay invalid
    assert set(np.unique(out[valid])) <= {500.0, 700.0}  # no fabricated zeros
    assert valid[0, 5, 3]
