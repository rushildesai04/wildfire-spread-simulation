"""Generate the tiny synthetic fixtures committed under tests/fixtures/synthetic/.

Deterministic (fixed seed, fixed geometry). Rerun only if fixture design changes:

    python scripts/make_fixtures.py

The rasters deliberately use three different CRSs and resolutions so the offline
pipeline exercises real reprojection: EPSG:4326 (DEM), EPSG:32610 UTM 10N (Sentinel-2
style), EPSG:5070 CONUS Albers (LANDFIRE style). Values are synthetic, not real data.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import transform

OUT = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "synthetic"
CENTER_LON, CENTER_LAT = -120.15, 38.75
RNG = np.random.default_rng(20261008)


def _write(
    name: str,
    data: np.ndarray,
    crs: str,
    tr: rasterio.Affine,
    nodata: float | int | None,
    descriptions: list[str],
) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        OUT / name,
        "w",
        driver="GTiff",
        width=data.shape[2],
        height=data.shape[1],
        count=data.shape[0],
        dtype=data.dtype.name,
        crs=crs,
        transform=tr,
        nodata=nodata,
        compress="deflate",
        predictor=3 if data.dtype.kind == "f" else 2,
    ) as dst:
        dst.write(data)
        for i, d in enumerate(descriptions, start=1):
            dst.set_band_description(i, d)


def dem() -> None:
    # 1 arc-second grid, 0.05 x 0.05 degrees around the centre; Gaussian ridge on a tilted plane
    res = 1 / 3600
    n = int(0.05 / res)
    west, north = CENTER_LON - 0.025, CENTER_LAT + 0.025
    lon = west + (np.arange(n) + 0.5) * res
    lat = north - (np.arange(n) + 0.5) * res
    lo, la = np.meshgrid(lon, lat)
    z = 1200 + 4000 * (la - CENTER_LAT) + 600 * np.exp(-(((lo - CENTER_LON) / 0.012) ** 2))
    _write(
        "dem_wgs84.tif",
        np.round(z, 1).astype(np.float32)[None],
        "EPSG:4326",
        from_origin(west, north, res, res),
        None,
        ["elevation"],
    )


def sentinel2() -> None:
    # 20 m UTM 10N tiles; values are stored like Earth Search C1: uint16 DN, nodata 0,
    # reflectance = DN * 1e-4 - 0.1
    (x,), (y,) = transform("EPSG:4326", "EPSG:32610", [CENTER_LON], [CENTER_LAT])
    res, n = 20.0, 220
    west, north = round(x - n * res / 2), round(y + n * res / 2)
    tr = from_origin(west, north, res, res)
    yy, xx = np.mgrid[0:n, 0:n]
    red = (1800 + 2 * xx + RNG.integers(0, 8, (n, n))).astype(np.uint16)  # DN
    nir = (3500 + 3 * yy + RNG.integers(0, 8, (n, n))).astype(np.uint16)
    red[:, :12] = 0  # nodata strip along the west edge
    nir[:, :12] = 0
    scl = np.full((n, n), 4, dtype=np.uint8)  # vegetation
    scl[150:180, 150:180] = 9  # cloud (high probability)
    scl[:, :12] = 0
    _write("s2_red_utm10.tif", red[None], "EPSG:32610", tr, 0, ["red"])
    _write("s2_nir_utm10.tif", nir[None], "EPSG:32610", tr, 0, ["nir"])
    _write("s2_scl_utm10.tif", scl[None], "EPSG:32610", tr, 0, ["scl"])


def fuels() -> None:
    # 30 m CONUS Albers, Scott & Burgan FBFM40 codes in vertical bands + a nodata block
    (x,), (y,) = transform("EPSG:4326", "EPSG:5070", [CENTER_LON], [CENTER_LAT])
    res, n = 30.0, 160
    west, north = round(x - n * res / 2), round(y + n * res / 2)
    codes = np.array([91, 102, 121, 142, 165, 183], dtype=np.int16)
    cols = np.arange(n) * len(codes) // n
    fbfm = np.tile(codes[cols], (n, 1))
    fbfm[70:85, 70:85] = -9999
    _write(
        "fuels_fbfm40_epsg5070.tif",
        fbfm[None],
        "EPSG:5070",
        from_origin(west, north, res, res),
        -9999,
        ["fbfm40"],
    )


def firms_csv() -> None:
    header = (
        "latitude,longitude,bright_ti4,scan,track,acq_date,acq_time,satellite,instrument,"
        "confidence,version,bright_ti5,frp,daynight"
    )
    # as_of in the example config is 2021-08-27T00:00Z, latency 3 h, horizons 12 h and 24 h.
    rows = [
        # inputs: before as_of - 3h
        (38.7450, -120.1550, "2021-08-26", "0942", "n", "D", 12.1),
        (38.7470, -120.1530, "2021-08-26", "0942", "h", "D", 30.4),
        (38.7460, -120.1510, "2021-08-26", "2054", "n", "N", 8.0),
        (38.7400, -120.1600, "2021-08-26", "0942", "l", "D", 1.2),  # low confidence: dropped
        # gap: 22:30 + 3h > as_of, and before as_of -> neither input nor target
        (38.7480, -120.1490, "2021-08-26", "2230", "n", "N", 9.0),
        # targets
        (38.7500, -120.1470, "2021-08-27", "0930", "h", "D", 44.0),  # within 12h and 24h
        (38.7520, -120.1440, "2021-08-27", "2100", "n", "N", 15.5),  # within 24h only
        (38.7550, -120.1400, "2021-08-28", "0918", "n", "D", 20.0),  # beyond 24h
    ]
    lines = [header] + [
        f"{lat:.4f},{lon:.4f},330.5,0.42,0.38,{d},{t},N,VIIRS,{c},2.0NRT,295.1,{frp},{dn}"
        for lat, lon, d, t, c, dn, frp in rows
    ]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "firms_viirs_sample.csv").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    dem()
    sentinel2()
    fuels()
    firms_csv()
    for p in sorted(OUT.iterdir()):
        print(f"{p.stat().st_size:>8}  {p.relative_to(OUT.parents[2])}")
