"""GOES FDC provider: name/time parsing, listing, as-of filtering, compositing from cache."""

from __future__ import annotations

from pathlib import Path

import httpx
import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin

from wildfire.core.grid import GridSpec
from wildfire.core.paths import DataPaths
from wildfire.core.provenance import SourceArtifact
from wildfire.core.scene import SceneSpec
from wildfire.core.temporal import parse_utc
from wildfire.data.cache import RawCache
from wildfire.data.http import HttpClient
from wildfire.data.providers.base import LayerRequest, LayerUnavailable
from wildfire.data.providers.goes_fdc import (
    GoesFdc,
    GoesFormatError,
    parse_goes_time,
    parse_listing,
    sector_window,
)
from wildfire.data.providers.raster_io import grid_tag

AS_OF = parse_utc("2021-08-29T00:00:00Z")
GRID = GridSpec(crs="EPSG:32610", resolution_m=30, west=750000, north=4290000, width=40, height=40)
NS = "http://s3.amazonaws.com/doc/2006-03-01/"


def _name(s: str, e: str, c: str) -> str:
    return f"ABI-L2-FDCC/2021/240/23/OR_ABI-L2-FDCC-M6_G17_s{s}_e{e}_c{c}.nc"


def _listing(keys: list[str], token: str | None = None) -> bytes:
    items = "".join(f"<Contents><Key>{k}</Key></Contents>" for k in keys)
    nxt = f"<NextContinuationToken>{token}</NextContinuationToken>" if token else ""
    body = f'<?xml version="1.0"?><ListBucketResult xmlns="{NS}">{items}{nxt}</ListBucketResult>'
    return body.encode()


def test_parse_goes_time() -> None:
    assert parse_goes_time("20212402301177") == parse_utc("2021-08-28T23:01:17.700000+00:00")
    with pytest.raises(GoesFormatError):
        parse_goes_time("2021240230117")
    with pytest.raises(GoesFormatError):
        parse_goes_time("20219992301177")


def test_listing_skips_foreign_keys_and_paginates() -> None:
    scans, token = parse_listing(
        _listing([_name("20212402301177", "20212402303550", "20212402304151"), "junk.txt"], "abc")
    )
    assert len(scans) == 1 and token == "abc"
    assert scans[0].created == parse_goes_time("20212402304151")
    with pytest.raises(GoesFormatError):
        parse_listing(b"not xml")


GEOS = CRS.from_proj4("+proj=geos +h=35786023 +lon_0=-137 +sweep=x +ellps=GRS80 +units=m +no_defs")


def _seed_cache(cache: RawCache, key: str, fire: bool) -> None:
    """Write the clipped-scan cache entry exactly as fetch() would (2 km geostationary grid)."""
    from rasterio.warp import transform

    xs, ys = transform("EPSG:32610", GEOS, [750600], [4289400])
    x0, y0 = xs[0] - 4000, ys[0] + 4000
    mask = np.full((4, 4), 100, np.float32)  # processed, no fire
    if fire:
        mask[2, 2] = 10
    power = np.where(mask == 10, 250.0, -9.0).astype(np.float32)
    path = cache.path_for(
        "goes",
        "goes17-ABI-L2-FDCC",
        key.rsplit("/", 1)[-1].removesuffix(".nc"),
        f"{grid_tag(GRID)}.tif",
    )

    def write(tmp: Path) -> None:
        with rasterio.open(
            tmp,
            "w",
            driver="GTiff",
            width=4,
            height=4,
            count=2,
            dtype="float32",
            crs=GEOS,
            transform=from_origin(x0, y0, 2000, 2000),
        ) as d:
            d.write(np.stack([mask, power]))

    cache.store(path, write, SourceArtifact(identifier=key))


def test_admissibility_and_composite_from_cache(tmp_path: Path) -> None:
    early = _name("20212402331177", "20212402333550", "20212402334151")  # 23:31, created 23:34
    late = _name("20212402356177", "20212402358550", "20212402359151")  # 23:56, created 23:59
    after = _name("20212402357177", "20212402359550", "20212410000151")  # created 00:00:15 > as_of
    cache = RawCache(DataPaths(tmp_path))
    _seed_cache(cache, early, fire=True)
    _seed_cache(cache, late, fire=False)

    def handler(r: httpx.Request) -> httpx.Response:
        if "list-type=2" in str(r.url):
            return httpx.Response(
                200, content=_listing([early, late, after] if "/23/" in str(r.url) else [])
            )
        raise AssertionError(f"unexpected download {r.url}")  # everything must come from cache

    p = GoesFdc(cache, HttpClient(transport=httpx.MockTransport(handler)))
    spec = SceneSpec(scene_id="g", fire_id="f", as_of=AS_OF, grid=GRID)
    [layer] = p.ingest(
        LayerRequest("goes_fire", spec, {"satellite": "goes17", "lookback_hours": 1}, Path("."))
    )
    srcs = {s.identifier for s in layer.meta.provenance.sources}
    assert after not in srcs and len(srcs) == 2
    assert layer.meta.temporal.available_at == parse_goes_time("20212402359151")
    det, frp, hrs = (
        layer.band("detections"),
        layer.band("frp_max_mw"),
        layer.band("hours_since_detection"),
    )
    assert det.max() == 1 and frp.max() == 250.0
    fired = det == 1
    assert np.allclose(
        hrs[fired], (AS_OF - parse_goes_time("20212402333550")).total_seconds() / 3600
    )
    assert (hrs[~fired & layer.valid[2]] == 1.0).all()  # censored at lookback


def test_sector_window_clips_and_reports_outside_sector() -> None:
    # 2 km sector grid, 2500 x 1500 pixels, origin (0, 0)
    tr = from_origin(0.0, 0.0, 2000.0, 2000.0)
    inside = sector_window((10_000.0, -30_000.0, 40_000.0, -10_000.0), tr, 2500, 1500)
    assert (inside.col_off, inside.row_off) == (3, 3)
    assert (inside.width, inside.height) == (19, 14)
    edge = sector_window((4_990_000.0, -30_000.0, 5_010_000.0, -10_000.0), tr, 2500, 1500)
    assert edge.col_off + edge.width == 2500
    with pytest.raises(LayerUnavailable, match="outside the FDC sector"):
        sector_window((5_038_000.0, -30_000.0, 5_068_000.0, -10_000.0), tr, 2500, 1500)
