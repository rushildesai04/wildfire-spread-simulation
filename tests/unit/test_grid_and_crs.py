"""CRS handling and grid construction."""

from __future__ import annotations

import pytest
from pydantic import ValidationError
from pyproj import Transformer

from wildfire.core.grid import GridSpec, utm_crs_for


def test_utm_zone_selection() -> None:
    assert utm_crs_for(-120.15, 38.75) == "EPSG:32610"
    assert utm_crs_for(-117.1, 33.0) == "EPSG:32611"
    assert utm_crs_for(150.0, -33.9) == "EPSG:32756"  # southern hemisphere (Sydney)


def test_known_utm_coordinate() -> None:
    # Central meridian of zone 10 (-123) on the equator is (500000 E, 0 N) by definition.
    x, y = Transformer.from_crs("EPSG:4326", "EPSG:32610", always_xy=True).transform(-123.0, 0.0)
    assert x == pytest.approx(500000.0, abs=1e-6)
    assert y == pytest.approx(0.0, abs=1e-6)


def test_from_bbox_snaps_and_covers() -> None:
    bbox = (-120.2, 38.7, -120.1, 38.8)
    g = GridSpec.from_bbox(bbox, "auto_utm", 30)
    assert g.crs == "EPSG:32610"
    assert g.west % 30 == 0 and g.north % 30 == 0
    w, s, e, n = g.lonlat_bounds()
    assert w <= bbox[0] and s <= bbox[1] and e >= bbox[2] and n >= bbox[3]
    # deterministic
    assert GridSpec.from_bbox(bbox, "auto_utm", 30) == g


def test_geographic_crs_rejected() -> None:
    with pytest.raises(ValidationError, match="projected"):
        GridSpec(crs="EPSG:4326", resolution_m=30, west=0, north=0, width=1, height=1)


def test_non_metre_projected_crs_rejected() -> None:
    # EPSG:2227 is California zone 3 in US survey feet
    with pytest.raises(ValidationError, match="metres"):
        GridSpec(crs="EPSG:2227", resolution_m=30, west=0, north=0, width=1, height=1)


def test_oversized_grid_rejected() -> None:
    with pytest.raises(ValidationError, match="MAX_GRID_PIXELS"):
        GridSpec(crs="EPSG:32610", resolution_m=1, west=0, north=0, width=100_000, height=100_000)


def test_grid_json_roundtrip() -> None:
    g = GridSpec.from_bbox((-120.2, 38.7, -120.1, 38.8), "EPSG:32610", 60)
    assert GridSpec.model_validate_json(g.model_dump_json()) == g
    assert g.transform.a == 60 and g.transform.e == -60
