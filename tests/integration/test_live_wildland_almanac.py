"""Live Wildland Almanac - California ingest against Source Cooperative (deselected default).

Run with ``pytest -m live``. Anonymous public access only (CC BY 4.0). Exercises STAC item
discovery -> windowed COG read -> align for a small Sierra Nevada box inside the Caldor
footprint, as_of 2021-08-29, which auto-selects water year 2020 (the most recent complete
water year before the fire; water year 2021 would encode the fire's own disturbance).
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from wildfire.core.grid import GridSpec
from wildfire.core.layers import ValueKind
from wildfire.core.paths import DataPaths
from wildfire.core.scene import SceneSpec
from wildfire.data.cache import RawCache
from wildfire.data.http import HttpClient
from wildfire.data.providers.base import LayerRequest
from wildfire.data.providers.wildland_almanac import WildlandAlmanac

pytestmark = pytest.mark.live

# Scott & Burgan FBFM40 code set (NB + GR/GS/SH/TU/TL/SB), per the v2026.1 documentation.
_SB40_CODES = (
    {91, 92, 93, 98, 99}
    | set(range(101, 110))
    | set(range(121, 125))
    | set(range(141, 150))
    | set(range(161, 166))
    | set(range(181, 190))
    | set(range(201, 205))
)


def test_live_wildland_almanac_ingest(tmp_path: Path) -> None:
    spec = SceneSpec(
        scene_id="wa_live",
        fire_id="caldor",
        as_of=datetime(2021, 8, 29, tzinfo=UTC),
        grid=GridSpec.from_bbox((-120.2, 38.7, -120.1, 38.8), "EPSG:5070", 30),
        target_horizons_h=(24.0,),
    )
    req = LayerRequest(
        name="canopy",
        spec=spec,
        params={
            "layers": {
                "fbfm40": "FBFM40",
                "canopy_cover": "CC",
                "canopy_height": "CH",
                "canopy_base_height": "CBH",
                "canopy_bulk_density": "CBD",
            },
            "water_year": "auto",
        },
        config_dir=tmp_path,
    )
    http = HttpClient()
    try:
        layers = {
            la.meta.name: la
            for la in WildlandAlmanac(RawCache(DataPaths(tmp_path)), http).ingest(req)
        }
    finally:
        http.close()

    assert set(layers) == {"fbfm40", "canopy"}

    fuels = layers["fbfm40"]
    assert fuels.meta.value_kind is ValueKind.CATEGORICAL
    assert fuels.meta.temporal.valid_end.year == 2020  # type: ignore[union-attr]  # WY2020, not 2021
    codes = set(np.unique(fuels.data[fuels.valid]).tolist())
    assert codes and codes <= _SB40_CODES

    canopy = layers["canopy"]
    assert canopy.meta.value_kind is ValueKind.CONTINUOUS
    ch = canopy.band("canopy_height")
    assert np.isfinite(ch).any()
    assert 0.0 < float(np.nanmax(ch)) < 100.0  # metres after /10, plausible stand height
    cc = canopy.band("canopy_cover")
    assert float(np.nanmax(cc)) <= 100.0  # percent
