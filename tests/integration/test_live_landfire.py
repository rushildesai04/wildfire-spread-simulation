"""Live LANDFIRE LFPS ingest against the real service (deselected by default).

Run with ``pytest -m live`` and ``LANDFIRE_EMAIL`` set (LFPS requires an email identifier).
Exercises the full job lifecycle: products query -> submit -> poll -> download -> split ->
align, for the small Sierra Nevada bbox used elsewhere in the suite.
"""

from __future__ import annotations

import os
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
from wildfire.data.providers.landfire import Landfire

pytestmark = pytest.mark.live


@pytest.mark.skipif(not os.environ.get("LANDFIRE_EMAIL"), reason="LANDFIRE_EMAIL is required")
def test_live_landfire_ingest(tmp_path: Path) -> None:
    spec = SceneSpec(
        scene_id="lf_live",
        fire_id="f",
        as_of=datetime(2025, 8, 27, tzinfo=UTC),
        grid=GridSpec.from_bbox((-120.16, 38.74, -120.14, 38.76), "EPSG:32610", 30),
        target_horizons_h=(24.0,),
    )
    req = LayerRequest(
        name="canopy",
        spec=spec,
        params={
            "version": "LF2022",
            "release_date": "2024-03-01T00:00:00Z",
            "layers": {"fbfm40": "FBFM40", "canopy_cover": "CC", "canopy_height": "CH"},
            "poll_interval_s": 5,
            "timeout_s": 900,
        },
        config_dir=tmp_path,
    )
    http = HttpClient()
    try:
        layers = {
            la.meta.name: la for la in Landfire(RawCache(DataPaths(tmp_path)), http).ingest(req)
        }
    finally:
        http.close()

    assert set(layers) == {"fbfm40", "canopy"}
    fuels = layers["fbfm40"]
    assert fuels.meta.value_kind is ValueKind.CATEGORICAL
    codes = set(np.unique(fuels.data[fuels.valid]).tolist())
    assert codes and all(c in fuels.meta.categories for c in codes)  # type: ignore[operator]

    canopy = layers["canopy"]
    assert canopy.meta.value_kind is ValueKind.CONTINUOUS
    ch = canopy.band("canopy_height")
    assert np.isfinite(ch).any()
    assert float(np.nanmax(ch)) < 120.0  # metres, after the x10 scale is removed
