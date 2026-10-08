"""Live SMOPS fetch against NOAA CoastWatch ERDDAP griddap.

Deselected by default (``-m 'not live'`` in pyproject). Run with ``pytest -m live``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from wildfire.core.grid import GridSpec
from wildfire.core.paths import DataPaths
from wildfire.core.scene import SceneSpec
from wildfire.core.temporal import parse_utc
from wildfire.data.cache import RawCache
from wildfire.data.http import HttpClient
from wildfire.data.providers.base import LayerRequest
from wildfire.data.providers.smops import Smops

pytestmark = pytest.mark.live


def test_live_smops_caldor(tmp_path: Path) -> None:
    grid = GridSpec.from_bbox((-120.2, 38.7, -120.1, 38.8), "auto_utm", 300)
    spec = SceneSpec(
        scene_id="caldor",
        fire_id="caldor",
        as_of=parse_utc("2021-08-29T00:00:00Z"),
        grid=grid,
    )
    req = LayerRequest("soil_moisture", spec, {"days": 3}, Path("."))
    http = HttpClient()
    try:
        [layer] = Smops(RawCache(DataPaths(tmp_path / "data")), http).ingest(req)
    finally:
        http.close()
    assert [b.name for b in layer.meta.bands] == [
        "soil_moisture_dminus1",
        "soil_moisture_dminus2",
        "soil_moisture_dminus3",
    ]
    assert layer.meta.temporal.available_at <= spec.as_of
    sm = layer.band("soil_moisture_dminus1")
    finite = sm[np.isfinite(sm)]
    assert finite.size > 0
    lo, mid, hi = (
        float(finite.min()),
        float(np.median(finite)),
        float(finite.max()),
    )
    # Late-August Sierra Nevada: dry surface soil moisture, well inside physical bounds.
    assert 0.0 <= lo <= mid <= hi <= 1.0
    print(f"SMOPS dminus1 soil moisture m3/m3 min/median/max: {lo:.4f}/{mid:.4f}/{hi:.4f}")
