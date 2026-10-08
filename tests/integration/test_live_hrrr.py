"""Live HRRR fetch against the public ``noaa-hrrr-bdp-pds`` S3 bucket.

Deselected by default (``-m 'not live'`` in pyproject). Run with ``pytest -m live``. It
downloads only a handful of GRIB messages for a ~2 km scene, so it stays small and fast.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from wildfire.core.grid import GridSpec
from wildfire.core.paths import DataPaths
from wildfire.core.scene import SceneSpec, WildfireScene
from wildfire.core.temporal import TemporalKind
from wildfire.data.cache import RawCache
from wildfire.data.http import HttpClient
from wildfire.data.providers.base import LayerRequest
from wildfire.data.providers.hrrr import HrrrAws

pytestmark = pytest.mark.live

# Caldor Fire area, late August 2021 (data verified present in the archive).
BBOX = (-120.16, 38.74, -120.14, 38.76)
AS_OF = datetime(2021, 8, 29, 0, 0, tzinfo=UTC)


def test_live_hrrr_small_scene(tmp_path: Path) -> None:
    spec = SceneSpec(
        scene_id="hrrr_live",
        fire_id="caldor",
        as_of=AS_OF,
        grid=GridSpec.from_bbox(BBOX, "EPSG:32610", 90),
        target_horizons_h=(3.0,),
    )
    req = LayerRequest(
        name="weather",
        spec=spec,
        params={
            "variables": ["UGRD", "VGRD", "TMP", "RH", "GUST", "APCP"],
            "lead_hours_step": 3,
            "max_lead_hours": 3,
        },
        config_dir=tmp_path,
    )
    provider = HrrrAws(RawCache(DataPaths(tmp_path / "data")), HttpClient())
    layers = provider.ingest(req)
    assert len(layers) == 1
    layer = layers[0]

    t = layer.meta.temporal
    assert t.kind is TemporalKind.FORECAST
    assert t.issued_at is not None and t.issued_at < AS_OF
    assert t.available_at is not None and t.available_at <= AS_OF

    names = {b.name for b in layer.meta.bands}
    for stub in ("u10_f00", "v10_f00", "t2m_f00", "rh2m_f00", "gust_f00", "apcp_f00"):
        assert stub in names
    assert "wind_speed_f00" in names and "wind_from_direction_f00" in names

    t2m = layer.band("t2m_f00")
    assert float(np.nanmin(t2m)) > 270.0 and float(np.nanmax(t2m)) < 320.0  # kelvin

    spd = layer.band("wind_speed_f00")
    assert float(np.nanmax(spd)) < 40.0 and float(np.nanmin(spd)) >= 0.0

    rh = layer.band("rh2m_f00")
    assert float(np.nanmin(rh)) >= 0.0 and float(np.nanmax(rh)) <= 100.0

    wdir = layer.band("wind_from_direction_f00")
    assert float(np.nanmin(wdir)) >= 0.0 and float(np.nanmax(wdir)) <= 360.0

    assert float(np.nanmin(layer.band("apcp_f00"))) >= 0.0  # non-negative accumulation

    # S3 Last-Modified is recorded as evidence; available_at still comes from the latency rule.
    assert layer.meta.provenance.sources[0].extra.get("s3_last_modified")

    # the scene accepts it as an admissible input at as_of
    scene = WildfireScene(spec=spec, layers={"weather": layer})
    assert "weather" in scene.inputs().layers
