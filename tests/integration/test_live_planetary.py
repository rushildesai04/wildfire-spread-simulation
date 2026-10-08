"""Live Planetary Computer checks (anonymous; no account/key). Deselected by default:

    pytest -m live tests/integration/test_live_planetary.py

They download a few MB (small windows) and verify the documented access assumptions still
hold: anonymous SAS signing, 3DEP elevation, and Landsat C2 L2 surface reflectance + ST.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from wildfire.core.grid import GridSpec
from wildfire.core.paths import DataPaths
from wildfire.core.scene import SceneSpec
from wildfire.data.cache import RawCache
from wildfire.data.http import HttpClient
from wildfire.data.providers.base import LayerRequest
from wildfire.data.providers.landsat import LandsatC2L2Planetary
from wildfire.data.providers.planetary import Usgs3depPlanetary

pytestmark = pytest.mark.live

BBOX = (-120.16, 38.74, -120.14, 38.76)
AS_OF = datetime(2021, 8, 29, tzinfo=UTC)


def _req(name: str, params: dict[str, object]) -> LayerRequest:
    spec = SceneSpec(
        scene_id="live_pc",
        fire_id="caldor_2021",
        as_of=AS_OF,
        grid=GridSpec.from_bbox(BBOX, "auto_utm", 30),
        target_horizons_h=(24.0,),
    )
    return LayerRequest(name=name, spec=spec, params=params, config_dir=Path("."))


def test_3dep_elevation_live(tmp_path: Path) -> None:
    provider = Usgs3depPlanetary(RawCache(DataPaths(tmp_path / "data")), HttpClient())
    layers = provider.ingest(_req("elevation", {"gsd": 10}))
    elev = layers[0].data[layers[0].valid]
    assert elev.size
    assert 500 < float(np.median(elev)) < 2500  # Sierra Nevada foothills/mid-elevation


def test_landsat_c2l2_live(tmp_path: Path) -> None:
    provider = LandsatC2L2Planetary(RawCache(DataPaths(tmp_path / "data")), HttpClient())
    layers = {
        la.meta.name: la
        for la in provider.ingest(
            _req(
                "optical",
                {"lookback_days": 40, "min_clear_fraction": 0.2, "max_candidates": 8},
            )
        )
    }
    opt, lst = layers["optical"], layers["optical_lst"]
    available_at = opt.meta.temporal.available_at
    assert available_at is not None and available_at <= AS_OF  # leakage guard holds end to end

    refl = opt.data[opt.valid]
    if refl.size:
        assert -0.2 < float(np.median(refl)) < 1.0
    temp = lst.data[lst.valid]
    if temp.size:
        assert 250.0 < float(np.median(temp)) < 340.0  # plausible land surface temperature (K)
