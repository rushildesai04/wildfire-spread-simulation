"""Live provider checks against the real services. Deselected by default; run with

    pytest -m live

They download a few MB (small Sentinel-2/DEM windows). FIRMS runs only if FIRMS_MAP_KEY
is set. These verify that the documented access assumptions still hold.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from wildfire.core.paths import DataPaths
from wildfire.data.config import IngestConfig
from wildfire.data.pipeline import build_scene

pytestmark = pytest.mark.live

SCENE = {
    "scene_id": "live_caldor",
    "fire_id": "caldor_2021",
    "as_of": "2021-08-29T00:00:00Z",
    "bbox": [-120.16, 38.74, -120.14, 38.76],
    "resolution_m": 30,
    "target_horizons_h": [24],
}


def test_sentinel2_and_cop_dem_live(tmp_path: Path) -> None:
    cfg = IngestConfig.model_validate(
        {
            "scene": SCENE,
            "layers": [
                {
                    "name": "optical",
                    "provider": "sentinel2_earthsearch",
                    "required": True,
                    "params": {"bands": ["red", "nir", "swir22"], "lookback_days": 10},
                },
                {"name": "elevation", "provider": "copernicus_dem_earthsearch", "required": True},
            ],
            "config_dir": str(tmp_path),
        }
    )
    scene = build_scene(cfg, DataPaths(tmp_path / "data"))
    opt = scene.layers["optical"]
    scl = scene.layers["optical_scl"]
    assert opt.meta.temporal.available_at <= scene.spec.as_of
    # During active fires the scene is often entirely smoke/cloud. Whatever the sky, every
    # pixel must be either valid reflectance or masked by an SCL class.
    masked = np.isin(scl.data[0], (1, 3, 8, 9, 10)) & scl.valid[0]
    assert (opt.valid[0] | masked).all()
    refl = opt.data[opt.valid]
    if refl.size:
        assert -0.2 < float(np.median(refl)) < 1.0
    elev = scene.layers["elevation"].data[0]
    assert 500 < float(np.nanmedian(elev)) < 2500  # Sierra Nevada foothills/mid-elevation


@pytest.mark.skipif(not os.environ.get("FIRMS_MAP_KEY"), reason="FIRMS_MAP_KEY not set")
def test_firms_api_live(tmp_path: Path) -> None:
    cfg = IngestConfig.model_validate(
        {
            "scene": {**SCENE, "bbox": [-120.25, 38.70, -120.05, 38.85]},
            "layers": [
                {
                    "name": "active_fire",
                    "provider": "firms",
                    "required": True,
                    "params": {"mode": "api", "source": "VIIRS_SNPP_SP"},
                }
            ],
            "config_dir": str(tmp_path),
        }
    )
    scene = build_scene(cfg, DataPaths(tmp_path / "data"))
    assert scene.layers["active_fire"].data.sum() > 0  # Caldor was actively burning here


@pytest.mark.skipif(not os.environ.get("FIRMS_MAP_KEY"), reason="FIRMS_MAP_KEY not set")
def test_firms_modis_api_live(tmp_path: Path) -> None:
    cfg = IngestConfig.model_validate(
        {
            "scene": {**SCENE, "bbox": [-120.25, 38.70, -120.05, 38.85]},
            "layers": [
                {
                    "name": "active_fire",
                    "provider": "firms",
                    "required": True,
                    "params": {"mode": "api", "source": "MODIS_SP"},
                }
            ],
            "config_dir": str(tmp_path),
        }
    )
    scene = build_scene(cfg, DataPaths(tmp_path / "data"))
    layer = scene.layers["active_fire"]
    assert layer.data.sum() > 0 and "modis_1km_footprints" in layer.meta.quality_flags
