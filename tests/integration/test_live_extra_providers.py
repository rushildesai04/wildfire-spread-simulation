"""Live checks for gridMET, NIFC fire history, GOES FDC, and the WFIGS catalogue.
Deselected by default; run with `pytest -m live`. Small downloads only."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from wildfire.core.grid import GridSpec
from wildfire.core.paths import DataPaths
from wildfire.core.scene import SceneSpec
from wildfire.core.temporal import parse_utc
from wildfire.data.cache import RawCache
from wildfire.data.fire_catalog import query_catalog
from wildfire.data.http import HttpClient
from wildfire.data.providers import create_provider
from wildfire.data.providers.base import LayerRequest

pytestmark = pytest.mark.live
SPEC = SceneSpec(
    scene_id="live_extra",
    fire_id="caldor_2021",
    as_of=parse_utc("2021-08-29T00:00:00Z"),
    grid=GridSpec.from_bbox((-120.2, 38.7, -120.1, 38.8), "auto_utm", 30),
)


def _run(tmp: Path, provider: str, params: dict[str, object]) -> np.ndarray:
    http = HttpClient()
    try:
        p = create_provider(provider, RawCache(DataPaths(tmp)), http)
        [layer] = p.ingest(LayerRequest(provider, SPEC, params, Path(".")))
    finally:
        http.close()
    assert (
        layer.meta.temporal.available_at is None or layer.meta.temporal.available_at <= SPEC.as_of
    )
    return np.asarray(layer.data)


def test_gridmet_live(tmp_path: Path) -> None:
    data = _run(tmp_path, "gridmet", {"variables": ["fm100"], "days": 1})
    assert float(np.nanmin(data)) > 1 and float(np.nanmax(data)) < 30


def test_fire_history_live(tmp_path: Path) -> None:
    data = _run(tmp_path, "nifc_fire_history", {})
    assert (data[0] < 40).any()  # prior fires recorded in this area (e.g. Caples 2019)


def test_goes_fdc_live(tmp_path: Path) -> None:
    data = _run(tmp_path, "goes_fdc", {"satellite": "goes17", "lookback_hours": 0.5})
    assert np.nanmax(data[0]) >= 1  # Caldor was actively burning


def test_wfigs_catalog_live() -> None:
    http = HttpClient()
    try:
        fires = query_catalog(http, "US-CA", 2021, 200_000)
    finally:
        http.close()
    assert "2021-CAENF-024030" in {f.fire_id for f in fires}  # Caldor
