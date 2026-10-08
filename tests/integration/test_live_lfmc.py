"""Live Globe-LFMC fetch from figshare (CC0, ~72 MB, cached).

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
from wildfire.data.providers.lfmc import Lfmc

pytestmark = pytest.mark.live


def test_live_lfmc_caldor(tmp_path: Path) -> None:
    grid = GridSpec.from_bbox((-120.2, 38.7, -120.1, 38.8), "auto_utm", 300)
    spec = SceneSpec(
        scene_id="caldor",
        fire_id="caldor",
        as_of=parse_utc("2021-08-29T00:00:00Z"),
        grid=grid,
    )
    req = LayerRequest("lfmc", spec, {"functional_types": ["Shrub"]}, Path("."))
    http = HttpClient()
    try:
        [layer] = Lfmc(RawCache(DataPaths(tmp_path / "data")), http).ingest(req)
    finally:
        http.close()
    assert [b.name for b in layer.meta.bands] == ["lfmc"]
    assert layer.meta.temporal.available_at <= spec.as_of
    sites = layer.meta.provenance.steps[0].params["sites"]
    assert sites, "expected admissible Globe-LFMC sites near Caldor"
    lfmc = layer.band("lfmc")
    finite = lfmc[np.isfinite(lfmc)]
    assert finite.size > 0
    lo, mid, hi = float(finite.min()), float(np.median(finite)), float(finite.max())
    # Dry late-August chaparral: plausible live fuel moisture range.
    assert 30.0 <= lo <= mid <= hi <= 250.0
    print(
        f"LFMC %% min/median/max: {lo:.1f}/{mid:.1f}/{hi:.1f} "
        f"from {len(sites)} site(s): "
        + ", ".join(f"{s['site']}({s['lfmc_pct']}%,{s['date']})" for s in sites)
    )
