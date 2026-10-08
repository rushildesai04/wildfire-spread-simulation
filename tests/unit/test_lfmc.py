"""Globe-LFMC provider: strict xlsx parsing, temporal/distance admissibility, IDW."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pytest

from tests.conftest import REPO
from wildfire.core.grid import GridSpec
from wildfire.core.paths import DataPaths
from wildfire.core.scene import SceneSpec
from wildfire.core.temporal import TemporalKind, parse_utc
from wildfire.data.cache import RawCache
from wildfire.data.http import HttpClient
from wildfire.data.providers.base import LayerRequest, LayerUnavailable
from wildfire.data.providers.lfmc import (
    Lfmc,
    LfmcParams,
    Sample,
    day_window,
    parse_globe_lfmc,
)

FIX = REPO / "tests" / "fixtures" / "lfmc" / "globe_lfmc_sample.xlsx"
AS_OF = parse_utc("2021-08-29T00:00:00Z")
WIDE_BBOX = (-123.0, 36.0, -118.0, 40.0)


def _provider(tmp: Path) -> Lfmc:
    return Lfmc(RawCache(DataPaths(tmp / "data")), HttpClient())


def _req(params: dict[str, object] | None = None) -> LayerRequest:
    grid = GridSpec.from_bbox((-120.2, 38.7, -120.1, 38.8), "EPSG:32610", 300)
    spec = SceneSpec(scene_id="c", fire_id="caldor", as_of=AS_OF, grid=grid)
    p = {"mode": "local_xlsx", "xlsx_path": str(FIX)}
    if params:
        p.update(params)
    return LayerRequest("lfmc", spec, p, Path("."))


def test_day_window_is_utc() -> None:
    s, e = day_window(date(2021, 8, 16))
    assert s == parse_utc("2021-08-16T00:00:00Z")
    assert e == parse_utc("2021-08-17T00:00:00Z")


def test_parse_reads_all_rows_in_bbox() -> None:
    samples = parse_globe_lfmc(FIX, WIDE_BBOX, lambda _s: True)
    sites = {s.site for s in samples}
    # every fixture row except the one outside WIDE_BBOX (FarSouth at 36.5 is inside WIDE_BBOX)
    assert {"Silver Fork", "Peddler", "Peavine", "Henrys", "Kingsbury", "Burnside"} <= sites
    sf = [s for s in samples if s.site == "Silver Fork"]
    assert len(sf) == 1 and sf[0].lfmc == 108.0 and sf[0].ftype == "Shrub"
    assert sf[0].day == date(2021, 8, 16)


def test_parse_bbox_excludes_outside() -> None:
    # Tight bbox around Caldor drops the far-south site.
    samples = parse_globe_lfmc(FIX, (-121.0, 38.0, -119.5, 39.2), lambda _s: True)
    assert all(s.site != "FarSouth" for s in samples)


def test_build_filters_and_idw(tmp_path: Path) -> None:
    [layer] = _provider(tmp_path).ingest(_req())
    assert [b.name for b in layer.meta.bands] == ["lfmc"]
    assert layer.meta.bands[0].units == "%"
    sites = {s["site"] for s in layer.meta.provenance.steps[0].params["sites"]}
    # Tree (Kingsbury), post-(as_of-latency) shrub (Burnside), year-old (Cottage-old),
    # and far (FarSouth) must all be excluded; only the four admissible shrubs remain.
    assert sites == {"Silver Fork", "Peddler", "Peavine", "Henrys"}
    lfmc = layer.band("lfmc")
    finite = lfmc[np.isfinite(lfmc)]
    assert finite.size > 0
    # IDW is bounded by the input samples (70..108 %) and dominated by the 7 km Silver Fork site.
    assert float(finite.min()) >= 70.0 and float(finite.max()) <= 108.0
    assert layer.valid.all()  # whole 10 km scene is within 75 km of a site
    assert layer.meta.temporal.kind is TemporalKind.OBSERVATION
    assert layer.meta.temporal.valid_end == parse_utc("2021-08-17T00:00:00Z")
    assert layer.meta.temporal.available_at <= AS_OF
    assert "point_idw_interpolated" in layer.meta.quality_flags
    assert "published_archive_used_as_realtime_proxy" in layer.meta.quality_flags


def test_functional_type_filter_tree(tmp_path: Path) -> None:
    # latency 0 so the 2021-08-25 Kingsbury tree sample is admissible; it is the only Tree.
    [layer] = _provider(tmp_path).ingest(
        _req({"functional_types": ["Tree"], "assumed_latency_days": 0})
    )
    sites = {s["site"] for s in layer.meta.provenance.steps[0].params["sites"]}
    assert sites == {"Kingsbury"}  # only the tree sample remains


def test_max_distance_limits_validity(tmp_path: Path) -> None:
    # 2 km radius: the 10 km scene is largely beyond any site, so coverage is partial.
    [layer] = _provider(tmp_path).ingest(_req({"max_distance_km": 2.0}))
    assert not layer.valid.all()
    lfmc = layer.band("lfmc")
    assert np.array_equal(layer.valid[0], np.isfinite(lfmc))  # invalid pixels are NaN


def test_no_admissible_sites_raises(tmp_path: Path) -> None:
    # 1-day max age leaves nothing (nearest admissible sample is 13 days old).
    with pytest.raises(LayerUnavailable, match="admissible site"):
        _provider(tmp_path).ingest(_req({"max_age_days": 1}))


def test_no_pixel_in_range_raises(tmp_path: Path) -> None:
    # Sites exist but none within 0.5 km of any pixel.
    with pytest.raises(LayerUnavailable, match="within"):
        _provider(tmp_path).ingest(_req({"max_distance_km": 0.5, "max_neighbors": 1}))


def test_params_reject_unknown_keys() -> None:
    with pytest.raises(ValueError, match="extra"):
        LfmcParams(bogus=1)  # type: ignore[call-arg]


def test_local_mode_requires_path() -> None:
    with pytest.raises(ValueError, match="requires xlsx_path"):
        LfmcParams(mode="local_xlsx")


def test_keep_callback_filters(tmp_path: Path) -> None:
    only_patula = parse_globe_lfmc(FIX, WIDE_BBOX, lambda s: s.species == "Arctostaphylos patula")
    assert only_patula and all(isinstance(s, Sample) for s in only_patula)
    assert {s.species for s in only_patula} == {"Arctostaphylos patula"}
