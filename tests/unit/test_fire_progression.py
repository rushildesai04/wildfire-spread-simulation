"""fire_progression: age windows, censoring, and the as-of + latency leakage rule. Offline
(``local_csv`` fixtures written per test)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from wildfire.core.grid import GridSpec
from wildfire.core.layers import Layer
from wildfire.core.paths import DataPaths
from wildfire.core.scene import SceneSpec
from wildfire.data.cache import RawCache
from wildfire.data.http import HttpClient
from wildfire.data.providers import create_provider
from wildfire.data.providers.base import LayerRequest
from wildfire.data.providers.fire_progression import FireProgressionParams

AS_OF = datetime(2021, 8, 27, tzinfo=UTC)
HEADER = (
    "latitude,longitude,bright_ti4,scan,track,acq_date,acq_time,satellite,instrument,"
    "confidence,version,bright_ti5,frp,daynight"
)
# Distinct, non-overlapping spots inside the scene (0.4 km footprints, ~1 km apart).
SPOTS = [(38.740, -120.160), (38.750, -120.160), (38.760, -120.160), (38.740, -120.145)]
SPOTS += [(38.750, -120.145), (38.760, -120.145), (38.745, -120.140), (38.755, -120.140)]
BANDS = [
    "detected_3_24h",
    "detected_24_48h",
    "detected_48_72h",
    "hours_since_last_detection",
    "hours_since_first_detection",
    "no_detection_in_lookback",
]


def _row(lat: float, lon: float, t: datetime, conf: str = "n") -> str:
    return f"{lat},{lon},330,0.4,0.4,{t:%Y-%m-%d},{t:%H%M},N,VIIRS,{conf},2.0NRT,290,5.0,D"


def _layer(tmp_path: Path, rows: list[str], name: str = "a.csv", **params: object) -> Layer:
    (tmp_path / name).write_text(HEADER + "\n" + "\n".join(rows) + "\n")
    spec = SceneSpec(
        scene_id="prog_unit",
        fire_id="f",
        as_of=AS_OF,
        grid=GridSpec.from_bbox((-120.165, 38.735, -120.135, 38.765), "EPSG:32610", 30),
        target_horizons_h=(24.0,),
    )
    prov = create_provider("fire_progression", RawCache(DataPaths(tmp_path / "data")), HttpClient())
    req = LayerRequest(
        name="fire_progression",
        spec=spec,
        params={"mode": "local_csv", "csv_path": name, "source": "VIIRS_SNPP_NRT", **params},
        config_dir=tmp_path,
    )
    (layer,) = prov.ingest(req)
    return layer


def _at(layer: Layer, band: str, lat: float, lon: float) -> float:
    from rasterio.warp import transform

    g = layer_grid[0]
    (x,), (y,) = transform("EPSG:4326", g.rio_crs, [lon], [lat])
    col = int((x - g.west) // g.resolution_m)
    row = int((g.north - y) // g.resolution_m)
    return float(layer.band(band)[row, col])


layer_grid: list[GridSpec] = [
    GridSpec.from_bbox((-120.165, 38.735, -120.135, 38.765), "EPSG:32610", 30)
]


def test_bands_windows_and_censoring(tmp_path: Path) -> None:
    ages = {0: 5.0, 1: 30.0, 2: 60.0}
    rows = [_row(*SPOTS[i], AS_OF - timedelta(hours=a)) for i, a in ages.items()]
    # spot 3 burns twice: 5 h and 60 h ago
    rows += [
        _row(*SPOTS[3], AS_OF - timedelta(hours=5)),
        _row(*SPOTS[3], AS_OF - timedelta(hours=60)),
    ]
    layer = _layer(tmp_path, rows)
    assert [b.name for b in layer.meta.bands] == BANDS
    assert layer.meta.temporal.available_at is not None
    assert layer.meta.temporal.available_at <= AS_OF
    expect_window = {0: "detected_3_24h", 1: "detected_24_48h", 2: "detected_48_72h"}
    for i, band in expect_window.items():
        for b in BANDS[:3]:
            assert _at(layer, b, *SPOTS[i]) == (1.0 if b == band else 0.0)
        assert _at(layer, "hours_since_last_detection", *SPOTS[i]) == pytest.approx(ages[i])
        assert _at(layer, "hours_since_first_detection", *SPOTS[i]) == pytest.approx(ages[i])
        assert _at(layer, "no_detection_in_lookback", *SPOTS[i]) == 0.0
    assert _at(layer, "detected_3_24h", *SPOTS[3]) == 1.0
    assert _at(layer, "detected_48_72h", *SPOTS[3]) == 1.0
    assert _at(layer, "hours_since_last_detection", *SPOTS[3]) == pytest.approx(5.0)
    assert _at(layer, "hours_since_first_detection", *SPOTS[3]) == pytest.approx(60.0)
    # never detected: censored at the lookback and flagged
    assert _at(layer, "no_detection_in_lookback", *SPOTS[5]) == 1.0
    assert _at(layer, "hours_since_last_detection", *SPOTS[5]) == 72.0
    assert _at(layer, "hours_since_first_detection", *SPOTS[5]) == 72.0
    assert layer.valid.all()


def test_window_edges_are_inclusive_where_documented(tmp_path: Path) -> None:
    rows = [
        _row(*SPOTS[0], AS_OF - timedelta(hours=3)),  # exactly the latency: admissible
        _row(*SPOTS[1], AS_OF - timedelta(hours=72)),  # exactly the lookback: admissible
        _row(*SPOTS[2], AS_OF - timedelta(hours=72, minutes=1)),  # older: excluded
        _row(*SPOTS[4], AS_OF - timedelta(hours=24)),  # edge: second window
    ]
    layer = _layer(tmp_path, rows)
    assert _at(layer, "detected_3_24h", *SPOTS[0]) == 1.0
    assert _at(layer, "detected_48_72h", *SPOTS[1]) == 1.0
    assert _at(layer, "no_detection_in_lookback", *SPOTS[2]) == 1.0
    assert _at(layer, "detected_24_48h", *SPOTS[4]) == 1.0
    assert _at(layer, "detected_3_24h", *SPOTS[4]) == 0.0


def test_no_detection_after_as_of_minus_latency_enters_any_band(tmp_path: Path) -> None:
    """Adding detections in (as_of - latency, as_of + 2 days] changes no band at all."""
    rng = np.random.default_rng(0)
    admissible = [
        _row(*SPOTS[int(rng.integers(len(SPOTS)))], AS_OF - timedelta(minutes=int(m)))
        for m in rng.integers(3 * 60, 72 * 60 + 1, size=12)
    ]
    leaky_minutes = [-1, 0, 1, 60, 179, -24 * 60, -47 * 60]  # minutes before as_of (<180)
    leaky = [
        _row(*SPOTS[i % len(SPOTS)], AS_OF - timedelta(minutes=m), conf="h")
        for i, m in enumerate(leaky_minutes)
    ]
    clean = _layer(tmp_path, admissible, "clean.csv")
    mixed = _layer(tmp_path, admissible + leaky, "mixed.csv")
    np.testing.assert_array_equal(clean.data, mixed.data)
    # ...and with ONLY inadmissible detections the layer is empty (all censored).
    only = _layer(tmp_path, leaky, "leaky.csv")
    assert not only.data[:3].any()
    assert (only.band("no_detection_in_lookback") == 1).all()
    assert (only.band("hours_since_last_detection") == 72).all()


def test_latency_is_a_parameter(tmp_path: Path) -> None:
    rows = [_row(*SPOTS[0], AS_OF - timedelta(hours=4))]
    layer = _layer(tmp_path, rows, assumed_latency_hours=6.0)
    assert layer.meta.bands[0].name == "detected_6_24h"
    assert _at(layer, "no_detection_in_lookback", *SPOTS[0]) == 1.0  # 4 h < 6 h latency


@pytest.mark.parametrize(
    "params",
    [
        {"make_targets": True},
        {"window_edges_h": (24.0, 12.0, 72.0)},
        {"window_edges_h": (2.0, 72.0)},  # first edge not above the 3 h latency
        {"window_edges_h": (24.0, 48.0)},  # last edge != lookback
    ],
)
def test_params_validation(params: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        FireProgressionParams.model_validate({"mode": "local_csv", "csv_path": "x.csv", **params})
