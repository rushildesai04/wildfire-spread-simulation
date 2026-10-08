"""Offline unit tests for the pure pyretechnics input-translation helpers.

These run in the MAIN environment (no pyretechnics). ``translate.py`` lives next to the
wrapper in simulators/pyretechnics/ and must stay importable by plain path without any
pyretechnics/rasterio/wildfire dependency.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
TRANSLATE_DIR = REPO / "simulators" / "pyretechnics"
sys.path.insert(0, str(TRANSLATE_DIR))

tr = pytest.importorskip("translate", reason="simulators/pyretechnics/translate.py not found")


def test_slope_degrees_to_rise_run_ratio() -> None:
    out = tr.slope_deg_to_ratio(np.array([[0.0, 45.0, np.nan]], dtype=np.float64))
    assert out.dtype == np.float32
    assert out[0, 0] == pytest.approx(0.0)
    assert out[0, 1] == pytest.approx(1.0, abs=1e-5)  # tan(45 deg) == 1
    assert out[0, 2] == pytest.approx(0.0)  # NaN slope -> flat


def test_aspect_passthrough_and_nan_to_zero() -> None:
    out = tr.aspect_cw_from_north(np.array([[0.0, 359.0, 370.0, np.nan]], dtype=np.float64))
    assert out[0, 0] == pytest.approx(0.0)
    assert out[0, 1] == pytest.approx(359.0)
    assert out[0, 2] == pytest.approx(10.0)  # wrapped mod 360
    assert out[0, 3] == pytest.approx(0.0)


def test_canopy_cover_percent_to_fraction_clipped() -> None:
    out = tr.canopy_cover_pct_to_fraction(np.array([[0.0, 50.0, 120.0, np.nan]], dtype=np.float64))
    assert out[0, 0] == pytest.approx(0.0)
    assert out[0, 1] == pytest.approx(0.5)
    assert out[0, 2] == pytest.approx(1.0)  # clipped to 1
    assert out[0, 3] == pytest.approx(0.0)


def test_nonneg_meters_floor_and_nan() -> None:
    out = tr.nonneg_meters(np.array([[3.0, -1.0, np.nan]], dtype=np.float64))
    assert list(out[0]) == pytest.approx([3.0, 0.0, 0.0])


def test_wind_mps_to_kmph() -> None:
    out = tr.wind_mps_to_kmph(np.array([[0.0, 10.0, np.nan]], dtype=np.float64))
    assert out[0, 1] == pytest.approx(36.0)  # 10 m/s * 3.6
    assert out[0, 2] == pytest.approx(0.0)


def test_wind_from_direction_to_upwind_is_identity_mod360() -> None:
    arr = np.array([[0.0, 225.0, 450.0, np.nan]], dtype=np.float64)
    out = tr.wind_from_direction_to_upwind(arr)
    assert list(out[0]) == pytest.approx([0.0, 225.0, 90.0, 0.0])


def test_moisture_percent_to_ratio_with_fallback() -> None:
    out = tr.moisture_pct_to_ratio(np.array([[8.0, 0.0, np.nan]], dtype=np.float64), 0.08)
    assert out[0, 0] == pytest.approx(0.08)
    assert out[0, 1] == pytest.approx(0.08)  # non-positive -> fallback
    assert out[0, 2] == pytest.approx(0.08)  # NaN -> fallback


def test_sanitize_fuel_model_maps_unknown_to_nonburnable() -> None:
    valid = frozenset({101, 142, 91})
    codes = np.array([[101, 142, 999, tr.NONBURNABLE_FUEL_MODEL]], dtype=np.int32)
    out = tr.sanitize_fuel_model(codes, valid)
    assert out.dtype == np.int32
    assert list(out[0]) == [101, 142, 91, 91]  # 999 unknown -> NB1


def test_ignition_phi_matrix() -> None:
    mask = np.array([[1, 0], [0, 1]], dtype=np.int32)
    phi = tr.ignition_phi_matrix(mask)
    assert phi.dtype == np.float32
    assert phi[0, 0] == pytest.approx(-1.0)  # ignited
    assert phi[0, 1] == pytest.approx(1.0)  # unburned
    assert (phi < 0.0).sum() == 2


def test_time_of_arrival_minutes_to_hours_preserves_nan() -> None:
    out = tr.time_of_arrival_min_to_hours(np.array([[0.0, 90.0, np.nan]], dtype=np.float64))
    assert out[0, 0] == pytest.approx(0.0)
    assert out[0, 1] == pytest.approx(1.5)  # 90 min
    assert np.isnan(out[0, 2])


def test_parse_weather_lead_hours() -> None:
    names = [
        "wind_speed_f00",
        "wind_speed_f03",
        "wind_speed_f24",
        "wind_from_direction_f00",
        "t2m_f06",
    ]
    assert tr.parse_weather_lead_hours(names, "wind_speed_f") == [0, 3, 24]
    assert tr.parse_weather_lead_hours(names, "wind_from_direction_f") == [0]


def test_bands_needed_covers_horizon_strictly() -> None:
    # 24 h = 1440 min, 180 min bands -> ceil(8)+1 = 9 bands -> 1620 min > 1440
    assert tr.bands_needed(1440.0, 180.0) == 9
    assert tr.bands_needed(60.0, 60.0) == 2
    with pytest.raises(ValueError):
        tr.bands_needed(0.0, 180.0)


def test_pad_time_bands_repeats_last() -> None:
    stack = np.arange(2 * 2 * 2, dtype=np.float32).reshape(2, 2, 2)
    padded = tr.pad_time_bands(stack, 4)
    assert padded.shape == (4, 2, 2)
    assert np.array_equal(padded[2], stack[-1])
    assert np.array_equal(padded[3], stack[-1])
    # No-op when already long enough
    assert tr.pad_time_bands(stack, 1).shape == (2, 2, 2)


def test_plan_timing_from_lead_spacing() -> None:
    timing = tr.plan_timing(24.0, [0, 3, 6, 9, 12, 15, 18, 21, 24])
    assert timing.band_duration_min == pytest.approx(180.0)
    assert timing.max_duration_min == pytest.approx(1440.0)
    assert timing.n_bands == 9
    # Single lead -> 60-minute bands, weather held constant
    single = tr.plan_timing(2.0, [0])
    assert single.band_duration_min == pytest.approx(60.0)
    assert single.n_bands == 3


def test_moisture_scenario_is_documented() -> None:
    d = tr.MoistureScenario().as_dict()
    assert "Scott" in d["citation"] and "RMRS-GTR-153" in d["citation"]
    assert 0.0 < d["dead_1hr"] < d["live_woody"] <= 1.0
