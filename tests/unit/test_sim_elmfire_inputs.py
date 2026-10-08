"""Offline unit tests for the ELMFIRE input-translation helpers.

These run in the main environment without the compiled simulator. They cover the
pure conversions (wind, canopy encoding, dead fuel moisture, ignition PHI, weather
lead parsing), the namelist generation, the ENVI write/read round-trip that the
wrapper relies on, and the time-of-arrival output conversion against a
synthetic ELMFIRE-format raster.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio
from affine import Affine
from rasterio.crs import CRS

# Load the ELMFIRE adapter's translate module under a unique name via importlib so
# it cannot collide with other simulators' same-named ``translate`` module in the
# shared pytest process (and does not pollute sys.path / sys.modules["translate"]).
REPO = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "elmfire_translate", REPO / "simulators" / "elmfire" / "translate.py"
)
assert _spec and _spec.loader
T = importlib.util.module_from_spec(_spec)
# Register under the UNIQUE name (not "translate") so dataclass processing can
# resolve T.__module__ while avoiding any cross-simulator module collision.
sys.modules["elmfire_translate"] = T
_spec.loader.exec_module(T)


def test_wind_10m_to_20ft_factor_log_profile() -> None:
    f = T.wind_10m_to_20ft_factor(0.03)
    # ln(6.096/0.03)/ln(10/0.03)
    assert f == pytest.approx(math.log(6.096 / 0.03) / math.log(10.0 / 0.03))
    assert 0.9 < f < 0.93
    assert T.wind_10m_to_20ft_factor(0.1) < f  # rougher terrain -> smaller reduction factor


def test_wind_10m_to_20ft_factor_bad_roughness() -> None:
    with pytest.raises(ValueError, match="roughness"):
        T.wind_10m_to_20ft_factor(0.0)
    with pytest.raises(ValueError, match="roughness"):
        T.wind_10m_to_20ft_factor(10.0)


def test_wind_speed_conversion_units_and_clip() -> None:
    ws = np.array([[0.0, 10.0], [-3.0, 5.0]], np.float32)  # m/s at 10 m
    out = T.wind_speed_10m_ms_to_20ft_mph(ws)
    assert out.dtype == np.float32
    assert (out >= 0).all()  # negatives clipped
    expected_10 = 10.0 * T.wind_10m_to_20ft_factor() * T.MPS_TO_MPH
    assert out[0, 1] == pytest.approx(expected_10, rel=1e-5)


def test_canopy_encodings_match_landfire_scaling() -> None:
    # CH/CBH metres -> metres x 10; CBD kg/m3 -> x 100; CC stays percent.
    assert T.height_m_to_landfire(np.array([1.5, 10.0]))[0] == 15
    assert T.height_m_to_landfire(np.array([10.0]))[0] == 100
    assert T.cbd_kgm3_to_landfire(np.array([0.12]))[0] == 12
    cc = T.canopy_cover_to_landfire(np.array([150.0, 40.0, -5.0]))
    assert cc.tolist() == [100, 40, 0]
    assert T.height_m_to_landfire(np.array([1.0])).dtype == np.int16


def test_equilibrium_moisture_content_regimes_and_bounds() -> None:
    # Dry/hot -> low moisture; humid/cool -> higher moisture; always within [1, 40].
    dry = T.equilibrium_moisture_content(np.array([95.0]), np.array([5.0]))
    humid = T.equilibrium_moisture_content(np.array([60.0]), np.array([90.0]))
    assert dry[0] < humid[0]
    allv = T.equilibrium_moisture_content(
        np.array([32.0, 70.0, 110.0]), np.array([0.0, 30.0, 100.0])
    )
    assert np.all(allv >= 1.0) and np.all(allv <= 40.0)


def test_dead_fuel_moisture_ordering_and_fm100_source() -> None:
    t2m = np.full((2, 2), 300.0, np.float32)  # ~26.8 C
    rh = np.full((2, 2), 20.0, np.float32)
    fm100 = np.full((2, 2), 9.0, np.float32)
    dm = T.dead_fuel_moisture(t2m, rh, fm100)
    assert np.allclose(dm.m100, 9.0)  # taken from gridMET when present
    assert np.all(dm.m10 >= dm.m1)  # 10 h = EMC + 1
    # Without fm100, 100 h falls back to EMC + 2 (still bounded).
    dm2 = T.dead_fuel_moisture(t2m, rh, None)
    assert np.all(dm2.m100 >= dm2.m10)
    assert np.all(dm2.m100 <= 40.0)


def test_kelvin_to_fahrenheit() -> None:
    assert T.kelvin_to_fahrenheit(np.array([273.15]))[0] == pytest.approx(32.0)
    assert T.kelvin_to_fahrenheit(np.array([373.15]))[0] == pytest.approx(212.0)


def test_phi_from_ignition_sign_convention() -> None:
    mask = np.zeros((3, 3), bool)
    mask[1, 1] = True
    phi = T.phi_from_ignition(mask)
    assert phi[1, 1] == -1.0  # burned cell: phi <= 0
    assert phi[0, 0] == 1.0  # unburned: phi > 0 (needed for ELMFIRE to detect the grid)
    assert (phi > 0).any()


def test_phi_from_ignition_empty_raises() -> None:
    with pytest.raises(ValueError, match="empty"):
        T.phi_from_ignition(np.zeros((2, 2), bool))


def test_parse_lead_hours_and_dt() -> None:
    names = [
        "wind_speed_f00",
        "wind_speed_f03",
        "wind_speed_f24",
        "t2m_f00",
        "unrelated",
    ]
    leads = T.parse_lead_hours(names, "wind_speed_f")
    assert leads == [0, 3, 24]
    assert T.meteorology_dt_seconds([0, 3, 6, 9]) == pytest.approx(10800.0)
    with pytest.raises(ValueError, match="at least two"):
        T.meteorology_dt_seconds([0])
    with pytest.raises(ValueError, match="non-uniform"):
        T.meteorology_dt_seconds([0, 3, 7])


def test_build_namelist_is_deterministic_single_run() -> None:
    nml = T.build_namelist(
        T.NamelistParams(
            cellsize=30.0,
            xllcorner=500000.0,
            yllcorner=4290000.0,
            a_srs="EPSG:32610",
            simulation_tstop=86400.0,
            dt_meteorology=10800.0,
            num_meteorology_times=9,
            path_to_gdal="./gdalbin",
            scratch_dir="./inp/",
            inputs_dir="./inp/",
            outputs_dir="./out",
        )
    )
    for token in (
        "NUM_ENSEMBLE_MEMBERS   = 1",
        "RANDOMIZE_RANDOM_SEED            = .FALSE.",
        "WIND_FLUCTUATIONS                = .FALSE.",
        "ENABLE_SPOTTING = .FALSE.",
        "NUM_RASTERS_TO_PERTURB = 0",
        "USE_BSQ_XML_HEADER             = .FALSE.",
        "DUMP_TIME_OF_ARRIVAL         = .TRUE.",
        "CONVERT_TO_GEOTIFF            = .TRUE.",
        "DEAD_MC_IN_PERCENT             = .TRUE.",
        "SIMULATION_TSTOP              = 86400.0",
        "NUM_METEOROLOGY_TIMES  = 9",
    ):
        assert token in nml, token


def test_build_namelist_rejects_too_few_met_times() -> None:
    with pytest.raises(ValueError, match="num_meteorology_times"):
        T.build_namelist(
            T.NamelistParams(
                cellsize=30.0,
                xllcorner=0.0,
                yllcorner=0.0,
                a_srs="EPSG:32610",
                simulation_tstop=3600.0,
                dt_meteorology=10800.0,
                num_meteorology_times=1,
                path_to_gdal="./g",
                scratch_dir="./inp/",
                inputs_dir="./inp/",
                outputs_dir="./out",
            )
        )


def test_envi_roundtrip_bsq(tmp_path: Path) -> None:
    """The wrapper writes ENVI BSQ with rasterio; confirm it round-trips exactly."""
    crs = CRS.from_epsg(32610)
    transform = Affine(30.0, 0, 500000.0, 0, -30.0, 4300000.0)
    data = np.arange(3 * 4 * 5, dtype=np.float32).reshape(3, 4, 5)
    path = tmp_path / "stack.bsq"
    with rasterio.open(
        path,
        "w",
        driver="ENVI",
        width=5,
        height=4,
        count=3,
        dtype="float32",
        crs=crs,
        transform=transform,
        nodata=-9999.0,
        interleave="bsq",
    ) as dst:
        dst.write(data)
    assert (tmp_path / "stack.hdr").is_file()
    with rasterio.open(path) as src:
        assert src.count == 3
        assert src.crs == crs
        assert src.transform.almost_equals(transform)
        np.testing.assert_array_equal(src.read(), data)


def test_time_of_arrival_conversion_against_synthetic_output(tmp_path: Path) -> None:
    """Simulate an ELMFIRE time_of_arrival raster (seconds, -9999 unreached)."""
    crs = CRS.from_epsg(32610)
    transform = Affine(30.0, 0, 500000.0, 0, -30.0, 4300000.0)
    toa = np.array([[-9999.0, 0.0, 3600.0], [7200.0, -9999.0, 1800.0]], dtype=np.float32)
    path = tmp_path / "time_of_arrival_0000001_0007200.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=3,
        height=2,
        count=1,
        dtype="float32",
        crs=crs,
        transform=transform,
        nodata=-9999.0,
    ) as dst:
        dst.write(toa[None])
    with rasterio.open(path) as src:
        arr = src.read(1)
        nodata = src.nodata
    hours = T.time_of_arrival_seconds_to_hours(arr, float(nodata))
    assert hours.dtype == np.float32
    assert np.isnan(hours[0, 0]) and np.isnan(hours[1, 1])  # unreached -> NaN
    assert hours[0, 1] == pytest.approx(0.0)  # ignition at t=0
    assert hours[0, 2] == pytest.approx(1.0)  # 3600 s -> 1 h
    assert hours[1, 0] == pytest.approx(2.0)  # 7200 s -> 2 h


def test_time_of_arrival_treats_negative_sentinel_as_unreached() -> None:
    arr = np.array([[-1.0, 3600.0]], np.float32)  # -1 is ELMFIRE's init sentinel
    hours = T.time_of_arrival_seconds_to_hours(arr, nodata=-9999.0)
    assert np.isnan(hours[0, 0])
    assert hours[0, 1] == pytest.approx(1.0)
