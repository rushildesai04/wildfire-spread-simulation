"""Offline unit tests for the pure FARSITE input-translation helpers.

These run in the MAIN environment (no FARSITE binary needed). ``translate.py`` lives next to
the wrapper in simulators/farsite/ and must stay importable without any wildfire/FARSITE
dependency. It is loaded here under a unique module name so it never collides with the
identically named simulators/pyretechnics/translate.py in the same pytest session.

The LCP assertions encode the binary format verified against the command-line FARSITE source
(github.com/mbedward/farsite): a 7316-byte packed header read field-by-field by
``Farsite5::ReadHeader``, then interleaved int16 cells, 8 shorts per cell with CrownFuels
present / GroundFuels absent.
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
_TRANSLATE_PATH = REPO / "simulators" / "farsite" / "translate.py"

if not _TRANSLATE_PATH.is_file():  # pragma: no cover - defensive
    pytest.skip("simulators/farsite/translate.py not found", allow_module_level=True)

_spec = importlib.util.spec_from_file_location("farsite_translate", _TRANSLATE_PATH)
assert _spec is not None and _spec.loader is not None
tr = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = tr  # dataclasses introspects sys.modules for the module
_spec.loader.exec_module(tr)


# --------------------------------------------------------------------------- scalar conv.


def test_kelvin_to_fahrenheit() -> None:
    assert tr.kelvin_to_fahrenheit(273.15) == pytest.approx(32.0)
    assert tr.kelvin_to_fahrenheit(303.15) == pytest.approx(86.0)


def test_wind_mps_10m_to_mph_20ft() -> None:
    # 10 m/s -> mph then reduced 10 m -> 20 ft by dividing by 1.15 (FARSITE's own factor).
    expected = 10.0 * 2.2369362920544 / 1.15
    assert tr.wind_mps_10m_to_mph_20ft(10.0) == pytest.approx(expected)
    assert tr.wind_mps_10m_to_mph_20ft(0.0) == pytest.approx(0.0)


def test_clamp_rh() -> None:
    assert tr.clamp_rh(120.0) == 99.0
    assert tr.clamp_rh(0.0) == 1.0
    assert tr.clamp_rh(37.0) == 37.0


def test_dead_100hr_from_gridmet() -> None:
    assert tr.dead_100hr_from_gridmet(11.4, fallback=8) == 11
    assert tr.dead_100hr_from_gridmet(None, fallback=8) == 8
    assert tr.dead_100hr_from_gridmet(float("nan"), fallback=8) == 8
    assert tr.dead_100hr_from_gridmet(0.0, fallback=8) == 8
    assert tr.dead_100hr_from_gridmet(0.2, fallback=8) == 1  # strictly positive, rounds up to 1


def test_arrival_minutes_to_hours() -> None:
    minutes = np.array([[0.0, 60.0, 180.0, -9999.0, -1.0]], dtype=np.float64)
    out = tr.arrival_minutes_to_hours(minutes, nodata=-9999.0)
    assert out.dtype == np.float32
    assert out[0, 0] == pytest.approx(0.0)  # ignition
    assert out[0, 1] == pytest.approx(1.0)
    assert out[0, 2] == pytest.approx(3.0)
    assert np.isnan(out[0, 3])  # nodata
    assert np.isnan(out[0, 4])  # negative -> not reached


# --------------------------------------------------------------------------- moisture / RAWS


def test_fuel_moisture_block_is_single_default_model_all_positive() -> None:
    scenario = tr.MoistureScenario()
    block = tr.format_fuel_moisture_block(scenario, dead_100hr=12)
    lines = [ln for ln in block.strip().splitlines()]
    assert lines[0] == "FUEL_MOISTURES_DATA: 1"
    model, t1, t10, t100, lh, lw = (int(x) for x in lines[1].split())
    assert model == 0  # default model applied to all fuel models
    assert t100 == 12  # gridMET 100-h value
    assert all(v > 0 for v in (t1, t10, t100, lh, lw))  # FARSITE rejects <= 0


def test_fuel_moisture_block_clamps_nonpositive_100hr() -> None:
    block = tr.format_fuel_moisture_block(tr.MoistureScenario(), dead_100hr=0)
    t100 = int(block.strip().splitlines()[1].split()[3])
    assert t100 >= 1


def test_raws_record_line_and_conversions() -> None:
    rec = tr.build_raws_record(
        dt.datetime(2021, 8, 29, 3, 0, tzinfo=dt.UTC),
        t2m_k=303.15,
        rh2m_pct=20.0,
        wind_speed_mps=5.0,
        wind_from_direction_deg=270.0,
        precip_mm=2.54,
        cloud_pct=25.0,
    )
    toks = rec.to_line().split()
    assert toks[:4] == ["2021", "8", "29", "0300"]
    assert toks[4] == "86"  # 303.15 K -> 86 F
    assert toks[5] == "20"  # RH
    assert toks[6] == "0.10"  # 2.54 mm -> 0.10 in
    assert toks[8] == "270"  # wind direction unchanged (azimuth from which it blows)


def test_raws_block_elevation_feet_and_english_units() -> None:
    rec = tr.build_raws_record(
        dt.datetime(2021, 8, 29, 0, 0, tzinfo=dt.UTC),
        t2m_k=300.0,
        rh2m_pct=30.0,
        wind_speed_mps=3.0,
        wind_from_direction_deg=180.0,
        precip_mm=0.0,
        cloud_pct=0.0,
    )
    block = tr.format_raws_block([rec], elevation_m=1000.0, cloud_default=25)
    assert "RAWS_UNITS: English" in block
    assert "RAWS_ELEVATION: 3281" in block  # 1000 m -> 3281 ft
    assert "RAWS: 1" in block


# --------------------------------------------------------------------------- input / command


def test_build_input_file_keywords_and_window() -> None:
    clock = tr.plan_clock(dt.datetime(2021, 8, 29, 0, 0, tzinfo=dt.UTC), horizon_h=24.0)
    raws = (
        "RAWS_ELEVATION: 100\nRAWS_UNITS: English\n\nRAWS: 1\n2021 8 29 0000 80 20 0.00 5 180 25\n"
    )
    text = tr.build_input_file(
        clock=clock,
        cellsize_m=30.0,
        moisture_block="FUEL_MOISTURES_DATA: 1\n0 6 7 8 60 90\n",
        raws_block=raws,
        foliar_moisture=100,
    )
    assert "FARSITE_START_TIME: 08 29 0000" in text
    assert "FARSITE_END_TIME: 08 30 0000" in text  # +24 h crosses midnight
    assert "FARSITE_DISTANCE_RES: 30.0" in text
    assert "FARSITE_PERIMETER_RES: 60.0" in text
    assert "FOLIAR_MOISTURE_CONTENT: 100" in text
    assert "CROWN_FIRE_METHOD: Finney" in text


def test_build_command_file_layout_and_space_rejection() -> None:
    line = tr.build_command_file("/a/x.lcp", "/a/x.input", "/a/ign.shp", "/a/out", out_type=1)
    assert line.strip().split() == ["/a/x.lcp", "/a/x.input", "/a/ign.shp", "0", "/a/out", "1"]
    with pytest.raises(ValueError, match="must not contain spaces"):
        tr.build_command_file("/a b/x.lcp", "/a/x.input", "/a/ign.shp", "/a/out")


# --------------------------------------------------------------------------- LCP binary


def _sample_inputs(h: int, w: int) -> tr.LcpInputs:
    return tr.LcpInputs(
        elevation_m=np.full((h, w), 1500.0, np.float64),
        slope_deg=np.full((h, w), 12.0, np.float64),
        aspect_deg=np.full((h, w), 180.0, np.float64),
        fuel_model=np.full((h, w), 102, np.int32),
        canopy_cover_pct=np.full((h, w), 40.0, np.float64),
        canopy_height_m=np.full((h, w), 8.0, np.float64),
        canopy_base_height_m=np.full((h, w), 1.5, np.float64),
        canopy_bulk_density_kgm3=np.full((h, w), 0.12, np.float64),
    )


def test_lcp_header_is_exactly_7316_bytes_at_documented_offsets(tmp_path: Path) -> None:
    h, w = 6, 5
    inp = _sample_inputs(h, w)
    path = tmp_path / "a.lcp"
    facts = tr.write_lcp(str(path), inp, west=750000.0, north=4290000.0, cellsize=30.0, latitude=39)
    assert facts["header_bytes"] == 7316
    raw = path.read_bytes()
    # numeast/numnorth sit at byte offset 4164 (3 int32 + 4 double + 10 themes * 412 bytes).
    numeast, numnorth = struct.unpack_from("<ii", raw, 4164)
    assert (numeast, numnorth) == (w, h)
    # Total file = header + numeast*numnorth*8 int16 cells.
    assert len(raw) == 7316 + w * h * tr.NUMVALS * 2


def test_lcp_header_roundtrip_fields_and_units(tmp_path: Path) -> None:
    h, w = 4, 7
    path = tmp_path / "b.lcp"
    tr.write_lcp(
        str(path), _sample_inputs(h, w), west=750000.0, north=4290000.0, cellsize=30.0, latitude=39
    )
    hdr = tr.read_lcp_header(str(path))
    assert hdr.crown_fuels == 21 and hdr.ground_fuels == 20
    assert hdr.latitude == 39
    assert (hdr.numeast, hdr.numnorth) == (w, h)
    assert hdr.west_utm == pytest.approx(750000.0)
    assert hdr.east_utm == pytest.approx(750000.0 + w * 30.0)
    assert hdr.north_utm == pytest.approx(4290000.0)
    assert hdr.south_utm == pytest.approx(4290000.0 - h * 30.0)
    assert hdr.grid_units == 0
    assert hdr.x_res == pytest.approx(30.0) and hdr.y_res == pytest.approx(30.0)
    # Unit codes: EUnits SUnits AUnits FOptions CUnits HUnits BUnits PUnits DUnits WOptions.
    assert hdr.unit_codes == (0, 0, 2, 0, 1, 1, 1, 1, 0, 0)
    assert hdr.fuel_cats == [102]  # single burnable model listed; duff/woody num == 0


def test_lcp_cells_roundtrip_unit_encoding(tmp_path: Path) -> None:
    h, w = 3, 3
    path = tmp_path / "c.lcp"
    tr.write_lcp(
        str(path), _sample_inputs(h, w), west=0.0, north=3000.0, cellsize=30.0, latitude=39
    )
    cells = tr.read_lcp_cells(str(path))
    assert cells["elev"][0, 0] == 1500  # metres, unscaled
    assert cells["slope"][0, 0] == 12  # degrees
    assert cells["aspect"][0, 0] == 180  # azimuth degrees
    assert cells["fuel"][0, 0] == 102
    assert cells["cover"][0, 0] == 40  # percent
    assert cells["height"][0, 0] == 80  # 8.0 m * 10
    assert cells["base"][0, 0] == 15  # 1.5 m * 10
    assert cells["density"][0, 0] == 12  # 0.12 kg/m^3 * 100


def test_lcp_fuel_nodata_and_invalid_become_nonburnable(tmp_path: Path) -> None:
    h, w = 2, 2
    inp = _sample_inputs(h, w)
    fuel = np.array([[102, 103], [np.nan, 102]], dtype=np.float64)
    inp = tr.LcpInputs(
        elevation_m=inp.elevation_m,
        slope_deg=inp.slope_deg,
        aspect_deg=inp.aspect_deg,
        fuel_model=fuel,
        canopy_cover_pct=inp.canopy_cover_pct,
        canopy_height_m=inp.canopy_height_m,
        canopy_base_height_m=inp.canopy_base_height_m,
        canopy_bulk_density_kgm3=inp.canopy_bulk_density_kgm3,
    )
    path = tmp_path / "d.lcp"
    tr.write_lcp(str(path), inp, west=0.0, north=60.0, cellsize=30.0, latitude=39)
    cells = tr.read_lcp_cells(str(path))
    assert cells["fuel"][1, 0] == tr.NONBURNABLE_FUEL_MODEL  # NaN -> NB
    assert cells["fuel"][0, 0] == 102


def test_lcp_north_up_row_order(tmp_path: Path) -> None:
    """Row 0 of the input arrays must be the northmost LCP row (no vertical flip)."""
    h, w = 3, 2
    inp = _sample_inputs(h, w)
    elev = np.array([[100.0, 100.0], [200.0, 200.0], [300.0, 300.0]], dtype=np.float64)
    inp = tr.LcpInputs(
        elevation_m=elev,
        slope_deg=inp.slope_deg,
        aspect_deg=inp.aspect_deg,
        fuel_model=inp.fuel_model,
        canopy_cover_pct=inp.canopy_cover_pct,
        canopy_height_m=inp.canopy_height_m,
        canopy_base_height_m=inp.canopy_base_height_m,
        canopy_bulk_density_kgm3=inp.canopy_bulk_density_kgm3,
    )
    path = tmp_path / "e.lcp"
    tr.write_lcp(str(path), inp, west=0.0, north=90.0, cellsize=30.0, latitude=39)
    cells = tr.read_lcp_cells(str(path))
    assert list(cells["elev"][:, 0]) == [100, 200, 300]  # row 0 stays first (north)


# --------------------------------------------------------------------------- shapefile


def test_polygon_shapefile_headers(tmp_path: Path) -> None:
    base = tmp_path / "ign"
    square = [(0.0, 0.0), (0.0, 30.0), (30.0, 30.0), (30.0, 0.0)]
    tr.write_polygon_shapefile(str(base), [square])
    for ext in (".shp", ".shx", ".dbf"):
        assert (tmp_path / f"ign{ext}").is_file()
    shp = (tmp_path / "ign.shp").read_bytes()
    assert struct.unpack_from(">i", shp, 0)[0] == 9994  # shapefile magic
    assert struct.unpack_from("<i", shp, 32)[0] == 5  # polygon shape type
    # Declared file length (16-bit words) matches the actual file size.
    assert struct.unpack_from(">i", shp, 24)[0] * 2 == len(shp)
    # First record shape type is polygon.
    assert struct.unpack_from("<i", shp, 100 + 8)[0] == 5
    dbf = (tmp_path / "ign.dbf").read_bytes()
    assert struct.unpack_from("<I", dbf, 4)[0] == 1  # one record


def test_polygon_shapefile_orients_exterior_clockwise(tmp_path: Path) -> None:
    base = tmp_path / "ccw"
    # Counter-clockwise ring: the writer must flip it clockwise (shapefile spec).
    ccw = [(0.0, 0.0), (30.0, 0.0), (30.0, 30.0), (0.0, 30.0)]
    tr.write_polygon_shapefile(str(base), [ccw])
    shp = (tmp_path / "ccw.shp").read_bytes()
    n_points = struct.unpack_from("<i", shp, 100 + 8 + 4 + 32 + 4)[0]
    pts_off = 100 + 8 + 4 + 32 + 4 + 4 + 4
    ring = [struct.unpack_from("<2d", shp, pts_off + 16 * i) for i in range(n_points)]
    area2 = sum(
        ring[i][0] * ring[(i + 1) % n_points][1] - ring[(i + 1) % n_points][0] * ring[i][1]
        for i in range(n_points)
    )
    assert area2 < 0  # negative signed area == clockwise


# --------------------------------------------------------------------------- arrival ASC


def test_parse_arrival_asc_roundtrip(tmp_path: Path) -> None:
    asc = tmp_path / "out_ArrivalTime.asc"
    asc.write_text(
        "NCOLS 3\nNROWS 2\nXLLCORNER 750000.0\nYLLCORNER 4289940.0\n"
        "CELLSIZE 30.0\nNODATA_VALUE -9999.0\n"
        "0.0 60.0 -9999.0\n120.0 -9999.0 180.0\n"
    )
    grid = tr.parse_arrival_asc(str(asc))
    assert (grid.ncols, grid.nrows) == (3, 2)
    assert grid.cellsize == pytest.approx(30.0)
    assert grid.nodata == pytest.approx(-9999.0)
    assert grid.minutes.shape == (2, 3)
    hours = tr.arrival_minutes_to_hours(grid.minutes, grid.nodata)
    assert hours[0, 0] == pytest.approx(0.0)
    assert hours[0, 1] == pytest.approx(1.0)
    assert np.isnan(hours[0, 2])
    assert hours[1, 0] == pytest.approx(2.0)
