"""HRRR provider: idx parsing, cycle selection + leakage, range/message resolution, wind
rotation, and an offline end-to-end build driven by an httpx.MockTransport.

The ``.grib2`` messages served offline are tiny Lambert-conformal GeoTIFFs rather than real
GRIB (rasterio's GRIB driver is read-only). The provider's reader seam (``rasterio.open`` on
the cached bytes) is identical for both: GDAL identifies the format from the bytes, not the
file name, so the real fetch -> idx -> HTTP Range -> clip -> rotate -> align path is exercised.
"""

from __future__ import annotations

import math
import re
import struct
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import numpy as np
import pytest
from pyproj import Transformer
from rasterio.crs import CRS as RioCRS
from rasterio.io import MemoryFile
from rasterio.transform import Affine

from wildfire.core.grid import GridSpec
from wildfire.core.paths import DataPaths
from wildfire.core.scene import SceneSpec, WildfireScene
from wildfire.core.temporal import TemporalKind, check_input_layer
from wildfire.data.cache import RawCache
from wildfire.data.http import HttpClient
from wildfire.data.providers.base import LayerRequest
from wildfire.data.providers.hrrr import (
    HRRR_CONE,
    HRRR_LOV_DEG,
    HrrrAws,
    HrrrFormatError,
    cycle_horizon_h,
    find_message,
    parse_idx,
    plan_leads,
    rotate_to_earth_relative,
    select_cycle,
    wind_from_direction,
)

LCC_PROJ4 = (
    "+proj=lcc +lat_1=38.5 +lat_2=38.5 +lat_0=38.5 +lon_0=-97.5 "
    "+x_0=0 +y_0=0 +R=6371229 +units=m +no_defs"
)
BBOX = (-120.16, 38.74, -120.14, 38.76)


# --------------------------------------------------------------------- idx parsing
GOOD_IDX = (
    "1:0:d=2021082804:GUST:surface:2 hour fcst:\n"
    "2:100:d=2021082804:UGRD:10 m above ground:2 hour fcst:\n"
    "3:250:d=2021082804:VGRD:10 m above ground:2 hour fcst:\n"
    "4:400:d=2021082804:var discipline=0 center=7 parmcat=16 parm=201:surface:2 hour fcst:\n"
    "5:550:d=2021082804:TMP:2 m above ground:2 hour fcst:\n"
    "6:900:d=2021082804:APCP:surface:1-2 hour acc fcst:\n"
)


def test_parse_idx_computes_byte_ranges() -> None:
    entries = parse_idx(GOOD_IDX)
    assert len(entries) == 6
    # end = next message's offset - 1; the last message is open-ended (None).
    assert (entries[0].offset, entries[0].end) == (0, 99)
    assert (entries[1].offset, entries[1].end) == (100, 249)
    assert entries[-1].offset == 900 and entries[-1].end is None
    # free-text local-table variables are kept, not rejected (we only match by equality).
    assert entries[3].element.startswith("var discipline")


@pytest.mark.parametrize(
    "body",
    [
        "",  # empty
        "1:not_a_number:d=2021082804:TMP:2 m above ground:2 hour fcst:\n",  # non-int offset
        "1:0:d=x:TMP:2 m above ground:2 hour fcst:\n"
        "2:0:d=x:RH:2 m above ground:2 hour fcst:\n",  # non-increasing offset
        "1:100:d=x:TMP:2 m above ground:2 hour fcst:\n"
        "2:50:d=x:RH:2 m above ground:2 hour fcst:\n",  # decreasing offset
        "1:0:d=2021082804:TMP\n",  # too few fields
        "1:0:d=2021082804:TMP:2 m above ground::\n",  # empty forecast field
    ],
)
def test_parse_idx_rejects_hostile(body: str) -> None:
    with pytest.raises(HrrrFormatError):
        parse_idx(body)


def test_parse_idx_offset_past_file_size_rejected() -> None:
    with pytest.raises(HrrrFormatError):
        parse_idx("1:5000:d=x:TMP:2 m above ground:2 hour fcst:\n", file_size=100)


# -------------------------------------------------------- cycle selection + leakage
AS_OF = datetime(2021, 8, 28, 6, 0, tzinfo=UTC)


def test_cycle_horizon_rule() -> None:
    assert cycle_horizon_h(datetime(2021, 8, 28, 0, tzinfo=UTC)) == 48
    assert cycle_horizon_h(datetime(2021, 8, 28, 6, tzinfo=UTC)) == 48
    assert cycle_horizon_h(datetime(2021, 8, 28, 4, tzinfo=UTC)) == 18


def test_select_cycle_latency_boundary_and_no_future_cycle() -> None:
    # latency 2 h: the newest usable cycle is as_of - 2 h = 04Z (never 05Z/06Z).
    c = select_cycle(AS_OF, latency_h=2.0, max_lead_h=3)
    assert c == datetime(2021, 8, 28, 4, tzinfo=UTC)
    assert c + timedelta(hours=2.0) <= AS_OF  # available by as_of
    assert c < AS_OF  # a cycle issued after as_of is never chosen


def test_select_cycle_steps_back_to_synoptic_for_long_horizon() -> None:
    # 24 h horizon needs f48: the 04Z (f18) cycle cannot reach it, so step back to 00Z.
    c = select_cycle(AS_OF, latency_h=2.0, max_lead_h=24)
    assert c == datetime(2021, 8, 28, 0, tzinfo=UTC)
    assert cycle_horizon_h(c) == 48


def test_select_cycle_zero_latency_allows_cycle_equal_as_of() -> None:
    c = select_cycle(AS_OF, latency_h=0.0, max_lead_h=1)
    assert c == AS_OF  # equal is allowed (not "after"); as_of is 06Z, an f48 cycle


def test_select_cycle_raises_when_horizon_too_long() -> None:
    from wildfire.data.providers.base import LayerUnavailable

    with pytest.raises(LayerUnavailable):
        select_cycle(AS_OF, latency_h=2.0, max_lead_h=48)  # 48 + lead_min > 48 for any cycle


def test_select_cycle_rejects_subhour_as_of() -> None:
    with pytest.raises(ValueError, match="on-the-hour"):
        select_cycle(datetime(2021, 8, 28, 6, 30, tzinfo=UTC), latency_h=2.0, max_lead_h=3)


def test_plan_leads_offsets_and_cycle_leads() -> None:
    cycle = datetime(2021, 8, 28, 0, tzinfo=UTC)  # lead_min = 6 h to as_of
    leads = plan_leads(AS_OF, cycle, step_h=3, max_lead_h=24)
    assert [lead.offset_h for lead in leads] == list(range(0, 25, 3))
    assert [lead.cycle_lead_h for lead in leads] == [6, 9, 12, 15, 18, 21, 24, 27, 30]
    assert all(1 <= lead.cycle_lead_h <= cycle_horizon_h(cycle) for lead in leads)


def test_plan_leads_drops_analysis_hour() -> None:
    # cycle == as_of => offset 0 maps to forecast hour 0 (analysis), which is dropped.
    leads = plan_leads(AS_OF, AS_OF, step_h=3, max_lead_h=6)
    assert [lead.cycle_lead_h for lead in leads] == [3, 6]


# ----------------------------------------------------------- message / range resolution
def test_find_message_descriptors() -> None:
    entries = parse_idx(GOOD_IDX)
    assert find_message(entries, "UGRD", 2).offset == 100
    assert find_message(entries, "TMP", 2).offset == 550
    # APCP uses the 1-hour accumulation bucket "{L-1}-{L} hour acc fcst".
    assert find_message(entries, "APCP", 2).fcst == "1-2 hour acc fcst"


def test_find_message_missing_raises() -> None:
    from wildfire.data.providers.base import LayerUnavailable

    with pytest.raises(LayerUnavailable):
        find_message(parse_idx(GOOD_IDX), "RH", 2)  # not in this idx


# --------------------------------------------------------------------- wind rotation
def test_rotate_hand_computed_case() -> None:
    # lon - LoV = 20 deg, (u,v) = (3,4). Hand values from the NCEP LCC rotation formula.
    lon = np.array([[HRRR_LOV_DEG + 20.0]])
    u = np.array([[3.0]])
    v = np.array([[4.0]])
    ue, ve = rotate_to_earth_relative(u, v, lon)
    assert ue[0, 0] == pytest.approx(3.7918204, abs=1e-5)
    assert ve[0, 0] == pytest.approx(3.2591560, abs=1e-5)
    # rotation preserves magnitude
    assert math.hypot(ue[0, 0], ve[0, 0]) == pytest.approx(5.0, abs=1e-9)


def test_rotate_sign_against_reference_formula() -> None:
    rng = np.random.default_rng(0)
    lon = rng.uniform(-125, -70, size=(4, 4))
    u = rng.uniform(-20, 20, size=(4, 4))
    v = rng.uniform(-20, 20, size=(4, 4))
    ue, ve = rotate_to_earth_relative(u, v, lon)
    angle = HRRR_CONE * np.radians(lon - HRRR_LOV_DEG)
    assert np.allclose(ue, np.cos(angle) * u + np.sin(angle) * v)
    assert np.allclose(ve, -np.sin(angle) * u + np.cos(angle) * v)
    assert np.allclose(np.hypot(ue, ve), np.hypot(u, v))  # magnitude preserved


def test_rotate_no_rotation_on_central_meridian() -> None:
    lon = np.array([[HRRR_LOV_DEG]])
    ue, ve = rotate_to_earth_relative(np.array([[7.0]]), np.array([[-2.0]]), lon)
    assert ue[0, 0] == pytest.approx(7.0) and ve[0, 0] == pytest.approx(-2.0)


def test_wind_from_direction_cardinals() -> None:
    wdir = wind_from_direction
    assert wdir(np.array([1.0]), np.array([0.0]))[0] == pytest.approx(270.0)  # blows E, from W
    assert wdir(np.array([0.0]), np.array([1.0]))[0] == pytest.approx(180.0)  # blows N, from S
    assert wdir(np.array([-1.0]), np.array([0.0]))[0] == pytest.approx(90.0)  # blows W, from E


# ----------------------------------------------------------------- offline end-to-end
def _lcc_tiff_bytes(value: float) -> bytes:
    """An 8x8, 3 km Lambert-conformal GeoTIFF of a constant value covering the scene."""
    tf = Transformer.from_crs("EPSG:4326", LCC_PROJ4, always_xy=True)
    cx, cy = tf.transform((BBOX[0] + BBOX[2]) / 2.0, (BBOX[1] + BBOX[3]) / 2.0)
    res = 3000.0
    transform = Affine(res, 0.0, cx - 4 * res, 0.0, -res, cy + 4 * res)
    arr = np.full((1, 8, 8), value, dtype=np.float32)
    with MemoryFile() as mem:
        with mem.open(
            driver="GTiff",
            width=8,
            height=8,
            count=1,
            dtype="float32",
            crs=RioCRS.from_proj4(LCC_PROJ4),
            transform=transform,
        ) as ds:
            ds.write(arr)
        return mem.read()


# Grid-relative constants; TMP varies with forecast hour so leads are distinguishable.
def _tiff_for(element: str, ff: int) -> bytes:
    return {
        "UGRD": lambda: _lcc_tiff_bytes(5.0),
        "VGRD": lambda: _lcc_tiff_bytes(0.0),
        "TMP": lambda: _lcc_tiff_bytes(290.0 + ff),
        "APCP": lambda: _lcc_tiff_bytes(2.0),
    }[element]()


_ELEMENTS = (
    ("UGRD", "10 m above ground", "inst"),
    ("VGRD", "10 m above ground", "inst"),
    ("TMP", "2 m above ground", "inst"),
    ("APCP", "surface", "acc"),
)


def _build_file(ff: int) -> tuple[str, bytes]:
    """Return (idx_text, concatenated-message blob) for forecast hour ``ff``."""
    blob = b""
    lines: list[str] = []
    for n, (element, level, kind) in enumerate(_ELEMENTS, start=1):
        payload = _tiff_for(element, ff)
        fcst = f"{ff - 1}-{ff} hour acc fcst" if kind == "acc" else f"{ff} hour fcst"
        lines.append(f"{n}:{len(blob)}:d=2021082804:{element}:{level}:{fcst}:")
        blob += payload
    return "\n".join(lines) + "\n", blob


def _handler(request: httpx.Request) -> httpx.Response:
    url = str(request.url)
    m = re.search(r"wrfsfcf(\d+)\.grib2", url)
    assert m is not None, url
    ff = int(m.group(1))
    idx_text, blob = _build_file(ff)
    if request.method == "HEAD":
        return httpx.Response(200, headers={"Last-Modified": "Sat, 28 Aug 2021 04:54:00 GMT"})
    if url.endswith(".idx"):
        return httpx.Response(200, text=idx_text)
    rng = request.headers.get("range", "")
    mr = re.match(r"bytes=(\d+)-(\d*)", rng)
    assert mr is not None, rng
    start = int(mr.group(1))
    end = int(mr.group(2)) if mr.group(2) else len(blob) - 1
    return httpx.Response(206, content=blob[start : end + 1])


def _spec() -> SceneSpec:
    return SceneSpec(
        scene_id="hrrr_unit",
        fire_id="f",
        as_of=AS_OF,
        grid=GridSpec.from_bbox(BBOX, "EPSG:32610", 90),
        target_horizons_h=(3.0,),
    )


def _ingest(tmp_path: Path, **params: object) -> list:
    http = HttpClient(transport=httpx.MockTransport(_handler))
    p = HrrrAws(RawCache(DataPaths(tmp_path / "data")), http)
    req = LayerRequest(
        name="weather",
        spec=_spec(),
        params={"variables": ["UGRD", "VGRD", "TMP", "APCP"], "max_lead_hours": 3, **params},
        config_dir=tmp_path,
    )
    return p.ingest(req)


def test_end_to_end_build(tmp_path: Path) -> None:
    layers = _ingest(tmp_path)
    assert len(layers) == 1
    layer = layers[0]
    names = {b.name for b in layer.meta.bands}
    # offsets 0 and 3 (cycle 04Z, forecast hours f02 and f05)
    assert {
        "u10_f00",
        "v10_f00",
        "t2m_f00",
        "apcp_f00",
        "wind_speed_f00",
        "wind_from_direction_f00",
        "t2m_f03",
        "wind_speed_f03",
    } <= names

    # Winds were grid-relative (u=5, v=0); magnitude is preserved by the rotation...
    spd = layer.band("wind_speed_f00")
    assert float(np.nanmin(spd)) == pytest.approx(5.0, abs=1e-3)
    # ...but u/v are rotated to earth-relative, so u10 != the grid-relative 5.0.
    u10 = layer.band("u10_f00")
    v10 = layer.band("v10_f00")
    assert float(np.nanmean(u10)) == pytest.approx(4.85, abs=0.05)
    assert float(np.nanmean(v10)) == pytest.approx(1.22, abs=0.05)
    assert abs(float(np.nanmean(u10)) - 5.0) > 0.05

    # TMP kept in kelvin; f00 uses forecast hour f02 (290+2), f03 uses f05 (290+5).
    assert float(np.nanmean(layer.band("t2m_f00"))) == pytest.approx(292.0, abs=1e-2)
    assert float(np.nanmean(layer.band("t2m_f03"))) == pytest.approx(295.0, abs=1e-2)
    assert float(np.nanmean(layer.band("apcp_f00"))) == pytest.approx(2.0, abs=1e-2)


def test_temporal_is_forecast_and_admissible(tmp_path: Path) -> None:
    layer = _ingest(tmp_path)[0]
    t = layer.meta.temporal
    assert t.kind is TemporalKind.FORECAST
    assert t.issued_at == datetime(2021, 8, 28, 4, tzinfo=UTC)
    assert t.available_at == datetime(2021, 8, 28, 6, tzinfo=UTC) == AS_OF
    assert t.valid_start == AS_OF and t.valid_end == AS_OF + timedelta(hours=3)
    # passes the scene leakage gate at as_of (no exemptions needed)
    assert check_input_layer("weather", t, AS_OF, _spec().temporal_policy) == []
    # and a full scene accepts it as an input layer
    scene = WildfireScene(spec=_spec(), layers={"weather": layer})
    assert "weather" in scene.inputs().layers


def test_provenance_records_head_evidence_and_quality_flags(tmp_path: Path) -> None:
    layer = _ingest(tmp_path)[0]
    assert "winds_rotated_to_earth_relative" in layer.meta.quality_flags
    assert "coarse_3km_source" in layer.meta.quality_flags
    src0 = layer.meta.provenance.sources[0]
    assert src0.extra["s3_last_modified"] == "Sat, 28 Aug 2021 04:54:00 GMT"
    assert src0.extra["byte_range"].startswith("bytes=")
    ops = {s.operation for s in layer.meta.provenance.steps}
    assert {"select_cycle", "rotate_winds_to_earth_relative", "align"} <= ops


def test_second_ingest_uses_cache(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    _ingest(tmp_path)
    caplog.set_level("INFO")
    _ingest(tmp_path)
    assert sum("cache hit" in r.message for r in caplog.records) >= 1


def test_grib_magic_guard_rejects_non_raster(tmp_path: Path) -> None:
    """A Range response that is neither GRIB nor a raster must not be cached."""

    def bad_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "HEAD":
            return httpx.Response(200, headers={"Last-Modified": "x"})
        if str(request.url).endswith(".idx"):
            return httpx.Response(200, text="1:0:d=x:UGRD:10 m above ground:2 hour fcst:\n")
        return httpx.Response(206, content=b"<html>error</html>")

    http = HttpClient(transport=httpx.MockTransport(bad_handler))
    p = HrrrAws(RawCache(DataPaths(tmp_path / "data")), http)
    req = LayerRequest(
        name="weather",
        spec=_spec(),
        params={"variables": ["UGRD", "VGRD"], "max_lead_hours": 3},
        config_dir=tmp_path,
    )
    with pytest.raises(HrrrFormatError):
        p.ingest(req)
    assert not list((tmp_path / "data").rglob("*.grib2"))


def test_grib2_section_flag_parser_sanity() -> None:
    """Document how the grid-relative wind fact was verified from GRIB2 bytes (GDT 3.30,
    octet 47, bit 0x08). This reproduces the parse used during development on a byte buffer
    shaped like section 3 so the verification method stays in the test record."""
    # minimal section-3 stub: 4-byte length, section number 3, filler to octet 47 = 0x08
    body = bytearray(60)
    struct.pack_into(">I", body, 0, len(body))
    body[4] = 3
    struct.pack_into(">H", body, 12, 30)  # GDT number 30 (Lambert conformal)
    body[46] = 0x08  # octet 47 (1-based): resolution-and-component flags, bit 5 set
    assert body[4] == 3
    assert struct.unpack_from(">H", body, 12)[0] == 30
    assert bool(body[46] & 0x08) is True


def test_soil_moisture_keys_route_to_correct_product_and_level() -> None:
    from wildfire.data.providers.hrrr import HrrrLead, find_message, parse_idx, var_source

    assert var_source("SOILW_10CM") == ("SOILW", "wrfprs")
    assert var_source("TMP") == ("TMP", "wrfsfc")
    lead = HrrrLead(cycle=datetime(2021, 8, 28, 21, tzinfo=UTC), cycle_lead_h=3, offset_h=0)
    assert lead.url_for("wrfprs").endswith("hrrr.20210828/conus/hrrr.t21z.wrfprsf03.grib2")
    assert lead.file_url.endswith("hrrr.t21z.wrfsfcf03.grib2")
    idx = (
        "1:0:d=2021082821:SOILW:0-0 m below ground:3 hour fcst:\n"
        "2:100:d=2021082821:SOILW:0.1-0.1 m below ground:3 hour fcst:\n"
        "3:250:d=2021082821:SOILW:0.3-0.3 m below ground:3 hour fcst:\n"
    )
    e = find_message(parse_idx(idx), "SOILW_10CM", 3)
    assert (e.offset, e.end) == (100, 249)
