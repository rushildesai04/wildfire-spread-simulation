"""Pure bundle -> FARSITE input translation (no FARSITE, no rasterio, no wildfire).

Every unit/convention conversion and every binary file layout the FARSITE wrapper needs
lives here so it can be unit-tested in the main environment (the FARSITE binary itself is a
separately built C++ executable; see install.sh). ``run.py`` adds only the GeoTIFF/ASCII
I/O (rasterio) and the subprocess call on top of these helpers.

All formats below were verified against the command-line FARSITE source actually built by
install.sh (github.com/mbedward/farsite, public domain, pinned commit -- see README.md):

LCP landscape file (``src/Farsite5.cpp::ReadHeader`` + ``src/Farsite5.h`` ``headdata`` +
``src/fsxwenvt2.cpp`` ``LandscapeData::*Convert`` + ``src/fsxlandt.h`` cell structs):

  * Header is 7316 bytes, written FIELD BY FIELD with NO struct padding, native
    little-endian; ``int32`` is 4 bytes, ``double`` 8, ``short`` 2 (ReadHeader reads each
    field with its own ``fread``; ``const size_t headsize = 7316`` in Farsite5.h).
  * Field order (exactly as ReadHeader consumes them):
      CrownFuels(i) GroundFuels(i) latitude(i)
      loeast(d) hieast(d) lonorth(d) hinorth(d)
      then for each of 10 themes  -- elev, slope, aspect, fuel, cover, height, base,
          density, duff, woody --  lo(i) hi(i) num(i) cats[100](i)
      numeast(i) numnorth(i)
      EastUtm(d) WestUtm(d) NorthUtm(d) SouthUtm(d)
      GridUnits(i) XResol(d) YResol(d)
      EUnits SUnits AUnits FOptions CUnits HUnits BUnits PUnits DUnits WOptions (10x short)
      ElevFile..WoodyFile (10x char[256])  Description(char[512])
  * CrownFuels/GroundFuels: 20 = absent, 21 = present. With CrownFuels=21,GroundFuels=20
    each cell is NumVals=8 shorts: elev, slope, aspect, fuel, cover, height, base, density
    (``Farsite5.cpp`` sets NumVals via HaveCrownFuels()/HaveGroundFuels()). Cells are read
    row-major north->south (row 0 = northmost), west->east within a row.
  * Unit codes we emit and why (``fsxwenvt2.cpp``):
      EUnits=0  elevation stored in metres (code: 0=m, 1=feet)
      SUnits=0  slope stored in degrees   (code: 0=deg, 1=percent)
      AUnits=2  aspect stored in degrees AZIMUTH (code 2 == "arcinfo degrees azimuth";
                our aspect is downslope bearing clockwise from grid north == azimuth)
      CUnits=1  canopy cover stored as percent (code 0 would mean 1..4/99 class codes)
      HUnits=1  canopy height stored as metres*10 (HeightConvert divides by 10 always, and
                only divides by 3.28 when units in {2,4}=feet; 1 keeps metric)
      BUnits=1  canopy base height stored as metres*10 (BaseConvert, same rule)
      PUnits=1  canopy bulk density stored as (kg/m^3)*100 (DensityConvert divides by 100
                always, converts lb/ft^3 only for units {2,4})
      FOptions=0 no custom/converted fuel models; the default fuel-conversion table is the
                identity for codes 0..256 with 91..99 mapped to non-burnable
                (``FuelConversions::FuelConversions`` sets Type[i]=i, Type[99..91]<0), so
                Scott & Burgan 40 codes (101..204) pass straight through.

Fuel moisture (inline ``FUEL_MOISTURES_DATA`` block in the .input file;
``icf_input.cpp::FuelMoistData`` reads ``model 1hr 10hr 100hr liveherb livewoody`` per
line; ``Farsite5.cpp::LoadFuelMoist`` applies model 0 to every fuel model -- e_DefFulMod).
All six values must be strictly > 0 (``Farsite5.cpp`` rejects <=0).

Weather/wind (inline ``RAWS`` block; ``icf_input.cpp`` RAWS parser, columns:
``year month day HHMM temp humidity precip windspeed winddir cloudcover``). With
``RAWS_UNITS: English`` FARSITE expects: temperature degF, humidity %, hourly precip
inches, wind speed mph at 20 ft, wind direction degrees the wind blows FROM, cloud cover %.
``RAWS_ELEVATION`` is in feet under English units. We therefore convert HRRR (metric, 10 m)
ourselves and emit English so no ambiguous in-code metric conversion is relied upon.

Ignition (ESRI shapefile, polygon; ``Farsite5.cpp`` reads it via shapelib SHPOpen and
rasterises the polygon interior into ``ignitionGrid`` using plain UTM vertices mapped by
``(x-west)/res`` and ``(north-y)/res``). Only cells with burnable fuel are lit.

Arrival-time output (``<out>_ArrivalTime.asc``; ``fsxwfotp.cpp::WriteFile`` header type 5
writes an ESRI ASCII grid: NCOLS NROWS XLLCORNER YLLCORNER CELLSIZE NODATA_VALUE then the
rows north->south; ``RastMemFile`` writes each value as ``t*60`` so the unit is MINUTES
since FARSITE_START_TIME, ignition cells = 0.0, never-reached cells = -9999.0).
"""

from __future__ import annotations

import datetime as dt
import struct
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

# --------------------------------------------------------------------------- constants

LCP_HEADER_SIZE: int = 7316
LCP_NUM_THEMES: int = 10
LCP_CATS_PER_THEME: int = 100
LCP_FILE_NAME_LEN: int = 256
LCP_DESCRIPTION_LEN: int = 512

CROWN_FUELS_PRESENT: int = 21
GROUND_FUELS_ABSENT: int = 20
NUMVALS: int = 8  # elev, slope, aspect, fuel, cover, height, base, density

# Unit codes emitted into the LCP header (see module docstring for the source lines).
EUNITS_METRES: int = 0
SUNITS_DEGREES: int = 0
AUNITS_AZIMUTH: int = 2
CUNITS_PERCENT: int = 1
HUNITS_METRES_X10: int = 1
BUNITS_METRES_X10: int = 1
PUNITS_KGM3_X100: int = 1
GRIDUNITS_METRIC: int = 0

# Scott & Burgan non-burnable NB1; the default fuel-conversion table maps 91..99 to <0.
NONBURNABLE_FUEL_MODEL: int = 99
LCP_NODATA_SHORT: int = -9999

# English-unit conversion factors for the RAWS stream.
KELVIN_OFFSET: float = 273.15
MPS_TO_MPH: float = 2.2369362920544  # 1 m/s in mph
WIND_10M_TO_20FT: float = 1.15  # FARSITE's own 10 m -> 20 ft reduction divisor (icf_input.cpp)
MM_TO_INCH: float = 1.0 / 25.4
METRES_TO_FEET: float = 3.280839895
MINUTES_PER_HOUR: float = 60.0
ARRIVAL_ASC_NODATA: float = -9999.0


# --------------------------------------------------------------------------- scalar conv.


def kelvin_to_fahrenheit(temp_k: float) -> float:
    return (temp_k - KELVIN_OFFSET) * 9.0 / 5.0 + 32.0


def wind_mps_10m_to_mph_20ft(wind_mps: float) -> float:
    """10 m wind speed (m/s) -> 20 ft wind speed (mph).

    FARSITE drives surface spread with 20 ft wind. Its own RAWS metric path reduces 10 m
    wind to 20 ft by dividing by 1.15 (``icf_input.cpp``: ``0.5402 = (0.62125/1.15)`` kph
    -> 20 ft mph). We replicate that reduction exactly, then convert m/s -> mph.
    """
    return wind_mps * MPS_TO_MPH / WIND_10M_TO_20FT


def clamp_rh(rh_pct: float) -> float:
    """FARSITE caps RH at 99% and needs a positive value."""
    return float(min(99.0, max(1.0, rh_pct)))


# --------------------------------------------------------------------------- moisture


@dataclass(frozen=True)
class MoistureScenario:
    """Dead/live fuel-moisture scenario in FARSITE percent units (all strictly > 0).

    The 1 h, 10 h, live herbaceous and live woody values follow Scott & Burgan (2005),
    RMRS-GTR-153, standardised fuel-moisture scenario **D2 "low dead fuel moisture"** (the
    same scenario the repo's pyretechnics wrapper uses, kept identical for cross-simulator
    comparability). The 100 h dead value is replaced per run by the most-recent gridMET
    fm100 scene field; ``dead_100hr_fallback`` is used only where gridMET is missing.
    gridMET fm1000 is NOT consumed: FARSITE's moisture block has no 1000 h slot (only
    1/10/100 h + live herb + live woody), so fm1000 cannot be passed without inventing a
    mapping. Foliar moisture (``FOLIAR_MOISTURE_CONTENT``) is the standard 100% crown default.
    """

    name: str = "scott_burgan_2005_D2_low_with_gridMET_100hr"
    dead_1hr: int = 6
    dead_10hr: int = 7
    dead_100hr_fallback: int = 8
    live_herbaceous: int = 60
    live_woody: int = 90
    foliar: int = 100
    citation: str = (
        "Scott, J.H. & Burgan, R.E. 2005. Standard Fire Behavior Fuel Models "
        "(RMRS-GTR-153), standardized fuel-moisture scenario D2 (low). Dead 100-h "
        "overridden per run by gridMET fm100 (most recent day). fm1000 unused (no FARSITE "
        "1000-h slot). Foliar moisture: standard 100% crown-fire default."
    )

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "dead_1hr": self.dead_1hr,
            "dead_10hr": self.dead_10hr,
            "dead_100hr_fallback": self.dead_100hr_fallback,
            "live_herbaceous": self.live_herbaceous,
            "live_woody": self.live_woody,
            "foliar": self.foliar,
            "citation": self.citation,
        }


def dead_100hr_from_gridmet(fm100_pct: float | None, fallback: int) -> int:
    """gridMET 100-h dead fuel moisture (%) -> integer percent, strictly > 0.

    FARSITE stores moisture as integer percent and rejects values <= 0.
    """
    if fm100_pct is None or not np.isfinite(fm100_pct) or fm100_pct <= 0.0:
        return int(fallback)
    return max(1, round(fm100_pct))


def format_fuel_moisture_block(scenario: MoistureScenario, dead_100hr: int) -> str:
    """One default entry (model 0) applied to every fuel model by FARSITE."""
    d100 = max(1, int(dead_100hr))
    line = (
        f"0 {scenario.dead_1hr} {scenario.dead_10hr} {d100} "
        f"{scenario.live_herbaceous} {scenario.live_woody}"
    )
    return f"FUEL_MOISTURES_DATA: 1\n{line}\n"


# --------------------------------------------------------------------------- RAWS stream


@dataclass(frozen=True)
class RawsRecord:
    """One hourly RAWS observation in FARSITE English units."""

    when: dt.datetime
    temp_f: float
    rh_pct: float
    precip_in: float
    wind_mph_20ft: float
    wind_dir_deg: float
    cloud_pct: float

    def to_line(self) -> str:
        return (
            f"{self.when.year} {self.when.month} {self.when.day} "
            f"{self.when.hour:02d}{self.when.minute:02d} "
            f"{round(self.temp_f)} {round(self.rh_pct)} {self.precip_in:.2f} "
            f"{round(self.wind_mph_20ft)} {round(self.wind_dir_deg) % 360} "
            f"{round(self.cloud_pct)}"
        )


def build_raws_record(
    when: dt.datetime,
    *,
    t2m_k: float,
    rh2m_pct: float,
    wind_speed_mps: float,
    wind_from_direction_deg: float,
    precip_mm: float,
    cloud_pct: float,
) -> RawsRecord:
    """Convert one HRRR area-mean sample (metric, 10 m) into a FARSITE English RAWS record."""
    return RawsRecord(
        when=when,
        temp_f=kelvin_to_fahrenheit(t2m_k),
        rh_pct=clamp_rh(rh2m_pct),
        precip_in=max(0.0, precip_mm * MM_TO_INCH),
        wind_mph_20ft=max(0.0, wind_mps_10m_to_mph_20ft(wind_speed_mps)),
        wind_dir_deg=wind_from_direction_deg,
        cloud_pct=float(min(100.0, max(0.0, cloud_pct))),
    )


def format_raws_block(records: list[RawsRecord], elevation_m: float, cloud_default: int) -> str:
    """Render the RAWS_ELEVATION / RAWS_UNITS / RAWS blocks (English units)."""
    if not records:
        raise ValueError("RAWS stream must have at least one record")
    elev_ft = round(elevation_m * METRES_TO_FEET)
    lines = [
        f"RAWS_ELEVATION: {elev_ft}",
        "RAWS_UNITS: English",
        "",
        f"RAWS: {len(records)}",
    ]
    lines.extend(r.to_line() for r in records)
    _ = cloud_default
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- input file


@dataclass(frozen=True)
class SimClock:
    """FARSITE simulation window derived from the bundle as_of and horizon."""

    start: dt.datetime
    end: dt.datetime
    timestep_min: int = 60


def plan_clock(as_of: dt.datetime, horizon_h: float, timestep_min: int = 60) -> SimClock:
    if horizon_h <= 0.0:
        raise ValueError("horizon_h must be positive")
    return SimClock(
        start=as_of,
        end=as_of + dt.timedelta(hours=horizon_h),
        timestep_min=timestep_min,
    )


def _mmddhhmm(when: dt.datetime) -> str:
    return f"{when.month:02d} {when.day:02d} {when.hour:02d}{when.minute:02d}"


def build_input_file(
    *,
    clock: SimClock,
    cellsize_m: float,
    moisture_block: str,
    raws_block: str,
    foliar_moisture: int,
    crown_fire_method: str = "Finney",
) -> str:
    """Assemble the FARSITE ASCII inputs file (``*.input``).

    Keyword names and ordering are those parsed by ``icf_input.cpp``. ArrivalTime is written
    unconditionally by the command-line driver (``TestFARSITE.cpp``), so no output-grid
    request keywords are needed.
    """
    dist_res = round(cellsize_m, 3)
    perim_res = round(cellsize_m * 2.0, 3)
    parts = [
        "FARSITE INPUTS FILE VERSION 1.0",
        f"FARSITE_START_TIME: {_mmddhhmm(clock.start)}",
        f"FARSITE_END_TIME: {_mmddhhmm(clock.end)}",
        f"FARSITE_TIMESTEP: {clock.timestep_min}",
        f"FARSITE_DISTANCE_RES: {dist_res}",
        f"FARSITE_PERIMETER_RES: {perim_res}",
        "FARSITE_MIN_IGNITION_VERTEX_DISTANCE: 15.0",
        "FARSITE_SPOT_GRID_RESOLUTION: 15.0",
        "FARSITE_SPOT_PROBABILITY: 0.0",
        "FARSITE_SPOT_IGNITION_DELAY: 0",
        "FARSITE_MINIMUM_SPOT_DISTANCE: 30",
        "FARSITE_ACCELERATION_ON: 1",
        "FARSITE_FILL_BARRIERS: 1",
        "SPOTTING_SEED: 1",
        "",
        moisture_block.strip("\n"),
        "",
        raws_block.strip("\n"),
        "",
        f"FOLIAR_MOISTURE_CONTENT: {int(foliar_moisture)}",
        f"CROWN_FIRE_METHOD: {crown_fire_method}",
        "NUMBER_PROCESSORS: 1",
        "",
    ]
    return "\n".join(parts) + "\n"


def build_command_file(
    lcp: str, inputs: str, ignition: str, output_base: str, out_type: int = 1
) -> str:
    """One run line for TestFARSITE: ``LCP INPUT IGNITION BARRIER OUTBASE OUTTYPE``.

    Barrier is ``0`` (none); out_type 1 = ESRI ASCII grids (``TestFARSITE.cpp::ParseCommands``).
    Paths must contain no spaces (FARSITE tokenises the line on spaces).
    """
    for label, path in (
        ("lcp", lcp),
        ("inputs", inputs),
        ("ignition", ignition),
        ("output", output_base),
    ):
        if " " in path:
            raise ValueError(f"FARSITE command path for {label} must not contain spaces: {path}")
    return f"{lcp} {inputs} {ignition} 0 {output_base} {out_type}\n"


# --------------------------------------------------------------------------- LCP binary


@dataclass(frozen=True)
class ThemeStats:
    lo: int
    hi: int
    num: int
    cats: list[int] = field(default_factory=list)


def _theme_stats(values: NDArray[np.int32], *, categorical: bool) -> ThemeStats:
    """lo/hi/num/cats[100] for one LCP theme.

    For a categorical theme (fuel) with <=100 distinct values we list them and set num to
    the count; otherwise num is -1 (the LCP sentinel for ">100 categories") and only lo/hi
    are meaningful. This matches how FARSITE itself treats the header category arrays (only
    ``numfuel``/``fuels[]`` are used in logic -- ``Farsite5.cpp`` fuel-moisture check).
    """
    finite = values[values != LCP_NODATA_SHORT]
    if finite.size == 0:
        return ThemeStats(lo=0, hi=0, num=-1, cats=[])
    lo = int(finite.min())
    hi = int(finite.max())
    if categorical:
        distinct = sorted({int(v) for v in np.unique(finite)})
        if len(distinct) <= LCP_CATS_PER_THEME:
            return ThemeStats(lo=lo, hi=hi, num=len(distinct), cats=distinct)
    return ThemeStats(lo=lo, hi=hi, num=-1, cats=[])


def _pack_theme(buf: bytearray, stats: ThemeStats) -> None:
    buf += struct.pack("<iii", stats.lo, stats.hi, stats.num)
    cats = list(stats.cats)[:LCP_CATS_PER_THEME]
    cats += [0] * (LCP_CATS_PER_THEME - len(cats))
    buf += struct.pack(f"<{LCP_CATS_PER_THEME}i", *cats)


def _encode_short(
    values: NDArray[np.floating],
    *,
    scale: float = 1.0,
    nodata_fill: int,
    clip_lo: float | None = None,
    clip_hi: float | None = None,
    round_mod360: bool = False,
) -> NDArray[np.int32]:
    """Convert a float grid to int16-range values for the LCP, mapping NaN -> nodata_fill."""
    out = np.asarray(values, dtype=np.float64) * scale
    finite = np.isfinite(out)
    if round_mod360:
        out = np.mod(out, 360.0)
    if clip_lo is not None or clip_hi is not None:
        out = np.clip(out, clip_lo, clip_hi)
    rounded = np.rint(out)
    result = np.where(finite, rounded, float(nodata_fill)).astype(np.int32)
    return result


def encode_fuel(
    fuel: NDArray[np.floating], valid_codes: frozenset[int] | None = None
) -> NDArray[np.int32]:
    """FBFM40 codes -> int16 cells; NaN/invalid -> non-burnable NB (99).

    ``valid_codes`` (when given) is the set of codes FARSITE recognises; anything else is
    treated as non-burnable so the simulator never indexes an unknown fuel model.
    """
    arr = np.asarray(fuel, dtype=np.float64)
    out = np.where(np.isfinite(arr), np.rint(arr), NONBURNABLE_FUEL_MODEL).astype(np.int32)
    if valid_codes is not None:
        allowed = np.fromiter(valid_codes, dtype=np.int32)
        out = np.where(np.isin(out, allowed), out, NONBURNABLE_FUEL_MODEL).astype(np.int32)
    return out


@dataclass(frozen=True)
class LcpInputs:
    """Cleaned, north-up (row 0 = north) physical grids for the LCP writer."""

    elevation_m: NDArray[np.floating]
    slope_deg: NDArray[np.floating]
    aspect_deg: NDArray[np.floating]
    # Float array (may hold NaN for nodata); encode_fuel rounds + maps invalid codes to NB.
    fuel_model: NDArray[np.floating]
    canopy_cover_pct: NDArray[np.floating]
    canopy_height_m: NDArray[np.floating]
    canopy_base_height_m: NDArray[np.floating]
    canopy_bulk_density_kgm3: NDArray[np.floating]


def _encode_cells(inp: LcpInputs) -> dict[str, NDArray[np.int32]]:
    return {
        "elev": _encode_short(inp.elevation_m, nodata_fill=LCP_NODATA_SHORT),
        "slope": _encode_short(inp.slope_deg, nodata_fill=0, clip_lo=0.0, clip_hi=360.0),
        "aspect": _encode_short(inp.aspect_deg, nodata_fill=0, round_mod360=True),
        "fuel": encode_fuel(inp.fuel_model),
        "cover": _encode_short(inp.canopy_cover_pct, nodata_fill=0, clip_lo=0.0, clip_hi=100.0),
        "height": _encode_short(inp.canopy_height_m, scale=10.0, nodata_fill=0, clip_lo=0.0),
        "base": _encode_short(inp.canopy_base_height_m, scale=10.0, nodata_fill=0, clip_lo=0.0),
        "density": _encode_short(
            inp.canopy_bulk_density_kgm3, scale=100.0, nodata_fill=0, clip_lo=0.0
        ),
    }


def build_lcp_header(
    *,
    cells: dict[str, NDArray[np.int32]],
    numeast: int,
    numnorth: int,
    west: float,
    north: float,
    cellsize: float,
    latitude: int,
    description: str,
) -> bytes:
    """Pack the 7316-byte LCP header exactly as ``Farsite5::ReadHeader`` consumes it."""
    east = west + numeast * cellsize
    south = north - numnorth * cellsize
    buf = bytearray()
    buf += struct.pack("<iii", CROWN_FUELS_PRESENT, GROUND_FUELS_ABSENT, int(latitude))
    # loeast/hieast/lonorth/hinorth: recomputed by ReadHeader from the Utm extent; store the
    # extent so a value-1.0 reader still sees the right numbers.
    buf += struct.pack("<dddd", west, east, south, north)

    themes = [
        ("elev", False),
        ("slope", False),
        ("aspect", False),
        ("fuel", True),
        ("cover", False),
        ("height", False),
        ("base", False),
        ("density", False),
    ]
    for name, categorical in themes:
        _pack_theme(buf, _theme_stats(cells[name], categorical=categorical))
    # duff + woody themes (GroundFuels absent): zero categories. These two num values are
    # passed to the fuel-conditioning code (Far_Cond.cpp -> CI::SetFuelCats), which rejects
    # negative counts ("to many Fuel Moist Models"); they must be 0, never the -1 sentinel.
    _pack_theme(buf, ThemeStats(lo=0, hi=0, num=0, cats=[]))
    _pack_theme(buf, ThemeStats(lo=0, hi=0, num=0, cats=[]))

    buf += struct.pack("<ii", numeast, numnorth)
    buf += struct.pack("<dddd", east, west, north, south)
    buf += struct.pack("<i", GRIDUNITS_METRIC)
    buf += struct.pack("<dd", float(cellsize), float(cellsize))
    buf += struct.pack(
        "<10h",
        EUNITS_METRES,
        SUNITS_DEGREES,
        AUNITS_AZIMUTH,
        0,  # FOptions: no custom / converted fuel models
        CUNITS_PERCENT,
        HUNITS_METRES_X10,
        BUNITS_METRES_X10,
        PUNITS_KGM3_X100,
        0,  # DUnits (duff absent)
        0,  # WOptions (woody absent)
    )
    for _ in range(LCP_NUM_THEMES):
        buf += b"\x00" * LCP_FILE_NAME_LEN
    desc = description.encode("ascii", "replace")[: LCP_DESCRIPTION_LEN - 1]
    buf += desc + b"\x00" * (LCP_DESCRIPTION_LEN - len(desc))

    if len(buf) != LCP_HEADER_SIZE:
        raise ValueError(f"LCP header is {len(buf)} bytes, expected {LCP_HEADER_SIZE}")
    return bytes(buf)


def build_lcp_body(cells: dict[str, NDArray[np.int32]]) -> bytes:
    """Interleave the 8 theme shorts per cell, row-major north->south, west->east."""
    order = ["elev", "slope", "aspect", "fuel", "cover", "height", "base", "density"]
    shape = cells["elev"].shape
    for name in order:
        if cells[name].shape != shape:
            raise ValueError(f"cell theme '{name}' shape {cells[name].shape} != {shape}")
    stacked = np.stack([cells[name] for name in order], axis=-1)  # (H, W, 8)
    flat = stacked.reshape(-1).astype("<i2")
    if np.any((flat < -32768) | (flat > 32767)):
        raise ValueError("LCP cell value out of int16 range")
    return flat.tobytes()


def write_lcp(
    path: str,
    inputs: LcpInputs,
    *,
    west: float,
    north: float,
    cellsize: float,
    latitude: int,
    description: str = "wildfire-cv FARSITE landscape",
) -> dict[str, object]:
    """Write a complete LCP landscape file. Returns header facts for the assumptions sidecar."""
    shape = inputs.elevation_m.shape
    numnorth, numeast = int(shape[0]), int(shape[1])
    cells = _encode_cells(inputs)
    header = build_lcp_header(
        cells=cells,
        numeast=numeast,
        numnorth=numnorth,
        west=west,
        north=north,
        cellsize=cellsize,
        latitude=latitude,
        description=description,
    )
    body = build_lcp_body(cells)
    with open(path, "wb") as fh:
        fh.write(header)
        fh.write(body)
    return {
        "header_bytes": len(header),
        "numeast": numeast,
        "numnorth": numnorth,
        "numvals_per_cell": NUMVALS,
        "crown_fuels": CROWN_FUELS_PRESENT,
        "ground_fuels": GROUND_FUELS_ABSENT,
        "unit_codes": {
            "EUnits": EUNITS_METRES,
            "SUnits": SUNITS_DEGREES,
            "AUnits": AUNITS_AZIMUTH,
            "CUnits": CUNITS_PERCENT,
            "HUnits": HUNITS_METRES_X10,
            "BUnits": BUNITS_METRES_X10,
            "PUnits": PUNITS_KGM3_X100,
            "GridUnits": GRIDUNITS_METRIC,
        },
        "total_bytes": len(header) + len(body),
    }


# --------------------------------------------------------------------------- LCP reader (test)


@dataclass(frozen=True)
class LcpHeader:
    crown_fuels: int
    ground_fuels: int
    latitude: int
    numeast: int
    numnorth: int
    east_utm: float
    west_utm: float
    north_utm: float
    south_utm: float
    grid_units: int
    x_res: float
    y_res: float
    unit_codes: tuple[int, ...]
    lo_hi_num: dict[str, tuple[int, int, int]]
    fuel_cats: list[int]


def read_lcp_header(path: str) -> LcpHeader:
    """Parse an LCP header back out, mirroring ``Farsite5::ReadHeader`` (round-trip test)."""
    with open(path, "rb") as fh:
        raw = fh.read(LCP_HEADER_SIZE)
    if len(raw) < LCP_HEADER_SIZE:
        raise ValueError(f"file shorter than LCP header ({len(raw)} < {LCP_HEADER_SIZE})")
    off = 0

    def take(fmt: str) -> tuple:
        nonlocal off
        size = struct.calcsize(fmt)
        vals = struct.unpack_from(fmt, raw, off)
        off += size
        return vals

    crown, ground, lat = take("<iii")
    _loeast, _hieast, _lonorth, _hinorth = take("<dddd")
    theme_names = [
        "elev",
        "slope",
        "aspect",
        "fuel",
        "cover",
        "height",
        "base",
        "density",
        "duff",
        "woody",
    ]
    lo_hi_num: dict[str, tuple[int, int, int]] = {}
    fuel_cats: list[int] = []
    for name in theme_names:
        lo, hi, num = take("<iii")
        cats = take(f"<{LCP_CATS_PER_THEME}i")
        lo_hi_num[name] = (lo, hi, num)
        if name == "fuel" and num > 0:
            fuel_cats = list(cats[:num])
    numeast, numnorth = take("<ii")
    east, west, nth, south = take("<dddd")
    grid_units = take("<i")[0]
    x_res, y_res = take("<dd")
    units = take("<10h")
    return LcpHeader(
        crown_fuels=crown,
        ground_fuels=ground,
        latitude=lat,
        numeast=numeast,
        numnorth=numnorth,
        east_utm=east,
        west_utm=west,
        north_utm=nth,
        south_utm=south,
        grid_units=grid_units,
        x_res=x_res,
        y_res=y_res,
        unit_codes=tuple(units),
        lo_hi_num=lo_hi_num,
        fuel_cats=fuel_cats,
    )


def read_lcp_cells(path: str) -> dict[str, NDArray[np.int32]]:
    """Read the interleaved cell shorts back into per-theme (H, W) arrays (round-trip test)."""
    hdr = read_lcp_header(path)
    with open(path, "rb") as fh:
        fh.seek(LCP_HEADER_SIZE)
        body = np.frombuffer(fh.read(), dtype="<i2")
    expected = hdr.numeast * hdr.numnorth * NUMVALS
    if body.size != expected:
        raise ValueError(f"LCP body has {body.size} shorts, expected {expected}")
    grid = body.reshape(hdr.numnorth, hdr.numeast, NUMVALS).astype(np.int32)
    order = ["elev", "slope", "aspect", "fuel", "cover", "height", "base", "density"]
    return {name: grid[:, :, i] for i, name in enumerate(order)}


# --------------------------------------------------------------------------- shapefile


def _ring_signed_area(ring: list[tuple[float, float]]) -> float:
    area = 0.0
    n = len(ring)
    for i in range(n):
        x1, y1 = ring[i]
        x2, y2 = ring[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return area / 2.0


def _orient_clockwise(ring: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Shapefile polygon exterior rings must be clockwise (negative signed area)."""
    if _ring_signed_area(ring) > 0.0:
        return list(reversed(ring))
    return list(ring)


def _closed(ring: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if ring and ring[0] != ring[-1]:
        return [*ring, ring[0]]
    return list(ring)


def write_polygon_shapefile(base_path: str, rings: list[list[tuple[float, float]]]) -> None:
    """Write a minimal POLYGON shapefile (.shp/.shx/.dbf), one ring per record.

    Coordinates are world UTM (matching the LCP extent); FARSITE maps them to cells with
    ``(x-west)/res`` / ``(north-y)/res``. Each ring becomes a single-part polygon oriented
    clockwise per the ESRI shapefile spec. Interior holes are not emitted: over-filling a
    small unburned island inside the active-fire footprint is a conservative ignition and is
    documented in the assumptions sidecar.
    """
    if not rings:
        raise ValueError("no ignition rings to write")
    prepared = [_orient_clockwise(_closed(r)) for r in rings if len(r) >= 3]
    if not prepared:
        raise ValueError("no valid ignition rings (need >= 3 vertices each)")

    all_x = [x for ring in prepared for x, _ in ring]
    all_y = [y for ring in prepared for _, y in ring]
    xmin, xmax = min(all_x), max(all_x)
    ymin, ymax = min(all_y), max(all_y)

    shp_records = bytearray()
    shx_records = bytearray()
    offset_words = 50  # 100-byte header = 50 16-bit words
    for i, ring in enumerate(prepared, start=1):
        rxs = [x for x, _ in ring]
        rys = [y for _, y in ring]
        n_pts = len(ring)
        content = bytearray()
        content += struct.pack("<i", 5)  # shape type: polygon
        content += struct.pack("<4d", min(rxs), min(rys), max(rxs), max(rys))
        content += struct.pack("<ii", 1, n_pts)  # numParts, numPoints
        content += struct.pack("<i", 0)  # part 0 starts at point 0
        for x, y in ring:
            content += struct.pack("<2d", x, y)
        content_len_words = len(content) // 2
        shp_records += struct.pack(">ii", i, content_len_words)
        shp_records += content
        shx_records += struct.pack(">ii", offset_words, content_len_words)
        offset_words += 4 + content_len_words  # 8-byte record header = 4 words

    def _header(file_len_words: int) -> bytes:
        h = bytearray(100)
        struct.pack_into(">i", h, 0, 9994)
        struct.pack_into(">i", h, 24, file_len_words)
        struct.pack_into("<i", h, 28, 1000)
        struct.pack_into("<i", h, 32, 5)  # polygon
        struct.pack_into("<4d", h, 36, xmin, ymin, xmax, ymax)
        struct.pack_into("<4d", h, 68, 0.0, 0.0, 0.0, 0.0)
        return bytes(h)

    shp_len_words = 50 + len(shp_records) // 2
    shx_len_words = 50 + len(shx_records) // 2
    with open(base_path + ".shp", "wb") as fh:
        fh.write(_header(shp_len_words))
        fh.write(shp_records)
    with open(base_path + ".shx", "wb") as fh:
        fh.write(_header(shx_len_words))
        fh.write(shx_records)
    _write_dbf(base_path + ".dbf", len(prepared))


def _write_dbf(path: str, n_records: int) -> None:
    """Minimal dBASE III DBF with one numeric field 'ID' (shapelib geometry read ignores it)."""
    field_len = 10
    record_len = 1 + field_len  # deletion flag + one field
    header_len = 32 + 32 + 1
    today = dt.datetime.now(dt.UTC)
    header = bytearray()
    header += struct.pack("<B", 0x03)
    header += struct.pack("<BBB", today.year - 1900, today.month, today.day)
    header += struct.pack("<I", n_records)
    header += struct.pack("<H", header_len)
    header += struct.pack("<H", record_len)
    header += b"\x00" * 20
    field = bytearray(32)
    name = b"ID"
    field[0 : len(name)] = name
    field[11] = ord("N")
    field[16] = field_len
    field[17] = 0
    header += field
    header += b"\x0d"
    with open(path, "wb") as fh:
        fh.write(header)
        for i in range(1, n_records + 1):
            fh.write(b"\x20")
            fh.write(f"{i:>{field_len}d}".encode("ascii"))
        fh.write(b"\x1a")


# --------------------------------------------------------------------------- arrival output


@dataclass(frozen=True)
class ArrivalGrid:
    ncols: int
    nrows: int
    xllcorner: float
    yllcorner: float
    cellsize: float
    nodata: float
    minutes: NDArray[np.float64]


def parse_arrival_asc(path: str) -> ArrivalGrid:
    """Parse FARSITE's ``*_ArrivalTime.asc`` (ESRI ASCII grid; values are minutes)."""
    header: dict[str, float] = {}
    keys = {"ncols", "nrows", "xllcorner", "yllcorner", "cellsize", "nodata_value"}
    data_values: list[float] = []
    with open(path) as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            first = stripped.split(None, 1)[0].lower()
            if first in keys and len(header) < len(keys):
                key, val = stripped.split(None, 1)
                header[key.lower()] = float(val)
            else:
                data_values.extend(float(tok) for tok in stripped.split())
    missing = keys - set(header)
    if missing:
        raise ValueError(f"arrival ASCII header missing {sorted(missing)}")
    ncols = int(header["ncols"])
    nrows = int(header["nrows"])
    arr = np.asarray(data_values, dtype=np.float64)
    if arr.size != ncols * nrows:
        raise ValueError(f"arrival ASCII has {arr.size} values, expected {ncols * nrows}")
    return ArrivalGrid(
        ncols=ncols,
        nrows=nrows,
        xllcorner=header["xllcorner"],
        yllcorner=header["yllcorner"],
        cellsize=header["cellsize"],
        nodata=header["nodata_value"],
        minutes=arr.reshape(nrows, ncols),
    )


def arrival_minutes_to_hours(minutes: NDArray[np.floating], nodata: float) -> NDArray[np.float32]:
    """Convert FARSITE arrival minutes -> hours after as_of; nodata/-ve -> NaN.

    FARSITE_START_TIME is set to the bundle as_of, so arrival minutes are measured from
    as_of and divide straight to hours. Ignition cells (0.0) stay 0.0.
    """
    arr = np.asarray(minutes, dtype=np.float64)
    reached = np.isfinite(arr) & (arr != nodata) & (arr >= 0.0)
    out = np.where(reached, arr / MINUTES_PER_HOUR, np.nan)
    return out.astype(np.float32)
