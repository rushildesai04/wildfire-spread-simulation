"""LANDFIRE tables (fuel-model labels, canopy scaling, verified releases) and pure LFPS
response/zip parsers. No network I/O; the provider and job lifecycle live in ``landfire.py``."""

from __future__ import annotations

import io
import json
import re
import zipfile
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

LFPS_BASE = "https://lfps.usgs.gov"
NODATA = -9999
MAX_LAYERS = 15
MAX_PRODUCTS = 5000
MAX_ZIP_MEMBER_BYTES = 200 * 1024 * 1024
MAX_ZIP_TOTAL_BYTES = 400 * 1024 * 1024
_ALLOWED_ZIP_EXT = frozenset({".tif", ".tfw", ".xml", ".cpg", ".dbf"})
_JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{7,63}$")
_VERSION_RE = re.compile(r"^LF(\d{4})$")
_IN_PROGRESS = frozenset(
    {
        "New",
        "Submitted",
        "Pending",
        "Executing",
        "Waiting",
        "esriJobSubmitted",
        "esriJobExecuting",
        "esriJobWaiting",
        "esriJobNew",
    }
)

# acronym -> (scale, units, description) for continuous products.
_CONTINUOUS: dict[str, tuple[float, str, str]] = {
    "CC": (1.0, "percent", "forest canopy cover"),
    "CH": (0.1, "m", "forest canopy height (stored as metres x 10)"),
    "CBH": (0.1, "m", "forest canopy base height (stored as metres x 10)"),
    "CBD": (0.01, "kg/m3", "forest canopy bulk density (stored as kg/m3 x 100)"),
}
_CATEGORICAL: frozenset[str] = frozenset({"FBFM40", "FBFM13", "EVT"})
_SUPPORTED = _CATEGORICAL | frozenset(_CONTINUOUS)

# Non-burnable codes shared by both fuel-model schemes.
_NB: dict[int, str] = {
    91: "NB1 urban/developed",
    92: "NB2 snow/ice",
    93: "NB3 agriculture",
    98: "NB8 open water",
    99: "NB9 barren",
}
# Scott & Burgan (2005) 40 fire behaviour fuel models (codes verified against live LF2022 output):
# contiguous numbered groups by base code + count. GR 101-109, GS 121-124, SH 141-149,
# TU 161-165, TL 181-189, SB 201-204.
_FBFM40: dict[int, str] = {
    **_NB,
    **{
        base + i: f"{prefix}{i + 1}"
        for prefix, base, count in (
            ("GR", 101, 9),
            ("GS", 121, 4),
            ("SH", 141, 9),
            ("TU", 161, 5),
            ("TL", 181, 9),
            ("SB", 201, 4),
        )
        for i in range(count)
    },
}
# Anderson (1982) 13 fire behaviour fuel models.
_FBFM13_NAMES = (
    "short grass",
    "timber grass/understory",
    "tall grass",
    "chaparral",
    "brush",
    "dormant brush",
    "southern rough",
    "closed timber litter",
    "hardwood litter",
    "timber",
    "light slash",
    "medium slash",
    "heavy slash",
)
_FBFM13: dict[int, str] = {
    **{i: f"FM{i} {name}" for i, name in enumerate(_FBFM13_NAMES, start=1)},
    **_NB,
}

# version -> (release_date, source_url). Populate ONLY with officially citable release dates;
# empty by default so unverified versions require an explicit release_date in params rather
# than a fabricated one. (Owned here; the lead/policy layer consumes these fields.)
# Only dates citable from an official LANDFIRE source. Month-precision dates use the last day
# of the month (conservative: later availability can only exclude, never leak).
_LF2016_CLOSEOUT = (
    "https://landfire.gov/sites/default/files/documents/"
    "LF2016%20Remap_Project_Closeout_Report_Final%20PDF.pdf"
)
_VERIFIED_RELEASES: dict[str, tuple[datetime, str]] = {
    # Closeout report Appendix 3: release 7, CONUS "Disturbance, Vegetation, Fuel", 07/2020
    # (regional GeoArea releases ran 02/2019-07/2020). Verified 2026-10-08.
    "LF2016": (datetime(2020, 7, 31, 23, 59, 59, tzinfo=UTC), _LF2016_CLOSEOUT),
}
# LF2016 fuels were adjusted to "2019 or 2020 capable" conditions in areas disturbed 2009-2016
# (closeout report, section on Time Since Disturbance). Recorded as a quality flag.
_VERSION_FLAGS: dict[str, tuple[str, ...]] = {"LF2016": ("lf2016_fuels_2019_2020_capable",)}


class LandfireFormatError(ValueError):
    """An LFPS response was not in the expected shape (treated as hostile input)."""


def _categories_for(acronym: str) -> dict[int, str] | None:
    if acronym == "FBFM40":
        return dict(_FBFM40)
    if acronym == "FBFM13":
        return dict(_FBFM13)
    return None  # EVT has thousands of codes; labels are not inlined.


def _region_key(lon: float, lat: float) -> str:
    """LFPS geographic region flag covering a lon/lat point (study scope: CONUS/AK/HI/PRVI)."""
    if -160.5 <= lon <= -154.0 and 18.0 <= lat <= 23.5:
        return "hi"
    if -68.0 <= lon <= -64.0 and 17.0 <= lat <= 19.0:
        return "prvi"
    if lon <= -129.0 or lat >= 50.0:
        return "ak"
    return "conus"


def _centroid(bounds: tuple[float, float, float, float]) -> tuple[float, float]:
    w, s, e, n = bounds
    return (w + e) / 2.0, (s + n) / 2.0


def _band_index(descriptions: Sequence[str], version: str, acronym: str) -> int | None:
    prefix = f"{version}_{acronym}_".upper()
    for i, desc in enumerate(descriptions, start=1):
        if desc.upper().startswith(prefix):
            return i
    return None


def _parse_products(data: bytes) -> list[dict[str, Any]]:
    try:
        obj = json.loads(data)
    except json.JSONDecodeError as exc:
        raise LandfireFormatError("LFPS /api/products returned non-JSON") from exc
    if not isinstance(obj, dict) or not isinstance(obj.get("products"), list):
        raise LandfireFormatError("LFPS /api/products has no 'products' list")
    products = obj["products"]
    if len(products) > MAX_PRODUCTS:
        raise LandfireFormatError(f"more than {MAX_PRODUCTS} products returned")
    out: list[dict[str, Any]] = []
    for prod in products:
        if (
            isinstance(prod, dict)
            and isinstance(prod.get("layerName"), str)
            and isinstance(prod.get("version"), str)
        ):
            out.append(prod)
    if not out:
        raise LandfireFormatError("no well-formed products in LFPS response")
    return out


def _read_single_tif(zip_bytes: bytes) -> bytes:
    """Return the one GeoTIFF member of an LFPS result zip, rejecting unsafe archives."""
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        tif_members: list[zipfile.ZipInfo] = []
        total = 0
        for info in zf.infolist():
            name = info.filename
            base = Path(name).name
            if name != base or name in ("", ".", "..") or "/" in name or "\\" in name:
                raise LandfireFormatError(f"unsafe zip member path: {name!r}")
            suffix = Path(base).suffix.lower()
            if suffix not in _ALLOWED_ZIP_EXT:
                raise LandfireFormatError(f"unexpected zip member: {name!r}")
            if info.file_size > MAX_ZIP_MEMBER_BYTES:
                raise LandfireFormatError(f"zip member {name!r} exceeds size cap")
            total += info.file_size
            if total > MAX_ZIP_TOTAL_BYTES:
                raise LandfireFormatError("zip uncompressed size exceeds cap")
            if suffix == ".tif":
                tif_members.append(info)
        if len(tif_members) != 1:
            raise LandfireFormatError(f"expected exactly one .tif, found {len(tif_members)}")
        return zf.read(tif_members[0])
