"""Generate dataset-config fire entries from the NIFC WFIGS incident catalogue.

Access (verified 2026-10-08): ``WFIGS_Interagency_Perimeters/FeatureServer/0/query`` on
services3.arcgis.com (no auth), attribute-only query on point of origin
(attr_InitialLatitude/Longitude), discovery/containment times, POO state, GACC, acres.

Scene boxes are centred on the POINT OF ORIGIN with a fixed size, never on the final
perimeter: a box fitted to the final burned area tells a model where the fire will end up
(selection leakage). Large fires will leave the box; that is reported, not hidden.
Final acreage is used only to *select* fires (a cohort definition), which is recorded.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import urlencode

from wildfire.data.http import HttpClient

WFIGS_QUERY = (
    "https://services3.arcgis.com/T4QMspbfLg3qTGWY/arcgis/rest/services/"
    "WFIGS_Interagency_Perimeters/FeatureServer/0/query"
)
_STATE = re.compile(r"^US-[A-Z]{2}$")
_FIRE_ID = re.compile(r"[^A-Za-z0-9_.\-]")


@dataclass(frozen=True)
class CatalogFire:
    fire_id: str
    name: str
    lat: float
    lon: float
    discovered: datetime
    contained: datetime | None
    gacc: str | None
    final_acres: float


def query_catalog(
    http: HttpClient, state: str, year: int, min_acres: float, max_fires: int = 200
) -> list[CatalogFire]:
    if not _STATE.match(state):
        raise ValueError("state must look like US-CA")
    if not 2000 <= year <= 2100 or min_acres < 0:
        raise ValueError("bad year or min_acres")
    where = (
        f"attr_POOState='{state}' AND attr_IncidentTypeCategory='WF' "
        f"AND poly_GISAcres >= {float(min_acres)} "
        f"AND attr_FireDiscoveryDateTime >= TIMESTAMP '{year}-01-01 00:00:00' "
        f"AND attr_FireDiscoveryDateTime < TIMESTAMP '{year + 1}-01-01 00:00:00'"
    )
    params = {
        "where": where,
        "outFields": "attr_UniqueFireIdentifier,attr_IncidentName,attr_InitialLatitude,"
        "attr_InitialLongitude,attr_FireDiscoveryDateTime,attr_ContainmentDateTime,"
        "attr_GACC,poly_GISAcres",
        "returnGeometry": "false",
        "orderByFields": "attr_FireDiscoveryDateTime",
        "resultRecordCount": str(max_fires),
        "f": "json",
    }
    doc = json.loads(http.get(f"{WFIGS_QUERY}?{urlencode(params)}"))
    if not isinstance(doc, dict) or "error" in doc or not isinstance(doc.get("features"), list):
        raise ValueError(f"unexpected catalogue response: {str(doc)[:200]}")
    out = []
    for f in doc["features"]:
        a = f.get("attributes", {}) if isinstance(f, dict) else {}
        lat, lon, disc = (
            a.get("attr_InitialLatitude"),
            a.get("attr_InitialLongitude"),
            a.get("attr_FireDiscoveryDateTime"),
        )
        if not (
            isinstance(lat, int | float)
            and isinstance(lon, int | float)
            and isinstance(disc, int | float)
            and -90 <= lat <= 90
            and -180 <= lon <= 180
        ):
            continue  # no usable origin or discovery time
        cont = a.get("attr_ContainmentDateTime")
        raw_id = str(a.get("attr_UniqueFireIdentifier") or a.get("attr_IncidentName") or "fire")
        out.append(
            CatalogFire(
                fire_id=_FIRE_ID.sub("_", raw_id)[:80],
                name=str(a.get("attr_IncidentName") or ""),
                lat=float(lat),
                lon=float(lon),
                discovered=datetime.fromtimestamp(disc / 1000, tz=UTC),
                contained=datetime.fromtimestamp(cont / 1000, tz=UTC)
                if isinstance(cont, int | float)
                else None,
                gacc=a.get("attr_GACC"),
                final_acres=float(a.get("poly_GISAcres") or 0.0),
            )
        )
    return out


def box_around(lat: float, lon: float, size_km: float) -> tuple[float, float, float, float]:
    half_lat = size_km / 2 / 110.57
    half_lon = size_km / 2 / (111.32 * math.cos(math.radians(lat)))
    return (
        round(lon - half_lon, 5),
        round(lat - half_lat, 5),
        round(lon + half_lon, 5),
        round(lat + half_lat, 5),
    )


def as_of_range(
    f: CatalogFire, start_after_h: float, step_h: float, max_days: float
) -> dict[str, Any] | None:
    """Reference times from discovery + start_after_h (snapped up to a step boundary from
    00Z) to containment or max_days, whichever is first."""
    start = f.discovered + timedelta(hours=start_after_h)
    midnight = start.replace(hour=0, minute=0, second=0, microsecond=0)
    k = math.ceil((start - midnight).total_seconds() / 3600 / step_h)
    start = midnight + timedelta(hours=k * step_h)
    end = f.discovered + timedelta(days=max_days)
    if f.contained is not None:
        end = min(end, f.contained)
    if end < start:
        return None
    return {
        "start": start.isoformat().replace("+00:00", "Z"),
        "end": end.isoformat().replace("+00:00", "Z"),
        "step_hours": step_h,
    }


def dataset_config(
    fires: list[CatalogFire],
    name: str,
    template: str,
    box_km: float,
    start_after_h: float,
    step_h: float,
    max_days: float,
    selection: dict[str, Any],
) -> dict[str, Any]:
    entries = []
    for f in fires:
        rng = as_of_range(f, start_after_h, step_h, max_days)
        if rng is None:
            continue
        entries.append(
            {
                "fire_id": f.fire_id,
                "region": f.gacc,
                "ecosystem": None,
                "bbox": list(box_around(f.lat, f.lon, box_km)),
                "as_of": rng,
            }
        )
    return {
        "dataset": {"name": name},
        "template": template,
        "fires": entries,
        "_catalog": {
            "source": WFIGS_QUERY,
            "retrieved_at": datetime.now(UTC).isoformat(),
            "selection": selection,
            "box": f"{box_km} km square centred on point of origin (not on final perimeter)",
        },
    }
