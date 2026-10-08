"""Minimal STAC API item search (POST /search with pagination).

Verified 2026-10-08 against Element 84 Earth Search v1
(https://earth-search.aws.element84.com/v1): anonymous access, POST /search with
``collections``/``bbox``/``datetime``/``query``/``limit``, pagination via a ``next`` link
whose ``body`` is re-POSTed. Responses are untrusted input and are parsed strictly.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from wildfire.core.temporal import parse_utc
from wildfire.data.http import HttpClient

log = logging.getLogger(__name__)

EARTH_SEARCH_V1 = "https://earth-search.aws.element84.com/v1"
MAX_ITEMS = 500


class StacResponseError(ValueError):
    pass


@dataclass(frozen=True)
class StacAsset:
    key: str
    href: str
    raster_bands: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class StacItem:
    id: str
    collection: str
    datetime: datetime
    bbox: tuple[float, float, float, float]
    properties: dict[str, Any]
    assets: dict[str, StacAsset] = field(default_factory=dict)
    self_href: str | None = None


def _rfc3339(dt: datetime) -> str:
    return dt.isoformat().replace("+00:00", "Z")


def _parse_item(raw: Any) -> StacItem:
    if not isinstance(raw, dict):
        raise StacResponseError("feature is not an object")
    try:
        item_id = raw["id"]
        props = raw["properties"]
        assets_raw = raw["assets"]
        bbox = raw["bbox"]
    except KeyError as exc:
        raise StacResponseError(f"feature missing {exc}") from exc
    if (
        not isinstance(item_id, str)
        or not isinstance(props, dict)
        or not isinstance(assets_raw, dict)
    ):
        raise StacResponseError("malformed feature")
    if not (
        isinstance(bbox, list) and len(bbox) == 4 and all(isinstance(v, int | float) for v in bbox)
    ):
        raise StacResponseError(f"{item_id}: malformed bbox")
    dt_raw = props.get("datetime")
    if not isinstance(dt_raw, str):
        raise StacResponseError(f"{item_id}: missing datetime")
    assets: dict[str, StacAsset] = {}
    for key, a in assets_raw.items():
        if isinstance(a, dict) and isinstance(a.get("href"), str):
            bands = a.get("raster:bands") or ()
            assets[key] = StacAsset(
                key=key,
                href=a["href"],
                raster_bands=tuple(b for b in bands if isinstance(b, dict)),
            )
    self_href = next(
        (
            link.get("href")
            for link in raw.get("links", [])
            if isinstance(link, dict) and link.get("rel") == "self"
        ),
        None,
    )
    return StacItem(
        id=item_id,
        collection=str(raw.get("collection", "")),
        datetime=parse_utc(dt_raw),
        bbox=(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
        properties=props,
        assets=assets,
        self_href=self_href if isinstance(self_href, str) else None,
    )


class StacClient:
    def __init__(self, http: HttpClient, api_url: str = EARTH_SEARCH_V1) -> None:
        self.http = http
        self.api_url = api_url.rstrip("/")

    def search(
        self,
        collections: list[str],
        bbox: tuple[float, float, float, float],
        datetime_range: tuple[datetime, datetime] | None = None,
        query: dict[str, Any] | None = None,
        page_size: int = 100,
    ) -> list[StacItem]:
        body: dict[str, Any] = {"collections": collections, "bbox": list(bbox), "limit": page_size}
        if datetime_range:
            start, end = datetime_range
            body["datetime"] = f"{_rfc3339(start)}/{_rfc3339(end)}"
        if query:
            body["query"] = query
        url = f"{self.api_url}/search"
        items: list[StacItem] = []
        while True:
            log.info(
                "STAC search %s %s",
                url,
                json.dumps({k: v for k, v in body.items() if k != "limit"}),
            )
            try:
                page = json.loads(self.http.post_json(url, body))
            except json.JSONDecodeError as exc:
                raise StacResponseError(f"non-JSON response from {url}") from exc
            feats = page.get("features") if isinstance(page, dict) else None
            if not isinstance(feats, list):
                raise StacResponseError("response has no 'features' list")
            items.extend(_parse_item(f) for f in feats)
            if len(items) > MAX_ITEMS:
                raise StacResponseError(f"more than {MAX_ITEMS} items; narrow the query")
            nxt = next(
                (
                    lk
                    for lk in page.get("links", [])
                    if isinstance(lk, dict) and lk.get("rel") == "next"
                ),
                None,
            )
            if not nxt or not feats:
                break
            if not (isinstance(nxt.get("body"), dict) and nxt.get("method", "POST") == "POST"):
                raise StacResponseError("unsupported pagination link")
            # Element 84 returns ``href == url``; Microsoft Planetary Computer returns the same
            # endpoint with a query string (e.g. ``/search?collections=...``) while carrying the
            # continuation token in the re-POSTed body. Compare only the path, ignoring the query,
            # so both paginate correctly without following a token embedded in a foreign endpoint.
            if nxt.get("href", url).split("?", 1)[0] != url:
                raise StacResponseError("pagination link points to a different endpoint")
            body = nxt["body"]
        return items
