"""Live fuel moisture content (LFMC, % dry weight) from Globe-LFMC 2.0 field samples.

Candidate evaluation (2026-10-08). The brief's ordered candidates were:

(a) A keyless *gridded* LFMC product. The Rao et al. (2020) SAR-enhanced western-US LFMC maps
    are distributed only as Google Earth Engine assets (``users/kkraoj/lfm-mapper/...``), which
    need authentication; no Zenodo/figshare/Dryad/Source-Cooperative/AWS mirror of a gridded
    product covering the Caldor area in 2021 was found. Rejected: not keyless.
(b) National Fuel Moisture Database (NFMD) site observations, spatialised by inverse-distance
    weighting -- IMPLEMENTED, but sourced from the published, CC0, keyless superset rather than
    a live NFMD endpoint. The legacy WFAS NFMD (``wfas.net/nfmd``) now 404s; ``nfmd.org`` has
    been repurposed to an unrelated site; the successor FEMS
    (``fems.fs2c.usda.gov/fuelmodel/apis/graphql``) exposes *site locations* anonymously but
    returns zero *sample values* to unauthenticated clients (OAuth via famauth.wildfire.gov).
    Globe-LFMC 2.0 (Yebra et al. 2024, Sci. Data) is the curated global archive of exactly these
    field LFMC measurements (it ingests NFMD/WFAS), is CC0, and is downloadable without a key.
(c) An empirical remote-sensing LFMC model applied to the scene's optical reflectance. This is a
    derived transform over an existing layer (cf. ``wildfire.data.derived``), not an external
    provider, and would need a cited equation valid for this landscape; not implemented here.

Access (verified 2026-10-08): Globe-LFMC 2.0, figshare article 25413790,
file 45049786 (``Globe-LFMC-2.0 final.xlsx``, ~72 MB, CC0, doi:10.6084/m9.figshare.25413790.v1),
``https://ndownloader.figshare.com/files/45049786``. The ``LFMC data`` worksheet has one row per
species sample with columns including Site name, Latitude/Longitude (WGS84), Sampling date
(stored as an Excel date serial), LFMC value (%), and Species functional type (Shrub/Tree/Grass).
The workbook is parsed with the standard library (zip + streaming XML); no new dependency.

Temporal semantics: each sample is an observation on its sampling day; the day window
[D 00:00Z, D+1 00:00Z) must have ended + ``assumed_latency`` before as_of, and the sample must be
no older than ``max_age_days`` (live fuel moisture is sampled roughly fortnightly; stale samples
do not describe current conditions). Globe-LFMC 2.0 is a 2024 reprocessed archive, so using it as
a stand-in for what field crews reported in near-real time is flagged
``published_archive_used_as_realtime_proxy``. Values are interpolated by inverse-distance
weighting from admissible sites; a pixel is valid only if at least one admissible site lies within
``max_distance_km`` (no extrapolation). Site ids, species, dates and distances are recorded in
provenance.
"""

from __future__ import annotations

import logging
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Annotated, Literal
from xml.etree import ElementTree as ET

import httpx
import numpy as np
from pydantic import Field, model_validator
from rasterio.warp import transform as warp_transform
from scipy.spatial import cKDTree

from wildfire.core.grid import GridSpec
from wildfire.core.layers import BandInfo, Layer, LayerMeta, LayerRole, ValueKind
from wildfire.core.provenance import Provenance, SourceArtifact, sha256_file
from wildfire.core.temporal import TemporalInfo
from wildfire.data.providers.base import (
    Fetched,
    LayerRequest,
    LayerUnavailable,
    Provider,
    ProviderParams,
)

log = logging.getLogger(__name__)

GLOBE_LFMC_URL = "https://ndownloader.figshare.com/files/45049786"
DATA_SHEET_NAME = "LFMC data"
XLSX_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
RELS_NS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
PKG_RELS_NS = "{http://schemas.openxmlformats.org/package/2006/relationships}"
# Bounds: a single large static file. 72 MB observed; cap well above, fail closed beyond it.
MAX_DOWNLOAD_BYTES = 200 * 1024 * 1024
MAX_ROWS = 2_000_000
EXCEL_EPOCH = date(1899, 12, 30)  # 1900 date system; valid for all serials >= 61 (our data)
LFMC_MIN_PCT = 1.0
LFMC_MAX_PCT = 1000.0
DOWNLOAD_TIMEOUT = httpx.Timeout(connect=10.0, read=120.0, write=30.0, pool=10.0)
USER_AGENT = "wildfire-cv-research/0.1 (+academic research; contact via project README)"

# Header substrings -> internal field name. Matching by substring tolerates minor header edits.
_HEADER_FIELDS: dict[str, tuple[str, ...]] = {
    "lat": ("latitude",),
    "lon": ("longitude",),
    "date": ("sampling date",),
    "lfmc": ("lfmc value",),
    "ftype": ("functional type",),
    "site": ("site name",),
    "species": ("species collected",),
}


class LfmcFormatError(ValueError):
    pass


@dataclass(frozen=True)
class Sample:
    site: str
    lon: float
    lat: float
    day: date
    lfmc: float
    species: str
    ftype: str


@dataclass(frozen=True)
class SiteValue:
    site: str
    lon: float
    lat: float
    day: date
    lfmc: float
    n: int
    species: tuple[str, ...]


def day_window(d: date) -> tuple[datetime, datetime]:
    start = datetime(d.year, d.month, d.day, tzinfo=UTC)
    return start, start + timedelta(days=1)


def _col_letters(ref: str) -> str:
    return "".join(ch for ch in ref if ch.isalpha())


def _cell_text(cell: ET.Element, shared: list[str]) -> str | None:
    t = cell.get("t")
    if t == "inlineStr":
        node = cell.find(f"{XLSX_NS}is")
        return None if node is None else "".join(x.text or "" for x in node.iter(f"{XLSX_NS}t"))
    v = cell.find(f"{XLSX_NS}v")
    if v is None or v.text is None:
        return None
    if t == "s":
        idx = int(v.text)
        if not 0 <= idx < len(shared):
            raise LfmcFormatError(f"shared string index {idx} out of range")
        return shared[idx]
    return v.text


def _resolve_data_sheet(z: zipfile.ZipFile) -> str:
    """Return the archive path of the worksheet named ``LFMC data``."""
    wb = ET.fromstring(z.read("xl/workbook.xml"))
    rid = None
    for s in wb.iter(f"{XLSX_NS}sheet"):
        if (s.get("name") or "").strip().lower() == DATA_SHEET_NAME.lower():
            rid = s.get(f"{RELS_NS}id")
            break
    if rid is None:
        raise LfmcFormatError(f"workbook has no '{DATA_SHEET_NAME}' sheet")
    rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
    for rel in rels.iter(f"{PKG_RELS_NS}Relationship"):
        if rel.get("Id") == rid:
            target = rel.get("Target") or ""
            return "xl/" + target.lstrip("/") if not target.startswith("xl/") else target
    raise LfmcFormatError(f"relationship {rid} for '{DATA_SHEET_NAME}' not found")


def parse_globe_lfmc(
    path: Path,
    bbox_lonlat: tuple[float, float, float, float],
    keep: Callable[[Sample], bool],
) -> list[Sample]:
    """Stream the Globe-LFMC ``LFMC data`` sheet, yielding admissible samples inside ``bbox``.

    Parsing is strict: a malformed header, cell, date or LFMC value raises ``LfmcFormatError``
    rather than being silently skipped. Rows outside the bbox or rejected by ``keep`` are dropped.
    """
    w, s, e, n = bbox_lonlat
    with zipfile.ZipFile(path) as z:
        shared: list[str] = [
            "".join(t.text or "" for t in si.iter(f"{XLSX_NS}t"))
            for si in ET.fromstring(z.read("xl/sharedStrings.xml")).iter(f"{XLSX_NS}si")
        ]
        sheet_path = _resolve_data_sheet(z)
        colmap: dict[str, str] = {}
        out: list[Sample] = []
        with z.open(sheet_path) as fh:
            row_i = 0
            for _ev, el in ET.iterparse(fh, events=("end",)):
                if el.tag != f"{XLSX_NS}row":
                    continue
                row_i += 1
                if row_i > MAX_ROWS:
                    raise LfmcFormatError(f"more than {MAX_ROWS} rows")
                cells = {
                    _col_letters(c.get("r", "")): _cell_text(c, shared)
                    for c in el.findall(f"{XLSX_NS}c")
                }
                el.clear()
                if row_i == 1:
                    colmap = _build_colmap(cells)
                    continue
                sample = _row_to_sample(cells, colmap, row_i)
                if sample is None:
                    continue
                if not (w <= sample.lon <= e and s <= sample.lat <= n):
                    continue
                if keep(sample):
                    out.append(sample)
    return out


def _build_colmap(header: dict[str, str | None]) -> dict[str, str]:
    colmap: dict[str, str] = {}
    for letter, text in header.items():
        if text is None:
            continue
        low = text.strip().lower()
        for field, needles in _HEADER_FIELDS.items():
            if field not in colmap and any(nd in low for nd in needles):
                colmap[letter] = field
    inverted = {v: k for k, v in colmap.items()}
    missing = [f for f in ("lat", "lon", "date", "lfmc", "ftype") if f not in inverted]
    if missing:
        raise LfmcFormatError(f"Globe-LFMC header missing columns {missing}")
    return inverted


def _row_to_sample(
    cells: dict[str, str | None], colmap: dict[str, str], row_i: int
) -> Sample | None:
    def get(field: str) -> str | None:
        letter = colmap.get(field)
        return cells.get(letter) if letter else None

    raw_lat, raw_lon, raw_date, raw_lfmc = (
        get("lat"),
        get("lon"),
        get("date"),
        get("lfmc"),
    )
    if not (raw_lat and raw_lon and raw_date and raw_lfmc):
        return None  # incomplete rows (trailing blanks) are skipped, not errors
    try:
        lat, lon = float(raw_lat), float(raw_lon)
        serial = float(raw_date)
        lfmc = float(raw_lfmc)
    except ValueError as exc:
        raise LfmcFormatError(f"row {row_i}: {exc}") from exc
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        raise LfmcFormatError(f"row {row_i}: coordinates out of range ({lat},{lon})")
    if serial < 61:
        raise LfmcFormatError(f"row {row_i}: implausible date serial {serial}")
    if not (LFMC_MIN_PCT <= lfmc <= LFMC_MAX_PCT):
        return None  # out-of-range LFMC (data-entry artefacts) excluded, not fatal
    day = EXCEL_EPOCH + timedelta(days=int(serial))
    return Sample(
        site=(get("site") or "").strip() or f"row{row_i}",
        lon=lon,
        lat=lat,
        day=day,
        lfmc=lfmc,
        species=(get("species") or "").strip(),
        ftype=(get("ftype") or "").strip(),
    )


class LfmcParams(ProviderParams):
    mode: Literal["download", "local_xlsx"] = "download"
    xlsx_path: str | None = None
    data_url: str = GLOBE_LFMC_URL
    functional_types: tuple[str, ...] = ("Shrub",)
    """Species functional types to include (case-insensitive). Empty = all types."""
    max_distance_km: Annotated[float, Field(gt=0, le=500)] = 75.0
    max_age_days: Annotated[int, Field(ge=1, le=365)] = 60
    assumed_latency_days: Annotated[float, Field(ge=0)] = 7.0
    idw_power: Annotated[float, Field(gt=0, le=6)] = 2.0
    max_neighbors: Annotated[int, Field(ge=1, le=64)] = 12
    min_sites: Annotated[int, Field(ge=1)] = 1
    query_buffer_deg: Annotated[float, Field(ge=0, le=10)] = 1.0
    """Half-width of the lon/lat box scanned for candidate sites around the scene."""

    @model_validator(mode="after")
    def _check(self) -> LfmcParams:
        if self.mode == "local_xlsx" and not self.xlsx_path:
            raise ValueError("local_xlsx mode requires xlsx_path")
        return self


class Lfmc(Provider[Path, LfmcParams]):
    name = "lfmc_globe"
    params_model = LfmcParams

    def search(self, req: LayerRequest) -> Sequence[Path]:
        p = self.parse_params(req)
        if p.mode == "local_xlsx":
            assert p.xlsx_path is not None
            path = (req.config_dir / p.xlsx_path).resolve()
            if not path.is_file():
                raise LayerUnavailable(f"Globe-LFMC xlsx not found: {path}")
            return [path]
        return [Path(p.data_url)]

    def _download(self, url: str, tmp: Path) -> None:
        # HttpClient caps responses at 50 MB in memory; the Globe-LFMC workbook is ~72 MB, so it
        # is streamed to disk with an explicit timeout and a hard byte bound (fail closed).
        total = 0
        with (
            httpx.Client(
                timeout=DOWNLOAD_TIMEOUT,
                follow_redirects=True,
                headers={"User-Agent": USER_AGENT},
            ) as client,
            client.stream("GET", url) as resp,
        ):
            if resp.status_code >= 400:
                raise LayerUnavailable(f"Globe-LFMC download failed: HTTP {resp.status_code}")
            with tmp.open("wb") as fh:
                for chunk in resp.iter_bytes():
                    total += len(chunk)
                    if total > MAX_DOWNLOAD_BYTES:
                        raise LayerUnavailable(
                            f"Globe-LFMC download exceeds {MAX_DOWNLOAD_BYTES} bytes"
                        )
                    fh.write(chunk)
        with tmp.open("rb") as fh:
            if fh.read(2) != b"PK":
                raise LayerUnavailable("Globe-LFMC download is not a zip/xlsx")

    def fetch(self, req: LayerRequest, items: Sequence[Path]) -> list[Fetched]:
        p = self.parse_params(req)
        item = items[0]
        if p.mode == "local_xlsx":
            return [
                Fetched(
                    path=item,
                    artifact=SourceArtifact(
                        identifier=f"local:{item.name}",
                        local_path=str(item),
                        sha256=sha256_file(item),
                    ),
                    item=item,
                )
            ]
        path = self.cache.path_for("lfmc", "globe_lfmc_2_0", "full", "Globe-LFMC-2.0.xlsx")
        url = p.data_url

        def _write(tmp: Path) -> None:
            self._download(url, tmp)

        art = self.cache.get_or_fetch(
            path,
            _write,
            SourceArtifact(identifier="globe_lfmc_2_0/figshare_45049786", url=url),
        )
        return [Fetched(path=path, artifact=art, item=item)]

    def _collect_sites(self, req: LayerRequest, p: LfmcParams, xlsx: Path) -> list[SiteValue]:
        as_of = req.spec.as_of
        latency = timedelta(days=p.assumed_latency_days)
        max_age = timedelta(days=p.max_age_days)
        wanted = {t.lower() for t in p.functional_types}
        w, s, e, n = req.spec.grid.lonlat_bounds()
        b = p.query_buffer_deg
        bbox = (w - b, s - b, e + b, n + b)

        def keep(sample: Sample) -> bool:
            if wanted and sample.ftype.lower() not in wanted:
                return False
            start, end = day_window(sample.day)
            if end + latency > as_of:  # not yet knowable at as_of
                return False
            return as_of - start <= max_age  # not too stale

        samples = parse_globe_lfmc(xlsx, bbox, keep)
        by_site: dict[str, list[Sample]] = {}
        for sm in samples:
            by_site.setdefault(sm.site, []).append(sm)
        sites: list[SiteValue] = []
        for site, rows in by_site.items():
            latest = max(r.day for r in rows)
            chosen = [r for r in rows if r.day == latest]
            vals = np.array([r.lfmc for r in chosen], dtype=np.float64)
            sites.append(
                SiteValue(
                    site=site,
                    lon=float(np.mean([r.lon for r in chosen])),
                    lat=float(np.mean([r.lat for r in chosen])),
                    day=latest,
                    lfmc=float(vals.mean()),
                    n=len(chosen),
                    species=tuple(sorted({r.species for r in chosen if r.species})),
                )
            )
        return sites

    def _idw(
        self, sites: list[SiteValue], grid: GridSpec, p: LfmcParams
    ) -> tuple[np.ndarray, np.ndarray]:
        sx, sy = warp_transform(
            "EPSG:4326", grid.rio_crs, [s.lon for s in sites], [s.lat for s in sites]
        )
        site_xy = np.column_stack([sx, sy])
        vals = np.array([s.lfmc for s in sites], dtype=np.float64)
        tree = cKDTree(site_xy)

        rows, cols = np.mgrid[0 : grid.height, 0 : grid.width]
        cx = grid.west + (cols + 0.5) * grid.resolution_m
        cy = grid.north - (rows + 0.5) * grid.resolution_m
        cell_xy = np.column_stack([cx.ravel(), cy.ravel()])

        k = min(p.max_neighbors, len(sites))
        dist, idx = tree.query(cell_xy, k=k)
        if k == 1:
            dist = dist[:, None]
            idx = idx[:, None]
        dist_km = dist / 1000.0
        within = dist_km <= p.max_distance_km
        safe = np.clip(dist_km, 1e-6, None)
        weights = np.where(within, 1.0 / safe**p.idw_power, 0.0)
        wsum = weights.sum(axis=1)
        valid = wsum > 0.0
        num = (weights * vals[idx]).sum(axis=1)
        out = np.full(cell_xy.shape[0], np.nan, dtype=np.float32)
        out[valid] = (num[valid] / wsum[valid]).astype(np.float32)
        return (
            out.reshape(grid.shape),
            valid.reshape(grid.shape),
        )

    def build(self, req: LayerRequest, fetched: list[Fetched]) -> list[Layer]:
        p = self.parse_params(req)
        grid = req.spec.grid
        sites = self._collect_sites(req, p, fetched[0].path)
        if len(sites) < p.min_sites:
            raise LayerUnavailable(
                f"lfmc_globe: {len(sites)} admissible site(s) within "
                f"{p.query_buffer_deg} deg of the scene, need {p.min_sites}"
            )
        data, valid = self._idw(sites, grid, p)
        if not valid.any():
            raise LayerUnavailable(
                f"lfmc_globe: no pixel within {p.max_distance_km} km of an admissible site"
            )
        data[~valid] = np.nan

        days = sorted({s.day for s in sites})
        first_start, _ = day_window(days[0])
        _, last_end = day_window(days[-1])
        temporal = TemporalInfo.observed(
            first_start,
            last_end,
            timedelta(days=p.assumed_latency_days),
            note=(
                "Field LFMC sample day = [D 00:00Z, D+1 00:00Z); only samples ended + latency "
                "before as_of and no older than max_age_days are used."
            ),
        )
        flags = [
            "point_idw_interpolated",
            "published_archive_used_as_realtime_proxy",
            "live_fuel_moisture_species_mixed_within_functional_type",
        ]
        if p.functional_types:
            types = "_".join(sorted(t.lower() for t in p.functional_types))
            flags.append(f"functional_types_{types}")
        prov = Provenance(
            provider=self.name,
            dataset="globe_lfmc_2_0",
            dataset_version="Globe-LFMC 2.0 (figshare 25413790, file 45049786)",
            license="CC0 1.0",
            citation=(
                "Yebra, M. et al. (2024) Globe-LFMC 2.0, an enhanced and updated dataset for "
                "live fuel moisture content research. Scientific Data 11, 332. "
                "doi:10.6084/m9.figshare.25413790.v1"
            ),
            sources=tuple(f.artifact for f in fetched),
        ).with_step(
            "idw_from_field_samples",
            idw_power=p.idw_power,
            max_distance_km=p.max_distance_km,
            max_age_days=p.max_age_days,
            functional_types=list(p.functional_types),
            sites=[
                {
                    "site": s.site,
                    "lon": round(s.lon, 4),
                    "lat": round(s.lat, 4),
                    "date": s.day.isoformat(),
                    "lfmc_pct": round(s.lfmc, 1),
                    "n_samples": s.n,
                    "species": list(s.species),
                }
                for s in sorted(sites, key=lambda s: s.site)
            ],
        )
        return [
            Layer(
                meta=LayerMeta(
                    name=req.name,
                    role=LayerRole.INPUT,
                    value_kind=ValueKind.CONTINUOUS,
                    bands=(
                        BandInfo(
                            name="lfmc",
                            units="%",
                            description=(
                                "live fuel moisture content (% dry weight), inverse-distance "
                                "weighted from Globe-LFMC 2.0 field samples"
                            ),
                        ),
                    ),
                    temporal=temporal,
                    provenance=prov,
                    quality_flags=tuple(flags),
                ),
                data=data[None],
                valid=valid[None],
            )
        ]
