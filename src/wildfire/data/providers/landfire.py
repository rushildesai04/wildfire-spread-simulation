"""LANDFIRE fuels and forest-canopy layers via the USGS LANDFIRE Product Service (LFPS).

LFPS is an asynchronous ArcGIS geoprocessing service. A request runs as a job: submit an
area of interest + a list of products, poll until it succeeds, then download a zip holding a
single multi-band GeoTIFF (one band per requested product).

Verified live 2026-10-08 (base ``https://lfps.usgs.gov``):

* ``GET  /api/products`` -> ``{"products":[{"layerName":"LF2022_FBFM40","acronym":"FBFM40",
  "version":"LF2022","conus":true,"ak":...,"hi":...,"prvi":...}, ...]}``. ``layerName`` is
  ``{version}_{acronym}`` for the base products used here.
* ``POST /api/job/submit`` JSON body ``{"Layer_List": "LF2022_FBFM40;LF2022_CC", "Area_of_
  Interest": "<W> <S> <E> <N>" (WGS84 lon/lat), "Email": <addr>, optional "Output_Projection"
  (WKID or WKT), "Resample_Resolution" (metres, 30..9990, multiple of 30)}``. ``Layer_List`` is
  semicolon-separated, max 15 products. Success -> ``{"jobId": <uuid>, "status": "Pending"}``;
  input error -> ``{"success": false, "message": [...]}`` (no jobId).
* ``GET  /api/job/status?JobId=<uuid>`` -> ``{"status": "Pending"|"Executing"|"Succeeded"|
  "Failed", "messages": [{"description": ...}], "outputFile": <zip url when done>}``.
* The output GeoTIFF is int16, nodata ``-9999``, 30 m, in a per-AOI NAD83 Albers projection;
  each band's description is ``{version}_{acronym}_{REGION}``. ``Email`` is required by LFPS but
  is only ever sent in the submit body: it is never written to the cache or provenance.

Scaling (verified from the product ``.aux.xml`` ``UnitOfMeasure``, 2026-10-08):
``CC`` = Percent (x1), ``CH`` = Meters*10 (x0.1), ``CBD`` = Kilograms per cubic meter*100
(x0.01). ``CBH`` = Meters*10 (x0.1) by the same LANDFIRE convention. ``FBFM40``/``FBFM13``/
``EVT`` are thematic class codes (categorical, nearest-neighbour).

Temporal semantics (leakage): a LANDFIRE version describes landscape conditions *as of* its
vintage year but is *released* later, so a post-fire release can encode the fire's own scar.
The layer is ``STATIC_VERSIONED`` with ``valid_start/valid_end`` = the vintage calendar year
and ``available_at`` = the public release date. Release dates are not derivable from the API;
supply ``release_date`` in params (recorded as ``DECLARED``) unless the version is present in
``_VERIFIED_RELEASES`` (recorded as ``REPORTED`` with a source URL).
"""

from __future__ import annotations

import io
import json
import logging
import os
import re
import time
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import rasterio
from pydantic import Field, model_validator

from wildfire.core.layers import BandInfo, Layer, LayerMeta, LayerName, LayerRole, ValueKind
from wildfire.core.provenance import Provenance, SourceArtifact
from wildfire.core.temporal import AvailabilityBasis, TemporalInfo, TemporalKind, UTCDatetime
from wildfire.data.providers.base import (
    Fetched,
    LayerRequest,
    LayerUnavailable,
    Provider,
    ProviderParams,
)
from wildfire.data.providers.raster_io import grid_tag, mosaic_to_grid

log = logging.getLogger(__name__)

# Fixed, not configurable: a configurable variable name could send another secret to LFPS.
EMAIL_ENV = "LANDFIRE_EMAIL"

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
_VERIFIED_RELEASES: dict[str, tuple[datetime, str]] = {}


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


@dataclass(frozen=True)
class RequestedLayer:
    out_name: str
    acronym: str
    layer_name: str
    kind: ValueKind


class LandfireParams(ProviderParams):
    version: str = "LF2022"
    layers: Mapping[LayerName, str] = Field(
        default_factory=lambda: {
            "fbfm40": "FBFM40",
            "canopy_cover": "CC",
            "canopy_height": "CH",
            "canopy_base_height": "CBH",
            "canopy_bulk_density": "CBD",
        }
    )
    """Output name -> LFPS product acronym. Continuous acronyms are combined into one
    multi-band layer named after the config layer; each categorical acronym is its own layer."""
    release_date: UTCDatetime | None = None
    """Public release date of this version. Required unless the version is in the verified table."""
    buffer_deg: Annotated[float, Field(ge=0, le=1)] = 0.01
    poll_interval_s: Annotated[float, Field(ge=1, le=60)] = 5.0
    timeout_s: Annotated[float, Field(ge=10, le=3600)] = 900.0
    output_projection: str | None = None
    """WKID or WKT. Default (None) uses the LFPS per-AOI NAD83 Albers projection."""
    resample_resolution_m: Annotated[int, Field(ge=30, le=9990)] | None = None

    @model_validator(mode="after")
    def _check(self) -> LandfireParams:
        if not _VERSION_RE.match(self.version):
            raise ValueError(f"version must look like 'LF2022', got {self.version!r}")
        if not self.layers:
            raise ValueError("at least one layer is required")
        if len(self.layers) > MAX_LAYERS:
            raise ValueError(f"LFPS accepts at most {MAX_LAYERS} products per job")
        unknown = sorted(set(self.layers.values()) - _SUPPORTED)
        if unknown:
            raise ValueError(f"unsupported acronym(s) {unknown}; supported: {sorted(_SUPPORTED)}")
        if self.resample_resolution_m is not None and self.resample_resolution_m % 30 != 0:
            raise ValueError("resample_resolution_m must be a multiple of 30")
        return self


class Landfire(Provider[RequestedLayer, LandfireParams]):
    name = "landfire_lfps"
    params_model = LandfireParams

    def _requested(self, p: LandfireParams) -> list[RequestedLayer]:
        out: list[RequestedLayer] = []
        for out_name, acr in p.layers.items():
            kind = ValueKind.CATEGORICAL if acr in _CATEGORICAL else ValueKind.CONTINUOUS
            out.append(RequestedLayer(out_name, acr, f"{p.version}_{acr}", kind))
        return out

    def _cache_path(self, p: LandfireParams, item: RequestedLayer, tag: str) -> Path:
        return self.cache.path_for("landfire", p.version, f"{item.acronym}__{tag}", "data.tif")

    def search(self, req: LayerRequest) -> Sequence[RequestedLayer]:
        # No network here: the catalogue is only queried in fetch() on a cache miss, so a
        # fully cached scene re-ingests without contacting LFPS.
        return self._requested(self.parse_params(req))

    def fetch(self, req: LayerRequest, items: Sequence[RequestedLayer]) -> list[Fetched]:
        p = self.parse_params(req)
        tag = grid_tag(req.spec.grid)
        paths = {it.acronym: self._cache_path(p, it, tag) for it in items}
        cached = {a: self.cache.lookup(path) for a, path in paths.items()}
        missing = [it for it in items if cached[it.acronym] is None]
        if missing:
            self._run_job(req, p, missing, paths, tag)
            for it in missing:
                art = self.cache.lookup(paths[it.acronym])
                if art is None:
                    raise LayerUnavailable(f"LANDFIRE output had no band for {it.layer_name}")
                cached[it.acronym] = art
        out: list[Fetched] = []
        for it in items:
            art = cached[it.acronym]
            assert art is not None
            out.append(Fetched(path=paths[it.acronym], artifact=art, item=it))
        return out

    def _run_job(
        self,
        req: LayerRequest,
        p: LandfireParams,
        missing: Sequence[RequestedLayer],
        paths: Mapping[str, Path],
        tag: str,
    ) -> None:
        email = os.environ.get(EMAIL_ENV, "").strip()
        if not email:
            raise LayerUnavailable(
                f"LANDFIRE requires an email identifier; set {EMAIL_ENV} (see .env.example)"
            )
        products = self._products()
        region = _region_key(*_centroid(req.spec.grid.lonlat_bounds()))
        self._validate(p, missing, products, region)
        w, s, e, n = req.spec.grid.lonlat_bounds()
        b = p.buffer_deg
        aoi = f"{w - b:.6f} {s - b:.6f} {e + b:.6f} {n + b:.6f}"
        job_id = self._submit(p, missing, aoi, email)
        output_url = self._poll(p, job_id)
        self._store_bands(req, p, missing, paths, output_url, job_id, aoi)

    def _products(self) -> list[dict[str, Any]]:
        return _parse_products(self.http.get(f"{LFPS_BASE}/api/products"))

    def _validate(
        self,
        p: LandfireParams,
        items: Sequence[RequestedLayer],
        products: list[dict[str, Any]],
        region: str,
    ) -> None:
        versions = {prod["version"] for prod in products}
        if p.version not in versions:
            raise LayerUnavailable(
                f"LANDFIRE version {p.version} is not offered; available: {sorted(versions)}"
            )
        by_name = {prod["layerName"]: prod for prod in products}
        for it in items:
            prod = by_name.get(it.layer_name)
            if prod is None:
                raise LayerUnavailable(f"LANDFIRE product {it.layer_name} is not offered")
            if not prod.get(region, False):
                raise LayerUnavailable(
                    f"{it.layer_name} does not cover region '{region}' for this scene"
                )

    def _submit(
        self, p: LandfireParams, items: Sequence[RequestedLayer], aoi: str, email: str
    ) -> str:
        body: dict[str, Any] = {
            "Layer_List": ";".join(it.layer_name for it in items),
            "Area_of_Interest": aoi,
            "Email": email,
        }
        if p.output_projection:
            body["Output_Projection"] = p.output_projection
        if p.resample_resolution_m is not None:
            body["Resample_Resolution"] = p.resample_resolution_m
        raw = self.http.post_json(f"{LFPS_BASE}/api/job/submit", body)
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise LandfireFormatError("LFPS submit returned non-JSON") from exc
        job_id = payload.get("jobId") if isinstance(payload, dict) else None
        if not isinstance(job_id, str) or not _JOB_ID_RE.match(job_id):
            msg = payload.get("message") if isinstance(payload, dict) else payload
            raise LayerUnavailable(f"LANDFIRE job was not accepted: {msg}")
        log.info("landfire: submitted job %s (%d product[s])", job_id, len(items))
        return job_id

    def _poll(self, p: LandfireParams, job_id: str) -> str:
        url = f"{LFPS_BASE}/api/job/status?JobId={job_id}"
        deadline = time.monotonic() + p.timeout_s
        while True:
            try:
                payload = json.loads(self.http.get(url))
            except json.JSONDecodeError as exc:
                raise LandfireFormatError("LFPS status returned non-JSON") from exc
            if not isinstance(payload, dict):
                raise LandfireFormatError("LFPS status is not an object")
            status = payload.get("status")
            if status == "Succeeded":
                output = payload.get("outputFile")
                if not isinstance(output, str) or not output.startswith(f"{LFPS_BASE}/"):
                    raise LandfireFormatError(f"job {job_id} succeeded without a valid outputFile")
                return output
            if status not in _IN_PROGRESS:
                tail = [
                    m.get("description") for m in payload.get("messages", []) if isinstance(m, dict)
                ][-3:]
                raise LayerUnavailable(f"LANDFIRE job {job_id} status={status!r}: {tail}")
            if time.monotonic() >= deadline:
                raise LayerUnavailable(
                    f"LANDFIRE job {job_id} did not finish within {p.timeout_s:.0f}s"
                )
            time.sleep(p.poll_interval_s)

    def _store_bands(
        self,
        req: LayerRequest,
        p: LandfireParams,
        items: Sequence[RequestedLayer],
        paths: Mapping[str, Path],
        output_url: str,
        job_id: str,
        aoi: str,
    ) -> None:
        tif_bytes = _read_single_tif(self.http.get(output_url))
        tmp_dir = self.cache.paths.raw / "landfire" / "_tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        combined = tmp_dir / f"{job_id}.tif"
        combined.write_bytes(tif_bytes)
        try:
            with rasterio.open(combined) as src:
                descs = [d or "" for d in src.descriptions]
                for it in items:
                    idx = _band_index(descs, p.version, it.acronym)
                    if idx is None:
                        raise LayerUnavailable(
                            f"LANDFIRE output has no band for {it.layer_name}; bands={descs}"
                        )
                    profile = src.profile.copy()
                    profile.update(count=1, driver="GTiff", compress="deflate")
                    data = src.read(idx)
                    desc = descs[idx - 1]

                    def _write(
                        tmp: Path,
                        _data: Any = data,
                        _desc: str = desc,
                        _profile: dict[str, Any] = profile,
                    ) -> None:
                        with rasterio.open(tmp, "w", **_profile) as dst:
                            dst.write(_data, 1)
                            dst.set_band_description(1, _desc)

                    self.cache.store(
                        paths[it.acronym],
                        _write,
                        SourceArtifact(
                            identifier=it.layer_name,
                            url=output_url,
                            source_crs=src.crs.to_string() if src.crs else None,
                            extra={"job_id": job_id, "aoi_wgs84": aoi, "band": idx},
                        ),
                    )
        finally:
            combined.unlink(missing_ok=True)

    def build(self, req: LayerRequest, fetched: list[Fetched]) -> list[Layer]:
        p = self.parse_params(req)
        grid = req.spec.grid
        temporal = self._temporal(p)
        layers: list[Layer] = []

        for f in fetched:
            it: RequestedLayer = f.item
            if it.kind is not ValueKind.CATEGORICAL:
                continue
            data, valid, used = mosaic_to_grid([f.path], grid, ValueKind.CATEGORICAL)
            layers.append(
                self._layer(
                    it.out_name,
                    ValueKind.CATEGORICAL,
                    data,
                    valid,
                    (BandInfo(name=it.out_name, units="class", description=it.layer_name),),
                    temporal,
                    p,
                    [it],
                    (f.artifact,),
                    [used[0]],
                    categories=_categories_for(it.acronym),
                )
            )

        continuous = [f for f in fetched if f.item.kind is ValueKind.CONTINUOUS]
        if continuous:
            bands: list[BandInfo] = []
            arrays: list[np.ndarray] = []
            valids: list[np.ndarray] = []
            used_all: list[str] = []
            for f in continuous:
                it = f.item
                scale, units, desc = _CONTINUOUS[it.acronym]
                data, valid, used = mosaic_to_grid(
                    [f.path], grid, ValueKind.CONTINUOUS, scale=scale
                )
                arrays.append(data[0])
                valids.append(valid[0])
                used_all.append(used[0])
                bands.append(BandInfo(name=it.out_name, units=units, description=desc))
            layers.append(
                self._layer(
                    req.name,
                    ValueKind.CONTINUOUS,
                    np.stack(arrays),
                    np.stack(valids),
                    tuple(bands),
                    temporal,
                    p,
                    [f.item for f in continuous],
                    tuple(f.artifact for f in continuous),
                    used_all,
                    categories=None,
                )
            )
        return layers

    def _temporal(self, p: LandfireParams) -> TemporalInfo:
        year = int(_VERSION_RE.match(p.version).group(1))  # type: ignore[union-attr]
        start = datetime(year, 1, 1, tzinfo=UTC)
        end = datetime(year, 12, 31, 23, 59, 59, tzinfo=UTC)
        verified = _VERIFIED_RELEASES.get(p.version)
        if verified is not None:
            available_at, url = verified
            return TemporalInfo(
                kind=TemporalKind.STATIC_VERSIONED,
                valid_start=start,
                valid_end=end,
                available_at=available_at,
                availability_basis=AvailabilityBasis.REPORTED,
                note=f"LANDFIRE {p.version} conditions circa {year}; released {url}",
            )
        if p.release_date is None:
            raise LayerUnavailable(
                f"release date for {p.version} is not in the verified table; set params."
                f"release_date (LANDFIRE conditions circa {year} are released later)"
            )
        return TemporalInfo(
            kind=TemporalKind.STATIC_VERSIONED,
            valid_start=start,
            valid_end=end,
            available_at=p.release_date,
            availability_basis=AvailabilityBasis.DECLARED,
            note=f"LANDFIRE {p.version} conditions circa {year}; release date declared in config",
        )

    def _layer(
        self,
        name: str,
        kind: ValueKind,
        data: np.ndarray,
        valid: np.ndarray,
        bands: tuple[BandInfo, ...],
        temporal: TemporalInfo,
        p: LandfireParams,
        items: Sequence[RequestedLayer],
        sources: tuple[SourceArtifact, ...],
        resampling: list[str],
        categories: dict[int, str] | None,
    ) -> Layer:
        prov = (
            Provenance(
                provider=self.name,
                dataset="landfire_lfps",
                dataset_version=p.version,
                license="U.S. Government work, public domain (LANDFIRE, USGS/USFS)",
                citation="LANDFIRE, U.S. Department of the Interior, Geological Survey, and "
                "U.S. Department of Agriculture, Forest Service (lfps.usgs.gov)",
                sources=sources,
            )
            .with_step(
                "lfps_job",
                version=p.version,
                products=[it.layer_name for it in items],
                nodata=NODATA,
            )
            .with_step("align", resampling=resampling)
        )
        return Layer(
            meta=LayerMeta(
                name=name,
                role=LayerRole.INPUT,
                value_kind=kind,
                bands=bands,
                temporal=temporal,
                provenance=prov,
                quality_flags=("landfire_version_vintage_not_acquisition_date",),
                categories=categories,
            ),
            data=data,
            valid=valid,
        )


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
