"""User-supplied local GeoTIFF with researcher-declared metadata.

Use this for products that are downloaded manually (e.g. a LANDFIRE fuels clip from the
LANDFIRE viewer) until a dedicated provider exists. Because nothing about the file's
semantics can be inferred, the config must declare value kind, band units, and the
temporal information; these declarations are recorded verbatim in provenance with
``availability_basis = declared``.

The file is clipped into the raw cache (source CRS preserved) so a scene stays
reproducible even if the original file later moves.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from rasterio.enums import Resampling

from wildfire.core.layers import BandInfo, Layer, LayerMeta, LayerRole, ValueKind
from wildfire.core.provenance import Provenance, SourceArtifact, sha256_file
from wildfire.core.temporal import (
    AvailabilityBasis,
    TemporalInfo,
    TemporalKind,
    TemporalLeakageError,
    UTCDatetime,
    check_input_layer,
)
from wildfire.data.providers.base import (
    Fetched,
    LayerRequest,
    LayerUnavailable,
    Provider,
    ProviderParams,
)
from wildfire.data.providers.raster_io import fetch_clip, grid_tag, mosaic_to_grid


class DeclaredTemporal(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: TemporalKind
    valid_start: UTCDatetime | None = None
    valid_end: UTCDatetime | None = None
    available_at: UTCDatetime | None = None
    issued_at: UTCDatetime | None = None
    note: str | None = None

    def to_info(self) -> TemporalInfo:
        basis = (
            AvailabilityBasis.NOT_APPLICABLE
            if self.kind is TemporalKind.STATIC_INVARIANT
            else AvailabilityBasis.DECLARED
        )
        return TemporalInfo(
            kind=self.kind,
            valid_start=self.valid_start,
            valid_end=self.valid_end,
            available_at=self.available_at,
            availability_basis=basis,
            issued_at=self.issued_at,
            note=self.note,
        )


class LocalRasterParams(ProviderParams):
    path: str
    dataset: str = Field(min_length=1)
    value_kind: ValueKind
    bands: tuple[BandInfo, ...] = Field(min_length=1)
    temporal: DeclaredTemporal
    resampling: Literal["nearest", "bilinear", "cubic", "average", "mode", "max"] | None = None
    """Optional override; also validated against the value kind (see alignment.py)."""
    license: str | None = None
    citation: str | None = None
    categories: dict[int, str] | None = None
    scale: float = 1.0
    offset: float = 0.0


class LocalRaster(Provider[Path, LocalRasterParams]):
    name = "local_raster"
    params_model = LocalRasterParams

    def search(self, req: LayerRequest) -> Sequence[Path]:
        p = self.parse_params(req)
        path = (req.config_dir / p.path).resolve()
        if not path.is_file():
            raise LayerUnavailable(f"local raster not found: {path}")
        # Filter before the scene-level check: in a time series the same file is admissible
        # for later reference times only. The scene re-validates as a second line of defence.
        try:
            check_input_layer(
                req.name, p.temporal.to_info(), req.spec.as_of, req.spec.temporal_policy
            )
        except TemporalLeakageError as exc:
            raise LayerUnavailable(f"not admissible at as_of: {exc}") from exc
        return [path]

    def fetch(self, req: LayerRequest, items: Sequence[Path]) -> list[Fetched]:
        p = self.parse_params(req)
        out: list[Fetched] = []
        for src in items:
            digest = sha256_file(src)
            cache_path = self.cache.path_for(
                "local", p.dataset, f"{src.stem}-{digest[:12]}", f"{grid_tag(req.spec.grid)}.tif"
            )
            art = fetch_clip(
                str(src),
                req.spec.grid,
                self.cache,
                cache_path,
                SourceArtifact(
                    identifier=src.name, local_path=str(src), extra={"original_sha256": digest}
                ),
            )
            if art is not None:
                out.append(Fetched(path=cache_path, artifact=art, item=src))
        return out

    def build(self, req: LayerRequest, fetched: list[Fetched]) -> list[Layer]:
        p = self.parse_params(req)
        override = Resampling[p.resampling] if p.resampling else None
        data, valid, used = mosaic_to_grid(
            [f.path for f in fetched],
            req.spec.grid,
            p.value_kind,
            resampling=override,
            scale=p.scale,
            offset=p.offset,
        )
        if data.shape[0] != len(p.bands):
            raise ValueError(
                f"{p.path}: file has {data.shape[0]} bands, config declares {len(p.bands)}"
            )
        prov = (
            Provenance(
                provider=self.name,
                dataset=p.dataset,
                license=p.license,
                citation=p.citation,
                sources=tuple(f.artifact for f in fetched),
            )
            .with_step("declared_metadata", temporal=p.temporal.model_dump(mode="json"))
            .with_step("align", resampling=used, scale=p.scale, offset=p.offset)
        )
        return [
            Layer(
                meta=LayerMeta(
                    name=req.name,
                    role=LayerRole.INPUT,
                    value_kind=p.value_kind,
                    bands=p.bands,
                    temporal=p.temporal.to_info(),
                    provenance=prov,
                    quality_flags=("metadata_declared_by_researcher",),
                    categories=p.categories,
                ),
                data=data,
                valid=valid,
            )
        ]
