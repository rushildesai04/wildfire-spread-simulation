"""Provenance records: where every layer came from and what was done to it."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from wildfire.core.grid import Bounds
from wildfire.core.temporal import UTCDatetime


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def utc_now() -> datetime:
    return datetime.now(UTC)


class ProcessingStep(BaseModel):
    """One deterministic operation applied between the source bytes and the scene layer."""

    model_config = ConfigDict(frozen=True)

    operation: str
    params: dict[str, Any] = Field(default_factory=dict)


class SourceArtifact(BaseModel):
    """One file obtained from a provider (a raw download or a referenced local file)."""

    model_config = ConfigDict(frozen=True)

    identifier: str
    """Provider-native ID, e.g. a STAC item id or a FIRMS query descriptor."""
    url: str | None = None
    """Original location. Must never contain credentials (redact before recording)."""
    local_path: str | None = None
    """Path relative to the data root (or absolute, for user-supplied local files)."""
    sha256: str | None = None
    retrieved_at: UTCDatetime | None = None
    source_crs: str | None = None
    source_resolution: tuple[float, float] | None = None
    """(x, y) pixel size in source CRS units."""
    source_bounds: Bounds | None = None
    """Bounds of the retrieved data in source CRS units."""
    extra: dict[str, Any] = Field(default_factory=dict)


class Provenance(BaseModel):
    model_config = ConfigDict(frozen=True)

    provider: str
    dataset: str
    """Product identifier, e.g. 'sentinel-2-c1-l2a' or 'VIIRS_SNPP_SP'."""
    dataset_version: str | None = None
    license: str | None = None
    citation: str | None = None
    sources: tuple[SourceArtifact, ...] = ()
    steps: tuple[ProcessingStep, ...] = ()
    software: dict[str, str] = Field(default_factory=dict)

    def with_step(self, operation: str, **params: Any) -> Provenance:
        return self.model_copy(
            update={"steps": (*self.steps, ProcessingStep(operation=operation, params=params))}
        )
