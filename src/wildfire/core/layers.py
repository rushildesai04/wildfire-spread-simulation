"""Layer = metadata (JSON-serialisable) + aligned raster tensor + validity mask.

Metadata and tensors are deliberately separate objects: metadata is small, human-readable,
and stored in the scene manifest; tensors are stored as GeoTIFFs next to it.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Annotated

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from wildfire.core.provenance import Provenance
from wildfire.core.temporal import TemporalInfo

# Layer names become file names; restrict them so a manifest cannot point outside the scene.
LayerName = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9_]{0,63}$")]

CATEGORICAL_NODATA = np.iinfo(np.int32).min


class LayerRole(StrEnum):
    INPUT = "input"
    TARGET = "target"


class ValueKind(StrEnum):
    """Determines dtype, nodata convention, and permitted resampling."""

    CONTINUOUS = "continuous"  # float32, NaN = invalid
    CATEGORICAL = "categorical"  # int32 class codes, CATEGORICAL_NODATA = invalid
    MASK = "mask"  # uint8 {0,1}; validity carried only by the valid mask


DTYPES: dict[ValueKind, type[np.generic]] = {
    ValueKind.CONTINUOUS: np.float32,
    ValueKind.CATEGORICAL: np.int32,
    ValueKind.MASK: np.uint8,
}


class BandInfo(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: LayerName
    units: str
    """Explicit unit string, e.g. 'm', 'degree', 'reflectance', 'class', 'boolean'."""
    description: str | None = None


class LayerMeta(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: LayerName
    role: LayerRole
    value_kind: ValueKind
    bands: tuple[BandInfo, ...] = Field(min_length=1)
    temporal: TemporalInfo
    provenance: Provenance
    quality_flags: tuple[str, ...] = ()
    categories: dict[int, str] | None = None
    """For categorical layers: code -> label, when known."""

    def with_flags(self, *flags: str) -> LayerMeta:
        merged = tuple(dict.fromkeys((*self.quality_flags, *flags)))
        return self.model_copy(update={"quality_flags": merged})


@dataclass(frozen=True)
class Layer:
    """An aligned layer. ``data`` is (bands, H, W); ``valid`` is a bool array of equal shape."""

    meta: LayerMeta
    data: np.ndarray
    valid: np.ndarray

    def __post_init__(self) -> None:
        expected = DTYPES[self.meta.value_kind]
        if self.data.ndim != 3:
            raise ValueError(f"{self.meta.name}: data must be (bands, H, W), got {self.data.shape}")
        if self.data.shape[0] != len(self.meta.bands):
            raise ValueError(
                f"{self.meta.name}: {self.data.shape[0]} bands in data, "
                f"{len(self.meta.bands)} in metadata"
            )
        if self.data.dtype != expected:
            raise ValueError(f"{self.meta.name}: dtype {self.data.dtype}, expected {expected}")
        if self.valid.shape != self.data.shape or self.valid.dtype != np.bool_:
            raise ValueError(f"{self.meta.name}: valid mask must be bool with data's shape")
        # Enforce the nodata convention so downstream code can rely on it.
        kind = self.meta.value_kind
        if kind is ValueKind.CONTINUOUS and np.any(np.isnan(self.data) & self.valid):
            raise ValueError(f"{self.meta.name}: NaN pixels marked valid")
        if kind is ValueKind.CATEGORICAL and np.any((self.data == CATEGORICAL_NODATA) & self.valid):
            raise ValueError(f"{self.meta.name}: nodata class pixels marked valid")
        if kind is ValueKind.MASK and np.any(self.data > 1):
            raise ValueError(f"{self.meta.name}: mask values must be 0/1")

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.data.shape[1]), int(self.data.shape[2]))

    def band(self, name: str) -> np.ndarray:
        for i, b in enumerate(self.meta.bands):
            if b.name == name:
                return self.data[i]
        raise KeyError(f"{self.meta.name} has no band '{name}'")
