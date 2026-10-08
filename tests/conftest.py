from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from wildfire.core.grid import GridSpec
from wildfire.core.layers import BandInfo, Layer, LayerMeta, LayerRole, ValueKind
from wildfire.core.paths import DataPaths
from wildfire.core.provenance import Provenance
from wildfire.core.scene import SceneSpec
from wildfire.core.temporal import AvailabilityBasis, TemporalInfo, TemporalKind

REPO = Path(__file__).resolve().parents[1]
FIXTURES = REPO / "tests" / "fixtures" / "synthetic"
AS_OF = datetime(2021, 8, 27, 0, 0, tzinfo=UTC)


@pytest.fixture
def data_paths(tmp_path: Path) -> DataPaths:
    return DataPaths(tmp_path / "data")


@pytest.fixture
def small_grid() -> GridSpec:
    return GridSpec(
        crs="EPSG:32610", resolution_m=30.0, west=750000.0, north=4290000.0, width=8, height=6
    )


@pytest.fixture
def spec(small_grid: GridSpec) -> SceneSpec:
    return SceneSpec(
        scene_id="unit_scene",
        fire_id="unit_fire",
        as_of=AS_OF,
        grid=small_grid,
        target_horizons_h=(24.0,),
        region="r1",
        ecosystem="e1",
    )


def static_temporal() -> TemporalInfo:
    return TemporalInfo(
        kind=TemporalKind.STATIC_INVARIANT, availability_basis=AvailabilityBasis.NOT_APPLICABLE
    )


def make_layer(
    name: str,
    grid: GridSpec,
    kind: ValueKind = ValueKind.CONTINUOUS,
    role: LayerRole = LayerRole.INPUT,
    temporal: TemporalInfo | None = None,
    data: np.ndarray | None = None,
    valid: np.ndarray | None = None,
) -> Layer:
    dtype = {
        ValueKind.CONTINUOUS: np.float32,
        ValueKind.CATEGORICAL: np.int32,
        ValueKind.MASK: np.uint8,
    }[kind]
    if data is None:
        data = np.arange(grid.width * grid.height, dtype=dtype).reshape(1, *grid.shape) % 2
        data = data.astype(dtype)
    if valid is None:
        valid = np.ones(data.shape, dtype=bool)
    units = {ValueKind.CONTINUOUS: "m", ValueKind.CATEGORICAL: "class", ValueKind.MASK: "boolean"}[
        kind
    ]
    return Layer(
        meta=LayerMeta(
            name=name,
            role=role,
            value_kind=kind,
            bands=(BandInfo(name="b0", units=units),),
            temporal=temporal or static_temporal(),
            provenance=Provenance(provider="unit", dataset="unit"),
        ),
        data=data,
        valid=valid,
    )
