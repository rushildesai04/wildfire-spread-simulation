"""Integration test for the pyretechnics external-physics simulator.

Marked ``simulator``: it is deselected by default and only runs with
``pytest -m simulator`` once the isolated env exists (simulators/pyretechnics/install.sh).
It drives the FULL path -- export_bundle -> subprocess run.py (pyretechnics) -> read back
-- on a small synthetic scene, and asserts the output contract plus physical sanity.

The synthetic scene is portable (no dependency on any machine-specific data root): a flat
40x40 grid of burnable grass fuel with a non-burnable border, one ignition cell, and a
steady westerly wind. A 3 h horizon on a 1200 m domain cannot fill the grid, so unreached
and non-burnable cells must remain NaN.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
import rasterio

from wildfire.core.grid import GridSpec
from wildfire.core.layers import (
    BandInfo,
    Layer,
    LayerMeta,
    LayerRole,
    ValueKind,
)
from wildfire.core.provenance import Provenance
from wildfire.core.scene import SceneInputs, SceneSpec
from wildfire.core.temporal import AvailabilityBasis, TemporalInfo, TemporalKind
from wildfire.modeling.physics import BandRef, ExternalCommandPhysics, PhysicsInputMap

pytestmark = pytest.mark.simulator

REPO = Path(__file__).resolve().parents[2]
ENV_PY = REPO / "simulators" / "pyretechnics" / "env" / "bin" / "python"
RUN_PY = REPO / "simulators" / "pyretechnics" / "run.py"

requires_env = pytest.mark.skipif(
    not ENV_PY.is_file(),
    reason="pyretechnics env not installed; run simulators/pyretechnics/install.sh",
)

AS_OF = datetime(2021, 8, 29, 0, 0, tzinfo=UTC)
H, W = 40, 40
HORIZON_H = 3.0
BURNABLE = 102  # Scott & Burgan GR2 (grass)
NONBURNABLE = 91  # NB1
IGN_Y, IGN_X = 20, 20


def _static() -> TemporalInfo:
    return TemporalInfo(
        kind=TemporalKind.STATIC_INVARIANT,
        availability_basis=AvailabilityBasis.NOT_APPLICABLE,
    )


def _grid() -> GridSpec:
    return GridSpec(
        crs="EPSG:32610", resolution_m=30.0, west=750000.0, north=4290000.0, width=W, height=H
    )


def _layer(
    name: str,
    kind: ValueKind,
    data: np.ndarray,
    bands: tuple[BandInfo, ...],
    temporal: TemporalInfo | None = None,
) -> Layer:
    return Layer(
        meta=LayerMeta(
            name=name,
            role=LayerRole.INPUT,
            value_kind=kind,
            bands=bands,
            temporal=temporal or _static(),
            provenance=Provenance(provider="test", dataset="synthetic"),
        ),
        data=data,
        valid=np.ones(data.shape, dtype=bool),
    )


def _scene_inputs(
    wind_from_deg: float = 270.0,
    wind_mps: float = 5.0,
    slope_deg: float = 0.0,
    aspect_deg: float = 0.0,
) -> SceneInputs:
    grid = _grid()
    spec = SceneSpec(
        scene_id="pyretech_it",
        fire_id="pyretech_fire",
        as_of=AS_OF,
        grid=grid,
        target_horizons_h=(HORIZON_H,),
        region="r",
        ecosystem="e",
    )
    zeros = np.zeros((1, H, W), dtype=np.float32)

    fuel = np.full((1, H, W), BURNABLE, dtype=np.int32)
    fuel[:, 0, :] = fuel[:, -1, :] = fuel[:, :, 0] = fuel[:, :, -1] = NONBURNABLE
    ignition = np.zeros((1, H, W), dtype=np.uint8)
    ignition[0, IGN_Y, IGN_X] = 1

    canopy = np.zeros((4, H, W), dtype=np.float32)  # treeless -> surface fire only
    canopy_bands = (
        BandInfo(name="canopy_cover", units="percent"),
        BandInfo(name="canopy_height", units="m"),
        BandInfo(name="canopy_base_height", units="m"),
        BandInfo(name="canopy_bulk_density", units="kg/m3"),
    )

    # Steady 5 m/s wind blowing FROM the west (270 deg), two 3-hourly forecast leads.
    wx = np.empty((4, H, W), dtype=np.float32)
    wx[0] = wx[2] = wind_mps  # wind_speed_f00, wind_speed_f03
    wx[1] = wx[3] = wind_from_deg  # wind_from_direction_f00, wind_from_direction_f03
    weather_bands = (
        BandInfo(name="wind_speed_f00", units="m s-1"),
        BandInfo(name="wind_from_direction_f00", units="degree"),
        BandInfo(name="wind_speed_f03", units="m s-1"),
        BandInfo(name="wind_from_direction_f03", units="degree"),
    )
    weather_temporal = TemporalInfo(
        kind=TemporalKind.FORECAST,
        issued_at=AS_OF - timedelta(hours=4),
        valid_start=AS_OF,
        valid_end=AS_OF + timedelta(hours=24),
        available_at=AS_OF - timedelta(hours=2),
        availability_basis=AvailabilityBasis.ASSUMED_LATENCY,
    )

    fm100 = np.full((1, H, W), 8.0, dtype=np.float32)

    layers = {
        "elevation": _layer(
            "elevation",
            ValueKind.CONTINUOUS,
            zeros.copy(),
            (BandInfo(name="elevation", units="m"),),
        ),
        "slope": _layer(
            "slope",
            ValueKind.CONTINUOUS,
            np.full((1, H, W), slope_deg, np.float32),
            (BandInfo(name="slope", units="degree"),),
        ),
        "aspect": _layer(
            "aspect",
            ValueKind.CONTINUOUS,
            np.full((1, H, W), aspect_deg, np.float32),
            (BandInfo(name="aspect", units="degree"),),
        ),
        "fbfm40": _layer(
            "fbfm40", ValueKind.CATEGORICAL, fuel, (BandInfo(name="fbfm40", units="class"),)
        ),
        "active_fire": _layer(
            "active_fire",
            ValueKind.MASK,
            ignition,
            (BandInfo(name="active_fire", units="boolean"),),
        ),
        "canopy": _layer("canopy", ValueKind.CONTINUOUS, canopy, canopy_bands),
        "weather": _layer(
            "weather", ValueKind.CONTINUOUS, wx, weather_bands, temporal=weather_temporal
        ),
        "weather_daily": _layer(
            "weather_daily",
            ValueKind.CONTINUOUS,
            fm100,
            (BandInfo(name="fm100_dminus1", units="percent"),),
            temporal=TemporalInfo.observed(
                AS_OF - timedelta(days=1), AS_OF - timedelta(hours=17), timedelta(hours=17)
            ),
        ),
    }
    return SceneInputs(spec=spec, layers=layers, missing={})


def _model(workdir: Path) -> ExternalCommandPhysics:
    inputs_map = PhysicsInputMap(
        fuel_model=BandRef(layer="fbfm40", band="fbfm40"),
        ignition=BandRef(layer="active_fire", band="active_fire"),
        weather_layer="weather",
        canopy=(
            BandRef(layer="canopy", band="canopy_cover"),
            BandRef(layer="canopy", band="canopy_height"),
            BandRef(layer="canopy", band="canopy_base_height"),
            BandRef(layer="canopy", band="canopy_bulk_density"),
        ),
        moisture=(BandRef(layer="weather_daily", band="fm100_dminus1"),),
    )
    return ExternalCommandPhysics(
        name="pyretechnics",
        version="2026.8.10",
        command=(str(ENV_PY), str(RUN_PY), "{bundle}", "{output}"),
        inputs_map=inputs_map,
        workdir=workdir,
        timeout_s=600,
    )


@requires_env
def test_pyretechnics_output_contract_and_sanity(tmp_path: Path) -> None:
    model = _model(tmp_path)
    inputs = _scene_inputs()
    pred = model.predict(inputs, HORIZON_H)

    # Prediction is binary on the exact grid.
    assert pred.values.shape == (H, W)
    assert pred.meta.model_family.value == "physics"
    assert pred.values[IGN_Y, IGN_X] == 1  # ignition burns

    run_dir = tmp_path / "pyretech_it__3h"
    arrival_tif = run_dir / "arrival_time_h.tif"
    assert arrival_tif.is_file()
    with rasterio.open(arrival_tif) as src:
        arr = src.read(1)
        assert src.dtypes[0] == "float32"
        assert (src.height, src.width) == (H, W)

    finite = np.isfinite(arr)
    # Output contract: ignition at t=0, no negatives, nothing past the horizon.
    assert arr[IGN_Y, IGN_X] == pytest.approx(0.0)
    assert arr[finite].min() >= 0.0
    assert arr[finite].max() <= HORIZON_H + 1e-3

    # Physical sanity: fire spread beyond the single ignition cell but did not fill the grid.
    newly = finite & ~(np.arange(H * W).reshape(H, W) == (IGN_Y * W + IGN_X))
    assert newly.sum() >= 1
    assert finite.sum() < H * W  # unreached cells remain NaN

    # Non-burnable border must never ignite -> NaN.
    assert np.all(np.isnan(arr[0, :]))
    assert np.all(np.isnan(arr[-1, :]))
    assert np.all(np.isnan(arr[:, 0]))
    assert np.all(np.isnan(arr[:, -1]))

    # Assumptions sidecar recorded in the bundle dir.
    sidecar = json.loads((run_dir / "bundle" / "pyretechnics_assumptions.json").read_text())
    assert sidecar["moisture_scenario"]["name"].startswith("scott_burgan_2005")
    assert sidecar["version"] == "2026.8.10"
    assert sidecar["results"]["cells_reached_within_horizon"] == int(finite.sum())


@requires_env
@pytest.mark.parametrize(
    ("wind_from", "wind", "slope", "aspect", "expect"),
    [
        (180.0, 8.0, 0.0, 0.0, "north"),  # southerly wind pushes fire north
        (0.0, 8.0, 0.0, 0.0, "south"),  # northerly wind pushes fire south
        (0.0, 0.0, 30.0, 180.0, "north"),  # no wind; slope faces south => upslope is north
    ],
)
def test_spread_direction_regression(
    tmp_path: Path, wind_from: float, wind: float, slope: float, aspect: float, expect: str
) -> None:
    """Regression (F-8, 2026-10-08): pyretechnics treats increasing row index as north; the
    wrapper must flip north-up bundles. Unflipped, every N-S spread direction was mirrored."""
    inputs = _scene_inputs(
        wind_from_deg=wind_from, wind_mps=wind, slope_deg=slope, aspect_deg=aspect
    )
    pred = _model(tmp_path).predict(inputs, HORIZON_H)
    rows = np.nonzero(pred.values > 0)[0]
    north_extent = IGN_Y - rows.min()  # north-up output: north = lower row index
    south_extent = rows.max() - IGN_Y
    if expect == "north":
        assert north_extent > south_extent, (north_extent, south_extent)
    else:
        assert south_extent > north_extent, (north_extent, south_extent)
