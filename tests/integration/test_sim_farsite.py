"""Integration test for the command-line FARSITE external-physics simulator.

Marked ``simulator``: deselected by default, runs only with ``pytest -m simulator`` once the
binary is built (simulators/farsite/install.sh). It drives the FULL path --
export_bundle -> subprocess run.py (FARSITE) -> read back -- on a small synthetic scene and
asserts the output contract plus an empirical spread-direction regression.

The synthetic scene is portable (no machine-specific data root): a flat 80x80 grid of
burnable grass (Scott & Burgan GR2 = 102) with a one-cell non-burnable border, a single
central ignition, and a steady wind. An 80x80 domain at 30 m is large enough that a 2 h
horizon keeps the fire well inside the border, so unreached cells stay NaN and the
north/south/east asymmetry reflects physics, not clipping.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
import rasterio

from wildfire.core.grid import GridSpec
from wildfire.core.layers import BandInfo, Layer, LayerMeta, LayerRole, ValueKind
from wildfire.core.provenance import Provenance
from wildfire.core.scene import SceneInputs, SceneSpec
from wildfire.core.temporal import AvailabilityBasis, TemporalInfo, TemporalKind
from wildfire.modeling.physics import BandRef, ExternalCommandPhysics, PhysicsInputMap

pytestmark = pytest.mark.simulator

REPO = Path(__file__).resolve().parents[2]
RUN_PY = REPO / "simulators" / "farsite" / "run.py"
FARSITE_BIN = REPO / "simulators" / "farsite" / "build" / "TestFARSITE"
VENV_PY = REPO / ".venv" / "bin" / "python"
RUNNER_PY = VENV_PY if VENV_PY.is_file() else Path("python3")

requires_binary = pytest.mark.skipif(
    not FARSITE_BIN.is_file(),
    reason="FARSITE binary not built; run simulators/farsite/install.sh",
)

AS_OF = datetime(2021, 8, 29, 0, 0, tzinfo=UTC)
H, W = 80, 80
HORIZON_H = 2.0
BURNABLE = 102  # Scott & Burgan GR2 (grass)
NONBURNABLE = 91  # NB1
IGN_Y, IGN_X = 40, 40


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
        scene_id="farsite_it",
        fire_id="farsite_fire",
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

    # Steady wind, two 3-hourly forecast leads (enough to span a 2 h horizon).
    wx = np.empty((8, H, W), dtype=np.float32)
    for i, val in enumerate(
        (wind_mps, wind_from_deg, 303.0, 20.0, wind_mps, wind_from_deg, 303.0, 20.0)
    ):
        wx[i] = val
    weather_bands = (
        BandInfo(name="wind_speed_f00", units="m s-1"),
        BandInfo(name="wind_from_direction_f00", units="degree"),
        BandInfo(name="t2m_f00", units="K"),
        BandInfo(name="rh2m_f00", units="%"),
        BandInfo(name="wind_speed_f03", units="m s-1"),
        BandInfo(name="wind_from_direction_f03", units="degree"),
        BandInfo(name="t2m_f03", units="K"),
        BandInfo(name="rh2m_f03", units="%"),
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
        name="farsite",
        version="mbedward-4537d60",
        command=(str(RUNNER_PY), str(RUN_PY), "{bundle}", "{output}"),
        inputs_map=inputs_map,
        workdir=workdir,
        timeout_s=900,
    )


@requires_binary
def test_farsite_output_contract_and_sanity(tmp_path: Path) -> None:
    model = _model(tmp_path)
    inputs = _scene_inputs(wind_from_deg=270.0, wind_mps=5.0)
    pred = model.predict(inputs, HORIZON_H)

    assert pred.values.shape == (H, W)
    assert pred.meta.model_family.value == "physics"
    assert pred.values[IGN_Y, IGN_X] == 1  # ignition burns

    run_dir = tmp_path / "farsite_it__2h"
    arrival_tif = run_dir / "arrival_time_h.tif"
    assert arrival_tif.is_file()
    with rasterio.open(arrival_tif) as src:
        arr = src.read(1)
        assert src.dtypes[0] == "float32"
        assert (src.height, src.width) == (H, W)

    finite = np.isfinite(arr)
    assert arr[IGN_Y, IGN_X] == pytest.approx(0.0)  # ignition at t=0
    assert arr[finite].min() >= 0.0  # no negative arrival
    assert arr[finite].max() <= HORIZON_H + 1e-3  # nothing past the horizon

    # Spread beyond the single ignition cell, but the domain did not fill.
    assert finite.sum() > 1
    assert finite.sum() < H * W

    # Fire stayed interior -> the non-burnable border is unreached (NaN).
    assert np.all(np.isnan(arr[0, :]))
    assert np.all(np.isnan(arr[-1, :]))
    assert np.all(np.isnan(arr[:, 0]))
    assert np.all(np.isnan(arr[:, -1]))

    sidecar = json.loads((run_dir / "bundle" / "farsite_assumptions.json").read_text())
    assert sidecar["moisture_scenario"]["name"].startswith("scott_burgan_2005")
    assert sidecar["lcp"]["header_bytes"] == 7316
    assert sidecar["dead_100hr_used_pct"] == 8  # gridMET fm100 area-mean (8%)
    assert sidecar["results"]["cells_reached_within_horizon"] == int(finite.sum())


@requires_binary
@pytest.mark.parametrize(
    ("wind_from", "wind", "slope", "aspect", "axis", "expect"),
    [
        (180.0, 5.0, 0.0, 0.0, "ns", "north"),  # southerly wind pushes fire north
        (0.0, 5.0, 0.0, 0.0, "ns", "south"),  # northerly wind pushes fire south
        (270.0, 5.0, 0.0, 0.0, "ew", "east"),  # westerly wind pushes fire east
        (0.0, 0.0, 30.0, 180.0, "ns", "north"),  # no wind; aspect 180 => upslope is north
    ],
)
def test_spread_direction_regression(
    tmp_path: Path,
    wind_from: float,
    wind: float,
    slope: float,
    aspect: float,
    axis: str,
    expect: str,
) -> None:
    """Empirical orientation guard (2026-10-08). Exercises every convention where a flip or
    sign error would silently mirror spread: the LCP row order (north-up, no flip) and UTM
    bounds, the aspect azimuth encoding (AUnits=2), the RAWS wind-from-direction convention,
    and the ArrivalTime.asc read-back. Source citations are in simulators/farsite/README.md.

    FARSITE spreads toward the DOWNWIND direction, so wind FROM 180 (south) drives the fire
    north; aspect 180 faces south, so the upslope direction is north.
    """
    inputs = _scene_inputs(
        wind_from_deg=wind_from, wind_mps=wind, slope_deg=slope, aspect_deg=aspect
    )
    pred = _model(tmp_path).predict(inputs, HORIZON_H)
    ys, xs = np.nonzero(pred.values > 0)
    assert ys.size > 1, "fire did not spread"
    if axis == "ns":
        # North-up output: north = lower row index.
        north_extent = IGN_Y - ys.min()
        south_extent = ys.max() - IGN_Y
        if expect == "north":
            assert north_extent > south_extent, (north_extent, south_extent)
        else:
            assert south_extent > north_extent, (north_extent, south_extent)
    else:
        # East = higher column index.
        west_extent = IGN_X - xs.min()
        east_extent = xs.max() - IGN_X
        assert east_extent > west_extent, (east_extent, west_extent)
