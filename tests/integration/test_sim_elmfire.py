"""Integration test for the ELMFIRE external-physics simulator.

Marked ``simulator``: deselected by default, run with ``pytest -m simulator`` once
the binary exists (simulators/elmfire/install.sh). It drives the FULL path --
export_bundle -> subprocess run.py (ELMFIRE) -> read back -- on a portable
synthetic scene and asserts the output contract, physical sanity, and -- critically
-- spread-direction orientation on our north-up ``arrival_time_h.tif`` output.

Orientation matters because ELMFIRE is georeferenced (it maps array rows to
northing via the ENVI map-info / geotransform), so north-up bundles must stay
north-up with NO array flip. The regression below would catch any flip the wrapper
introduced: a vertical flip of the output swaps north/south extents and fails.
"""

from __future__ import annotations

import json
import sys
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
RUN_PY = REPO / "simulators" / "elmfire" / "run.py"
ELMFIRE_BIN = REPO / "simulators" / "elmfire" / "build" / "elmfire"
PYTHON = sys.executable

requires_binary = pytest.mark.skipif(
    not ELMFIRE_BIN.is_file(),
    reason="ELMFIRE binary not built; run simulators/elmfire/install.sh",
)

AS_OF = datetime(2021, 8, 29, 0, 0, tzinfo=UTC)
H, W = 80, 80
BURNABLE = 102  # Scott & Burgan GR2 (grass)
NONBURNABLE = 91  # NB1
IGN_Y, IGN_X = 40, 40


def _static() -> TemporalInfo:
    return TemporalInfo(
        kind=TemporalKind.STATIC_INVARIANT,
        availability_basis=AvailabilityBasis.NOT_APPLICABLE,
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
    wind_mps: float = 9.0,
    slope_deg: float = 0.0,
    aspect_deg: float = 0.0,
) -> SceneInputs:
    grid = GridSpec(
        crs="EPSG:32610", resolution_m=30.0, west=750000.0, north=4290000.0, width=W, height=H
    )
    spec = SceneSpec(
        scene_id="elmfire_it",
        fire_id="elmfire_fire",
        as_of=AS_OF,
        grid=grid,
        target_horizons_h=(1.0,),
        region="r",
        ecosystem="e",
    )
    zeros = np.zeros((1, H, W), dtype=np.float32)

    fuel = np.full((1, H, W), BURNABLE, dtype=np.int32)
    fuel[:, :2, :] = fuel[:, -2:, :] = fuel[:, :, :2] = fuel[:, :, -2:] = NONBURNABLE
    ignition = np.zeros((1, H, W), dtype=np.uint8)
    ignition[0, IGN_Y, IGN_X] = 1

    canopy = np.zeros((4, H, W), dtype=np.float32)  # treeless -> surface fire only
    canopy_bands = (
        BandInfo(name="canopy_cover", units="percent"),
        BandInfo(name="canopy_height", units="m"),
        BandInfo(name="canopy_base_height", units="m"),
        BandInfo(name="canopy_bulk_density", units="kg/m3"),
    )

    # Two 3-hourly forecast leads of steady weather.
    wx = np.empty((8, H, W), dtype=np.float32)
    wx[0] = wx[4] = wind_mps  # wind_speed_f00 / f03
    wx[1] = wx[5] = wind_from_deg  # wind_from_direction_f00 / f03
    wx[2] = wx[6] = 305.0  # t2m (K) ~ 32 C
    wx[3] = wx[7] = 15.0  # rh2m (%)
    weather_bands = (
        BandInfo(name="wind_speed_f00", units="m s-1"),
        BandInfo(name="wind_from_direction_f00", units="degree"),
        BandInfo(name="t2m_f00", units="K"),
        BandInfo(name="rh2m_f00", units="percent"),
        BandInfo(name="wind_speed_f03", units="m s-1"),
        BandInfo(name="wind_from_direction_f03", units="degree"),
        BandInfo(name="t2m_f03", units="K"),
        BandInfo(name="rh2m_f03", units="percent"),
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
        name="elmfire",
        version="1.1",
        command=(PYTHON, str(RUN_PY), "{bundle}", "{output}"),
        inputs_map=inputs_map,
        workdir=workdir,
        timeout_s=1200,
    )


@requires_binary
def test_elmfire_output_contract_and_sanity(tmp_path: Path) -> None:
    model = _model(tmp_path)
    pred = model.predict(_scene_inputs(), 1.0)

    assert pred.values.shape == (H, W)
    assert pred.meta.model_family.value == "physics"
    assert pred.values[IGN_Y, IGN_X] == 1  # ignition burns

    run_dir = tmp_path / "elmfire_it__1h"
    arrival_tif = run_dir / "arrival_time_h.tif"
    assert arrival_tif.is_file()
    with rasterio.open(arrival_tif) as src:
        arr = src.read(1)
        assert src.dtypes[0] == "float32"
        assert (src.height, src.width) == (H, W)

    finite = np.isfinite(arr)
    assert arr[IGN_Y, IGN_X] == pytest.approx(0.0)  # ignition at t=0
    assert arr[finite].min() >= 0.0  # no negative arrival times
    assert arr[finite].max() <= 1.0 + 1e-3  # nothing past the horizon
    assert finite.sum() > 1  # spread beyond the ignition cell
    assert finite.sum() < H * W  # did not fill the grid

    # Non-burnable border never ignites -> NaN.
    assert np.all(np.isnan(arr[0, :]))
    assert np.all(np.isnan(arr[-1, :]))
    assert np.all(np.isnan(arr[:, 0]))
    assert np.all(np.isnan(arr[:, -1]))

    # Assumptions sidecar recorded next to the ELMFIRE inputs.
    sidecar_path = run_dir / "bundle" / "elmfire_work" / "elmfire_assumptions.json"
    sidecar = json.loads(sidecar_path.read_text())
    assert sidecar["deterministic"]["num_ensemble_members"] == 1
    assert sidecar["surface_spread_model"] == "ROTHERMEL"


@requires_binary
@pytest.mark.parametrize(
    ("wind_from", "wind", "slope", "aspect", "horizon_h", "expect"),
    [
        (180.0, 9.0, 0.0, 0.0, 0.75, "north"),  # southerly wind pushes fire north
        (0.0, 9.0, 0.0, 0.0, 0.75, "south"),  # northerly wind pushes fire south
        (270.0, 9.0, 0.0, 0.0, 0.75, "east"),  # westerly wind pushes fire east
        (90.0, 9.0, 0.0, 0.0, 0.75, "west"),  # easterly wind pushes fire west
        (0.0, 0.0, 30.0, 180.0, 1.5, "north"),  # no wind; slope faces south => upslope north
    ],
)
def test_spread_direction_regression(
    tmp_path: Path,
    wind_from: float,
    wind: float,
    slope: float,
    aspect: float,
    horizon_h: float,
    expect: str,
) -> None:
    """ELMFIRE is georeferenced: north-up in -> north-up out, no flip.

    north-up output => north = lower row index, east = higher column index. A
    wrapper that flipped the input or output array would mirror these and fail.
    Verified empirically against the binary; mutation-checked by injecting a flip.
    """
    inputs = _scene_inputs(
        wind_from_deg=wind_from, wind_mps=wind, slope_deg=slope, aspect_deg=aspect
    )
    pred = _model(tmp_path).predict(inputs, horizon_h)
    rows, cols = np.nonzero(pred.values > 0)
    north = IGN_Y - rows.min()
    south = rows.max() - IGN_Y
    east = cols.max() - IGN_X
    west = IGN_X - cols.min()
    if expect == "north":
        assert north > south, (north, south)
    elif expect == "south":
        assert south > north, (north, south)
    elif expect == "east":
        assert east > west, (east, west)
    else:
        assert west > east, (east, west)
