# FARSITE adapter

Runs the USFS Missoula Fire Sciences Laboratory **command-line FARSITE** (`TestFARSITE`) as a physics baseline through `wildfire.modeling.physics.ExternalCommandPhysics`.

The official FARSITE is Windows-only: FARSITE4 is discontinued and FARSITE now ships inside FlamMap 6. This adapter builds the public-domain command-line source natively on macOS/Linux.

## Source and build

| | |
|---|---|
| Source | <https://github.com/mbedward/farsite>: the FireLab/Assembla command-line FARSITE with GDAL/WindNinja stripped |
| Pinned commit | `4537d60ab013fa91d0b49d8efb385ffb1b3ddd13` |
| Licence | `src/LICENSE`: "NOT SUBJECT TO COPYRIGHT PROTECTION AND IS IN THE PUBLIC DOMAIN" (US Government work) |
| Build | `simulators/farsite/install.sh`: clones into `src/`, applies `patches/apply_macos_patches.py`, runs `make`, and installs `build/TestFARSITE`. `src/` and `build/` are git-ignored. |

Patches (idempotent; see the comments in `apply_macos_patches.py`):
- **macOS arm64 build fixes.**
- **Edge-of-domain crash fix (upstream bug, not macOS-specific).** `GetStationNumber` does not clamp the station-grid index, so an ignition or perimeter vertex on the far landscape edge reads one cell past `grid.Grid[]`, then dereferences station −1 and segfaults in `GetWindSpeed`. Any fire that reaches the domain boundary triggers it. The patch clamps the index; with the uniform single-station grid every cell maps to station 1.

## Usage

```bash
simulators/farsite/install.sh
python -m wildfire.modeling predict --scene <scene_dir> --model external_physics \
    --model-config configs/physics_farsite.yaml --horizon-h 24
```

`run.py <bundle_dir> <output_tif>` does three things:
1. writes the LCP, the `.input` file and the ignition shapefile from the bundle;
2. runs `TestFARSITE`;
3. converts `<out>_ArrivalTime.asc` to `arrival_time_h.tif`: float32, hours after as_of, NaN where the fire never arrived, on the exact bundle grid.

`run.py` does not import the `wildfire` package.

## Input translation (verified against the pinned source; details and line references in `translate.py`)

| Input | Encoding |
|---|---|
| LCP header | 7316 bytes, written field by field (no padding), little-endian |
| Crown/ground fuels | `CrownFuels=21`, `GroundFuels=20` → 8 shorts per cell: elevation, slope, aspect, fuel, cover, height, base, density |
| Cell order | rows north → south, columns west → east (north-up, **no flip**) |
| Units | elevation m (`EUnits=0`); slope ° (`SUnits=0`); aspect azimuth ° (`AUnits=2`, equals our downslope bearing clockwise from grid north); cover % (`CUnits=1`); CH/CBH m×10 (`HUnits`/`BUnits=1`); CBD kg m⁻³×100 (`PUnits=1`) |
| Fuel models | Scott & Burgan 40 codes pass through the default identity conversion; 91–99 are non-burnable; LCP nodata is −9999 |
| Weather | inline `RAWS` block, `RAWS_UNITS: English`: °F, % RH, inches/h, **mph at 20 ft**, direction the wind blows **FROM**, cloud % |
| Wind height | 10 m → 20 ft by dividing by 1.15, FARSITE's own metric reduction (`icf_input.cpp`) |
| Weather stream | one area-mean stream from the HRRR leads; FARSITE's command-line RAWS input is single-station |
| Ignition | polygon shapefile from `active_fire`; only burnable cells ignite |
| Output | ESRI ASCII grid, **minutes** since start, −9999 = not reached |

## Fuel moisture assumptions

The scene has no live fuel moisture, so a documented scenario is used. The values below are also written per run to `farsite_assumptions.json`.

- **Dead 100 h:** gridMET `fm100_dminus1` (scene mean, rounded).
- **Dead 1 h, 10 h, live herbaceous, live woody:** Scott & Burgan (2005), RMRS-GTR-153, standardized scenario **D2 (low dead fuel moisture)**.

This is a dry-season default. It is not calibrated, and over-prediction should be expected.

## Orientation guard

`tests/integration/test_sim_farsite.py::test_spread_direction_regression` runs flat, uniform grass with a single central ignition and asserts:

| Case | Expected spread |
|---|---|
| wind FROM 180° | north |
| wind FROM 0° | south |
| wind FROM 270° | east |
| no wind, 30° slope facing south | north (upslope) |

On 2026-10-08 the test was mutation-checked: reversing the arrival read-back row order makes the 3 north–south cases fail.

## Smoke run

Caldor 2021-08-29T00Z, 303×380 cells at 30 m, 24 h horizon: about 24 s wall time. This is a pipeline check, not a result.
