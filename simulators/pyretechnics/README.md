# pyretechnics fire-spread simulator adapter

[pyretechnics](https://github.com/pyregence/pyretechnics) is an open-source Python
reimplementation of the ELMFIRE/Rothermel surface + crown fire-spread physics with an
Eulerian level-set front tracker. This directory wires it into the repo's external-physics
adapter (`wildfire.modeling.physics.ExternalCommandPhysics`) as an out-of-process
simulator.

## Why a separate environment

pyretechnics pins **Python ~=3.11, numpy ~=1.26, rasterio ~=1.4.3**, which conflict with the
main repo (Python 3.12 + numpy 2). It therefore runs in its own virtualenv at
`simulators/pyretechnics/env/` (gitignored) and is invoked as a subprocess. The wrapper
(`run.py`) never imports the `wildfire` package; it only reads the simulator-agnostic
bundle (GeoTIFFs + `bundle.json`) and writes `arrival_time_h.tif`.

## Pinned, verified versions

Installed and read from source on 2026-10-08:

| package     | version |
|-------------|---------|
| pyretechnics| 2026.8.10 |
| numpy       | 1.26.4  |
| rasterio    | 1.4.x (~=1.4.3) |
| scipy       | 1.12.x  |
| Python      | 3.11    |

## Install

```bash
simulators/pyretechnics/install.sh      # needs `uv` and a Python 3.11
# override the interpreter with: PYRETECHNICS_PYTHON=/path/to/python3.11 simulators/pyretechnics/install.sh
```

## Run (via the main CLI)

```bash
python -m wildfire.modeling predict \
    --model external_physics \
    --model-config configs/physics_pyretechnics.yaml \
    --scene <scene_dir> --horizon-h 24
```

`run.py <bundle_dir> <output_tif>` can also be invoked directly with the env's python.

## Method

For each bundle the wrapper builds a pyretechnics space-time cube per input, ignites the
cells where `active_fire == 1`, and runs
`pyretechnics.eulerian_level_set.spread_fire_with_phi_field` (surface + crown spread via the
level-set burn function) for `horizon_h` from `as_of`. The resulting
`SpreadState.time_of_arrival` (minutes) is converted to hours after `as_of` and written as
`arrival_time_h.tif` (float32; NaN where the fire never arrives or arrives after the
horizon) on the exact bundle grid. Every assumption is also written to
`pyretechnics_assumptions.json` in the bundle directory.

### Temporal weather

HRRR forecast leads (`f00, f03, …` -> 3 h spacing) become the temporal bands of a
space-time cube; `band_duration` is taken from the lead spacing, and the last lead is held
constant if it ends before the horizon. pyretechnics refreshes weather inputs each band, so
wind actually varies in time. Non-weather inputs (terrain, fuel, canopy) are spatial and
constant over the run. If only one lead is present the weather is held constant (60-minute
bands).

## Unit and convention conversions

All conversions live in `translate.py` (pure, unit-tested in the main env). Verified against
`pyretechnics/eulerian_level_set.py::spread_fire_with_phi_field` (input docstring),
`pyretechnics/load_landfire.py::landfire_array_conversions`, and
`pyretechnics/conversion.py`.

| bundle input | bundle unit | pyretechnics expects | conversion |
|---|---|---|---|
| slope | degrees | rise/run ratio | `tan(radians(deg))` |
| aspect | degrees CW from grid north (downslope bearing) | degrees CW from North | identity (UTM grid north ≈ true north) |
| fuel_model (fbfm40) | Scott & Burgan 40 code | integer in `fuel_model_table` | identity; codes absent from the table (incl. NODATA) → 91 (NB1, non-burnable) |
| canopy_cover | percent | fraction 0–1 | `/100`, clipped |
| canopy_height / base_height | m | m | identity |
| canopy_bulk_density | kg/m³ | kg/m³ | identity |
| wind_speed_10m | m/s at 10 m | km/hr at 10 m | `×3.6`; pyretechnics does the 10 m → midflame reduction internally, so **no** manual midflame factor is applied |
| wind_from_direction | degrees (meteorological, FROM) | `upwind_direction`, degrees CW from North (FROM) | identity |
| fuel moisture | percent | ratio kg/kg | `/100` |

**Grid orientation.** pyretechnics' own loader (`load_landfire.py`) feeds rasterio-read
north-up arrays (row 0 = North, rows increase southward) straight into `SpaceTimeCube`
without a vertical flip; this wrapper does the same and writes the output in the same
orientation, so spread directionality matches the library's reference usage.

## Fuel-moisture assumptions

The scene has **no live fuel-moisture observations** and pyretechnics has **no 1000-h dead
input**, so:

- **Dead 100-h**: per-cell from gridMET `fm100_dminus1` (most recent day), `/100`. Where
  gridMET is missing, falls back to 8% (0.08).
- **gridMET fm1000** is carried in the bundle for provenance but **not consumed** (no
  pyretechnics 1000-h input).
- **Dead 1-h / 10-h, live herbaceous, live woody**: Scott & Burgan (2005), *Standard Fire
  Behavior Fuel Models* (RMRS-GTR-153), standardized fuel-moisture scenario **D2 "Low dead
  fuel moisture"**: 1-h 6%, 10-h 7%, live herbaceous 60%, live woody 90%.
- **Foliar moisture**: 100% (standard crown-fire default).

The exact scenario (including the citation) is recorded in `pyretechnics_assumptions.json`
for every run and can be changed in `translate.py::MoistureScenario`.

## Known limitations

- **Spotting disabled.** No temperature cube / `spot_config` is passed, so firebrand
  spotting is off. Enabling it would require a temperature cube and spotting parameters.
- **D2 is a dry scenario** and tends to over-predict spread (higher recall than precision);
  it is a defensible dry-season default, not a calibrated value.
- **Weather is piecewise-constant per 3 h band** (not interpolated between leads).
- Smoke-check metrics are diagnostics only, **not research claims**.

## Citation

Scott, J.H. & Burgan, R.E. 2005. *Standard Fire Behavior Fuel Models: A Comprehensive Set
for Use with Rothermel's Surface Fire Spread Model.* USDA Forest Service, RMRS-GTR-153.

pyretechnics: Pyregence Consortium, https://github.com/pyregence/pyretechnics (v2026.8.10).
