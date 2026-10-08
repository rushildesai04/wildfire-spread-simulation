# ELMFIRE physics adapter

[ELMFIRE](https://github.com/lautenberger/elmfire) (Eulerian Level-set Model of
FIRE spread) coupled to this repo's simulator-agnostic physics bundle. The
adapter builds the Fortran binary from a pinned commit, translates a bundle into
ELMFIRE inputs + an `elmfire.data` namelist, runs a **deterministic single
realisation**, and converts ELMFIRE's time-of-arrival output to the bundle
contract `arrival_time_h.tif` (hours after `as_of`; `NaN` = not reached) on the
exact bundle grid.

Pinned source: `lautenberger/elmfire` commit
`cbf924a7bce2023105ab498fc255a8925e410646` (repo `VERSION` = 1.1).

## Layout

| Path | Role |
|---|---|
| `install.sh` | clone the pinned commit into `src/` (git-ignored), build `build/elmfire` (git-ignored) |
| `run.py` | wrapper: `run.py <bundle_dir> <output_tif>`; runs under the main `.venv` but never imports `wildfire` |
| `translate.py` | pure input-translation helpers (NumPy/rasterio only), unit-tested offline |
| `../../configs/physics_elmfire.yaml` | model-config for `--model external_physics` |

## Build

```bash
simulators/elmfire/install.sh
```

Requires the Homebrew toolchain already on PATH: `gfortran`, `mpifort`
(open-mpi). No system packages are installed.

**macOS arm64 fix.** ELMFIRE's upstream GNU makefile
(`src/build/linux/Makefile_elmfire`, target `gnu_mpi_linux`) passes `-unroll`,
which is an **Intel ifort** flag. gfortran/gcc parse `-unroll` as `-u nroll`
("force symbol `nroll` undefined"). GNU `ld` silently ignores an unreferenced
forced-undefined symbol; Apple `ld64` treats it as a hard error
(`Undefined symbols for architecture arm64: "nroll"`). `install.sh` therefore
compiles with an explicit flag set that omits `-unroll`; every other flag matches
the upstream target:

```
-O3 -frecord-marker=4 -ffree-line-length-none -cpp -march=native -ffpe-summary=none
-D_SMOKE -D_WUI -D_UMDSPOTTING -D_SUPPRESSION
```

Objects are compiled in the module-dependency order from
`src/build/linux/make_gnu.sh` and linked into `build/elmfire` with `mpifort`.

### Runtime GDAL requirement (and the shim)

This ELMFIRE commit shells out to the GDAL command-line tools, unconditionally
for grid metadata:

| Tool | Call site (in `src/build/source/`) | Purpose |
|---|---|---|
| `gdalinfo` | `elmfire_subs.f90:1944` (`read_geotiff_meta_gdalinfo`, called from `elmfire.f90:164`) | analysis grid size/origin/pixel size/units |
| `gdalsrsinfo -o epsg` | `elmfire_subs.f90:1970` | EPSG of the analysis grid |
| `gdal_translate` | `elmfire_io.f90:461,1132,1641,1002-1060` | GeoTIFF ⇄ ENVI BSQ, and `CONVERT_TO_GEOTIFF` output |
| `gdaltransform` | `elmfire_subs.f90:1846` (`XY_TO_LATLON`, from `SUNRISE_SUNSET_CALCS`) | projected → lat/lon for the solar sunrise/sunset calc |

The GDAL CLIs are not present in this project's environment. Rather than install
them globally, `run.py` materialises a tiny **rasterio-backed shim** for these
four tools into the run's work directory and points ELMFIRE at it
(`PATH_TO_GDAL` + `PATH`). The shim is exercised end-to-end by the integration
test. If you prefer the upstream-supported environment, ELMFIRE ships a
`Dockerfile` (`src/Dockerfile`) with the full GDAL toolchain; set
`ELMFIRE_BIN`/`ELMFIRE_MPIRUN` and run the binary inside that image instead —
the translation, namelist and output-conversion code is unchanged.

## Verified input conventions (with source citations)

All facts below were read from the pinned source, not assumed.

### Fuel / topography rasters and units

ELMFIRE reads either a stacked `landscape.tif` (bands 1=DEM, 2=SLP, 3=ASP,
4=FBFM, 5=CC, 6=CH, 7=CBH, 8=CBD — `src/build/linux/.../functions.sh`
`create_landscape`, and `elmfire_io.f90:99-100,484-523`) or individual rasters
(`ASP_FILENAME`, `DEM_FILENAME`, …). We use the individual-raster form.

| Raster | Units ELMFIRE expects | Scale flag (default) | Source |
|---|---|---|---|
| DEM | metres | — | |
| SLP | degrees | — | |
| ASP | degrees, **downslope azimuth** (clockwise from grid north) | — | `elmfire_init.f90` trig `sin(asp-180)`/`cos(asp-180)` → upslope |
| FBFM | Scott & Burgan class (int) | — | |
| CC | percent | `CC_IN_PERCENT=.TRUE.` | `elmfire_io.f90:513`, `elmfire_namelists.f90:160` |
| CH | metres × 10 | `CH_TIMES_10=.TRUE.` | `elmfire_io.f90:523`, `elmfire_namelists.f90:162` |
| CBH | metres × 10 | `CBH_TIMES_10=.TRUE.` | `elmfire_io.f90:490`, `elmfire_namelists.f90:158` |
| CBD | kg/m³ × 100 | `CBD_TIMES_100=.TRUE.` | `elmfire_io.f90:502`, `elmfire_namelists.f90:156` |
| ADJ | spread-rate adjustment factor (we write 1.0) | — | |

The bundle carries canopy in SI units (m, kg/m³, %), so `translate.py`
re-encodes CH/CBH to m×10 and CBD to kg/m³×100 (raw LANDFIRE encoding) to match.

### Weather (transient, one band per forecast lead)

| Raster | Units ELMFIRE expects | Source |
|---|---|---|
| WS | **mph at 20 ft** (× 0.447 → m/s inside the model) | `elmfire_spread_rate.f90:454` |
| WD | degrees, direction the wind blows **FROM**, grid-north relative | `elmfire_spread_rate.f90:245-246` (`WSX=WS·sin(WD+π)`, so WD=0 blows toward south) |
| M1/M10/M100 | percent | `DEAD_MC_IN_PERCENT=.TRUE.` (`elmfire_io.f90:249`, `elmfire_namelists.f90:175`) |
| MLH/MLW | percent | `LIVE_MC_IN_PERCENT=.TRUE.` (`elmfire_namelists.f90:176`) |

`DT_METEOROLOGY` is the lead spacing in seconds; `NUM_METEOROLOGY_TIMES` the band
count. The HRRR bundle supplies leads f00…f24 every 3 h → `DT_METEOROLOGY=10800`.

**20-ft wind derivation.** HRRR gives a 10-m wind. We reduce it with the neutral
log wind profile `U(z)=(u*/k)ln(z/z0)`, so
`U(6.096 m)/U(10 m)=ln(6.096/z0)/ln(10/z0)` (Albini & Baughman 1979; 20 ft =
6.096 m), with open-terrain roughness `z0 = 0.03 m` (factor ≈ 0.915), then m/s →
mph. `z0` and the factor are recorded in the run sidecar.

**Wind / aspect orientation** — empirically verified against the binary (see
"Orientation" below), not assumed.

### Fuel moisture (no live moisture in the scene)

| Field | Value | Source / assumption |
|---|---|---|
| 1 h dead | Fosberg/Simard (1968) EMC from forecast T (°F) & RH (%) | standard NWCG fine-dead-fuel EMC |
| 10 h dead | EMC + 1 % | NWCG rule of thumb (larger fuels lag slightly wetter) |
| 100 h dead | gridMET `fm100_dminus1` if present, else EMC + 2 % | scene `weather_daily` |
| live herbaceous | 30 % | Scott & Burgan 2005 (RMRS-GTR-153) fully-cured/dry scenario |
| live woody | 60 % | Scott & Burgan 2005 fully-cured/dry scenario |
| foliar MC (crown) | 100 % (`USE_CONSTANT_FMC=.TRUE.`) | typical late-season value |

All of these are recorded per run in `elmfire_work/elmfire_assumptions.json`.

### Ignition (PHI field)

ELMFIRE ignites from a signed level-set field: unburned cells `+1`, the initial
burned area `≤ 0`. It recognises the grid when `any(PHI0 > 0)`
(`elmfire_init.f90:259`) and marks every `PHI ≤ 0` cell burned at
`SIMULATION_TSTART` (`elmfire_level_set.f90:512,539`). `translate.py` builds this
field from the `active_fire` mask (`== 1` → `-1`, else `+1`).

### Output

`DUMP_TIME_OF_ARRIVAL=.TRUE.` writes
`time_of_arrival_<member>_<tstop>.{bil,tif}` in the outputs directory
(`elmfire_io.f90:2693-2700`). Values are **seconds** (ignition = 0; unreached =
raster nodata `-9999`; `TIME_OF_ARRIVAL` initialises to -1 in
`elmfire_level_set.f90:207`). The wrapper converts seconds → hours, maps nodata
and any residual negative sentinel to `NaN`, and writes `arrival_time_h.tif` on
the exact bundle grid.

### Determinism

Single realisation, no stochastic terms: `NUM_ENSEMBLE_MEMBERS=1`,
`RANDOMIZE_RANDOM_SEED=.FALSE.`, `WIND_FLUCTUATIONS=.FALSE.`,
`ENABLE_SPOTTING=.FALSE.`, `NUM_RASTERS_TO_PERTURB=0`, fixed `SEED`. Surface
spread model is the default Rothermel. `USE_BSQ_XML_HEADER=.FALSE.` selects the
plain ENVI `.hdr` parser (`PARSE_ENVI_HEADER`, `elmfire_io.f90`) which matches
rasterio-written headers; the wrapper pre-generates ENVI BSQ inputs with rasterio
so no GeoTIFF→ENVI conversion is required at read time.

## Orientation (row order, grid convention) — empirically verified

GeoTIFF/ENVI inputs here are **north-up**: array row 0 = northernmost row, with a
negative-dy geotransform. ELMFIRE is georeferenced — it derives the analysis grid
from the ENVI `map info` / geotransform (`PARSE_MAP_INFO`, `elmfire_io.f90`) and
writes output with the same georeferencing — so **north-up in → north-up out, no
array flip**. (This is unlike libraries that index raw arrays with row = north.)

Verified against the compiled binary on a synthetic flat grid with a central
ignition and a non-burnable border (see
`tests/integration/test_sim_elmfire.py::test_spread_direction_regression`):

| Case | Expected | Result (N/S/E/W cell extent) |
|---|---|---|
| wind FROM 180° (south wind) | north | N=28 ≫ S=3 |
| wind FROM 0° (north wind) | south | S=27 ≫ N=3 |
| wind FROM 270° (west wind) | east | E=27 ≫ W=3 |
| wind FROM 90° (east wind) | west | W=28 ≫ E=3 |
| zero wind, slope 30°, aspect 180° (faces south → upslope north) | north | N=28 ≫ S=6 |

On the north-up output, north = lower row index and east = higher column index.
The regression is mutation-checked: injecting a vertical flip into the wrapper's
output flips the N/S extents and fails the north/south/slope cases (confirmed,
then reverted).

## Running

```bash
# Build once:
simulators/elmfire/install.sh

# Predict + evaluate (smoke):
python -m wildfire.modeling --data-dir <DATA> predict \
  --model external_physics --model-config configs/physics_elmfire.yaml \
  --scene <SCENE_DIR> --horizon-h 24
python -m wildfire.evaluation --data-dir <DATA> evaluate \
  --scene <SCENE_DIR> --predictions <PRED>.json --experiment-id elmfire_smoke

# Tests:
.venv/bin/pytest -q                                              # offline, green
.venv/bin/pytest -q -m simulator tests/integration/test_sim_elmfire.py
```

Environment overrides: `ELMFIRE_BIN` (binary path), `ELMFIRE_MPIRUN` (run via
`mpirun -np 1` instead of directly). A single rank runs standalone; the wrapper
restores `HOME`/`TMPDIR` for Open MPI because the physics adapter passes a
minimal (PATH-only) environment to the subprocess.
