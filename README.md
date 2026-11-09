# Multimodal Wildfire Intelligence

Research code for a graduate computer vision project: learn a shared spatial representation
of the environment around a wildfire (optical imagery, terrain, fuels, thermal/active-fire
observations, weather), predict the near-term spatial fire state, and compare the learned
forecast with physics-based spread and a hybrid of the two, under held-out fires, years,
regions, and ecosystems.

This repository contains:
- the data foundation: scene construction, 11 providers, alignment, caching, provenance, leakage checks;
- three integrated physics simulators (pyretechnics, ELMFIRE, FARSITE);
- learned models: U-Net and pixel-logistic baselines, frozen Prithvi-EO foundation-model features, and a learned+physics hybrid;
- a 25-fire, 125-scene California experiment with held-out-fire and held-out-year results in [docs/RESULTS.md](docs/RESULTS.md);
- evaluation tooling and tests.

Results are preliminary: the dataset is small, and the CIs in RESULTS.md say how far to trust each comparison.

## 1. Research objective

For a fire at reference time `as_of`, build an aligned multimodal *scene* and predict which
cells burn in `(as_of, as_of + Δ]`. Compare: (1) learned multimodal models, (2) physics-based
spread, (3) hybrids, all scored identically against observed fire progression. The central
methodological risk is spatial/temporal leakage, which this codebase treats as a hard error
rather than a convention (see §11).

## 2. Architecture

```
YAML config ─► wildfire.data (providers → raw cache → alignment → derived layers)
                    │
                    ▼
              WildfireScene  (wildfire.core: one grid, inputs vs targets, provenance, as_of checks)
                    │  scene.inputs()  ← models never receive targets
                    ▼
            wildfire.modeling ─► SpatialPrediction (learned | physics | hybrid | baseline)
                    │
                    ▼
            wildfire.evaluation ─► EvaluationRecord (metrics + fire/region/year/ecosystem/horizon/model)
```

`data`, `modeling`, and `evaluation` depend only on `core`, never on each other; a test
enforces this. Details: [docs/TECHNICAL_ARCHITECTURE.md](docs/TECHNICAL_ARCHITECTURE.md).

## 3. Repository layout

```
configs/                    example_offline.yaml (fixtures, no network), example_scene.yaml (live)
docs/                       TECHNICAL_ARCHITECTURE.md, data_sources.md, agent_log.md
scripts/make_fixtures.py    regenerates the committed synthetic fixtures
src/wildfire/
  core/                     grid, temporal rules, layers, scene, prediction, IO, paths
  data/                     config, pipeline, alignment, terrain, derived, cache, http, CLI
    providers/              sentinel2, copernicus_dem, firms, local_raster (+ STAC client, raster I/O)
  modeling/                 interfaces (model/physics/hybrid protocols), baselines, registry, CLI
  evaluation/               metrics, evaluator, splits, reports, CLI
tests/unit/, tests/integration/, tests/fixtures/synthetic/
data/                       local data root (git-ignored)
```

## 4. Local setup

Python 3.11+ (developed and tested on 3.12.x, macOS arm64). rasterio wheels bundle GDAL, so no
system GDAL install is needed.

```bash
uv sync --extra dev && source .venv/bin/activate     # exact versions from uv.lock
# or, without uv: python3.12 -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"
cp .env.example .env   # keyed providers only (FIRMS, LANDFIRE); then: set -a; source .env; set +a
```

On NYU HPC / Colab the same commands work; set `WILDFIRE_DATA_DIR` to scratch storage.

## 5. Ingest a sample scene

Offline, on committed synthetic fixtures (no network, no keys):

```bash
python -m wildfire.data ingest --config configs/example_offline.yaml --overwrite
python -m wildfire.data inspect data/scenes/synthetic_fixture_2021-08-27T00
python -m wildfire.modeling predict --scene data/scenes/synthetic_fixture_2021-08-27T00 --model persistence
python -m wildfire.evaluation evaluate --scene data/scenes/synthetic_fixture_2021-08-27T00 \
    --experiment-id smoke --predictions data/predictions/synthetic_fixture_2021-08-27T00/*.json
```

Live (Caldor Fire 2021; ~2.5 min, tens of MB of windowed downloads):

```bash
python -m wildfire.data ingest --config configs/example_scene.yaml
```

Keyless layers (Sentinel-2 composite, Copernicus DEM, GOES fire, gridMET, fire history,
slope/aspect) are built immediately. Keyed layers are recorded under `missing` with the reason
until their key is set (see "API keys" below); without `FIRMS_MAP_KEY` there are no targets.
The newest Sentinel-2 acquisition over Caldor is 0.2 % clear (smoke); the default
`latest_clear`/`composite` selection skips it and logs every candidate's in-scene clear fraction.

### Datasets, splits, normalisation, physics

```bash
# fires from the NIFC incident catalogue -> dataset config (boxes centred on point of origin)
python -m wildfire.data fire-catalog --state US-CA --year 2021 --min-acres 100000 \
    --name ca_2021 --template example_scene.yaml --out configs/ca_2021.yaml
python -m wildfire.data build-dataset --config configs/ca_2021.yaml          # resumable
python -m wildfire.evaluation split --index data/datasets/ca_2021/index.jsonl \
    --strategy held_out_fire --test-fraction 0.3 --seed 0 --buffer-km 20 --out data/splits/ca_2021.json
python -m wildfire.modeling fit-normalization --index data/datasets/ca_2021/index.jsonl \
    --split data/splits/ca_2021.json --tensor-spec configs/tensor_spec_example.yaml --out data/norm/ca_2021.json
python -m wildfire.modeling predict --scene <scene_dir> --model external_physics \
    --model-config configs/physics_elmfire.yaml                    # or physics_pyretechnics / physics_farsite
python -m wildfire.modeling train --index data/datasets/ca_2021/index.jsonl \
    --split data/splits/ca_2021.json --tensor-spec configs/tensor_spec_example.yaml \
    --config configs/train_unet_example.yaml --out data/runs/unet_ca_2021   # needs pip install -e ".[learn]"
python -m wildfire.modeling predict --scene <scene_dir> --model learned --model-config <run.yaml with run_dir: ...>
```

Offline equivalent of the dataset steps: `configs/example_dataset_offline.yaml`.

### Physics simulators (optional, built locally)

```bash
simulators/pyretechnics/install.sh   # isolated Python 3.11 env (pyretechnics pins NumPy 1.26)
simulators/elmfire/install.sh        # needs gfortran + Open MPI (Homebrew: gcc, open-mpi)
simulators/farsite/install.sh        # needs a C++ toolchain + make
pytest -m simulator                  # contract + spread-direction tests for each built simulator
```

Each `simulators/<name>/README.md` documents the pinned version, unit and orientation
conventions (with source citations), and the fuel-moisture scenario used.

### Our model: learned spread automaton (`ours_ca`)

`src/wildfire/modeling/spread/ca.py` holds our model. It is a minimum-travel-time
(Huygens) fire-spread model whose per-cell rate of spread is learned end to end from our
multimodal inputs: fuels, canopy, fuel moisture, RH, ERC, burn history and Sentinel-2 NDVI/NBR.
Directional terms (wind speed, downwind and upslope alignment) are constrained to be
physically signed. The same model serves every scene and horizon, and the same equations
run in numpy (benchmark), torch (training) and the browser (`web/demo/sim.js`, real time);
`tests/integration/test_ca.py` checks that the three agree.

```bash
python -m wildfire.modeling fit-spread --index data/datasets/ca_all/index.jsonl \
    --split data/splits/fire.json --kind ca --name ours_ca-fire --horizon-h 24 \
    --device mps --out data/runs/fire/ours_ca      # ~4 min on Apple MPS; --device cpu is reproducible
```

### Train-fitted spread baselines and the interactive demo

```bash
# fit on each split's TRAIN fires, predict its test scenes (part of run_experiment --steps all)
python scripts/run_experiment.py --steps spread evaluate report
# or one model by hand
python -m wildfire.modeling fit-spread --index data/datasets/ca_all/index.jsonl \
    --split data/splits/fire.json --kind logistic --name front_logistic-fire --horizon-h 24 \
    --out data/runs/fire/front_logistic          # --kind buffer | wind_buffer | logistic [--physics-model pyretechnics]

# interactive map of every test fire: satellite + DEM shading, fuels, wind, current/observed
# fire, every model's forecast and TP/FP/FN errors rendered smoothly on the GPU, timeline
# playback, leaderboard with CIs, and a LIVE SIMULATION of our model (click to ignite,
# change the wind, watch the front spread in real time)
python scripts/build_demo.py --overwrite          # -> data/demo/ (git-ignored, ~tens of MB)
python -m http.server 8765 -d data/demo           # open http://localhost:8765
```

The demo is a static page (`web/demo/`, MapLibre GL from a pinned CDN URL, no build step).
Basemap, 3D-terrain and font tiles load from public CDNs; scene overlays are local.
Keys: space = play/pause, ←/→ = scene, e = forecast/error view, s = live simulation.

### API keys

| Variable | Needed for | Without it |
|---|---|---|
| `FIRMS_MAP_KEY` | `firms` API mode: active-fire input and **all targets** | layer recorded missing; no targets |
| `LANDFIRE_EMAIL` | `landfire_lfps` (LFPS job submission requires an email; see data_sources.md) | layer recorded missing |

Everything else is anonymous. Set keys in `.env` (`set -a; source .env; set +a`) and re-run
`pytest -m live` plus the live example.

The `-v` flag on any CLI enables debug logging. Logs state what is searched, downloaded,
read from cache, aligned, missing, and where the scene was written.

## 6. Caching and storage

```
data/raw/<provider>/<dataset>/<item>/<file>[.provenance.json]   clipped source bytes, native CRS
data/scenes/<scene_id>/scene.json + inputs/*.tif + targets/*.tif aligned scene
data/predictions/<scene_id>/<model>__<h>h.{tif,json}
data/evaluations/<experiment_id>/records.jsonl
```

Raw files are windowed clips of the source (never whole tiles), stored with a sidecar holding
URL, checksum, retrieval time, source CRS/resolution/bounds. A cache entry is reused only if
its checksum still matches; otherwise it is re-fetched. Paths are deterministic functions of
provider, dataset, item ID, and target grid, so re-running a config reuses data. Scenes
are written to a staging directory and swapped in; `--overwrite` is required to replace one.

## 7. Tests

```bash
pytest                 # offline suite (deselects live and simulator tests)
pytest -m live         # hits the real providers (FIRMS/LANDFIRE need .env keys)
pytest -m simulator    # needs simulators/*/install.sh
ruff check src tests && ruff format --check src tests && mypy
```

## 8. Implemented providers

| Modality | Providers |
|---|---|
| optical | `sentinel2_earthsearch`, `landsat_c2l2_planetary` |
| thermal | `landsat_c2l2_planetary` (`_lst`, K), `goes_fdc` (5-min fire detections/FRP) |
| terrain | `copernicus_dem_earthsearch` (global), `usgs_3dep_planetary` (US, 10 m); derived `slope`, `aspect` |
| fuels / canopy / vegetation | `landfire_lfps`, `wildland_almanac` (annual, California) |
| weather | `hrrr_aws` (forecast issued ≤ as_of, incl. soil moisture), `gridmet` (daily, incl. dead fuel moisture fm100/fm1000) |
| moisture | `smops_soil_moisture` (satellite), `lfmc_globe` (live fuel moisture field samples) |
| fire observations + labels | `firms` (VIIRS; inputs and targets), `goes_fdc` |
| disturbance history | `nifc_fire_history` (years since burn, burn count) |
| anything else | `local_raster` (declared metadata) |
Full details, limitations, and verification notes: [docs/data_sources.md](docs/data_sources.md).

## 9. Planned providers

SMAP soil moisture (needs Earthdata login), a gridded live-fuel-moisture product, MODIS.
Daily perimeter progression is not available from the public NIFC layers (final perimeters
only). See [docs/data_sources.md](docs/data_sources.md).

## 10. Known limitations

* Simulator moisture inputs are documented dry-season scenarios (no live fuel moisture data);
  simulators are not calibrated per fire.
* Learned models are reference baselines; the research architecture (foundation-model
  encoders, fusion) is not implemented yet.
* `available_at` is an *assumed* latency for Sentinel-2 (24 h), Landsat (7 d), FIRMS (3 h),
  HRRR (2 h), gridMET (24 h); GOES uses reported creation times.
* Optical masks (SCL, QA_PIXEL) have no smoke class.
* FIRMS footprints are axis-aligned rectangles (true VIIRS footprints are rotated and grow
  off-nadir). Absence of detection is not absence of fire (cloud, smoke, overpass gaps).
* Labels are FIRMS detections, not mapped perimeters; targets are "active-fire detected in
  window", not "burned area".
* Spatial buffers in splits use an equirectangular bbox distance (fine for 1-200 km).
* Copernicus DEM is a surface model (includes some canopy) referenced to EGM2008.
* Aspect is relative to grid north (UTM convergence not corrected).

## 11. Leakage and generalization warning

Read this before writing any training code.

* **Temporal.** Every layer records valid time, availability time, and how availability was
  determined. Inputs available after `as_of` are rejected when the scene is built *and* when
  it is loaded. Exemptions must be listed in `temporal_policy.exempt_layers` and are flagged in
  every downstream record. Watch for products that encode the fire itself: a LANDFIRE fuels
  release from after the fire contains its burn scar; daily weather aggregates (gridMET) for
  the as_of day include hours after as_of.
* **Spatial.** Never split pixels, patches, or scenes of one fire between train and test.
  `wildfire.evaluation.splits` assigns whole fires (held-out fire/year/region/ecosystem) and
  provides no random cell split. Report results on held-out splits next to any random-split
  number so the gap is visible.
* **Model access.** Models receive `scene.inputs()`, which does not contain targets.

## 12. Where model code goes

`src/wildfire/modeling/`. Implement `WildfireModel`, `PhysicsSpreadModel`, or `HybridModel`
from `interfaces.py`, register runnable models in `registry.py`. `tensors.py` turns scenes into
fixed-layout arrays with train-only normalisation; `physics/` holds the simulator bundle and
external-process adapter. Planned subpackages (`encoders/`, `fusion/`, `heads/`, `hybrid/`)
are created when there is code for them. `baselines.py` holds the persistence baseline.
`spread/` holds deterministic, train-fitted spread baselines on engineered fire-relative
features (distance to the fire, downwind/upslope alignment, fuels, moisture): an L2 logistic
model (optionally with a physics forecast as a feature) and a wind-stretched buffer, each with
its model-selection choice (decision threshold, radius, downwind reach) made on training fires.

## 13. Where evaluation code goes

`src/wildfire/evaluation/`: `metrics.py` (IoU/Dice/precision/recall, Brier, ECE, boundary
distances), `evaluator.py` (scene-level comparison producing `EvaluationRecord`s with regime
`strata`; `new_*` metrics on cells not burning at as_of, `far_*` on those > 500 m from the
current fire), `strata.py`, `splits.py` (fire-level splits + spatial(-temporal) buffer), `reports.py`
(aggregation by any metadata key or `strata.<name>`, pooled calibration).

## Agent use

This project follows the course Agent Track. Log agent-assisted work in
[docs/agent_log.md](docs/agent_log.md).
