# Technical Architecture: Multimodal Wildfire Intelligence

This is the reference for how the repository is built: package structure, the scene data model, temporal and spatial guarantees, every data source, and the dataset, model, physics and evaluation layers. Read it before changing anything on the data path.

Companion documents: [README](../README.md) (setup and commands), [data_sources.md](data_sources.md) (per-provider access details and verification notes), [agent_log.md](agent_log.md) (Agent Track log).

State as of 2026-10-08:
- 14 data providers, all verified live (FIRMS and LANDFIRE with keys from `.env`).
- Satellite foundation-model features (frozen Prithvi-EO-1.0-100M) and a learned+physics hybrid.
- A 25-fire, 125-scene California experiment with results in [RESULTS.md](RESULTS.md).
- Three physics simulators integrated and verified on real data: pyretechnics, ELMFIRE, FARSITE.
- Reference learned baselines implemented (U-Net, pixel logistic) with leakage-safe training.
- Dataset, split, tensor and evaluation tooling implemented.
- No research results exist yet: only single-scene smoke runs.

---

## 1. Purpose and scope

For a wildfire at reference time `as_of`, the system builds a geographically and temporally aligned **scene** of the surrounding environment, then predicts which cells burn in `(as_of, as_of + horizon]`.

Three families of predictors are compared on identical terms:
- learned multimodal models;
- physics-based spread simulators;
- hybrids of the two.

Each is scored under held-out fires, years, regions and ecosystems.

The repository is research code that runs locally, on NYU HPC, or on Colab. It deliberately has no cloud infrastructure, databases, services, authentication or frontend. The three logical stages (ingestion, modeling, evaluation) are Python packages in one repo that exchange files on disk.

Two failures would invalidate results without anyone noticing, so the code treats both as hard errors:

1. **Temporal leakage.** Information from after `as_of` reaches a model input.
2. **Spatial leakage.** Correlated samples of one fire, or of adjacent fires, land on both sides of a train/test split.

---

## 2. System overview

```mermaid
flowchart LR
    CFG[YAML config] --> PIPE[wildfire.data pipeline]
    CAT[fire-catalog] --> DSCFG[dataset config] --> DSB[build-dataset]
    DSB --> PIPE
    subgraph providers[Providers]
      S2[Sentinel-2]
      LS[Landsat]
      DEM[Cop-DEM / 3DEP]
      LF[LANDFIRE]
      HR[HRRR]
      GM[gridMET]
      GO[GOES FDC]
      FI[FIRMS]
      FH[Fire history]
      LR[local raster]
    end
    PIPE --> providers --> RAW[(data/raw cache<br/>native CRS + provenance)]
    RAW --> ALIGN[alignment to scene grid] --> SCENE[(WildfireScene<br/>scene.json + GeoTIFFs)]
    SCENE --> IDX[(dataset index.jsonl)] --> SPLIT[split by fire/year/region/ecosystem<br/>+ spatial buffer]
    SCENE -->|scene.inputs only| MODEL[models: baseline / learned / physics / hybrid]
    SPLIT --> NORM[train-only normalisation] --> MODEL
    MODEL --> PRED[(SpatialPrediction)]
    PRED --> EVAL[evaluator] --> REC[(records.jsonl)] --> REP[reports by horizon / regime / split]
    SCENE -->|targets| EVAL
```

Dependency rule, enforced by `tests/unit/test_package_boundaries.py`:

```
wildfire.core  <-  wildfire.data
wildfire.core  <-  wildfire.modeling
wildfire.core  <-  wildfire.evaluation
(data, modeling and evaluation never import each other)
```

| Package | Responsibility |
|---|---|
| `wildfire.core` | Shared contracts: grid, temporal rules, layers, scene, prediction, dataset index, serialisation, data-root layout |
| `wildfire.data` | Configs, providers, raw cache, alignment, derived layers, dataset builder, fire catalogue, ingestion CLI |
| `wildfire.modeling` | Model protocols, baselines, tensorisation and normalisation, physics bundle and external adapter, predict CLI |
| `wildfire.evaluation` | Metrics, evaluator, regime strata, leakage-safe splits, reports, evaluation CLI |

---

## 3. Repository structure

```
wildfire-spread-simulation/
├── README.md                      setup, commands, keys
├── pyproject.toml / uv.lock       Python >=3.11 (tested 3.12), pinned lockfile
├── .env.example                   FIRMS_MAP_KEY, LANDFIRE_EMAIL, WILDFIRE_DATA_DIR
├── configs/
│   ├── example_offline.yaml           offline scene on committed fixtures
│   ├── example_scene.yaml             live Caldor 2021 scene, all providers
│   ├── example_dataset_offline.yaml   multi-scene dataset (offline)
│   ├── tensor_spec_example.yaml       channel layout for learning
│   └── physics_external_example.yaml  external simulator adapter params
├── docs/                          this file, data_sources.md, agent_log.md
├── simulators/                    external fire simulators (each: install.sh, run.py, translate.py, README)
│   ├── pyretechnics/              Python 3.11 isolated env (env/ git-ignored)
│   ├── elmfire/                   Fortran+MPI build from pinned source (src/, build/ git-ignored)
│   └── farsite/                   C++ command-line FARSITE build + patches (src/, build/ git-ignored)
├── scripts/make_fixtures.py       deterministic synthetic fixtures (byte-identical regeneration)
├── src/wildfire/
│   ├── core/          grid, temporal, layers, scene, prediction, dataset, io, provenance, paths, reproducibility
│   ├── data/          config, pipeline, alignment, terrain, derived, cache, http,
│   │   │              dataset_builder, fire_catalog, cli
│   │   └── providers/ base, stac, raster_io, sentinel2, landsat, planetary (3DEP), copernicus_dem,
│   │                  landfire (+ landfire_lfps), hrrr (+ hrrr_core), gridmet, goes_fdc, firms,
│   │                  fire_history, local_raster
│   ├── modeling/      interfaces, baselines, registry, tensors, cli
│   │   ├── physics/   bundle (simulator inputs), external (subprocess adapter)
│   │   └── learned/   networks (U-Net, pixel logistic), train, model (optional [learn] extra)
│   └── evaluation/    metrics, evaluator, strata, splits, reports, cli
├── tests/
│   ├── unit/          21 modules (offline)
│   ├── integration/   offline pipelines + live tests (marked `live`)
│   └── fixtures/      synthetic rasters/CSV (~110 KB), real gridMET subsets (CC0, ~11 KB),
│                      test-only fake simulator
└── data/              local data root (git-ignored)
```

---

## 4. Core data model (`wildfire.core`)

### 4.1 Grid (`grid.py`)

`GridSpec` describes one north-up raster grid: a **projected, metre-based CRS**, square pixels, an origin and a size.
- `GridSpec.from_bbox(lonlat_bbox, crs | "auto_utm", resolution_m)` snaps outward to multiples of the resolution, so a grid is a deterministic function of its inputs.
- Geographic or feet-based CRSs are rejected.
- Grids larger than 4096×4096 are rejected.

### 4.2 Layers (`layers.py`)

A `Layer` is `LayerMeta` (JSON) plus `data` of shape `(bands, H, W)` plus a boolean `valid` array of the same shape. Metadata and tensors are stored separately: metadata goes in the manifest, tensors in GeoTIFFs.

| `ValueKind` | dtype | invalid pixels | resampling default (allowed overrides) |
|---|---|---|---|
| continuous | float32 | NaN | bilinear; `average` if the source is >1.5× finer (bilinear, cubic, average, nearest) |
| categorical | int32 | INT32_MIN | nearest (nearest, mode) |
| mask | uint8 0/1 | `valid == False` | nearest (nearest, max) |

`LayerMeta` holds:
- name and role (`input` / `target`);
- value kind;
- per-band name, **unit** and description;
- `TemporalInfo` and `Provenance`;
- quality flags;
- category labels.

`Layer` refuses data that breaks its convention, for example a NaN pixel marked valid or a mask value above 1.

### 4.3 Scene (`scene.py`)

```
WildfireScene
├── spec: SceneSpec      scene_id, fire_id, as_of (UTC), grid, target_horizons_h,
│                        region, ecosystem, temporal_policy
├── layers: {name: Layer}   inputs and targets, all on spec.grid
└── missing: {name: reason}  requested layers that could not be produced (never zero-filled)
```

- Validation (grid conformance plus temporal admissibility) runs **on construction and on load**.
- `scene.inputs()` returns `SceneInputs`, which contains no targets. Every model receives only this object, so a model cannot read the label.
- `scene.target_for_horizon(h)` returns the target and checks that its window ends exactly at `as_of + h`.

### 4.4 Temporal model (`temporal.py`)

Every layer carries:

| Field | Meaning |
|---|---|
| `kind` | `static_invariant` (terrain), `static_versioned` (map releases, e.g. LANDFIRE), `observation`, `forecast` |
| `valid_start`, `valid_end` | period the data describes |
| `issued_at` | forecast initialisation time |
| `available_at` | when a forecaster could have had the data |
| `availability_basis` | `reported`, `assumed_latency`, `declared`, `not_applicable` |

Admissibility rules, applied by the provider first and by the scene again:

| Layer | Rule |
|---|---|
| Input observation | `valid_end ≤ as_of` **and** `available_at ≤ as_of` |
| Input forecast | `issued_at ≤ as_of` and `available_at ≤ as_of` (valid times may be later) |
| Input static_versioned | `versioned_static_rule = release_date` (default): `available_at ≤ as_of`. `condition_date`: condition period `valid_end ≤ as_of`; flagged `released_after_as_of` if released later |
| Input static_invariant | allowed, always flagged `static_invariant_assumed` |
| Target | an observation with `valid_start ≥ as_of` |

- Violations raise `TemporalLeakageError`.
- An experiment may deliberately admit a layer through `temporal_policy.exempt_layers`. The layer is then flagged `temporal_exemption_applied` in the manifest and in every evaluation record.
- All timestamps are timezone-aware UTC; naive datetimes are rejected.

### 4.5 Provenance (`provenance.py`)

Each layer records:
- provider, dataset and version, licence, citation;
- every source artifact: identifier, URL with secrets stripped, local path, SHA-256, retrieval time, source CRS, resolution and bounds, plus provider-specific extras (STAC item, scan times, selection candidates);
- the ordered processing steps (selection, scaling, resampling method, derivations).

### 4.6 Predictions (`prediction.py`)

`SpatialPrediction` is an `(H, W)` float32 array on the scene grid, in [0, 1] or NaN, plus `PredictionMeta`:
- scene and fire IDs, `as_of`, horizon;
- kind (`binary` / `probability`);
- model name, version and family (`baseline` / `learned` / `physics` / `hybrid`);
- the inputs used and the parameters.

### 4.7 Serialisation (`io.py`)

```
data/scenes/<scene_id>/
├── scene.json               schema_version, spec, layer metadata, provenance, SHA-256 per raster,
│                            missing reasons, software versions
├── inputs/<layer>.tif       (+ <layer>.valid.tif)
└── targets/<layer>.tif      (+ <layer>.valid.tif)
```

- Writes go to a staging directory that is then swapped in. Replacing a scene requires `--overwrite`.
- Loads verify checksums, CRS and transform equality with the grid, and paths that stay inside the scene directory, then re-run temporal validation.
- Predictions are stored as `data/predictions/<scene_id>/<model>__<h>h.{tif,json}`.

### 4.8 Dataset index (`dataset.py`)

`data/datasets/<name>/index.jsonl` has one line per scene: scene and fire IDs, `as_of`, region, ecosystem, lon/lat bounds, scene directory, status (`ok` / `failed` with the error), layers and missing layers. Later lines override earlier ones, which is what makes rebuilds resumable.

---

## 5. Ingestion (`wildfire.data`)

### 5.1 Flow

```
IngestConfig (YAML; unknown keys rejected)
 └─ for each layer: provider.search → provider.fetch → provider.build
      LayerUnavailable → scene.missing[name] = reason   (or raise if required: true)
 └─ derived layers (slope / aspect from any metric elevation layer)
 └─ WildfireScene(...)  → validation → save_scene
```

The provider interface (`providers/base.py`) has three independently testable steps:
1. `search(req)`: catalogue query plus selection and admissibility rules. No bulk download.
2. `fetch(req, items)`: clipped source bytes into the raw cache.
3. `build(req, fetched)`: unit conversion, masking, mosaicking, alignment, output `Layer`s.

### 5.2 Alignment (`alignment.py`, `providers/raster_io.py`)

- Resampling is always explicit, chosen from the table in §4.2. Interpolating categorical codes raises an error.
- Source and destination nodata are always passed. Masks use a 255 sentinel because GDAL rewrites source values equal to the destination nodata (finding F-1).
- Float mosaics always go to NaN, whatever the source sentinel (F-3, F-6).
- Clips that share a CRS are merged on their native grid before a single reprojection, which avoids tile seams. CRS groups (for example UTM 10/11 tiles) are aligned separately, then gap-filled.
- Vector quantities are resampled as components: wind is resampled as u/v, never as an angle.
- Slope and aspect use Horn (1981) on the projected grid. Aspect is relative to grid north; a cell is invalid where its 3×3 window or centre is missing.

### 5.3 Local storage and cache (`cache.py`, `core/paths.py`)

```
$WILDFIRE_DATA_DIR (default ./data)
├── raw/<provider>/<dataset>/<item>/<file>   windowed clips in source CRS
│   └── <file>.provenance.json                 URL, sha256, retrieval time, CRS, resolution, window
├── scenes/<scene_id>/
├── datasets/<name>/index.jsonl
├── predictions/<scene_id>/
└── evaluations/<experiment_id>/records.jsonl
```

- Cache paths are deterministic. Each includes the provider, dataset, item and grid hash, plus time keys (cycle, scan, day range).
- A cache entry is reused only if its checksum still matches. Writes are atomic.
- External identifiers are sanitised before they become path components.

### 5.4 HTTP and untrusted input (`http.py`)

- Every request has timeouts, bounded retries on 429/5xx and a 50 MB response cap.
- Tests inject `httpx.MockTransport`.
- All remote responses are parsed strictly (STAC JSON, FIRMS CSV, HRRR `.idx`, S3 XML listings, ArcGIS GeoJSON, LFPS JSON and zips).
- GDAL reads COGs with anonymous, bounded settings.

### 5.5 Providers

| Key | Modality | Source / access | Auth | Native res. | Time semantics |
|---|---|---|---|---|---|
| `sentinel2_earthsearch` | optical | Earth Search STAC `sentinel-2-c1-l2a`, COG windows | none | 10/20/60 m | observation, +24 h assumed latency |
| `landsat_c2l2_planetary` | optical + LST (K) | Planetary Computer `landsat-c2-l2`, SAS-signed | none | 30 m | observation, +7 d assumed latency |
| `copernicus_dem_earthsearch` | terrain (global) | Earth Search `cop-dem-glo-30`, public S3 | none | 30 m | static invariant |
| `usgs_3dep_planetary` | terrain (US DTM) | Planetary Computer `3dep-seamless` | none | 10/30 m | static invariant |
| `landfire_lfps` | fuels (FBFM40/13, EVT), canopy (CC/CH/CBH/CBD) | LFPS async job API | `LANDFIRE_EMAIL` | 30 m | static versioned; LF2016 release 07/2020 *reported*, others declared |
| `hrrr_aws` | hourly weather forecast; soil moisture (SOILW 0/10/30 cm, MSTAV) | NOAA `noaa-hrrr-bdp-pds` wrfsfc + wrfprs, GRIB2 byte ranges via `.idx` | none | 3 km | forecast, cycle + 2 h ≤ as_of |
| `gridmet` | daily weather, dead fuel moisture | THREDDS NCSS (NetCDF-3) | none | ~4 km | observation, day 07Z–07Z + 24 h |
| `goes_fdc` | 5-min geostationary fire detections, FRP | NOAA `noaa-goes16/17/18` ABI-L2-FDCC | none | 2 km nadir | observation, reported creation time |
| `firms` | VIIRS 375 m / MODIS 1 km active fire; **targets** | FIRMS Area API or local CSV | `FIRMS_MAP_KEY` | 375 m / 1 km | input `t + 3 h ≤ as_of`; target `as_of < t ≤ as_of + h` |
| `nifc_fire_history` | years since burn, burn count | NIFC perimeter history FeatureServer | none | vector → grid | prior fire years + 90 d |
| `wildland_almanac` | annual CA fuels/canopy, vegetation, hydrology | Source Cooperative STAC, COG windows | none | 30 m | latest complete water year before as_of |
| `smops_soil_moisture` | satellite surface soil moisture | NOAA CoastWatch ERDDAP (SMOPS CDR) | none | 0.25° | UTC day + 24 h |
| `lfmc_globe` | live fuel moisture | Globe-LFMC 2.0 field samples → IDW | none | sites → grid | sample day + 7 d (archive proxy) |
| `local_raster` | any GeoTIFF | local file, declared metadata | — | file | declared; inadmissible → missing |

Selection behaviour worth knowing:

- **Optical (Sentinel-2, Landsat).** Candidates are ranked by **clear fraction inside the scene** (SCL / QA_PIXEL), not by tile cloud cover. Sentinel-2 offers three modes:
  - `latest`: newest acquisition, clouds included;
  - `latest_clear` (default): newest acquisition above `min_clear_fraction`;
  - `composite`: per-pixel most recent clear observation, plus a `<name>_age_h` layer.
  
  Rejected candidates are recorded in provenance. Over Caldor (as_of 2021-08-29) the newest Sentinel-2 image was 0.2 % clear because of smoke; the composite is 100 % valid.
- **HRRR.** Uses the newest cycle that is available by `as_of` and reaches `as_of + max_lead` (00/06/12/18Z cycles run to f48, others to f18). The analysis (f00) is never used. Bands are named by lead after `as_of` (`u10_f03`). Winds are rotated from grid-relative to earth-relative.
- **gridMET.** Only days that ended (07Z) plus the latency before `as_of` are used, so the `as_of` day is never included. Scale and offset are read per file.
- **GOES.** Scans created after `as_of` are dropped. Nearest resampling keeps the 2–4 km pixel footprints as blocks. The geotransform was verified against the file's scan-angle coordinates (< 0.2 m).
- **FIRMS.**
  - VIIRS and MODIS are supported. The sensor is detected from the CSV header, and a mismatch is rejected.
  - MODIS confidence is classed low/nominal/high at 30 % and 80 %, per the MODIS C6.1 User Guide.
  - Footprints are rasterised as scan × track rectangles.
  - Detections in the last 3 h before `as_of` count as neither input nor target.
- **LANDFIRE.**
  - LFPS offers LF2016 and LF2022+. For fires in 2017–2021, LF2016 is the only version without the fire's own scar.
  - Its release (07/2020) is cited from the LF2016 Remap closeout report.
- **Fire history.** The current fire and same-year fires are never included.

Full access details, verified facts and limitations per provider: [data_sources.md](data_sources.md).

### 5.6 Datasets and fire catalogue

```
python -m wildfire.data fire-catalog   → dataset YAML (fires from NIFC WFIGS; boxes centred on point of origin)
python -m wildfire.data build-dataset  → scenes for every fire × reference time + index.jsonl (resumable)
```

- **Scene boxes.** Boxes are centred on the **point of origin**, never on the final perimeter. A box fitted to the final burned area would tell a model where the fire ends up.
- **Cohort selection.** Final acreage is used only to choose which fires are included, and that choice is recorded under `_catalog`.
- **Failures.** A scene that fails is recorded with its error and the build continues; `--strict` stops at the first failure instead.

---

## 6. Modeling (`wildfire.modeling`)

### 6.1 Contracts (`interfaces.py`)

| Protocol | Signature | Notes |
|---|---|---|
| `WildfireModel` | `predict(inputs: SceneInputs, horizon_h) → SpatialPrediction` | learned models and baselines |
| `PhysicsSpreadModel` | same signature, plus `required_inputs` | fail fast when inputs are missing |
| `HybridModel` | `predict(inputs, horizon_h, physics: SpatialPrediction)` | physics output used as an extra input; physics-as-loss belongs in training code |

- **Registry.** `registry.py` maps `persistence`, `external_physics` and `learned` to constructors. Parameters come from `--model-config` YAML; relative paths in it resolve against the config file's directory.
- **Baseline.** `PersistenceBaseline` is a reference floor (current fire, optionally buffered), not a research model.
- **Planned subpackages.** `encoders/`, `fusion/`, `heads/`, `hybrid/` will be created when there is code for them.

### 6.2 Tensorisation (`tensors.py`)

- **Fixed layout.** A `TensorSpec` (YAML) fixes channel order:
  - continuous values;
  - one-hot categorical channels over a fixed vocabulary (e.g. FBFM40 codes);
  - masks;
  - one validity channel per layer.
- **Missing layers.** They become all-invalid channels, so every scene has the same `(C, H, W)` layout and ablations are spec edits.
- **Normalisation.** `NormalizationStats` holds per-channel mean and std over valid pixels of **training scenes only**. It records `fitted_on` scene IDs, and `assert_not_fitted_on(test_ids)` fails if normalisation leaked.
- **Training pairs.** `training_pair()` returns `(inputs tensor, target, target_valid)`. Inputs still come from `scene.inputs()`.

### 6.3 Physics (`physics/`)

- **Input bundle.** `export_bundle` writes a simulator-agnostic set of GeoTIFFs plus `bundle.json`:
  - elevation, slope, aspect;
  - fuel model with its named system (Scott & Burgan 40);
  - canopy and moisture layers;
  - forecast weather bands;
  - the ignition mask;
  - units, provenance and the output contract.
- **Weather rule.** Weather must be a **forecast issued ≤ as_of**. Observed weather over the horizon requires `allow_non_forecast_weather`, which is recorded as an oracle experiment.
- **Adapter.** `ExternalCommandPhysics` runs any simulator as a subprocess: an argv list with `{bundle}` and `{output}` placeholders, no shell, a timeout and a minimal environment. It reads `arrival_time_h.tif` (binary prediction: arrival ≤ horizon) or `burn_probability.tif` (ensembles), and keeps logs per run.
- **Integrated simulators.** Each lives under `simulators/<name>/` with `install.sh`, a standalone `run.py` that never imports `wildfire`, a unit-tested `translate.py`, a README of verified conventions and assumptions, and `configs/physics_<name>.yaml`.

| Simulator | Source / build | Runtime env | Method | Caldor 24 h smoke (s) |
|---|---|---|---|---|
| pyretechnics 2026.8.10 | PyPI | isolated Python 3.11 / NumPy 1.26 | Rothermel surface + crown, Eulerian level set | ~5 |
| ELMFIRE 1.1 (`cbf924a`) | GitHub, gfortran + Open MPI; Apple-linker `-unroll` fix | main venv for the wrapper; GDAL CLI shim | Rothermel, level set, deterministic | ~16 |
| FARSITE command line (`4537d60`, public domain) | GitHub `mbedward/farsite`; macOS patches + edge-of-domain crash fix | main venv for the wrapper | Huygens elliptical wavelets | ~24 |

- **Moisture.** None of the scenes has live fuel moisture, so each wrapper uses a documented, cited scenario and records it per run in an `*_assumptions.json` sidecar:
  - dead 100 h comes from gridMET `fm100`;
  - pyretechnics and FARSITE use Scott & Burgan D2 (low) for the other classes;
  - ELMFIRE derives 1 h and 10 h moisture from Fosberg EMC(T, RH) using HRRR forecasts.
- **Orientation (finding F-8).** pyretechnics treats increasing row index as north. Its wrapper flips north-up inputs and outputs. ELMFIRE and FARSITE are georeferenced north-up and need no flip.
- **Direction tests.** Every simulator has direction tests: wind from S → north, from N → south, from W → east, and upslope → north. Each was mutation-checked to fail if the orientation is broken.

### 6.4 Learned models (`learned/`, optional `[learn]` extra)

**Foundation-model features (`prithvi.py`, `features.py`)**
- **Encoder.** The Prithvi-EO-1.0-100M encoder (IBM/NASA, Apache-2.0, pinned HF revision `f3a9ea7`) is vendored, encoder only. The vendored copy is verified **bitwise identical** to the reference implementation on the published weights (max abs difference 0.0).
- **Tokens.** It runs frozen on each scene's 6 optical bands (HLS-equivalent B02–B07, ×10000, published normalisation) in 224-px tiles. That yields a 768-d token per 16×16 px, plus token validity (≥ 50 % valid in-image pixels).
- **PCA features.** `prithvi_pca` projects tokens onto K principal components fitted on **fit scenes only**, whitens them, upsamples bilinearly and adds a validity channel.
- **Hybrid.** `prediction` appends a stored model prediction (e.g. pyretechnics) as an input channel. That is the inference-time hybrid of learned and physics models.
- **Circular inputs.** `TensorSpec` channels support `transform: sin_deg | cos_deg` for circular quantities (aspect, wind direction).

**Baselines and training**

- **Architectures.** `pixel_logistic` (a 1×1 convolution: per-pixel logistic regression on the tensor channels, no spatial context) and a compact `unet`. These are reference baselines, not the research model.
- **`train()`:**
  - reads only `train` scenes from the split, and refuses any train/test overlap or a fire on both sides;
  - carves validation **fires** (seeded) from the training fires;
  - fits normalisation on train-minus-validation scenes only and checks it against validation and test;
  - computes masked BCE loss on target-valid pixels with automatic `pos_weight`;
  - selects the checkpoint by validation IoU.
- **Run directory.** `model.pt`, `norm.json`, and `run.json` (config, channel layout, scene and fire lists, history, versions).
- **Reproducibility.** CPU training is bitwise reproducible (tested).
- **Inference.** `LearnedSceneModel` returns probability predictions. It errors on a horizon or channel-layout mismatch, and warns when predicting on a training scene.

---

## 7. Evaluation (`wildfire.evaluation`)

- **Evaluator.** Scores all predictions for one scene and horizon on a **shared domain**: target valid and every prediction finite, so a model that abstains on hard cells is not rewarded. It checks that scene, `as_of`, grid and horizon match the target.
- **Metrics (`metrics.py`):**
  - IoU, Dice/F1, precision, recall and confusion counts;
  - `new_*` variants restricted to cells not burning at `as_of`, so persistence gets no credit for spread;
  - Brier score;
  - ECE plus poolable reliability bins;
  - boundary distances `assd_m` / `hd95_m`.
  
  Undefined metrics are `None`, never 0 or 1.
- **Strata (`strata.py`).** Slope mean and std, elevation range, majority fuel class, and wind speed, computed from **inputs only**. Results can be broken down by terrain, fuel and wind regime.
- **Records.** Each record carries fire, region, year, ecosystem, horizon, model name/version/family, threshold, metrics, strata, reliability bins and input quality flags.
- **Reports.** Results can be grouped by any record field or `strata.<name>` and binned numerically (`bin_value`). ECE is pooled across records, not averaged.
- **Splits (`splits.py`).**
  - The unit of assignment is the **fire**. Strategies: `held_out_fire`, `held_out_year` (a fire takes its earliest year, so New-Year fires stay together), `held_out_region`, `held_out_ecosystem`.
  - Test groups are explicit or drawn from a seeded RNG.
  - `apply_buffer(km, days)` drops training scenes near any test scene.
  - `check_no_leakage` always checks fire and scene disjointness.
  - **There is no random pixel or scene split.**

---

## 8. CLI reference

| Command | Purpose |
|---|---|
| `python -m wildfire.data ingest --config C [--overwrite]` | build one scene |
| `python -m wildfire.data inspect SCENE_DIR` | validate and summarise a scene (layers, times, flags, missing) |
| `python -m wildfire.data fire-catalog --state US-CA --year 2021 --min-acres N --name D --template T --out F` | dataset config from the incident catalogue |
| `python -m wildfire.data build-dataset --config F [--overwrite] [--strict]` | scenes for fires × times, plus the index |
| `python -m wildfire.evaluation split --index I --strategy S (--test-groups … \| --test-fraction f) [--buffer-km k --buffer-days d] --out F` | leakage-safe split |
| `python -m wildfire.modeling fit-normalization --index I --split F --tensor-spec T --out N` | train-only channel statistics |
| `python -m wildfire.modeling train --index I --split F --tensor-spec T --config C --out RUN` | train a learned model (optionally with `extra_features`) |
| `python -m wildfire.modeling features --index I` | frozen Prithvi tokens for every scene |
| `python -m wildfire.modeling predict-index --index I --model M [--model-config Y] --horizon-h h [--scenes …]` | batch predictions (resumable; failures logged) |
| `python -m wildfire.evaluation evaluate-split --index I --split F --models M… --horizon-h h --experiment-id E [--require-current-fire]` | score models on a split's test scenes over one shared domain |
| `python scripts/run_experiment.py --steps all` | the full multi-fire experiment → `docs/RESULTS.md` |
| `python -m wildfire.modeling predict --scene D --model {persistence,external_physics,learned} [--model-config Y] [--horizon-h h]` | predictions |
| `python -m wildfire.evaluation evaluate --scene D --predictions P… --experiment-id E` | score and append records |
| `python -m wildfire.evaluation summarize --experiment-id E [--by fields…]` | aggregate |

Every command accepts `--data-dir` (default `$WILDFIRE_DATA_DIR` or `./data`) and `-v`.

---

## 9. Security, reproducibility and testing

**Secrets.**
- The FIRMS key, LANDFIRE email and Planetary Computer SAS tokens are used in memory only. They are never written to logs, provenance, cache sidecars or file names, and tests enforce this.
- The LANDFIRE email variable name is fixed so config cannot redirect another secret.
- `.env` and `data/` are git-ignored.

**Untrusted input.**
- Strict parsers, size and row caps, zip-slip protection and job-ID validation are in place.
- External identifiers are sanitised before becoming paths.
- Subprocesses run without a shell.

**Reproducibility.**
- `uv.lock` pins exact versions.
- Fixtures regenerate byte-identically.
- Splits are seeded and record their seed.
- Provenance records software versions, checksums and every processing step.

**Tests** (`pytest`, offline by default):

| Suite | Count / result (2026-10-08) |
|---|---|
| Offline unit + integration (`pytest`) | 275 passed |
| Simulators (`pytest -m simulator`, needs `simulators/*/install.sh`) | 15 passed |
| Live (`pytest -m live`, keys in `.env`) | 11 passed |
| ruff, mypy (64 files) | pass |

Covered areas:
- CRS and grid handling; alignment (categorical safety, nodata, float sentinels, mask zero-rewrite);
- every temporal rule and boundary; scene and prediction round-trips; tampering and path-traversal rejection;
- cache reuse and corruption recovery;
- each provider's parsing, selection and leakage boundaries; secret redaction;
- splits, buffers and normalisation leakage;
- metrics; the physics adapter with a test-only fake simulator; package boundaries; the CLI chain.

Regression tests for F-1, F-3, F-6 and F-8 were mutation-checked: each fails on the pre-fix code.

**Findings fixed during development:**

| ID | Defect | Impact if unfixed |
|---|---|---|
| F-1 | GDAL rewrote mask value 0 → 1 when destination nodata was 0 | every non-fire pixel labelled fire |
| F-2 | slope computed where the DEM centre cell is nodata | spurious terrain values |
| F-3 | gaps between float clips filled with 0 | fake 0 m elevation |
| F-6 | float32-min nodata (USGS/LANDFIRE) rejected by `rasterio.merge` | entire layer silently zero and "valid" |
| F-8 | pyretechnics given north-up arrays (it treats rows as increasing northward) | every physics run mirrored north–south (wind and slope) |
| — | Upstream FARSITE station-grid index not clamped | segfault whenever a fire reaches the domain edge (patched) |
| — | Model-config paths resolved with `Path.resolve()` | venv `python` symlink resolved to the bare system interpreter, losing packages |

An independent adversarial review graded the data path *Sound*, with no critical or high findings. Its three low-severity items were resolved.

---

## 10. Known limitations and open decisions

**Limitations**
- **Availability times.** Several are assumed latencies, not reported publication times: Sentinel-2 24 h, Landsat 7 d, FIRMS 3 h, HRRR 2 h, gridMET 24 h. GOES uses reported creation times.
- **Smoke.** SCL and QA_PIXEL have no smoke class.
- **FIRMS labels.** FIRMS labels mean "active fire detected in window", not mapped burned area. Footprints are axis-aligned approximations, and absence of detection is not absence of fire.
- **No progression perimeters.** Public NIFC layers hold final perimeters only.
- **Coarse weather.** HRRR (3 km) and gridMET (~4 km) are much coarser than the 30 m grid. gridMET archive values have been reprocessed since first publication.
- **Distance approximation.** Split buffers use an equirectangular bounding-box distance (adequate for 1–200 km).
- **Simulator inputs.** Simulator wrappers use area-mean or scenario moisture and, for FARSITE, a single weather stream. They are not tuned per fire.

**Decisions taken (2026-10-08)**
1. **Simulators.** All three are integrated, so physics comparisons can be run against every simulator.
2. **LANDFIRE.** Use LF2016 for fires before 2022 (the only leak-free version). Its release date is cited. Configs declare dates for other versions.
3. **Landsat latency.** 7 days is kept as the default.

**Open**
- **Research architecture.** A first research model (frozen Prithvi features, fused by a U-Net with engineered modalities, plus a physics hybrid) is implemented and evaluated in [RESULTS.md](RESULTS.md). Fine-tuning Prithvi and multi-temporal inputs are the next steps.
- **Simulator calibration.** Moisture scenarios are dry-season defaults, and the three simulators use different dead-moisture derivations by design (each follows its own documented inputs).

**Not implemented**
- Direct SMAP L4: needs an Earthdata login. Covered by SMOPS (which blends SMAP) and HRRR `SOILW`.
- Gridded LFMC maps: Google Earth Engine only. Field-sample LFMC is used via `lfmc_globe`.
