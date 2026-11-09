# Results: multi-fire experiment

Generated 2026-11-09 19:50 UTC by `scripts/run_experiment.py` at commit `0def1c9` (numbers computed from `data/evaluations/exp_*/records.jsonl`).

## Setup

- **Fires:** 25 California wildfires from 2020–2021 with final size ≥ 40,000 acres (NIFC WFIGS catalogue). Scene boxes are 20 km, centred on the point of origin.
- **Scenes:** 125 scenes (60 m grid), with reference times every 48 h starting 24 h after discovery and running for up to 12 days.
- **Target:** VIIRS (S-NPP, standard processing) active-fire detections in (as_of, as_of+24 h]. Inputs use detections ≥ 3 h before as_of.
- **Scored scenes:** only scenes with at least one burning cell at as_of are scored (the spread task), for every model alike. Scenes where the fire had left the box, or VIIRS saw nothing, are excluded.
- **Metrics:**
  - IoU over all target cells.
  - **New-burn IoU** over cells not burning at as_of. This measures spread, so persistence scores 0.
  - **Far-front IoU** over new-burn cells more than 500 m from the current fire. VIIRS footprints are 190–400 m boxes, so near cells can turn "new" through detection geometry alone; far cells need actual spread. A footprint-sized buffer scores ~0 here.
  - Dice, Brier, ECE (mean of per-scene ECE, probabilistic models only: for a 0/1 forecast ECE equals Brier), and boundary ASSD.
  - Probabilistic predictions are thresholded at 0.5, except models that carry a decision threshold chosen on their training fires (`params.decision_threshold`, recorded per evaluation record).
- **Splits:** train scenes within 20 km of any test scene are removed regardless of date (spatial-only buffer). A same-site fire one year earlier shares terrain, fuels and fire history with the test fire.
- **Train-fitted spread baselines** (`modeling/spread`, fitted on each split's training fires only): `buffer_tuned` (isotropic radius grid-searched), `wind_buffer` (radius plus downwind reach proportional to HRRR wind), `front_logistic` (L2 logistic on engineered fire-relative features: distance, downwind/upslope alignment, fuels, moisture), `front_logistic_phys` (same, plus the pyretechnics forecast as two features).
- **Our model, `ours_ca`:** a learned minimum-travel-time spread automaton (`modeling/spread/ca.py`). Per-cell rate of spread = exp(linear in fuels, canopy, moisture, burn history, Sentinel-2 NDVI/NBR), faster with wind speed, downwind and upslope (coefficients constrained >= 0). Trained end to end (soft IoU) on each split's training fires; P = sigmoid((24 h - arrival) / tau). The same equations run live in the demo.
- **Reference model:** `persistence_buf480m` (current fire buffered by 480 m).
- **Inputs:** every input passed the as-of temporal checks. LANDFIRE LF2016 uses the condition-date policy and is flagged.

## Results

### Held-out fire

Train: 70 scenes / 14 fires (15 scenes removed by the 20 km spatial buffer). Test: 29 of 40 test scenes scored, 8 fires; 11 excluded because nothing was burning at as_of (the spread task needs a current fire), 0 excluded for a missing prediction. Every model is scored on the same scenes.

| model | family | IoU | new-burn IoU | Δ new-burn IoU vs persistence+480 m | far-front IoU (>500 m) | Dice | Brier | ECE | ASSD (m) |
|---|---|---|---|---|---|---|---|---|---|
| unet_optical | learned | 0.182 [0.099, 0.268] | 0.155 [0.117, 0.192] | +0.005 [-0.037, +0.032] | 0.091 [0.075, 0.108] | 0.283 | 0.089 | 0.170 | 1313 |
| unet_prithvi | learned | 0.192 [0.137, 0.249] | 0.139 [0.125, 0.153] | -0.012 [-0.078, +0.035] | 0.077 [0.062, 0.091] | 0.308 | 0.088 | 0.173 | 1700 |
| ours_ca | learned | 0.196 [0.093, 0.305] | 0.137 [0.075, 0.205] | +0.006 [-0.005, +0.017] | 0.004 [0.000, 0.010] | 0.293 | 0.086 | 0.087 | 1277 |
| buffer_tuned | baseline | 0.190 [0.092, 0.303] | 0.133 [0.073, 0.202] | +0.001 [-0.005, +0.009] | 0.000 [0.000, 0.000] | 0.285 | 0.090 | n/a | 1316 |
| wind_buffer | baseline | 0.190 [0.092, 0.306] | 0.133 [0.073, 0.206] | +0.001 [-0.006, +0.009] | 0.000 [0.000, 0.000] | 0.285 | 0.090 | n/a | 1316 |
| persistence_buf480m | baseline | 0.183 [0.090, 0.294] | 0.132 [0.072, 0.201] | ref | 0.000 [0.000, 0.000] | 0.277 | 0.100 | n/a | 1385 |
| unet | learned | 0.172 [0.089, 0.259] | 0.124 [0.066, 0.178] | -0.007 [-0.027, +0.009] | 0.071 [0.038, 0.098] | 0.268 | 0.097 | 0.173 | 1700 |
| hybrid | learned | 0.170 [0.103, 0.234] | 0.122 [0.076, 0.159] | -0.010 [-0.062, +0.032] | 0.076 [0.042, 0.111] | 0.273 | 0.086 | 0.178 | 1323 |
| front_logistic | learned | 0.172 [0.093, 0.261] | 0.121 [0.071, 0.174] | -0.011 [-0.032, +0.008] | 0.060 [0.024, 0.101] | 0.268 | 0.042 | 0.036 | 1291 |
| front_logistic_phys | hybrid | 0.171 [0.088, 0.267] | 0.120 [0.069, 0.177] | -0.011 [-0.033, +0.007] | 0.059 [0.023, 0.100] | 0.267 | 0.042 | 0.036 | 1268 |
| farsite | physics | 0.159 [0.076, 0.250] | 0.118 [0.063, 0.175] | -0.014 [-0.040, +0.015] | 0.065 [0.032, 0.106] | 0.245 | 0.162 | n/a | 1526 |
| pyretechnics | physics | 0.152 [0.073, 0.242] | 0.111 [0.057, 0.163] | -0.021 [-0.048, +0.004] | 0.062 [0.030, 0.097] | 0.237 | 0.168 | n/a | 1691 |
| elmfire | physics | 0.134 [0.065, 0.215] | 0.098 [0.051, 0.150] | -0.034 [-0.063, -0.009] | 0.061 [0.029, 0.097] | 0.213 | 0.221 | n/a | 1959 |
| pixel_logistic | learned | 0.117 [0.074, 0.153] | 0.089 [0.056, 0.117] | -0.043 [-0.106, +0.002] | 0.059 [0.036, 0.084] | 0.198 | 0.147 | 0.299 | 2253 |
| persistence | baseline | 0.171 [0.082, 0.278] | 0.000 [0.000, 0.000] | -0.151 [-0.221, -0.095] | 0.000 [0.000, 0.000] | 0.262 | 0.067 | n/a | 1147 |

Means over fires (each fire's scenes averaged first); brackets are 95 % CIs from 2,000 bootstrap resamples of test fires.


Research questions (paired Δ in new-burn IoU over test fires, 95 % CI):

1. Learned satellite features beyond engineered variables: U-Net+Prithvi vs U-Net: -0.004 [-0.053, +0.042] → not distinguishable; raw optical U-Net vs U-Net: +0.013 [-0.011, +0.037] → not distinguishable.
2. Spatial multimodal learning vs per-pixel engineered model: U-Net vs pixel-logistic: +0.036 [-0.005, +0.087] → not distinguishable.
3. Physics vs learned, and hybrid: pyretechnics vs U-Net+Prithvi: -0.012 [-0.057, +0.033] → not distinguishable; ELMFIRE vs U-Net+Prithvi: -0.027 [-0.068, +0.018] → not distinguishable; FARSITE vs U-Net+Prithvi: -0.004 [-0.048, +0.044] → not distinguishable; hybrid vs U-Net+Prithvi: +0.000 [-0.030, +0.024] → not distinguishable; hybrid vs pyretechnics: +0.011 [-0.020, +0.046] → not distinguishable.


Regime breakdown (held-out fire), mean new-burn IoU over test scenes:

| model | wind low | wind mid | wind high | terrain low | terrain mid | terrain high |
|---|---|---|---|---|---|---|
| buffer_tuned | 0.173 | 0.196 | 0.100 | 0.131 | 0.181 | 0.165 |
| elmfire | 0.093 | 0.098 | 0.152 | 0.119 | 0.116 | 0.095 |
| farsite | 0.123 | 0.132 | 0.144 | 0.129 | 0.141 | 0.124 |
| front_logistic | 0.133 | 0.175 | 0.102 | 0.113 | 0.163 | 0.134 |
| front_logistic_phys | 0.133 | 0.175 | 0.101 | 0.112 | 0.161 | 0.137 |
| hybrid | 0.153 | 0.125 | 0.128 | 0.109 | 0.162 | 0.144 |
| ours_ca | 0.185 | 0.200 | 0.102 | 0.133 | 0.184 | 0.181 |
| persistence | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| persistence_buf480m | 0.161 | 0.192 | 0.108 | 0.135 | 0.178 | 0.147 |
| pixel_logistic | 0.073 | 0.102 | 0.109 | 0.119 | 0.078 | 0.080 |
| pyretechnics | 0.111 | 0.121 | 0.148 | 0.128 | 0.129 | 0.116 |
| unet | 0.134 | 0.180 | 0.123 | 0.150 | 0.146 | 0.141 |
| unet_optical | 0.174 | 0.148 | 0.161 | 0.165 | 0.142 | 0.198 |
| unet_prithvi | 0.122 | 0.160 | 0.130 | 0.132 | 0.139 | 0.148 |
| wind_buffer | 0.173 | 0.196 | 0.100 | 0.131 | 0.181 | 0.165 |

Wind terciles on max HRRR 10 m wind over the horizon (cuts 6.7, 8.1 m/s); terrain terciles on within-scene slope std (cuts 7.8°, 8.2°).

Spread baselines (`modeling/spread`), selected on training fires only:

| run | fit scenes | selected | train new-burn IoU | largest standardized coefficients |
|---|---|---|---|---|
| buffer_tuned | 63 | radius 360 m, downwind 0 m per m/s of wind | 0.197 |  |
| front_logistic | 63 | threshold 0.16 | 0.201 | goes_near +0.81, downwind_cos +0.80, near_1p5km +0.62, near_0p5km +0.54 |
| front_logistic_phys | 63 | threshold 0.16 | 0.202 | goes_near +0.82, downwind_cos +0.80, near_0p5km +0.65, near_1p5km +0.37 |
| ours_ca | 63 | threshold 0.86, tau 0.84 h | 0.207 | base 22 m/h, wind +0.083/(m/s), downwind +0.044/(m/s), upslope +0.14 |
| wind_buffer | 63 | radius 360 m, downwind 0 m per m/s of wind | 0.197 |  |

Training runs:

| run | channels (scene + extra) | fit / val scenes | epochs | best val IoU | seconds |
|---|---|---|---|---|---|
| hybrid | 108 + 18 | 55 / 15 | 30 | 0.234 | 134 |
| pixel_logistic | 90 + 0 | 55 / 15 | 15 | 0.135 | 27 |
| unet | 90 + 0 | 55 / 15 | 30 | 0.204 | 125 |
| unet_optical | 97 + 0 | 55 / 15 | 30 | 0.225 | 129 |
| unet_prithvi | 107 + 17 | 55 / 15 | 30 | 0.231 | 135 |

### Held-out year

Train: 40 scenes / 8 fires (35 scenes removed by the 20 km spatial buffer). Test: 42 of 50 test scenes scored, 10 fires; 8 excluded because nothing was burning at as_of (the spread task needs a current fire), 0 excluded for a missing prediction. Every model is scored on the same scenes.

| model | family | IoU | new-burn IoU | Δ new-burn IoU vs persistence+480 m | far-front IoU (>500 m) | Dice | Brier | ECE | ASSD (m) |
|---|---|---|---|---|---|---|---|---|---|
| buffer_tuned | baseline | 0.273 [0.190, 0.349] | 0.184 [0.131, 0.234] | +0.002 [-0.005, +0.010] | 0.000 [0.000, 0.000] | 0.401 | 0.086 | n/a | 866 |
| wind_buffer | baseline | 0.274 [0.190, 0.353] | 0.183 [0.129, 0.233] | +0.001 [-0.007, +0.011] | 0.000 [0.000, 0.000] | 0.402 | 0.084 | n/a | 851 |
| persistence_buf480m | baseline | 0.262 [0.183, 0.340] | 0.182 [0.130, 0.236] | ref | 0.000 [0.000, 0.000] | 0.389 | 0.095 | n/a | 937 |
| ours_ca | learned | 0.263 [0.182, 0.342] | 0.177 [0.124, 0.229] | -0.005 [-0.019, +0.009] | 0.042 [0.026, 0.058] | 0.391 | 0.089 | 0.089 | 878 |
| front_logistic_phys | hybrid | 0.234 [0.162, 0.297] | 0.170 [0.118, 0.217] | -0.012 [-0.040, +0.012] | 0.083 [0.047, 0.120] | 0.355 | 0.046 | 0.042 | 1346 |
| farsite | physics | 0.236 [0.162, 0.304] | 0.169 [0.116, 0.214] | -0.014 [-0.036, +0.010] | 0.074 [0.042, 0.111] | 0.359 | 0.120 | n/a | 952 |
| front_logistic | learned | 0.222 [0.154, 0.279] | 0.159 [0.110, 0.201] | -0.023 [-0.057, +0.004] | 0.069 [0.036, 0.102] | 0.339 | 0.047 | 0.047 | 1574 |
| pyretechnics | physics | 0.218 [0.152, 0.281] | 0.154 [0.105, 0.197] | -0.029 [-0.053, -0.004] | 0.075 [0.044, 0.105] | 0.335 | 0.140 | n/a | 1096 |
| elmfire | physics | 0.195 [0.131, 0.263] | 0.138 [0.092, 0.183] | -0.044 [-0.071, -0.019] | 0.074 [0.044, 0.101] | 0.306 | 0.171 | n/a | 1406 |
| hybrid | learned | 0.201 [0.132, 0.263] | 0.128 [0.081, 0.171] | -0.054 [-0.087, -0.022] | 0.065 [0.037, 0.097] | 0.315 | 0.111 | 0.134 | 2468 |
| unet_prithvi | learned | 0.168 [0.111, 0.219] | 0.117 [0.076, 0.154] | -0.065 [-0.102, -0.030] | 0.078 [0.045, 0.109] | 0.270 | 0.121 | 0.175 | 2904 |
| unet_optical | learned | 0.138 [0.092, 0.183] | 0.096 [0.059, 0.133] | -0.087 [-0.126, -0.050] | 0.060 [0.036, 0.086] | 0.230 | 0.215 | 0.328 | 3332 |
| pixel_logistic | learned | 0.118 [0.071, 0.167] | 0.085 [0.049, 0.122] | -0.098 [-0.138, -0.063] | 0.053 [0.030, 0.077] | 0.196 | 0.229 | 0.403 | 4462 |
| unet | learned | 0.132 [0.092, 0.165] | 0.082 [0.052, 0.108] | -0.100 [-0.146, -0.060] | 0.049 [0.030, 0.069] | 0.223 | 0.228 | 0.343 | 3036 |
| persistence | baseline | 0.242 [0.172, 0.308] | 0.000 [0.000, 0.000] | -0.203 [-0.244, -0.166] | 0.000 [0.000, 0.000] | 0.365 | 0.068 | n/a | 704 |

Means over fires (each fire's scenes averaged first); brackets are 95 % CIs from 2,000 bootstrap resamples of test fires.


Research questions (paired Δ in new-burn IoU over test fires, 95 % CI):

1. Learned satellite features beyond engineered variables: U-Net+Prithvi vs U-Net: +0.035 [+0.008, +0.060] → better; raw optical U-Net vs U-Net: +0.014 [-0.000, +0.028] → not distinguishable.
2. Spatial multimodal learning vs per-pixel engineered model: U-Net vs pixel-logistic: -0.003 [-0.020, +0.018] → not distinguishable.
3. Physics vs learned, and hybrid: pyretechnics vs U-Net+Prithvi: +0.037 [+0.005, +0.067] → better; ELMFIRE vs U-Net+Prithvi: +0.021 [-0.012, +0.053] → not distinguishable; FARSITE vs U-Net+Prithvi: +0.052 [+0.017, +0.084] → better; hybrid vs U-Net+Prithvi: +0.011 [-0.005, +0.027] → not distinguishable; hybrid vs pyretechnics: -0.026 [-0.057, +0.008] → not distinguishable.


Regime breakdown (held-out year), mean new-burn IoU over test scenes:

| model | wind low | wind mid | wind high | terrain low | terrain mid | terrain high |
|---|---|---|---|---|---|---|
| buffer_tuned | 0.185 | 0.219 | 0.213 | 0.213 | 0.236 | 0.144 |
| elmfire | 0.120 | 0.158 | 0.174 | 0.166 | 0.195 | 0.053 |
| farsite | 0.156 | 0.190 | 0.201 | 0.210 | 0.218 | 0.080 |
| front_logistic | 0.140 | 0.176 | 0.208 | 0.208 | 0.194 | 0.093 |
| front_logistic_phys | 0.148 | 0.194 | 0.221 | 0.219 | 0.214 | 0.097 |
| hybrid | 0.111 | 0.159 | 0.162 | 0.168 | 0.155 | 0.088 |
| ours_ca | 0.178 | 0.197 | 0.217 | 0.217 | 0.234 | 0.105 |
| persistence | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| persistence_buf480m | 0.174 | 0.219 | 0.213 | 0.211 | 0.238 | 0.128 |
| pixel_logistic | 0.075 | 0.087 | 0.124 | 0.119 | 0.121 | 0.016 |
| pyretechnics | 0.134 | 0.179 | 0.186 | 0.183 | 0.208 | 0.071 |
| unet | 0.066 | 0.067 | 0.127 | 0.097 | 0.112 | 0.028 |
| unet_optical | 0.075 | 0.095 | 0.137 | 0.115 | 0.132 | 0.033 |
| unet_prithvi | 0.104 | 0.140 | 0.146 | 0.152 | 0.146 | 0.070 |
| wind_buffer | 0.186 | 0.216 | 0.214 | 0.211 | 0.235 | 0.145 |

Wind terciles on max HRRR 10 m wind over the horizon (cuts 5.7, 7.0 m/s); terrain terciles on within-scene slope std (cuts 7.5°, 8.4°).

Spread baselines (`modeling/spread`), selected on training fires only:

| run | fit scenes | selected | train new-burn IoU | largest standardized coefficients |
|---|---|---|---|---|
| buffer_tuned | 31 | radius 360 m, downwind 0 m per m/s of wind | 0.130 |  |
| front_logistic | 31 | threshold 0.14 | 0.152 | near_4km -1.15, near_1p5km +1.11, downwind_cos +0.82, goes_near +0.75 |
| front_logistic_phys | 31 | threshold 0.14 | 0.164 | near_4km -1.48, physics_near_1km +0.86, goes_near +0.76, downwind_cos +0.70 |
| ours_ca | 31 | threshold 0.74, tau 0.89 h | 0.159 | base 21 m/h, wind +0.004/(m/s), downwind +0.106/(m/s), upslope +3.03 |
| wind_buffer | 31 | radius 300 m, downwind 50 m per m/s of wind | 0.131 |  |

Training runs:

| run | channels (scene + extra) | fit / val scenes | epochs | best val IoU | seconds |
|---|---|---|---|---|---|
| hybrid | 108 + 18 | 30 / 10 | 30 | 0.207 | 115 |
| pixel_logistic | 90 + 0 | 30 / 10 | 15 | 0.168 | 18 |
| unet | 90 + 0 | 30 / 10 | 30 | 0.203 | 96 |
| unet_optical | 97 + 0 | 30 / 10 | 30 | 0.185 | 102 |
| unet_prithvi | 107 + 17 | 30 / 10 | 30 | 0.166 | 122 |

## Generalization

Learned models were re-trained per split and scored only on that split's test fires. held-out fire: best learned model `unet_optical` new-burn IoU 0.155; held-out year: best learned model `ours_ca` new-burn IoU 0.177.

## Caveats

- **Labels:** labels are VIIRS active-fire detections, not mapped perimeters. Cloud, smoke and overpass timing cause false negatives in the target.
- **Physics inputs:** physics models use dry-season moisture scenarios (dead 100 h from gridMET) and are not calibrated per fire. LANDFIRE LF2016 predates 2017–2021 disturbances (partly covered by the fire-history layer).
- **Prithvi scale:** Prithvi was pre-trained at 30 m HLS; this experiment feeds 60 m Sentinel-2 reflectance, frozen, through 16 train-fitted PCA components.
- **Sample size:** the dataset is small (tens of fires). The CIs are wide, and differences whose CI includes 0 should not be read as effects.
- **Reproducibility:** training used Apple MPS, which is fast but not bitwise reproducible. CPU runs are reproducible (tested).
