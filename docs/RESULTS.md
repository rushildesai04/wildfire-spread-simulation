# Results: multi-fire experiment

Generated 2026-11-14 01:06 UTC by `scripts/run_experiment.py` at commit `06c3d42` (numbers computed from `data/evaluations/exp_*/records.jsonl`).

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
| ours_ca | learned | 0.196 [0.095, 0.315] | 0.137 [0.078, 0.208] | +0.006 [-0.004, +0.017] | 0.005 [0.000, 0.011] | 0.292 | 0.086 | 0.087 | 1279 |
| buffer_tuned | baseline | 0.190 [0.092, 0.303] | 0.133 [0.073, 0.202] | +0.001 [-0.005, +0.009] | 0.000 [0.000, 0.000] | 0.285 | 0.090 | n/a | 1316 |
| wind_buffer | baseline | 0.190 [0.090, 0.305] | 0.133 [0.073, 0.203] | +0.001 [-0.006, +0.009] | 0.000 [0.000, 0.000] | 0.285 | 0.090 | n/a | 1316 |
| unet | learned | 0.175 [0.094, 0.263] | 0.133 [0.082, 0.179] | +0.001 [-0.032, +0.022] | 0.079 [0.053, 0.102] | 0.273 | 0.094 | 0.134 | 1719 |
| unet_prithvi | learned | 0.179 [0.100, 0.260] | 0.132 [0.083, 0.178] | +0.001 [-0.029, +0.021] | 0.074 [0.048, 0.094] | 0.279 | 0.086 | 0.120 | 1648 |
| persistence_buf480m | baseline | 0.183 [0.090, 0.288] | 0.132 [0.073, 0.199] | ref | 0.000 [0.000, 0.000] | 0.277 | 0.100 | n/a | 1385 |
| fusion | learned | 0.177 [0.093, 0.262] | 0.131 [0.081, 0.180] | -0.001 [-0.033, +0.020] | 0.070 [0.042, 0.095] | 0.275 | 0.099 | 0.172 | 1387 |
| unet_optical | learned | 0.172 [0.094, 0.256] | 0.129 [0.082, 0.168] | -0.003 [-0.042, +0.023] | 0.069 [0.045, 0.090] | 0.270 | 0.092 | 0.126 | 1851 |
| hybrid | learned | 0.182 [0.099, 0.274] | 0.128 [0.080, 0.176] | -0.004 [-0.029, +0.013] | 0.069 [0.042, 0.093] | 0.281 | 0.079 | 0.106 | 1283 |
| fusion_optical | learned | 0.173 [0.087, 0.253] | 0.126 [0.075, 0.169] | -0.006 [-0.038, +0.016] | 0.069 [0.045, 0.090] | 0.271 | 0.099 | 0.178 | 1370 |
| front_logistic | learned | 0.174 [0.094, 0.266] | 0.124 [0.073, 0.179] | -0.007 [-0.027, +0.011] | 0.062 [0.025, 0.103] | 0.271 | 0.042 | 0.035 | 1296 |
| front_logistic_phys | hybrid | 0.174 [0.089, 0.272] | 0.123 [0.071, 0.181] | -0.009 [-0.029, +0.008] | 0.061 [0.025, 0.101] | 0.270 | 0.042 | 0.035 | 1264 |
| farsite | physics | 0.159 [0.076, 0.250] | 0.117 [0.062, 0.174] | -0.014 [-0.040, +0.014] | 0.064 [0.032, 0.104] | 0.246 | 0.157 | n/a | 1512 |
| pyretechnics | physics | 0.152 [0.071, 0.242] | 0.111 [0.058, 0.165] | -0.021 [-0.047, +0.004] | 0.062 [0.030, 0.097] | 0.237 | 0.168 | n/a | 1691 |
| elmfire | physics | 0.134 [0.065, 0.215] | 0.098 [0.051, 0.150] | -0.034 [-0.063, -0.009] | 0.061 [0.029, 0.097] | 0.213 | 0.221 | n/a | 1959 |
| pixel_logistic | learned | 0.105 [0.065, 0.138] | 0.080 [0.053, 0.102] | -0.052 [-0.111, -0.012] | 0.054 [0.034, 0.072] | 0.178 | 0.170 | 0.339 | 3040 |
| persistence | baseline | 0.171 [0.081, 0.274] | 0.000 [0.000, 0.000] | -0.151 [-0.218, -0.095] | 0.000 [0.000, 0.000] | 0.262 | 0.067 | n/a | 1147 |

Means over fires (each fire's scenes averaged first); brackets are 95 % CIs from 2,000 bootstrap resamples of test fires.


Seed spread: each learned model's mean new-burn IoU over test fires, per training seed (the rows above average every scene over these seeds before bootstrapping fires):

| model | seeds | fires | mean | min | max | max - min |
|---|---|---|---|---|---|---|
| fusion | 5 | 8 | 0.131 | 0.119 | 0.141 | 0.022 |
| fusion_optical | 5 | 8 | 0.126 | 0.121 | 0.134 | 0.013 |
| hybrid | 5 | 7 | 0.150 | 0.126 | 0.168 | 0.042 |
| pixel_logistic | 5 | 7 | 0.091 | 0.065 | 0.102 | 0.037 |
| unet | 5 | 7 | 0.154 | 0.141 | 0.187 | 0.046 |
| unet_optical | 5 | 7 | 0.151 | 0.128 | 0.164 | 0.037 |
| unet_prithvi | 5 | 7 | 0.154 | 0.143 | 0.163 | 0.020 |

Per-seed means over the fires every seed of the model was scored on.

Research questions (paired Δ in new-burn IoU over test fires, 95 % CI):

1. Learned satellite features beyond engineered variables: U-Net+Prithvi vs U-Net: -0.000 [-0.007, +0.007] → not distinguishable; raw optical U-Net vs U-Net: -0.004 [-0.012, +0.005] → not distinguishable.
2. Spatial multimodal learning vs per-pixel engineered model: U-Net vs pixel-logistic: +0.053 [+0.026, +0.084] → better.
3. Physics vs learned, and hybrid: pyretechnics vs U-Net+Prithvi: -0.022 [-0.039, -0.004] → worse; ELMFIRE vs U-Net+Prithvi: -0.035 [-0.052, -0.018] → worse; FARSITE vs U-Net+Prithvi: -0.015 [-0.035, +0.007] → not distinguishable; hybrid vs U-Net+Prithvi: -0.004 [-0.011, +0.003] → not distinguishable; hybrid vs pyretechnics: +0.018 [-0.000, +0.033] → not distinguishable.
4. Per-modality fusion vs early fusion (same trunk): fusion vs U-Net: -0.002 [-0.008, +0.005] → not distinguishable; fusion vs U-Net, with optical: -0.002 [-0.015, +0.006] → not distinguishable.


Regime breakdown (held-out fire), mean new-burn IoU over test scenes:

| model | wind low | wind mid | wind high | terrain low | terrain mid | terrain high |
|---|---|---|---|---|---|---|
| buffer_tuned | 0.173 | 0.196 | 0.100 | 0.131 | 0.181 | 0.165 |
| elmfire | 0.093 | 0.098 | 0.152 | 0.119 | 0.116 | 0.095 |
| farsite | 0.123 | 0.132 | 0.143 | 0.128 | 0.140 | 0.124 |
| front_logistic | 0.135 | 0.184 | 0.102 | 0.115 | 0.170 | 0.135 |
| front_logistic_phys | 0.135 | 0.183 | 0.101 | 0.115 | 0.167 | 0.137 |
| fusion | 0.170 | 0.155 | 0.127 | 0.153 | 0.139 | 0.173 |
| fusion_optical | 0.164 | 0.152 | 0.119 | 0.147 | 0.137 | 0.161 |
| hybrid | 0.154 | 0.157 | 0.132 | 0.143 | 0.150 | 0.154 |
| ours_ca | 0.184 | 0.200 | 0.102 | 0.134 | 0.184 | 0.181 |
| persistence | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| persistence_buf480m | 0.161 | 0.192 | 0.108 | 0.135 | 0.178 | 0.147 |
| pixel_logistic | 0.065 | 0.092 | 0.105 | 0.103 | 0.078 | 0.074 |
| pyretechnics | 0.111 | 0.121 | 0.148 | 0.128 | 0.129 | 0.116 |
| unet | 0.163 | 0.155 | 0.134 | 0.158 | 0.141 | 0.159 |
| unet_optical | 0.156 | 0.149 | 0.133 | 0.151 | 0.140 | 0.149 |
| unet_prithvi | 0.154 | 0.164 | 0.131 | 0.151 | 0.152 | 0.147 |
| wind_buffer | 0.173 | 0.196 | 0.100 | 0.131 | 0.181 | 0.165 |

Wind terciles on max HRRR 10 m wind over the horizon (cuts 6.7, 8.1 m/s); terrain terciles on within-scene slope std (cuts 7.8°, 8.2°).

Spread baselines (`modeling/spread`), selected on training fires only:

| run | fit scenes | selected | train new-burn IoU | largest standardized coefficients |
|---|---|---|---|---|
| buffer_tuned | 63 | radius 360 m, downwind 0 m per m/s of wind | 0.197 |  |
| front_logistic | 63 | threshold 0.16 | 0.201 | goes_near +0.82, downwind_cos +0.80, near_1p5km +0.62, near_0p5km +0.54 |
| front_logistic_phys | 63 | threshold 0.16 | 0.202 | goes_near +0.82, downwind_cos +0.79, near_0p5km +0.65, near_1p5km +0.36 |
| ours_ca | 63 | threshold 0.84, tau 0.84 h | 0.207 | base 22 m/h, wind +0.090/(m/s), downwind +0.044/(m/s), upslope +0.14 |
| wind_buffer | 63 | radius 360 m, downwind 0 m per m/s of wind | 0.197 |  |

Training runs:

| run | channels (scene + extra) | fit / val scenes | epochs | best val IoU | seconds |
|---|---|---|---|---|---|
| fusion | 90 + 0 | 55 / 15 | 30 | 0.220 | 66 |
| fusion_optical | 97 + 0 | 55 / 15 | 30 | 0.220 | 72 |
| fusion_optical_s1 | 97 + 0 | 55 / 15 | 30 | 0.294 | 72 |
| fusion_optical_s2 | 97 + 0 | 55 / 15 | 30 | 0.328 | 72 |
| fusion_optical_s3 | 97 + 0 | 55 / 15 | 30 | 0.353 | 72 |
| fusion_optical_s4 | 97 + 0 | 55 / 15 | 30 | 0.315 | 72 |
| fusion_s1 | 90 + 0 | 55 / 15 | 30 | 0.268 | 66 |
| fusion_s2 | 90 + 0 | 55 / 15 | 30 | 0.348 | 67 |
| fusion_s3 | 90 + 0 | 55 / 15 | 30 | 0.333 | 66 |
| fusion_s4 | 90 + 0 | 55 / 15 | 30 | 0.334 | 66 |
| hybrid | 108 + 18 | 55 / 15 | 30 | 0.283 | 65 |
| hybrid_s1 | 108 + 18 | 55 / 15 | 30 | 0.271 | 65 |
| hybrid_s2 | 108 + 18 | 55 / 15 | 30 | 0.378 | 64 |
| hybrid_s3 | 108 + 18 | 55 / 15 | 30 | 0.358 | 64 |
| hybrid_s4 | 108 + 18 | 55 / 15 | 30 | 0.313 | 65 |
| pixel_logistic | 90 + 0 | 55 / 15 | 15 | 0.135 | 27 |
| pixel_logistic_s1 | 90 + 0 | 55 / 15 | 15 | 0.114 | 27 |
| pixel_logistic_s2 | 90 + 0 | 55 / 15 | 15 | 0.206 | 24 |
| pixel_logistic_s3 | 90 + 0 | 55 / 15 | 15 | 0.154 | 23 |
| pixel_logistic_s4 | 90 + 0 | 55 / 15 | 15 | 0.145 | 23 |
| unet | 90 + 0 | 55 / 15 | 30 | 0.172 | 57 |
| unet_optical | 97 + 0 | 55 / 15 | 30 | 0.260 | 60 |
| unet_optical_s1 | 97 + 0 | 55 / 15 | 30 | 0.285 | 59 |
| unet_optical_s2 | 97 + 0 | 55 / 15 | 30 | 0.336 | 60 |
| unet_optical_s3 | 97 + 0 | 55 / 15 | 30 | 0.327 | 59 |
| unet_optical_s4 | 97 + 0 | 55 / 15 | 30 | 0.334 | 59 |
| unet_prithvi | 107 + 17 | 55 / 15 | 30 | 0.250 | 65 |
| unet_prithvi_s1 | 107 + 17 | 55 / 15 | 30 | 0.276 | 64 |
| unet_prithvi_s2 | 107 + 17 | 55 / 15 | 30 | 0.331 | 64 |
| unet_prithvi_s3 | 107 + 17 | 55 / 15 | 30 | 0.366 | 65 |
| unet_prithvi_s4 | 107 + 17 | 55 / 15 | 30 | 0.292 | 64 |
| unet_s1 | 90 + 0 | 55 / 15 | 30 | 0.266 | 58 |
| unet_s2 | 90 + 0 | 55 / 15 | 30 | 0.362 | 56 |
| unet_s3 | 90 + 0 | 55 / 15 | 30 | 0.367 | 57 |
| unet_s4 | 90 + 0 | 55 / 15 | 30 | 0.301 | 57 |

### Held-out year

Train: 40 scenes / 8 fires (35 scenes removed by the 20 km spatial buffer). Test: 42 of 50 test scenes scored, 10 fires; 8 excluded because nothing was burning at as_of (the spread task needs a current fire), 0 excluded for a missing prediction. Every model is scored on the same scenes.

| model | family | IoU | new-burn IoU | Δ new-burn IoU vs persistence+480 m | far-front IoU (>500 m) | Dice | Brier | ECE | ASSD (m) |
|---|---|---|---|---|---|---|---|---|---|
| buffer_tuned | baseline | 0.273 [0.190, 0.349] | 0.184 [0.131, 0.234] | +0.002 [-0.005, +0.010] | 0.000 [0.000, 0.000] | 0.401 | 0.086 | n/a | 866 |
| wind_buffer | baseline | 0.274 [0.195, 0.350] | 0.183 [0.130, 0.233] | +0.001 [-0.007, +0.012] | 0.000 [0.000, 0.000] | 0.402 | 0.084 | n/a | 851 |
| persistence_buf480m | baseline | 0.262 [0.184, 0.340] | 0.182 [0.130, 0.234] | ref | 0.000 [0.000, 0.000] | 0.389 | 0.095 | n/a | 937 |
| ours_ca | learned | 0.263 [0.182, 0.341] | 0.177 [0.125, 0.226] | -0.005 [-0.018, +0.008] | 0.042 [0.025, 0.058] | 0.391 | 0.089 | 0.089 | 876 |
| front_logistic_phys | hybrid | 0.234 [0.162, 0.297] | 0.170 [0.118, 0.217] | -0.012 [-0.040, +0.012] | 0.083 [0.047, 0.120] | 0.355 | 0.046 | 0.042 | 1346 |
| farsite | physics | 0.236 [0.161, 0.304] | 0.168 [0.116, 0.214] | -0.014 [-0.037, +0.009] | 0.074 [0.042, 0.111] | 0.359 | 0.120 | n/a | 955 |
| front_logistic | learned | 0.222 [0.154, 0.279] | 0.159 [0.110, 0.201] | -0.023 [-0.057, +0.004] | 0.069 [0.036, 0.102] | 0.339 | 0.047 | 0.047 | 1574 |
| pyretechnics | physics | 0.218 [0.149, 0.280] | 0.154 [0.105, 0.196] | -0.029 [-0.052, -0.004] | 0.075 [0.046, 0.107] | 0.335 | 0.140 | n/a | 1096 |
| elmfire | physics | 0.196 [0.131, 0.263] | 0.138 [0.092, 0.183] | -0.044 [-0.071, -0.019] | 0.074 [0.044, 0.101] | 0.306 | 0.171 | n/a | 1406 |
| fusion | learned | 0.202 [0.147, 0.245] | 0.136 [0.097, 0.168] | -0.046 [-0.084, -0.018] | 0.072 [0.046, 0.096] | 0.317 | 0.137 | 0.231 | 1923 |
| unet_optical | learned | 0.198 [0.140, 0.246] | 0.132 [0.091, 0.167] | -0.051 [-0.084, -0.022] | 0.072 [0.045, 0.096] | 0.311 | 0.129 | 0.184 | 2146 |
| hybrid | learned | 0.193 [0.139, 0.243] | 0.130 [0.089, 0.167] | -0.052 [-0.081, -0.027] | 0.073 [0.046, 0.098] | 0.305 | 0.125 | 0.166 | 2451 |
| fusion_optical | learned | 0.190 [0.141, 0.234] | 0.128 [0.094, 0.158] | -0.055 [-0.096, -0.026] | 0.070 [0.043, 0.094] | 0.300 | 0.146 | 0.233 | 2327 |
| unet | learned | 0.164 [0.111, 0.212] | 0.112 [0.074, 0.147] | -0.071 [-0.103, -0.042] | 0.066 [0.039, 0.090] | 0.263 | 0.186 | 0.291 | 3088 |
| unet_prithvi | learned | 0.170 [0.114, 0.222] | 0.111 [0.070, 0.147] | -0.071 [-0.104, -0.044] | 0.064 [0.040, 0.087] | 0.272 | 0.139 | 0.185 | 2860 |
| pixel_logistic | learned | 0.102 [0.061, 0.142] | 0.070 [0.042, 0.097] | -0.112 [-0.147, -0.080] | 0.042 [0.025, 0.060] | 0.171 | 0.267 | 0.449 | 4607 |
| persistence | baseline | 0.242 [0.168, 0.309] | 0.000 [0.000, 0.000] | -0.203 [-0.245, -0.165] | 0.000 [0.000, 0.000] | 0.365 | 0.068 | n/a | 704 |

Means over fires (each fire's scenes averaged first); brackets are 95 % CIs from 2,000 bootstrap resamples of test fires.


Seed spread: each learned model's mean new-burn IoU over test fires, per training seed (the rows above average every scene over these seeds before bootstrapping fires):

| model | seeds | fires | mean | min | max | max - min |
|---|---|---|---|---|---|---|
| fusion | 5 | 10 | 0.136 | 0.125 | 0.145 | 0.020 |
| fusion_optical | 5 | 9 | 0.142 | 0.098 | 0.167 | 0.069 |
| hybrid | 5 | 10 | 0.130 | 0.112 | 0.142 | 0.030 |
| pixel_logistic | 5 | 10 | 0.070 | 0.058 | 0.085 | 0.027 |
| unet | 5 | 10 | 0.112 | 0.083 | 0.152 | 0.070 |
| unet_optical | 5 | 10 | 0.132 | 0.096 | 0.157 | 0.061 |
| unet_prithvi | 5 | 10 | 0.111 | 0.093 | 0.134 | 0.041 |

Per-seed means over the fires every seed of the model was scored on.

Research questions (paired Δ in new-burn IoU over test fires, 95 % CI):

1. Learned satellite features beyond engineered variables: U-Net+Prithvi vs U-Net: -0.001 [-0.011, +0.011] → not distinguishable; raw optical U-Net vs U-Net: +0.020 [+0.008, +0.034] → better.
2. Spatial multimodal learning vs per-pixel engineered model: U-Net vs pixel-logistic: +0.042 [+0.028, +0.055] → better.
3. Physics vs learned, and hybrid: pyretechnics vs U-Net+Prithvi: +0.042 [+0.020, +0.064] → better; ELMFIRE vs U-Net+Prithvi: +0.027 [+0.003, +0.050] → better; FARSITE vs U-Net+Prithvi: +0.057 [+0.037, +0.077] → better; hybrid vs U-Net+Prithvi: +0.019 [+0.006, +0.031] → better; hybrid vs pyretechnics: -0.023 [-0.048, +0.000] → not distinguishable.
4. Per-modality fusion vs early fusion (same trunk): fusion vs U-Net: +0.025 [+0.013, +0.037] → better; fusion vs U-Net, with optical: -0.004 [-0.018, +0.011] → not distinguishable.


Regime breakdown (held-out year), mean new-burn IoU over test scenes:

| model | wind low | wind mid | wind high | terrain low | terrain mid | terrain high |
|---|---|---|---|---|---|---|
| buffer_tuned | 0.185 | 0.219 | 0.213 | 0.213 | 0.236 | 0.144 |
| elmfire | 0.120 | 0.158 | 0.174 | 0.166 | 0.195 | 0.053 |
| farsite | 0.156 | 0.190 | 0.201 | 0.210 | 0.218 | 0.080 |
| front_logistic | 0.140 | 0.176 | 0.208 | 0.208 | 0.194 | 0.093 |
| front_logistic_phys | 0.148 | 0.194 | 0.221 | 0.219 | 0.214 | 0.097 |
| fusion | 0.137 | 0.152 | 0.159 | 0.171 | 0.158 | 0.104 |
| fusion_optical | 0.130 | 0.142 | 0.151 | 0.174 | 0.142 | 0.090 |
| hybrid | 0.129 | 0.152 | 0.152 | 0.171 | 0.160 | 0.078 |
| ours_ca | 0.178 | 0.197 | 0.217 | 0.217 | 0.234 | 0.105 |
| persistence | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| persistence_buf480m | 0.174 | 0.219 | 0.213 | 0.211 | 0.238 | 0.128 |
| pixel_logistic | 0.065 | 0.072 | 0.099 | 0.098 | 0.100 | 0.014 |
| pyretechnics | 0.134 | 0.179 | 0.186 | 0.183 | 0.208 | 0.071 |
| unet | 0.099 | 0.123 | 0.150 | 0.144 | 0.146 | 0.057 |
| unet_optical | 0.124 | 0.156 | 0.150 | 0.165 | 0.153 | 0.093 |
| unet_prithvi | 0.103 | 0.119 | 0.139 | 0.138 | 0.148 | 0.048 |
| wind_buffer | 0.186 | 0.216 | 0.214 | 0.211 | 0.235 | 0.145 |

Wind terciles on max HRRR 10 m wind over the horizon (cuts 5.7, 7.0 m/s); terrain terciles on within-scene slope std (cuts 7.5°, 8.4°).

Spread baselines (`modeling/spread`), selected on training fires only:

| run | fit scenes | selected | train new-burn IoU | largest standardized coefficients |
|---|---|---|---|---|
| buffer_tuned | 31 | radius 360 m, downwind 0 m per m/s of wind | 0.130 |  |
| front_logistic | 31 | threshold 0.14 | 0.152 | near_4km -1.15, near_1p5km +1.11, downwind_cos +0.82, goes_near +0.75 |
| front_logistic_phys | 31 | threshold 0.14 | 0.164 | near_4km -1.48, physics_near_1km +0.86, goes_near +0.76, downwind_cos +0.70 |
| ours_ca | 31 | threshold 0.76, tau 0.89 h | 0.159 | base 21 m/h, wind +0.005/(m/s), downwind +0.106/(m/s), upslope +3.02 |
| wind_buffer | 31 | radius 300 m, downwind 50 m per m/s of wind | 0.131 |  |

Training runs:

| run | channels (scene + extra) | fit / val scenes | epochs | best val IoU | seconds |
|---|---|---|---|---|---|
| fusion | 90 + 0 | 30 / 10 | 30 | 0.223 | 63 |
| fusion_optical | 97 + 0 | 30 / 10 | 30 | 0.215 | 69 |
| fusion_optical_s1 | 97 + 0 | 30 / 10 | 30 | 0.174 | 69 |
| fusion_optical_s2 | 97 + 0 | 30 / 10 | 30 | 0.074 | 69 |
| fusion_optical_s3 | 97 + 0 | 30 / 10 | 30 | 0.266 | 69 |
| fusion_optical_s4 | 97 + 0 | 30 / 10 | 30 | 0.213 | 69 |
| fusion_s1 | 90 + 0 | 30 / 10 | 30 | 0.123 | 64 |
| fusion_s2 | 90 + 0 | 30 / 10 | 30 | 0.064 | 63 |
| fusion_s3 | 90 + 0 | 30 / 10 | 30 | 0.296 | 64 |
| fusion_s4 | 90 + 0 | 30 / 10 | 30 | 0.202 | 64 |
| hybrid | 108 + 18 | 30 / 10 | 30 | 0.206 | 62 |
| hybrid_s1 | 108 + 18 | 30 / 10 | 30 | 0.114 | 62 |
| hybrid_s2 | 108 + 18 | 30 / 10 | 30 | 0.078 | 62 |
| hybrid_s3 | 108 + 18 | 30 / 10 | 30 | 0.302 | 62 |
| hybrid_s4 | 108 + 18 | 30 / 10 | 30 | 0.182 | 62 |
| pixel_logistic | 90 + 0 | 30 / 10 | 15 | 0.168 | 22 |
| pixel_logistic_s1 | 90 + 0 | 30 / 10 | 15 | 0.030 | 22 |
| pixel_logistic_s2 | 90 + 0 | 30 / 10 | 15 | 0.026 | 22 |
| pixel_logistic_s3 | 90 + 0 | 30 / 10 | 15 | 0.096 | 22 |
| pixel_logistic_s4 | 90 + 0 | 30 / 10 | 15 | 0.086 | 22 |
| unet | 90 + 0 | 30 / 10 | 30 | 0.204 | 54 |
| unet_optical | 97 + 0 | 30 / 10 | 30 | 0.198 | 57 |
| unet_optical_s1 | 97 + 0 | 30 / 10 | 30 | 0.098 | 58 |
| unet_optical_s2 | 97 + 0 | 30 / 10 | 30 | 0.084 | 57 |
| unet_optical_s3 | 97 + 0 | 30 / 10 | 30 | 0.260 | 57 |
| unet_optical_s4 | 97 + 0 | 30 / 10 | 30 | 0.191 | 58 |
| unet_prithvi | 107 + 17 | 30 / 10 | 30 | 0.162 | 61 |
| unet_prithvi_s1 | 107 + 17 | 30 / 10 | 30 | 0.097 | 61 |
| unet_prithvi_s2 | 107 + 17 | 30 / 10 | 30 | 0.070 | 62 |
| unet_prithvi_s3 | 107 + 17 | 30 / 10 | 30 | 0.299 | 62 |
| unet_prithvi_s4 | 107 + 17 | 30 / 10 | 30 | 0.135 | 62 |
| unet_s1 | 90 + 0 | 30 / 10 | 30 | 0.073 | 54 |
| unet_s2 | 90 + 0 | 30 / 10 | 30 | 0.069 | 54 |
| unet_s3 | 90 + 0 | 30 / 10 | 30 | 0.225 | 55 |
| unet_s4 | 90 + 0 | 30 / 10 | 30 | 0.162 | 54 |

## Generalization

Learned models were re-trained per split and scored only on that split's test fires. held-out fire: best learned model `ours_ca` new-burn IoU 0.137; held-out year: best learned model `ours_ca` new-burn IoU 0.177.

## Caveats

- **Labels:** labels are VIIRS active-fire detections, not mapped perimeters. Cloud, smoke and overpass timing cause false negatives in the target.
- **Physics inputs:** physics models use dry-season moisture scenarios (dead 100 h from gridMET) and are not calibrated per fire. LANDFIRE LF2016 predates 2017–2021 disturbances (partly covered by the fire-history layer).
- **Prithvi scale:** Prithvi was pre-trained at 30 m HLS; this experiment feeds 60 m Sentinel-2 reflectance, frozen, through 16 train-fitted PCA components.
- **Sample size:** the dataset is small (tens of fires). The CIs are wide, and differences whose CI includes 0 should not be read as effects.
- **Reproducibility:** GPU training (CUDA, Apple MPS) is fast but not bitwise reproducible; CPU runs are (tested). Single-seed learned results moved by up to ±0.03 new-burn IoU between runs, so learned models are compared on seed-averaged predictions where several seeds exist.
