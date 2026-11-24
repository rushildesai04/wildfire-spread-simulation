# Results: multi-fire experiment

Generated 2026-11-23 14:35 UTC by `scripts/run_experiment.py` at commit `f5badc7` (numbers computed from `data/evaluations/exp_*/records.jsonl`).

## Setup

- **Fires:** 70 western US wildfires from 2020–2021 with final size ≥ 40,000 acres (NIFC WFIGS catalogue), by fire region (GACC): NWCC 20, ONCC 18, SWCC 8, GBCC 7, NRCC 7, OSCC 6, RMCC 4. Scene boxes are 20 km, centred on the point of origin.
- **Scenes:** 343 scenes (60 m grid), with reference times every 48 h starting 24 h after discovery and running for up to 12 days.
- **Target:** VIIRS (S-NPP, standard processing) active-fire detections in (as_of, as_of+24 h]. Inputs use detections ≥ 3 h before as_of.
- **Scored scenes:** only scenes with at least one burning cell at as_of are scored (the spread task), for every model alike. Scenes where the fire had left the box, or VIIRS saw nothing, are excluded.
- **Metrics:**
  - IoU over all target cells.
  - **New-burn IoU** over cells not burning at as_of. This measures spread, so persistence scores 0.
  - **Far-front IoU** over new-burn cells more than 500 m from the current fire. VIIRS footprints are 190–400 m boxes, so near cells can turn "new" through detection geometry alone; far cells need actual spread. A footprint-sized buffer scores ~0 here.
  - Dice, Brier, ECE (mean of per-scene ECE, probabilistic models only: for a 0/1 forecast ECE equals Brier), and boundary ASSD.
  - Probabilistic predictions are thresholded at 0.5, except models that carry a decision threshold chosen on their training fires (`params.decision_threshold`, recorded per evaluation record).
- **Splits:** held-out fire (30 % of fires), held-out year (train 2020, test 2021), held-out region (test on NWCC, Oregon/Washington; train on every other region). Train scenes within 20 km of any test scene are removed regardless of date (spatial-only buffer). A same-site fire one year earlier shares terrain, fuels and fire history with the test fire.
- **Train-fitted spread baselines** (`modeling/spread`, fitted on each split's training fires only): `buffer_tuned` (isotropic radius grid-searched), `wind_buffer` (radius plus downwind reach proportional to HRRR wind), `front_logistic` (L2 logistic on engineered fire-relative features: distance, downwind/upslope alignment, fuels, moisture), `front_logistic_phys` (same, plus the pyretechnics forecast as two features).
- **Our model, `ours_ca`:** a learned minimum-travel-time spread automaton (`modeling/spread/ca.py`). Per-cell rate of spread = exp(linear in fuels, canopy, moisture, burn history, Sentinel-2 NDVI/NBR), faster with wind speed, downwind and upslope (coefficients constrained >= 0). Trained end to end (soft IoU) on each split's training fires; P = sigmoid((24 h - arrival) / tau). The same equations run live in the demo.
- **Reference model:** `persistence_buf480m` (current fire buffered by 480 m).
- **Inputs:** every input passed the as-of temporal checks. LANDFIRE LF2016 uses the condition-date policy and is flagged. GOES fire detections: GOES-17.

## Results

### Held-out fire

Train: 202 scenes / 41 fires (40 scenes removed by the 20 km spatial buffer). Test: 75 of 101 test scenes scored, 19 fires; 26 excluded because nothing was burning at as_of (the spread task needs a current fire), 0 excluded for a missing prediction. Every model is scored on the same scenes.

| model | family | IoU | new-burn IoU | Δ new-burn IoU vs persistence+480 m | far-front IoU (>500 m) | Dice | Brier | ECE | ASSD (m) |
|---|---|---|---|---|---|---|---|---|---|
| ours_ca | learned | 0.209 [0.150, 0.270] | 0.148 [0.109, 0.190] | +0.014 [+0.008, +0.022] | 0.030 [0.017, 0.047] | 0.314 | 0.062 | 0.063 | 1144 |
| front_logistic_phys | hybrid | 0.204 [0.153, 0.259] | 0.146 [0.113, 0.181] | +0.012 [-0.002, +0.027] | 0.084 [0.049, 0.119] | 0.312 | 0.026 | 0.024 | 1057 |
| front_logistic | learned | 0.198 [0.142, 0.253] | 0.139 [0.103, 0.174] | +0.005 [-0.007, +0.015] | 0.071 [0.043, 0.097] | 0.304 | 0.027 | 0.025 | 1097 |
| wind_buffer | baseline | 0.202 [0.145, 0.262] | 0.139 [0.102, 0.174] | +0.005 [+0.001, +0.010] | 0.008 [0.002, 0.016] | 0.306 | 0.063 | n/a | 1144 |
| buffer_tuned | baseline | 0.204 [0.142, 0.264] | 0.138 [0.098, 0.176] | +0.004 [-0.002, +0.011] | 0.000 [0.000, 0.000] | 0.308 | 0.060 | n/a | 1128 |
| persistence_buf480m | baseline | 0.194 [0.139, 0.250] | 0.133 [0.099, 0.169] | ref | 0.000 [0.000, 0.000] | 0.297 | 0.067 | n/a | 1188 |
| fusion | learned | 0.192 [0.141, 0.247] | 0.130 [0.098, 0.164] | -0.003 [-0.016, +0.009] | 0.055 [0.036, 0.077] | 0.294 | 0.097 | 0.206 | 1297 |
| farsite | physics | 0.178 [0.125, 0.232] | 0.123 [0.088, 0.160] | -0.011 [-0.025, +0.002] | 0.048 [0.028, 0.073] | 0.276 | 0.100 | n/a | 1364 |
| fusion_optical | learned | 0.168 [0.123, 0.208] | 0.122 [0.091, 0.150] | -0.012 [-0.030, +0.005] | 0.067 [0.046, 0.088] | 0.266 | 0.079 | 0.181 | 1471 |
| hybrid | learned | 0.166 [0.120, 0.212] | 0.117 [0.085, 0.149] | -0.016 [-0.041, +0.006] | 0.062 [0.040, 0.083] | 0.262 | 0.075 | 0.140 | 1709 |
| unet | learned | 0.174 [0.125, 0.220] | 0.115 [0.084, 0.147] | -0.018 [-0.035, -0.002] | 0.056 [0.035, 0.077] | 0.272 | 0.077 | 0.146 | 2300 |
| unet_prithvi | learned | 0.166 [0.122, 0.211] | 0.113 [0.084, 0.142] | -0.021 [-0.043, -0.001] | 0.060 [0.038, 0.084] | 0.262 | 0.078 | 0.142 | 2407 |
| unet_jepa | learned | 0.158 [0.116, 0.202] | 0.112 [0.084, 0.142] | -0.021 [-0.048, +0.003] | 0.063 [0.042, 0.085] | 0.251 | 0.081 | 0.142 | 2222 |
| fusion_jepa | learned | 0.159 [0.118, 0.198] | 0.112 [0.085, 0.138] | -0.021 [-0.039, -0.005] | 0.058 [0.039, 0.075] | 0.252 | 0.093 | 0.200 | 1607 |
| unet_optical | learned | 0.158 [0.116, 0.199] | 0.105 [0.078, 0.134] | -0.029 [-0.050, -0.010] | 0.059 [0.040, 0.079] | 0.251 | 0.088 | 0.171 | 1939 |
| pyretechnics | physics | 0.151 [0.105, 0.198] | 0.105 [0.074, 0.136] | -0.029 [-0.052, -0.010] | 0.046 [0.029, 0.067] | 0.240 | 0.117 | n/a | 1553 |
| elmfire | physics | 0.137 [0.093, 0.182] | 0.087 [0.062, 0.112] | -0.047 [-0.069, -0.026] | 0.038 [0.024, 0.053] | 0.218 | 0.156 | n/a | 1981 |
| pixel_logistic | learned | 0.067 [0.044, 0.089] | 0.049 [0.030, 0.067] | -0.085 [-0.125, -0.049] | 0.034 [0.020, 0.049] | 0.115 | 0.191 | 0.387 | 4687 |
| persistence | baseline | 0.188 [0.129, 0.246] | 0.000 [0.000, 0.000] | -0.141 [-0.175, -0.106] | 0.000 [0.000, 0.000] | 0.286 | 0.043 | n/a | 976 |

Means over fires (each fire's scenes averaged first); brackets are 95 % CIs from 2,000 bootstrap resamples of test fires.


Seed spread: each learned model's mean new-burn IoU over test fires, per training seed (the rows above average every scene over these seeds before bootstrapping fires):

| model | seeds | fires | mean | min | max | max - min |
|---|---|---|---|---|---|---|
| fusion | 5 | 19 | 0.130 | 0.118 | 0.138 | 0.020 |
| fusion_jepa | 5 | 19 | 0.112 | 0.096 | 0.130 | 0.034 |
| fusion_optical | 5 | 19 | 0.122 | 0.117 | 0.129 | 0.012 |
| hybrid | 5 | 19 | 0.117 | 0.110 | 0.128 | 0.018 |
| pixel_logistic | 5 | 19 | 0.049 | 0.039 | 0.056 | 0.018 |
| unet | 5 | 18 | 0.124 | 0.109 | 0.136 | 0.027 |
| unet_jepa | 5 | 18 | 0.120 | 0.101 | 0.134 | 0.033 |
| unet_optical | 5 | 18 | 0.111 | 0.107 | 0.117 | 0.010 |
| unet_prithvi | 5 | 18 | 0.121 | 0.094 | 0.144 | 0.050 |

Per-seed means over the fires every seed of the model was scored on.

Research questions (paired Δ new-burn IoU over test fires, fire-bootstrap 95 % CI; two-sided sign-flip permutation p over fires; Holm correction over the 13 pre-registered comparisons of this split; a claim needs Holm p < 0.05):

1. Learned satellite features beyond engineered variables: U-Net+Prithvi vs U-Net: -0.003 [-0.011, +0.004], p=0.5, Holm p=1 (19 fires) → not distinguishable; raw optical U-Net vs U-Net: -0.011 [-0.019, -0.002], p=0.0243, Holm p=0.195 (19 fires) → not distinguishable.
2. Spatial multimodal learning vs per-pixel engineered model: U-Net vs pixel-logistic: +0.067 [+0.043, +0.092], p=0.00015, Holm p=0.00165 (19 fires) → better.
3. Physics vs learned, and hybrid: pyretechnics vs U-Net+Prithvi: -0.008 [-0.025, +0.009], p=0.396, Holm p=1 (19 fires) → not distinguishable; ELMFIRE vs U-Net+Prithvi: -0.026 [-0.044, -0.010], p=0.0055, Holm p=0.055 (19 fires) → not distinguishable; FARSITE vs U-Net+Prithvi: +0.010 [-0.008, +0.030], p=0.337, Holm p=1 (19 fires) → not distinguishable; hybrid vs U-Net+Prithvi: +0.004 [-0.006, +0.016], p=0.533, Holm p=1 (19 fires) → not distinguishable; hybrid vs pyretechnics: +0.012 [+0.001, +0.024], p=0.0533, Holm p=0.373 (19 fires) → not distinguishable.
4. Per-modality fusion vs early fusion (same trunk): fusion vs U-Net: +0.015 [+0.005, +0.026], p=0.00895, Holm p=0.0805 (19 fires) → not distinguishable; fusion vs U-Net, with optical: +0.017 [+0.010, +0.025], p=0.0001, Holm p=0.0013 (19 fires) → better.
5. Our self-supervised multimodal encoder (JEPA) features: U-Net+JEPA vs U-Net with optical: +0.008 [-0.003, +0.018], p=0.145, Holm p=0.872 (19 fires) → not distinguishable; U-Net+JEPA vs U-Net+Prithvi: -0.000 [-0.009, +0.008], p=0.975, Holm p=1 (19 fires) → not distinguishable; fusion+JEPA vs fusion with optical: -0.010 [-0.014, -0.006], p=0.0001, Holm p=0.0013 (19 fires) → worse.


Regime breakdown (held-out fire), mean new-burn IoU over test scenes:

| model | wind low | wind mid | wind high | terrain low | terrain mid | terrain high |
|---|---|---|---|---|---|---|
| buffer_tuned | 0.198 | 0.143 | 0.104 | 0.116 | 0.160 | 0.177 |
| elmfire | 0.108 | 0.087 | 0.088 | 0.091 | 0.067 | 0.121 |
| farsite | 0.148 | 0.124 | 0.113 | 0.110 | 0.108 | 0.166 |
| front_logistic | 0.168 | 0.163 | 0.106 | 0.135 | 0.146 | 0.158 |
| front_logistic_phys | 0.176 | 0.164 | 0.114 | 0.142 | 0.145 | 0.168 |
| fusion | 0.161 | 0.145 | 0.112 | 0.131 | 0.126 | 0.160 |
| fusion_jepa | 0.123 | 0.131 | 0.109 | 0.121 | 0.091 | 0.146 |
| fusion_optical | 0.135 | 0.143 | 0.118 | 0.132 | 0.099 | 0.159 |
| hybrid | 0.123 | 0.138 | 0.115 | 0.128 | 0.085 | 0.156 |
| ours_ca | 0.193 | 0.160 | 0.118 | 0.125 | 0.156 | 0.195 |
| persistence | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| persistence_buf480m | 0.177 | 0.143 | 0.111 | 0.115 | 0.140 | 0.179 |
| pixel_logistic | 0.035 | 0.049 | 0.079 | 0.075 | 0.019 | 0.060 |
| pyretechnics | 0.116 | 0.112 | 0.097 | 0.099 | 0.082 | 0.142 |
| unet | 0.139 | 0.134 | 0.105 | 0.127 | 0.096 | 0.150 |
| unet_jepa | 0.119 | 0.135 | 0.113 | 0.131 | 0.081 | 0.146 |
| unet_optical | 0.116 | 0.118 | 0.107 | 0.117 | 0.072 | 0.146 |
| unet_prithvi | 0.122 | 0.137 | 0.109 | 0.127 | 0.085 | 0.150 |
| wind_buffer | 0.192 | 0.148 | 0.108 | 0.116 | 0.157 | 0.182 |

Wind terciles on max HRRR 10 m wind over the horizon (cuts 6.1, 7.9 m/s); terrain terciles on within-scene slope std (cuts 7.6°, 8.5°).

Spread baselines (`modeling/spread`), selected on training fires only:

| run | fit scenes | selected | train new-burn IoU | largest standardized coefficients |
|---|---|---|---|---|
| buffer_tuned | 148 | radius 360 m, downwind 0 m per m/s of wind | 0.146 |  |
| front_logistic | 148 | threshold 0.12 | 0.150 | goes_near +0.63, downwind_cos +0.46, near_1p5km +0.41, near_4km +0.39 |
| front_logistic_phys | 148 | threshold 0.12 | 0.149 | goes_near +0.63, physics_near_1km +0.59, near_0p5km +0.43, downwind_cos +0.39 |
| ours_ca | 148 | threshold 0.80, tau 0.84 h | 0.153 | base 24 m/h, wind +0.083/(m/s), downwind +0.129/(m/s), upslope +0.37 |
| wind_buffer | 148 | radius 360 m, downwind 50 m per m/s of wind | 0.148 |  |

Training runs:

| run | channels (scene + extra) | fit / val scenes | epochs | best val IoU | seconds |
|---|---|---|---|---|---|
| fusion | 90 + 0 | 162 / 40 | 30 | 0.212 | 86 |
| fusion_jepa | 114 + 17 | 162 / 40 | 30 | 0.179 | 112 |
| fusion_jepa_s1 | 114 + 17 | 162 / 40 | 30 | 0.248 | 105 |
| fusion_jepa_s2 | 114 + 17 | 162 / 40 | 30 | 0.155 | 105 |
| fusion_jepa_s3 | 114 + 17 | 162 / 40 | 30 | 0.195 | 106 |
| fusion_jepa_s4 | 114 + 17 | 162 / 40 | 30 | 0.211 | 106 |
| fusion_optical | 97 + 0 | 162 / 40 | 30 | 0.198 | 92 |
| fusion_optical_s1 | 97 + 0 | 162 / 40 | 30 | 0.238 | 92 |
| fusion_optical_s2 | 97 + 0 | 162 / 40 | 30 | 0.152 | 92 |
| fusion_optical_s3 | 97 + 0 | 162 / 40 | 30 | 0.207 | 92 |
| fusion_optical_s4 | 97 + 0 | 162 / 40 | 30 | 0.222 | 92 |
| fusion_s1 | 90 + 0 | 162 / 40 | 30 | 0.237 | 85 |
| fusion_s2 | 90 + 0 | 162 / 40 | 30 | 0.174 | 85 |
| fusion_s3 | 90 + 0 | 162 / 40 | 30 | 0.213 | 85 |
| fusion_s4 | 90 + 0 | 162 / 40 | 30 | 0.218 | 86 |
| hybrid | 108 + 18 | 162 / 40 | 30 | 0.178 | 80 |
| hybrid_s1 | 108 + 18 | 162 / 40 | 30 | 0.233 | 80 |
| hybrid_s2 | 108 + 18 | 162 / 40 | 30 | 0.154 | 81 |
| hybrid_s3 | 108 + 18 | 162 / 40 | 30 | 0.199 | 81 |
| hybrid_s4 | 108 + 18 | 162 / 40 | 30 | 0.223 | 81 |
| pixel_logistic | 90 + 0 | 162 / 40 | 15 | 0.084 | 30 |
| pixel_logistic_s1 | 90 + 0 | 162 / 40 | 15 | 0.083 | 27 |
| pixel_logistic_s2 | 90 + 0 | 162 / 40 | 15 | 0.054 | 27 |
| pixel_logistic_s3 | 90 + 0 | 162 / 40 | 15 | 0.138 | 27 |
| pixel_logistic_s4 | 90 + 0 | 162 / 40 | 15 | 0.045 | 27 |
| unet | 90 + 0 | 162 / 40 | 30 | 0.196 | 77 |
| unet_jepa | 114 + 17 | 162 / 40 | 30 | 0.192 | 84 |
| unet_jepa_s1 | 114 + 17 | 162 / 40 | 30 | 0.222 | 84 |
| unet_jepa_s2 | 114 + 17 | 162 / 40 | 30 | 0.188 | 85 |
| unet_jepa_s3 | 114 + 17 | 162 / 40 | 30 | 0.192 | 85 |
| unet_jepa_s4 | 114 + 17 | 162 / 40 | 30 | 0.211 | 86 |
| unet_optical | 97 + 0 | 162 / 40 | 30 | 0.196 | 73 |
| unet_optical_s1 | 97 + 0 | 162 / 40 | 30 | 0.216 | 74 |
| unet_optical_s2 | 97 + 0 | 162 / 40 | 30 | 0.168 | 74 |
| unet_optical_s3 | 97 + 0 | 162 / 40 | 30 | 0.177 | 74 |
| unet_optical_s4 | 97 + 0 | 162 / 40 | 30 | 0.215 | 74 |
| unet_prithvi | 107 + 17 | 162 / 40 | 30 | 0.202 | 80 |
| unet_prithvi_s1 | 107 + 17 | 162 / 40 | 30 | 0.232 | 79 |
| unet_prithvi_s2 | 107 + 17 | 162 / 40 | 30 | 0.168 | 80 |
| unet_prithvi_s3 | 107 + 17 | 162 / 40 | 30 | 0.185 | 79 |
| unet_prithvi_s4 | 107 + 17 | 162 / 40 | 30 | 0.217 | 80 |
| unet_s1 | 90 + 0 | 162 / 40 | 30 | 0.242 | 70 |
| unet_s2 | 90 + 0 | 162 / 40 | 30 | 0.177 | 71 |
| unet_s3 | 90 + 0 | 162 / 40 | 30 | 0.187 | 70 |
| unet_s4 | 90 + 0 | 162 / 40 | 30 | 0.224 | 72 |

### Held-out year

Train: 128 scenes / 27 fires (60 scenes removed by the 20 km spatial buffer). Test: 112 of 155 test scenes scored, 27 fires; 43 excluded because nothing was burning at as_of (the spread task needs a current fire), 0 excluded for a missing prediction. Every model is scored on the same scenes.

| model | family | IoU | new-burn IoU | Δ new-burn IoU vs persistence+480 m | far-front IoU (>500 m) | Dice | Brier | ECE | ASSD (m) |
|---|---|---|---|---|---|---|---|---|---|
| wind_buffer | baseline | 0.231 [0.178, 0.278] | 0.158 [0.127, 0.189] | +0.002 [-0.001, +0.006] | 0.033 [0.021, 0.045] | 0.346 | 0.071 | n/a | 1031 |
| ours_ca | learned | 0.234 [0.186, 0.283] | 0.158 [0.127, 0.187] | +0.002 [-0.004, +0.009] | 0.028 [0.019, 0.037] | 0.351 | 0.068 | 0.069 | 1007 |
| buffer_tuned | baseline | 0.226 [0.177, 0.272] | 0.156 [0.124, 0.186] | +0.000 [+0.000, +0.000] | 0.000 [0.000, 0.000] | 0.341 | 0.074 | n/a | 1061 |
| persistence_buf480m | baseline | 0.226 [0.177, 0.273] | 0.156 [0.125, 0.188] | ref | 0.000 [0.000, 0.000] | 0.341 | 0.074 | n/a | 1061 |
| front_logistic_phys | hybrid | 0.197 [0.153, 0.237] | 0.140 [0.111, 0.168] | -0.028 [-0.049, -0.008] | 0.057 [0.037, 0.077] | 0.301 | 0.030 | 0.028 | 1084 |
| farsite | physics | 0.203 [0.156, 0.248] | 0.140 [0.110, 0.168] | -0.016 [-0.028, -0.004] | 0.053 [0.037, 0.069] | 0.312 | 0.112 | n/a | 1204 |
| front_logistic | learned | 0.179 [0.137, 0.225] | 0.124 [0.095, 0.154] | -0.038 [-0.063, -0.014] | 0.052 [0.034, 0.073] | 0.276 | 0.031 | 0.028 | 1158 |
| pyretechnics | physics | 0.177 [0.136, 0.216] | 0.122 [0.095, 0.150] | -0.033 [-0.051, -0.017] | 0.057 [0.042, 0.074] | 0.278 | 0.134 | n/a | 1439 |
| fusion_optical | learned | 0.176 [0.145, 0.208] | 0.117 [0.098, 0.136] | -0.039 [-0.062, -0.019] | 0.053 [0.038, 0.067] | 0.279 | 0.147 | 0.286 | 2105 |
| fusion_jepa | learned | 0.183 [0.148, 0.218] | 0.116 [0.096, 0.136] | -0.040 [-0.060, -0.019] | 0.050 [0.036, 0.066] | 0.288 | 0.131 | 0.249 | 2022 |
| fusion | learned | 0.172 [0.140, 0.206] | 0.111 [0.092, 0.131] | -0.045 [-0.065, -0.025] | 0.049 [0.035, 0.064] | 0.274 | 0.141 | 0.281 | 2251 |
| hybrid | learned | 0.166 [0.137, 0.194] | 0.106 [0.086, 0.127] | -0.049 [-0.073, -0.027] | 0.056 [0.040, 0.072] | 0.265 | 0.105 | 0.175 | 2157 |
| elmfire | physics | 0.163 [0.123, 0.206] | 0.106 [0.080, 0.133] | -0.050 [-0.066, -0.033] | 0.052 [0.037, 0.067] | 0.258 | 0.170 | n/a | 1752 |
| unet | learned | 0.167 [0.134, 0.198] | 0.103 [0.083, 0.122] | -0.053 [-0.076, -0.030] | 0.053 [0.037, 0.068] | 0.267 | 0.133 | 0.250 | 2604 |
| unet_optical | learned | 0.156 [0.127, 0.184] | 0.102 [0.084, 0.122] | -0.054 [-0.078, -0.030] | 0.052 [0.036, 0.068] | 0.252 | 0.128 | 0.236 | 2585 |
| unet_prithvi | learned | 0.149 [0.118, 0.178] | 0.098 [0.076, 0.119] | -0.058 [-0.085, -0.031] | 0.055 [0.038, 0.071] | 0.241 | 0.126 | 0.226 | 2788 |
| unet_jepa | learned | 0.139 [0.109, 0.169] | 0.081 [0.060, 0.102] | -0.075 [-0.103, -0.047] | 0.045 [0.031, 0.060] | 0.225 | 0.129 | 0.235 | 2800 |
| pixel_logistic | learned | 0.089 [0.065, 0.116] | 0.059 [0.042, 0.077] | -0.097 [-0.124, -0.069] | 0.035 [0.023, 0.048] | 0.151 | 0.181 | 0.364 | 4422 |
| persistence | baseline | 0.219 [0.167, 0.267] | 0.000 [0.000, 0.000] | -0.168 [-0.198, -0.140] | 0.000 [0.000, 0.000] | 0.331 | 0.048 | n/a | 810 |

Means over fires (each fire's scenes averaged first); brackets are 95 % CIs from 2,000 bootstrap resamples of test fires.


Seed spread: each learned model's mean new-burn IoU over test fires, per training seed (the rows above average every scene over these seeds before bootstrapping fires):

| model | seeds | fires | mean | min | max | max - min |
|---|---|---|---|---|---|---|
| fusion | 5 | 27 | 0.111 | 0.094 | 0.122 | 0.028 |
| fusion_jepa | 5 | 27 | 0.116 | 0.094 | 0.133 | 0.038 |
| fusion_optical | 5 | 26 | 0.121 | 0.112 | 0.137 | 0.025 |
| hybrid | 5 | 26 | 0.111 | 0.084 | 0.121 | 0.037 |
| pixel_logistic | 5 | 27 | 0.059 | 0.052 | 0.064 | 0.012 |
| unet | 5 | 26 | 0.107 | 0.091 | 0.128 | 0.038 |
| unet_jepa | 5 | 26 | 0.084 | 0.071 | 0.095 | 0.024 |
| unet_optical | 5 | 26 | 0.106 | 0.074 | 0.130 | 0.055 |
| unet_prithvi | 5 | 25 | 0.106 | 0.079 | 0.123 | 0.044 |

Per-seed means over the fires every seed of the model was scored on.

Research questions (paired Δ new-burn IoU over test fires, fire-bootstrap 95 % CI; two-sided sign-flip permutation p over fires; Holm correction over the 13 pre-registered comparisons of this split; a claim needs Holm p < 0.05):

1. Learned satellite features beyond engineered variables: U-Net+Prithvi vs U-Net: -0.004 [-0.012, +0.003], p=0.238, Holm p=0.953 (27 fires) → not distinguishable; raw optical U-Net vs U-Net: -0.000 [-0.005, +0.004], p=0.897, Holm p=1 (27 fires) → not distinguishable.
2. Spatial multimodal learning vs per-pixel engineered model: U-Net vs pixel-logistic: +0.044 [+0.034, +0.053], p=5e-05, Holm p=0.00065 (27 fires) → better.
3. Physics vs learned, and hybrid: pyretechnics vs U-Net+Prithvi: +0.024 [+0.004, +0.046], p=0.0293, Holm p=0.234 (27 fires) → not distinguishable; ELMFIRE vs U-Net+Prithvi: +0.008 [-0.011, +0.027], p=0.419, Holm p=1 (27 fires) → not distinguishable; FARSITE vs U-Net+Prithvi: +0.042 [+0.020, +0.064], p=0.001, Holm p=0.01 (27 fires) → better; hybrid vs U-Net+Prithvi: +0.008 [+0.000, +0.016], p=0.0588, Holm p=0.353 (27 fires) → not distinguishable; hybrid vs pyretechnics: -0.016 [-0.032, +0.000], p=0.0763, Holm p=0.381 (27 fires) → not distinguishable.
4. Per-modality fusion vs early fusion (same trunk): fusion vs U-Net: +0.009 [+0.001, +0.017], p=0.041, Holm p=0.287 (27 fires) → not distinguishable; fusion vs U-Net, with optical: +0.015 [+0.005, +0.025], p=0.0032, Holm p=0.0288 (27 fires) → better.
5. Our self-supervised multimodal encoder (JEPA) features: U-Net+JEPA vs U-Net with optical: -0.022 [-0.031, -0.013], p=0.00015, Holm p=0.00165 (27 fires) → worse; U-Net+JEPA vs U-Net+Prithvi: -0.017 [-0.023, -0.011], p=5e-05, Holm p=0.00065 (27 fires) → worse; fusion+JEPA vs fusion with optical: -0.001 [-0.005, +0.004], p=0.823, Holm p=1 (27 fires) → not distinguishable.


Regime breakdown (held-out year), mean new-burn IoU over test scenes:

| model | wind low | wind mid | wind high | terrain low | terrain mid | terrain high |
|---|---|---|---|---|---|---|
| buffer_tuned | 0.196 | 0.178 | 0.144 | 0.163 | 0.191 | 0.166 |
| elmfire | 0.129 | 0.113 | 0.102 | 0.127 | 0.119 | 0.097 |
| farsite | 0.180 | 0.143 | 0.129 | 0.154 | 0.158 | 0.140 |
| front_logistic | 0.151 | 0.136 | 0.110 | 0.167 | 0.136 | 0.093 |
| front_logistic_phys | 0.163 | 0.148 | 0.121 | 0.167 | 0.154 | 0.110 |
| fusion | 0.139 | 0.116 | 0.106 | 0.128 | 0.115 | 0.117 |
| fusion_jepa | 0.145 | 0.122 | 0.109 | 0.127 | 0.123 | 0.125 |
| fusion_optical | 0.141 | 0.126 | 0.110 | 0.129 | 0.123 | 0.126 |
| hybrid | 0.123 | 0.117 | 0.105 | 0.129 | 0.107 | 0.107 |
| ours_ca | 0.209 | 0.180 | 0.137 | 0.173 | 0.189 | 0.165 |
| persistence | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| persistence_buf480m | 0.196 | 0.178 | 0.144 | 0.163 | 0.191 | 0.166 |
| pixel_logistic | 0.075 | 0.062 | 0.057 | 0.088 | 0.051 | 0.053 |
| pyretechnics | 0.149 | 0.130 | 0.114 | 0.139 | 0.139 | 0.114 |
| unet | 0.122 | 0.113 | 0.096 | 0.124 | 0.100 | 0.106 |
| unet_jepa | 0.095 | 0.082 | 0.081 | 0.104 | 0.077 | 0.074 |
| unet_optical | 0.115 | 0.112 | 0.099 | 0.118 | 0.103 | 0.104 |
| unet_prithvi | 0.113 | 0.102 | 0.097 | 0.123 | 0.095 | 0.091 |
| wind_buffer | 0.201 | 0.185 | 0.142 | 0.166 | 0.199 | 0.164 |

Wind terciles on max HRRR 10 m wind over the horizon (cuts 6.2, 7.8 m/s); terrain terciles on within-scene slope std (cuts 7.6°, 8.5°).

Spread baselines (`modeling/spread`), selected on training fires only:

| run | fit scenes | selected | train new-burn IoU | largest standardized coefficients |
|---|---|---|---|---|
| buffer_tuned | 92 | radius 480 m, downwind 0 m per m/s of wind | 0.116 |  |
| front_logistic | 92 | threshold 0.14 | 0.124 | goes_near +0.76, downwind_cos +0.69, fm100 -0.68, near_1p5km +0.62 |
| front_logistic_phys | 92 | threshold 0.14 | 0.128 | near_4km -0.94, physics_near_1km +0.81, fm100 -0.76, goes_near +0.72 |
| ours_ca | 92 | threshold 0.90, tau 0.82 h | 0.134 | base 20 m/h, wind +0.143/(m/s), downwind +0.143/(m/s), upslope +1.65 |
| wind_buffer | 92 | radius 300 m, downwind 150 m per m/s of wind | 0.120 |  |

Training runs:

| run | channels (scene + extra) | fit / val scenes | epochs | best val IoU | seconds |
|---|---|---|---|---|---|
| fusion | 90 + 0 | 103 / 25 | 30 | 0.219 | 76 |
| fusion_jepa | 114 + 17 | 103 / 25 | 30 | 0.219 | 94 |
| fusion_jepa_s1 | 114 + 17 | 103 / 25 | 30 | 0.185 | 94 |
| fusion_jepa_s2 | 114 + 17 | 107 / 21 | 30 | 0.221 | 91 |
| fusion_jepa_s3 | 114 + 17 | 106 / 22 | 30 | 0.124 | 93 |
| fusion_jepa_s4 | 114 + 17 | 103 / 25 | 30 | 0.239 | 94 |
| fusion_optical | 97 + 0 | 103 / 25 | 30 | 0.221 | 83 |
| fusion_optical_s1 | 97 + 0 | 103 / 25 | 30 | 0.173 | 82 |
| fusion_optical_s2 | 97 + 0 | 107 / 21 | 30 | 0.222 | 81 |
| fusion_optical_s3 | 97 + 0 | 106 / 22 | 30 | 0.118 | 81 |
| fusion_optical_s4 | 97 + 0 | 103 / 25 | 30 | 0.240 | 83 |
| fusion_s1 | 90 + 0 | 103 / 25 | 30 | 0.123 | 76 |
| fusion_s2 | 90 + 0 | 107 / 21 | 30 | 0.192 | 74 |
| fusion_s3 | 90 + 0 | 106 / 22 | 30 | 0.112 | 74 |
| fusion_s4 | 90 + 0 | 103 / 25 | 30 | 0.237 | 77 |
| hybrid | 108 + 18 | 103 / 25 | 30 | 0.238 | 74 |
| hybrid_s1 | 108 + 18 | 103 / 25 | 30 | 0.166 | 73 |
| hybrid_s2 | 108 + 18 | 107 / 21 | 30 | 0.214 | 72 |
| hybrid_s3 | 108 + 18 | 106 / 22 | 30 | 0.138 | 71 |
| hybrid_s4 | 108 + 18 | 103 / 25 | 30 | 0.246 | 73 |
| pixel_logistic | 90 + 0 | 103 / 25 | 15 | 0.088 | 25 |
| pixel_logistic_s1 | 90 + 0 | 103 / 25 | 15 | 0.096 | 25 |
| pixel_logistic_s2 | 90 + 0 | 107 / 21 | 15 | 0.139 | 24 |
| pixel_logistic_s3 | 90 + 0 | 106 / 22 | 15 | 0.084 | 24 |
| pixel_logistic_s4 | 90 + 0 | 103 / 25 | 15 | 0.157 | 25 |
| unet | 90 + 0 | 103 / 25 | 30 | 0.184 | 65 |
| unet_jepa | 114 + 17 | 103 / 25 | 30 | 0.185 | 78 |
| unet_jepa_s1 | 114 + 17 | 103 / 25 | 30 | 0.147 | 76 |
| unet_jepa_s2 | 114 + 17 | 107 / 21 | 30 | 0.243 | 75 |
| unet_jepa_s3 | 114 + 17 | 106 / 22 | 30 | 0.109 | 76 |
| unet_jepa_s4 | 114 + 17 | 103 / 25 | 30 | 0.230 | 77 |
| unet_optical | 97 + 0 | 103 / 25 | 30 | 0.188 | 69 |
| unet_optical_s1 | 97 + 0 | 103 / 25 | 30 | 0.158 | 68 |
| unet_optical_s2 | 97 + 0 | 107 / 21 | 30 | 0.221 | 66 |
| unet_optical_s3 | 97 + 0 | 106 / 22 | 30 | 0.119 | 67 |
| unet_optical_s4 | 97 + 0 | 103 / 25 | 30 | 0.212 | 68 |
| unet_prithvi | 107 + 17 | 103 / 25 | 30 | 0.188 | 73 |
| unet_prithvi_s1 | 107 + 17 | 103 / 25 | 30 | 0.138 | 72 |
| unet_prithvi_s2 | 107 + 17 | 107 / 21 | 30 | 0.235 | 71 |
| unet_prithvi_s3 | 107 + 17 | 106 / 22 | 30 | 0.150 | 71 |
| unet_prithvi_s4 | 107 + 17 | 103 / 25 | 30 | 0.227 | 73 |
| unet_s1 | 90 + 0 | 103 / 25 | 30 | 0.135 | 65 |
| unet_s2 | 90 + 0 | 107 / 21 | 30 | 0.210 | 64 |
| unet_s3 | 90 + 0 | 106 / 22 | 30 | 0.102 | 63 |
| unet_s4 | 90 + 0 | 103 / 25 | 30 | 0.227 | 66 |

### Held-out region

Train: 243 scenes / 50 fires (0 scenes removed by the 20 km spatial buffer). Test: 60 of 100 test scenes scored, 16 fires; 39 excluded because nothing was burning at as_of (the spread task needs a current fire), 1 excluded for a missing prediction. Every model is scored on the same scenes.

| model | family | IoU | new-burn IoU | Δ new-burn IoU vs persistence+480 m | far-front IoU (>500 m) | Dice | Brier | ECE | ASSD (m) |
|---|---|---|---|---|---|---|---|---|---|
| front_logistic_phys | hybrid | 0.216 [0.164, 0.261] | 0.139 [0.106, 0.167] | -0.001 [-0.032, +0.034] | 0.056 [0.030, 0.089] | 0.328 | 0.020 | 0.020 | 932 |
| wind_buffer | baseline | 0.208 [0.147, 0.276] | 0.138 [0.097, 0.180] | +0.007 [+0.003, +0.012] | 0.003 [0.001, 0.008] | 0.317 | 0.060 | n/a | 1175 |
| ours_ca | learned | 0.205 [0.141, 0.266] | 0.137 [0.097, 0.174] | +0.006 [+0.000, +0.012] | 0.035 [0.021, 0.050] | 0.313 | 0.059 | 0.060 | 1177 |
| buffer_tuned | baseline | 0.206 [0.141, 0.272] | 0.135 [0.094, 0.176] | +0.004 [+0.001, +0.007] | 0.000 [0.000, 0.000] | 0.313 | 0.061 | n/a | 1184 |
| persistence_buf480m | baseline | 0.198 [0.137, 0.263] | 0.131 [0.091, 0.171] | ref | 0.000 [0.000, 0.000] | 0.304 | 0.065 | n/a | 1225 |
| farsite | physics | 0.188 [0.127, 0.247] | 0.123 [0.086, 0.159] | -0.007 [-0.023, +0.007] | 0.036 [0.023, 0.052] | 0.289 | 0.088 | n/a | 1305 |
| front_logistic | learned | 0.179 [0.124, 0.230] | 0.122 [0.084, 0.155] | -0.018 [-0.059, +0.017] | 0.034 [0.016, 0.054] | 0.274 | 0.021 | 0.020 | 1115 |
| fusion_optical | learned | 0.191 [0.138, 0.248] | 0.115 [0.089, 0.144] | -0.015 [-0.035, +0.004] | 0.047 [0.027, 0.069] | 0.295 | 0.114 | 0.270 | 1346 |
| hybrid | learned | 0.187 [0.135, 0.238] | 0.109 [0.079, 0.138] | -0.021 [-0.044, -0.002] | 0.044 [0.026, 0.062] | 0.290 | 0.060 | 0.123 | 1651 |
| pyretechnics | physics | 0.161 [0.111, 0.215] | 0.107 [0.075, 0.140] | -0.023 [-0.048, -0.004] | 0.041 [0.027, 0.054] | 0.256 | 0.107 | n/a | 1507 |
| fusion | learned | 0.168 [0.119, 0.214] | 0.106 [0.079, 0.130] | -0.025 [-0.047, -0.005] | 0.044 [0.027, 0.062] | 0.268 | 0.124 | 0.290 | 1789 |
| fusion_jepa | learned | 0.154 [0.112, 0.196] | 0.101 [0.075, 0.126] | -0.030 [-0.053, -0.009] | 0.048 [0.030, 0.068] | 0.250 | 0.078 | 0.176 | 1542 |
| elmfire | physics | 0.158 [0.104, 0.212] | 0.096 [0.068, 0.125] | -0.035 [-0.056, -0.017] | 0.036 [0.023, 0.050] | 0.248 | 0.133 | n/a | 1759 |
| unet_optical | learned | 0.157 [0.114, 0.200] | 0.094 [0.069, 0.119] | -0.036 [-0.056, -0.018] | 0.042 [0.028, 0.057] | 0.252 | 0.090 | 0.180 | 2439 |
| unet_jepa | learned | 0.151 [0.110, 0.191] | 0.092 [0.069, 0.114] | -0.039 [-0.067, -0.014] | 0.041 [0.025, 0.057] | 0.245 | 0.078 | 0.162 | 2429 |
| unet | learned | 0.145 [0.106, 0.182] | 0.089 [0.065, 0.114] | -0.041 [-0.073, -0.010] | 0.045 [0.027, 0.062] | 0.233 | 0.087 | 0.225 | 2661 |
| unet_prithvi | learned | 0.145 [0.105, 0.184] | 0.085 [0.062, 0.109] | -0.045 [-0.074, -0.018] | 0.041 [0.025, 0.058] | 0.234 | 0.077 | 0.175 | 2609 |
| pixel_logistic | learned | 0.077 [0.050, 0.104] | 0.047 [0.026, 0.069] | -0.083 [-0.128, -0.041] | 0.030 [0.014, 0.046] | 0.132 | 0.178 | 0.377 | 4285 |
| persistence | baseline | 0.214 [0.152, 0.276] | 0.000 [0.000, 0.000] | -0.139 [-0.178, -0.103] | 0.000 [0.000, 0.000] | 0.323 | 0.038 | n/a | 913 |

Means over fires (each fire's scenes averaged first); brackets are 95 % CIs from 2,000 bootstrap resamples of test fires.


Seed spread: each learned model's mean new-burn IoU over test fires, per training seed (the rows above average every scene over these seeds before bootstrapping fires):

| model | seeds | fires | mean | min | max | max - min |
|---|---|---|---|---|---|---|
| fusion | 5 | 16 | 0.106 | 0.094 | 0.120 | 0.026 |
| fusion_jepa | 5 | 16 | 0.101 | 0.084 | 0.118 | 0.033 |
| fusion_optical | 5 | 15 | 0.125 | 0.115 | 0.136 | 0.021 |
| hybrid | 5 | 16 | 0.109 | 0.097 | 0.123 | 0.025 |
| pixel_logistic | 5 | 16 | 0.048 | 0.042 | 0.055 | 0.013 |
| unet | 5 | 15 | 0.097 | 0.087 | 0.127 | 0.040 |
| unet_jepa | 5 | 15 | 0.099 | 0.084 | 0.113 | 0.029 |
| unet_optical | 5 | 15 | 0.102 | 0.092 | 0.113 | 0.021 |
| unet_prithvi | 5 | 15 | 0.096 | 0.077 | 0.110 | 0.032 |

Per-seed means over the fires every seed of the model was scored on.

Research questions (paired Δ new-burn IoU over test fires, fire-bootstrap 95 % CI; two-sided sign-flip permutation p over fires; Holm correction over the 13 pre-registered comparisons of this split; a claim needs Holm p < 0.05):

1. Learned satellite features beyond engineered variables: U-Net+Prithvi vs U-Net: -0.004 [-0.013, +0.004], p=0.393, Holm p=1 (16 fires) → not distinguishable; raw optical U-Net vs U-Net: +0.005 [-0.010, +0.021], p=0.579, Holm p=1 (16 fires) → not distinguishable.
2. Spatial multimodal learning vs per-pixel engineered model: U-Net vs pixel-logistic: +0.042 [+0.023, +0.060], p=0.00134, Holm p=0.0161 (16 fires) → better.
3. Physics vs learned, and hybrid: pyretechnics vs U-Net+Prithvi: +0.022 [+0.001, +0.048], p=0.0711, Holm p=0.498 (16 fires) → not distinguishable; ELMFIRE vs U-Net+Prithvi: +0.010 [-0.008, +0.029], p=0.329, Holm p=1 (16 fires) → not distinguishable; FARSITE vs U-Net+Prithvi: +0.038 [+0.012, +0.068], p=0.0164, Holm p=0.148 (16 fires) → not distinguishable; hybrid vs U-Net+Prithvi: +0.024 [+0.011, +0.038], p=0.00146, Holm p=0.0161 (16 fires) → better; hybrid vs pyretechnics: +0.002 [-0.014, +0.015], p=0.808, Holm p=1 (16 fires) → not distinguishable.
4. Per-modality fusion vs early fusion (same trunk): fusion vs U-Net: +0.016 [+0.003, +0.031], p=0.0441, Holm p=0.353 (16 fires) → not distinguishable; fusion vs U-Net, with optical: +0.021 [+0.010, +0.034], p=0.00177, Holm p=0.0177 (16 fires) → better.
5. Our self-supervised multimodal encoder (JEPA) features: U-Net+JEPA vs U-Net with optical: -0.002 [-0.012, +0.006], p=0.626, Holm p=1 (16 fires) → not distinguishable; U-Net+JEPA vs U-Net+Prithvi: +0.007 [-0.000, +0.014], p=0.111, Holm p=0.665 (16 fires) → not distinguishable; fusion+JEPA vs fusion with optical: -0.015 [-0.023, -0.008], p=0.000244, Holm p=0.00317 (16 fires) → worse.


Regime breakdown (held-out region), mean new-burn IoU over test scenes:

| model | wind low | wind mid | wind high | terrain low | terrain mid | terrain high |
|---|---|---|---|---|---|---|
| buffer_tuned | 0.216 | 0.109 | 0.137 | 0.074 | 0.202 | 0.191 |
| elmfire | 0.142 | 0.087 | 0.092 | 0.053 | 0.121 | 0.156 |
| farsite | 0.193 | 0.102 | 0.118 | 0.069 | 0.167 | 0.185 |
| front_logistic | 0.149 | 0.093 | 0.147 | 0.090 | 0.130 | 0.176 |
| front_logistic_phys | 0.176 | 0.098 | 0.148 | 0.100 | 0.161 | 0.162 |
| fusion | 0.129 | 0.112 | 0.114 | 0.082 | 0.147 | 0.124 |
| fusion_jepa | 0.130 | 0.105 | 0.104 | 0.077 | 0.144 | 0.116 |
| fusion_optical | 0.152 | 0.115 | 0.118 | 0.087 | 0.170 | 0.127 |
| hybrid | 0.147 | 0.105 | 0.115 | 0.084 | 0.135 | 0.152 |
| ours_ca | 0.218 | 0.111 | 0.134 | 0.079 | 0.204 | 0.183 |
| persistence | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| persistence_buf480m | 0.206 | 0.107 | 0.135 | 0.075 | 0.192 | 0.184 |
| pixel_logistic | 0.039 | 0.050 | 0.067 | 0.071 | 0.052 | 0.029 |
| pyretechnics | 0.158 | 0.095 | 0.104 | 0.066 | 0.141 | 0.156 |
| unet | 0.100 | 0.096 | 0.104 | 0.078 | 0.117 | 0.105 |
| unet_jepa | 0.118 | 0.094 | 0.098 | 0.080 | 0.127 | 0.102 |
| unet_optical | 0.129 | 0.095 | 0.098 | 0.069 | 0.135 | 0.118 |
| unet_prithvi | 0.106 | 0.086 | 0.099 | 0.073 | 0.116 | 0.101 |
| wind_buffer | 0.221 | 0.111 | 0.138 | 0.074 | 0.207 | 0.194 |

Wind terciles on max HRRR 10 m wind over the horizon (cuts 6.5, 8.1 m/s); terrain terciles on within-scene slope std (cuts 7.4°, 8.7°).

Spread baselines (`modeling/spread`), selected on training fires only:

| run | fit scenes | selected | train new-burn IoU | largest standardized coefficients |
|---|---|---|---|---|
| buffer_tuned | 190 | radius 420 m, downwind 0 m per m/s of wind | 0.145 |  |
| front_logistic | 190 | threshold 0.20 | 0.137 | goes_near +0.73, downwind_cos +0.67, near_1p5km +0.45, near_0p5km +0.40 |
| front_logistic_phys | 190 | threshold 0.16 | 0.138 | goes_near +0.73, physics_near_1km +0.70, near_0p5km +0.60, downwind_cos +0.60 |
| ours_ca | 190 | threshold 0.80, tau 0.84 h | 0.156 | base 20 m/h, wind +0.115/(m/s), downwind +0.143/(m/s), upslope +0.36 |
| wind_buffer | 190 | radius 360 m, downwind 50 m per m/s of wind | 0.147 |  |

Training runs:

| run | channels (scene + extra) | fit / val scenes | epochs | best val IoU | seconds |
|---|---|---|---|---|---|
| fusion | 90 + 0 | 200 / 43 | 30 | 0.247 | 205 |
| fusion_jepa | 114 + 17 | 200 / 43 | 30 | 0.240 | 107 |
| fusion_jepa_s1 | 114 + 17 | 197 / 46 | 30 | 0.207 | 109 |
| fusion_jepa_s2 | 114 + 17 | 193 / 50 | 30 | 0.211 | 112 |
| fusion_jepa_s3 | 114 + 17 | 197 / 46 | 30 | 0.223 | 108 |
| fusion_jepa_s4 | 114 + 17 | 193 / 50 | 30 | 0.181 | 112 |
| fusion_optical | 97 + 0 | 200 / 43 | 30 | 0.247 | 211 |
| fusion_optical_s1 | 97 + 0 | 197 / 46 | 30 | 0.205 | 218 |
| fusion_optical_s2 | 97 + 0 | 193 / 50 | 30 | 0.224 | 218 |
| fusion_optical_s3 | 97 + 0 | 197 / 46 | 30 | 0.254 | 215 |
| fusion_optical_s4 | 97 + 0 | 193 / 50 | 30 | 0.212 | 222 |
| fusion_s1 | 90 + 0 | 197 / 46 | 30 | 0.184 | 199 |
| fusion_s2 | 90 + 0 | 193 / 50 | 30 | 0.226 | 202 |
| fusion_s3 | 90 + 0 | 197 / 46 | 30 | 0.247 | 198 |
| fusion_s4 | 90 + 0 | 193 / 50 | 30 | 0.193 | 204 |
| hybrid | 108 + 18 | 200 / 43 | 30 | 0.249 | 272 |
| hybrid_s1 | 108 + 18 | 197 / 46 | 30 | 0.193 | 216 |
| hybrid_s2 | 108 + 18 | 193 / 50 | 30 | 0.228 | 222 |
| hybrid_s3 | 108 + 18 | 197 / 46 | 30 | 0.256 | 209 |
| hybrid_s4 | 108 + 18 | 193 / 50 | 30 | 0.231 | 228 |
| pixel_logistic | 90 + 0 | 200 / 43 | 15 | 0.153 | 27 |
| pixel_logistic_s1 | 90 + 0 | 197 / 46 | 15 | 0.073 | 28 |
| pixel_logistic_s2 | 90 + 0 | 193 / 50 | 15 | 0.079 | 28 |
| pixel_logistic_s3 | 90 + 0 | 197 / 46 | 15 | 0.145 | 28 |
| pixel_logistic_s4 | 90 + 0 | 193 / 50 | 15 | 0.052 | 28 |
| unet | 90 + 0 | 200 / 43 | 30 | 0.243 | 78 |
| unet_jepa | 114 + 17 | 200 / 43 | 30 | 0.255 | 87 |
| unet_jepa_s1 | 114 + 17 | 197 / 46 | 30 | 0.185 | 87 |
| unet_jepa_s2 | 114 + 17 | 193 / 50 | 30 | 0.205 | 90 |
| unet_jepa_s3 | 114 + 17 | 197 / 46 | 30 | 0.237 | 88 |
| unet_jepa_s4 | 114 + 17 | 193 / 50 | 30 | 0.199 | 90 |
| unet_optical | 97 + 0 | 200 / 43 | 30 | 0.254 | 173 |
| unet_optical_s1 | 97 + 0 | 197 / 46 | 30 | 0.186 | 179 |
| unet_optical_s2 | 97 + 0 | 193 / 50 | 30 | 0.214 | 185 |
| unet_optical_s3 | 97 + 0 | 197 / 46 | 30 | 0.220 | 175 |
| unet_optical_s4 | 97 + 0 | 193 / 50 | 30 | 0.207 | 265 |
| unet_prithvi | 107 + 17 | 200 / 43 | 30 | 0.216 | 189 |
| unet_prithvi_s1 | 107 + 17 | 197 / 46 | 30 | 0.190 | 299 |
| unet_prithvi_s2 | 107 + 17 | 193 / 50 | 30 | 0.209 | 219 |
| unet_prithvi_s3 | 107 + 17 | 197 / 46 | 30 | 0.231 | 222 |
| unet_prithvi_s4 | 107 + 17 | 193 / 50 | 30 | 0.226 | 224 |
| unet_s1 | 90 + 0 | 197 / 46 | 30 | 0.201 | 73 |
| unet_s2 | 90 + 0 | 193 / 50 | 30 | 0.224 | 75 |
| unet_s3 | 90 + 0 | 197 / 46 | 30 | 0.219 | 164 |
| unet_s4 | 90 + 0 | 193 / 50 | 30 | 0.187 | 164 |

## Generalization

Learned models were re-trained per split and scored only on that split's test fires. held-out fire: best learned model `ours_ca` new-burn IoU 0.148; held-out year: best learned model `ours_ca` new-burn IoU 0.158; held-out region: best learned model `front_logistic_phys` new-burn IoU 0.139.

## Caveats

- **Labels:** labels are VIIRS active-fire detections, not mapped perimeters. Cloud, smoke and overpass timing cause false negatives in the target.
- **Physics inputs:** physics models use dry-season moisture scenarios (dead 100 h from gridMET) and are not calibrated per fire. LANDFIRE LF2016 predates 2017–2021 disturbances (partly covered by the fire-history layer).
- **Prithvi scale:** Prithvi was pre-trained at 30 m HLS; this experiment feeds 60 m Sentinel-2 reflectance, frozen, through 16 train-fitted PCA components.
- **Sample size:** the dataset is small (tens of fires). The CIs are wide, and differences whose CI includes 0 should not be read as effects.
- **Reproducibility:** GPU training (CUDA, Apple MPS) is fast but not bitwise reproducible; CPU runs are (tested). Single-seed learned results moved by up to ±0.03 new-burn IoU between runs, so learned models are compared on seed-averaged predictions where several seeds exist.
