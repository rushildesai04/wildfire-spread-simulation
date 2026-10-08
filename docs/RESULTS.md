# Results: multi-fire experiment

Generated 2026-10-08 20:08 UTC by `scripts/run_experiment.py` at commit `db9eb90` (numbers computed from `data/evaluations/exp_*/records.jsonl`).

## Setup

- **Fires:** 25 California wildfires from 2020–2021 with final size ≥ 40,000 acres (NIFC WFIGS catalogue). Scene boxes are 20 km, centred on the point of origin.
- **Scenes:** 125 scenes (60 m grid), with reference times every 48 h starting 24 h after discovery and running for up to 12 days.
- **Target:** VIIRS (S-NPP, standard processing) active-fire detections in (as_of, as_of+24 h]. Inputs use detections ≥ 3 h before as_of.
- **Scored scenes:** only scenes with at least one burning cell at as_of are scored (the spread task), for every model alike. Scenes where the fire had left the box, or VIIRS saw nothing, are excluded.
- **Metrics:**
  - IoU over all target cells.
  - **New-burn IoU** over cells not burning at as_of. This measures spread, so persistence scores 0.
  - Dice, Brier, ECE (pooled reliability), and boundary ASSD.
- **Reference model:** `persistence_buf480m` (current fire buffered by 480 m).
- **Inputs:** every input passed the as-of temporal checks. LANDFIRE LF2016 uses the condition-date policy and is flagged.

## Results

### Held-out fire

Train: 80 scenes / 16 fires (5 scenes removed by the 20 km / 365 d buffer). Test: 29 of 40 test scenes scored, 8 fires; 11 excluded because nothing was burning at as_of (the spread task needs a current fire), 0 excluded for a missing prediction. Every model is scored on the same scenes.

| model | family | IoU | new-burn IoU | Δ new-burn IoU vs persistence+480 m | Dice | Brier | ECE | ASSD (m) |
|---|---|---|---|---|---|---|---|---|
| unet_optical | learned | 0.185 [0.101, 0.277] | 0.142 [0.093, 0.190] | +0.010 [-0.019, +0.032] | 0.286 | 0.087 | 0.114 | 1694 |
| unet_prithvi | learned | 0.175 [0.106, 0.252] | 0.140 [0.093, 0.180] | +0.008 [-0.033, +0.055] | 0.276 | 0.092 | 0.120 | 1779 |
| unet | learned | 0.162 [0.095, 0.233] | 0.135 [0.088, 0.184] | +0.003 [-0.057, +0.065] | 0.260 | 0.109 | 0.146 | 2424 |
| hybrid | learned | 0.177 [0.101, 0.252] | 0.134 [0.091, 0.171] | +0.003 [-0.043, +0.040] | 0.280 | 0.085 | 0.165 | 1184 |
| persistence_buf480m | baseline | 0.183 [0.086, 0.299] | 0.132 [0.070, 0.206] | ref | 0.277 | 0.100 | 0.100 | 1385 |
| farsite | physics | 0.159 [0.077, 0.255] | 0.118 [0.063, 0.179] | -0.014 [-0.041, +0.015] | 0.245 | 0.162 | 0.162 | 1526 |
| pyretechnics | physics | 0.152 [0.070, 0.243] | 0.111 [0.056, 0.167] | -0.021 [-0.047, +0.004] | 0.237 | 0.168 | 0.168 | 1691 |
| elmfire | physics | 0.134 [0.064, 0.214] | 0.098 [0.050, 0.146] | -0.034 [-0.063, -0.008] | 0.213 | 0.221 | 0.221 | 1959 |
| pixel_logistic | learned | 0.120 [0.074, 0.161] | 0.088 [0.058, 0.111] | -0.043 [-0.108, +0.001] | 0.201 | 0.156 | 0.314 | 2133 |
| persistence | baseline | 0.171 [0.081, 0.272] | 0.000 [0.000, 0.000] | -0.151 [-0.219, -0.096] | 0.262 | 0.067 | 0.067 | 1147 |

Means over fires (each fire's scenes averaged first); brackets are 95 % CIs from 2,000 bootstrap resamples of test fires.


Research questions (paired Δ in new-burn IoU over test fires, 95 % CI):

1. Learned satellite features beyond engineered variables: U-Net+Prithvi vs U-Net: +0.005 [-0.022, +0.029] → not distinguishable; raw optical U-Net vs U-Net: +0.006 [-0.040, +0.048] → not distinguishable.
2. Spatial multimodal learning vs per-pixel engineered model: U-Net vs pixel-logistic: +0.047 [+0.004, +0.091] → better.
3. Physics vs learned, and hybrid: pyretechnics vs U-Net+Prithvi: -0.029 [-0.077, +0.005] → not distinguishable; ELMFIRE vs U-Net+Prithvi: -0.042 [-0.085, -0.010] → worse; FARSITE vs U-Net+Prithvi: -0.022 [-0.066, +0.015] → not distinguishable; hybrid vs U-Net+Prithvi: -0.006 [-0.016, +0.005] → not distinguishable; hybrid vs pyretechnics: +0.024 [-0.006, +0.059] → not distinguishable.


Regime breakdown (held-out fire), mean new-burn IoU over test scenes:

| model | wind low | wind mid | wind high | terrain low | terrain mid | terrain high |
|---|---|---|---|---|---|---|
| elmfire | 0.093 | 0.098 | 0.152 | 0.119 | 0.116 | 0.095 |
| farsite | 0.123 | 0.132 | 0.144 | 0.129 | 0.141 | 0.124 |
| hybrid | 0.157 | 0.168 | 0.125 | 0.139 | 0.161 | 0.152 |
| persistence | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| persistence_buf480m | 0.161 | 0.192 | 0.108 | 0.135 | 0.178 | 0.147 |
| pixel_logistic | 0.069 | 0.112 | 0.108 | 0.107 | 0.085 | 0.091 |
| pyretechnics | 0.111 | 0.121 | 0.148 | 0.128 | 0.129 | 0.116 |
| unet | 0.182 | 0.156 | 0.106 | 0.149 | 0.164 | 0.124 |
| unet_optical | 0.177 | 0.169 | 0.135 | 0.153 | 0.164 | 0.172 |
| unet_prithvi | 0.170 | 0.181 | 0.115 | 0.141 | 0.177 | 0.145 |

Wind terciles on max HRRR 10 m wind over the horizon (cuts 6.7, 8.1 m/s); terrain terciles on within-scene slope std (cuts 7.8°, 8.2°).

Training runs:

| run | channels (scene + extra) | fit / val scenes | epochs | best val IoU | seconds |
|---|---|---|---|---|---|
| hybrid | 108 + 18 | 65 / 15 | 30 | 0.279 | 140 |
| pixel_logistic | 90 + 0 | 65 / 15 | 15 | 0.173 | 34 |
| unet | 90 + 0 | 65 / 15 | 30 | 0.258 | 113 |
| unet_optical | 97 + 0 | 65 / 15 | 30 | 0.280 | 126 |
| unet_prithvi | 107 + 17 | 65 / 15 | 30 | 0.307 | 145 |

### Held-out year

Train: 52 scenes / 11 fires (23 scenes removed by the 20 km / 365 d buffer). Test: 42 of 50 test scenes scored, 10 fires; 8 excluded because nothing was burning at as_of (the spread task needs a current fire), 0 excluded for a missing prediction. Every model is scored on the same scenes.

| model | family | IoU | new-burn IoU | Δ new-burn IoU vs persistence+480 m | Dice | Brier | ECE | ASSD (m) |
|---|---|---|---|---|---|---|---|---|
| persistence_buf480m | baseline | 0.262 [0.183, 0.337] | 0.182 [0.127, 0.233] | ref | 0.389 | 0.095 | 0.095 | 937 |
| farsite | physics | 0.236 [0.164, 0.309] | 0.169 [0.117, 0.218] | -0.014 [-0.037, +0.011] | 0.359 | 0.120 | 0.120 | 952 |
| unet_prithvi | learned | 0.237 [0.171, 0.295] | 0.164 [0.112, 0.210] | -0.018 [-0.059, +0.020] | 0.363 | 0.082 | 0.112 | 1367 |
| unet | learned | 0.206 [0.155, 0.252] | 0.159 [0.116, 0.196] | -0.044 [-0.090, -0.003] | 0.325 | 0.164 | 0.321 | 1527 |
| pyretechnics | physics | 0.218 [0.151, 0.280] | 0.154 [0.106, 0.196] | -0.029 [-0.054, -0.004] | 0.335 | 0.140 | 0.140 | 1096 |
| unet_optical | learned | 0.211 [0.152, 0.264] | 0.148 [0.105, 0.188] | -0.034 [-0.075, -0.003] | 0.330 | 0.112 | 0.170 | 1955 |
| hybrid | learned | 0.222 [0.152, 0.285] | 0.147 [0.096, 0.197] | -0.035 [-0.077, +0.000] | 0.342 | 0.112 | 0.155 | 1880 |
| elmfire | physics | 0.195 [0.131, 0.253] | 0.138 [0.091, 0.178] | -0.044 [-0.071, -0.020] | 0.306 | 0.171 | 0.171 | 1406 |
| pixel_logistic | learned | 0.121 [0.069, 0.171] | 0.084 [0.047, 0.121] | -0.099 [-0.134, -0.066] | 0.198 | 0.256 | 0.451 | 4398 |
| persistence | baseline | 0.242 [0.167, 0.305] | 0.000 [0.000, 0.000] | -0.203 [-0.248, -0.165] | 0.365 | 0.068 | 0.068 | 704 |

Means over fires (each fire's scenes averaged first); brackets are 95 % CIs from 2,000 bootstrap resamples of test fires.


Research questions (paired Δ in new-burn IoU over test fires, 95 % CI):

1. Learned satellite features beyond engineered variables: U-Net+Prithvi vs U-Net: +0.024 [+0.009, +0.038] → better; raw optical U-Net vs U-Net: +0.006 [-0.016, +0.024] → not distinguishable.
2. Spatial multimodal learning vs per-pixel engineered model: U-Net vs pixel-logistic: +0.066 [+0.046, +0.085] → better.
3. Physics vs learned, and hybrid: pyretechnics vs U-Net+Prithvi: -0.011 [-0.053, +0.024] → not distinguishable; ELMFIRE vs U-Net+Prithvi: -0.026 [-0.069, +0.011] → not distinguishable; FARSITE vs U-Net+Prithvi: +0.004 [-0.032, +0.038] → not distinguishable; hybrid vs U-Net+Prithvi: -0.017 [-0.043, +0.009] → not distinguishable; hybrid vs pyretechnics: -0.006 [-0.048, +0.031] → not distinguishable.


Regime breakdown (held-out year), mean new-burn IoU over test scenes:

| model | wind low | wind mid | wind high | terrain low | terrain mid | terrain high |
|---|---|---|---|---|---|---|
| elmfire | 0.120 | 0.158 | 0.174 | 0.166 | 0.195 | 0.053 |
| farsite | 0.156 | 0.190 | 0.201 | 0.210 | 0.218 | 0.080 |
| hybrid | 0.178 | 0.168 | 0.160 | 0.220 | 0.171 | 0.087 |
| persistence | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| persistence_buf480m | 0.174 | 0.219 | 0.213 | 0.211 | 0.238 | 0.128 |
| pixel_logistic | 0.097 | 0.091 | 0.099 | 0.138 | 0.098 | 0.027 |
| pyretechnics | 0.134 | 0.179 | 0.186 | 0.183 | 0.208 | 0.071 |
| unet | 0.130 | 0.158 | 0.193 | 0.193 | 0.166 | 0.091 |
| unet_optical | 0.157 | 0.149 | 0.181 | 0.205 | 0.170 | 0.085 |
| unet_prithvi | 0.172 | 0.188 | 0.181 | 0.227 | 0.174 | 0.122 |

Wind terciles on max HRRR 10 m wind over the horizon (cuts 5.7, 7.0 m/s); terrain terciles on within-scene slope std (cuts 7.5°, 8.4°).

Training runs:

| run | channels (scene + extra) | fit / val scenes | epochs | best val IoU | seconds |
|---|---|---|---|---|---|
| hybrid | 108 + 18 | 42 / 10 | 30 | 0.141 | 109 |
| pixel_logistic | 90 + 0 | 42 / 10 | 15 | 0.066 | 28 |
| unet | 90 + 0 | 42 / 10 | 30 | 0.154 | 102 |
| unet_optical | 97 + 0 | 42 / 10 | 30 | 0.180 | 114 |
| unet_prithvi | 107 + 17 | 42 / 10 | 30 | 0.169 | 104 |

## Generalization

Learned models were re-trained per split and scored only on that split's test fires. held-out fire: best learned model `unet_optical` new-burn IoU 0.142; held-out year: best learned model `unet_prithvi` new-burn IoU 0.164.

## Caveats

- **Labels:** labels are VIIRS active-fire detections, not mapped perimeters. Cloud, smoke and overpass timing cause false negatives in the target.
- **Physics inputs:** physics models use dry-season moisture scenarios (dead 100 h from gridMET) and are not calibrated per fire. LANDFIRE LF2016 predates 2017–2021 disturbances (partly covered by the fire-history layer).
- **Prithvi scale:** Prithvi was pre-trained at 30 m HLS; this experiment feeds 60 m Sentinel-2 reflectance, frozen, through 16 train-fitted PCA components.
- **Sample size:** the dataset is small (tens of fires). The CIs are wide, and differences whose CI includes 0 should not be read as effects.
- **Reproducibility:** training used Apple MPS, which is fast but not bitwise reproducible. CPU runs are reproducible (tested).
