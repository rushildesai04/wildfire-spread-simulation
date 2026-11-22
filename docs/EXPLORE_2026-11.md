# Exploration 2026-11: calibrated thresholds, seed ensembles, fire trajectory inputs

Branch `feature/explore-trajectory-calibration` (worktree `/scratch/am16489/wildfire-explore`),
70-fire dataset (343 scenes), **held-out fire** (21 test fires) and **held-out year** (train
2020, test 2021) splits of that dataset. The region split was still training and is not
covered. Plan: `data/logs/claude_job/PLAN.md`.

## Findings

New-burn IoU = mean over test fires (held-out fire: 19 fires / 75 scenes; held-out year:
27 fires / 112 scenes). p_Holm is Holm-adjusted over all tests of a split's table.

1. **Fire trajectory inputs help the spread logistic, on both splits.**
   `front_logistic_traj` vs `front_logistic`: held-out fire 0.161 vs 0.139 (+0.022, p 0.027,
   p_Holm 1.0); held-out year 0.144 vs 0.124 (+0.026, p < 0.001, p_Holm 0.003). ASSD drops
   from 1097 to 924 m (fire) and from 1158 to 981 m (year); Brier is unchanged or slightly
   better. On held-out fire it is the best model in the table (+0.027 vs
   `persistence_buf480m`, p 0.005, p_Holm 0.29: **not significant after correction**). On
   held-out year it still trails persistence (-0.012, p 0.32) and `ours_ca` (0.158): it
   closes most of `front_logistic`'s deficit on the later year but doesn't beat
   persistence. The fitted coefficients have the same sign on both splits: recent growth
   direction (`growth_cos`, the largest trajectory weight, 0.29 / 0.35 standardised),
   proximity to the newest detections and recency are positive; burned-out cells are
   negative. This is the CPU evidence that motivates training `unet_traj` / `fusion_traj`.
2. **Seed ensembles are the most reliable gain for learned models.** Averaging the 5
   seeds' probabilities beats the seed-averaged metric in 8 of 9 families on held-out year
   (+0.010 to +0.025, p_Holm <= 0.023; `pixel_logistic` +0.002, n.s.) and in 5 of 9 on
   held-out fire (`hybrid`, `unet`, `unet_jepa`, `unet_optical`, `unet_prithvi`: +0.010 to
   +0.028, p_Holm <= 0.027; the three fusion families +0.005 to +0.007, n.s.;
   `pixel_logistic` 0.000). Brier improves in every family. Ensembles are
   computed without retraining, from existing test predictions.
3. **Validation-tuned thresholds fix over-prediction, not new-burn IoU.** Every family
   picks thresholds well above 0.5 (medians 0.65-0.875), confirming the over-prediction
   seen in RESULTS.md. On test the threshold roughly halves ASSD (e.g. `unet` 2300 -> 1175 m
   on fire, 2604 -> 1218 m on year) and raises IoU, but the new-burn IoU change is
   -0.017 to +0.036 and **none is significant after Holm** on either split. Validation
   gains (mean +0.02 to +0.05 pooled new-IoU per family, +0.06 / +0.10 for
   `pixel_logistic`) mostly don't carry over to test fires.
4. **Ensemble + calibration** is best for the fusion families (fire: `fusion_jepa` 0.152,
   `fusion_optical` 0.149, `fusion` 0.148; year: `fusion` and `fusion_optical` 0.139) but
   **hurts the U-Nets** relative to the plain ensemble (`unet`: fire 0.149 -> 0.119, year
   0.125 -> 0.105). Likely cause: averaging softens the probability map, so the members'
   median threshold (tuned for single, sharper models) is too high for the ensemble. A
   leakage-free fix would need a validation set shared by all seeds (same `val` fires for
   every seed) so the ensemble threshold itself can be tuned.
5. **No learned variant significantly beats `persistence_buf480m`.** Held-out fire: best
   learned +0.018 (`fusion_jepa` ens + cal, p 0.085, p_Holm 1.0). Held-out year: every
   learned variant is still below persistence (best `fusion` / `fusion_optical` ens + cal,
   -0.016 / -0.017, n.s.); the uncalibrated seed averages are significantly worse
   (-0.039 to -0.097). Calibration and ensembling narrow the gap without closing it.
6. `ours_ca` is significantly better than persistence on held-out fire (+0.014, p_Holm 0.016)
   and level with it on held-out year (+0.002).

Thresholds chosen per run are listed under each split's table below.

## What was tried

1. **Validation-tuned decision thresholds** (`modeling/learned/calibrate.py`). Every
   learned run is predicted on its own validation fires (`run.json: val_scenes`, carved
   from the training fires; asserted disjoint from test and fit scenes), scored on the
   evaluator's new-burn domain (`core/scoring.py`, shared with `evaluation/evaluator.py`;
   only scenes burning at as_of), and the threshold on a 0.05..0.95 grid (step 0.025)
   with the highest pooled new-burn IoU is written to `<run>/threshold.json` with the
   weights hash. `LearnedSceneModel(calibrated=True)` (opt-in) sets
   `params.decision_threshold`, which the evaluator already honours. New training runs
   write `threshold.json` at the end of `train()`.
2. **Seed ensembles** (`modeling/learned/ensemble.py`, registry `learned_ensemble`): mean
   probability of a family's 5 seed runs. Seeds carve *different* validation fires (e.g.
   held-out fire, `unet` seed 0 validates on 2020-AZTNF-002510, 2020-CABEU-004024, ...;
   seed 1 on 2020-AZCNF-000413, 2020-CASHF-001358, ...), so one member's validation
   fires are another's training fires and tuning the ensemble threshold on any member's
   validation set would leak. The calibrated ensemble therefore uses the **median of the
   members' own calibrated thresholds** (each tuned on fires that member never trained on);
   the plain ensemble uses 0.5.
   Calibrated and ensemble predictions are derived from the stored test predictions of
   the member runs (identical values, verified in tests against fresh inference).
3. **Fire trajectory inputs.** New layer `fire_progression` (`data/providers/fire_progression.py`,
   FIRMS VIIRS_SNPP_SP, 72 h lookback, same 3 h latency and confidence as `active_fire`):
   bands `detected_3_24h`, `detected_24_48h`, `detected_48_72h`,
   `hours_since_last_detection`, `hours_since_first_detection` (both right-censored at
   72 h) and `no_detection_in_lookback`. A detection is used only if
   `t + latency <= as_of` (unit tests show adding detections in (as_of - 3 h, as_of + 2 d]
   changes no band). Added to the 343 existing scenes with the new
   `python -m wildfire.data add-layers` command. Check on real scenes: `detected_3_24h`
   equals `active_fire` exactly on 100/100 scenes checked (same window), and 89 of them have
   older detections, mostly in cells no longer detected (burned out or unobserved).
   - CPU early signal: **`front_logistic_traj`** = `front_logistic` plus 7 features from
     that layer (`modeling/spread/features.py: TRAJECTORY_FEATURES`): proximity to the
     newest overpass's detections, recent growth direction (centroid of 3-24 h detections
     minus centroid of 24-72 h ones) as cosine and magnitude-weighted term, log area growth,
     detection recency, burned-out cells, burn age. Fitted on each split's training fires,
     threshold on training fires, like `front_logistic`.
   - GPU models `unet_traj` / `fusion_traj` (`configs/experiment/tensor_engineered_traj.yaml`,
     train configs identical to `unet` / `fusion`) are configured but **not trained** (no GPU
     jobs in this exploration); commands in `data/logs/claude_job/REPORT.md`.

Everything is opt-in: `run_experiment.py --steps calibrate ensemble`, `--variants cal ens`,
`--with-models front_logistic_traj unet_traj fusion_traj`, `--splits fire year`; the
default pipeline (`--steps all`) and existing results are unchanged.

Reproduce (CPU, from the repo root):

```
python scripts/run_experiment.py --splits fire year --seeds 0 1 2 3 4 \
  --steps spread calibrate evaluate --variants cal ens --with-models front_logistic_traj
python scripts/make_explore.py
```

<!-- tables -->

Tables generated 2026-11-19 16:58 UTC by `scripts/make_explore.py`.

## Held-out fire

75 test scenes, 19 test fires (every model scored on the same scenes; only scenes burning at as_of). Means over fires; new-burn IoU with a 95 % fire-bootstrap CI. Δ = paired mean difference over fires, p = two-sided sign-flip test, p_Holm = Holm-adjusted over all tests of this table.

| model | new-burn IoU | far-front IoU | IoU | ASSD (m) | Brier | Δ vs persistence+480 m | Δ vs reference (uncalibrated seed avg; front_logistic for _traj) |
|---|---|---|---|---|---|---|---|
| persistence_buf480m | 0.133 [0.098, 0.170] | 0.000 | 0.194 | 1188 | 0.067 |  |  |
| buffer_tuned | 0.138 [0.098, 0.176] | 0.000 | 0.204 | 1128 | 0.060 | +0.004 (p 0.261, p_Holm 1.000) |  |
| front_logistic | 0.139 [0.103, 0.174] | 0.071 | 0.198 | 1097 | 0.027 | +0.005 (p 0.386, p_Holm 1.000) |  |
| front_logistic_traj | 0.161 [0.121, 0.202] | 0.073 | 0.219 | 924 | 0.025 | +0.027 (p 0.005, p_Holm 0.287) | +0.022 (p 0.027, p_Holm 1.000) |
| ours_ca | 0.148 [0.107, 0.187] | 0.031 | 0.208 | 1145 | 0.062 | +0.014 (p 0.000, p_Holm 0.016) |  |
| fusion (seed avg) | 0.130 [0.097, 0.163] | 0.055 | 0.192 | 1297 | 0.097 | -0.003 (p 0.654, p_Holm 1.000) |  |
| fusion (calibrated) | 0.125 [0.090, 0.158] | 0.044 | 0.211 | 1015 | 0.097 | -0.009 (p 0.239, p_Holm 1.000) | -0.006 (p 0.203, p_Holm 1.000) |
| fusion (ensemble) | 0.136 [0.099, 0.173] | 0.067 | 0.194 | 1205 | 0.078 | +0.003 (p 0.663, p_Holm 1.000) | +0.006 (p 0.055, p_Holm 1.000) |
| fusion (ens + cal) | 0.148 [0.109, 0.190] | 0.068 | 0.224 | 999 | 0.078 | +0.015 (p 0.096, p_Holm 1.000) | +0.018 (p 0.008, p_Holm 0.439) |
| fusion_jepa (seed avg) | 0.112 [0.084, 0.138] | 0.058 | 0.159 | 1607 | 0.093 | -0.021 (p 0.023, p_Holm 1.000) |  |
| fusion_jepa (calibrated) | 0.123 [0.089, 0.157] | 0.054 | 0.201 | 1068 | 0.093 | -0.011 (p 0.248, p_Holm 1.000) | +0.011 (p 0.193, p_Holm 1.000) |
| fusion_jepa (ensemble) | 0.119 [0.090, 0.150] | 0.067 | 0.164 | 1408 | 0.084 | -0.014 (p 0.138, p_Holm 1.000) | +0.007 (p 0.001, p_Holm 0.083) |
| fusion_jepa (ens + cal) | 0.152 [0.113, 0.193] | 0.070 | 0.233 | 917 | 0.084 | +0.018 (p 0.085, p_Holm 1.000) | +0.040 (p 0.001, p_Holm 0.057) |
| fusion_optical (seed avg) | 0.122 [0.091, 0.152] | 0.067 | 0.168 | 1471 | 0.079 | -0.012 (p 0.229, p_Holm 1.000) |  |
| fusion_optical (calibrated) | 0.136 [0.101, 0.174] | 0.064 | 0.206 | 1063 | 0.079 | +0.003 (p 0.754, p_Holm 1.000) | +0.014 (p 0.029, p_Holm 1.000) |
| fusion_optical (ensemble) | 0.127 [0.094, 0.157] | 0.074 | 0.172 | 1325 | 0.074 | -0.006 (p 0.508, p_Holm 1.000) | +0.005 (p 0.012, p_Holm 0.653) |
| fusion_optical (ens + cal) | 0.149 [0.108, 0.191] | 0.066 | 0.226 | 939 | 0.074 | +0.015 (p 0.081, p_Holm 1.000) | +0.027 (p 0.023, p_Holm 1.000) |
| hybrid (seed avg) | 0.117 [0.087, 0.148] | 0.062 | 0.166 | 1709 | 0.075 | -0.016 (p 0.203, p_Holm 1.000) |  |
| hybrid (calibrated) | 0.106 [0.076, 0.137] | 0.054 | 0.189 | 1116 | 0.075 | -0.034 (p 0.009, p_Holm 0.524) | -0.017 (p 0.054, p_Holm 1.000) |
| hybrid (ensemble) | 0.127 [0.093, 0.160] | 0.071 | 0.175 | 1358 | 0.068 | -0.006 (p 0.639, p_Holm 1.000) | +0.010 (p 0.000, p_Holm 0.010) |
| hybrid (ens + cal) | 0.103 [0.069, 0.137] | 0.057 | 0.211 | 965 | 0.068 | -0.038 (p 0.078, p_Holm 1.000) | -0.021 (p 0.254, p_Holm 1.000) |
| pixel_logistic (seed avg) | 0.049 [0.031, 0.067] | 0.034 | 0.067 | 4687 | 0.191 | -0.085 (p 0.000, p_Holm 0.016) |  |
| pixel_logistic (calibrated) | 0.087 [0.052, 0.127] | 0.061 | 0.118 | 2073 | 0.191 | -0.054 (p 0.023, p_Holm 1.000) | +0.036 (p 0.022, p_Holm 1.000) |
| pixel_logistic (ensemble) | 0.048 [0.030, 0.068] | 0.034 | 0.066 | 4460 | 0.189 | -0.085 (p 0.000, p_Holm 0.016) | -0.000 (p 0.948, p_Holm 1.000) |
| pixel_logistic (ens + cal) | 0.093 [0.055, 0.140] | 0.069 | 0.122 | 1299 | 0.189 | -0.047 (p 0.055, p_Holm 1.000) | +0.042 (p 0.013, p_Holm 0.684) |
| unet (seed avg) | 0.115 [0.083, 0.147] | 0.056 | 0.174 | 2300 | 0.077 | -0.018 (p 0.059, p_Holm 1.000) |  |
| unet (calibrated) | 0.111 [0.074, 0.150] | 0.056 | 0.193 | 1175 | 0.077 | -0.023 (p 0.047, p_Holm 1.000) | -0.005 (p 0.463, p_Holm 1.000) |
| unet (ensemble) | 0.149 [0.115, 0.183] | 0.071 | 0.199 | 1371 | 0.066 | +0.008 (p 0.424, p_Holm 1.000) | +0.027 (p 0.000, p_Holm 0.010) |
| unet (ens + cal) | 0.119 [0.073, 0.169] | 0.069 | 0.223 | 935 | 0.066 | -0.022 (p 0.252, p_Holm 1.000) | -0.003 (p 0.870, p_Holm 1.000) |
| unet_jepa (seed avg) | 0.112 [0.084, 0.141] | 0.063 | 0.158 | 2222 | 0.081 | -0.021 (p 0.115, p_Holm 1.000) |  |
| unet_jepa (calibrated) | 0.135 [0.097, 0.179] | 0.065 | 0.206 | 1211 | 0.081 | +0.002 (p 0.873, p_Holm 1.000) | +0.023 (p 0.038, p_Holm 1.000) |
| unet_jepa (ensemble) | 0.127 [0.096, 0.158] | 0.079 | 0.178 | 1418 | 0.071 | -0.006 (p 0.592, p_Holm 1.000) | +0.015 (p 0.000, p_Holm 0.013) |
| unet_jepa (ens + cal) | 0.150 [0.111, 0.195] | 0.068 | 0.238 | 1080 | 0.071 | +0.009 (p 0.481, p_Holm 1.000) | +0.031 (p 0.030, p_Holm 1.000) |
| unet_optical (seed avg) | 0.105 [0.076, 0.131] | 0.059 | 0.158 | 1939 | 0.088 | -0.029 (p 0.011, p_Holm 0.586) |  |
| unet_optical (calibrated) | 0.125 [0.091, 0.162] | 0.062 | 0.195 | 1188 | 0.088 | -0.008 (p 0.440, p_Holm 1.000) | +0.020 (p 0.018, p_Holm 0.926) |
| unet_optical (ensemble) | 0.124 [0.094, 0.154] | 0.073 | 0.170 | 1346 | 0.077 | -0.009 (p 0.380, p_Holm 1.000) | +0.019 (p 0.000, p_Holm 0.027) |
| unet_optical (ens + cal) | 0.115 [0.074, 0.165] | 0.067 | 0.199 | 1243 | 0.077 | -0.026 (p 0.180, p_Holm 1.000) | +0.004 (p 0.787, p_Holm 1.000) |
| unet_prithvi (seed avg) | 0.113 [0.081, 0.143] | 0.060 | 0.166 | 2407 | 0.078 | -0.021 (p 0.064, p_Holm 1.000) |  |
| unet_prithvi (calibrated) | 0.117 [0.080, 0.153] | 0.058 | 0.199 | 1276 | 0.078 | -0.017 (p 0.174, p_Holm 1.000) | +0.004 (p 0.642, p_Holm 1.000) |
| unet_prithvi (ensemble) | 0.140 [0.106, 0.175] | 0.079 | 0.195 | 1374 | 0.066 | +0.007 (p 0.433, p_Holm 1.000) | +0.028 (p 0.000, p_Holm 0.007) |
| unet_prithvi (ens + cal) | 0.133 [0.087, 0.178] | 0.072 | 0.231 | 999 | 0.066 | -0.008 (p 0.685, p_Holm 1.000) | +0.014 (p 0.398, p_Holm 1.000) |

Calibrated rows use the same probabilities as their seed average (Brier identical); only the decision threshold differs.

Decision thresholds (chosen on each run's validation fires; max pooled new-burn IoU, grid 0.05-0.95 step 0.025). Ensemble + cal uses the median of the seeds' thresholds:

| family | per-seed thresholds | median (ensemble) | mean val new-IoU at threshold | at 0.5 |
|---|---|---|---|---|
| fusion | 0.625, 0.700, 0.875, 0.600, 0.900 | 0.700 | 0.180 | 0.159 |
| fusion_jepa | 0.725, 0.750, 0.850, 0.900, 0.800 | 0.800 | 0.181 | 0.149 |
| fusion_optical | 0.575, 0.800, 0.925, 0.625, 0.800 | 0.800 | 0.192 | 0.155 |
| hybrid | 0.875, 0.800, 0.900, 0.850, 0.875 | 0.875 | 0.191 | 0.148 |
| pixel_logistic | 0.825, 0.700, 0.825, 0.650, 0.750 | 0.750 | 0.159 | 0.060 |
| unet | 0.875, 0.850, 0.850, 0.750, 0.800 | 0.850 | 0.183 | 0.155 |
| unet_jepa | 0.800, 0.900, 0.825, 0.825, 0.925 | 0.825 | 0.200 | 0.154 |
| unet_optical | 0.800, 0.850, 0.925, 0.875, 0.875 | 0.875 | 0.199 | 0.147 |
| unet_prithvi | 0.825, 0.825, 0.900, 0.850, 0.875 | 0.850 | 0.194 | 0.153 |

## Held-out year

112 test scenes, 27 test fires (every model scored on the same scenes; only scenes burning at as_of). Means over fires; new-burn IoU with a 95 % fire-bootstrap CI. Δ = paired mean difference over fires, p = two-sided sign-flip test, p_Holm = Holm-adjusted over all tests of this table.

| model | new-burn IoU | far-front IoU | IoU | ASSD (m) | Brier | Δ vs persistence+480 m | Δ vs reference (uncalibrated seed avg; front_logistic for _traj) |
|---|---|---|---|---|---|---|---|
| persistence_buf480m | 0.156 [0.126, 0.187] | 0.000 | 0.226 | 1061 | 0.074 |  |  |
| buffer_tuned | 0.156 [0.124, 0.186] | 0.000 | 0.226 | 1061 | 0.074 | +0.000 (p 1.000, p_Holm 1.000) |  |
| front_logistic | 0.124 [0.095, 0.154] | 0.052 | 0.179 | 1158 | 0.031 | -0.038 (p 0.005, p_Holm 0.139) |  |
| front_logistic_traj | 0.144 [0.112, 0.175] | 0.063 | 0.204 | 981 | 0.030 | -0.012 (p 0.323, p_Holm 1.000) | +0.026 (p 0.000, p_Holm 0.003) |
| ours_ca | 0.158 [0.125, 0.189] | 0.028 | 0.234 | 1007 | 0.068 | +0.002 (p 0.554, p_Holm 1.000) |  |
| fusion (seed avg) | 0.111 [0.091, 0.130] | 0.049 | 0.172 | 2251 | 0.141 | -0.045 (p 0.000, p_Holm 0.010) |  |
| fusion (calibrated) | 0.121 [0.100, 0.143] | 0.057 | 0.192 | 1361 | 0.141 | -0.035 (p 0.003, p_Holm 0.090) | +0.010 (p 0.004, p_Holm 0.133) |
| fusion (ensemble) | 0.134 [0.112, 0.157] | 0.054 | 0.197 | 1507 | 0.127 | -0.022 (p 0.041, p_Holm 0.705) | +0.023 (p 0.000, p_Holm 0.003) |
| fusion (ens + cal) | 0.139 [0.116, 0.162] | 0.062 | 0.214 | 1159 | 0.127 | -0.016 (p 0.131, p_Holm 1.000) | +0.028 (p 0.000, p_Holm 0.003) |
| fusion_jepa (seed avg) | 0.116 [0.096, 0.136] | 0.050 | 0.183 | 2022 | 0.131 | -0.040 (p 0.001, p_Holm 0.034) |  |
| fusion_jepa (calibrated) | 0.117 [0.096, 0.138] | 0.050 | 0.196 | 1537 | 0.131 | -0.039 (p 0.001, p_Holm 0.021) | +0.001 (p 0.795, p_Holm 1.000) |
| fusion_jepa (ensemble) | 0.131 [0.107, 0.152] | 0.053 | 0.200 | 1541 | 0.115 | -0.025 (p 0.031, p_Holm 0.562) | +0.015 (p 0.000, p_Holm 0.003) |
| fusion_jepa (ens + cal) | 0.133 [0.109, 0.157] | 0.067 | 0.217 | 1165 | 0.115 | -0.023 (p 0.052, p_Holm 0.777) | +0.017 (p 0.000, p_Holm 0.010) |
| fusion_optical (seed avg) | 0.117 [0.098, 0.136] | 0.053 | 0.176 | 2105 | 0.147 | -0.039 (p 0.001, p_Holm 0.025) |  |
| fusion_optical (calibrated) | 0.126 [0.102, 0.149] | 0.058 | 0.198 | 1348 | 0.147 | -0.030 (p 0.007, p_Holm 0.188) | +0.009 (p 0.005, p_Holm 0.148) |
| fusion_optical (ensemble) | 0.134 [0.111, 0.156] | 0.060 | 0.195 | 1447 | 0.127 | -0.022 (p 0.043, p_Holm 0.705) | +0.017 (p 0.000, p_Holm 0.003) |
| fusion_optical (ens + cal) | 0.139 [0.113, 0.163] | 0.067 | 0.220 | 1021 | 0.127 | -0.017 (p 0.122, p_Holm 1.000) | +0.022 (p 0.000, p_Holm 0.010) |
| hybrid (seed avg) | 0.106 [0.084, 0.129] | 0.056 | 0.166 | 2157 | 0.105 | -0.049 (p 0.000, p_Holm 0.010) |  |
| hybrid (calibrated) | 0.115 [0.089, 0.141] | 0.061 | 0.181 | 1436 | 0.105 | -0.047 (p 0.000, p_Holm 0.020) | +0.005 (p 0.309, p_Holm 1.000) |
| hybrid (ensemble) | 0.128 [0.105, 0.149] | 0.065 | 0.197 | 1439 | 0.086 | -0.034 (p 0.010, p_Holm 0.257) | +0.017 (p 0.000, p_Holm 0.003) |
| hybrid (ens + cal) | 0.129 [0.100, 0.159] | 0.071 | 0.209 | 1082 | 0.086 | -0.033 (p 0.016, p_Holm 0.348) | +0.018 (p 0.022, p_Holm 0.434) |
| pixel_logistic (seed avg) | 0.059 [0.041, 0.078] | 0.035 | 0.089 | 4422 | 0.181 | -0.097 (p 0.000, p_Holm 0.003) |  |
| pixel_logistic (calibrated) | 0.077 [0.053, 0.101] | 0.052 | 0.102 | 2771 | 0.181 | -0.079 (p 0.000, p_Holm 0.003) | +0.018 (p 0.010, p_Holm 0.257) |
| pixel_logistic (ensemble) | 0.061 [0.042, 0.079] | 0.036 | 0.092 | 4216 | 0.177 | -0.095 (p 0.000, p_Holm 0.003) | +0.002 (p 0.018, p_Holm 0.385) |
| pixel_logistic (ens + cal) | 0.095 [0.067, 0.123] | 0.063 | 0.124 | 2725 | 0.177 | -0.067 (p 0.000, p_Holm 0.018) | +0.033 (p 0.000, p_Holm 0.003) |
| unet (seed avg) | 0.103 [0.082, 0.122] | 0.053 | 0.167 | 2604 | 0.133 | -0.053 (p 0.000, p_Holm 0.005) |  |
| unet (calibrated) | 0.105 [0.080, 0.131] | 0.056 | 0.171 | 1218 | 0.133 | -0.051 (p 0.000, p_Holm 0.008) | +0.003 (p 0.626, p_Holm 1.000) |
| unet (ensemble) | 0.125 [0.102, 0.147] | 0.060 | 0.196 | 1881 | 0.117 | -0.031 (p 0.008, p_Holm 0.211) | +0.022 (p 0.000, p_Holm 0.003) |
| unet (ens + cal) | 0.105 [0.077, 0.135] | 0.065 | 0.163 | 1113 | 0.117 | -0.064 (p 0.000, p_Holm 0.017) | -0.006 (p 0.489, p_Holm 1.000) |
| unet_jepa (seed avg) | 0.081 [0.061, 0.101] | 0.045 | 0.139 | 2800 | 0.129 | -0.075 (p 0.000, p_Holm 0.003) |  |
| unet_jepa (calibrated) | 0.090 [0.066, 0.113] | 0.053 | 0.150 | 1844 | 0.129 | -0.072 (p 0.000, p_Holm 0.003) | +0.006 (p 0.313, p_Holm 1.000) |
| unet_jepa (ensemble) | 0.094 [0.071, 0.115] | 0.051 | 0.173 | 2043 | 0.112 | -0.068 (p 0.000, p_Holm 0.008) | +0.010 (p 0.001, p_Holm 0.023) |
| unet_jepa (ens + cal) | 0.108 [0.078, 0.139] | 0.069 | 0.162 | 1450 | 0.112 | -0.061 (p 0.001, p_Holm 0.026) | +0.020 (p 0.027, p_Holm 0.505) |
| unet_optical (seed avg) | 0.102 [0.084, 0.122] | 0.052 | 0.156 | 2585 | 0.128 | -0.054 (p 0.000, p_Holm 0.011) |  |
| unet_optical (calibrated) | 0.113 [0.088, 0.139] | 0.057 | 0.187 | 1394 | 0.128 | -0.049 (p 0.000, p_Holm 0.017) | +0.007 (p 0.351, p_Holm 1.000) |
| unet_optical (ensemble) | 0.126 [0.106, 0.147] | 0.058 | 0.195 | 1821 | 0.114 | -0.036 (p 0.009, p_Holm 0.230) | +0.020 (p 0.000, p_Holm 0.005) |
| unet_optical (ens + cal) | 0.115 [0.088, 0.143] | 0.064 | 0.194 | 1209 | 0.114 | -0.054 (p 0.001, p_Holm 0.023) | +0.004 (p 0.652, p_Holm 1.000) |
| unet_prithvi (seed avg) | 0.098 [0.077, 0.120] | 0.055 | 0.149 | 2788 | 0.126 | -0.058 (p 0.000, p_Holm 0.015) |  |
| unet_prithvi (calibrated) | 0.097 [0.072, 0.124] | 0.054 | 0.154 | 1904 | 0.126 | -0.058 (p 0.000, p_Holm 0.010) | -0.001 (p 0.915, p_Holm 1.000) |
| unet_prithvi (ensemble) | 0.131 [0.110, 0.153] | 0.064 | 0.198 | 1647 | 0.102 | -0.037 (p 0.012, p_Holm 0.268) | +0.025 (p 0.000, p_Holm 0.003) |
| unet_prithvi (ens + cal) | 0.110 [0.078, 0.142] | 0.067 | 0.155 | 1445 | 0.102 | -0.058 (p 0.002, p_Holm 0.073) | +0.004 (p 0.679, p_Holm 1.000) |

Calibrated rows use the same probabilities as their seed average (Brier identical); only the decision threshold differs.

Decision thresholds (chosen on each run's validation fires; max pooled new-burn IoU, grid 0.05-0.95 step 0.025). Ensemble + cal uses the median of the seeds' thresholds:

| family | per-seed thresholds | median (ensemble) | mean val new-IoU at threshold | at 0.5 |
|---|---|---|---|---|
| fusion | 0.800, 0.750, 0.575, 0.650, 0.550 | 0.650 | 0.177 | 0.148 |
| fusion_jepa | 0.675, 0.475, 0.700, 0.775, 0.825 | 0.700 | 0.195 | 0.163 |
| fusion_optical | 0.800, 0.725, 0.775, 0.550, 0.475 | 0.725 | 0.176 | 0.162 |
| hybrid | 0.800, 0.850, 0.675, 0.725, 0.550 | 0.725 | 0.188 | 0.164 |
| pixel_logistic | 0.925, 0.700, 0.600, 0.650, 0.625 | 0.650 | 0.170 | 0.108 |
| unet | 0.900, 0.825, 0.875, 0.850, 0.800 | 0.850 | 0.188 | 0.148 |
| unet_jepa | 0.900, 0.825, 0.575, 0.900, 0.675 | 0.825 | 0.191 | 0.150 |
| unet_optical | 0.900, 0.825, 0.800, 0.800, 0.750 | 0.800 | 0.202 | 0.155 |
| unet_prithvi | 0.925, 0.900, 0.825, 0.850, 0.825 | 0.850 | 0.205 | 0.158 |

