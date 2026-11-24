# Modality ablations: review models (70 fires, fire and year splits)

Copied from the explore worktree run (`/scratch/am16489/wildfire-explore`, review chain 2026-11-22/23, `STEPS=ablate --ablate-weather`), where the review models of `docs/REVIEW_2026-11-19_JEPA_FUSION.md` were trained. `docs/ABLATIONS.md` holds the main 70-fire run (fire, year and region splits, original models). `weather` rows hide the FiLM weather conditioning (`--ablate-weather`); they appear for the review models only, the original fusion families were ablated without it.


Generated 2026-11-23 16:12 UTC by `scripts/run_experiment.py --steps ablate`.

Each trained fusion model is re-run on the test scenes with one modality hidden: the modality gets zero weight in the per-pixel fusion softmax, as if its data were missing. Models were trained with modality dropout (0.2), so a hidden modality is a situation they have seen. Every scene is averaged over the training seeds first; Δ is the paired difference to the same full model over test fires, with a 95 % fire-bootstrap CI.

This measures how much the trained model **relies** on a modality. It is not the modality's information value: a model retrained without it may compensate from the others (retraining ablation, not run here).

## Held-out fire

### `fusion` (5 seed(s); full model new-burn IoU 0.130 [0.096, 0.163])

| modality hidden | new-burn IoU | Δ new-burn IoU vs full | far-front IoU Δ |
|---|---|---|---|
| fire | 0.027 [0.015, 0.042] | -0.103 [-0.133, -0.075] → worse | -0.037 [-0.052, -0.023] |
| weather | 0.124 [0.092, 0.157] | -0.007 [-0.011, -0.002] → worse | +0.002 [-0.002, +0.006] |
| fire_history | 0.130 [0.097, 0.164] | -0.000 [-0.001, +0.000] → not distinguishable | -0.000 [-0.001, +0.000] |
| terrain | 0.131 [0.100, 0.162] | +0.000 [-0.001, +0.001] → not distinguishable | +0.000 [-0.001, +0.002] |
| fuels | 0.131 [0.098, 0.162] | +0.001 [-0.000, +0.002] → not distinguishable | +0.001 [-0.001, +0.002] |

### `fusion_optical` (5 seed(s); full model new-burn IoU 0.122 [0.092, 0.150])

| modality hidden | new-burn IoU | Δ new-burn IoU vs full | far-front IoU Δ |
|---|---|---|---|
| fire | 0.025 [0.013, 0.039] | -0.097 [-0.120, -0.072] → worse | -0.050 [-0.066, -0.034] |
| weather | 0.119 [0.089, 0.149] | -0.003 [-0.007, +0.001] → not distinguishable | -0.001 [-0.004, +0.002] |
| optical | 0.121 [0.092, 0.149] | -0.001 [-0.002, +0.000] → not distinguishable | -0.001 [-0.002, +0.000] |
| fire_history | 0.121 [0.090, 0.150] | -0.000 [-0.001, +0.000] → not distinguishable | +0.000 [-0.000, +0.000] |
| terrain | 0.122 [0.092, 0.151] | +0.000 [-0.001, +0.003] → not distinguishable | +0.000 [-0.001, +0.002] |
| fuels | 0.123 [0.092, 0.154] | +0.001 [+0.000, +0.003] → better | +0.000 [-0.001, +0.002] |

### `fusion_jepa` (5 seed(s); full model new-burn IoU 0.112 [0.085, 0.139])

| modality hidden | new-burn IoU | Δ new-burn IoU vs full | far-front IoU Δ |
|---|---|---|---|
| fire | 0.050 [0.029, 0.071] | -0.063 [-0.087, -0.041] → worse | -0.025 [-0.034, -0.015] |
| weather | 0.104 [0.080, 0.129] | -0.008 [-0.011, -0.005] → worse | -0.004 [-0.007, -0.001] |
| optical | 0.111 [0.085, 0.137] | -0.001 [-0.003, +0.000] → not distinguishable | -0.001 [-0.002, +0.000] |
| fire_history | 0.111 [0.085, 0.136] | -0.001 [-0.002, +0.000] → not distinguishable | -0.000 [-0.001, +0.000] |
| terrain | 0.113 [0.087, 0.139] | +0.001 [+0.000, +0.002] → better | +0.001 [+0.000, +0.001] |
| fuels | 0.113 [0.086, 0.141] | +0.001 [+0.001, +0.002] → better | +0.000 [+0.000, +0.001] |
| jepa | 0.121 [0.090, 0.152] | +0.009 [+0.002, +0.017] → better | +0.004 [-0.000, +0.010] |

### `fusion_spread` (5 seed(s); full model new-burn IoU 0.102 [0.076, 0.128])

| modality hidden | new-burn IoU | Δ new-burn IoU vs full | far-front IoU Δ |
|---|---|---|---|
| fire | 0.025 [0.014, 0.039] | -0.077 [-0.099, -0.057] → worse | -0.039 [-0.053, -0.026] |
| weather | 0.090 [0.066, 0.113] | -0.012 [-0.019, -0.005] → worse | -0.005 [-0.011, +0.001] |
| fire_history | 0.104 [0.078, 0.130] | +0.002 [+0.001, +0.002] → better | +0.001 [+0.000, +0.001] |
| terrain | 0.104 [0.076, 0.130] | +0.002 [-0.000, +0.004] → not distinguishable | +0.001 [-0.001, +0.002] |
| fuels | 0.105 [0.078, 0.131] | +0.002 [+0.001, +0.004] → better | +0.001 [+0.000, +0.002] |

### `fusion_gated` (5 seed(s); full model new-burn IoU 0.124 [0.093, 0.155])

| modality hidden | new-burn IoU | Δ new-burn IoU vs full | far-front IoU Δ |
|---|---|---|---|
| fire | 0.020 [0.011, 0.032] | -0.105 [-0.130, -0.077] → worse | -0.045 [-0.062, -0.029] |
| fire_history | 0.123 [0.092, 0.152] | -0.002 [-0.004, -0.000] → worse | -0.002 [-0.004, -0.000] |
| fuels | 0.124 [0.094, 0.155] | +0.000 [-0.001, +0.001] → not distinguishable | -0.000 [-0.001, +0.001] |
| weather | 0.125 [0.093, 0.158] | +0.001 [-0.003, +0.005] → not distinguishable | +0.002 [-0.001, +0.006] |
| terrain | 0.126 [0.096, 0.155] | +0.001 [+0.000, +0.002] → better | +0.001 [+0.000, +0.002] |

### `fusion_gated_spread` (5 seed(s); full model new-burn IoU 0.096 [0.070, 0.123])

| modality hidden | new-burn IoU | Δ new-burn IoU vs full | far-front IoU Δ |
|---|---|---|---|
| fire | 0.023 [0.012, 0.036] | -0.074 [-0.094, -0.053] → worse | -0.041 [-0.055, -0.027] |
| weather | 0.089 [0.065, 0.112] | -0.008 [-0.013, -0.002] → worse | -0.002 [-0.008, +0.004] |
| fire_history | 0.095 [0.069, 0.120] | -0.002 [-0.004, -0.000] → worse | -0.001 [-0.002, +0.000] |
| fuels | 0.096 [0.071, 0.121] | -0.000 [-0.002, +0.001] → not distinguishable | -0.001 [-0.002, +0.000] |
| terrain | 0.096 [0.071, 0.122] | -0.000 [-0.003, +0.002] → not distinguishable | -0.001 [-0.003, +0.002] |

## Held-out year

### `fusion` (5 seed(s); full model new-burn IoU 0.111 [0.091, 0.130])

| modality hidden | new-burn IoU | Δ new-burn IoU vs full | far-front IoU Δ |
|---|---|---|---|
| fire | 0.028 [0.019, 0.038] | -0.083 [-0.098, -0.067] → worse | -0.032 [-0.043, -0.022] |
| weather | 0.097 [0.080, 0.115] | -0.014 [-0.019, -0.010] → worse | -0.007 [-0.010, -0.004] |
| fire_history | 0.113 [0.092, 0.133] | +0.002 [-0.001, +0.004] → not distinguishable | +0.001 [-0.001, +0.002] |
| terrain | 0.114 [0.093, 0.133] | +0.002 [+0.001, +0.004] → better | +0.001 [-0.001, +0.003] |
| fuels | 0.121 [0.100, 0.141] | +0.009 [+0.006, +0.013] → better | +0.005 [+0.002, +0.008] |

### `fusion_optical` (5 seed(s); full model new-burn IoU 0.117 [0.097, 0.135])

| modality hidden | new-burn IoU | Δ new-burn IoU vs full | far-front IoU Δ |
|---|---|---|---|
| fire | 0.025 [0.017, 0.033] | -0.092 [-0.108, -0.077] → worse | -0.038 [-0.050, -0.027] |
| weather | 0.092 [0.076, 0.107] | -0.025 [-0.031, -0.018] → worse | -0.011 [-0.016, -0.007] |
| fire_history | 0.113 [0.094, 0.130] | -0.004 [-0.007, -0.001] → worse | -0.001 [-0.004, +0.000] |
| terrain | 0.113 [0.093, 0.131] | -0.004 [-0.007, -0.002] → worse | -0.002 [-0.004, +0.001] |
| fuels | 0.117 [0.097, 0.135] | +0.000 [-0.001, +0.001] → not distinguishable | +0.000 [-0.001, +0.001] |
| optical | 0.120 [0.098, 0.139] | +0.003 [-0.000, +0.006] → not distinguishable | -0.001 [-0.003, -0.000] |

### `fusion_jepa` (5 seed(s); full model new-burn IoU 0.116 [0.096, 0.137])

| modality hidden | new-burn IoU | Δ new-burn IoU vs full | far-front IoU Δ |
|---|---|---|---|
| fire | 0.052 [0.036, 0.069] | -0.065 [-0.082, -0.049] → worse | -0.019 [-0.027, -0.012] |
| weather | 0.109 [0.090, 0.127] | -0.007 [-0.010, -0.005] → worse | -0.004 [-0.006, -0.003] |
| terrain | 0.115 [0.095, 0.134] | -0.001 [-0.002, -0.000] → worse | -0.001 [-0.001, -0.000] |
| fire_history | 0.116 [0.097, 0.136] | -0.000 [-0.001, +0.000] → not distinguishable | -0.000 [-0.001, +0.000] |
| optical | 0.117 [0.096, 0.136] | +0.001 [-0.001, +0.002] → not distinguishable | +0.000 [-0.001, +0.001] |
| fuels | 0.118 [0.098, 0.139] | +0.002 [+0.001, +0.003] → better | +0.001 [+0.000, +0.002] |
| jepa | 0.120 [0.099, 0.140] | +0.004 [+0.001, +0.006] → better | -0.001 [-0.003, +0.001] |

### `fusion_spread` (5 seed(s); full model new-burn IoU 0.092 [0.075, 0.107])

| modality hidden | new-burn IoU | Δ new-burn IoU vs full | far-front IoU Δ |
|---|---|---|---|
| fire | 0.025 [0.017, 0.033] | -0.067 [-0.079, -0.054] → worse | -0.032 [-0.040, -0.024] |
| weather | 0.077 [0.062, 0.091] | -0.014 [-0.019, -0.010] → worse | -0.007 [-0.010, -0.004] |
| fire_history | 0.091 [0.074, 0.107] | -0.000 [-0.002, +0.001] → not distinguishable | +0.000 [-0.001, +0.001] |
| terrain | 0.093 [0.077, 0.109] | +0.002 [+0.000, +0.003] → better | +0.001 [-0.001, +0.002] |
| fuels | 0.095 [0.078, 0.111] | +0.003 [+0.002, +0.005] → better | +0.002 [+0.000, +0.003] |

### `fusion_gated` (5 seed(s); full model new-burn IoU 0.116 [0.096, 0.135])

| modality hidden | new-burn IoU | Δ new-burn IoU vs full | far-front IoU Δ |
|---|---|---|---|
| fire | 0.015 [0.010, 0.020] | -0.101 [-0.119, -0.083] → worse | -0.047 [-0.062, -0.032] |
| weather | 0.105 [0.086, 0.122] | -0.011 [-0.014, -0.007] → worse | -0.005 [-0.007, -0.002] |
| fire_history | 0.113 [0.093, 0.133] | -0.002 [-0.005, -0.000] → worse | -0.001 [-0.003, -0.000] |
| terrain | 0.115 [0.095, 0.134] | -0.000 [-0.002, +0.001] → not distinguishable | -0.001 [-0.002, +0.000] |
| fuels | 0.117 [0.096, 0.137] | +0.001 [-0.001, +0.003] → not distinguishable | -0.001 [-0.002, +0.001] |

### `fusion_gated_spread` (5 seed(s); full model new-burn IoU 0.097 [0.080, 0.115])

| modality hidden | new-burn IoU | Δ new-burn IoU vs full | far-front IoU Δ |
|---|---|---|---|
| fire | 0.025 [0.017, 0.033] | -0.072 [-0.086, -0.058] → worse | -0.033 [-0.044, -0.024] |
| weather | 0.081 [0.067, 0.095] | -0.016 [-0.022, -0.010] → worse | -0.007 [-0.013, -0.003] |
| fire_history | 0.094 [0.076, 0.111] | -0.004 [-0.007, -0.001] → worse | -0.001 [-0.003, +0.000] |
| terrain | 0.097 [0.079, 0.114] | -0.001 [-0.002, +0.001] → not distinguishable | -0.001 [-0.002, +0.001] |
| fuels | 0.102 [0.084, 0.121] | +0.005 [+0.001, +0.008] → better | +0.002 [-0.001, +0.005] |
