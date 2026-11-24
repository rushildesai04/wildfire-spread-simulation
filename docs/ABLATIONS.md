# Modality ablations (fusion, inference-time)

Generated 2026-11-23 09:38 UTC by `scripts/run_experiment.py --steps ablate`.

Each trained fusion model is re-run on the test scenes with one modality hidden: the modality gets zero weight in the per-pixel fusion softmax, as if its data were missing. Models were trained with modality dropout (0.2), so a hidden modality is a situation they have seen. Every scene is averaged over the training seeds first; Δ is the paired difference to the same full model over test fires, with a 95 % fire-bootstrap CI.

This measures how much the trained model **relies** on a modality. It is not the modality's information value: a model retrained without it may compensate from the others (retraining ablation, not run here).

## Held-out fire

### `fusion` (5 seed(s); full model new-burn IoU 0.130 [0.096, 0.163])

| modality hidden | new-burn IoU | Δ new-burn IoU vs full | far-front IoU Δ |
|---|---|---|---|
| fire | 0.027 [0.015, 0.042] | -0.103 [-0.133, -0.075] → worse | -0.037 [-0.052, -0.023] |
| fire_history | 0.130 [0.097, 0.164] | -0.000 [-0.001, +0.000] → not distinguishable | -0.000 [-0.001, +0.000] |
| terrain | 0.131 [0.100, 0.162] | +0.000 [-0.001, +0.001] → not distinguishable | +0.000 [-0.001, +0.002] |
| fuels | 0.131 [0.098, 0.162] | +0.001 [-0.000, +0.002] → not distinguishable | +0.001 [-0.001, +0.002] |

### `fusion_optical` (5 seed(s); full model new-burn IoU 0.122 [0.092, 0.151])

| modality hidden | new-burn IoU | Δ new-burn IoU vs full | far-front IoU Δ |
|---|---|---|---|
| fire | 0.025 [0.014, 0.038] | -0.097 [-0.121, -0.073] → worse | -0.050 [-0.066, -0.034] |
| optical | 0.121 [0.092, 0.151] | -0.001 [-0.002, +0.000] → not distinguishable | -0.001 [-0.002, +0.000] |
| fire_history | 0.121 [0.091, 0.150] | -0.000 [-0.001, +0.000] → not distinguishable | +0.000 [-0.000, +0.000] |
| terrain | 0.122 [0.092, 0.151] | +0.000 [-0.001, +0.003] → not distinguishable | +0.000 [-0.001, +0.002] |
| fuels | 0.123 [0.093, 0.152] | +0.001 [+0.000, +0.003] → better | +0.000 [-0.001, +0.002] |

### `fusion_jepa` (5 seed(s); full model new-burn IoU 0.112 [0.086, 0.139])

| modality hidden | new-burn IoU | Δ new-burn IoU vs full | far-front IoU Δ |
|---|---|---|---|
| fire | 0.050 [0.030, 0.071] | -0.063 [-0.085, -0.042] → worse | -0.025 [-0.034, -0.015] |
| optical | 0.111 [0.085, 0.136] | -0.001 [-0.003, +0.000] → not distinguishable | -0.001 [-0.002, +0.000] |
| fire_history | 0.111 [0.084, 0.138] | -0.001 [-0.002, +0.000] → not distinguishable | -0.000 [-0.001, +0.000] |
| terrain | 0.113 [0.086, 0.140] | +0.001 [+0.000, +0.002] → better | +0.001 [+0.000, +0.001] |
| fuels | 0.113 [0.085, 0.139] | +0.001 [+0.001, +0.002] → better | +0.000 [+0.000, +0.001] |
| jepa | 0.121 [0.090, 0.152] | +0.009 [+0.002, +0.018] → better | +0.004 [-0.000, +0.011] |

## Held-out year

### `fusion` (5 seed(s); full model new-burn IoU 0.111 [0.091, 0.130])

| modality hidden | new-burn IoU | Δ new-burn IoU vs full | far-front IoU Δ |
|---|---|---|---|
| fire | 0.028 [0.019, 0.038] | -0.083 [-0.098, -0.067] → worse | -0.032 [-0.043, -0.022] |
| fire_history | 0.113 [0.092, 0.133] | +0.002 [-0.001, +0.004] → not distinguishable | +0.001 [-0.001, +0.002] |
| terrain | 0.114 [0.093, 0.133] | +0.002 [+0.001, +0.004] → better | +0.001 [-0.001, +0.003] |
| fuels | 0.121 [0.100, 0.141] | +0.009 [+0.006, +0.013] → better | +0.005 [+0.002, +0.008] |

### `fusion_optical` (5 seed(s); full model new-burn IoU 0.117 [0.098, 0.135])

| modality hidden | new-burn IoU | Δ new-burn IoU vs full | far-front IoU Δ |
|---|---|---|---|
| fire | 0.025 [0.017, 0.034] | -0.092 [-0.106, -0.076] → worse | -0.038 [-0.050, -0.027] |
| fire_history | 0.113 [0.093, 0.132] | -0.004 [-0.007, -0.001] → worse | -0.001 [-0.003, +0.001] |
| terrain | 0.113 [0.093, 0.130] | -0.004 [-0.007, -0.002] → worse | -0.002 [-0.004, +0.001] |
| fuels | 0.117 [0.098, 0.136] | +0.000 [-0.001, +0.001] → not distinguishable | +0.000 [-0.001, +0.001] |
| optical | 0.120 [0.100, 0.138] | +0.003 [-0.000, +0.006] → not distinguishable | -0.001 [-0.003, -0.000] |

### `fusion_jepa` (5 seed(s); full model new-burn IoU 0.116 [0.096, 0.137])

| modality hidden | new-burn IoU | Δ new-burn IoU vs full | far-front IoU Δ |
|---|---|---|---|
| fire | 0.052 [0.036, 0.069] | -0.065 [-0.081, -0.050] → worse | -0.019 [-0.027, -0.012] |
| terrain | 0.115 [0.094, 0.134] | -0.001 [-0.002, -0.000] → worse | -0.001 [-0.001, -0.000] |
| fire_history | 0.116 [0.094, 0.136] | -0.000 [-0.001, +0.000] → not distinguishable | -0.000 [-0.001, +0.000] |
| optical | 0.117 [0.096, 0.136] | +0.001 [-0.000, +0.002] → not distinguishable | +0.000 [-0.001, +0.001] |
| fuels | 0.118 [0.097, 0.139] | +0.002 [+0.001, +0.003] → better | +0.001 [+0.000, +0.002] |
| jepa | 0.120 [0.100, 0.139] | +0.004 [+0.001, +0.006] → better | -0.001 [-0.003, +0.001] |

## Held-out region

### `fusion` (5 seed(s); full model new-burn IoU 0.106 [0.081, 0.131])

| modality hidden | new-burn IoU | Δ new-burn IoU vs full | far-front IoU Δ |
|---|---|---|---|
| fire | 0.023 [0.013, 0.034] | -0.083 [-0.104, -0.061] → worse | -0.032 [-0.045, -0.019] |
| terrain | 0.105 [0.079, 0.128] | -0.001 [-0.002, -0.001] → worse | -0.000 [-0.001, +0.000] |
| fuels | 0.106 [0.080, 0.130] | -0.000 [-0.001, +0.000] → not distinguishable | -0.000 [-0.001, +0.000] |
| fire_history | 0.106 [0.080, 0.130] | -0.000 [-0.001, +0.001] → not distinguishable | -0.000 [-0.001, +0.000] |

### `fusion_optical` (5 seed(s); full model new-burn IoU 0.116 [0.087, 0.143])

| modality hidden | new-burn IoU | Δ new-burn IoU vs full | far-front IoU Δ |
|---|---|---|---|
| fire | 0.022 [0.011, 0.037] | -0.094 [-0.118, -0.070] → worse | -0.036 [-0.054, -0.020] |
| fuels | 0.114 [0.086, 0.140] | -0.002 [-0.004, -0.000] → worse | -0.002 [-0.003, +0.000] |
| terrain | 0.116 [0.086, 0.141] | -0.000 [-0.001, +0.001] → not distinguishable | -0.001 [-0.001, -0.000] |
| optical | 0.116 [0.087, 0.142] | -0.000 [-0.003, +0.005] → not distinguishable | -0.000 [-0.003, +0.004] |
| fire_history | 0.116 [0.088, 0.143] | +0.000 [-0.000, +0.001] → not distinguishable | +0.000 [-0.000, +0.000] |

### `fusion_jepa` (5 seed(s); full model new-burn IoU 0.101 [0.074, 0.125])

| modality hidden | new-burn IoU | Δ new-burn IoU vs full | far-front IoU Δ |
|---|---|---|---|
| fire | 0.050 [0.030, 0.071] | -0.051 [-0.071, -0.034] → worse | -0.020 [-0.028, -0.014] |
| optical | 0.100 [0.073, 0.124] | -0.001 [-0.002, +0.000] → not distinguishable | -0.001 [-0.002, +0.000] |
| fuels | 0.100 [0.075, 0.126] | -0.000 [-0.001, +0.000] → not distinguishable | -0.001 [-0.001, +0.000] |
| fire_history | 0.100 [0.075, 0.126] | -0.000 [-0.001, -0.000] → worse | -0.001 [-0.001, -0.000] |
| terrain | 0.101 [0.075, 0.127] | +0.000 [-0.000, +0.001] → not distinguishable | -0.000 [-0.000, +0.000] |
| jepa | 0.106 [0.078, 0.131] | +0.005 [+0.003, +0.008] → better | +0.003 [+0.000, +0.005] |
