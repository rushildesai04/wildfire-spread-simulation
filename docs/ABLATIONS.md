# Modality ablations (fusion, inference-time)

Generated 2026-11-15 05:56 UTC by `scripts/run_experiment.py --steps ablate`.

Each trained fusion model is re-run on the test scenes with one modality hidden: the modality gets zero weight in the per-pixel fusion softmax, as if its data were missing. Models were trained with modality dropout (0.2), so a hidden modality is a situation they have seen. Every scene is averaged over the training seeds first; Δ is the paired difference to the same full model over test fires, with a 95 % fire-bootstrap CI.

This measures how much the trained model **relies** on a modality. It is not the modality's information value: a model retrained without it may compensate from the others (retraining ablation, not run here).

## Held-out fire

### `fusion` (5 seed(s); full model new-burn IoU 0.131 [0.077, 0.183])

| modality hidden | new-burn IoU | Δ new-burn IoU vs full | far-front IoU Δ |
|---|---|---|---|
| fire | 0.019 [0.009, 0.033] | -0.112 [-0.157, -0.065] → worse | -0.057 [-0.081, -0.034] |
| fuels | 0.130 [0.078, 0.180] | -0.001 [-0.002, +0.001] → not distinguishable | -0.001 [-0.002, +0.001] |
| fire_history | 0.131 [0.079, 0.179] | -0.000 [-0.001, +0.001] → not distinguishable | -0.000 [-0.002, +0.002] |
| terrain | 0.131 [0.076, 0.180] | +0.000 [-0.001, +0.001] → not distinguishable | -0.000 [-0.002, +0.002] |

### `fusion_optical` (5 seed(s); full model new-burn IoU 0.126 [0.078, 0.172])

| modality hidden | new-burn IoU | Δ new-burn IoU vs full | far-front IoU Δ |
|---|---|---|---|
| fire | 0.036 [0.017, 0.057] | -0.090 [-0.127, -0.052] → worse | -0.047 [-0.066, -0.025] |
| optical | 0.126 [0.078, 0.169] | -0.001 [-0.002, +0.001] → not distinguishable | -0.001 [-0.003, +0.001] |
| fire_history | 0.126 [0.077, 0.172] | +0.000 [-0.000, +0.001] → not distinguishable | +0.000 [-0.001, +0.001] |
| terrain | 0.127 [0.078, 0.174] | +0.001 [-0.000, +0.001] → not distinguishable | -0.000 [-0.001, +0.000] |
| fuels | 0.127 [0.079, 0.174] | +0.001 [+0.000, +0.002] → better | +0.000 [-0.001, +0.002] |

## Held-out year

### `fusion` (5 seed(s); full model new-burn IoU 0.136 [0.098, 0.167])

| modality hidden | new-burn IoU | Δ new-burn IoU vs full | far-front IoU Δ |
|---|---|---|---|
| fire | 0.028 [0.016, 0.039] | -0.109 [-0.133, -0.080] → worse | -0.057 [-0.079, -0.035] |
| terrain | 0.135 [0.099, 0.164] | -0.001 [-0.004, +0.002] → not distinguishable | -0.002 [-0.005, +0.002] |
| fire_history | 0.140 [0.102, 0.171] | +0.004 [+0.001, +0.007] → better | +0.002 [-0.000, +0.004] |
| fuels | 0.142 [0.105, 0.174] | +0.006 [+0.002, +0.010] → better | +0.002 [+0.000, +0.005] |

### `fusion_optical` (5 seed(s); full model new-burn IoU 0.128 [0.090, 0.157])

| modality hidden | new-burn IoU | Δ new-burn IoU vs full | far-front IoU Δ |
|---|---|---|---|
| fire | 0.033 [0.019, 0.047] | -0.095 [-0.116, -0.071] → worse | -0.051 [-0.072, -0.032] |
| optical | 0.126 [0.091, 0.155] | -0.001 [-0.005, +0.003] → not distinguishable | -0.002 [-0.005, +0.000] |
| terrain | 0.128 [0.093, 0.157] | +0.001 [-0.003, +0.004] → not distinguishable | -0.001 [-0.004, +0.002] |
| fire_history | 0.130 [0.093, 0.162] | +0.003 [-0.003, +0.009] → not distinguishable | +0.002 [-0.002, +0.007] |
| fuels | 0.135 [0.098, 0.166] | +0.008 [+0.005, +0.010] → better | +0.003 [+0.000, +0.006] |
