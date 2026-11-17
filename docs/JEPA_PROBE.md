# JEPA linear probe: what the encoder knows about vegetation

Generated 2026-11-16 17:56 UTC by `scripts/probe_jepa.py`.

Per 480 m patch (one JEPA token position), a linear probe fitted on the JEPA run's pretraining scenes predicts the fuel family (7 LANDFIRE FBFM40 families, balanced accuracy) and canopy cover (R²) on the split's **test** scenes. Feature sets: `jepa_all` = encoder sees every modality (fuels included: an upper bound); `jepa_hide_fuels` = fuels hidden from the encoder, so it must infer vegetation from terrain, optical, fire and fire history; `raw_no_fuels` = patch means of those same non-fuel inputs, without the encoder (the baseline to beat); `majority` = most frequent training class (chance level for balanced accuracy is 1/7 ≈ 0.14).

Mean over seeds, with the range in brackets.

## Fuel family, balanced accuracy

| split | majority | raw_no_fuels | jepa_hide_fuels | jepa_all |
|---|---|---|---|---|
| fire (3 seeds) | 0.167 [0.167, 0.167] | 0.327 [0.314, 0.333] | 0.360 [0.336, 0.375] | 0.702 [0.684, 0.728] |
| year (3 seeds) | 0.167 [0.167, 0.167] | 0.344 [0.334, 0.354] | 0.315 [0.310, 0.321] | 0.576 [0.560, 0.596] |
| region (3 seeds) | 0.167 [0.167, 0.167] | 0.332 [0.326, 0.336] | 0.332 [0.325, 0.340] | 0.625 [0.611, 0.637] |

## Canopy cover, R²

| split | majority | raw_no_fuels | jepa_hide_fuels | jepa_all |
|---|---|---|---|---|
| fire (3 seeds) | n/a | 0.612 [0.600, 0.623] | 0.694 [0.671, 0.713] | 0.955 [0.951, 0.958] |
| year (3 seeds) | n/a | 0.452 [0.431, 0.476] | 0.481 [0.457, 0.521] | 0.908 [0.906, 0.913] |
| region (3 seeds) | n/a | 0.585 [0.575, 0.594] | 0.665 [0.643, 0.678] | 0.920 [0.878, 0.950] |
