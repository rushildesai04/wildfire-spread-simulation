# Method review: JEPA, per-modality fusion, calibration and trajectory work (2026-11-19)

Reviewed at commit `91b622a` (branch `feature/explore-trajectory-calibration`, a superset of
`feature/multimodal-fusion-experiments` apart from one HPC-status commit). Results quoted from
`docs/EXPLORE_2026-11.md` (70 fires, 343 scenes; held-out fire: 19 test fires, 75 scenes;
held-out year: 27 test fires, 112 scenes), `docs/JEPA_PROBE.md` and `docs/ABLATIONS.md`.

Two independent passes went into this review. The first was a line-by-line code read. The second
was an adversarial reviewer given the code but not the first pass's conclusions. Both converged
on the same four method findings (M1–M4). Every claim below cites the code, or a paper checked
against its full text. Claims seen only in an abstract are marked *(abstract)*.

## Verdict

The engineering is solid. The leakage guards hold, including pretraining on fit scenes only, PCA
fitted on fit scenes, `source.json` refusal, validation-only thresholds, and the median-threshold
rule for ensembles. The D4 augmentation rotates wind and aspect correctly: all 8 transforms were
checked numerically. The sign-flip permutation tests with Holm correction are correctly
implemented and conservative. The 422 offline tests pass.

The method has four structural problems, and they explain the headline result ("no learned
variant significantly beats the 480 m buffer") better than lack of data or capacity does. None
invalidates a reported number; they explain why the numbers look the way they do.

## Findings

### M1 (high leverage, affects every learned model): the training objective and model selection reward persistence, not spread

- `train.py:154` uses the target-valid mask as the loss mask, so cells already burning at
  `as_of` stay in the loss as positives. `train.py:191-197` computes BCE with `pos_weight` (up to
  50, `train.py:336`) over all of those cells.
- `train.py:215-226` selects the best epoch by pooled **overall** IoU at 0.5 on validation.
- The headline metric is **new-burn** IoU, which excludes cells already burning
  (`core/scoring.py:58`).

So every learned model is optimised and selected for the easy, persistence-dominated part of the
target, then scored on the hard part. Several observations fit this:

- Every family's validation-tuned threshold sits at 0.65–0.925 (EXPLORE tables): the models
  over-predict.
- Inference ablations show the fusion models lean almost entirely on the fire modality.
- U-Nets win on overall IoU-like quantities but not on spread.

The literature points the same way. On WildfireSpreadTS, the WSTS+ paper (arXiv 2502.12003,
WACV'26; checked against the full text) gains far more from training choices than from
architecture. Removing focal loss and selecting models by F1 instead of AP takes Res18-U-Net from
0.455 to 0.321 AP. That ablation is cumulative, so the two effects are not separated.

This loss code predates the JEPA branch (it came from the original learned baselines), so the
fix is shared infrastructure, not a change to the JEPA/fusion design.

### M2: per-modality softmax fusion structurally suppresses secondary modalities

`networks.py:136-142` computes each modality's weight from that modality alone
(`score_i(stem_i(x_i))`), then takes a softmax across modalities. The fused feature is a
per-pixel **convex average** of modality features. That makes it a selector, not a joint
representation.

Fire spread is an interaction effect: cells near the front, with burnable fuel, downwind, and
upslope. Once the near-binary fire modality wins the softmax, fuels, terrain and history are
scaled towards zero before the U-Net trunk ever sees them. The ablation result in
`docs/ABLATIONS.md` follows from this design: hiding fuels or history changes new-burn IoU by
≤ 0.008, and on held-out year it sometimes *improves* it.

Fix: additive or concatenation fusion, or independent sigmoid gates computed from all modalities
jointly, so a secondary modality adds signal instead of competing for one unit of weight.

Related gap (F3): weather enters through FiLM and cannot be dropped (`layout.py:51-63`,
`model.py:68-75`). The ablation therefore says "relies only on fire *among the four token
modalities*", not among all inputs.

### M3: the JEPA objective is single-timestep, so it cannot represent spread dynamics

In `sample_masks` (`jepa.py:239-257`), context and target come from the **same** stack at the
same `as_of`. They differ only in hidden spatial blocks or one dropped modality. The objective
is spatial inpainting plus cross-modal prediction of a snapshot. No future state appears anywhere
in pretraining, so the encoder learns land cover. The probe confirms this: canopy R² 0.91–0.96
with fuels visible.

What helps dynamics tasks in the literature is predicting the **future latent**. Qu et al.
(arXiv 2603.13227, checked against the full text) predict the representation of the next k
frames from the previous k, with VICReg regularisation. On physical-parameter estimation they
beat VideoMAE by 28–51%. On shear flow, JEPA fine-tuned on 10% of the data (MSE 0.57) beats
VideoMAE on 100% (0.67). V-JEPA 2-AC conditions the next-state latent predictor on actions
(arXiv 2506.09985) *(abstract)*. The analogue here is wind and RH as the action.

### M4: the JEPA features reaching the U-Net are redundant, and pretraining adds no unlabeled data

- **Same data as the U-Net.** JEPA pretrains on the **same fit scenes** the downstream U-Net
  trains on (`jepa.py:325-346`). Self-supervision pays off when unlabeled data far exceeds
  labeled data; here the ratio is 1:1.
- **Redundant channels.** The downstream path takes 16 whitened PCs of 480 m tokens and upsamples
  them bilinearly 8× to 60 m (`features.py:141-143`). They re-encode inputs the U-Net already
  receives: `fbfm40`, canopy, terrain and optical. The probe
  (`JEPA_PROBE.md`) shows that with fuels hidden the encoder does **not** beat raw patch means at
  inferring fuel family: 0.360 vs 0.327 on fire, and 0.315 vs 0.344 on year, where it is worse.
- **Result.** `unet_jepa` gets 17 smooth, partly redundant channels and is the weakest U-Net on
  held-out year: 0.081 seed average against 0.103 for `unet`.

The effective-rank check (≈83 of 192, no collapse) is a good addition. Effective rank shows the
features are not degenerate. It does not show they are useful.

### Smaller items

- **F6:** `fire_progression.detected_3_24h` equals `active_fire` exactly
  (`fire_progression.py:65-66`; EXPLORE confirms 100/100 scenes). This is not leakage, but in
  `tensor_engineered_traj` it double-counts the current fire inside the already-dominant fire
  group. Drop it or alias it to `active_fire` before training `unet_traj` / `fusion_traj`.
- **Contrastive negatives.** JEPA is non-contrastive by construction. "Fire not spreading or
  retreating" scenes are ordinary examples whose true future is "no growth". They should be kept
  as examples (and oversampled), not pushed apart as InfoNCE negatives. Apparent "retreat" in
  VIIRS is often a cloud or smoke false negative: WildfireSpreadTS §5.3 documents VIIRS label
  noise. The literature equivalent of what the idea is after is counterfactual or action-recovery
  targets for action-conditioned world models, so that the predictor cannot ignore the
  conditioning (arXiv 2605.25313, 2609.30264) *(abstract)*. Here that would be a head recovering
  wind/RH from (z_t, z_{t+1}).
- **Swin / patch-transformer direction.** On WildfireSpreadTS, SwinUnet and SegFormer (~27M
  parameters) score below Res18-U-Net (14M) on every feature set (WSTS+ Table 2, full text). The
  best published model is a small temporal-attention UTAE. With roughly 343–1,700 scenes a Swin
  backbone is unlikely to beat the U-Net. Going from 1 to 5 input days moves Res18-U-Net by
  0.000–0.017 AP (same table). If anything temporal is tried, a small UTAE-style temporal encoder
  over the `fire_progression` windows is the evidence-backed choice.
- **Metrics.** Add new-burn **AP** (PR-AUC, threshold-free) and the predicted-to-observed area
  ratio next to IoU. On WildfireSpreadTS the metric choice reorders models, and the highest-AP
  model can over-predict area 4–5× (arXiv 2609.22191) *(abstract)*.

## Recommended changes, ranked by expected value / cost

| # | Change | Owner | Cost | Falsifiable expectation |
|---|---|---|---|---|
| 1 | Spread-aligned training: loss on the new-burn domain (or current fire down-weighted), focal-loss option, front-stratified patch sampling, model selection on validation new-burn AP | shared (`train.py`, opt-in) | small | Single models improve on new-burn IoU/AP; validation thresholds move towards 0.5; fusion ablation no longer ≈ fire-only. If none of this happens, M1 is not the bottleneck. |
| 2 | Additive / sigmoid-gated fusion operator | fusion (Aditya) | small | Hiding fuels or terrain costs new-burn IoU; fusion ≥ U-Net. |
| 3 | Temporal (future-latent) JEPA: context = scene at t (with fire), target = target-encoder embedding of the fire/scene at t+24 h, predictor conditioned on HRRR wind/RH; VICReg or SIGReg (LeJEPA, arXiv 2511.08544 *(abstract)*) instead of EMA alone | JEPA (Aditya) | medium | Probe: the frozen encoder predicts next-day growth direction better than raw inputs; `unet_jepa` ≥ `unet`. |
| 4 | Pretrain JEPA on far more **unlabeled** data than the labeled set: every daily scene of every fire in the 2020–2024 pull, including fires outside the split, never test fires or test-region inputs | JEPA (Aditya) | data plumbing | Gains appear only once unlabeled ≫ labeled. |
| 5 | Feed JEPA features at native resolution (dense decode) or only the residual beyond raw inputs; drop the redundant PCA channels | JEPA (Aditya) | small | `unet_jepa` stops trailing `unet`. |
| 6 | Report new-burn AP + area ratio (+ FSS) next to IoU | evaluation (shared) | small | Rankings checked for robustness to the metric. |
| 7 | Physics-structured learned spread (`ours_ca`): neural rate-of-spread field (small CNN instead of linear), trajectory features, far-front loss term. It is the only model significantly above the buffer (held-out fire +0.014, p_Holm 0.016) | `ours_ca` (Rushil) | medium | Keeps its significance on held-out fire and closes the far-front gap (0.031 vs ~0.07 for the U-Nets). |

What not to do next: a Swin or patch-transformer backbone at this data scale, or InfoNCE
negatives for "non-spreading" scenes (see the smaller items above).

## Implemented on branch `review/jepa-method-2026-11-19` (all opt-in; defaults unchanged)

Every change is opt-in. With default configs, training, JEPA pretraining, evaluation and the
existing configs behave as before: the RNG streams are the same, and new config fields at their
defaults are left out of the checkpoint fingerprints, so runs that are in flight still resume.
Offline suite: 452 passed (422 existing + 30 new). Experiments have not been run yet; the data
lives on HPC. The commands are below.

| # | What | Where | Opt-in switch |
|---|---|---|---|
| 1 | Spread-aligned training: `current_fire_weight`, focal loss, fire-front patch sampling, validation selection on new-burn AP / IoU | `learned/train.py` | `TrainConfig` fields; models `unet_spread`, `fusion_spread` |
| 2 | Fusion operators `sum` and `gated` (sigmoid gates computed jointly from all modalities); weather (FiLM) can be ablated | `learned/networks.py`, `learned/model.py` | `fusion_op`; models `fusion_gated`, `fusion_gated_spread`; `--ablate-weather` |
| 3 | Temporal (future-latent) JEPA: predicts next-day fire-token embeddings from the scene at as_of, plus the masked loss, plus VICReg | `learned/jepa.py` | `objective: temporal or both`, `vicreg_weight`; `configs/experiment/jepa_temporal.yaml`; `--jepa-variant temporal` → `unet_jepa_temporal`, `fusion_jepa_temporal` |
| 4 | Extra pretraining-only pool. Refused if it contains a val/test scene or fire, or comes within `extra_buffer_km` of one | `learned/jepa.py`, CLI `pretrain-jepa --extra-index` | `--jepa-extra-index <index.jsonl>` |
| 6 | New-burn AP and predicted/observed area ratio in every evaluation record; columns in `make_explore.py` | `evaluation/evaluator.py`, `core/scoring.py` | always on (additive metrics) |
| 7 | `ours_ca` v2: per-cell MLP rate field (zero-initialised residual on v1, resolution-independent), recent-growth drift (≥ 0), far-front loss term. The browser simulator matches it | `spread/ca.py`, `spread/ca_train.py`, `web/demo/sim.js` | `--with-models ours_ca_v2` (`configs/experiment/ca_v2.yaml`) |
| F6 | `detected_3_24h` dropped from `tensor_engineered_traj` (it duplicates `active_fire`) | config | `unet_traj` / `fusion_traj` were not trained yet |

Deferred: item 5, a dense fine-tuned JEPA head replacing the 16 frozen PCA channels. It is
worth building only if the temporal JEPA shows a signal (item 3).

### Runbook (NYU HPC; repo on this branch, `source scripts/hpc/site.sh` first)

```bash
# A. M1 + M2: spread-aligned training and fusion operators. 5 seeds, all splits; each model
#    differs from its control (unet / fusion) only in the named fields.
sbatch --partition=g2-standard-12 --export=ALL,STEPS="train",SEEDS="0 1 2 3 4",\
WITH="unet_spread fusion_spread fusion_gated fusion_gated_spread" scripts/hpc/train.sbatch

# B. ours_ca v2 (needs the fire_progression layer: python -m wildfire.data add-layers ...)
sbatch --export=ALL,STEPS="spread",WITH="ours_ca_v2" scripts/hpc/train.sbatch

# C. Temporal JEPA (+ its downstream unet/fusion); optionally pass the 2020-2024 pool
sbatch --partition=g2-standard-12 --export=ALL,STEPS="jepa",SEEDS="0 1 2",\
EXTRA_ARGS="--jepa-variant temporal" scripts/hpc/train.sbatch
#   with the extra pool (filter it to fires outside every split first):
#   EXTRA_ARGS="--jepa-variant temporal --jepa-extra-index data/datasets/<pool>/index.jsonl"

# D. Evaluate everything (CPU), ablations incl. weather, then the tables
sbatch --export=ALL,STEPS="evaluate ablate",SEEDS="0 1 2 3 4",\
WITH="unet_spread fusion_spread fusion_gated fusion_gated_spread ours_ca_v2",\
EXTRA_ARGS="--ablate-weather" scripts/hpc/evaluate.sbatch   # or train.sbatch on CPU
python scripts/make_explore.py
```

Reading the results (pre-registered): each primary contrast is a paired comparison over test
fires, sign-flip test with Holm correction, as in `make_explore.py`.

1. `unet_spread` vs `unet`, and `fusion_spread` vs `fusion`, on new-burn IoU and AP (M1).
2. `fusion_gated` vs `fusion`, plus whether hiding fuels or terrain now costs skill (M2).
3. `unet_jepa_temporal` vs `unet_jepa`, and vs `unet_optical` (M3).
4. `ours_ca_v2` vs `ours_ca` on far-front IoU and new-burn IoU (item 7).

All are judged against `persistence_buf480m`. If #1 shows no gain, M1 is not the bottleneck,
and that should be reported too.

## Results (70 fires, fire and year splits, run 2026-11-22/23)

Run in the explore worktree on the 70-fire data; 5 seeds (temporal JEPA 3). Full tables:
`docs/EXPLORE_2026-11.md` (per-split tables, pre-registered contrasts, plus an exploratory
table at validation-tuned thresholds) and `docs/ABLATIONS_REVIEW_2026-11.md`. Δ = paired
new-burn IoU over test fires; "sig." = Holm-adjusted sign-flip p < 0.05.

**Pre-registered contrasts (threshold 0.5): no fix improves new-burn IoU.**

| contrast (seed avg) | held-out fire | held-out year |
|---|---|---|
| 1. `unet_spread` vs `unet` (M1) | -0.019, sig. (AP +0.039) | -0.022, sig. (AP -0.011) |
| 1. `fusion_spread` vs `fusion` (M1) | -0.028, sig. (AP +0.025) | -0.020, sig. (AP +0.026) |
| 2. `fusion_gated` vs `fusion` (M2) | -0.006, n.s. | +0.004, n.s. |
| 2. `fusion_gated_spread` vs `fusion` | -0.034, sig. | -0.014, sig. |
| 3. `unet_jepa_temporal` vs `unet_jepa` (M3) | +0.007, n.s. | -0.005, n.s. |
| 3. `fusion_jepa_temporal` vs `fusion_jepa` | +0.005, n.s. | -0.007, n.s. (ensemble -0.018, sig.) |
| 4. `ours_ca_v2` vs `ours_ca` | -0.001, n.s.; far-front 0.031 -> 0.071 | +0.004, n.s.; far-front 0.028 -> 0.048 |

Against `persistence_buf480m` nothing new is significant: `ours_ca` remains the only model
above it (held-out fire +0.014, p_Holm 0.026). Best new number: `fusion_spread` ens + cal
0.154 on held-out fire (+0.020 vs persistence, n.s.).

**Reading against the falsifiable expectations:**

1. **M1, partly confirmed.** Validation thresholds moved towards 0.5 as predicted (medians
   0.625-0.725 vs 0.80-0.875 for the controls), and AP rose on held-out fire. At 0.5 new-burn IoU fell.
   At each model's own tuned threshold (exploratory, not pre-registered) the spread-aligned
   models beat their controls on held-out fire (`unet_spread` +0.026, `fusion_spread`
   +0.014, both sig.) but not on held-out year (-0.023 / -0.022, sig.). So the objective
   mismatch is real but not the bottleneck across years; it does not transfer to 2021 fires.
2. **M2, not confirmed.** Gated fusion still relies on the fire modality alone: hiding fuels
   or terrain changes new-burn IoU by at most 0.005 on either split (hiding fire: about
   -0.10). Weather is the one secondary input that matters: hiding it costs -0.008 to
   -0.016 (sig.) for the spread-aligned models on both splits and for `fusion_gated` on
   held-out year (no effect on held-out fire).
3. **M3, not confirmed.** The temporal objective gives no gain over the masked one; the
   probe was not re-run for the temporal encoder.
4. **`ours_ca_v2`:** same new-burn IoU as v1; far-front IoU roughly doubles, closing the
   far-front gap to the U-Nets (about 0.05-0.07) as expected, but it loses v1's significance
   against persistence on held-out fire (+0.013, p_Holm 1.0).

Untested here: the extra unlabelled pretraining pool (item 4) and dense JEPA features
(item 5). Given item 3, item 5 stays deferred.
