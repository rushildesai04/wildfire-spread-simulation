# Next steps: proposal gap analysis

## Status 2026-11-24 (supersedes the tables below, kept for history)

| Proposal item | Status |
|---|---|
| Aligned multimodal scenes, physics (pyretechnics, ELMFIRE, FARSITE), U-Net / pixel baselines | Done |
| Train-fitted spread baselines, `ours_ca` (learned spread automaton) | Done; `ours_ca` is the only model significantly above persistence+480 m (held-out fire) |
| Per-modality fusion (encoders, FiLM weather, fusion module) vs early fusion | Done (`fusion*`, gated variant from the review) |
| Pretrained encoders | Partial: frozen Prithvi and our JEPA (masked and temporal); no Clay / SatMAE |
| Hybrid: physics as input | Done; no gain. Physics as training signal / consistency constraint: **not done** |
| Held-out fire, year, region (NWCC) | Done (70 fires); 208-fire scale-up running (held-out year 2023-2024) |
| Held-out ecosystem; breakdown by vegetation / ecosystem | **Not done** |
| Random-split (leakage gap) reference | **Not done** (needs a decision: breaks the no-random-split rule) |
| Modality ablations | Done (inference-time: `ABLATIONS.md`, `ABLATIONS_REVIEW_2026-11.md`); retraining ablation not done |
| Error vs forecast horizon (48 / 72 h) | Implemented 2026-11-24 (`--steps horizons`: exact derived targets, day-by-day rollout of 24 h models, `docs/HORIZONS.md`); queued in the scale-up chain after `scale_eval` |
| Attribution maps | **Not done** |
| Interactive demo | Done (`web/demo/`); not yet rebuilt with the review / traj models |
| Calibration, seed ensembles, trajectory inputs | Done (`EXPLORE_2026-11.md`) |
| Method review (JEPA / fusion) and its experiments | Done (`REVIEW_2026-11-19_JEPA_FUSION.md`, results section) |
| Comparison with published SOTA (WildfireSpreadTS) | **Not done**; our task (new-burn cells only, 60 m, 70 fires) is not comparable without running on that benchmark |

Remaining, in suggested order: (1) 208-fire scale-up results; (2) final write-up of the
three splits with the scale-up; (3) multi-horizon evaluation; (4) attribution maps and demo
rebuild; (5) decisions on the random-split reference and a WildfireSpreadTS run; (6)
physics as training signal, ecosystem holdout if time allows.

---

Written 2026-10-14 against commit `9a41a74`. Source of scope:
[`Wildfire_Multimodal_Computer_Vision_Project_Proposal_v3.pdf`](Wildfire_Multimodal_Computer_Vision_Project_Proposal_v3.pdf).

## Scope recap (from the proposal)

- **Objective:** learn a shared spatial representation of the fire environment (optical, 3D terrain,
  vegetation/fuels, thermal, weather), predict the near-term spatial fire state, relate it to physics
  spread trajectories, and stay reliable on unseen locations and periods.
- **Research questions, in proposal priority (§9):**
  1. Primary: learned vs physics trajectories; does a hybrid add complementary value?
  2. Primary: how much performance survives on unseen regions, fires, ecosystems and years?
  3. Core method, tested by ablations: multimodal fusion.
  4. Secondary: do pretrained satellite encoders add information beyond engineered variables?
- **Primary deliverables (§10):** a defensible experimental comparison and a working visual demonstration.

## Proposal vs repo

| Proposal item | Status |
|---|---|
| Aligned multimodal scenes | Done (about 14 providers, leakage checks) |
| Physics trajectories in the main experiment | Done (pyretechnics, ELMFIRE, FARSITE) |
| Engineered baseline + simple spatial architecture | Done (U-Net, pixel-logistic) |
| Pretrained satellite encoder | Partial: frozen Prithvi, 16 PCA components; no Clay or SatMAE |
| Per-modality encoders, weather conditioning, fusion module, fusion comparison | Not done: single early-fusion channel stack into one U-Net |
| Hybrid: physics as input | Done; does not beat its parts yet |
| Hybrid: physics as training signal or consistency constraint | Not done |
| Held-out fire, held-out year | Done |
| Held-out region, ecosystem | Code exists (`evaluation/splits.py`), not run; all fires are Californian |
| Comparison with random splits (leakage gap) | Not done; conflicts with `splits.py` design (no random split API) |
| Modality ablations | Not run (tensor spec supports them) |
| Error vs forecast horizon | Not done (24 h only) |
| Breakdown by terrain, wind | Done |
| Breakdown by vegetation type, ecosystem, region | Not done |
| Attention maps / feature attribution | Not done |
| Interactive map demo | Done 2026-11-09: `web/demo/` + `scripts/build_demo.py` (all test fires, every model, error maps, playback) |
| Agentic Track log | Empty template (`docs/agent_log.md`) |
| Optional: fuel moisture from imagery, more foundation models, temporal resolution, simulator emulator | Not started |

> **Update 2026-11-09:** see [REVIEW_2026-11-09.md](REVIEW_2026-11-09.md). Leakage in the
> train/test buffer was fixed (spatial-only), a far-front metric was added, train-fitted spread
> baselines were added (`modeling/spread`), and the demo exists. Re-prioritized next steps are
> at the end of that file.

## Next steps (priority order)

1. **Demo (primary deliverable, zero progress).** One historical fire (e.g. Caldor 2021) on an
   interactive map: toggle satellite, terrain, fuels, thermal, weather layers; overlay learned,
   physics, hybrid and observed fire. Prediction GeoTIFFs already exist under `data/predictions/`.
2. **RQ2, generalization.**
   - Add fires from other states (OR, WA, Southwest) so region and ecosystem holdouts are meaningful.
   - Run `held_out_region` and `held_out_ecosystem`.
   - Add a scene-level random split, labelled as the leaky reference. **Decision needed:** this
     relaxes the current "no random split" rule in `splits.py`.
3. **RQ1, learned vs physics vs hybrid.**
   - Hybrid as training signal (physics as soft label or auxiliary loss).
   - Hybrid as consistency constraint.
   - Multi-horizon evaluation (e.g. 24 / 48 / 72 h).
4. **Fusion as the method (core scope).**
   - Per-modality encoders (`modeling/encoders/`), weather conditioning (e.g. FiLM), fusion module (`modeling/fusion/`).
   - Compare early fusion with at least one alternative.
   - Modality ablations (drop one modality at a time).
5. **Interpretation.** Attribution or ablation maps per scene; reuse them in the demo.
6. **Data scale.** More fires and scenes to narrow CIs; currently almost nothing beats `persistence_buf480m`.
7. **Housekeeping.**
   - Reorder research questions in `docs/RESULTS.md` to match the proposal.
   - Fix stale docs: `TECHNICAL_ARCHITECTURE.md:15` ("No research results exist yet"); README provider
     count (11 vs 14), README §3 layout, README §10 (research architecture), README §9 (MODIS).
   - Backfill `docs/agent_log.md`.
   - Final runs on CPU or HPC for reproducibility (MPS is not bitwise reproducible).

## Open decisions

- Add the random-split comparison the proposal asks for? (Changes a deliberate design rule.)
- Time split between fusion work (step 4) and the demo (step 1).
