# HPC run status and next steps

Last updated 2026-11-17. Update this file as steps complete.

## Cluster facts

- NYU HPC, accessed via Open OnDemand; cloud-burst Slurm cluster (partitions are cloud
  machine types, all time limits infinite, nodes boot on submit so jobs sit in `CF` for a
  few minutes).
- Every job needs a partition. `scripts/hpc/site.sh` (git-ignored) sets
  `SBATCH_PARTITION=n2c48m24` (CPU) plus account, modules and cache dirs.
- GPU: pass `--partition=g2-standard-12` (1x L4) to `train.sbatch`. `c12m85-a100-1` is
  the A100 alternative.
- Not yet verified: memory per node of `n2c48m24`. `physics.sbatch` asks for 32 GB; check
  with `sinfo -p n2c48m24,n2dc112m224 -o "%20P %5c %10m"` and use `n2dc112m224` if needed.
- Repo clone: `/scratch/$USER/wildfire-spread-simulation`, branch
  `feature/multimodal-fusion-experiments` (was `feature/hpc-slurm-pipeline`), remote via the `github-me` SSH alias.

## Done

1. `scripts/hpc/setup.sh` (uv env, offline tests, Prithvi weights, 25 part configs).
2. `scripts/hpc/smoke.sh` passed on the cluster.
3. Downloads complete: 125 scenes from 25 fires.
4. Simulators built (job 27811). System OpenMPI failed (`opal_pmix_base_select failed`);
   `HPC_PRIVATE_MPI=1` builds a private OpenMPI via `scripts/hpc/build_openmpi.sh`.
5. Physics (job 27842, 1 h 06 min, 2026-11-10): merge, splits (held-out fire 70/40,
   held-out year 40/50 scenes), persistence, pyretechnics on all scenes, ELMFIRE and FARSITE
   on all 75 test scenes, zero failures. Peak memory about 350 MB.
6. Training (job 29176, A100, 49 min) and the multi-seed run (job 30215, A100: 7 learned
   models x seeds 0-4 x 2 splits, training 1 h 52 min; root cancelled it mid-evaluate), then
   evaluate + report on CPU (job 31343, 12 min). `docs/RESULTS.md` is seed-averaged.
   GPU used: about 5.9 of 300 GPU h (2.8 of it failed L4 boots).

## Cluster reliability

- `g2-standard-12` (L4) nodes often never boot; `c12m85-a100-1` has booted first try so far.
  Submit GPU jobs with `--no-requeue` so a failed boot costs one attempt (about 10 min).
  `bash scripts/hpc/boot_failures.sh` logs failures to `data/logs/slurm/boot_failures.tsv`.
- Jobs held with "user env retrieval failed requeued held" happen at random on freshly
  booted nodes (likely a slow user lookup at job launch). `site.sh` unsets the OOD
  session's `SLURM_GET_USER_ENV=1`, which may help but does not prevent them (34142 was held
  anyway). Held jobs cannot be released by users: `scancel`, resubmit, and re-link jobs that
  depended on them.
- Nodes also die mid-job (`NODE_FAIL`, then `CANCELLED by 0` on a 10-minute clock), including
  OOD interactive sessions after 30-70 min, even under full CPU load: VMs are taken away, not
  idle-reclaimed, so a keep-alive does not help. Hence:
  - training checkpoints every epoch and resumes exactly (`modeling/learned/checkpoint.py`);
    rerun the same job to continue;
  - prediction is resumable per scene; evaluation and report run on CPU
    (`scripts/hpc/evaluate.sbatch`), since learned-model inference is CPU-only;
  - in interactive sessions, run long commands detached (`setsid nohup ... &`) with logs
    under `data/logs/`, and commit often.

## In progress: re-run on 70 fires (queued 2026-11-16)

45 non-California fires added (`configs/experiment_west_*.yaml`, 218 scenes, all ok); total
70 fires / ~343 scenes, 7 GACCs. Old split-dependent outputs (runs, evaluations, splits, JEPA
features, per-split predictions) moved to `data/archive/2026-11-16_25fires/`; persistence and
physics predictions are kept and reused. Job chain (ids in `data/logs/rerun70_jobs.txt`):

1. 33652 `physics.sbatch` (CPU): merge, splits fire/year/region (test NWCC), predict. Done
   (2 h 07 min). FARSITE cannot finish one scene (2020-ORFWF-200406__20200915): it timed
   out at 1 h and again at ~3.9 h (both timeouts raised, `data/logs/physics_farsite_long.yaml`).
   Evaluation scores every model on the same scenes, so that scene drops out for all models
   (at most 1 of ~100 test scenes, in splits where it is a test scene).
2. JEPA (33654) and fusion_jepa (34151): done. JEPA probe (34209): done -> docs/JEPA_PROBE.md.
3. STEPS="features train spread": node lost twice (33653, 34204), one launch held (34142);
   fire and year splits complete (35/35 runs each); 34663 lost its node after 23 min
   (region at 23 of 50 run dirs, mid region/unet_s3); resumed as 35035 (held), then 35056.
4. 35057 `evaluate.sbatch` STEPS="evaluate report" (CPU, afterok 35056).
5. 35058 `evaluate.sbatch` STEPS="ablate" (CPU, afterok 35056).

Every step is resumable: if a node dies, resubmit the same command (without the
dependency) and later jobs with a new dependency.

## Prepared, not started: scaled-up dataset (2020-2024, >= 20k acres, daily scenes)

Code and configs for `data/logs/claude_job/PLAN.md` sections 1-5 are committed (2026-11-17,
headless job 35330; report: `data/logs/claude_job/REPORT.md`). 208 fires (70 + 138 new),
parts ca_part00-207, held-out year = 2023-2024, out-of-core training stacks, D4 augmentation
via `TRAIN_OVERRIDES=configs/experiment/train_overrides_scale.yaml`. The changes leave the
70-fire chain above unchanged. Smoke build of one 2023 and one 2024 fire: job 35343 (see the
report). Download/physics/GPU steps wait for review and for the 70-fire chain to finish
(archive it to `data/archive/<date>_70fires/` first).

## After the baseline reproduction (research work, `docs/NEXT_STEPS.md` item 4 onwards)

1. Fusion model (core method): per-modality encoders (optical/Prithvi, terrain, fuels,
   thermal), weather conditioning (FiLM), fusion module, as `architecture: fusion` in
   `TrainConfig`; tensor spec grouped by modality. Compare against the early-fusion U-Net.
2. Modality ablations: drop one modality at a time, both splits.
3. Hybrid with physics as soft label / auxiliary loss, not only as an input channel.
4. More data: non-California fires via `python -m wildfire.data fire-catalog`, to make
   held-out region / ecosystem splits meaningful. `train.py` loads all scenes into memory
   (about 50 MB each); larger datasets need lazy loading.
5. Multi-horizon evaluation (24/48/72 h), attribution maps, interactive demo.
