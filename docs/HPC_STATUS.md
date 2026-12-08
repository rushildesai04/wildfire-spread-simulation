# HPC run status and next steps

Last updated 2026-12-08. Update this file as steps complete.

**2026-12-08: scale-up stopped at fire + region evaluation (deadline 2026-12-10).**
On 2026-12-01 19:32 EST the shared cuda2 `/scratch` filled up: year training died writing the
`fusion` checkpoint (`YEAR_TRAIN_EXIT=1`, leftover `data/runs/year/fusion/checkpoint.pt.tmp`)
and `fr_eval` failed 62 predictions with ENOSPC. On 2026-12-03 cuda2 rebooted, which killed
the rest and wiped `/dev/shm` (Prithvi tokens, JEPA test features, tensor caches).
State: fire 55/55 and region 55/55 runs complete; year 30/55 (`fusion` and `fusion_jepa_s1`
partial; not started: `fusion_s1-4`, `fusion_optical*`, `jepa_s2-4` with their `unet_jepa` /
`fusion_jepa`, and the five spread baselines). The year split is dropped for the deadline.
`/scratch/am16489/fr_eval2.sh` (log `fr_eval2.log`, started 2026-12-08 17:37 EST) rebuilds
the Prithvi tokens and fire/region JEPA test features on GPU 0, then evaluate + report fire
(`FR2_FIRE_DONE`, copy `/scratch/am16489/RESULTS_fire_208.md`), then region (`FR2_DONE`,
`RESULTS_fire_region_208.md`). No ablations. It stops with `FR2_ABORT` if `/scratch` has
under 25 GB free. These reports overwrite `docs/RESULTS.md` in the cuda2 checkout only; the
70-fire `docs/RESULTS.md` in git stays the main result.

**2026-12-01: remaining scale-up work moved to CIMS `cuda2` (2x RTX 2080 Ti, 251 GB RAM).**
The cloud cluster could not finish the fire spread step (44 restarts in ~42 h) and the GPU
tasks used their 6 attempts; on cuda2 the whole region spread step took ~2 h. This supersedes
the 2026-11-30 plan below: evaluation also runs on cuda2, so nothing is copied back. State:
- region: all 55 runs done on cuda2 (training 2026-11-29/30, JEPA seeds 0-4); backup
  `~/region_runs_backup`.
- fire: all GPU runs done (copied from the cloud cluster); spread models running on cuda2
  (`/scratch/am16489/fire_spread.sh`, log `fire_spread.log`).
- year: 23 of 50 runs done; remaining training + spread, then JEPA seeds 1-4, running on
  cuda2 GPU 0 (`/scratch/am16489/year_chain.sh`, log `year_chain.log`).
- Evaluation needs the JEPA features of every split/seed (deleted after training to save
  space) and the Prithvi features. New opt-in step `jepa_test_features` re-extracts the TEST
  scenes only (~11 min per set instead of ~30). `fr_eval.sh` (GPU 1, log `fr_eval.log`):
  test features, evaluate and ablate for fire + region, as soon as the fire spread step and
  the Prithvi tokens are done. `final_eval.sh` (log `final_eval.log`) waits for
  `YEAR_CHAIN_DONE` and `FR_EVAL_DONE`, then year test features, evaluate + report, ablate,
  JEPA probe and horizons on all splits; it ends with `FINAL_DONE` or `FINAL_ABORT <step>`.
- Evaluation was single-core (~0.6 s per prediction, ~2.5 days for all splits + ablations),
  so evaluate / ablate / horizons now run their predict-index calls in parallel subprocesses:
  `WILDFIRE_PRED_JOBS=8 OMP_NUM_THREADS=3` (`/scratch/am16489/eval_env.sh`), ~5x faster.
  Restarted 2026-12-01 19:00 EST (first attempt's log: `fr_eval.part1.log`).
- cuda2 layout: repo `/scratch/am16489/wildfire-spread-simulation` (`/scratch` ~8 GB free);
  `data/features` -> `/dev/shm/am16489_features` (RAM disk, lost on reboot); tensor caches in
  `/dev/shm/am16489_cache` (59-75 GB per run, so one training run at a time). The CIMS home
  quota is 4 GB: do not put data there.

**2026-11-30: region split runs on CIMS cuda2.** Region training (35 runs) and region JEPA
(15 runs) run on CIMS `cuda2` (2x RTX 2080 Ti; data in
`/scratch/am16489/wildfire-spread-simulation`, tensor cache in `/dev/shm` via
`WILDFIRE_CACHE_DIR`, `ulimit -n 65536`). Their results are to be copied back to
`data/runs/region` here for evaluation (data is never committed). On this cluster the
manifest tasks are now `scale_gpu_fire_region` with `SPLITS=fire` and `scale_gpu_jepa` with
`SPLITS="fire year"`; nothing exists under `data/runs/region` here.
State at 2026-11-30 03:20 UTC: fire learned runs 50/50 complete (only the CPU `spread` step
was left, buffer_tuned at 450/636 test scenes); year 23/50 complete (`fusion_jepa_s1`,
`unet_prithvi_s3` partial). All three GPU tasks used their 6 attempts (A100 jobs were
cancelled by root after 0.5-4.8 h each), so the watchdog no longer resubmits them; evaluate,
ablate, probe and horizons are blocked. GPU used: ~98 of 300 GPU-h.
The remaining fire `spread` step runs on CPU instead (job 47695, `STEPS=spread SPLITS=fire
WILDFIRE_CA_DEVICE=cpu` via `evaluate.sbatch` on `n2c48m24`), as watchdog task
`scale_spread_fire` (watchdog 47696).

**2026-11-29: auto-resubmit on (user).** The three scale-up GPU tasks are back in the
watchdog manifest with their real sbatch args, `max_restarts: 0` (a Slurm requeue is cancelled
and counted as a resubmit; new `watchdog.py` option) and `resubmits: 24` of the 30 cap: at
most 6 attempts each (estimated ~10 GPU-h; it actually used ~23 GPU-h, because jobs ran
up to 4.8 h before being cancelled). Watchdog 46742; first attempt 46750 (fire +
region), 46751 (JEPA), 46752 (year); eval 46753, ablate 46754, probe 46755, horizons 46756.
Current ids: `data/logs/watchdog/tasks.json`. GPU specs and data shape for other machines:
`docs/GPU_REQUIREMENTS.md`.

## Current state (2026-11-28) and resuming elsewhere (e.g. Torch)

As of 2026-11-28 (before the auto-resubmit above): everything up to the scale-up training is done: 70-fire re-run (train,
evaluate, ablate, archive; `docs/RESULTS.md`), explore/review experiments
(`docs/EXPLORE_2026-11.md`, `docs/REVIEW_2026-11-19_JEPA_FUSION.md`), and scale-up physics
(208 fires: merge, splits, predictions).

**Open: scale-up GPU training (208 fires).** On this cloud cluster the 1x A100 jobs are
cancelled by root after 30-50 min, always ~1 s past a :21 or :41 mark (2026-11-25 jobs
43155/43157/43159; 2026-11-28 jobs 45152/45153/45154), so it cannot finish here under the
single-attempt rule. Progress (all checkpointed, resumes exactly):

- fire split: 22 of 25 run dirs complete; `fusion_jepa_s2` and `unet_prithvi` have only
  `checkpoint.pt`; remaining models/seeds not started.
- year split: `pixel_logistic` s0, s1 complete, s2 checkpointed; the rest not started.
- region split: not started.
- JEPA: encoders `jepa`, `jepa_s1`, `jepa_s2` (fire) done; s3, s4 and other splits pending.
- GPU used: about 72 of 300 GPU-h (account `csci_ga_2271-2026fa`).

Remaining steps, in order (same commands as the watchdog manifest
`data/logs/watchdog/tasks.json`, which also has every past job id):

1. Training, from the repo root, with `TRAIN_OVERRIDES=configs/experiment/train_overrides_scale.yaml`
   and `SEEDS="0 1 2 3 4"`:
   - `STEPS="features train spread" SPLITS="fire region"` (GPU)
   - `STEPS="features train spread" SPLITS=year` (GPU)
   - `STEPS=jepa` (GPU)
   Here each was `sbatch --cpus-per-task=12 --mem=80G --time=48:00:00 --export=ALL,... scripts/hpc/train.sbatch`.
2. After all three: `STEPS="evaluate report"` and `STEPS=ablate` via `scripts/hpc/evaluate.sbatch` (CPU).
3. After JEPA: `python scripts/probe_jepa.py --splits fire year region --seeds 0 1 2` (CPU).
4. After evaluate: `STEPS=horizons SEEDS=0` via `scripts/hpc/evaluate.sbatch` (CPU, -> `docs/HORIZONS.md`).

To resume on another cluster: clone the branch, run `scripts/hpc/setup.sh` (needs a new
`scripts/hpc/site.sh` for that cluster's partitions/account; it is git-ignored), then copy
`data/` from `/scratch/am16489/wildfire-spread-simulation/data` (git-ignored, not in this
commit). Needed: `data/scenes`, `data/datasets`, `data/splits`, `data/predictions`,
`data/physics_runs`, `data/features`, `data/models`, `data/runs` (checkpoints). Skip the
`data/runs/*/*/.cache` tensor caches (50-60 GB each, rebuilt on demand), `data/archive`,
`data/raw` and `data/smoke` unless wanted. `scripts/hpc/watchdog.py` and the guard jobs are
specific to this cloud cluster's node reclaims.

Older handoff: `docs/HANDOFF_2026-11-18.md`.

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
  - A100 GPU jobs are submitted with `--requeue` (since 2026-11-22): after a node loss Slurm
    requeues the same job id, so dependents stay linked and training resumes from checkpoints.
    Two A100 jobs in a row were killed at ~27 min (37042, 37237). Keep `--no-requeue` for
    L4, whose failures are boot failures (3 in a row on 2026-11-18/19).
  - training checkpoints every epoch and resumes exactly (`modeling/learned/checkpoint.py`);
    rerun the same job to continue;
  - prediction is resumable per scene; evaluation and report run on CPU
    (`scripts/hpc/evaluate.sbatch`), since learned-model inference is CPU-only;
  - in interactive sessions, run long commands detached (`setsid nohup ... &`) with logs
    under `data/logs/`, and commit often.

## Watchdog (since 2026-11-22)

`scripts/hpc/watchdog.sbatch` (partition `interactive`, 2 CPUs, ~48 CPU-h/day) runs
`scripts/hpc/watchdog.py` every 10 min over `data/logs/watchdog/tasks.json` (one entry per
chain job: sbatch args, workdir, deps). It resubmits jobs that root cancelled, that lost their
node or timed out, and pending jobs stuck on DependencyNeverSatisfied / launch-held; it retries
a real FAILED job once, then blocks its dependents; it never touches jobs you cancelled yourself.
The manifest always holds the current job id of every task (the ids below go stale once it
resubmits). Log: `data/logs/watchdog/wf-watchdog-<id>.out`. It keeps its node ~90% busy and
queues a successor (`afterany`) that takes over if it is killed. Stop: `touch
data/logs/watchdog/STOP`. Restart: `sbatch --partition=interactive scripts/hpc/watchdog.sbatch`
(the explicit partition matters: `site.sh` exports SBATCH_PARTITION). New chain jobs must be
added to the manifest to be watched. Account caps: 300 GPU-h and 6000 CPU-h
(`scontrol show assoc_mgr accounts=csci_ga_2271-2026fa users=$USER flags=assoc`); every
`n2c48m24` job is billed the whole 24-CPU node.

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
   (region at 23 of 50 run dirs, mid region/unet_s3); resumed as 35035 (held), then 35056,
   which lost its node after 56 min (region at 30 of 50). 2026-11-18/19: two L4 boot failures
   (36595, 36610; the A100 queue was ~28 h then), then 37042 (A100) lost its node after 27 min
   (region 31 of 50); 37222 was cancelled by the system before starting (2026-11-20);
   resumed as 39403 (A100, `--requeue`), which never started (1x A100 partition drained);
   moved 2026-11-22 to 39719, GPU 0 of a 2x A100 pair job (see "2x A100 pair jobs" below).
4. 39723 `evaluate.sbatch` STEPS="evaluate report" (CPU, afterok 39719).
5. 39724 `evaluate.sbatch` STEPS="ablate" (CPU, afterok 39719).

Every step is resumable: if a node dies, resubmit the same command (without the
dependency) and later jobs with a new dependency.

## In progress: scaled-up dataset (2020-2024, >= 20k acres, daily scenes), queued 2026-11-18

Code and configs: `data/logs/claude_job/PLAN.md` sections 1-5, committed 2026-11-17 (headless
job 35330; report `data/logs/claude_job/REPORT.md`). 208 fires (70 + 138 new), parts
ca_part00-207, held-out year = 2023-2024, out-of-core training stacks, D4 augmentation via
`TRAIN_OVERRIDES=configs/experiment/train_overrides_scale.yaml`. Smoke build: job 35343.

Downloads: NYU HPC asks for downloads on the DTNs, but none is reachable from this cloud
cluster (dtn/gdtn/dtn-1: no route; dtn.torch: no key login) or from the user's laptop
(2026-11-18), so they run on CPU nodes as before. They may be killed: every task logs
progress to `data/logs/download/<job>_<task>.tsv`, and
`uv run python scripts/hpc/download_progress.py` prints how far a run got (the threshold at the
first kill) and the resubmit command for unfinished tasks.

Downloads: 35515 (+35837 for task 111) built all 208 parts. Parts 117-120 (four eastern New
Mexico 2022 fires) failed with WindowError: the boxes lie east of the GOES-17 CONUS sector.
Fixed in commit 204d588 (the goes_fire layer is recorded as missing, not a scene failure) and
rebuilt by 36417; `check_dataset.py` now passes (all parts complete).

Chain v7 (ids also in `data/logs/rerun70_jobs.txt`), each afterok on the previous step:

1. 39725 `check_dataset.py && archive_experiment.sh 70fires` (afterok on the 70-fire 39723/39724).
2. 39726 `physics.sbatch`: merge, splits, predictions.
3. 39727 pair job: train (`features train spread`) on GPU 0 and JEPA on GPU 1, seeds 0-4, scale
   overrides (was 39408/39409).
4. 39728 evaluate + report, 39729 ablate, 39730 JEPA probe (CPU).

Exploration (worktree `/scratch/am16489/wildfire-explore`, branch
`feature/explore-trajectory-calibration`, local commits; report in its
`data/logs/claude_job/REPORT.md`, results `docs/EXPLORE_2026-11.md`): GPU run of `unet_traj` /
`fusion_traj` (was 39413; now 39719 GPU 1, followed there by `ours_ca_v2`), then CPU
evaluation 39731 (fire) / 39732 (year).

Review experiments (`docs/REVIEW_2026-11-19_JEPA_FUSION.md`, merged from `main` 2026-11-22),
run in the explore worktree (fast-forwarded to `main`) on its 70-fire data so the scale-up
chain's archive/rebuild of the main checkout's data cannot interfere. Submitted with
`SPLITS="fire year" GPU_PARTITION=c12m85-a100-1 bash scripts/hpc/submit_review_jobs.sh`
(ids in the worktree's `data/logs/review_jobs.txt`; est. 8-12 GPU-h):
train `unet_spread fusion_spread fusion_gated fusion_gated_spread` x seeds 0-4 on pair job
39720 (fire GPU 0, year GPU 1); `ours_ca_v2` on 39719 GPU 1 after the traj runs; temporal
JEPA, seeds 0-2, on pair job 39721 (fire GPU 0, year GPU 1); then 39733 ensemble + evaluate
and 39734 ablate (incl. weather), CPU. (First submitted as 39526-39532 on the 1x A100
partition; never started.) Afterwards:
`python scripts/make_explore.py` in the worktree. Region split not included (its 70-fire
training is 39719 in the main checkout).

### 2x A100 pair jobs (since 2026-11-22)

On 2026-11-22 the 1x A100 partition was drained (43 nodes "finishing", 1 job running, 82
waiting; our jobs had waited 10-14 h) and so were most L4 nodes. `c24m170-a100-2` had idle
nodes but only accepts whole nodes (`--gres=gpu:2` is required, both GPUs are billed).
`scripts/hpc/gpu_pair.sbatch` runs two `train.sbatch` workloads side by side, one per GPU,
from env files in `data/logs/pair/` (`a.env+b.env` runs them in sequence on one GPU). Logs:
`data/logs/slurm/wf-pair-<name>-<id>-gpu<N>.out`. Users cannot `scontrol update` the partition
or dependencies of pending jobs here, so moving jobs means resubmitting the whole downstream
chain (ids in `data/logs/pair/ids.txt`). Started at once: 39719 (70-fire train | traj +
ca_v2), 39720 (review train fire | year), 39721 (temporal JEPA fire | year).

**Outcome:** root cancelled all three pair jobs (`CANCELLED by 0` at 15:21 and 17:21, node
reclaim; `--requeue` does not apply to a root cancel), and Slurm then dropped every dependent.
Saved: region 33/50, temporal JEPA year complete, fire 3 pretrains + 4/6 downstream, traj 7/40,
review train 6/40. By 23:30 the 1x A100 partition had capacity again.

**Chain v8 (2026-11-22 23:35, 1x A100 `--requeue`, ids also in `data/logs/pair/ids.txt`),
supersedes every id above:** main: 70-fire train 40134 -> evaluate 40135 / ablate 40136 ->
archive 40137 -> physics 40138 -> scale train 40139 / JEPA 40140 -> evaluate 40141 / ablate 40142
/ probe 40143. Explore worktree: traj 40144 -> xeval 40149 / 40150; ours_ca_v2 40145; review
train 40146 (fire) / 40147 (year); temporal JEPA fire 40148 (year needs nothing); review
evaluate 40151, ablate 40152.

If a job fails or loses its node, the later ones go DependencyNeverSatisfied: resubmit the
failed step (exact submit lines: `sacct -j <id> -X -o SubmitLine%2000`), then the later steps
with the new dependency.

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
