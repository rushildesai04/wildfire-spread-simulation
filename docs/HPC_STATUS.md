# HPC run status and next steps

Last updated 2026-11-11. Update this file as steps complete.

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
  `feature/hpc-slurm-pipeline`, remote via the `github-me` SSH alias.

## Done

1. `scripts/hpc/setup.sh` (uv env, offline tests, Prithvi weights, 25 part configs).
2. `scripts/hpc/smoke.sh` passed on the cluster.
3. Downloads complete: 125 scenes from 25 fires.
4. Simulators built (job 27811). System OpenMPI failed (`opal_pmix_base_select failed`);
   `HPC_PRIVATE_MPI=1` builds a private OpenMPI via `scripts/hpc/build_openmpi.sh`.
5. Physics (job 27842, 1 h 06 min, 2026-11-10): merge, splits (held-out fire 70/40,
   held-out year 40/50 scenes), persistence, pyretechnics on all scenes, ELMFIRE and FARSITE
   on all 75 test scenes, zero failures. Peak memory about 350 MB.

## GPU node boot failures

- `g2-standard-12` nodes often never boot: Slurm requeues the job or cancels it as root on
  a 10-minute clock, and the waiting time is still recorded in accounting. Training jobs
  27843, 28092 and 28157 all died this way on 2026-11-10 (about 1.7 GPU h, no work done).
- Log them with `bash scripts/hpc/boot_failures.sh` (reads `sacct` only; appends to
  `data/logs/slurm/boot_failures.tsv`). Resubmit by hand; no auto-resubmit. If it persists,
  send the TSV to NYU HPC support.

## Next steps

1. Training: `sbatch --partition=g2-standard-12 scripts/hpc/train.sbatch` (Prithvi
   features, 5 learned models x 2 splits, spread baselines, `ours_ca`, evaluation, report).
   Resubmitted 2026-11-11 as job 28474.
2. Compare `git diff docs/RESULTS.md` with the committed results (Mac/MPS run at `db9eb90`).
   GPU runs are not bitwise reproducible; for final numbers set `device: cpu` in
   `configs/experiment/train_*.yaml`.
3. JEPA: pretrain with `configs/experiment/jepa.yaml` (per-modality loss balance by default,
   `loss_balance: token` for the old behaviour), then `train_unet_jepa.yaml`; about 1 GPU h.
   Add `unet_jepa` to the report.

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
