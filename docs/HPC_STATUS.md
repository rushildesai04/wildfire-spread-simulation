# HPC run status and next steps

Last updated 2026-10-29. Update this file as steps complete.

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
3. Submitted 2026-10-29: downloads `sbatch --array=0-24%5 scripts/hpc/download.sbatch`
   (job 14794) and simulator build `sbatch scripts/hpc/simulators.sbatch` (job 14795).

## Next steps

1. Check jobs 14794 / 14795 started cleanly:
   `tail -n 30 data/logs/slurm/wf-download-14794_0.out` and
   `tail -n 30 data/logs/slurm/wf-simulators-14795.out`.
   - Connection errors: compute nodes lack internet; cancel and run
     `bash scripts/hpc/download.sbatch` in tmux on the login node.
   - `mpifort not on PATH`: fix `HPC_MODULES` in `site.sh`, resubmit simulators.
2. When downloads finish: `python scripts/hpc/check_dataset.py`; resubmit failed task ids
   (`sbatch --array=3,17 scripts/hpc/download.sbatch`) until all 25 parts are complete
   (expected 125 scenes, as in `docs/RESULTS.md`).
3. Simulator log must end with the `pytest -m simulator` tests passing.
4. `sbatch scripts/hpc/physics.sbatch` (merge, splits, baselines, pyretechnics on all
   scenes, ELMFIRE/FARSITE on test scenes).
5. `sbatch --partition=g2-standard-12 --dependency=afterok:<physics_jobid> scripts/hpc/train.sbatch`
   (Prithvi features, 5 learned models x 2 splits, evaluation, report).
6. Compare `git diff docs/RESULTS.md` with the committed results (Mac/MPS run at `db9eb90`).
   GPU runs are not bitwise reproducible; for final numbers set `device: cpu` in
   `configs/experiment/train_*.yaml`.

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
