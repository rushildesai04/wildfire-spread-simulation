# Running the experiment on a Slurm cluster (NYU HPC)

All commands run from the repo root in a login shell (Open OnDemand: Clusters > shell access).
Jobs write logs to `data/logs/slurm/`.

| Script | Where | What |
|---|---|---|
| `setup.sh` | login node | uv env, offline tests, Prithvi weights, per-fire part configs |
| `smoke.sh` | anywhere | offline end-to-end check on the synthetic fixtures (seconds) |
| `download.sbatch` | CPU array | builds the 125 scenes, one fire per task (resumable) |
| `check_dataset.py` | login node | ok / failed scenes per part |
| `simulators.sbatch` | CPU | builds pyretechnics, ELMFIRE, FARSITE; `pytest -m simulator` |
| `physics.sbatch` | CPU | merge, splits, baselines + physics predictions (resumable) |
| `train.sbatch` | 1 GPU | Prithvi features, train all learned models, evaluate, `docs/RESULTS.md` |

## Steps

1. Clone onto scratch (the data root is always `<repo>/data`):
   ```bash
   cd /scratch/$USER && git clone <repo-url> wildfire-spread-simulation
   cd wildfire-spread-simulation && git checkout representationLearning
   ```
2. Site settings and keys:
   ```bash
   cp scripts/hpc/site.example.sh scripts/hpc/site.sh   # set SBATCH_ACCOUNT, HPC_MODULES
   cp .env.example .env                                 # set FIRMS_MAP_KEY, LANDFIRE_EMAIL
   source scripts/hpc/site.sh
   ```
3. `bash scripts/hpc/setup.sh`, then `bash scripts/hpc/smoke.sh`.
4. Downloads: `sbatch --array=0-24%5 scripts/hpc/download.sbatch`. When done,
   `python scripts/hpc/check_dataset.py`; re-submit the failed task ids
   (`--array=3,17`) to retry.
5. Simulators (can run alongside step 4): `sbatch scripts/hpc/simulators.sbatch`.
6. After 4 and 5: `sbatch scripts/hpc/physics.sbatch`.
7. After 6: `sbatch scripts/hpc/train.sbatch`. Check `git diff docs/RESULTS.md`.

Chain 6 and 7 with `--dependency=afterok:<jobid>` if you prefer.

## Notes

- Compute nodes need outbound internet for steps 4 and 5. If they have none, run the same
  commands on a login / data-transfer node: `bash scripts/hpc/download.sbatch` builds every
  part in sequence.
- Training configs use `device: auto` (cuda > mps > cpu). GPU runs are not bitwise
  reproducible; for final numbers set `device: cpu` in `configs/experiment/train_*.yaml`.
- Every step is resumable; delete `data/runs/<split>/<model>/` to retrain one model.

## Scaled-up dataset (2020-2024, >= 20k acres, daily scenes)

- Fire configs: `configs/experiment_{ca,west}_202[01].yaml` (the original 70 fires),
  `experiment_small_202[01].yaml` and `experiment_all_202[234].yaml` (138 more, written by
  `python scripts/make_fire_configs.py`). 2023/2024 fires use
  `configs/experiment_template_{2023,2024}.yaml` (GOES-18, LANDFIRE LF2022/LF2023).
- `python scripts/hpc/make_parts.py` writes 208 parts (ca_part00-207), each with its own
  template; the first 70 keep their numbers (checked against built part indexes), so the
  daily rebuild only adds the new reference times.
- Train with `TRAIN_OVERRIDES=configs/experiment/train_overrides_scale.yaml` (1024 patches per
  epoch, D4 augmentation). Training and JEPA keep scene stacks out of core
  (`<run_dir>/.cache`, memmaps, deleted after the run). `WILDFIRE_CACHE_DIR=/path` moves
  them to a per-run subdirectory of another disk (e.g. local scratch, data on NFS).
