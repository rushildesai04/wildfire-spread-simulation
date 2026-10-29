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
