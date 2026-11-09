# CLAUDE.md

Research code for a multimodal wildfire spread project (NYU CV, Fall 2026). Scope and research
questions: `docs/Wildfire_Multimodal_Computer_Vision_Project_Proposal_v3.pdf`; gap analysis:
`docs/NEXT_STEPS.md`; current HPC run state and next steps: `docs/HPC_STATUS.md` (read it
first when resuming work on the cluster).

## Layout

- `src/wildfire/core` (scene, grid, temporal rules), `data` (providers, ingest, datasets),
  `modeling` (baselines, physics adapter, learned models in `modeling/learned/`),
  `evaluation` (metrics, splits, reports). `data`, `modeling`, `evaluation` depend only on
  `core`; `tests/unit/test_package_boundaries.py` enforces it.
- `scripts/run_experiment.py`: resumable experiment driver (merge, split, predict, features,
  train, evaluate, report -> `docs/RESULTS.md`).
- `scripts/hpc/`: Slurm jobs and helpers; runbook in `scripts/hpc/README.md`.
- `src/wildfire/modeling/spread/`: train-fitted deterministic spread baselines (engineered
  fire-relative features, logistic, wind-stretched buffer); `fit-spread` CLI.
- `web/demo/` + `scripts/build_demo.py`: static interactive map demo built from experiment
  artifacts into `data/demo/` (serve with `python -m http.server -d data/demo`).
- `docs/REVIEW_2026-11-09.md`: adversarial review findings and their status.
- `configs/experiment/`: tensor specs and TrainConfigs used by the experiment.

## Rules

- Leakage is a hard error: never split scenes/pixels of one fire across train and test;
  normalisation and PCA are fitted on fit scenes only; models only see `scene.inputs()`.
- Data root is always `<repo>/data` (git-ignored). Do not commit data, weights, `.env`, or
  `scripts/hpc/site.sh`.
- Checks before committing: `pytest` (offline), `ruff check src tests scripts`,
  `ruff format --check src tests scripts`, `mypy`.
- On the cluster: heavy work goes through `sbatch` (see `scripts/hpc/README.md`), never on
  the login/interactive node. Run `source scripts/hpc/site.sh` in each new shell.
