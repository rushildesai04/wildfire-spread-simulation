#!/usr/bin/env bash
# Prithvi features, training of every learned model on both splits, the spread baselines and
# ours_ca (fit-spread), evaluation and the report (overwrites docs/RESULTS.md; review with
# git diff). One GPU. Runs offline: the Prithvi weights were downloaded by scripts/hpc/setup.sh.
# Resumable: finished runs (run.json present) are skipped.
#
#   sbatch scripts/hpc/train.sbatch
#   sbatch --export=ALL,STEPS="train spread evaluate report" scripts/hpc/train.sbatch
#   sbatch --export=ALL,STEPS="train evaluate report",SEEDS="0 1 2 3 4" scripts/hpc/train.sbatch
# TRAIN_OVERRIDES=<yaml> applies TrainConfig fields to every learned run (train, jepa), e.g.
#   sbatch --export=ALL,STEPS="train",TRAIN_OVERRIDES=configs/experiment/train_overrides_scale.yaml ...
# Opt-in (docs/EXPLORE_2026-11.md): SPLITS="fire year" restricts the splits, WITH="unet_traj
# fusion_traj" adds opt-in models (run_experiment.py --with-models), e.g.
#   sbatch --export=ALL,STEPS="train",SEEDS="0 1 2 3 4",SPLITS="fire year",WITH="unet_traj fusion_traj" ...
# EXTRA_ARGS passes further run_experiment.py flags (review 2026-11-19), e.g.
#   EXTRA_ARGS="--jepa-variant temporal" or EXTRA_ARGS="--ablate-weather"
#SBATCH --job-name=wf-train
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=44G  # g2-standard-12 nodes have 47 GB
#SBATCH --time=06:00:00
#SBATCH --output=data/logs/slurm/%x-%j.out
#SBATCH --requeue  # course rule (cloud bursting): nodes are reclaimed; every step resumes
#SBATCH --open-mode=append  # a requeued run appends to its log instead of truncating it

cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/hpc/env.sh
export HF_HUB_OFFLINE=1

nvidia-smi || true
# shellcheck disable=SC2086
python scripts/run_experiment.py --steps ${STEPS:-features train spread evaluate report} \
  --seeds ${SEEDS:-0} ${TRAIN_OVERRIDES:+--train-overrides "$TRAIN_OVERRIDES"} \
  ${SPLITS:+--splits $SPLITS} ${WITH:+--with-models $WITH} ${EXTRA_ARGS:-}
