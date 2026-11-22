#!/usr/bin/env bash
# Evaluation and report on a CPU node: learned-model inference runs on CPU (model.py), so a
# GPU would sit idle. Resumable: existing predictions are skipped.
#
#   sbatch scripts/hpc/evaluate.sbatch
#   sbatch --export=ALL,SEEDS="0 1 2 3 4" scripts/hpc/evaluate.sbatch
#SBATCH --job-name=wf-eval
#SBATCH --cpus-per-task=8
#SBATCH --mem=22G  # n2c48m24 nodes have 23.5 GB
#SBATCH --time=06:00:00
#SBATCH --output=data/logs/slurm/%x-%j.out
#SBATCH --requeue  # course rule (cloud bursting): nodes are reclaimed; every step resumes
#SBATCH --open-mode=append  # a requeued run appends to its log instead of truncating it

cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/hpc/env.sh
export HF_HUB_OFFLINE=1

# shellcheck disable=SC2086
# opt-in (review 2026-11-19): SPLITS, WITH (--with-models), EXTRA_ARGS (e.g. --ablate-weather)
# shellcheck disable=SC2086
python scripts/run_experiment.py --steps ${STEPS:-evaluate report} --seeds ${SEEDS:-0} \
  ${SPLITS:+--splits $SPLITS} ${WITH:+--with-models $WITH} ${EXTRA_ARGS:-}
