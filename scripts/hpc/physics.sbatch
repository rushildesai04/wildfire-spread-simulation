#!/usr/bin/env bash
# Merge the downloaded parts, make the held-out fire / year splits, and run the baselines and
# physics simulators (pyretechnics on every scene; ELMFIRE and FARSITE on test scenes). CPU.
# Resumable: predictions already on disk are skipped.
#
#   sbatch scripts/hpc/physics.sbatch
#SBATCH --job-name=wf-physics
#SBATCH --cpus-per-task=4
#SBATCH --mem=22G  # n2c48m24 nodes have 23.5 GB
#SBATCH --time=24:00:00
#SBATCH --output=data/logs/slurm/%x-%j.out
#SBATCH --requeue  # course rule (cloud bursting): nodes are reclaimed; every step resumes
#SBATCH --open-mode=append  # a requeued run appends to its log instead of truncating it

cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/hpc/env.sh

python scripts/hpc/check_dataset.py || echo "[physics] WARNING: some parts incomplete; merging what exists"
python scripts/run_experiment.py --steps merge split predict
