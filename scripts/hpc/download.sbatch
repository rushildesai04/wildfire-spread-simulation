#!/usr/bin/env bash
# Build the experiment scenes (all provider downloads). CPU only; network-bound.
#
# As an array, one fire per task (part configs from scripts/hpc/make_parts.py):
#   sbatch --array=0-24%5 scripts/hpc/download.sbatch
# Without --array, every part is built in sequence in one job:
#   sbatch --time=24:00:00 scripts/hpc/download.sbatch
#
# Resumable: re-submitting skips scenes already built and retries failed ones.
# %5 caps concurrent tasks to stay polite to FIRMS / LANDFIRE LFPS rate limits.
#SBATCH --job-name=wf-download
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=data/logs/slurm/%x-%A_%a.out

cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/hpc/env.sh

if [ -z "${FIRMS_MAP_KEY:-}" ] || [ -z "${LANDFIRE_EMAIL:-}" ]; then
    echo "error: FIRMS_MAP_KEY and LANDFIRE_EMAIL must be set in .env" >&2
    exit 1
fi

if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
    configs=("$(printf 'data/logs/parts/ca_part%02d.yaml' "$SLURM_ARRAY_TASK_ID")")
else
    configs=(data/logs/parts/ca_part*.yaml)
fi

for cfg in "${configs[@]}"; do
    [ -f "$cfg" ] || { echo "error: $cfg missing; run scripts/hpc/make_parts.py" >&2; exit 1; }
    echo "[download] $cfg"
    python -m wildfire.data --data-dir "$DATA" build-dataset --config "$cfg"
done
