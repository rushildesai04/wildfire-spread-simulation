# Sourced by every scripts/hpc job and helper. Run from the repo root (sbatch jobs cd to
# $SLURM_SUBMIT_DIR, so submit from the repo root).
set -euo pipefail

if [ ! -f pyproject.toml ] || [ ! -d src/wildfire ]; then
    echo "error: run from the repo root (got $PWD)" >&2
    exit 1
fi
REPO="$PWD"
export REPO

# shellcheck disable=SC1091
[ -f scripts/hpc/site.sh ] && source scripts/hpc/site.sh

if [ -n "${HPC_MODULES:-}" ] && command -v module >/dev/null 2>&1; then
    # shellcheck disable=SC2086
    module load ${HPC_MODULES}
fi

export PATH="$HOME/.local/bin:$PATH"  # default uv install location
export UV_CACHE_DIR="${UV_CACHE_DIR:-${SCRATCH:-/scratch/$USER}/.cache/uv}"
export HF_HOME="${HF_HOME:-${SCRATCH:-/scratch/$USER}/.cache/huggingface}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

# Data root: always <repo>/data. scripts/run_experiment.py and the physics configs
# (workdir: ../data/physics_runs) assume it, so keep the repo itself on scratch.
unset WILDFIRE_DATA_DIR
DATA="$REPO/data"
export DATA

if [ -f .env ]; then
    set -a
    # shellcheck disable=SC1091
    source ./.env  # ./ : in POSIX sh (sbatch --wrap) a bare name is only searched on PATH
    set +a
fi

if [ -f .venv/bin/activate ]; then
    # shellcheck disable=SC1091
    source .venv/bin/activate
fi

echo "[env] host=$(hostname) repo=$REPO job=${SLURM_JOB_ID:-none} task=${SLURM_ARRAY_TASK_ID:-none}"
