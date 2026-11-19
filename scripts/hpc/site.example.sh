# Cluster-specific settings for scripts/hpc. Copy to scripts/hpc/site.sh (git-ignored),
# edit, and `source scripts/hpc/site.sh` in the login shell before any `sbatch`.
#
# sbatch reads SBATCH_* input environment variables as defaults for the matching options,
# so the job scripts stay cluster-neutral.

# Slurm account (NYU Torch requires one; list yours with `sacctmgr show assoc user=$USER`).
export SBATCH_ACCOUNT=""
# Required on the NYU cloud-burst cluster (CPU, e.g. n2c48m24); pass the GPU partition
# (e.g. g2-standard-12) on the command line for train.sbatch.
# export SBATCH_PARTITION=""

# Environment modules loaded by every job (find names with `module avail gcc openmpi`).
# Needed for building and running ELMFIRE (mpifort + MPI runtime) and FARSITE (g++, make).
# If the system OpenMPI cannot start ("opal_pmix_base_select failed"), set HPC_PRIVATE_MPI=1 and
# leave HPC_MODULES free of MPI; simulators.sbatch then builds its own (scripts/hpc/build_openmpi.sh).
# export HPC_PRIVATE_MPI=1
export HPC_MODULES=""

# Large caches go to scratch, not $HOME.
export UV_CACHE_DIR="${SCRATCH:-/scratch/$USER}/.cache/uv"
export HF_HOME="${SCRATCH:-/scratch/$USER}/.cache/huggingface"

# OOD interactive sessions export SLURM_GET_USER_ENV=1; sbatch passes it to every job, and the
# node then times out loading the login environment ("user env retrieval failed requeued
# held"). Jobs set up their own environment via env.sh, so never inherit it.
unset SLURM_GET_USER_ENV
