#!/usr/bin/env bash
# Build pyretechnics, ELMFIRE and FARSITE, then run their contract tests. CPU only.
# Needs internet (git clone, pip) and the HPC_MODULES from site.sh (gcc/gfortran, OpenMPI).
# Built in a job, not on the login node, because ELMFIRE compiles with -march=native for the
# node type that will run it.
#
#   sbatch scripts/hpc/simulators.sbatch
#SBATCH --job-name=wf-simulators
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=data/logs/slurm/%x-%j.out
#SBATCH --requeue  # course rule (cloud bursting): nodes are reclaimed; every step resumes
#SBATCH --open-mode=append  # a requeued run appends to its log instead of truncating it

cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/hpc/env.sh

if [ "${HPC_PRIVATE_MPI:-0}" = "1" ]; then
    bash scripts/hpc/build_openmpi.sh
    export PATH="$REPO/simulators/elmfire/build/openmpi/bin:$PATH"
fi

for tool in mpifort g++ make git; do
    command -v "$tool" >/dev/null 2>&1 || {
        echo "error: $tool not on PATH; set HPC_MODULES in scripts/hpc/site.sh" >&2
        exit 1
    }
done

bash simulators/pyretechnics/install.sh
bash simulators/elmfire/install.sh
bash simulators/farsite/install.sh
pytest -m simulator -q
