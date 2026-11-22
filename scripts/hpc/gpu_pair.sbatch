#!/usr/bin/env bash
# Two train.sbatch workloads side by side on one 2x A100 node (c24m170-a100-2), one per GPU.
# That partition only hands out whole nodes (--gres=gpu:2 is required), so both GPUs are billed
# whether or not they are used; pairing makes the second GPU do useful work. Used when the
# 1x A100 partition is drained (2026-11-22).
#
#   sbatch --partition=c24m170-a100-2 --job-name=wf-pair-x scripts/hpc/gpu_pair.sbatch \
#       data/logs/pair/x_gpu0.env data/logs/pair/x_gpu1a.env+data/logs/pair/x_gpu1b.env
#
# One argument per GPU (at most 2). "a.env+b.env" runs a then b on the same GPU. Each env file
# holds the variables train.sbatch reads (STEPS, SEEDS, SPLITS, WITH, EXTRA_ARGS,
# TRAIN_OVERRIDES) plus WORKDIR, the repo checkout or worktree to run in. Each workload logs to
# data/logs/slurm/<job name>-<job id>-gpu<N>.out under the submit dir. Every step resumes, so
# --requeue is safe. Exit status is non-zero if any workload fails.
#SBATCH --job-name=wf-pair
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G  # c24m170 nodes have 170 GB
#SBATCH --time=14:00:00
#SBATCH --output=data/logs/slurm/%x-%j.out
#SBATCH --requeue
#SBATCH --open-mode=append

set -u
SUBMIT="${SLURM_SUBMIT_DIR:-$PWD}"
if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
    echo "usage: gpu_pair.sbatch <gpu0 envs> [<gpu1 envs>]" >&2
    exit 2
fi

run_one() {  # gpu, env file
    local gpu="$1" envf="$2"
    (
        set -a
        # shellcheck disable=SC1090
        source "$envf"
        set +a
        export CUDA_VISIBLE_DEVICES="$gpu" SLURM_SUBMIT_DIR="$WORKDIR" SLURM_CPUS_PER_TASK=12
        echo "[pair] $(date -u +%FT%TZ) gpu=$gpu env=$envf workdir=$WORKDIR"
        bash "$WORKDIR/scripts/hpc/train.sbatch"
    )
}

pids=()
gpu=0
for spec in "$@"; do
    log="$SUBMIT/data/logs/slurm/${SLURM_JOB_NAME:-pair}-${SLURM_JOB_ID:-0}-gpu${gpu}.out"
    (
        rc=0
        IFS='+' read -r -a envs <<<"$spec"
        for e in "${envs[@]}"; do
            run_one "$gpu" "$(realpath -e "$SUBMIT/$e" 2>/dev/null || realpath -e "$e")" || rc=1
        done
        exit "$rc"
    ) >>"$log" 2>&1 &
    pids+=("$!")
    echo "[pair] gpu$gpu: $spec -> $log (pid $!)"
    gpu=$((gpu + 1))
done

rc=0
for p in "${pids[@]}"; do
    wait "$p" || rc=1
done
echo "[pair] done rc=$rc"
exit "$rc"
