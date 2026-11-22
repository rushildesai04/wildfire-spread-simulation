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
#
# Progress log (one TSV per task, so concurrent tasks never append to one NFS file):
# data/logs/download/<jobid>_<task>.tsv, a row every LOG_EVERY s (default 60) plus start/end and
# any SIGTERM (Slurm or an admin kill). Columns: utc, job, task, part, event, elapsed_s,
# scenes_ok, scenes_total, net_read_mb, disk_write_mb, node. net_read_mb is the builder's rchar
# (socket + file reads), disk_write_mb its wchar. Summarise with
# `uv run python scripts/hpc/download_progress.py` to see how far a killed run got.
#SBATCH --job-name=wf-download
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=data/logs/slurm/%x-%A_%a.out
#SBATCH --requeue  # course rule (cloud bursting): nodes are reclaimed; every step resumes
#SBATCH --open-mode=append  # a requeued run appends to its log instead of truncating it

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

LOG_DIR=data/logs/download
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local}}_${SLURM_ARRAY_TASK_ID:-all}.tsv"
T0=$(date +%s)
PID=""
PART=""
worst=0

log_row() {  # event [pid]
    local rc=0 wc=0 ok=0 tot=0 idx
    if [ -n "${2:-}" ] && [ -r "/proc/$2/io" ]; then
        rc=$(awk '/^rchar/ {print $2}' "/proc/$2/io")
        wc=$(awk '/^wchar/ {print $2}' "/proc/$2/io")
    fi
    idx="$DATA/datasets/$PART/index.jsonl"
    if [ -n "$PART" ] && [ -f "$idx" ]; then
        tot=$(wc -l < "$idx")
        ok=$(grep -c '"status":"ok"' "$idx" || true)
    fi
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$(date -u +%FT%TZ)" "${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-}}" "${SLURM_ARRAY_TASK_ID:-}" \
        "$PART" "$1" "$(( $(date +%s) - T0 ))" "$ok" "$tot" \
        "$(( rc / 1048576 ))" "$(( wc / 1048576 ))" "$(hostname -s)" >> "$LOG"
}
trap 'log_row sigterm "$PID"; [ -n "$PID" ] && kill "$PID" 2>/dev/null; exit 143' TERM

for cfg in "${configs[@]}"; do
    [ -f "$cfg" ] || { echo "error: $cfg missing; run scripts/hpc/make_parts.py" >&2; exit 1; }
    echo "[download] $cfg"
    PART=$(basename "$cfg" .yaml)
    python -m wildfire.data --data-dir "$DATA" build-dataset --config "$cfg" &
    PID=$!
    log_row start "$PID"
    while kill -0 "$PID" 2>/dev/null; do
        sleep "${LOG_EVERY:-60}" & wait $!
        kill -0 "$PID" 2>/dev/null && log_row progress "$PID"
    done
    wait "$PID"
    status=$?
    log_row "end_rc$status"
    PID=""
    [ "$status" -ne 0 ] && worst=$status
done
exit "$worst"
