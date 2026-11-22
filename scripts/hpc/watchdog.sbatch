#!/usr/bin/env bash
# Self-renewing chain watchdog (scripts/hpc/watchdog.py) on a small CPU node.
#
#   sbatch --partition=interactive scripts/hpc/watchdog.sbatch                  # manifest data/logs/watchdog/tasks.json
#   touch data/logs/watchdog/STOP                           # stop it (and its successor)
#
# - Keeps the node busy (~90% of its CPUs, numpy matmuls at nice 19) so it does not look idle;
#   the watchdog runs at normal priority in the remaining headroom. Node reclaims on this
#   cluster have also hit busy nodes, so this lowers the odds but is no guarantee; hence:
# - On start it submits a successor with --dependency=afterany:<this job>. If this job is
#   cancelled by root, loses its node or hits its time limit, the successor starts and takes
#   over (and submits its own successor). When the watchdog ends normally (STOP file, or every
#   task finished) the successor is cancelled.
# - Only one watchdog runs at a time: a new one exits if another wf-watchdog job is running.
# Partition `interactive` (2 CPUs) on purpose: every n2c48m24 job is billed 24 CPUs (the whole
# node), which would cost ~576 CPU-h/day against the account's 6000 CPU-h cap; this is ~48.
#SBATCH --job-name=wf-watchdog
#SBATCH --partition=interactive
#SBATCH --cpus-per-task=2
#SBATCH --mem=1G
#SBATCH --time=24:00:00
#SBATCH --output=data/logs/watchdog/%x-%j.out
#SBATCH --open-mode=append
#SBATCH --no-requeue

cd "${SLURM_SUBMIT_DIR:-.}"
WD=data/logs/watchdog
MANIFEST="${WATCHDOG_MANIFEST:-$WD/tasks.json}"
STOP="$WD/STOP"
INTERVAL="${WATCHDOG_INTERVAL:-600}"
LOAD="${WATCHDOG_LOAD:-0.9}"
PY=.venv/bin/python
unset SLURM_GET_USER_ENV
# shellcheck disable=SC1091
[ -f scripts/hpc/site.sh ] && source scripts/hpc/site.sh

echo "[watchdog] $(date -u +%FT%TZ) job=$SLURM_JOB_ID host=$(hostname) manifest=$MANIFEST"
if [ -e "$STOP" ]; then
    echo "[watchdog] $STOP present; not starting"
    exit 0
fi
others=$(squeue -h -u "$USER" -n wf-watchdog -t RUNNING -o %i | grep -vx "$SLURM_JOB_ID" || true)
if [ -n "$others" ]; then
    echo "[watchdog] another watchdog is running ($others); exiting"
    exit 0
fi

# successor: takes over if this job dies for any reason
# (explicit partition: site.sh exports SBATCH_PARTITION, which overrides #SBATCH lines)
succ=$(sbatch --parsable --partition="${WATCHDOG_PARTITION:-interactive}" \
    --dependency=afterany:"$SLURM_JOB_ID" scripts/hpc/watchdog.sbatch)
echo "[watchdog] successor $succ (afterany:$SLURM_JOB_ID)"

# CPU load: one worker per CPU, each busy LOAD of every second
ncpu="${SLURM_CPUS_PER_TASK:-2}"
burners=()
for _ in $(seq "$ncpu"); do
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 19 "$PY" -c "
import time, numpy as np
a = np.random.rand(160, 160)
while True:
    t0 = time.monotonic()
    while time.monotonic() - t0 < $LOAD:
        a = (a @ a); a /= np.abs(a).max() + 1e-9
    time.sleep(max(0.0, 1.0 - $LOAD))
" &
    burners+=("$!")
done
echo "[watchdog] load: $ncpu worker(s) at ${LOAD} duty (pids ${burners[*]})"
trap 'kill "${burners[@]}" 2>/dev/null' EXIT

"$PY" scripts/hpc/watchdog.py "$MANIFEST" --interval "$INTERVAL" --stop-file "$STOP"
rc=$?
echo "[watchdog] $(date -u +%FT%TZ) watchdog exited rc=$rc; cancelling successor $succ"
scancel "$succ"
exit "$rc"
