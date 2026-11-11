#!/usr/bin/env bash
# Report job attempts that died while their cloud node was booting. Read-only (sacct/sinfo).
#
# On this cloud-burst cluster a node that never registers is cancelled by Slurm itself
# ("CANCELLED by 0", root) or the job is REQUEUED onto a new node; either way the attempt is
# billed for the time it waited. The controller logs (/opt/slurm/log) are not readable by
# users, so this uses accounting, which keeps every attempt (sacct -D), and appends the
# failures to data/logs/slurm/boot_failures.tsv for a report to HPC support.
#
# Only this project's account (SBATCH_ACCOUNT from site.sh) and only batch jobs: Open OnDemand
# Jupyter sessions also end as "CANCELLED by 0" when their time is up, which is not a failure.
#
#   source scripts/hpc/site.sh && bash scripts/hpc/boot_failures.sh [since=2026-10-01]
set -euo pipefail

SINCE="${1:-2026-10-01}"
ACCOUNT=()
if [ -n "${SBATCH_ACCOUNT:-}" ]; then ACCOUNT=(-A "$SBATCH_ACCOUNT"); fi
OUT="data/logs/slurm/boot_failures.tsv"
mkdir -p "$(dirname "$OUT")"
[ -f "$OUT" ] || printf 'job\tname\tpartition\tstate\tsubmit\tstart\tend\twaited\tnode\tgpus\n' >"$OUT"

# One line per attempt; requeued attempts appear as REQUEUED rows of the same job id.
rows="$(sacct -D -X -u "$USER" "${ACCOUNT[@]}" -S "$SINCE" -n -P \
    --format=JobID,JobName,Partition,State,Submit,Start,End,Elapsed,NodeList,AllocTRES |
    awk -F'|' -v OFS='\t' '$4 ~ /^(CANCELLED by 0|REQUEUED|NODE_FAIL)$/ && $2 != "ood-jupyter" {
        gpus = 0; if (match($10, /gres\/gpu=[0-9]+/)) gpus = substr($10, RSTART + 9, RLENGTH - 9)
        print $1, $2, $3, $4, $5, $6, $7, $8, $9, gpus }')"

if [ -z "$rows" ]; then
    echo "no boot failures since $SINCE"
    exit 0
fi
# Append attempts not logged yet (same job id + start time).
while IFS=$'\t' read -r job name part state submit start rest; do
    grep -qP "^${job}\t[^\t]*\t[^\t]*\t[^\t]*\t[^\t]*\t${start}\t" "$OUT" ||
        printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$job" "$name" "$part" "$state" "$submit" "$start" "$rest" >>"$OUT"
done <<<"$rows"

column -t -s $'\t' <(head -n 1 "$OUT"; printf '%s\n' "$rows")
echo
awk -F'\t' '{ split($8, t, ":"); s = (t[1] * 3600 + t[2] * 60 + t[3]) * $10 } $10 > 0 { g += s }
    END { printf "%d failed attempt(s); GPU time billed while waiting: %.2f GPU-h\n", NR, g / 3600 }' \
    <<<"$rows"
echo "Cluster-wide today (all users), cancelled by Slurm per partition:"
sacct -a -X -S "$(date +%F)" -n -P -o State,Partition 2>/dev/null |
    awk -F'|' '$1 == "CANCELLED by 0" { n[$2]++ } END { for (p in n) printf "  %-18s %d\n", p, n[p] }' |
    sort -k2 -rn
echo "Logged to $OUT"
