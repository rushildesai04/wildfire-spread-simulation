"""Summarise download progress logs (scripts/hpc/download.sbatch) and where a killed run stopped.

    uv run python scripts/hpc/download_progress.py              # latest download job
    uv run python scripts/hpc/download_progress.py --job 35500  # a specific array job

Reads data/logs/download/<job>_<task>.tsv and Slurm's view of each task (sacct), then prints:
tasks finished / failed / killed / unfinished, scenes built, data read over the network, and the
peak number of concurrent tasks. A task counts as killed if it logged a SIGTERM or Slurm reports
CANCELLED / NODE_FAIL / TIMEOUT / OUT_OF_MEMORY. The "threshold" block gives the cumulative
totals at the moment of the first kill, which is the budget to stay under on the next run.
"""

from __future__ import annotations

import argparse
import csv
import subprocess
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

LOG_DIR = Path(__file__).resolve().parents[2] / "data" / "logs" / "download"
COLS = [
    "utc",
    "job",
    "task",
    "part",
    "event",
    "elapsed_s",
    "scenes_ok",
    "scenes_total",
    "net_read_mb",
    "disk_write_mb",
    "node",
]
KILLED = ("CANCELLED", "NODE_FAIL", "TIMEOUT", "OUT_OF_MEMORY", "PREEMPTED")


def _rows(job: str) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for f in sorted(LOG_DIR.glob(f"{job}_*.tsv")):
        with f.open() as fh:
            rows += [dict(zip(COLS, r, strict=False)) for r in csv.reader(fh, delimiter="\t")]
    return rows


def _sacct(job: str) -> dict[str, str]:
    try:
        out = subprocess.run(
            ["sacct", "-n", "-X", "-P", "-j", job, "-o", "JobID,State"],
            capture_output=True,
            text=True,
            timeout=60,
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return {}
    states = {}
    for line in out.splitlines():
        jid, _, st = line.partition("|")
        if "_" in jid and "[" not in jid:
            states[jid.split("_", 1)[1]] = st.split()[0] if st else ""
    return states


def _t(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", help="array job id (default: newest log)")
    args = ap.parse_args()
    logs = sorted(LOG_DIR.glob("*_*.tsv"), key=lambda p: p.stat().st_mtime)
    if not logs:
        print(f"no logs in {LOG_DIR}")
        return 1
    job = args.job or logs[-1].name.split("_", 1)[0]
    rows = _rows(job)
    states = _sacct(job)
    by_task: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        by_task[r["task"]].append(r)

    last: dict[str, dict[str, str]] = {}
    status: dict[str, str] = {}
    for task, rs in by_task.items():
        rs.sort(key=lambda r: r["utc"])
        samples = [r for r in rs if r["event"] in ("start", "progress", "sigterm")]
        last[task] = samples[-1] if samples else rs[-1]
        end = [r for r in rs if r["event"].startswith("end_rc")]
        st = states.get(task, "")
        if any(r["event"] == "sigterm" for r in rs) or st.startswith(KILLED):
            status[task] = f"killed ({st or 'SIGTERM'})"
        elif end:
            status[task] = "ok" if end[-1]["event"] == "end_rc0" else f"failed ({end[-1]['event']})"
        elif st in ("RUNNING", "PENDING", "CONFIGURING", "COMPLETING"):
            status[task] = f"running ({st})"
        else:
            status[task] = f"unfinished ({st or 'no sacct state'})"

    counts: dict[str, int] = defaultdict(int)
    for s in status.values():
        counts[s.split()[0]] += 1
    scenes = sum(int(r["scenes_ok"] or 0) for r in last.values())
    net = sum(int(r["net_read_mb"] or 0) for r in last.values())
    now = datetime.now(UTC).replace(microsecond=0)
    ends = {
        t: now if status[t].startswith("running") else _t(rs[-1]["utc"])
        for t, rs in by_task.items()
    }
    # starts sort before ends at the same second, so a task is live for at least an instant
    events = sorted(
        [(_t(rs[0]["utc"]), 1) for rs in by_task.values()] + [(e, -1) for e in ends.values()],
        key=lambda e: (e[0], -e[1]),
    )
    live = peak = 0
    for _, d in events:
        live += d
        peak = max(peak, live)
    first, final = (
        (min(t for t, _ in events), max(t for t, _ in events)) if events else (None, None)
    )

    print(f"job {job}: {len(by_task)} task(s) logged, sacct knows {len(states)}")
    print("  " + ", ".join(f"{k}: {v}" for k, v in sorted(counts.items())))
    print(f"  scenes ok: {scenes}   network read: {net / 1024:.1f} GB   peak concurrent: {peak}")
    if first and final:
        hours = (final - first).total_seconds() / 3600
        print(f"  logged from {first:%F %T} to {final:%F %T} UTC ({hours:.2f} h)")

    kills = sorted((_t(last[t]["utc"]), t) for t, s in status.items() if s.startswith("killed"))
    if kills:
        when, task = kills[0]
        before = [r for rs in by_task.values() for r in rs if _t(r["utc"]) <= when]
        upto: dict[str, dict[str, str]] = {}
        for r in sorted(before, key=lambda r: r["utc"]):
            if r["event"] != "sigterm" and not r["event"].startswith("end_rc"):
                upto[r["task"]] = r
        net_k = sum(int(r["net_read_mb"] or 0) for r in upto.values())
        scenes_k = sum(int(r["scenes_ok"] or 0) for r in upto.values())
        elapsed = (when - first).total_seconds() / 3600 if first else 0.0
        print("\nTHRESHOLD (state at the first kill):")
        print(f"  first kill: task {task} ({status[task]}) at {when:%F %T} UTC, {elapsed:.2f} h in")
        gb = net_k / 1024
        print(f"  by then: {len(upto)} task(s) started, {scenes_k} scene(s) ok, {gb:.1f} GB read")
        print(f"  {len(kills)} task(s) killed in total")
    bad = sorted((t for t, s in status.items() if not s.startswith(("ok", "running"))), key=int)
    if bad:
        print(
            f"\nresubmit: sbatch --no-requeue --array={','.join(bad)}%5 scripts/hpc/download.sbatch"
        )
    for t in bad:
        print(
            f"  task {t}: {status[t]}, part {last[t]['part']}, {last[t]['scenes_ok']} scene(s) ok"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
