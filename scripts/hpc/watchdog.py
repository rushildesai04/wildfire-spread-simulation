"""Slurm chain watchdog: resubmits jobs of a dependency chain that the cluster killed.

On the NYU cloud-burst cluster root cancels jobs when it reclaims a node (`CANCELLED by 0`),
`--requeue` does not cover that, and Slurm then drops every job waiting on the killed one.
This watchdog keeps a manifest of named tasks (sbatch arguments, working directory and the
tasks each one depends on), polls Slurm and, in topological order:

- COMPLETED: marks the task done; dependents no longer wait on it.
- killed by the cluster (cancelled by root, NODE_FAIL, BOOT_FAIL, PREEMPTED, TIMEOUT, gone
  from the accounting): resubmits it with `afterok` on the current job ids of its unfinished
  prerequisites (every step of the pipeline resumes from checkpoints / skips finished runs);
- FAILED / OUT_OF_MEMORY (a real error): retries at most `--max-fail-retries` times, then
  marks the task failed and blocks its dependents;
- cancelled by the user (not by this watchdog): leaves it alone and blocks dependents;
- pending with DependencyNeverSatisfied or held at launch ("launch failed requeued held",
  which users cannot release): cancels and resubmits it; pending dependents of a resubmitted
  task are resubmitted too, so they point at the new job id.
- optional per-task `max_restarts` (e.g. 0): once Slurm has requeued the job more often than
  that (node loss, boot failure; the cluster forces Requeue=1 on every job), cancels it and
  resubmits it as a counted resubmit, so the task's `resubmits` cap bounds every attempt.

Manifest (JSON, e.g. data/logs/watchdog/tasks.json):

    {"tasks": [{"name": "train70", "workdir": "/scratch/.../repo", "job": "40134",
                "deps": [], "args": ["--partition=c12m85-a100-1", "--requeue", ...,
                                     "scripts/hpc/train.sbatch"]}, ...]}

`args` is everything after `sbatch` except `--parsable` and `--dependency`. The watchdog
writes back `job`, `status` and `resubmits` after every change, so the manifest is also the
current record of job ids. Actions go to stdout (the job log). Run `--once --dry-run` to see
what it would do.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ACTIVE = {"PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "REQUEUED", "RESIZING", "SUSPENDED"}
KILLED = {"NODE_FAIL", "BOOT_FAIL", "PREEMPTED", "TIMEOUT", "DEADLINE"}
ERRORS = {"FAILED", "OUT_OF_MEMORY"}
BLOCKING = {"failed", "user", "blocked"}  # a dependent of such a task cannot run
STUCK_REASONS = ("DependencyNeverSatisfied", "launch failed requeued held", "JobHeldAdmin")


@dataclass(frozen=True)
class JobInfo:
    """What Slurm says about one job id. `state` is None if Slurm has no record of it."""

    state: str | None
    reason: str = ""
    cancelled_by: int | None = None


def decide(
    info: JobInfo,
    *,
    my_uid: int,
    fail_retries: int,
    max_fail_retries: int,
    cancelled_by_watchdog: bool,
) -> str:
    """Return the action for a task's current job: wait, done, resubmit, retry, fail, user."""
    state = info.state
    if state is None:
        return "resubmit"
    if state in ACTIVE:
        if state == "PENDING" and any(r in info.reason for r in STUCK_REASONS):
            return "resubmit"
        return "wait"
    if state == "COMPLETED":
        return "done"
    if state in KILLED:
        return "resubmit"
    if state == "CANCELLED":
        if cancelled_by_watchdog or info.cancelled_by != my_uid:
            return "resubmit"
        return "user"
    if state in ERRORS:
        return "retry" if fail_retries < max_fail_retries else "fail"
    return "wait"  # unknown state: look again next cycle


def _run(cmd: list[str], cwd: str | None = None) -> str:
    out = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=False)
    if out.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)}: {out.stderr.strip()}")
    return out.stdout


def query(job: str) -> JobInfo:
    """Current state of a job id from squeue, falling back to sacct."""
    try:
        line = _run(["squeue", "-h", "-j", job, "-o", "%T|%r"]).strip()
    except RuntimeError:
        line = ""  # squeue errors on ids it no longer knows
    if line:
        state, _, reason = line.partition("|")
        return JobInfo(state=state.strip(), reason=reason.strip())
    out = _run(["sacct", "-X", "-n", "-P", "-j", job, "-o", "State"]).strip()
    if not out:
        return JobInfo(state=None)
    raw = out.splitlines()[-1].strip()  # e.g. "CANCELLED by 0"
    parts = raw.split()
    by = int(parts[2]) if len(parts) == 3 and parts[1] == "by" and parts[2].isdigit() else None
    return JobInfo(state=parts[0].rstrip("+"), cancelled_by=by)


def restarts(job: str) -> int:
    """How often Slurm has requeued a job (`Restarts=` in scontrol); 0 if unknown."""
    try:
        out = _run(["scontrol", "show", "job", job])
    except RuntimeError:
        return 0
    for word in out.split():
        if word.startswith("Restarts="):
            return int(word.partition("=")[2] or 0)
    return 0


def topo_order(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_name = {t["name"]: t for t in tasks}
    seen: set[str] = set()
    order: list[dict[str, Any]] = []

    def visit(name: str, stack: tuple[str, ...]) -> None:
        if name in seen:
            return
        if name in stack:
            raise ValueError(f"dependency cycle: {' -> '.join((*stack, name))}")
        for dep in by_name[name].get("deps", []):
            if dep not in by_name:
                raise ValueError(f"task {name}: unknown dependency {dep}")
            visit(dep, (*stack, name))
        seen.add(name)
        order.append(by_name[name])

    for t in tasks:
        visit(t["name"], ())
    return order


def log(msg: str) -> None:
    print(f"{datetime.now(UTC).strftime('%Y-%m-%dT%H:%M:%SZ')} {msg}", flush=True)


class Watchdog:
    def __init__(self, manifest: Path, *, dry_run: bool, max_fail_retries: int, max_resubmits: int):
        self.manifest = manifest
        self.dry_run = dry_run
        self.max_fail_retries = max_fail_retries
        self.max_resubmits = max_resubmits
        self.my_uid = os.getuid()

    def load(self) -> dict[str, Any]:
        data: dict[str, Any] = json.loads(self.manifest.read_text())
        return data

    def save(self, data: dict[str, Any]) -> None:
        if self.dry_run:
            return
        tmp = self.manifest.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=1) + "\n")
        tmp.replace(self.manifest)

    def submit(self, task: dict[str, Any], by_name: dict[str, dict[str, Any]]) -> str | None:
        deps = [by_name[d] for d in task.get("deps", [])]
        if any(d.get("status") in BLOCKING for d in deps):
            return None
        dep_ids = [d["job"] for d in deps if d.get("status") != "done"]
        cmd = ["sbatch", "--parsable"]
        if dep_ids:
            cmd.append("--dependency=afterok:" + ":".join(dep_ids))
        cmd += task["args"]
        if self.dry_run:
            log(f"[dry-run] {task['name']}: {' '.join(cmd)}")
            return f"DRY-{task['name']}"
        return _run(cmd, cwd=task["workdir"]).strip().split(";")[0]

    def cycle(self) -> bool:
        """One pass over the manifest. Returns True while any task is unfinished."""
        data = self.load()
        tasks = topo_order(data["tasks"])
        by_name = {t["name"]: t for t in tasks}
        renewed: set[str] = set()
        changed = False
        for t in tasks:
            if t.get("status") in {"done", "failed", "user"}:
                continue
            deps = t.get("deps", [])
            if any(by_name[d].get("status") in BLOCKING for d in deps):
                if t.get("status") != "blocked":
                    log(f"{t['name']}: blocked (a prerequisite failed or was cancelled by you)")
                    t["status"] = "blocked"
                    changed = True
                continue
            info = query(t["job"]) if t.get("job") else JobInfo(state=None)
            action = decide(
                info,
                my_uid=self.my_uid,
                fail_retries=int(t.get("fail_retries", 0)),
                max_fail_retries=self.max_fail_retries,
                cancelled_by_watchdog=t.get("job") in t.get("watchdog_cancelled", []),
            )
            restarted = (
                "max_restarts" in t
                and info.state in ACTIVE
                and restarts(t["job"]) > int(t["max_restarts"])
            )
            if restarted:
                action = "resubmit"
            # a pending job whose prerequisite was just resubmitted waits on a dead job id
            if action == "wait" and info.state == "PENDING" and renewed.intersection(deps):
                action = "resubmit"
            if action == "wait":
                continue
            if action == "done":
                log(f"{t['name']}: job {t['job']} completed")
                t["status"] = "done"
                changed = True
                continue
            if action == "user":
                log(f"{t['name']}: job {t['job']} cancelled by you; leaving it (and dependents)")
                t["status"] = "user"
                changed = True
                continue
            if action == "fail":
                log(f"{t['name']}: job {t['job']} FAILED again; giving up, check its log")
                t["status"] = "failed"
                changed = True
                continue
            if int(t.get("resubmits", 0)) >= self.max_resubmits:
                log(f"{t['name']}: {t.get('resubmits')} resubmits already; giving up")
                t["status"] = "failed"
                changed = True
                continue
            old = t.get("job")
            why = info.state or "no record"
            if info.cancelled_by is not None:
                why += f" by {info.cancelled_by}"
            if restarted:
                why += f" requeued by Slurm (max_restarts={t['max_restarts']})"
            if info.reason:
                why += f" ({info.reason})"
            try:
                new = self.submit(t, by_name)
            except RuntimeError as exc:  # keep this cycle's other changes; retry next cycle
                log(f"{t['name']}: submit failed: {exc}")
                continue
            if new is None:
                continue
            if info.state in ACTIVE and old:  # stuck pending job: cancel once it is replaced
                t.setdefault("watchdog_cancelled", []).append(old)
                if not self.dry_run:
                    subprocess.run(["scancel", old], check=False)
            if action == "retry":
                t["fail_retries"] = int(t.get("fail_retries", 0)) + 1
            if info.state not in ACTIVE or restarted:  # count dead jobs, not re-pointed waiters
                t["resubmits"] = int(t.get("resubmits", 0)) + 1
            t.setdefault("history", []).append(old)
            t["job"] = new
            t["status"] = "active"
            renewed.add(t["name"])
            changed = True
            log(f"{t['name']}: job {old} {why} -> resubmitted as {new} ({action})")
        if changed:
            self.save(data)
        return any(t.get("status") not in {"done", "failed", "user", "blocked"} for t in tasks)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--interval", type=int, default=600, help="seconds between polls")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--max-fail-retries", type=int, default=1)
    ap.add_argument("--max-resubmits", type=int, default=30)
    ap.add_argument("--stop-file", type=Path, default=None, help="exit when this file exists")
    args = ap.parse_args(argv)
    wd = Watchdog(
        args.manifest,
        dry_run=args.dry_run,
        max_fail_retries=args.max_fail_retries,
        max_resubmits=args.max_resubmits,
    )
    while True:
        if args.stop_file and args.stop_file.exists():
            log(f"stop file {args.stop_file} present; exiting")
            return 0
        try:
            unfinished = wd.cycle()
        except (RuntimeError, OSError, ValueError) as exc:  # transient Slurm/NFS errors
            log(f"cycle error: {exc}")
            unfinished = True
        if not unfinished:
            log("every task is done, failed or blocked; exiting")
            return 0
        if args.once:
            return 0
        time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main())
