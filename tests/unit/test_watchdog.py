"""Decision logic of scripts/hpc/watchdog.py (no Slurm needed)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from tests.conftest import REPO


def _wd():  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location("watchdog", REPO / "scripts/hpc/watchdog.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["watchdog"] = mod  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(mod)
    return mod


wd = _wd()
ME = 1000


def _decide(info: Any, *, fail_retries: int = 0, by_wd: bool = False) -> str:
    return str(
        wd.decide(
            info,
            my_uid=ME,
            fail_retries=fail_retries,
            max_fail_retries=1,
            cancelled_by_watchdog=by_wd,
        )
    )


@pytest.mark.parametrize(
    ("info", "expected"),
    [
        (wd.JobInfo("RUNNING"), "wait"),
        (wd.JobInfo("PENDING", "Priority"), "wait"),
        (wd.JobInfo("PENDING", "Dependency"), "wait"),
        (wd.JobInfo("PENDING", "DependencyNeverSatisfied"), "resubmit"),
        (wd.JobInfo("PENDING", "launch failed requeued held"), "resubmit"),
        (wd.JobInfo("COMPLETED"), "done"),
        (wd.JobInfo("CANCELLED", cancelled_by=0), "resubmit"),
        (wd.JobInfo("CANCELLED", cancelled_by=ME), "user"),
        (wd.JobInfo("NODE_FAIL"), "resubmit"),
        (wd.JobInfo("TIMEOUT"), "resubmit"),
        (wd.JobInfo(None), "resubmit"),
        (wd.JobInfo("FAILED"), "retry"),
    ],
)
def test_decide(info: Any, expected: str) -> None:
    assert _decide(info) == expected


def test_failed_twice_gives_up() -> None:
    assert _decide(wd.JobInfo("FAILED"), fail_retries=1) == "fail"


def test_own_cancel_of_stuck_job_is_not_a_user_cancel() -> None:
    assert _decide(wd.JobInfo("CANCELLED", cancelled_by=ME), by_wd=True) == "resubmit"


def test_topo_order_and_cycles() -> None:
    tasks = [
        {"name": "c", "deps": ["a", "b"]},
        {"name": "b", "deps": ["a"]},
        {"name": "a", "deps": []},
    ]
    assert [t["name"] for t in wd.topo_order(tasks)] == ["a", "b", "c"]
    with pytest.raises(ValueError, match="cycle"):
        wd.topo_order([{"name": "a", "deps": ["b"]}, {"name": "b", "deps": ["a"]}])
    with pytest.raises(ValueError, match="unknown"):
        wd.topo_order([{"name": "a", "deps": ["zz"]}])


def test_cycle_resubmits_chain(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A killed prerequisite is resubmitted, and its pending dependent is re-pointed at it."""
    states = {
        "1": wd.JobInfo("CANCELLED", cancelled_by=0),
        "2": wd.JobInfo("PENDING", "Dependency"),
        "3": wd.JobInfo("COMPLETED"),
    }
    submitted: list[list[str]] = []
    ids = iter(["11", "12"])

    def fake_run(cmd: list[str], cwd: str | None = None) -> str:
        submitted.append(cmd)
        return next(ids) + "\n"

    monkeypatch.setattr(wd, "query", lambda job: states[job])
    monkeypatch.setattr(wd, "_run", fake_run)
    monkeypatch.setattr(wd.subprocess, "run", lambda *a, **k: None)  # scancel
    manifest = tmp_path / "tasks.json"
    manifest.write_text(
        json.dumps(
            {
                "tasks": [
                    {
                        "name": "eval",
                        "job": "2",
                        "deps": ["train", "prep"],
                        "workdir": "/",
                        "args": ["e.sbatch"],
                    },
                    {"name": "train", "job": "1", "deps": [], "workdir": "/", "args": ["t.sbatch"]},
                    {"name": "prep", "job": "3", "deps": [], "workdir": "/", "args": ["p.sbatch"]},
                ]
            }
        )
    )
    dog = wd.Watchdog(manifest, dry_run=False, max_fail_retries=1, max_resubmits=30)
    assert dog.cycle()
    out = {t["name"]: t for t in json.loads(manifest.read_text())["tasks"]}
    assert out["prep"]["status"] == "done"
    assert out["train"]["job"] == "11"
    assert out["eval"]["job"] == "12"
    assert submitted[0] == ["sbatch", "--parsable", "t.sbatch"]
    # done prerequisite dropped from the dependency, resubmitted one uses its new id
    assert submitted[1] == ["sbatch", "--parsable", "--dependency=afterok:11", "e.sbatch"]
