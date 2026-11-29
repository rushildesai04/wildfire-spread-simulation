"""Decision logic of scripts/hpc/watchdog.py (no Slurm needed)."""

from __future__ import annotations

import importlib.util
import json
import os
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


def _manifest(tmp_path: Path, tasks: list[dict[str, Any]]) -> Path:
    m = tmp_path / "tasks.json"
    m.write_text(
        json.dumps({"tasks": [{"workdir": "/", "args": ["x.sbatch"], **t} for t in tasks]})
    )
    return m


def test_blocked_propagates_and_submit_errors_keep_other_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A blocked task blocks its dependents; a failing sbatch does not drop the cycle's updates."""
    states = {"1": wd.JobInfo("COMPLETED"), "3": wd.JobInfo(None), "4": wd.JobInfo(None)}

    def boom(cmd: list[str], cwd: str | None = None) -> str:
        raise RuntimeError("Job dependency problem")

    monkeypatch.setattr(wd, "query", lambda job: states[job])
    monkeypatch.setattr(wd, "_run", boom)
    manifest = _manifest(
        tmp_path,
        [
            {"name": "ok", "job": "1", "deps": []},
            {"name": "bad", "job": "2", "deps": [], "status": "failed"},
            {"name": "mid", "job": "3", "deps": ["bad"]},
            {"name": "last", "job": "4", "deps": ["mid"]},
            {"name": "lone", "job": "4", "deps": []},
        ],
    )
    dog = wd.Watchdog(manifest, dry_run=False, max_fail_retries=1, max_resubmits=30)
    dog.cycle()
    out = {t["name"]: t for t in json.loads(manifest.read_text())["tasks"]}
    assert out["ok"]["status"] == "done"  # saved although "lone" failed to submit
    assert out["mid"]["status"] == "blocked"
    assert out["last"]["status"] == "blocked"
    assert out["lone"]["job"] == "4"


def test_repointed_waiters_do_not_use_up_resubmits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    states = {"1": wd.JobInfo("NODE_FAIL"), "2": wd.JobInfo("PENDING", "Dependency")}
    ids = iter(["11", "12"])
    monkeypatch.setattr(wd, "query", lambda job: states[job])
    monkeypatch.setattr(wd, "_run", lambda cmd, cwd=None: next(ids))
    monkeypatch.setattr(wd.subprocess, "run", lambda *a, **k: None)
    manifest = _manifest(
        tmp_path, [{"name": "a", "job": "1", "deps": []}, {"name": "b", "job": "2", "deps": ["a"]}]
    )
    wd.Watchdog(manifest, dry_run=False, max_fail_retries=1, max_resubmits=30).cycle()
    out = {t["name"]: t for t in json.loads(manifest.read_text())["tasks"]}
    assert (out["a"]["job"], out["a"]["resubmits"]) == ("11", 1)
    assert (out["b"]["job"], out["b"].get("resubmits", 0)) == ("12", 0)


def test_stuck_job_is_cancelled_only_after_its_replacement_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed replacement leaves the stuck job alone; a cancel is remembered across restarts."""
    states = {"2": wd.JobInfo("PENDING", "DependencyNeverSatisfied")}
    cancels: list[Any] = []
    monkeypatch.setattr(wd, "query", lambda job: states[job])
    monkeypatch.setattr(wd.subprocess, "run", lambda cmd, **k: cancels.append(cmd))

    def boom(cmd: list[str], cwd: str | None = None) -> str:
        raise RuntimeError("Job dependency problem")

    monkeypatch.setattr(wd, "_run", boom)
    manifest = _manifest(tmp_path, [{"name": "a", "job": "2", "deps": []}])
    wd.Watchdog(manifest, dry_run=False, max_fail_retries=1, max_resubmits=30).cycle()
    assert cancels == []
    monkeypatch.setattr(wd, "_run", lambda cmd, cwd=None: "7")
    wd.Watchdog(manifest, dry_run=False, max_fail_retries=1, max_resubmits=30).cycle()
    assert cancels == [["scancel", "2"]]
    out = json.loads(manifest.read_text())["tasks"][0]
    assert out["job"] == "7"
    assert out["watchdog_cancelled"] == ["2"]
    # a fresh watchdog process seeing the old id as "cancelled by me" still knows it did that
    assert (
        wd.decide(
            wd.JobInfo("CANCELLED", cancelled_by=os.getuid()),
            my_uid=os.getuid(),
            fail_retries=0,
            max_fail_retries=1,
            cancelled_by_watchdog="2" in out["watchdog_cancelled"],
        )
        == "resubmit"
    )


def test_requeued_job_over_max_restarts_is_replaced_and_counted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A job Slurm requeued itself is cancelled and resubmitted, using up a resubmit."""
    states = {"1": wd.JobInfo("PENDING", "BeginTime"), "2": wd.JobInfo("PENDING", "Priority")}
    cancels: list[list[str]] = []
    monkeypatch.setattr(wd, "query", lambda job: states[job])
    monkeypatch.setattr(wd, "restarts", lambda job: {"1": 1, "2": 0}[job])
    monkeypatch.setattr(wd, "_run", lambda cmd, cwd=None: "11")
    monkeypatch.setattr(wd.subprocess, "run", lambda cmd, **k: cancels.append(cmd))
    manifest = _manifest(
        tmp_path,
        [
            {"name": "a", "job": "1", "deps": [], "max_restarts": 0, "resubmits": 3},
            {"name": "b", "job": "2", "deps": [], "max_restarts": 0},
        ],
    )
    wd.Watchdog(manifest, dry_run=False, max_fail_retries=1, max_resubmits=30).cycle()
    out = {t["name"]: t for t in json.loads(manifest.read_text())["tasks"]}
    assert (out["a"]["job"], out["a"]["resubmits"]) == ("11", 4)
    assert "1" in out["a"]["watchdog_cancelled"]
    assert cancels == [["scancel", "1"]]
    assert out["b"]["job"] == "2"  # not requeued: left alone


def test_requeued_job_at_resubmit_cap_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(wd, "query", lambda job: wd.JobInfo("PENDING", "BeginTime"))
    monkeypatch.setattr(wd, "restarts", lambda job: 1)
    manifest = _manifest(
        tmp_path, [{"name": "a", "job": "1", "deps": [], "max_restarts": 0, "resubmits": 30}]
    )
    wd.Watchdog(manifest, dry_run=False, max_fail_retries=1, max_resubmits=30).cycle()
    assert json.loads(manifest.read_text())["tasks"][0]["status"] == "failed"
