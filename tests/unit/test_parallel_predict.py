"""run_experiment._model_cli_many: parallel modeling subprocesses (WILDFIRE_PRED_JOBS)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from tests.conftest import REPO


def _run_experiment():  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location(
        "run_experiment", REPO / "scripts/run_experiment.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_experiment"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_parallel_runs_every_command_and_reports_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rx = _run_experiment()
    monkeypatch.setattr(rx, "PRED_JOBS", 3)
    monkeypatch.setattr(rx, "DATA", tmp_path)
    ok = [["predict-index", "--help"]] * 4
    rx._model_cli_many(ok)  # all succeed: no exception
    with pytest.raises(SystemExit, match="1 modeling command"):
        rx._model_cli_many([*ok, ["no-such-command"]])


def test_serial_default_runs_in_process(monkeypatch: pytest.MonkeyPatch) -> None:
    rx = _run_experiment()
    monkeypatch.setattr(rx, "PRED_JOBS", 1)
    seen: list[list[str]] = []
    monkeypatch.setattr(rx, "_model_cli", seen.append)
    rx._model_cli_many([["a"], ["b"]])
    assert seen == [["a"], ["b"]]
