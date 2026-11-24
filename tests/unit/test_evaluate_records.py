"""run_experiment._replace_records: re-evaluating must not silently drop other models' records."""

from __future__ import annotations

import importlib.util
import json
import logging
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


def test_replace_records_keeps_old_file_and_warns(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    rx = _run_experiment()
    path = tmp_path / "exp_fire" / "records.jsonl"
    path.parent.mkdir()
    path.write_text(
        "\n".join(json.dumps({"model_name": m}) for m in ("unet-fire", "unet_traj-fire")) + "\n"
    )
    with caplog.at_level(logging.WARNING, logger="experiment"):
        dropped = rx._replace_records(path, ["unet-fire", "persistence"])
    assert dropped == ["unet_traj-fire"]
    assert "unet_traj-fire" in caplog.text
    assert not path.exists()
    assert (path.parent / "records.previous.jsonl").exists()
    assert rx._replace_records(path, ["unet-fire"]) == []  # nothing there any more
