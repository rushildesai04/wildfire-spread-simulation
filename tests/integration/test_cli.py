"""The three CLIs chained on the offline example config."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.conftest import REPO
from wildfire.data.cli import main as data_main
from wildfire.evaluation.cli import main as eval_main
from wildfire.modeling.cli import main as model_main


def test_cli_chain(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    d = str(tmp_path / "data")
    assert (
        data_main(
            ["--data-dir", d, "ingest", "--config", str(REPO / "configs/example_offline.yaml")]
        )
        == 0
    )
    scene_dir = Path(capsys.readouterr().out.strip().splitlines()[-1])
    assert (scene_dir / "scene.json").exists()

    assert data_main(["inspect", str(scene_dir)]) == 0
    assert "fire_mask_future_24h" in capsys.readouterr().out

    assert (
        model_main(
            ["--data-dir", d, "predict", "--scene", str(scene_dir), "--model", "persistence"]
        )
        == 0
    )
    preds = capsys.readouterr().out.split()
    assert len(preds) == 2  # one per horizon

    assert (
        eval_main(
            [
                "--data-dir",
                d,
                "evaluate",
                "--scene",
                str(scene_dir),
                "--experiment-id",
                "cli",
                "--predictions",
                *preds,
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "persistence" in out and "iou" in out
    assert (tmp_path / "data" / "evaluations" / "cli" / "records.jsonl").exists()
