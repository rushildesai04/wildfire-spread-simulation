"""Multi-horizon evaluation end to end on the offline fixtures: derived 48 h targets
(evaluation/horizons.py), rollout predictions (modeling/rollout.py), evaluate-split."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from tests.conftest import REPO
from wildfire.core.dataset import read_index
from wildfire.core.io import load_scene
from wildfire.core.paths import DataPaths
from wildfire.data.dataset_builder import build_dataset
from wildfire.evaluation.cli import main as eval_main
from wildfire.evaluation.horizons import following_entries, with_derived_target
from wildfire.evaluation.reports import read_records
from wildfire.modeling.cli import main as model_main


@pytest.fixture(scope="module")
def daily(tmp_path_factory: pytest.TempPathFactory) -> tuple[DataPaths, Path, Path]:
    tmp = tmp_path_factory.mktemp("multih")
    cfg = yaml.safe_load((REPO / "configs/example_dataset_offline.yaml").read_text())
    cfg["dataset"]["name"] = "synthetic_daily"
    cfg["template"] = str(REPO / "configs" / cfg["template"])
    cfg["fires"] = [
        {
            **cfg["fires"][0],
            "as_of": {
                "start": "2021-08-25T00:00:00Z",
                "end": "2021-08-27T00:00:00Z",
                "step_hours": 24,
            },
        }
    ]
    path = tmp / "daily.yaml"
    path.write_text(yaml.safe_dump(cfg))
    paths = DataPaths(tmp / "data")
    index = build_dataset(path, paths)
    entries = read_index(index)
    split = tmp / "split.json"
    split.write_text(json.dumps({"train": [], "test": [e.scene_id for e in entries]}))
    return paths, index, split


def test_derived_target_matches_daily_union(daily: tuple[DataPaths, Path, Path]) -> None:
    paths, index, _ = daily
    entries = read_index(index)
    assert len(entries) == 3
    by_fire = {entries[0].fire_id: entries}
    e0 = entries[0]
    nxt = following_entries(e0, by_fire, 3)
    assert nxt is not None and [n.scene_id for n in nxt] == [e.scene_id for e in entries[1:]]
    assert following_entries(entries[1], by_fire, 3) is None  # no third day after it
    scenes = [load_scene(paths.root / e.scene_dir) for e in entries]
    s72 = with_derived_target(scenes[0], scenes[1:], 72.0)
    union = np.zeros(scenes[0].spec.grid.shape, bool)
    for s in scenes:
        union |= s.target_for_horizon(24.0).data[0].astype(bool)
    np.testing.assert_array_equal(s72.target_for_horizon(72.0).data[0].astype(bool), union)


def test_rollout_predict_and_evaluate_48h(
    daily: tuple[DataPaths, Path, Path], tmp_path: Path
) -> None:
    paths, index, split = daily
    data = ["--data-dir", str(paths.root)]
    cfg = tmp_path / "roll.yaml"
    cfg.write_text(yaml.safe_dump({"base_model": "persistence", "base_params": {"buffer_m": 60}}))
    for model in (["--model", "persistence"], ["--model", "rollout", "--model-config", str(cfg)]):
        rc = model_main(
            [*data, "predict-index", "--index", str(index), "--horizon-h", "48", *model]
        )
        assert rc == 0
    rc = eval_main(
        [
            *data,
            "evaluate-split",
            "--index",
            str(index),
            "--split",
            str(split),
            "--models",
            "persistence",
            "persistence_buf60m-roll",
            "--horizon-h",
            "48",
            "--experiment-id",
            "exp_h48_fixture",
            "--derive-target",
        ]
    )
    assert rc == 0
    recs = read_records(paths.evaluations / "exp_h48_fixture" / "records.jsonl")
    # 3 daily scenes: only the first two have a scene 24 h later
    assert {r.scene_id for r in recs} == {e.scene_id for e in read_index(index)[:2]}
    assert {r.horizon_h for r in recs} == {48.0}
    assert {r.model_name for r in recs} == {"persistence", "persistence_buf60m-roll"}

    sys.path.insert(0, str(REPO / "scripts"))
    from make_results import write_horizons

    out = tmp_path / "HORIZONS.md"
    write_horizons(paths.root, {"fixture": split}, (24, 48), out)
    text = out.read_text()
    assert "Scenes per horizon: 48 h: 2." in text
    assert "| `persistence_buf60m` |" in text and "| `persistence` |" in text
