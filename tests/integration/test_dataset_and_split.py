"""Dataset building (fires x times) -> index -> leakage-safe split, offline."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from tests.conftest import REPO
from wildfire.core.dataset import read_index
from wildfire.core.paths import DataPaths
from wildfire.data.dataset_builder import build_dataset
from wildfire.evaluation.cli import main as eval_main

CONFIG = REPO / "configs" / "example_dataset_offline.yaml"


def test_build_resume_and_split(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    paths = DataPaths(tmp_path / "data")
    index = build_dataset(CONFIG, paths)
    entries = read_index(index)
    assert [e.scene_id for e in entries] == [
        "fixture_fire_a__20210826T1200Z",
        "fixture_fire_a__20210827T0000Z",
        "fixture_fire_b__20210827T0000Z",
    ]
    assert all((paths.root / e.scene_dir / "scene.json").exists() for e in entries)
    assert entries[0].region == "synthetic_west" and entries[0].year == 2021

    caplog.set_level("INFO")
    build_dataset(CONFIG, paths)  # resume: nothing rebuilt
    assert sum(r.message.endswith(": already built") for r in caplog.records) == 3

    out = tmp_path / "split.json"
    rc = eval_main(
        [
            "split",
            "--index",
            str(index),
            "--strategy",
            "held_out_fire",
            "--test-groups",
            "fixture_fire_b",
            "--buffer-km",
            "1",
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    split = json.loads(out.read_text())
    assert split["test_fires"] == ["fixture_fire_b"]
    # fire A's bbox touches fire B's -> removed from train by the 1 km buffer
    assert split["train"] == []
    assert len(split["buffer"]["removed_from_train"]) == 2


def test_failed_scene_recorded_and_build_continues(tmp_path: Path) -> None:
    cfg = yaml.safe_load(CONFIG.read_text())
    cfg["template"] = str(REPO / "configs" / "example_offline.yaml")
    cfg["fires"].append(
        {
            "fire_id": "outside_fixtures",
            "bbox": [-110.0, 40.0, -109.99, 40.01],
            "as_of_list": ["2021-08-27T00:00:00Z"],
        }
    )
    path = tmp_path / "ds.yaml"
    path.write_text(yaml.safe_dump(cfg))
    index = build_dataset(path, DataPaths(tmp_path / "data"))
    all_entries = read_index(index, only_ok=False)
    failed = [e for e in all_entries if e.status == "failed"]
    assert [e.fire_id for e in failed] == ["outside_fixtures"]
    assert failed[0].error and "LayerUnavailable" in failed[0].error
    assert len(read_index(index)) == 3
    with pytest.raises(Exception, match="intersect"):
        build_dataset(path, DataPaths(tmp_path / "data2"), strict=True)
