"""front_logistic_traj: the spread logistic with fire-trajectory features. Offline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tests.conftest import FIXTURES, REPO
from wildfire.core.dataset import read_index
from wildfire.core.io import load_scene
from wildfire.core.paths import DataPaths
from wildfire.data.add_layers import add_layers, load_add_layers_config
from wildfire.data.dataset_builder import build_dataset
from wildfire.modeling.registry import create_model
from wildfire.modeling.spread.features import (
    FEATURE_NAMES,
    TRAJECTORY_FEATURES,
    spread_features,
)
from wildfire.modeling.spread.fit import fit_logistic, load_fit_data, write_run


@pytest.fixture(scope="module")
def ds(tmp_path_factory: pytest.TempPathFactory) -> tuple[DataPaths, Path, Path]:
    tmp = tmp_path_factory.mktemp("traj")
    paths = DataPaths(tmp / "data")
    index = build_dataset(REPO / "configs/example_dataset_offline.yaml", paths)
    entries = read_index(index)
    split = paths.root / "split.json"
    split.write_text(
        json.dumps(
            {
                "train": [e.scene_id for e in entries if e.fire_id == "fixture_fire_a"],
                "test": [e.scene_id for e in entries if e.fire_id == "fixture_fire_b"],
            }
        )
    )
    return paths, index, split


def _add_progression(paths: DataPaths, index: Path, tmp: Path) -> None:
    cfg = tmp / "layers.yaml"
    cfg.write_text(
        "layers:\n"
        "  - name: fire_progression\n"
        "    provider: fire_progression\n"
        "    params:\n"
        "      mode: local_csv\n"
        f"      csv_path: {FIXTURES / 'firms_viirs_sample.csv'}\n"
        "      source: VIIRS_SNPP_NRT\n"
    )
    rep = add_layers(index, paths, load_add_layers_config(cfg))
    assert not rep.failed


def test_trajectory_logistic(ds: tuple[DataPaths, Path, Path], tmp_path: Path) -> None:
    paths, index, split = ds
    test_entry = next(e for e in read_index(index) if e.fire_id == "fixture_fire_b")
    scene = load_scene(paths.root / test_entry.scene_dir)
    with pytest.raises(KeyError, match="fire_progression"):
        spread_features(scene.inputs(), trajectory=True)

    _add_progression(paths, index, tmp_path)
    scene = load_scene(paths.root / test_entry.scene_dir)
    x, names = spread_features(scene.inputs(), trajectory=True)
    assert names == (*FEATURE_NAMES, *TRAJECTORY_FEATURES)
    assert np.isfinite(x).all()
    base, _ = spread_features(scene.inputs())
    np.testing.assert_array_equal(x[: len(FEATURE_NAMES)], base)  # base features unchanged

    fd = load_fit_data(paths.root, index, split, 24.0)
    run = fit_logistic(fd, "front_logistic_traj-t", trajectory=True)
    assert run["params"]["trajectory"] is True
    assert set(TRAJECTORY_FEATURES) <= set(run["params"]["feature_names"])
    run_dir = tmp_path / "run"
    write_run(run, run_dir)
    pred = create_model("spread", run_dir=str(run_dir)).predict(scene.inputs(), 24.0)
    assert pred.meta.params["trajectory"] is True
    assert "fire_progression" in pred.meta.inputs_used
    # The base logistic (no flag) is unaffected by the new layer.
    plain = fit_logistic(fd, "front_logistic-t")
    assert "trajectory" not in plain["params"]
    assert tuple(plain["params"]["feature_names"]) == FEATURE_NAMES
