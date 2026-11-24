"""Parallel scene preparation (learned/parallel.py) gives exactly the serial results."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")

from tests.conftest import REPO  # noqa: E402
from tests.integration.test_jepa import CFG as JEPA_CFG  # noqa: E402
from tests.integration.test_jepa import SPEC as JEPA_SPEC  # noqa: E402
from wildfire.core.dataset import read_index  # noqa: E402
from wildfire.core.io import load_scene  # noqa: E402
from wildfire.core.paths import DataPaths  # noqa: E402
from wildfire.data.dataset_builder import build_dataset  # noqa: E402
from wildfire.modeling.learned import parallel  # noqa: E402
from wildfire.modeling.learned import train as tr  # noqa: E402
from wildfire.modeling.learned.jepa import pretrain  # noqa: E402
from wildfire.modeling.learned.tensor_cache import TensorCache  # noqa: E402
from wildfire.modeling.tensors import TensorSpec, fit_normalization, stack_inputs  # noqa: E402

SPEC = TensorSpec.model_validate(
    yaml.safe_load((REPO / "configs/tensor_spec_example.yaml").read_text())
)


@pytest.fixture(scope="module")
def ds(tmp_path_factory: pytest.TempPathFactory) -> tuple[DataPaths, Path, Path]:
    paths = DataPaths(tmp_path_factory.mktemp("parload") / "data")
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


def test_load_workers_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(parallel.ENV, raising=False)
    monkeypatch.delenv("SLURM_CPUS_PER_TASK", raising=False)
    assert parallel.load_workers() == 1
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "2")
    assert parallel.load_workers() == min(2, __import__("os").cpu_count() or 1)
    monkeypatch.setenv(parallel.ENV, "1")
    assert parallel.load_workers() == 1


def test_parallel_norm_and_load_match_serial(
    ds: tuple[DataPaths, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths, index, _ = ds
    entries = read_index(index)
    serial_norm = fit_normalization(
        stack_inputs(load_scene(paths.root / e.scene_dir).inputs(), SPEC) for e in entries
    )
    monkeypatch.setenv(parallel.ENV, "2")
    par_norm = tr.fit_norm_parallel(paths.root, SPEC, entries)
    assert par_norm == serial_norm  # bit-identical floats

    def load(workers: str, root: Path) -> list[tr._Sample]:
        monkeypatch.setenv(parallel.ENV, workers)
        cache = TensorCache(root)
        return tr._load(entries, paths.root, SPEC, serial_norm, 24, None, cache=cache)

    a = load("1", tmp_path / "a")
    b = load("2", tmp_path / "b")
    assert [s.scene_id for s in a] == [s.scene_id for s in b] == [e.scene_id for e in entries]
    for sa, sb in zip(a, b, strict=True):
        assert isinstance(sb.x, np.memmap)
        np.testing.assert_array_equal(np.asarray(sa.x), np.asarray(sb.x))
        np.testing.assert_array_equal(sa.y, sb.y)
        np.testing.assert_array_equal(sa.m, sb.m)
        np.testing.assert_array_equal(sa.cur, sb.cur)


def test_parallel_jepa_pretraining_matches_serial(
    ds: tuple[DataPaths, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths, index, split = ds
    runs = []
    for workers in ("1", "2"):
        monkeypatch.setenv(parallel.ENV, workers)
        run = pretrain(index, paths.root, split, JEPA_SPEC, JEPA_CFG, tmp_path / workers)
        runs.append(json.loads((run / "run.json").read_text()))
    hist = [[{k: v for k, v in h.items() if k != "seconds"} for h in r["history"]] for r in runs]
    assert hist[0] == hist[1]
    assert runs[0]["pretrain_scenes"] == runs[1]["pretrain_scenes"]
