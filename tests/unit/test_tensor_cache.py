"""Out-of-core training stacks (modeling/learned/tensor_cache.py): memmaps are bit-identical to
the in-memory path and the cache is removed afterwards. Offline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")

from tests.conftest import REPO  # noqa: E402
from wildfire.core.dataset import read_index  # noqa: E402
from wildfire.core.paths import DataPaths  # noqa: E402
from wildfire.data.dataset_builder import build_dataset  # noqa: E402
from wildfire.modeling.learned import train as tr  # noqa: E402
from wildfire.modeling.learned.tensor_cache import (  # noqa: E402
    CACHE_DIR_ENV,
    TensorCache,
    cache_root,
)
from wildfire.modeling.tensors import TensorSpec, fit_normalization, stack_inputs  # noqa: E402

SPEC = TensorSpec.model_validate(
    yaml.safe_load((REPO / "configs/tensor_spec_example.yaml").read_text())
)


def test_cache_roundtrip_and_cleanup(tmp_path: Path) -> None:
    root = tmp_path / "run" / ".cache"
    root.mkdir(parents=True)
    (root / "stale.npy").write_bytes(b"left over from an interrupted run")
    a = np.random.default_rng(0).normal(size=(3, 5, 7)).astype(np.float32)
    with TensorCache(root) as cache:
        assert not (root / "stale.npy").exists()  # never trusted
        m = cache.put("scene_1__20200101T0000Z", a)
        assert isinstance(m, np.memmap) and not m.flags.writeable
        assert m.dtype == np.float32 and np.array_equal(m, a)
        assert cache.nbytes() >= a.nbytes
        with pytest.raises(ValueError):
            cache.put("scene_1__20200101T0000Z", a)  # duplicate
        with pytest.raises(ValueError):
            cache.put("../escape", a)
    assert not root.exists()


@pytest.fixture(scope="module")
def ds(tmp_path_factory: pytest.TempPathFactory) -> tuple[DataPaths, Path, Path]:
    paths = DataPaths(tmp_path_factory.mktemp("cache") / "data")
    index = build_dataset(REPO / "configs/example_dataset_offline.yaml", paths)
    split = paths.root / "split.json"
    entries = read_index(index)
    split.write_text(
        json.dumps(
            {
                "train": [e.scene_id for e in entries if e.fire_id == "fixture_fire_a"],
                "test": [e.scene_id for e in entries if e.fire_id == "fixture_fire_b"],
            }
        )
    )
    return paths, index, split


def test_memmap_load_gives_identical_patches(
    ds: tuple[DataPaths, Path, Path], tmp_path: Path
) -> None:
    paths, index, _ = ds
    entries = [e for e in read_index(index) if e.fire_id == "fixture_fire_a"]
    from wildfire.core.io import load_scene

    norm = fit_normalization(
        stack_inputs(load_scene(paths.root / e.scene_dir).inputs(), SPEC) for e in entries
    )
    ram = tr._load(entries, paths.root, SPEC, norm, 24, None)
    with TensorCache(tmp_path / ".cache") as cache:
        mm = tr._load(entries, paths.root, SPEC, norm, 24, None, cache=cache)
        assert all(isinstance(s.x, np.memmap) for s in mm)
        for a, b in zip(ram, mm, strict=True):
            assert np.array_equal(a.x, b.x) and np.array_equal(a.y, b.y)
        pa = tr._patches(ram, 16, 32, np.random.default_rng(3))
        pb = tr._patches(mm, 16, 32, np.random.default_rng(3))
        for u, v in zip(pa, pb, strict=True):
            assert u.dtype == v.dtype and np.array_equal(u, v)
    assert not (tmp_path / ".cache").exists()


def test_train_with_cache_matches_in_memory(
    ds: tuple[DataPaths, Path, Path], tmp_path: Path
) -> None:
    paths, index, split = ds
    cfg = tr.TrainConfig.model_validate(
        {
            "architecture": "unet",
            "horizon_h": 24,
            "epochs": 2,
            "patch_size": 32,
            "patches_per_epoch": 8,
            "batch_size": 4,
            "unet_base": 8,
            "unet_depth": 2,
            "val_fire_fraction": 0.0,
        }
    )
    a = tr.train(index, paths.root, split, SPEC, cfg, tmp_path / "cached")
    b = tr._train(index, paths.root, split, SPEC, cfg, tmp_path / "ram", None)
    assert not (a / ".cache").exists()
    assert (a / "model.pt").read_bytes() == (b / "model.pt").read_bytes()
    ha = json.loads((a / "run.json").read_text())["history"]
    hb = json.loads((b / "run.json").read_text())["history"]
    assert ha == hb


def test_cache_root_default_is_run_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(CACHE_DIR_ENV, raising=False)
    assert cache_root(tmp_path / "fire" / "unet") == tmp_path / "fire" / "unet" / ".cache"
    monkeypatch.setenv(CACHE_DIR_ENV, "  ")
    assert cache_root(tmp_path / "fire" / "unet") == tmp_path / "fire" / "unet" / ".cache"


def test_cache_root_env_is_unique_per_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    base = tmp_path / "scratch"
    monkeypatch.setenv(CACHE_DIR_ENV, str(base))
    a = cache_root(tmp_path / "runs" / "fire" / "unet")
    b = cache_root(tmp_path / "runs" / "year" / "unet")
    c = cache_root(tmp_path / "clone2" / "runs" / "fire" / "unet")
    assert a.parent == base and a.name.startswith("fire_unet-")
    assert len({a, b, c}) == 3
    assert cache_root(tmp_path / "runs" / "fire" / "unet") == a  # stable across calls


def test_cache_under_env_dir_leaves_base_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = tmp_path / "scratch"
    base.mkdir()
    (base / "other_user_file").write_text("keep")
    monkeypatch.setenv(CACHE_DIR_ENV, str(base))
    root = cache_root(tmp_path / "runs" / "fire" / "unet")
    with TensorCache(root) as cache:
        cache.put("s0", np.ones((2, 3, 3), dtype=np.float32))
        assert (root / "s0.npy").exists()
    assert not root.exists()
    assert (base / "other_user_file").read_text() == "keep"


def test_train_with_env_cache_dir_matches_default(
    ds: tuple[DataPaths, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths, index, split = ds
    cfg = tr.TrainConfig.model_validate(
        {
            "architecture": "unet",
            "horizon_h": 24,
            "epochs": 2,
            "patch_size": 32,
            "patches_per_epoch": 8,
            "batch_size": 4,
            "unet_base": 8,
            "unet_depth": 2,
            "val_fire_fraction": 0.0,
        }
    )
    monkeypatch.delenv(CACHE_DIR_ENV, raising=False)
    a = tr.train(index, paths.root, split, SPEC, cfg, tmp_path / "default")
    base = tmp_path / "scratch"
    monkeypatch.setenv(CACHE_DIR_ENV, str(base))
    b = tr.train(index, paths.root, split, SPEC, cfg, tmp_path / "env")
    assert not (b / ".cache").exists()
    assert base.exists() and list(base.iterdir()) == []
    assert (a / "model.pt").read_bytes() == (b / "model.pt").read_bytes()
