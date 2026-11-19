"""Reference learned models: leakage guards, determinism, predict -> evaluate. Offline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")

from tests.conftest import REPO  # noqa: E402
from wildfire.core.dataset import read_index  # noqa: E402
from wildfire.core.io import load_scene  # noqa: E402
from wildfire.core.paths import DataPaths  # noqa: E402
from wildfire.data.dataset_builder import build_dataset  # noqa: E402
from wildfire.evaluation.evaluator import evaluate  # noqa: E402
from wildfire.modeling.learned.train import (  # noqa: E402
    LeakageError,
    TrainConfig,
    split_train_val,
    train,
)
from wildfire.modeling.registry import create_model  # noqa: E402
from wildfire.modeling.tensors import NormalizationStats, TensorSpec  # noqa: E402

SPEC = TensorSpec.model_validate(
    yaml.safe_load((REPO / "configs/tensor_spec_example.yaml").read_text())
)


@pytest.fixture(scope="module")
def ds(tmp_path_factory: pytest.TempPathFactory) -> tuple[DataPaths, Path, Path]:
    paths = DataPaths(tmp_path_factory.mktemp("learn") / "data")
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


def _cfg(arch: str, **kw: object) -> TrainConfig:
    return TrainConfig.model_validate(
        {
            "architecture": arch,
            "horizon_h": 24,
            "epochs": 2,
            "patch_size": 32,
            "patches_per_epoch": 8,
            "batch_size": 4,
            "unet_base": 8,
            "unet_depth": 2,
            **kw,
        }
    )


@pytest.mark.parametrize("arch", ["pixel_logistic", "unet"])
def test_train_predict_evaluate(
    ds: tuple[DataPaths, Path, Path], tmp_path: Path, arch: str
) -> None:
    paths, index, split = ds
    run = train(index, paths.root, split, SPEC, _cfg(arch), tmp_path / arch)
    meta = json.loads((run / "run.json").read_text())
    test_ids = json.loads(split.read_text())["test"]
    assert not set(meta["fit_scenes"]) & set(test_ids)
    norm = NormalizationStats.load(run / "norm.json")
    norm.assert_not_fitted_on(test_ids)
    assert len(meta["history"]) == 2 and np.isfinite(meta["history"][-1]["train_loss"])

    model = create_model("learned", run_dir=str(run))
    test_scene = load_scene(
        paths.root / next(e.scene_dir for e in read_index(index) if e.scene_id == test_ids[0])
    )
    pred = model.predict(test_scene.inputs(), 24)
    assert pred.values.shape == test_scene.spec.grid.shape
    assert float(pred.values.min()) >= 0 and float(pred.values.max()) <= 1
    (rec,) = evaluate(test_scene, [pred], "learned_smoke")
    assert rec.model_family.value == "learned" and rec.prediction_kind.value == "probability"
    with pytest.raises(ValueError, match="trained for"):
        model.predict(test_scene.inputs(), 12)


def test_cpu_training_is_deterministic(ds: tuple[DataPaths, Path, Path], tmp_path: Path) -> None:
    paths, index, split = ds
    a = train(index, paths.root, split, SPEC, _cfg("unet"), tmp_path / "a")
    b = train(index, paths.root, split, SPEC, _cfg("unet"), tmp_path / "b")
    ha = json.loads((a / "run.json").read_text())["history"]
    hb = json.loads((b / "run.json").read_text())["history"]
    assert [h["train_loss"] for h in ha] == [h["train_loss"] for h in hb]
    assert (a / "model.pt").read_bytes() == (b / "model.pt").read_bytes()


def test_leaky_split_refused(ds: tuple[DataPaths, Path, Path], tmp_path: Path) -> None:
    paths, index, split = ds
    s = json.loads(split.read_text())
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"train": s["train"] + s["test"], "test": s["test"]}))
    with pytest.raises(LeakageError):
        train(index, paths.root, bad, SPEC, _cfg("pixel_logistic"), tmp_path / "x")


def test_validation_is_carved_by_fire(ds: tuple[DataPaths, Path, Path]) -> None:
    _, index, _ = ds
    entries = read_index(index)
    fit, val = split_train_val(entries, 0.5, seed=0)
    assert {e.fire_id for e in fit}.isdisjoint({e.fire_id for e in val})
    assert len(fit) + len(val) == len(entries) and val


@pytest.mark.parametrize("arch", ["unet", "pixel_logistic"])
def test_interrupted_training_resumes_exactly(
    ds: tuple[DataPaths, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, arch: str
) -> None:
    from wildfire.modeling.learned import train as train_mod
    from wildfire.modeling.learned.checkpoint import CHECKPOINT, CheckpointMismatch

    paths, index, split = ds
    cfg = _cfg(arch, epochs=3)
    ref = train(index, paths.root, split, SPEC, cfg, tmp_path / "ref")

    real, calls = train_mod._patches, []

    def crash_on_third(*a: object, **k: object) -> object:
        calls.append(1)
        if len(calls) == 3:
            raise KeyboardInterrupt  # job killed during epoch 3
        return real(*a, **k)  # type: ignore[arg-type]

    monkeypatch.setattr(train_mod, "_patches", crash_on_third)
    with pytest.raises(KeyboardInterrupt):
        train(index, paths.root, split, SPEC, cfg, tmp_path / "run")
    assert (tmp_path / "run" / CHECKPOINT).exists()
    monkeypatch.setattr(train_mod, "_patches", real)
    with pytest.raises(CheckpointMismatch):  # a changed setup never resumes silently
        train(index, paths.root, split, SPEC, _cfg(arch, epochs=3, lr=0.01), tmp_path / "run")
    run = train(index, paths.root, split, SPEC, cfg, tmp_path / "run")
    assert not (run / CHECKPOINT).exists()
    assert (run / "model.pt").read_bytes() == (ref / "model.pt").read_bytes()
    ha = json.loads((run / "run.json").read_text())["history"]
    assert ha == json.loads((ref / "run.json").read_text())["history"]
