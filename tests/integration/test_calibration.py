"""Validation-tuned thresholds and seed ensembles of learned models. Offline."""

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
from wildfire.modeling.learned.calibrate import (  # noqa: E402
    THRESHOLD_FILE,
    CalibrationLeakageError,
    calibrate_run,
    load_threshold,
)
from wildfire.modeling.learned.train import TrainConfig, train  # noqa: E402
from wildfire.modeling.registry import create_model  # noqa: E402
from wildfire.modeling.tensors import TensorSpec  # noqa: E402

SPEC = TensorSpec.model_validate(
    yaml.safe_load((REPO / "configs/tensor_spec_example.yaml").read_text())
)


def _cfg(seed: int = 0) -> TrainConfig:
    return TrainConfig.model_validate(
        {
            "architecture": "unet",
            "horizon_h": 24,
            "epochs": 1,
            "patch_size": 32,
            "patches_per_epoch": 4,
            "batch_size": 4,
            "unet_base": 8,
            "unet_depth": 2,
            "val_fire_fraction": 0.5,  # two training fires: one becomes validation
            "seed": seed,
        }
    )


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> tuple[DataPaths, Path, list[Path]]:
    """Two seeds trained on both fixture fires (no test scenes), one fire validates."""
    tmp = tmp_path_factory.mktemp("cal")
    paths = DataPaths(tmp / "data")
    index = build_dataset(REPO / "configs/example_dataset_offline.yaml", paths)
    split = paths.root / "split.json"
    split.write_text(json.dumps({"train": [e.scene_id for e in read_index(index)], "test": []}))
    out = [train(index, paths.root, split, SPEC, _cfg(s), tmp / f"unet_s{s}") for s in (0, 1)]
    return paths, index, out


def test_train_writes_validation_threshold(runs: tuple[DataPaths, Path, list[Path]]) -> None:
    paths, index, (run, _) = runs
    meta = json.loads((run / "run.json").read_text())
    th = json.loads((run / THRESHOLD_FILE).read_text())
    assert meta["val_scenes"], "fixture must have validation scenes"
    assert 0 < th["threshold"] < 1
    assert th["val_scenes_scored"], "fixture validation fire must burn at as_of"
    assert set(th["val_scenes_scored"]) | set(th["val_scenes_skipped_no_fire"]) == set(
        meta["val_scenes"]
    )
    assert not set(th["val_scenes_scored"]) & set(meta["fit_scenes"])
    # Deterministic: recomputing gives the same curve and threshold.
    again = calibrate_run(run, paths.root, index, write=False)
    assert again["curve"] == th["curve"] and again["threshold"] == th["threshold"]


def test_calibration_matches_the_evaluator(runs: tuple[DataPaths, Path, list[Path]]) -> None:
    """The pooled curve uses the evaluator's new-burn counts at every threshold."""
    paths, index, (run, _) = runs
    th = json.loads((run / THRESHOLD_FILE).read_text())
    entries = {e.scene_id: e for e in read_index(index)}
    model = create_model("learned", run_dir=str(run))
    tp = fp = fn = 0
    for sid in th["val_scenes_scored"]:
        scene = load_scene(paths.root / entries[sid].scene_dir)
        (rec,) = evaluate(scene, [model.predict(scene.inputs(), 24)], "x", threshold=0.5)
        tp, fp, fn = (
            tp + rec.metrics["new_tp"],
            fp + rec.metrics["new_fp"],
            fn + rec.metrics["new_fn"],
        )
    want = tp / (tp + fp + fn) if tp + fp + fn else None
    assert th["curve"]["0.500"] == pytest.approx(want)


def test_calibration_refuses_test_scenes_in_validation(
    runs: tuple[DataPaths, Path, list[Path]], tmp_path: Path
) -> None:
    paths, index, (run, _) = runs
    bad = tmp_path / "bad"
    bad.mkdir()
    for f in ("model.pt", "norm.json"):
        (bad / f).write_bytes((run / f).read_bytes())
    meta = json.loads((run / "run.json").read_text())
    meta["test_scenes_excluded"] = meta["val_scenes"][:1]
    (bad / "run.json").write_text(json.dumps(meta))
    with pytest.raises(CalibrationLeakageError, match="TEST"):
        calibrate_run(bad, paths.root, index)


def test_calibrated_flag_is_opt_in(runs: tuple[DataPaths, Path, list[Path]]) -> None:
    paths, index, (run, _) = runs
    scene = load_scene(paths.root / read_index(index)[0].scene_dir)
    plain = create_model("learned", run_dir=str(run)).predict(scene.inputs(), 24)
    cal = create_model("learned", run_dir=str(run), calibrated=True).predict(scene.inputs(), 24)
    assert "decision_threshold" not in plain.meta.params
    thr = json.loads((run / THRESHOLD_FILE).read_text())["threshold"]
    assert cal.meta.params["decision_threshold"] == thr
    assert np.array_equal(plain.values, cal.values)
    (rec,) = evaluate(scene, [cal], "x")
    assert rec.threshold == thr


def test_stale_threshold_is_refused(runs: tuple[DataPaths, Path, list[Path]]) -> None:
    _, _, (run, _) = runs
    with pytest.raises(ValueError, match="calibrated for weights"):
        load_threshold(run, "not-these-weights")


def test_ensemble_averages_members(runs: tuple[DataPaths, Path, list[Path]]) -> None:
    paths, index, members = runs
    scene = load_scene(paths.root / read_index(index)[0].scene_dir)
    ps = [create_model("learned", run_dir=str(r)).predict(scene.inputs(), 24) for r in members]
    ens = create_model("learned_ensemble", run_dirs=[str(r) for r in members], name="unet_ens")
    p = ens.predict(scene.inputs(), 24)
    np.testing.assert_allclose(p.values, (ps[0].values + ps[1].values) / 2, atol=1e-6)
    assert p.meta.model_name == "unet_ens" and "decision_threshold" not in p.meta.params
    cal = create_model(
        "learned_ensemble", run_dirs=[str(r) for r in members], name="unet_ens_cal", calibrated=True
    ).predict(scene.inputs(), 24)
    ths = [json.loads((r / THRESHOLD_FILE).read_text())["threshold"] for r in members]
    assert cal.meta.params["decision_threshold"] == pytest.approx(float(np.median(ths)))
    # The two seeds validate on different fires here, which the params record.
    vals = [json.loads((r / "run.json").read_text())["val_fires"] for r in members]
    assert cal.meta.params["shared_validation"] == (vals[0] == vals[1])


def test_ensemble_needs_two_members(runs: tuple[DataPaths, Path, list[Path]]) -> None:
    _, _, members = runs
    with pytest.raises(ValueError, match="at least two"):
        create_model("learned_ensemble", run_dirs=[str(members[0])])


def test_stored_predictions_give_identical_variants(
    runs: tuple[DataPaths, Path, list[Path]], tmp_path: Path
) -> None:
    """Calibrated / ensemble variants built from saved member predictions equal fresh ones."""
    from wildfire.core.io import load_prediction, save_prediction

    paths, index, members = runs
    scene = load_scene(paths.root / read_index(index)[0].scene_dir)
    stored = []
    for i, r in enumerate(members):
        p = create_model("learned", run_dir=str(r), name=f"unet_s{i}").predict(scene.inputs(), 24)
        stored.append(load_prediction(save_prediction(p, tmp_path / f"m{i}")))
    cal = create_model("learned", run_dir=str(members[0]), name="unet_cal", calibrated=True)
    fresh, derived = cal.predict(scene.inputs(), 24), cal.from_stored(stored[0])  # type: ignore[attr-defined]
    assert derived.meta == fresh.meta and np.array_equal(derived.values, fresh.values)
    with pytest.raises(ValueError, match="is not from"):
        cal.from_stored(stored[1])  # type: ignore[attr-defined]
    ens = create_model(
        "learned_ensemble", run_dirs=[str(r) for r in members], name="e", calibrated=True
    )
    a, b = ens.predict(scene.inputs(), 24), ens.combine(stored)  # type: ignore[attr-defined]
    assert a.meta == b.meta and np.array_equal(a.values, b.values)
    with pytest.raises(ValueError, match="is not from"):
        ens.combine(stored[::-1])  # type: ignore[attr-defined]
