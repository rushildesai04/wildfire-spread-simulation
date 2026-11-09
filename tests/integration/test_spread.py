"""Train-fitted spread baselines (modeling/spread) and the evaluator additions they rely on:
geometry, leakage guards, decision threshold, far-front metrics, binary ECE. Offline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tests.conftest import REPO
from wildfire.core.dataset import read_index
from wildfire.core.io import load_scene
from wildfire.core.paths import DataPaths
from wildfire.data.dataset_builder import build_dataset
from wildfire.evaluation.evaluator import FAR_FROM_FIRE_M, evaluate
from wildfire.modeling.baselines import PersistenceBaseline
from wildfire.modeling.registry import create_model
from wildfire.modeling.spread.features import FEATURE_NAMES, fire_geometry, spread_features
from wildfire.modeling.spread.fit import (
    SpreadLeakageError,
    fit_capsule,
    fit_logistic,
    load_fit_data,
    write_run,
)
from wildfire.modeling.spread.models import capsule_dilate, capsule_kernel


@pytest.fixture(scope="module")
def ds(tmp_path_factory: pytest.TempPathFactory) -> tuple[DataPaths, Path, Path]:
    paths = DataPaths(tmp_path_factory.mktemp("spread") / "data")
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


def _test_scene(paths: DataPaths, index: Path):  # type: ignore[no-untyped-def]
    (e,) = [e for e in read_index(index) if e.fire_id == "fixture_fire_b"]
    return load_scene(paths.root / e.scene_dir)


# ------------------------------------------------------------------------- geometry
def test_fire_geometry_offsets_point_away_from_fire() -> None:
    burning = np.zeros((21, 21), bool)
    burning[10, 10] = True
    dist, east, north = fire_geometry(burning, 60.0)
    assert dist[10, 10] == 0
    assert dist[10, 15] == pytest.approx(0.3)  # 5 px east = 300 m
    assert east[10, 15] == 300 and north[10, 15] == 0
    assert north[5, 10] == 300  # row decreases northwards
    assert east[10, 5] == -300


def test_capsule_kernel_stretches_downwind_only() -> None:
    disk = capsule_kernel(120.0, 0.0, 5.0, 0.0, 60.0)
    assert disk.shape == (5, 5) and disk[2, 2] == 1 and disk.sum() == 13  # radius-2 disk
    k = capsule_kernel(120.0, 600.0, 5.0, 0.0, 60.0)  # wind towards east
    half = k.shape[0] // 2
    row = k[half]
    assert row[half + 12] == 1  # 600 + 120 m east reached
    assert row[half - 2] == 1 and row[half - 3] == 0  # upwind only the base radius
    assert k[:, half].sum() == 5  # flank = base radius


def test_capsule_dilate_moves_mass_downwind() -> None:
    burning = np.zeros((41, 41), bool)
    burning[20, 20] = True
    north = capsule_dilate(burning, 60.0, 600.0, 0.0, 4.0, 60.0)  # wind towards north
    rows = np.flatnonzero(north.any(axis=1))
    assert rows.min() == 20 - 11 and rows.max() == 21  # extends up (north), 1 px down
    assert not capsule_dilate(np.zeros((5, 5), bool), 60.0, 0.0, 0.0, 0.0, 60.0).any()


# --------------------------------------------------------------------------- models
def test_features_are_finite_and_named(ds: tuple[DataPaths, Path, Path]) -> None:
    paths, index, _ = ds
    x, names = spread_features(_test_scene(paths, index).inputs())
    assert names == FEATURE_NAMES and x.shape[0] == len(names)
    assert np.isfinite(x).all()


def test_fit_predict_evaluate_logistic(ds: tuple[DataPaths, Path, Path], tmp_path: Path) -> None:
    paths, index, split = ds
    fd = load_fit_data(paths.root, index, split, 24.0)
    run = fit_logistic(fd, "front_logistic-t")
    assert run["fit_fires"] == ["fixture_fire_a"]
    assert not set(run["fit_scenes"]) & set(json.loads(split.read_text())["test"])
    thr = run["params"]["decision_threshold"]
    assert 0 < thr < 1
    model = create_model("spread", run_dir=str(write_run(run, tmp_path / "lr")))
    scene = _test_scene(paths, index)
    pred = model.predict(scene.inputs(), 24.0)
    assert pred.meta.kind.value == "probability" and pred.meta.params["decision_threshold"] == thr
    (rec,) = evaluate(scene, [pred], "t")
    assert rec.threshold == thr  # evaluator honours the train-chosen operating point
    assert rec.metrics["ece"] is not None
    with pytest.raises(ValueError, match="fitted for"):
        model.predict(scene.inputs(), 12.0)


def test_fit_capsule_grid_contains_isotropic(ds: tuple[DataPaths, Path, Path]) -> None:
    paths, index, split = ds
    fd = load_fit_data(paths.root, index, split, 24.0)
    iso = fit_capsule(fd, "buffer_tuned-t", wind=False)
    assert iso["params"]["k_m_per_ms"] == 0.0
    assert all(key.endswith("|0") for key in iso["grid_scores"])
    windy = fit_capsule(fd, "wind_buffer-t", wind=True)
    assert windy["train_new_iou"] >= iso["train_new_iou"]  # superset of the isotropic grid


def test_fit_refuses_shared_fire(ds: tuple[DataPaths, Path, Path], tmp_path: Path) -> None:
    paths, index, _ = ds
    entries = read_index(index)
    a = [e.scene_id for e in entries if e.fire_id == "fixture_fire_a"]
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"train": a[:1], "test": a[1:]}))
    with pytest.raises(SpreadLeakageError, match="fires in both"):
        load_fit_data(paths.root, index, bad, 24.0)


def test_physics_feature_requires_stored_prediction(
    ds: tuple[DataPaths, Path, Path],
) -> None:
    paths, index, split = ds
    fd = load_fit_data(paths.root, index, split, 24.0)
    with pytest.raises(FileNotFoundError, match="physics prediction missing"):
        fit_logistic(fd, "front_logistic_phys-t", physics_model="pyretechnics")


# ------------------------------------------------------------------------ evaluator
def test_far_domain_and_binary_ece(ds: tuple[DataPaths, Path, Path]) -> None:
    paths, index, _ = ds
    scene = _test_scene(paths, index)
    small = PersistenceBaseline(buffer_m=FAR_FROM_FIRE_M - 120.0).predict(scene.inputs(), 24.0)
    (rec,) = evaluate(scene, [small], "t")
    m = rec.metrics
    assert m["ece"] is None  # binary forecast: ECE would just repeat Brier
    assert m["far_tp"] == 0 and m["far_fp"] == 0  # a sub-500 m buffer cannot reach far cells
    assert m["far_n_eval_pixels"] < m["new_n_eval_pixels"]


def test_irls_recovers_coefficients_and_handles_scale() -> None:
    """Regression for the 2026-11-09 divergence: damped Newton on badly scaled features."""
    from wildfire.modeling.spread.fit import _irls

    rng = np.random.default_rng(0)
    x = rng.normal(size=(20_000, 3))
    x[:, 2] *= 400.0  # rare/ill-scaled column, like a sparse fuel indicator standardised
    true = np.array([1.5, -2.0, 0.004])
    y = (rng.random(20_000) < 1 / (1 + np.exp(-(x @ true - 1.0)))).astype(float)
    coef, intercept = _irls(x, y, np.ones(len(y)), l2=1e-6)
    assert np.allclose(coef, true, rtol=0.1) and abs(intercept + 1.0) < 0.1
