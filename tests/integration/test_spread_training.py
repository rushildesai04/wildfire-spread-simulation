"""Spread-aligned training options (2026-11-19 review M1): new-burn loss domain, focal loss,
fire-front patch sampling, new-burn validation metrics. All opt-in; defaults unchanged."""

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
from wildfire.core.scoring import scoring_domains  # noqa: E402
from wildfire.data.dataset_builder import build_dataset  # noqa: E402
from wildfire.modeling.learned import train as tr  # noqa: E402
from wildfire.modeling.tensors import TensorSpec, fit_normalization, stack_inputs  # noqa: E402

SPEC = TensorSpec.model_validate(
    yaml.safe_load((REPO / "configs/tensor_spec_example.yaml").read_text())
)


@pytest.fixture(scope="module")
def ds(tmp_path_factory: pytest.TempPathFactory) -> tuple[DataPaths, Path, Path]:
    paths = DataPaths(tmp_path_factory.mktemp("spreadtrain") / "data")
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


def _samples(ds: tuple[DataPaths, Path, Path], **kw: object) -> list[tr._Sample]:
    paths, index, _ = ds
    entries = read_index(index)
    norm = fit_normalization(
        stack_inputs(load_scene(paths.root / e.scene_dir).inputs(), SPEC) for e in entries
    )
    return tr._load(entries, paths.root, SPEC, norm, 24, None, **kw)  # type: ignore[arg-type]


def test_average_precision_matches_hand_computation() -> None:
    s = np.array([0.9, 0.8, 0.7, 0.6])
    y = np.array([1, 0, 1, 0], bool)
    assert tr.average_precision(s, y) == pytest.approx(1.0 * 0.5 + (2 / 3) * 0.5)
    assert tr.average_precision(s, np.zeros(4, bool)) is None
    # ties form one step: both at 0.5 -> precision 0.5 at recall 1
    assert tr.average_precision(np.array([0.5, 0.5]), np.array([1, 0], bool)) == 0.5


def test_focal_reduces_to_bce_at_gamma_zero() -> None:
    g = torch.Generator().manual_seed(0)
    logits, y = torch.randn(2, 1, 8, 8, generator=g), (torch.rand(2, 1, 8, 8, generator=g) > 0.7)
    m = torch.ones_like(logits)
    a = tr._masked_bce(logits, y.float(), m, 3.0)
    b = tr._masked_bce(logits, y.float(), m, 3.0, focal_gamma=0.0)
    c = tr._masked_bce(logits, y.float(), m, 3.0, focal_gamma=2.0)
    assert torch.allclose(a, b) and c < a  # focal down-weights easy cells


def test_sample_domains_match_the_evaluator(ds: tuple[DataPaths, Path, Path]) -> None:
    paths, index, _ = ds
    for s, e in zip(_samples(ds), read_index(index), strict=True):
        dom = scoring_domains(load_scene(paths.root / e.scene_dir), 24, [])
        assert dom.current is not None and dom.new is not None
        assert np.array_equal(s.m & s.cur_valid & ~s.cur, dom.new)  # type: ignore[operator]


def test_default_patches_unchanged_and_new_burn_weights(ds: tuple[DataPaths, Path, Path]) -> None:
    samples = _samples(ds)
    a = tr._patches(samples, 6, 32, np.random.default_rng(1))
    b = tr._patches(samples, 6, 32, np.random.default_rng(1), None, 1.0, 0.0)
    assert all(np.array_equal(u, v) for u, v in zip(a, b, strict=True))
    burning = [s for s in samples if s.cur is not None and s.cur.any()]
    assert burning, "fixture needs a scene burning at as_of"
    s = burning[0]
    h, w = s.y.shape
    _, _, wm = tr._patches([s], 1, max(h, w), np.random.default_rng(0), None, 0.0, 0.0)
    full = np.zeros_like(wm[0])
    full[:h, :w] = (s.m & s.cur_valid & ~s.cur).astype(np.float32)  # type: ignore[operator]
    assert np.array_equal(wm[0], full)  # weight 0 on burning cells = evaluator's domain


def test_front_sampling_centres_on_the_fire(ds: tuple[DataPaths, Path, Path]) -> None:
    samples = [s for s in _samples(ds, front_radius_m=300.0) if s.front is not None]
    assert samples and all(len(s.front) for s in samples)  # type: ignore[arg-type]
    s = samples[0]
    near = np.zeros(s.y.size, bool)
    near[s.front] = True  # type: ignore[index]
    near = near.reshape(s.y.shape)
    assert near.sum() < 0.5 * s.m.sum()  # the front zone is a minority of the scene

    def share_with_burning_target(front_fraction: float) -> float:
        _, y, _ = tr._patches([s], 200, 16, np.random.default_rng(0), None, 1.0, front_fraction)
        return float((y.reshape(len(y), -1).max(axis=1) > 0).mean())

    uniform, front = share_with_burning_target(0.0), share_with_burning_target(1.0)
    assert front >= 2 * uniform and front > uniform + 0.05, (uniform, front)


def test_validation_metrics_include_new_burn(ds: tuple[DataPaths, Path, Path]) -> None:
    samples = _samples(ds)
    net = tr.build_network("unet", samples[0].x.shape[0], 8, 2)
    rec = tr._evaluate(net, samples, 4, torch.device("cpu"))
    assert {"val_iou", "val_new_iou", "val_new_ap"} <= set(rec)
    assert rec["val_new_ap"] is None or 0.0 <= rec["val_new_ap"] <= 1.0


def test_train_with_spread_options(ds: tuple[DataPaths, Path, Path], tmp_path: Path) -> None:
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
            "current_fire_weight": 0.0,
            "loss": "focal",
            "sampling": "front",
            "front_fraction": 0.8,
            "select_metric": "new_ap",
        }
    )
    out = tr.train(index, paths.root, split, SPEC, cfg, tmp_path / "run")
    run = json.loads((out / "run.json").read_text())
    assert run["config"]["loss"] == "focal" and run["config"]["current_fire_weight"] == 0.0
    assert (out / "model.pt").exists()


def test_default_config_fingerprint_is_backward_compatible() -> None:
    cfg = tr.TrainConfig.model_validate({"horizon_h": 24})
    dumped = cfg.model_dump(mode="json")
    assert {k: dumped[k] for k in tr.SPREAD_DEFAULTS} == tr.SPREAD_DEFAULTS


def test_evaluator_reports_new_burn_ap_and_area_ratio(ds: tuple[DataPaths, Path, Path]) -> None:
    from wildfire.core.prediction import PredictionKind, SpatialPrediction
    from wildfire.evaluation.evaluator import evaluate
    from wildfire.modeling.baselines import PersistenceBaseline

    paths, index, _ = ds
    scenes = [load_scene(paths.root / e.scene_dir) for e in read_index(index)]
    scene = next(
        s
        for s in scenes
        if (d := scoring_domains(s, 24, [])).new is not None and d.truth[d.new].any()
    )
    base = PersistenceBaseline().predict(scene.inputs(), 24.0)
    truth = scene.target_for_horizon(24.0).data[0].astype(np.float32)
    meta = base.meta.model_copy(update={"kind": PredictionKind.PROBABILITY, "model_name": "oracle"})
    oracle = SpatialPrediction(meta=meta, values=truth)
    half = SpatialPrediction(
        meta=meta.model_copy(update={"model_name": "double"}),
        values=np.clip(truth + np.roll(truth, 3, axis=1), 0, 1).astype(np.float32),
    )
    recs = {r.model_name: r.metrics for r in evaluate(scene, [oracle, half], "t")}
    assert recs["oracle"]["new_ap"] == pytest.approx(1.0)
    assert recs["oracle"]["new_area_ratio"] == pytest.approx(1.0)
    assert recs["double"]["new_area_ratio"] > 1.0  # over-prediction is visible
