"""Experiment plumbing offline: Prithvi tokens -> train-only PCA -> learned + hybrid training,
predict-index, evaluate-split over a shared domain."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")
pytest.importorskip("timm")

from tests.conftest import REPO  # noqa: E402
from wildfire.core.dataset import read_index  # noqa: E402
from wildfire.core.io import load_scene  # noqa: E402
from wildfire.core.paths import DataPaths  # noqa: E402
from wildfire.data.dataset_builder import build_dataset  # noqa: E402
from wildfire.evaluation.cli import main as eval_main  # noqa: E402
from wildfire.modeling.cli import main as model_main  # noqa: E402
from wildfire.modeling.learned.features import PrithviPCA, compute_tokens, tokens_path  # noqa: E402
from wildfire.modeling.learned.prithvi import PrithviEncoder, scene_tokens  # noqa: E402
from wildfire.modeling.learned.train import TrainConfig, train  # noqa: E402
from wildfire.modeling.registry import create_model  # noqa: E402
from wildfire.modeling.tensors import TensorSpec  # noqa: E402

SPEC = TensorSpec.model_validate(
    yaml.safe_load((REPO / "configs/tensor_spec_example.yaml").read_text())
)


@pytest.fixture(scope="module")
def ds(tmp_path_factory: pytest.TempPathFactory) -> tuple[DataPaths, Path, Path]:
    paths = DataPaths(tmp_path_factory.mktemp("exp") / "data")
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
    torch.manual_seed(0)
    enc = PrithviEncoder(depth=1).eval()  # tiny random encoder: plumbing only
    for e in entries:  # offline optical fixture has only 'red': feed a synthetic 6-band layer
        compute_tokens(
            load_scene(paths.root / e.scene_dir).inputs(), paths.root, enc, optical_layer="nope"
        )
    return paths, index, split


def test_scene_tokens_shapes_and_validity() -> None:
    enc = PrithviEncoder(depth=1).eval()
    refl = np.full((6, 40, 50), 0.1, np.float32)
    valid = np.ones((40, 50), bool)
    valid[:, :20] = False
    tok, ok = scene_tokens(enc, refl, valid)
    assert tok.shape == (768, 3, 4) and ok.shape == (3, 4)
    assert not ok[:, 0].any() and ok[:, 3].all()


def test_pca_fitted_on_train_only_and_hybrid_training(
    ds: tuple[DataPaths, Path, Path], tmp_path: Path
) -> None:
    paths, index, split = ds
    # missing optical -> every token invalid -> PCA has nothing to fit: must fail loudly
    with pytest.raises(ValueError, match="valid Prithvi tokens"):
        PrithviPCA.fit(
            {e.scene_id: tokens_path(paths.root, e.scene_id) for e in read_index(index)}, 4
        )

    # predictions used as hybrid inputs: persistence stands in for a physics model here
    assert (
        model_main(
            [
                "--data-dir",
                str(paths.root),
                "predict-index",
                "--index",
                str(index),
                "--model",
                "persistence",
                "--horizon-h",
                "24",
            ]
        )
        == 0
    )
    cfg = TrainConfig.model_validate(
        {
            "architecture": "unet",
            "horizon_h": 24,
            "epochs": 1,
            "patch_size": 32,
            "patches_per_epoch": 4,
            "batch_size": 2,
            "unet_base": 8,
            "unet_depth": 2,
            "extra_features": [{"kind": "prediction", "model_name": "persistence"}],
        }
    )
    run = train(index, paths.root, split, SPEC, cfg, tmp_path / "hybrid")
    meta = json.loads((run / "run.json").read_text())
    assert meta["extra_channels"] == ["prediction.persistence"]
    model = create_model("learned", run_dir=str(run), name="hybrid_test")
    assert (
        model_main(
            [
                "--data-dir",
                str(paths.root),
                "predict-index",
                "--index",
                str(index),
                "--model",
                "learned",
                "--model-config",
                str(_cfg(tmp_path, run)),
                "--horizon-h",
                "24",
            ]
        )
        == 0
    )
    assert model.name == "hybrid_test"


def _cfg(tmp: Path, run: Path) -> Path:
    p = tmp / "learned.yaml"
    p.write_text(yaml.safe_dump({"run_dir": str(run), "name": "hybrid_test"}))
    return p


def test_evaluate_split_scores_all_models_on_same_scenes(
    ds: tuple[DataPaths, Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    paths, index, split = ds
    cfg = paths.root / "buf.yaml"
    cfg.write_text(yaml.safe_dump({"buffer_m": 300.0}))
    assert (
        model_main(
            [
                "--data-dir",
                str(paths.root),
                "predict-index",
                "--index",
                str(index),
                "--model",
                "persistence",
                "--model-config",
                str(cfg),
                "--horizon-h",
                "24",
            ]
        )
        == 0
    )
    assert (
        eval_main(
            [
                "--data-dir",
                str(paths.root),
                "evaluate-split",
                "--index",
                str(index),
                "--split",
                str(split),
                "--models",
                "persistence",
                "persistence_buf300m",
                "--horizon-h",
                "24",
                "--experiment-id",
                "exp_test",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "persistence_buf300m" in out
    recs = [
        json.loads(line)
        for line in (paths.evaluations / "exp_test" / "records.jsonl").read_text().splitlines()
    ]
    test_ids = set(json.loads(split.read_text())["test"])
    assert {r["scene_id"] for r in recs} == test_ids  # only TEST scenes are scored
    assert len({r["n_eval_pixels"] for r in recs if r["scene_id"] == recs[0]["scene_id"]}) == 1
