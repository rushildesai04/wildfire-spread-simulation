"""Fusion model: modality layout, masked softmax fusion, FiLM, train -> predict. Offline."""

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
from wildfire.modeling.learned.layout import ModalityLayout  # noqa: E402
from wildfire.modeling.learned.networks import FusionNet, build_network  # noqa: E402
from wildfire.modeling.learned.train import TrainConfig, train  # noqa: E402
from wildfire.modeling.registry import create_model  # noqa: E402
from wildfire.modeling.tensors import TensorSpec  # noqa: E402

BASE = yaml.safe_load((REPO / "configs/tensor_spec_example.yaml").read_text())
SPEC = TensorSpec.model_validate(
    {
        **BASE,
        "modalities": {
            "terrain": ["elevation", "slope", "aspect"],
            "fuels": ["fuels"],
            "optical": ["optical_red"],
            "fire": ["active_fire"],
        },
    }
)

# Synthetic layout: channels 0-1 terrain (always valid), 2 optical + 3 its validity,
# 4-5 weather.
LAYOUT = ModalityLayout(
    names=("terrain", "optical"), channels=((0, 1), (2, 3)), valid=((), (3,)), weather=(4, 5)
)


def _x(optical_valid: bool) -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    x = torch.randn(2, 6, 16, 16, generator=g)
    x[:, 3] = 1.0 if optical_valid else 0.0
    return x


def test_layout_groups_extras_and_round_trips() -> None:
    names = ["elevation.elevation", "optical_red.red", "optical_red.__valid__", "slope.slope"]
    extras = ["prithvi.pc0", "prithvi.__valid__", "prediction.pyretechnics"]
    layout = ModalityLayout.from_spec(SPEC, names, extras)  # fuels, fire: no channels -> skipped
    assert layout.names == ("terrain", "optical", "prithvi", "prediction")
    assert layout.channels == ((0, 3), (1, 2), (4, 5), (6,))
    assert layout.valid == ((), (2,), (5,), ())
    assert layout.n_channels == 7
    assert ModalityLayout.from_dict(json.loads(json.dumps(layout.to_dict()))) == layout


def test_weights_respect_availability_and_drop() -> None:
    net = FusionNet(LAYOUT, base=8, depth=2).eval()
    _, w = net.fuse(_x(optical_valid=True))
    assert torch.allclose(w.sum(dim=1), torch.ones(2, 16, 16))
    _, w = net.fuse(_x(optical_valid=False))  # cloudy optical gets no weight
    assert torch.equal(w[:, 1], torch.zeros(2, 16, 16)) and torch.allclose(w[:, 0], torch.ones(1))
    _, w = net.fuse(_x(optical_valid=True), drop=["terrain"])
    assert torch.equal(w[:, 0], torch.zeros(2, 16, 16))
    with pytest.raises(ValueError, match="unknown modalities"):
        net.fuse(_x(True), drop=["thermal"])


def test_film_starts_as_identity_and_output_shape() -> None:
    net = FusionNet(LAYOUT, base=8, depth=2).eval()
    x = _x(True)
    fused, _ = net.fuse(x)
    x2 = x.clone()
    x2[:, 4:] += 5.0  # different weather, same everything else
    assert torch.allclose(fused, net.fuse(x2)[0])  # zero-initialised FiLM
    assert net(x).shape == (2, 1, 16, 16)


def test_modality_dropout_only_in_training_and_never_all() -> None:
    net = FusionNet(LAYOUT, base=8, depth=2, modality_dropout=0.99)
    x = torch.zeros(64, 6, 4, 4)
    net.train()
    mask = net._drop_mask(x, ())
    assert mask.any() and not mask.all(dim=1).any()
    net.eval()
    assert not net._drop_mask(x, ()).any()


def test_build_network_checks_layout() -> None:
    with pytest.raises(ValueError, match="needs a ModalityLayout"):
        build_network("fusion", 6)
    with pytest.raises(ValueError, match="covers 6 channels"):
        build_network("fusion", 7, layout=LAYOUT)


@pytest.fixture(scope="module")
def ds(tmp_path_factory: pytest.TempPathFactory) -> tuple[DataPaths, Path, Path]:
    paths = DataPaths(tmp_path_factory.mktemp("fusion") / "data")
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


def _cfg(**kw: object) -> TrainConfig:
    return TrainConfig.model_validate(
        {
            "architecture": "fusion",
            "horizon_h": 24,
            "epochs": 2,
            "patch_size": 32,
            "patches_per_epoch": 8,
            "batch_size": 4,
            "unet_base": 8,
            "unet_depth": 2,
            "modality_dropout": 0.3,
            "device": "cpu",
            **kw,
        }
    )


def test_fusion_train_predict_evaluate(ds: tuple[DataPaths, Path, Path], tmp_path: Path) -> None:
    paths, index, split = ds
    run = train(index, paths.root, split, SPEC, _cfg(), tmp_path / "fusion")
    meta = json.loads((run / "run.json").read_text())
    assert meta["modality_layout"]["names"] == ["terrain", "fuels", "optical", "fire"]
    assert np.isfinite(meta["history"][-1]["train_loss"])
    test_id = json.loads(split.read_text())["test"][0]
    scene = load_scene(
        paths.root / next(e.scene_dir for e in read_index(index) if e.scene_id == test_id)
    )
    pred = create_model("learned", run_dir=str(run)).predict(scene.inputs(), 24)
    assert pred.values.shape == scene.spec.grid.shape
    assert 0 <= float(pred.values.min()) <= float(pred.values.max()) <= 1
    (rec,) = evaluate(scene, [pred], "fusion_smoke")
    assert rec.model_family.value == "learned"

    # Inference-time ablation: hiding a modality changes the prediction and is recorded.
    ablated = create_model("learned", run_dir=str(run), name="abl", drop=["terrain"])
    p2 = ablated.predict(scene.inputs(), 24)
    assert p2.meta.params["drop"] == ["terrain"] and "drop-terrain" in p2.meta.model_version
    assert 0 <= float(p2.values.min()) <= float(p2.values.max()) <= 1
    assert not np.array_equal(p2.values, pred.values)
    with pytest.raises(ValueError, match="cannot drop"):
        create_model("learned", run_dir=str(run), drop=["thermal"])


def test_drop_needs_a_fusion_model(ds: tuple[DataPaths, Path, Path], tmp_path: Path) -> None:
    paths, index, split = ds
    run = train(index, paths.root, split, SPEC, _cfg(architecture="unet"), tmp_path / "unet")
    with pytest.raises(ValueError, match="needs a fusion model"):
        create_model("learned", run_dir=str(run), drop=["terrain"])


def test_fusion_is_deterministic_on_cpu(ds: tuple[DataPaths, Path, Path], tmp_path: Path) -> None:
    paths, index, split = ds
    a = train(index, paths.root, split, SPEC, _cfg(), tmp_path / "a")
    b = train(index, paths.root, split, SPEC, _cfg(), tmp_path / "b")
    assert (a / "model.pt").read_bytes() == (b / "model.pt").read_bytes()


def test_fusion_needs_modalities(ds: tuple[DataPaths, Path, Path], tmp_path: Path) -> None:
    paths, index, split = ds
    plain = TensorSpec.model_validate(BASE)
    with pytest.raises(ValueError, match="'modalities'"):
        train(index, paths.root, split, plain, _cfg(), tmp_path / "x")
