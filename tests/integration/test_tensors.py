"""Tensorisation and train-only normalisation on real (offline) scenes."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from tests.conftest import REPO
from wildfire.core.dataset import read_index
from wildfire.core.io import load_scene
from wildfire.core.paths import DataPaths
from wildfire.data.dataset_builder import build_dataset
from wildfire.evaluation.cli import main as eval_main
from wildfire.modeling.cli import main as model_main
from wildfire.modeling.tensors import (
    ChannelSpec,
    NormalizationStats,
    TensorSpec,
    fit_normalization,
    modality_channels,
    stack_inputs,
    training_pair,
)

SPEC = TensorSpec.model_validate(
    yaml.safe_load((REPO / "configs/tensor_spec_example.yaml").read_text())
)


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> tuple[DataPaths, Path]:
    paths = DataPaths(tmp_path_factory.mktemp("ds") / "data")
    return paths, build_dataset(REPO / "configs/example_dataset_offline.yaml", paths)


def test_fixed_layout_even_when_layers_missing(dataset: tuple[DataPaths, Path]) -> None:
    paths, index = dataset
    entries = read_index(index)
    early = load_scene(paths.root / entries[0].scene_dir)  # optical_red not yet available
    late = load_scene(paths.root / entries[1].scene_dir)
    assert "optical_red" in early.missing and "optical_red" in late.layers
    te, tl = stack_inputs(early.inputs(), SPEC), stack_inputs(late.inputs(), SPEC)
    assert te.names == tl.names and te.x.shape == tl.x.shape
    red = te.names.index("optical_red.red")
    assert not te.valid[red].any() and (te.x[red] == 0).all()
    assert (te.x[te.names.index("optical_red.__valid__")] == 0).all()
    assert (tl.x[tl.names.index("optical_red.__valid__")] == 1).all()
    # one-hot: each valid fuel pixel has exactly one class set
    oh = [i for i, n in enumerate(tl.names) if n.startswith("fuels.fbfm40==")]
    fuel_valid = tl.valid[oh[0]]
    assert (tl.x[oh].sum(axis=0)[fuel_valid] == 1).all()
    assert tl.unknown_class_pixels == 0


def test_normalisation_fitted_on_train_only(
    dataset: tuple[DataPaths, Path], tmp_path: Path
) -> None:
    paths, index = dataset
    split_path = tmp_path / "split.json"
    assert (
        eval_main(
            [
                "split",
                "--index",
                str(index),
                "--strategy",
                "held_out_fire",
                "--test-groups",
                "fixture_fire_b",
                "--out",
                str(split_path),
            ]
        )
        == 0
    )
    out = tmp_path / "norm.json"
    assert (
        model_main(
            [
                "--data-dir",
                str(paths.root),
                "fit-normalization",
                "--index",
                str(index),
                "--split",
                str(split_path),
                "--tensor-spec",
                str(REPO / "configs/tensor_spec_example.yaml"),
                "--out",
                str(out),
            ]
        )
        == 0
    )
    stats = NormalizationStats.load(out)
    split = json.loads(split_path.read_text())
    assert set(stats.fitted_on) == set(split["train"])
    with pytest.raises(ValueError, match="leakage"):
        stats.assert_not_fitted_on(split["train"][:1])
    stats.assert_not_fitted_on(split["test"])
    # one-hot and validity channels are not normalised
    i_oh = stats.names.index("fuels.fbfm40==102")
    assert stats.mean[i_oh] is None
    # applying stats to a train scene gives ~zero-mean elevation
    entry = next(e for e in read_index(index) if e.scene_id in stats.fitted_on)
    t = stack_inputs(load_scene(paths.root / entry.scene_dir).inputs(), SPEC, stats)
    e = t.names.index("elevation.elevation")
    assert abs(float(t.x[e][t.valid[e]].mean())) < 0.5


def test_fit_normalization_math() -> None:
    from wildfire.modeling.tensors import SceneTensor

    x = np.array([[[1.0, 3.0]], [[5.0, 5.0]]], np.float32)  # 2 channels, 1x2
    t = SceneTensor("a", x, np.ones_like(x, bool), ("c0", "c1"), (True, True), 0)
    stats = fit_normalization([t])
    assert stats.mean == (2.0, 5.0) and stats.std == (1.0, 0.0)
    y = stats.apply(x, ("c0", "c1"))
    np.testing.assert_allclose(y[0], [[-1.0, 1.0]])
    np.testing.assert_allclose(y[1], [[0.0, 0.0]])  # constant channel: centred, not divided by 0


def test_spec_errors(dataset: tuple[DataPaths, Path]) -> None:
    paths, index = dataset
    scene = load_scene(paths.root / read_index(index)[1].scene_dir)
    with pytest.raises(TypeError, match="one_hot"):
        stack_inputs(
            scene.inputs(), TensorSpec(channels=(ChannelSpec(layer="fuels", band="fbfm40"),))
        )
    with pytest.raises(ValueError, match="band=None"):
        stack_inputs(scene.inputs(), TensorSpec(channels=(ChannelSpec(layer="nope"),)))
    x, y, yv = training_pair(scene, SPEC, 24)
    assert y.shape == scene.spec.grid.shape and yv.all()
    assert not any(n.startswith("fire_mask_future") for n in x.names)


def test_circular_transform(dataset: tuple[DataPaths, Path, Path]) -> None:
    paths, index = dataset
    scene = load_scene(paths.root / read_index(index)[1].scene_dir)
    spec = TensorSpec(
        channels=(
            ChannelSpec(layer="aspect", band="aspect", transform="sin_deg"),
            ChannelSpec(layer="aspect", band="aspect", transform="cos_deg"),
        ),
        include_valid_channels=False,
    )
    t = stack_inputs(scene.inputs(), spec)
    assert t.names == ("aspect.aspect|sin_deg", "aspect.aspect|cos_deg")
    m = t.valid[0]
    np.testing.assert_allclose(t.x[0][m] ** 2 + t.x[1][m] ** 2, 1.0, atol=1e-5)


def test_modality_channels_groups_every_channel_once() -> None:
    spec = TensorSpec(
        channels=(ChannelSpec(layer="elev", band="z"), ChannelSpec(layer="wx", band="u")),
        modalities={"terrain": ("elev",), "weather": ("wx",)},
    )
    names = ("elev.z", "wx.u", "elev.__valid__", "wx.__valid__")
    assert modality_channels(spec, names) == {"terrain": (0, 2), "weather": (1, 3)}


def test_modalities_must_cover_layers_exactly() -> None:
    channels = (ChannelSpec(layer="elev", band="z"), ChannelSpec(layer="wx", band="u"))
    with pytest.raises(ValueError, match="ungrouped"):
        TensorSpec(channels=channels, modalities={"terrain": ("elev",)})
    with pytest.raises(ValueError, match="more than one"):
        TensorSpec(channels=channels, modalities={"a": ("elev", "wx"), "b": ("wx",)})
    with pytest.raises(ValueError, match="no modalities"):
        modality_channels(TensorSpec(channels=channels), ("elev.z",))


def test_multimodal_experiment_spec_is_grouped() -> None:
    spec = TensorSpec.model_validate(
        yaml.safe_load((REPO / "configs/experiment/tensor_optical.yaml").read_text())
    )
    assert set(spec.modalities) == {
        "terrain",
        "fuels",
        "optical",
        "fire",
        "fire_history",
        "weather",
    }
