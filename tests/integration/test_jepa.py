"""Multimodal JEPA: pretraining leakage guards, determinism, features -> downstream U-Net."""

from __future__ import annotations

import json
import shutil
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
from wildfire.modeling.learned.features import FeatureSpec, jepa_dir  # noqa: E402
from wildfire.modeling.learned.jepa import (  # noqa: E402
    JEPAConfig,
    MultimodalTokenizer,
    extract_features,
    masked_prediction_loss,
    pretrain,
    sample_masks,
)
from wildfire.modeling.learned.layout import ModalityLayout  # noqa: E402
from wildfire.modeling.learned.train import LeakageError, TrainConfig, train  # noqa: E402
from wildfire.modeling.registry import create_model  # noqa: E402
from wildfire.modeling.tensors import ChannelSpec, TensorSpec  # noqa: E402

SPEC = TensorSpec.model_validate(
    {
        **yaml.safe_load((REPO / "configs/tensor_spec_example.yaml").read_text()),
        "modalities": {
            "terrain": ["elevation", "slope", "aspect"],
            "fuels": ["fuels"],
            "optical": ["optical_red"],
            "fire": ["active_fire"],
        },
    }
)
CFG = JEPAConfig(
    patch=8,
    crop=32,
    dim=32,
    depth=1,
    heads=2,
    predictor_dim=16,
    predictor_depth=1,
    n_blocks=2,
    epochs=2,
    crops_per_epoch=8,
    batch_size=4,
    val_fire_fraction=0.0,
)


@pytest.fixture(scope="module")
def ds(tmp_path_factory: pytest.TempPathFactory) -> tuple[DataPaths, Path, Path]:
    paths = DataPaths(tmp_path_factory.mktemp("jepa") / "data")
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


def _unet_jepa(name: str) -> TrainConfig:
    return TrainConfig.model_validate(
        {
            "horizon_h": 24,
            "epochs": 1,
            "patch_size": 32,
            "patches_per_epoch": 4,
            "batch_size": 4,
            "unet_base": 8,
            "unet_depth": 2,
            "val_fire_fraction": 0.0,
            "extra_features": [{"kind": "jepa_pca", "n_components": 4, "jepa_features": name}],
        }
    )


def test_pretrain_features_downstream(ds: tuple[DataPaths, Path, Path], tmp_path: Path) -> None:
    paths, index, split = ds
    run = pretrain(index, paths.root, split, SPEC, CFG, tmp_path / "jepa")
    meta = json.loads((run / "run.json").read_text())
    test_ids = json.loads(split.read_text())["test"]
    assert meta["pretrain_scenes"] and not set(meta["pretrain_scenes"]) & set(test_ids)
    assert meta["token_modalities"] == ["terrain", "fuels", "optical", "fire"]
    assert len(meta["history"]) == 2 and np.isfinite(meta["history"][-1]["loss"])
    assert meta["history"][-1]["target_std"] > 0
    assert {f"loss_{m}" for m in meta["token_modalities"]} <= set(meta["history"][-1])

    entries = read_index(index)
    out = extract_features(run, paths.root, entries, jepa_dir(paths.root, "t"))
    z = np.load(out / f"{entries[0].scene_id}.npz")
    h, w = load_scene(paths.root / entries[0].scene_dir).spec.grid.shape
    assert z["tokens"].shape == (CFG.dim, -(-h // CFG.crop) * 4, -(-w // CFG.crop) * 4)
    assert z["valid"].any() and np.isfinite(z["tokens"]).all()

    unet = train(index, paths.root, split, SPEC, _unet_jepa("t"), tmp_path / "unet")
    assert json.loads((unet / "run.json").read_text())["extra_channels"][-1] == "jepa.__valid__"
    model = create_model("learned", run_dir=str(unet))
    test_scene = load_scene(
        paths.root / next(e.scene_dir for e in entries if e.scene_id == test_ids[0])
    )
    pred = model.predict(test_scene.inputs(), 24)
    assert pred.values.shape == test_scene.spec.grid.shape and np.isfinite(pred.values).all()


def test_features_from_encoder_that_saw_test_scenes_refused(
    ds: tuple[DataPaths, Path, Path], tmp_path: Path
) -> None:
    paths, index, split = ds
    run = pretrain(index, paths.root, split, SPEC, CFG, tmp_path / "jepa")
    entries = read_index(index)
    leaky = jepa_dir(paths.root, "leaky")
    extract_features(run, paths.root, entries, leaky)
    src = json.loads((leaky / "source.json").read_text())
    src["pretrain_scenes"] += json.loads(split.read_text())["test"]
    (leaky / "source.json").write_text(json.dumps(src))
    with pytest.raises(LeakageError, match="pretrained on val/test"):
        train(index, paths.root, split, SPEC, _unet_jepa("leaky"), tmp_path / "unet")
    shutil.rmtree(leaky)


def test_leaky_split_refused(ds: tuple[DataPaths, Path, Path], tmp_path: Path) -> None:
    paths, index, split = ds
    s = json.loads(split.read_text())
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"train": s["train"] + s["test"], "test": s["test"]}))
    with pytest.raises(LeakageError):
        pretrain(index, paths.root, bad, SPEC, CFG, tmp_path / "x")


def test_cpu_pretraining_is_deterministic(ds: tuple[DataPaths, Path, Path], tmp_path: Path) -> None:
    paths, index, split = ds
    a = pretrain(index, paths.root, split, SPEC, CFG, tmp_path / "a")
    b = pretrain(index, paths.root, split, SPEC, CFG, tmp_path / "b")
    ha = json.loads((a / "run.json").read_text())["history"]
    hb = json.loads((b / "run.json").read_text())["history"]
    assert [h["loss"] for h in ha] == [h["loss"] for h in hb]
    assert (a / "encoder.pt").read_bytes() == (b / "encoder.pt").read_bytes()


def test_masks_hide_only_valid_tokens_and_keep_context() -> None:
    rng = np.random.default_rng(0)
    valid = rng.random((8, 3, 4, 4)) > 0.2
    ctx, tgt = sample_masks(valid, CFG.model_copy(update={"modality_drop_prob": 1.0}), rng)
    assert not (ctx & tgt).any()
    assert not (tgt & ~valid).any() and ((ctx | tgt) == valid).all()
    for i in range(len(valid)):  # a dropped modality never takes every context token
        assert ctx[i].any()


def test_film_starts_as_identity_and_conditions_on_weather() -> None:
    spec = TensorSpec(
        channels=(ChannelSpec(layer="elev", band="z"), ChannelSpec(layer="wx", band="u")),
        modalities={"terrain": ("elev",), "weather": ("wx",)},
    )
    names = ("elev.z", "wx.u", "elev.__valid__", "wx.__valid__")
    layout = ModalityLayout.from_spec(spec, names)
    assert layout.names == ("terrain",) and layout.weather == (1, 3)
    tok = MultimodalTokenizer(layout, CFG)
    x = torch.ones(1, 4, 16, 16)
    calm, windy = x.clone(), x.clone()
    windy[:, 1] = 5.0
    assert torch.equal(tok(calm)[0], tok(windy)[0])
    torch.nn.init.normal_(tok.film[-1].weight)  # type: ignore[index]
    assert not torch.equal(tok(calm)[0], tok(windy)[0])


def test_jepa_feature_spec_needs_a_directory() -> None:
    with pytest.raises(ValueError, match="jepa_features"):
        FeatureSpec(kind="jepa_pca")


def test_modality_balanced_loss_counts_each_modality_equally() -> None:
    # 2 modalities x 4 tokens; modality 0 has 3 hidden tokens with error 1, modality 1 has
    # 1 hidden token with error 3 (smooth-L1 of a gap g >= 1 is g - 0.5).
    pred = torch.zeros(1, 8, 2)
    target = torch.zeros(1, 8, 2)
    target[0, :3] = 1.0
    target[0, 4] = 3.0
    selected = torch.tensor([[True, True, True, False, True, False, False, False]])
    bal, per_mod = masked_prediction_loss(pred, target, selected, 2, "modality")
    tok, _ = masked_prediction_loss(pred, target, selected, 2, "token")
    assert per_mod.tolist() == [0.5, 2.5]
    assert float(bal) == pytest.approx((0.5 + 2.5) / 2)
    assert float(tok) == pytest.approx((3 * 0.5 + 2.5) / 4)
    _, absent = masked_prediction_loss(pred, target, selected & False, 2, "modality")
    assert torch.isnan(absent).all()


def test_interrupted_pretraining_resumes_exactly(
    ds: tuple[DataPaths, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from wildfire.modeling.learned import jepa as jepa_mod
    from wildfire.modeling.learned.checkpoint import CHECKPOINT

    paths, index, split = ds
    cfg = CFG.model_copy(update={"epochs": 3})
    ref = pretrain(index, paths.root, split, SPEC, cfg, tmp_path / "ref")

    real, calls = jepa_mod._random_crops, []

    def crash_on_third(*a: object, **k: object) -> object:
        calls.append(1)
        if len(calls) == 3:
            raise KeyboardInterrupt  # job killed during epoch 3
        return real(*a, **k)  # type: ignore[arg-type]

    monkeypatch.setattr(jepa_mod, "_random_crops", crash_on_third)
    with pytest.raises(KeyboardInterrupt):
        pretrain(index, paths.root, split, SPEC, cfg, tmp_path / "run")
    assert (tmp_path / "run" / CHECKPOINT).exists()
    monkeypatch.setattr(jepa_mod, "_random_crops", real)
    run = pretrain(index, paths.root, split, SPEC, cfg, tmp_path / "run")
    assert not (run / CHECKPOINT).exists()
    assert (run / "encoder.pt").read_bytes() == (ref / "encoder.pt").read_bytes()
    h = json.loads((run / "run.json").read_text())["history"]
    assert h == json.loads((ref / "run.json").read_text())["history"]


def test_scene_features_can_hide_a_modality(
    ds: tuple[DataPaths, Path, Path], tmp_path: Path
) -> None:
    from wildfire.modeling.learned.jepa import load_encoder, scene_features
    from wildfire.modeling.tensors import stack_inputs

    paths, index, split = ds
    run = pretrain(index, paths.root, split, SPEC, CFG, tmp_path / "jepa")
    encoder, spec, norm, _ = load_encoder(run)
    e = read_index(index)[0]
    x = stack_inputs(load_scene(paths.root / e.scene_dir).inputs(), spec, norm).x
    dev = torch.device("cpu")
    full, v_full = scene_features(encoder, x, CFG, dev)
    again, _ = scene_features(encoder, x, CFG, dev, hide=())
    assert np.array_equal(full, again)  # default unchanged
    hidden, v_hidden = scene_features(encoder, x, CFG, dev, hide=["fuels"])
    assert not np.allclose(full, hidden) and np.isfinite(hidden).all()
    assert not (v_hidden & ~v_full).any()
    with pytest.raises(ValueError, match="cannot hide"):
        scene_features(encoder, x, CFG, dev, hide=["thermal"])


def test_test_scene_features_suffice_for_inference(
    ds: tuple[DataPaths, Path, Path], tmp_path: Path
) -> None:
    """Evaluation after the training features were deleted: re-extracting only the test
    scenes (``jepa-features --scenes``) is enough for the trained unet_jepa to predict."""
    from wildfire.modeling.cli import main as modeling_main

    paths, index, split = ds
    run = pretrain(index, paths.root, split, SPEC, CFG, tmp_path / "jepa")
    entries = read_index(index)
    feats = extract_features(run, paths.root, entries, jepa_dir(paths.root, "evalonly"))
    unet = train(index, paths.root, split, SPEC, _unet_jepa("evalonly"), tmp_path / "unet")
    shutil.rmtree(feats)

    test_ids = json.loads(split.read_text())["test"]
    args = ["--data-dir", str(paths.root), "jepa-features", "--run", str(run), "--index"]
    args += [str(index), "--name", "evalonly"]
    assert modeling_main([*args, "--scenes", *test_ids]) == 0
    assert sorted(p.stem for p in feats.glob("*.npz")) == sorted(test_ids)
    with pytest.raises(ValueError, match="not in the index"):
        modeling_main([*args, "--scenes", "nope"])

    model = create_model("learned", run_dir=str(unet))
    scene = load_scene(paths.root / next(e.scene_dir for e in entries if e.scene_id == test_ids[0]))
    pred = model.predict(scene.inputs(), 24)
    assert pred.values.shape == scene.spec.grid.shape and np.isfinite(pred.values).all()
