"""Temporal (future-latent) JEPA objective, VICReg regulariser and the extra pretraining pool
(review 2026-11-19 M3/M4). Offline fixtures; all options are opt-in."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")

from tests.conftest import REPO  # noqa: E402
from wildfire.core.dataset import append_entries, read_index  # noqa: E402
from wildfire.core.paths import DataPaths  # noqa: E402
from wildfire.data.dataset_builder import build_dataset  # noqa: E402
from wildfire.modeling.learned.jepa import (  # noqa: E402
    JEPAConfig,
    JEPAPredictor,
    future_stack,
    load_encoder,
    pretrain,
    vicreg_terms,
)
from wildfire.modeling.learned.train import LeakageError  # noqa: E402
from wildfire.modeling.tensors import TensorSpec  # noqa: E402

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
BASE = dict(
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
    paths = DataPaths(tmp_path_factory.mktemp("jepa_t") / "data")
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


def test_future_stack_swaps_only_the_fire_band() -> None:
    names = ["elevation.elevation", "active_fire.active_fire", "active_fire.__valid__"]
    x = np.stack([np.full((4, 4), 7.0), np.zeros((4, 4)), np.ones((4, 4))]).astype(np.float32)
    fut = np.zeros((4, 4), bool)
    fut[1, 2] = True
    out = future_stack(x, names, fut, "active_fire")
    assert out[1, 1, 2] == 1 and out[1].sum() == 1
    assert np.array_equal(out[0], x[0]) and np.array_equal(out[2], x[2])  # validity untouched
    assert x[1].sum() == 0  # input not modified
    with pytest.raises(ValueError, match="no channel"):
        future_stack(x, names, fut, "goes_fire")


def test_vicreg_penalises_collapse() -> None:
    g = torch.Generator().manual_seed(0)
    collapsed = torch.ones(256, 16)
    spread = torch.randn(256, 16, generator=g) * 2.0
    assert vicreg_terms(collapsed) > 20.0  # every dimension below unit std
    assert vicreg_terms(spread) < 1.0


def test_query_predictor_shapes_and_isolation() -> None:
    cfg = JEPAConfig(**BASE)  # type: ignore[arg-type]
    pred = JEPAPredictor(cfg)
    z = torch.randn(2, 10, cfg.dim)
    ctx = torch.ones(2, 10, dtype=torch.bool)
    q_embed = torch.randn(4, cfg.dim)
    qvalid = torch.ones(2, 4, dtype=torch.bool)
    out = pred.forward_queries(z, ctx, q_embed, qvalid)
    assert out.shape == (2, 4, cfg.dim)
    # queries never see each other's outputs through the context: changing the context changes
    # the prediction (it is conditioned on the present), so the objective is not trivial
    z2 = z.clone()
    z2[:, :5] += 5.0
    assert not torch.allclose(out, pred.forward_queries(z2, ctx, q_embed, qvalid))


@pytest.mark.parametrize("objective", ["temporal", "both"])
def test_temporal_pretrain_runs_and_loads(
    ds: tuple[DataPaths, Path, Path], tmp_path: Path, objective: str
) -> None:
    paths, index, split = ds
    cfg = JEPAConfig(**BASE, objective=objective, vicreg_weight=0.1)  # type: ignore[arg-type]
    out = pretrain(index, paths.root, split, SPEC, cfg, tmp_path / objective)
    run = json.loads((out / "run.json").read_text())
    hist = run["history"]
    assert len(hist) == 2 and all(np.isfinite(h["loss"]) for h in hist)
    assert all(np.isfinite(h["loss_temporal"]) for h in hist)
    test_ids = set(json.loads(split.read_text())["test"])
    assert not set(run["pretrain_scenes"]) & test_ids
    encoder, _, _, _ = load_encoder(out)
    assert sum(p.numel() for p in encoder.parameters()) > 0


def test_temporal_needs_a_fire_modality(ds: tuple[DataPaths, Path, Path], tmp_path: Path) -> None:
    paths, index, split = ds
    mods = {("burn" if k == "fire" else k): v for k, v in SPEC.modalities.items()}
    spec = SPEC.model_copy(update={"modalities": mods})  # no modality named "fire"
    with pytest.raises(ValueError, match="fire"):
        pretrain(index, paths.root, split, spec, JEPAConfig(**BASE, objective="temporal"), tmp_path)  # type: ignore[arg-type]


def test_extra_pool_refuses_test_scenes_and_nearby_scenes(
    ds: tuple[DataPaths, Path, Path], tmp_path: Path
) -> None:
    paths, index, split = ds
    cfg = JEPAConfig(**BASE)  # type: ignore[arg-type]
    with pytest.raises(LeakageError, match="val/test"):  # the full index holds the test fire
        pretrain(index, paths.root, split, SPEC, cfg, tmp_path / "a", extra_index=index)
    train_only = tmp_path / "extra.jsonl"
    append_entries(train_only, [e for e in read_index(index) if e.fire_id == "fixture_fire_a"])
    far = JEPAConfig(**BASE, extra_buffer_km=0.0)  # type: ignore[arg-type]
    out = pretrain(index, paths.root, split, SPEC, far, tmp_path / "b", extra_index=train_only)
    run = json.loads((out / "run.json").read_text())
    assert run["extra_pool_scenes"] == []  # already fit scenes: not counted twice
    huge = JEPAConfig(**BASE, extra_buffer_km=10_000.0)  # type: ignore[arg-type]
    with pytest.raises(LeakageError, match="within"):
        pretrain(index, paths.root, split, SPEC, huge, tmp_path / "c", extra_index=train_only)


def test_default_config_fingerprint_unchanged() -> None:
    from wildfire.modeling.learned.jepa import TEMPORAL_DEFAULTS

    dumped = JEPAConfig().model_dump(mode="json")
    assert {k: dumped[k] for k in TEMPORAL_DEFAULTS} == TEMPORAL_DEFAULTS
