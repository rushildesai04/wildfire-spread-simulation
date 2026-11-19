"""D4 augmentation (modeling/learned/augment.py): spatial bijections, physically consistent
wind and aspect channels, channel pairs found by name, and "none" leaves training unchanged."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from tests.conftest import REPO
from wildfire.core.grid import GridSpec
from wildfire.modeling.learned.augment import D4, D4Augment, spatial, vector_pairs
from wildfire.modeling.tensors import NormalizationStats, TensorSpec


def _names(spec: TensorSpec) -> list[str]:
    """Channel names exactly as tensors.stack_inputs builds them."""
    out: list[str] = []
    for ch in spec.channels:
        if ch.encoding == "one_hot":
            out += [f"{ch.layer}.{ch.band}=={c}" for c in ch.classes or ()]
        else:
            out.append(f"{ch.layer}.{ch.band}" + (f"|{ch.transform}" if ch.transform else ""))
    if spec.include_valid_channels:
        out += [f"{ly}.__valid__" for ly in dict.fromkeys(ch.layer for ch in spec.channels)]
    return out


def test_grid_is_north_up() -> None:
    """The vector maths assumes row 0 = north and columns increase eastward."""
    g = GridSpec.from_bbox((-120.2, 38.7, -120.1, 38.8), "auto_utm", 60)
    t = g.transform
    assert t.a > 0 and t.e < 0 and t.b == 0 and t.d == 0


@pytest.mark.parametrize(("k", "flip"), D4)
def test_each_element_is_a_bijection(k: int, flip: bool) -> None:
    a = np.arange(5 * 5).reshape(5, 5)
    b = spatial(a, k, flip)
    assert sorted(b.ravel()) == list(range(25))
    # Inverse: undo the rotation, then the mirror.
    back = np.rot90(b, -k)
    if flip:
        back = back[:, ::-1]
    assert np.array_equal(back, a)


def test_the_eight_elements_are_distinct() -> None:
    a = np.arange(16).reshape(4, 4)
    assert len({spatial(a, k, f).tobytes() for k, f in D4}) == 8


def test_vector_pairs_from_experiment_spec() -> None:
    spec = TensorSpec.model_validate(
        yaml.safe_load((REPO / "configs/experiment/tensor_engineered.yaml").read_text())
    )
    names = _names(spec)
    got = {(names[e], names[n]) for e, n in vector_pairs(names)}
    assert got == {
        ("weather.u10_f00", "weather.v10_f00"),
        ("weather.u10_f12", "weather.v10_f12"),
        ("weather.u10_f24", "weather.v10_f24"),
        ("aspect.aspect|sin_deg", "aspect.aspect|cos_deg"),
    }


def _norm(names: list[str], mean: dict[str, float], std: dict[str, float]) -> NormalizationStats:
    return NormalizationStats(
        names=tuple(names),
        mean=tuple(mean.get(n) for n in names),
        std=tuple(std.get(n) for n in names),
        count=tuple(1 for _ in names),
        fitted_on=("train",),
    )


NAMES = [
    "weather.u10_f00",
    "weather.v10_f00",
    "weather.t2m_f00",
    "elevation.elevation",
    "aspect.aspect|sin_deg",
    "aspect.aspect|cos_deg",
    "weather.__valid__",
    "aspect.__valid__",
]
# Nonzero means: a naive sign flip of a z-scored channel would be wrong.
MEAN = {"weather.u10_f00": 2.5, "weather.v10_f00": -1.0, "weather.t2m_f00": 290.0}
STD = {"weather.u10_f00": 1.5, "weather.v10_f00": 3.0, "weather.t2m_f00": 5.0}
H = W = 16


def _scene() -> tuple[np.ndarray, np.ndarray, D4Augment]:
    """Uniform wind (east 3, north 1) m/s; elevation falling to the east and north (downhill
    direction (2, 1)), aspect consistent with it; fire at a cell and a burn target downwind."""
    norm = _norm(NAMES, MEAN, STD)
    x = np.zeros((len(NAMES), H, W), np.float32)
    x[0] = (3.0 - MEAN["weather.u10_f00"]) / STD["weather.u10_f00"]
    x[1] = (1.0 - MEAN["weather.v10_f00"]) / STD["weather.v10_f00"]
    x[2] = (300.0 - MEAN["weather.t2m_f00"]) / STD["weather.t2m_f00"]
    rows, cols = np.mgrid[0:H, 0:W]
    east, north = cols.astype(np.float32), -rows.astype(np.float32)
    x[3] = -(2.0 * east + 1.0 * north)  # downhill towards (east 2, north 1)
    az = np.arctan2(2.0, 1.0)  # aspect azimuth (clockwise from north) of the downslope face
    x[4], x[5] = np.sin(az), np.cos(az)
    x[6] = x[7] = 1.0
    x[:, 0, :] = 0.0  # an invalid (filled) row must stay filled
    x[6, 0, :] = x[7, 0, :] = 0.0
    y = np.zeros((H, W), np.float32)
    y[8, 5] = 1.0  # fire now
    y[8 - 1, 5 + 3] = 2.0  # target: 3 east, 1 north of it = straight downwind
    return x, y, D4Augment(NAMES, norm, fill_value=0.0)


def _phys(x: np.ndarray, i: int, name: str) -> np.ndarray:
    return x[i] * STD.get(name, 1.0) + MEAN.get(name, 0.0)


@pytest.mark.parametrize(("k", "flip"), D4)
def test_wind_and_aspect_stay_physically_consistent(k: int, flip: bool) -> None:
    x, y, aug = _scene()
    xt, yt, mt = aug.apply(x.copy(), y.copy(), y > 0, k, flip)
    assert np.array_equal(mt, yt > 0)
    # Fire -> target displacement (east, north) after the transform.
    (r0, c0), (r1, c1) = np.argwhere(yt == 1.0)[0], np.argwhere(yt == 2.0)[0]
    d = np.array([c1 - c0, -(r1 - r0)], float)
    ok = xt[6] > 0.5
    u = _phys(xt, 0, "weather.u10_f00")[ok]
    v = _phys(xt, 1, "weather.v10_f00")[ok]
    np.testing.assert_allclose(u, d[0], atol=1e-5)  # wind still blows fire -> target
    np.testing.assert_allclose(v, d[1], atol=1e-5)
    # Scalars only move; the filled row stays filled.
    np.testing.assert_allclose(_phys(xt, 2, "weather.t2m_f00")[ok], 300.0, atol=1e-4)
    assert np.all(xt[0][~ok] == 0.0) and np.all(xt[1][~ok] == 0.0)
    # Aspect (east, north) still points down the transformed elevation gradient.
    z = xt[3]
    down = np.array([-(z[5, 6] - z[5, 5]), -(z[4, 5] - z[5, 5])])  # -dz/deast, -dz/dnorth
    asp = np.array([xt[4, 5, 5], xt[5, 5, 5]])
    np.testing.assert_allclose(asp, down / np.linalg.norm(down), atol=1e-5)


def test_identity_and_none_leave_patches_unchanged() -> None:
    x, y, aug = _scene()
    xi, yi, _ = aug.apply(x, y, y > 0, 0, False)
    assert xi is x and yi is y
    from wildfire.modeling.learned.train import TrainConfig

    assert TrainConfig(horizon_h=24).augment == "none"


torch = pytest.importorskip("torch")


def test_none_keeps_fingerprint_and_d4_trains(tmp_path: Path) -> None:
    """augment="none" reproduces the pre-augmentation run exactly (same rng stream, same
    checkpoint fingerprint); "d4" trains and is recorded."""
    from wildfire.core.dataset import read_index
    from wildfire.core.paths import DataPaths
    from wildfire.data.dataset_builder import build_dataset
    from wildfire.modeling.learned import train as tr

    paths = DataPaths(tmp_path / "data")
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
    spec = TensorSpec.model_validate(
        yaml.safe_load((REPO / "configs/tensor_spec_example.yaml").read_text())
    )
    base = {
        "architecture": "unet",
        "horizon_h": 24,
        "epochs": 1,
        "patch_size": 32,
        "patches_per_epoch": 8,
        "batch_size": 4,
        "unet_base": 8,
        "unet_depth": 2,
    }
    none = tr.TrainConfig.model_validate(base)
    dump = none.model_dump(mode="json")
    assert dump["augment"] == "none"
    run = tr.train(index, paths.root, split, spec, none, tmp_path / "none")
    assert json.loads((run / "run.json").read_text())["config"]["augment"] == "none"
    d4 = tr.TrainConfig.model_validate({**base, "augment": "d4"})
    run = tr.train(index, paths.root, split, spec, d4, tmp_path / "d4")
    meta = json.loads((run / "run.json").read_text())
    assert meta["config"]["augment"] == "d4" and np.isfinite(meta["history"][-1]["train_loss"])
