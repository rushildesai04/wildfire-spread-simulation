"""Opt-in trajectory models: configs differ from their controls only by the fire_progression
channels, and are not in the default LEARNED set."""

from __future__ import annotations

import importlib.util
import sys

import yaml

from tests.conftest import REPO
from wildfire.modeling.tensors import TensorSpec

EXP = REPO / "configs" / "experiment"


def _load(name: str) -> dict[str, object]:
    return yaml.safe_load((EXP / f"{name}.yaml").read_text())


def test_traj_spec_adds_only_fire_progression() -> None:
    base = TensorSpec.model_validate(_load("tensor_engineered"))
    traj = TensorSpec.model_validate(_load("tensor_engineered_traj"))
    extra = [c for c in traj.channels if c not in base.channels]
    assert [c for c in traj.channels if c in base.channels] == list(base.channels)
    assert {c.layer for c in extra} == {"fire_progression"} and len(extra) == 5
    # detected_3_24h duplicates active_fire's window (review 2026-11-19 F6)
    assert "detected_3_24h" not in {c.band for c in extra}
    assert traj.modalities["fire"] == (*base.modalities["fire"], "fire_progression")
    assert {k: v for k, v in traj.modalities.items() if k != "fire"} == {
        k: v for k, v in base.modalities.items() if k != "fire"
    }


def test_traj_train_configs_equal_controls() -> None:
    assert _load("train_unet_traj") == _load("train_unet")
    assert _load("train_fusion_traj") == _load("train_fusion")


def test_traj_models_are_opt_in() -> None:
    spec = importlib.util.spec_from_file_location(
        "run_experiment", REPO / "scripts/run_experiment.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_experiment"] = mod
    spec.loader.exec_module(mod)
    assert not set(mod.OPTIONAL_LEARNED) & set(mod.LEARNED)
    assert not set(mod.OPTIONAL_SPREAD) & set(mod.SPREAD)
    for cfg, tspec in mod.OPTIONAL_LEARNED.values():
        assert (EXP / f"{cfg}.yaml").exists() and (EXP / f"{tspec}.yaml").exists()
    assert "calibrate" not in mod.STEPS and "ensemble" not in mod.STEPS
