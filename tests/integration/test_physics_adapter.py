"""Physics bundle export + external-process adapter, with a TEST-ONLY fake simulator."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio

from tests.conftest import REPO
from wildfire.core.io import load_scene
from wildfire.core.paths import DataPaths
from wildfire.core.scene import WildfireScene
from wildfire.data.config import load_config
from wildfire.data.pipeline import ingest
from wildfire.evaluation.evaluator import evaluate
from wildfire.modeling.interfaces import PhysicsSpreadModel
from wildfire.modeling.physics import (
    BundleError,
    ExternalCommandPhysics,
    PhysicsInputMap,
    SimulatorError,
)
from wildfire.modeling.registry import create_model

FAKE = str(REPO / "tests" / "fixtures" / "fake_simulator.py")
NO_WEATHER = PhysicsInputMap(weather_layer=None)


@pytest.fixture(scope="module")
def scene(tmp_path_factory: pytest.TempPathFactory) -> WildfireScene:
    paths = DataPaths(tmp_path_factory.mktemp("phys") / "data")
    return load_scene(ingest(load_config(REPO / "configs/example_offline.yaml"), paths))


def _model(tmp: Path, *extra: str, **kw: object) -> ExternalCommandPhysics:
    return ExternalCommandPhysics(
        name="fake_sim",
        version="test",
        command=(sys.executable, FAKE, "{bundle}", "{output}", *extra),
        inputs_map=NO_WEATHER,
        workdir=tmp,
        timeout_s=60,
        **kw,  # type: ignore[arg-type]
    )


def test_bundle_and_prediction(scene: WildfireScene, tmp_path: Path) -> None:
    model = _model(tmp_path)
    assert isinstance(model, PhysicsSpreadModel)
    pred = model.predict(scene.inputs(), 12.0)
    assert pred.meta.model_family.value == "physics"
    cur = scene.layers["active_fire"].data[0].astype(bool)
    assert (pred.values[cur] == 1).all()  # ignition burns
    assert pred.values.sum() > cur.sum()  # and it spread (50 m/h * 12 h = 600 m)
    manifest = json.loads(
        (tmp_path / f"{scene.spec.scene_id}__12h" / "bundle" / "bundle.json").read_text()
    )
    assert set(manifest["inputs"]) >= {"elevation", "slope", "aspect", "fuel_model", "ignition"}
    assert manifest["weather"] is None and manifest["horizon_h"] == 12.0
    with rasterio.open(tmp_path / f"{scene.spec.scene_id}__12h" / "bundle" / "fuel_model.tif") as f:
        assert f.dtypes[0] == "int32"  # categorical kept categorical
    (rec,) = evaluate(scene, [pred], "phys")
    assert rec.model_family.value == "physics" and rec.n_eval_pixels > 0


def test_simulator_failure_surfaces_stderr(scene: WildfireScene, tmp_path: Path) -> None:
    with pytest.raises(SimulatorError, match="simulated failure"):
        _model(tmp_path, "--fail").predict(scene.inputs(), 12.0)


def test_missing_weather_and_oracle_weather_guard(scene: WildfireScene, tmp_path: Path) -> None:
    m = ExternalCommandPhysics(
        name="x",
        version="t",
        command=(sys.executable, FAKE, "{bundle}", "{output}"),
        workdir=tmp_path,
    )  # default map requires a 'weather' layer
    with pytest.raises(BundleError, match="weather"):
        m.predict(scene.inputs(), 12.0)
    obs_as_weather = PhysicsInputMap(weather_layer="optical_red")  # an observation, not a forecast
    m2 = _model(tmp_path)
    m2 = ExternalCommandPhysics(**{**m2.__dict__, "inputs_map": obs_as_weather})
    with pytest.raises(BundleError, match="not a forecast"):
        m2.predict(scene.inputs(), 12.0)


def test_command_validation() -> None:
    with pytest.raises(ValueError, match=r"\{output\}"):
        ExternalCommandPhysics(name="x", version="1", command=("sim", "{bundle}"))
    with pytest.raises(ValueError, match="unknown output"):
        ExternalCommandPhysics(
            name="x", version="1", command=("s", "{bundle}", "{output}"), output="nope"
        )  # type: ignore[arg-type]


def test_registry_factory(tmp_path: Path) -> None:
    m = create_model(
        "external_physics",
        name="fake",
        command=[sys.executable, FAKE, "{bundle}", "{output}"],
        inputs_map={"weather_layer": None},
        workdir=str(tmp_path),
    )
    assert isinstance(m, ExternalCommandPhysics) and m.inputs_map.weather_layer is None
    assert np.isclose(m.timeout_s, 3600.0)


def test_model_config_paths_resolve_against_config_dir(tmp_path: Path) -> None:
    import os

    from wildfire.modeling.cli import resolve_config_paths

    base = tmp_path / "configs"
    out = resolve_config_paths(
        {
            "command": ["mpirun", "../sim/env/bin/python", "/abs/run.py", "{bundle}", "{output}"],
            "workdir": "../data/runs",
            "name": "x",
        },
        base,
    )
    assert out["command"] == [
        "mpirun",
        os.path.normpath(tmp_path / "sim/env/bin/python"),
        "/abs/run.py",
        "{bundle}",
        "{output}",
    ]
    assert out["workdir"] == os.path.normpath(tmp_path / "data/runs") and out["name"] == "x"


def test_no_ignition_returns_explicit_no_spread(scene: WildfireScene, tmp_path: Path) -> None:
    """A scene with nothing burning at as_of gets an all-zero 'no spread' physics prediction
    (flagged no_ignition) rather than an error, without running the simulator."""
    from dataclasses import replace

    from wildfire.core.layers import Layer
    from wildfire.core.scene import SceneInputs

    fire = scene.inputs().layers["active_fire"]
    empty = Layer(meta=fire.meta, data=np.zeros_like(fire.data), valid=fire.valid.copy())
    inputs = scene.inputs()
    inputs = SceneInputs(
        spec=inputs.spec, layers={**inputs.layers, "active_fire": empty}, missing=inputs.missing
    )
    model = replace(_model(tmp_path), command=("/nonexistent/sim", "{bundle}", "{output}"))
    pred = model.predict(inputs, 12.0)
    assert pred.meta.params["no_ignition"] is True and float(pred.values.sum()) == 0.0
