"""Scene/prediction serialisation, integrity checks, and provenance persistence."""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest

from tests.conftest import AS_OF, make_layer
from wildfire.core.io import (
    SceneIntegrityError,
    load_prediction,
    load_scene,
    save_prediction,
    save_scene,
)
from wildfire.core.layers import CATEGORICAL_NODATA, LayerRole, ValueKind
from wildfire.core.prediction import (
    ModelFamily,
    PredictionKind,
    PredictionMeta,
    SpatialPrediction,
)
from wildfire.core.provenance import Provenance, SourceArtifact
from wildfire.core.scene import SceneSpec, WildfireScene
from wildfire.core.temporal import TemporalInfo, TemporalLeakageError

H = timedelta(hours=1)


def _scene(spec: SceneSpec) -> WildfireScene:
    g = spec.grid
    elev = make_layer("elevation", g)
    elev.data[0, 0, 0] = np.nan
    elev.valid[0, 0, 0] = False
    fuels_data = np.full((1, *g.shape), 102, np.int32)
    fuels_data[0, 1, 1] = CATEGORICAL_NODATA
    fuels_valid = fuels_data != CATEGORICAL_NODATA
    fuels = make_layer("fuels", g, ValueKind.CATEGORICAL, data=fuels_data, valid=fuels_valid)
    prov = Provenance(
        provider="firms",
        dataset="VIIRS_SNPP_SP",
        sources=(
            SourceArtifact(
                identifier="q1", url="https://example.invalid/{MAP_KEY}/x", sha256="ab" * 32
            ),
        ),
    ).with_step("filter_and_rasterize", window=["a", "b"])
    fire = make_layer(
        "active_fire",
        g,
        ValueKind.MASK,
        temporal=TemporalInfo.observed(AS_OF - 24 * H, AS_OF - 3 * H, 3 * H),
    )
    fire = type(fire)(
        meta=fire.meta.model_copy(update={"provenance": prov}), data=fire.data, valid=fire.valid
    )
    target = make_layer(
        "fire_mask_future_24h",
        g,
        ValueKind.MASK,
        LayerRole.TARGET,
        TemporalInfo.observed(AS_OF, AS_OF + 24 * H, 3 * H),
    )
    return WildfireScene(
        spec=spec,
        layers={x.meta.name: x for x in (elev, fuels, fire, target)},
        missing={"optical": "no cloud-free acquisition"},
    )


def test_roundtrip_preserves_everything(spec: SceneSpec, tmp_path: Path) -> None:
    scene = _scene(spec)
    out = save_scene(scene, tmp_path / "s")
    loaded = load_scene(out)
    assert loaded.spec == scene.spec
    assert dict(loaded.missing) == {"optical": "no cloud-free acquisition"}
    assert set(loaded.layers) == set(scene.layers)
    for name, layer in scene.layers.items():
        got = loaded.layers[name]
        assert got.meta == layer.meta, name
        assert got.data.dtype == layer.data.dtype
        np.testing.assert_array_equal(got.valid, layer.valid)
        np.testing.assert_array_equal(
            np.nan_to_num(got.data, nan=-1), np.nan_to_num(layer.data, nan=-1)
        )
    assert (out / "targets" / "fire_mask_future_24h.tif").exists()
    assert not (out / "inputs" / "fire_mask_future_24h.tif").exists()


def test_provenance_persisted(spec: SceneSpec, tmp_path: Path) -> None:
    out = save_scene(_scene(spec), tmp_path / "s")
    manifest = json.loads((out / "scene.json").read_text())
    fire = next(e for e in manifest["layers"] if e["meta"]["name"] == "active_fire")
    prov = fire["meta"]["provenance"]
    assert prov["provider"] == "firms" and prov["dataset"] == "VIIRS_SNPP_SP"
    assert prov["sources"][0]["sha256"] == "ab" * 32
    assert prov["steps"][0]["operation"] == "filter_and_rasterize"
    assert fire["meta"]["temporal"]["availability_basis"] == "assumed_latency"
    assert manifest["software"]["wildfire-cv"]
    assert len(fire["sha256"]) == 64


def test_tampered_raster_detected(spec: SceneSpec, tmp_path: Path) -> None:
    out = save_scene(_scene(spec), tmp_path / "s")
    with (out / "inputs" / "elevation.tif").open("ab") as f:
        f.write(b"\0")
    with pytest.raises(SceneIntegrityError, match="checksum"):
        load_scene(out)


def test_manifest_edit_that_introduces_leakage_fails_on_load(
    spec: SceneSpec, tmp_path: Path
) -> None:
    out = save_scene(_scene(spec), tmp_path / "s")
    manifest = json.loads((out / "scene.json").read_text())
    for e in manifest["layers"]:
        if e["meta"]["name"] == "active_fire":
            e["meta"]["temporal"]["valid_end"] = (AS_OF + 5 * H).isoformat()
            e["meta"]["temporal"]["available_at"] = (AS_OF + 6 * H).isoformat()
    (out / "scene.json").write_text(json.dumps(manifest))
    with pytest.raises(TemporalLeakageError):
        load_scene(out)


def test_manifest_path_traversal_rejected(spec: SceneSpec, tmp_path: Path) -> None:
    out = save_scene(_scene(spec), tmp_path / "s")
    manifest = json.loads((out / "scene.json").read_text())
    manifest["layers"][0]["file"] = "inputs/../../outside.tif"
    (out / "scene.json").write_text(json.dumps(manifest))
    with pytest.raises((SceneIntegrityError, FileNotFoundError)):
        load_scene(out)


def test_save_refuses_to_overwrite_by_default(spec: SceneSpec, tmp_path: Path) -> None:
    save_scene(_scene(spec), tmp_path / "s")
    with pytest.raises(FileExistsError):
        save_scene(_scene(spec), tmp_path / "s")
    save_scene(_scene(spec), tmp_path / "s", overwrite=True)
    assert [p.name for p in tmp_path.iterdir()] == ["s"]  # no staging/backup dirs left behind


def test_prediction_roundtrip(spec: SceneSpec, tmp_path: Path) -> None:
    values = np.zeros(spec.grid.shape, np.float32)
    values[1, 1] = 0.7
    values[0, 0] = np.nan
    pred = SpatialPrediction(
        meta=PredictionMeta(
            scene_id=spec.scene_id,
            fire_id=spec.fire_id,
            as_of=spec.as_of,
            horizon_h=24,
            kind=PredictionKind.PROBABILITY,
            model_name="m",
            model_version="0",
            model_family=ModelFamily.LEARNED,
            grid=spec.grid,
            inputs_used=("elevation",),
        ),
        values=values,
    )
    loaded = load_prediction(save_prediction(pred, tmp_path))
    assert loaded.meta == pred.meta
    np.testing.assert_array_equal(np.isnan(loaded.values), np.isnan(values))


def test_prediction_value_range_enforced(spec: SceneSpec) -> None:
    meta = PredictionMeta(
        scene_id="s",
        fire_id="f",
        as_of=AS_OF,
        horizon_h=1,
        kind=PredictionKind.BINARY,
        model_name="m",
        model_version="0",
        model_family=ModelFamily.BASELINE,
        grid=spec.grid,
        inputs_used=(),
    )
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        SpatialPrediction(meta=meta, values=np.full(spec.grid.shape, 2.0, np.float32))
    with pytest.raises(ValueError, match="0/1"):
        SpatialPrediction(meta=meta, values=np.full(spec.grid.shape, 0.5, np.float32))
