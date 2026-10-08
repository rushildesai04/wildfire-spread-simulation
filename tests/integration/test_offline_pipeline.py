"""Offline vertical slice: config -> providers -> cache -> alignment -> scene -> disk ->
reload -> baseline / toy physics / toy hybrid -> evaluator. No network.

The Sentinel-2 and Copernicus DEM providers are exercised through their real code paths
with an ``httpx.MockTransport`` STAC API whose asset hrefs point at the committed fixtures.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

from tests.conftest import FIXTURES, REPO
from wildfire.core.io import load_prediction, load_scene, save_prediction
from wildfire.core.layers import CATEGORICAL_NODATA
from wildfire.core.paths import DataPaths
from wildfire.core.prediction import ModelFamily, PredictionKind, PredictionMeta, SpatialPrediction
from wildfire.core.scene import SceneInputs
from wildfire.data.config import IngestConfig, load_config
from wildfire.data.http import HttpClient
from wildfire.data.pipeline import build_scene, ingest
from wildfire.evaluation.evaluator import evaluate
from wildfire.evaluation.reports import append_records, read_records, summarize
from wildfire.modeling.baselines import PersistenceBaseline, dilate_disk
from wildfire.modeling.interfaces import HybridModel, PhysicsSpreadModel, WildfireModel

OFFLINE_CONFIG = REPO / "configs" / "example_offline.yaml"


# ----------------------------------------------------------------- test-only models
@dataclass(frozen=True)
class ToyPhysics:
    """TEST-ONLY stand-in for a spread simulator: isotropic growth of the current mask by
    a fixed distance per hour. Not a physical model; exists to exercise the contract."""

    rate_m_per_h: float = 20.0
    name: str = "toy_physics"
    version: str = "test"
    family: ModelFamily = ModelFamily.PHYSICS
    required_inputs: tuple[str, ...] = ("active_fire",)

    def predict(self, inputs: SceneInputs, horizon_h: float) -> SpatialPrediction:
        cur = inputs.layers["active_fire"].data[0].astype(bool)
        r = round(self.rate_m_per_h * horizon_h / inputs.spec.grid.resolution_m)
        return _wrap(
            inputs, horizon_h, dilate_disk(cur, r).astype(np.float32), self, PredictionKind.BINARY
        )


@dataclass(frozen=True)
class ToyHybrid:
    """TEST-ONLY: averages persistence and the physics output into a probability."""

    name: str = "toy_hybrid"
    version: str = "test"
    family: ModelFamily = ModelFamily.HYBRID

    def predict(
        self, inputs: SceneInputs, horizon_h: float, physics: SpatialPrediction
    ) -> SpatialPrediction:
        cur = inputs.layers["active_fire"].data[0].astype(np.float32)
        return _wrap(
            inputs, horizon_h, (cur + physics.values) / 2, self, PredictionKind.PROBABILITY
        )


def _wrap(
    inputs: SceneInputs, h: float, v: np.ndarray, m: Any, kind: PredictionKind
) -> SpatialPrediction:
    s = inputs.spec
    return SpatialPrediction(
        meta=PredictionMeta(
            scene_id=s.scene_id,
            fire_id=s.fire_id,
            as_of=s.as_of,
            horizon_h=h,
            kind=kind,
            model_name=m.name,
            model_version=m.version,
            model_family=m.family,
            grid=s.grid,
            inputs_used=("active_fire",),
        ),
        values=v,
    )


# ----------------------------------------------------------------------- tests
def test_example_offline_config_end_to_end(tmp_path: Path) -> None:
    paths = DataPaths(tmp_path / "data")
    cfg = load_config(OFFLINE_CONFIG)
    scene_dir = ingest(cfg, paths)
    scene = load_scene(scene_dir)

    assert scene.spec.grid.crs == "EPSG:32610"
    assert set(scene.inputs().layers) == {
        "elevation",
        "fuels",
        "optical_red",
        "active_fire",
        "slope",
        "aspect",
    }
    assert set(scene.targets()) == {"fire_mask_future_12h", "fire_mask_future_24h"}
    fuels = scene.layers["fuels"]
    assert set(np.unique(fuels.data[fuels.valid])) <= {91, 102, 121, 142, 165, 183}
    assert (~fuels.valid).any() and (fuels.data[~fuels.valid] == CATEGORICAL_NODATA).all()
    red = scene.layers["optical_red"]
    assert float(np.nanmin(red.data)) > 0.0 and float(np.nanmax(red.data)) < 0.2  # DN*1e-4-0.1
    assert scene.layers["active_fire"].data.sum() > 0

    # models + evaluator, all families on the same scene/horizon
    inputs = scene.inputs()
    learned: WildfireModel = PersistenceBaseline()
    physics: PhysicsSpreadModel = ToyPhysics()
    hybrid: HybridModel = ToyHybrid()
    assert isinstance(physics, PhysicsSpreadModel) and isinstance(hybrid, HybridModel)
    out = tmp_path / "preds"
    for h in scene.spec.target_horizons_h:
        phys = physics.predict(inputs, h)
        preds = [learned.predict(inputs, h), phys, hybrid.predict(inputs, h, phys)]
        loaded = [load_prediction(save_prediction(p, out)) for p in preds]
        recs = evaluate(scene, loaded, experiment_id="offline_e2e")
        assert {r.model_family for r in recs} == {
            ModelFamily.BASELINE,
            ModelFamily.PHYSICS,
            ModelFamily.HYBRID,
        }
        assert len({r.n_eval_pixels for r in recs}) == 1
        append_records(recs, tmp_path / "records.jsonl")
    rows = summarize(read_records(tmp_path / "records.jsonl"))
    assert len(rows) == 6


def test_second_ingest_reuses_cache(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    paths = DataPaths(tmp_path / "data")
    cfg = load_config(OFFLINE_CONFIG)
    ingest(cfg, paths)
    raw_before = {p: p.stat().st_mtime_ns for p in paths.raw.rglob("*") if p.is_file()}
    caplog.set_level("INFO")
    ingest(cfg, paths, overwrite=True)
    raw_after = {p: p.stat().st_mtime_ns for p in paths.raw.rglob("*") if p.is_file()}
    assert raw_before == raw_after
    assert sum("cache hit" in r.message for r in caplog.records) == 3  # three local rasters


def test_missing_optional_layer_is_recorded(tmp_path: Path) -> None:
    cfg = load_config(OFFLINE_CONFIG)
    data = cfg.model_dump()
    data["layers"][2]["params"]["path"] = "does_not_exist.tif"
    scene = build_scene(IngestConfig.model_validate(data), DataPaths(tmp_path / "d"))
    assert "optical_red" in scene.missing and "optical_red" not in scene.layers


# ------------------------------------------------- mocked STAC: Sentinel-2 + Cop DEM
def _feature(
    item_id: str, collection: str, dt: str, assets: dict[str, dict[str, Any]], **props: Any
) -> dict[str, Any]:
    return {
        "type": "Feature",
        "id": item_id,
        "collection": collection,
        "bbox": [-121, 38, -120, 39],
        "properties": {"datetime": dt, **props},
        "assets": assets,
        "links": [{"rel": "self", "href": f"https://stac.invalid/{collection}/{item_id}"}],
    }


def _s2_assets() -> dict[str, dict[str, Any]]:
    rb = [{"nodata": 0, "scale": 0.0001, "offset": -0.1, "data_type": "uint16"}]
    return {
        "red": {"href": str(FIXTURES / "s2_red_utm10.tif"), "raster:bands": rb},
        "nir": {"href": str(FIXTURES / "s2_nir_utm10.tif"), "raster:bands": rb},
        "scl": {"href": str(FIXTURES / "s2_scl_utm10.tif"), "raster:bands": [{"nodata": 0}]},
    }


def _stac_handler(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    coll = body["collections"][0]
    if coll == "sentinel-2-c1-l2a":
        if "next" not in body:  # page 1 -> item acquired too late to be available at as_of
            late = _feature(
                "S2B_LATE",
                coll,
                "2021-08-26T19:03:49Z",
                {k: {"href": "/nonexistent.tif"} for k in ("red", "nir", "scl")},
                platform="sentinel-2b",
                **{"eo:cloud_cover": 5},
            )
            nxt = {
                "rel": "next",
                "method": "POST",
                "href": str(request.url),
                "body": {**body, "next": "p2"},
            }
            return httpx.Response(200, json={"features": [late], "links": [nxt]})
        ok = _feature(
            "S2A_OK",
            coll,
            "2021-08-25T19:03:49Z",
            _s2_assets(),
            platform="sentinel-2a",
            **{"eo:cloud_cover": 5},
        )
        return httpx.Response(200, json={"features": [ok], "links": []})
    if coll == "cop-dem-glo-30":
        dem = _feature(
            "Copernicus_DSM_COG_10_N38_00_W121_00_DEM",
            coll,
            "2021-04-22T00:00:00Z",
            {"data": {"href": str(FIXTURES / "dem_wgs84.tif")}},
        )
        return httpx.Response(200, json={"features": [dem], "links": []})
    return httpx.Response(404)


def test_stac_providers_through_real_code_paths(tmp_path: Path) -> None:
    cfg = IngestConfig.model_validate(
        {
            "scene": {
                "scene_id": "stac_mock",
                "fire_id": "f",
                "as_of": "2021-08-27T00:00:00Z",
                "bbox": [-120.165, 38.735, -120.135, 38.765],
                "resolution_m": 30,
                "target_horizons_h": [24],
            },
            "layers": [
                {
                    "name": "optical",
                    "provider": "sentinel2_earthsearch",
                    "required": True,
                    "params": {"bands": ["red", "nir"], "assumed_latency_hours": 24},
                },
                {"name": "elevation", "provider": "copernicus_dem_earthsearch", "required": True},
            ],
            "derived": [{"kind": "slope_aspect", "source": "elevation"}],
            "config_dir": str(tmp_path),
        }
    )
    http = HttpClient(transport=httpx.MockTransport(_stac_handler))
    scene = build_scene(cfg, DataPaths(tmp_path / "data"), http)

    optical = scene.layers["optical"]
    sources = {s.identifier.split("/")[0] for s in optical.meta.provenance.sources}
    assert sources == {"S2A_OK"}  # the late item was filtered by the latency rule
    assert optical.meta.temporal.available_at <= scene.spec.as_of
    # SCL cloud block (class 9) is masked out of reflectance, and present in the SCL layer
    scl = scene.layers["optical_scl"]
    cloud = (scl.data[0] == 9) & scl.valid[0]
    assert cloud.any()
    assert not optical.valid[:, cloud].any()
    steps = {s.operation: s.params for s in optical.meta.provenance.steps}
    assert steps["scale_offset_to_reflectance"]["bands"][0]["scale"] == 0.0001
    assert {"elevation", "slope", "aspect"} <= set(scene.layers)
    assert scene.layers["elevation"].meta.temporal.kind.value == "static_invariant"
