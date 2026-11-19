"""add-layers: amend existing scenes with new layers only (offline, local_csv FIRMS)."""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest

from tests.conftest import FIXTURES, REPO
from wildfire.core.dataset import read_index
from wildfire.core.io import add_scene_layers, load_scene
from wildfire.core.layers import BandInfo, Layer, LayerMeta, LayerRole, ValueKind
from wildfire.core.paths import DataPaths
from wildfire.core.provenance import Provenance
from wildfire.core.temporal import TemporalInfo
from wildfire.data.cli import main as data_main
from wildfire.data.dataset_builder import build_dataset


def _files(scene_dir: Path) -> dict[str, bytes]:
    return {str(p.relative_to(scene_dir)): p.read_bytes() for p in scene_dir.rglob("*.tif")}


@pytest.fixture
def ds(tmp_path: Path) -> tuple[DataPaths, Path, Path]:
    paths = DataPaths(tmp_path / "data")
    index = build_dataset(REPO / "configs/example_dataset_offline.yaml", paths)
    cfg = tmp_path / "layers.yaml"
    cfg.write_text(
        "layers:\n"
        "  - name: fire_progression\n"
        "    provider: fire_progression\n"
        "    params:\n"
        "      mode: local_csv\n"
        f"      csv_path: {FIXTURES / 'firms_viirs_sample.csv'}\n"
        "      source: VIIRS_SNPP_NRT\n"
        "      lookback_hours: 72\n"
        "      window_edges_h: [24, 48, 72]\n"
    )
    return paths, index, cfg


def test_add_layers_amends_scenes_and_index(ds: tuple[DataPaths, Path, Path]) -> None:
    paths, index, cfg = ds
    entries = read_index(index)
    before = {e.scene_id: _files(paths.root / e.scene_dir) for e in entries}
    argv = [
        "--data-dir",
        str(paths.root),
        "add-layers",
        "--index",
        str(index),
        "--config",
        str(cfg),
    ]
    assert data_main(argv) == 0
    for e in read_index(index):
        sd = paths.root / e.scene_dir
        scene = load_scene(sd)  # checksums + temporal admissibility of the amended scene
        assert "fire_progression" in scene.layers and "fire_progression" in e.layers
        after = _files(sd)
        for k, v in before[e.scene_id].items():
            assert after[k] == v, f"{k} was rewritten"
        assert set(after) - set(before[e.scene_id]) == {
            "inputs/fire_progression.tif",
            "inputs/fire_progression.valid.tif",
        }
        assert json.loads((sd / "scene.json").read_text())["amendments"]
    # Rerun: nothing is overwritten without --force.
    snap = {e.scene_id: _files(paths.root / e.scene_dir) for e in entries}
    assert data_main(argv) == 0
    assert {e.scene_id: _files(paths.root / e.scene_dir) for e in entries} == snap
    assert data_main([*argv, "--force"]) == 0
    for e in entries:
        load_scene(paths.root / e.scene_dir)


def _layer(name: str, scene_dir: Path, end_offset_h: float) -> Layer:
    spec = load_scene(scene_dir).spec
    end = spec.as_of + timedelta(hours=end_offset_h)
    return Layer(
        meta=LayerMeta(
            name=name,
            role=LayerRole.INPUT,
            value_kind=ValueKind.CONTINUOUS,
            bands=(BandInfo(name="x", units="1"),),
            temporal=TemporalInfo.observed(end - timedelta(hours=1), end, timedelta(0)),
            provenance=Provenance(provider="test", dataset="test", license="n/a", citation="n/a"),
        ),
        data=np.zeros((1, *spec.grid.shape), np.float32),
        valid=np.ones((1, *spec.grid.shape), bool),
    )


def test_add_scene_layers_refuses_existing_and_inadmissible(
    ds: tuple[DataPaths, Path, Path],
) -> None:
    paths, index, _ = ds
    sd = paths.root / read_index(index)[0].scene_dir
    manifest = (sd / "scene.json").read_bytes()
    with pytest.raises(FileExistsError):
        add_scene_layers(sd, [_layer("active_fire", sd, -5)])
    with pytest.raises(ValueError):  # observed after as_of: the scene refuses it
        add_scene_layers(sd, [_layer("future_peek", sd, +1)])
    assert (sd / "scene.json").read_bytes() == manifest
    assert not (sd / "inputs" / "future_peek.tif").exists()
