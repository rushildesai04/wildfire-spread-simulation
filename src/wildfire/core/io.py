"""Local serialisation for scenes and predictions.

Scene directory layout::

    <scene_dir>/
        scene.json                 # manifest: spec, layer metadata, provenance, checksums
        inputs/<layer>.tif         # (bands, H, W) GeoTIFF on the scene grid
        inputs/<layer>.valid.tif   # uint8 validity mask, same shape
        targets/<layer>.tif
        targets/<layer>.valid.tif

GeoTIFFs keep the georeferencing so any layer can be opened in QGIS for inspection.
Loading verifies checksums and grid conformance, then re-runs the temporal validation
in ``WildfireScene`` (fail closed).
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.transform import Affine

from wildfire import __version__
from wildfire.core.grid import GridSpec
from wildfire.core.layers import CATEGORICAL_NODATA, DTYPES, Layer, LayerMeta, LayerRole, ValueKind
from wildfire.core.prediction import PredictionMeta, SpatialPrediction
from wildfire.core.provenance import sha256_file, utc_now
from wildfire.core.scene import SCENE_SCHEMA_VERSION, SceneSpec, WildfireScene

log = logging.getLogger(__name__)

MANIFEST = "scene.json"
_ROLE_DIR = {LayerRole.INPUT: "inputs", LayerRole.TARGET: "targets"}
_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,127}$")


class SceneIntegrityError(RuntimeError):
    """A stored scene does not match its manifest (checksum, grid, or schema mismatch)."""


def _nodata_for(kind: ValueKind) -> float | int | None:
    return {
        ValueKind.CONTINUOUS: float("nan"),
        ValueKind.CATEGORICAL: CATEGORICAL_NODATA,
        ValueKind.MASK: None,
    }[kind]


def write_geotiff(
    path: Path,
    data: np.ndarray,
    grid: GridSpec,
    nodata: float | int | None,
    band_names: list[str] | None = None,
) -> None:
    """Write a (bands, H, W) array on ``grid`` atomically (temp file + rename)."""
    if data.ndim != 3 or data.shape[1:] != grid.shape:
        raise ValueError(f"array {data.shape} does not match grid {grid.shape}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tif.part")
    os.close(fd)
    try:
        with rasterio.open(
            tmp,
            "w",
            driver="GTiff",
            width=grid.width,
            height=grid.height,
            count=data.shape[0],
            dtype=data.dtype.name,
            crs=grid.rio_crs,
            transform=grid.transform,
            nodata=nodata,
            compress="deflate",
        ) as dst:
            dst.write(data)
            for i, name in enumerate(band_names or [], start=1):
                dst.set_band_description(i, name)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def read_geotiff(path: Path, grid: GridSpec) -> np.ndarray:
    """Read a GeoTIFF and verify it lies exactly on ``grid``."""
    with rasterio.open(path) as src:
        if src.crs != grid.rio_crs:
            raise SceneIntegrityError(f"{path}: CRS {src.crs} != scene CRS {grid.crs}")
        if (src.height, src.width) != grid.shape:
            raise SceneIntegrityError(f"{path}: shape {(src.height, src.width)} != {grid.shape}")
        if not Affine(*src.transform[:6]).almost_equals(grid.transform, precision=1e-6):
            raise SceneIntegrityError(f"{path}: transform does not match scene grid")
        return src.read()


def _versions() -> dict[str, str]:
    return {"wildfire-cv": __version__, "rasterio": rasterio.__version__, "numpy": np.__version__}


# --------------------------------------------------------------------------- scenes


def save_scene(scene: WildfireScene, scene_dir: Path, overwrite: bool = False) -> Path:
    """Write a scene directory. Writes to a sibling temp dir, then swaps it in."""
    scene_dir = Path(scene_dir)
    if scene_dir.exists() and not overwrite:
        raise FileExistsError(f"{scene_dir} exists; pass overwrite=True to replace it")
    scene_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(dir=scene_dir.parent, prefix=f".{scene_dir.name}.staging-"))
    try:
        entries: list[dict[str, Any]] = []
        for layer in scene.layers.values():
            m = layer.meta
            rel = Path(_ROLE_DIR[m.role]) / f"{m.name}.tif"
            rel_valid = Path(_ROLE_DIR[m.role]) / f"{m.name}.valid.tif"
            write_geotiff(
                staging / rel,
                layer.data,
                scene.spec.grid,
                _nodata_for(m.value_kind),
                [b.name for b in m.bands],
            )
            write_geotiff(staging / rel_valid, layer.valid.astype(np.uint8), scene.spec.grid, None)
            entries.append(
                {
                    "meta": m.model_dump(mode="json"),
                    "file": rel.as_posix(),
                    "sha256": sha256_file(staging / rel),
                    "valid_file": rel_valid.as_posix(),
                    "valid_sha256": sha256_file(staging / rel_valid),
                }
            )
        manifest = {
            "schema_version": SCENE_SCHEMA_VERSION,
            "written_at": utc_now().isoformat(),
            "software": _versions(),
            "spec": scene.spec.model_dump(mode="json"),
            "layers": entries,
            "missing": dict(scene.missing),
        }
        (staging / MANIFEST).write_text(json.dumps(manifest, indent=2, sort_keys=False))
        if scene_dir.exists():
            backup = scene_dir.with_name(f".{scene_dir.name}.replaced-{os.getpid()}")
            scene_dir.rename(backup)
            staging.rename(scene_dir)
            shutil.rmtree(backup)
        else:
            staging.rename(scene_dir)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    log.info(
        "scene written: %s (%d layers, %d missing)", scene_dir, len(entries), len(scene.missing)
    )
    return scene_dir


def _checked(path: Path, root: Path, expected_sha: str) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise SceneIntegrityError(f"manifest references a file outside the scene: {path}")
    actual = sha256_file(resolved)
    if actual != expected_sha:
        raise SceneIntegrityError(f"checksum mismatch for {path}: {actual} != {expected_sha}")
    return resolved


def load_scene(scene_dir: Path) -> WildfireScene:
    scene_dir = Path(scene_dir)
    manifest = json.loads((scene_dir / MANIFEST).read_text())
    version = manifest.get("schema_version")
    if version != SCENE_SCHEMA_VERSION:
        raise SceneIntegrityError(
            f"{scene_dir}: schema_version {version}, this code reads {SCENE_SCHEMA_VERSION}"
        )
    spec = SceneSpec.model_validate(manifest["spec"])
    layers: dict[str, Layer] = {}
    for entry in manifest["layers"]:
        meta = LayerMeta.model_validate(entry["meta"])
        expected_dir = _ROLE_DIR[meta.role]
        for key in ("file", "valid_file"):
            if Path(entry[key]).parts[0] != expected_dir:
                raise SceneIntegrityError(f"{meta.name}: {key} not under {expected_dir}/")
        data = read_geotiff(
            _checked(scene_dir / entry["file"], scene_dir, entry["sha256"]), spec.grid
        )
        valid = read_geotiff(
            _checked(scene_dir / entry["valid_file"], scene_dir, entry["valid_sha256"]), spec.grid
        )
        layers[meta.name] = Layer(
            meta=meta,
            data=data.astype(DTYPES[meta.value_kind], copy=False),
            valid=valid.astype(bool),
        )
    return WildfireScene(spec=spec, layers=layers, missing=manifest.get("missing", {}))


def add_scene_layers(
    scene_dir: Path,
    layers: list[Layer],
    missing: dict[str, str] | None = None,
    replace: bool = False,
) -> WildfireScene:
    """Add ``layers`` (and/or ``missing`` reasons) to an existing scene directory in place.

    Other layers' files are untouched. The amended scene is validated (temporal admissibility,
    grid) before anything is written; each GeoTIFF is written atomically, then ``scene.json``
    is replaced atomically, so an interruption leaves either the old manifest (new files are
    unreferenced) or the new one. Existing layers (or missing entries) of the same name are
    an error unless ``replace``. With ``replace``, an interruption between a file and the
    manifest can leave a checksum mismatch, which ``load_scene`` reports; rerun to repair.
    """
    scene_dir = Path(scene_dir)
    old = load_scene(scene_dir)  # verifies checksums and admissibility of what is there
    missing = dict(missing or {})
    names = [la.meta.name for la in layers] + list(missing)
    if len(names) != len(set(names)):
        raise ValueError(f"duplicate layer names in the amendment: {names}")
    clash = set(names) & (set(old.layers) | set(old.missing))
    if clash and not replace:
        raise FileExistsError(f"{scene_dir}: layers already present: {sorted(clash)}")
    new_layers = {k: v for k, v in old.layers.items() if k not in names}
    new_layers.update({la.meta.name: la for la in layers})
    new_missing = {k: v for k, v in old.missing.items() if k not in names}
    new_missing.update(missing)
    scene = WildfireScene(spec=old.spec, layers=new_layers, missing=new_missing)  # validates

    manifest = json.loads((scene_dir / MANIFEST).read_text())
    entries = [e for e in manifest["layers"] if e["meta"]["name"] not in names]
    for layer in layers:
        m = layer.meta
        rel = Path(_ROLE_DIR[m.role]) / f"{m.name}.tif"
        rel_valid = Path(_ROLE_DIR[m.role]) / f"{m.name}.valid.tif"
        write_geotiff(
            scene_dir / rel,
            layer.data,
            scene.spec.grid,
            _nodata_for(m.value_kind),
            [b.name for b in m.bands],
        )
        write_geotiff(scene_dir / rel_valid, layer.valid.astype(np.uint8), scene.spec.grid, None)
        entries.append(
            {
                "meta": m.model_dump(mode="json"),
                "file": rel.as_posix(),
                "sha256": sha256_file(scene_dir / rel),
                "valid_file": rel_valid.as_posix(),
                "valid_sha256": sha256_file(scene_dir / rel_valid),
            }
        )
    manifest["layers"] = entries
    manifest["missing"] = new_missing
    manifest.setdefault("amendments", []).append(
        {"at": utc_now().isoformat(), "layers": names, "replace": replace, "software": _versions()}
    )
    fd, tmp = tempfile.mkstemp(dir=scene_dir, suffix=".json.part")
    os.close(fd)
    try:
        Path(tmp).write_text(json.dumps(manifest, indent=2, sort_keys=False))
        os.replace(tmp, scene_dir / MANIFEST)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    log.info("scene amended: %s (+%s)", scene_dir, names)
    return scene


# ---------------------------------------------------------------------- predictions


def prediction_stem(meta: PredictionMeta) -> str:
    stem = f"{meta.model_name}__{meta.horizon_h:g}h"
    if not _SAFE_NAME.match(stem):
        raise ValueError(f"model name produces unsafe file name: {stem!r}")
    return stem


def save_prediction(pred: SpatialPrediction, out_dir: Path) -> Path:
    out_dir = Path(out_dir)
    stem = prediction_stem(pred.meta)
    tif = out_dir / f"{stem}.tif"
    write_geotiff(tif, pred.values[None], pred.meta.grid, float("nan"), [pred.meta.kind.value])
    record = {
        "meta": pred.meta.model_dump(mode="json"),
        "file": tif.name,
        "sha256": sha256_file(tif),
        "software": _versions(),
    }
    path = out_dir / f"{stem}.json"
    path.write_text(json.dumps(record, indent=2))
    return path


def load_prediction(json_path: Path) -> SpatialPrediction:
    json_path = Path(json_path)
    record = json.loads(json_path.read_text())
    meta = PredictionMeta.model_validate(record["meta"])
    tif = _checked(json_path.parent / record["file"], json_path.parent, record["sha256"])
    values = read_geotiff(tif, meta.grid)[0].astype(np.float32, copy=False)
    return SpatialPrediction(meta=meta, values=values)
