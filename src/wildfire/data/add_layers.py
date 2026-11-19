"""Add named layers to scenes that already exist (``python -m wildfire.data add-layers``).

Ingests only the requested layers for every scene of a dataset index (or a subset), using
each scene's stored spec (grid, as_of, temporal policy), and amends the scene directory in
place (``core.io.add_scene_layers``: other layers untouched, atomic writes, the amended scene
re-validated). The index gets a superseding line per amended scene with its updated
``layers`` / ``missing`` (``read_index`` keeps the latest line per scene).

A layer that already exists in a scene is never overwritten without ``force``: the scene is
skipped for that layer (so an interrupted run can simply be repeated).

Added 2026-11-18 (feature/explore-trajectory-calibration).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

from wildfire.core.dataset import DatasetEntry, append_entries, read_index
from wildfire.core.io import add_scene_layers, load_scene
from wildfire.core.layers import Layer
from wildfire.core.paths import DataPaths
from wildfire.data.cache import RawCache
from wildfire.data.config import LayerConfig
from wildfire.data.http import HttpClient
from wildfire.data.providers import LayerRequest, LayerUnavailable, create_provider

log = logging.getLogger(__name__)


class AddLayersConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    layers: list[LayerConfig] = Field(min_length=1)
    config_dir: Path = Path(".")


def load_add_layers_config(path: Path) -> AddLayersConfig:
    raw = yaml.safe_load(Path(path).read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: top level must be a mapping with 'layers'")
    raw["config_dir"] = Path(path).parent.resolve()
    return AddLayersConfig.model_validate(raw)


@dataclass
class AddLayersReport:
    added: int = 0
    missing: int = 0
    skipped_existing: int = 0
    failed: list[str] = field(default_factory=list)


def _index_entry(entry: DatasetEntry, root: Path) -> DatasetEntry:
    scene = load_scene(root / entry.scene_dir)
    return entry.model_copy(update={"layers": tuple(scene.layers), "missing": tuple(scene.missing)})


def add_layers(
    index: Path,
    paths: DataPaths,
    cfg: AddLayersConfig,
    only: list[str] | None = None,
    scenes: list[str] | None = None,
    force: bool = False,
    http: HttpClient | None = None,
) -> AddLayersReport:
    """Ingest the configured layers (or the ``only`` subset) into existing scenes."""
    layer_cfgs = [lc for lc in cfg.layers if only is None or lc.name in only]
    if only is not None and {lc.name for lc in layer_cfgs} != set(only):
        raise ValueError(f"unknown layer(s) {sorted(set(only) - {lc.name for lc in layer_cfgs})}")
    entries = read_index(index)
    if scenes:
        wanted = set(scenes)
        entries = [e for e in entries if e.scene_id in wanted]
    report = AddLayersReport()
    cache = RawCache(paths)
    client = http or HttpClient()
    try:
        for i, e in enumerate(entries, start=1):
            scene_dir = paths.root / e.scene_dir
            try:
                scene = load_scene(scene_dir)
                present = set(scene.layers) | set(scene.missing)
                produced: list[Layer] = []
                missing: dict[str, str] = {}
                for lc in layer_cfgs:
                    if lc.name in present and not force:
                        report.skipped_existing += 1
                        continue
                    provider = create_provider(lc.provider, cache, client)
                    req = LayerRequest(
                        name=lc.name, spec=scene.spec, params=lc.params, config_dir=cfg.config_dir
                    )
                    try:
                        produced += provider.ingest(req)
                    except LayerUnavailable as exc:
                        if lc.required:
                            raise
                        missing[lc.name] = str(exc)
                if produced or missing:
                    add_scene_layers(scene_dir, produced, missing, replace=force)
                    report.added += len(produced)
                    report.missing += len(missing)
                updated = _index_entry(e, paths.root)
                if (updated.layers, updated.missing) != (e.layers, e.missing):
                    append_entries(index, [updated])
                log.info(
                    "[%d/%d] %s: +%s%s",
                    i,
                    len(entries),
                    e.scene_id,
                    [la.meta.name for la in produced],
                    f" missing {sorted(missing)}" if missing else "",
                )
            except Exception as exc:  # noqa: BLE001 - logged per scene; batch continues
                report.failed.append(e.scene_id)
                log.error(
                    "[%d/%d] %s FAILED: %s: %s",
                    i,
                    len(entries),
                    e.scene_id,
                    type(exc).__name__,
                    exc,
                )
    finally:
        if http is None:
            client.close()
    return report
