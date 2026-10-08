"""Ingestion orchestration: config -> providers -> aligned WildfireScene -> disk."""

from __future__ import annotations

import logging
from pathlib import Path

from wildfire.core.io import save_scene
from wildfire.core.layers import Layer, LayerRole
from wildfire.core.paths import DataPaths
from wildfire.core.scene import WildfireScene
from wildfire.data.cache import RawCache
from wildfire.data.config import IngestConfig
from wildfire.data.derived import apply_derived
from wildfire.data.http import HttpClient
from wildfire.data.providers import LayerRequest, LayerUnavailable, create_provider

log = logging.getLogger(__name__)


def build_scene(
    config: IngestConfig, paths: DataPaths, http: HttpClient | None = None
) -> WildfireScene:
    spec = config.scene_spec()
    g = spec.grid
    log.info(
        "scene %s: as_of=%s grid=%s %dx%d @ %gm",
        spec.scene_id,
        spec.as_of.isoformat(),
        g.crs,
        g.width,
        g.height,
        g.resolution_m,
    )
    cache = RawCache(paths)
    client = http or HttpClient()
    layers: dict[str, Layer] = {}
    missing: dict[str, str] = {}
    try:
        for lc in config.layers:
            provider = create_provider(lc.provider, cache, client)
            req = LayerRequest(
                name=lc.name, spec=spec, params=lc.params, config_dir=config.config_dir
            )
            try:
                produced = provider.ingest(req)
            except LayerUnavailable as exc:
                if lc.required:
                    raise
                log.warning("layer '%s' MISSING: %s", lc.name, exc)
                missing[lc.name] = str(exc)
                continue
            for layer in produced:
                if layer.meta.name in layers:
                    raise ValueError(
                        f"provider {lc.provider} produced duplicate layer {layer.meta.name}"
                    )
                layers[layer.meta.name] = layer
                valid_frac = float(layer.valid.mean())
                log.info(
                    "  + %-24s %-6s %-11s bands=%d valid=%.1f%%",
                    layer.meta.name,
                    layer.meta.role.value,
                    layer.meta.value_kind.value,
                    len(layer.meta.bands),
                    100 * valid_frac,
                )
    finally:
        if http is None:
            client.close()
    for dc in config.derived:
        if dc.source in missing:
            log.warning("derived %s skipped: source '%s' is missing", dc.kind, dc.source)
            continue
        for layer in apply_derived(dc, layers, spec.grid):
            if layer.meta.name in layers:
                raise ValueError(f"derived layer {layer.meta.name} collides with an existing layer")
            layers[layer.meta.name] = layer
            log.info("  + %-24s derived from %s", layer.meta.name, dc.source)
    if spec.target_horizons_h and not any(v.meta.role is LayerRole.TARGET for v in layers.values()):
        log.warning("target horizons requested but no provider produced target layers")
    return WildfireScene(spec=spec, layers=layers, missing=missing)


def ingest(
    config: IngestConfig,
    paths: DataPaths,
    http: HttpClient | None = None,
    overwrite: bool = False,
) -> Path:
    scene = build_scene(config, paths, http)
    return save_scene(scene, paths.scenes / scene.spec.scene_id, overwrite=overwrite)
