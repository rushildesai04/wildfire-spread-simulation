"""Shared raster helpers for providers: clipped reads into the raw cache and mosaicking."""

from __future__ import annotations

import hashlib
import logging
from collections import defaultdict
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.merge import merge
from rasterio.windows import Window, from_bounds

from wildfire.core.grid import GridSpec
from wildfire.core.layers import CATEGORICAL_NODATA, ValueKind
from wildfire.core.provenance import SourceArtifact
from wildfire.data.alignment import SourceRaster, align
from wildfire.data.cache import RawCache, bbox_tag
from wildfire.data.http import rasterio_env

log = logging.getLogger(__name__)

MAX_WINDOW_PIXELS = 12_000 * 12_000
WINDOW_MARGIN_PX = 4


def grid_tag(grid: GridSpec) -> str:
    """Deterministic cache tag for a grid: readable lon/lat bbox + short hash of the grid."""
    h = hashlib.sha256(grid.model_dump_json().encode()).hexdigest()[:8]
    return f"{bbox_tag(grid.lonlat_bounds(), 3)}__{h}"


def gdal_path(href: str) -> str:
    """Map an https URL to GDAL's virtual curl filesystem; local paths pass through."""
    if href.startswith(("https://", "http://")):
        return "/vsicurl/" + href
    if "://" in href:
        raise ValueError(f"unsupported href scheme: {href[:40]}")
    return href


def window_for(src: rasterio.io.DatasetReader, grid: GridSpec) -> Window | None:
    w, s, e, n = grid.bounds_in(src.crs)
    rx, ry = abs(src.transform.a), abs(src.transform.e)
    w, s, e, n = (
        w - WINDOW_MARGIN_PX * rx,
        s - WINDOW_MARGIN_PX * ry,
        e + WINDOW_MARGIN_PX * rx,
        n + WINDOW_MARGIN_PX * ry,
    )
    sw, ss, se, sn = src.bounds
    if w >= se or e <= sw or s >= sn or n <= ss:
        return None
    win = from_bounds(max(w, sw), max(s, ss), min(e, se), min(n, sn), transform=src.transform)
    win = win.round_offsets(op="floor").round_lengths(op="ceil")
    win = win.intersection(Window(0, 0, src.width, src.height))
    if win.width <= 0 or win.height <= 0:
        return None
    if win.width * win.height > MAX_WINDOW_PIXELS:
        raise ValueError(
            f"window {win.width}x{win.height} exceeds MAX_WINDOW_PIXELS; scene too large for source"
        )
    return win


def fetch_clip(
    href: str,
    grid: GridSpec,
    cache: RawCache,
    cache_path: Path,
    artifact: SourceArtifact,
) -> SourceArtifact | None:
    """Clip ``href`` to the scene footprint (+margin) in its native CRS and cache it.

    Returns None if the source does not intersect the scene. The cached file keeps the
    source CRS, resolution, dtype, nodata, and band descriptions unchanged.
    """
    cached = cache.lookup(cache_path)
    if cached is not None:
        log.info("cache hit: %s", cache_path.relative_to(cache.paths.root))
        return cached

    with rasterio_env(), rasterio.open(gdal_path(href)) as src:
        win = window_for(src, grid)
        if win is None:
            return None
        verb = "downloading" if href.startswith(("https://", "http://")) else "reading"
        log.info("%s window %dx%d from %s", verb, win.width, win.height, href)
        data = src.read(window=win)
        profile = {
            "driver": "GTiff",
            "width": int(win.width),
            "height": int(win.height),
            "count": src.count,
            "dtype": src.dtypes[0],
            "crs": src.crs,
            "transform": src.window_transform(win),
            "nodata": src.nodata,
            "compress": "deflate",
        }
        descriptions = src.descriptions
        tags = src.tags()
        res = (abs(src.transform.a), abs(src.transform.e))
        crs_str = src.crs.to_string()
        clip_bounds = rasterio.windows.bounds(win, src.transform)

    def _write(tmp: Path) -> None:
        with rasterio.open(tmp, "w", **profile) as dst:
            dst.write(data)
            dst.update_tags(**tags)
            for i, d in enumerate(descriptions, start=1):
                if d:
                    dst.set_band_description(i, d)

    full = artifact.model_copy(
        update={
            "source_crs": crs_str,
            "source_resolution": res,
            "source_bounds": tuple(clip_bounds),
            "extra": {
                **artifact.extra,
                "window": [win.col_off, win.row_off, win.width, win.height],
            },
        }
    )
    return cache.store(cache_path, _write, full)


def mosaic_to_grid(
    paths: list[Path],
    grid: GridSpec,
    kind: ValueKind,
    resampling: Resampling | None = None,
    scale: float = 1.0,
    offset: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Mosaic raw clips onto the grid. Returns (data, valid, resampling names used).

    Clips sharing a CRS are merged in their native grid first (avoids resampling seams
    at tile edges); each CRS group is then aligned once, and groups fill each other's
    gaps in input order (first valid wins). ``scale``/``offset`` convert stored integers
    to physical units for continuous data and are applied before resampling.
    """
    groups: dict[str, list[Path]] = defaultdict(list)
    for p in paths:
        with rasterio.open(p) as ds:
            groups[ds.crs.to_string()].append(p)

    out: np.ndarray | None = None
    valid: np.ndarray | None = None
    used: list[str] = []
    for files in groups.values():
        datasets = [rasterio.open(f) for f in files]
        try:
            nodata = datasets[0].nodata
            is_float = np.issubdtype(np.dtype(datasets[0].dtypes[0]), np.floating)
            if is_float:
                # Always mosaic floats into NaN. merge() fills gaps with `nodata`: with None
                # that is 0 (a valid elevation), and an extreme sentinel such as float32-min
                # (common in USGS/LANDFIRE rasters) is rejected by merge as "not representable",
                # which silently produced all-zero valid output (F-3, F-6). Source nodata is
                # still honoured because merge reads each source masked.
                arr, transform = merge(
                    datasets, nodata=float("nan"), dtype="float32", resampling=Resampling.nearest
                )
                nodata = float("nan")
            else:
                if nodata is None and len(datasets) > 1:
                    raise ValueError(f"cannot mosaic integer rasters without nodata: {files}")
                arr, transform = merge(datasets, nodata=nodata, resampling=Resampling.nearest)
            crs = datasets[0].crs
        finally:
            for ds in datasets:
                ds.close()
        if kind is ValueKind.CONTINUOUS and (scale != 1.0 or offset != 0.0):
            phys = arr.astype(np.float32) * np.float32(scale) + np.float32(offset)
            if nodata is not None:
                phys[arr == nodata] = np.nan
            src = SourceRaster(phys, transform, crs, np.nan)
        else:
            src = SourceRaster(arr, transform, crs, nodata)
        data, ok, method = align(src, grid, kind, resampling)
        used.append(method.name)
        if out is None or valid is None:
            out, valid = data, ok
        else:
            fill = ~valid & ok
            out[fill] = data[fill]
            valid |= ok
    if out is None or valid is None:
        raise ValueError("no rasters to mosaic")
    if kind is ValueKind.CATEGORICAL:
        out[~valid] = CATEGORICAL_NODATA
    return out, valid, used
