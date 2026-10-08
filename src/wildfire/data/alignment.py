"""Reprojection of heterogeneous rasters onto a scene grid.

Resampling is never left to library defaults. The rules:

==============  =========================================  ============================
value kind      default                                    allowed overrides
==============  =========================================  ============================
continuous      ``average`` when the source is >1.5x finer  bilinear, cubic, average,
                than the target (anti-aliasing), else       nearest
                ``bilinear``
categorical     ``nearest``                                 nearest, mode
mask            ``nearest``                                 nearest, max
==============  =========================================  ============================

Interpolating class codes (fuel models, land cover) with bilinear/cubic would invent
classes that do not exist (e.g. halfway between FBFM 101 and 121), so it is rejected.

Nodata handling: source nodata is passed explicitly; pixels with no valid source support
come out as the destination nodata (NaN / CATEGORICAL_NODATA / 255 for masks) and are
marked invalid in the returned validity mask. Mask sources must hold 0/1 only.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from rasterio.crs import CRS as RioCRS
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.warp import reproject

from wildfire.core.grid import GridSpec
from wildfire.core.layers import CATEGORICAL_NODATA, ValueKind

log = logging.getLogger(__name__)

ALLOWED_RESAMPLING: dict[ValueKind, frozenset[Resampling]] = {
    ValueKind.CONTINUOUS: frozenset(
        {Resampling.bilinear, Resampling.cubic, Resampling.average, Resampling.nearest}
    ),
    ValueKind.CATEGORICAL: frozenset({Resampling.nearest, Resampling.mode}),
    ValueKind.MASK: frozenset({Resampling.nearest, Resampling.max}),
}

DOWNSAMPLE_AVERAGE_RATIO = 1.5
MASK_SENTINEL = 255


@dataclass(frozen=True)
class SourceRaster:
    """A raster in its native georeferencing. ``data`` is (bands, h, w)."""

    data: np.ndarray
    transform: Affine
    crs: RioCRS
    nodata: float | int | None

    def __post_init__(self) -> None:
        if self.data.ndim != 3:
            raise ValueError(f"source data must be (bands, h, w), got {self.data.shape}")
        if self.crs is None:
            raise ValueError("source raster has no CRS; refusing to guess georeferencing")


def _source_res_in_metres(src: SourceRaster, grid: GridSpec) -> float:
    """Approximate source pixel size in metres, measured in the target CRS."""
    from rasterio.warp import transform as warp_transform

    h, w = src.data.shape[1:]
    cx, cy = w / 2.0, h / 2.0
    x0, y0 = src.transform @ (cx, cy)
    x1, y1 = src.transform @ (cx + 1.0, cy)
    x2, y2 = src.transform @ (cx, cy + 1.0)
    xs, ys = warp_transform(src.crs, grid.rio_crs, [x0, x1, x2], [y0, y1, y2])
    dx = float(np.hypot(xs[1] - xs[0], ys[1] - ys[0]))
    dy = float(np.hypot(xs[2] - xs[0], ys[2] - ys[0]))
    return (dx + dy) / 2.0


def choose_resampling(
    kind: ValueKind,
    src: SourceRaster,
    grid: GridSpec,
    override: Resampling | None = None,
) -> Resampling:
    if override is not None:
        if override not in ALLOWED_RESAMPLING[kind]:
            raise ValueError(
                f"resampling '{override.name}' is not permitted for {kind} data; "
                f"allowed: {sorted(r.name for r in ALLOWED_RESAMPLING[kind])}"
            )
        return override
    if kind is ValueKind.CONTINUOUS:
        ratio = grid.resolution_m / _source_res_in_metres(src, grid)
        return Resampling.average if ratio > DOWNSAMPLE_AVERAGE_RATIO else Resampling.bilinear
    return Resampling.nearest


def _warp(
    data: np.ndarray,
    src: SourceRaster,
    src_nodata: float | int | None,
    grid: GridSpec,
    dst_dtype: type[np.generic],
    dst_nodata: float | int,
    resampling: Resampling,
) -> np.ndarray:
    out = np.full((data.shape[0], *grid.shape), dst_nodata, dtype=dst_dtype)
    reproject(
        source=data,
        destination=out,
        src_transform=src.transform,
        src_crs=src.crs,
        src_nodata=src_nodata,
        dst_transform=grid.transform,
        dst_crs=grid.rio_crs,
        dst_nodata=dst_nodata,
        resampling=resampling,
    )
    return out


def align(
    src: SourceRaster,
    grid: GridSpec,
    kind: ValueKind,
    resampling: Resampling | None = None,
) -> tuple[np.ndarray, np.ndarray, Resampling]:
    """Reproject ``src`` onto ``grid``. Returns (data, valid, resampling_used).

    Output dtype/nodata follow ``ValueKind``: float32/NaN, int32/CATEGORICAL_NODATA,
    uint8 mask with validity from a warped coverage band.
    """
    method = choose_resampling(kind, src, grid, resampling)

    if kind is ValueKind.CONTINUOUS:
        data = src.data.astype(np.float32)
        if src.nodata is not None and not np.isnan(src.nodata):
            data[src.data == src.nodata] = np.nan
        out = _warp(data, src, np.nan, grid, np.float32, np.nan, method)
        return out, ~np.isnan(out), method

    if kind is ValueKind.CATEGORICAL:
        if not np.issubdtype(src.data.dtype, np.integer):
            raise TypeError(f"categorical source must be integer-typed, got {src.data.dtype}")
        data = src.data.astype(np.int32)
        if src.nodata is not None:
            data[src.data == src.nodata] = CATEGORICAL_NODATA
        out = _warp(data, src, CATEGORICAL_NODATA, grid, np.int32, CATEGORICAL_NODATA, method)
        return out, out != CATEGORICAL_NODATA, method

    # MASK: 0 is a meaningful value, so it can never double as nodata. GDAL also rewrites
    # source pixels equal to the destination nodata (0 -> 1 when dst_nodata=0), which
    # would silently corrupt fire masks. Use a dedicated 255 sentinel instead.
    if not np.isin(
        src.data[src.data != src.nodata] if src.nodata is not None else src.data, (0, 1)
    ).all():
        raise ValueError("mask source values must be 0/1 (excluding nodata)")
    values = src.data.astype(np.uint8)
    if src.nodata is not None:
        values[src.data == src.nodata] = MASK_SENTINEL
    out = _warp(values, src, MASK_SENTINEL, grid, np.uint8, MASK_SENTINEL, method)
    valid = out != MASK_SENTINEL
    out[~valid] = 0
    return out, valid, method
