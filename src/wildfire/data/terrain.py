"""Terrain derivatives computed on the (projected, metre) scene grid.

Slope and aspect use Horn's (1981) 3x3 finite-difference weights, the same method as
GDAL ``gdaldem``. They are computed *after* the DEM is aligned to the scene grid so that
the horizontal spacing is exactly ``resolution_m`` in a metric CRS. Pixels whose 3x3
neighbourhood is incomplete (scene edge or DEM nodata) are invalid.

Conventions:
* slope: degrees from horizontal, [0, 90).
* aspect: compass direction the slope *faces* (downslope), degrees clockwise from grid
  north, [0, 360). Flat cells (slope < ``FLAT_SLOPE_DEG``) have undefined aspect and are
  marked invalid rather than assigned an arbitrary direction.
* Grid north differs from true north by the UTM meridian convergence (a few degrees at
  zone edges); this is not corrected and is recorded as a quality flag.
"""

from __future__ import annotations

import numpy as np

FLAT_SLOPE_DEG = 0.1


def horn_gradients(dem: np.ndarray, res_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (dz/dx eastward, dz/dy northward) with NaN where the 3x3 window is incomplete."""
    if dem.ndim != 2:
        raise ValueError("dem must be 2-D")
    z = np.pad(dem.astype(np.float64), 1, constant_values=np.nan)
    a, b, c = z[:-2, :-2], z[:-2, 1:-1], z[:-2, 2:]
    d, f = z[1:-1, :-2], z[1:-1, 2:]
    g, h, i = z[2:, :-2], z[2:, 1:-1], z[2:, 2:]
    dzdx = ((c + 2 * f + i) - (a + 2 * d + g)) / (8.0 * res_m)
    # rows increase southward, so north-positive gradient is (top - bottom)
    dzdy = ((a + 2 * b + c) - (g + 2 * h + i)) / (8.0 * res_m)
    # Horn's kernel gives the centre cell zero weight; a cell without elevation must not
    # get a gradient anyway.
    centre_missing = np.isnan(dem)
    dzdx[centre_missing] = np.nan
    dzdy[centre_missing] = np.nan
    return dzdx, dzdy


def slope_aspect(dem: np.ndarray, res_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Return float32 (slope_deg, aspect_deg), NaN where undefined."""
    dzdx, dzdy = horn_gradients(dem, res_m)
    slope = np.degrees(np.arctan(np.hypot(dzdx, dzdy)))
    # downslope direction is -grad; compass bearing = atan2(east, north)
    aspect = np.degrees(np.arctan2(-dzdx, -dzdy)) % 360.0
    aspect[~(slope >= FLAT_SLOPE_DEG)] = np.nan
    return slope.astype(np.float32), aspect.astype(np.float32)
