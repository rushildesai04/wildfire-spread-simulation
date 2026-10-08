"""Target grid definition shared by every layer in a scene.

A scene is a stack of rasters that all live on exactly one grid: one projected CRS,
one affine transform, one width/height. Everything that enters a scene is reprojected
onto this grid by ``wildfire.data.alignment``.
"""

from __future__ import annotations

import math
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pyproj import CRS
from rasterio.crs import CRS as RioCRS
from rasterio.transform import Affine
from rasterio.warp import transform_bounds

# (west, south, east, north)
Bounds = tuple[float, float, float, float]

# Guard against accidental continent-sized scenes on a laptop (bounded resources).
MAX_GRID_PIXELS = 4096 * 4096


def _check_bounds(b: Bounds) -> Bounds:
    w, s, e, n = b
    if not (w < e and s < n):
        raise ValueError(f"bounds must satisfy west<east and south<north, got {b}")
    if not all(math.isfinite(v) for v in b):
        raise ValueError(f"bounds must be finite, got {b}")
    return b


def utm_crs_for(lon: float, lat: float) -> str:
    """Return the WGS84 / UTM EPSG code (as 'EPSG:xxxxx') containing a lon/lat point.

    Special UTM zones (Norway/Svalbard) are ignored; acceptable for the study regions.
    """
    if not (-180.0 <= lon <= 180.0 and -80.0 <= lat <= 84.0):
        raise ValueError(f"UTM is undefined for lon={lon}, lat={lat}")
    zone = min(int((lon + 180.0) // 6.0) + 1, 60)
    return f"EPSG:{(32600 if lat >= 0 else 32700) + zone}"


class GridSpec(BaseModel):
    """A north-up raster grid in a projected CRS with square pixels.

    ``crs`` is stored as an authority string (e.g. ``EPSG:32610``) when possible,
    otherwise as WKT, so that it round-trips through JSON unambiguously.
    """

    model_config = ConfigDict(frozen=True)

    crs: str
    resolution_m: Annotated[float, Field(gt=0)]
    west: float
    north: float
    width: Annotated[int, Field(gt=0)]
    height: Annotated[int, Field(gt=0)]

    @field_validator("crs")
    @classmethod
    def _projected_crs(cls, v: str) -> str:
        crs = CRS.from_user_input(v)
        if not crs.is_projected:
            raise ValueError(
                f"scene CRS must be projected (metre units) so resolution_m is meaningful; got {v}"
            )
        units = {ax.unit_name for ax in crs.axis_info}
        if units - {"metre", "meter"}:
            raise ValueError(f"scene CRS axes must be in metres, got {units} for {v}")
        auth = crs.to_authority()
        return f"{auth[0]}:{auth[1]}" if auth else crs.to_wkt()

    @model_validator(mode="after")
    def _bounded(self) -> GridSpec:
        if self.width * self.height > MAX_GRID_PIXELS:
            raise ValueError(
                f"grid {self.width}x{self.height} exceeds MAX_GRID_PIXELS={MAX_GRID_PIXELS}"
            )
        return self

    @classmethod
    def from_bbox(cls, bbox_lonlat: Bounds, crs: str, resolution_m: float) -> GridSpec:
        """Build a grid covering a WGS84 lon/lat bbox, snapped outward to the resolution.

        Snapping to integer multiples of ``resolution_m`` in the target CRS makes grids for
        nearby scenes share pixel boundaries, and makes the grid a deterministic function of
        (bbox, crs, resolution).
        """
        _check_bounds(bbox_lonlat)
        if crs == "auto_utm":
            w, s, e, n = bbox_lonlat
            crs = utm_crs_for((w + e) / 2.0, (s + n) / 2.0)
        # densify edges: a lon/lat rectangle is curved in a projected CRS
        pw, ps, pe, pn = transform_bounds(
            RioCRS.from_epsg(4326), RioCRS.from_user_input(crs), *bbox_lonlat, densify_pts=21
        )
        r = float(resolution_m)
        west = math.floor(pw / r) * r
        south = math.floor(ps / r) * r
        east = math.ceil(pe / r) * r
        north = math.ceil(pn / r) * r
        return cls(
            crs=crs,
            resolution_m=r,
            west=west,
            north=north,
            width=round((east - west) / r),
            height=round((north - south) / r),
        )

    @property
    def transform(self) -> Affine:
        return Affine(self.resolution_m, 0.0, self.west, 0.0, -self.resolution_m, self.north)

    @property
    def shape(self) -> tuple[int, int]:
        return (self.height, self.width)

    @property
    def bounds(self) -> Bounds:
        return (
            self.west,
            self.north - self.height * self.resolution_m,
            self.west + self.width * self.resolution_m,
            self.north,
        )

    @property
    def rio_crs(self) -> RioCRS:
        return RioCRS.from_user_input(self.crs)

    def bounds_in(self, crs: str | RioCRS) -> Bounds:
        """Grid bounds transformed (densified) into another CRS, e.g. for querying sources."""
        dst = crs if isinstance(crs, RioCRS) else RioCRS.from_user_input(crs)
        w, s, e, n = transform_bounds(self.rio_crs, dst, *self.bounds, densify_pts=21)
        return (w, s, e, n)

    def lonlat_bounds(self) -> Bounds:
        return self.bounds_in("EPSG:4326")
