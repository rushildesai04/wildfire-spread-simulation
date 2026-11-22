"""Engineered spatial spread features, computed only from ``SceneInputs``.

The per-pixel logistic baseline in ``modeling/learned`` sees 90 raw channels but no notion of
*where the fire is relative to the pixel*; that is the information a fire-spread forecast needs
most. This module adds it explicitly (distance to the current fire, position along/across the
forecast wind, upslope alignment) next to fuels, canopy, fuel moisture and fire history. Every
feature is deterministic and has a physical reading, so a linear model on top of them stays
explainable: its coefficients say how much each factor moves the log-odds of burning.

Geometry (north-up scene grid): column index grows east, row index grows south. Wind
components u (eastward) and v (northward) give the direction the wind blows *towards*.
The offset of a pixel from its nearest burning cell, in metres east/north, is projected onto
that direction: ``along_km > 0`` means the pixel is downwind of the fire.

Added 2026-11-09 (feature/demo-benchmarks): engineered spatial baseline + hybrid features.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from wildfire.core.scene import SceneInputs

FIRE_LAYER = "active_fire"
NO_FIRE_DISTANCE_KM = 50.0
"""Distance used when the scene has no burning cell: far enough that every decay basis is ~0."""

# Scott & Burgan (2005) 40 fuel-model codes, grouped by fuel type.
FUEL_GROUPS: dict[str, tuple[int, int]] = {
    "grass": (101, 109),
    "grass_shrub": (121, 124),
    "shrub": (141, 149),
    "timber_understory": (161, 165),
    "timber_litter": (181, 189),
    "slash": (201, 204),
}
NONBURNABLE = (91, 99)

FEATURE_NAMES: tuple[str, ...] = (
    "is_burning",
    "near_0p5km",  # exp(-d / 0.5 km)
    "near_1p5km",
    "near_4km",
    "downwind_cos",  # cos(angle between offset from fire and wind direction); 0 at d = 0
    "downwind_x_wind",  # downwind_cos * mean wind speed / 10 m/s, decayed by near_1p5km
    "crosswind_km",  # |cross-wind offset|, km, clipped at 10
    "upslope_x_near",  # tan(slope) * cos(offset bearing - upslope bearing) * near_1p5km
    "wind_speed",  # scene mean HRRR 10 m speed over the horizon / 10 m/s
    "fire_density_1km",  # fraction of burning cells in a ~1 km window
    "log_fire_area",  # log1p(current fire area in km^2), scene-level
    "goes_near",  # exp(-distance to recent GOES detection / 2 km)
    "canopy_cover",  # /100
    "fm100",  # gridMET 100 h dead fuel moisture, % / 30
    "rh_min",  # gridMET daily min RH, % / 100
    "erc",  # gridMET energy release component / 100
    "years_since_burn",  # /40 (censored at 40)
    "nonburnable",
    *(f"fuel_{g}" for g in FUEL_GROUPS),
)

PHYSICS_FEATURES: tuple[str, ...] = ("physics_burn", "physics_near_1km")

PROGRESSION_LAYER = "fire_progression"
TRAJECTORY_FEATURES: tuple[str, ...] = (
    # From the fire_progression layer (VIIRS detections of the last 72 h by age; added
    # 2026-11-18, docs/EXPLORE_2026-11.md). All admissible at as_of (t + latency <= as_of).
    "front_near_1km",  # exp(-distance to the newest overpass's detections / 1 km)
    "growth_cos",  # cos(offset from the fire vs. recent growth direction); 0 at d = 0
    "growth_x_near",  # growth_cos * min(growth distance / 5 km, 1) * near_1p5km
    "log_area_growth",  # log1p(area 3-24 h km^2) - log1p(area 24-48 h km^2), scene-level
    "recency",  # exp(-hours since last detection / 24 h); 0 where never detected
    "burned_out",  # detected 24-72 h ago but not in the last 24 h
    "burn_age",  # hours since first detection / 72 h (1 where never detected)
)
FRONT_SLACK_H = 6.0
"""Detections within this many hours of the scene's newest detection form the 'front'."""


GROWTH_SCALE_M = 5000.0
"""Growth displacement (centroid shift over the lookback) at which the growth signal saturates."""


def growth_vector(inputs: SceneInputs) -> tuple[float, float]:
    """Recent fire-growth direction (east, north) scaled to [0, 1] by displacement: centroid
    of the newest detection window minus centroid of the older windows of ``fire_progression``
    (same construction as TRAJECTORY_FEATURES' growth terms). (0, 0) without the layer or
    without both recent and older detections. Admissible: built from detections <= as_of."""
    lay = inputs.get(PROGRESSION_LAYER)
    if lay is None:
        return 0.0, 0.0
    names = [b.name for b in lay.meta.bands]
    windows = [i for i, n in enumerate(names) if n.startswith("detected_")]
    if len(windows) < 2:
        return 0.0, 0.0
    recent = (lay.data[windows[0]] > 0.5) & lay.valid[windows[0]]
    older = np.any(lay.data[windows[1:]] > 0.5, axis=0)
    if not recent.any() or not older.any():
        return 0.0, 0.0
    res = inputs.spec.grid.resolution_m
    rr, cc = np.nonzero(recent)
    ro, co = np.nonzero(older)
    gx = float(cc.mean() - co.mean()) * res
    gy = -float(rr.mean() - ro.mean()) * res
    g = float(np.hypot(gx, gy))
    if g <= res:
        return 0.0, 0.0
    k = min(g / GROWTH_SCALE_M, 1.0) / g
    return gx * k, gy * k


def trajectory_features(
    inputs: SceneInputs, burning: np.ndarray, near_1p5km: np.ndarray
) -> list[np.ndarray]:
    """TRAJECTORY_FEATURES from the scene's fire_progression layer (must be present)."""
    lay = inputs.get(PROGRESSION_LAYER)
    if lay is None:
        raise KeyError(
            f"scene {inputs.spec.scene_id} lacks '{PROGRESSION_LAYER}' "
            "(add it with `python -m wildfire.data add-layers`)"
        )
    names = [b.name for b in lay.meta.bands]
    windows = [i for i, n in enumerate(names) if n.startswith("detected_")]
    if len(windows) < 2:
        raise ValueError(f"{PROGRESSION_LAYER} needs >= 2 detection windows, has {names}")

    def band(name: str) -> np.ndarray:
        return lay.data[names.index(name)].astype(np.float32)

    res = inputs.spec.grid.resolution_m
    shape = burning.shape
    recent = lay.data[windows[0]] > 0.5
    prev = lay.data[windows[1]] > 0.5
    older = np.any(lay.data[windows[1:]] > 0.5, axis=0)
    never = band("no_detection_in_lookback") > 0.5
    last_h = band("hours_since_last_detection")
    first_h = band("hours_since_first_detection")
    lookback = float(np.max(first_h)) if first_h.size else 72.0

    # Front: the newest overpass(es).
    if (~never).any():
        newest = float(last_h[~never].min())
        front = ~never & (last_h <= newest + FRONT_SLACK_H)
        fd = ndimage.distance_transform_edt(~front) * res / 1000.0
        front_near = np.exp(-fd / 1.0).astype(np.float32)
    else:
        front_near = np.zeros(shape, np.float32)

    # Growth direction: centroid of the recent detections minus centroid of the older ones.
    gx = gy = 0.0
    if recent.any() and older.any():
        rr, cc = np.nonzero(recent)
        ro, co = np.nonzero(older)
        gx = float(cc.mean() - co.mean()) * res  # east, m
        gy = -float(rr.mean() - ro.mean()) * res  # north, m
    gnorm = float(np.hypot(gx, gy))
    dist_km, east, north = fire_geometry(burning, res)
    if gnorm > res:
        safe_d = np.maximum(dist_km * 1000.0, 1e-6)
        gcos = np.where(dist_km > 0, (east * gx + north * gy) / gnorm / safe_d, 0.0)
    else:
        gcos = np.zeros(shape)
    km2 = res * res / 1e6
    log_growth = np.log1p(recent.sum() * km2) - np.log1p(prev.sum() * km2)
    return [
        front_near,
        gcos.astype(np.float32),
        (gcos * min(gnorm / 5000.0, 1.0) * near_1p5km).astype(np.float32),
        np.full(shape, log_growth, np.float32),
        np.where(never, 0.0, np.exp(-last_h / 24.0)).astype(np.float32),
        (older & ~recent).astype(np.float32),
        np.where(never, 1.0, first_h / max(lookback, 1.0)).astype(np.float32),
    ]


@dataclass(frozen=True)
class SceneWind:
    u: float
    v: float
    speed_mean: float
    source: str


def scene_wind(inputs: SceneInputs) -> SceneWind:
    """Scene-mean wind over the forecast horizon (HRRR leads f00..f24), else gridMET d-1."""
    w = inputs.get("weather")
    if w is not None:
        names = [b.name for b in w.meta.bands]
        us = [i for i, n in enumerate(names) if n.startswith("u10_f")]
        vs = [i for i, n in enumerate(names) if n.startswith("v10_f")]
        sp = [i for i, n in enumerate(names) if n.startswith("wind_speed_f")]
        if us and vs and sp:

            def mean_of(idx: list[int]) -> float:
                vals = [float(w.data[i][w.valid[i]].mean()) for i in idx if w.valid[i].any()]
                return float(np.mean(vals)) if vals else float("nan")

            u, v, s = mean_of(us), mean_of(vs), mean_of(sp)
            if np.isfinite(u) and np.isfinite(v) and np.isfinite(s):
                return SceneWind(u=u, v=v, speed_mean=s, source="hrrr")
    d = inputs.get("weather_daily")
    if d is not None:
        names = [b.name for b in d.meta.bands]
        if "wind_speed_10m_dminus1" in names and "wind_from_direction_dminus1" in names:
            si, di = (
                names.index("wind_speed_10m_dminus1"),
                names.index("wind_from_direction_dminus1"),
            )
            if d.valid[si].any() and d.valid[di].any():
                s = float(d.data[si][d.valid[si]].mean())
                frm = np.deg2rad(float(d.data[di][d.valid[di]].mean()))
                # "from" bearing -> "towards" vector
                return SceneWind(
                    u=-s * np.sin(frm), v=-s * np.cos(frm), speed_mean=s, source="gridmet"
                )
    return SceneWind(u=0.0, v=0.0, speed_mean=0.0, source="none")


def _band(inputs: SceneInputs, layer: str, band: str) -> tuple[np.ndarray, np.ndarray] | None:
    lay = inputs.get(layer)
    if lay is None:
        return None
    names = [b.name for b in lay.meta.bands]
    if band not in names:
        return None
    i = names.index(band)
    return lay.data[i].astype(np.float32), lay.valid[i]


def _filled(inputs: SceneInputs, layer: str, band: str, default: float) -> np.ndarray:
    """Band values with invalid cells filled by the scene's valid mean (else ``default``)."""
    shape = inputs.spec.grid.shape
    got = _band(inputs, layer, band)
    if got is None:
        return np.full(shape, default, np.float32)
    data, valid = got
    fill = float(data[valid].mean()) if valid.any() else default
    return np.where(valid, data, fill).astype(np.float32)


def current_fire(inputs: SceneInputs) -> tuple[np.ndarray, np.ndarray]:
    """(burning mask, valid mask) of the current active-fire layer."""
    lay = inputs.get(FIRE_LAYER)
    if lay is None:
        raise KeyError(f"scene {inputs.spec.scene_id} lacks '{FIRE_LAYER}'")
    return lay.data[0].astype(bool) & lay.valid[0], lay.valid[0].copy()


def fire_geometry(burning: np.ndarray, res_m: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(distance km, east offset m, north offset m) from each pixel to its nearest burning cell."""
    if not burning.any():
        z = np.zeros(burning.shape, np.float32)
        return np.full(burning.shape, NO_FIRE_DISTANCE_KM, np.float32), z, z
    dist, (ir, ic) = ndimage.distance_transform_edt(~burning, return_indices=True)
    rr, cc = np.indices(burning.shape)
    east = (cc - ic).astype(np.float32) * res_m
    north = -(rr - ir).astype(np.float32) * res_m
    return (dist * res_m / 1000.0).astype(np.float32), east, north


def spread_features(
    inputs: SceneInputs, physics: np.ndarray | None = None, trajectory: bool = False
) -> tuple[np.ndarray, tuple[str, ...]]:
    """(F, H, W) float32 feature stack and its names. ``physics``: optional (H, W) 0/1 map
    of a physics forecast for the same scene (admissible: built from inputs only).
    ``trajectory``: append TRAJECTORY_FEATURES (needs the fire_progression layer)."""
    res = inputs.spec.grid.resolution_m
    burning, _ = current_fire(inputs)
    dist_km, east, north = fire_geometry(burning, res)
    wind = scene_wind(inputs)
    wnorm = float(np.hypot(wind.u, wind.v))
    safe_d = np.maximum(dist_km * 1000.0, 1e-6)
    if wnorm > 1e-3:
        along = (east * wind.u + north * wind.v) / wnorm
        cross = np.abs(east * wind.v - north * wind.u) / wnorm
        down_cos = np.where(dist_km > 0, along / safe_d, 0.0)
    else:
        cross = dist_km * 1000.0
        down_cos = np.zeros_like(dist_km)
    near = {s: np.exp(-dist_km / s).astype(np.float32) for s in (0.5, 1.5, 4.0)}

    slope = _filled(inputs, "slope", "slope", 0.0)
    aspect_raw = _band(inputs, "aspect", "aspect")
    if aspect_raw is None:
        upslope = np.zeros_like(slope)
    else:
        a, av = aspect_raw
        a = np.where(av & np.isfinite(a), a, np.nan)
        up_bearing = np.deg2rad(a + 180.0)
        off_bearing = np.arctan2(east, north)  # clockwise from north
        cosang = np.where(dist_km > 0, np.cos(off_bearing - up_bearing), 0.0)
        upslope = np.nan_to_num(np.tan(np.deg2rad(slope)) * cosang, nan=0.0)

    area_km2 = burning.sum() * res * res / 1e6
    window = max(3, round(1000.0 / res) | 1)
    density = ndimage.uniform_filter(burning.astype(np.float32), size=window, mode="constant")

    goes = _band(inputs, "goes_fire", "detections")
    if goes is not None and goes[1].any() and (goes[0][goes[1]] > 0).any():
        gmask = (goes[0] > 0) & goes[1]
        gd = ndimage.distance_transform_edt(~gmask) * res / 1000.0
        goes_near = np.exp(-gd / 2.0).astype(np.float32)
    else:
        goes_near = np.zeros(burning.shape, np.float32)

    fb = _band(inputs, "fbfm40", "fbfm40")
    fuel = np.zeros(burning.shape, np.int32) if fb is None else np.where(fb[1], fb[0], 0)
    fuel_layers = [
        ((fuel >= lo) & (fuel <= hi)).astype(np.float32) for lo, hi in FUEL_GROUPS.values()
    ]
    nonburn = ((fuel >= NONBURNABLE[0]) & (fuel <= NONBURNABLE[1])).astype(np.float32)

    feats = [
        burning.astype(np.float32),
        near[0.5],
        near[1.5],
        near[4.0],
        down_cos.astype(np.float32),
        (down_cos * wind.speed_mean / 10.0 * near[1.5]).astype(np.float32),
        np.clip(cross / 1000.0, 0.0, 10.0).astype(np.float32),
        (upslope * near[1.5]).astype(np.float32),
        np.full(burning.shape, wind.speed_mean / 10.0, np.float32),
        density.astype(np.float32),
        np.full(burning.shape, np.log1p(area_km2), np.float32),
        goes_near,
        _filled(inputs, "canopy", "canopy_cover", 0.0) / 100.0,
        _filled(inputs, "weather_daily", "fm100_dminus1", 10.0) / 30.0,
        _filled(inputs, "weather_daily", "rh_min_dminus1", 30.0) / 100.0,
        _filled(inputs, "weather_daily", "erc_fuel_model_g_dminus1", 50.0) / 100.0,
        _filled(inputs, "fire_history", "years_since_burn", 40.0) / 40.0,
        nonburn,
        *fuel_layers,
    ]
    names = FEATURE_NAMES
    if physics is not None:
        if physics.shape != burning.shape:
            raise ValueError("physics map is not on the scene grid")
        pb = np.nan_to_num(physics, nan=0.0) >= 0.5
        pd = (
            ndimage.distance_transform_edt(~pb) * res / 1000.0
            if pb.any()
            else np.full(pb.shape, NO_FIRE_DISTANCE_KM)
        )
        feats += [pb.astype(np.float32), np.exp(-pd / 1.0).astype(np.float32)]
        names = (*names, *PHYSICS_FEATURES)
    if trajectory:
        feats += trajectory_features(inputs, burning, near[1.5])
        names = (*names, *TRAJECTORY_FEATURES)
    x = np.stack(feats).astype(np.float32)
    if not np.all(np.isfinite(x)):
        bad = [n for n, f in zip(names, x, strict=True) if not np.all(np.isfinite(f))]
        raise ValueError(f"non-finite spread features {bad} in {inputs.spec.scene_id}")
    return x, names
