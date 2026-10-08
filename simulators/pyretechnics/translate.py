"""Pure bundle -> pyretechnics input translation (no pyretechnics, no rasterio, no wildfire).

Every unit/convention conversion the pyretechnics wrapper needs lives here so it can be
unit-tested in the main environment, where pyretechnics cannot be installed (it pins
Python 3.11 + NumPy 1.26). ``run.py`` imports this module by plain path and only adds the
I/O (rasterio), cube construction and simulation on top.

pyretechnics input contract (verified in the installed source, 2026.8.10):
``pyretechnics/eulerian_level_set.py::spread_fire_with_phi_field`` docstring and
``pyretechnics/load_landfire.py::landfire_array_conversions``.

- slope                         :: rise/run ratio          (our bundle: degrees)
- aspect                        :: degrees clockwise from North (our bundle: downslope
                                   bearing clockwise from grid north -> identical)
- fuel_model                    :: integer Scott & Burgan 40 code present in
                                   ``fuel_models.fuel_model_table`` (1-13, 91-99, 101-204)
- canopy_cover                  :: fraction 0-1            (our bundle: percent)
- canopy_height                 :: m                       (our bundle: m)
- canopy_base_height            :: m                       (our bundle: m)
- canopy_bulk_density           :: kg/m^3                  (our bundle: kg/m^3)
- wind_speed_10m                :: km/hr at 10 m           (our bundle: m/s at 10 m;
                                   pyretechnics performs the 10 m -> midflame reduction
                                   internally, so no manual midflame conversion is applied)
- upwind_direction              :: degrees clockwise from North the wind blows FROM
                                   (our bundle wind_from_direction is exactly this)
- fuel_moisture_dead_1/10/100hr :: kg moisture / kg ovendry (ratio); our gridMET fm100 is percent
- fuel_moisture_live_*          :: ratio
- foliar_moisture               :: ratio

Grid orientation: pyretechnics treats increasing row index as NORTH (south-up arrays).
This was verified empirically (wind FROM the south drives spread toward higher row
indices; wind FROM the west toward higher column indices). Bundle GeoTIFFs are north-up,
so inputs are flipped with ``to_south_up`` and the output with ``to_north_up`` (finding
F-8). pyretechnics' own ``load_landfire.py`` does not flip; do not copy that path.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

# --- scalar unit factors -------------------------------------------------------------

MPS_TO_KMPH: float = 3.6
NONBURNABLE_FUEL_MODEL: int = 91  # Scott & Burgan NB1; inert, never spreads
MINUTES_PER_HOUR: float = 60.0


def to_south_up(arr: NDArray[np.floating]) -> NDArray[np.float64]:
    """North-up raster (row 0 = north) -> pyretechnics layout (row 0 = south)."""
    return np.ascontiguousarray(np.flipud(arr), dtype=np.float64)


def to_north_up(arr: NDArray[np.floating]) -> NDArray[np.float32]:
    """Inverse of ``to_south_up``, for writing results back on the bundle grid."""
    return np.ascontiguousarray(np.flipud(arr), dtype=np.float32)


def slope_deg_to_ratio(slope_deg: NDArray[np.floating]) -> NDArray[np.float32]:
    """degrees -> rise/run ratio (tan). NaN preserved; result clipped to >= 0."""
    ratio = np.tan(np.radians(slope_deg.astype(np.float64)))
    ratio = np.where(np.isfinite(ratio), np.clip(ratio, 0.0, None), 0.0)
    return ratio.astype(np.float32)


def aspect_cw_from_north(aspect_deg: NDArray[np.floating]) -> NDArray[np.float32]:
    """Our aspect (downslope bearing CW from grid north) already matches pyretechnics.

    Non-finite aspects (flat cells) are set to 0 degrees; with zero slope the aspect is
    irrelevant to the elevation gradient.
    """
    out = np.where(np.isfinite(aspect_deg), np.mod(aspect_deg, 360.0), 0.0)
    return out.astype(np.float32)


def canopy_cover_pct_to_fraction(cover_pct: NDArray[np.floating]) -> NDArray[np.float32]:
    """percent -> fraction in [0, 1]. Non-finite -> 0."""
    frac = np.where(np.isfinite(cover_pct), cover_pct / 100.0, 0.0)
    return np.clip(frac, 0.0, 1.0).astype(np.float32)


def nonneg_meters(values: NDArray[np.floating]) -> NDArray[np.float32]:
    """Canopy height / base height / bulk density: pass through, non-finite/neg -> 0."""
    out = np.where(np.isfinite(values), np.clip(values, 0.0, None), 0.0)
    return out.astype(np.float32)


def wind_mps_to_kmph(wind_mps: NDArray[np.floating]) -> NDArray[np.float32]:
    """10 m wind speed m/s -> km/hr. Non-finite -> 0."""
    out = np.where(np.isfinite(wind_mps), wind_mps * MPS_TO_KMPH, 0.0)
    return np.clip(out, 0.0, None).astype(np.float32)


def wind_from_direction_to_upwind(direction_deg: NDArray[np.floating]) -> NDArray[np.float32]:
    """Meteorological 'wind from direction' == pyretechnics upwind_direction. Non-finite -> 0."""
    out = np.where(np.isfinite(direction_deg), np.mod(direction_deg, 360.0), 0.0)
    return out.astype(np.float32)


def moisture_pct_to_ratio(
    moisture_pct: NDArray[np.floating], fallback_ratio: float
) -> NDArray[np.float32]:
    """percent -> ratio kg/kg. Non-finite or non-positive cells get ``fallback_ratio``."""
    ratio = moisture_pct / 100.0
    ok = np.isfinite(ratio) & (ratio > 0.0)
    out = np.where(ok, ratio, fallback_ratio)
    return out.astype(np.float32)


def sanitize_fuel_model(
    codes: NDArray[np.integer], valid_codes: frozenset[int]
) -> NDArray[np.int32]:
    """Map any code not in pyretechnics' fuel table (incl. NODATA) to NB1 (non-burnable)."""
    out = np.asarray(codes, dtype=np.int32).copy()
    valid_mask = np.isin(out, np.fromiter(valid_codes, dtype=np.int32))
    out[~valid_mask] = NONBURNABLE_FUEL_MODEL
    return out


def ignition_phi_matrix(active_fire: NDArray[np.number]) -> NDArray[np.float32]:
    """Build the pyretechnics ignition matrix: -1.0 at ignited (active_fire == 1), +1.0 else.

    ``SpreadState.ignite_cells`` burns every cell whose matrix value is < 0.
    """
    ignited = np.asarray(active_fire) == 1
    return np.where(ignited, -1.0, 1.0).astype(np.float32)


def time_of_arrival_min_to_hours(toa_min: NDArray[np.floating]) -> NDArray[np.float32]:
    """pyretechnics time_of_arrival (minutes, NaN = unreached) -> hours after as_of."""
    out = toa_min.astype(np.float64) / MINUTES_PER_HOUR
    return out.astype(np.float32)


def parse_weather_lead_hours(band_names: list[str], prefix: str) -> list[int]:
    """Extract sorted unique forecast lead hours from bands like 'wind_speed_f00'.

    ``prefix`` is the band stem up to the lead tag, e.g. 'wind_speed_f' or
    'wind_from_direction_f'. Returns [0, 3, 6, ...].
    """
    leads: set[int] = set()
    for name in band_names:
        if name.startswith(prefix):
            tag = name[len(prefix) :]
            if tag.isdigit():
                leads.add(int(tag))
    return sorted(leads)


def bands_needed(horizon_minutes: float, band_duration_minutes: float) -> int:
    """Minimum number of temporal bands so start(0) + horizon stays within the cube.

    ``spread_fire_with_phi_field`` requires start_time + max_duration <= bands*band_duration.
    One extra band guarantees the horizon is strictly inside the temporal extent.
    """
    if horizon_minutes <= 0.0 or band_duration_minutes <= 0.0:
        raise ValueError("horizon and band duration must be positive")
    return math.ceil(horizon_minutes / band_duration_minutes) + 1


def pad_time_bands(stack: NDArray[np.float32], n_bands: int) -> NDArray[np.float32]:
    """Repeat the last temporal band until the stack has ``n_bands`` bands.

    ``stack`` is (T, H, W). Used so a short forecast horizon of weather leads still covers
    the simulation horizon; the final available lead is held constant afterwards.
    """
    if stack.ndim != 3:
        raise ValueError("weather stack must be 3D (T, H, W)")
    have = stack.shape[0]
    if have == 0:
        raise ValueError("weather stack has no temporal bands")
    if have >= n_bands:
        return stack
    pad = np.repeat(stack[-1:], n_bands - have, axis=0)
    return np.concatenate([stack, pad], axis=0).astype(np.float32)


@dataclass(frozen=True)
class MoistureScenario:
    """Dead/live fuel-moisture scenario (ratios kg/kg).

    Default follows Scott & Burgan (2005), RMRS-GTR-153, standardised fuel-moisture
    scenario **D2 "Low dead fuel moisture"** for the inputs with no observation in the
    scene (1 h, 10 h, live herbaceous, live woody). The 100 h dead value is overridden
    per-cell by the most-recent gridMET 100-hour field when available (see
    ``dead_100hr_fallback`` for the value used where gridMET is missing). ``foliar`` is a
    standard crown-fire default (100% live foliar moisture).
    """

    name: str = "scott_burgan_2005_D2_low_with_gridMET_100hr"
    dead_1hr: float = 0.06
    dead_10hr: float = 0.07
    dead_100hr_fallback: float = 0.08
    live_herbaceous: float = 0.60
    live_woody: float = 0.90
    foliar: float = 1.00
    citation: str = (
        "Scott, J.H. & Burgan, R.E. 2005. Standard Fire Behavior Fuel Models "
        "(RMRS-GTR-153), standardized fuel-moisture scenario D2 (low). "
        "Dead 100-h overridden by gridMET fm100 (most recent day). "
        "Foliar moisture: standard 100% crown-fire default."
    )

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "dead_1hr": self.dead_1hr,
            "dead_10hr": self.dead_10hr,
            "dead_100hr_fallback": self.dead_100hr_fallback,
            "live_herbaceous": self.live_herbaceous,
            "live_woody": self.live_woody,
            "foliar": self.foliar,
            "citation": self.citation,
        }


@dataclass(frozen=True)
class CubeTiming:
    """Temporal discretisation for the space-time cubes."""

    band_duration_min: float
    n_bands: int
    max_duration_min: float
    lead_hours: list[int] = field(default_factory=list)


def plan_timing(horizon_h: float, lead_hours: list[int]) -> CubeTiming:
    """Choose band duration from the forecast lead spacing and size the cube to the horizon.

    - Lead spacing (e.g. HRRR f00, f03, ... -> 3 h) becomes ``band_duration``.
    - A single lead (or none) falls back to a 60-minute band (weather held constant).
    - The cube is padded (in band count) so the horizon fits strictly inside it.
    """
    if horizon_h <= 0.0:
        raise ValueError("horizon_h must be positive")
    if len(lead_hours) >= 2:
        spacing_h = lead_hours[1] - lead_hours[0]
        band_duration_min = float(spacing_h) * MINUTES_PER_HOUR
    else:
        band_duration_min = MINUTES_PER_HOUR
    max_duration_min = horizon_h * MINUTES_PER_HOUR
    n_bands = bands_needed(max_duration_min, band_duration_min)
    return CubeTiming(
        band_duration_min=band_duration_min,
        n_bands=n_bands,
        max_duration_min=max_duration_min,
        lead_hours=list(lead_hours),
    )
