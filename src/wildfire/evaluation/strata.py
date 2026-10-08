"""Scene descriptors used to break results down by regime (terrain, fuels, wind).

Computed from the scene's *inputs* only, so they are known at as_of and can be used to
stratify without peeking at outcomes. Missing layers give None, never a default value.
Layer names follow the repo conventions (``slope``, ``elevation``, ``fuels``, and any
input layer with ``wind_speed*`` bands, e.g. HRRR ``weather``); override via arguments.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from wildfire.core.layers import Layer, ValueKind
from wildfire.core.scene import SceneInputs

Strata = dict[str, float | int | str | None]


def _valid_values(layer: Layer, band: int = 0) -> np.ndarray:
    return np.asarray(layer.data[band][layer.valid[band]])


def scene_strata(
    inputs: SceneInputs,
    slope_layer: str = "slope",
    elevation_layer: str = "elevation",
    fuels_layer: str = "fuels",
) -> Strata:
    out: Strata = {
        "slope_mean_deg": None,
        "slope_std_deg": None,
        "elevation_range_m": None,
        "fuel_majority_class": None,
        "fuel_majority_fraction": None,
        "wind_speed_mean_ms": None,
        "wind_speed_max_ms": None,
    }
    slope = inputs.get(slope_layer)
    if slope is not None and (v := _valid_values(slope)).size:
        out["slope_mean_deg"] = float(v.mean())
        out["slope_std_deg"] = float(v.std())
    elev = inputs.get(elevation_layer)
    if elev is not None and (v := _valid_values(elev)).size:
        out["elevation_range_m"] = float(v.max() - v.min())
    fuels = inputs.get(fuels_layer)
    if fuels is not None and fuels.meta.value_kind is ValueKind.CATEGORICAL:
        v = _valid_values(fuels)
        if v.size:
            code, n = Counter(v.tolist()).most_common(1)[0]
            out["fuel_majority_class"] = int(code)
            out["fuel_majority_fraction"] = n / v.size
    winds = [
        np.asarray(layer.data[i][layer.valid[i]])
        for layer in inputs.layers.values()
        for i, b in enumerate(layer.meta.bands)
        if b.name.startswith("wind_speed") and b.units in {"m s-1", "m/s"}
    ]
    winds = [w for w in winds if w.size]
    if winds:
        out["wind_speed_mean_ms"] = float(np.mean([w.mean() for w in winds]))
        out["wind_speed_max_ms"] = float(max(w.max() for w in winds))
    return out
