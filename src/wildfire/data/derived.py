"""Layers computed from other aligned layers (after alignment, on the scene grid).

Derived layers inherit the source layer's temporal info and provenance, plus a step
describing the derivation, so admissibility and lineage carry through unchanged.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict

from wildfire.core.grid import GridSpec
from wildfire.core.layers import BandInfo, Layer, LayerMeta, LayerName, ValueKind
from wildfire.data.terrain import FLAT_SLOPE_DEG, slope_aspect


class DerivedConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["slope_aspect"]
    source: LayerName
    band: str | None = None
    """Band of the source layer to use; default: the only band."""


def derive_slope_aspect(src: Layer, grid: GridSpec, band: str | None = None) -> list[Layer]:
    m = src.meta
    if m.value_kind is not ValueKind.CONTINUOUS:
        raise TypeError(
            f"slope/aspect need a continuous elevation layer, '{m.name}' is {m.value_kind}"
        )
    if band is None and len(m.bands) != 1:
        raise ValueError(f"'{m.name}' has {len(m.bands)} bands; set `band`")
    b = m.bands[0] if band is None else next(x for x in m.bands if x.name == band)
    if b.units not in {"m", "metre", "meter"}:
        raise ValueError(f"elevation band '{b.name}' must be in metres, got '{b.units}'")
    slope, aspect = slope_aspect(src.band(b.name), grid.resolution_m)
    out = []
    for name, arr, desc in (
        ("slope", slope, "Horn (1981) 3x3 slope from horizontal"),
        (
            "aspect",
            aspect,
            f"downslope bearing clockwise from grid north; NaN where slope < {FLAT_SLOPE_DEG} deg",
        ),
    ):
        flags = (
            (*m.quality_flags, "aspect_relative_to_grid_north")
            if name == "aspect"
            else m.quality_flags
        )
        out.append(
            Layer(
                meta=LayerMeta(
                    name=name,
                    role=m.role,
                    value_kind=ValueKind.CONTINUOUS,
                    bands=(BandInfo(name=name, units="degree", description=desc),),
                    temporal=m.temporal,
                    provenance=m.provenance.with_step(
                        f"derive_{name}",
                        source_layer=m.name,
                        method="horn1981",
                        res_m=grid.resolution_m,
                    ),
                    quality_flags=flags,
                ),
                data=arr[None].astype(np.float32),
                valid=~np.isnan(arr)[None],
            )
        )
    return out


def apply_derived(cfg: DerivedConfig, layers: dict[str, Layer], grid: GridSpec) -> list[Layer]:
    src = layers.get(cfg.source)
    if src is None:
        raise KeyError(f"derived '{cfg.kind}' needs layer '{cfg.source}', which is not present")
    return derive_slope_aspect(src, grid, cfg.band)
