"""D4 (dihedral group: 4 rotations x optional mirror) augmentation of training patches.

Scene grids are north-up (``core.grid.GridSpec``: affine with negative y step, row 0 = north,
column index increases to the east). A spatial flip or rotation of a patch changes what
"east" and "north" mean for the pixels, so channels that carry a direction must be rotated
with it, or the model learns that fire spreads against the wind:

* wind components ``<layer>.u<..>`` / ``<layer>.v<..>`` (east / north, e.g. ``weather.u10_f00``
  and ``weather.v10_f00``);
* azimuths stored as ``<band>|sin_deg`` / ``<band>|cos_deg`` (azimuth clockwise from north, so
  sin = east component and cos = north component; e.g. aspect).

Under a left-right mirror east -> -east; under a 90 deg counter-clockwise rotation (as
displayed, north up) a vector (east, north) -> (-north, east). Stacks are z-normalised with
per-channel train statistics, so the vector maths runs in physical units (de-normalise,
transform, re-normalise) and only where the pair's layer is valid; invalid pixels keep their
fill value. Assumes both components of a pair share validity (same source band or field).

Every other channel (scalars, one-hot classes, validity masks, Prithvi/JEPA PCA and physics
feature channels) is only moved spatially. Frozen encoder features are only approximately
equivariant under rotation; that is a caveat, not corrected here.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from wildfire.modeling.tensors import NormalizationStats

D4: tuple[tuple[int, bool], ...] = tuple((k, f) for f in (False, True) for k in range(4))
"""Group elements (k quarter turns counter-clockwise, applied after an optional mirror)."""

_U = re.compile(r"^(?P<layer>[^.|=]+)\.u(?P<rest>\d[^.|=]*)$")
_SIN = re.compile(r"^(?P<base>[^|=]+)\|sin_deg$")


def vector_pairs(names: Sequence[str]) -> list[tuple[int, int]]:
    """(east index, north index) of every direction-carrying channel pair, found by name."""
    idx = {n: i for i, n in enumerate(names)}
    out: list[tuple[int, int]] = []
    for i, n in enumerate(names):
        m = _U.match(n)
        if m and f"{m['layer']}.v{m['rest']}" in idx:
            out.append((i, idx[f"{m['layer']}.v{m['rest']}"]))
            continue
        m = _SIN.match(n)
        if m and f"{m['base']}|cos_deg" in idx:
            out.append((i, idx[f"{m['base']}|cos_deg"]))
    return out


def spatial(a: np.ndarray, k: int, flip: bool) -> np.ndarray:
    """Apply a D4 element to the last two (row, col) axes."""
    if flip:
        a = a[..., ::-1]
    return np.ascontiguousarray(np.rot90(a, k, axes=(-2, -1)))


def rotate_vectors(
    e: np.ndarray, n: np.ndarray, k: int, flip: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Physical (east, north) components after the same D4 element as ``spatial``."""
    if flip:
        e = -e
    for _ in range(k % 4):
        e, n = -n, e
    return e, n


@dataclass(frozen=True)
class _Pair:
    east: int
    north: int
    valid: int | None
    mean_e: float
    std_e: float
    mean_n: float
    std_n: float


class D4Augment:
    """Random D4 transform of a (x (C, H, W), y (H, W), m (H, W)) training patch."""

    def __init__(
        self, names: Sequence[str], norm: NormalizationStats | None, fill_value: float
    ) -> None:
        self.names = tuple(names)
        self.fill_value = float(fill_value)
        lookup = {n: i for i, n in enumerate(norm.names)} if norm is not None else {}

        def stats(name: str) -> tuple[float, float]:
            i = lookup.get(name)
            if norm is None or i is None or norm.mean[i] is None:
                return 0.0, 1.0
            return float(norm.mean[i]), float(norm.std[i] or 1.0)  # type: ignore[arg-type]

        pairs = []
        for e, n in vector_pairs(self.names):
            layer = self.names[e].split(".", 1)[0]
            valid = f"{layer}.__valid__"
            me, se = stats(self.names[e])
            mn, sn = stats(self.names[n])
            pairs.append(
                _Pair(
                    e,
                    n,
                    self.names.index(valid) if valid in self.names else None,
                    me,
                    se,
                    mn,
                    sn,
                )
            )
        self.pairs: tuple[_Pair, ...] = tuple(pairs)

    def apply(
        self, x: np.ndarray, y: np.ndarray, m: np.ndarray, k: int, flip: bool
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if k % 4 == 0 and not flip:
            return x, y, m
        x, y, m = spatial(x, k, flip), spatial(y, k, flip), spatial(m, k, flip)
        for p in self.pairs:
            if p.valid is not None:
                ok = x[p.valid] > 0.5
            else:
                ok = ~((x[p.east] == self.fill_value) & (x[p.north] == self.fill_value))
            e = x[p.east][ok].astype(np.float64) * p.std_e + p.mean_e
            n = x[p.north][ok].astype(np.float64) * p.std_n + p.mean_n
            e, n = rotate_vectors(e, n, k, flip)
            x[p.east][ok] = ((e - p.mean_e) / p.std_e).astype(np.float32)
            x[p.north][ok] = ((n - p.mean_n) / p.std_n).astype(np.float32)
        return x, y, m

    def random(
        self, x: np.ndarray, y: np.ndarray, m: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        k, flip = D4[int(rng.integers(len(D4)))]
        return self.apply(x, y, m, k, flip)
