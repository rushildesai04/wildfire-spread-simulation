"""Leakage-safe dataset splits.

The unit of assignment is always the FIRE. Pixels, patches, and scenes of one fire are
strongly autocorrelated (same fuels, same weather, same front a few hours apart), so
they may never be divided between train and test. There is deliberately no API for
random pixel/patch/scene splits.

Strategies:
* ``held_out_fire``       hold out whole fires.
* ``held_out_year``       hold out years; a fire is assigned the year of its EARLIEST
                          scene, so a fire burning across New Year stays on one side.
* ``held_out_region``     hold out regions; a fire is assigned its most frequent region.
* ``held_out_ecosystem``  as region, using ecosystem labels.

Test groups are either listed explicitly (preferred for papers: reviewers can see them)
or drawn deterministically from a seeded RNG over the sorted group list.

Different fires can still be near-duplicates (adjacent fires in the same season share
weather, fuels, and smoke). ``apply_buffer`` removes TRAINING samples within a spatial
distance (and optionally a time window) of any test sample. Test data is never altered.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Collection, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from enum import StrEnum
from typing import Any

import numpy as np

from wildfire.core.dataset import DatasetEntry


class SplitStrategy(StrEnum):
    HELD_OUT_FIRE = "held_out_fire"
    HELD_OUT_YEAR = "held_out_year"
    HELD_OUT_REGION = "held_out_region"
    HELD_OUT_ECOSYSTEM = "held_out_ecosystem"


class SplitLeakageError(ValueError):
    pass


@dataclass(frozen=True)
class SampleInfo:
    """Split-relevant metadata of one scene (read from SceneSpec)."""

    scene_id: str
    fire_id: str
    year: int
    region: str | None = None
    ecosystem: str | None = None
    lonlat_bounds: tuple[float, float, float, float] | None = None
    as_of: datetime | None = None

    @classmethod
    def from_entry(cls, e: DatasetEntry) -> SampleInfo:
        return cls(e.scene_id, e.fire_id, e.year, e.region, e.ecosystem, e.lonlat_bounds, e.as_of)


@dataclass(frozen=True)
class Split:
    strategy: SplitStrategy
    test_groups: tuple[str, ...]
    train: tuple[SampleInfo, ...]
    test: tuple[SampleInfo, ...]
    seed: int | None
    buffer: dict[str, Any] | None = None
    """Buffer settings and the scene_ids removed from train by apply_buffer."""

    def to_json(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy.value,
            "test_groups": list(self.test_groups),
            "seed": self.seed,
            "train": [s.scene_id for s in self.train],
            "test": [s.scene_id for s in self.test],
            "train_fires": sorted({s.fire_id for s in self.train}),
            "test_fires": sorted({s.fire_id for s in self.test}),
            "buffer": self.buffer,
        }


EARTH_KM_PER_DEG_LAT = 110.57
EARTH_KM_PER_DEG_LON_EQUATOR = 111.32


def bbox_distance_km(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> float:
    """Approximate minimum distance between two lon/lat boxes (0 if they overlap).

    Equirectangular approximation at the mean latitude: adequate for buffers of
    1-200 km away from the poles; does not handle antimeridian-crossing boxes.
    """
    dx_deg = max(0.0, a[0] - b[2], b[0] - a[2])
    dy_deg = max(0.0, a[1] - b[3], b[1] - a[3])
    lat = math.radians((a[1] + a[3] + b[1] + b[3]) / 4.0)
    dx = dx_deg * EARTH_KM_PER_DEG_LON_EQUATOR * math.cos(lat)
    dy = dy_deg * EARTH_KM_PER_DEG_LAT
    return math.hypot(dx, dy)


def apply_buffer(split: Split, distance_km: float, window_days: float | None = None) -> Split:
    """Drop train samples within ``distance_km`` of any test sample (and, if ``window_days``
    is given, only those whose as_of is within that many days of the test sample).

    Prefer ``window_days=None`` for held-out fire/year evaluation: a same-site fire one season
    apart shares every static layer (terrain, fuels, fire history) with the test fire, and a
    365 d window lets it through (2026-11-09 review F-4: 2020-CASQF vs 2021-CATIA, 0 km, 379 d).
    """
    if distance_km < 0:
        raise ValueError("distance_km must be >= 0")
    for s in (*split.train, *split.test):
        if s.lonlat_bounds is None or (window_days is not None and s.as_of is None):
            raise ValueError(f"{s.scene_id}: buffer needs lonlat_bounds (and as_of for a window)")
    removed: list[str] = []
    kept: list[SampleInfo] = []
    for tr in split.train:
        assert tr.lonlat_bounds is not None
        near = False
        for te in split.test:
            assert te.lonlat_bounds is not None
            if bbox_distance_km(tr.lonlat_bounds, te.lonlat_bounds) > distance_km:
                continue
            if window_days is not None:
                assert tr.as_of is not None and te.as_of is not None
                if abs((tr.as_of - te.as_of).total_seconds()) > window_days * 86400:
                    continue
            near = True
            break
        if near:
            removed.append(tr.scene_id)
        else:
            kept.append(tr)
    out = replace(
        split,
        train=tuple(kept),
        buffer={
            "distance_km": distance_km,
            "window_days": window_days,
            "removed_from_train": removed,
        },
    )
    check_no_leakage(out)
    return out


def _fire_group(samples: Sequence[SampleInfo], strategy: SplitStrategy) -> dict[str, str]:
    by_fire: dict[str, list[SampleInfo]] = defaultdict(list)
    for s in samples:
        by_fire[s.fire_id].append(s)
    groups: dict[str, str] = {}
    for fire, ss in by_fire.items():
        if strategy is SplitStrategy.HELD_OUT_FIRE:
            groups[fire] = fire
        elif strategy is SplitStrategy.HELD_OUT_YEAR:
            groups[fire] = str(min(s.year for s in ss))
        else:
            attr = "region" if strategy is SplitStrategy.HELD_OUT_REGION else "ecosystem"
            values = [getattr(s, attr) for s in ss]
            if any(v is None for v in values):
                raise ValueError(
                    f"fire {fire}: {attr} missing on some scenes; cannot split by {attr}"
                )
            counts = Counter(values)
            top = max(counts.values())
            groups[fire] = min(v for v, c in counts.items() if c == top)  # deterministic tie-break
    return groups


def make_split(
    samples: Sequence[SampleInfo],
    strategy: SplitStrategy,
    test_groups: Collection[str] | None = None,
    test_fraction: float | None = None,
    seed: int = 0,
) -> Split:
    if (test_groups is None) == (test_fraction is None):
        raise ValueError("pass exactly one of test_groups or test_fraction")
    ids = [s.scene_id for s in samples]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate scene_id in samples")
    fire_group = _fire_group(samples, strategy)
    all_groups = sorted(set(fire_group.values()))
    if test_groups is not None:
        unknown = set(test_groups) - set(all_groups)
        if unknown:
            raise ValueError(f"unknown test groups: {sorted(unknown)}")
        chosen = set(test_groups)
        used_seed: int | None = None
    else:
        assert test_fraction is not None
        if not 0 < test_fraction < 1:
            raise ValueError("test_fraction must be in (0, 1)")
        n = max(1, round(test_fraction * len(all_groups)))
        if n >= len(all_groups):
            raise ValueError(
                f"only {len(all_groups)} groups; cannot hold out {n} and keep training data"
            )
        order = np.random.default_rng(seed).permutation(len(all_groups))
        chosen = {all_groups[i] for i in order[:n]}
        used_seed = seed
    train = tuple(s for s in samples if fire_group[s.fire_id] not in chosen)
    test = tuple(s for s in samples if fire_group[s.fire_id] in chosen)
    split = Split(strategy, tuple(sorted(chosen)), train, test, used_seed)
    check_no_leakage(split)
    return split


def check_no_leakage(split: Split) -> None:
    """Fail if any fire or scene is on both sides. Checks fire_id for every strategy."""
    train_fires = {s.fire_id for s in split.train}
    test_fires = {s.fire_id for s in split.test}
    shared = train_fires & test_fires
    if shared:
        raise SplitLeakageError(f"fires on both sides of split: {sorted(shared)}")
    shared_scenes = {s.scene_id for s in split.train} & {s.scene_id for s in split.test}
    if shared_scenes:
        raise SplitLeakageError(f"scenes on both sides of split: {sorted(shared_scenes)}")
