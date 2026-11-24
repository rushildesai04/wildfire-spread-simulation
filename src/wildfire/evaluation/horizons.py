"""Multi-day targets derived exactly from a fire's consecutive daily scenes.

Built scenes carry one target, ``fire_mask_future_24h``: VIIRS detections in
``(as_of, as_of + 24 h]``. A fire's scenes share one grid and are issued every 24 h, so the
detections in ``(as_of, as_of + k * 24 h]`` are the union of the 24 h targets of the scene
and of its next ``k - 1`` daily scenes. The union is exact (same detections, same filter,
same grid), so no data is downloaded and no scene file is changed: the longer targets are
added to the scene in memory, at evaluation time only.

A scene gets a k-day target only when all ``k - 1`` following scenes exist, start exactly
24 h apart, are on the same grid and were filtered with the same detection settings;
otherwise it is not scored at that horizon. The valid mask is the intersection of the
daily valid masks.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import timedelta

import numpy as np

from wildfire.core.dataset import DatasetEntry
from wildfire.core.layers import Layer
from wildfire.core.scene import WildfireScene, future_fire_mask_name
from wildfire.core.temporal import TemporalInfo

DAY_H = 24.0


def days_for(horizon_h: float) -> int:
    """Number of daily targets a horizon spans; only whole multiples of 24 h are derivable."""
    days = horizon_h / DAY_H
    if days < 1 or days != int(days):
        raise ValueError(f"derived horizons must be whole multiples of 24 h, got {horizon_h}")
    return int(days)


def following_entries(
    entry: DatasetEntry, by_fire: dict[str, list[DatasetEntry]], days: int
) -> list[DatasetEntry] | None:
    """The ``days - 1`` scenes after ``entry`` of its fire, each exactly 24 h later; else None."""
    seq = by_fire.get(entry.fire_id, [])
    by_time = {e.as_of: e for e in seq}
    out = []
    for k in range(1, days):
        nxt = by_time.get(entry.as_of + timedelta(hours=DAY_H * k))
        if nxt is None:
            return None
        out.append(nxt)
    return out


def _filter_params(layer: Layer) -> dict[str, object]:
    steps = layer.meta.provenance.steps
    params = dict(steps[-1].params) if steps else {}
    for key in ("window", "n_detections"):  # differ by day by construction
        params.pop(key, None)
    return params


def with_derived_target(
    scene: WildfireScene, following: Sequence[WildfireScene], horizon_h: float
) -> WildfireScene:
    """``scene`` plus a ``fire_mask_future_<horizon_h>h`` target built from daily targets."""
    days = days_for(horizon_h)
    if len(following) != days - 1:
        raise ValueError(f"{horizon_h} h needs {days - 1} following scene(s), got {len(following)}")
    name = future_fire_mask_name(horizon_h)
    if name in scene.layers:
        return scene
    daily = future_fire_mask_name(DAY_H)
    base = scene.target_for_horizon(DAY_H, daily)
    spec = scene.spec
    data = base.data.copy()
    valid = base.valid.copy()
    for k, nxt in enumerate(following, start=1):
        s = nxt.spec
        if s.fire_id != spec.fire_id:
            raise ValueError(f"{s.scene_id} is not of fire {spec.fire_id}")
        if s.grid != spec.grid:
            raise ValueError(f"{s.scene_id} is not on the grid of {spec.scene_id}")
        if s.as_of != spec.as_of + timedelta(hours=DAY_H * k):
            raise ValueError(f"{s.scene_id} is not {k} day(s) after {spec.scene_id}")
        t = nxt.target_for_horizon(DAY_H, daily)
        if _filter_params(t) != _filter_params(base):
            raise ValueError(f"{s.scene_id}: target filtered differently from {spec.scene_id}")
        data |= t.data
        valid &= t.valid
    end = spec.horizon_end(horizon_h)
    latency = base.meta.temporal.available_at - base.meta.temporal.valid_end  # type: ignore[operator]
    meta = base.meta.model_copy(
        update={
            "name": name,
            "temporal": TemporalInfo.observed(spec.as_of, end, latency),
            "provenance": base.meta.provenance.with_step(
                "union_of_daily_targets",
                scenes=[spec.scene_id, *(f.spec.scene_id for f in following)],
                interval="(as_of, as_of + horizon]",
            ),
        }
    )
    target = Layer(meta=meta, data=data.astype(base.data.dtype), valid=valid)
    return WildfireScene(
        spec=spec.model_copy(
            update={"target_horizons_h": tuple(sorted({*spec.target_horizons_h, horizon_h}))}
        ),
        layers={**scene.layers, name: target},
        missing=scene.missing,
    )


def derived_target_mask(scene: WildfireScene, horizon_h: float) -> np.ndarray:
    """Convenience for tests and reports: the (H, W) bool target of a derived horizon."""
    return scene.target_for_horizon(horizon_h).data[0].astype(bool)
