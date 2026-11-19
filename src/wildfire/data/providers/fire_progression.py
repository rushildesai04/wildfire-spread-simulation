"""Fire trajectory from VIIRS: where and when the fire was detected over the last days.

``active_fire`` is one snapshot (detections in (as_of - 24 h, as_of - 3 h]); a forecast also
benefits from the fire's recent growth. This layer reuses the FIRMS provider's search, fetch
and cache (``firms.py``; same API, same ``local_csv`` mode) with a longer lookback and no
targets, and rasterises each detection by its age ``as_of - t`` (hours):

* ``detected_<a>_<b>h`` (one band per window): 1 where a detection with a <= age < b covers
  the cell (the oldest window is closed: age <= lookback). The first window starts at the
  assumed latency; defaults: ``detected_3_24h``, ``detected_24_48h``, ``detected_48_72h``.
* ``hours_since_last_detection``: age of the newest detection covering the cell.
* ``hours_since_first_detection``: age of the oldest detection covering the cell (within the
  lookback: the fire may have reached the cell earlier).
* ``no_detection_in_lookback``: 1 where no detection covered the cell; both ``hours_since``
  bands are right-censored at the lookback there (flagged, as in ``goes_fdc.py``).

Leakage rule (same as ``active_fire``): a detection at time t is used only if
``as_of - lookback <= t`` and ``t + assumed_latency <= as_of``. Nothing after
``as_of - latency`` can enter any band (tests/unit/test_fire_progression.py).

Added 2026-11-18 (feature/explore-trajectory-calibration).
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from itertools import pairwise
from typing import Annotated

import numpy as np
from pydantic import Field, model_validator

from wildfire.core.layers import BandInfo, Layer, LayerMeta, LayerRole, ValueKind
from wildfire.core.provenance import Provenance
from wildfire.core.temporal import TemporalInfo
from wildfire.data.providers.base import Fetched, LayerRequest
from wildfire.data.providers.firms import Detection, Firms, FirmsParams, rasterize_detections

log = logging.getLogger(__name__)


class FireProgressionParams(FirmsParams):
    lookback_hours: Annotated[float, Field(gt=0, le=24 * 30)] = 72.0
    make_targets: bool = False
    window_edges_h: tuple[float, ...] = (24.0, 48.0, 72.0)
    """Upper age edges of the detection windows; the first window starts at the latency and
    the last edge must equal the lookback."""

    @model_validator(mode="after")
    def _check_progression(self) -> FireProgressionParams:
        if self.make_targets:
            raise ValueError("fire_progression is an input layer: make_targets must be false")
        e = self.window_edges_h
        if not e or any(b <= a for a, b in pairwise(e)):
            raise ValueError("window_edges_h must be strictly increasing")
        if e[0] <= self.assumed_latency_hours:
            raise ValueError("the first window edge must exceed assumed_latency_hours")
        if e[-1] != self.lookback_hours:
            raise ValueError("the last window edge must equal lookback_hours")
        return self


def window_band_names(p: FireProgressionParams) -> list[str]:
    los = [p.assumed_latency_hours, *p.window_edges_h[:-1]]
    return [f"detected_{lo:g}_{hi:g}h" for lo, hi in zip(los, p.window_edges_h, strict=True)]


class FireProgression(Firms):
    name = "fire_progression"
    params_model = FireProgressionParams

    def build(self, req: LayerRequest, fetched: list[Fetched]) -> list[Layer]:
        p = self.parse_params(req)
        assert isinstance(p, FireProgressionParams)
        spec, grid = req.spec, req.spec.grid
        as_of = spec.as_of
        latency = timedelta(hours=p.assumed_latency_hours)
        start = as_of - timedelta(hours=p.lookback_hours)
        input_end = as_of - latency
        dets = [d for d in self._detections(fetched, p) if start <= d.time <= input_end]

        los = [p.assumed_latency_hours, *p.window_edges_h[:-1]]
        his = list(p.window_edges_h)
        windows = np.zeros((len(his), *grid.shape), np.float32)
        last = np.full(grid.shape, np.inf)
        first = np.full(grid.shape, -np.inf)
        by_time: dict[datetime, list[Detection]] = {}
        for d in dets:
            by_time.setdefault(d.time, []).append(d)
        for t, group in sorted(by_time.items()):
            age = (as_of - t).total_seconds() / 3600.0
            # Second line of defence: the filter above already guarantees this.
            if not p.assumed_latency_hours <= age <= p.lookback_hours:
                raise AssertionError(f"inadmissible detection age {age} h")
            hit = rasterize_detections(group, grid).astype(bool)
            if not hit.any():
                continue
            for i, (lo, hi) in enumerate(zip(los, his, strict=True)):
                if lo <= age < hi or (i == len(his) - 1 and age == hi):
                    windows[i][hit] = 1.0
            last[hit] = np.minimum(last[hit], age)
            first[hit] = np.maximum(first[hit], age)
        never = ~np.isfinite(last)
        lb = np.float32(p.lookback_hours)
        data = np.concatenate(
            [
                windows,
                np.where(never, lb, last).astype(np.float32)[None],
                np.where(never, lb, first).astype(np.float32)[None],
                never.astype(np.float32)[None],
            ]
        )
        bands = (
            *(
                BandInfo(
                    name=n,
                    units="boolean",
                    description=f"VIIRS detection with age in [{lo:g}, {hi:g}) h before as_of",
                )
                for n, lo, hi in zip(window_band_names(p), los, his, strict=True)
            ),
            BandInfo(
                name="hours_since_last_detection",
                units="h",
                description=f"censored at {p.lookback_hours:g} h where not detected",
            ),
            BandInfo(
                name="hours_since_first_detection",
                units="h",
                description=f"within the {p.lookback_hours:g} h lookback; censored where none",
            ),
            BandInfo(name="no_detection_in_lookback", units="boolean"),
        )
        log.info(
            "fire_progression: %d admissible detection(s) in %d overpass time(s)",
            len(dets),
            len(by_time),
        )
        prov = Provenance(
            provider=self.name,
            dataset=p.source,
            license="NASA EOSDIS open data",
            citation="NASA FIRMS (LANCE / EOSDIS), VIIRS 375 m active fire product",
            sources=tuple(f.artifact for f in fetched),
        )
        return [
            Layer(
                meta=LayerMeta(
                    name=req.name,
                    role=LayerRole.INPUT,
                    value_kind=ValueKind.CONTINUOUS,
                    bands=bands,
                    temporal=TemporalInfo.observed(
                        start,
                        input_end,
                        latency,
                        note="detections with time + assumed latency <= as_of",
                    ),
                    provenance=prov.with_step(
                        "age_windows_and_rasterize",
                        window=[start.isoformat(), input_end.isoformat()],
                        window_edges_h=list(his),
                        min_confidence=p.min_confidence,
                        n_detections=len(dets),
                    ),
                    quality_flags=(
                        *self._quality_flags(p),
                        "hours_since_detection_right_censored",
                    ),
                ),
                data=data,
                valid=np.ones(data.shape, dtype=bool),
            )
        ]
