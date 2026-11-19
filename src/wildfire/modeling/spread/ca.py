"""OURS: a learned arrival-time spread automaton (``ours_ca``).

One model for every scene and horizon. It is physics-structured and trained end to end on our
multimodal inputs. The same equations run here (numpy, benchmark), in ``ca_train`` (torch,
training) and in ``web/demo/sim.js`` (browser, real time). Parity tests keep them identical.

State: ``T`` (H, W), the ignition time in hours after as_of (INF = not reached). The current
active fire starts at T = 0. Fire travels from a burning neighbour j to cell i along the unit
vector e = (i - j) / |i - j| (east, north) at a learned rate of spread:

    logit_ij(t) = A_i + b_ws * U_t + b_wa * (w_t . e) + b_sl * (s_i . e)
    rate_ij(t)  = exp(min(logit_ij, LOGIT_CAP))                       # metres per hour
    T_i         = min_j  T_j + |i - j| / rate_ij(t)   (accepted once it falls inside the step)

* ``A_i = bias + w . f_i``: per-cell log rate of spread from static inputs ``f_i`` (fuel type,
  canopy, dead fuel moisture, RH, ERC, years since burn, Sentinel-2 NDVI/NBR).
* ``w_t``: HRRR 10 m wind (u, v) from the forecast leads issued <= as_of, interpolated per
  step; ``U_t = |w_t|``. ``s_i = tan(slope) * upslope unit vector``.

This is a minimum-travel-time (Huygens) model, the scheme operational simulators use, with
rates learned from observed fire growth instead of taken from Rothermel tables. Time advances
in steps of ``dt_h`` with ``n_inner`` Jacobi relaxation passes per step, so the speed cap is
``n_inner * cell / dt_h`` (600 m/h at 60 m). Arrival times are continuous, so fronts are
sub-cell smooth. Forecast for horizon H: ``P_i = sigmoid((H - T_i) / tau_h)``. A deterministic
front never leaks probability across barriers (an earlier mean-field formulation did: replaced
2026-11-09 before any result was used).

Added 2026-11-09 (feature/demo-benchmarks).
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from wildfire.core.prediction import ModelFamily, PredictionKind, PredictionMeta, SpatialPrediction
from wildfire.core.scene import SceneInputs
from wildfire.modeling.spread.features import (
    FUEL_GROUPS,
    NONBURNABLE,
    _band,
    _filled,
    current_fire,
    growth_vector,
    scene_wind,
)

log = logging.getLogger(__name__)

STATIC_NAMES: tuple[str, ...] = (
    *(f"fuel_{g}" for g in FUEL_GROUPS),
    "nonburnable",
    "canopy_cover",  # /100
    "fm100",  # gridMET 100 h dead fuel moisture % / 30
    "rh_min",  # /100
    "erc",  # /100
    "years_since_burn",  # /40
    "ndvi",  # Sentinel-2 (nir - red) / (nir + red); 0 where unavailable
    "nbr",  # Sentinel-2 (nir - swir22) / (nir + swir22); 0 where unavailable
    "optical_valid",
)
# Neighbour offsets (drow, dcol) of the SOURCE cell j relative to the target cell i.
OFFSETS: tuple[tuple[int, int], ...] = (
    (-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1),
)  # fmt: skip
LOGIT_CAP = 9.0  # exp(9) ~ 8 km/h: numerical guard far above observed rates
CA_INPUTS = ("active_fire", "weather", "weather_daily", "slope", "aspect", "fbfm40", "canopy",
             "fire_history", "optical")  # fmt: skip


def travel_units(res_m: float) -> list[tuple[float, float, float]]:
    """(east, north, length_m) of the travel vector j -> i for each OFFSETS entry."""
    out = []
    for dr, dc in OFFSETS:
        # j = i + (dr, dc) => travel i - j = (-dr, -dc) in (row, col); row grows south
        east, north = -dc * res_m, dr * res_m
        length = float(np.hypot(east, north))
        out.append((east / length, north / length, length))
    return out


@dataclass(frozen=True)
class CAStatic:
    """Per-scene static fields the automaton needs (all (H, W) float32)."""

    feats: np.ndarray  # (F, H, W) in STATIC_NAMES order
    slope_e: np.ndarray  # tan(slope) * east component of the upslope direction
    slope_n: np.ndarray
    b0: np.ndarray  # initial state (current fire)
    valid: np.ndarray  # bool: current-fire layer valid
    res_m: float
    growth: tuple[float, float] = (0.0, 0.0)
    """Recent growth direction (east, north) scaled to [0, 1] (features.growth_vector); used
    only by params with b_growth > 0 (ours_ca v2, 2026-11-19)."""


def static_fields(inputs: SceneInputs) -> CAStatic:
    shape = inputs.spec.grid.shape
    fb = _band(inputs, "fbfm40", "fbfm40")
    fuel = np.zeros(shape, np.int32) if fb is None else np.where(fb[1], fb[0], 0)
    groups = [((fuel >= lo) & (fuel <= hi)).astype(np.float32) for lo, hi in FUEL_GROUPS.values()]
    nonburn = ((fuel >= NONBURNABLE[0]) & (fuel <= NONBURNABLE[1])).astype(np.float32)

    ndvi = np.zeros(shape, np.float32)
    nbr = np.zeros(shape, np.float32)
    opt_valid = np.zeros(shape, np.float32)
    bands = {b: _band(inputs, "optical", b) for b in ("red", "nir", "swir22")}
    if all(v is not None for v in bands.values()):
        (red, vr), (nir, vn), (sw, vs) = (bands["red"], bands["nir"], bands["swir22"])  # type: ignore[misc]
        ok = vr & vn & vs
        with np.errstate(invalid="ignore", divide="ignore"):
            nd = (nir - red) / (nir + red)
            nb = (nir - sw) / (nir + sw)
        ok &= np.isfinite(nd) & np.isfinite(nb)
        ndvi = np.where(ok, np.clip(nd, -1, 1), 0.0).astype(np.float32)
        nbr = np.where(ok, np.clip(nb, -1, 1), 0.0).astype(np.float32)
        opt_valid = ok.astype(np.float32)

    feats = np.stack(
        [
            *groups,
            nonburn,
            _filled(inputs, "canopy", "canopy_cover", 0.0) / 100.0,
            _filled(inputs, "weather_daily", "fm100_dminus1", 10.0) / 30.0,
            _filled(inputs, "weather_daily", "rh_min_dminus1", 30.0) / 100.0,
            _filled(inputs, "weather_daily", "erc_fuel_model_g_dminus1", 50.0) / 100.0,
            _filled(inputs, "fire_history", "years_since_burn", 40.0) / 40.0,
            ndvi,
            nbr,
            opt_valid,
        ]
    ).astype(np.float32)

    slope = _filled(inputs, "slope", "slope", 0.0)
    asp = _band(inputs, "aspect", "aspect")
    if asp is None:
        se = sn = np.zeros(shape, np.float32)
    else:
        a, av = asp
        up = np.deg2rad(np.where(av & np.isfinite(a), a, np.nan) + 180.0)
        t = np.tan(np.deg2rad(np.clip(slope, 0.0, 60.0)))
        se = np.nan_to_num(t * np.sin(up), nan=0.0).astype(np.float32)
        sn = np.nan_to_num(t * np.cos(up), nan=0.0).astype(np.float32)
    burning, valid = current_fire(inputs)
    if not np.all(np.isfinite(feats)):
        raise ValueError(f"non-finite CA features in {inputs.spec.scene_id}")
    return CAStatic(
        feats,
        se,
        sn,
        burning.astype(np.float32),
        valid,
        inputs.spec.grid.resolution_m,
        growth_vector(inputs),
    )


def wind_series(inputs: SceneInputs, horizon_h: float, dt_h: float) -> np.ndarray:
    """(n_steps, 2) scene-mean (u, v) at each step midpoint, linearly interpolated between
    the HRRR leads available at as_of; constant fallback from ``scene_wind``."""
    n = round(horizon_h / dt_h)
    times = (np.arange(n) + 0.5) * dt_h
    lay = inputs.get("weather")
    leads: list[tuple[float, float, float]] = []
    if lay is not None:
        names = [b.name for b in lay.meta.bands]
        for h in range(0, 49):
            ku, kv = f"u10_f{h:02d}", f"v10_f{h:02d}"
            if ku in names and kv in names:
                iu, iv = names.index(ku), names.index(kv)
                if lay.valid[iu].any() and lay.valid[iv].any():
                    leads.append((float(h), float(lay.data[iu][lay.valid[iu]].mean()),
                                  float(lay.data[iv][lay.valid[iv]].mean())))  # fmt: skip
    if not leads:
        w = scene_wind(inputs)
        return np.tile(np.array([[w.u, w.v]], np.float32), (n, 1))
    hs, us, vs = (np.array(c) for c in zip(*leads, strict=True))
    return np.stack([np.interp(times, hs, us), np.interp(times, hs, vs)], 1).astype(np.float32)


def _gelu(x: np.ndarray) -> np.ndarray:
    from scipy.special import erf

    return 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))  # exact (erf) GELU, as torch's default


def mlp_residual(mlp: dict[str, Any], feats: np.ndarray) -> np.ndarray:
    """(H, W) log-rate residual of a per-cell MLP F -> h -> h -> 1 over ``feats`` (F, H, W)."""
    f, h, w = feats.shape
    x = feats.reshape(f, -1).astype(np.float64)
    w1, b1 = np.asarray(mlp["w1"]), np.asarray(mlp["b1"])
    w2, b2 = np.asarray(mlp["w2"]), np.asarray(mlp["b2"])
    w3, b3 = np.asarray(mlp["w3"]), float(mlp["b3"])
    z = _gelu(w1 @ x + b1[:, None])
    z = _gelu(w2 @ z + b2[:, None])
    return (w3 @ z + b3).reshape(h, w)


INF = 1e9  # "not reached" (finite so torch gradients stay finite)
LOOKAHEAD = 0.5
"""Simulate to (1 + LOOKAHEAD) * H so cells the front reaches just after H get graded
probabilities (wind beyond the last forecast lead is held at that lead)."""


@dataclass(frozen=True)
class CAParams:
    static_names: tuple[str, ...]
    w: tuple[float, ...]
    bias: float
    b_wind_speed: float
    b_wind_align: float
    b_slope: float
    tau_h: float = 2.0
    dt_h: float = 0.2
    n_inner: int = 2
    b_growth: float = 0.0
    """v2 (2026-11-19): spread faster along the recent growth direction (CAStatic.growth)."""
    mlp: dict[str, Any] | None = None
    """v2: per-cell MLP residual on the log rate (keys w1, b1, w2, b2, w3, b3; GELU). 1x1 by
    construction, so the rate field does not depend on the grid resolution."""

    def __post_init__(self) -> None:
        if len(self.w) != len(self.static_names):
            raise ValueError("weights / names length mismatch")
        if not 0 < self.dt_h <= 1 or self.n_inner < 1 or self.tau_h <= 0:
            raise ValueError("need 0 < dt_h <= 1, n_inner >= 1, tau_h > 0")

    def log_rate(self, feats: np.ndarray) -> np.ndarray:
        a = np.tensordot(np.asarray(self.w, np.float32), feats, axes=1) + self.bias
        if self.mlp is not None:
            a = a + mlp_residual(self.mlp, feats)
        return a.astype(np.float32)

    def as_dict(self) -> dict[str, Any]:
        return {
            "static_names": list(self.static_names),
            "w": list(self.w),
            "bias": self.bias,
            "b_wind_speed": self.b_wind_speed,
            "b_wind_align": self.b_wind_align,
            "b_slope": self.b_slope,
            "tau_h": self.tau_h,
            "dt_h": self.dt_h,
            "n_inner": self.n_inner,
            "b_growth": self.b_growth,
            "mlp": self.mlp,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CAParams:
        return cls(
            static_names=tuple(d["static_names"]),
            w=tuple(float(v) for v in d["w"]),
            bias=float(d["bias"]),
            b_wind_speed=float(d["b_wind_speed"]),
            b_wind_align=float(d["b_wind_align"]),
            b_slope=float(d["b_slope"]),
            tau_h=float(d["tau_h"]),
            dt_h=float(d["dt_h"]),
            n_inner=int(d["n_inner"]),
            b_growth=float(d.get("b_growth", 0.0)),  # absent in v1 runs
            mlp=d.get("mlp"),
        )


def _shift(b: np.ndarray, dr: int, dc: int, fill: float) -> np.ndarray:
    """out[i] = b[i + (dr, dc)], ``fill`` outside the grid."""
    h, w = b.shape
    out = np.full_like(b, fill)
    rs, re = max(0, -dr), min(h, h - dr)
    cs, ce = max(0, -dc), min(w, w - dc)
    out[rs:re, cs:ce] = b[rs + dr : re + dr, cs + dc : ce + dc]
    return out


def arrival_times(
    params: CAParams, st: CAStatic, wind_uv: np.ndarray, b0: np.ndarray | None = None
) -> np.ndarray:
    """Ignition time (h) per cell after ``len(wind_uv)`` steps; NaN = not reached."""
    start = st.b0 if b0 is None else b0
    t_arr = np.where(start >= 0.5, 0.0, INF).astype(np.float32)
    a = params.log_rate(st.feats)
    units = travel_units(st.res_m)
    slope_terms = [params.b_slope * (st.slope_e * e + st.slope_n * n) for e, n, _ in units]
    for k, (u, v) in enumerate(wind_uv):
        t_end = (k + 1) * params.dt_h
        speed = float(np.hypot(u, v))
        travel = []
        for (e, n, length), sl in zip(units, slope_terms, strict=True):
            logit = a + params.b_wind_speed * speed + params.b_wind_align * (u * e + v * n) + sl
            if params.b_growth:
                logit = logit + params.b_growth * (st.growth[0] * e + st.growth[1] * n)
            travel.append((length / np.exp(np.minimum(logit, LOGIT_CAP))).astype(np.float32))
        for _ in range(params.n_inner):
            cand = np.full_like(t_arr, INF)
            for (dr, dc), tt in zip(OFFSETS, travel, strict=True):
                np.minimum(cand, _shift(t_arr, dr, dc, INF) + tt, out=cand)
            t_arr = np.where((t_arr >= INF) & (cand <= t_end), cand, t_arr).astype(np.float32)
    return np.where(t_arr >= INF, np.nan, t_arr).astype(np.float32)


def burn_probability(arrival_h: np.ndarray, horizon_h: float, tau_h: float) -> np.ndarray:
    """sigmoid((H - T) / tau). Cells not reached within the simulated (1 + LOOKAHEAD) * H are
    treated as arriving exactly then, the same clamp the training loss uses."""
    sim_h = horizon_h * (1 + LOOKAHEAD)
    t = np.minimum(np.nan_to_num(arrival_h, nan=sim_h), sim_h)
    z = (horizon_h - t) / tau_h
    return (0.5 * (1.0 + np.tanh(0.5 * z))).astype(np.float32)


@dataclass
class SpreadCAModel:
    """``WildfireModel`` wrapper over a fitted run (``run.json`` kind ``spread_ca``)."""

    run_path: Path
    name: str = ""
    family: ModelFamily = ModelFamily.LEARNED
    run: dict[str, Any] = field(default_factory=dict, init=False)
    version: str = field(default="", init=False)

    def __post_init__(self) -> None:
        self.run_path = Path(self.run_path)
        path = self.run_path / "run.json" if self.run_path.is_dir() else self.run_path
        self.run = json.loads(path.read_text())
        if self.run.get("kind") != "spread_ca":
            raise ValueError(f"{path}: kind {self.run.get('kind')!r}, expected 'spread_ca'")
        self.params = CAParams.from_dict(self.run["params"]["ca"])
        if self.params.static_names != STATIC_NAMES:
            raise ValueError(f"{path}: static feature layout differs from this code's")
        self.threshold = float(self.run["params"]["decision_threshold"])
        payload = json.dumps(self.run["params"], sort_keys=True).encode()
        self.version = hashlib.sha256(payload).hexdigest()[:12]
        if not self.name:
            self.name = str(self.run["name"])
        self._fit = frozenset(self.run["fit_scenes"])

    def predict(self, inputs: SceneInputs, horizon_h: float) -> SpatialPrediction:
        if inputs.spec.scene_id in self._fit:
            log.warning("%s: predicting on a TRAINING scene %s", self.name, inputs.spec.scene_id)
        st = static_fields(inputs)
        n_steps = round(horizon_h * (1 + LOOKAHEAD) / self.params.dt_h)
        arr = arrival_times(self.params, st, wind_series(inputs, n_steps * self.params.dt_h,
                                                         self.params.dt_h))  # fmt: skip
        b = burn_probability(arr, horizon_h, self.params.tau_h)
        b[~st.valid] = np.nan
        return SpatialPrediction(
            meta=PredictionMeta(
                scene_id=inputs.spec.scene_id,
                fire_id=inputs.spec.fire_id,
                as_of=inputs.spec.as_of,
                horizon_h=horizon_h,
                kind=PredictionKind.PROBABILITY,
                model_name=self.name,
                model_version=self.version,
                model_family=self.family,
                grid=inputs.spec.grid,
                inputs_used=tuple(n for n in CA_INPUTS if n in inputs.layers),
                params={
                    "decision_threshold": self.threshold,
                    "dt_h": self.params.dt_h,
                    "tau_h": self.params.tau_h,
                },
            ),
            values=b.astype(np.float32),
        )
