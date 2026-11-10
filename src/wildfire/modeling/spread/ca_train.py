"""Train ``ours_ca`` (see ``ca.py``) end to end on the TRAIN fires of a split. Needs [learn].

The arrival-time automaton is unrolled in torch with the same equations as
``ca.arrival_times``. Gradients flow through the continuous arrival times; the discrete
choices (which neighbour, which step) are piecewise constant, as in any min-plus model.
Training runs on 2x-downsampled grids (120 m). Rates are physical (m/h), so the parameters
carry over to inference at 60 m, and the 2x coarser grid makes training about 8x cheaper.
Loss: 1 - soft IoU between ``sigmoid((H - T) / tau)`` and the observed target on cells not
burning at as_of, per scene, averaged over scenes (the evaluation's spread metric, made
differentiable). The decision threshold is then chosen on the
training fires with the numpy simulator at full resolution (the inference path).

Added 2026-11-09 (feature/demo-benchmarks).
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from wildfire.modeling.spread.ca import (
    INF,
    LOGIT_CAP,
    LOOKAHEAD,
    OFFSETS,
    STATIC_NAMES,
    CAParams,
    arrival_times,
    burn_probability,
    static_fields,
    travel_units,
    wind_series,
)
from wildfire.modeling.spread.fit import (
    THRESHOLDS,
    FitData,
    _new_iou,
    _run_record,
    _scenes,
    _target,
    fire_mean,
)

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class CATrainConfig:
    horizon_h: float = 24.0
    train_downsample: int = 2
    train_dt_h: float = 0.4  # with downsample 2 and n_inner 2: same 600 m/h cap as inference
    infer_dt_h: float = 0.2
    n_inner: int = 2
    iterations: int = 200
    batch_scenes: int = 16
    lr: float = 0.05
    l2: float = 1e-3
    chunk_steps: int = 10
    seed: int = 0
    device: str = "cpu"


def _pad_to(a: np.ndarray, h: int, w: int, fill: float = 0.0) -> np.ndarray:
    out = np.full((*a.shape[:-2], h, w), fill, a.dtype)
    out[..., : a.shape[-2], : a.shape[-1]] = a
    return out


def _pool(a: np.ndarray, f: int, how: str) -> np.ndarray:
    h, w = a.shape[-2] // f * f, a.shape[-1] // f * f
    b = a[..., :h, :w].reshape(*a.shape[:-2], h // f, f, w // f, f)
    return b.mean(axis=(-3, -1)) if how == "mean" else b.max(axis=(-3, -1))


def _shift_t(b: torch.Tensor, dr: int, dc: int, fill: float) -> torch.Tensor:
    """Batched ca._shift: out[..., i] = b[..., i + (dr, dc)], ``fill`` outside."""
    h, w = b.shape[-2:]
    out = torch.full_like(b, fill)
    rs, re = max(0, -dr), min(h, h - dr)
    cs, ce = max(0, -dc), min(w, w - dc)
    out[..., rs:re, cs:ce] = b[..., rs + dr : re + dr, cs + dc : ce + dc]
    return out


class TorchCA(torch.nn.Module):
    def __init__(self, n_static: int) -> None:
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(n_static))
        self.bias = torch.nn.Parameter(torch.tensor(float(np.log(40.0))))  # ~40 m/h
        self.b_ws = torch.nn.Parameter(torch.tensor(0.05))
        # Physics prior (2026-11-09): spread is never faster upwind or downslope than the
        # reverse, so wind-alignment and slope coefficients are >= 0 (softplus). Unconstrained
        # fits drifted slightly negative, which would make the live simulator run upwind.
        self.raw_wa = torch.nn.Parameter(torch.tensor(float(np.log(np.expm1(0.15)))))
        self.raw_sl = torch.nn.Parameter(torch.tensor(float(np.log(np.expm1(1.0)))))
        self.log_tau = torch.nn.Parameter(torch.tensor(float(np.log(3.0))))

    @property
    def b_wa(self) -> torch.Tensor:
        return torch.nn.functional.softplus(self.raw_wa)

    @property
    def b_sl(self) -> torch.Tensor:
        return torch.nn.functional.softplus(self.raw_sl)

    def arrival(
        self,
        feats: torch.Tensor,  # (N, F, H, W)
        se: torch.Tensor,  # (N, H, W)
        sn: torch.Tensor,
        b0: torch.Tensor,
        wind: torch.Tensor,  # (N, T, 2)
        res_m: float,
        dt_h: float,
        n_inner: int,
        chunk: int,
    ) -> torch.Tensor:
        a = torch.einsum("f,nfhw->nhw", self.w, feats) + self.bias
        units = travel_units(res_m)
        g = [a + self.b_sl * (se * e + sn * n) for e, n, _ in units]

        def run(t_arr: torch.Tensor, w_chunk: torch.Tensor, k0: int) -> torch.Tensor:
            for k in range(w_chunk.shape[1]):
                t_end = (k0 + k + 1) * dt_h
                u, v = w_chunk[:, k, 0], w_chunk[:, k, 1]
                speed = torch.sqrt(u * u + v * v)
                travel = []
                for (e, n, length), gd in zip(units, g, strict=True):
                    c = (self.b_ws * speed + self.b_wa * (u * e + v * n))[:, None, None]
                    travel.append(length * torch.exp(-torch.clamp(gd + c, max=LOGIT_CAP)))
                for _ in range(n_inner):
                    cand = torch.full_like(t_arr, INF)
                    for (dr, dc), tt in zip(OFFSETS, travel, strict=True):
                        cand = torch.minimum(cand, _shift_t(t_arr, dr, dc, INF) + tt)
                    t_arr = torch.where((t_arr >= INF) & (cand <= t_end), cand, t_arr)
            return t_arr

        t_arr = torch.where(b0 >= 0.5, torch.zeros_like(b0), torch.full_like(b0, INF))
        for s0 in range(0, wind.shape[1], chunk):
            t_arr = checkpoint(run, t_arr, wind[:, s0 : s0 + chunk], s0, use_reentrant=False)
        return t_arr

    def to_params(self, dt_h: float, n_inner: int) -> CAParams:
        return CAParams(
            static_names=STATIC_NAMES,
            w=tuple(float(x) for x in self.w.detach().cpu()),
            bias=float(self.bias.detach()),
            b_wind_speed=float(self.b_ws.detach()),
            b_wind_align=float(self.b_wa.detach()),
            b_slope=float(self.b_sl.detach()),
            tau_h=float(self.log_tau.detach().exp()),
            dt_h=dt_h,
            n_inner=n_inner,
        )


def fit_ca(fd: FitData, name: str, cfg: CATrainConfig | None = None) -> dict[str, Any]:
    cfg = cfg or CATrainConfig()
    if cfg.horizon_h != fd.horizon_h:
        raise ValueError("config horizon != fit horizon")
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    f = cfg.train_downsample
    sim_h = cfg.horizon_h * (1 + LOOKAHEAD)
    n_train = round(sim_h / cfg.train_dt_h)
    n_infer = round(sim_h / cfg.infer_dt_h)

    full, coarse = [], []
    for e, scene in _scenes(fd):
        inp = scene.inputs()
        st = static_fields(inp)
        truth, tvalid = _target(scene, fd.horizon_h)
        dom = tvalid & st.valid & (st.b0 < 0.5)
        if not dom.any():
            continue
        full.append((e, st, wind_series(inp, n_infer * cfg.infer_dt_h, cfg.infer_dt_h), truth, dom))
        b0c = _pool(st.b0, f, "max")
        coarse.append((
            _pool(st.feats, f, "mean"), _pool(st.slope_e, f, "mean"), _pool(st.slope_n, f, "mean"),
            b0c, wind_series(inp, n_train * cfg.train_dt_h, cfg.train_dt_h),
            _pool(truth.astype(np.float32), f, "max"),
            (_pool(dom.astype(np.float32), f, "max") > 0) & (b0c < 0.5),
        ))  # fmt: skip
    if not full:
        raise SystemExit("no training scene has a current fire; nothing to fit")
    res = {d[1].res_m for d in full}
    if len(res) != 1:
        raise ValueError(f"mixed grid resolutions {res}")
    res_c = res.pop() * f
    hmax = max(c[0].shape[-2] for c in coarse)
    wmax = max(c[0].shape[-1] for c in coarse)
    log.info("ours_ca: %d training scenes at %g m, %d steps of %g h", len(full), res_c, n_train,
             cfg.train_dt_h)  # fmt: skip
    dev = torch.device(cfg.device)

    def batch(idx: np.ndarray) -> tuple[torch.Tensor, ...]:
        def t(i: int, fill: float = 0.0) -> torch.Tensor:
            arr = np.stack([_pad_to(np.asarray(coarse[j][i], np.float32), hmax, wmax, fill)
                            if i != 4 else coarse[j][i] for j in idx])  # fmt: skip
            return torch.from_numpy(np.ascontiguousarray(arr, np.float32)).to(dev)

        return t(0), t(1), t(2), t(3), t(4), t(5), t(6)

    model = TorchCA(len(STATIC_NAMES)).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.iterations)
    history: list[float] = []
    t0 = time.time()
    for it in range(cfg.iterations):
        pick = rng.choice(len(coarse), size=min(cfg.batch_scenes, len(coarse)), replace=False)
        feats, se, sn, b0, wind, y, m = batch(pick)
        t_arr = model.arrival(feats, se, sn, b0, wind, res_c, cfg.train_dt_h, cfg.n_inner,
                              cfg.chunk_steps)  # fmt: skip
        # unreached cells count as arriving at the end of the simulated window (same clamp
        # as ca.burn_probability): finite loss, no gradient through an arrival that never was
        logits = (cfg.horizon_h - torch.clamp(t_arr, max=sim_h)) / model.log_tau.exp()
        # Soft IoU on the spread domain (2026-11-09: plain BCE over whole scenes is dominated
        # by far, easy negatives and drove the model to stop spreading; train new-IoU 0.04).
        p = torch.sigmoid(logits) * m
        ym = y * m
        inter = (p * ym).sum(dim=(1, 2))
        union = (p + ym - p * ym).sum(dim=(1, 2))
        soft_iou = inter / union.clamp(min=1e-6)
        loss = (1.0 - soft_iou).mean() + cfg.l2 * (model.w**2).sum()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"ours_ca: non-finite loss at iteration {it}")
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        history.append(round(float(loss.detach()), 6))
        if it % 10 == 0 or it == cfg.iterations - 1:
            cur = model.to_params(cfg.infer_dt_h, cfg.n_inner)
            log.info(
                "it %d loss %.5f bias %.2f b_ws %.3f b_wa %.3f b_sl %.2f tau %.2f h (%.0fs)",
                it, history[-1], cur.bias, cur.b_wind_speed, cur.b_wind_align, cur.b_slope,
                cur.tau_h,
                time.time() - t0,
            )  # fmt: skip
    params = model.to_params(cfg.infer_dt_h, cfg.n_inner)

    # decision threshold on training fires, numpy simulator at full resolution
    per_t: dict[float, dict[str, list[float]]] = {float(t): defaultdict(list) for t in THRESHOLDS}
    for e, st, wind_np, truth, nd in full:
        prob = burn_probability(arrival_times(params, st, wind_np), cfg.horizon_h, params.tau_h)
        for t in THRESHOLDS:
            s = _new_iou(truth[nd], prob[nd] >= t)
            if s is not None:
                per_t[float(t)][e.fire_id].append(s)
    curve = {t: fire_mean(v) for t, v in per_t.items()}
    best_t = max(curve, key=lambda t: (curve[t], -abs(t - 0.5)))
    return _run_record(
        "spread_ca", name, fd, [d[0].scene_id for d in full],
        {"ca": params.as_dict(), "decision_threshold": best_t},
        train_new_iou=curve[best_t],
        threshold_curve={f"{t:.2f}": round(v, 5) for t, v in curve.items()},
        loss_history=history,
        train_seconds=round(time.time() - t0, 1),
        config=cfg.__dict__,
        coefficients={
            **{f"w.{n}": round(v, 4) for n, v in zip(STATIC_NAMES, params.w, strict=True)},
            "bias": round(params.bias, 4),
            "b_wind_speed": round(params.b_wind_speed, 4),
            "b_wind_align": round(params.b_wind_align, 4),
            "b_slope": round(params.b_slope, 4),
            "tau_h": round(params.tau_h, 4),
        },
    )  # fmt: skip
