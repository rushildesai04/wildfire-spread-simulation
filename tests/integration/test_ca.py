"""OURS (learned spread cellular automaton): equation parity across numpy / torch / browser
JS, physical sanity, and fit -> predict -> evaluate on the offline fixtures."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tests.conftest import REPO
from wildfire.modeling.spread.ca import STATIC_NAMES, CAParams, CAStatic, arrival_times

H, W, RES = 30, 40, 60.0


def _params(**kw: float) -> CAParams:
    base = dict(bias=4.0, b_wind_speed=0.04, b_wind_align=0.25, b_slope=1.5, dt_h=0.2)
    base.update(kw)
    w = [0.0] * len(STATIC_NAMES)
    w[STATIC_NAMES.index("nonburnable")] = -8.0
    return CAParams(static_names=STATIC_NAMES, w=tuple(w), **base)  # type: ignore[arg-type]


def _static(seed: int = 0, nonburn_col: int | None = None) -> CAStatic:
    rng = np.random.default_rng(seed)
    feats = rng.uniform(0, 1, (len(STATIC_NAMES), H, W)).astype(np.float32) * 0.2
    feats[STATIC_NAMES.index("nonburnable")] = 0.0
    if nonburn_col is not None:
        feats[STATIC_NAMES.index("nonburnable"), :, nonburn_col] = 1.0
    b0 = np.zeros((H, W), np.float32)
    b0[14:16, 19:21] = 1.0
    se = rng.normal(0, 0.05, (H, W)).astype(np.float32)
    sn = rng.normal(0, 0.05, (H, W)).astype(np.float32)
    return CAStatic(feats, se, sn, b0, np.ones((H, W), bool), RES)


def _wind(n: int = 40) -> np.ndarray:
    t = np.arange(n)
    return np.stack([4 + np.sin(t / 7), 1.5 * np.cos(t / 5)], 1).astype(np.float32)


def test_wind_pushes_fire_downwind() -> None:
    st = _static()
    arr = arrival_times(_params(), st, np.tile([[8.0, 0.0]], (40, 1)))
    burned = ~np.isnan(arr)
    cols = np.flatnonzero(burned.any(axis=0))
    assert cols.max() - 20 > 2 * (19 - cols.min())  # eastward reach >> westward
    assert arr[15, 19] == 0 and np.isnan(arr[0, 0])
    east, west = arr[15, 24], arr[15, 15]  # same distance from the ignition, opposite sides
    assert np.isnan(west) or east < west


def test_nonburnable_barrier_stops_spread() -> None:
    st = _static(nonburn_col=28)
    arr = arrival_times(_params(), st, np.tile([[8.0, 0.0]], (80, 1)))
    assert (~np.isnan(arr[:, 27])).any() and np.isnan(arr[:, 29:]).all()


def test_arrival_times_monotone_with_distance() -> None:
    """Uniform medium, no wind, no slope: arrival grows with distance from the ignition."""
    st = _static()
    st = CAStatic(np.zeros_like(st.feats), st.slope_e * 0, st.slope_n * 0, st.b0, st.valid, RES)
    arr = arrival_times(_params(b_wind_speed=0.0), st, np.zeros((60, 2), np.float32))
    row = arr[15, 21:]
    reached = row[~np.isnan(row)]
    assert len(reached) > 3 and np.all(np.diff(reached) > 0)


def test_torch_matches_numpy() -> None:
    torch = pytest.importorskip("torch")
    from wildfire.modeling.spread.ca_train import TorchCA

    p, st, wind = _params(), _static(), _wind()
    m = TorchCA(len(STATIC_NAMES))
    with torch.no_grad():
        m.w.copy_(torch.tensor(p.w))
        m.bias.fill_(p.bias)
        m.b_ws.fill_(p.b_wind_speed)
        m.raw_wa.fill_(float(np.log(np.expm1(p.b_wind_align))))
        m.raw_sl.fill_(float(np.log(np.expm1(p.b_slope))))

    def t(x: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(x))[None]

    at = (
        m.arrival(
            t(st.feats), t(st.slope_e), t(st.slope_n), t(st.b0), t(wind), RES, p.dt_h, p.n_inner, 7
        )[0]
        .detach()
        .numpy()
    )
    an = arrival_times(p, st, wind)
    reached = ~np.isnan(an)
    assert np.array_equal(reached, at < 1e8)
    assert np.allclose(at[reached], an[reached], atol=1e-4)
    # gradients reach every parameter through the unrolled front
    at_full = m.arrival(
        t(st.feats), t(st.slope_e), t(st.slope_n), t(st.b0), t(wind), RES, p.dt_h, p.n_inner, 7
    )
    at_full[at_full < 1e8].sum().backward()
    assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in (m.bias, m.raw_wa))
    assert float(m.bias.grad) < 0  # faster spread -> earlier arrival


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_browser_engine_matches_numpy(tmp_path: Path) -> None:
    p, st, wind = _params(), _static(), _wind()
    an = arrival_times(p, st, wind)
    payload = {
        "h": H, "w": W, "res": RES,
        "a": p.log_rate(st.feats).ravel().tolist(),
        "se": st.slope_e.ravel().tolist(), "sn": st.slope_n.ravel().tolist(),
        "b0": st.b0.ravel().tolist(), "wind": wind.tolist(), "params": p.as_dict(),
    }  # fmt: skip
    (tmp_path / "in.json").write_text(json.dumps(payload))
    sim = json.dumps(str(REPO / "web/demo/sim.js"))
    inp = json.dumps(str(tmp_path / "in.json"))
    script = "\n".join([
        f"const {{ SpreadCA }} = require({sim});",
        f"const d = JSON.parse(require('fs').readFileSync({inp}));",
        "const f = (x) => Float32Array.from(x);",
        "const ca = new SpreadCA({ h: d.h, w: d.w, res: d.res, a: f(d.a), se: f(d.se),",
        "  sn: f(d.sn), params: d.params });",
        "ca.reset(d.b0);",
        "for (const [u, v] of d.wind) ca.step(u, v);",
        "console.log(JSON.stringify(Array.from(ca.T, (x) => (isFinite(x) ? x : -1))));",
    ])  # fmt: skip
    out = subprocess.run(
        ["node", "-e", script], capture_output=True, text=True, timeout=60, check=True
    )
    aj = np.array(json.loads(out.stdout), np.float64).reshape(H, W)
    assert np.array_equal(aj < 0, np.isnan(an))
    assert np.allclose(aj[aj >= 0], an[~np.isnan(an)], atol=1e-3)


def test_fit_predict_evaluate_on_fixtures(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from wildfire.core.dataset import read_index
    from wildfire.core.io import load_scene
    from wildfire.core.paths import DataPaths
    from wildfire.data.dataset_builder import build_dataset
    from wildfire.evaluation.evaluator import evaluate
    from wildfire.modeling.registry import create_model
    from wildfire.modeling.spread.ca_train import CATrainConfig, fit_ca
    from wildfire.modeling.spread.fit import load_fit_data, write_run

    paths = DataPaths(tmp_path / "data")
    index = build_dataset(REPO / "configs/example_dataset_offline.yaml", paths)
    entries = read_index(index)
    split = paths.root / "split.json"
    split.write_text(
        json.dumps(
            {
                "train": [e.scene_id for e in entries if e.fire_id == "fixture_fire_a"],
                "test": [e.scene_id for e in entries if e.fire_id == "fixture_fire_b"],
            }
        )
    )
    fd = load_fit_data(paths.root, index, split, 24.0)
    run = fit_ca(fd, "ours_ca-t", CATrainConfig(iterations=3, batch_scenes=2))
    assert run["fit_fires"] == ["fixture_fire_a"] and len(run["loss_history"]) == 3
    model = create_model("spread", run_dir=str(write_run(run, tmp_path / "ca")))
    (e,) = [e for e in entries if e.fire_id == "fixture_fire_b"]
    scene = load_scene(paths.root / e.scene_dir)
    for horizon in (12.0, 24.0):  # one model for any horizon
        pred = model.predict(scene.inputs(), horizon)
        assert pred.meta.kind.value == "probability"
    (rec,) = evaluate(scene, [model.predict(scene.inputs(), 24.0)], "t")
    assert rec.threshold == run["params"]["decision_threshold"]
