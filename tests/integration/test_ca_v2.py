"""ours_ca v2 (review 2026-11-19): per-cell MLP rate field, growth drift, far-front loss.
Parity numpy / torch / browser JS, physical sanity, v1 backward compatibility, fixture fit."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tests.conftest import REPO
from wildfire.modeling.spread.ca import (
    STATIC_NAMES,
    CAParams,
    CAStatic,
    arrival_times,
    mlp_residual,
)

H, W, RES = 30, 40, 60.0


def _static(growth: tuple[float, float] = (0.0, 0.0), seed: int = 0) -> CAStatic:
    rng = np.random.default_rng(seed)
    feats = rng.uniform(0, 1, (len(STATIC_NAMES), H, W)).astype(np.float32) * 0.2
    feats[STATIC_NAMES.index("nonburnable")] = 0.0
    b0 = np.zeros((H, W), np.float32)
    b0[14:16, 19:21] = 1.0
    se = rng.normal(0, 0.05, (H, W)).astype(np.float32)
    sn = rng.normal(0, 0.05, (H, W)).astype(np.float32)
    return CAStatic(feats, se, sn, b0, np.ones((H, W), bool), RES, growth)


def _mlp(seed: int = 1, hidden: int = 6) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    f = len(STATIC_NAMES)
    return {
        "w1": (rng.normal(0, 0.5, (hidden, f))).tolist(),
        "b1": rng.normal(0, 0.1, hidden).tolist(),
        "w2": (rng.normal(0, 0.5, (hidden, hidden))).tolist(),
        "b2": rng.normal(0, 0.1, hidden).tolist(),
        "w3": rng.normal(0, 0.5, hidden).tolist(),
        "b3": 0.05,
    }


def _params(**kw: object) -> CAParams:
    base: dict[str, object] = dict(
        bias=3.8, b_wind_speed=0.04, b_wind_align=0.2, b_slope=1.0, dt_h=0.2
    )
    base.update(kw)
    return CAParams(static_names=STATIC_NAMES, w=(0.0,) * len(STATIC_NAMES), **base)  # type: ignore[arg-type]


def test_v1_params_without_new_keys_load_as_v1() -> None:
    d = _params().as_dict()
    for k in ("b_growth", "mlp"):
        d.pop(k)
    p = CAParams.from_dict(d)
    assert p.b_growth == 0.0 and p.mlp is None


def test_growth_drift_pushes_spread_along_recent_growth() -> None:
    calm = np.zeros((60, 2), np.float32)
    north = arrival_times(_params(b_growth=2.0), _static(growth=(0.0, 1.0)), calm)
    none = arrival_times(_params(b_growth=2.0), _static(growth=(0.0, 0.0)), calm)
    rows_n = np.flatnonzero((~np.isnan(north)).any(axis=1))
    rows_0 = np.flatnonzero((~np.isnan(none)).any(axis=1))
    assert (14 - rows_n.min()) > (14 - rows_0.min())  # reaches further north
    assert (rows_n.max() - 15) <= (rows_0.max() - 15)  # and not further south


def test_mlp_residual_matches_torch() -> None:
    torch = pytest.importorskip("torch")
    from wildfire.modeling.spread.ca_train import TorchCA

    mlp = _mlp()
    st = _static()
    m = TorchCA(len(STATIC_NAMES), mlp_hidden=6)
    assert m.mlp is not None
    convs = [c for c in m.mlp if isinstance(c, torch.nn.Conv2d)]
    with torch.no_grad():
        convs[0].weight.copy_(torch.tensor(mlp["w1"])[:, :, None, None])
        convs[0].bias.copy_(torch.tensor(mlp["b1"]))  # type: ignore[union-attr]
        convs[1].weight.copy_(torch.tensor(mlp["w2"])[:, :, None, None])
        convs[1].bias.copy_(torch.tensor(mlp["b2"]))  # type: ignore[union-attr]
        convs[2].weight.copy_(torch.tensor([mlp["w3"]])[:, :, None, None])
        convs[2].bias.fill_(mlp["b3"])  # type: ignore[union-attr,arg-type]
        ref = m.mlp(torch.from_numpy(st.feats)[None])[0, 0].numpy()
    assert np.allclose(mlp_residual(mlp, st.feats), ref, atol=1e-5)
    # round trip through to_params keeps the same field
    assert np.allclose(mlp_residual(m._mlp_dict(), st.feats), ref, atol=1e-5)  # type: ignore[arg-type]


def test_torch_v2_arrival_matches_numpy() -> None:
    torch = pytest.importorskip("torch")
    from wildfire.modeling.spread.ca_train import TorchCA

    m = TorchCA(len(STATIC_NAMES), mlp_hidden=6, growth=True)
    with torch.no_grad():
        for prm in m.mlp.parameters():  # type: ignore[union-attr]
            prm.normal_(0, 0.3)
    p = m.to_params(0.2, 2)
    st = _static(growth=(0.6, -0.3))
    wind = np.tile([[3.0, 1.0]], (40, 1)).astype(np.float32)

    def t(x: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(x))[None]

    with torch.no_grad():
        at = m.arrival(
            t(st.feats), t(st.slope_e), t(st.slope_n), t(st.b0), t(wind), RES, 0.2, 2, 7,
            torch.tensor([st.growth], dtype=torch.float32),
        )[0].numpy()  # fmt: skip
    an = arrival_times(p, st, wind)
    reached = ~np.isnan(an)
    assert np.array_equal(reached, at < 1e8)
    assert np.allclose(at[reached], an[reached], atol=1e-3)


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_browser_engine_v2_matches_numpy(tmp_path: Path) -> None:
    p = _params(b_growth=1.5, mlp=_mlp())
    st = _static(growth=(0.4, 0.8))
    wind = np.tile([[2.0, -1.0]], (40, 1)).astype(np.float32)
    an = arrival_times(p, st, wind)
    payload = {
        "h": H, "w": W, "res": RES, "a": p.log_rate(st.feats).ravel().tolist(),
        "se": st.slope_e.ravel().tolist(), "sn": st.slope_n.ravel().tolist(),
        "b0": st.b0.ravel().tolist(), "wind": wind.tolist(), "params": p.as_dict(),
        "growth": list(st.growth),
    }  # fmt: skip
    (tmp_path / "in.json").write_text(json.dumps(payload))
    sim, inp = json.dumps(str(REPO / "web/demo/sim.js")), json.dumps(str(tmp_path / "in.json"))
    script = "\n".join([
        f"const {{ SpreadCA }} = require({sim});",
        f"const d = JSON.parse(require('fs').readFileSync({inp}));",
        "const f = (x) => Float32Array.from(x);",
        "const ca = new SpreadCA({ h: d.h, w: d.w, res: d.res, a: f(d.a), se: f(d.se),",
        "  sn: f(d.sn), params: d.params, growth: d.growth });",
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


def test_v2_fit_predict_on_fixtures(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from wildfire.core.dataset import read_index
    from wildfire.core.io import load_scene
    from wildfire.core.paths import DataPaths
    from wildfire.data.dataset_builder import build_dataset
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
    cfg = CATrainConfig(
        iterations=3, batch_scenes=2, rate_model="mlp", mlp_hidden=4, use_growth=True,
        far_weight=0.5,
    )  # fmt: skip
    run = fit_ca(fd, "ours_ca_v2-t", cfg)
    ca = run["params"]["ca"]
    assert ca["mlp"] is not None and len(ca["mlp"]["w1"]) == 4 and ca["b_growth"] >= 0.0
    model = create_model("spread", run_dir=str(write_run(run, tmp_path / "v2")))
    (e,) = [e for e in entries if e.fire_id == "fixture_fire_b"]
    pred = model.predict(load_scene(paths.root / e.scene_dir).inputs(), 24.0)
    assert pred.meta.kind.value == "probability" and np.isfinite(pred.values).any()
