"""Build the interactive benchmark demo: web/demo/ app shell + per-scene map overlays.

    python scripts/build_demo.py                 # -> data/demo/ (git-ignored)
    python -m http.server 8765 -d data/demo      # open http://localhost:8765

Everything shown is computed from artifacts the experiment already wrote: scenes
(data/scenes), predictions (data/predictions), evaluation records (data/evaluations/exp_*),
splits (data/splits). Scenes covered: every TEST scene of each split (the scenes models were
scored on, plus unscored ones of the same fires for the timeline). Overlays are RGBA PNGs on
the scene grid; their four corners are reprojected to lon/lat for the map.

Forecasts, observed and current fire are exported as raw 8-bit fields and coloured on the GPU
(web/demo/app.js) with bicubic sampling; error maps (TP/FP/FN) are computed there from each
record's own threshold and the observed target, so they visualise the evaluation (post hoc,
never fed to a model). Our model (``ours_ca``) also gets its simulator inputs
(``sim_<split>.bin``) so it can run live in the browser. Coloured PNG overlays of the first
version were replaced 2026-11-09 (see git a9f3070).

Added 2026-11-09 (feature/demo-benchmarks).
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from pyproj import Transformer

from wildfire.core.dataset import read_index
from wildfire.core.io import load_prediction, load_scene
from wildfire.core.scene import WildfireScene
from wildfire.evaluation.reports import bootstrap_by_fire, read_records
from wildfire.modeling.spread.ca import LOOKAHEAD, CAParams, static_fields, wind_series
from wildfire.modeling.spread.features import FUEL_GROUPS, scene_wind

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data"
APP = REPO / "web" / "demo"
SPLITS = ("fire", "year")
HORIZON = 24
REF = "persistence_buf480m"
log = logging.getLogger("build_demo")

FUEL_COLORS = {
    "grass": (233, 196, 106),
    "grass_shrub": (200, 170, 90),
    "shrub": (163, 177, 138),
    "timber_understory": (42, 157, 143),
    "timber_litter": (38, 70, 83),
    "slash": (141, 110, 99),
}
NB_COLORS = {
    91: (120, 120, 130),
    92: (230, 240, 250),
    93: (190, 200, 120),
    98: (74, 144, 226),
    99: (170, 160, 150),
}


def _png(path: Path, rgba: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba.astype(np.uint8), "RGBA").save(path, optimize=True)


def _rgba(h: int, w: int) -> np.ndarray:
    return np.zeros((h, w, 4), np.uint8)


def _stretch(x: np.ndarray, valid: np.ndarray, lo: float = 2, hi: float = 98) -> np.ndarray:
    if not valid.any():
        return np.zeros_like(x)
    a, b = np.percentile(x[valid], [lo, hi])
    return np.clip((x - a) / max(b - a, 1e-6), 0, 1) ** 0.85


def optical_pngs(scene: WildfireScene, out: Path) -> list[str]:
    lay = scene.inputs().get("optical")
    if lay is None:
        return []
    made = []
    combos = {"truecolor": ("red", "green", "blue"), "swir": ("swir22", "nir", "red")}
    names = [b.name for b in lay.meta.bands]
    for key, bands in combos.items():
        if not all(b in names for b in bands):
            continue
        idx = [names.index(b) for b in bands]
        valid = np.logical_and.reduce([lay.valid[i] for i in idx])
        rgb = np.stack([_stretch(lay.data[i], valid) for i in idx], -1)
        img = _rgba(*valid.shape)
        img[..., :3] = (rgb * 255).astype(np.uint8)
        img[..., 3] = np.where(valid, 255, 0)
        _png(out / f"{key}.png", img)
        made.append(key)
    return made


def fuels_png(scene: WildfireScene, out: Path) -> bool:
    lay = scene.inputs().get("fbfm40")
    if lay is None:
        return False
    f, valid = lay.data[0], lay.valid[0]
    img = _rgba(*valid.shape)
    for g, (lo, hi) in FUEL_GROUPS.items():
        sel = valid & (f >= lo) & (f <= hi)
        img[sel, :3] = FUEL_COLORS[g]
        img[sel, 3] = 200
    for code, col in NB_COLORS.items():
        sel = valid & (f == code)
        img[sel, :3] = col
        img[sel, 3] = 150
    _png(out / "fuels.png", img)
    return True


def gray_png(values: np.ndarray, path: Path) -> None:
    """Raw field in [0, 1] as 8-bit grayscale: the browser samples it on the GPU with
    bicubic filtering, so contours stay smooth at any zoom."""
    path.parent.mkdir(parents=True, exist_ok=True)
    v = np.clip(np.nan_to_num(values, nan=0.0), 0.0, 1.0)
    Image.fromarray(np.round(v * 255).astype(np.uint8), "L").save(path, optimize=True)


SIM_SCALE_A, SIM_SCALE_S = 1000.0, 10000.0


def export_sim(scene: WildfireScene, ca_params: dict[str, Any], path: Path) -> dict[str, Any]:
    """Inputs for the in-browser simulator (web/demo/sim.js): little-endian
    [A int16 x N][slope_e int16 x N][slope_n int16 x N][b0 uint8 x N] plus the forecast wind
    per step. A = per-cell log rate of spread (bias + w . f) for this split's fitted model."""
    params = CAParams.from_dict(ca_params)
    inp = scene.inputs()
    st = static_fields(inp)
    a = params.log_rate(st.feats)
    for name, arr, scale in (("A", a, SIM_SCALE_A), ("slope", st.slope_e, SIM_SCALE_S),
                             ("slope", st.slope_n, SIM_SCALE_S)):  # fmt: skip
        if np.abs(arr).max() * scale >= 32767:
            raise ValueError(f"{scene.spec.scene_id}: {name} overflows int16 export")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        for arr, scale in ((a, SIM_SCALE_A), (st.slope_e, SIM_SCALE_S), (st.slope_n, SIM_SCALE_S)):
            f.write(np.round(arr * scale).astype("<i2").tobytes())
        f.write((st.b0 >= 0.5).astype(np.uint8).tobytes())
    sim_h = HORIZON * (1 + LOOKAHEAD)
    wind = wind_series(inp, sim_h, params.dt_h)
    return {
        "file": path.name,
        "scale_a": SIM_SCALE_A,
        "scale_s": SIM_SCALE_S,
        "wind": [[round(float(u), 3), round(float(v), 3)] for u, v in wind],
        "growth": [round(float(g), 5) for g in st.growth],  # ours_ca v2 drift (0, 0) for v1
    }


def corners_lonlat(scene: WildfireScene) -> list[list[float]]:
    g = scene.spec.grid
    w, n = g.west, g.north
    e, s = w + g.width * g.resolution_m, n - g.height * g.resolution_m
    tr = Transformer.from_crs(g.crs, "EPSG:4326", always_xy=True)
    return [[round(c, 6) for c in tr.transform(x, y)] for x, y in ((w, n), (e, n), (e, s), (w, s))]


def wind_info(scene: WildfireScene) -> dict[str, Any]:
    inp = scene.inputs()
    w = scene_wind(inp)
    leads = []
    lay = inp.get("weather")
    if lay is not None:
        names = [b.name for b in lay.meta.bands]
        for h in range(0, HORIZON + 1, 6):
            ku, kv = f"u10_f{h:02d}", f"v10_f{h:02d}"
            if ku in names and kv in names:
                iu, iv = names.index(ku), names.index(kv)
                if lay.valid[iu].any():
                    leads.append(
                        {
                            "h": h,
                            "u": round(float(lay.data[iu][lay.valid[iu]].mean()), 2),
                            "v": round(float(lay.data[iv][lay.valid[iv]].mean()), 2),
                        }
                    )
    return {
        "u": round(w.u, 2),
        "v": round(w.v, 2),
        "speed": round(w.speed_mean, 2),
        "source": w.source,
        "leads": leads,
    }


def _f(v: Any, nd: int = 4) -> float | None:
    return None if v is None else round(float(v), nd)


def build(out: Path, overwrite: bool) -> Path:
    index = DATA / "datasets" / "ca_all" / "index.jsonl"
    entries = {e.scene_id: e for e in read_index(index)}
    splits = {s: json.loads((DATA / "splits" / f"{s}.json").read_text()) for s in SPLITS}
    records = {
        s: read_records(p)
        for s in SPLITS
        if (p := DATA / "evaluations" / f"exp_{s}" / "records.jsonl").exists()
    }
    if not records:
        raise SystemExit("no evaluation records; run scripts/run_experiment.py first")

    if out.exists() and overwrite:
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    for f in APP.iterdir():
        if f.is_file():
            shutil.copy2(f, out / f.name)

    by_scene: dict[str, dict[str, dict[str, Any]]] = defaultdict(lambda: defaultdict(dict))
    families: dict[str, str] = {}
    for split, recs in records.items():
        for r in recs:
            families[r.model_name] = r.model_family.value
            m = r.metrics
            by_scene[r.scene_id][split][r.model_name] = {
                "iou": _f(m.get("iou")),
                "new_iou": _f(m.get("new_iou")),
                "far_iou": _f(m.get("far_iou")),
                "precision": _f(m.get("precision")),
                "recall": _f(m.get("recall")),
                "brier": _f(m.get("brier")),
                "threshold": r.threshold,
            }

    leaderboard: dict[str, list[dict[str, Any]]] = {}
    for split, recs in records.items():
        rows: dict[str, dict[str, Any]] = {}
        for metric in ("new_iou", "far_iou", "iou"):
            for row in bootstrap_by_fire(recs, metric, baseline=REF):
                d = rows.setdefault(
                    row["model_name"],
                    {"model": row["model_name"], "family": families[row["model_name"]]},
                )
                d[metric] = {
                    k: _f(row.get(k))
                    for k in ("mean", "ci_low", "ci_high", "diff", "diff_ci_low", "diff_ci_high")
                }
                d["n_fires"] = row["n_fires"]
        leaderboard[split] = sorted(rows.values(), key=lambda d: -(d["new_iou"]["mean"] or 0))

    ours: dict[str, dict[str, Any]] = {}
    for split in SPLITS:
        run_json = next(  # v2 (review 2026-11-19) when trained, else v1
            (
                DATA / "runs" / split / r / "run.json"
                for r in ("ours_ca_v2", "ours_ca")
                if (DATA / "runs" / split / r / "run.json").exists()
            ),
            DATA / "runs" / split / "ours_ca" / "run.json",
        )
        if run_json.exists():
            run = json.loads(run_json.read_text())
            ours[split] = {
                "model": run["name"],
                "params": run["params"]["ca"],
                "decision_threshold": run["params"]["decision_threshold"],
                "coefficients": run.get("coefficients", {}),
                "train_new_iou": run.get("train_new_iou"),
                "fit_fires": len(run.get("fit_fires", [])),
                "lookahead": LOOKAHEAD,
            }

    wanted = sorted({sid for s in splits.values() for sid in s["test"]})
    fires: dict[str, dict[str, Any]] = {}
    for i, sid in enumerate(wanted, 1):
        e = entries[sid]
        scene = load_scene(DATA / e.scene_dir)
        sdir = out / "scenes" / sid
        layers = optical_pngs(scene, sdir)
        if fuels_png(scene, sdir):
            layers.append("fuels")
        cur = scene.inputs().get("active_fire")
        res = scene.spec.grid.resolution_m
        cur_km2 = 0.0
        burning = cur.data[0].astype(bool) & cur.valid[0] if cur is not None else None
        if burning is not None:
            gray_png(burning.astype(np.float32), sdir / "mask_current.png")
            cur_km2 = round(float(burning.sum()) * res * res / 1e6, 2)
            layers.append("current")
        target = scene.target_for_horizon(HORIZON)
        truth = target.data[0].astype(bool) & target.valid[0]
        gray_png(truth.astype(np.float32), sdir / "mask_observed.png")
        layers.append("observed")
        model_layers: dict[str, list[str]] = {}
        thresholds: dict[str, dict[str, float]] = {}
        sim_info: dict[str, Any] = {}
        for split, split_meta in splits.items():
            if sid not in split_meta["test"]:
                continue
            names = sorted(by_scene.get(sid, {}).get(split, {}))
            if not names:  # unscored scene (no current fire): still show the predictions
                names = sorted(
                    p.name.removesuffix(f"__{HORIZON}h.json")
                    for p in (DATA / "predictions" / sid).glob(f"*__{HORIZON}h.json")
                    if not p.name.endswith(
                        tuple(f"-{o}__{HORIZON}h.json" for o in SPLITS if o != split)
                    )
                )
            have = []
            for name in names:
                pj = DATA / "predictions" / sid / f"{name}__{HORIZON}h.json"
                if not pj.exists():
                    continue
                pred = load_prediction(pj)
                families.setdefault(name, pred.meta.model_family.value)
                thr = by_scene.get(sid, {}).get(split, {}).get(name, {}).get("threshold")
                if thr is None:
                    thr = pred.meta.params.get("decision_threshold", 0.5)
                thresholds.setdefault(split, {})[name] = float(thr)
                if not (sdir / f"prob_{name}.png").exists():
                    gray_png(np.nan_to_num(pred.values, nan=0.0), sdir / f"prob_{name}.png")
                have.append(name)
            model_layers[split] = have
            if split in ours:
                sim_info[split] = export_sim(
                    scene, ours[split]["params"], sdir / f"sim_{split}.bin"
                )
        fire = fires.setdefault(
            e.fire_id,
            {
                "fire_id": e.fire_id,
                "year": e.as_of.year,
                "region": e.region,
                "splits": [s for s, m in splits.items() if e.fire_id in m["test_fires"]],
                "scenes": [],
            },
        )
        fire["scenes"].append(
            {
                "scene_id": sid,
                "as_of": e.as_of.isoformat().replace("+00:00", "Z"),
                "corners": corners_lonlat(scene),
                "shape": list(scene.spec.grid.shape),
                "resolution_m": res,
                "layers": layers,
                "models": model_layers,
                "thresholds": thresholds,
                "sim": sim_info,
                "wind": wind_info(scene),
                "current_km2": cur_km2,
                "observed_km2": round(float(truth.sum()) * res * res / 1e6, 2),
                "metrics": by_scene.get(sid, {}),
            }
        )
        log.info("[%d/%d] %s (%d layers)", i, len(wanted), sid, len(list(sdir.glob("*.png"))))

    for f in fires.values():
        f["scenes"].sort(key=lambda s: s["as_of"])
    manifest = {
        "generated_from": {"index": str(index.relative_to(REPO)), "splits": list(SPLITS)},
        "horizon_h": HORIZON,
        "reference_model": REF,
        "families": families,
        "leaderboard": leaderboard,
        "ours": ours,
        "split_info": {
            s: {
                "train_fires": len(m["train_fires"]),
                "test_fires": len(m["test_fires"]),
                "train_scenes": len(m["train"]),
                "test_scenes": len(m["test"]),
            }
            for s, m in splits.items()
        },
        "fires": sorted(fires.values(), key=lambda f: (f["year"], f["fire_id"])),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, separators=(",", ":")))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=DATA / "demo")
    ap.add_argument("--overwrite", action="store_true", help="wipe the output directory first")
    args = ap.parse_args()
    from wildfire.logging_setup import configure_logging

    configure_logging(False)
    out = build(args.out, args.overwrite)
    print(f"demo built -> {out}\nserve: python -m http.server 8765 -d {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
