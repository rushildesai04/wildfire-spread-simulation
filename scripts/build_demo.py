"""Build the interactive benchmark demo: web/demo/ app shell + per-scene map overlays.

    python scripts/build_demo.py                 # -> data/demo/ (git-ignored)
    python -m http.server 8765 -d data/demo      # open http://localhost:8765

Everything shown is computed from artifacts the experiment already wrote: scenes
(data/scenes), predictions (data/predictions), evaluation records (data/evaluations/exp_*),
splits (data/splits). Scenes covered: every TEST scene of each split (the scenes models were
scored on, plus unscored ones of the same fires for the timeline). Overlays are RGBA PNGs on
the scene grid; their four corners are reprojected to lon/lat for the map.

Error maps (TP/FP/FN) use each record's own threshold and the scene's observed target, i.e.
they visualise the evaluation; they are post hoc and never feed a model.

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
ERR = {"tp": (255, 183, 3, 235), "fp": (76, 201, 240, 200), "fn": (247, 37, 133, 220)}
# inferno-like ramp for probabilities (p in 0..1 -> RGB)
RAMP = np.array(
    [
        [40, 11, 84],
        [101, 21, 110],
        [159, 42, 99],
        [212, 72, 66],
        [245, 125, 21],
        [250, 193, 39],
        [252, 255, 164],
    ],
    np.float32,
)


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


def hillshade_png(scene: WildfireScene, out: Path) -> bool:
    lay = scene.inputs().get("elevation")
    if lay is None:
        return False
    z, valid = lay.data[0].astype(np.float64), lay.valid[0]
    z = np.where(valid, z, np.nanmean(np.where(valid, z, np.nan)))
    res = scene.spec.grid.resolution_m
    gy, gx = np.gradient(z, res)
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    az, alt = np.deg2rad(315.0), np.deg2rad(45.0)
    hs = np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect)
    hs = np.clip(hs, 0, 1)
    img = _rgba(*valid.shape)
    img[..., :3] = (hs * 255)[..., None].astype(np.uint8)
    img[..., 3] = np.where(valid, 170, 0)
    _png(out / "hillshade.png", img)
    return True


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


def mask_png(mask: np.ndarray, color: tuple[int, int, int], alpha: int, path: Path) -> None:
    img = _rgba(*mask.shape)
    img[mask, :3] = color
    img[mask, 3] = alpha
    _png(path, img)


def front_png(burning: np.ndarray, path: Path) -> None:
    """Current fire as a bright perimeter over a faint fill, so layers beneath stay visible."""
    from scipy import ndimage

    edge = burning & ~ndimage.binary_erosion(burning, border_value=0)
    edge = ndimage.binary_dilation(edge) & ~ndimage.binary_erosion(burning, iterations=2)
    img = _rgba(*burning.shape)
    img[burning] = (255, 214, 102, 70)
    img[edge] = (255, 243, 196, 255)
    _png(path, img)


def prob_png(values: np.ndarray, path: Path) -> None:
    p = np.nan_to_num(values, nan=0.0)
    t = np.clip(p, 0, 1) * (len(RAMP) - 1)
    i0 = np.floor(t).astype(int).clip(0, len(RAMP) - 2)
    frac = (t - i0)[..., None]
    rgb = RAMP[i0] * (1 - frac) + RAMP[i0 + 1] * frac
    img = _rgba(*p.shape)
    img[..., :3] = rgb.astype(np.uint8)
    img[..., 3] = np.where(p >= 0.03, np.clip(60 + p * 195, 0, 235), 0).astype(np.uint8)
    _png(path, img)


def error_png(truth: np.ndarray, hard: np.ndarray, domain: np.ndarray, path: Path) -> None:
    img = _rgba(*truth.shape)
    for key, sel in (("fn", truth & ~hard), ("fp", ~truth & hard), ("tp", truth & hard)):
        sel = sel & domain
        img[sel] = ERR[key]
    _png(path, img)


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

    wanted = sorted({sid for s in splits.values() for sid in s["test"]})
    fires: dict[str, dict[str, Any]] = {}
    for i, sid in enumerate(wanted, 1):
        e = entries[sid]
        scene = load_scene(DATA / e.scene_dir)
        sdir = out / "scenes" / sid
        layers = optical_pngs(scene, sdir)
        if hillshade_png(scene, sdir):
            layers.append("hillshade")
        if fuels_png(scene, sdir):
            layers.append("fuels")
        cur = scene.inputs().get("active_fire")
        res = scene.spec.grid.resolution_m
        cur_km2 = 0.0
        burning = cur.data[0].astype(bool) & cur.valid[0] if cur is not None else None
        if burning is not None:
            front_png(burning, sdir / "current.png")
            cur_km2 = round(float(burning.sum()) * res * res / 1e6, 2)
            layers.append("current")
        target = scene.target_for_horizon(HORIZON)
        truth = target.data[0].astype(bool) & target.valid[0]
        mask_png(truth, (255, 69, 0), 210, sdir / "observed.png")
        layers.append("observed")
        model_layers: dict[str, list[str]] = {}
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
                if not (sdir / f"pred_{name}.png").exists():
                    prob_png(pred.values, sdir / f"pred_{name}.png")
                    thr = by_scene.get(sid, {}).get(split, {}).get(name, {}).get("threshold")
                    thr = (
                        thr if thr is not None else pred.meta.params.get("decision_threshold", 0.5)
                    )
                    domain = target.valid[0] & np.isfinite(pred.values)
                    hard = np.nan_to_num(pred.values, nan=0.0) >= float(thr)
                    error_png(truth, hard, domain, sdir / f"err_{name}.png")
                have.append(name)
            model_layers[split] = have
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
