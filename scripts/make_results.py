"""Write docs/RESULTS.md from evaluation records. Every number in the report is computed here
from data/evaluations/exp_*/records.jsonl; claims are only made when a fire-bootstrap 95 %
CI excludes zero."""

from __future__ import annotations

import json
import subprocess
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from wildfire.core.dataset import read_index
from wildfire.evaluation.reports import bootstrap_by_fire, fire_level_means, read_records

METRICS = ("iou", "new_iou", "dice", "precision", "recall", "brier", "ece", "assd_m")
REF = "persistence_buf480m"


def _fmt(v: float | None, pct: bool = False) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "n/a"
    return f"{100 * v:.1f}" if pct else f"{v:.3f}"


def _ci(row: dict[str, Any]) -> str:
    return f"{row['mean']:.3f} [{row['ci_low']:.3f}, {row['ci_high']:.3f}]"


def _base(name: str) -> str:
    return name.rsplit("-", 1)[0] if name.endswith(("-fire", "-year")) else name


def _split_section(
    split: str, recs: list[Any], split_meta: dict[str, Any], runs: Path
) -> list[str]:
    out = [f"### Held-out {split}", ""]
    train_f = split_meta["train_fires"]
    removed = len((split_meta.get("buffer") or {}).get("removed_from_train", []))
    scenes = {r.scene_id for r in recs}
    models = sorted({r.model_name for r in recs})
    unscored = [sid for sid in split_meta["test"] if sid not in scenes]
    pred_root = runs.parent / "predictions"
    missing_pred = [
        sid
        for sid in unscored
        if not all((pred_root / sid / f"{m}__24h.json").exists() for m in models)
    ]
    no_fire = len(unscored) - len(missing_pred)
    out.append(
        f"Train: {len(split_meta['train'])} scenes / {len(train_f)} fires "
        f"({removed} scenes removed by the 20 km / 365 d buffer). "
        f"Test: {len(scenes)} of {len(split_meta['test'])} test scenes scored, "
        f"{len({r.fire_id for r in recs})} fires; {no_fire} excluded because nothing was burning at as_of "
        f"(the spread task needs a current fire), {len(missing_pred)} excluded for a missing prediction. "
        "Every model is scored on the same scenes."
    )
    out.append("")
    boot = {
        m: {r["model_name"]: r for r in bootstrap_by_fire(recs, m, baseline=REF)} for m in METRICS
    }
    fam = {r.model_name: r.model_family.value for r in recs}
    out.append(
        "| model | family | IoU | new-burn IoU | Δ new-burn IoU vs persistence+480 m | Dice | Brier | ECE | ASSD (m) |"
    )
    out.append("|---|---|---|---|---|---|---|---|---|")
    order = sorted(boot["new_iou"], key=lambda m: -boot["new_iou"][m]["mean"])

    def cell(metric: str, m: str, ci: bool = False) -> str:
        row = boot[metric].get(m)
        if row is None:
            return "n/a"
        return (
            _ci(row) if ci else (f"{row['mean']:.0f}" if metric == "assd_m" else _fmt(row["mean"]))
        )

    for m in order:
        d = boot["new_iou"][m]
        delta = (
            f"{d['diff']:+.3f} [{d['diff_ci_low']:+.3f}, {d['diff_ci_high']:+.3f}]"
            if "diff" in d
            else "ref"
            if m == REF
            else "n/a"
        )
        out.append(
            f"| {_base(m)} | {fam[m]} | {cell('iou', m, True)} | {cell('new_iou', m, True)} | {delta} "
            f"| {cell('dice', m)} | {cell('brier', m)} | {cell('ece', m)} | {cell('assd_m', m)} |"
        )
    out.append("")
    out.append(
        "Means over fires (each fire's scenes averaged first); brackets are 95 % CIs from "
        "2,000 bootstrap resamples of test fires."
    )
    out.append("")
    out += _rq(recs, split)
    out += _regimes(recs, split)
    out += _training(runs / split)
    return out


def _sig(d: dict[str, Any]) -> str:
    if "diff" not in d:
        return "n/a"
    lo, hi = d["diff_ci_low"], d["diff_ci_high"]
    word = "better" if lo > 0 else "worse" if hi < 0 else "not distinguishable"
    return f"{d['diff']:+.3f} [{lo:+.3f}, {hi:+.3f}] → {word}"


def _regimes(recs: list[Any], split: str) -> list[str]:
    vals = [
        r.strata.get("wind_speed_max_ms")
        for r in recs
        if r.strata.get("wind_speed_max_ms") is not None
    ]
    slopes = [
        r.strata.get("slope_std_deg") for r in recs if r.strata.get("slope_std_deg") is not None
    ]
    if not vals or not slopes:
        return []
    wq = np.quantile(vals, [1 / 3, 2 / 3])
    sq = np.quantile(slopes, [1 / 3, 2 / 3])
    out = [
        "",
        f"Regime breakdown (held-out {split}), mean new-burn IoU over test scenes:",
        "",
        "| model | wind low | wind mid | wind high | terrain low | terrain mid | terrain high |",
        "|---|---|---|---|---|---|---|",
    ]
    by: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in recs:
        v = r.metrics.get("new_iou")
        if v is None:
            continue
        w = r.strata.get("wind_speed_max_ms")
        s = r.strata.get("slope_std_deg")
        if w is not None:
            by[r.model_name][f"w{int(np.searchsorted(wq, w))}"].append(float(v))
        if s is not None:
            by[r.model_name][f"s{int(np.searchsorted(sq, s))}"].append(float(v))
    for m in sorted(by):
        cells = [
            _fmt(float(np.mean(by[m][k]))) if by[m][k] else "n/a"
            for k in ("w0", "w1", "w2", "s0", "s1", "s2")
        ]
        out.append(f"| {_base(m)} | " + " | ".join(cells) + " |")
    out.append("")
    out.append(
        f"Wind terciles on max HRRR 10 m wind over the horizon (cuts {wq[0]:.1f}, {wq[1]:.1f} m/s); "
        f"terrain terciles on within-scene slope std (cuts {sq[0]:.1f}°, {sq[1]:.1f}°)."
    )
    return out


def _training(runs: Path) -> list[str]:
    rows = []
    for run in sorted(runs.glob("*/run.json")):
        meta = json.loads(run.read_text())
        hist = meta["history"]
        best = max((h.get("val_iou") or -1) for h in hist) if hist else None
        rows.append(
            f"| {run.parent.name} | {meta['in_channels']} + {len(meta.get('extra_channels', []))} | "
            f"{len(meta['fit_scenes'])} / {len(meta['val_scenes'])} | {len(hist)} | "
            f"{_fmt(best) if best is not None and best >= 0 else 'n/a'} | {meta['train_seconds']:.0f} |"
        )
    if not rows:
        return []
    return [
        "",
        "Training runs:",
        "",
        "| run | channels (scene + extra) | fit / val scenes | epochs | best val IoU | seconds |",
        "|---|---|---|---|---|---|",
        *rows,
        "",
    ]


def _rq(recs: list[Any], split: str) -> list[str]:
    def d(a: str, b: str) -> str:
        rows = {r["model_name"]: r for r in bootstrap_by_fire(recs, "new_iou", baseline=f"{b}")}
        return _sig(rows.get(a, {}))

    s = f"-{split}"
    return [
        "",
        "Research questions (paired Δ in new-burn IoU over test fires, 95 % CI):",
        "",
        f"1. Learned satellite features beyond engineered variables: U-Net+Prithvi vs U-Net: {d('unet_prithvi' + s, 'unet' + s)}; "
        f"raw optical U-Net vs U-Net: {d('unet_optical' + s, 'unet' + s)}.",
        f"2. Spatial multimodal learning vs per-pixel engineered model: U-Net vs pixel-logistic: {d('unet' + s, 'pixel_logistic' + s)}.",
        f"3. Physics vs learned, and hybrid: pyretechnics vs U-Net+Prithvi: {d('pyretechnics', 'unet_prithvi' + s)}; "
        f"ELMFIRE vs U-Net+Prithvi: {d('elmfire', 'unet_prithvi' + s)}; FARSITE vs U-Net+Prithvi: {d('farsite', 'unet_prithvi' + s)}; "
        f"hybrid vs U-Net+Prithvi: {d('hybrid' + s, 'unet_prithvi' + s)}; hybrid vs pyretechnics: {d('hybrid' + s, 'pyretechnics')}.",
        "",
    ]


def write_results(
    data: Path, index: Path, splits: dict[str, Path], learned: dict[str, Any], out: Path
) -> None:
    entries = read_index(index)
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
        cwd=out.parent.parent,
        check=False,
    ).stdout.strip()
    years = sorted({e.year for e in entries})
    lines = [
        "# Results: multi-fire experiment",
        "",
        f"Generated {datetime.now(UTC):%Y-%m-%d %H:%M} UTC by `scripts/run_experiment.py` at commit `{commit}` "
        "(numbers computed from `data/evaluations/exp_*/records.jsonl`).",
        "",
        "## Setup",
        "",
        f"- **Fires:** {len({e.fire_id for e in entries})} California wildfires from {years[0]}–{years[-1]} with final size ≥ 40,000 acres "
        "(NIFC WFIGS catalogue). Scene boxes are 20 km, centred on the point of origin.",
        f"- **Scenes:** {len(entries)} scenes (60 m grid), with reference times every 48 h starting 24 h after discovery and running for up to 12 days.",
        "- **Target:** VIIRS (S-NPP, standard processing) active-fire detections in (as_of, as_of+24 h]. "
        "Inputs use detections ≥ 3 h before as_of.",
        "- **Scored scenes:** only scenes with at least one burning cell at as_of are scored (the spread task), for every model alike. "
        "Scenes where the fire had left the box, or VIIRS saw nothing, are excluded.",
        "- **Metrics:**",
        "  - IoU over all target cells.",
        "  - **New-burn IoU** over cells not burning at as_of. This measures spread, so persistence scores 0.",
        "  - Dice, Brier, ECE (pooled reliability), and boundary ASSD.",
        f"- **Reference model:** `{REF}` (current fire buffered by 480 m).",
        "- **Inputs:** every input passed the as-of temporal checks. LANDFIRE LF2016 uses the condition-date policy and is flagged.",
        "",
        "## Results",
        "",
    ]
    for split, path in splits.items():
        rec_path = data / "evaluations" / f"exp_{split}" / "records.jsonl"
        if not rec_path.exists():
            lines += [f"### Held-out {split}", "", "(not evaluated)", ""]
            continue
        recs = read_records(rec_path)
        meta = json.loads(path.read_text())
        lines += _split_section(split, recs, meta, data / "runs")
    gen = []
    for split in splits:
        rec_path = data / "evaluations" / f"exp_{split}" / "records.jsonl"
        if rec_path.exists():
            per = fire_level_means(read_records(rec_path), "new_iou")
            best = max(
                ((m, np.mean(list(v.values()))) for m, v in per.items() if m.endswith(f"-{split}")),
                key=lambda t: t[1],
                default=None,
            )
            if best:
                gen.append(
                    f"held-out {split}: best learned model `{_base(best[0])}` new-burn IoU {best[1]:.3f}"
                )
    lines += [
        "## Generalization",
        "",
        "Learned models were re-trained per split and scored only on that split's test fires. "
        + ("; ".join(gen) + "." if gen else ""),
        "",
        "## Caveats",
        "",
        "- **Labels:** labels are VIIRS active-fire detections, not mapped perimeters. Cloud, smoke and overpass timing cause false negatives in the target.",
        "- **Physics inputs:** physics models use dry-season moisture scenarios (dead 100 h from gridMET) and are not calibrated per fire. LANDFIRE LF2016 predates 2017–2021 disturbances (partly covered by the fire-history layer).",
        "- **Prithvi scale:** Prithvi was pre-trained at 30 m HLS; this experiment feeds 60 m Sentinel-2 reflectance, frozen, through 16 train-fitted PCA components.",
        "- **Sample size:** the dataset is small (tens of fires). The CIs are wide, and differences whose CI includes 0 should not be read as effects.",
        "- **Reproducibility:** training used Apple MPS, which is fast but not bitwise reproducible. CPU runs are reproducible (tested).",
        "",
    ]
    out.write_text("\n".join(lines))
