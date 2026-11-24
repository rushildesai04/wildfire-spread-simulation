"""Write docs/RESULTS.md from evaluation records. Every number in the report is computed here
from data/evaluations/exp_*/records.jsonl; claims are only made when a fire-bootstrap 95 %
CI excludes zero (research-question comparisons: when the Holm-corrected sign-flip p < 0.05)."""

from __future__ import annotations

import json
import re
import subprocess
from collections import Counter, defaultdict
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np

from wildfire.core.dataset import read_index
from wildfire.evaluation.reports import (
    bootstrap_by_fire,
    fire_level_means,
    holm_adjust,
    paired_permutation_test,
    read_records,
)

METRICS = ("iou", "new_iou", "far_iou", "dice", "precision", "recall", "brier", "ece", "assd_m")
REF = "persistence_buf480m"


def _fmt(v: float | None, pct: bool = False) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "n/a"
    return f"{100 * v:.1f}" if pct else f"{v:.3f}"


def _ci(row: dict[str, Any]) -> str:
    return f"{row['mean']:.3f} [{row['ci_low']:.3f}, {row['ci_high']:.3f}]"


SPLIT_SUFFIXES = ("-fire", "-year", "-region")


def _base(name: str) -> str:
    return name.rsplit("-", 1)[0] if name.endswith(SPLIT_SUFFIXES) else name


_SEED = re.compile(r"^(?P<model>.+)_s(?P<seed>\d+)(?P<split>-(fire|year|region))$")


def _seed_of(name: str) -> tuple[str, int]:
    """'unet_s3-fire' -> ('unet-fire', 3); names without a seed suffix are seed 0."""
    m = _SEED.match(name)
    return (m["model"] + m["split"], int(m["seed"])) if m else (name, 0)


def average_seeds(recs: list[Any]) -> tuple[list[Any], dict[str, dict[int, list[Any]]]]:
    """Collapse the seeds of each learned model into one record per scene.

    Every numeric metric is the mean over the model's seeds on that scene; calibration bins
    are pooled. Returns the averaged records and model -> seed -> that seed's own records.
    A model whose seeds were not all scored on the same scenes is an error, not averaged.
    """
    by_model: dict[str, dict[int, list[Any]]] = defaultdict(lambda: defaultdict(list))
    for r in recs:
        model, seed = _seed_of(r.model_name)
        by_model[model][seed].append(r)
    out: list[Any] = []
    seeded = {m: dict(v) for m, v in by_model.items() if len(v) > 1}
    for model, seeds in by_model.items():
        if model not in seeded:
            out += next(iter(seeds.values()))
            continue
        scenes = {s: {r.scene_id: r for r in rs} for s, rs in seeds.items()}
        ids = {frozenset(v) for v in scenes.values()}
        if len(ids) != 1:
            raise ValueError(f"{model}: seeds were scored on different scenes")
        for sid in sorted(next(iter(ids))):
            group = [scenes[s][sid] for s in sorted(scenes)]
            metrics: dict[str, float | int | None] = {}
            for k in group[0].metrics:
                vals = [g.metrics.get(k) for g in group]
                ok = [float(v) for v in vals if v is not None and not np.isnan(float(v))]
                metrics[k] = float(np.mean(ok)) if ok else None
            rel = None
            if all(g.reliability for g in group):
                rel = [
                    (sum(b[0] for b in bins), sum(b[1] for b in bins), sum(b[2] for b in bins))
                    for bins in zip(*(g.reliability for g in group), strict=True)
                ]
            out.append(
                group[0].model_copy(
                    update={"model_name": model, "metrics": metrics, "reliability": rel}
                )
            )
    return out, seeded


def _seed_table(seeded: dict[str, dict[int, list[Any]]]) -> list[str]:
    if not seeded:
        return []
    out = [
        "",
        "Seed spread: each learned model's mean new-burn IoU over test fires, per training seed "
        "(the rows above average every scene over these seeds before bootstrapping fires):",
        "",
        "| model | seeds | fires | mean | min | max | max - min |",
        "|---|---|---|---|---|---|---|",
    ]
    for model in sorted(seeded):
        pers = [
            fire_level_means(rs, "new_iou").get(rs[0].model_name, {})
            for rs in seeded[model].values()
        ]
        # Only fires every seed was scored on: a seed whose IoU is undefined on all of a
        # fire's scenes (nothing predicted, nothing burned) would otherwise drop that fire.
        common = set.intersection(*(set(p) for p in pers))
        if not common:
            continue
        vals = [float(np.mean([p[f] for f in common])) for p in pers]
        out.append(
            f"| {_base(model)} | {len(vals)} | {len(common)} | {np.mean(vals):.3f} | "
            f"{min(vals):.3f} | {max(vals):.3f} | {max(vals) - min(vals):.3f} |"
        )
    out.append("")
    out.append("Per-seed means over the fires every seed of the model was scored on.")
    return out


def _split_section(
    split: str, recs: list[Any], split_meta: dict[str, Any], runs: Path
) -> list[str]:
    out = [f"### Held-out {split}", ""]
    recs, seeded = average_seeds(recs)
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
        f"({removed} scenes removed by the 20 km spatial buffer). "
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
        "| model | family | IoU | new-burn IoU | Δ new-burn IoU vs persistence+480 m | far-front IoU (>500 m) | Dice | Brier | ECE | ASSD (m) |"
    )
    out.append("|---|---|---|---|---|---|---|---|---|---|")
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
            f"| {cell('far_iou', m, True)} | {cell('dice', m)} | {cell('brier', m)} | {cell('ece', m)} | {cell('assd_m', m)} |"
        )
    out.append("")
    out.append(
        "Means over fires (each fire's scenes averaged first); brackets are 95 % CIs from "
        "2,000 bootstrap resamples of test fires."
    )
    out.append("")
    out += _seed_table(seeded)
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


def _spread_row(name: str, meta: dict[str, Any]) -> str:
    p = meta["params"]
    if meta["kind"] == "capsule_buffer":
        sel = f"radius {p['r0_m']:g} m, downwind {p['k_m_per_ms']:g} m per m/s of wind"
        coef = ""
    elif meta["kind"] == "spread_ca":
        c = meta.get("coefficients", {})
        sel = f"threshold {p['decision_threshold']:.2f}, tau {c.get('tau_h', 0):.2f} h"
        coef = (
            f"base {np.exp(c.get('bias', 0)):.0f} m/h, wind {c.get('b_wind_speed', 0):+.3f}/(m/s), "
            f"downwind {c.get('b_wind_align', 0):+.3f}/(m/s), upslope {c.get('b_slope', 0):+.2f}"
        )
    else:
        sel = f"threshold {p['decision_threshold']:.2f}"
        top = list(meta.get("standardized_coef", {}).items())[:4]
        coef = ", ".join(f"{k} {v:+.2f}" for k, v in top)
    return f"| {name} | {len(meta['fit_scenes'])} | {sel} | {meta['train_new_iou']:.3f} | {coef} |"


def _training(runs: Path) -> list[str]:
    rows, spread = [], []
    for run in sorted(runs.glob("*/run.json")):
        meta = json.loads(run.read_text())
        if meta.get("kind") in ("spread_logistic", "capsule_buffer", "spread_ca"):
            spread.append(_spread_row(run.parent.name, meta))
            continue
        if "in_channels" not in meta:  # JEPA pretraining runs (jepa*/): no downstream head
            continue
        hist = meta["history"]
        best = max((h.get("val_iou") or -1) for h in hist) if hist else None
        rows.append(
            f"| {run.parent.name} | {meta['in_channels']} + {len(meta.get('extra_channels', []))} | "
            f"{len(meta['fit_scenes'])} / {len(meta['val_scenes'])} | {len(hist)} | "
            f"{_fmt(best) if best is not None and best >= 0 else 'n/a'} | {meta['train_seconds']:.0f} |"
        )
    out = []
    if spread:
        out += [
            "",
            "Spread baselines (`modeling/spread`), selected on training fires only:",
            "",
            "| run | fit scenes | selected | train new-burn IoU | largest standardized coefficients |",
            "|---|---|---|---|---|",
            *spread,
        ]
    if not rows:
        return out
    return [
        *out,
        "",
        "Training runs:",
        "",
        "| run | channels (scene + extra) | fit / val scenes | epochs | best val IoU | seconds |",
        "|---|---|---|---|---|---|",
        *rows,
        "",
    ]


# Pre-registered research-question comparisons (model, baseline), suffix "-{split}" added to
# learned models. They form ONE family per split for the Holm correction; do not add
# comparisons after looking at results without saying so in the report.
RQ_FAMILY: tuple[tuple[str, str, tuple[tuple[str, str, str], ...]], ...] = (
    (
        "1",
        "Learned satellite features beyond engineered variables",
        (
            ("U-Net+Prithvi vs U-Net", "unet_prithvi*", "unet*"),
            ("raw optical U-Net vs U-Net", "unet_optical*", "unet*"),
        ),
    ),
    (
        "2",
        "Spatial multimodal learning vs per-pixel engineered model",
        (("U-Net vs pixel-logistic", "unet*", "pixel_logistic*"),),
    ),
    (
        "3",
        "Physics vs learned, and hybrid",
        (
            ("pyretechnics vs U-Net+Prithvi", "pyretechnics", "unet_prithvi*"),
            ("ELMFIRE vs U-Net+Prithvi", "elmfire", "unet_prithvi*"),
            ("FARSITE vs U-Net+Prithvi", "farsite", "unet_prithvi*"),
            ("hybrid vs U-Net+Prithvi", "hybrid*", "unet_prithvi*"),
            ("hybrid vs pyretechnics", "hybrid*", "pyretechnics"),
        ),
    ),
    (
        "4",
        "Per-modality fusion vs early fusion (same trunk)",
        (
            ("fusion vs U-Net", "fusion*", "unet*"),
            ("fusion vs U-Net, with optical", "fusion_optical*", "unet_optical*"),
        ),
    ),
    (
        "5",
        "Our self-supervised multimodal encoder (JEPA) features",
        (
            ("U-Net+JEPA vs U-Net with optical", "unet_jepa*", "unet_optical*"),
            ("U-Net+JEPA vs U-Net+Prithvi", "unet_jepa*", "unet_prithvi*"),
            ("fusion+JEPA vs fusion with optical", "fusion_jepa*", "fusion_optical*"),
        ),
    ),
)


def rq_tests(recs: list[Any], split: str, metric: str = "new_iou") -> list[dict[str, Any]]:
    """Every RQ comparison present in ``recs``: fire-bootstrap CI, sign-flip p, Holm p."""

    def name(n: str) -> str:
        return n[:-1] + f"-{split}" if n.endswith("*") else n

    rows: list[dict[str, Any]] = []
    for rq, _, comps in RQ_FAMILY:
        for label, a, b in comps:
            a, b = name(a), name(b)
            boot = {r["model_name"]: r for r in bootstrap_by_fire(recs, metric, baseline=b)}
            t = paired_permutation_test(recs, metric, a, b)
            if t is None or "diff" not in boot.get(a, {}):
                rows.append({"rq": rq, "label": label, "model": a, "baseline": b})
                continue
            rows.append({"rq": rq, "label": label, **boot[a], **t})
    tested = [r for r in rows if "p" in r]
    for r, adj in zip(tested, holm_adjust([r["p"] for r in tested]), strict=True):
        r["p_holm"] = adj
    return rows


def _rq_cell(r: dict[str, Any]) -> str:
    if "p_holm" not in r:
        return f"{r['label']}: n/a"
    lo, hi = r["diff_ci_low"], r["diff_ci_high"]
    sig = r["p_holm"] < 0.05
    word = ("better" if r["diff"] > 0 else "worse") if sig else "not distinguishable"
    return (
        f"{r['label']}: {r['diff']:+.3f} [{lo:+.3f}, {hi:+.3f}], "
        f"p={r['p']:.3g}, Holm p={r['p_holm']:.3g} ({r['n_fires']} fires) → {word}"
    )


def _rq(recs: list[Any], split: str) -> list[str]:
    rows = rq_tests(recs, split)
    n = sum("p_holm" in r for r in rows)
    out = [
        "",
        "Research questions (paired Δ new-burn IoU over test fires, fire-bootstrap 95 % CI; "
        "two-sided sign-flip permutation p over fires; Holm correction over the "
        f"{n} pre-registered comparisons of this split; a claim needs Holm p < 0.05):",
        "",
    ]
    for rq, title, _ in RQ_FAMILY:
        cells = [_rq_cell(r) for r in rows if r["rq"] == rq]
        out.append(f"{rq}. {title}: " + "; ".join(cells) + ".")
    return [*out, ""]


def _years(ys: Any) -> str:
    ys = sorted({int(y) for y in ys})
    if not ys:
        return "?"
    if ys == list(range(ys[0], ys[-1] + 1)) and len(ys) > 2:
        return f"{ys[0]}–{ys[-1]}"
    return ", ".join(map(str, ys))


def setup_facts(entries: list[Any], configs: Path, year_split: Path | None) -> dict[str, Any]:
    """Facts for the Setup text, derived from the merged index, the fire configs that define
    its fires (cohort size threshold, per-year LANDFIRE vintage and GOES satellite) and the
    held-out-year split file, so the text follows the data instead of hard-coded strings."""
    import yaml

    fire_ids = {e.fire_id for e in entries}
    min_acres: set[float] = set()
    era: dict[int, tuple[str, str]] = {}  # fire year -> (LANDFIRE version, GOES satellite)
    for path in sorted(configs.glob("experiment_*.yaml")):
        cfg = yaml.safe_load(path.read_text()) or {}
        mine = [f for f in cfg.get("fires") or [] if f["fire_id"] in fire_ids]
        if not mine:
            continue
        sel = (cfg.get("_catalog") or {}).get("selection") or {}
        if "min_final_acres" in sel:
            min_acres.add(float(sel["min_final_acres"]))
        tpl = yaml.safe_load((path.parent / cfg["template"]).read_text())
        params = {ly["provider"]: ly.get("params") or {} for ly in tpl["layers"]}
        lf = str(params.get("landfire_lfps", {}).get("version", "?"))
        goes = str(params.get("goes_fdc", {}).get("satellite", "?"))
        for f in mine:
            era[int(f["fire_id"][:4])] = (lf, goes)
    gaps: Counter[float] = Counter()
    by_fire: dict[str, list[datetime]] = defaultdict(list)
    for e in entries:
        by_fire[e.fire_id].append(e.as_of)
    for times in by_fire.values():
        times.sort()
        gaps.update(round((b - a).total_seconds() / 3600, 1) for a, b in pairwise(times))
    step = gaps.most_common(1)[0][0] if gaps else None
    year_test: list[str] = []
    year_train: list[int] = []
    if year_split is not None and year_split.exists():
        meta = json.loads(year_split.read_text())
        year_test = [str(g) for g in meta.get("test_groups") or []]
        train = set(meta.get("train") or [])
        year_train = sorted({e.year for e in entries if e.scene_id in train})
    return {
        "min_acres": min(min_acres) if min_acres else None,
        "era": dict(sorted(era.items())),
        "step_h": step,
        "year_test": year_test,
        "year_train": year_train,
    }


def _era_text(era: dict[int, tuple[str, str]], idx: int) -> str:
    """'2020, 2021: LF2016; 2023: LF2022' for idx 0 (LANDFIRE) or 1 (GOES)."""
    groups: dict[str, list[int]] = defaultdict(list)
    for y, v in era.items():
        groups[v[idx]].append(y)
    return "; ".join(f"{_years(ys)}: {v}" for v, ys in groups.items())


def write_results(
    data: Path,
    index: Path,
    splits: dict[str, Path],
    learned: dict[str, Any],
    out: Path,
    configs: Path | None = None,
) -> None:
    entries = read_index(index)
    facts = setup_facts(entries, configs or out.parent.parent / "configs", splits.get("year"))
    acres = f"{facts['min_acres']:,.0f}" if facts["min_acres"] else "?"
    step_h = facts["step_h"]
    cadence = (
        f"{step_h:g} h" if step_h is not None else "?"
    )  # most common gap between a fire's scenes
    lf_versions = sorted({v[0] for v in facts["era"].values()})
    goes_sats = sorted({v[1] for v in facts["era"].values()})
    lf_text = (
        f"LANDFIRE {lf_versions[0]}"
        if len(lf_versions) == 1
        else f"LANDFIRE by fire year ({_era_text(facts['era'], 0)})"
    )
    year_text = (
        f"train {_years(facts['year_train'])}, test {_years(facts['year_test'])}"
        if facts["year_test"]
        else "not run"
    )
    goes_text = ", ".join(s.replace("goes", "GOES-") for s in goes_sats) or "?"
    if len(goes_sats) > 1:
        goes_text += f" ({_era_text(facts['era'], 1)})"
    if lf_versions == ["LF2016"]:
        vintage_caveat = "LANDFIRE LF2016 predates 2017–2021 disturbances (partly covered by the fire-history layer)."
    else:
        vintage_caveat = (
            f"LANDFIRE vintages differ by fire year ({_era_text(facts['era'], 0)}); each predates its fire year, "
            "and older vintages miss recent disturbances (partly covered by the fire-history layer)."
        )
        if len(goes_sats) > 1:
            vintage_caveat += (
                f" The GOES-West satellite also changes ({_era_text(facts['era'], 1)})."
            )
        vintage_caveat += (
            " Both are covariate shifts aligned with the held-out-year split "
            "(partly the point of a forward-in-time test)."
        )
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
        f"- **Fires:** {len({e.fire_id for e in entries})} western US wildfires from {years[0]}–{years[-1]} with final size ≥ {acres} acres "
        "(NIFC WFIGS catalogue), by fire region (GACC): "
        + ", ".join(
            f"{r} {n}"
            for r, n in sorted(
                Counter(e.region for e in {e.fire_id: e for e in entries}.values()).items(),
                key=lambda t: -t[1],
            )
        )
        + ". Scene boxes are 20 km, centred on the point of origin.",
        f"- **Scenes:** {len(entries)} scenes (60 m grid), with reference times every {cadence} starting 24 h after discovery and running for up to 12 days.",
        "- **Target:** VIIRS (S-NPP, standard processing) active-fire detections in (as_of, as_of+24 h]. "
        "Inputs use detections ≥ 3 h before as_of.",
        "- **Scored scenes:** only scenes with at least one burning cell at as_of are scored (the spread task), for every model alike. "
        "Scenes where the fire had left the box, or VIIRS saw nothing, are excluded.",
        "- **Metrics:**",
        "  - IoU over all target cells.",
        "  - **New-burn IoU** over cells not burning at as_of. This measures spread, so persistence scores 0.",
        "  - **Far-front IoU** over new-burn cells more than 500 m from the current fire. VIIRS footprints are 190–400 m boxes, "
        'so near cells can turn "new" through detection geometry alone; far cells need actual spread. A footprint-sized buffer scores ~0 here.',
        "  - Dice, Brier, ECE (mean of per-scene ECE, probabilistic models only: for a 0/1 forecast ECE equals Brier), and boundary ASSD.",
        "  - Probabilistic predictions are thresholded at 0.5, except models that carry a decision threshold chosen on their training fires "
        "(`params.decision_threshold`, recorded per evaluation record).",
        f"- **Splits:** held-out fire (30 % of fires), held-out year ({year_text}), held-out region "
        "(test on NWCC, Oregon/Washington; train on every other region). "
        "Train scenes within 20 km of any test scene are removed regardless of date (spatial-only buffer). "
        "A same-site fire one year earlier shares terrain, fuels and fire history with the test fire.",
        "- **Train-fitted spread baselines** (`modeling/spread`, fitted on each split's training fires only): "
        "`buffer_tuned` (isotropic radius grid-searched), `wind_buffer` (radius plus downwind reach proportional to HRRR wind), "
        "`front_logistic` (L2 logistic on engineered fire-relative features: distance, downwind/upslope alignment, fuels, moisture), "
        "`front_logistic_phys` (same, plus the pyretechnics forecast as two features).",
        "- **Our model, `ours_ca`:** a learned minimum-travel-time spread automaton (`modeling/spread/ca.py`). "
        "Per-cell rate of spread = exp(linear in fuels, canopy, moisture, burn history, Sentinel-2 NDVI/NBR), "
        "faster with wind speed, downwind and upslope (coefficients constrained >= 0). Trained end to end "
        "(soft IoU) on each split's training fires; P = sigmoid((24 h - arrival) / tau). The same equations run "
        "live in the demo.",
        f"- **Reference model:** `{REF}` (current fire buffered by 480 m).",
        f"- **Inputs:** every input passed the as-of temporal checks. {lf_text} uses the condition-date policy and is flagged. "
        f"GOES fire detections: {goes_text}.",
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
            split_recs, _ = average_seeds(read_records(rec_path))
            nn = {r.model_name for r in split_recs if r.model_family.value in ("learned", "hybrid")}
            per = fire_level_means(split_recs, "new_iou")
            best = max(
                ((m, np.mean(list(v.values()))) for m, v in per.items() if m in nn),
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
        "- **Physics inputs:** physics models use dry-season moisture scenarios (dead 100 h from gridMET) and are not calibrated per fire. "
        + vintage_caveat,
        "- **Prithvi scale:** Prithvi was pre-trained at 30 m HLS; this experiment feeds 60 m Sentinel-2 reflectance, frozen, through 16 train-fitted PCA components.",
        "- **Sample size:** the dataset is small (tens of fires). The CIs are wide, and differences whose CI includes 0 should not be read as effects.",
        "- **Reproducibility:** GPU training (CUDA, Apple MPS) is fast but not bitwise reproducible; CPU runs are (tested). "
        "Single-seed learned results moved by up to ±0.03 new-burn IoU between runs, so learned models are compared on seed-averaged predictions where several seeds exist.",
        "",
    ]
    out.write_text("\n".join(lines))


def write_ablations(data: Path, splits: dict[str, Path], bases: list[str], out: Path) -> None:
    """docs/ABLATIONS.md: each fusion model with one modality hidden vs the full model."""
    lines = [
        "# Modality ablations (fusion, inference-time)",
        "",
        f"Generated {datetime.now(UTC):%Y-%m-%d %H:%M} UTC by `scripts/run_experiment.py --steps ablate`.",
        "",
        "Each trained fusion model is re-run on the test scenes with one modality hidden: the "
        "modality gets zero weight in the per-pixel fusion softmax, as if its data were missing. "
        "Models were trained with modality dropout (0.2), so a hidden modality is a situation "
        "they have seen. Every scene is averaged over the training seeds first; Δ is the paired "
        "difference to the same full model over test fires, with a 95 % fire-bootstrap CI.",
        "",
        "This measures how much the trained model **relies** on a modality. It is not the "
        "modality's information value: a model retrained without it may compensate from the "
        "others (retraining ablation, not run here).",
        "",
    ]
    for split in splits:
        rec_path = data / "evaluations" / f"exp_ablate_{split}" / "records.jsonl"
        if not rec_path.exists():
            lines += [f"## Held-out {split}", "", "(not evaluated)", ""]
            continue
        recs, seeded = average_seeds(read_records(rec_path))
        lines += [f"## Held-out {split}", ""]
        for base in bases:
            full = f"{base}-{split}"
            n_seeds = len(seeded.get(full, {0: []}))
            boot = {
                m: {r["model_name"]: r for r in bootstrap_by_fire(recs, m, baseline=full)}
                for m in ("new_iou", "far_iou")
            }
            if full not in boot["new_iou"]:
                continue
            f_row = boot["new_iou"][full]
            lines += [
                f"### `{base}` ({n_seeds} seed(s); full model new-burn IoU {_ci(f_row)})",
                "",
                "| modality hidden | new-burn IoU | Δ new-burn IoU vs full | far-front IoU Δ |",
                "|---|---|---|---|",
            ]
            prefix = f"{base}_drop_"
            drops = sorted(
                (m for m in boot["new_iou"] if m.startswith(prefix) and m.endswith(f"-{split}")),
                key=lambda m: boot["new_iou"][m].get("diff", 0.0),
            )
            for m in drops:
                modality = m[len(prefix) : -len(f"-{split}")]
                far = boot["far_iou"].get(m, {})
                far_d = (
                    f"{far['diff']:+.3f} [{far['diff_ci_low']:+.3f}, {far['diff_ci_high']:+.3f}]"
                    if "diff" in far
                    else "n/a"
                )
                lines.append(
                    f"| {modality} | {_ci(boot['new_iou'][m])} | {_sig(boot['new_iou'][m])} | {far_d} |"
                )
            lines.append("")
    out.write_text("\n".join(lines))


def _horizon_name(model: str, split: str) -> str:
    """``unet-fire-roll`` / ``unet-fire`` -> ``unet`` (a 1-step rollout is the base model)."""
    m = model.removesuffix("-roll").removesuffix(f"-{split}")
    return m


def write_horizons(
    data: Path, splits: dict[str, Path], horizons: tuple[int, ...], out: Path
) -> None:
    """docs/HORIZONS.md: new-burn IoU / AP vs forecast horizon (step horizons)."""
    lines = [
        "# Error vs forecast horizon",
        "",
        f"Generated {datetime.now(UTC):%Y-%m-%d %H:%M} UTC by "
        "`scripts/run_experiment.py --steps horizons`.",
        "",
        "Targets beyond 24 h are the union of the fire's daily VIIRS targets "
        "(`evaluation/horizons.py`): exact, no new data. Every horizon of a split is scored on the "
        "same test scenes: those whose fire has a scene every 24 h for the next "
        f"{max(horizons) // 24 - 1} days. New-burn cells are counted against the fire at as_of, so "
        "longer horizons have more of them.",
        "",
        "How each model forecasts beyond 24 h: persistence and the fixed 480 m buffer as at 24 h; "
        "`ours_ca` simulates arrival times for the longer horizon (wind after the last HRRR "
        "lead held); every other model (`-roll`) is its 24 h model rolled out day by day: the "
        "cells it predicts at its threshold become the next day's fire, all other inputs stay "
        "as observed at as_of (`modeling/rollout.py`). Learned models: seed 0 only.",
        "",
        "Mean over test fires with fire-bootstrap 95 % CI; Δ is the paired difference to "
        f"`{REF}` at the same horizon, with its CI.",
        "",
    ]
    for split in splits:
        per_h: dict[int, dict[str, dict[str, dict[str, Any]]]] = {}
        n_scenes: dict[int, int] = {}
        for h in horizons:
            path = data / "evaluations" / f"exp_h{h}_{split}" / "records.jsonl"
            if not path.exists():
                continue
            recs = read_records(path)
            n_scenes[h] = len({r.scene_id for r in recs})
            per_h[h] = {}
            for metric in ("new_iou", "new_ap", "far_iou"):
                if not any(metric in r.metrics for r in recs):
                    continue
                for row in bootstrap_by_fire(recs, metric, baseline=REF):
                    per_h[h].setdefault(_horizon_name(row["model_name"], split), {})[metric] = row
        if not per_h:
            lines += [f"## Held-out {split}", "", "(not evaluated)", ""]
            continue
        hs = sorted(per_h)
        lines += [
            f"## Held-out {split}",
            "",
            "Scenes per horizon: " + ", ".join(f"{h} h: {n_scenes[h]}" for h in hs) + ".",
            "",
            "| model | "
            + " | ".join(f"new-burn IoU {h} h" for h in hs)
            + " | "
            + " | ".join(f"Δ vs buffer {h} h" for h in hs)
            + " |",
            "|---|" + "---|" * (2 * len(hs)),
        ]
        models = sorted(
            {m for h in hs for m in per_h[h]},
            key=lambda m: -per_h[hs[-1]].get(m, {}).get("new_iou", {}).get("mean", -1.0),
        )
        for m in models:
            cells = [_ci(per_h[h][m]["new_iou"]) if "new_iou" in per_h[h].get(m, {}) else "n/a"
                     for h in hs]  # fmt: skip
            deltas = [
                _sig(per_h[h][m]["new_iou"])
                if "diff" in per_h[h].get(m, {}).get("new_iou", {}) and m != REF
                else ""
                for h in hs
            ]
            lines.append(f"| `{m}` | " + " | ".join(cells) + " | " + " | ".join(deltas) + " |")
        lines.append("")
    out.write_text("\n".join(lines))
