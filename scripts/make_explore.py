"""Tables for docs/EXPLORE_2026-11.md: calibrated thresholds, seed ensembles, trajectory inputs.

    python scripts/make_explore.py [--splits fire year]

Reads ``data/evaluations/exp_<split>/records.jsonl`` (written by
``run_experiment.py --steps evaluate --variants cal ens [--with-models ...]``) and the runs'
``threshold.json``. Everything below the ``<!-- tables -->`` marker of the output is
regenerated; the hand-written text above it is kept.

Per learned family: seed-averaged (each scene's metrics averaged over seeds, as in
RESULTS.md), calibrated (same, each seed at its validation-tuned threshold), ensemble (mean
probability of the seeds, threshold 0.5) and ensemble + calibrated (median of the seeds'
thresholds). Paired two-sided sign-flip tests over test fires (reports.paired_permutation_test)
against persistence_buf480m and against the family's uncalibrated seed average; Holm-adjusted
within each split's table.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_results import REF, average_seeds

from wildfire.evaluation.reports import (
    bootstrap_by_fire,
    fire_level_means,
    holm_adjust,
    paired_permutation_test,
    read_records,
)

REPO = Path(__file__).resolve().parents[1]
MARKER = "<!-- tables -->"
BASELINE_ROWS = [
    "persistence_buf480m",
    "buffer_tuned",
    "front_logistic",
    "front_logistic_traj",
    "ours_ca",
    "ours_ca_v2",
]
BASELINE_REF = {"front_logistic_traj": "front_logistic", "ours_ca_v2": "ours_ca"}
REVIEW_CONTRASTS = {
    # pre-registered contrasts of docs/REVIEW_2026-11-19_JEPA_FUSION.md: model -> control
    "unet_spread": "unet",  # M1 spread-aligned training
    "fusion_spread": "fusion",  # M1
    "fusion_gated": "fusion",  # M2 gated fusion
    "fusion_gated_spread": "fusion",  # M1 + M2
    "unet_jepa_temporal": "unet_jepa",  # M3 temporal JEPA
    "fusion_jepa_temporal": "fusion_jepa",  # M3
}
"""Baselines tested against a reference baseline (same model without the new inputs)."""
VARIANTS = [
    ("", "seed avg"),
    ("_cal", "calibrated"),
    ("_ens", "ensemble"),
    ("_ens_cal", "ens + cal"),
]
METRICS = ("new_iou", "far_iou", "new_ap", "new_area_ratio", "iou", "assd_m", "brier")


def _fire_mean(recs: list[Any], metric: str) -> dict[str, float]:
    per = fire_level_means(recs, metric)
    return {m: float(np.mean(list(v.values()))) for m, v in per.items() if v}


def _thresholds(runs: Path, family: str) -> list[tuple[str, float, float | None, float | None]]:
    """(run, threshold, val new-IoU at threshold, at 0.5) for every seed run of a family."""
    out = []
    pat = re.compile(rf"^{re.escape(family)}(_s\d+)?$")
    for d in sorted(runs.iterdir()):
        f = d / "threshold.json"
        if pat.match(d.name) and f.exists():
            t = json.loads(f.read_text())
            out.append((d.name, t["threshold"], t["metric_value"], t["metric_at_0.5"]))
    return out


def _split_tables(data: Path, split: str) -> list[str]:
    path = data / "evaluations" / f"exp_{split}" / "records.jsonl"
    if not path.exists():
        return [f"## Held-out {split}", "", f"(no records: {path})", ""]
    recs, _ = average_seeds(read_records(path))
    names = {r.model_name for r in recs}
    sfx = f"-{split}"
    learned = sorted(
        {
            n[: -len(sfx)]
            for n in names
            if n.endswith(sfx)
            and not re.search(r"_(cal|ens|ens_cal)$", n[: -len(sfx)])
            and f"{n[: -len(sfx)]}_cal{sfx}" in names
        }
    )
    boot = {r["model_name"]: r for r in bootstrap_by_fire(recs, "new_iou", baseline=REF)}
    means = {m: _fire_mean(recs, m) for m in METRICS}
    fires = {r.fire_id for r in recs}
    out = [
        f"## Held-out {split}",
        "",
        f"{len({r.scene_id for r in recs})} test scenes, {len(fires)} test fires (every model "
        "scored on the same scenes; only scenes burning at as_of). Means over fires; new-burn "
        "IoU with a 95 % fire-bootstrap CI. Δ = paired mean difference over fires, p = two-sided "
        "sign-flip test, p_Holm = Holm-adjusted over all tests of this table.",
        "",
    ]

    def name(base: str) -> str:
        return base if base == REF else f"{base}{sfx}"

    rows: list[tuple[str, str, str]] = []  # (label, model name, uncalibrated reference or "")
    for b in BASELINE_ROWS:
        if name(b) in names:
            ref = BASELINE_REF.get(b)
            rows.append((b, name(b), name(ref) if ref and name(ref) in names else ""))
    for fam in learned:
        for v, label in VARIANTS:
            m = f"{fam}{v}{sfx}"
            if m in names:
                rows.append((f"{fam} ({label})", m, f"{fam}{sfx}" if v else ""))
    tests: list[dict[str, Any] | None] = []
    for _, m, ref_unc in rows:
        tests.append(paired_permutation_test(recs, "new_iou", m, REF) if m != REF else None)
        tests.append(paired_permutation_test(recs, "new_iou", m, ref_unc) if ref_unc else None)
    valid = [t for t in tests if t is not None]
    adj = iter(holm_adjust([t["p"] for t in valid]))
    holm = [next(adj) if t is not None else None for t in tests]

    def test_cell(t: dict[str, Any] | None, h: float | None) -> str:
        if t is None:
            return ""
        return f"{t['diff']:+.3f} (p {t['p']:.3f}, p_Holm {h:.3f})"

    out += [
        "| model | new-burn IoU | far-front IoU | new-burn AP | area ratio | IoU | ASSD (m) | Brier | Δ vs persistence+480 m | Δ vs reference (uncalibrated seed avg; front_logistic for _traj) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for i, (label, m, _) in enumerate(rows):
        b = boot.get(m)
        nb = f"{b['mean']:.3f} [{b['ci_low']:.3f}, {b['ci_high']:.3f}]" if b else "n/a"

        def g(metric: str, m: str = m) -> str:
            v = means[metric].get(m)
            if v is None:
                return "n/a"
            return f"{v:.0f}" if metric == "assd_m" else f"{v:.3f}"

        out.append(
            f"| {label} | {nb} | {g('far_iou')} | {g('new_ap')} | {g('new_area_ratio')} "
            f"| {g('iou')} | {g('assd_m')} | {g('brier')} "
            f"| {test_cell(tests[2 * i], holm[2 * i])} | {test_cell(tests[2 * i + 1], holm[2 * i + 1])} |"
        )
    out += [
        "",
        "Calibrated rows use the same probabilities as their seed average (Brier identical); "
        "only the decision threshold differs.",
        "",
        "Decision thresholds (chosen on each run's validation fires; max pooled new-burn IoU, "
        "grid 0.05-0.95 step 0.025). Ensemble + cal uses the median of the seeds' thresholds:",
        "",
        "| family | per-seed thresholds | median (ensemble) | mean val new-IoU at threshold | at 0.5 |",
        "|---|---|---|---|---|",
    ]
    for fam in learned:
        th = _thresholds(data / "runs" / split, fam)
        if not th:
            continue
        vals = [t for _, t, _, _ in th]
        at_t = [v for _, _, v, _ in th if v is not None]
        at_5 = [v for _, _, _, v in th if v is not None]
        out.append(
            f"| {fam} | {', '.join(f'{t:.3f}' for t in vals)} | {float(np.median(vals)):.3f} "
            f"| {np.mean(at_t):.3f} | {np.mean(at_5):.3f} |"
        )
    out.append("")
    out += _review_contrasts(recs, names, sfx, means)
    out += _review_contrasts(recs, names, sfx, means, variants=CALIBRATED, title=CAL_TITLE)
    return out


PREREG = (("", "seed avg"), ("_ens", "ensemble"))
CALIBRATED = (("_cal", "calibrated"), ("_ens_cal", "ens + cal"))
PREREG_TITLE = "### Review contrasts (pre-registered, docs/REVIEW_2026-11-19_JEPA_FUSION.md)"
CAL_TITLE = (
    "### Review contrasts at validation-tuned thresholds (exploratory, not pre-registered)\n\n"
    "Same pairs, each model at its own validation-tuned threshold (spread-aligned training "
    "moves the best threshold towards 0.5, so the 0.5 comparison above is not like for like). "
    "Separate Holm family; added after seeing the pre-registered table."
)


def _review_contrasts(
    recs: list[Any],
    names: set[str],
    sfx: str,
    means: dict[str, dict[str, float]],
    *,
    variants: tuple[tuple[str, str], ...] = PREREG,
    title: str = PREREG_TITLE,
) -> list[str]:
    """Review contrasts (model vs its control, same variant): paired sign-flip test on new-burn
    IoU over test fires, Holm over this table; AP / far-front deltas are differences of fire
    means (descriptive). The default variants are the pre-registered ones."""
    pairs = [
        (f"{m}{v}{sfx}", f"{c}{v}{sfx}", f"{m} vs {c} ({label})")
        for m, c in REVIEW_CONTRASTS.items()
        for v, label in variants
        if f"{m}{v}{sfx}" in names and f"{c}{v}{sfx}" in names
    ]
    if not pairs:
        return []
    tests = [paired_permutation_test(recs, "new_iou", a, b) for a, b, _ in pairs]
    valid = [t["p"] for t in tests if t is not None]
    adj = iter(holm_adjust(valid))
    holm = [next(adj) if t is not None else None for t in tests]

    def delta(metric: str, a: str, b: str) -> str:
        x, y = means[metric].get(a), means[metric].get(b)
        return "n/a" if x is None or y is None else f"{x - y:+.3f}"

    out = [
        title,
        "",
        "| contrast | Δ new-burn IoU (p, p_Holm) | Δ new-burn AP | Δ far-front IoU |",
        "|---|---|---|---|",
    ]
    for (a, b, label), t, h in zip(pairs, tests, holm, strict=True):
        cell = (
            "n/a"
            if t is None or h is None
            else f"{t['diff']:+.3f} (p {t['p']:.3f}, p_Holm {h:.3f})"
        )
        out.append(f"| {label} | {cell} | {delta('new_ap', a, b)} | {delta('far_iou', a, b)} |")
    out.append("")
    return out


def write_explore(data: Path, splits: list[str], out: Path) -> None:
    head = out.read_text().split(MARKER)[0] if out.exists() else "# Exploration 2026-11\n\n"
    body = [
        MARKER,
        "",
        f"Tables generated {datetime.now(UTC):%Y-%m-%d %H:%M} UTC by `scripts/make_explore.py`.",
        "",
    ]
    for split in splits:
        body += _split_tables(data, split)
    out.write_text(head.rstrip("\n") + "\n\n" + "\n".join(body) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["fire", "year"])
    ap.add_argument("--out", type=Path, default=REPO / "docs" / "EXPLORE_2026-11.md")
    ap.add_argument(
        "--data", type=Path, default=REPO / "data", help="data root (e.g. another worktree's)"
    )
    args = ap.parse_args()
    write_explore(args.data, args.splits, args.out)
    print(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
