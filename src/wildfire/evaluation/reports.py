"""Persist evaluation records and aggregate them by metadata keys.

Records are appended as JSON lines so that results from many scenes/runs accumulate in
one file per experiment. ``summarize`` computes per-group means while reporting how many
records had a defined value (undefined metrics are excluded, never treated as 0)."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from wildfire.evaluation.evaluator import EvaluationRecord
from wildfire.evaluation.metrics import expected_calibration_error


def append_records(records: Iterable[EvaluationRecord], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        for r in records:
            f.write(r.model_dump_json() + "\n")
    return path


def read_records(path: Path) -> list[EvaluationRecord]:
    return [
        EvaluationRecord.model_validate_json(line) for line in path.read_text().splitlines() if line
    ]


def record_key(r: EvaluationRecord, key: str) -> Any:
    """Grouping value: a record field, or ``strata.<name>`` for a scene descriptor."""
    if key.startswith("strata."):
        return r.strata.get(key.removeprefix("strata."))
    return getattr(r, key)


def bin_value(value: float | None, edges: Sequence[float]) -> str | None:
    """Label a numeric stratum by bin, e.g. bin_value(12.0, [5, 15]) -> '[5, 15)'."""
    if value is None:
        return None
    lo = "-inf"
    for e in edges:
        if value < e:
            return f"[{lo}, {e:g})"
        lo = f"{e:g}"
    return f"[{lo}, inf)"


def pooled_ece(records: Sequence[EvaluationRecord]) -> float | None:
    """ECE over all pixels of all records (bins summed first, not ECEs averaged)."""
    bins = [r.reliability for r in records if r.reliability]
    if not bins:
        return None
    pooled = [
        (sum(b[i][0] for b in bins), sum(b[i][1] for b in bins), sum(b[i][2] for b in bins))
        for i in range(len(bins[0]))
    ]
    return expected_calibration_error(pooled)


def summarize(
    records: Sequence[EvaluationRecord],
    by: Sequence[str] = ("model_name", "horizon_h"),
    metrics: Sequence[str] = ("iou", "dice", "precision", "recall", "new_iou", "brier", "assd_m"),
) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[EvaluationRecord]] = defaultdict(list)
    for r in records:
        groups[tuple(record_key(r, k) for k in by)].append(r)
    rows = []
    for key in sorted(groups, key=lambda k: tuple(str(v) for v in k)):
        rs = groups[key]
        row: dict[str, Any] = dict(zip(by, key, strict=True))
        row["n_records"] = len(rs)
        row["ece_pooled"] = pooled_ece(rs)
        for m in metrics:
            vals = [r.metrics.get(m) for r in rs]
            defined = [float(v) for v in vals if v is not None and not math.isnan(float(v))]
            row[m] = sum(defined) / len(defined) if defined else None
            row[f"{m}_n"] = len(defined)
        rows.append(row)
    return rows


def format_table(rows: Sequence[dict[str, Any]]) -> str:
    if not rows:
        return "(no records)"
    cols = [c for c in rows[0] if not c.endswith("_n")]

    def fmt(v: Any) -> str:
        if v is None:
            return "n/a"
        return f"{v:.4f}" if isinstance(v, float) else str(v)

    widths = {c: max(len(c), *(len(fmt(r[c])) for r in rows)) for c in cols}
    lines = ["  ".join(c.ljust(widths[c]) for c in cols)]
    lines += ["  ".join(fmt(r[c]).ljust(widths[c]) for c in cols) for r in rows]
    return "\n".join(lines)


def dump_json(rows: Sequence[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(list(rows), indent=2))


def fire_level_means(
    records: Sequence[EvaluationRecord], metric: str
) -> dict[str, dict[str, float]]:
    """model_name -> fire_id -> mean of the metric over that fire's scenes (undefined skipped)."""
    acc: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        v = r.metrics.get(metric)
        if v is not None and not math.isnan(float(v)):
            acc[r.model_name][r.fire_id].append(float(v))
    return {m: {f: sum(v) / len(v) for f, v in fires.items()} for m, fires in acc.items()}


def bootstrap_by_fire(
    records: Sequence[EvaluationRecord],
    metric: str,
    n_boot: int = 2000,
    seed: int = 0,
    baseline: str | None = None,
) -> list[dict[str, Any]]:
    """Mean metric per model with 95 % CIs from resampling FIRES (not scenes).

    Scenes of one fire are strongly correlated, so the fire is the unit of resampling. Each
    model's mean is the mean of its per-fire means. With ``baseline``, also reports the paired
    difference (model - baseline) over fires both models were scored on, with its CI and the
    fraction of bootstrap samples where the difference is > 0.
    """
    import numpy as np

    per = fire_level_means(records, metric)
    rng = np.random.default_rng(seed)
    rows = []
    base = per.get(baseline or "", {})
    for model in sorted(per):
        fires = sorted(per[model])
        vals = np.array([per[model][f] for f in fires])
        idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
        boots = vals[idx].mean(axis=1)
        row: dict[str, Any] = {
            "model_name": model,
            "metric": metric,
            "n_fires": len(vals),
            "mean": float(vals.mean()),
            "ci_low": float(np.percentile(boots, 2.5)),
            "ci_high": float(np.percentile(boots, 97.5)),
        }
        if baseline and model != baseline:
            common = [f for f in fires if f in base]
            if common:
                d = np.array([per[model][f] - base[f] for f in common])
                di = rng.integers(0, len(d), size=(n_boot, len(d)))
                db = d[di].mean(axis=1)
                row.update(
                    diff_vs=baseline,
                    diff=float(d.mean()),
                    diff_ci_low=float(np.percentile(db, 2.5)),
                    diff_ci_high=float(np.percentile(db, 97.5)),
                    p_diff_gt_0=float((db > 0).mean()),
                )
        rows.append(row)
    return rows


def paired_permutation_test(
    records: Sequence[EvaluationRecord],
    metric: str,
    model: str,
    baseline: str,
    n_perm: int = 20000,
    seed: int = 0,
) -> dict[str, Any] | None:
    """Two-sided sign-flip test of mean(model - baseline) over fires both were scored on.

    The fire is the unit (its scenes are averaged first), as in ``bootstrap_by_fire``. Under
    H0 each fire's difference is symmetric around 0, so its sign is exchangeable. With at most
    16 fires all 2^n sign patterns are enumerated (exact p); otherwise ``n_perm`` random
    patterns are drawn and p = (1 + #extreme) / (1 + n_perm). Returns None without common fires.
    """
    import itertools

    import numpy as np

    per = fire_level_means(records, metric)
    a, b = per.get(model, {}), per.get(baseline, {})
    common = sorted(set(a) & set(b))
    if not common:
        return None
    d = np.array([a[f] - b[f] for f in common])
    obs = abs(d.mean())
    eps = 1e-12 * max(1.0, obs)
    if len(d) <= 16:
        signs = np.array(list(itertools.product((1.0, -1.0), repeat=len(d))))
        p = float((np.abs(signs @ d / len(d)) >= obs - eps).mean())
        exact = True
    else:
        rng = np.random.default_rng(seed)
        signs = rng.choice((1.0, -1.0), size=(n_perm, len(d)))
        hits = int((np.abs(signs @ d / len(d)) >= obs - eps).sum())
        p = (1 + hits) / (1 + n_perm)
        exact = False
    return {
        "model_name": model,
        "baseline": baseline,
        "metric": metric,
        "n_fires": len(d),
        "diff": float(d.mean()),
        "p": p,
        "exact": exact,
    }


def holm_adjust(pvalues: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (family-wise error control), in input order."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adj[i] = running
    return adj
