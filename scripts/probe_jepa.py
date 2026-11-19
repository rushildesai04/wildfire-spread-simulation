"""Linear probe of the JEPA encoders: what do their features know about vegetation?

    python scripts/probe_jepa.py --splits fire year region --seeds 0 1 2

For every split and seed, per 8x8-cell patch (one JEPA token position):

* targets, from the raw scene: fuel family (majority LANDFIRE FBFM40 family over the patch:
  non-burnable, grass, grass-shrub, shrub, timber understory, timber litter, slash) and mean
  canopy cover;
* feature sets:
  - ``jepa_all``: JEPA features with every modality visible (fuels included, an upper bound);
  - ``jepa_hide_fuels``: JEPA features with the fuels modality hidden from the encoder, as in
    pretraining's modality drop: can it infer vegetation from terrain, optical, fire, history?
  - ``raw_no_fuels``: patch means of the normalised non-fuel input channels (the information
    ``jepa_hide_fuels`` sees, without the encoder): the baseline it has to beat;
  - ``majority`` (fuel family only): always the most frequent training class.

Probes (multinomial logistic / ridge regression, L2, standardised features) are fitted on the
JEPA run's own pretraining scenes and scored on the split's TEST scenes, so nothing is fitted
on held-out fires. Metrics: balanced accuracy (fuel family), R^2 (canopy cover).
Writes docs/JEPA_PROBE.md. CPU is enough.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data"
INDEX = DATA / "datasets" / "ca_all" / "index.jsonl"
FAMILIES = {
    9: "non-burnable",
    10: "grass",
    12: "grass-shrub",
    14: "shrub",
    16: "timber understory",
    18: "timber litter",
    20: "slash",
}
"""FBFM40 code // 10 -> family (91-99 NB, 101-109 GR, 121-124 GS, 141-149 SH, ...)."""
FEATURE_SETS = ("majority", "raw_no_fuels", "jepa_hide_fuels", "jepa_all")
RANK_SETS = ("raw_no_fuels", "jepa_hide_fuels", "jepa_all")
log = logging.getLogger("probe")


def _patch_targets(
    raw: np.ndarray, names: tuple[str, ...], patch: int
) -> tuple[np.ndarray, np.ndarray]:
    """Per patch: fuel family index into FAMILIES (-1: undefined) and canopy cover (NaN)."""
    fuel_idx = [i for i, n in enumerate(names) if n.startswith("fbfm40.fbfm40==")]
    codes = np.array([int(names[i].split("==")[1]) for i in fuel_idx])
    fam_of_code = np.array([list(FAMILIES).index(c // 10) for c in codes])
    onehot = raw[fuel_idx]
    has = onehot.sum(0) > 0.5
    fam = np.where(has, fam_of_code[onehot.argmax(0)], -1)
    cc = raw[names.index("canopy.canopy_cover")]
    cc_ok = raw[names.index("canopy.__valid__")] > 0.5
    _, h, w = raw.shape
    gh, gw = -(-h // patch), -(-w // patch)
    fam_p = np.full((gh, gw), -1)
    cc_p = np.full((gh, gw), np.nan, np.float32)
    for r in range(gh):
        for c in range(gw):
            f = fam[r * patch : (r + 1) * patch, c * patch : (c + 1) * patch]
            ok = f[f >= 0]
            if ok.size >= 0.5 * patch * patch:
                fam_p[r, c] = np.bincount(ok, minlength=len(FAMILIES)).argmax()
            cv = cc[r * patch : (r + 1) * patch, c * patch : (c + 1) * patch]
            m = cc_ok[r * patch : (r + 1) * patch, c * patch : (c + 1) * patch]
            if m.sum() >= 0.5 * patch * patch:
                cc_p[r, c] = float(cv[m].mean())
    return fam_p, cc_p


def _patch_means(x: np.ndarray, patch: int) -> np.ndarray:
    """(C, H, W) -> (C, gh, gw) means over patch x patch cells (zero-padded edges)."""
    c, h, w = x.shape
    ph, pw = -h % patch, -w % patch
    xp = np.pad(x, ((0, 0), (0, ph), (0, pw)))
    return xp.reshape(c, xp.shape[1] // patch, patch, xp.shape[2] // patch, patch).mean((2, 4))


def _standardise(fit: np.ndarray, test: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """Standardise on the fit patches. Features (nearly) constant there carry no information
    for the probe and would explode on test patches (x - mu) / ~0, so they are dropped; test
    values are clipped to +-10 sd so a distribution shift cannot dominate the linear model."""
    mu, sd = fit.mean(0), fit.std(0)
    keep = sd > 1e-4
    a = (fit[:, keep] - mu[keep]) / sd[keep]
    b = np.clip((test[:, keep] - mu[keep]) / sd[keep], -10, 10)
    return torch.from_numpy(a).double(), torch.from_numpy(b).double()


def _logistic(
    xf: np.ndarray, yf: np.ndarray, xt: np.ndarray, yt: np.ndarray, l2: float = 1e-3
) -> float:
    """Balanced accuracy of an L2 multinomial logistic regression on the test patches."""
    a, b = _standardise(xf, xt)
    k = len(FAMILIES)
    w = torch.zeros(a.shape[1] + 1, k, dtype=torch.float64, requires_grad=True)
    af = torch.cat([a, torch.ones(len(a), 1, dtype=torch.float64)], 1)
    yt_f = torch.from_numpy(yf)
    opt = torch.optim.LBFGS([w], max_iter=300, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(af @ w, yt_f) + l2 * (w[:-1] ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    bt = torch.cat([b, torch.ones(len(b), 1, dtype=torch.float64)], 1)
    pred = (bt @ w).argmax(1).numpy()
    return _balanced_accuracy(yt, pred)


def _balanced_accuracy(y: np.ndarray, pred: np.ndarray) -> float:
    recalls = [float((pred[y == c] == c).mean()) for c in np.unique(y)]
    return float(np.mean(recalls))


def _ridge(
    xf: np.ndarray, yf: np.ndarray, xt: np.ndarray, yt: np.ndarray, l2: float = 1.0
) -> float:
    """Test R^2 of ridge regression (closed form)."""
    a, b = _standardise(xf, xt)
    af = torch.cat([a, torch.ones(len(a), 1, dtype=torch.float64)], 1)
    reg = l2 * torch.eye(af.shape[1], dtype=torch.float64)
    reg[-1, -1] = 0
    w = torch.linalg.solve(af.T @ af + reg, af.T @ torch.from_numpy(yf).double())
    bt = torch.cat([b, torch.ones(len(b), 1, dtype=torch.float64)], 1)
    pred = (bt @ w).numpy()
    return float(1 - ((yt - pred) ** 2).sum() / ((yt - yt.mean()) ** 2).sum())


def _collect(
    scene_ids: list[str], entries: dict, encoder, spec, norm, cfg, layout_names, rng, cap: int
) -> dict[str, np.ndarray]:
    from wildfire.core.io import load_scene
    from wildfire.modeling.learned.jepa import scene_features
    from wildfire.modeling.tensors import modality_channels, stack_inputs

    feats: dict[str, list[np.ndarray]] = defaultdict(list)
    dev = torch.device("cpu")
    for i, sid in enumerate(scene_ids, 1):
        log.info("[%d/%d] %s", i, len(scene_ids), sid)
        scene = load_scene(DATA / entries[sid].scene_dir)
        raw_t = stack_inputs(scene.inputs(), spec)
        x = stack_inputs(scene.inputs(), spec, norm).x
        fam, cc = _patch_targets(raw_t.x, raw_t.names, cfg.patch)
        groups = modality_channels(spec, raw_t.names)
        non_fuel = sorted(i for m, idx in groups.items() if m != "fuels" for i in idx)
        raw = _patch_means(x[non_fuel], cfg.patch)
        with torch.no_grad():
            f_all, v_all = scene_features(encoder, x, cfg, dev)
            f_hide, v_hide = scene_features(encoder, x, cfg, dev, hide=["fuels"])
        gh, gw = fam.shape
        ok = v_all[:gh, :gw] & v_hide[:gh, :gw]
        idx = np.flatnonzero(ok.ravel())
        if len(idx) > cap:
            idx = rng.choice(idx, cap, replace=False)
        feats["fam"].append(fam.ravel()[idx])
        feats["cc"].append(cc.ravel()[idx])
        feats["raw_no_fuels"].append(raw[:, :gh, :gw].reshape(len(non_fuel), -1).T[idx])
        feats["jepa_all"].append(f_all[:, :gh, :gw].reshape(cfg.dim, -1).T[idx])
        feats["jepa_hide_fuels"].append(f_hide[:, :gh, :gw].reshape(cfg.dim, -1).T[idx])
    return {k: np.concatenate(v) for k, v in feats.items()}


def probe(split: str, seed: int, cap: int, limit: int | None = None) -> dict[str, dict[str, float]]:
    from wildfire.core.dataset import read_index
    from wildfire.modeling.learned.jepa import JEPAConfig, embedding_rank, load_encoder

    suffix = "" if seed == 0 else f"_s{seed}"
    run_dir = DATA / "runs" / split / f"jepa{suffix}"
    encoder, spec, norm, run = load_encoder(run_dir)
    cfg = JEPAConfig.model_validate(run["config"])
    if "fuels" not in encoder.tokenizer.layout.names:
        raise SystemExit(f"{run_dir}: no fuels modality to probe")
    entries = {e.scene_id: e for e in read_index(INDEX)}
    test = json.loads((DATA / "splits" / f"{split}.json").read_text())["test"]
    if set(run["pretrain_scenes"]) & set(test):
        raise SystemExit(f"{run_dir}: pretrained on test scenes")
    rng = np.random.default_rng(seed)
    names = encoder.tokenizer.layout.names
    fit_ids, test_ids = run["pretrain_scenes"][:limit], test[:limit]  # limit: smoke tests only
    fit = _collect(fit_ids, entries, encoder, spec, norm, cfg, names, rng, cap)
    tst = _collect(test_ids, entries, encoder, spec, norm, cfg, names, rng, cap)
    out: dict[str, dict[str, float]] = {"fuel_family_bacc": {}, "canopy_cover_r2": {}}
    ff, ft = fit["fam"] >= 0, tst["fam"] >= 0
    cf, ct = np.isfinite(fit["cc"]), np.isfinite(tst["cc"])
    major = np.bincount(fit["fam"][ff], minlength=len(FAMILIES)).argmax()
    out["fuel_family_bacc"]["majority"] = _balanced_accuracy(
        tst["fam"][ft], np.full(ft.sum(), major)
    )
    out["canopy_cover_r2"]["majority"] = float("nan")
    for fs in FEATURE_SETS[1:]:
        out["fuel_family_bacc"][fs] = _logistic(
            fit[fs][ff], fit["fam"][ff], tst[fs][ft], tst["fam"][ft]
        )
        out["canopy_cover_r2"][fs] = _ridge(fit[fs][cf], fit["cc"][cf], tst[fs][ct], tst["cc"][ct])
    out["n"] = {"fit_patches": int(ff.sum()), "test_patches": int(ft.sum())}
    # Dimensional collapse, measured on the test patches the probe scores.
    out["rank"] = {fs: embedding_rank(tst[fs]) for fs in RANK_SETS}
    log.info("%s seed %d: %s", split, seed, out)
    return out


def write_report(results: dict[str, dict[int, dict]], out: Path) -> None:
    lines = [
        "# JEPA linear probe: what the encoder knows about vegetation",
        "",
        f"Generated {datetime.now(UTC):%Y-%m-%d %H:%M} UTC by `scripts/probe_jepa.py`.",
        "",
        "Per 480 m patch (one JEPA token position), a linear probe fitted on the JEPA run's "
        "pretraining scenes predicts the fuel family (7 LANDFIRE FBFM40 families, balanced "
        "accuracy) and canopy cover (R²) on the split's **test** scenes. Feature sets: "
        "`jepa_all` = encoder sees every modality (fuels included: an upper bound); "
        "`jepa_hide_fuels` = fuels hidden from the encoder, so it must infer vegetation from "
        "terrain, optical, fire and fire history; `raw_no_fuels` = patch means of those same "
        "non-fuel inputs, without the encoder (the baseline to beat); `majority` = most "
        "frequent training class (chance level for balanced accuracy is 1/7 ≈ 0.14).",
        "",
        "Mean over seeds, with the range in brackets.",
        "",
    ]
    for metric, label in (
        ("fuel_family_bacc", "Fuel family, balanced accuracy"),
        ("canopy_cover_r2", "Canopy cover, R²"),
    ):
        lines += [
            f"## {label}",
            "",
            "| split | " + " | ".join(FEATURE_SETS) + " |",
            "|---" * (len(FEATURE_SETS) + 1) + "|",
        ]
        for split, by_seed in results.items():
            cells = []
            for fs in FEATURE_SETS:
                v = np.array([r[metric][fs] for r in by_seed.values()], float)
                cells.append(
                    "n/a"
                    if np.isnan(v).all()
                    else f"{np.nanmean(v):.3f} [{np.nanmin(v):.3f}, {np.nanmax(v):.3f}]"
                )
            lines.append(f"| {split} ({len(by_seed)} seeds) | " + " | ".join(cells) + " |")
        lines.append("")
    lines += _rank_section(results)
    out.write_text("\n".join(lines))


def _rank_section(results: dict[str, dict[int, dict]]) -> list[str]:
    """Effective rank of the test-patch embeddings: is the encoder using its dimensions?"""
    if not any("rank" in r for by_seed in results.values() for r in by_seed.values()):
        return []
    lines = [
        "## Embedding rank (dimensional collapse check)",
        "",
        "On the same test patches: effective rank (exp of the entropy of the normalised "
        "singular values of the centred features; 1 = all variance on one axis, D = isotropic) "
        "and the number of principal components holding 99 % of the variance, out of D "
        "dimensions. Training monitors only the per-dimension spread of target embeddings, "
        "which stays large even if a few directions carry everything. `raw_no_fuels` is the "
        "reference: its D is the number of non-fuel input channels.",
        "",
        "| split | " + " | ".join(f"{fs}: eff. rank / 99 % dims / D" for fs in RANK_SETS) + " |",
        "|---" * (len(RANK_SETS) + 1) + "|",
    ]
    for split, by_seed in results.items():
        ranks = [r["rank"] for r in by_seed.values() if "rank" in r]
        cells = []
        for fs in RANK_SETS:
            er = np.array([r[fs]["effective_rank"] for r in ranks])
            k = np.array([r[fs]["dims_for_variance"] for r in ranks])
            dim = ranks[0][fs]["dim"]
            cells.append(
                f"{er.mean():.1f} [{er.min():.1f}, {er.max():.1f}] / {k.mean():.0f} / {dim}"
            )
        lines.append(f"| {split} ({len(ranks)} seeds) | " + " | ".join(cells) + " |")
    return [*lines, ""]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["fire", "year", "region"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--max-patches-per-scene", type=int, default=400)
    ap.add_argument("--out", type=Path, default=REPO / "docs" / "JEPA_PROBE.md")
    ap.add_argument("--limit-scenes", type=int, default=None, help="smoke test: first N scenes")
    args = ap.parse_args()
    from wildfire.logging_setup import configure_logging

    configure_logging(False)
    torch.manual_seed(0)
    results: dict[str, dict[int, dict]] = {}
    raw_path = DATA / "logs" / "jepa_probe.json"
    for split in args.splits:
        results[split] = {
            s: probe(split, s, args.max_patches_per_scene, args.limit_scenes) for s in args.seeds
        }
        raw_path.write_text(json.dumps(results, indent=2))
    write_report(results, args.out)
    log.info("probe report written to %s", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
