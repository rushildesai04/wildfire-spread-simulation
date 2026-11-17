"""Multi-fire experiment driver (resumable). Produces docs/RESULTS.md.

    python scripts/run_experiment.py --steps all          # or e.g. --steps train evaluate report

Steps
  merge     ca_part* datasets (scripts/hpc/make_parts.py) and/or ca_20XX datasets
            (configs/experiment_ca_20XX.yaml) -> data/datasets/ca_all/index.jsonl
  split     held-out FIRE (30 % of fires, seed 0), held-out YEAR (test YEAR_TEST = 2023-2024,
            train on the earlier years: a forward-in-time test) and
            held-out REGION (test: NWCC, i.e. OR/WA); all with a 20 km spatial buffer removing
            training scenes near any test scene
  predict   persistence, persistence_buf480m, pyretechnics on ALL scenes (pyretechnics also
            feeds the hybrid); elmfire and farsite on the TEST scenes of both splits
  features  frozen Prithvi-EO tokens for every scene
  train     per split: pixel_logistic, unet, unet_optical, unet_prithvi, hybrid, fusion,
            fusion_optical
  spread    per split: fit buffer_tuned, wind_buffer, front_logistic(_phys) on train fires,
            predict the test scenes
  jepa      per split and seed: pretrain our multimodal JEPA on the fit scenes, extract
            features for every scene, train unet_jepa (tensor_optical + JEPA PCA; controls:
            unet_optical, unet_prithvi). evaluate/report include the unet_jepa runs that exist
  evaluate  every model on the TEST scenes of each split (shared evaluation domain)
  ablate    fusion models with one modality hidden at inference (every seed), evaluated
            against the full model -> docs/ABLATIONS.md. CPU only.
  report    fire-bootstrap CIs, paired differences, regime breakdowns -> docs/RESULTS.md

Every step skips work already done, so the script can be re-run after an interruption.
``--seeds 0 1 2 3 4`` trains, evaluates and reports every learned model over several seeds
(seed 0 reuses the existing runs).
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data"
CFG = REPO / "configs"
INDEX = DATA / "datasets" / "ca_all" / "index.jsonl"
SPLITS = {
    "fire": DATA / "splits" / "fire.json",
    "year": DATA / "splits" / "year.json",
    "region": DATA / "splits" / "region.json",
}
YEAR_TEST = ["2023", "2024"]
"""held-out year: test on the 2023-2024 fires, train on 2020-2022 (the 70-fire run, archived,
used train 2020 / test 2021)."""
REGION_TEST = ["NWCC"]
"""held-out region: train on every other GACC, test on the Northwest (OR/WA) fires."""
HORIZON = 24
LEARNED = {
    # name: (train config, tensor spec)
    "pixel_logistic": ("train_pixel_logistic", "tensor_engineered"),
    "unet": ("train_unet", "tensor_engineered"),
    "unet_optical": ("train_unet", "tensor_optical"),
    "unet_prithvi": ("train_unet_prithvi", "tensor_engineered"),
    "hybrid": ("train_hybrid", "tensor_engineered"),
    # OURS: per-modality fusion (networks.FusionNet); controls: unet, unet_optical
    "fusion": ("train_fusion", "tensor_engineered"),
    "fusion_optical": ("train_fusion", "tensor_optical"),
}
BASELINES = ["persistence", "persistence_buf480m"]
SPREAD = {
    # name: fit-spread args (modeling/spread; fitted on each split's TRAIN fires only)
    "buffer_tuned": ["--kind", "buffer"],
    "wind_buffer": ["--kind", "wind_buffer"],
    "front_logistic": ["--kind", "logistic"],
    "front_logistic_phys": ["--kind", "logistic", "--physics-model", "pyretechnics"],
    # OURS: learned spread cellular automaton (modeling/spread/ca.py); device via
    # WILDFIRE_CA_DEVICE (default: mps/cuda when available; cpu is bitwise reproducible)
    "ours_ca": ["--kind", "ca"],
}


def _ca_device() -> str:
    import os

    if os.environ.get("WILDFIRE_CA_DEVICE"):
        return os.environ["WILDFIRE_CA_DEVICE"]
    import torch

    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


PHYSICS = ["pyretechnics", "elmfire", "farsite"]
log = logging.getLogger("experiment")


def _data_cli(argv: list[str]) -> None:
    from wildfire.data.cli import main

    if main(["--data-dir", str(DATA), *argv]) != 0:
        raise SystemExit(f"data command failed: {argv}")


def _model_cli(argv: list[str]) -> None:
    from wildfire.modeling.cli import main

    if main(["--data-dir", str(DATA), *argv]) != 0:
        raise SystemExit(f"modeling command failed: {argv}")


def _eval_cli(argv: list[str]) -> None:
    from wildfire.evaluation.cli import main

    if main(["--data-dir", str(DATA), *argv]) != 0:
        raise SystemExit(f"evaluation command failed: {argv}")


def step_merge() -> None:
    from wildfire.core.dataset import append_entries, read_index

    datasets = DATA / "datasets"
    parts = sorted([*datasets.glob("ca_part*/index.jsonl"), *datasets.glob("ca_20??/index.jsonl")])
    if not parts:
        raise SystemExit(f"no ca_part*/ or ca_20??/ datasets under {datasets}")
    entries = [e for p in parts for e in read_index(p, only_ok=False)]
    latest = {e.scene_id: e for e in entries}
    INDEX.parent.mkdir(parents=True, exist_ok=True)
    INDEX.unlink(missing_ok=True)
    append_entries(INDEX, sorted(latest.values(), key=lambda e: (e.fire_id, e.as_of)))
    ok = [e for e in latest.values() if e.status == "ok"]
    log.info(
        "merged %d part(s): %d scenes ok, %d failed, %d fires",
        len(parts),
        len(ok),
        len(latest) - len(ok),
        len({e.fire_id for e in ok}),
    )


def step_split() -> None:
    SPLITS["fire"].parent.mkdir(parents=True, exist_ok=True)
    # Spatial-only buffer (2026-11-09, review F-4): a 365 d window let same-site fires one
    # season apart (e.g. 2020-CASQF / 2021-CATIA, 0 km) stay in train; static layers leak.
    common = ["--index", str(INDEX), "--buffer-km", "20"]
    _eval_cli(
        [
            "split",
            *common,
            "--strategy",
            "held_out_fire",
            "--test-fraction",
            "0.3",
            "--seed",
            "0",
            "--out",
            str(SPLITS["fire"]),
        ]
    )
    _eval_cli(
        [
            "split",
            *common,
            "--strategy",
            "held_out_year",
            "--test-groups",
            *YEAR_TEST,
            "--out",
            str(SPLITS["year"]),
        ]
    )
    _eval_cli(
        [
            "split",
            *common,
            "--strategy",
            "held_out_region",
            "--test-groups",
            *REGION_TEST,
            "--out",
            str(SPLITS["region"]),
        ]
    )


def _test_scenes() -> list[str]:
    ids: set[str] = set()
    for p in SPLITS.values():
        ids |= set(json.loads(p.read_text())["test"])
    return sorted(ids)


def step_predict() -> None:
    idx = ["--index", str(INDEX), "--horizon-h", str(HORIZON)]
    _model_cli(["predict-index", *idx, "--model", "persistence"])
    buf = DATA / "logs" / "persistence_buf.yaml"
    buf.write_text("buffer_m: 480.0\n")
    _model_cli(["predict-index", *idx, "--model", "persistence", "--model-config", str(buf)])
    _model_cli(
        [
            "predict-index",
            *idx,
            "--model",
            "external_physics",
            "--model-config",
            str(CFG / "physics_pyretechnics.yaml"),
        ]
    )
    for sim in ("elmfire", "farsite"):
        _model_cli(
            [
                "predict-index",
                *idx,
                "--model",
                "external_physics",
                "--model-config",
                str(CFG / f"physics_{sim}.yaml"),
                "--scenes",
                *_test_scenes(),
            ]
        )


def step_features() -> None:
    _model_cli(["features", "--index", str(INDEX)])


def _run_dir(split: str, name: str) -> Path:
    return DATA / "runs" / split / name


TRAIN_OVERRIDES: dict[str, object] = {}
"""TrainConfig fields set on every learned run (``--train-overrides FILE.yaml``), e.g.
configs/experiment/train_overrides_scale.yaml (more patches per epoch, D4 augmentation)."""

SEEDS: list[int] = [0]
"""Training seeds (``--seeds``). Seed 0 is ``<name>``, seed k > 0 is ``<name>_s<k>``; the
report averages each scene's metrics over a model's seeds before the fire bootstrap. The
seed sets weight init, patch sampling and which training fires are held out for validation."""


def _learned_runs() -> dict[str, tuple[str, str, int]]:
    """run name -> (train config, tensor spec, seed) for every LEARNED model and seed."""
    return {
        (name if seed == 0 else f"{name}_s{seed}"): (cfg, spec, seed)
        for name, (cfg, spec) in LEARNED.items()
        for seed in SEEDS
    }


def _train_config(cfg: str, seed: int) -> Path:
    """The experiment TrainConfig, with ``seed`` (unless 0) and TRAIN_OVERRIDES applied."""
    import yaml

    path = CFG / "experiment" / f"{cfg}.yaml"
    if seed == 0 and not TRAIN_OVERRIDES:
        return path
    d = {**yaml.safe_load(path.read_text()), **TRAIN_OVERRIDES}
    d["seed"] = seed
    out = DATA / "logs" / f"{cfg}_s{seed}{'_ovr' if TRAIN_OVERRIDES else ''}.yaml"
    out.write_text(yaml.safe_dump(d, sort_keys=False))
    return out


def step_train() -> None:
    for split, split_path in SPLITS.items():
        for name, (cfg, spec, seed) in _learned_runs().items():
            run = _run_dir(split, name)
            if (run / "run.json").exists():
                log.info("train %s/%s: already done", split, name)
                continue
            log.info("train %s/%s", split, name)
            _model_cli(
                [
                    "train",
                    "--index",
                    str(INDEX),
                    "--split",
                    str(split_path),
                    "--tensor-spec",
                    str(CFG / "experiment" / f"{spec}.yaml"),
                    "--config",
                    str(_train_config(cfg, seed)),
                    "--out",
                    str(run),
                ]
            )


def step_spread() -> None:
    import yaml

    for split, split_path in SPLITS.items():
        test = json.loads(split_path.read_text())["test"]
        for name, fit_args in SPREAD.items():
            run = _run_dir(split, name)
            if not (run / "run.json").exists():
                log.info("fit-spread %s/%s", split, name)
                _model_cli(
                    [
                        "fit-spread",
                        "--index",
                        str(INDEX),
                        "--split",
                        str(split_path),
                        *fit_args,
                        *(["--device", _ca_device()] if name == "ours_ca" else []),
                        "--name",
                        f"{name}-{split}",
                        "--horizon-h",
                        str(HORIZON),
                        "--out",
                        str(run),
                    ]
                )
            cfg = DATA / "logs" / f"spread_{split}_{name}.yaml"
            cfg.write_text(yaml.safe_dump({"run_dir": str(run)}))
            _model_cli(
                [
                    "predict-index",
                    "--index",
                    str(INDEX),
                    "--horizon-h",
                    str(HORIZON),
                    "--model",
                    "spread",
                    "--model-config",
                    str(cfg),
                    "--scenes",
                    *test,
                ]
            )


JEPA_LEARNED = {"unet_jepa": "train_unet_jepa", "fusion_jepa": "train_fusion_jepa"}
"""Downstream models on JEPA features (trained by step jepa; tensor_optical + JEPA PCA)."""


def _jepa_runs() -> list[str]:
    """Run names of the JEPA_LEARNED models for every seed."""
    return [n if seed == 0 else f"{n}_s{seed}" for n in JEPA_LEARNED for seed in SEEDS]


def step_jepa() -> None:
    """Per split and seed: pretrain JEPA (same seed, hence the same validation fires as the
    downstream run, which the leakage check requires), extract features, train every
    JEPA_LEARNED model (unet_jepa, fusion_jepa)."""
    import yaml

    from wildfire.core.dataset import read_index

    templates = {
        name: yaml.safe_load((CFG / "experiment" / f"{cfg}.yaml").read_text())
        for name, cfg in JEPA_LEARNED.items()
    }
    jepa_cfg = yaml.safe_load((CFG / "experiment" / "jepa.yaml").read_text())
    n = len(read_index(INDEX))
    for split, split_path in SPLITS.items():
        for seed in SEEDS:
            suffix = "" if seed == 0 else f"_s{seed}"
            run = _run_dir(split, "jepa" + suffix)
            if not (run / "run.json").exists():
                log.info("pretrain-jepa %s seed %d", split, seed)
                jcfg = DATA / "logs" / f"jepa_{split}{suffix}.yaml"
                jcfg.write_text(yaml.safe_dump({**jepa_cfg, "seed": seed}, sort_keys=False))
                _model_cli(
                    [
                        "pretrain-jepa",
                        "--index",
                        str(INDEX),
                        "--split",
                        str(split_path),
                        "--tensor-spec",
                        str(CFG / "experiment" / "tensor_optical.yaml"),
                        "--config",
                        str(jcfg),
                        "--out",
                        str(run),
                    ]
                )
            feats_name = split + suffix
            feats = DATA / "features" / "jepa" / feats_name
            if len(list(feats.glob("*.npz"))) < n:
                _model_cli(
                    [
                        "jepa-features",
                        "--run",
                        str(run),
                        "--index",
                        str(INDEX),
                        "--name",
                        feats_name,
                    ]
                )
            for model, template in templates.items():
                out = _run_dir(split, model + suffix)
                if (out / "run.json").exists():
                    log.info("train %s/%s%s: already done", split, model, suffix)
                    continue
                train_cfg = {**template, **TRAIN_OVERRIDES, "seed": seed}
                train_cfg["extra_features"] = [
                    {**f, "jepa_features": f["jepa_features"].format(split=feats_name)}
                    for f in template["extra_features"]
                ]
                cfg = DATA / "logs" / f"train_{model}_{split}{suffix}.yaml"
                cfg.write_text(yaml.safe_dump(train_cfg, sort_keys=False))
                _model_cli(
                    [
                        "train",
                        "--index",
                        str(INDEX),
                        "--split",
                        str(split_path),
                        "--tensor-spec",
                        str(CFG / "experiment" / "tensor_optical.yaml"),
                        "--config",
                        str(cfg),
                        "--out",
                        str(out),
                    ]
                )


def _eval_learned(split: str) -> list[str]:
    """Learned runs to evaluate: LEARNED x seeds, plus unet_jepa runs if step jepa made them."""
    jepa = [n for n in _jepa_runs() if (_run_dir(split, n) / "run.json").exists()]
    return [*_learned_runs(), *jepa]


def _model_names(split: str) -> list[str]:
    return (
        BASELINES
        + PHYSICS
        + [f"{n}-{split}" for n in _eval_learned(split)]
        + [f"{n}-{split}" for n in SPREAD]
    )


def step_evaluate() -> None:
    import yaml

    for split, split_path in SPLITS.items():
        test = json.loads(split_path.read_text())["test"]
        for name in _eval_learned(split):
            cfg = DATA / "logs" / f"learned_{split}_{name}.yaml"
            cfg.write_text(
                yaml.safe_dump({"run_dir": str(_run_dir(split, name)), "name": f"{name}-{split}"})
            )
            _model_cli(
                [
                    "predict-index",
                    "--index",
                    str(INDEX),
                    "--horizon-h",
                    str(HORIZON),
                    "--model",
                    "learned",
                    "--model-config",
                    str(cfg),
                    "--scenes",
                    *test,
                ]
            )
        exp = DATA / "evaluations" / f"exp_{split}"
        (exp / "records.jsonl").unlink(missing_ok=True)
        _eval_cli(
            [
                "evaluate-split",
                "--index",
                str(INDEX),
                "--split",
                str(split_path),
                "--models",
                *_model_names(split),
                "--horizon-h",
                str(HORIZON),
                "--experiment-id",
                f"exp_{split}",
                "--require-current-fire",
            ]
        )


ABLATE = ["fusion", "fusion_optical", "fusion_jepa"]
"""Fusion models whose modalities are hidden one at a time at inference (step ablate)."""


def _ablation_runs(split: str) -> dict[str, tuple[Path, str]]:
    """model name -> (run dir, modality to hide), for every ABLATE model, seed and modality."""
    out: dict[str, tuple[Path, str]] = {}
    for base in ABLATE:
        for seed in SEEDS:
            suffix = "" if seed == 0 else f"_s{seed}"
            run = _run_dir(split, base + suffix)
            if not (run / "run.json").exists():
                log.warning("ablate: %s/%s not trained, skipped", split, base + suffix)
                continue
            layout = json.loads((run / "run.json").read_text())["modality_layout"]
            for m in layout["names"]:
                out[f"{base}_drop_{m}{suffix}-{split}"] = (run, m)
    return out


def step_ablate() -> None:
    import yaml

    sys.path.insert(0, str(REPO / "scripts"))
    from make_results import REF, write_ablations

    for split, split_path in SPLITS.items():
        test = json.loads(split_path.read_text())["test"]
        runs = _ablation_runs(split)
        for name, (run, modality) in runs.items():
            cfg = DATA / "logs" / f"ablate_{name}.yaml"
            cfg.write_text(yaml.safe_dump({"run_dir": str(run), "name": name, "drop": [modality]}))
            _model_cli(
                [
                    "predict-index",
                    "--index",
                    str(INDEX),
                    "--horizon-h",
                    str(HORIZON),
                    "--model",
                    "learned",
                    "--model-config",
                    str(cfg),
                    "--scenes",
                    *test,
                ]
            )
        full = [f"{n}-{split}" for n in _eval_learned(split) if re.sub(r"_s\d+$", "", n) in ABLATE]
        exp = DATA / "evaluations" / f"exp_ablate_{split}"
        (exp / "records.jsonl").unlink(missing_ok=True)
        _eval_cli(
            [
                "evaluate-split",
                "--index",
                str(INDEX),
                "--split",
                str(split_path),
                "--models",
                REF,
                *full,
                *runs,
                "--horizon-h",
                str(HORIZON),
                "--experiment-id",
                f"exp_ablate_{split}",
                "--require-current-fire",
            ]
        )
    write_ablations(DATA, SPLITS, ABLATE, REPO / "docs" / "ABLATIONS.md")


def step_report() -> None:
    sys.path.insert(0, str(REPO / "scripts"))
    from make_results import write_results

    write_results(DATA, INDEX, SPLITS, LEARNED, REPO / "docs" / "RESULTS.md", configs=CFG)


STEPS = {
    "merge": step_merge,
    "split": step_split,
    "predict": step_predict,
    "features": step_features,
    "train": step_train,
    "spread": step_spread,
    "jepa": step_jepa,
    "evaluate": step_evaluate,
    "ablate": step_ablate,
    "report": step_report,
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", nargs="+", default=["all"], choices=["all", *STEPS])
    ap.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[0],
        help="training seeds for train/evaluate/report (seed 0 = the original runs)",
    )
    ap.add_argument(
        "--train-overrides",
        type=Path,
        default=None,
        help="YAML mapping of TrainConfig fields applied to every learned run (train, jepa)",
    )
    args = ap.parse_args()
    SEEDS[:] = sorted(set(args.seeds))
    if args.train_overrides is not None:
        import yaml

        ovr = yaml.safe_load(args.train_overrides.read_text()) or {}
        if not isinstance(ovr, dict) or "seed" in ovr:
            raise SystemExit("--train-overrides: a mapping of TrainConfig fields (not seed)")
        TRAIN_OVERRIDES.update(ovr)
    from wildfire.logging_setup import configure_logging

    configure_logging(False)
    (DATA / "logs").mkdir(parents=True, exist_ok=True)
    for name in STEPS if "all" in args.steps else args.steps:
        log.info("=== step %s ===", name)
        STEPS[name]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
