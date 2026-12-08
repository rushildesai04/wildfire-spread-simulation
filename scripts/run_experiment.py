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

Opt-in steps (never part of ``all``; docs/EXPLORE_2026-11.md):
  calibrate validation-tuned decision threshold of every learned run (threshold.json)
  ensemble  per learned family with >= 2 seeds: mean of the seeds' test predictions
            (<model>_ens-<split>) and its calibrated variant (<model>_ens_cal-<split>)
  jepa_test_features  JEPA features of the TEST scenes only, per split and seed, for
            evaluating unet_jepa / fusion_jepa after their features were deleted (inference
            reads only test scenes; PCA lives in the run dir). ~1/3 of a full extraction.
``--variants cal ens`` makes evaluate also score the calibrated runs (<model>_cal[_sK]-<split>)
and the ensembles; ``--with-models unet_traj front_logistic_traj ...`` adds opt-in models
(OPTIONAL_LEARNED / OPTIONAL_SPREAD); ``--splits fire year`` restricts every step to splits.

Every step skips work already done, so the script can be re-run after an interruption.
``--seeds 0 1 2 3 4`` trains, evaluates and reports every learned model over several seeds
(seed 0 reuses the existing runs).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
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
OPTIONAL_LEARNED = {
    # opt-in (--with-models): fire trajectory inputs (fire_progression layer)
    "unet_traj": ("train_unet_traj", "tensor_engineered_traj"),
    "fusion_traj": ("train_fusion_traj", "tensor_engineered_traj"),
    # opt-in (--with-models), review 2026-11-19: spread-aligned training (M1) and additive /
    # gated fusion (M2). Each differs from its control (unet / fusion) in those fields only.
    "unet_spread": ("train_unet_spread", "tensor_engineered"),
    "fusion_spread": ("train_fusion_spread", "tensor_engineered"),
    "fusion_gated": ("train_fusion_gated", "tensor_engineered"),
    "fusion_gated_spread": ("train_fusion_gated_spread", "tensor_engineered"),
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
OPTIONAL_SPREAD = {
    # opt-in (--with-models): front_logistic plus fire-trajectory features
    "front_logistic_traj": ["--kind", "logistic", "--features", "traj"],
    # opt-in, review 2026-11-19: ours_ca v2 (MLP rate field, growth drift, far-front loss)
    "ours_ca_v2": ["--kind", "ca", "--ca-config", str(CFG / "experiment" / "ca_v2.yaml")],
}
VARIANTS: list[str] = []
"""--variants: 'cal' (validation-tuned thresholds), 'ens' (seed ensembles) in evaluate."""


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


PRED_JOBS = int(os.environ.get("WILDFIRE_PRED_JOBS", "1"))
"""Parallel modeling processes for the independent predict-index calls of evaluate, ablate and
horizons (env WILDFIRE_PRED_JOBS; 1 = in-process, one at a time). Inference is CPU-bound and
one process uses ~1 core, so on a many-core host set it to ~cores / OMP_NUM_THREADS."""


def _model_cli_many(argvs: list[list[str]]) -> None:
    """Run independent modeling commands, PRED_JOBS at a time as subprocesses (in-process and
    in order when PRED_JOBS <= 1). Raises after all finished if any failed."""
    if PRED_JOBS <= 1 or len(argvs) <= 1:
        for argv in argvs:
            _model_cli(argv)
        return
    import subprocess
    from concurrent.futures import ThreadPoolExecutor

    import wildfire

    # children import the same wildfire package as this process, even where the editable
    # install's .pth is not picked up (macOS hidden flag)
    src = str(Path(wildfire.__file__).resolve().parents[1])
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(filter(None, [src, os.environ.get("PYTHONPATH")])),
    }

    def run(argv: list[str]) -> int:
        cmd = [sys.executable, "-m", "wildfire.modeling", "--data-dir", str(DATA), *argv]
        return subprocess.run(cmd, check=False, env=env).returncode

    log.info("%d modeling command(s), %d in parallel", len(argvs), PRED_JOBS)
    with ThreadPoolExecutor(PRED_JOBS) as pool:
        codes = list(pool.map(run, argvs))
    failed = [a for a, c in zip(argvs, codes, strict=True) if c != 0]
    if failed:
        raise SystemExit(f"{len(failed)} modeling command(s) failed, e.g. {failed[0][:8]}")


def _eval_cli(argv: list[str]) -> None:
    from wildfire.evaluation.cli import main

    if main(["--data-dir", str(DATA), *argv]) != 0:
        raise SystemExit(f"evaluation command failed: {argv}")


def step_merge() -> None:
    from wildfire.core.dataset import append_entries, read_index

    datasets = DATA / "datasets"
    # ca_part* (HPC parts) and the per-config datasets ca_20XX / west_20XX (local builds of
    # configs/experiment_{ca,west}_20XX.yaml); west_* was missing until 2026-11-19, which
    # silently dropped the 45 non-California fires from a local build.
    parts = sorted(
        [
            *datasets.glob("ca_part*/index.jsonl"),
            *datasets.glob("ca_20??/index.jsonl"),
            *datasets.glob("west_20??/index.jsonl"),
        ]
    )
    if not parts:
        raise SystemExit(f"no ca_part*/, ca_20??/ or west_20??/ datasets under {datasets}")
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
    if "pyretechnics" in PHYSICS:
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
    for sim in [s for s in ("elmfire", "farsite") if s in PHYSICS]:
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
    if not any("prithvi" in cfg for cfg, _ in LEARNED.values()):
        log.info("features: no Prithvi model selected, skipped")
        return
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
    # atomic: two drivers (one per GPU of a pair node) may write and read it at once
    tmp = out.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(yaml.safe_dump(d, sort_keys=False))
    tmp.replace(out)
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
                        *(["--device", _ca_device()] if name.startswith("ours_ca") else []),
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


JEPA_VARIANT: list[str] = [""]
"""--jepa-variant temporal -> "_temporal": configs/experiment/jepa_temporal.yaml, run dirs
jepa_temporal*, features <split>_temporal*, downstream unet_jepa_temporal / fusion_jepa_temporal
(review 2026-11-19). Never overwrites the default JEPA's outputs."""
JEPA_EXTRA_INDEX: list[Path | None] = [None]
"""--jepa-extra-index: extra pretraining-only pool (jepa.pretrain extra_index)."""


def _jepa_runs(variants: tuple[str, ...] = ("", "_temporal")) -> list[str]:
    """Run names of the JEPA_LEARNED models for every seed and JEPA variant. Evaluation lists
    every variant (runs that do not exist are filtered out by the callers), so evaluating the
    temporal variant never drops the default unet_jepa / fusion_jepa from the tables."""
    return [
        n + v if seed == 0 else f"{n}{v}_s{seed}"
        for v in variants
        for n in JEPA_LEARNED
        for seed in SEEDS
    ]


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
    v = JEPA_VARIANT[0]
    jepa_cfg = yaml.safe_load((CFG / "experiment" / f"jepa{v}.yaml").read_text())
    n = len(read_index(INDEX))
    for split, split_path in SPLITS.items():
        for seed in SEEDS:
            suffix = "" if seed == 0 else f"_s{seed}"
            run = _run_dir(split, "jepa" + v + suffix)
            if not (run / "run.json").exists():
                log.info("pretrain-jepa %s seed %d", split, seed)
                jcfg = DATA / "logs" / f"jepa{v}_{split}{suffix}.yaml"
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
                        *(
                            ["--extra-index", str(JEPA_EXTRA_INDEX[0])]
                            if JEPA_EXTRA_INDEX[0] is not None
                            else []
                        ),
                    ]
                )
            feats_name = split + v + suffix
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
                model = model + v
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


def step_jepa_test_features() -> None:
    """Per split and seed with a finished JEPA run: extract features of the test scenes that
    lack them (same directory and source.json as step jepa, so the two stay compatible)."""
    v = JEPA_VARIANT[0]
    for split, split_path in SPLITS.items():
        test = json.loads(split_path.read_text())["test"]
        for seed in SEEDS:
            suffix = "" if seed == 0 else f"_s{seed}"
            run = _run_dir(split, "jepa" + v + suffix)
            if not (run / "run.json").exists():
                log.warning("jepa_test_features: %s not pretrained, skipped", run)
                continue
            feats_name = split + v + suffix
            feats = DATA / "features" / "jepa" / feats_name
            todo = [s for s in test if not (feats / f"{s}.npz").exists()]
            if not todo:
                log.info("jepa_test_features %s: all %d test scenes present", feats_name, len(test))
                continue
            log.info(
                "jepa_test_features %s: %d of %d test scenes", feats_name, len(todo), len(test)
            )
            _model_cli(
                [
                    "jepa-features",
                    "--run",
                    str(run),
                    "--index",
                    str(INDEX),
                    "--name",
                    feats_name,
                    "--scenes",
                    *todo,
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


def _predict_learned(split: str, test: list[str]) -> None:
    import yaml

    argvs: list[list[str]] = []
    for name in _eval_learned(split):
        cfg = DATA / "logs" / f"learned_{split}_{name}.yaml"
        cfg.write_text(
            yaml.safe_dump(
                {
                    "run_dir": str(_run_dir(split, name)),
                    "name": f"{name}-{split}",
                    "feature_root": str(DATA),
                }
            )
        )
        argvs.append(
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
    _model_cli_many(argvs)


_RUN_SEED = re.compile(r"^(?P<base>.+?)(?P<seed>_s\d+)?$")


def _cal_name(run: str, split: str) -> str:
    """'unet_s3' -> 'unet_cal_s3-fire' (seed suffix last, so the report averages seeds)."""
    m = _RUN_SEED.match(run)
    assert m is not None
    return f"{m['base']}_cal{m['seed'] or ''}-{split}"


def _families(split: str) -> dict[str, list[str]]:
    """learned family -> its run names (seeds) that exist for this split."""
    fams: dict[str, list[str]] = {}
    for run in _eval_learned(split):
        m = _RUN_SEED.match(run)
        assert m is not None
        fams.setdefault(m["base"], []).append(run)
    return fams


def _stored(scene_id: str, model_name: str) -> Path:
    return DATA / "predictions" / scene_id / f"{model_name}__{HORIZON:g}h.json"


def _derive_calibrated(split: str, test: list[str]) -> list[str]:
    """Calibrated variant of every learned run from its stored test predictions (same values,
    the run's validation-tuned threshold); returns the model names."""
    from wildfire.core.io import load_prediction, save_prediction
    from wildfire.modeling.learned.model import LearnedSceneModel

    names = []
    for run in _eval_learned(split):
        name = _cal_name(run, split)
        names.append(name)
        src = f"{run}-{split}"
        todo = [s for s in test if not _stored(s, name).exists() and _stored(s, src).exists()]
        if not todo:
            continue
        model = LearnedSceneModel(run_dir=_run_dir(split, run), name=name, calibrated=True)
        for sid in todo:
            save_prediction(
                model.from_stored(load_prediction(_stored(sid, src))), DATA / "predictions" / sid
            )
        log.info("calibrated variant %s: %d prediction(s)", name, len(todo))
    return names


def _derive_ensembles(split: str, test: list[str]) -> list[str]:
    """<family>_ens-<split> and <family>_ens_cal-<split> from the members' stored test
    predictions, for every family with >= 2 seeds; returns the model names."""
    from wildfire.core.io import load_prediction, save_prediction
    from wildfire.modeling.learned.ensemble import LearnedEnsemble

    names = []
    for fam, runs in _families(split).items():
        if len(runs) < 2:
            continue
        dirs = tuple(_run_dir(split, r) for r in runs)
        for suffix, calibrated in (("_ens", False), ("_ens_cal", True)):
            name = f"{fam}{suffix}-{split}"
            names.append(name)
            todo = [
                s
                for s in test
                if not _stored(s, name).exists()
                and all(_stored(s, f"{r}-{split}").exists() for r in runs)
            ]
            if not todo:
                continue
            ens = LearnedEnsemble(run_dirs=dirs, name=name, calibrated=calibrated)
            for sid in todo:
                preds = [load_prediction(_stored(sid, f"{r}-{split}")) for r in runs]
                save_prediction(ens.combine(preds), DATA / "predictions" / sid)
            log.info(
                "ensemble %s (%d members, threshold %s): %d prediction(s)",
                name,
                len(runs),
                ens.decision_threshold,
                len(todo),
            )
    return names


def step_calibrate() -> None:
    for split in SPLITS:
        runs = [str(_run_dir(split, n)) for n in _eval_learned(split)]
        _model_cli(["calibrate", "--index", str(INDEX), "--run", *runs])


def step_ensemble() -> None:
    for split, split_path in SPLITS.items():
        test = json.loads(split_path.read_text())["test"]
        _predict_learned(split, test)
        _derive_ensembles(split, test)


def _replace_records(path: Path, models: list[str]) -> list[str]:
    """Clear an evaluation's records before it is rebuilt with `models`. Models present in the
    old file but not in `models` would silently vanish (2026-11-23: a review re-evaluation
    without --with-models unet_traj ... erased the _traj records), so the old file is kept as
    records.previous.jsonl and the dropped models are logged. Returns the dropped names."""
    if not path.exists():
        return []
    old: set[str] = set()
    with path.open() as fh:
        for line in fh:
            if line.strip():
                old.add(json.loads(line)["model_name"])
    dropped = sorted(old - set(models))
    if dropped:
        log.warning(
            "%s: %d model(s) not in this evaluation will be dropped (old file kept as %s): %s",
            path.parent.name,
            len(dropped),
            "records.previous.jsonl",
            ", ".join(dropped),
        )
    path.replace(path.with_name("records.previous.jsonl"))
    return dropped


def step_evaluate() -> None:
    for split, split_path in SPLITS.items():
        test = json.loads(split_path.read_text())["test"]
        _predict_learned(split, test)
        extra: list[str] = []
        if "cal" in VARIANTS:
            extra += _derive_calibrated(split, test)
        if "ens" in VARIANTS:
            extra += _derive_ensembles(split, test)
        models = [*_model_names(split), *extra]
        _replace_records(DATA / "evaluations" / f"exp_{split}" / "records.jsonl", models)
        _eval_cli(
            [
                "evaluate-split",
                "--index",
                str(INDEX),
                "--split",
                str(split_path),
                "--models",
                *models,
                "--horizon-h",
                str(HORIZON),
                "--experiment-id",
                f"exp_{split}",
                "--require-current-fire",
            ]
        )


ABLATE = ["fusion", "fusion_optical", "fusion_jepa"]
ABLATE_WEATHER: list[bool] = [False]
"""--ablate-weather: also hide the FiLM weather conditioning (review F3)."""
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
            names = list(layout["names"])
            if ABLATE_WEATHER[0] and layout.get("weather"):
                names.append("weather")
            for m in names:
                out[f"{base}_drop_{m}{suffix}-{split}"] = (run, m)
    return out


def step_ablate() -> None:
    import yaml

    sys.path.insert(0, str(REPO / "scripts"))
    from make_results import REF, write_ablations

    for split, split_path in SPLITS.items():
        test = json.loads(split_path.read_text())["test"]
        runs = _ablation_runs(split)
        argvs: list[list[str]] = []
        for name, (run, modality) in runs.items():
            cfg = DATA / "logs" / f"ablate_{name}.yaml"
            cfg.write_text(yaml.safe_dump({"run_dir": str(run), "name": name, "drop": [modality]}))
            argvs.append(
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
        _model_cli_many(argvs)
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


MULTI_HORIZONS = (48, 72)
"""step horizons: longer horizons, scored on derived targets (evaluation/horizons.py)."""


def _horizon_split(split: str, split_path: Path) -> Path:
    """The split with its test scenes cut to those the longest horizon can score (the fire
    has a scene every 24 h for the next days), so every horizon uses the same scenes."""
    from wildfire.core.dataset import read_index
    from wildfire.evaluation.horizons import days_for, following_entries

    sp = json.loads(split_path.read_text())
    entries = read_index(INDEX)
    by_fire: dict[str, list] = {}
    for e in entries:
        by_fire.setdefault(e.fire_id, []).append(e)
    days = days_for(max(MULTI_HORIZONS))
    test = set(sp["test"])
    keep = [
        e.scene_id
        for e in entries
        if e.scene_id in test and following_entries(e, by_fire, days) is not None
    ]
    out = DATA / "splits" / f"{split_path.stem}_h{max(MULTI_HORIZONS)}.json"
    out.write_text(json.dumps({**sp, "test": keep}, indent=1))
    log.info("horizons %s: %d of %d test scenes have %d following days", split, len(keep),
             len(test), days - 1)  # fmt: skip
    return out


def step_horizons() -> None:
    """Error vs forecast horizon (24 / 48 / 72 h) on one scene set per split.

    Direct: persistence, the fixed buffer and ours_ca (an arrival-time model, any horizon).
    Rolled out day by day (modeling/rollout.py, inputs held at as_of): the other train-fitted
    spread baselines and the learned networks (seed 0). 24 h scores reuse the step-evaluate
    predictions of the same models (a 1-step rollout is the base model)."""
    import yaml

    sys.path.insert(0, str(REPO / "scripts"))
    from make_results import write_horizons

    buf = DATA / "logs" / "persistence_buf.yaml"
    buf.write_text("buffer_m: 480.0\n")
    for split, split_path in SPLITS.items():
        hsplit = _horizon_split(split, split_path)
        test = json.loads(hsplit.read_text())["test"]
        direct = [(n, "persistence", None) for n in BASELINES]
        rolled: list[tuple[str, str, Path]] = []
        for name in [*SPREAD]:
            run = _run_dir(split, name)
            if not (run / "run.json").exists():
                continue
            cfg = DATA / "logs" / f"spread_{split}_{name}.yaml"
            cfg.write_text(yaml.safe_dump({"run_dir": str(run)}))
            if name.startswith("ours_ca"):
                direct.append((f"{name}-{split}", "spread", cfg))
            else:
                rolled.append((f"{name}-{split}", "spread", cfg))
        for name in LEARNED:  # seed 0 runs are named without a seed suffix
            run = _run_dir(split, name)
            if not (run / "run.json").exists():
                continue
            cfg = DATA / "logs" / f"learned_{split}_{name}.yaml"
            cfg.write_text(yaml.safe_dump(
                {"run_dir": str(run), "name": f"{name}-{split}", "feature_root": str(DATA)}
            ))  # fmt: skip
            rolled.append((f"{name}-{split}", "learned", cfg))
        argvs: list[list[str]] = []
        for name, kind, cfg in rolled:
            rcfg = DATA / "logs" / f"rollout_{name}.yaml"
            rcfg.write_text(yaml.safe_dump(
                {"base_model": kind, "base_params": yaml.safe_load(cfg.read_text())}
            ))  # fmt: skip
        for h in MULTI_HORIZONS:
            for name, kind, cfg in direct:
                margs = ["--model", kind]
                if name == "persistence_buf480m":
                    margs += ["--model-config", str(buf)]
                elif cfg is not None:
                    margs += ["--model-config", str(cfg)]
                argvs.append(["predict-index", "--index", str(INDEX), "--horizon-h", str(h),
                              *margs, "--scenes", *test])  # fmt: skip
            for name, _, _ in rolled:
                rcfg = DATA / "logs" / f"rollout_{name}.yaml"
                argvs.append(["predict-index", "--index", str(INDEX), "--horizon-h", str(h),
                              "--model", "rollout", "--model-config", str(rcfg),
                              "--scenes", *test])  # fmt: skip
        _model_cli_many(argvs)
        names = {24: [n for n, _, _ in direct] + [n for n, _, _ in rolled]}
        for h in MULTI_HORIZONS:
            names[h] = [n for n, _, _ in direct] + [f"{n}-roll" for n, _, _ in rolled]
        for h, models in names.items():
            exp = f"exp_h{h}_{split}"
            (DATA / "evaluations" / exp / "records.jsonl").unlink(missing_ok=True)
            _eval_cli(["evaluate-split", "--index", str(INDEX), "--split", str(hsplit),
                       "--models", *models, "--horizon-h", str(h), "--experiment-id", exp,
                       "--require-current-fire",
                       *(["--derive-target"] if h > HORIZON else [])])  # fmt: skip
    write_horizons(DATA, SPLITS, (HORIZON, *MULTI_HORIZONS), REPO / "docs" / "HORIZONS.md")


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
OPT_IN_STEPS = {
    "calibrate": step_calibrate,
    "ensemble": step_ensemble,
    "horizons": step_horizons,
    "jepa_test_features": step_jepa_test_features,
}
"""Steps run only when named (never part of ``all``)."""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", nargs="+", default=["all"], choices=["all", *STEPS, *OPT_IN_STEPS])
    ap.add_argument(
        "--splits", nargs="+", choices=list(SPLITS), help="restrict to these splits (default: all)"
    )
    ap.add_argument(
        "--variants",
        nargs="+",
        default=[],
        choices=["cal", "ens"],
        help="evaluate also scores calibrated learned runs (cal) and seed ensembles (ens)",
    )
    ap.add_argument(
        "--with-models",
        nargs="+",
        default=[],
        choices=[*OPTIONAL_LEARNED, *OPTIONAL_SPREAD],
        help="opt-in models added to train / spread / evaluate",
    )
    ap.add_argument(
        "--jepa-variant",
        choices=["default", "temporal"],
        default="default",
        help="step jepa: temporal = future-latent objective (experiment/jepa_temporal.yaml)",
    )
    ap.add_argument(
        "--jepa-extra-index",
        type=Path,
        default=None,
        help="step jepa: extra pretraining-only pool (refused if near val/test fires)",
    )
    ap.add_argument(
        "--physics",
        choices=["all", "pyretechnics", "none"],
        default="all",
        help="physics simulators to predict/evaluate (local runs without ELMFIRE/FARSITE); "
        "without pyretechnics, hybrid and front_logistic_phys are dropped too",
    )
    ap.add_argument(
        "--learned",
        nargs="+",
        choices=list(LEARNED),
        help="train/evaluate only these default learned models (opt-in ones via --with-models)",
    )
    ap.add_argument(
        "--ablate-weather",
        action="store_true",
        help="ablate: also hide the weather FiLM conditioning of fusion models",
    )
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
    if args.splits:
        for k in [k for k in SPLITS if k not in args.splits]:
            del SPLITS[k]
    VARIANTS[:] = args.variants
    if args.physics != "all":
        PHYSICS[:] = ["pyretechnics"] if args.physics == "pyretechnics" else []
        if "pyretechnics" not in PHYSICS:
            LEARNED.pop("hybrid", None)  # physics prediction is one of its inputs
            SPREAD.pop("front_logistic_phys", None)
    if args.learned:
        for k in [k for k in LEARNED if k not in args.learned]:
            del LEARNED[k]
    ABLATE_WEATHER[0] = args.ablate_weather
    JEPA_VARIANT[0] = "" if args.jepa_variant == "default" else f"_{args.jepa_variant}"
    JEPA_EXTRA_INDEX[0] = args.jepa_extra_index
    if JEPA_VARIANT[0] and f"fusion_jepa{JEPA_VARIANT[0]}" not in ABLATE:
        ABLATE.append(f"fusion_jepa{JEPA_VARIANT[0]}")
    for m in args.with_models:
        if m in OPTIONAL_LEARNED:
            LEARNED[m] = OPTIONAL_LEARNED[m]
            if OPTIONAL_LEARNED[m][0].startswith("train_fusion") and m not in ABLATE:
                ABLATE.append(m)
        else:
            SPREAD[m] = OPTIONAL_SPREAD[m]
    if args.train_overrides is not None:
        import yaml

        ovr = yaml.safe_load(args.train_overrides.read_text()) or {}
        if not isinstance(ovr, dict) or "seed" in ovr:
            raise SystemExit("--train-overrides: a mapping of TrainConfig fields (not seed)")
        TRAIN_OVERRIDES.update(ovr)
    from wildfire.logging_setup import configure_logging

    configure_logging(False)
    (DATA / "logs").mkdir(parents=True, exist_ok=True)
    steps = {**STEPS, **OPT_IN_STEPS}
    for name in STEPS if "all" in args.steps else args.steps:
        log.info("=== step %s ===", name)
        steps[name]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
