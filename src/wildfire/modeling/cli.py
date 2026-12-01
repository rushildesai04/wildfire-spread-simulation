"""``python -m wildfire.modeling predict`` — run a model on a stored scene."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import yaml

from wildfire.core.dataset import DatasetEntry, read_index
from wildfire.core.io import load_scene, save_prediction
from wildfire.core.paths import DataPaths
from wildfire.logging_setup import configure_logging
from wildfire.modeling.registry import MODELS, create_model
from wildfire.modeling.tensors import TensorSpec, fit_normalization, stack_inputs

log = logging.getLogger(__name__)


PATH_KEYS = ("workdir", "run_dir")
PATH_LIST_KEYS = ("run_dirs",)


def select_entries(entries: list[DatasetEntry], scenes: list[str] | None) -> list[DatasetEntry]:
    """The index entries named in ``scenes`` (all entries when None), in index order."""
    if not scenes:
        return entries
    wanted = set(scenes)
    missing = wanted - {e.scene_id for e in entries}
    if missing:
        raise ValueError(f"{len(missing)} scene(s) not in the index, e.g. {sorted(missing)[0]}")
    return [e for e in entries if e.scene_id in wanted]


def resolve_config_paths(params: dict[str, object], base: Path) -> dict[str, object]:
    """Resolve relative paths in a model-config against the config file's directory.

    Applies to ``workdir``/``run_dir`` and to ``command`` entries that contain a path
    separator (bare executables such as ``mpirun`` and ``{placeholders}`` are left alone),
    so a config works regardless of the current directory (same rule as ingest configs).
    """
    out = dict(params)
    for key in PATH_KEYS:
        v = out.get(key)
        if isinstance(v, str) and not Path(v).is_absolute():
            out[key] = os.path.normpath(base / v)
    for key in PATH_LIST_KEYS:
        vs = out.get(key)
        if isinstance(vs, list):
            out[key] = [
                os.path.normpath(base / v)
                if isinstance(v, str) and not Path(v).is_absolute()
                else v
                for v in vs
            ]
    cmd = out.get("command")
    if isinstance(cmd, list):
        out["command"] = [
            os.path.normpath(base / a)  # normpath, not resolve(): keep venv symlinks
            if isinstance(a, str)
            and "/" in a
            and not a.startswith(("/", "{"))
            and not Path(a).is_absolute()
            else a
            for a in cmd
        ]
    nested = out.get("base_params")  # rollout: the wrapped model's own config
    if isinstance(nested, dict):
        out["base_params"] = resolve_config_paths(nested, base)
    return out


def _fit_normalization(args: argparse.Namespace) -> int:
    paths = DataPaths.from_env(args.data_dir)
    split = json.loads(args.split.read_text())
    train_ids, test_ids = set(split["train"]), set(split["test"])
    entries = {e.scene_id: e for e in read_index(args.index)}
    unknown = train_ids - set(entries)
    if unknown:
        raise SystemExit(f"split references scenes not in index: {sorted(unknown)[:5]}")
    spec = TensorSpec.model_validate(yaml.safe_load(args.tensor_spec.read_text()))
    tensors = (
        stack_inputs(load_scene(paths.root / entries[sid].scene_dir).inputs(), spec)
        for sid in sorted(train_ids)
    )
    stats = fit_normalization(tensors)
    stats.assert_not_fitted_on(test_ids)
    stats.save(args.out)
    log.info("normalisation fitted on %d train scene(s) -> %s", len(stats.fitted_on), args.out)
    print(args.out)
    return 0


def _model_params(args: argparse.Namespace, parser: argparse.ArgumentParser) -> dict[str, object]:
    if not args.model_config:
        return {}
    loaded = yaml.safe_load(args.model_config.read_text())
    if not isinstance(loaded, dict):
        parser.error("--model-config must contain a mapping")
    return resolve_config_paths(loaded, args.model_config.resolve().parent)


def _predict_index(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    """Run a model over many scenes; resumable; a failing scene is logged and skipped."""
    paths = DataPaths.from_env(args.data_dir)
    model = create_model(args.model, **_model_params(args, parser))
    entries = read_index(args.index)
    if args.scenes:
        wanted = set(args.scenes)
        entries = [e for e in entries if e.scene_id in wanted]
    done = failed = 0
    for i, e in enumerate(entries, start=1):
        out_dir = paths.predictions / e.scene_id
        if not args.overwrite and (out_dir / f"{model.name}__{args.horizon_h:g}h.json").exists():
            continue
        try:
            scene = load_scene(paths.root / e.scene_dir)
            save_prediction(model.predict(scene.inputs(), args.horizon_h), out_dir)
            done += 1
        except Exception as exc:  # noqa: BLE001 - logged per scene; batch continues
            failed += 1
            log.error(
                "[%d/%d] %s %s FAILED: %s: %s",
                i,
                len(entries),
                model.name,
                e.scene_id,
                type(exc).__name__,
                str(exc)[:300],
            )
        else:
            log.info("[%d/%d] %s %s ok", i, len(entries), model.name, e.scene_id)
    print(f"{model.name}: {done} predicted, {failed} failed, {len(entries)} scenes")
    return 1 if failed and not done else 0


def _fit_spread(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from wildfire.modeling.spread.fit import fit_capsule, fit_logistic, load_fit_data, write_run

    if args.physics_model and args.kind != "logistic":
        parser.error("--physics-model applies to --kind logistic only")
    if args.features != "base" and args.kind != "logistic":
        parser.error("--features applies to --kind logistic only")
    root = DataPaths.from_env(args.data_dir).root
    fd = load_fit_data(root, args.index, args.split, args.horizon_h)
    if args.kind == "ca":
        from dataclasses import replace

        from wildfire.modeling.spread.ca_train import CATrainConfig, fit_ca

        extra = yaml.safe_load(args.ca_config.read_text()) if args.ca_config else {}
        if not isinstance(extra, dict) or {"horizon_h", "device"} & set(extra):
            parser.error("--ca-config: a mapping of CATrainConfig fields (not horizon_h/device)")
        cfg = CATrainConfig(horizon_h=args.horizon_h, device=args.device, **extra)
        if args.iterations:
            cfg = replace(cfg, iterations=args.iterations)
        run = fit_ca(fd, args.name, cfg)
    elif args.kind == "logistic":
        run = fit_logistic(
            fd, args.name, physics_model=args.physics_model, trajectory=args.features == "traj"
        )
    else:
        run = fit_capsule(fd, args.name, wind=args.kind == "wind_buffer")
    path = write_run(run, args.out)
    log.info(
        "%s fitted on %d scene(s), train new-IoU %.4f -> %s",
        args.name,
        len(run["fit_scenes"]),
        run["train_new_iou"],
        path,
    )
    print(path)
    return 0


def _features(args: argparse.Namespace) -> int:
    from wildfire.modeling.learned.features import compute_tokens, tokens_path
    from wildfire.modeling.learned.prithvi import default_weights_path, load_encoder

    paths = DataPaths.from_env(args.data_dir)
    weights = args.weights or default_weights_path(paths.root / "models" / "hf")
    encoder = load_encoder(weights)
    entries = read_index(args.index)
    cached = 0
    for i, e in enumerate(entries, start=1):
        if tokens_path(paths.root, e.scene_id).exists():
            # cached tokens are reused anyway; skip loading the scene (~1 s each), which
            # otherwise made a resumed run re-read every scene (2026-11-24)
            cached += 1
            continue
        compute_tokens(load_scene(paths.root / e.scene_dir).inputs(), paths.root, encoder)
        log.info("[%d/%d] prithvi tokens %s", i, len(entries), e.scene_id)
    if cached:
        log.info("prithvi tokens: %d of %d scene(s) already cached", cached, len(entries))
    print(f"prithvi tokens for {len(entries)} scene(s)")
    return 0


def _calibrate(args: argparse.Namespace) -> int:
    from wildfire.modeling.learned.calibrate import THRESHOLD_FILE, calibrate_run, load_threshold
    from wildfire.modeling.learned.model import LearnedSceneModel

    root = DataPaths.from_env(args.data_dir).root
    for run in args.run:
        if not args.force and (run / THRESHOLD_FILE).exists():
            try:
                load_threshold(run, LearnedSceneModel(run_dir=run).version)
                log.info("calibrate %s: up to date", run)
                continue
            except ValueError:
                log.info("calibrate %s: stale threshold.json, recomputing", run)
        out = calibrate_run(run, root, args.index)
        print(f"{run}: threshold {out['threshold']:.3f} ({out['selection']})")
    return 0


def _jepa_features(args: argparse.Namespace) -> int:
    from wildfire.modeling.learned.features import jepa_dir
    from wildfire.modeling.learned.jepa import extract_features

    root = DataPaths.from_env(args.data_dir).root
    entries = select_entries(read_index(args.index), args.scenes)
    out = extract_features(args.run, root, entries, jepa_dir(root, args.name))
    print(f"jepa features for {len(entries)} scene(s) -> {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m wildfire.modeling")
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("--data-dir")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("predict", help="predict one horizon for one scene")
    p.add_argument("--scene", required=True, type=Path, help="scene directory")
    p.add_argument("--model", required=True, choices=sorted(MODELS))
    p.add_argument("--horizon-h", type=float, help="default: every horizon in the scene spec")
    p.add_argument("--buffer-m", type=float, help="persistence baseline dilation (shortcut)")
    p.add_argument("--model-config", type=Path, help="YAML mapping of model constructor params")
    p.add_argument("--out-dir", type=Path, help="default: <data>/predictions/<scene_id>")
    pn = sub.add_parser("fit-normalization", help="fit channel stats on TRAIN scenes of a split")
    pn.add_argument("--index", required=True, type=Path, help="datasets/<name>/index.jsonl")
    pn.add_argument("--split", required=True, type=Path, help="split JSON from `evaluation split`")
    pn.add_argument("--tensor-spec", required=True, type=Path)
    pn.add_argument("--out", required=True, type=Path)
    pt = sub.add_parser("train", help="train a reference learned model on a split (needs [learn])")
    pt.add_argument("--index", required=True, type=Path)
    pt.add_argument("--split", required=True, type=Path)
    pt.add_argument("--tensor-spec", required=True, type=Path)
    pt.add_argument("--config", required=True, type=Path, help="TrainConfig YAML")
    pt.add_argument("--out", required=True, type=Path, help="run directory")
    pi = sub.add_parser("predict-index", help="run one model on every scene of a dataset index")
    pi.add_argument("--index", required=True, type=Path)
    pi.add_argument("--model", required=True, choices=sorted(MODELS))
    pi.add_argument("--model-config", type=Path)
    pi.add_argument("--horizon-h", type=float, required=True)
    pi.add_argument("--scenes", nargs="*", help="restrict to these scene ids (default: all)")
    pi.add_argument("--overwrite", action="store_true")
    ps = sub.add_parser(
        "fit-spread", help="fit a spread baseline (logistic | buffer) on TRAIN scenes of a split"
    )
    ps.add_argument("--index", required=True, type=Path)
    ps.add_argument("--split", required=True, type=Path)
    ps.add_argument("--kind", required=True, choices=["logistic", "buffer", "wind_buffer", "ca"])
    ps.add_argument("--name", required=True, help="model_name written on predictions")
    ps.add_argument("--horizon-h", type=float, required=True)
    ps.add_argument("--physics-model", help="logistic only: stored physics prediction to use")
    ps.add_argument(
        "--features",
        choices=["base", "traj"],
        default="base",
        help="logistic only: traj adds fire-trajectory features (fire_progression layer)",
    )
    ps.add_argument("--out", required=True, type=Path, help="run directory")
    ps.add_argument("--device", default="cpu", help="ca only: torch device (cpu is reproducible)")
    ps.add_argument("--iterations", type=int, help="ca only: optimisation steps")
    ps.add_argument("--ca-config", type=Path, help="ca only: YAML of CATrainConfig fields (v2)")
    pf = sub.add_parser(
        "features", help="precompute frozen Prithvi tokens for an index (needs [learn])"
    )
    pf.add_argument("--index", required=True, type=Path)
    pf.add_argument("--weights", type=Path, help="default: download pinned HF revision")
    pj = sub.add_parser(
        "pretrain-jepa", help="self-supervised multimodal JEPA on a split's fit scenes"
    )
    pj.add_argument("--index", required=True, type=Path)
    pj.add_argument("--split", required=True, type=Path)
    pj.add_argument("--tensor-spec", required=True, type=Path, help="must define modalities")
    pj.add_argument("--config", required=True, type=Path, help="JEPAConfig YAML")
    pj.add_argument("--out", required=True, type=Path, help="run directory")
    pj.add_argument(
        "--extra-index",
        type=Path,
        help="extra pretraining-only pool (refused if it overlaps val/test fires or areas)",
    )
    pjf = sub.add_parser("jepa-features", help="per-patch JEPA encoder features for an index")
    pjf.add_argument("--run", required=True, type=Path, help="pretrain-jepa run directory")
    pjf.add_argument("--index", required=True, type=Path)
    pjf.add_argument("--name", required=True, help="output: <data>/features/jepa/<name>/")
    pjf.add_argument(
        "--scenes",
        nargs="+",
        help="only these scene ids of the index (e.g. a split's test scenes for evaluation)",
    )
    pc = sub.add_parser(
        "calibrate",
        help="validation-tuned decision threshold for learned runs -> <run>/threshold.json",
    )
    pc.add_argument("--run", required=True, nargs="+", type=Path, help="run directories")
    pc.add_argument("--index", type=Path, help="default: the index in each run.json")
    pc.add_argument("--force", action="store_true", help="recompute existing threshold.json")
    args = parser.parse_args(argv)
    configure_logging(args.verbose)

    if args.command == "calibrate":
        return _calibrate(args)

    if args.command == "predict-index":
        return _predict_index(args, parser)
    if args.command == "features":
        return _features(args)
    if args.command == "jepa-features":
        return _jepa_features(args)
    if args.command == "pretrain-jepa":
        from wildfire.modeling.learned.jepa import JEPAConfig, pretrain

        print(
            pretrain(
                args.index,
                DataPaths.from_env(args.data_dir).root,
                args.split,
                TensorSpec.model_validate(yaml.safe_load(args.tensor_spec.read_text())),
                JEPAConfig.model_validate(yaml.safe_load(args.config.read_text())),
                args.out,
                extra_index=args.extra_index,
            )
        )
        return 0

    if args.command == "train":
        from wildfire.modeling.learned.train import TrainConfig, train

        run = train(
            args.index,
            DataPaths.from_env(args.data_dir).root,
            args.split,
            TensorSpec.model_validate(yaml.safe_load(args.tensor_spec.read_text())),
            TrainConfig.model_validate(yaml.safe_load(args.config.read_text())),
            args.out,
        )
        print(run)
        return 0

    if args.command == "fit-normalization":
        return _fit_normalization(args)

    if args.command == "fit-spread":
        return _fit_spread(args, parser)

    scene = load_scene(args.scene)
    params = _model_params(args, parser)
    if args.buffer_m is not None:
        params["buffer_m"] = args.buffer_m
    model = create_model(args.model, **params)
    horizons = [args.horizon_h] if args.horizon_h else list(scene.spec.target_horizons_h)
    if not horizons:
        parser.error("scene has no target horizons; pass --horizon-h")
    out_dir = args.out_dir or DataPaths.from_env(args.data_dir).predictions / scene.spec.scene_id
    inputs = scene.inputs()  # the model never sees targets
    for h in horizons:
        path = save_prediction(model.predict(inputs, h), out_dir)
        log.info("prediction %s (%s, %gh) -> %s", model.name, model.family.value, h, path)
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
