"""``python -m wildfire.evaluation`` — score predictions against a scene's targets."""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from collections import defaultdict
from pathlib import Path

from wildfire.core.dataset import DatasetEntry, read_index
from wildfire.core.io import load_prediction, load_scene
from wildfire.core.paths import DataPaths
from wildfire.core.prediction import SpatialPrediction
from wildfire.evaluation.evaluator import DEFAULT_THRESHOLD, evaluate
from wildfire.evaluation.horizons import DAY_H, days_for, following_entries, with_derived_target
from wildfire.evaluation.reports import append_records, format_table, read_records, summarize
from wildfire.evaluation.splits import SampleInfo, SplitStrategy, apply_buffer, make_split
from wildfire.logging_setup import configure_logging

log = logging.getLogger(__name__)
_EXPERIMENT_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,127}$")


def _experiment_id(value: str) -> str:
    if not _EXPERIMENT_ID.match(value):
        raise argparse.ArgumentTypeError("experiment id must match [A-Za-z0-9][A-Za-z0-9_.-]*")
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m wildfire.evaluation")
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("--data-dir")
    sub = parser.add_subparsers(dest="command", required=True)

    pe = sub.add_parser("evaluate", help="score predictions for one scene")
    pe.add_argument("--scene", required=True, type=Path)
    pe.add_argument(
        "--predictions", required=True, nargs="+", type=Path, help="prediction .json files"
    )
    pe.add_argument("--experiment-id", required=True, type=_experiment_id)
    pe.add_argument("--target-layer", help="default: fire_mask_future_<h>h")
    pe.add_argument(
        "--current-fire-layer", default="active_fire", help="'' to disable new-burn metrics"
    )
    pe.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)

    pl = sub.add_parser("split", help="leakage-safe train/test split of a dataset index")
    pl.add_argument("--index", required=True, type=Path, help="datasets/<name>/index.jsonl")
    pl.add_argument("--strategy", required=True, choices=[s.value for s in SplitStrategy])
    grp = pl.add_mutually_exclusive_group(required=True)
    grp.add_argument("--test-groups", nargs="+", help="explicit held-out fires/years/regions")
    grp.add_argument("--test-fraction", type=float, help="fraction of groups, drawn with --seed")
    pl.add_argument("--seed", type=int, default=0)
    pl.add_argument("--buffer-km", type=float, help="drop train scenes this near a test scene")
    pl.add_argument("--buffer-days", type=float, help="...and within this many days (optional)")
    pl.add_argument("--out", required=True, type=Path)

    pv = sub.add_parser("evaluate-split", help="score models on the TEST scenes of a split")
    pv.add_argument("--index", required=True, type=Path)
    pv.add_argument("--split", required=True, type=Path)
    pv.add_argument("--models", required=True, nargs="+", help="prediction model_names")
    pv.add_argument("--horizon-h", type=float, required=True)
    pv.add_argument("--experiment-id", required=True, type=_experiment_id)
    pv.add_argument("--current-fire-layer", default="active_fire")
    pv.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    pv.add_argument(
        "--require-current-fire",
        action="store_true",
        help="score only scenes burning at as_of (the spread task); applied to all models",
    )
    pv.add_argument(
        "--derive-target",
        action="store_true",
        help="horizons beyond 24 h: target = union of the daily targets of this scene and the "
        "fire's next scenes (evaluation/horizons.py); scenes without them are not scored",
    )

    ps = sub.add_parser("summarize", help="aggregate an experiment's records")
    ps.add_argument("--experiment-id", required=True, type=_experiment_id)
    ps.add_argument("--by", nargs="+", default=["model_name", "horizon_h"])
    args = parser.parse_args(argv)
    configure_logging(args.verbose)

    paths = DataPaths.from_env(args.data_dir)
    if args.command == "evaluate":
        scene = load_scene(args.scene)
        by_h: dict[float, list[SpatialPrediction]] = defaultdict(list)
        for p in args.predictions:
            pred = load_prediction(p)
            by_h[pred.meta.horizon_h].append(pred)
        records = []
        for h in sorted(by_h):
            records += evaluate(
                scene,
                by_h[h],
                args.experiment_id,
                target_layer=args.target_layer,
                current_fire_layer=args.current_fire_layer or None,
                threshold=args.threshold,
            )
        out = append_records(records, paths.evaluations / args.experiment_id / "records.jsonl")
        log.info("%d record(s) appended to %s", len(records), out)
        print(format_table(summarize(records)))
    elif args.command == "evaluate-split":
        test = set(json.loads(args.split.read_text())["test"])
        all_entries = read_index(args.index)
        entries = [e for e in all_entries if e.scene_id in test]
        by_fire: dict[str, list[DatasetEntry]] = defaultdict(list)
        for e in all_entries:
            by_fire[e.fire_id].append(e)
        days = days_for(args.horizon_h) if args.derive_target else 1
        records = []
        skipped: list[str] = []
        no_fire: list[str] = []
        no_followers: list[str] = []
        for e in entries:
            pred_dir = paths.predictions / e.scene_id
            files = [pred_dir / f"{m}__{args.horizon_h:g}h.json" for m in args.models]
            if not all(f.exists() for f in files):
                skipped.append(e.scene_id)  # every model must be scored on the same scenes
                continue
            scene = load_scene(paths.root / e.scene_dir)
            if days > 1:
                nxt = following_entries(e, by_fire, days)
                if nxt is None:
                    no_followers.append(e.scene_id)
                    continue
                scene = with_derived_target(
                    scene, [load_scene(paths.root / n.scene_dir) for n in nxt], args.horizon_h
                )
            if args.require_current_fire:
                cur = scene.inputs().get(args.current_fire_layer)
                if cur is None or not cur.data[0][cur.valid[0]].any():
                    no_fire.append(e.scene_id)
                    continue
            records += evaluate(
                scene,
                [load_prediction(f) for f in files],
                args.experiment_id,
                current_fire_layer=args.current_fire_layer or None,
                threshold=args.threshold,
            )
        if no_fire:
            log.info("%d test scene(s) excluded: no burning cell at as_of", len(no_fire))
        if no_followers:
            log.info(
                "%d test scene(s) not scored at %g h: the fire has no scene every %g h after",
                len(no_followers),
                args.horizon_h,
                DAY_H,
            )
        if skipped:
            log.warning(
                "%d test scene(s) skipped (a model has no prediction): %s",
                len(skipped),
                skipped[:10],
            )
        out = append_records(records, paths.evaluations / args.experiment_id / "records.jsonl")
        log.info(
            "%d record(s) over %d scene(s) -> %s", len(records), len(entries) - len(skipped), out
        )
        print(format_table(summarize(records)))
    elif args.command == "split":
        samples = [SampleInfo.from_entry(e) for e in read_index(args.index)]
        split = make_split(
            samples,
            SplitStrategy(args.strategy),
            test_groups=args.test_groups,
            test_fraction=args.test_fraction,
            seed=args.seed,
        )
        if args.buffer_km is not None:
            split = apply_buffer(split, args.buffer_km, args.buffer_days)
        elif args.buffer_days is not None:
            parser.error("--buffer-days requires --buffer-km")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(split.to_json(), indent=2))
        log.info(
            "split %s: train %d scenes / %d fires, test %d scenes / %d fires -> %s",
            split.strategy.value,
            len(split.train),
            len({s.fire_id for s in split.train}),
            len(split.test),
            len({s.fire_id for s in split.test}),
            args.out,
        )
    else:
        recs = read_records(paths.evaluations / args.experiment_id / "records.jsonl")
        print(format_table(summarize(recs, by=args.by)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
