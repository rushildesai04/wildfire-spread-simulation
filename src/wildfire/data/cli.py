"""``python -m wildfire.data`` — ingest scenes and inspect them."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

from wildfire.core.io import load_scene
from wildfire.core.paths import DataPaths
from wildfire.data.config import load_config
from wildfire.data.dataset_builder import build_dataset
from wildfire.data.fire_catalog import dataset_config, query_catalog
from wildfire.data.http import HttpClient
from wildfire.data.pipeline import ingest
from wildfire.logging_setup import configure_logging


def _inspect(scene_dir: Path) -> None:
    scene = load_scene(scene_dir)  # verifies checksums and temporal admissibility
    s = scene.spec
    print(f"scene     {s.scene_id}  fire={s.fire_id}  region={s.region}  ecosystem={s.ecosystem}")
    print(f"as_of     {s.as_of.isoformat()}  horizons_h={list(s.target_horizons_h)}")
    print(f"grid      {s.grid.crs}  {s.grid.width}x{s.grid.height} @ {s.grid.resolution_m:g} m")
    print(f"{'layer':<26}{'role':<8}{'kind':<13}{'valid%':>7}  bands / temporal / flags")
    for layer in scene.layers.values():
        m = layer.meta
        t = m.temporal
        when = t.kind.value
        if t.valid_start:
            when += f" [{t.valid_start:%Y-%m-%dT%H:%M}..{t.valid_end:%Y-%m-%dT%H:%M}]"
        if t.available_at:
            when += f" avail {t.available_at:%Y-%m-%dT%H:%M} ({t.availability_basis.value})"
        bands = ",".join(f"{b.name}[{b.units}]" for b in m.bands)
        print(
            f"{m.name:<26}{m.role.value:<8}{m.value_kind.value:<13}"
            f"{100 * layer.valid.mean():>6.1f}%  {bands}"
        )
        print(f"{'':<54}{when}")
        if m.quality_flags:
            print(f"{'':<54}flags: {', '.join(m.quality_flags)}")
    for name, reason in scene.missing.items():
        print(f"{name:<26}MISSING  {reason}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m wildfire.data")
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("--data-dir", help="data root (default: $WILDFIRE_DATA_DIR or ./data)")
    sub = parser.add_subparsers(dest="command", required=True)
    p_ing = sub.add_parser("ingest", help="build a WildfireScene from a YAML config")
    p_ing.add_argument("--config", required=True, type=Path)
    p_ing.add_argument("--overwrite", action="store_true", help="replace an existing scene dir")
    p_ins = sub.add_parser("inspect", help="validate and summarise a stored scene")
    p_ins.add_argument("scene_dir", type=Path)
    p_ds = sub.add_parser("build-dataset", help="build scenes for fires x reference times")
    p_ds.add_argument("--config", required=True, type=Path)
    p_ds.add_argument(
        "--overwrite", action="store_true", help="rebuild scenes already in the index"
    )
    p_ds.add_argument("--strict", action="store_true", help="stop at the first failed scene")
    p_cat = sub.add_parser(
        "fire-catalog", help="write a dataset config from the NIFC WFIGS catalogue"
    )
    p_cat.add_argument("--state", required=True, help="e.g. US-CA")
    p_cat.add_argument("--year", required=True, type=int)
    p_cat.add_argument("--min-acres", type=float, default=10_000)
    p_cat.add_argument("--box-km", type=float, default=20.0)
    p_cat.add_argument("--start-after-hours", type=float, default=24.0)
    p_cat.add_argument("--step-hours", type=float, default=24.0)
    p_cat.add_argument("--max-days", type=float, default=14.0)
    p_cat.add_argument("--name", required=True, help="dataset name")
    p_cat.add_argument("--template", required=True, help="ingest config path, relative to --out")
    p_cat.add_argument("--out", required=True, type=Path)
    p_add = sub.add_parser(
        "add-layers", help="ingest only the named layers into existing scenes of an index"
    )
    p_add.add_argument("--index", required=True, type=Path)
    p_add.add_argument(
        "--config", required=True, type=Path, help="YAML with `layers:` (as in ingest configs)"
    )
    p_add.add_argument("--layers", nargs="+", help="subset of the config's layers (default: all)")
    p_add.add_argument("--scenes", nargs="+", help="restrict to these scene ids")
    p_add.add_argument("--force", action="store_true", help="replace layers that already exist")
    args = parser.parse_args(argv)

    configure_logging(args.verbose)
    if args.command == "add-layers":
        from wildfire.data.add_layers import add_layers, load_add_layers_config

        rep = add_layers(
            args.index,
            DataPaths.from_env(args.data_dir),
            load_add_layers_config(args.config),
            only=args.layers,
            scenes=args.scenes,
            force=args.force,
        )
        print(
            f"added {rep.added} layer(s), {rep.missing} missing, "
            f"{rep.skipped_existing} already present (not overwritten; --force to replace), "
            f"{len(rep.failed)} scene(s) failed"
        )
        return 1 if rep.failed else 0
    if args.command == "ingest":
        out = ingest(
            load_config(args.config), DataPaths.from_env(args.data_dir), overwrite=args.overwrite
        )
        print(out)
    elif args.command == "fire-catalog":
        client = HttpClient()
        try:
            fires = query_catalog(client, args.state, args.year, args.min_acres)
        finally:
            client.close()
        cfg = dataset_config(
            fires,
            args.name,
            args.template,
            args.box_km,
            args.start_after_hours,
            args.step_hours,
            args.max_days,
            {"state": args.state, "year": args.year, "min_final_acres": args.min_acres},
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(yaml.safe_dump(cfg, sort_keys=False))
        print(f"{len(cfg['fires'])} fire(s) -> {args.out}")
    elif args.command == "build-dataset":
        index = build_dataset(
            args.config,
            DataPaths.from_env(args.data_dir),
            overwrite=args.overwrite,
            strict=args.strict,
        )
        print(index)
    else:
        _inspect(args.scene_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
