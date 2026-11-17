"""Split the experiment dataset configs into one build-dataset config per fire.

    python scripts/hpc/make_parts.py                 # all configs/experiment_*_20XX.yaml
    python scripts/hpc/make_parts.py --configs configs/experiment_ca_2021.yaml

Writes data/logs/parts/ca_partNN.yaml (dataset name ca_partNN, one fire each; the "ca_" prefix
is historical, parts 25+ are fires outside California) so a Slurm array task can build one
fire. Each part carries its own config's ingest template (absolute path), so configs of
different eras (GOES-17/LF2016, GOES-18/LF2022, ...) can be mixed. Each part has its own
index, so tasks never write the same file; the raw cache publishes files atomically.
scripts/run_experiment.py --steps merge picks the parts up by their ca_part* dataset names.

Part numbers must stay stable: build-dataset skips scenes already in a part's own index, so
renumbering would rebuild (and duplicate) fires. Default order: California, then the other
western states (the original 70 fires, ca_part00-69), then the expansion configs by year.
If data/datasets/ca_partNN/index.jsonl already exists for a different fire, this aborts.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

REPO = Path(__file__).resolve().parents[2]


def default_configs(cfg_dir: Path) -> list[Path]:
    # California first, so its parts keep their numbers (ca_part00-24) as fires are added;
    # then the other 2020-2021 western fires (ca_part25-69); then the expansion (2020-2024).
    return [
        *sorted(cfg_dir.glob("experiment_ca_20*.yaml")),
        *sorted(cfg_dir.glob("experiment_west_20*.yaml")),
        *sorted(cfg_dir.glob("experiment_small_20*.yaml")),
        *sorted(cfg_dir.glob("experiment_all_20*.yaml")),
    ]


def build_parts(configs: list[Path]) -> list[dict[str, Any]]:
    """One part config (dataset name, absolute template path, one fire) per fire."""
    parts: list[dict[str, Any]] = []
    for path in configs:
        cfg = yaml.safe_load(path.read_text())
        template = str((path.parent / cfg["template"]).resolve())  # parts live outside configs/
        for fire in cfg["fires"]:
            i = len(parts)
            parts.append(
                {"dataset": {"name": f"ca_part{i:02d}"}, "template": template, "fires": [fire]}
            )
    ids = [p["fires"][0]["fire_id"] for p in parts]
    if len(ids) != len(set(ids)):
        dup = sorted({i for i in ids if ids.count(i) > 1})
        raise SystemExit(f"duplicate fire_id across configs: {dup[:5]}")
    return parts


def check_stable(parts: list[dict[str, Any]], datasets: Path) -> None:
    """Abort if an already-built part index belongs to a different fire (renumbering)."""
    for part in parts:
        index = datasets / part["dataset"]["name"] / "index.jsonl"
        if not index.exists():
            continue
        fires = {json.loads(line)["fire_id"] for line in index.read_text().splitlines() if line}
        want = part["fires"][0]["fire_id"]
        if fires and fires != {want}:
            raise SystemExit(
                f"{index} holds {sorted(fires)}, but the new part is {want}: part numbers "
                "would shift; keep the config order (new configs go last)"
            )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=REPO / "data" / "logs" / "parts")
    ap.add_argument("--datasets", type=Path, default=REPO / "data" / "datasets")
    args = ap.parse_args()

    parts = build_parts(args.configs or default_configs(REPO / "configs"))
    check_stable(parts, args.datasets)
    args.out.mkdir(parents=True, exist_ok=True)
    for old in args.out.glob("ca_part*.yaml"):
        old.unlink()
    for part in parts:
        (args.out / f"{part['dataset']['name']}.yaml").write_text(
            yaml.safe_dump(part, sort_keys=False)
        )
    templates = sorted({p["template"] for p in parts})
    print(f"wrote {len(parts)} part config(s) to {args.out} ({len(templates)} template(s))")
    print(f"submit: sbatch --array=0-{len(parts) - 1}%5 scripts/hpc/download.sbatch")
    return 0


if __name__ == "__main__":
    sys.exit(main())
