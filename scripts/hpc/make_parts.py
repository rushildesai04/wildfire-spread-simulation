"""Split the experiment dataset configs into one build-dataset config per fire.

    python scripts/hpc/make_parts.py                 # configs/experiment_{ca,west}_20*.yaml
    python scripts/hpc/make_parts.py --configs configs/experiment_ca_2021.yaml

Writes data/logs/parts/ca_partNN.yaml (dataset name ca_partNN, one fire each; the "ca_" prefix
is historical, parts 25+ are fires outside California) so a Slurm
array task can build one fire. Each part has its own index, so tasks never write the same
file; the raw cache publishes files atomically. scripts/run_experiment.py --steps merge
picks the parts up by their ca_part* dataset names.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--configs",
        nargs="+",
        type=Path,
        # California first, so its parts keep their numbers (ca_part00-24) as fires are added.
        default=[
            *sorted((REPO / "configs").glob("experiment_ca_20*.yaml")),
            *sorted((REPO / "configs").glob("experiment_west_20*.yaml")),
        ],
    )
    ap.add_argument("--out", type=Path, default=REPO / "data" / "logs" / "parts")
    args = ap.parse_args()

    fires, templates = [], set()
    for path in args.configs:
        cfg = yaml.safe_load(path.read_text())
        templates.add((path.parent / cfg["template"]).resolve())
        fires.extend(cfg["fires"])
    if len(templates) != 1:
        raise SystemExit(f"configs use different templates: {sorted(map(str, templates))}")
    ids = [f["fire_id"] for f in fires]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate fire_id across configs")

    args.out.mkdir(parents=True, exist_ok=True)
    for old in args.out.glob("ca_part*.yaml"):
        old.unlink()
    template = str(templates.pop())  # absolute: parts live outside configs/
    for i, fire in enumerate(fires):
        part = {"dataset": {"name": f"ca_part{i:02d}"}, "template": template, "fires": [fire]}
        (args.out / f"ca_part{i:02d}.yaml").write_text(yaml.safe_dump(part, sort_keys=False))
    print(f"wrote {len(fires)} part config(s) to {args.out}")
    print(f"submit: sbatch --array=0-{len(fires) - 1}%5 scripts/hpc/download.sbatch")
    return 0


if __name__ == "__main__":
    sys.exit(main())
