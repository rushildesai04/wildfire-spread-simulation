"""Summarise ca_part* dataset builds: scenes ok / failed per part, parts never started.

    python scripts/hpc/check_dataset.py            # exit 1 if any part is missing or failed

Failed scenes are retried by re-running the same array task (build-dataset reuses only
scenes recorded ok).
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from wildfire.core.dataset import read_index  # noqa: E402


def main() -> int:
    data = REPO / "data"
    parts = sorted((data / "logs" / "parts").glob("ca_part*.yaml"))
    if not parts:
        print("no part configs; run scripts/hpc/make_parts.py first")
        return 1
    bad = 0
    errors: Counter[str] = Counter()
    for cfg in parts:
        index = data / "datasets" / cfg.stem / "index.jsonl"
        if not index.exists():
            print(f"{cfg.stem}: not started")
            bad += 1
            continue
        entries = read_index(index, only_ok=False)
        ok = sum(e.status == "ok" for e in entries)
        failed = [e for e in entries if e.status != "ok"]
        task = int(cfg.stem.removeprefix("ca_part"))
        print(f"{cfg.stem} (array task {task}): {ok} ok, {len(failed)} failed")
        for e in failed:
            errors[(e.error or "").split(":")[0]] += 1
        bad += bool(failed)
    if errors:
        print("failure types:", dict(errors))
    print("all parts complete" if not bad else f"{bad} part(s) incomplete")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
