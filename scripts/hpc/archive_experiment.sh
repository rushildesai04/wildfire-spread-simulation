#!/bin/bash
# Archive the split-dependent outputs of a finished experiment before re-splitting a new dataset.
#
#   bash scripts/hpc/archive_experiment.sh 70fires      # -> data/archive/<date>_70fires/
#
# Moves runs, evaluations, splits, JEPA features and split-dependent predictions
# (<model>-<split>__<h>h.*); keeps per-scene outputs that stay valid (scenes, raw cache,
# Prithvi features, persistence and physics predictions). Copies the reports and the index.
set -euo pipefail
cd "$(dirname "$0")/../.."
label=${1:?usage: archive_experiment.sh <label>}
A="data/archive/$(date -u +%F)_${label}"
[ -e "$A" ] && { echo "error: $A already exists" >&2; exit 1; }
mkdir -p "$A/features"

for d in data/runs data/evaluations data/splits; do
    [ -e "$d" ] && mv "$d" "$A/"
done
[ -e data/features/jepa ] && mv data/features/jepa "$A/features/"
[ -e data/datasets/ca_all/index.jsonl ] && cp data/datasets/ca_all/index.jsonl "$A/index_ca_all.jsonl"
for f in docs/RESULTS.md docs/ABLATIONS.md docs/JEPA_PROBE.md; do
    [ -e "$f" ] && cp "$f" "$A/"
done

python3 - "$A" <<'EOF'
import re
import sys
from pathlib import Path

arch = Path(sys.argv[1]) / "predictions"
n = 0
for f in Path("data/predictions").glob("*/*"):
    if re.search(r"-(fire|year|region)__\d+h\.", f.name):
        (arch / f.parent.name).mkdir(parents=True, exist_ok=True)
        f.rename(arch / f.parent.name / f.name)
        n += 1
print(f"moved {n} split-dependent prediction file(s)")
EOF
echo "archived to $A"
