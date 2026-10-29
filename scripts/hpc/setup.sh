#!/usr/bin/env bash
# One-time setup on the cluster, from the repo root (login node or an interactive CPU job;
# needs internet):
#   1. installs uv if missing, creates .venv with the dev + learn extras (exact uv.lock)
#   2. runs the offline test suite
#   3. downloads the pinned Prithvi-EO weights into data/models/hf (GPU jobs run offline)
#   4. writes the per-fire download configs (data/logs/parts/) and the Slurm log dir
#
#   bash scripts/hpc/setup.sh
set -euo pipefail
source scripts/hpc/env.sh

if ! command -v uv >/dev/null 2>&1; then
    echo "[setup] installing uv into ~/.local/bin (https://docs.astral.sh/uv/)"
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi

echo "[setup] uv sync"
uv sync --extra dev --extra learn
# shellcheck disable=SC1091
source .venv/bin/activate

echo "[setup] offline tests"
pytest -q

echo "[setup] Prithvi weights"
python - <<'EOF'
from pathlib import Path
from wildfire.modeling.learned.prithvi import default_weights_path
print(default_weights_path(Path("data/models/hf")))
EOF

mkdir -p data/logs/slurm
python scripts/hpc/make_parts.py

if [ -z "${FIRMS_MAP_KEY:-}" ] || [ -z "${LANDFIRE_EMAIL:-}" ]; then
    echo "[setup] WARNING: FIRMS_MAP_KEY and/or LANDFIRE_EMAIL unset in .env;" \
         "scenes will be built without targets/fuels. Fill .env before downloading." >&2
fi
echo "[setup] done"
