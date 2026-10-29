#!/usr/bin/env bash
# Offline end-to-end smoke test on the committed synthetic fixtures (no network, no keys):
# build-dataset -> split -> train (tiny U-Net) -> predict -> evaluate. Seconds on any node.
# Run locally, or inside a GPU job to check that training reaches CUDA.
#
#   bash scripts/hpc/smoke.sh                 # device auto (cuda > mps > cpu)
#   SMOKE_DEVICE=cpu bash scripts/hpc/smoke.sh
set -euo pipefail
source scripts/hpc/env.sh

OUT="${SMOKE_DIR:-$DATA/smoke}"
rm -rf "$OUT"
mkdir -p "$OUT"
INDEX="$OUT/datasets/synthetic_offline/index.jsonl"

python - <<EOF
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
EOF

python -m wildfire.data --data-dir "$OUT" build-dataset --config configs/example_dataset_offline.yaml
python -m wildfire.evaluation --data-dir "$OUT" split --index "$INDEX" \
    --strategy held_out_fire --test-groups fixture_fire_b --out "$OUT/split.json"

cat > "$OUT/spec.yaml" <<'EOF'
channels:
- {layer: elevation, band: elevation}
- {layer: slope, band: slope}
- {layer: active_fire, band: active_fire}
include_valid_channels: true
fill_value: 0.0
EOF
cat > "$OUT/train.yaml" <<EOF
horizon_h: 24
epochs: 2
patch_size: 32
patches_per_epoch: 8
batch_size: 4
unet_base: 8
unet_depth: 2
val_fire_fraction: 0.0
device: ${SMOKE_DEVICE:-auto}
architecture: unet
EOF
python -m wildfire.modeling --data-dir "$OUT" train --index "$INDEX" --split "$OUT/split.json" \
    --tensor-spec "$OUT/spec.yaml" --config "$OUT/train.yaml" --out "$OUT/runs/unet"

printf 'run_dir: %s\nname: unet_smoke\n' "$OUT/runs/unet" > "$OUT/learned.yaml"
python -m wildfire.modeling --data-dir "$OUT" predict-index --index "$INDEX" --horizon-h 24 \
    --model learned --model-config "$OUT/learned.yaml" \
    --scenes $(python -c "import json,sys; print(' '.join(json.load(open(sys.argv[1]))['test']))" "$OUT/split.json")
python -m wildfire.evaluation --data-dir "$OUT" evaluate-split --index "$INDEX" \
    --split "$OUT/split.json" --models unet_smoke --horizon-h 24 --experiment-id smoke

echo "[smoke] OK: $OUT"
