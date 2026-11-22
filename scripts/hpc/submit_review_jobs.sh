#!/usr/bin/env bash
# Submit the whole review-2026-11-19 experiment chain in one go
# (docs/REVIEW_2026-11-19_JEPA_FUSION.md, "Runbook"). Run from the repo root in a login
# shell (Open OnDemand: Clusters > shell access):
#
#   bash scripts/hpc/submit_review_jobs.sh            # submit
#   DRY_RUN=1 bash scripts/hpc/submit_review_jobs.sh  # print the sbatch commands only
#
# Jobs (GPU = $GPU_PARTITION, one per split so none hits the 6 h limit; all resumable):
#   train_<split>   unet_spread fusion_spread fusion_gated fusion_gated_spread, $SEEDS
#   ca_v2           ours_ca_v2 on every split (fit + test predictions)
#   jepa_<split>    temporal JEPA pretraining + unet/fusion_jepa_temporal, $JEPA_SEEDS
#   evaluate        afterok on all of the above: ensembles + evaluation (cal/ens variants)
#   ablate          afterok on the train jobs: fusion ablations incl. weather
# Afterwards (login node, light): python scripts/make_explore.py
# Course cluster (HPC Cloud Bursting): GPU nodes idle (< low utilisation) for 20 min are shut
# down, so CPU-only work (evaluate, ablate) runs on the CPU partition; every job script has
# #SBATCH --requeue and every step resumes from checkpoints / skips finished runs.
#
# Settings (environment): SEEDS (default "0 1 2 3 4"), JEPA_SEEDS ("0 1 2"), SPLITS
# ("fire year region"), GPU_PARTITION ("g2-standard-12"), JEPA_EXTRA_INDEX (optional extra
# pretraining-only pool; refused by the code if it touches val/test fires or areas).
set -euo pipefail

if [ ! -f pyproject.toml ] || [ ! -d src/wildfire ]; then
    echo "error: run from the repo root (got $PWD)" >&2
    exit 1
fi
if [ ! -f scripts/hpc/site.sh ]; then
    echo "error: scripts/hpc/site.sh missing (cp scripts/hpc/site.example.sh and edit)" >&2
    exit 1
fi
# shellcheck disable=SC1091
source scripts/hpc/site.sh
unset SLURM_GET_USER_ENV  # OOD sessions set it; jobs then get held (docs/HPC_STATUS.md)
if [ -z "${SBATCH_ACCOUNT:-}" ]; then
    echo "error: SBATCH_ACCOUNT empty; set it in scripts/hpc/site.sh (course: csci_ga_2271-2026fa)" >&2
    exit 1
fi

SEEDS="${SEEDS:-0 1 2 3 4}"
JEPA_SEEDS="${JEPA_SEEDS:-0 1 2}"
SPLITS="${SPLITS:-fire year region}"
GPU="${GPU_PARTITION:-g2-standard-12}"
NEW_LEARNED="unet_spread fusion_spread fusion_gated fusion_gated_spread"

# --- pre-flight: fail here, not two hours into a job -------------------------------------
INDEX=data/datasets/ca_all/index.jsonl
[ -f "$INDEX" ] || { echo "error: $INDEX missing (run the merge step first)" >&2; exit 1; }
for s in $SPLITS; do
    [ -f "data/splits/$s.json" ] || { echo "error: data/splits/$s.json missing" >&2; exit 1; }
done
[ -x .venv/bin/python ] || { echo "error: .venv missing (bash scripts/hpc/setup.sh)" >&2; exit 1; }
first_scene=$(.venv/bin/python -c "import json,sys; print(json.loads(open('$INDEX').readline())['scene_dir'])")
if ! grep -q '"fire_progression"' "data/$first_scene/scene.json"; then
    echo "warning: scenes lack the fire_progression layer; ours_ca_v2 runs without its growth" >&2
    echo "         term. Add it first: python -m wildfire.data add-layers (docs/EXPLORE_2026-11.md)" >&2
fi
if [ -n "${JEPA_EXTRA_INDEX:-}" ] && [ ! -f "$JEPA_EXTRA_INDEX" ]; then
    echo "error: JEPA_EXTRA_INDEX=$JEPA_EXTRA_INDEX not found" >&2
    exit 1
fi
mkdir -p data/logs/slurm

submit() {  # name, sbatch args... ; prints the job id
    local name="$1"
    shift
    if [ -n "${DRY_RUN:-}" ]; then
        echo "sbatch $*" >&2
        echo "DRY_$name"
    else
        sbatch --parsable --job-name="wf-$name" "$@"
    fi
}

ids=()
train_ids=()
for s in $SPLITS; do
    j=$(submit "train-$s" --partition="$GPU" \
        --export=ALL,STEPS="train",SEEDS="$SEEDS",SPLITS="$s",WITH="$NEW_LEARNED" \
        scripts/hpc/train.sbatch)
    ids+=("$j")
    train_ids+=("$j")
    echo "train_$s: $j"
done

j=$(submit "ca-v2" --partition="$GPU" \
    --export=ALL,STEPS="spread",SPLITS="$SPLITS",WITH="ours_ca_v2" scripts/hpc/train.sbatch)
ids+=("$j")
echo "ca_v2: $j"

jepa_extra="--jepa-variant temporal${JEPA_EXTRA_INDEX:+ --jepa-extra-index $JEPA_EXTRA_INDEX}"
for s in $SPLITS; do
    j=$(submit "jepa-$s" --partition="$GPU" \
        --export=ALL,STEPS="jepa",SEEDS="$JEPA_SEEDS",SPLITS="$s",EXTRA_ARGS="$jepa_extra" \
        scripts/hpc/train.sbatch)
    ids+=("$j")
    echo "jepa_$s: $j"
done

dep_all=$(IFS=:; echo "${ids[*]}")
dep_train=$(IFS=:; echo "${train_ids[*]}")
j=$(submit "evaluate" --dependency="afterok:$dep_all" \
    --export=ALL,STEPS="ensemble evaluate",SEEDS="$SEEDS",SPLITS="$SPLITS",WITH="$NEW_LEARNED ours_ca_v2",EXTRA_ARGS="--variants cal ens" \
    scripts/hpc/evaluate.sbatch)
echo "evaluate: $j (afterok $dep_all)"
j2=$(submit "ablate" --dependency="afterok:$dep_train" \
    --export=ALL,STEPS="ablate",SEEDS="$SEEDS",SPLITS="$SPLITS",WITH="$NEW_LEARNED",EXTRA_ARGS="--ablate-weather" \
    scripts/hpc/evaluate.sbatch)
echo "ablate: $j2 (afterok $dep_train)"

if [ -z "${DRY_RUN:-}" ]; then
    {
        date -u +"%Y-%m-%dT%H:%MZ review-2026-11-19 chain"
        echo "train/ca/jepa: ${ids[*]}"
        echo "evaluate: $j  ablate: $j2"
    } >> data/logs/review_jobs.txt
    echo "job ids appended to data/logs/review_jobs.txt"
    echo "watch: squeue -u \$USER ; logs: data/logs/slurm/"
fi
