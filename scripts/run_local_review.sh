#!/usr/bin/env bash
# Local (laptop) run of the review-2026-11-19 experiments, for when HPC is unavailable.
# Same models and comparisons as scripts/hpc/submit_review_jobs.sh, scaled down:
# splits fire + year, 3 seeds (2 for JEPA), no ELMFIRE/FARSITE (--physics none), only the
# learned models the review contrasts need. Every step is resumable: re-run after a stop.
#
#   bash scripts/run_local_review.sh            # all steps
#   STEPS="evaluate" bash scripts/run_local_review.sh
#
# Prerequisite: the 70-fire datasets built from configs/experiment_{ca,west}_202[01].yaml
#   python -m wildfire.data build-dataset --config configs/experiment_ca_2020.yaml  (etc.)
# Runs under caffeinate so the Mac does not sleep (sleep throttles the network to a trickle).
set -euo pipefail
[ -f pyproject.toml ] || { echo "run from the repo root" >&2; exit 1; }
[ -f .env ] && { set -a; source ./.env; set +a; }
PY=.venv/bin/python
SEEDS="${SEEDS:-0 1 2}"
JEPA_SEEDS="${JEPA_SEEDS:-0 1}"
SPLITS="${SPLITS:-fire year}"
STEPS="${STEPS:-merge split layers predict spread train jepa evaluate ablate report}"
COMMON=(--splits $SPLITS --physics none)
CONTROLS=(unet unet_optical fusion)
NEW=(unet_spread fusion_spread fusion_gated fusion_gated_spread)

run() { echo "=== $*" >&2; caffeinate -ims "$PY" scripts/run_experiment.py "$@"; }

for step in $STEPS; do
    case "$step" in
        merge | split)
            run --steps "$step" "${COMMON[@]}" ;;
        layers)  # fire_progression (needed by ours_ca_v2's growth term and front_logistic_traj)
            caffeinate -ims "$PY" -m wildfire.data --data-dir data add-layers \
                --index data/datasets/ca_all/index.jsonl --config configs/layers_fire_progression.yaml ;;
        predict)
            run --steps predict "${COMMON[@]}" ;;
        spread)
            run --steps spread "${COMMON[@]}" --with-models front_logistic_traj ours_ca_v2 ;;
        train)
            run --steps train "${COMMON[@]}" --seeds $SEEDS --learned "${CONTROLS[@]}" \
                --with-models "${NEW[@]}" ;;
        jepa)  # default JEPA (control) then the temporal variant
            run --steps jepa "${COMMON[@]}" --seeds $JEPA_SEEDS --learned "${CONTROLS[@]}"
            run --steps jepa "${COMMON[@]}" --seeds $JEPA_SEEDS --learned "${CONTROLS[@]}" \
                --jepa-variant temporal ;;
        evaluate)
            run --steps ensemble evaluate "${COMMON[@]}" --seeds $SEEDS --learned "${CONTROLS[@]}" \
                --with-models "${NEW[@]}" front_logistic_traj ours_ca_v2 --variants cal ens ;;
        ablate)
            run --steps ablate "${COMMON[@]}" --seeds $SEEDS --learned "${CONTROLS[@]}" \
                --with-models "${NEW[@]}" --ablate-weather ;;
        report)
            "$PY" scripts/make_explore.py ;;
        *) echo "unknown step $step" >&2; exit 1 ;;
    esac
done
