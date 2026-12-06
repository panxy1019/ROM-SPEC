#!/usr/bin/env bash
# Hold the block7 drafter and Markov recursion fixed. Vary the actual target graph width.
set -euo pipefail
source "$(dirname "$0")/env.sh"
raw=results/raw
panel="$raw/P4-R2-dev-service-panel-001/dev_horizon_panel.json"
model="$raw/P5-R3-dspark-r2048-export-001/model"
common=(--overlay external/sglang-v0.5.12-dspark --workload "$panel" --prompt-count 16
        --widths 1 4 16 --horizons 128 --phase5-dspark-verify-width 4)
case "$1" in
    official)
        bash reproduce/run.sh gpu P5-R3-dspark-official-q4-001 -m phase3.serving_horizon dspark "${common[@]}"
        ;;
    student)
        bash reproduce/run.sh gpu P5-R3-dev-dspark-r2048-q4-001 -m phase3.serving_horizon dspark \
            "${common[@]}" --phase5-dspark-student "$model"
        ;;
    *)
        exit 2
        ;;
esac
