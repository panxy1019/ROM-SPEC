#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
raw=results/raw
source="$raw/P5-R2-D20-early-dspark-001"
[[ "$(cat "$source/status")" == passed ]]
bash reproduce/run.sh cpu P5-R3-dspark-shortlist-001 -m phase5.dspark_shortlists
shortlist="$raw/P5-R3-dspark-shortlist-001/dspark_shortlist.pt"
wide="$raw/P5-R1-dspark-teacher-head-001/dspark_drafter_basis.pt"
common=(--overlay external/sglang-v0.5.12-dspark --widths 1 4 16 --horizons 128 --prompt-count 16
        --workload "$raw/P4-R2-dev-service-panel-001/dev_horizon_panel.json" --phase5-dspark-shortlist "$shortlist")
bash reproduce/run.sh gpu P5-R3-dspark-shortlist-live-001 -m phase3.serving_horizon dspark "${common[@]}"
bash reproduce/run.sh gpu P5-R3-dspark-shortlist-pod-live-001 -m phase3.serving_horizon dspark "${common[@]}" \
    --phase5-dspark-basis "$wide" --phase5-dspark-head-rank 2048
