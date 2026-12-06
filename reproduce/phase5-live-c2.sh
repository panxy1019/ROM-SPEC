#!/usr/bin/env bash
set -euo pipefail
fitted=results/raw/P5-R2-C2-memory-early-001
[[ "$(cat "$fitted/status")" == passed ]]
for arm in C2Local C2G; do
    id="P5-R2-live-$arm-001"
    state="results/raw/$id/status"
    if [[ -f "$state" ]]; then
        [[ "$(cat "$state")" == passed ]] || exit 3
        continue
    fi
    bash reproduce/run.sh gpu "$id" -m phase3.serving_horizon rom \
        --overlay external/sglang-v0.5.12-dspark --widths 1 4 16 --horizons 128 \
        --workload results/raw/P4-R2-dev-service-panel-001/dev_horizon_panel.json --prompt-count 16 \
        --v3-checkpoint "$fitted/$arm-periodic-best.pt" --v3-tree 4 2 6
done
