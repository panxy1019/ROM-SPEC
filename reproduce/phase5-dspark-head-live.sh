#!/usr/bin/env bash
# Pair the same official DSpark verifier, graphs and defaults across the head/KV probes.
set -euo pipefail
source "$(dirname "$0")/env.sh"
reference=results/raw/P5-R1-dspark-teacher-head-001
basis="$reference/dspark_drafter_basis.pt"
[[ "$(cat "$reference/status")" == passed && -s "$basis" ]]
dev=results/raw/P4-R2-dev-service-panel-001/dev_horizon_panel.json
common=(--overlay external/sglang-v0.5.12-dspark --widths 1 4 16 --horizons 128 --prompt-count 16 --workload "$dev")
for variant in original head context; do
    flags=()
    case "$variant" in
        head) flags=(--phase5-dspark-basis "$basis" --phase5-dspark-head-rank 2048) ;;
        context) flags=(--phase5-dspark-basis "$basis" --phase5-dspark-context-rank 2048) ;;
    esac
    bash reproduce/run.sh gpu "P5-R2-dspark-live-$variant-001" -m phase3.serving_horizon dspark "${common[@]}" "${flags[@]}"
done
