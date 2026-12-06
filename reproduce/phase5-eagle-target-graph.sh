#!/usr/bin/env bash
# The checkpoint, Q4 chain, verified prefix and request order match the eager target comparison.
set -euo pipefail
source "$(dirname "$0")/env.sh"
raw=results/raw
fit="$raw/P5-R3-D20-student-eagle-shifted-001"
eager="$raw/P5-R3-dev-eagle_shifted-314-001"
for path in "$fit" "$eager"; do
    until [[ -f "$path/status" ]] && grep -Fxq passed "$path/status"; do
        if [[ -f "$path/status" ]] && grep -Eq '^(failed_|blocked_|invalid)' "$path/status"; then
            printf 'Resolve paired EAGLE prerequisite %s.\n' "$path" >&2
            exit 3
        fi
        sleep 20
    done
done
model=$("$python" reproduce/phase5-best-student.py "$fit")
graph=P5-R4-D20-dev-eagle-targetgraph-001
bash reproduce/run.sh gpu "$graph" -m phase3.serving_horizon rom \
    --overlay external/sglang-v0.5.12-dspark --workload "$raw/P4-R2-dev-service-panel-001/dev_horizon_panel.json" \
    --widths 1 4 16 --horizons 128 --prompt-count 16 --phase5-eagle-student "$model" \
    --phase5-eagle-basis "$raw/P5-R1-dspark-teacher-head-001/target_context_basis.pt" \
    --phase5-eagle-tree 3 1 4 --phase5-target-graph
bash reproduce/run.sh cpu P5-R4-eagle-targetgraph-pair-001 -m phase4.horizon_report \
    --candidate pod_eagle_graph "pod_eagle_graph=$raw/$graph" "pod_eagle_eager=$eager" \
    "native=$raw/P5-R1-geometry-native-001" "dspark=$raw/P5-R2-dspark-live-original-001"
