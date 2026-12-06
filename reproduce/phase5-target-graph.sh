#!/usr/bin/env bash
# Same C2 Local weights and workload as the original verified eager development arm.
set -euo pipefail
source "$(dirname "$0")/env.sh"
raw=results/raw
bash reproduce/run.sh gpu P5-R3-dev-C2-targetgraph-001 -m phase3.serving_horizon rom \
    --overlay external/sglang-v0.5.12-dspark --widths 1 4 16 --horizons 128 \
    --workload "$raw/P4-R2-dev-service-panel-001/dev_horizon_panel.json" --prompt-count 16 \
    --v3-checkpoint "$raw/P5-R2-C2-memory-early-001/C2Local-periodic-best.pt" \
    --v3-tree 4 2 6 --phase5-target-graph
bash reproduce/run.sh cpu P5-R3-C2-targetgraph-pair-001 -m phase4.horizon_report \
    --candidate c2_targetgraph "c2_targetgraph=$raw/P5-R3-dev-C2-targetgraph-001" \
    "native=$raw/P5-R1-geometry-native-001" "c2_eager_target=$raw/P5-R2-live-C2Local-001" \
    "dspark=$raw/P5-R2-dspark-live-original-001"
