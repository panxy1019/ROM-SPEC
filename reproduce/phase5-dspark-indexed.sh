#!/usr/bin/env bash
# The small graph buckets use row-indexed shortlist logits and large buckets use the unchanged full head.
set -euo pipefail
source "$(dirname "$0")/env.sh"
raw=results/raw
shortlist="$raw/P5-R3-dspark-shortlist-001"
[[ "$(cat "$shortlist/status")" == passed ]]
bash reproduce/run.sh gpu P5-R3-dspark-indexed-live-001 -m phase3.serving_horizon dspark \
    --overlay external/sglang-v0.5.12-dspark --widths 1 4 16 --horizons 128 --prompt-count 16 \
    --workload "$raw/P4-R2-dev-service-panel-001/dev_horizon_panel.json" \
    --phase5-dspark-shortlist "$shortlist/dspark_shortlist.pt" --phase5-dspark-indexed-shortlist
