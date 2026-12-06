#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
raw=results/raw
model="$raw/P5-R2-eagle-official-package-001/model"
panel="$raw/P4-R2-dev-service-panel-001/dev_horizon_panel.json"
common=(--overlay external/sglang-v0.5.12-dspark --widths 1 4 16 --horizons 128 --workload "$panel"
        --prompt-count 16 --phase5-eagle-official "$model")
if [[ "$1" == projected ]]; then
    bash reproduce/run.sh gpu P5-R2-eagle-official-projected-002 -m phase3.serving_horizon eagle3 "${common[@]}" \
        --phase5-official-eagle-head-rank 2048 \
        --phase5-official-eagle-head-basis "$raw/P5-R1-eagle-teacher-head-001/eagle_drafter_basis.pt"
else
    for shape in 3:1:4 5:1:6 4:2:6; do
        IFS=: read -r d l q <<< "$shape"
        bash reproduce/run.sh gpu "P5-R2-eagle-official-$d$l$q-002" -m phase3.serving_horizon eagle3 \
            "${common[@]}" --phase5-official-eagle-tree "$d" "$l" "$q"
    done
fi
