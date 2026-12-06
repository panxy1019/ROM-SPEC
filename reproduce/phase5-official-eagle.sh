#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
archive=results/raw/P5-R2-eagle-official-package-001
panel=results/raw/P4-R2-dev-service-panel-001/dev_horizon_panel.json
for shape in 3:1:4 5:1:6 4:2:6; do
    IFS=: read -r depth lanes cap <<< "$shape"
    id="P5-R2-eagle-official-$depth$lanes$cap-001"
    state="results/raw/$id/status"
    if [[ -f "$state" ]]; then
        [[ "$(cat "$state")" == passed ]] || exit 3
        continue
    fi
    bash reproduce/run.sh gpu "$id" -m phase3.serving_horizon eagle3 \
        --overlay external/sglang-v0.5.12-dspark --widths 1 4 16 --horizons 128 \
        --workload "$panel" --prompt-count 16 --phase5-eagle-official "$archive/model" \
        --phase5-official-eagle-tree "$depth" "$lanes" "$cap"
done
