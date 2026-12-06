#!/usr/bin/env bash
# Bring the remaining strongest deployments onto the exact measured H128 input panel.
set -euo pipefail
source "$(dirname "$0")/env.sh"
raw=results/raw

wait_for() {
    local tag=$1 state="$raw/$1/status"
    until [[ -f "$state" ]] && grep -Fxq passed "$state"; do
        if [[ -f "$state" ]] && grep -Eq '^(blocked_|failed_|invalid)' "$state"; then
            printf 'Long-input prerequisite %s ended in %s.\n' "$tag" "$(cat "$state")" >&2
            return 3
        fi
        sleep 25
    done
}

routes=(independent parallel recursive)
controls=(native dspark dflash eagle3 eagle3_official)
for route in "${routes[@]}"; do wait_for "P5-R4-select-$route-001"; done
for arm in dflash eagle3; do
    bash reproduce/phase5-long-controls.sh context "$arm" || true
done
pairs=()
for arm in "${controls[@]}"; do
    tag="P5-R4-context-$arm-001"
    wait_for "$tag"
    pairs+=("$arm=$raw/$tag")
done
for route in "${routes[@]}"; do
    tag="P5-R4-confirm-context-$route-001"
    wait_for "$tag"
    candidate=$("$python" - "$raw/P5-R4-select-$route-001/selected.json" "$route" <<'PY'
import json
import sys

with open(sys.argv[1]) as source:
    print(json.load(source)["selection"][sys.argv[2]]["winner"]["arm"])
PY
)
    bash reproduce/run.sh cpu "P5-R5-context-summary-$route-003" -m phase4.horizon_report \
        --candidate "$candidate" "$candidate=$raw/$tag" "${pairs[@]}"
done
