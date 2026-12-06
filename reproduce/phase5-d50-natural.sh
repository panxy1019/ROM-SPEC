#!/usr/bin/env bash
# Measure whether the controlled EAGLE scaling result transfers to real continuous batching.
set -euo pipefail
source "$(dirname "$0")/env.sh"
raw=results/raw
panel=P5-R7-dspark-recent-natural-panel-001
selected=P5-R6-eagle-scaling-select-001

wait_for() {
    local tag=$1 status="$raw/$1/status"
    until [[ -f "$status" ]] && grep -Fxq passed "$status"; do
        if [[ -f "$status" ]] && grep -Eq '^(failed_|blocked_|invalid)' "$status"; then
            printf 'Natural-service prerequisite %s ended with status %s.\n' "$tag" "$(cat "$status")" >&2
            return 3
        fi
        sleep 25
    done
}

wait_for "$panel"
wait_for P5-R7-recent-natural-pair-001
wait_for "$selected"
geometry=$("$python" - "$raw/$selected/selected.json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as stream:
    flags = json.load(stream)["winner"]["flags"]
start = flags.index("--phase5-eagle-tree") + 1
print(*map(int, flags[start:start + 3]))
PY
)
read -r depth lanes cap <<< "$geometry"
context="$raw/P5-R1-dspark-teacher-head-001/target_context_basis.pt"
for key in d20_operator d50_learned d50_operator; do
    volume=${key%_*}
    arm=${key#*_}
    fit="P5-R6-eagle-fit-$volume-001"
    run="P5-R6-eagle-natural-$key-001"
    wait_for "$fit"
    if [[ -e "$raw/$run" ]]; then
        wait_for "$run"
    else
        bash reproduce/run.sh gpu "$run" -m phase3.serve_compare run pod_eagle \
            --protocol natural --traces "$raw/$panel/recent_natural_arrivals.json" \
            --phase5-eagle-student "$raw/$fit/$arm-best.pt" --phase5-eagle-basis "$context" \
            --phase5-eagle-tree "$depth" "$lanes" "$cap" --phase5-target-graph
    fi
done
run=P5-R6-eagle-natural-pair-001
if [[ -e "$raw/$run" ]]; then
    wait_for "$run"
else
    bash reproduce/run.sh cpu "$run" -m phase5.scaling_natural
fi
