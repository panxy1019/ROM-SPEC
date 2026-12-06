#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
base=results/raw/P4-R3-512-capacity-001
for arm in C2 AR3; do
    path="results/raw/P5-R1-prefix-$arm-001"
    while [[ ! -f "$path/status" ]] || [[ "$(cat "$path/status")" != passed ]]; do
        if [[ -f "$path/status" ]] && grep -Eq 'failed_|blocked_|invalid' "$path/status"; then
            printf 'Resolve the matching live prefix run %s.\n' "$arm" >&2
            exit 3
        fi
        sleep 15
    done
    bash reproduce/run.sh gpu "P5-R2-prefix-replay-$arm-001" -m phase5.prefix_replay "$path" \
        --checkpoint "$base/$arm-periodic-best.pt"
done
