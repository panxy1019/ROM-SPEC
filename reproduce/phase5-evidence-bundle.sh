#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
while true; do
    items=$("$python" -m phase5.evidence_bundle --required-runs)
    mapfile -t evidence <<< "$items"
    for run in "${evidence[@]}"; do
        status="results/raw/$run/status"
        until [[ -f "$status" ]] && grep -Fxq passed "$status"; do
            if [[ -f "$status" ]] && grep -Eq '^(failed_|blocked_|invalid)' "$status"; then
                printf 'Final evidence prerequisite %s has status %s.\n' "$run" "$(cat "$status")" >&2
                exit 3
            fi
            sleep 25
        done
    done
    # Earlier supervisors can finish after research adds a registered measurement.
    latest=$("$python" -m phase5.evidence_bundle --required-runs)
    if [[ "$latest" == "$items" ]]; then break; fi
done
bash reproduce/run.sh cpu P5-R5-complete-evidence-001 -m phase5.evidence_bundle
