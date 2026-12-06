#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"

run=results/raw/P5-R6-eagle-scaling-long-pair-001
until [[ -f "$run/status" ]] && grep -Fxq passed "$run/status"; do
    if [[ -f "$run/status" ]] && grep -Eq '^(failed_|blocked_|invalid)' "$run/status"; then
        printf 'Late EAGLE comparison ended with status %s.\n' "$(cat "$run/status")" >&2
        exit 3
    fi
    sleep 25
done
exec bash reproduce/run.sh cpu P5-R6-eagle-scaling-evidence-001 -m phase5.scaling_evidence
