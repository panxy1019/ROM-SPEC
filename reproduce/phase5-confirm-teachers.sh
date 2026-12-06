#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
raw=results/raw
generate="$raw/P5-R2-D20-generate-confirm-001"
until [[ -f "$generate/status" ]] && grep -Fxq passed "$generate/status"; do
    if [[ -f "$generate/status" ]] && grep -Eq 'failed_|blocked_|invalid' "$generate/status"; then
        printf 'Resolve the independent confirmation trajectories prerequisite.\n' >&2
        exit 3
    fi
    sleep 20
done
source="$generate/trajectories.jsonl"
shared=P5-R4-confirm-target-teachers-001
bash reproduce/run.sh gpu "$shared" -m phase5.teacher_capture "$source" \
    --capture-only --confirm-only --context-basis "$raw/P5-R1-dspark-teacher-head-001/target_context_basis.pt" \
    --token-budget 12288
bash reproduce/run.sh gpu P5-R4-confirm-eagle-teacher-001 -m phase5.eagle_capture "$source" \
    --capture-only --shared "$raw/$shared" --token-budget 12288
