#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source reproduce/env.sh
model=checkpoints/eagle3_qwen3_8b_ttt7
shared=results/raw/P5-R1-dspark-teacher-head-001
while [[ ! -f "$model/model.safetensors" || ! -f "$shared/status" ]] || [[ "$(cat "$shared/status")" != passed ]]; do
    if [[ -f "$shared/status" ]] && grep -Eq 'failed_|blocked_|invalid' "$shared/status"; then
        printf 'The shared DSpark trajectory cohort needs attention.\n' >&2
        exit 1
    fi
    sleep 15
done
bash reproduce/run.sh gpu P5-R1-eagle-teacher-head-001 -m phase5.eagle_capture
