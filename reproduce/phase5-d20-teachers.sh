#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
case "$1" in early|mid1|mid2|mid3|end) part="$1" ;; *) exit 2 ;; esac
if [[ "$part" == early ]]; then
    source_run=P5-R1-D20-generate-early-001
else
    source_run="P5-R2-D20-generate-$part-001"
fi
generate="results/raw/$source_run"
while [[ ! -f "$generate/status" ]] || [[ "$(cat "$generate/status")" != passed ]]; do
    if [[ -f "$generate/status" ]] && grep -Eq 'failed_|blocked_|invalid' "$generate/status"; then
        printf 'Resolve the Native generation slice %s.\n' "$source_run" >&2
        exit 3
    fi
    sleep 15
done
shared="P5-R2-D20-$part-dspark-001"
bash reproduce/run.sh gpu "$shared" -m phase5.teacher_capture "$generate/trajectories.jsonl" \
    --capture-only --train-count 0 --dev-count 0 --context-basis \
    results/raw/P5-R1-dspark-teacher-head-001/target_context_basis.pt --token-budget 12288
model=checkpoints/eagle3_qwen3_8b_ttt7/model.safetensors
while [[ ! -s "$model" ]]; do sleep 15; done
bash reproduce/run.sh gpu "P5-R2-D20-$part-eagle-001" -m phase5.eagle_capture "$generate/trajectories.jsonl" \
    --capture-only --shared "results/raw/$shared" --token-budget 12288
