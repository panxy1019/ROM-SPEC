#!/usr/bin/env bash
# Isolate one auxiliary teacher-state loss at equal initialization, architecture, data and updates.
set -euo pipefail
source "$(dirname "$0")/env.sh"
raw=results/raw
wait_for() {
    local file="$raw/$1/status"
    until [[ -f "$file" ]] && grep -Fxq passed "$file"; do
        if [[ -f "$file" ]] && grep -Eq 'failed_|blocked_|invalid' "$file"; then
            printf 'Resolve the larger shared archive dependency %s.\n' "$1" >&2
            exit 3
        fi
        sleep 25
    done
}
for dependency in P5-R3-D20-student-dspark-r2048-001 P5-R3-D20-mid1-dspark-002 \
                  P5-R3-D20-mid2-dspark-002 P5-R4-D20-late-dspark-001 P5-R4-shared-late-index-001; do
    wait_for "$dependency"
done
warm=$("$python" reproduce/phase5-best-student.py "$raw/P5-R3-D20-student-dspark-r2048-001")
arm="$(basename "$warm" -best.pt)"
common=(--family dspark --bank "$raw/P5-R3-D20-mid1-dspark-002" "$raw/P5-R3-D20-mid2-dspark-002"
        "$raw/P5-R4-D20-late-dspark-001"
        --train-index "$raw/P5-R4-shared-late-index-001/shared_data_index.json"
        --dev-bank "$raw/P5-R1-dspark-teacher-head-001" "$raw/P5-R2-D20-early-dspark-001"
        --rank 2048 --layers 5 --heads 16 --kv-heads 4 --arms "$arm" --steps 2100 --batch 96 --micro 24
        --history 512 --late .45 --eval-every 350 --lr 0.0001 --initial-eval --resume-arm "$arm=$warm")
for loss in token joint; do
    strength=0.
    if [[ "$loss" == joint ]]; then strength=.12; fi
    bash reproduce/run.sh gpu "P5-R4-D20-dspark-$loss-001" -m phase5.fit_student \
        "${common[@]}" --latent-direction-weight "$strength"
done
best=$("$python" reproduce/phase5-best-student.py "$raw/P5-R4-D20-dspark-token-001" "$raw/P5-R4-D20-dspark-joint-001")
bash reproduce/run.sh cpu P5-R4-D20-dspark-joint-export-001 -m phase5.export_dspark "$best" \
    --context-basis "$raw/P5-R1-dspark-teacher-head-001/target_context_basis.pt"
bash reproduce/run.sh gpu P5-R4-D20-dspark-continuation-dev-001 -m phase3.serving_horizon dspark \
    --overlay external/sglang-v0.5.12-dspark --phase5-dspark-student \
    "$raw/P5-R4-D20-dspark-joint-export-001/model" \
    --workload "$raw/P4-R2-dev-service-panel-001/dev_horizon_panel.json" --prompt-count 16 --horizons 128 --widths 1 4 16
