#!/usr/bin/env bash
# All trained candidates use the exact same old dev request order plus their respective full target verifier.
set -euo pipefail
source "$(dirname "$0")/env.sh"
raw=results/raw
dev="$raw/P4-R2-dev-service-panel-001/dev_horizon_panel.json"
basis="$raw/P5-R1-dspark-teacher-head-001/target_context_basis.pt"
overlay=external/sglang-v0.5.12-dspark
common=(--overlay "$overlay" --workload "$dev" --prompt-count 16 --widths 1 4 16 --horizons 128)
wait_for() {
    local status="$raw/$1/status"
    until [[ -f "$status" ]] && grep -Fxq passed "$status"; do
        if [[ -f "$status" ]] && grep -Eq 'failed_|blocked_|invalid' "$status"; then
            printf 'Resolve training dependency %s: %s\n' "$1" "$(cat "$status")" >&2
            exit 3
        fi
        sleep 20
    done
}
case "$1" in
    dspark)
        source=P5-R3-D20-student-dspark-r2048-001
        wait_for "$source"
        best=$("$python" reproduce/phase5-best-student.py "$raw/$source")
        export=P5-R3-dspark-r2048-export-001
        bash reproduce/run.sh cpu "$export" -m phase5.export_dspark "$best" --context-basis "$basis"
        bash reproduce/run.sh gpu P5-R3-dev-dspark-r2048-001 -m phase3.serving_horizon dspark \
            "${common[@]}" --phase5-dspark-student "$raw/$export/model"
        ;;
    eagle|eagle_shifted)
        variant=$1
        if [[ "$variant" == eagle ]]; then
            source=P5-R3-D20-student-eagle-r1024-001
        else
            source=P5-R3-D20-student-eagle-shifted-001
        fi
        wait_for "$source"
        best=$("$python" reproduce/phase5-best-student.py "$raw/$source")
        for shape in 3:1:4 5:1:6 4:2:6; do
            IFS=: read -r d l q <<< "$shape"
            bash reproduce/run.sh gpu "P5-R3-dev-$variant-$d$l$q-001" -m phase3.serving_horizon rom \
                "${common[@]}" --phase5-eagle-student "$best" \
                --phase5-eagle-basis "$basis" --phase5-eagle-tree "$d" "$l" "$q"
        done
        ;;
    c2)
        source=P5-R3-D20-C2-continued-001
        wait_for "$source"
        for arm in C2Local C2G; do
            bash reproduce/run.sh gpu "P5-R3-dev-$arm-001" -m phase3.serving_horizon rom \
                "${common[@]}" --v3-checkpoint "$raw/$source/$arm-periodic-best.pt" --v3-tree 4 2 6
        done
        ;;
    *)
        exit 2
        ;;
esac
