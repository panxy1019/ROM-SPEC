#!/usr/bin/env bash
# Pair both D20 continuations with the original weights and the best timed controls.
set -euo pipefail
source "$(dirname "$0")/env.sh"
raw=results/raw

wait_for() {
    local tag=$1 status="$raw/$1/status"
    until [[ -f "$status" ]] && grep -Fxq passed "$status"; do
        if [[ -f "$status" ]] && grep -Eq '^(failed_|blocked_|invalid)' "$status"; then
            printf 'D20 continuation prerequisite %s ended with status %s.\n' "$tag" "$(cat "$status")" >&2
            return 3
        fi
        sleep 25
    done
}

for width in 4 6; do
    case "$width" in
        4) spec=314; original=P5-R4-full-d20-dev-eagle-graph-001 ;;
        6) spec=426; original=P5-R4-full-d20-dev-eagle-graph-426-001 ;;
    esac
    candidate="P5-R6-eagle-dev-d20-operator-q$width-001"
    learned="P5-R6-eagle-dev-d20-learned-q$width-001"
    report="P5-R6-eagle-d20-pair-q$width-001"
    wait_for "$candidate"
    wait_for "$learned"
    args=("d20_operator=$raw/$candidate" "d20_learned=$raw/$learned" "initial=$raw/$original"
          "matched_official_eagle=$raw/P5-R2-eagle-official-$spec-002"
          "dspark=$raw/P5-R2-dspark-live-original-001" "native=$raw/P5-R1-geometry-native-001")
    if [[ ! -e "$raw/$report" ]]; then
        bash reproduce/run.sh cpu "$report" -m phase4.horizon_report --candidate d20_operator "${args[@]}"
    else
        wait_for "$report"
    fi
done
