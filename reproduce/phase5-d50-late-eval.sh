#!/usr/bin/env bash
# Compare encoder/training choices on exact early and late Native prefixes after short-panel selection.
set -euo pipefail
source "$(dirname "$0")/env.sh"
raw=results/raw
panel="$raw/P5-R6-eagle-scaling-panel-001/scaling_development.json"
selected=P5-R6-eagle-scaling-select-001
official=P5-R4-native-official-eagle-select-001

wait_for() {
    local run=$1 status="$raw/$1/status"
    until [[ -f "$status" ]] && grep -Fxq passed "$status"; do
        if [[ -f "$status" ]] && grep -Eq '^(failed_|blocked_|invalid)' "$status"; then
            printf 'Scaling prerequisite %s ended with status %s.\n' "$run" "$(cat "$status")" >&2
            return 3
        fi
        sleep 25
    done
}

run_once() {
    local kind=$1 run=$2
    shift 2
    if [[ -e "$raw/$run" ]]; then
        [[ -f "$raw/$run/status" && $(<"$raw/$run/status") == passed ]]
    else
        bash reproduce/run.sh "$kind" "$run" "$@"
    fi
}

for run in P5-R6-eagle-scaling-panel-001 P5-R6-eagle-d50-pair-q4-001 P5-R6-eagle-d50-pair-q6-001 "$official"; do
    wait_for "$run"
done
run_once cpu "$selected" -m phase5.scaling_panel --select-geometry
winner=$("$python" - "$raw/$selected/selected.json" <<'PY'
import json
import sys

data = json.load(open(sys.argv[1], encoding="utf-8"))["winner"]
flags = data["flags"]
start = flags.index("--phase5-eagle-tree") + 1
print(*flags[start:start + 3])
PY
)
read -r depth lanes cap <<< "$winner"
reference=$("$python" - "$raw/$official/selected.json" <<'PY'
import json
import sys

data = json.load(open(sys.argv[1], encoding="utf-8"))
print(*data["selection"]["official_eagle"]["winner"]["flags"], sep="\n")
PY
)
mapfile -t eagle_flags <<< "$reference"
common=(--overlay external/sglang-v0.5.12-dspark --workload "$panel"
        --prompt-count 64 --widths 1 4 16 --horizons 512)
context="$raw/P5-R1-dspark-teacher-head-001/target_context_basis.pt"
pair=()
for model in native dspark dflash eagle3_official d50_operator d50_learned d20_operator; do
    tag="P5-R6-eagle-scaling-$model-001"
    pair+=("$model=$raw/$tag")
    case "$model" in
        native|dspark|dflash)
            run_once gpu "$tag" -m phase3.serving_horizon "$model" "${common[@]}"
            ;;
        eagle3_official)
            run_once gpu "$tag" -m phase3.serving_horizon eagle3 "${common[@]}" "${eagle_flags[@]}"
            ;;
        *)
            volume=${model%_*}
            arm=${model#*_}
            run_once gpu "$tag" -m phase3.serving_horizon rom "${common[@]}" \
                --phase5-eagle-student "$raw/P5-R6-eagle-fit-$volume-001/$arm-best.pt" \
                --phase5-eagle-basis "$context" --phase5-eagle-tree "$depth" "$lanes" "$cap" --phase5-target-graph
            ;;
    esac
done
run_once cpu P5-R6-eagle-scaling-long-pair-001 -m phase4.horizon_report --candidate d50_operator \
    --scaling-panel "$panel" "${pair[@]}"
