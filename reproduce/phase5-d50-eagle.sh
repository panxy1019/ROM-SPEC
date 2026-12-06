#!/usr/bin/env bash
# Collect the new teacher cohort and isolate the effect of data volume at fixed continuation cost.
set -euo pipefail
source "$(dirname "$0")/env.sh"
raw=results/raw
corpus="$raw/P5-R6-D50-corpus-001/corpus.jsonl"
base="$raw/P5-R4-full-d20-index-001"
extended="$raw/P5-R6-D50-index-002"
initial="$raw/P5-R4-full-d20-fit-eagle-001"
pilot="$raw/P5-R1-dspark-teacher-head-001"
context="$pilot/target_context_basis.pt"
panel=(--overlay external/sglang-v0.5.12-dspark
       --workload "$raw/P4-R2-dev-service-panel-001/dev_horizon_panel.json"
       --prompt-count 16 --widths 1 4 16 --horizons 128)

require_passed() {
    local path=$1
    [[ -f "$path/status" && $(<"$path/status") == passed ]] || {
        printf 'The required run at %s is incomplete.\n' "$path" >&2
        return 3
    }
}

run_once() {
    local resource=$1 tag=$2
    shift 2
    if [[ -e "$raw/$tag" ]]; then
        require_passed "$raw/$tag"
    else
        bash reproduce/run.sh "$resource" "$tag" "$@"
    fi
}

collect() {
    require_passed "$(dirname "$corpus")"
    require_passed "$base"
    local part start end target parallel recursive
    local cohorts=()
    for ((part=1, start=0; start<30000; part++, start+=2500)); do
        printf -v target 'P5-R6-D50-%02d-target-001' "$part"
        printf -v parallel 'P5-R6-D50-%02d-dspark-001' "$part"
        printf -v recursive 'P5-R6-D50-%02d-eagle-001' "$part"
        end=$((start + 2500))
        run_once gpu "$target" -m phase4.generate "$corpus" \
            --train-from "$start" --train-to "$end" --context-length 9216
        run_once gpu "$parallel" -m phase5.teacher_capture "$raw/$target/trajectories.jsonl" \
            --capture-only --train-count 0 --dev-count 0 --training-extra 2 --token-budget 12288 \
            --context-basis "$context"
        run_once gpu "$recursive" -m phase5.eagle_capture "$raw/$target/trajectories.jsonl" \
            --capture-only --shared "$raw/$parallel" --token-budget 12288
        cohorts+=(--cohort "$target" - "$parallel" "$recursive")
    done
    run_once cpu "$(basename "$extended")" -m phase5.shared_data_index \
        --extend-d20 "$base" --extension-corpus "$corpus" "${cohorts[@]}"
}

fit_and_measure() {
    local volume=$1 index=$2 table dspark eagle arm
    local fit="P5-R6-eagle-fit-$volume-001"
    local dspark_banks=() eagle_banks=()
    require_passed "$index"
    require_passed "$initial"
    table=$("$python" - "$index/shared_data_index.json" <<'PY'
import json
import sys

index = json.load(open(sys.argv[1], encoding="utf-8"))
for cohort in index["cohorts"]:
    runs = cohort["run_ids"]
    print(runs["dspark"], runs["eagle"])
PY
)
    while read -r dspark eagle; do
        dspark_banks+=("$raw/$dspark")
        eagle_banks+=("$raw/$eagle")
    done <<< "$table"
    run_once gpu "$fit" -m phase5.fit_student \
        --family eagle --bank "${dspark_banks[@]}" --eagle "${eagle_banks[@]}" \
        --dev-bank "$pilot" "$raw/P5-R2-D20-early-dspark-001" \
        --dev-eagle "$raw/P5-R1-eagle-teacher-head-001" "$raw/P5-R2-D20-early-eagle-001" \
        --train-index "$index/shared_data_index.json" --train-context-on-cpu --eagle-shifted \
        --rank 2048 --layers 1 --heads 16 --kv-heads 4 --history 512 --shortlist 32768 \
        --steps 6300 --batch 96 --micro 24 --eval-every 700 --late .45 --lr .00008 --initial-eval \
        --seed 85134 --data-seed 80216 --arms operator learned \
        --resume-arm "operator=$initial/operator-best.pt" --resume-arm "learned=$initial/learned-best.pt"
    for arm in operator learned; do
        local geometry depth lanes width
        for geometry in '3 1 4' '4 2 6'; do
            read -r depth lanes width <<< "$geometry"
            run_once gpu "P5-R6-eagle-dev-$volume-$arm-q$width-001" -m phase3.serving_horizon rom "${panel[@]}" \
                --phase5-eagle-student "$raw/$fit/$arm-best.pt" --phase5-eagle-basis "$context" \
                --phase5-eagle-tree "$depth" "$lanes" "$width" --phase5-target-graph
        done
    done
}

pair_development() {
    local width spec initial_deployment
    local deployment_controls=()
    for width in 4 6; do
        deployment_controls=()
        spec=314
        initial_deployment=P5-R4-full-d20-dev-eagle-graph-001
        if [[ "$width" == 6 ]]; then
            spec=426
            initial_deployment=P5-R4-full-d20-dev-eagle-graph-426-001
            deployment_controls+=("official_eagle_chain=$raw/P5-R2-eagle-official-314-002")
        fi
        run_once cpu "P5-R6-eagle-d50-pair-q$width-001" -m phase4.horizon_report --candidate d50_operator \
            "d50_operator=$raw/P5-R6-eagle-dev-d50-operator-q$width-001" \
            "d20_operator=$raw/P5-R6-eagle-dev-d20-operator-q$width-001" \
            "d50_learned=$raw/P5-R6-eagle-dev-d50-learned-q$width-001" \
            "d20_learned=$raw/P5-R6-eagle-dev-d20-learned-q$width-001" \
            "initial=$raw/$initial_deployment" "matched_official_eagle=$raw/P5-R2-eagle-official-$spec-002" \
            "${deployment_controls[@]}" \
            "projected_eagle=$raw/P5-R2-eagle-official-projected-002" \
            "dspark=$raw/P5-R2-dspark-live-original-001" "native=$raw/P5-R1-geometry-native-001"
    done
}

case "${1:-all}" in
    all)
        collect
        fit_and_measure d20 "$base"
        fit_and_measure d50 "$extended"
        pair_development
        ;;
    collect) collect ;;
    d20-control)
        # Give the active confirmation suite the GPU before this training-only control.
        for tag in P5-R4-context-eos-pair-001 P5-R5-context512-summary-independent-001 \
            P5-R5-context512-summary-parallel-001 P5-R5-context512-summary-recursive-001; do
            status="$raw/$tag/status"
            until [[ -f "$status" ]] && grep -Fxq passed "$status"; do
                if [[ -f "$status" ]] && grep -Eq '^(failed_|blocked_|invalid)' "$status"; then
                    printf 'Confirmation prerequisite %s has status %s.\n' "$tag" "$(cat "$status")" >&2
                    exit 3
                fi
                sleep 25
            done
        done
        fit_and_measure d20 "$base"
        ;;
    *) exit 2 ;;
esac
