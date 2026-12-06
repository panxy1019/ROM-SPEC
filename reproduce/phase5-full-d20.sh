#!/usr/bin/env bash
# Assemble the measured D20 cohort without changing the earlier subset experiments.
set -euo pipefail
source "$(dirname "$0")/env.sh"
raw=results/raw
native=P5-R4-D20-generation-receipt-001
full=P5-R4-full-d20-index-001
context="$raw/P5-R1-dspark-teacher-head-001/target_context_basis.pt"
basis="$raw/P4-R1-D1-bank-core-001/basis.pt"
panel=(--overlay external/sglang-v0.5.12-dspark
       --workload "$raw/P4-R2-dev-service-panel-001/dev_horizon_panel.json"
       --prompt-count 16 --widths 1 4 16 --horizons 128)
parts=(core rest long early mid1 mid2 mid3 end late)
declare -A cohort=(
    [core]="P4-R0-D1-generate-001 P4-R1-D1-bank-core-001 P5-R4-full-d20-core-dspark-001 P5-R4-full-d20-core-eagle-001"
    [rest]="P4-R1-D1-generate-rest-001 P4-R1-D1-bank-rest-001 P5-R4-full-d20-rest-dspark-001 P5-R4-full-d20-rest-eagle-001"
    [long]="P4-R2-D1L-generate-001 P4-R2-D1L-bank-001 P5-R4-full-d20-long-dspark-001 P5-R4-full-d20-long-eagle-001"
    [early]="P5-R1-D20-generate-early-001 P5-R1-D20-projected-early-001 P5-R2-D20-early-dspark-001 P5-R2-D20-early-eagle-001"
    [mid1]="P5-R2-D20-generate-mid1-001 P5-R3-D20-projected-mid1-001 P5-R3-D20-mid1-dspark-002 P5-R3-D20-mid1-eagle-002"
    [mid2]="P5-R2-D20-generate-mid2-001 P5-R4-D20-projected-mid2-001 P5-R3-D20-mid2-dspark-002 P5-R3-D20-mid2-eagle-002"
    [mid3]="P5-R2-D20-generate-mid3-001 P5-R4-full-d20-mid3-projected-001 P5-R3-D20-mid3-dspark-002 P5-R3-D20-mid3-eagle-002"
    [end]="P5-R2-D20-generate-end-001 P5-R4-full-d20-end-projected-001 P5-R3-D20-end-dspark-002 P5-R3-D20-end-eagle-002"
    [late]="P5-R4-D20-late-generate-001 P5-R4-D20-late-projected-001 P5-R4-D20-late-dspark-001 P5-R4-D20-late-eagle-001"
)

wait_for() {
    local tag=$1 status="$raw/$1/status"
    until [[ -f "$status" ]] && grep -Fxq passed "$status"; do
        if [[ -f "$status" ]] && grep -Eq '^(failed_|blocked_|invalid)' "$status"; then
            printf 'Resolve full D20 prerequisite %s with status %s.\n' "$tag" "$(cat "$status")" >&2
            exit 3
        fi
        sleep 25
    done
}

measure() {
    local tag=$1
    shift
    if ! bash reproduce/run.sh gpu "$tag" -m phase3.serving_horizon "$@"; then
        printf 'Development deployment %s ended with status %s.\n' "$tag" "$(cat "$raw/$tag/status")" >&2
        test -f "$raw/$tag/status"
    fi
}

case "$1" in
    data)
        part=$2
        read -r target c2 dspark eagle <<< "${cohort[$part]}"
        wait_for "$target"
        src="$raw/$target/trajectories.jsonl"
        case "$part" in
            core|rest|long)
                bash reproduce/run.sh gpu "$dspark" -m phase5.teacher_capture "$src" --capture-only \
                    --train-count 0 --dev-count 0 --training-extra 2 --token-budget 12288 --context-basis "$context"
                bash reproduce/run.sh gpu "$eagle" -m phase5.eagle_capture "$src" --capture-only \
                    --shared "$raw/$dspark" --token-budget 12288
                ;;
            mid3|end)
                bash reproduce/run.sh gpu "$c2" -m phase4.teacher_bank "$src" --basis "$basis" \
                    --prompt-history 2048 --token-budget 12288 --batch 16 --shard-prompts 96
                ;;
            *) exit 2 ;;
        esac
        ;;
    index)
        wait_for "$native"
        args=()
        for part in "${parts[@]}"; do
            read -r -a names <<< "${cohort[$part]}"
            for tag in "${names[@]}"; do wait_for "$tag"; done
            args+=(--cohort "${names[@]}")
        done
        bash reproduce/run.sh cpu "$full" -m phase5.shared_data_index --native-d20 "$raw/$native" "${args[@]}"
        ;;
    dspark-markov)
        fit=P5-R4-full-d20-fit-dspark-001
        for tag in "$fit" P5-R4-select-parallel-001 P5-R4-confirm-shared-index-001 \
            P5-R4-confirm-full-dspark-operator-acceptance-001 P5-R4-confirm-full-dspark-learned-acceptance-001; do
            wait_for "$tag"
        done
        selected=$("$python" reproduce/phase5-best-student.py "$raw/$fit")
        arm=$(basename "$selected" -best.pt)
        bash reproduce/run.sh gpu P5-R4-confirm-full-dspark-markov-001 -m phase5.markov_attribution \
            "$raw/$fit" --bank "$raw/P5-R4-confirm-target-teachers-001" --split confirm --arm "$arm" --windows 512
        ;;
    c2-chain)
        local_tree=P5-R4-full-d20-dev-c2local-001
        global_tree=P5-R4-full-d20-dev-c2g-001
        chain=P5-R4-full-d20-dev-c2-q6-chain-001
        for tag in "$local_tree" "$global_tree"; do
            state="$raw/$tag/status"
            until [[ -f "$state" ]] && grep -Eq '^(passed|failed_|invalid)' "$state"; do
                sleep 25
            done
        done
        experiment=$("$python" - "$local_tree" "$global_tree" <<'PYTHON'
import sys

from phase4.horizon_report import index
from phase5.select import REFERENCE, RAW, choose

reference, pairs, _ = index(RAW / REFERENCE)
winner = choose("independent", sys.argv[1:], reference, pairs)["winner"]
flags = winner["flags"]
start = flags.index("--v3-tree") + 1
if flags[start:start + 3] != ["4", "2", "6"] or "--phase5-target-graph" not in flags:
    raise ValueError("The frozen C2 reference must use the Q6 tree and target graph")
flags[start:start + 3] = ["5", "1", "6"]
print(winner["run"], winner["family"], *flags, sep="\n")
PYTHON
)
        mapfile -t fields <<< "$experiment"
        tree=${fields[0]}
        measure "$chain" "${fields[1]}" "${panel[@]}" "${fields[@]:2}"
        wait_for "$chain"
        bash reproduce/run.sh cpu P5-R4-full-d20-pair-c2-q6-chain-001 -m phase4.horizon_report \
            --candidate chain "chain=$raw/$chain" "tree=$raw/$tree" \
            "native=$raw/P5-R1-geometry-native-001" "dspark=$raw/P5-R2-dspark-live-original-001"
        ;;
    eagle-geometry)
        fit=P5-R4-full-d20-fit-eagle-001
        q4=P5-R4-full-d20-dev-eagle-graph-001
        chain=P5-R4-full-d20-dev-eagle-graph-516-001
        tree=P5-R4-full-d20-dev-eagle-graph-426-001
        wait_for "$fit"
        selected=$("$python" reproduce/phase5-best-student.py "$raw/$fit")
        for setup in "$chain 5 1 6" "$tree 4 2 6"; do
            read -r tag depth lanes cap <<< "$setup"
            measure "$tag" rom "${panel[@]}" --phase5-eagle-student "$selected" \
                --phase5-eagle-basis "$context" --phase5-eagle-tree "$depth" "$lanes" "$cap" --phase5-target-graph
        done
        for tag in "$chain" "$tree" "$q4"; do wait_for "$tag"; done
        bash reproduce/run.sh cpu P5-R4-full-d20-pair-eagle-graph-geometry-001 -m phase4.horizon_report \
            --candidate tree "tree=$raw/$tree" "chain=$raw/$chain" "q4=$raw/$q4" \
            "native=$raw/P5-R1-geometry-native-001" "dspark=$raw/P5-R2-dspark-live-original-001" \
            "official_eagle=$raw/P5-R2-eagle-official-516-002"
        ;;
    fit)
        route=$2
        wait_for "$full"
        index="$raw/$full/shared_data_index.json"
        c2_banks=()
        dspark_banks=()
        eagle_banks=()
        for part in "${parts[@]}"; do
            read -r _ c2 dspark eagle <<< "${cohort[$part]}"
            c2_banks+=("$raw/$c2")
            dspark_banks+=("$raw/$dspark")
            eagle_banks+=("$raw/$eagle")
        done
        early="$raw/P5-R2-D20-early-dspark-001"
        early_eagle="$raw/P5-R2-D20-early-eagle-001"
        pilot="$raw/P5-R1-dspark-teacher-head-001"
        if [[ "$route" == independent ]]; then
            prior=P5-R4-D20-C2-shared-late-001
            fit=P5-R4-full-d20-fit-c2-001
            wait_for "$prior"
            bash reproduce/run.sh gpu "$fit" -m phase4.fit \
                --bank "${c2_banks[@]}" --dev-bank "${c2_banks[0]}" "${c2_banks[3]}" \
                --train-index "$index" --basis "$basis" --rank 512 --width 384 --layers 2 --heads 6 --kv-heads 2 \
                --local-history 192 --history 1024 --history-chunk 64 --history-summaries 16 --ffn 1536 \
                --shortlist 32768 --batch 96 --micro 24 --lr .00008 --rollout 7 --warm-rollout-updates 90 \
                --late-draw-fraction .45 --late-min-offset 128 --updates 6300 --eval-batch 36 \
                --periodic-prompts 224 --eval-every 700 --retain-best --gradient-graph --arms C2Local C2G \
                --init "C2Local=$raw/$prior/C2Local-periodic-best.pt" "C2G=$raw/$prior/C2G-periodic-best.pt"
            for arm in C2Local C2G; do
                measure "P5-R4-full-d20-dev-${arm,,}-001" rom \
                    "${panel[@]}" --v3-checkpoint "$raw/$fit/$arm-periodic-best.pt" --v3-tree 4 2 6 --phase5-target-graph
            done
            exit 0
        fi
        case "$route" in
            parallel)
                family=dspark
                prior=P5-R3-D20-student-dspark-r2048-001
                extra=(--layers 5)
                ;;
            recursive)
                family=eagle
                prior=P5-R4-D20-eagle-shared-late-001
                extra=(--layers 1 --eagle-shifted --eagle "${eagle_banks[@]}"
                       --dev-eagle "$raw/P5-R1-eagle-teacher-head-001" "$early_eagle")
                ;;
            *) exit 2 ;;
        esac
        wait_for "$prior"
        fit="P5-R4-full-d20-fit-$family-001"
        bash reproduce/run.sh gpu "$fit" -m phase5.fit_student \
            --family "$family" --bank "${dspark_banks[@]}" --dev-bank "$pilot" "$early" \
            --train-index "$index" --train-context-on-cpu "${extra[@]}" \
            --rank 2048 --heads 16 --kv-heads 4 --history 512 --shortlist 32768 \
            --steps 6300 --batch 96 --micro 24 --eval-every 700 --late .45 --lr .00008 --initial-eval \
            --arms operator learned --resume-arm "operator=$raw/$prior/operator-best.pt" \
            --resume-arm "learned=$raw/$prior/learned-best.pt"
        selected=$("$python" reproduce/phase5-best-student.py "$raw/$fit")
        if [[ "$family" == dspark ]]; then
            export=P5-R4-full-d20-export-dspark-001
            bash reproduce/run.sh cpu "$export" -m phase5.export_dspark "$selected" --context-basis "$context"
            for width in 8 4; do
                measure "P5-R4-full-d20-dev-dspark-q$width-001" dspark \
                    "${panel[@]}" --phase5-dspark-student "$raw/$export/model" --phase5-dspark-verify-width "$width"
            done
        else
            eagle_recipe=("${panel[@]}" --phase5-eagle-student "$selected" --phase5-eagle-basis "$context" --phase5-eagle-tree 3 1 4)
            measure P5-R4-full-d20-dev-eagle-eager-001 rom "${eagle_recipe[@]}"
            measure P5-R4-full-d20-dev-eagle-graph-001 rom \
                "${eagle_recipe[@]}" --phase5-target-graph
        fi
        ;;
    *) exit 2 ;;
esac
