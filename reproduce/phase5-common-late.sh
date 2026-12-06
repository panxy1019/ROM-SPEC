#!/usr/bin/env bash
# Extend both compact models on the same observed late histories that feed the parallel student.
set -euo pipefail
source "$(dirname "$0")/env.sh"
raw=results/raw
mid1=P5-R2-D20-generate-mid1-001
mid2=P5-R2-D20-generate-mid2-001
generation=P5-R4-D20-late-generate-001
c2=(P5-R3-D20-projected-mid1-001 P5-R4-D20-projected-mid2-001 P5-R4-D20-late-projected-001)
dspark=(P5-R3-D20-mid1-dspark-002 P5-R3-D20-mid2-dspark-002 P5-R4-D20-late-dspark-001)
eagle=(P5-R3-D20-mid1-eagle-002 P5-R3-D20-mid2-eagle-002 P5-R4-D20-late-eagle-001)
core="$raw/P4-R1-D1-bank-core-001"
previous="$raw/P5-R1-dspark-teacher-head-001"
early="$raw/P5-R2-D20-early-dspark-001"
index=P5-R4-shared-late-index-001
panel="$raw/P4-R2-dev-service-panel-001/dev_horizon_panel.json"
common=(--overlay external/sglang-v0.5.12-dspark --workload "$panel" --widths 1 4 16 --horizons 128 --prompt-count 16)

wait_for() {
    local tag=$1 path="$raw/$1/status"
    until [[ -f "$path" ]] && grep -Fxq passed "$path"; do
        if [[ -f "$path" ]] && grep -Eq '^(failed_|blocked_|invalid)' "$path"; then
            printf 'Resolve dependency %s with status %s.\n' "$tag" "$(cat "$path")" >&2
            return 3
        fi
        sleep 25
    done
}

case "$1" in
    project)
        wait_for "$mid2"
        bash reproduce/run.sh gpu "${c2[1]}" -m phase4.teacher_bank "$raw/$mid2/trajectories.jsonl" \
            --basis "$core/basis.pt" --prompt-history 2048 --token-budget 12288 --batch 16 --shard-prompts 96
        ;;
    index)
        for tag in "${c2[@]}" "${dspark[@]}" "${eagle[@]}"; do wait_for "$tag"; done
        bash reproduce/run.sh cpu "$index" -m phase5.shared_data_index \
            --cohort P5-R1-D20-generate-early-001 P5-R1-D20-projected-early-001 P5-R2-D20-early-dspark-001 P5-R2-D20-early-eagle-001 \
            --cohort "$mid1" "${c2[0]}" "${dspark[0]}" "${eagle[0]}" \
            --cohort "$mid2" "${c2[1]}" "${dspark[1]}" "${eagle[1]}" \
            --cohort "$generation" "${c2[2]}" "${dspark[2]}" "${eagle[2]}"
        ;;
    c2)
        prior=P5-R3-D20-C2-continued-001
        result=P5-R4-D20-C2-shared-late-001
        wait_for "$index"
        wait_for "$prior"
        bash reproduce/run.sh gpu "$result" -m phase4.fit \
            --bank "$raw/${c2[0]}" "$raw/${c2[1]}" "$raw/${c2[2]}" \
            --dev-bank "$core" "$raw/P5-R1-D20-projected-early-001" \
            --train-index "$raw/$index/shared_data_index.json" --basis "$core/basis.pt" \
            --rank 512 --width 384 --layers 2 --heads 6 --kv-heads 2 --local-history 192 --history 1024 \
            --history-chunk 64 --history-summaries 16 --ffn 1536 --shortlist 32768 --batch 96 --micro 24 \
            --lr .00008 --rollout 7 --warm-rollout-updates 90 --late-draw-fraction .45 --late-min-offset 128 \
            --updates 2100 --eval-batch 36 --periodic-prompts 224 --eval-every 350 --retain-best --gradient-graph \
            --arms C2Local C2G --init "C2Local=$raw/$prior/C2Local-periodic-best.pt" "C2G=$raw/$prior/C2G-periodic-best.pt"
        for arm in C2Local C2G; do
            bash reproduce/run.sh gpu "P5-R4-D20-dev-shared-late-$arm-001" -m phase3.serving_horizon rom \
                "${common[@]}" --v3-checkpoint "$raw/$result/$arm-periodic-best.pt" --v3-tree 4 2 6
        done
        ;;
    eagle)
        prior=P5-R3-D20-student-eagle-shifted-001
        result=P5-R4-D20-eagle-shared-late-001
        wait_for "$index"
        wait_for "$prior"
        bash reproduce/run.sh gpu "$result" -m phase5.fit_student \
            --family eagle --eagle-shifted --rank 2048 --layers 1 --heads 16 --kv-heads 4 --history 512 \
            --bank "$raw/${dspark[0]}" "$raw/${dspark[1]}" "$raw/${dspark[2]}" \
            --eagle "$raw/${eagle[0]}" "$raw/${eagle[1]}" "$raw/${eagle[2]}" \
            --train-index "$raw/$index/shared_data_index.json" --dev-bank "$previous" "$early" \
            --dev-eagle "$raw/P5-R1-eagle-teacher-head-001" "$raw/P5-R2-D20-early-eagle-001" \
            --arms operator learned --steps 2100 --batch 96 --micro 24 --initial-eval --lr .0001 \
            --late .45 --eval-every 350 --shortlist 32768 \
            --resume-arm "operator=$raw/$prior/operator-best.pt" --resume-arm "learned=$raw/$prior/learned-best.pt"
        selected=$("$python" reproduce/phase5-best-student.py "$raw/$result")
        for shape in 3:1:4 5:1:6; do
            IFS=: read -r depth lanes width <<< "$shape"
            bash reproduce/run.sh gpu "P5-R4-D20-dev-shared-late-eagle-$depth$lanes$width-001" \
                -m phase3.serving_horizon rom "${common[@]}" --phase5-eagle-student "$selected" \
                --phase5-eagle-basis "$previous/target_context_basis.pt" --phase5-eagle-tree "$depth" "$lanes" "$width"
        done
        ;;
    *)
        exit 2
        ;;
esac
