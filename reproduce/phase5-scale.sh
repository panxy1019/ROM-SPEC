#!/usr/bin/env bash
# Use disjoint real trajectories and identical label/prefix identities across the three rates of learning.
set -euo pipefail
source "$(dirname "$0")/env.sh"
raw=results/raw
previous="$raw/P5-R1-dspark-teacher-head-001"
previous_eagle="$raw/P5-R1-eagle-teacher-head-001"
early="$raw/P5-R2-D20-early-dspark-001"
early_eagle="$raw/P5-R2-D20-early-eagle-001"
core="$raw/P4-R1-D1-bank-core-001"
used="$raw/P5-R2-C2-memory-early-001"
wait_for() {
    local path="$raw/$1/status"
    until [[ -f "$path" && "$(cat "$path")" == passed ]]; do
        if [[ -f "$path" ]] && grep -Eq 'failed_|blocked_|invalid' "$path"; then
            printf 'Prerequisite %s is %s\n' "$1" "$(cat "$path")" >&2
            return 3
        fi
        sleep 20
    done
}
case "$1" in
    dspark)
        wait_for P5-R2-D20-early-dspark-001
        bash reproduce/run.sh gpu P5-R3-D20-student-dspark-r2048-001 -m phase5.fit_student \
            --family dspark --bank "$previous" "$early" --rank 2048 --layers 5 --heads 16 --kv-heads 4 \
            --arms operator learned --steps 4200 --batch 96 --micro 24 --initial-eval --lr 0.00015 \
            --history 512 --late .45 --eval-every 600 --shortlist 32768
        ;;
    eagle)
        wait_for P5-R2-D20-early-eagle-001
        wait_for P5-R2-eagle-student-r1024-pilot-001
        checkpoint="$raw/P5-R2-eagle-student-r1024-pilot-001"
        bash reproduce/run.sh gpu P5-R3-D20-student-eagle-r1024-001 -m phase5.fit_student \
            --family eagle --bank "$previous" "$early" --eagle "$previous_eagle" "$early_eagle" \
            --layers 1 --rank 1024 --heads 16 --kv-heads 4 --arms pod learned --steps 4500 \
            --batch 104 --micro 26 --initial-eval --lr 0.00015 --history 768 --late .45 --eval-every 750 \
            --resume-arm "pod=$checkpoint/pod-best.pt" --resume-arm "learned=$checkpoint/learned-best.pt"
        ;;
    rom)
        wait_for P5-R2-D20-generate-mid1-001
        projected="$raw/P5-R3-D20-projected-mid1-001"
        bash reproduce/run.sh gpu P5-R3-D20-projected-mid1-001 -m phase4.teacher_bank \
            "$raw/P5-R2-D20-generate-mid1-001/trajectories.jsonl" \
            --basis "$core/basis.pt" --prompt-history 2048 --token-budget 12288 --batch 16 --shard-prompts 96
        bash reproduce/run.sh gpu P5-R3-D20-C2-continued-001 -m phase4.fit \
            --bank "$core" "$raw/P4-R1-D1-bank-rest-001" "$raw/P4-R2-D1L-bank-001" \
            "$raw/P5-R1-D20-projected-early-001" "$projected" --basis "$core/basis.pt" \
            --rank 512 --width 384 --layers 2 --heads 6 --kv-heads 2 --history 1024 --local-history 192 \
            --history-chunk 64 --history-summaries 16 --ffn 1536 --shortlist 32768 --batch 160 --micro 40 \
            --lr 0.00012 --warm-rollout-updates 200 --late-draw-fraction .45 --late-min-offset 128 \
            --updates 4500 --eval-batch 36 --periodic-prompts 224 --eval-every 750 --retain-best \
            --gradient-graph --arms C2Local C2G --init "C2Local=$used/C2Local-periodic-best.pt" "C2G=$used/C2G-periodic-best.pt"
        ;;
    mid1|mid2|mid3|end)
        part=$1
        wait_for "P5-R2-D20-generate-$part-001"
        slice="$raw/P5-R2-D20-generate-$part-001/trajectories.jsonl"
        shared="P5-R3-D20-$part-dspark-002"
        bash reproduce/run.sh gpu "$shared" -m phase5.teacher_capture "$slice" --capture-only --train-count 0 \
            --dev-count 0 --training-extra 2 --token-budget 12288 --context-basis "$previous/target_context_basis.pt"
        wait_for P5-R1-eagle-teacher-head-001
        bash reproduce/run.sh gpu "P5-R3-D20-$part-eagle-002" -m phase5.eagle_capture "$slice" --capture-only \
            --shared "$raw/$shared" --token-budget 12288
        ;;
    *)
        exit 2
        ;;
esac
