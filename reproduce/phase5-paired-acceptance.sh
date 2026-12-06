#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
raw=results/raw
branch=$1
effect=initialization
left_arm=operator
right_arm=learned
left_report=P5-R4-confirm-$branch-operator-acceptance-001
right_report=P5-R4-confirm-$branch-learned-acceptance-001
case "$branch" in
    dspark) left_fit=P5-R3-D20-student-dspark-r2048-001 ;;
    full-dspark) left_fit=P5-R4-full-d20-fit-dspark-001 ;;
    full-eagle) left_fit=P5-R4-full-d20-fit-eagle-001 ;;
    eagle_shifted) left_fit=P5-R3-D20-student-eagle-shifted-001 ;;
    late-eagle) left_fit=P5-R4-D20-eagle-shared-late-001 ;;
    late-dspark)
        effect=latent-direction
        left_fit=P5-R4-D20-dspark-joint-001
        right_fit=P5-R4-D20-dspark-token-001
        left_report=P5-R4-confirm-late-dspark-joint-acceptance-001
        right_report=P5-R4-confirm-late-dspark-token-acceptance-001
        ;;
    *) printf 'Unknown paired acceptance contrast %s.\n' "$branch" >&2; exit 2 ;;
esac
prerequisites=("$left_report" "$right_report")
if [[ "$branch" == full-dspark ]]; then prerequisites+=(P5-R4-confirm-full-dspark-markov-001); fi
for name in "${prerequisites[@]}"; do
    status="$raw/$name/status"
    until [[ -f "$status" ]] && grep -Fxq passed "$status"; do
        if [[ -f "$status" ]] && grep -Eq '^(failed_|blocked_|invalid)' "$status"; then
            printf 'Acceptance prerequisite %s has status %s.\n' "$name" "$(cat "$status")" >&2
            exit 3
        fi
        sleep 25
    done
done
if [[ "$effect" == latent-direction ]]; then
    shopt -s nullglob
    checkpoints=("$raw/$left_fit"/*-best.pt)
    (( ${#checkpoints[@]} == 1 ))
    left_arm=$(basename "${checkpoints[0]}" -best.pt)
    right_arm=$left_arm
fi
bash reproduce/run.sh cpu "P5-R4-paired-$branch-acceptance-001" -m phase5.compare_acceptance --effect "$effect" \
    --candidate "$raw/$left_report/confirm_acceptance.json" "$raw/$left_fit/student_fit.json" "$left_arm" \
    --reference "$raw/$right_report/confirm_acceptance.json" "$raw/${right_fit:-$left_fit}/student_fit.json" "$right_arm"
