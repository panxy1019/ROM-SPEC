#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
raw=results/raw
branch=$1
wait_for() {
    local status="$raw/$1/status"
    until [[ -f "$status" ]] && grep -Fxq passed "$status"; do
        if [[ -f "$status" ]] && grep -Eq 'failed_|blocked_|invalid' "$status"; then
            printf 'Failed independent acceptance prerequisite %s.\n' "$1" >&2
            exit 3
        fi
        sleep 25
    done
}

case "$branch" in
    dspark)
        arm=P5-R3-D20-student-dspark-r2048-001
        eagle=()
        ;;
    full-dspark)
        wait_for P5-R4-select-parallel-001
        arm=P5-R4-full-d20-fit-dspark-001
        eagle=()
        ;;
    full-eagle)
        wait_for P5-R4-select-recursive-001
        arm=P5-R4-full-d20-fit-eagle-001
        eagle=(--eagle "$raw/P5-R4-confirm-eagle-teacher-001")
        ;;
    late-dspark-token)
        arm=P5-R4-D20-dspark-token-001
        eagle=()
        ;;
    late-dspark-joint)
        arm=P5-R4-D20-dspark-joint-001
        eagle=()
        ;;
    eagle|eagle_shifted|late-eagle)
        case "$branch" in
            eagle) arm=P5-R3-D20-student-eagle-r1024-001 ;;
            eagle_shifted) arm=P5-R3-D20-student-eagle-shifted-001 ;;
            late-eagle) arm=P5-R4-D20-eagle-shared-late-001 ;;
        esac
        eagle=(--eagle "$raw/P5-R4-confirm-eagle-teacher-001")
        ;;
    *)
        printf 'Unknown independent acceptance branch %s.\n' "$branch" >&2
        exit 2
        ;;
esac
wait_for P5-R4-confirm-target-teachers-001
if (( ${#eagle[@]} )); then
    wait_for P5-R4-confirm-eagle-teacher-001
fi
wait_for "$arm"
shopt -s nullglob
checkpoints=("$raw/$arm"/*-best.pt)
if (( ${#checkpoints[@]} == 0 )); then
    printf 'Missing selected checkpoints for passed run %s.\n' "$arm" >&2
    exit 4
fi
if [[ "$branch" == late-dspark-* ]] && (( ${#checkpoints[@]} != 1 )); then
    printf 'Expected one matched continuation in %s.\n' "$arm" >&2
    exit 4
fi
for method in "${checkpoints[@]}"; do
    name="$(basename "$method" -best.pt)"
    endpoint="$branch-$name"
    if [[ "$branch" == late-dspark-* ]]; then
        endpoint="$branch"
    fi
    bash reproduce/run.sh gpu "P5-R4-confirm-$endpoint-acceptance-001" -m phase5.confirm_acceptance \
        --student "$method" --shared "$raw/P5-R4-confirm-target-teachers-001" "${eagle[@]}"
done
