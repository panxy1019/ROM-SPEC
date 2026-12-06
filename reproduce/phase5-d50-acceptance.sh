#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
raw=results/raw

wait_for() {
    local tag=$1 receipt="$raw/$1/status"
    until [[ -f "$receipt" ]] && grep -Fxq passed "$receipt"; do
        if [[ -f "$receipt" ]] && grep -Eq '^(failed_|blocked_|invalid)' "$receipt"; then
            printf 'The EAGLE replay prerequisite %s ended with status %s.\n' "$tag" "$(cat "$receipt")" >&2
            return 3
        fi
        sleep 25
    done
}

wait_for P5-R4-confirm-shared-index-001
shared="$raw/P5-R4-confirm-target-teachers-001"
eagle="$raw/P5-R4-confirm-eagle-teacher-001"
for volume in d20 d50; do
    fit="P5-R6-eagle-fit-$volume-001"
    wait_for "$fit"
    for arm in operator learned; do
        run="P5-R6-eagle-confirm-$volume-$arm-001"
        if [[ -e "$raw/$run" ]]; then
            wait_for "$run"
        else
            bash reproduce/run.sh gpu "$run" -m phase5.confirm_acceptance \
                --student "$raw/$fit/$arm-best.pt" --shared "$shared" --eagle "$eagle"
        fi
    done
done
bash reproduce/run.sh cpu P5-R6-eagle-scaling-acceptance-001 -m phase5.scaling_acceptance
