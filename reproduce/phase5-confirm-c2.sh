#!/usr/bin/env bash
# Compare the two memory mechanisms at the same physical width on new held-out tasks.
set -euo pipefail
source "$(dirname "$0")/env.sh"
raw=results/raw
target=P5-R2-D20-generate-confirm-001
projected=P5-R4-confirm-C2-projected-001
continuation=P5-R4-D20-C2-shared-late-001
base="$raw/P4-R3-512-capacity-001"
basis="$raw/P4-R1-D1-bank-core-001/basis.pt"

wait_for() {
    local tag=$1 status="$raw/$1/status"
    until [[ -f "$status" ]] && grep -Fxq passed "$status"; do
        if [[ -f "$status" ]] && grep -Eq '^(blocked_|failed_|invalid)' "$status"; then
            printf 'C2 confirmation prerequisite %s ended in %s.\n' "$tag" "$(cat "$status")" >&2
            return 3
        fi
        sleep 20
    done
}
if [[ "${1:-}" == full ]]; then
    fit=P5-R4-full-d20-fit-c2-001
    wait_for "$projected"
    wait_for "$fit"
    wait_for P5-R4-select-independent-001
    bash reproduce/run.sh gpu P5-R4-confirm-full-d20-C2-memory-pair-001 -m phase4.qualify \
        --split confirm --bank "$raw/$projected" --basis "$basis" --candidate C2G \
        --checkpoints "C2G=$raw/$fit/C2G-periodic-best.pt" \
        "C2Local=$raw/$fit/C2Local-periodic-best.pt" --shapes 4x2x6 --batch 32 --ablate-global-memory
    exit
fi

wait_for "$target"
bash reproduce/run.sh gpu "$projected" -m phase4.teacher_bank "$raw/$target/trajectories.jsonl" \
    --basis "$basis" --prompt-history 2048 --token-budget 12288 --batch 16 --shard-prompts 96
wait_for "$continuation"
bash reproduce/run.sh gpu P5-R4-confirm-C2-memory-pair-001 -m phase4.qualify \
    --split confirm --bank "$raw/$projected" --basis "$basis" --candidate C2G \
    --checkpoints "C2G=$raw/$continuation/C2G-periodic-best.pt" \
    "C2Local=$raw/$continuation/C2Local-periodic-best.pt" \
    "C2=$base/C2-periodic-best.pt" "AR3=$base/AR3-periodic-best.pt" --shapes 4x2x6 --batch 32
shared=P5-R4-confirm-target-teachers-001
eagle=P5-R4-confirm-eagle-teacher-001
wait_for "$shared"
wait_for "$eagle"
bash reproduce/run.sh cpu P5-R4-confirm-shared-index-001 -m phase5.shared_data_index \
    --cohort "$target" "$projected" "$shared" "$eagle"
