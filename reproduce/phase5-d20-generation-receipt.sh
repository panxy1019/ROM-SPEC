#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
raw=results/raw
runs=(P4-R0-D1-generate-001 P4-R1-D1-generate-rest-001 P4-R2-D1L-generate-001 P5-R1-D20-generate-early-001
      P5-R2-D20-generate-mid1-001 P5-R2-D20-generate-mid2-001 P5-R2-D20-generate-mid3-001
      P5-R2-D20-generate-end-001 P5-R2-D20-generate-confirm-001)
late=P5-R4-D20-late-generate-001
for id in "${runs[@]}" "$late"; do
    state="$raw/$id/status"
    until [[ -f "$state" ]] && grep -Fxq passed "$state"; do
        if [[ -f "$state" ]] && grep -Eq '^(blocked_|failed_|invalid)' "$state"; then
            printf 'D20 prerequisite %s has status %s.\n' "$id" "$(cat "$state")" >&2
            exit 3
        fi
        sleep 25
    done
done
bash reproduce/run.sh cpu P5-R4-D20-generation-receipt-001 -m phase5.d20_generation \
    --corpus "$raw/P5-R0-D20-corpus-002/corpus.jsonl" --runs "${runs[@]}" --continuation "$late"
