#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
raw=results/raw
ifeval="$raw/P5-R5-expanded-ifeval-paired-001"
public="$raw/P5-R5-public-qualification-paired-001"
ifeval_controls="$raw/P5-R5-expanded-ifeval-controls-001"
for directory in "$ifeval" "$public" "$ifeval_controls"; do
    state="$directory/status"
    until [[ -f "$state" ]] && grep -Fxq passed "$state"; do
        if [[ -f "$state" ]] && grep -Eq '^(invalid|failed_|blocked_)' "$state"; then
            printf 'Scoring prerequisite %s finished with %s.\n' "$directory" "$(cat "$state")" >&2
            exit 3
        fi
        sleep 25
    done
done
bash reproduce/run.sh cpu P5-R5-quality-finalists-001 -m phase5.finalist_quality \
    --ifeval "$ifeval/ifeval_paired.json" --public "$public/public_quality_paired.json" \
    --ifeval-controls "$ifeval_controls/ifeval_paired.json"
