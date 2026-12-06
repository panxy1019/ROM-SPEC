#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
raw=results/raw
for tag in P5-R1-eagle-teacher-head-001 P5-R2-D20-early-eagle-001; do
    until [[ -f "$raw/$tag/status" ]] && grep -Fxq passed "$raw/$tag/status"; do
        if [[ -f "$raw/$tag/status" ]] && grep -Eq 'failed_|blocked_|invalid' "$raw/$tag/status"; then
            printf 'Resolve the shared teacher prerequisite %s.\n' "$tag" >&2
            exit 3
        fi
        sleep 20
    done
done
bash reproduce/run.sh gpu P5-R3-D20-student-eagle-shifted-001 -m phase5.fit_student \
    --bank "$raw/P5-R1-dspark-teacher-head-001" "$raw/P5-R2-D20-early-dspark-001" \
    --eagle "$raw/P5-R1-eagle-teacher-head-001" "$raw/P5-R2-D20-early-eagle-001" \
    --family eagle --rank 2048 --layers 1 --heads 16 --kv-heads 4 --eagle-shifted \
    --steps 4200 --eval-every 600 --batch 96 --micro 24 --history 512 --late .45 \
    --arms operator learned --initial-eval --lr 0.00015
