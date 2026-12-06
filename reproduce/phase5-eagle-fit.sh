#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
teacher=results/raw/P5-R1-eagle-teacher-head-001
while [[ ! -f "$teacher/status" ]] || [[ "$(cat "$teacher/status")" != passed ]]; do
    if [[ -f "$teacher/status" ]] && grep -Eq 'failed_|blocked_|invalid' "$teacher/status"; then
        printf 'Resolve the official EAGLE teacher data first.\n' >&2
        exit 3
    fi
    sleep 15
done
bash reproduce/run.sh gpu P5-R2-eagle-student-r1024-pilot-001 -m phase5.fit_student --family eagle \
    --layers 1 --rank 1024 --heads 16 --kv-heads 4 --arms pod learned --micro 26 --steps 1400
bash reproduce/run.sh gpu P5-R2-eagle-student-r512-pilot-001 -m phase5.fit_student --family eagle \
    --layers 1 --rank 512 --heads 8 --kv-heads 2 --arms pod --micro 26 --steps 1400
