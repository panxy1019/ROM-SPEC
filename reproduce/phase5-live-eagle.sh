#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
runs=(results/raw/P5-R2-eagle-student-r1024-pilot-001 results/raw/P5-R2-eagle-student-r512-pilot-001)
for path in "${runs[@]}"; do
    while [[ ! -f "$path/status" ]] || [[ "$(cat "$path/status")" != passed ]]; do
        if [[ -f "$path/status" ]] && grep -Eq 'failed_|blocked_|invalid' "$path/status"; then
            printf 'Resolve the recursive pilot prerequisite %s.\n' "$path" >&2
            exit 3
        fi
        sleep 15
    done
done
checkpoint=$("$python" - "${runs[@]}" <<'PY'
import json
from pathlib import Path
import sys

def candidates(path):
    data=json.loads((path/"student_fit.json").read_text())
    for arm,values in data["arms"].items():
        entry=next(x["eval"] for x in values["curves"] if x["step"]==values["best_step"])
        yield .4*entry["all"]["A"]+.6*entry.get("late_128",entry["all"])["A"], path/f"{arm}-best.pt"

print(max((row for location in sys.argv[1:] for row in candidates(Path(location))),key=lambda row:row[0])[1])
PY
)
for shape in chain tree; do
    if [[ "$shape" == chain ]]; then
        tree=(5 1 6)
    else
        tree=(4 2 6)
    fi
    bash reproduce/run.sh gpu "P5-R2-live-EAGLE-$shape-001" -m phase3.serving_horizon rom \
        --overlay external/sglang-v0.5.12-dspark --widths 1 4 16 --horizons 128 \
        --workload results/raw/P4-R2-dev-service-panel-001/dev_horizon_panel.json --prompt-count 16 \
        --phase5-eagle-student "$checkpoint" \
        --phase5-eagle-basis results/raw/P5-R1-dspark-teacher-head-001/target_context_basis.pt \
        --phase5-eagle-tree "${tree[@]}"
done
