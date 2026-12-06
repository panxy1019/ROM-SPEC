#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
pilot=results/raw/P5-R2-dspark-student-r1024-pilot-001
while [[ ! -f "$pilot/status" ]] || [[ "$(cat "$pilot/status")" != passed ]]; do
    if [[ -f "$pilot/status" ]] && grep -Eq 'failed_|blocked_|invalid' "$pilot/status"; then
        printf 'Resolve the trained student prerequisite.\n' >&2
        exit 3
    fi
    sleep 15
done
mapfile -t order < <("$python" - "$pilot/student_fit.json" <<'PY'
import json
import sys
d=json.load(open(sys.argv[1]))["arms"]
def score(name):
    history=d[name]["curves"]
    eligible=next(x["eval"] for x in history if x["step"]==d[name]["best_step"])
    return .4*eligible["all"]["A"]+.6*eligible.get("late_128",eligible["all"])["A"]
print(*sorted(d,key=score,reverse=True),sep="\n")
PY
)
method="${order[0]}"
source="$pilot/$method-best.pt"
bash reproduce/run.sh cpu P5-R2-dspark-pilot-export-001 -m phase5.export_dspark "$source" \
    --context-basis results/raw/P5-R1-dspark-teacher-head-001/target_context_basis.pt
bash reproduce/run.sh gpu P5-R2-dspark-pilot-live-001 -m phase3.serving_horizon dspark \
    --overlay external/sglang-v0.5.12-dspark --phase5-dspark-student results/raw/P5-R2-dspark-pilot-export-001/model \
    --widths 1 4 16 --horizons 128 --workload results/raw/P4-R2-dev-service-panel-001/dev_horizon_panel.json --prompt-count 16
