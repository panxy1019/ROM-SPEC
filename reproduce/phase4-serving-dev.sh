#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
rank=results/raw/P4-R4-dev-weights-001
while [[ ! -f "$rank/status" ]] || [[ "$(cat "$rank/status")" != passed ]]; do
    if [[ -f "$rank/status" ]] && grep -Eq 'failed_|blocked_|invalid' "$rank/status"; then
        printf 'Independent offline model selection needs attention\n' >&2
        exit 1
    fi
    sleep 12
done
receipt="$rank/dev_weight_selection.json"
dev=results/raw/P4-R2-dev-service-panel-001/dev_horizon_panel.json
common=(--overlay external/sglang-v0.5.12-dspark --widths 1 4 --horizons 128 --prompt-count 16 --workload "$dev")
base=P4-R4-dev-service-q6-001
bash reproduce/run.sh gpu "$base" -m phase3.serving_horizon rom "${common[@]}"
declare -a runs=()
while read -r idx path depth lanes cap; do
    label="P4-R4-dev-service-model$idx-q$cap-001"
    bash reproduce/run.sh gpu "$label" -m phase3.serving_horizon rom "${common[@]}" \
        --v3-checkpoint "$path" --v3-tree "$depth" "$lanes" "$cap"
    runs+=("results/raw/$label")
done < <("$python" - "$receipt" <<'PY'
import json
import sys
m=json.load(open(sys.argv[1]))
for idx,arm in enumerate(m["candidates"],1):
    print(idx,arm["path"],4,2,6)
    for q in (8,12):
        shapes=[row for row in arm["shape_scores"] if row["shape"].endswith(f"x{q}")]
        best=max(shapes,key=lambda row:(row["weighted_tree"],-int(row["shape"].split("x")[0])))
        print(idx,arm["path"],*best["shape"].split("x"))
PY
)
test "${#runs[@]}" -ge 3
bash reproduce/run.sh cpu P4-R4-deployment-selection-001 -m phase4.select_deployment "$receipt" "results/raw/$base" "${runs[@]}"
