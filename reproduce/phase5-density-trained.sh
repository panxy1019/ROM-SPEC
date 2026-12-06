#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
raw=results/raw
official=P5-R4-density-official-001

wait_for() {
    local name=$1 state="$raw/$1/status"
    until [[ -f "$state" ]] && grep -Fxq passed "$state"; do
        if [[ -f "$state" ]] && grep -Eq '^(blocked_|failed_|invalid)' "$state"; then
            printf 'Memory comparison prerequisite %s has status %s.\n' "$name" "$(cat "$state")" >&2
            exit 3
        fi
        sleep 20
    done
}

case "${1:-pilot}" in
    pilot)
        export_dir="$raw/P5-R3-dspark-r2048-export-001/model"
        primary=P5-R4-density-r2048-001
        fallback=P5-R4-density-r2048-002
        report=P5-R4-density-pair-001
        label=r2048
        ;;
    full-d20)
        wait_for P5-R4-full-d20-export-dspark-001
        wait_for P5-R4-confirm-fixed-parallel-001
        export_dir="$raw/P5-R4-full-d20-export-dspark-001/model"
        primary=P5-R4-density-full-d20-dspark-001
        fallback=P5-R4-density-full-d20-dspark-002
        report=P5-R4-density-pair-full-d20-dspark-001
        label=r2048_full_d20
        ;;
    *) exit 2 ;;
esac

[[ -s "$export_dir/p5_export.json" ]]
panel="$raw/P5-R2-source-context-002/source_context_confirm.json"
common=(--overlay external/sglang-v0.5.12-dspark --workload "$panel" --prompt-count 16
        --context-sizes 8192 --widths 1 4 16 --horizons 128 --nvml-cap-gib 32
        --phase5-dspark-student "$export_dir")
reinforced=$primary
if ! bash reproduce/run.sh gpu "$reinforced" -m phase3.serving_horizon dspark \
    "${common[@]}" --memory-fraction .62 ||
   ! "$python" - "$raw/$reinforced/horizon_results.json" <<'PY'
import json
import sys
with open(sys.argv[1]) as file:
    raise SystemExit(0 if json.load(file)["memory_budget"]["qualified"] else 1)
PY
then
    reinforced=$fallback
    bash reproduce/run.sh gpu "$reinforced" -m phase3.serving_horizon dspark \
        "${common[@]}" --memory-fraction .60
fi
wait_for "$official"
candidates=("$label=$raw/$reinforced")
if [[ "$label" == r2048 ]]; then
    wait_for P5-R4-density-compact-001
    candidates=("r1024=$raw/P5-R4-density-compact-001" "${candidates[@]}")
fi
bash reproduce/run.sh cpu "$report" -m phase5.density_report "$raw/$official" \
    "${candidates[@]}" --server-log-utc-offset +0800
