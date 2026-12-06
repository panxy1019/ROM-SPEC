#!/usr/bin/env bash
# Recheck long B4 serving with natural EOS on an independent Native-selected cohort.
set -euo pipefail
source "$(dirname "$0")/env.sh"
raw=results/raw
panel=P5-R8-eos1024-panel-001
d20=P5-R5-complete-evidence-001
d50=P5-R6-eagle-scaling-select-001

wait_for() {
    local run=$1 state="$raw/$1/status"
    until [[ -f "$state" ]] && grep -Fxq passed "$state"; do
        if [[ -f "$state" ]] && grep -Eq '^(invalid|failed_|blocked_)' "$state"; then
            printf 'Long-output prerequisite %s has status %s.\n' "$run" "$(cat "$state")" >&2
            return 3
        fi
        sleep 25
    done
}

wait_for "$panel"
wait_for "$d20"
wait_for "$d50"
wait_for P5-R6-eagle-natural-pair-001
common=(--overlay external/sglang-v0.5.12-dspark --workload "$raw/$panel/native_long_output.json"
        --prompt-count 32 --widths 4 --horizons 1024 --respect-eos)
paired=()
for arm in native rom dflash dspark eagle3_official v4_c2 dspark_shortlist eagle3_projected d50_operator; do
    run="P5-R8-eos1024-$arm-001"
    paired+=("$arm=$raw/$run")
    if [[ -e "$raw/$run" ]]; then
        wait_for "$run"
        continue
    fi
    flags=()
    case "$arm" in
        native|rom|dflash|dspark)
            family=$arm
            ;;
        *)
            recipe=$("$python" - "$arm" "$raw/$d20/phase5_evidence.json" "$raw/$d50/selected.json" <<'PY'
import json
import sys
from pathlib import Path

arm, d20, d50 = sys.argv[1:]
evidence = json.loads(Path(d20).read_text())
routes = {"v4_c2": "independent", "dspark_shortlist": "parallel", "eagle3_projected": "recursive"}
if arm == "d50_operator":
    row = json.loads(Path(d50).read_text())["winner"]
elif arm == "eagle3_official":
    row = evidence["official_eagle_selection"]
else:
    row = evidence["routes"][routes[arm]]["winner"]
print(row["family"], *row["flags"], sep="\n")
PY
)
            mapfile -t args <<< "$recipe"
            family=${args[0]}
            flags=("${args[@]:1}")
            ;;
    esac
    bash reproduce/run.sh gpu "$run" -m phase3.serving_horizon "$family" "${common[@]}" "${flags[@]}"
done
run=P5-R8-eos1024-pair-001
if [[ -e "$raw/$run" ]]; then
    wait_for "$run"
else
    bash reproduce/run.sh cpu "$run" -m phase4.horizon_report --candidate d50_operator "${paired[@]}"
fi
