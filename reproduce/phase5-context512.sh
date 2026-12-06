#!/usr/bin/env bash
# Extend the sealed source-dependent input panel without changing the selected deployments.
set -euo pipefail
source "$(dirname "$0")/env.sh"
raw=results/raw
panel="$raw/P5-R2-source-context-002/source_context_confirm.json"
sizing=(--overlay external/sglang-v0.5.12-dspark --workload "$panel"
        --widths 1 4 16 --horizons 512 --prompt-count 16)
routes=(independent parallel recursive)
controls=(native dspark dflash eagle3 eagle3_official)

wait_pass() {
    local tag=$1 status="$raw/$1/status"
    until [[ -f "$status" ]] && grep -Fxq passed "$status"; do
        if [[ -f "$status" ]] && grep -Eq '^(failed_|blocked_|invalid)' "$status"; then
            printf 'Long context prerequisite %s has status %s.\n' "$tag" "$(cat "$status")" >&2
            return 3
        fi
        sleep 25
    done
}

selection() {
    "$python" - "$1" "$2" <<'PY'
import json
import sys
from pathlib import Path

row = json.loads(Path(sys.argv[2]).read_text())["selection"][sys.argv[1]]["winner"]
print(row["family"], row["arm"], *row["flags"], sep="\n")
PY
}

for route in "${routes[@]}"; do wait_pass "P5-R4-select-$route-001"; done
comparisons=()
for arm in "${controls[@]}"; do
    tag="P5-R4-context512-$arm-001"
    recipe=("$arm" "$arm")
    if [[ "$arm" == eagle3_official ]]; then
        official=P5-R4-native-official-eagle-select-001
        wait_pass "$official" || continue
        mapfile -t recipe < <(selection official_eagle "$raw/$official/selected.json")
        (( ${#recipe[@]} >= 2 )) || exit 4
    fi
    if bash reproduce/run.sh gpu "$tag" -m phase3.serving_horizon "${recipe[0]}" \
        "${sizing[@]}" "${recipe[@]:2}"; then
        comparisons+=("$arm=$raw/$tag")
    fi
done
exit_code=0
for route in "${routes[@]}"; do
    tag="P5-R4-confirm-context512-$route-001"
    mapfile -t recipe < <(selection "$route" "$raw/P5-R4-select-$route-001/selected.json")
    (( ${#recipe[@]} >= 2 )) || exit 4
    if bash reproduce/run.sh gpu "$tag" -m phase3.serving_horizon "${recipe[0]}" \
        "${sizing[@]}" "${recipe[@]:2}"; then
        if [[ "${comparisons[0]:-}" == native=* ]]; then
            bash reproduce/run.sh cpu "P5-R5-context512-summary-$route-001" -m phase4.horizon_report \
                --candidate "${recipe[1]}" "${recipe[1]}=$raw/$tag" "${comparisons[@]}" || exit_code=5
        else
            exit_code=6
        fi
    else
        exit_code=7
    fi
done
if (( ${#comparisons[@]} != ${#controls[@]} )); then
    printf 'Only %s of %s long context controls passed. Check each recorded status.\n' \
        "${#comparisons[@]}" "${#controls[@]}" >&2
    exit_code=8
fi
exit "$exit_code"
