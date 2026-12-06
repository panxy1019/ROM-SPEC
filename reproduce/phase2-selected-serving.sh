#!/usr/bin/env bash
# Consume the already frozen deployment selection. Keep each service comparison on the original A40.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
source reproduce/env.sh
selection=results/raw/P2-R3-serving-selection-001/serving_selection.json
test "$(cat results/raw/P2-R3-serving-selection-001/status)" = passed
test "$(cat results/raw/P2-R3-ifeval-preflight-002/status)" = passed
run_gpu() {
    local id=$1
    shift
    if [[ ! -d results/raw/$id ]]; then
        bash reproduce/run.sh gpu "$id" "$@"
    else
        test "$(cat "results/raw/$id/status")" = passed
    fi
}
choice() {
    "$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected"][sys.argv[2]])' "$selection" "$1"
}
run_fixed_if_needed() {
    local family=$1 reference
    reference=$(choice "$family")
    if "$python" -c 'import json,sys; sys.exit(0 if len(json.load(open(sys.argv[1]))["results"]) == 9 else 1)' \
       "results/raw/$reference/load_results.json"; then
        printf '%s uses complete original nine traces from %s\n' "$family" "$reference"
    else
        run_gpu "P2-R3-fixed-$family-001" -m phase2.selected_fixed_replay "$family"
    fi
}
case "$1" in
    lifecycle)
        reference=$(choice rom)
        if [[ "$reference" == P2-R1-eager-rom8-001 ]]; then
            test "$(cat results/raw/P2-R2-g0-lifecycle-rom8-001/status)" = passed
        else
            run_gpu P2-R2-g0-lifecycle-selected-001 -m phase2.oracle_lifecycle "$reference" --selection "$selection"
        fi
        ;;
    fixed)
        for family in native dflash eagle3 rom; do
            run_fixed_if_needed "$family"
        done
        ;;
    natural)
        for family in dflash rom native eagle3; do
            reference=$(choice "$family")
            run_gpu "P2-R3-natural-$family-001" -m phase2.natural_service "$reference" --selection "$selection"
        done
        ;;
    longer)
        for family in dflash rom; do
            reference=$(choice "$family")
            run_gpu "P2-R3-long-$family-001" -m phase2.long_horizon_service "$reference" --selection "$selection"
        done
        ;;
    context)
        for family in dflash rom; do
            reference=$(choice "$family")
            run_gpu "P2-R3-context-$family-001" -m phase2.long_horizon_service "$reference" --selection "$selection" --context-sweep
        done
        ;;
    *)
        printf 'Expected lifecycle, fixed, natural, longer, or context\n' >&2
        exit 2
        ;;
esac
