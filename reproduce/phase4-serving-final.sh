#!/usr/bin/env bash
# Same-device reruns of all configured controls after the candidate shape is frozen on dev.
set -uo pipefail
cd "$(dirname "$0")/.."
checkpoint=$1
depth=$2
lanes=$3
cap=$4
shift 4
[[ -f "$checkpoint" ]] || exit 2
natural=results/raw/P3-R3-holdout-002/phase3_natural_arrivals.json
mixed=results/raw/P4-R3-mixed-panel-001/mixed_arrivals.json
warmfit=results/raw/P3-R2-context-fit-4511/model
overlay=external/sglang-v0.5.12-dspark
arms=(v3 dspark native dflash rom_ft eagle3 rom)
if (( $# )); then arms=("$@"); fi
run_once() {
    local id=$1 s="results/raw/$1/status"
    shift
    if [[ -f "$s" ]]; then
        if [[ "$(cat "$s")" == passed ]]; then return 0; fi
        printf '%s is %s; register a distinct immutable retry if needed\n' "$id" "$(cat "$s")" >&2
        return 1
    fi
    bash reproduce/run.sh gpu "$id" "$@"
}
ok=1
for i in "${!arms[@]}"; do
    arm="${arms[i]}"
    family=$arm
    opts=()
    order=()
    if (( i % 2 )); then order+=(--natural-first); fi
    case "$arm" in
        v3) family=rom; opts=(--v3-checkpoint "$checkpoint" --v3-tree "$depth" "$lanes" "$cap") ;;
        rom_ft) family=rom; opts=(--checkpoint "$warmfit/A0-FT.pt") ;;
    esac
    run_once "P4-R5-serve-$arm-001" -m phase3.serve_compare run "$arm" --overlay "$overlay" \
        --protocol fixed --also-natural "$natural" --also-mixed "$mixed" "${order[@]}" "${opts[@]}" || ok=0
    run_once "P4-R5-long-$arm-001" -m phase3.serving_horizon "$family" --overlay "$overlay" \
        --widths 1 4 16 --horizons 128 1024 --prompt-count 16 --workload "$natural" "${opts[@]}" || ok=0
done
[[ "$ok" == 1 ]]
