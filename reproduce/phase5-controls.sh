#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
panel=results/raw/P5-R2-mixed-panel-001/mixed_arrivals.json
base=results/raw/P4-R3-512-capacity-001
overlay=external/sglang-v0.5.12-dspark
run_once() {
    local id=$1 status="results/raw/$1/status"
    shift
    if [[ -f "$status" ]]; then
        [[ "$(cat "$status")" == passed ]]
        return
    fi
    bash reproduce/run.sh gpu "$id" "$@"
}
arms=(dspark native dflash eagle3 rom v3 c2 rom_ft)
if (( $# )); then
    arms=("$@")
fi
for arm in "${arms[@]}"; do
    family=$arm
    flags=()
    case $arm in
        v3) family=rom; flags=(--v3-checkpoint "$base/AR3-periodic-best.pt" --v3-tree 4 2 6) ;;
        c2) family=rom; flags=(--v3-checkpoint "$base/C2-periodic-best.pt" --v3-tree 4 2 6) ;;
        rom_ft) family=rom; flags=(--checkpoint results/raw/P3-R2-context-fit-4511/model/A0-FT.pt) ;;
    esac
    run_once "P5-R4-mixed-$arm-001" -m phase3.serve_compare run "$arm" --overlay "$overlay" \
        --protocol mixed --traces "$panel" "${flags[@]}"
done
