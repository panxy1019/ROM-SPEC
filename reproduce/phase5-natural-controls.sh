#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
raw=results/raw
panel="$raw/P3-R3-holdout-002/phase3_natural_arrivals.json"
base="$raw/P4-R3-512-capacity-001"
overlay=external/sglang-v0.5.12-dspark
arms=(dspark native dflash eagle3 rom rom_ft v3 c2)
if (( $# )); then arms=("$@"); fi
for arm in "${arms[@]}"; do
    opts=()
    case "$arm" in
        rom_ft) opts=(--checkpoint "$raw/P3-R2-context-fit-4511/model/A0-FT.pt") ;;
        v3) opts=(--v3-checkpoint "$base/AR3-periodic-best.pt" --v3-tree 4 2 6) ;;
        c2) opts=(--v3-checkpoint "$base/C2-periodic-best.pt" --v3-tree 4 2 6) ;;
    esac
    bash reproduce/run.sh gpu "P5-R4-natural-$arm-001" -m phase3.serve_compare run "$arm" --overlay "$overlay" \
        --protocol natural --traces "$panel" "${opts[@]}"
done
