#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
raw=results/raw
fixed="$raw/P5-R3-fixed-panel-001/fixed_confirm.json"
context="$raw/P5-R2-source-context-002/source_context_confirm.json"
v3="$raw/P4-R3-512-capacity-001"
overlay=external/sglang-v0.5.12-dspark
work=${1:?choose fixed or context}
shift
if [[ "$work" == fixed ]]; then
    sizing=(--workload "$fixed" --horizons 128 1024 --widths 1 4 16 --prompt-count 32)
elif [[ "$work" == context ]]; then
    sizing=(--workload "$context" --horizons 128 --widths 1 4 16 --prompt-count 16)
else
    exit 2
fi
for arm in "$@"; do
    family=$arm
    extra=()
    case $arm in
        rom_ft) family=rom; extra=(--checkpoint "$raw/P3-R2-context-fit-4511/model/A0-FT.pt") ;;
        v3) family=rom; extra=(--v3-checkpoint "$v3/AR3-periodic-best.pt" --v3-tree 4 2 6) ;;
        c2) family=rom; extra=(--v3-checkpoint "$v3/C2-periodic-best.pt" --v3-tree 4 2 6) ;;
        dspark_head)
            family=dspark
            extra=(--phase5-dspark-basis "$raw/P5-R1-dspark-teacher-head-001/dspark_drafter_basis.pt" --phase5-dspark-head-rank 2048)
            ;;
    esac
    id="P5-R4-$work-$arm-001"
    state="$raw/$id/status"
    if [[ -f "$state" ]]; then
        [[ "$(cat "$state")" == passed ]] || exit 3
        continue
    fi
    bash reproduce/run.sh gpu "$id" -m phase3.serving_horizon "$family" --overlay "$overlay" \
        "${sizing[@]}" "${extra[@]}"
done
