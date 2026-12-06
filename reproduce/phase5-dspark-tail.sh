#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
raw=results/raw
panel="$raw/P5-R7-dspark-tail-panel-001"
[[ "$(cat "$panel/status")" = passed ]]
common=(--overlay external/sglang-v0.5.12-dspark --workload "$panel/shortlist_tail_panel.json"
        --prompt-count 32 --widths 1 4 --horizons 192 --respect-eos)
indexed=(--phase5-dspark-shortlist "$raw/P5-R3-dspark-shortlist-001/dspark_shortlist.pt"
         --phase5-dspark-indexed-shortlist)
for arm in official indexed fallback; do
    run="P5-R7-dspark-tail-$arm-001"
    if [[ -f "$raw/$run/status" ]]; then
        [[ "$(cat "$raw/$run/status")" = passed ]]
        continue
    fi
    flags=()
    if [[ "$arm" != official ]]; then flags+=("${indexed[@]}"); fi
    if [[ "$arm" == fallback ]]; then flags+=(--phase5-dspark-oov-fallback); fi
    bash reproduce/run.sh gpu "$run" -m phase3.serving_horizon dspark "${common[@]}" "${flags[@]}"
done
bash reproduce/run.sh cpu P5-R7-dspark-tail-compare-001 -m phase5.shortlist_panel --compare
