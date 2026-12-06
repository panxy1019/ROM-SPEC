#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
raw=results/raw
prerequisite="$raw/P5-R7-dspark-tail-fallback-001/status"
until [[ -f "$prerequisite" ]] && grep -Fxq passed "$prerequisite"; do
    if [[ -f "$prerequisite" ]] && grep -Eq '^(failed_|blocked_|invalid)' "$prerequisite"; then
        printf 'DSpark full-head control ended with status %s.\n' "$(cat "$prerequisite")" >&2
        exit 3
    fi
    sleep 25
done
panel="$raw/P5-R7-dspark-tail-panel-001"
[[ "$(cat "$panel/status")" = passed ]]
bash reproduce/run.sh gpu P5-R7-dspark-tail-recent-001 -m phase3.serving_horizon dspark \
    --overlay external/sglang-v0.5.12-dspark --workload "$panel/shortlist_tail_panel.json" \
    --prompt-count 32 --widths 1 4 --horizons 192 --respect-eos \
    --phase5-dspark-shortlist "$raw/P5-R3-dspark-shortlist-001/dspark_shortlist.pt" \
    --phase5-dspark-indexed-shortlist --phase5-dspark-recent-vocabulary
bash reproduce/run.sh cpu P5-R7-dspark-tail-recent-compare-001 -m phase5.shortlist_panel --compare --include-recent
