#!/usr/bin/env bash
# Compare the exact official DSpark variants and strong references on fresh arrival blocks.
set -euo pipefail
source "$(dirname "$0")/env.sh"
raw=results/raw
choose="$raw/P5-R4-native-official-eagle-select-001"
panel="$raw/P5-R7-dspark-recent-natural-panel-001"
[[ "$(cat "$panel/status")" = passed && "$(cat "$choose/status")" = passed ]]
mapfile -t official_eagle < <("$python" - "$choose/selected.json" <<'PY'
import json
import sys
with open(sys.argv[1], encoding="utf-8") as f:
    print(*json.load(f)["selection"]["official_eagle"]["winner"]["flags"], sep="\n")
PY
)
common=(--protocol natural --traces "$panel/recent_natural_arrivals.json")
shortlist=(--phase5-dspark-shortlist "$raw/P5-R3-dspark-shortlist-001/dspark_shortlist.pt"
           --phase5-dspark-indexed-shortlist)
args=()
for arm in dspark_recent dspark_shortlist dspark native dflash eagle3_official rom; do
    name="P5-R7-recent-natural-$arm-001"
    args+=("$arm=$raw/$name")
    options=()
    case "$arm" in
        dspark_recent) options=("${shortlist[@]}" --phase5-dspark-recent-vocabulary) ;;
        dspark_shortlist) options=("${shortlist[@]}") ;;
        eagle3_official) options=("${official_eagle[@]}") ;;
    esac
    if [[ -r "$raw/$name/status" ]]; then
        [[ "$(<"$raw/$name/status")" = passed ]]
    else
        bash reproduce/run.sh gpu "$name" -m phase3.serve_compare run "$arm" "${common[@]}" "${options[@]}"
    fi
done
bash reproduce/run.sh cpu P5-R7-recent-natural-pair-001 -m phase3.serve_compare report \
    --candidate dspark_recent "${common[@]}" "${args[@]}"
