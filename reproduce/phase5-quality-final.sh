#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
raw=results/raw
panel="$raw/P5-R3-ifeval-384-001/ifeval384_arrivals.json"
overlay=external/sglang-v0.5.12-dspark
match() {
    local tag=$1
    until test -f "$raw/$tag/status" && grep -Fxq passed "$raw/$tag/status"; do
        if [[ -f "$raw/$tag/status" ]] && grep -Eq 'failed_|blocked_|invalid' "$raw/$tag/status"; then
            printf 'Resolve prerequisite %s.\n' "$tag" >&2
            return 3
        fi
        sleep 25
    done
}
if [[ "$1" == baseline ]]; then
    bash reproduce/run.sh gpu P5-R5-ifeval-dspark-001 -m phase3.serve_compare run dspark --overlay "$overlay" \
        --protocol natural --traces "$panel"
    bash reproduce/run.sh gpu P5-R5-ifeval-native-001 -m phase3.serve_compare run native --overlay "$overlay" \
        --protocol natural --traces "$panel"
    exit
fi
if [[ "$1" == public-native ]]; then
    bash reproduce/run.sh gpu P5-R5-public-native-001 -m phase5.task_quality run native
    bash reproduce/run.sh cpu P5-R5-public-native-reference-001 -m phase5.task_quality reference \
        --scorer "$project/runtime/score_env/bin/python" "native=$raw/P5-R5-public-native-001"
    exit
fi
selections=()
for route in independent parallel recursive; do
    tag="P5-R4-select-$route-001"
    match "$tag"
    selections+=("$raw/$tag/selected.json")
done
mapfile -t chosen < <("$python" - "${selections[@]}" <<'PY'
import json
import sys

values=[]
for filename in sys.argv[1:]:
    config=json.load(open(filename))["selection"]
    route,data=next(iter(config.items()))
    values.append((data["winner"]["score"],route))
print(*[r for _,r in sorted(values,reverse=True)[:2]],sep="\n")
PY
)
quality=()
public=()
for route in "${chosen[@]}"; do
    mapfile -t recipe < <("$python" - "$route" "$raw/P5-R4-select-$route-001/selected.json" <<'PY'
import json,sys
d=json.load(open(sys.argv[2]))["selection"][sys.argv[1]]["winner"]
print(d["family"],d["arm"],*d["flags"],sep="\n")
PY
)
    family=${recipe[0]}
    arm=${recipe[1]}
    options=("${recipe[@]:2}")
    quality+=("$arm=$raw/P5-R5-ifeval-$route-001/openloop_results.json")
    public+=("$arm=$raw/P5-R5-public-$route-001")
    bash reproduce/run.sh gpu "P5-R5-ifeval-$route-001" -m phase3.serve_compare run "$arm" --overlay "$overlay" \
        --protocol natural --traces "$panel" "${options[@]}"
    bash reproduce/run.sh gpu "P5-R5-public-$route-001" -m phase5.task_quality run "$family" "${options[@]}"
done
for name in dspark native; do match "P5-R5-ifeval-$name-001"; done
for name in dspark native; do match "P5-R5-public-$name-001"; done
first=${quality[0]%%=*}
bash reproduce/run.sh cpu P5-R5-expanded-ifeval-paired-001 -m phase5.quality score --traces "$panel" \
    --candidate "$first" "${quality[@]}" \
    "dspark=$raw/P5-R5-ifeval-dspark-001/openloop_results.json" "native=$raw/P5-R5-ifeval-native-001/openloop_results.json"
bash reproduce/run.sh cpu P5-R5-public-qualification-paired-001 -m phase5.task_quality score --candidate "$first" \
    --scorer "$project/runtime/score_env/bin/python" "${public[@]}" \
    "dspark=$raw/P5-R5-public-dspark-001" "native=$raw/P5-R5-public-native-001"
