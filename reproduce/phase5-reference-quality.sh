#!/usr/bin/env bash
# Apply the identical noninferiority contract to every strong reference deployment.
set -euo pipefail
source "$(dirname "$0")/env.sh"
raw=results/raw
overlay=external/sglang-v0.5.12-dspark
panel="$raw/P5-R3-ifeval-384-001/ifeval384_arrivals.json"

wait_for() {
    local tag=$1 status="$raw/$1/status"
    until [[ -f "$status" ]] && grep -Fxq passed "$status"; do
        if [[ -f "$status" ]] && grep -Eq '^(failed_|blocked_|invalid)' "$status"; then
            printf 'Reference quality prerequisite %s has status %s.\n' "$tag" "$(cat "$status")" >&2
            return 3
        fi
        sleep 25
    done
}

for existing in native dspark; do wait_for "P5-R5-ifeval-$existing-001"; done
for arm in dflash eagle3; do
    bash reproduce/run.sh gpu "P5-R5-ifeval-$arm-001" -m phase3.serve_compare run "$arm" \
        --overlay "$overlay" --protocol natural --traces "$panel"
done
frozen=P5-R4-native-official-eagle-select-001
wait_for "$frozen"
flags=$("$python" - "$raw/$frozen/selected.json" <<'PY'
import json
import sys
row = json.load(open(sys.argv[1]))["selection"]["official_eagle"]["winner"]
print(*row["flags"], sep="\n")
PY
)
mapfile -t official <<< "$flags"
bash reproduce/run.sh gpu P5-R5-ifeval-eagle3_official-001 -m phase3.serve_compare run eagle3_official \
    --overlay "$overlay" --protocol natural --traces "$panel" "${official[@]}"
reports=()
for arm in native dspark dflash eagle3 eagle3_official; do
    reports+=("$arm=$raw/P5-R5-ifeval-$arm-001/openloop_results.json")
done
bash reproduce/run.sh cpu P5-R5-expanded-ifeval-controls-001 -m phase5.quality score \
    --traces "$panel" --reference native "${reports[@]}"
