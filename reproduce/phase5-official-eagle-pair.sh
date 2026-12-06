#!/usr/bin/env bash
# Same geometry, checkpoint, resources and development panel; only the draft output head differs.
set -euo pipefail
source "$(dirname "$0")/env.sh"
raw=results/raw
full="$raw/P5-R2-eagle-official-314-002"
projected="$raw/P5-R2-eagle-official-projected-002"
for directory in "$full" "$projected"; do
    state="$directory/status"
    until [[ -f "$state" ]] && grep -Fxq passed "$state"; do
        if [[ -f "$state" ]] && grep -Eq '^(invalid|failed_|blocked_)' "$state"; then
            printf 'Exact teacher head comparison prerequisite %s terminated.\n' "$directory" >&2
            exit 3
        fi
        sleep 20
    done
done
bash reproduce/run.sh cpu P5-R3-eagle-exact-head-pair-001 -m phase4.horizon_report \
    --candidate eagle3_projected "eagle3_projected=$projected" "eagle3_official=$full" \
    "native=$raw/P5-R1-geometry-native-001" \
    "dspark=$raw/P5-R2-dspark-live-original-001"
