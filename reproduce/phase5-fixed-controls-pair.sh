#!/usr/bin/env bash
# Verify that native and official DSpark completed all identical independent fixed-horizon groups.
set -euo pipefail
source "$(dirname "$0")/env.sh"
raw=results/raw
for arm in native dspark; do
    directory="$raw/P5-R4-fixed-$arm-001"
    until [[ -f "$directory/status" ]] && grep -Fxq passed "$directory/status"; do
        if [[ -f "$directory/status" ]] && grep -Eq '^(invalid|failed_|blocked_)' "$directory/status"; then
            printf 'Resolve fixed-length reference %s.\n' "$directory" >&2
            exit 3
        fi
        sleep 20
    done
done
bash reproduce/run.sh cpu P5-R4-fixed-native-dspark-paired-001 -m phase4.horizon_report \
    --candidate dspark "native=$raw/P5-R4-fixed-native-001" "dspark=$raw/P5-R4-fixed-dspark-001"
