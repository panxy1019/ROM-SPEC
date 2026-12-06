#!/usr/bin/env bash
# Measure the selected late checkpoint with existing target graph and physical width.
set -euo pipefail
source "$(dirname "$0")/env.sh"
raw=results/raw
route=$1
case "$route" in
    independent)
        candidates=(P5-R4-D20-dev-shared-late-C2Local-001 P5-R4-D20-dev-shared-late-C2G-001)
        graph=P5-R4-D20-dev-shared-late-c2-graph-001
        pair=P5-R4-D20-pair-shared-late-c2-graph-001
        ;;
    recursive)
        candidates=(P5-R4-D20-dev-shared-late-eagle-314-001 P5-R4-D20-dev-shared-late-eagle-516-001)
        graph=P5-R4-D20-dev-shared-late-eagle-graph-001
        pair=P5-R4-D20-pair-shared-late-eagle-graph-001
        ;;
    *)
        exit 2
        ;;
esac
for name in "${candidates[@]}"; do
    state="$raw/$name/status"
    until [[ -f "$state" ]] && grep -Eq '^(passed|failed_|invalid)' "$state"; do
        sleep 25
    done
done
experiment=$("$python" - "$route" "${candidates[@]}" <<'PY'
from pathlib import Path
import sys

from phase4.horizon_report import index
from phase5.select import REFERENCE, RAW, choose

reference, pairs, _ = index(RAW / REFERENCE)
selection = choose(sys.argv[1], sys.argv[2:], reference, pairs)["winner"]
print(selection["run"], selection["family"], *selection["flags"], sep="\n")
PY
)
mapfile -t fields <<< "$experiment"
eager=${fields[0]}
method=${fields[1]}
bash reproduce/run.sh gpu "$graph" -m phase3.serving_horizon "$method" \
    --overlay external/sglang-v0.5.12-dspark --workload "$raw/P4-R2-dev-service-panel-001/dev_horizon_panel.json" \
    --widths 1 4 16 --horizons 128 --prompt-count 16 "${fields[@]:2}" --phase5-target-graph
bash reproduce/run.sh cpu "$pair" -m phase4.horizon_report --candidate graph \
    "graph=$raw/$graph" "eager=$raw/$eager" "native=$raw/P5-R1-geometry-native-001" \
    "dspark=$raw/P5-R2-dspark-live-original-001"
