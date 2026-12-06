#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
for prerequisite in P2-R3-serving-gates-001 P2-R3-context-rom-001; do
    until state=$(cat "results/raw/$prerequisite/status" 2>/dev/null) &&
          [[ "$state" = passed || "$state" = failed_* || "$state" = blocked_* ]]; do
        sleep 20
    done
done
failed=0
for mode in q8 natural fp32; do
    run="P2-R3-oracle-drift-$mode-001"
    if [[ ! -d "results/raw/$run" ]]; then
        bash reproduce/run.sh gpu "$run" -m phase2.oracle_drift "$mode" || failed=1
    elif [[ $(<"results/raw/$run/status") != passed ]]; then
        failed=1
    fi
done
exit "$failed"
