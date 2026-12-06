#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
bash reproduce/run.sh cpu P2-R4-q8-companion-001 -m phase2.original_q8_control plan
for prereq in P2-R3-serving-gates-001 P2-R3-context-rom-001; do
    until state=$(cat "results/raw/$prereq/status" 2>/dev/null) && [[ "$state" = passed || "$state" = failed_* ]]; do
        sleep 20
    done
done
bash reproduce/run.sh gpu P2-R4-natural-rom-v0-001 -m phase2.natural_service P2-R1-eager-rom8-001 \
    --selection results/raw/P2-R4-q8-companion-001/companion_selection.json
bash reproduce/run.sh cpu P2-R4-q8-companion-report-001 -m phase2.original_q8_control report
