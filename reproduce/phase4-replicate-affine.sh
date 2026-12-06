#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Preserve the primary observation and capacity evaluation before independent initializations.
for prerequisite in P4-R3-256-warm-main-001 P4-R3-512-capacity-001; do
    file="results/raw/$prerequisite/status"
    while [[ ! -f "$file" ]] || [[ "$(cat "$file")" != passed ]]; do
        if [[ -f "$file" ]] && grep -Eq 'failed_|blocked_|invalid' "$file"; then
            printf 'Fix the prerequisite %s before training additional seeds\n' "$prerequisite" >&2
            exit 1
        fi
        sleep 15
    done
done
bash reproduce/phase4-training-main.sh seed2
bash reproduce/phase4-training-main.sh seed3
bash reproduce/run.sh cpu P4-R4-affine-seeds-001 -m phase4.seed_effects \
   results/raw/P4-R3-256-affine-main-001 results/raw/P4-R3-256-affine-seed2-001 results/raw/P4-R3-256-affine-seed3-001
