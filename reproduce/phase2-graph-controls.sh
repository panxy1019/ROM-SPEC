#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
for attempt in $(seq 1 360); do
    if [[ "$(cat results/raw/P2-R1-eager-rom28-001/status 2>/dev/null || true)" == passed ]]; then
        break
    fi
    sleep 10
done
test "$(cat results/raw/P2-R1-eager-rom28-001/status)" = passed
# Each benchmark owns its target and draft graph configuration. Preserve errors
# and proceed to the other arms when one particular graph remains unqualified.
bash reproduce/run.sh gpu P2-R2-graph-native-s1-001 -m phase2.variant_load native --target-graph --overlap --seed 90281 || true
bash reproduce/run.sh gpu P2-R2-graph-dflash-s1-001 -m phase2.variant_load dflash --target-graph --seed 90281 || true
bash reproduce/run.sh gpu P2-R2-graph-eagle3-v2-s1-001 -m phase2.variant_load eagle3 --target-graph --overlap --seed 90281 || true
bash reproduce/run.sh gpu P2-R2-graph-rom8-s1-001 -m phase2.variant_load rom8 --target-graph --seed 90281
