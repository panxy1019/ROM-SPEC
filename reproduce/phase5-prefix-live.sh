#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
base=results/raw/P4-R3-512-capacity-001
for arm in C2 AR3; do
    bash reproduce/run.sh gpu "P5-R1-prefix-$arm-001" -m phase5.live_prefix \
        --v3-checkpoint "$base/$arm-periodic-best.pt" --v3-tree 4 2 6
done
