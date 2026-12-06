#!/usr/bin/env bash
# A same-geometry live comparison of the trained affine and no-affine models on deep dev inputs.
set -euo pipefail
cd "$(dirname "$0")/.."
root=results/raw/P4-R3-512-capacity-001
for arm in AR3 C2; do
    while [[ ! -s "$root/$arm.pt" ]]; do
        if [[ -f "$root/status" ]] && grep -Eq 'failed_|blocked_|invalid' "$root/status"; then exit 1; fi
        sleep 10
    done
done
dev=results/raw/P4-R2-dev-service-panel-001/dev_horizon_panel.json
common=(--overlay external/sglang-v0.5.12-dspark --widths 1 4 --horizons 128 --prompt-start 8 --prompt-count 8 --workload "$dev")
for arm in C2 AR3; do
    bash reproduce/run.sh gpu "P4-R4-affine-live-$arm-001" -m phase3.serving_horizon rom \
        "${common[@]}" --v3-checkpoint "$root/$arm.pt"
done
