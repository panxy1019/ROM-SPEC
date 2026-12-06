#!/usr/bin/env bash
# Compare fully trained AR2 and original Q6 on eight genuinely late dev prefixes.
set -euo pipefail
cd "$(dirname "$0")/.."
root=results/raw/P4-R3-256-warm-main-001
while [[ ! -s "$root/AR2.pt" ]]; do
    if [[ -f "$root/status" ]] && grep -Eq 'failed_|blocked_|invalid' "$root/status"; then exit 1; fi
    sleep 10
done
dev=results/raw/P4-R2-dev-service-panel-001/dev_horizon_panel.json
common=(--overlay external/sglang-v0.5.12-dspark --widths 1 4 --horizons 128 --prompt-start 8 --prompt-count 8 --workload "$dev")
bash reproduce/run.sh gpu P4-R3-trained-pilot-AR2-001 -m phase3.serving_horizon rom \
   "${common[@]}" --v3-checkpoint "$root/AR2.pt"
bash reproduce/run.sh gpu P4-R3-trained-pilot-Q6-001 -m phase3.serving_horizon rom "${common[@]}"
