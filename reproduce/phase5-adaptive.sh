#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
raw=results/raw
# The policy is calibrated only on C2; its paired report covers all five shapes.
paired="$raw/P5-R1-c2-geometry-paired-001/status"
until [[ -f "$paired" ]] && grep -Fxq passed "$paired"; do
    sleep 20
done
policy="$raw/P5-R3-adaptive-policy-001"
if [[ ! -f "$policy/status" ]]; then
    bash reproduce/run.sh cpu P5-R3-adaptive-policy-001 -m phase5.adaptive --model C2
fi
grep -Fxq passed "$policy/status"
fit="$raw/P4-R3-512-capacity-001/C2-periodic-best.pt"
flags=(--v3-checkpoint "$fit" --v3-tree 4 2 6)
adaptive=(--phase5-policy "$policy/adaptive_policy.json")
development="$raw/P4-R2-dev-service-panel-001/dev_horizon_panel.json"
overlay=external/sglang-v0.5.12-dspark
bash reproduce/run.sh gpu P5-R3-adaptive-dev-002 -m phase3.serving_horizon rom \
    --overlay "$overlay" --widths 1 4 16 --horizons 128 --workload "$development" --prompt-count 16 \
    "${flags[@]}" "${adaptive[@]}"
bash reproduce/run.sh cpu P5-R3-adaptive-dev-pair-001 -m phase4.horizon_report \
    --candidate C2-adaptive C2-adaptive="$raw/P5-R3-adaptive-dev-002" \
    native="$raw/P5-R1-geometry-native-001" C2-112="$raw/P5-R1-geometry-C2-112-001" \
    C2-213="$raw/P5-R1-geometry-C2-213-001" C2-314="$raw/P5-R1-geometry-C2-314-001" \
    C2-516="$raw/P5-R1-geometry-C2-516-001" C2-426="$raw/P5-R1-geometry-C2-426-001"
mixed="$raw/P5-R2-mixed-panel-001/mixed_arrivals.json"
bash reproduce/run.sh gpu P5-R4-mixed-v4_c2_adapt-001 -m phase3.serve_compare run v4_c2_adapt \
    --overlay "$overlay" --protocol mixed --traces "$mixed" "${flags[@]}" "${adaptive[@]}"
bash reproduce/run.sh cpu P5-R4-adaptive-mixed-pair-001 -m phase5.adaptive_mixed_pair
