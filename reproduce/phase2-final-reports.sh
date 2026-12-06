#!/usr/bin/env bash
# Derive final matched outputs directly from all four completed sealed deployments.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
selection=results/raw/P2-R3-serving-selection-001/serving_selection.json
run_cpu() {
    local id=$1
    shift
    if [[ ! -d "results/raw/$id" ]]; then
        bash reproduce/run.sh cpu "$id" "$@"
    else
        test "$(cat "results/raw/$id/status")" = passed
    fi
}
run_cpu P2-R3-natural-report-001 -m phase2.serving_holdout_report "$selection" \
    native=P2-R3-natural-native-001 dflash=P2-R3-natural-dflash-001 eagle3=P2-R3-natural-eagle3-001 rom=P2-R3-natural-rom-001
run_cpu P2-R3-ifeval-score-001 -m phase2.ifeval_score \
    P2-R3-natural-rom-001 P2-R3-natural-native-001 P2-R3-natural-dflash-001 P2-R3-natural-eagle3-001
lifecycle=results/raw/P2-R2-g0-lifecycle-selected-001/lifecycle_summary.json
if [[ ! -f "$lifecycle" ]]; then
    lifecycle=results/raw/P2-R2-g0-lifecycle-rom8-001/lifecycle_summary.json
fi
run_cpu P2-R3-serving-gates-001 -m phase2.serving_decision "$selection" \
    --natural results/raw/P2-R3-natural-report-001/natural_heldout_comparison.json \
    --quality results/raw/P2-R3-ifeval-score-001/ifeval_paired_natural.json \
    --lifecycle "$lifecycle"
run_cpu P2-R3-native-optimization-report-001 -m phase2.native_optimization_report
