#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
source reproduce/env.sh
panel=results/raw/P2-Q-gsm-he-native-preflight-001
control=results/raw/P2-Q-gsm-he-native-control-001

require_pass() {
    local name=$1 state
    while true; do
        state=$(cat "results/raw/$name/status" 2>/dev/null || true)
        case "$state" in
            passed) return 0 ;;
            failed_*|blocked_*) printf '%s ended with %s\n' "$name" "$state" >&2; return 1 ;;
        esac
        sleep 20
    done
}

require_pass P2-R3-serving-gates-001
require_pass P2-R3-context-rom-001
(
    exec 9>>"$project/runtime/gpu.lock"
    flock -x 9
    bash reproduce/run.sh cpu P2-Q-gsm-he-native-preflight-001 -m phase2.gsm_he_native_regression preflight
    "$python" -m phase2.gsm_he_regression_checks "$panel" --receipt "$panel/cpu_checks.json"
    "$python" -m phase2.gsm_he_native_checks "$panel" --receipt "$panel/native_cpu_checks.json"
)
require_pass P2-Q-gsm-he-candidate-001
bash reproduce/run.sh gpu P2-Q-gsm-he-native-control-001 -m phase2.gsm_he_native_regression generate --preflight "$panel"
require_pass P2-Q-gsm-he-score-001
bash reproduce/run.sh cpu P2-Q-gsm-he-native-score-001 -m phase2.gsm_he_native_regression score \
    --preflight "$panel" --control "$control"
bash reproduce/run.sh cpu P2-Q-gsm-he-sequence-report-001 -m phase2.historical_sequence_audit \
    results/raw/P2-Q-gsm-he-score-001 results/raw/P2-Q-gsm-he-native-score-001
