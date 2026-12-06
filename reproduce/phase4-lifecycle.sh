#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
control=results/raw/P4-R2-v3-zero-compare-001/status
until [[ -f "$control" ]] && [[ "$(cat "$control")" == passed ]]; do
    if [[ -f "$control" ]] && grep -Eq 'failed_|blocked_|invalid' "$control"; then
        printf 'Fix zero-control qualification before forced scheduler retraction\n' >&2
        exit 1
    fi
    sleep 8
done
bash reproduce/run.sh gpu P4-R2-v3-zero-lifecycle-001 -m phase2.oracle_lifecycle \
    P2-R2-rom6-cumulative-n1-001 --selection results/raw/P2-R3-serving-selection-001/serving_selection.json \
    --overlay external/sglang-v0.5.12-dspark --v3-dtype float32 --v3-audit \
    --v3-checkpoint results/raw/P4-R1-v3-zero-weights-001/zero.pt
