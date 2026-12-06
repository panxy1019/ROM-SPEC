#!/usr/bin/env bash
# Small live check of trained rank-256 BF16 attention with branch K/V, not a speed claim.
set -euo pipefail
cd "$(dirname "$0")/.."
control=results/raw/P4-R2-D1-wide-smoke-001/status
until [[ -f "$control" ]] && [[ "$(cat "$control")" == passed ]]; do
    if [[ -f "$control" ]] && grep -Eq 'failed_|blocked_|invalid' "$control"; then
        printf 'The CUDA training smoke requires remediation first\n' >&2
        exit 1
    fi
    sleep 8
done
bash reproduce/run.sh gpu P4-R2-v3-AR2-serving-001 -m phase3.serving_horizon rom \
    --overlay external/sglang-v0.5.12-dspark --widths 1 4 16 --horizons 32 --prompt-count 16 --v3-audit \
    --v3-checkpoint results/raw/P4-R2-D1-wide-smoke-001/AR2.pt
bash reproduce/run.sh cpu P4-R2-v3-AR2-compare-001 -m phase4.serving_check \
    results/raw/P4-R2-v3-AR2-serving-001 results/raw/P4-R0-Q6-smoke-001
