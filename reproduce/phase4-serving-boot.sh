#!/usr/bin/env bash
# Baseline-weight control, actual target verification and cache lifetime, never used for model selection.
set -euo pipefail
cd "$(dirname "$0")/.."
overlay=external/sglang-v0.5.12-dspark
weights=results/raw/P4-R1-v3-zero-weights-001/zero.pt
bash reproduce/run.sh cpu P4-R1-v3-zero-weights-001 -m phase4.patch_serving
bash reproduce/run.sh gpu P4-R2-v3-zero-serving-001 -m phase3.serving_horizon rom --overlay "$overlay" \
    --widths 1 4 16 --horizons 32 --prompt-count 16 --v3-checkpoint "$weights" \
    --v3-dtype float32 --v3-audit
bash reproduce/run.sh cpu P4-R2-v3-zero-compare-001 -m phase4.serving_check \
    results/raw/P4-R2-v3-zero-serving-001 results/raw/P4-R0-Q6-smoke-001
