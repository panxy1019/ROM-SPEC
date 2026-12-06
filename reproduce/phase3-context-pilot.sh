#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
common=(--overlay external/sglang-v0.5.12-dspark --widths 1 4 16 --horizons 128 --prompt-count 16)
fit=results/raw/P3-R2-context-fit-4511/model
run() { bash reproduce/run.sh gpu "P3-R2-context-serving-$1-001" -m phase3.serving_horizon rom "${@:2}" "${common[@]}"; }
# The saved median B3 seed is fixed before the independent performance panel.
run B3 --checkpoint "$fit/B3.pt" || true
run A0FT --checkpoint "$fit/A0-FT.pt" || true
run Q6
