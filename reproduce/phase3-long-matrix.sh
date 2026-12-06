#!/usr/bin/env bash
# Compare fixed 128 and 1024 outputs; never use EOS throughput as long-decode throughput.
set -uo pipefail
cd -- "$(dirname -- "$0")/.."
common=(--overlay external/sglang-v0.5.12-dspark --widths 1 4 16 --horizons 128 1024 --prompt-count 16
        --workload results/raw/P3-R3-holdout-002/phase3_natural_arrivals.json)
fit=results/raw/P3-R2-context-fit-4511/model
if (( $# )); then arms=("$@"); else arms=(dflash v2 dspark rom native eagle3 rom_ft); fi
ok=1
for arm in "${arms[@]}"; do
    family=$arm
    opts=()
    case "$arm" in
        v2) family=rom; opts+=(--checkpoint "$fit/B3.pt") ;;
        rom_ft) family=rom; opts+=(--checkpoint "$fit/A0-FT.pt") ;;
    esac
    if ! bash reproduce/run.sh gpu "P3-R5-long-$arm-001" -m phase3.serving_horizon "$family" \
           "${common[@]}" "${opts[@]}"; then ok=0; fi
done
printf 'Long horizon matrix complete, all passed=%s\n' "$ok"
[[ "$ok" == 1 ]]
