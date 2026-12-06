#!/usr/bin/env bash
# Use a common physical ceiling; static reserve may differ because the extra drafter and graph bytes differ.
set -euo pipefail
source "$(dirname "$0")/env.sh"
raw=results/raw
panel="$raw/P5-R2-source-context-002/source_context_confirm.json"
student="$raw/P5-R2-dspark-pilot-export-001/model"
[[ -s "$student/p5_export.json" ]]
common=(--overlay external/sglang-v0.5.12-dspark --workload "$panel" --prompt-count 16
        --context-sizes 8192 --widths 1 4 16 --horizons 128 --nvml-cap-gib 32)
for variant in official compact; do
    flags=()
    if [[ "$variant" == compact ]]; then
        flags=(--phase5-dspark-student "$student")
        reserve=.63
    else
        reserve=.57
    fi
    bash reproduce/run.sh gpu "P5-R4-density-$variant-001" -m phase3.serving_horizon dspark \
        "${common[@]}" --memory-fraction "$reserve" "${flags[@]}"
done
