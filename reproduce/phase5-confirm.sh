#!/usr/bin/env bash
# Run the development-selected deployment from each family on paired independent workloads.
set -euo pipefail
source "$(dirname "$0")/env.sh"
raw=results/raw
route=$1
selection=${2:-"$raw/P5-R4-select-$route-001/selected.json"}
if [[ ! -s "$selection" ]]; then
    bash reproduce/run.sh cpu "P5-R4-select-$route-001" -m phase5.select "$route"
fi
mapfile -t recipe < <("$python" - "$route" "$selection" <<'PY'
import json,sys
d=json.load(open(sys.argv[2]))["selection"][sys.argv[1]]["winner"]
print(d["family"],d["arm"],*d["flags"],sep="\n")
PY
)
family=${recipe[0]}
arm=${recipe[1]}
options=("${recipe[@]:2}")
overlay=external/sglang-v0.5.12-dspark
fixed="$raw/P5-R3-fixed-panel-001/fixed_confirm.json"
context="$raw/P5-R2-source-context-002/source_context_confirm.json"
mixed="$raw/P5-R2-mixed-panel-001/mixed_arrivals.json"
natural="$raw/P3-R3-holdout-002/phase3_natural_arrivals.json"
bash reproduce/run.sh gpu "P5-R4-confirm-mixed-$route-001" -m phase3.serve_compare run "$arm" \
    --overlay "$overlay" --protocol mixed --traces "$mixed" "${options[@]}"
bash reproduce/run.sh gpu "P5-R4-confirm-natural-$route-001" -m phase3.serve_compare run "$arm" \
    --overlay "$overlay" --protocol natural --traces "$natural" "${options[@]}"
bash reproduce/run.sh gpu "P5-R4-confirm-fixed-$route-001" -m phase3.serving_horizon "$family" \
    --overlay "$overlay" --workload "$fixed" --prompt-count 32 --widths 1 4 16 --horizons 128 1024 "${options[@]}"
bash reproduce/run.sh gpu "P5-R4-confirm-context-$route-001" -m phase3.serving_horizon "$family" \
    --overlay "$overlay" --workload "$context" --prompt-count 16 --widths 1 4 16 --horizons 128 "${options[@]}"
