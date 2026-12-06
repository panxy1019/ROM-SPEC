#!/usr/bin/env bash
# Select the strongest measured native deployment of the exact DeepSpec teacher.
set -euo pipefail
source "$(dirname "$0")/env.sh"
raw=results/raw
for shape in 314 516 426; do
    state="$raw/P5-R2-eagle-official-$shape-002/status"
    until [[ -f "$state" ]] && grep -Eq '^(passed|failed_|invalid)' "$state"; do
        sleep 25
    done
done
choose=P5-R4-native-official-eagle-select-001
bash reproduce/run.sh cpu "$choose" -m phase5.select official_eagle
mapfile -t options < <("$python" - "$raw/$choose/selected.json" <<'PY'
import json
import sys
row=json.load(open(sys.argv[1]))["selection"]["official_eagle"]["winner"]
print(*row["flags"],sep="\n")
PY
)
overlay=external/sglang-v0.5.12-dspark
mixed="$raw/P5-R2-mixed-panel-001/mixed_arrivals.json"
natural="$raw/P3-R3-holdout-002/phase3_natural_arrivals.json"
fixed="$raw/P5-R3-fixed-panel-001/fixed_confirm.json"
context="$raw/P5-R2-source-context-002/source_context_confirm.json"
bash reproduce/run.sh gpu P5-R4-mixed-eagle3_official-001 -m phase3.serve_compare run eagle3_official \
    --overlay "$overlay" --protocol mixed --traces "$mixed" "${options[@]}"
bash reproduce/run.sh gpu P5-R4-natural-eagle3_official-001 -m phase3.serve_compare run eagle3_official \
    --overlay "$overlay" --protocol natural --traces "$natural" "${options[@]}"
bash reproduce/run.sh gpu P5-R4-fixed-eagle3_official-001 -m phase3.serving_horizon eagle3 --overlay "$overlay" \
    --workload "$fixed" --prompt-count 32 --widths 1 4 16 --horizons 128 1024 "${options[@]}"
bash reproduce/run.sh gpu P5-R4-context-eagle3_official-001 -m phase3.serving_horizon eagle3 --overlay "$overlay" \
    --workload "$context" --prompt-count 16 --widths 1 4 16 --horizons 128 "${options[@]}"
