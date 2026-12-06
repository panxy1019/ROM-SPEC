#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
draft=checkpoints/dspark_qwen3_8b_block7
target=/data/panxy/deim-anderson-20261202/models/Qwen3-8B
overlay=external/sglang-v0.5.12-dspark
until [[ -s "$draft/model.safetensors" ]]; do sleep 10; done
test "$(stat -c %s "$draft/model.safetensors")" -eq 4742170330
bash reproduce/run.sh cpu P3-R0-dspark-shared-001 reproduce/dspark_backport/check_shared_weights.py \
    --target "$target" --draft "$draft"
set +e
bash reproduce/run.sh gpu P3-R0-dspark-reference-001 -c \
    'import sys,runpy;sys.path.insert(0,"external/DeepSpec-005e03b81cec38b7da6399833d609ee89a2587f2");runpy.run_module("phase3.dspark_reference_smoke",run_name="__main__")' \
    --target "$target" --draft "$draft" --prompts results/raw/E1-Q8-serving-inputs-001/workload.json \
    --prompt-indices 0 1 32 --max-new-tokens 64 --fixed-output \
    --out results/raw/P3-R0-dspark-reference-001/reference.json
reference_status=$?
bash reproduce/run.sh gpu P3-R0-dspark-native-001 -m phase3.serving_horizon native \
    --overlay "$overlay" --widths 1 4 16 --horizons 64 --prompt-count 16
native_status=$?
bash reproduce/run.sh gpu P3-R0-dspark-static-001 -m phase3.serving_horizon dspark \
    --overlay "$overlay" --widths 1 4 16 --horizons 64 --prompt-count 16
graph_status=$?
bash reproduce/run.sh gpu P3-R0-dspark-eager-001 -m phase3.serving_horizon dspark \
    --overlay "$overlay" --widths 1 4 16 --horizons 64 --prompt-count 16 --eager
eager_status=$?
printf 'Reference %s Native %s DSpark Graph %s DSpark eager %s\n' "$reference_status" "$native_status" "$graph_status" "$eager_status"
(( reference_status == 0 && native_status == 0 && graph_status == 0 && eager_status == 0 ))
