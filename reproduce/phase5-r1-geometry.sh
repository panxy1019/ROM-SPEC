#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
panel=results/raw/P4-R2-dev-service-panel-001/dev_horizon_panel.json
base=results/raw/P4-R3-512-capacity-001
common=(--overlay external/sglang-v0.5.12-dspark --workload "$panel" --prompt-count 16 --widths 1 4 16 --horizons 128)
native=P5-R1-geometry-native-001
status="results/raw/$native/status"
if [[ -f "$status" ]]; then
    [[ "$(cat "$status")" == passed ]] || exit 3
else
    bash reproduce/run.sh gpu "$native" -m phase3.serving_horizon native "${common[@]}"
fi
runs=(native="results/raw/$native")
for model in C2 AR3; do
    for point in 1:1:2 2:1:3 3:1:4 5:1:6 4:2:6; do
        IFS=: read -r d l q <<< "$point"
        name="P5-R1-geometry-$model-$d$l$q-001"
        status="results/raw/$name/status"
        if [[ -f "$status" ]]; then
            [[ "$(cat "$status")" == passed ]] || exit 3
        else
            bash reproduce/run.sh gpu "$name" -m phase3.serving_horizon rom "${common[@]}" \
                --v3-checkpoint "$base/$model-periodic-best.pt" --v3-tree "$d" "$l" "$q"
        fi
        runs+=("$model-$d$l$q=results/raw/$name")
    done
done
bash reproduce/run.sh cpu P5-R1-geometry-paired-001 -m phase4.horizon_report --candidate C2-426 "${runs[@]}"
