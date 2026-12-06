#!/usr/bin/env bash
# Change only the context map, retaining the exact matched supervision and warm weights.
set -euo pipefail
source "$(dirname "$0")/env.sh"
raw=results/raw
calibration=P5-R4-joint-context-calibration-001
decision=P5-R4-joint-context-promotion-001
replay=P5-R4-joint-context-replay-001
index=P5-R4-shared-late-index-001
ds=(P5-R3-D20-mid1-dspark-002 P5-R3-D20-mid2-dspark-002 P5-R4-D20-late-dspark-001)
eg=(P5-R3-D20-mid1-eagle-002 P5-R3-D20-mid2-eagle-002 P5-R4-D20-late-eagle-001)
early=P5-R2-D20-early-dspark-001
early_eagle=P5-R2-D20-early-eagle-001
service=(--overlay external/sglang-v0.5.12-dspark --workload "$raw/P4-R2-dev-service-panel-001/dev_horizon_panel.json"
         --prompt-count 16 --widths 1 4 16 --horizons 128)

wait_for() {
    local tag=$1 state="$raw/$1/status"
    until [[ -f "$state" ]] && grep -Fxq passed "$state"; do
        if [[ -f "$state" ]] && grep -Eq '^(failed_|blocked_|invalid)' "$state"; then
            printf 'Context student prerequisite %s ended in %s.\n' "$tag" "$(cat "$state")" >&2
            return 3
        fi
        sleep 25
    done
}
wait_for "$calibration"
bash reproduce/run.sh cpu "$decision" -m phase5.context_promotion "$raw/$calibration"
routes=$("$python" - "$raw/$decision/context_promotion.json" <<'PY'
import json
import sys

data = json.load(open(sys.argv[1]))["routes"]
print(*[name for name, row in data.items() if row["promote"]], sep="\n")
PY
)
if [[ -z "$routes" ]]; then
    printf 'The shared projection had no qualifying development gain.\n'
    exit 0
fi
wait_for "$index"
bash reproduce/run.sh gpu "$replay" -m phase5.reproject_context --calibration "$raw/$calibration" \
    --index "$raw/$index/shared_data_index.json" --store "${ds[0]}" train --store "${ds[1]}" train \
    --store "${ds[2]}" train --store "$early" dev

mapfile -t families <<< "$routes"
for family in "${families[@]}"; do
    if [[ "$family" == dspark ]]; then
        for dep in P5-R4-D20-dspark-token-001 P5-R4-D20-dspark-joint-001; do wait_for "$dep"; done
        weight=$("$python" reproduce/phase5-best-student.py "$raw/P5-R4-D20-dspark-token-001" "$raw/P5-R4-D20-dspark-joint-001")
        extra=(--layers 5)
        teacher=P5-R2-dspark-live-original-001
    else
        teacher=P5-R2-eagle-official-314-002
        fit=P5-R4-D20-eagle-shared-late-001
        wait_for "$fit"
        weight=$("$python" reproduce/phase5-best-student.py "$raw/$fit")
        extra=(--eagle-shifted --layers 1 --eagle "$raw/${eg[0]}" "$raw/${eg[1]}" "$raw/${eg[2]}"
               --dev-eagle "$raw/$early_eagle")
    fi
    arm=$(basename "$weight" -best.pt)
    common=(--family "$family" --rank 2048 --heads 16 --kv-heads 4 --history 512 --shortlist 32768
            --steps 2100 --batch 96 --micro 24 --eval-every 350 --late .45 --lr .0001 --initial-eval
            --train-index "$raw/$index/shared_data_index.json" --arms "$arm" --resume-arm "$arm=$weight"
            --bank "$raw/${ds[0]}" "$raw/${ds[1]}" "$raw/${ds[2]}" --dev-bank "$raw/$early"
            --context-replay "$raw/$replay")
    for method in pod512 joint512; do
        result="P5-R4-context-$family-$method-fit-001"
        bash reproduce/run.sh gpu "$result" -m phase5.fit_student \
            "${common[@]}" "${extra[@]}" --context-method "$method"
        chosen="$raw/$result/$arm-best.pt"
        basis="$raw/$calibration/$method.pt"
        live="P5-R4-context-$family-$method-dev-001"
        if [[ "$family" == dspark ]]; then
            export_id="P5-R4-context-dspark-$method-export-001"
            bash reproduce/run.sh cpu "$export_id" -m phase5.export_dspark "$chosen" --context-basis "$basis"
            bash reproduce/run.sh gpu "$live" -m phase3.serving_horizon dspark \
                "${service[@]}" --phase5-dspark-student "$raw/$export_id/model"
        else
            bash reproduce/run.sh gpu "$live" -m phase3.serving_horizon rom "${service[@]}" \
                --phase5-eagle-student "$chosen" --phase5-eagle-basis "$basis" --phase5-eagle-tree 3 1 4
        fi
    done
    bash reproduce/run.sh cpu "P5-R4-context-$family-paired-dev-001" -m phase4.horizon_report \
        --candidate joint512 "joint512=$raw/P5-R4-context-$family-joint512-dev-001" \
        "pod512=$raw/P5-R4-context-$family-pod512-dev-001" "native=$raw/P5-R1-geometry-native-001" \
        "teacher=$raw/$teacher"
done
