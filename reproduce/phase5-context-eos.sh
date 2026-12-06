#!/usr/bin/env bash
# Compare actual request completion times on the same long-input reference questions.
set -euo pipefail
source "$(dirname "$0")/env.sh"
raw=results/raw
parallel="$raw/P5-R4-select-parallel-001/selected.json"
official="$raw/P5-R4-native-official-eagle-select-001/selected.json"
common=(--overlay external/sglang-v0.5.12-dspark
        --workload "$raw/P5-R2-source-context-002/source_context_confirm.json"
        --context-sizes 8192 --prompt-count 16 --widths 1 4 16 --horizons 512 --respect-eos)
references=(native dspark dflash eagle3_official)

recipe() {
    "$python" - "$1" "$2" <<'PY'
from pathlib import Path
import json
import sys

record = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))["selection"][sys.argv[2]]["winner"]
print(record["family"], record["arm"], *record["flags"], sep="\n")
PY
}

readarray -t indexed <<< "$(recipe "$parallel" parallel)"
readarray -t eagle <<< "$(recipe "$official" official_eagle)"
[[ "${indexed[1]}" == dspark_shortlist && "${eagle[1]}" == eagle3_official ]]
run_once() {
    local resource=$1 run=$2
    shift 2
    if [[ -e "$raw/$run" ]]; then
        [[ -f "$raw/$run/status" && $(<"$raw/$run/status") == passed ]]
    else
        bash reproduce/run.sh "$resource" "$run" "$@"
    fi
}

comparisons=()
for arm in "${references[@]}" "${indexed[1]}"; do
    tag="P5-R4-context-eos-$arm-001"
    family=$arm
    extra=()
    if [[ "$arm" == "${eagle[1]}" ]]; then
        family="${eagle[0]}"
        extra=("${eagle[@]:2}")
    elif [[ "$arm" == "${indexed[1]}" ]]; then
        family="${indexed[0]}"
        extra=("${indexed[@]:2}")
    fi
    run_once gpu "$tag" -m phase3.serving_horizon "$family" "${common[@]}" "${extra[@]}"
    comparisons+=("$arm=$raw/$tag")
done
run_once cpu P5-R4-context-eos-pair-001 -m phase4.horizon_report --candidate "${indexed[1]}" "${comparisons[@]}"
