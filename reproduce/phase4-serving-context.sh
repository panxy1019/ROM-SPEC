#!/usr/bin/env bash
# Pair the same deployed methods at three controlled input lengths, after the formal main panel.
set -euo pipefail
cd "$(dirname "$0")/.."
source reproduce/env.sh
main=results/raw/P4-R5-horizon-comparison-001/status
while [[ ! -f "$main" ]] || [[ "$(cat "$main")" != passed ]]; do
    if [[ -f "$main" ]] && grep -Eq 'failed_|blocked_|invalid' "$main"; then
        printf 'Resolve the main horizon comparison before controlled-context timing.\n' >&2
        exit 1
    fi
    sleep 15
done
selection=results/raw/P4-R4-deployment-selection-001/deployment_selection.json
mapfile -t frozen < <("$python" - "$selection" <<'PY'
import json
import sys
from benchmarks.paired_rom import file_digest
model=json.load(open(sys.argv[1]))["selected"]
assert file_digest(model["checkpoint"])==model["sha256"]
print(model["checkpoint"])
print(*model["tree"])
PY
)
[[ "${#frozen[@]}" == 2 ]] || exit 4
read -r depth lanes cap <<< "${frozen[1]}"
panel=results/raw/P4-R3-context-panel-001/context_panel.json
overlay=external/sglang-v0.5.12-dspark
arms=(v3 dspark native dflash rom_ft eagle3 rom)
pairs=()
for arm in "${arms[@]}"; do
    id="P4-R5-context-$arm-001"
    folder="results/raw/$id"
    pairs+=("$arm=$folder")
    if [[ -f "$folder/status" ]]; then
        if [[ "$(cat "$folder/status")" == passed ]]; then continue; fi
        printf '%s needs a separate immutable retry.\n' "$id" >&2
        exit 1
    fi
    family=$arm
    flags=()
    case "$arm" in
        v3) family=rom; flags=(--v3-checkpoint "${frozen[0]}" --v3-tree "$depth" "$lanes" "$cap") ;;
        rom_ft) family=rom; flags=(--checkpoint results/raw/P3-R2-context-fit-4511/model/A0-FT.pt) ;;
    esac
    bash reproduce/run.sh gpu "$id" -m phase3.serving_horizon "$family" \
        --overlay "$overlay" --widths 1 --horizons 128 512 --prompt-count 4 --workload "$panel" "${flags[@]}"
done
bash reproduce/run.sh cpu P4-R5-context-comparison-001 -m phase4.horizon_report --candidate v3 "${pairs[@]}"
