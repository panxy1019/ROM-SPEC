#!/usr/bin/env bash
# Pair the exact, independently measured control and candidate request groups.
set -euo pipefail
source "$(dirname "$0")/env.sh"
raw=results/raw
route=$1
case "${2:-}" in
    "") edition=001 ;;
    --include-eagle3-official) edition=002 ;;
    *) exit 2 ;;
esac
readiness() {
    local id=$1 path="$raw/$1/status"
    until test -f "$path" && grep -Fxq passed "$path"; do
        if [[ -f "$path" ]] && grep -Eq 'failed_|blocked_|invalid' "$path"; then
            printf 'Comparison prerequisite %s finished with %s.\n' "$id" "$(cat "$path")" >&2
            return 3
        fi
        sleep 25
    done
}
readiness "P5-R4-select-$route-001"
candidate=$("$python" - "$raw/P5-R4-select-$route-001/selected.json" "$route" <<'PY'
import json, sys
print(json.load(open(sys.argv[1]))["selection"][sys.argv[2]]["winner"]["arm"])
PY
)
for protocol in mixed natural fixed context; do
    readiness "P5-R4-confirm-$protocol-$route-001"
    result="$raw/P5-R4-confirm-$protocol-$route-001"
    controls=()
    case "$protocol" in
        mixed|natural|fixed) refs=(native rom rom_ft v3 c2 dflash eagle3 dspark) ;;
        context) refs=(native dspark) ;;
    esac
    if [[ "$edition" == 002 ]]; then refs+=(eagle3_official); fi
    summary="P5-R5-$protocol-summary-$route-$edition"
    for arm in "${refs[@]}"; do
        run="P5-R4-$protocol-$arm-001"
        readiness "$run"
        controls+=("$arm=$raw/$run")
    done
    case "$protocol" in
        mixed)
            inputs="$raw/P5-R2-mixed-panel-001/mixed_arrivals.json"
            bash reproduce/run.sh cpu "$summary" -m phase3.serve_compare report \
                --protocol mixed --traces "$inputs" --candidate "$candidate" "$candidate=$result" "${controls[@]}"
            ;;
        natural)
            inputs="$raw/P3-R3-holdout-002/phase3_natural_arrivals.json"
            bash reproduce/run.sh cpu "$summary" -m phase3.serve_compare report \
                --protocol natural --traces "$inputs" --candidate "$candidate" "$candidate=$result" "${controls[@]}"
            ;;
        fixed|context)
            bash reproduce/run.sh cpu "$summary" -m phase4.horizon_report \
                --candidate "$candidate" "$candidate=$result" "${controls[@]}"
            ;;
    esac
done
