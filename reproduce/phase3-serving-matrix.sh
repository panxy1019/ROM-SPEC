#!/usr/bin/env bash
# Run common A40 recipes. Static DSpark must qualify before the paired matrix.
set -uo pipefail
cd -- "$(dirname -- "$0")/.."
natural=results/raw/P3-R3-holdout-002/phase3_natural_arrivals.json
fit=results/raw/P3-R2-context-fit-4511/model
dspark_status=results/raw/P3-R0-dspark-static-001/status
if [[ -n "${ROM_V2_DSPARK_QUALIFICATION:-}" ]]; then
    dspark_status="$ROM_V2_DSPARK_QUALIFICATION"
fi
arms=(native v2 dflash rom dspark eagle3 rom_ft)
[[ -s "$natural" ]] || exit 11
for ((i=0;i<150;i++)); do
    [[ -f "$dspark_status" ]] && status=$(cat "$dspark_status") || status=planned
    case "$status" in
        passed) break ;;
        failed*|blocked*|invalid*) printf 'DSpark qualification %s. Fix before starting the shared matrix.\n' "$status"; exit 12 ;;
    esac
    sleep 12
done
[[ "$(cat "$dspark_status" 2>/dev/null)" == passed ]] || exit 13
ok=1
for index in "${!arms[@]}"; do
    arm="${arms[index]}"
    opts=()
    if (( index % 2 == 1 )); then opts+=(--natural-first); fi
    case "$arm" in
        v2) opts+=(--checkpoint "$fit/B3.pt") ;;
        rom_ft) opts+=(--checkpoint "$fit/A0-FT.pt") ;;
    esac
    if ! bash reproduce/run.sh gpu "P3-R4-serve-$arm-001" -m phase3.serve_compare run "$arm" \
        --protocol fixed --also-natural "$natural" "${opts[@]}"; then ok=0; fi
done
printf 'Seven-arm common matrix complete, all passed=%s\n' "$ok"
[[ "$ok" == 1 ]]
