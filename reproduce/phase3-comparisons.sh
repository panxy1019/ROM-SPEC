#!/usr/bin/env bash
# Post-process each sealed workload, then launch independent 1024-token tests.
set -uo pipefail
cd -- "$(dirname -- "$0")/.."
arrivals=results/raw/P3-R3-holdout-002/phase3_natural_arrivals.json
arms=(native rom rom_ft v2 dflash eagle3 dspark)
for ((i=0;i<750;i++)); do
    done_count=0
    failure=0
    for arm in "${arms[@]}"; do
        status=$(cat "results/raw/P3-R4-serve-$arm-001/status" 2>/dev/null) || status=planned
        case "$status" in
            passed) done_count=$((done_count+1)) ;;
            failed*|blocked*|invalid*) failure=1 ;;
        esac
    done
    if (( failure )); then
        echo 'A serving arm ended without qualification. Report only after deliberate recovery.'
        exit 2
    fi
    if (( done_count == ${#arms[@]} )); then break; fi
    sleep 12
done
(( done_count == ${#arms[@]} )) || exit 3
fixed=()
natural=()
long=()
for arm in "${arms[@]}"; do
    fixed+=("$arm=results/raw/P3-R4-serve-$arm-001/fixed")
    natural+=("$arm=results/raw/P3-R4-serve-$arm-001/natural")
    long+=("$arm=results/raw/P3-R5-long-$arm-001")
done

bash reproduce/run.sh cpu P3-R4-fixed-report-001 -m phase3.serve_compare report \
  --protocol fixed "${fixed[@]}"
bash reproduce/run.sh cpu P3-R4-natural-report-001 -m phase3.serve_compare report \
  --protocol natural --traces "$arrivals" "${natural[@]}"
bash reproduce/run.sh cpu P3-R5-ifeval-report-001 -m phase3.ifeval_score --traces "$arrivals" "${natural[@]}"
bash reproduce/phase3-long-matrix.sh
bash reproduce/run.sh cpu P3-R5-long-report-001 -m phase3.horizon_report "${long[@]}"
