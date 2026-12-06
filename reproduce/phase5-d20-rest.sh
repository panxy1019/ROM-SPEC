#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
panel=results/raw/P5-R0-D20-corpus-002/corpus.jsonl
# Keep slices separate so that teacher, control and development jobs can obtain the single device.
for spec in mid1:1600:3800 mid2:3800:6000 mid3:6000:8200 end:8200:10300; do
    IFS=: read -r part first after <<< "$spec"
    id="P5-R2-D20-generate-$part-001"
    status="results/raw/$id/status"
    if [[ -f "$status" ]]; then
        [[ "$(cat "$status")" == passed ]] || exit 3
        continue
    fi
    bash reproduce/run.sh gpu "$id" -m phase4.generate "$panel" \
        --train-from "$first" --train-to "$after" --context-length 9216
done
bash reproduce/run.sh gpu P5-R2-D20-generate-confirm-001 -m phase4.generate "$panel" --include confirm --context-length 9216
