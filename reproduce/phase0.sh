#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/env.sh"

status="results/raw/P0-Q8-legacy-smoke-001/status"
while [[ -s "$status" && $(<"$status") == running ]]; do
    sleep 12
done
if [[ ! -s "$status" || $(<"$status") != passed ]]; then
    printf '%s Initial smoke must pass before this queue proceeds.\n' "$(date -u +%FT%TZ)"
    exit 1
fi
# The legacy diagnostic and the reproducibility timing use independent inputs.
oracle=0
bash reproduce/run.sh gpu E3-Q8-archived-oracle-001 -m benchmarks.next_oracle || oracle=$?
printf 'Archival oracle exit %s\n' "$oracle"
bash reproduce/run.sh gpu P0-Q8-legacy-full-001 -m benchmarks.next_legacy
