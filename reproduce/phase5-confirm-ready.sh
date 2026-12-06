#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
route=$1
raw=results/raw
context=P5-R4-joint-context-promotion-001
case "$route" in
    parallel|recursive)
        until [[ -s "$raw/$context/status" ]] && grep -Fxq passed "$raw/$context/status"; do
            if [[ -f "$raw/$context/status" ]] && grep -Eq '^(failed_|blocked_|invalid)' "$raw/$context/status"; then
                printf 'Development projection gate has status %s.\n' "$(cat "$raw/$context/status")" >&2
                exit 3
            fi
            sleep 25
        done
        ;;
esac
settings=$("$python" - "$route" <<'PY'
import sys
from phase5.select import REFERENCE, candidate_runs
runs, _ = candidate_runs(sys.argv[1])
print(REFERENCE, *runs, sep="\n")
PY
)
mapfile -t required <<< "$settings"
while true; do
    pending=0
    for id in "${required[@]}"; do
        status="$raw/$id/status"
        if [[ ! -f "$status" ]] || ! grep -Eq '^(passed|failed_|invalid)' "$status"; then
            pending=1
            break
        fi
    done
    if (( pending == 0 )); then break; fi
    sleep 25
done
exec bash reproduce/phase5-confirm.sh "$route"
