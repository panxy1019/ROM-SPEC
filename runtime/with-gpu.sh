#!/bin/bash
set -euo pipefail
while true; do
    result=0
    flock -w 150 -E 197 runtime/gpu.lock "$@" || result=$?
    if [[ "$result" != 197 ]]; then
        exit "$result"
    fi
    echo "$(date -u +%FT%TZ) renewing pending GPU request for $*" >&2
    sleep 1
done
