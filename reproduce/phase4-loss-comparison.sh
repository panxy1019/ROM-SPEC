#!/usr/bin/env bash
# Equal-draw loss controls on D1. Run after service timing, with the deployed checkpoint immutable.
set -euo pipefail
cd "$(dirname "$0")/.."
ready=results/raw/P4-R5-context-comparison-001/status
while [[ ! -f "$ready" ]] || [[ "$(cat "$ready")" != passed ]]; do
    if [[ -f "$ready" ]] && grep -Eq 'failed_|blocked_|invalid' "$ready"; then
        printf 'Resolve the context measurements before the additional loss comparison.\n' >&2
        exit 1
    fi
    sleep 18
done
core=results/raw/P4-R1-D1-bank-core-001
rest=results/raw/P4-R1-D1-bank-rest-001
bash reproduce/run.sh gpu P4-R5-128-loss-controls-001 -m phase4.fit \
    --bank "$core" "$rest" --basis "$core/basis.pt" --batch 224 --micro 112 --warm-rollout-updates 400 \
    --retain-best --periodic-prompts 0 --log-every 200 --eval-every 1000 \
    --rank 128 --width 128 --layers 1 --history 64 --ffn 512 --shortlist 8192 \
    --arms A3 AR1M AR1CE --updates 5000 --gradient-graph
