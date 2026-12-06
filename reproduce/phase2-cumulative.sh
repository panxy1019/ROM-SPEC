#!/usr/bin/env bash
# Combine only local changes that passed their A40 differential checks.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
wait_state() {
    local run=$1 state
    until state=$(cat "results/raw/$run/status" 2>/dev/null) &&
            [[ "$state" = passed || "$state" = failed_* || "$state" = blocked_* ]]; do
        sleep 12
    done
    printf '%s\n' "$state"
}
test "$(wait_state P2-R2-rom8-device-stable-n1-001)" = passed
test "$(wait_state P2-R2-rom8-draftgraph-n1-001)" = passed
test "$(wait_state P2-R2-oracle-packed-eager-001)" = passed
test "$(wait_state P2-R2-rom6-eager-n1-001)" = passed
test "$(wait_state P2-R2-proposer-narrow-proof-gpu-001)" = passed
# Avoid adding target graph until the exact same Q8 worker has qualified
# the joint capture and the packed terminal-path differential. The Q6 arm
# retains eager verification and uses the locally qualified draft graph.
bash reproduce/run.sh gpu P2-R2-rom6-cumulative-n1-001 -m phase2.variant_load rom8 --q 6 --depth 4 --lanes 2 --device-geometry --packed-commit --draft-graph --seed 90281
if [[ "$(wait_state P2-R2-rom8-bothgraph-n1-001)" = passed &&
      "$(wait_state P2-R2-oracle-packed-graph-001)" = passed ]]; then
    bash reproduce/run.sh gpu P2-R2-rom8-cumulative-n1-001 -m phase2.variant_load rom8 --device-geometry --packed-commit --draft-graph --target-graph --seed 90281
fi
