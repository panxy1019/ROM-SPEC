#!/usr/bin/env bash
# Keep the width diagnostic and the matched strong-control search serialized on the A40.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
wait_for_end() {
    local run=$1 state
    while true; do
        state=$(cat "results/raw/$run/status" 2>/dev/null || true)
        case "$state" in passed|failed_*|blocked_*) break ;; esac
        sleep 12
    done
}
run_gpu() {
    local run=$1
    shift
    if [[ ! -e "results/raw/$run" ]]; then
        bash reproduce/run.sh gpu "$run" "$@" || true
    fi
}
case "$1" in
    shape)
        wait_for_end P2-R1-eager-rom28-001
        run_gpu P2-R2-surface-native-001 -m phase2.target_cost_surface native --repetitions 2
        run_gpu P2-R2-surface-rom8-001 -m phase2.target_cost_surface rom8 --repetitions 2
        run_gpu P2-R2-surface-rom6-001 -m phase2.target_cost_surface rom8 --q 6 --depth 4 --lanes 2 --repetitions 2
        run_gpu P2-R2-surface-rom4-001 -m phase2.target_cost_surface rom8 --q 4 --depth 3 --chain --repetitions 2
        run_gpu P2-R2-surface-rom3-001 -m phase2.target_cost_surface rom8 --q 3 --depth 1 --lanes 2 --repetitions 2
        run_gpu P2-R2-surface-rom2-001 -m phase2.target_cost_surface rom8 --q 2 --depth 1 --chain --repetitions 2
        run_gpu P2-R2-surface-rom12-001 -m phase2.target_cost_surface rom8 --q 12 --depth 6 --lanes 2 --repetitions 2
        run_gpu P2-R2-surface-rom8-k2-001 -m phase2.target_cost_surface rom8 --q 8 --depth 2 --lanes 2 --repetitions 2
        run_gpu P2-R2-surface-rom8-k4-001 -m phase2.target_cost_surface rom8 --q 8 --depth 4 --lanes 2 --repetitions 2
        ;;
    strong)
        wait_for_end P2-R2-graph-rom8-s1-001
        run_gpu P2-R2-native-fi-n1-001 -m phase2.variant_load native --target-graph --overlap --attention-backend flashinfer --seed 90281
        run_gpu P2-R2-dflash-q12-n1-001 -m phase2.variant_load dflash --q 12 --target-graph --seed 90281
        run_gpu P2-R2-eagle3-tree-n1-001 -m phase2.variant_load eagle3 --target-graph --eagle-steps 4 --eagle-topk 2 --eagle-queries 8 --seed 90281
        ;;
    proposer)
        wait_for_end P2-R2-graph-rom8-s1-001
        wait_for_end P2-R2-proposer-proof-gpu-001
        test "$(cat results/raw/P2-R2-proposer-proof-gpu-001/status)" = passed
        run_gpu P2-R2-rom8-draftgraph-n1-001 -m phase2.variant_load rom8 --draft-graph --seed 90281
        run_gpu P2-R2-rom8-bothgraph-n1-001 -m phase2.variant_load rom8 --draft-graph --target-graph --seed 90281
        run_gpu P2-R2-rom8-compact-n1-001 -m phase2.variant_load rom8 --compact-layout --target-graph --seed 90281
        ;;
    *)
        printf 'Expected shape, strong or proposer\n' >&2
        exit 2
        ;;
esac
