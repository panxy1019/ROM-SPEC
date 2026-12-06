#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
wait_state() {
    local run=$1 state
    while true; do
        state=$(cat "results/raw/$run/status" 2>/dev/null || true)
        case "$state" in passed|failed_*|blocked_*) printf '%s\n' "$state"; return ;; esac
        sleep 12
    done
}
run_gpu() {
    local id=$1
    shift
    if [[ ! -d results/raw/$id ]]; then
        bash reproduce/run.sh gpu "$id" "$@" || true
    fi
}
case "$1" in
    narrow)
        test "$(wait_state P2-R2-surface-rom6-001)" = passed
        run_gpu P2-R2-rom6-eager-n1-001 -m phase2.variant_load rom8 --q 6 --depth 4 --lanes 2 --seed 90281
        test "$(wait_state P2-R2-surface-rom4-001)" = passed
        run_gpu P2-R2-rom4-eager-n1-001 -m phase2.variant_load rom8 --q 4 --depth 3 --chain --seed 90281
        ;;
    fused)
        test "$(wait_state P2-R2-fused-transition-001)" = passed
        source reproduce/env.sh
        "$python" - <<'PY'
import json
from pathlib import Path
x=json.loads(Path("results/raw/P2-R2-fused-transition-001/fusion_proof.json").read_text())
assert all(c["complete_tree_rows_identical"]==c["total_tree_rows"] for c in x["cells"])
assert any(c["median"]["fused"]["host_completion_us"] < c["median"]["unfused"]["host_completion_us"] for c in x["cells"])
PY
        run_gpu P2-R2-rom8-fused-n1-001 -m phase2.variant_load rom8 --fused-transition --seed 90281
        ;;
    *)
        printf 'Expected narrow or fused\n' >&2
        exit 2
        ;;
esac
