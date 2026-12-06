#!/usr/bin/env bash
# Seal all terminal development settings, qualify the selected ROM, and run independent evidence.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
source reproduce/env.sh
candidate_list=reproduce/phase2-serving-candidates.json
mapfile -t candidates < <("$python" -c 'import json,sys; print(*[run for group in json.load(open(sys.argv[1])).values() for run in group], sep="\n")' "$candidate_list")
test "${#candidates[@]}" -ge 12
for run in "${candidates[@]}"; do
    until state=$(cat "results/raw/$run/status" 2>/dev/null) &&
         [[ "$state" = passed || "$state" = failed_* || "$state" = blocked_* ]]; do
        sleep 15
    done
done
(
    # The full shard SHA read holds the lock briefly so it cannot overlap scored timing.
    exec 9>>"$project/runtime/gpu.lock"
    flock -x 9
    if [[ ! -d results/raw/P2-R5-preservation-001 ]]; then
        bash reproduce/run.sh cpu P2-R5-preservation-001 -m phase2.preservation_audit --include-target-shards
    fi
)
test "$(cat results/raw/P2-R5-preservation-001/status)" = passed
if [[ ! -d results/raw/P2-R3-serving-selection-001 ]]; then
    bash reproduce/run.sh cpu P2-R3-serving-selection-001 -m phase2.serving_selection "$candidate_list"
fi
test "$(cat results/raw/P2-R3-serving-selection-001/status)" = passed
bash reproduce/phase2-selected-serving.sh lifecycle
pids=()
for endpoint in fixed natural longer context; do
    bash reproduce/phase2-selected-serving.sh "$endpoint" > "results/p2-final-$endpoint.log" 2>&1 &
    pids+=("$!")
done
# Generate serving and quality artifacts as soon as the primary workloads finish.
primary=0
wait "${pids[0]}" || primary=1
wait "${pids[1]}" || primary=1
if (( primary == 0 )); then
    bash reproduce/phase2-final-reports.sh || primary=1
    if (( primary == 0 )) && [[ ! -d results/raw/P2-R3-serving-figures-001 ]]; then
        bash reproduce/run.sh cpu P2-R3-serving-figures-001 -m phase2.serving_figures \
            results/raw/P2-R3-serving-gates-001/serving_gate_evidence.json \
            results/raw/P2-R3-natural-report-001/natural_heldout_comparison.json || primary=1
    fi
fi
wait "${pids[2]}" || primary=1
wait "${pids[3]}" || primary=1
exit "$primary"
