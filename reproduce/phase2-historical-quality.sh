#!/usr/bin/env bash
# Re-run the complete historic benchmark under the same frozen quality contract.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
source reproduce/env.sh
selection=results/raw/P2-R3-serving-selection-001/serving_selection.json
panel=results/raw/P2-Q-gsm-he-preflight-001
test "$(cat results/raw/P2-R3-serving-selection-001/status)" = passed
readarray -t deploy < <("$python" -c \
    'import json,sys; from phase2.serving_selection import check_frozen_source; x=json.load(open(sys.argv[1])); [check_frozen_source(v,x) for v in x["selected"].values()]; print(x["selected"]["dflash"],x["selected"]["rom"],sep="\n")' "$selection")
test -n "$deploy"
if [[ ! -d "$panel" ]]; then
    "$python" -m phase2.gsm_he_regression preflight --control "$deploy" --candidate "${deploy[1]}" --out "$panel"
    "$python" -m phase2.gsm_he_regression_checks "$panel" --receipt "$panel/cpu_checks.json"
    sha256sum "$selection" > "$panel/frozen_serving_selection.sha256"
fi
test -s "$panel/cpu_checks.json"
sha256sum -c "$panel/frozen_serving_selection.sha256"
# Allow the currently scheduled primary workload and long-context runs to finish first.
for done_run in P2-R3-serving-gates-001 P2-R3-context-rom-001 P2-R3-long-rom-001; do
    until state=$(cat "results/raw/$done_run/status" 2>/dev/null) &&
          [[ "$state" = passed || "$state" = failed_* || "$state" = blocked_* ]]; do
        sleep 20
    done
done
run_once() {
    local resource=$1 run=$2
    shift 2
    if [[ ! -d "results/raw/$run" ]]; then
        bash reproduce/run.sh "$resource" "$run" "$@"
    else
        test "$(cat "results/raw/$run/status")" = passed
    fi
}
run_once gpu P2-Q-gsm-he-control-001 -m phase2.gsm_he_regression generate --arm target --preflight "$panel"
run_once gpu P2-Q-gsm-he-candidate-001 -m phase2.gsm_he_regression generate --arm rom --preflight "$panel"
run_once cpu P2-Q-gsm-he-score-001 -m phase2.gsm_he_regression_scoring --preflight "$panel" \
    --control results/raw/P2-Q-gsm-he-control-001 --candidate results/raw/P2-Q-gsm-he-candidate-001
