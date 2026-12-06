#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/env.sh"
state="results/raw/E0-Q8-prefix-audit-001/status"
while [[ -s "$state" ]] && [[ $(<"$state") =~ ^(planned|running|waiting_for_a40)$ ]]; do
    sleep 15
done
# The development state archive uses original full-prefix target inference.
# It can be collected independently of the tree verifier's status.
bash reproduce/run.sh gpu E3-Q8-dev-collect-001 -m benchmarks.next_collect_dev
bash reproduce/run.sh gpu E3-Q8-dev-oracle-001 -m benchmarks.next_oracle --development-states results/raw/E3-Q8-dev-collect-001/states.pt
bash reproduce/run.sh cpu E3-dev-report-001 -m benchmarks.next_oracle_report results/raw/E3-Q8-dev-oracle-001 results/derived/E3-dev-report-001
