#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
for id in P4-R5-confirm-001 P4-R5-512-matched-confirm-001 P4-R5-horizon-comparison-001 P4-R5-context-comparison-001 P4-R5-fixed-comparison-001 \
          P4-R5-natural-comparison-001 P4-R5-mixed-comparison-001 P4-R5-ifeval-001 P4-R5-live-profile-001 \
          P4-R5-cache-recompute-001 P4-R5-128-loss-controls-001 P4-R5-decision-witness-002 P4-R5-stopping-001 P4-R4-affine-seeds-001 P4-R4-long-data-effect-001; do
    file="results/raw/$id/status"
    while [[ ! -f "$file" ]] || [[ "$(cat "$file")" != passed ]]; do
        if [[ -f "$file" ]] && grep -Eq 'failed_|blocked_|invalid' "$file"; then
            printf 'Resolve %s before writing the verified release.\n' "$id" >&2
            exit 1
        fi
        sleep 15
    done
done
bash reproduce/run.sh cpu P4-R6-release-001 -m phase4.release \
    --retry P4-R5-decision-witness-001=P4-R5-decision-witness-002
cd results/raw/P4-R6-release-001
sha256sum -c SHA256SUMS
