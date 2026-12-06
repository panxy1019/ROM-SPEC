#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
run=results/raw/P4-R3-256-affine-main-001
while [[ ! -s "$run/AR3.pt" ]]; do
    if [[ -f "$run/status" ]] && grep -Eq 'failed_|blocked_|invalid' "$run/status"; then
        printf 'Primary AR3 training needs remediation\n' >&2
        exit 1
    fi
    sleep 12
done
core=results/raw/P4-R1-D1-bank-core-001
prior=results/raw/P3-R2-context-fit-4511/model
bash reproduce/run.sh cpu P4-R3-AR3-dev-ablation-001 -m phase4.qualify --device cpu --split dev \
    --bank "$core" --basis "$core/basis.pt" --candidate AR3 --ablations \
    --checkpoints "AR3=$run/AR3.pt" Q6=results/raw/P4-R1-v3-zero-weights-001/zero.pt "A0FT=$prior/A0-FT.pt"
