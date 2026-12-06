#!/usr/bin/env bash
# Stage 1 rank/architecture/shape selection. The independently sealed confirmation stays unused.
set -euo pipefail
cd "$(dirname "$0")/.."
affine=results/raw/P4-R3-256-affine-main-001
warm=results/raw/P4-R3-256-warm-main-001
capacity=results/raw/P4-R3-512-capacity-001
long=results/raw/P4-R3-256-long-mix-001
one_layer=results/raw/P4-R3-128-transfer-002
pool=results/raw/P4-R3-256-query-free-001
core=results/raw/P4-R1-D1-bank-core-001
rest=results/raw/P4-R1-D1-bank-rest-001
prior=results/raw/P3-R2-context-fit-4511/model
for stage in "$affine" "$warm" "$capacity" "$long" "$one_layer" "$pool"; do
    while [[ ! -f "$stage/status" ]] || [[ "$(cat "$stage/status")" != passed ]]; do
        if [[ -f "$stage/status" ]] && grep -Eq 'failed_|blocked_|invalid' "$stage/status"; then
            printf 'Training prerequisite %s needs attention\n' "$stage" >&2
            exit 1
        fi
        sleep 12
    done
done
checkpoints=(Q6=results/raw/P4-R1-v3-zero-weights-001/zero.pt A0FT="$prior/A0-FT.pt" B3="$prior/B3.pt"
             AR3r256="$affine/AR3.pt" C2r256="$affine/C2.pt" AR2r256="$warm/AR2.pt" A4r256="$warm/A4.pt"
             AR3r512="$capacity/AR3.pt" C2r512="$capacity/C2.pt" A4r512="$capacity/A4.pt"
             AR3r256Long="$long/AR3.pt" C2r256Long="$long/C2.pt" A4r256Long="$long/A4.pt"
             AR1r128="$one_layer/AR1.pt" A4r128="$one_layer/A4.pt" A1r128="$one_layer/A1.pt"
             C3r256="$pool/C3.pt")
for spec in "AR3r256=$affine/AR3" "AR2r256=$warm/AR2" "AR3r512=$capacity/AR3" "AR3r256Long=$long/AR3"; do
    arm="${spec%%=*}"
    prefix="${spec#*=}"
    if [[ -f "$prefix-periodic-best.pt" ]]; then
        checkpoints+=("$arm-interim=$prefix-periodic-best.pt")
    fi
done
if [[ -n "${ROM_V3_DEV_MORE_CHECKPOINTS:-}" ]]; then
    read -r -a extra <<< "$ROM_V3_DEV_MORE_CHECKPOINTS"
    checkpoints+=("${extra[@]}")
fi
bash reproduce/run.sh gpu P4-R4-dev-matrix-001 -m phase4.qualify --split dev --bank "$core" "$rest" \
    --basis "$core/basis.pt" --checkpoints "${checkpoints[@]}" \
    --shapes 4x2x6 5x1x6 6x2x8 7x1x8 8x2x12 --ablations
bash reproduce/run.sh cpu P4-R4-dev-weights-001 -m phase4.dev_rank results/raw/P4-R4-dev-matrix-001/evaluation.json
