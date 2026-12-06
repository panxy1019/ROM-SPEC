#!/usr/bin/env bash
# Reusable controlled schedules, all using the same immutable full D1 and held-out dev rows.
set -euo pipefail
cd "$(dirname "$0")/.."
core=results/raw/P4-R1-D1-bank-core-001
rest=results/raw/P4-R1-D1-bank-rest-001
basis="$core/basis.pt"
base=(--bank "$core" "$rest" --basis "$basis" --batch 224 --micro 112 --warm-rollout-updates 400 \
      --retain-best --periodic-prompts 0 --log-every 200 --eval-every 1000)
wide=(--rank 256 --width 256 --layers 2 --history 128 --ffn 1024 --shortlist 16384)
small=(--rank 128 --width 128 --layers 1 --history 64 --ffn 512 --shortlist 8192)
big=(--rank 512 --width 384 --heads 6 --kv-heads 2 --layers 2 --history 192 --ffn 1536 \
     --shortlist 32768 --micro 56)
wait_success() {
    local f="results/raw/$1/status" phase
    until [[ -f "$f" ]] && [[ "$(cat "$f")" == passed ]]; do
        if [[ -f "$f" ]]; then
            phase=$(cat "$f")
            if [[ "$phase" == failed_* || "$phase" == blocked_* || "$phase" == invalid* ]]; then
                printf 'Prerequisite %s ended %s\n' "$1" "$phase" >&2
                return 1
            fi
        fi
        sleep 8
    done
}
wait_success P4-R1-D1-bank-rest-001
case "$1" in
    main)
        wait_success P4-R2-D1-wide-smoke-001
        bash reproduce/run.sh gpu P4-R3-256-affine-main-001 -m phase4.fit \
            "${base[@]}" "${wide[@]}" --arms AR3 C2 --updates 6000
        bash reproduce/run.sh gpu P4-R3-256-warm-main-001 -m phase4.fit \
            "${base[@]}" "${wide[@]}" --arms AR2 A4 --grow-closure --updates 6000
        ;;
    rank128|rank128graph)
        wait_success P4-R3-256-warm-main-001
        mode=()
        id=P4-R3-128-transfer-001
        if [[ "$1" == rank128graph ]]; then
            id=P4-R3-128-transfer-002
            if bash reproduce/run.sh gpu P4-R3-128-graph-update-001 -m phase4.graph_update_check \
                   --bank "$core" --basis "$basis"; then
                mode=(--gradient-graph)
            fi
        fi
        bash reproduce/run.sh gpu "$id" -m phase4.fit \
            "${base[@]}" "${small[@]}" --arms A0 A1 A4 AR1 --updates 5000 "${mode[@]}"
        ;;
    pool)
        wait_success P4-R3-256-warm-main-001
        bash reproduce/run.sh gpu P4-R3-256-query-free-001 -m phase4.fit \
            "${base[@]}" "${wide[@]}" --arms C3 --grow-closure --updates 6000
        ;;
    long256)
        wait_success P4-R2-D1L-bank-001
        wait_success P4-R3-256-affine-main-001
        wait_success P4-R3-256-warm-main-001
        previous=results/raw/P4-R3-256-affine-main-001
        prior_warm=results/raw/P4-R3-256-warm-main-001
        long=results/raw/P4-R2-D1L-bank-001
        bash reproduce/run.sh gpu P4-R3-256-long-mix-001 -m phase4.fit \
            "${base[@]}" "${wide[@]}" --bank "$core" "$rest" "$long" --arms AR3 C2 A4 --updates 4000 \
            --late-draw-fraction .40 --late-min-offset 128 --lr 0.0002 \
            --init "AR3=$previous/AR3.pt" "C2=$previous/C2.pt" "A4=$prior_warm/A4.pt"
        ;;
    long_control)
        wait_success P4-R3-256-long-mix-001
        previous=results/raw/P4-R3-256-affine-main-001
        bash reproduce/run.sh gpu P4-R3-256-D1-extra-001 -m phase4.fit \
            "${base[@]}" "${wide[@]}" --arms AR3 --updates 4000 \
            --late-draw-fraction .40 --late-min-offset 128 --lr 0.0002 --init "AR3=$previous/AR3.pt"
        bash reproduce/run.sh cpu P4-R4-long-data-effect-001 -m phase4.long_data_effect \
            results/raw/P4-R3-256-long-mix-001 results/raw/P4-R3-256-D1-extra-001
        ;;
    rank512)
        wait_success P4-R2-D1L-bank-001
        wait_success P4-R3-256-warm-main-001
        long=results/raw/P4-R2-D1L-bank-001
        bash reproduce/run.sh gpu P4-R3-512-capacity-001 -m phase4.fit \
            "${base[@]}" "${big[@]}" --bank "$core" "$rest" "$long" --arms AR3 C2 A4 --grow-closure \
            --updates 6000 --late-draw-fraction .40 --late-min-offset 128
        ;;
    seed2|seed3)
        case "$1" in seed2) seed=1733;; seed3) seed=4511;; esac
        bash reproduce/run.sh gpu "P4-R3-256-affine-$1-001" -m phase4.fit \
            "${base[@]}" "${wide[@]}" --arms AR3 C2 --updates 6000 --seed "$seed"
        ;;
    *) printf 'Use main, rank128, rank128graph, pool, long256, long_control, rank512, seed2 or seed3\n' >&2; exit 2;;
esac
