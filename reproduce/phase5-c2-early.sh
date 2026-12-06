#!/usr/bin/env bash
# Train the two same-initialization C2 histories on exactly the same draws.
set -euo pipefail
cd "$(dirname "$0")/.."
core=results/raw/P4-R1-D1-bank-core-001
rest=results/raw/P4-R1-D1-bank-rest-001
long=results/raw/P4-R2-D1L-bank-001
early=results/raw/P5-R1-D20-generate-early-001
while [[ ! -f "$early/status" ]] || [[ "$(cat "$early/status")" != passed ]]; do
    if [[ -f "$early/status" ]] && grep -Eq 'failed_|blocked_|invalid' "$early/status"; then
        printf 'D20 early generation needs attention.\n' >&2
        exit 1
    fi
    sleep 12
done
d20=results/raw/P5-R1-D20-projected-early-001
bash reproduce/run.sh gpu P5-R1-D20-projected-early-001 -m phase4.teacher_bank "$early/trajectories.jsonl" \
    --basis "$core/basis.pt" --prompt-history 2048 --token-budget 12288 --batch 16 --shard-prompts 96
initial=results/raw/P4-R3-512-capacity-001/C2-periodic-best.pt
bash reproduce/run.sh gpu P5-R2-C2-memory-early-001 -m phase4.fit \
    --bank "$core" "$rest" "$long" "$d20" --basis "$core/basis.pt" --rank 512 --width 384 \
    --layers 2 --heads 6 --kv-heads 2 --history 1024 --local-history 192 --history-chunk 64 \
    --history-summaries 16 --ffn 1536 --shortlist 32768 --batch 160 --micro 40 \
    --lr 0.0001 --warm-rollout-updates 200 --late-draw-fraction .42 --late-min-offset 128 \
    --updates 2500 --eval-batch 36 --periodic-prompts 192 --eval-every 500 --retain-best \
    --gradient-graph --arms C2Local C2G --init "C2Local=$initial" "C2G=$initial"
