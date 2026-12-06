#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
bank=results/raw/P3-R2-context-bank-001
until [[ -f "$bank/status" ]]; do sleep 10; done
while [[ $(<"$bank/status") == running || $(<"$bank/status") == planned || $(<"$bank/status") == waiting_for_a40 ]]; do
    sleep 10
done
test "$(cat "$bank/status")" = passed
for seed in 4511 7183 12097; do
    run="P3-R2-context-fit-$seed"
    bash reproduce/run.sh gpu "$run" -m phase3.context_train \
        --bank "$bank/bank.pt" --out "results/raw/$run/model" --updates 1400 \
        --seed "$seed" --data-seed "$((338202 + seed))" \
        --arms A0 A0-FT A2 A3 A4 A5 A2-FT A5-FT B3-A2 B3 B6 B7
done
