#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
test "$(cat results/raw/P2-R1-oracle-fixed-q8-smoke-001/status)" = passed
for cap in 8 16; do
    bash reproduce/run.sh gpu "P2-R1-oracle-fixed-q$cap-001" -m phase2.oracle_driver fixed --cap "$cap"
done
for cap in 8 16; do
    bash reproduce/run.sh gpu "P2-R1-oracle-perfect-q$cap-001" -m phase2.oracle_driver perfect --cap "$cap" \
        --fixed-run "results/raw/P2-R1-oracle-fixed-q$cap-001" || true
done
bash reproduce/run.sh gpu P2-R1-oracle-online-q8-001 -m phase2.oracle_driver online --cap 8 --trace 90281-1.10
