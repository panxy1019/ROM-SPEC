#!/usr/bin/env bash
# Reuse all nine historical arrival traces once per unchanged eager arm.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
trace=results/raw/E2-Q8-native-capacity-eager-001/paired_traces.json
test "$(cat results/raw/P2-R0-manifest-001/status)" = passed
for arm in native rom8 dflash eagle3 rom16 rom28; do
    bash reproduce/run.sh gpu "P2-R1-eager-$arm-001" -m benchmarks.next_sglang_load "$arm" --trace "$trace"
done
bash reproduce/run.sh cpu P2-R1-eager-aggregate-001 -m benchmarks.next_sglang_load_report \
    P2-R1-eager-native-001 P2-R1-eager-eagle3-001 P2-R1-eager-dflash-001 \
    P2-R1-eager-rom8-001 P2-R1-eager-rom16-001 P2-R1-eager-rom28-001
