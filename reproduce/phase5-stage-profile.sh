#!/usr/bin/env bash
# Compare actual scheduler stages on the source-dependent development contexts.
set -euo pipefail
source "$(dirname "$0")/env.sh"
raw=results/raw
case "$1" in
    native)
        family=native
        opts=()
        ;;
    c2)
        family=rom
        opts=(--v3-checkpoint "$raw/P5-R3-D20-C2-continued-001/C2G-periodic-best.pt"
              --v3-tree 4 2 6 --phase5-target-graph)
        ;;
    dspark)
        family=dspark
        opts=()
        ;;
    dspark-student)
        family=dspark
        opts=(--phase5-dspark-student "$raw/P5-R3-dspark-r2048-export-001/model")
        ;;
    eagle-student)
        family=rom
        opts=(--phase5-eagle-student "$raw/P5-R3-D20-student-eagle-shifted-001/operator-best.pt"
              --phase5-eagle-basis "$raw/P5-R1-dspark-teacher-head-001/target_context_basis.pt"
              --phase5-eagle-tree 3 1 4 --phase5-target-graph)
        ;;
    *)
        exit 2
        ;;
esac
run="${2:-P5-R4-stage-profile-$1-001}"
bash reproduce/run.sh gpu "$run" -m phase3.serving_horizon "$family" \
    --overlay external/sglang-v0.5.12-dspark --workload "$raw/P5-R2-source-context-002/source_context_dev.json" \
    --context-sizes 512 2048 8192 --widths 1 4 --horizons 32 --prompt-count 4 --stage-profile "${opts[@]}"
